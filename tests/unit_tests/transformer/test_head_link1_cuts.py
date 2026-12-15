# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for Link-1 cut arms: --lm-head-hidden-detach (detach-only) and
--lm-head-intercept-decoupled (IDH) + --lm-head-vocab-bias."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.transformer_config import TransformerConfig


def _base_cfg(**kw):
    d = dict(num_layers=2, hidden_size=64, num_attention_heads=4, use_cpu_initialization=True)
    d.update(kw)
    return TransformerConfig(**d)


class _DummyLinear(torch.nn.Module):
    def __init__(self, d, v, bias=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(v, d))
        self.bias = torch.nn.Parameter(torch.zeros(v)) if bias else None
        self.sequence_parallel = False

    def forward(self, x, weight=None, runtime_gather_output=False):
        w = weight if weight is not None else self.weight
        return torch.nn.functional.linear(x, w, self.bias), None


@pytest.mark.parametrize('mode', ['detach', 'idh'])
def test_head_call_exact_forward_and_term_b_gradient(mode):
    torch.manual_seed(3)
    s, b, d, v = 10, 2, 16, 24
    use_bias = mode == 'idh'
    lin = _DummyLinear(d, v, bias=use_bias)
    dummy = SimpleNamespace(
        training=True,
        config=SimpleNamespace(
            lm_head_hidden_detach=(mode == 'detach'),
            lm_head_intercept_decoupled=(mode == 'idh'),
        ),
        pg_collection=SimpleNamespace(tp=None),
    )
    h = torch.randn(s, b, d) + 2.0  # strong non-zero mean
    h1 = h.clone().requires_grad_(True)
    logits_dec, _ = GPTModel._head_call(dummy, lin)(h1)

    h2 = h.clone().requires_grad_(True)
    logits_stock, _ = lin(h2)
    assert torch.allclose(logits_dec, logits_stock, atol=1e-5)

    # Backprop arbitrary residual r = dL/dlogits
    r = torch.randn_like(logits_dec)
    (logits_dec * r).sum().backward()
    mu = h.reshape(-1, d).mean(0)
    r2d = r.reshape(-1, v)
    h_centered = (h - mu).reshape(-1, d)
    expected_dW = r2d.T @ h_centered
    expected_dh = (r2d @ lin.weight.detach()).reshape(s, b, d)
    assert torch.allclose(lin.weight.grad, expected_dW, atol=1e-4)
    assert torch.allclose(h1.grad, expected_dh, atol=1e-4)
    if use_bias:
        assert torch.allclose(lin.bias.grad, r2d.sum(0), atol=1e-4)

    # Eval mode returns stock output_layer untouched
    dummy.training = False
    assert GPTModel._head_call(dummy, lin) is lin


def test_head_call_bf16_fp32_mean_and_tp_gather_output(monkeypatch):
    """Verify fp32 mean reduction under bf16 and vocab all_gather when gather_output=True."""
    torch.manual_seed(9)
    s, b, d, v_local = 64, 2, 16, 12
    w_local = torch.randn(v_local, d, dtype=torch.bfloat16)
    w_peer = torch.randn(v_local, d, dtype=torch.bfloat16)
    w_full = torch.cat([w_local, w_peer], dim=0)

    class _GatheredShardLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(w_local.clone())
            self.sequence_parallel = False
            self.gather_output = True

        def forward(self, x, weight=None, runtime_gather_output=False):
            return torch.nn.functional.linear(x, w_full), None

    def _fake_all_gather(parts, tensor, group=None):
        parts[0].copy_(tensor)
        parts[1].copy_(torch.nn.functional.linear(mu_ref.to(w_peer.dtype), w_peer))

    monkeypatch.setattr(torch.distributed, 'is_available', lambda: True)
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, 'all_gather', _fake_all_gather)

    h = (torch.randn(s, b, d, dtype=torch.bfloat16) + 1.5).requires_grad_(True)
    mu_ref = h.detach().reshape(-1, d).float().mean(0)
    lin = _GatheredShardLinear()
    dummy = SimpleNamespace(
        training=True,
        config=SimpleNamespace(lm_head_hidden_detach=True, lm_head_intercept_decoupled=False),
        pg_collection=SimpleNamespace(tp='fake_tp_group'),
    )
    logits_dec, _ = GPTModel._head_call(dummy, lin)(h)
    logits_stock = torch.nn.functional.linear(h.detach(), w_full)
    assert logits_dec.shape == (s, b, 2 * v_local)
    assert torch.allclose(logits_dec.float(), logits_stock.float(), atol=5e-2, rtol=2e-2)


def test_link1_config_and_checkpoint_guards(monkeypatch):
    from megatron.training import checkpointing

    # Valid combinations
    _base_cfg(lm_head_hidden_detach=True)
    _base_cfg(lm_head_vocab_bias=True)
    _base_cfg(lm_head_vocab_bias=True, lm_head_intercept_decoupled=True)

    # Invalid combinations
    with pytest.raises(ValueError, match='lm_head_vocab_bias'):
        _base_cfg(lm_head_intercept_decoupled=True)
    with pytest.raises(ValueError, match='lm_head_vocab_bias'):
        _base_cfg(lm_head_hidden_detach=True, lm_head_vocab_bias=True)
    with pytest.raises(ValueError, match='lm_head_intercept_decoupled'):
        _base_cfg(lm_head_hidden_detach=True, lm_head_intercept_decoupled=True, lm_head_vocab_bias=True)

    # Symmetric checkpoint guard
    def _ns(**kw):
        base = dict(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            add_position_embedding=True,
            vocab_file=None,
            data_parallel_random_init=False,
            phase_transition_iterations=None,
            use_dist_ckpt=True,
            lm_head_intercept_decoupled=False,
            lm_head_hidden_detach=False,
            hadamard_embedding=False,
            hadamard_lm_head=False,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    monkeypatch.setattr(checkpointing, 'get_checkpoint_version', lambda: 3.0)
    monkeypatch.setattr(checkpointing, 'get_args', lambda: _ns(lm_head_hidden_detach=True))
    checkpointing.check_checkpoint_args(_ns(lm_head_hidden_detach=True))
    with pytest.raises(AssertionError, match='lm_head_hidden_detach'):
        checkpointing.check_checkpoint_args(_ns(lm_head_hidden_detach=False))
    with pytest.raises(AssertionError, match='lm_head_intercept_decoupled'):
        checkpointing.check_checkpoint_args(_ns(lm_head_hidden_detach=True, lm_head_intercept_decoupled=True))
