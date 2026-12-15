# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Integration tests for HadaSmooth (--hadamard-lm-head), --hadamard-embedding,
MTP head input rotation, checkpoint basis guards, and --freeze-final-layernorm."""

import argparse
from types import SimpleNamespace

import pytest
import torch

from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.transformer.hadamard import HadamardRotator, build_hadamard_matrix
from megatron.core.transformer.multi_token_prediction import process_mtp_loss
from megatron.core.transformer.transformer_config import TransformerConfig


def _base_config_kwargs(hidden_size=1280):
    return dict(
        num_layers=2,
        hidden_size=hidden_size,
        num_attention_heads=16,
        use_cpu_initialization=True,
    )


def test_hadamard_config_defaults_and_validation():
    cfg = TransformerConfig(**_base_config_kwargs(1280))
    assert cfg.hadamard_embedding is False
    assert cfg.hadamard_lm_head is False
    assert cfg.hadamard_transform_impl == 'dense'

    for impl in ('dense', 'fast', 'fast_triton'):
        c = TransformerConfig(
            **_base_config_kwargs(1280),
            hadamard_lm_head=True,
            hadamard_transform_impl=impl,
        )
        assert c.hadamard_lm_head is True
        assert c.hadamard_transform_impl == impl

    with pytest.raises(ValueError, match='hadamard_transform_impl'):
        TransformerConfig(**_base_config_kwargs(1280), hadamard_transform_impl='invalid')

    with pytest.raises(ValueError, match='supported hidden_size'):
        TransformerConfig(**_base_config_kwargs(1279), hadamard_lm_head=True)

    with pytest.raises(ValueError, match='exactly one dense and one Sylvester'):
        TransformerConfig(
            **_base_config_kwargs(1024),
            hadamard_lm_head=True,
            hadamard_transform_impl='fast_triton',
        )


def test_hadamard_cli_flags_and_freeze_final_layernorm_cli():
    from megatron.training.arguments import _add_network_size_args

    parser = argparse.ArgumentParser()
    _add_network_size_args(parser)

    defaults = parser.parse_args([])
    assert defaults.hadamard_embedding is False
    assert defaults.hadamard_lm_head is False
    assert defaults.hadamard_transform_impl == 'dense'
    assert defaults.freeze_final_layernorm is False

    parsed = parser.parse_args([
        '--hadamard-lm-head',
        '--hadamard-embedding',
        '--hadamard-transform-impl', 'fast_triton',
        '--freeze-final-layernorm',
    ])
    assert parsed.hadamard_lm_head is True
    assert parsed.hadamard_embedding is True
    assert parsed.hadamard_transform_impl == 'fast_triton'
    assert parsed.freeze_final_layernorm is True


def test_non_gpt_language_module_rejects_hadamard_lm_head():
    class _DummyLM(LanguageModule):
        pass

    cfg = TransformerConfig(**_base_config_kwargs(64), hadamard_lm_head=True)
    with pytest.raises(NotImplementedError, match='GPTModel'):
        _DummyLM(config=cfg)


@pytest.mark.parametrize('impl', ['dense', 'fast'])
def test_hadasmooth_inference_weight_folding_equivalence(impl):
    """HadaSmooth is an exact reparameterisation: (h @ H.T) @ W.T == h @ (W @ H).T."""
    torch.manual_seed(0)
    d, v = 1280, 64
    h = torch.randn(4, 3, d, dtype=torch.float32)
    W = torch.randn(v, d, dtype=torch.float32)

    rot = HadamardRotator(d, dtype=torch.float32, impl=impl)
    logits_rot = torch.nn.functional.linear(rot(h), W)

    H = build_hadamard_matrix(d, dtype=torch.float32)
    W_folded = W @ H
    logits_folded = torch.nn.functional.linear(h, W_folded)
    assert torch.allclose(logits_rot, logits_folded, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('impl', ['dense', 'fast'])
def test_process_mtp_loss_applies_head_input_transform(impl):
    torch.manual_seed(7)
    s, b, d, v = 6, 2, 80, 32
    rot = HadamardRotator(d, dtype=torch.float32, impl=impl)
    W = torch.randn(v, d, dtype=torch.float32)
    hidden = torch.randn(2 * s, b, d, dtype=torch.float32)
    labels = torch.randint(0, v, (b, s))
    loss_mask = torch.ones(b, s)

    seen_inputs = []

    def _out_layer(x, weight=None, runtime_gather_output=False):
        seen_inputs.append(x.detach().clone())
        return torch.nn.functional.linear(x, W), None

    def _ce_loss(lbl, logits):
        # logits: [s, b, v], lbl: [b, s]
        return torch.nn.functional.cross_entropy(
            logits.transpose(0, 1).reshape(-1, v), lbl.reshape(-1), reduction='none'
        ).view(b, s)

    cfg = SimpleNamespace(
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.3,
        calculate_per_token_loss=False,
    )
    out_main = process_mtp_loss(
        hidden_states=hidden,
        labels=labels,
        loss_mask=loss_mask,
        output_layer=_out_layer,
        output_weight=None,
        runtime_gather_output=False,
        is_training=False,
        compute_language_model_loss=_ce_loss,
        config=cfg,
        head_input_transform=rot,
    )
    assert torch.equal(out_main, hidden[:s])
    assert len(seen_inputs) == 1
    expected_rot = rot(hidden[s:])
    assert torch.allclose(seen_inputs[0], expected_rot, atol=1e-6)


def test_checkpoint_args_asymmetric_hadamard_guard(monkeypatch):
    from megatron.training import checkpointing

    def _ns(**kw):
        base = dict(
            num_layers=2,
            hidden_size=1280,
            num_attention_heads=16,
            add_position_embedding=True,
            vocab_file=None,
            data_parallel_random_init=False,
            phase_transition_iterations=None,
            use_dist_ckpt=True,
            hadamard_embedding=False,
            hadamard_lm_head=False,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    monkeypatch.setattr(checkpointing, 'get_checkpoint_version', lambda: 3.0)

    # Plain ckpt -> HadaSmooth run: allowed (fresh basis change).
    monkeypatch.setattr(checkpointing, 'get_args', lambda: _ns(hadamard_lm_head=True))
    checkpointing.check_checkpoint_args(_ns(hadamard_lm_head=False))

    # HadaSmooth ckpt -> HadaSmooth run: allowed.
    checkpointing.check_checkpoint_args(_ns(hadamard_lm_head=True))

    # HadaSmooth ckpt -> plain run: MUST fail loudly.
    monkeypatch.setattr(checkpointing, 'get_args', lambda: _ns(hadamard_lm_head=False))
    with pytest.raises(AssertionError, match='hadamard_lm_head'):
        checkpointing.check_checkpoint_args(_ns(hadamard_lm_head=True))

    with pytest.raises(AssertionError, match='hadamard_embedding'):
        checkpointing.check_checkpoint_args(_ns(hadamard_embedding=True))


def test_freeze_final_layernorm_helpers_preserve_gamma_bitwise():
    from megatron.training import training as tr

    class _ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = torch.nn.Module()
            self.decoder.final_layernorm = torch.nn.RMSNorm(16)
            self.proj = torch.nn.Linear(16, 16, bias=False)

        def forward(self, x):
            return self.proj(self.decoder.final_layernorm(x))

    tr._FROZEN_PARAM_SNAPSHOTS.clear()
    tr._FROZEN_PARAM_HOOK_HANDLES.clear()

    m = _ToyModel()
    init_gamma = m.decoder.final_layernorm.weight.detach().clone()
    opt = torch.optim.AdamW([
        {'params': [m.decoder.final_layernorm.weight], 'lr': 1e-2, 'max_lr': 1e-2, 'min_lr': 1e-3, 'wd_mult': 1.0},
        {'params': [m.proj.weight], 'lr': 1e-2, 'max_lr': 1e-2, 'min_lr': 1e-3, 'wd_mult': 1.0},
    ])

    tr._finalize_frozen_final_layernorm([m], opt)
    assert opt.param_groups[0]['lr'] == 0.0
    assert opt.param_groups[0]['wd_mult'] == 0.0
    assert opt.param_groups[1]['lr'] == 1e-2

    # Simulate an external overwrite (e.g. overlap_param_gather); forward hook must restore gamma.
    with torch.no_grad():
        m.decoder.final_layernorm.weight.fill_(7.0)
    x = torch.randn(4, 16)
    loss = m(x).pow(2).mean()
    assert torch.equal(m.decoder.final_layernorm.weight, init_gamma)
    loss.backward()
    tr._zero_frozen_param_grads('freeze_final_layernorm')
    assert float(m.decoder.final_layernorm.weight.grad.abs().max()) == 0.0
    opt.step()
    tr._apply_param_freeze_guards(opt, 'freeze_final_layernorm')
    assert torch.equal(m.decoder.final_layernorm.weight, init_gamma)
