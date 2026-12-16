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

    # Pure Sylvester / multi-Paley / large-dense widths are accepted by TransformerConfig
    # and auto-fallback cleanly inside HadamardRotator when fast_triton does not apply.
    for w in (1024, 1920, 3584):
        c = TransformerConfig(
            **_base_config_kwargs(w),
            hadamard_lm_head=True,
            hadamard_transform_impl='fast_triton',
        )
        assert c.hadamard_transform_impl == 'fast_triton'


@pytest.mark.parametrize(
    'hidden_size,expected_impl',
    [
        (80, 'fast_triton'),
        (768, 'fast_triton'),
        (1024, 'fast'),
        (1280, 'fast_triton'),
        (1536, 'fast_triton'),
        (1920, 'fast'),
        (2048, 'fast'),
        (2560, 'fast_triton'),
        (3584, 'fast'),
        (4096, 'fast'),
        (5120, 'fast_triton'),
        (7168, 'fast'),
        (8192, 'fast'),
    ],
)
def test_fast_triton_auto_fallback_across_widths(hidden_size, expected_impl):
    from megatron.core.transformer.hadamard_triton import TRITON_OK

    if not TRITON_OK:
        pytest.skip('fast_triton requires triton >= 3.0')

    rot = HadamardRotator(hidden_size, dtype=torch.float32, impl='fast_triton')
    assert rot.requested_impl == 'fast_triton'
    assert rot.impl == expected_impl

    torch.manual_seed(3)
    x = torch.randn(4, hidden_size, dtype=torch.float32)
    if expected_impl == 'fast':
        H = build_hadamard_matrix(hidden_size, dtype=torch.float32)
        assert torch.allclose(rot(x), x @ H.T, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('hidden_size', [768, 1280, 1920])
@pytest.mark.parametrize('impl', ['dense', 'fast', 'fast_triton'])
def test_symmetric_dual_hadamard_tying_single_matrix_folding(monkeypatch, hidden_size, impl):
    """Verify Symmetric Dual-Hadamard Tying folds into a single W_deploy = W @ H with pos-emb."""
    from megatron.core import tensor_parallel
    from megatron.core.models.common.embeddings import language_model_embedding as lme_mod
    from megatron.core.transformer.hadamard_triton import TRITON_OK

    if impl == 'fast_triton':
        if not (torch.cuda.is_available() and TRITON_OK):
            pytest.skip('fast_triton CUDA execution requires CUDA and triton >= 3.0')

    H = build_hadamard_matrix(hidden_size, dtype=torch.float32)
    assert not torch.allclose(H, H.T, atol=1e-3), f'Expected non-symmetric Paley-I at d={hidden_size}'

    class _DummyVocabEmb(torch.nn.Module):
        def __init__(self, num_embeddings, embedding_dim, init_method=None, reduce_scatter_embeddings=False, config=None, tp_group=None):
            super().__init__()
            self.emb = torch.nn.Embedding(num_embeddings, embedding_dim)

        @property
        def weight(self):
            return self.emb.weight

        def forward(self, input_ids):
            return self.emb(input_ids)

    monkeypatch.setattr(lme_mod, 'get_tensor_model_parallel_group_if_none', lambda g: None)
    monkeypatch.setattr(tensor_parallel, 'VocabParallelEmbedding', _DummyVocabEmb)

    torch.manual_seed(11)
    vocab_size, seq_len, batch_size = 64, 5, 2
    cfg = TransformerConfig(
        num_layers=2,
        hidden_size=hidden_size,
        num_attention_heads=16,
        params_dtype=torch.float32,
        hidden_dropout=0.0,
        use_cpu_initialization=True,
        hadamard_embedding=True,
        hadamard_lm_head=True,
        hadamard_transform_impl=impl,
        embedding_init_method=lambda w: torch.nn.init.normal_(w, std=0.02),
    )
    emb_mod = lme_mod.LanguageModelEmbedding(
        config=cfg,
        vocab_size=vocab_size,
        max_sequence_length=seq_len,
        position_embedding_type='learned_absolute',
    )
    assert emb_mod.hadamard_rotator.transpose is True
    head_rot = HadamardRotator(hidden_size, dtype=torch.float32, impl=impl, transpose=False)

    dev = torch.device('cuda' if impl == 'fast_triton' else 'cpu')
    emb_mod = emb_mod.to(dev)
    head_rot = head_rot.to(dev)
    trunk = torch.nn.Linear(hidden_size, hidden_size, bias=False, device=dev, dtype=torch.float32)

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=dev)
    position_ids = torch.arange(seq_len, device=dev).unsqueeze(0).expand(batch_size, -1)

    # Training forward: (W[ids] @ H + pos) -> trunk -> (h @ H.T) @ W.T
    W = emb_mod.word_embeddings.weight.detach().clone()
    x_train = emb_mod(input_ids, position_ids)  # [s, b, h]
    h_train = trunk(x_train)
    logits_train = torch.nn.functional.linear(head_rot(h_train), W)

    # Folded deployment: single matrix W_deploy = W @ H for both embedding lookup and LM head
    W_deploy = W @ H.to(dev)
    pos = emb_mod.position_embeddings(position_ids)
    x_deploy = (torch.nn.functional.embedding(input_ids, W_deploy) + pos).transpose(0, 1).contiguous()
    h_deploy = trunk(x_deploy)
    logits_deploy = torch.nn.functional.linear(h_deploy, W_deploy)

    assert torch.allclose(x_train, x_deploy, atol=1e-4, rtol=1e-4)
    assert torch.allclose(logits_train, logits_deploy, atol=1e-4, rtol=1e-4)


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
