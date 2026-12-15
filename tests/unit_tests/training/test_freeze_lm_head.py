# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for --freeze-lm-head {none,init,random} (F1/F2 frozen-head probes)."""

from types import SimpleNamespace

import pytest
import torch

from megatron.training import training as tr


class _ToyLM(torch.nn.Module):
    def __init__(self, d=16, v=32):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.final_layernorm = torch.nn.RMSNorm(d)
        self.trunk = torch.nn.Linear(d, d, bias=False)
        self.output_layer = torch.nn.Linear(d, v, bias=False)

    def forward(self, x):
        return self.output_layer(self.decoder.final_layernorm(self.trunk(x)))


def test_freeze_lm_head_none_is_noop():
    m = _ToyLM()
    w0 = m.output_layer.weight.detach().clone()
    sha = tr._setup_frozen_lm_head([m], SimpleNamespace(freeze_lm_head='none'))
    assert sha == {}
    assert m.output_layer.weight.requires_grad is True
    assert torch.equal(m.output_layer.weight, w0)


def test_freeze_lm_head_random_isolated_rng_and_bitwise_preservation():
    tr._FROZEN_PARAM_SNAPSHOTS.clear()
    tr._FROZEN_LM_HEAD_INIT_SHA256.clear()

    m = _ToyLM(d=16, v=32)
    with torch.no_grad():
        m.decoder.final_layernorm.weight.fill_(3.0)

    rng_before = torch.get_rng_state()
    args = SimpleNamespace(freeze_lm_head='random', seed=42, iteration=0, load=None)
    sha = tr._setup_frozen_lm_head([m], args)
    assert torch.equal(torch.get_rng_state(), rng_before)

    assert set(sha.keys()) == {'output_layer.weight', 'decoder.final_layernorm.weight'}
    assert m.output_layer.weight.requires_grad is False
    assert m.decoder.final_layernorm.weight.requires_grad is False
    assert m.trunk.weight.requires_grad is True
    assert torch.all(m.decoder.final_layernorm.weight == 1.0)

    # Bitwise match against dedicated CPU generator
    gen = torch.Generator(device='cpu').manual_seed(42)
    ref_w = torch.empty(32, 16, dtype=torch.float32).normal_(0.0, std=(1.0 / 16) ** 0.5, generator=gen)
    assert torch.equal(m.output_layer.weight, ref_w)

    # Only trainable params enter optimizer; 5 AdamW steps leave frozen params bitwise identical
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    tr._finalize_frozen_lm_head([m], opt, args, None)
    for _ in range(5):
        opt.zero_grad()
        loss = m(torch.randn(4, 16)).pow(2).mean()
        loss.backward()
        opt.step()
    assert torch.equal(m.output_layer.weight, ref_w)
    assert torch.all(m.decoder.final_layernorm.weight == 1.0)

    # Resume check fails if head weights differ from frozen init sha256
    with torch.no_grad():
        m.output_layer.weight[0, 0] += 1.0
    with pytest.raises(RuntimeError, match='output_layer.weight'):
        tr._assert_frozen_lm_head_unchanged([m], '/fake/ckpt')


def test_freeze_lm_head_init_collective_safe_on_non_post_process_stage(tmp_path, monkeypatch):
    """Under PP>1/VPP>1, non-post-process chunks have no head keys yet still participate
    in a single dist_checkpointing.load({}, ...) collective call without asserting."""
    from megatron.core import dist_checkpointing

    class _NonPostChunk(torch.nn.Module):
        post_process = False

        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Linear(8, 8, bias=False)

        def sharded_state_dict(self):
            return {'trunk.weight': self.trunk.weight}

    calls = []

    def _fake_load(sharded_sd, ckpt_dir, **kwargs):
        calls.append((dict(sharded_sd), ckpt_dir))
        return {}

    monkeypatch.setattr(dist_checkpointing, 'load', _fake_load)
    args = SimpleNamespace(freeze_lm_head='init', lm_head_init_checkpoint=str(tmp_path))
    sha = tr._init_frozen_lm_head([_NonPostChunk()], args)
    assert sha == {}
    assert len(calls) == 1 and calls[0][0] == {}
