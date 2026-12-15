# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the read-only online LM-head gradient decomposition monitor."""

import hashlib
import os

import numpy as np
import pytest
import torch

from megatron.core.models.common.language_module.lm_head_grad_monitor import (
    LMHeadGradMonitorHelper,
    head_basis_dense,
    record_lm_head_grad_monitor,
    residual_directions,
)
from megatron.core.transformer.hadamard import HadamardRotator


def _reset_helper():
    LMHeadGradMonitorHelper.clean_tracker()
    LMHeadGradMonitorHelper._COUNTS_CACHE.clear()
    LMHeadGradMonitorHelper.set_step(None, 1, 0)


def test_grad_monitor_autograd_identities_and_hadamard_split():
    _reset_helper()
    torch.manual_seed(11)
    s, b, d, v = 12, 3, 64, 48
    h_res = torch.randn(s, b, d, dtype=torch.float32)
    h_res[:, :, 7] += 4.0  # inject a strong residual-basis single-channel component
    rot = HadamardRotator(d, dtype=torch.float32, impl='fast')
    h_head = rot(h_res).detach().requires_grad_(True)
    W = torch.randn(v, d, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, v, (b, s))
    loss_mask = (torch.rand(b, s) > 0.2).float()
    loss_mask[0, 0] = 1.0

    # Autograd reference for mean CE over valid tokens
    logits = torch.nn.functional.linear(h_head, W)  # [s, b, v]
    ce = torch.nn.functional.cross_entropy(
        logits.transpose(0, 1).reshape(-1, v), labels.reshape(-1), reduction='none'
    ).view(b, s)
    loss = (ce * loss_mask).sum() / loss_mask.sum()
    loss.backward()
    G_ref = W.grad.detach()
    g_h_ref = (h_head.grad.detach() * loss_mask.transpose(0, 1)[:, :, None]).sum(dim=(0, 1))

    counts = torch.zeros(v, dtype=torch.int64)
    counts[:8] = 0
    counts[8:16] = 3
    counts[16:28] = 50
    counts[28:38] = 500
    counts[38:] = 5000

    H = head_basis_dense(rot, logits.device)
    V_x = residual_directions(d, logits.device, k=4)
    rng_before = torch.get_rng_state()
    rec = record_lm_head_grad_monitor(
        logits.detach(),
        labels,
        loss_mask,
        h_head.detach(),
        W.detach(),
        tp_group=None,
        full_vocab_size=v,
        counts=counts,
        dense_H=H,
        V_x=V_x,
    )
    assert torch.equal(torch.get_rng_state(), rng_before)

    # Exact identities
    assert abs(rec['push u check']) < 1e-6
    assert abs(rec['gemm u check']) < 1e-6
    assert abs(rec['push u hb'] - rec['push u rb']) < 1e-5
    assert abs(rec['push u hb'] - (rec['push pos u'] + rec['push neg u'])) < 1e-5
    assert abs(rec['push u per token'] - rec['push u hb']) < 1e-5
    assert abs(rec['nll'] - float(loss.item())) < 1e-5
    assert abs(rec['u sum A']) < 1e-5
    assert abs(rec['u sum B']) < 1e-5

    # Direct comparison against autograd G_ref along u
    m = loss_mask.transpose(0, 1).reshape(-1)
    h_flat = h_head.detach().reshape(-1, d)
    mu = (m[:, None] * h_flat).sum(0) / m.sum()
    u = mu / mu.norm()
    assert abs(rec['|mu|'] - float(mu.norm())) < 1e-5
    assert abs(rec['|g|'] - float(g_h_ref.norm())) < 1e-4
    # Basis split: residual basis has concentrated channel 7, head basis is spread by H
    assert rec['mu top1 share rb'] > 3.0 * rec['mu top1 share hb']
    assert rec['mu top1 idx rb'] == 7.0
    # Group decomposition check on g0
    g0 = counts == 0
    assert abs((G_ref[g0] @ u).mean().item() - (rec['u A mean g0'] + rec['u B mean g0'])) < 1e-5


def test_grad_monitor_step_gate_and_counts_sha1(tmp_path):
    _reset_helper()
    LMHeadGradMonitorHelper.set_step(50, interval=50, max_microbatches=2)
    assert LMHeadGradMonitorHelper.is_active() is True
    LMHeadGradMonitorHelper.note_microbatch()
    assert LMHeadGradMonitorHelper.is_active() is True
    LMHeadGradMonitorHelper.note_microbatch()
    assert LMHeadGradMonitorHelper.is_active() is False
    assert LMHeadGradMonitorHelper.num_taken() == 2

    LMHeadGradMonitorHelper.set_step(51, interval=50, max_microbatches=2)
    assert LMHeadGradMonitorHelper.is_active() is False

    # Counts file without sha1 pin (default None) and with explicit sha1 pin
    arr = np.arange(32, dtype=np.int64)
    npy_path = os.path.join(tmp_path, 'counts.npy')
    np.save(npy_path, arr)
    sha1 = hashlib.sha1(open(npy_path, 'rb').read()).hexdigest()

    t1 = LMHeadGradMonitorHelper.load_counts(npy_path, None, 32)
    assert torch.equal(t1, torch.from_numpy(arr))
    t2 = LMHeadGradMonitorHelper.load_counts(npy_path, sha1, 32)
    assert torch.equal(t2, torch.from_numpy(arr))
    with pytest.raises(ValueError, match='sha1'):
        LMHeadGradMonitorHelper.load_counts(npy_path, '0' * 40, 32)
