# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the standalone PyTorch three-link reproduction (RowAdam O(d) equivariance,
HadaSmooth weight folding, detach_only gradients, and end-to-end smoke)."""

import importlib.util
import os

import torch

_REPRO_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'examples',
    'hadasmooth',
    'minimal_three_link_repro.py',
)
_SPEC = importlib.util.spec_from_file_location('minimal_three_link_repro', _REPRO_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_rowadam_exact_orthogonal_equivariance():
    """RowAdam satisfies W'_T == W_T @ Q.T for any orthogonal Q in O(d); AdamW breaks it."""
    torch.manual_seed(0)
    d, v, b = 16, 32, 24
    Q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    W0 = torch.randn(v, d, dtype=torch.float64)
    batches = [
        (torch.randn(b, d, dtype=torch.float64) + 1.5, torch.randint(0, v, (b,)))
        for _ in range(8)
    ]

    # Run RowAdam in original basis vs Q-rotated basis
    W_a = W0.clone().requires_grad_(True)
    W_b = (W0 @ Q.T).detach().clone().requires_grad_(True)
    opt_a = _MOD.RowAdam([W_a], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)
    opt_b = _MOD.RowAdam([W_b], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)

    for h, y in batches:
        opt_a.zero_grad()
        torch.nn.functional.cross_entropy(h @ W_a.T, y).backward()
        opt_a.step()

        opt_b.zero_grad()
        torch.nn.functional.cross_entropy((h @ Q.T) @ W_b.T, y).backward()
        opt_b.step()

    rowadam_err = (W_b.detach() - W_a.detach() @ Q.T).abs().max().item()
    assert rowadam_err < 1e-10, f'RowAdam broke O(d) equivariance: err={rowadam_err}'

    # Contrast with coordinate-wise AdamW: breaks O(d) equivariance cleanly
    W_c = W0.clone().requires_grad_(True)
    W_d = (W0 @ Q.T).detach().clone().requires_grad_(True)
    opt_c = torch.optim.AdamW([W_c], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)
    opt_d = torch.optim.AdamW([W_d], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)
    for h, y in batches:
        opt_c.zero_grad()
        torch.nn.functional.cross_entropy(h @ W_c.T, y).backward()
        opt_c.step()

        opt_d.zero_grad()
        torch.nn.functional.cross_entropy((h @ Q.T) @ W_d.T, y).backward()
        opt_d.step()

    adamw_err = (W_d.detach() - W_c.detach() @ Q.T).abs().max().item()
    assert adamw_err > 1e-3, f'Expected AdamW to break O(d) equivariance, got {adamw_err}'


def test_fold_hadasmooth_weight_exact_inference_equivalence():
    torch.manual_seed(1)
    d, v = 64, 48
    H = _MOD.get_hadamard_matrix(d, dtype=torch.float32)
    W = torch.randn(v, d)
    h = torch.randn(16, d)
    y_train = torch.nn.functional.linear(torch.nn.functional.linear(h, H), W)
    W_fold = _MOD.fold_hadasmooth_weight(W, H)
    y_infer = torch.nn.functional.linear(h, W_fold)
    assert torch.allclose(y_train, y_infer, atol=1e-5)


def test_three_link_demo_cpu_smoke():
    res = _MOD.run_three_link_demo(steps=30, batch_size=32, d=32, vocab=64, seed=0, device='cpu')
    assert set(res.keys()) == {
        'baseline',
        'detach_only',
        'rowadam_freeze_gamma',
        'hadasmooth',
        'hadasmooth_freeze_gamma',
    }
    for metrics in res.values():
        assert metrics['loss'] > 0.0 and metrics['res_top1_e'] > 0.0
