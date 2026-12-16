# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for standalone zero-Megatron-dependency examples/hadasmooth/hadasmooth_torch.py."""

import os
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

EXAMPLES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'examples', 'hadasmooth'))
if EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, EXAMPLES_DIR)

import hadasmooth_torch as ht
from megatron.core.transformer.hadamard import build_hadamard_matrix as megatron_build_hadamard

ALL_WIDTHS = [80, 768, 1024, 1280, 1536, 1920, 2048, 2560, 3584, 4096, 5120, 7168, 8192]


@pytest.mark.parametrize('width', ALL_WIDTHS)
def test_hadasmooth_torch_bit_identical_parity_with_megatron(width):
    H_ht = ht.build_hadamard_matrix(width, dtype=torch.float32)
    H_mg = megatron_build_hadamard(width, dtype=torch.float32)
    assert torch.equal(H_ht, H_mg), f'Bit-identical mismatch at width={width}'


@pytest.mark.parametrize('width', ALL_WIDTHS)
@pytest.mark.parametrize('transpose', [False, True])
def test_hadasmooth_torch_rotation_forward_backward_parity(width, transpose):
    torch.manual_seed(7)
    x = torch.randn(3, width, dtype=torch.float32, requires_grad=True)
    grad = torch.randn_like(x)
    rot = ht.HadamardRotation(width, dtype=torch.float32, transpose=transpose)
    y = rot(x)
    y.backward(grad)

    H = ht.build_hadamard_matrix(width, dtype=torch.float32)
    M = H.T if not transpose else H
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = x_ref @ M
    y_ref.backward(grad)

    assert torch.allclose(y, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('width', [768, 1280, 1920])
@pytest.mark.parametrize('tied', [False, True])
def test_apply_and_fold_hadasmooth_equivalence(width, tied):
    class _MiniLM(nn.Module):
        def __init__(self, d, v, is_tied):
            super().__init__()
            self.embed_tokens = nn.Embedding(v, d)
            self.pos = nn.Embedding(8, d)
            self.proj = nn.Linear(d, d, bias=False)
            self.lm_head = nn.Linear(d, v, bias=not is_tied)
            if is_tied:
                self.lm_head.weight = self.embed_tokens.weight

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, ids):
            pos_ids = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
            h = self.proj(self.embed_tokens(ids) + self.pos(pos_ids))
            return self.lm_head(h)

    torch.manual_seed(17)
    model = _MiniLM(width, 64, tied)
    ids = torch.randint(0, 64, (2, 6))

    ht.apply_hadasmooth(model)
    with torch.no_grad():
        logits_train = model(ids)

    ht.fold_hadasmooth(model)
    assert isinstance(model.lm_head, nn.Linear)
    assert isinstance(model.embed_tokens, nn.Embedding)
    if tied:
        assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr()

    with torch.no_grad():
        logits_folded = model(ids)

    assert torch.allclose(logits_train, logits_folded, atol=1e-4, rtol=1e-4)


def test_rowadam_o_d_equivariance():
    torch.manual_seed(23)
    d, v = 64, 16
    Q = ht.build_hadamard_matrix(d, dtype=torch.float32)
    W0 = torch.randn(v, d)
    h = torch.randn(8, d)
    y = torch.randint(0, v, (8,))

    p1 = nn.Parameter(W0.clone())
    opt1 = ht.RowAdam([p1], lr=1e-2, weight_decay=0.1)
    F.cross_entropy(F.linear(h, p1), y).backward()
    opt1.step()

    p2 = nn.Parameter((W0 @ Q).clone())
    opt2 = ht.RowAdam([p2], lr=1e-2, weight_decay=0.1)
    F.cross_entropy(F.linear(h @ Q, p2), y).backward()
    opt2.step()

    assert torch.allclose(p1 @ Q, p2, atol=1e-5, rtol=1e-5)
