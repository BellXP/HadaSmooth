# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the 3-D -> 2-D GEMM fix in LinearWithFrozenWeight.backward."""

import pytest
import torch

from megatron.core.tensor_parallel.layers import LinearWithFrozenWeight


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_linear_with_frozen_weight_3d_matches_2d(dtype):
    torch.manual_seed(0)
    s, b, h, v = 8, 2, 32, 64
    w = torch.randn(v, h, dtype=dtype, requires_grad=False)
    x3 = torch.randn(s, b, h, dtype=dtype, requires_grad=True)
    go3 = torch.randn(s, b, v, dtype=dtype)

    y3 = LinearWithFrozenWeight.apply(x3, w, None, False, None)
    y3.backward(go3)

    x2 = x3.detach().reshape(s * b, h).clone().requires_grad_(True)
    y2 = LinearWithFrozenWeight.apply(x2, w, None, False, None)
    y2.backward(go3.reshape(s * b, v))

    assert torch.allclose(y3.reshape(s * b, v), y2, atol=1e-5, rtol=1e-5)
    assert torch.equal(x3.grad.reshape(s * b, h), x2.grad)
    assert w.grad is None
