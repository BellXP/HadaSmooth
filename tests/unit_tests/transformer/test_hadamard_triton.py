# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CUDA unit tests for the fused fast_triton Hadamard kernel."""

import pytest
import torch

from megatron.core.transformer.hadamard import HadamardRotator
from megatron.core.transformer.hadamard_triton import TRITON_OK

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and TRITON_OK),
    reason='fast_triton tests require CUDA and triton >= 3.0',
)


@pytest.mark.parametrize('hidden_size', [80, 1280, 1920])
@pytest.mark.parametrize('dtype,atol', [(torch.float32, 1e-4), (torch.bfloat16, 2e-2)])
def test_fast_triton_matches_dense_forward_backward(hidden_size, dtype, atol):
    if hidden_size == 1920:
        with pytest.raises(ValueError, match='exactly one dense and one Sylvester'):
            HadamardRotator(hidden_size, dtype=dtype, impl='fast_triton')
        return

    torch.manual_seed(42)
    x = torch.randn(256, hidden_size, device='cuda', dtype=dtype)
    grad_out = torch.randn_like(x)

    rot_triton = HadamardRotator(hidden_size, dtype=dtype, impl='fast_triton').cuda()
    rot_dense = HadamardRotator(hidden_size, dtype=dtype, impl='dense').cuda()

    x1 = x.clone().requires_grad_(True)
    y1 = rot_triton(x1)
    assert torch.equal(y1.detach(), rot_triton(x).detach())
    y1.backward(grad_out)

    x2 = x.clone().requires_grad_(True)
    y2 = rot_dense(x2)
    y2.backward(grad_out)

    fwd_err = (y1.float() - y2.float()).abs().max().item()
    bwd_err = (x1.grad.float() - x2.grad.float()).abs().max().item()
    scale = max(1.0, float(y2.detach().float().abs().max()))
    bscale = max(1.0, float(x2.grad.float().abs().max()))
    assert fwd_err <= atol * scale, f'fwd_err={fwd_err} > {atol * scale}'
    assert bwd_err <= atol * bscale, f'bwd_err={bwd_err} > {atol * bscale}'
