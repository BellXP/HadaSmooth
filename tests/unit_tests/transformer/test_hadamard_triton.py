# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CUDA unit tests for the fused fast_triton Hadamard kernel."""

import pytest
import torch

from megatron.core.transformer.hadamard import HadamardRotator, hadamard_transform_plan
from megatron.core.transformer.hadamard_triton import TRITON_OK, split_plan_fast_triton

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and TRITON_OK),
    reason='fast_triton tests require CUDA and triton >= 3.0',
)


@pytest.mark.parametrize('hidden_size', [1024, 1920, 3584])
def test_split_plan_fast_triton_rejects_unsupported_plans(hidden_size):
    plan = hadamard_transform_plan(hidden_size)
    with pytest.raises(ValueError):
        split_plan_fast_triton(plan)


@pytest.mark.parametrize(
    'hidden_size',
    [80, 768, 1024, 1280, 1536, 1920, 2048, 2560, 3584, 4096, 5120, 7168, 8192],
)
@pytest.mark.parametrize('dtype,atol', [(torch.float32, 1e-4), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize('transpose', [False, True])
def test_fast_triton_matches_dense_forward_backward(hidden_size, dtype, atol, transpose):
    torch.manual_seed(42)
    x = torch.randn(32, hidden_size, device='cuda', dtype=dtype)
    grad_out = torch.randn_like(x)

    rot_triton = HadamardRotator(hidden_size, dtype=dtype, impl='fast_triton', transpose=transpose).cuda()
    rot_dense = HadamardRotator(hidden_size, dtype=dtype, impl='dense', transpose=transpose).cuda()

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
