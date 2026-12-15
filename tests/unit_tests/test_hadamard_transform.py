# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU-only unit tests for the optional parameter-free Hadamard rotations.

The ``--hadamard-embedding`` / ``--hadamard-lm-head`` options rotate hidden states
with a fixed, normalized Hadamard matrix ``H`` (entries ``+-1/sqrt(n)``,
``H @ H.T == I``).  These tests cover the building blocks in
``megatron.core.transformer.hadamard``:

* ``hadamard_order_supported`` / ``hadamard_transform_plan`` / ``build_hadamard_matrix``:
  order support matrix, the factorized Kronecker plan (``H = A_0 (x) ... (x) A_k``),
  orthonormality, ``+-1/sqrt(n)`` entries, dtype handling and error behavior.
* ``HadamardRotator`` with ``impl='fast'`` (FWHT butterflies + tiny GEMMs) and
  ``impl='dense'`` (one ``n x n`` GEMM): forward ``y = x @ H.T`` along the last
  dimension, the exact adjoint backward ``dx = dy @ H``, dtype/device preservation,
  non-contiguous inputs, fast-vs-dense equivalence (forward + backward),
  ``gradcheck`` on the custom butterfly autograd path, mixed-precision tolerance and
  the empty (checkpoint-neutral) ``state_dict`` / non-persistent buffers.

Everything here is pure ``torch`` on CPU: no distributed or CUDA setup is needed.
"""

import math

import pytest
import torch

from megatron.core.transformer.hadamard import (
    HadamardRotator,
    build_hadamard_matrix,
    hadamard_order_supported,
    hadamard_transform_plan,
)

# Orders (``hidden_size`` values) with a closed-form construction.  1024/1280/1920
# are the hidden sizes used by the training recipes in this repo; 32/256 pin down the
# documented "any power of two" Sylvester construction.
SUPPORTED_ORDERS = [1, 2, 4, 8, 12, 16, 32, 64, 80, 240, 256, 480, 1024, 1280, 1920]

# Orders for which no Hadamard matrix can exist at all: odd orders > 1 and
# n % 4 == 2 for n > 2.  (1279 = 4 * 319 + 3 is odd.)
UNSUPPORTED_ORDERS = [3, 5, 6, 7, 10, 14, 1279]

# The hidden size used by the GPT training path; reused by the rotator tests.
HIDDEN_SIZE = 1280

# Factorized plans used by impl='fast': H is the Kronecker product of these atoms.
EXPECTED_PLANS = {
    1: (),
    2: (('sylvester', 2),),
    12: (('dense', 12),),
    80: (('dense', 20), ('sylvester', 4)),
    1024: (('sylvester', 1024),),
    1280: (('dense', 20), ('sylvester', 64)),
    1920: (('dense', 12), ('dense', 20), ('sylvester', 8)),
}

_MATRIX_CACHE = {}
_ROTATOR_CACHE = {}


def _get_matrix(n, dtype=torch.float32):
    """Build (and cache) a verified normalized Hadamard matrix.

    Several parametrized tests would otherwise rebuild the larger matrices
    (up to 1920 x 1920) repeatedly.  ``build_hadamard_matrix`` returns a fresh tensor
    owned by the caller, so caching it here is safe for these read-only tests.
    """
    key = (int(n), dtype)
    if key not in _MATRIX_CACHE:
        _MATRIX_CACHE[key] = build_hadamard_matrix(n, dtype=dtype, verify=True)
    return _MATRIX_CACHE[key]


def _get_rotator(n, impl='fast', dtype=None):
    key = (int(n), impl, dtype)
    if key not in _ROTATOR_CACHE:
        _ROTATOR_CACHE[key] = HadamardRotator(n, dtype=dtype, impl=impl)
    return _ROTATOR_CACHE[key]


@pytest.fixture(scope="module")
def hadamard_1280():
    return _get_matrix(HIDDEN_SIZE)


#############################
# Support matrix / building #
#############################


@pytest.mark.parametrize("n", SUPPORTED_ORDERS)
def test_hadamard_order_supported(n):
    assert hadamard_order_supported(n) is True
    # Querying support must be side-effect free and stable.
    assert hadamard_order_supported(n) is True


@pytest.mark.parametrize("n", UNSUPPORTED_ORDERS)
def test_hadamard_order_unsupported(n):
    assert hadamard_order_supported(n) is False


@pytest.mark.parametrize("n", UNSUPPORTED_ORDERS)
def test_unsupported_order_raises_value_error(n):
    # ``verify`` must not matter: unsupported orders are rejected up front.
    with pytest.raises(ValueError):
        build_hadamard_matrix(n, verify=True)
    with pytest.raises(ValueError):
        build_hadamard_matrix(n, verify=False)
    with pytest.raises(ValueError):
        hadamard_transform_plan(n)


@pytest.mark.parametrize("n", [0, -1, -8])
def test_non_positive_orders_unsupported(n):
    assert hadamard_order_supported(n) is False
    with pytest.raises(ValueError):
        build_hadamard_matrix(n)
    with pytest.raises(ValueError):
        hadamard_transform_plan(n)


@pytest.mark.parametrize("n", SUPPORTED_ORDERS)
def test_build_shape_and_orthonormality(n):
    H = _get_matrix(n)
    assert tuple(H.shape) == (n, n)
    assert H.dtype == torch.float32
    identity = torch.eye(n, dtype=H.dtype)
    # fp32 accumulation error for the largest supported order (1920) is ~5e-6.
    torch.testing.assert_close(H @ H.t(), identity, rtol=0.0, atol=1e-5)
    torch.testing.assert_close(H.t() @ H, identity, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("n", SUPPORTED_ORDERS)
def test_build_entries_are_plus_minus_one_over_sqrt_n(n):
    H = _get_matrix(n)
    expected_abs = 1.0 / math.sqrt(n)
    flat = H.reshape(-1)
    if flat.numel() <= 65536:
        sample = flat
    else:
        # Deterministic sample covering the whole matrix plus complete edge rows/cols.
        generator = torch.Generator().manual_seed(1234)
        indices = torch.randint(0, flat.numel(), (65536,), generator=generator)
        sample = torch.cat([flat[indices], H[:32].reshape(-1), H[:, :32].reshape(-1)])
    torch.testing.assert_close(
        sample.abs(), torch.full_like(sample, expected_abs), rtol=1e-6, atol=0.0
    )
    # Every sampled entry is either exactly +1/sqrt(n) or -1/sqrt(n).
    signs = torch.sign(sample)
    assert torch.all((signs == 1.0) | (signs == -1.0))


@pytest.mark.parametrize("n", [2, 16, 1280])
def test_verify_flag_does_not_change_result(n):
    verified = _get_matrix(n)
    unverified = build_hadamard_matrix(n, verify=False)
    torch.testing.assert_close(unverified, verified, rtol=0.0, atol=0.0)


def test_build_dtype_parameter():
    H64 = build_hadamard_matrix(16, dtype=torch.float64)
    assert H64.dtype == torch.float64
    torch.testing.assert_close(H64, _get_matrix(16).double(), rtol=0.0, atol=0.0)
    assert build_hadamard_matrix(8, dtype=torch.float32).dtype == torch.float32


def test_build_returns_independent_tensors():
    """The dense reference must be safe to mutate without corrupting internal caches."""
    H_a = build_hadamard_matrix(12)
    H_b = build_hadamard_matrix(12)
    assert H_a.data_ptr() != H_b.data_ptr()
    H_a.zero_()
    torch.testing.assert_close(H_b, _get_matrix(12), rtol=0.0, atol=0.0)


#########################
# Factorized plan (fast) #
#########################


@pytest.mark.parametrize("n,expected_plan", list(EXPECTED_PLANS.items()))
def test_hadamard_transform_plan_contents(n, expected_plan):
    plan = hadamard_transform_plan(n)
    assert plan == expected_plan
    order_product = 1
    for kind, order in plan:
        assert kind in ('sylvester', 'dense')
        assert order > 1
        if kind == 'sylvester':
            # Sylvester atoms are powers of two (applied as FWHT butterflies).
            assert order & (order - 1) == 0
        else:
            # Dense atoms are Paley type I matrices, order q + 1 with q mod 4 == 3.
            assert order % 4 == 0 and order > 4
        order_product *= order
    assert order_product == n
    assert hadamard_order_supported(n) is True


@pytest.mark.parametrize("n", [3, 5, 6, 7, 10, 14, 1279])
def test_hadamard_transform_plan_unsupported_raises_value_error(n):
    with pytest.raises(ValueError):
        hadamard_transform_plan(n)


##################################
# HadamardRotator: module/state  #
##################################


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_state_dict_empty_and_buffers_nonpersistent(impl):
    """Both implementations are checkpoint-neutral; only buffer names/shapes differ."""
    for n in SUPPORTED_ORDERS:
        rotator = HadamardRotator(n, impl=impl)
        assert len(list(rotator.parameters())) == 0
        assert dict(rotator.state_dict()) == {}

        buffer_names = set(dict(rotator.named_buffers()))
        assert buffer_names <= set(rotator._non_persistent_buffers_set)

        plan = hadamard_transform_plan(n)
        if impl == 'dense':
            assert buffer_names == {'hadamard'}
            assert tuple(rotator.hadamard.shape) == (n, n)
            torch.testing.assert_close(rotator.hadamard, _get_matrix(n), rtol=0.0, atol=0.0)
        else:
            expected_names = {
                f'dense_atom_{idx}'
                for idx, (kind, _order) in enumerate(plan)
                if kind == 'dense'
            }
            assert buffer_names == expected_names
            for name in expected_names:
                atom_order = plan[int(name.rsplit('_', 1)[1])][1]
                torch.testing.assert_close(
                    getattr(rotator, name), _get_matrix(atom_order), rtol=0.0, atol=0.0
                )


@pytest.mark.parametrize("n", [1, 2, 1024, 2048])
def test_fast_power_of_two_rotator_has_no_buffers(n):
    """Pure-FWHT fast rotators need no matrix at all."""
    rotator = HadamardRotator(n, impl='fast')
    assert dict(rotator.named_buffers()) == {}
    assert dict(rotator.state_dict()) == {}


def test_rotator_order_one_is_identity():
    x = torch.randn(2, 1)
    for impl in ('fast', 'dense'):
        torch.testing.assert_close(_get_rotator(1, impl)(x), x, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_extra_repr_reports_impl(impl):
    rotator = HadamardRotator(80, impl=impl)
    assert f"impl={impl}" in repr(rotator)
    assert f"hidden_size=80" in repr(rotator)


def test_rotator_rejects_non_float_dtype():
    """Integer dtypes would silently round 1/sqrt(n) to zero."""
    with pytest.raises(ValueError, match='floating-point dtype'):
        HadamardRotator(64, dtype=torch.int32)
    with pytest.raises(ValueError, match='floating-point dtype'):
        build_hadamard_matrix(64, dtype=torch.int64)


def test_hadamard_construction_rejects_meta_default_device():
    """Meta-device init is refused explicitly (computed non-persistent buffers)."""
    with torch.device('meta'):
        with pytest.raises(NotImplementedError, match='meta-device initialization'):
            HadamardRotator(64)
        with pytest.raises(NotImplementedError, match='meta-device initialization'):
            build_hadamard_matrix(64)
    # Outside the meta context construction still works (no cache poisoning).
    assert build_hadamard_matrix(64, verify=True).shape == (64, 64)
    assert HadamardRotator(64).transform_plan == (('sylvester', 64),)


def test_rotator_extra_repr_reports_impl_placeholder():
    """Sanity: plan is exposed for introspection (fast path)."""
    rotator = HadamardRotator(1280)
    assert rotator.transform_plan == (('dense', 20), ('sylvester', 64))
    assert rotator.impl == 'fast'


###############################
# HadamardRotator: forward/bwd #
###############################


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_forward_2d(impl, hadamard_1280):
    torch.manual_seed(0)
    x = torch.randn(4, HIDDEN_SIZE)
    y = _get_rotator(HIDDEN_SIZE, impl)(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    # y = x @ H.T
    torch.testing.assert_close(y, x @ hadamard_1280.t(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_forward_3d(impl, hadamard_1280):
    torch.manual_seed(1)
    x = torch.randn(3, 5, HIDDEN_SIZE)
    rotator = _get_rotator(HIDDEN_SIZE, impl)
    y = rotator(x)
    assert y.shape == x.shape
    torch.testing.assert_close(y, x @ hadamard_1280.t(), rtol=1e-4, atol=1e-5)
    # Same values as the flattened 2D computation.
    torch.testing.assert_close(
        y.reshape(-1, HIDDEN_SIZE),
        rotator(x.reshape(-1, HIDDEN_SIZE)),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_forward_noncontiguous(impl, hadamard_1280):
    torch.manual_seed(2)
    rotator = _get_rotator(HIDDEN_SIZE, impl)

    # 3D non-contiguous view: (8, 2, H) -> transpose -> (2, 8, H)
    x_3d = torch.randn(8, 2, HIDDEN_SIZE).transpose(0, 1)
    assert not x_3d.is_contiguous()
    y_3d = rotator(x_3d)
    torch.testing.assert_close(y_3d, x_3d @ hadamard_1280.t(), rtol=1e-4, atol=1e-5)

    # 2D non-contiguous slice of rows.
    x_2d = torch.randn(8, HIDDEN_SIZE)[::2]
    assert not x_2d.is_contiguous()
    y_2d = rotator(x_2d)
    torch.testing.assert_close(y_2d, x_2d @ hadamard_1280.t(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("impl", ['fast', 'dense'])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_rotator_preserves_input_dtype(impl, dtype):
    torch.manual_seed(3)
    x = torch.randn(2, 3, HIDDEN_SIZE).to(dtype)
    y = _get_rotator(HIDDEN_SIZE, impl)(x)
    assert y.dtype == dtype
    assert y.shape == x.shape


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_float64_input(impl, hadamard_1280):
    torch.manual_seed(4)
    x = torch.randn(3, HIDDEN_SIZE, dtype=torch.float64)
    y = _get_rotator(HIDDEN_SIZE, impl)(x)
    assert y.dtype == torch.float64
    # The reference values come from the float32 dense matrix cast to float64; the
    # factorized fast path applies the same (cast) atoms, so agreement is tight.
    expected = x @ hadamard_1280.double().t()
    torch.testing.assert_close(y, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_bf16_matches_fp32_reference(impl, hadamard_1280):
    torch.manual_seed(5)
    x = torch.randn(2, HIDDEN_SIZE)
    y_bf16 = _get_rotator(HIDDEN_SIZE, impl)(x.bfloat16())
    assert y_bf16.dtype == torch.bfloat16

    reference = x @ hadamard_1280.t()
    relative_error = (y_bf16.float() - reference).norm() / reference.norm()
    assert relative_error < 1e-2
    assert relative_error > 0.0


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_backward_is_adjoint(impl, hadamard_1280):
    """For ``y = x @ H.T``, autograd must produce ``dL/dx = G @ H`` with ``G = dL/dy``."""
    torch.manual_seed(6)
    x = torch.randn(4, HIDDEN_SIZE, requires_grad=True)
    grad_output = torch.randn(4, HIDDEN_SIZE)
    loss = (_get_rotator(HIDDEN_SIZE, impl)(x) * grad_output).sum()
    loss.backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, grad_output @ hadamard_1280, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_preserves_norm(impl):
    """Orthonormal rotation preserves the per-token L2 norm."""
    torch.manual_seed(7)
    x = torch.randn(5, HIDDEN_SIZE)
    y = _get_rotator(HIDDEN_SIZE, impl)(x)
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_unsupported_hidden_size_raises(impl):
    for n in (3, 5, 6, 1279):
        with pytest.raises(ValueError):
            HadamardRotator(n, impl=impl)


@pytest.mark.parametrize("impl", ['bogus', 'Fast', ''])
def test_rotator_invalid_impl_raises(impl):
    with pytest.raises(ValueError):
        HadamardRotator(64, impl=impl)


####################################
# Fast-vs-dense equivalence / perf #
####################################


@pytest.mark.parametrize("n", [1024, 1280, 1920])
def test_fast_matches_dense_forward_and_backward(n):
    """The factorized fast path must be arithmetic-equivalent to the dense reference."""
    H = _get_matrix(n)
    fast = _get_rotator(n, 'fast')
    dense = _get_rotator(n, 'dense')

    torch.manual_seed(8)
    x = torch.randn(3, n)
    y_fast = fast(x)
    y_dense = dense(x)
    assert y_fast.dtype == torch.float32
    torch.testing.assert_close(y_fast, x @ H.t(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(y_dense, x @ H.t(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(y_fast, y_dense, rtol=1e-4, atol=1e-5)

    x_fast = x.clone().requires_grad_()
    x_dense = x.clone().requires_grad_()
    grad_output = torch.randn(3, n)
    (fast(x_fast) * grad_output).sum().backward()
    (dense(x_dense) * grad_output).sum().backward()
    expected_grad = grad_output @ H
    torch.testing.assert_close(x_fast.grad, expected_grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(x_dense.grad, expected_grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(x_fast.grad, x_dense.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("n", [64, 80])
def test_fast_path_gradcheck_float64(n):
    """Check the custom butterfly/GEMM autograd path against numerical gradients.

    ``n=64`` is a pure Sylvester/butterfly order; ``n=80`` mixes a dense atom (20) with
    a Sylvester atom (4), exercising both custom forward/backward branches.
    """
    rotator = _get_rotator(n, 'fast')
    torch.manual_seed(9)
    x = torch.randn(2, 3, n, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(rotator, (x,), eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("n", [1280, 1920])
def test_fast_bf16_matches_float64_dense_reference(n):
    """Mixed precision: fast bf16 output stays bf16 and close to the float64 reference."""
    torch.manual_seed(10)
    x = torch.randn(2, n)
    y_bf16 = _get_rotator(n, 'fast')(x.bfloat16())
    assert y_bf16.dtype == torch.bfloat16

    reference = x.double() @ _get_matrix(n).double().t()
    relative_error = (y_bf16.float() - reference.float()).norm() / reference.norm()
    assert relative_error < 1e-2


@pytest.mark.parametrize("impl", ['fast', 'dense'])
def test_rotator_dtype_argument(impl):
    """The constructor dtype controls the stored matrix/atoms (dense-atom orders)."""
    n = 80  # has a dense atom in both implementations (shared plan)
    rotator = HadamardRotator(n, dtype=torch.float64, impl=impl)
    if impl == 'dense':
        assert rotator.hadamard.dtype == torch.float64
    else:
        assert rotator.dense_atom_0.dtype == torch.float64
    assert dict(rotator.state_dict()) == {}

    x = torch.randn(2, n, dtype=torch.float64)
    y = rotator(x)
    assert y.dtype == torch.float64
    expected = x @ _get_matrix(n).double().t()
    torch.testing.assert_close(y, expected, rtol=1e-12, atol=1e-12)
