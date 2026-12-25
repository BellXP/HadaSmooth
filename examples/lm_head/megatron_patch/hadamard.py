# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Optional fixed orthonormal Hadamard rotations along the hidden dimension.

This module provides the building blocks used by the optional training-time
Hadamard options (``--hadamard-embedding`` / ``--hadamard-lm-head``):

* :func:`build_hadamard_matrix` builds the normalized Hadamard matrix ``H`` of order
  ``n`` (dense reference: entries ``+-1 / sqrt(n)``, ``H @ H.T == H.T @ H == I``).
* :func:`hadamard_transform_plan` exposes the factorized form of ``H`` used by the fast
  transform: ``H = A_0 (x) A_1 (x) ... (x) A_k`` (Kronecker product), where every atom
  ``A_i`` is either a Sylvester (Walsh) matrix of power-of-two order or a small dense
  Paley-type-I Hadamard matrix.
* :class:`HadamardRotator` is a parameter-free ``nn.Module`` applying
  ``y = x @ H.T`` to the last dimension of its input, with three implementations:

  - ``impl='fast'`` (default): the factorized transform. Power-of-two atoms are applied
    with the O(f log f) in-place Fast Walsh-Hadamard butterfly (a custom autograd
    Function whose backward is one more butterfly, since the normalized Sylvester matrix
    is symmetric orthogonal); small dense atoms are applied as tiny GEMMs. There is no
    ``n x n`` matrix multiplication and no matrix inverse in forward or backward.
  - ``impl='fast_triton'``: the fused GPU path for plans with exactly one dense atom
    followed by one power-of-two Sylvester atom. One Triton kernel (pair) per token:
    FWHT butterfly stages in registers along the Sylvester axis, then ``tl.dot``
    against a zero-padded dense atom; the backward kernel is the exact adjoint.
    Requires triton >= 3.0 (see ``megatron.core.transformer.hadamard_triton``).
  - ``impl='dense'``: store the full ``n x n`` matrix and use one ``F.linear`` per
    direction (simple reference / comparison; GPU-friendly big GEMM).

All implementations realize exactly the same mathematical transform ``H``; only the
arithmetic (and memory) differs.  For hidden sizes used in this repo:

* ``1024 = 2**10`` -> pure Sylvester/FWHT butterfly (``n log2(n)`` adds per direction);
* ``1280 = 20 * 64`` -> ``H_20`` (Paley type I, ``19 + 1``) ``(x)`` ``H_64`` (Sylvester);
* ``1920 = 12 * 20 * 8`` -> ``H_12 (x) H_20 (x) H_8`` (two tiny Paley matrices + FWHT),
  instead of a dense ``1920 x 1920`` GEMM.

The transform is orthonormal, so the backward pass is its exact adjoint: for
``y = x @ H.T`` the gradient is ``dx = dy @ H``.  The ``fast`` implementation wires that
adjoint explicitly (butterfly for Sylvester atoms - symmetric, and transposed tiny
matrices for dense atoms, applied in reverse order); the ``dense`` implementation gets
it from autograd's ``MmBackward0``.  In neither case is ``H`` ever inverted: for an
orthogonal matrix the inverse is the transpose, and both are cheap.

Orders that have no supported closed-form construction raise ``ValueError`` with a
clear message (supported: 1, 2, any power of two, ``q + 1`` with ``q`` a prime
``q mod 4 == 3``, and any order that factorizes into such atoms).  No trainable
parameters are introduced and the atom matrices are stored as non-persistent buffers, so
``state_dict()`` / checkpoints are unchanged.

Wiring scope: the embedding-side rotation is implemented in
``LanguageModelEmbedding`` (so it applies to any model using that module), while the
pre-LM-head rotation (``--hadamard-lm-head``) is wired into ``GPTModel`` only (main head,
MTP heads and spec-decode MTP head). ``LanguageModule`` raises ``NotImplementedError`` if
another model class (BERT/T5/Mamba, ...) enables the head option instead of silently not
rotating its head input.
"""

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

__all__ = [
    'HadamardRotator',
    'build_hadamard_matrix',
    'hadamard_order_supported',
    'hadamard_transform_plan',
]


# Atom descriptor: ('sylvester' | 'dense', order).
_Atom = Tuple[str, int]
_TransformPlan = Tuple[_Atom, ...]

_PLAN_CACHE: Dict[int, Optional[_TransformPlan]] = {}
_INT_ATOM_CACHE: Dict[_Atom, Tensor] = {}
_INT_HADAMARD_CACHE: Dict[int, Tensor] = {}
_NORMALIZED_CACHE: Dict[int, Tensor] = {}

_H2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]])


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _is_prime(n: int) -> bool:
    """Deterministic trial-division primality test (orders here are small)."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True



def _validate_float_dtype(dtype: Optional[torch.dtype]) -> None:
    """Reject integer/bool dtypes (1/sqrt(n) would round to zero)."""
    if dtype is not None and not dtype.is_floating_point:
        raise ValueError(
            f'Hadamard matrices/rotations require a floating-point dtype, got {dtype}.'
        )


def _reject_meta_default_device() -> None:
    """Fail fast if constructed under a meta-device default context.

    The Hadamard atoms are *computed* matrices stored as non-persistent buffers.  Under
    ``torch.device('meta')`` (e.g. ``--init-model-with-meta-device``) such buffers would be
    materialized uninitialized by ``to_empty_if_meta_device`` and silently produce a wrong
    rotation, and the construction caches would be poisoned with meta tensors.  Also that
    code path is not exercised/tested here, so refuse it with a clear message instead.
    """
    if torch.empty(0).is_meta:
        raise NotImplementedError(
            'Hadamard rotations (--hadamard-embedding / --hadamard-lm-head) are not '
            'supported together with meta-device initialization: the Hadamard atom '
            'buffers are computed, non-persistent tensors and would be left '
            'uninitialized. Build the model with real (CPU) tensors or disable the '
            'Hadamard options.'
        )


def _sylvester(n: int) -> Tensor:
    """Unnormalized Sylvester (Walsh) Hadamard matrix of power-of-two order n."""
    assert _is_power_of_two(n)
    key: _Atom = ('sylvester', n)
    if key not in _INT_ATOM_CACHE:
        H = torch.ones(1, 1)
        while H.shape[0] < n:
            H = torch.kron(H, _H2)
        _INT_ATOM_CACHE[key] = H
    return _INT_ATOM_CACHE[key]


def _paley_type1(q: int) -> Tensor:
    """Unnormalized Paley type I Hadamard matrix of order q + 1 (q prime, q mod 4 == 3)."""
    assert _is_prime(q) and q % 4 == 3
    idx = torch.arange(q)
    # Quadratic character chi on GF(q): chi(0) = 0, chi(r) = +1 for residues, -1 otherwise.
    residues = torch.zeros(q, dtype=torch.bool)
    residues[(idx[1:] * idx[1:]) % q] = True
    chi_values = torch.where(
        residues,
        torch.ones(q, dtype=torch.float32),
        -torch.ones(q, dtype=torch.float32),
    )
    chi = torch.where(idx == 0, torch.zeros(q, dtype=torch.float32), chi_values)
    # Q[i, j] = chi(i - j (mod q))
    Q = chi[(idx[:, None] - idx[None, :]) % q]
    H = torch.empty(q + 1, q + 1, dtype=torch.float32)
    H[0, 0] = 1.0
    H[0, 1:] = 1.0
    H[1:, 0] = -1.0
    H[1:, 1:] = torch.eye(q) + Q
    return H


def _int_atom(kind: str, order: int) -> Tensor:
    """Unnormalized +-1 Hadamard matrix for one Kronecker atom."""
    key: _Atom = (kind, order)
    if key in _INT_ATOM_CACHE:
        return _INT_ATOM_CACHE[key]
    if kind == 'sylvester':
        H = _sylvester(order)
    elif kind == 'dense':
        # Dense atoms are Paley type I matrices (order q + 1, q prime, q mod 4 == 3).
        H = _paley_type1(order - 1)
    else:  # pragma: no cover - defensive
        raise AssertionError(f'unknown Hadamard atom kind {kind!r}')
    assert H.shape == (order, order)
    _INT_ATOM_CACHE[key] = H
    return H


def _atom_cost(atom: _Atom) -> int:
    """Rough per-token arithmetic cost of applying one atom (dense: MACs, FWHT: adds)."""
    kind, order = atom
    if kind == 'dense':
        return order
    return int(math.log2(order))


def _plan_cost(plan: _TransformPlan) -> int:
    return sum(_atom_cost(atom) for atom in plan)


def _canonicalize_plan(plan: _TransformPlan) -> _TransformPlan:
    """Merge all Sylvester atoms into a single trailing FWHT atom.

    ``H_{2^a} (x) H_{2^b} == H_{2^(a+b)}`` for Sylvester matrices, so the cost is
    unchanged.  Dense atoms are moved in front of the merged Sylvester atom, which
    permutes the Kronecker factors: the product is generally a different (but still
    genuine, orthonormal) Hadamard matrix of the same order.  The plan, the dense
    reference built from it and the fast implementation all use this canonical form, so
    they stay mutually consistent.  Keeping one trailing Sylvester atom puts the
    butterfly on the contiguous last mode and reduces permutation passes.
    """
    dense_atoms = tuple(atom for atom in plan if atom[0] == 'dense')
    sylvester_bits = sum(
        int(math.log2(order)) for kind, order in plan if kind == 'sylvester'
    )
    if sylvester_bits:
        return dense_atoms + (('sylvester', 1 << sylvester_bits),)
    return dense_atoms


def _atom_plan(n: int) -> Optional[_TransformPlan]:
    """Return the cheapest factorized plan for a Hadamard matrix of order n, or None.

    A plan is a list of atoms whose orders multiply to n and whose Kronecker product is
    a Hadamard matrix.  The search is memoized; the cost model is ``sum(atom cost)``
    (per token, up to the common factor n): a dense atom of order f costs ``f`` MACs,
    a Sylvester atom costs ``log2(f)`` butterfly stages.
    """
    if n in _PLAN_CACHE:
        return _PLAN_CACHE[n]
    if n <= 0:
        _PLAN_CACHE[n] = None
        return None

    best_cost: Optional[int] = None
    best_plan: Optional[_TransformPlan] = None

    if n == 1:
        best_cost, best_plan = 0, ()
    elif _is_power_of_two(n):
        # Pure Sylvester / FWHT.
        best_cost = int(math.log2(n))
        best_plan = (('sylvester', n),)
    elif n > 2 and _is_prime(n - 1) and (n - 1) % 4 == 3:
        # Paley type I as a single dense atom.
        best_cost, best_plan = n, (('dense', n),)

    # Kronecker splits: n = a * b with both factors constructible.
    for a in range(2, math.isqrt(n) + 1):
        if n % a != 0:
            continue
        b = n // a
        plan_a = _atom_plan(a)
        if plan_a is None:
            continue
        plan_b = _atom_plan(b)
        if plan_b is None:
            continue
        candidate = _canonicalize_plan(plan_a + plan_b)
        cost = _plan_cost(candidate)
        if best_cost is None or cost < best_cost:
            best_cost, best_plan = cost, candidate

    if best_plan is not None:
        best_plan = _canonicalize_plan(best_plan)
    _PLAN_CACHE[n] = best_plan
    return best_plan


def hadamard_order_supported(n: int) -> bool:
    """Whether a Hadamard rotation of order n can be constructed."""
    return int(n) > 0 and _atom_plan(int(n)) is not None


def hadamard_transform_plan(n: int) -> _TransformPlan:
    """Return the factorized plan ``H = A_0 (x) ... (x) A_k`` for order ``n``.

    Each atom is ``('sylvester', order)`` (applied as an O(order log order) FWHT
    butterfly) or ``('dense', order)`` (small Paley-type-I Hadamard matrix, applied as a
    tiny GEMM).  Raises ``ValueError`` if no supported construction exists.
    """
    plan = _atom_plan(int(n))
    if plan is None:
        raise ValueError(
            f'No supported construction for a Hadamard matrix of order {int(n)}. '
            'Supported orders are 1, 2, powers of two, q + 1 with q a prime and '
            'q mod 4 == 3, and any order that factorizes into such orders '
            '(Kronecker product).'
        )
    return plan


def build_hadamard_matrix(
    n: int, dtype: torch.dtype = torch.float32, *, verify: bool = True
) -> Tensor:
    """Build the normalized Hadamard matrix of order ``n`` as a dense ``(n, n)`` tensor.

    The result ``H`` has entries ``+-1 / sqrt(n)`` and satisfies
    ``H @ H.T == H.T @ H == I`` (orthonormal).  It is the Kronecker product of the atoms
    returned by :func:`hadamard_transform_plan`, normalized by ``1 / sqrt(n)``.

    Note: this materializes an ``n x n`` matrix and is meant as a reference/testing
    helper; :class:`HadamardRotator` (``impl='fast'``) never builds it.

    Args:
        n: Order of the matrix (``hidden_size``).
        dtype: Output dtype (the matrix is constructed and checked in float32 first).
        verify: If True (default), assert that the constructed integer matrix is a
            genuine Hadamard matrix (``H_int @ H_int.T == n * I``, entries ``+-1``).

    Raises:
        ValueError: If no supported construction exists for ``n``.
    """
    n = int(n)
    _validate_float_dtype(dtype)
    _reject_meta_default_device()
    hadamard_transform_plan(n)  # validates the order (raises ValueError if unsupported)
    if verify:
        H = _normalized_hadamard(n)  # cached internal tensor: never return it directly
        if dtype is not None and H.dtype != dtype:
            H = H.to(dtype=dtype)
        else:
            H = H.clone()
    else:
        H = _int_hadamard(n) / math.sqrt(n)  # already a fresh tensor
        if dtype is not None and H.dtype != dtype:
            H = H.to(dtype=dtype)
    return H


def _int_hadamard(n: int) -> Tensor:
    """Unnormalized (+-1 entries) Hadamard matrix of order n as a dense product of atoms."""
    if n in _INT_HADAMARD_CACHE:
        return _INT_HADAMARD_CACHE[n]
    plan = _atom_plan(n)
    if plan is None:
        raise ValueError(f'No supported construction for a Hadamard matrix of order {n}.')
    H = torch.ones(1, 1)
    for atom in plan:
        H = torch.kron(H, _int_atom(*atom))
    assert H.shape == (n, n)
    _INT_HADAMARD_CACHE[n] = H
    return H


def _normalized_hadamard(n: int) -> Tensor:
    """Cached normalized dense Hadamard matrix of order n, float32 CPU (read-only)."""
    if n not in _NORMALIZED_CACHE:
        H = _int_hadamard(n)
        # Exact integer check (entries are +-1; n is small enough for exact fp32 sums).
        if not torch.all(H.abs() == 1.0):
            raise AssertionError(f'Hadamard matrix of order {n} has entries other than +-1')
        if not torch.equal(H @ H.t(), float(n) * torch.eye(n)):
            raise AssertionError(f'Constructed matrix of order {n} is not a Hadamard matrix')
        _NORMALIZED_CACHE[n] = H / math.sqrt(n)
    return _NORMALIZED_CACHE[n]


def _fwht_last_dim(x: Tensor) -> Tensor:
    """Unnormalized Fast Walsh-Hadamard transform along the last (power-of-two) dim.

    Uses the standard radix-2 butterfly in ``log2(n)`` vectorized stages; the last-dim
    size must be a power of two.  The Sylvester matrix is symmetric, so applying this
    function to the incoming gradient realizes the exact adjoint of the forward map.
    """
    n = x.shape[-1]
    if n == 1:
        return x
    lead_shape = x.shape[:-1]
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        even = y[..., 0, :]
        odd = y[..., 1, :]
        y = torch.stack((even + odd, even - odd), dim=-2).reshape(-1, n)
        h *= 2
    return y.reshape(*lead_shape, n)


class _NormalizedFWHT(torch.autograd.Function):
    """Normalized Sylvester FWHT ``y = (H_f / sqrt(f)) x`` on the last dim.

    The normalized Sylvester matrix ``W = H_f / sqrt(f)`` is symmetric orthogonal
    (``W.T == W`` and ``W @ W == I``), so the exact adjoint/backward is one more
    butterfly with the same scaling: ``dx = W g = fwht(g) / sqrt(f)``.  This is O(f log f)
    and needs no saved activations (memory O(1) beyond the output).
    """

    @staticmethod
    def forward(ctx, x: Tensor, order: int) -> Tensor:  # type: ignore[override]
        scale = float(order) ** -0.5
        return _fwht_last_dim(x) * scale

    @staticmethod
    def backward(ctx, grad_output: Tensor):  # type: ignore[override]
        # scale was the only state; recompute it from the (cheap) output shape.
        order = grad_output.shape[-1]
        scale = float(order) ** -0.5
        return _fwht_last_dim(grad_output) * scale, None


class HadamardRotator(torch.nn.Module):
    """Parameter-free orthonormal Hadamard rotation along the last dimension.

    ``forward(x) = x @ H.T`` where ``H`` is the normalized Hadamard matrix of order
    ``hidden_size``.  The backward pass is the exact adjoint ``dx = dy @ H``.

    Args:
        hidden_size: Size of the last (hidden) dimension.
        dtype: Initial dtype of the stored (dense) atom matrices. Defaults to the
            default dtype.  Butterfly atoms always compute in the input dtype.
        impl: ``'fast'`` (constructor default; the training-side default is ``'dense'``,
            see ``TransformerConfig.hadamard_transform_impl``) applies the factorized transform from
            :func:`hadamard_transform_plan` (FWHT butterflies + tiny GEMMs, no ``n x n``
            matmul); ``'fast_triton'`` is the fused GPU path (one Triton kernel pair per
            token: register FWHT along the Sylvester axis + ``tl.dot`` against the
            zero-padded dense atom; requires triton >= 3.0 and a plan of exactly one
            dense + one power-of-two Sylvester atom); ``'dense'`` stores the full
            ``n x n`` matrix and uses ``F.linear``.

    Both implementations add no trainable parameters and no persistent state: atom
    matrices are registered as non-persistent buffers, so ``state_dict()`` (and
    checkpointing) is unchanged.  In mixed precision the dense atoms are stored in
    ``dtype`` (usually bf16), so orthonormality holds only up to that storage rounding,
    while forward/backward remain consistent adjoints of the same maps.
    """

    _VALID_IMPLS = ('fast', 'fast_triton', 'dense')

    def __init__(
        self,
        hidden_size: int,
        dtype: Optional[torch.dtype] = None,
        impl: str = 'fast',
        transpose: bool = False,
    ) -> None:
        super().__init__()
        if impl not in self._VALID_IMPLS:
            raise ValueError(f'impl must be one of {self._VALID_IMPLS}, got {impl!r}')
        _reject_meta_default_device()
        _validate_float_dtype(dtype)
        self.hidden_size = int(hidden_size)
        self.requested_impl = impl
        self.impl = impl
        self.transpose = bool(transpose)
        self.transform_plan = hadamard_transform_plan(self.hidden_size)
        if self.impl == 'fast_triton':
            # Fail fast on missing Triton or unsupported dtype; auto-fallback to 'fast' on
            # pure Sylvester (e.g. 1024..8192), multi-Paley (e.g. 1920/2304/3200), or
            # large dense atoms (dense_order > 64, e.g. 3584/7168).
            from megatron.core.transformer.hadamard_triton import (
                TRITON_OK,
                dot_pad_order,
                split_plan_fast_triton,
            )
            if not TRITON_OK:
                raise RuntimeError(
                    "impl='fast_triton' requires triton>=3.0 (tl.split/tl.join/tl.permute); "
                    "install/upgrade triton or use impl='fast'"
                )
            if dtype is not None and dtype not in (torch.float32, torch.bfloat16, torch.float16):
                raise ValueError(
                    f"impl='fast_triton' supports fp32/bf16/fp16 atom dtypes (tl.dot has no "
                    f"{dtype} path); use impl='fast' for {dtype}"
                )
            try:
                f, p = split_plan_fast_triton(self.transform_plan)
                self._triton_dense_order = f
                self._triton_syl_order = p
                self._triton_pad_order = dot_pad_order(f)
                self._triton_dense_idx = next(
                    i for i, (kind, _) in enumerate(self.transform_plan) if kind == 'dense'
                )
            except ValueError:
                self.impl = 'fast'
        if self.impl == 'dense':
            matrix = build_hadamard_matrix(self.hidden_size)
            if self.transpose:
                matrix = matrix.t().contiguous()
            if dtype is not None and matrix.dtype != dtype:
                matrix = matrix.to(dtype=dtype)
            self.register_buffer('hadamard', matrix, persistent=False)
        else:
            for idx, (kind, order) in enumerate(self.transform_plan):
                if kind != 'dense':
                    continue
                atom = _int_atom('dense', order).to(torch.float32) / math.sqrt(order)
                if self.transpose:
                    atom = atom.t().contiguous()
                if dtype == torch.float64:
                    atom = atom.to(dtype=torch.float64)
                else:
                    atom = atom.to(dtype=torch.float32)
                self.register_buffer(f'dense_atom_{idx}', atom, persistent=False)
        if self.impl == 'fast_triton':
            # Zero-padded dense atom and transpose for tl.dot (requires power-of-two >= 16).
            # Stored in float32 and cast to x.dtype in forward to match the reference rounding.
            fp = self._triton_pad_order
            atom = getattr(self, f'dense_atom_{self._triton_dense_idx}').to(torch.float32)
            pad = torch.zeros(fp, fp, dtype=torch.float32)
            f = self._triton_dense_order
            pad[:f, :f] = atom
            self.register_buffer('atom_pad', pad, persistent=False)
            self.register_buffer('atomT_pad', pad.t().contiguous(), persistent=False)

    def dense_matrix(self, dtype: Optional[torch.dtype] = None) -> Tensor:
        """Return the full ``n x n`` matrix ``M`` applied by :meth:`forward`
        (``forward(x) == x @ M.T``, i.e. ``H`` when ``transpose=False`` and ``H.T`` when
        ``transpose=True`` so ``x @ M.T == x @ H``)."""
        matrix = build_hadamard_matrix(self.hidden_size)
        if self.transpose:
            matrix = matrix.t().contiguous()
        if dtype is not None and matrix.dtype != dtype:
            matrix = matrix.to(dtype=dtype)
        return matrix

    def forward(self, x: Tensor, gate: Optional[Tensor] = None) -> Tensor:
        """Apply the rotation to the last dimension of ``x``; dtype and shape preserved.

        With ``gate`` set, the module computes ``sigmoid(gate) * (x @ H.T)`` by folding the
        scalar into the transform instead of scaling the (much larger) activation tensor:
        scalar multiplication commutes through the Kronecker product, so it is exact to
        apply it at one dense atom (``fast`` / ``dense``: the atom matrix is pre-scaled)
        or on the fused dot output (``fast_triton``), at O(atom) instead of
        O(tokens * hidden) extra cost. Plans without a dense atom (pure power-of-two) fall
        back to an out-of-place scale of the output.
        """
        if self.impl == 'dense':
            w = self.hadamard
            if gate is not None:
                w = w * torch.sigmoid(gate).to(w.dtype)
            if w.dtype != x.dtype:
                w = w.to(dtype=x.dtype)
            if w.device != x.device:
                w = w.to(device=x.device)
            return torch.nn.functional.linear(x, w)

        if self.impl == 'fast_triton':
            from megatron.core.transformer.hadamard_triton import FusedDenseFWHT
            # Canonical plan [(dense, F), (sylvester, P)]: one token per program; register
            # FWHT along P followed by tl.dot with the zero-padded dense atom (axes commute).
            shape = x.shape
            if not x.is_contiguous():
                x = x.contiguous()
            s = torch.sigmoid(gate) if gate is not None else x.new_ones((), dtype=x.dtype)
            atom_pad = self.atom_pad.to(device=x.device, dtype=x.dtype)
            atomT_pad = self.atomT_pad.to(device=x.device, dtype=x.dtype)
            y = FusedDenseFWHT.apply(
                x.view(-1, self._triton_dense_order, self._triton_syl_order),
                atom_pad, atomT_pad, s,
            )
            return y.reshape(shape)

        plan = self.transform_plan
        if not plan:
            return x
        shape = x.shape
        x = x.reshape(*shape[:-1], *[order for _, order in plan])
        num_atoms = len(plan)
        gate_applied = False
        g = torch.sigmoid(gate) if gate is not None else None
        for idx, (kind, order) in enumerate(plan):
            dim = x.dim() - num_atoms + idx
            if dim != -1:
                x = x.movedim(dim, -1)
            if kind == 'sylvester':
                x = _NormalizedFWHT.apply(x, order)
            else:
                atom = getattr(self, f'dense_atom_{idx}')
                if gate is not None and not gate_applied:
                    # Scalar commutes through Kronecker factors: scale one dense atom.
                    atom = atom * g.to(atom.dtype)
                    gate_applied = True
                if atom.dtype != x.dtype:
                    atom = atom.to(dtype=x.dtype)
                if atom.device != x.device:
                    atom = atom.to(device=x.device)
                x = torch.nn.functional.linear(x, atom)
            if dim != -1:
                x = x.movedim(-1, dim)
        if gate is not None and not gate_applied:
            x = x * g.to(x.dtype)  # pure power-of-two plan: scale output directly
        return x.reshape(shape)

    def extra_repr(self) -> str:
        return (
            f'hidden_size={self.hidden_size}, impl={self.impl}, '
            f'transpose={self.transpose}, plan={self.transform_plan}'
        )
