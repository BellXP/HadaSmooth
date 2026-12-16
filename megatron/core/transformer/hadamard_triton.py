#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generated specialized FWHT Triton kernels for the ``fast_triton`` implementation.

Why generated source: triton 3.6 binds constexpr kernel parameters as
``tl.tensor`` (no ``.value``), and ANY arithmetic on them at trace time
(``P // (2 * h)``, ``1 << hh``, ``2 ** hh`` …) routes through the semantic
layer producing ``constexpr[tensor]`` — which ``tl.reshape`` rejects (shape
elements must be ``constexpr[int]``).  The robust cross-version pattern is to
compute every stage shape on the HOST (plain Python) and generate an unrolled
kernel whose shapes are integer literals.

``get_fused_kernels(p, f)`` returns the fused forward/backward pair for the
canonical ``[(dense, F), (sylvester, P)]`` plan: one token per program, the
``[FP, max(P, 16)]`` tile is loaded with structural zero padding (rows ``i >= F``,
columns ``j >= P``), transformed by the normalized FWHT of order ``P`` in
registers, then ``y = tl.dot(atom_pad, v) * s`` against the zero-padded dense
atom; the backward kernel is its exact adjoint ``dx = FWHT_P(s * atomT_pad @ dy)``
(FWHT self-adjoint, transposed atom passed via a second pointer).  ``FP`` is the
power-of-two ``>= max(F, 16)`` pad order because ``tl.dot`` requires every
operand dimension to be a power of two ``>= 16``; kernels are cached per
``(P, F)``.

Per-process generated files: written via ``tempfile.mkstemp`` (O_EXCL,
unpredictable name) under ``TRITON_GEN_DIR`` (default ``/tmp/hadamard_gen``) and
imported privately — no cross-rank sharing of an imported file (no torn reads /
write races), no pre-plantable predictable path (no code injection).  Files are
unlinked at process exit (atexit); during the process lifetime each file is
private to its creator.

Requires ``triton >= 3.0`` (``tl.split`` / ``tl.join`` / ``tl.permute``).
"""
from __future__ import annotations

import atexit
import hashlib
import importlib.util
import os
import tempfile
from typing import Callable, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_VERSION = tuple(int(x) for x in triton.__version__.split(".")[:2])
    TRITON_OK = _TRITON_VERSION >= (3, 0)
    _TRITON_IMPORT_ERROR = ""
except Exception as _e:  # pragma: no cover - exercised only on CPU-only boxes
    triton = None
    tl = None
    TRITON_OK = False
    _TRITON_IMPORT_ERROR = str(_e)


def _pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# Map generated file path -> creator PID so atexit only removes files owned by this process
# (forked children inherit the dict and skip parent-owned entries).
_GENERATED_FILES: dict[str, int] = {}


def _cleanup_generated_files() -> None:
    pid = os.getpid()
    for path, owner in _GENERATED_FILES.items():
        if owner != pid:
            continue
        try:
            os.unlink(path)
        except OSError:
            pass


atexit.register(_cleanup_generated_files)


def _fwht_stage_lines(rows: str, width: int) -> list:
    """Unrolled radix-2 butterfly stage chain (h = 1 .. width/2) along the last axis.

    ``rows`` is inserted verbatim (constexpr name or literal); every shape element
    is an integer literal so the trace never does arithmetic on constexprs.
    """
    lines = []
    h = 1
    while h < width:
        lines.append(f"    v = tl.reshape(v, ({rows}, {width // (2 * h)}, 2, {h}))")
        lines.append("    v = tl.permute(v, (0, 1, 3, 2))")
        lines.append("    a, b = tl.split(v)")
        lines.append("    v = tl.join(a + b, a - b)")
        lines.append("    v = tl.permute(v, (0, 1, 3, 2))")
        lines.append(f"    v = tl.reshape(v, ({rows}, {width}))")
        h *= 2
    return lines


_FUSED_KERNEL_CACHE: dict[tuple[int, int], tuple[Callable, Callable]] = {}


def dot_pad_order(f: int) -> int:
    """Padded dense order FP: smallest power of two ``>= max(f, 16)``.

    ``tl.dot`` requires every operand dimension to be a power of two ``>= 16``, so
    the ``[F, F]`` dense atom and the token tile rows are zero-padded to ``[FP, FP]``.
    """
    fp = 16
    while fp < f:
        fp *= 2
    return fp


def _make_fused_kernels(p: int, f: int) -> tuple[Callable, Callable]:
    """Generate (and import) the fused forward/backward kernel pair for ``(P, F)``.

    One token per program on a ``[FP, PP]`` tile (``PP = max(P, 16)``): rows
    ``i >= F`` and (when ``PP > P``) columns ``j >= P`` are structural zero pad.
    The FWHT block structure of zero-padded input keeps the first ``P`` columns
    equal to the order-``P`` result, so the pad columns never leak into the store
    (masked ``i < F`` ``&`` ``j < P`` on the canonical offsets).  Shared mkstemp +
    private-import discipline (see module docstring).
    """
    assert _pow2(p) and p >= 2, f"Sylvester order must be a power of two >= 2, got {p}"
    fp = dot_pad_order(f)
    assert fp >= f, f"dense order {f} must fit its padded order {fp}"
    pp = max(p, 16)
    inv_p = repr(float(p) ** -0.5)
    stages = "\n".join(_fwht_stage_lines(str(fp), pp))
    col_mask = "" if pp == p else f" & (j < {p})"
    src = f'''"""Auto-generated fused atom+FWHT kernel pair (P={p}, F={f}, FP={fp}, PP={pp}). DO NOT EDIT."""
import triton
import triton.language as tl


@triton.jit
def _fused_fwd_p{p}_f{f}_kernel(x_ptr, h_ptr, s_ptr, out_ptr):
    # One token per program: tile [FP, PP]; rows i >= F are structurally zero-padded.
    t = tl.program_id(0)
    i = tl.arange(0, {fp})
    j = tl.arange(0, {pp})
    r = (t * {f} + i).to(tl.int64)  # int64 row index avoids int32 overflow when rows*P > 2^31
    offs = r[:, None] * {p} + j[None, :]
    mask = (i < {f})[:, None]{col_mask}
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
{stages}
    v = v * {inv_p}  # normalize by 1/sqrt(P)
    h = tl.load(h_ptr + i[:, None] * {fp} + i[None, :])
    s = tl.load(s_ptr).to(tl.float32)
    # Use IEEE fp32 accumulation for fp32 inputs (ignored for bf16/fp16 operands).
    y = tl.dot(h, v.to(h.dtype), input_precision="ieee") * s
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_bwd_p{p}_f{f}_kernel(g_ptr, h_ptr, s_ptr, dx_ptr):
    # Exact adjoint dx = FWHT_P(s * H_F^T @ dy): FWHT is self-adjoint; h_ptr holds atomT_pad.
    t = tl.program_id(0)
    i = tl.arange(0, {fp})
    j = tl.arange(0, {pp})
    r = (t * {f} + i).to(tl.int64)
    offs = r[:, None] * {p} + j[None, :]
    mask = (i < {f})[:, None]{col_mask}
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(s_ptr).to(tl.float32)
    h = tl.load(h_ptr + i[:, None] * {fp} + i[None, :])
    v = tl.dot(h, (g * s).to(h.dtype), input_precision="ieee")
{stages}
    v = v * {inv_p}
    tl.store(dx_ptr + offs, v.to(dx_ptr.dtype.element_ty), mask=mask)
'''
    gen_dir = os.environ.get("TRITON_GEN_DIR", "/tmp/hadamard_gen")
    try:
        os.makedirs(gen_dir, exist_ok=True)
        tag = hashlib.sha256(src.encode()).hexdigest()[:12]
        fd, path = tempfile.mkstemp(prefix=f"fused_p{p}_f{f}_{tag}.", suffix=".py", dir=gen_dir)
    except OSError as e:
        raise RuntimeError(
            f"fast_triton: cannot write generated kernel directory (TRITON_GEN_DIR={gen_dir}); "
            f"point TRITON_GEN_DIR to a writable directory and retry: {e}"
        ) from e
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(src)
    os.chmod(path, 0o600)
    _GENERATED_FILES[path] = os.getpid()
    mod_name = f"hadgen_fused_p{p}_f{f}_{tag}_{os.getpid()}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fwd = getattr(mod, f"_fused_fwd_p{p}_f{f}_kernel", None)
    bwd = getattr(mod, f"_fused_bwd_p{p}_f{f}_kernel", None)
    if fwd is None or bwd is None:
        raise RuntimeError(
            f"fast_triton: generated module missing fused kernel ({path})"
        )
    return fwd, bwd


def get_fused_kernels(p: int, f: int) -> tuple[Callable, Callable]:
    """Return the fused (forward, backward) kernel pair for (P, F), cached per (P, F)."""
    assert _pow2(p) and p >= 2, f"Sylvester order must be a power of two >= 2, got {p}"
    assert f >= 1, f"dense order must be positive, got {f}"
    kerns = _FUSED_KERNEL_CACHE.get((p, f))
    if kerns is None:
        kerns = _make_fused_kernels(p, f)
        _FUSED_KERNEL_CACHE[(p, f)] = kerns
    return kerns


class FusedDenseFWHT(torch.autograd.Function):
    """``y = s * (H_Fpad @ FWHT_P(x))`` per token, fused in one Triton kernel pair.

    Inputs: ``x`` contiguous ``[T, F, P]`` (rows flatten to ``[T*F, P]``);
    ``atom_pad`` / ``atomT_pad`` — the ``[FP, FP]`` zero-padded dense atom and its
    transpose in ``x.dtype`` (pad entries exactly zero); ``s`` — a CUDA scalar
    tensor (``sigmoid(gate)``, or ones without a gate).  Forward: normalized FWHT
    stages along the last axis in registers, then ``tl.dot(atom_pad, v) * s``,
    storing rows ``i < F``.  Backward is the exact adjoint
    ``dx = FWHT_P(s * atomT_pad @ dy)`` (the normalized Sylvester map is
    self-adjoint; the dense atom via the transposed pad).  The gate gradient is
    computed host-side from the saved forward output, never in-kernel:
    ``d/ds = sum(gg * y) / s``, and autograd chains ``ds -> sigmoid -> gate``
    (``sigmoid' = s(1 - s)``).  The atoms are buffers and receive no gradient.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, atom_pad: torch.Tensor, atomT_pad: torch.Tensor,
                s: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        T, F, P = x.shape
        fwd, _ = get_fused_kernels(P, F)
        x2d = x.view(-1, P)
        y2d = torch.empty_like(x2d)
        fwd[(T,)](x2d, atom_pad, s, y2d, num_warps=4)
        y = y2d.view(T, F, P)
        ctx.save_for_backward(y, s, atomT_pad)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        y, s, atomT_pad = ctx.saved_tensors
        T, F, P = y.shape
        g = (grad_output.contiguous()
             if ctx.needs_input_grad[0] or ctx.needs_input_grad[3] else None)
        dx = None
        if ctx.needs_input_grad[0]:
            _, bwd = get_fused_kernels(P, F)
            g2d = g.view(-1, P)
            dx2d = torch.empty_like(g2d)
            bwd[(T,)](g2d, atomT_pad, s, dx2d, num_warps=4)
            dx = dx2d.view(T, F, P)
        if ctx.needs_input_grad[3]:
            # d/ds = sum(g * y) / s computed via tensor ops (no host sync); autograd chains
            # through sigmoid. Reduce in float32 without materializing full fp32 copies.
            ds = ((g * y).sum(dtype=torch.float32) / s.float()).to(s.dtype)
        else:
            ds = None
        return dx, None, None, ds


def split_plan_fast_triton(plan: Tuple[Tuple[str, int], ...]) -> Tuple[int, int]:
    """Validate that a plan is one dense atom (order <= 64) + one power-of-two Sylvester atom.

    Returns ``(dense_order, syl_order)``.  Raises ``ValueError`` otherwise so callers fail
    loudly or fall back cleanly instead of spilling CTA registers or running unsupported plans.
    """
    dense = [o for k, o in plan if k == "dense"]
    syl = [o for k, o in plan if k == "sylvester"]
    if len(dense) != 1 or len(syl) != 1:
        raise ValueError(
            f"fast_triton supports plans with exactly one dense and one Sylvester atom, got {plan}"
        )
    f, p = dense[0], syl[0]
    if f > 64:
        raise ValueError(
            f"fast_triton supports dense_order <= 64 to avoid CTA register spilling, got {f} in {plan}"
        )
    if not _pow2(p) or p < 2:
        raise ValueError(f"Sylvester order must be a power of two >= 2, got {p}")
    return f, p
