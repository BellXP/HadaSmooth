"""Standalone zero-Megatron-dependency PyTorch implementation of HadaSmooth.

Provides exact Paley-I x Sylvester Kronecker Hadamard rotations (bit-identical to
``megatron.core.transformer.hadamard``), drop-in HF/PyTorch wrapping (``apply_hadasmooth``),
zero-overhead offline deployment folding (``fold_hadasmooth``, ``W_deploy = W @ H``),
and O(d)-equivariant ``RowAdam`` for Link-2 causal validation.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "HadamardRotation",
    "HadaSmoothLMHead",
    "RowAdam",
    "apply_hadasmooth",
    "build_hadamard_matrix",
    "fold_hadasmooth",
    "hadamard_order_supported",
    "hadamard_transform_plan",
]

_Atom = Tuple[str, int]
_Plan = Tuple[_Atom, ...]
_PLAN_CACHE: Dict[int, Optional[_Plan]] = {}
_INT_ATOM_CACHE: Dict[_Atom, torch.Tensor] = {}
_H2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _is_prime(n: int) -> bool:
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


def _paley_type1(q: int) -> torch.Tensor:
    idx = torch.arange(q)
    res = torch.zeros(q, dtype=torch.bool)
    res[(idx[1:] * idx[1:]) % q] = True
    chi = torch.where(idx == 0, torch.zeros(q), torch.where(res, torch.ones(q), -torch.ones(q)))
    Q = chi[(idx[:, None] - idx[None, :]) % q]
    H = torch.empty(q + 1, q + 1, dtype=torch.float32)
    H[0, :] = 1.0
    H[1:, 0] = -1.0
    H[1:, 1:] = torch.eye(q) + Q
    return H


def _int_atom(kind: str, order: int) -> torch.Tensor:
    key = (kind, order)
    if key not in _INT_ATOM_CACHE:
        if kind == "sylvester":
            H = torch.ones(1, 1)
            while H.shape[0] < order:
                H = torch.kron(H, _H2)
        else:
            H = _paley_type1(order - 1)
        _INT_ATOM_CACHE[key] = H
    return _INT_ATOM_CACHE[key]


def _canonicalize_plan(plan: _Plan) -> _Plan:
    dense = tuple(a for a in plan if a[0] == "dense")
    bits = sum(int(math.log2(o)) for k, o in plan if k == "sylvester")
    return dense + (("sylvester", 1 << bits),) if bits else dense


def _atom_plan(n: int) -> Optional[_Plan]:
    if n in _PLAN_CACHE:
        return _PLAN_CACHE[n]
    if n <= 0:
        _PLAN_CACHE[n] = None
        return None
    best: Optional[Tuple[int, _Plan]] = None
    if n == 1:
        best = (0, ())
    elif _is_pow2(n):
        best = (int(math.log2(n)), (("sylvester", n),))
    elif n > 2 and _is_prime(n - 1) and (n - 1) % 4 == 3:
        best = (n, (("dense", n),))
    for a in range(2, math.isqrt(n) + 1):
        if n % a == 0:
            pa, pb = _atom_plan(a), _atom_plan(n // a)
            if pa is not None and pb is not None:
                cand = _canonicalize_plan(pa + pb)
                cost = sum(o if k == "dense" else int(math.log2(o)) for k, o in cand)
                if best is None or cost < best[0]:
                    best = (cost, cand)
    _PLAN_CACHE[n] = _canonicalize_plan(best[1]) if best else None
    return _PLAN_CACHE[n]


def hadamard_order_supported(n: int) -> bool:
    return int(n) > 0 and _atom_plan(int(n)) is not None


def hadamard_transform_plan(n: int) -> _Plan:
    plan = _atom_plan(int(n))
    if plan is None:
        raise ValueError(f"Unsupported Hadamard order {n}")
    return plan


def build_hadamard_matrix(n: int, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """Build normalized Hadamard matrix H_n = A_0 (x) ... (x) A_k (H @ H.T = I)."""
    plan = hadamard_transform_plan(n)
    H = torch.ones(1, 1, dtype=torch.float32)
    for kind, order in plan:
        H = torch.kron(H, _int_atom(kind, order))
    if dtype == torch.float64:
        return (H.to(torch.float64) / math.sqrt(n)).to(device=device)
    return (H / math.sqrt(n)).to(device=device, dtype=dtype)


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    if n == 1:
        return x
    lead = x.shape[:-1]
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2).reshape(-1, n)
        h *= 2
    return y.reshape(*lead, n)


class _NormalizedFWHT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, order: int) -> torch.Tensor:
        return _fwht_last_dim(x) * (float(order) ** -0.5)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return _fwht_last_dim(grad_output) * (float(grad_output.shape[-1]) ** -0.5), None


class HadamardRotation(nn.Module):
    """Factorized O(d log d) Hadamard rotation along dim=-1 (no d x d matrix materialization).

    ``transpose=False`` (LM head): ``forward(x) = x @ H.T``.
    ``transpose=True`` (tied input embedding): ``forward(x) = x @ H``.
    """

    def __init__(self, d: int, dtype: Optional[torch.dtype] = None, transpose: bool = False) -> None:
        super().__init__()
        self.d = int(d)
        self.transpose = bool(transpose)
        self.plan = hadamard_transform_plan(self.d)
        for idx, (kind, order) in enumerate(self.plan):
            if kind != "dense":
                continue
            atom = _int_atom("dense", order) / math.sqrt(order)
            if self.transpose:
                atom = atom.t().contiguous()
            if dtype is not None:
                atom = atom.to(dtype=dtype)
            self.register_buffer(f"dense_atom_{idx}", atom, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.plan:
            return x
        shape = x.shape
        x = x.reshape(*shape[:-1], *(o for _, o in self.plan))
        n_atoms = len(self.plan)
        for idx, (kind, order) in enumerate(self.plan):
            dim = x.dim() - n_atoms + idx
            if dim != -1:
                x = x.movedim(dim, -1)
            if kind == "sylvester":
                x = _NormalizedFWHT.apply(x, order)
            else:
                atom = getattr(self, f"dense_atom_{idx}").to(device=x.device, dtype=x.dtype)
                x = F.linear(x, atom)
            if dim != -1:
                x = x.movedim(-1, dim)
        return x.reshape(shape)


class HadaSmoothLMHead(nn.Module):
    """Drop-in LM-head wrapper applying HadaSmooth rotation ``h @ H.T @ W.T`` during training."""

    def __init__(self, lm_head: nn.Linear) -> None:
        super().__init__()
        self.lm_head = lm_head
        self.rotator = HadamardRotation(lm_head.in_features, dtype=lm_head.weight.dtype, transpose=False)

    @property
    def weight(self) -> nn.Parameter:
        return self.lm_head.weight

    @property
    def bias(self) -> Optional[nn.Parameter]:
        return self.lm_head.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.rotator(x))


class _HadaSmoothEmbedding(nn.Module):
    """Tied-embedding wrapper applying ``W[ids] @ H`` immediately after token lookup."""

    def __init__(self, embedding: nn.Embedding) -> None:
        super().__init__()
        self.embedding = embedding
        self.rotator = HadamardRotation(embedding.embedding_dim, dtype=embedding.weight.dtype, transpose=True)

    @property
    def weight(self) -> nn.Parameter:
        return self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.rotator(self.embedding(input_ids))


def _set_submodule(root: nn.Module, target: nn.Module, replacement: nn.Module) -> bool:
    for parent in root.modules():
        for name, child in parent.named_children():
            if child is target:
                setattr(parent, name, replacement)
                return True
    return False


def apply_hadasmooth(model: nn.Module, tied_embeddings: Optional[bool] = None) -> nn.Module:
    """Wrap ``model``'s LM head (and tied input embedding, if tied) for HadaSmooth training."""
    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
    if lm_head is None or not isinstance(lm_head, nn.Linear):
        raise ValueError("Could not locate nn.Linear output head via get_output_embeddings() or .lm_head")
    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else getattr(model, "embed_tokens", None)
    if tied_embeddings is None:
        tied = isinstance(in_emb, nn.Embedding) and (in_emb.weight.data_ptr() == lm_head.weight.data_ptr())
    else:
        tied = bool(tied_embeddings)

    _set_submodule(model, lm_head, HadaSmoothLMHead(lm_head))
    if tied:
        if not isinstance(in_emb, nn.Embedding):
            raise ValueError("tied_embeddings=True requires an nn.Embedding input embedding module")
        _set_submodule(model, in_emb, _HadaSmoothEmbedding(in_emb))
    return model


@torch.no_grad()
def fold_hadasmooth(model: nn.Module) -> nn.Module:
    """Fold HadaSmooth offline ``W_deploy = W @ H`` and unwrap training modules for zero-overhead inference."""
    lm_wrapped = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if not isinstance(lm_wrapped, HadaSmoothLMHead):
        lm_wrapped = next((m for m in model.modules() if isinstance(m, HadaSmoothLMHead)), None)
    if lm_wrapped is None:
        return model

    d = lm_wrapped.lm_head.in_features
    H = build_hadamard_matrix(d, dtype=torch.float32, device=lm_wrapped.lm_head.weight.device)
    emb_wrapped = next((m for m in model.modules() if isinstance(m, _HadaSmoothEmbedding)), None)
    tied_ptr = (
        emb_wrapped is not None
        and emb_wrapped.embedding.weight.data_ptr() == lm_wrapped.lm_head.weight.data_ptr()
    )

    lm_wrapped.lm_head.weight.data.copy_((lm_wrapped.lm_head.weight.data.float() @ H).to(lm_wrapped.lm_head.weight.dtype))
    _set_submodule(model, lm_wrapped, lm_wrapped.lm_head)
    if emb_wrapped is not None:
        if not tied_ptr:
            emb_wrapped.embedding.weight.data.copy_(
                (emb_wrapped.embedding.weight.data.float() @ H.to(emb_wrapped.embedding.weight.device)).to(
                    emb_wrapped.embedding.weight.dtype
                )
            )
        _set_submodule(model, emb_wrapped, emb_wrapped.embedding)
    return model


class RowAdam(torch.optim.Optimizer):
    """Row-pooled AdamW (O(d)-equivariant along columns) for Link-2 causal validation."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(g)
                    v_shape = (g.shape[0], 1) if g.ndim >= 2 else (1,)
                    st["v"] = torch.zeros(v_shape, dtype=g.dtype, device=g.device)
                st["step"] += 1
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                g2 = g.pow(2).mean(dim=tuple(range(1, g.ndim)), keepdim=True) if g.ndim >= 2 else g.pow(2).mean()
                st["v"].mul_(b2).add_(g2, alpha=1.0 - b2)
                m_hat = st["m"] / (1.0 - b1 ** st["step"])
                v_hat = st["v"] / (1.0 - b2 ** st["step"])
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss
