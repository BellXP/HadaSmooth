"""LM-head and tied-embedding boundary decoupling via fixed Hadamard rotations.

Implements HadaSmooth (Link-3 decoupling) in pure PyTorch with zero external
dependencies:
  - Exact Paley-I x Sylvester Kronecker Hadamard factorization (no d x d matrix
    materialization during training).
  - Normalized/unnormalized Fast Walsh-Hadamard Transform (``fwht``).
  - ``HadaSmoothLinear``: drop-in LM-head wrapper computing ``(h @ H.T) @ W.T + b``.
  - ``DualHadamardEmbedding``: tied-embedding wrapper computing ``W[ids] @ H``.
  - ``fold_hadamard_weights``: exact offline folding ``W_deploy = W @ H`` with
    zero runtime overhead.
  - ``apply_hadasmooth``: automatic wrapping of HuggingFace/PyTorch causal LMs.
  - ``RowAdam``: O(d)-equivariant row-pooled AdamW for Link-2 causal probes.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "DualHadamardEmbedding",
    "HadaSmoothLinear",
    "HadamardRotation",
    "RowAdam",
    "apply_hadasmooth",
    "build_hadamard_matrix",
    "fold_hadamard_weights",
    "fwht",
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
            H = torch.ones(1, 1, dtype=torch.float32)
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
    """Return True if ``n`` admits an exact Paley-I x Sylvester Hadamard factorization."""
    return int(n) > 0 and _atom_plan(int(n)) is not None


def hadamard_transform_plan(n: int) -> _Plan:
    """Return the canonical Kronecker atom factorization for Hadamard order ``n``."""
    plan = _atom_plan(int(n))
    if plan is None:
        raise ValueError(f"Unsupported Hadamard order {n}")
    return plan


def build_hadamard_matrix(n: int, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """Build normalized Hadamard matrix H_n = A_0 (x) ... (x) A_k satisfying H @ H.T = I."""
    plan = hadamard_transform_plan(n)
    H = torch.ones(1, 1, dtype=torch.float64 if dtype == torch.float64 else torch.float32)
    for kind, order in plan:
        atom = _int_atom(kind, order)
        H = torch.kron(H, atom.to(dtype=H.dtype))
    if dtype == torch.float64:
        return (H / math.sqrt(n)).to(device=device)
    return (H / math.sqrt(n)).to(device=device, dtype=dtype)


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    if n == 1:
        return x
    if not _is_pow2(n):
        raise ValueError(f"fwht requires a power-of-two last dimension, got {n}")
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


def fwht(x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Apply the differentiable Fast Walsh-Hadamard Transform along ``dim=-1``.

    When ``normalize=True`` (default), the operator is symmetric, orthogonal,
    and involutive: ``fwht(fwht(x)) == x`` and ``||fwht(x)||_2 == ||x||_2``.
    """
    n = x.shape[-1]
    if not _is_pow2(n):
        raise ValueError(f"fwht requires a power-of-two last dimension, got {n}")
    if normalize:
        return _NormalizedFWHT.apply(x, n)
    return _fwht_last_dim(x)


class HadamardRotation(nn.Module):
    """Factorized O(d log d) Hadamard rotation along ``dim=-1`` (no d x d materialization).

    - ``transpose=False`` (LM head): ``forward(x) = x @ H.T``.
    - ``transpose=True`` (tied input embedding): ``forward(x) = x @ H``.
    """

    def __init__(self, d: int, dtype: Optional[torch.dtype] = None, transpose: bool = False) -> None:
        super().__init__()
        self.d = int(d)
        self.transpose = bool(transpose)
        self.plan = hadamard_transform_plan(self.d)
        for idx, (kind, order) in enumerate(self.plan):
            if kind != "dense":
                continue
            atom_dtype = torch.float64 if dtype == torch.float64 else torch.float32
            atom = _int_atom("dense", order).to(dtype=atom_dtype) / math.sqrt(order)
            if self.transpose:
                atom = atom.t().contiguous()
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


class HadaSmoothLinear(nn.Module):
    """Drop-in LM-head wrapper applying ``(h @ H.T) @ W.T + b`` during training.

    Folds losslessly at deployment via ``W_deploy = W @ H`` with zero runtime cost:
        ``(h @ H.T) @ W.T + b == h @ (W @ H).T + b``.
    """

    def __init__(self, lm_head: nn.Linear) -> None:
        super().__init__()
        if not isinstance(lm_head, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(lm_head)}")
        self.lm_head = lm_head
        self.rotator = HadamardRotation(lm_head.in_features, dtype=lm_head.weight.dtype, transpose=False)

    @property
    def in_features(self) -> int:
        return self.lm_head.in_features

    @property
    def out_features(self) -> int:
        return self.lm_head.out_features

    @property
    def weight(self) -> nn.Parameter:
        return self.lm_head.weight

    @weight.setter
    def weight(self, value: nn.Parameter) -> None:
        self.lm_head.weight = value

    def __setattr__(self, name: str, value) -> None:
        if name == "weight" and "_modules" in self.__dict__ and "lm_head" in self._modules:
            setattr(self._modules["lm_head"], "weight", value)
            return
        super().__setattr__(name, value)

    @property
    def bias(self) -> Optional[nn.Parameter]:
        return self.lm_head.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.rotator(x))

    @torch.no_grad()
    def to_folded_linear(self) -> nn.Linear:
        """Return a standard ``nn.Linear`` with ``W_deploy = W @ H`` (zero runtime overhead)."""
        d = self.lm_head.in_features
        acc_dtype = torch.float64 if self.lm_head.weight.dtype == torch.float64 else torch.float32
        H = build_hadamard_matrix(d, dtype=acc_dtype, device=self.lm_head.weight.device)
        folded = nn.Linear(
            self.lm_head.in_features,
            self.lm_head.out_features,
            bias=self.lm_head.bias is not None,
            device=self.lm_head.weight.device,
            dtype=self.lm_head.weight.dtype,
        )
        folded.weight.copy_((self.lm_head.weight.detach().to(acc_dtype) @ H).to(self.lm_head.weight.dtype))
        if self.lm_head.bias is not None:
            folded.bias.copy_(self.lm_head.bias.detach())
        return folded


class DualHadamardEmbedding(nn.Module):
    """Symmetric Dual-Hadamard tied-embedding wrapper computing ``W[ids] @ H``.

    Pairs with ``HadaSmoothLinear`` when input embeddings and LM head share the
    same weight tensor, so both fold offline into a single ``W_deploy = W @ H``.
    """

    def __init__(self, embedding: nn.Embedding) -> None:
        super().__init__()
        if not isinstance(embedding, nn.Embedding):
            raise TypeError(f"Expected nn.Embedding, got {type(embedding)}")
        self.embedding = embedding
        self.rotator = HadamardRotation(embedding.embedding_dim, dtype=embedding.weight.dtype, transpose=True)

    @property
    def num_embeddings(self) -> int:
        return self.embedding.num_embeddings

    @property
    def embedding_dim(self) -> int:
        return self.embedding.embedding_dim

    @property
    def weight(self) -> nn.Parameter:
        return self.embedding.weight

    @weight.setter
    def weight(self, value: nn.Parameter) -> None:
        self.embedding.weight = value

    def __setattr__(self, name: str, value) -> None:
        if name == "weight" and "_modules" in self.__dict__ and "embedding" in self._modules:
            setattr(self._modules["embedding"], "weight", value)
            return
        super().__setattr__(name, value)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.rotator(self.embedding(input_ids))

    @torch.no_grad()
    def to_folded_embedding(self) -> nn.Embedding:
        """Return a standard ``nn.Embedding`` with ``W_deploy = W @ H``."""
        d = self.embedding.embedding_dim
        acc_dtype = torch.float64 if self.embedding.weight.dtype == torch.float64 else torch.float32
        H = build_hadamard_matrix(d, dtype=acc_dtype, device=self.embedding.weight.device)
        folded = nn.Embedding(
            self.embedding.num_embeddings,
            self.embedding.embedding_dim,
            padding_idx=self.embedding.padding_idx,
            device=self.embedding.weight.device,
            dtype=self.embedding.weight.dtype,
        )
        folded.weight.copy_((self.embedding.weight.detach().to(acc_dtype) @ H).to(self.embedding.weight.dtype))
        return folded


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

    head_ptr = lm_head.weight.data_ptr()
    tied_embs = []
    if tied:
        if not isinstance(in_emb, nn.Embedding):
            raise ValueError("tied_embeddings=True requires an nn.Embedding input embedding module")
        tied_embs.append(in_emb)
    seen_ids = {id(m) for m in tied_embs}
    for _name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding) and mod.weight.data_ptr() == head_ptr and id(mod) not in seen_ids:
            tied_embs.append(mod)
            seen_ids.add(id(mod))

    _set_submodule(model, lm_head, HadaSmoothLinear(lm_head))
    for emb_mod in tied_embs:
        _set_submodule(model, emb_mod, DualHadamardEmbedding(emb_mod))
    return model


@torch.no_grad()
def fold_hadamard_weights(model: nn.Module) -> nn.Module:
    """Fold HadaSmooth offline ``W_deploy = W @ H`` and unwrap training modules.

    Supports passing either:
      - A standalone ``HadaSmoothLinear`` (returns folded ``nn.Linear``).
      - A standalone ``DualHadamardEmbedding`` (returns folded ``nn.Embedding``).
      - A full ``nn.Module`` model wrapped via ``apply_hadasmooth`` (folds in-place
        and preserves exact parameter tying when input and output weights share storage).
    """
    if isinstance(model, HadaSmoothLinear):
        return model.to_folded_linear()
    if isinstance(model, DualHadamardEmbedding):
        return model.to_folded_embedding()

    lm_wrapped = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if not isinstance(lm_wrapped, HadaSmoothLinear):
        lm_wrapped = next((m for m in model.modules() if isinstance(m, HadaSmoothLinear)), None)
    if lm_wrapped is None:
        return model

    d = lm_wrapped.lm_head.in_features
    acc_dtype = torch.float64 if lm_wrapped.lm_head.weight.dtype == torch.float64 else torch.float32
    H = build_hadamard_matrix(d, dtype=acc_dtype, device=lm_wrapped.lm_head.weight.device)
    emb_wrapped_list = [m for m in model.modules() if isinstance(m, DualHadamardEmbedding)]
    head_ptr = lm_wrapped.lm_head.weight.data_ptr()

    lm_wrapped.lm_head.weight.data.copy_(
        (lm_wrapped.lm_head.weight.data.to(acc_dtype) @ H).to(lm_wrapped.lm_head.weight.dtype)
    )
    _set_submodule(model, lm_wrapped, lm_wrapped.lm_head)

    folded_ptrs = {head_ptr}
    for emb_wrapped in emb_wrapped_list:
        emb_ptr = emb_wrapped.embedding.weight.data_ptr()
        if emb_ptr not in folded_ptrs:
            e_acc = torch.float64 if emb_wrapped.embedding.weight.dtype == torch.float64 else torch.float32
            He = H.to(device=emb_wrapped.embedding.weight.device, dtype=e_acc)
            emb_wrapped.embedding.weight.data.copy_(
                (emb_wrapped.embedding.weight.data.to(e_acc) @ He).to(emb_wrapped.embedding.weight.dtype)
            )
            folded_ptrs.add(emb_ptr)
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
                acc_dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
                g_f = g.to(dtype=acc_dtype)
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros(g.shape, dtype=acc_dtype, device=g.device)
                    v_shape = (g.shape[0],) + (1,) * (g.ndim - 1) if g.ndim >= 2 else (1,)
                    st["v"] = torch.zeros(v_shape, dtype=acc_dtype, device=g.device)
                st["step"] += 1
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                st["m"].mul_(b1).add_(g_f, alpha=1.0 - b1)
                g2 = g_f.pow(2).mean(dim=tuple(range(1, g_f.ndim)), keepdim=True) if g_f.ndim >= 2 else g_f.pow(2).mean()
                st["v"].mul_(b2).add_(g2, alpha=1.0 - b2)
                m_hat = st["m"] / (1.0 - b1 ** st["step"])
                v_hat = st["v"] / (1.0 - b2 ** st["step"])
                upd = (m_hat / v_hat.sqrt().add_(eps)).to(dtype=p.dtype)
                p.add_(upd, alpha=-lr)
        return loss
