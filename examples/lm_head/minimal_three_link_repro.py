#!/usr/bin/env python3
"""Minimal standalone PyTorch reproduction of the three-link causal mechanism
from "Incoherent Feedback: Decoupling Common-Mode Gradients at Softmax Boundaries"
(HadaSmooth).

Components provided for direct reuse in any PyTorch project:
  1. ``RowAdam``: rotation-equivariant (O(d)-equivariant) row-pooled AdamW for
     the LM head (Link-2 causal control).
  2. ``get_hadamard_matrix``, ``ToyTrunkAndHead``, & ``fold_hadasmooth_weight``:
     fixed orthonormal Hadamard rotation before the LM head (Link-3 cut) with
     exact zero-overhead inference folding ``W_folded = W @ H``.
  3. ``detach_only_linear``: mean-detached head call removing Term A from dL/dW
     while preserving exact forward logits and dL/dh (Link-1 cut).
  4. ``run_three_link_demo``: fast synthetic Zipf benchmark comparing all arms
     (baseline, detach_only, rowadam_freeze_gamma, hadasmooth,
     hadasmooth_freeze_gamma) in a
     few seconds on a single GPU or CPU.

Usage:
    python3 examples/lm_head/minimal_three_link_repro.py --steps 400
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)


def build_sylvester_hadamard(n: int, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """Normalized Sylvester Hadamard matrix H of power-of-two order n (H @ H.T = I)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Sylvester fallback requires power-of-two order, got {n}")
    h = torch.ones((1, 1), dtype=torch.float32)
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.kron(h, h2)
    return (h / math.sqrt(n)).to(device=device, dtype=dtype)


def get_hadamard_matrix(n: int, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """Return exact normalized Hadamard matrix H of order n (Megatron -> incoherent_feedback.lm_head -> Sylvester)."""
    try:
        from megatron.core.transformer.hadamard import build_hadamard_matrix

        return build_hadamard_matrix(n, dtype=dtype).to(device=device)
    except Exception:
        try:
            from incoherent_feedback.lm_head import build_hadamard_matrix

            return build_hadamard_matrix(n, dtype=dtype, device=device)
        except Exception:
            return build_sylvester_hadamard(n, dtype=dtype, device=device)


def fold_hadasmooth_weight(weight: torch.Tensor, hadamard_matrix: torch.Tensor) -> torch.Tensor:
    """Fold HadaSmooth into the LM head weight at inference: (h @ H.T) @ W.T == h @ (W @ H).T."""
    return (weight.float() @ hadamard_matrix.float().to(weight.device)).to(weight.dtype)


def detach_only_linear(h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Link-1 cut: exact forward logits, Term-B-only weight gradient dL/dW = sum r (h - mu)^T."""
    d = h.shape[-1]
    mu = h.reshape(-1, d).mean(dim=0).detach()
    return F.linear(h - mu, weight) + F.linear(mu.to(weight.dtype), weight.detach()).to(h.dtype)


class RowAdam(torch.optim.Optimizer):
    """Row-pooled AdamW optimizer that is strictly O(d)-equivariant along columns.

    Standard AdamW maintains a coordinate-wise second moment ``v[j, k]``, breaking
    rotational equivariance along the hidden dimension ``k`` (Link 2). ``RowAdam``
    pools the squared gradient across each row ``v_row[j] = mean_k(g[j, k]^2)``,
    preserving exact O(d) equivariance while matching AdamW's per-row gradient scale.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                acc_dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
                g_f = g.to(dtype=acc_dtype)
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros(p.shape, dtype=acc_dtype, device=p.device)
                    v_shape = (p.shape[0],) + (1,) * (p.ndim - 1) if p.ndim >= 2 else (1,)
                    state["exp_avg_sq"] = torch.zeros(v_shape, dtype=acc_dtype, device=p.device)
                state["step"] += 1
                step = state["step"]
                m = state["exp_avg"]
                v = state["exp_avg_sq"]

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                g_sq_row = (
                    g_f.pow(2).mean(dim=tuple(range(1, p.ndim)), keepdim=True)
                    if p.ndim >= 2
                    else g_f.pow(2).mean().reshape(1)
                )
                v.mul_(beta2).add_(g_sq_row, alpha=1.0 - beta2)

                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                denom = (v / bc2).sqrt().add_(eps)
                p.add_((m / denom).to(dtype=p.dtype), alpha=-lr / bc1)
        return loss


@torch.no_grad()
def _newton_schulz_step(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Simple 5-step Newton-Schulz polar orthogonalization (rotation-equivariant Muon update)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.T
    return x.to(grad.dtype)


class SimpleMuon(torch.optim.Optimizer):
    """Minimal rotation-equivariant Muon optimizer for 2-D trunk matrices."""

    def __init__(self, params, lr: float = 2e-2, momentum: float = 0.95, weight_decay: float = 0.01):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(mu).add_(p.grad)
                g = p.grad + mu * buf
                upd = _newton_schulz_step(g)
                scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd, alpha=-lr * scale)


class ToyTrunkAndHead(nn.Module):
    """Minimal residual trunk (Muon) + RMSNorm + LM head for three-link & tied-embedding demos."""

    def __init__(
        self,
        d: int,
        vocab: int,
        use_hadasmooth: bool = False,
        detach_head: bool = False,
        freeze_gamma: bool = False,
        tied_dual_hadamard: bool = False,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.w1 = nn.Linear(d, d, bias=False)
        self.w2 = nn.Linear(d, d, bias=False)
        self.final_ln = nn.RMSNorm(d)
        if freeze_gamma:
            self.final_ln.weight.requires_grad_(False)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.detach_head = detach_head
        self.tied_dual_hadamard = tied_dual_hadamard
        if tied_dual_hadamard:
            self.lm_head.weight = self.embed.weight
            use_hadasmooth = True
        if use_hadasmooth:
            self.register_buffer("H", get_hadamard_matrix(d, dtype=torch.float32), persistent=False)
        else:
            self.H = None

        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.normal_(self.w2.weight, std=0.02)
        if not tied_dual_hadamard:
            nn.init.normal_(self.lm_head.weight, std=0.02)

    def forward(self, x_ids: torch.Tensor):
        h = self.embed(x_ids)
        if self.tied_dual_hadamard and self.H is not None:
            # Symmetric Dual-Hadamard Tying: x0 = W[t] @ H, logits = (h @ H.T) @ W.T = h @ (W @ H).T
            h = h @ self.H.to(dtype=h.dtype, device=h.device)
        h = h + self.w2(F.silu(self.w1(h)))
        h_res = self.final_ln(h)
        h_head = F.linear(h_res, self.H.to(dtype=h_res.dtype, device=h_res.device)) if self.H is not None else h_res
        logits = detach_only_linear(h_head, self.lm_head.weight) if self.detach_head else self.lm_head(h_head)
        return logits, h, h_head


@torch.no_grad()
def _basis_metrics(h: torch.Tensor) -> Dict[str, float]:
    x = h.reshape(-1, h.shape[-1]).float()
    e_chan = (x * x).sum(0)
    e_tot = float(e_chan.sum().clamp_min(1e-12))
    mu = x.mean(0)
    mu_l1_top1 = float(mu.abs().max() / mu.abs().sum().clamp_min(1e-12))
    mvf = float((mu * mu).sum() / (e_tot / x.shape[0]))
    return {
        "top1_e": float(e_chan.max()) / e_tot,
        "mu_l1_top1": mu_l1_top1,
        "mvf": mvf,
        "max_abs": float(x.abs().max()),
    }


def run_three_link_demo(
    steps: int = 400,
    batch_size: int = 256,
    d: int = 128,
    vocab: int = 1024,
    zipf_s: float = 1.25,
    never_frac: float = 0.20,
    lr_head: float = 3e-3,
    lr_trunk: float = 2e-2,
    seed: int = 0,
    device: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """Run all 5 three-link arms on a synthetic Zipf corpus and return final metrics."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    n_active = int(vocab * (1.0 - never_frac))
    ranks = torch.arange(1, n_active + 1, dtype=torch.float64)
    probs = ranks.pow(-zipf_s)
    probs = (probs / probs.sum()).to(dtype=torch.float32, device=dev)

    # Fixed low-rank token-to-target transition so context helps while Zipf prior remains strong
    gen_data = torch.Generator(device="cpu").manual_seed(seed + 100)
    ctx_map = torch.randint(0, n_active, (vocab,), generator=gen_data).to(dev)

    arms = [
        ("baseline", False, False, False, False),
        ("detach_only", False, True, False, False),
        ("rowadam_freeze_gamma", False, False, True, True),
        ("hadasmooth", True, False, False, False),
        ("hadasmooth_freeze_gamma", True, False, False, True),
    ]
    results: Dict[str, Dict[str, float]] = {}

    for name, use_had, use_detach, use_rowadam, freeze_gamma in arms:
        torch.manual_seed(seed)
        model = ToyTrunkAndHead(
            d=d, vocab=vocab, use_hadasmooth=use_had, detach_head=use_detach, freeze_gamma=freeze_gamma
        ).to(dev)
        trunk_2d = [model.w1.weight, model.w2.weight]
        head_params = [model.lm_head.weight]
        other_adam = [model.embed.weight] + ([] if freeze_gamma else [model.final_ln.weight])

        opt_trunk = SimpleMuon(trunk_2d, lr=lr_trunk, weight_decay=0.01)
        opt_other = torch.optim.AdamW(other_adam, lr=lr_head, betas=(0.9, 0.95), weight_decay=0.1)
        opt_head = (
            RowAdam(head_params, lr=lr_head, betas=(0.9, 0.95), weight_decay=0.1)
            if use_rowadam
            else torch.optim.AdamW(head_params, lr=lr_head, betas=(0.9, 0.95), weight_decay=0.1)
        )

        g_step = torch.Generator(device=dev).manual_seed(seed + 999)
        last_loss = 0.0
        for _ in range(steps):
            x_ids = torch.multinomial(probs, batch_size, replacement=True, generator=g_step)
            use_ctx = torch.rand(batch_size, device=dev, generator=g_step) < 0.35
            y_zipf = torch.multinomial(probs, batch_size, replacement=True, generator=g_step)
            y_ids = torch.where(use_ctx, ctx_map[x_ids], y_zipf)

            opt_trunk.zero_grad()
            opt_other.zero_grad()
            opt_head.zero_grad()
            logits, h_pre_ln, h_head = model(x_ids)
            loss = F.cross_entropy(logits, y_ids)
            loss.backward()
            opt_trunk.step()
            opt_other.step()
            opt_head.step()
            last_loss = float(loss.item())

        with torch.no_grad():
            eval_x = torch.multinomial(probs, batch_size * 4, replacement=True, generator=g_step)
            eval_use_ctx = torch.rand(batch_size * 4, device=dev, generator=g_step) < 0.35
            eval_y = torch.where(eval_use_ctx, ctx_map[eval_x], torch.multinomial(probs, batch_size * 4, replacement=True, generator=g_step))
            logits, h_pre_ln, h_head = model(eval_x)
            eval_loss = float(F.cross_entropy(logits, eval_y).item())
            m_res = _basis_metrics(h_pre_ln)
            m_head = _basis_metrics(h_head)
            results[name] = {
                "loss": eval_loss,
                "res_top1_e": m_res["top1_e"],
                "head_top1_e": m_head["top1_e"],
                "res_mu_l1": m_res["mu_l1_top1"],
                "head_mu_l1": m_head["mu_l1_top1"],
                "res_mvf": m_res["mvf"],
                "res_max_abs": m_res["max_abs"],
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal PyTorch three-link causal demo for HadaSmooth.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--vocab", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    res = run_three_link_demo(
        steps=args.steps,
        batch_size=args.batch_size,
        d=args.d,
        vocab=args.vocab,
        seed=args.seed,
        device=args.device,
    )
    print(f"{'arm':24s} | {'loss':>6s} | {'res_top1':>8s} | {'head_top1':>9s} | {'res_mvf':>7s} | {'max|x|':>7s}")
    print("-" * 78)
    for arm, m in res.items():
        print(
            f"{arm:24s} | {m['loss']:6.3f} | {m['res_top1_e']:8.4f} | "
            f"{m['head_top1_e']:9.4f} | {m['res_mvf']:7.4f} | {m['res_max_abs']:7.2f}"
        )


if __name__ == "__main__":
    main()
