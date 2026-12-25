"""Standalone zero-dependency dynamic-warmup EMA token-mean centering for MoE routers.

Removes rank-1 common-mode Term A (delta_bar * mu^T) from linear Softmax MoE router
gradients during training via stop-gradient centering against a bias-corrected FP64
exponential moving average of the global token mean, and folds losslessly into a
standard linear pre-gating bias at deployment:
    W_r (h_t - mu_corr) + b_orig == W_r h_t + (b_orig - W_r mu_corr).

Scope (Proposition 2 — Shift-Invariance Boundary):
  Apply ``RouterEMACentering`` only to shift-invariant Softmax routers (e.g., No-Aux
  Softmax, Switch Softmax+Aux, 1-Shared+Top-7 Softmax). Do NOT apply it to pointwise
  non-shift-invariant Sigmoid+ALF routers, where centering erases the negative sparsity
  offset and causes common-mode row energy collapse.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

__all__ = ["RouterEMACentering"]


class _AccumOnceInBackward(torch.autograd.Function):
    """Identity autograd op that records a microbatch's exact token sum & count
    only during backward(), preventing double-counting under activation checkpointing
    (both use_reentrant=True and use_reentrant=False)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, owner: "RouterEMACentering", mb_sum_fp64: torch.Tensor, mb_count_fp64: torch.Tensor):
        ctx.owner = owner
        ctx.mb_sum_fp64 = mb_sum_fp64
        ctx.mb_count_fp64 = mb_count_fp64
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ctx.owner._add_local_stats(ctx.mb_sum_fp64, ctx.mb_count_fp64)
        return grad_output, None, None, None


class RouterEMACentering(nn.Module):
    """Dynamic-warmup bias-corrected FP64 EMA token-mean centering for Softmax MoE routers."""

    def __init__(
        self,
        hidden_size: int,
        *,
        beta_max: float = 0.99,
        warmup_offset: float = 5.0,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if not (0.0 < beta_max < 1.0):
            raise ValueError(f"beta_max must lie in (0, 1), got {beta_max}")
        if warmup_offset < 0.0:
            raise ValueError(f"warmup_offset must be non-negative, got {warmup_offset}")

        self.hidden_size = int(hidden_size)
        self.beta_max = float(beta_max)
        self.warmup_offset = float(warmup_offset)
        self.enabled = bool(enabled)

        # Persistent FP32/FP64/INT64 buffers for exact bias correction across checkpoints.
        self.register_buffer("ema_mean", torch.zeros(self.hidden_size, dtype=torch.float32), persistent=True)
        self.register_buffer("ema_zero_prod", torch.ones((), dtype=torch.float64), persistent=True)
        self.register_buffer("ema_step", torch.zeros((), dtype=torch.int64), persistent=True)

        # Non-persistent per-step FP64 accumulators.
        self._local_sum_fp64: Optional[torch.Tensor] = None
        self._local_count_fp64: Optional[torch.Tensor] = None

    def dynamic_beta(self, step_k: int) -> float:
        """Return beta_k = min(beta_max, 1 - 1 / (k + warmup_offset)) for k >= 1."""
        if step_k < 1:
            raise ValueError(f"step_k must be >= 1, got {step_k}")
        return min(self.beta_max, 1.0 - 1.0 / (float(step_k) + self.warmup_offset))

    def _add_local_stats(self, mb_sum_fp64: torch.Tensor, mb_count_fp64: torch.Tensor) -> None:
        if self._local_sum_fp64 is None or self._local_sum_fp64.device != mb_sum_fp64.device:
            self._local_sum_fp64 = mb_sum_fp64.clone()
            self._local_count_fp64 = mb_count_fp64.clone()
        else:
            self._local_sum_fp64.add_(mb_sum_fp64)
            self._local_count_fp64.add_(mb_count_fp64)

    def reset_accumulators(self) -> None:
        self._local_sum_fp64 = None
        self._local_count_fp64 = None

    def get_corrected_mean(self) -> torch.Tensor:
        """Return bias-corrected stop-gradient mean mu_corr in FP64."""
        if int(self.ema_step.item()) <= 0:
            return torch.zeros(self.hidden_size, dtype=torch.float64, device=self.ema_mean.device)
        denom = float(1.0 - float(self.ema_zero_prod.double().item()))
        if denom <= 0.0:
            return torch.zeros(self.hidden_size, dtype=torch.float64, device=self.ema_mean.device)
        return self.ema_mean.detach().double() / denom

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected last dim {self.hidden_size}, got {x.shape[-1]}")

        mu_corr = self.get_corrected_mean().to(device=x.device, dtype=x.dtype).detach()
        out = x - mu_corr

        if self.training and torch.is_grad_enabled():
            flat = x.detach().reshape(-1, self.hidden_size).double()
            mb_sum = flat.sum(dim=0)
            mb_count = torch.tensor(float(flat.shape[0]), dtype=torch.float64, device=x.device)
            if x.requires_grad:
                out = _AccumOnceInBackward.apply(out, self, mb_sum, mb_count)
            else:
                self._add_local_stats(mb_sum, mb_count)
        return out

    @torch.no_grad()
    def accumulate(self, x: torch.Tensor) -> None:
        """Explicitly accumulate token stats without autograd backward."""
        if not self.enabled:
            return
        flat = x.detach().reshape(-1, self.hidden_size).double()
        mb_sum = flat.sum(dim=0)
        mb_count = torch.tensor(float(flat.shape[0]), dtype=torch.float64, device=x.device)
        self._add_local_stats(mb_sum, mb_count)

    @torch.no_grad()
    def step(self, process_group: Optional[dist.ProcessGroup] = None) -> Optional[Dict[str, float]]:
        """Update EMA buffers from accumulated FP64 token stats (optional global all-reduce)."""
        if not self.enabled or self._local_count_fp64 is None:
            return None

        tot_sum = self._local_sum_fp64.clone()
        tot_count = self._local_count_fp64.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(tot_sum, op=dist.ReduceOp.SUM, group=process_group)
            dist.all_reduce(tot_count, op=dist.ReduceOp.SUM, group=process_group)

        count_val = float(tot_count.item())
        self.reset_accumulators()
        if count_val <= 0.0:
            return None

        mu_batch = tot_sum / count_val
        next_k = int(self.ema_step.item()) + 1
        beta_k = self.dynamic_beta(next_k)

        new_ema = beta_k * self.ema_mean.double().to(mu_batch.device) + (1.0 - beta_k) * mu_batch
        new_zp = float(self.ema_zero_prod.double().item()) * beta_k
        self.ema_mean.copy_(new_ema.to(device=self.ema_mean.device, dtype=torch.float32))
        self.ema_zero_prod.fill_(new_zp)
        self.ema_step.fill_(next_k)

        return {
            "step": float(next_k),
            "beta_k": beta_k,
            "token_count": count_val,
            "ema_zero_prod": new_zp,
            "mu_batch_norm": float(mu_batch.norm().item()),
        }

    @torch.no_grad()
    def fold_to_linear(self, router_linear: nn.Linear) -> nn.Linear:
        """Fold centering into a standard bias-enabled nn.Linear with zero runtime overhead."""
        if not isinstance(router_linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(router_linear)}")
        if router_linear.in_features != self.hidden_size:
            raise ValueError(
                f"router_linear.in_features={router_linear.in_features} != hidden_size={self.hidden_size}"
            )
        mu_corr = self.get_corrected_mean().to(device=router_linear.weight.device, dtype=torch.float64)
        w_fp64 = router_linear.weight.detach().double()
        b_shift = -(w_fp64 @ mu_corr)
        if router_linear.bias is not None:
            b_new = router_linear.bias.detach().double() + b_shift
        else:
            b_new = b_shift

        folded = nn.Linear(
            router_linear.in_features,
            router_linear.out_features,
            bias=True,
            device=router_linear.weight.device,
            dtype=router_linear.weight.dtype,
        )
        folded.weight.copy_(router_linear.weight.detach())
        folded.bias.copy_(b_new.to(dtype=router_linear.weight.dtype))
        return folded
