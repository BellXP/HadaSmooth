"""Token-mean-centered MoE TopKRouter with dynamic EMA warmup, exact DPxCPxSP
FP64 reduction, Float16Module dtype protection, exact linear folding, and
10-metric telemetry logging for 3B MoE router centering.

Integrates with Megatron-LM read-only (set MEGATRON_ARCHIVE_PATH). For pure PyTorch
with zero Megatron dependency, use ``from incoherent_feedback import RouterEMACentering``.
"""

from __future__ import annotations

import copy
import datetime as dt
import importlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.transformer.moe.moe_utils import (
    ProcessGroupCollection,
    router_gating_linear,
)
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import get_attr_wrapped_model, get_pg_size

CENTERING_MODES: Tuple[str, ...] = (
    "baseline",
    "learnable_bias",
    "batch_mean_centered",
    "ema_centered",
    "hadamard_router",
)

EARLY_LOG_STEPS: Tuple[int, ...] = (1, 5, 10, 20, 50, 100)


def _should_log_step(step: int, interval: int, force_log: bool = False) -> bool:
    if force_log or step in EARLY_LOG_STEPS:
        return True
    return interval > 0 and (step % interval == 0)

# Module-level runtime configuration (set by pretrain_moe_router.py)
_RUNTIME_CFG: Dict[str, Any] = {
    "centering_mode": "baseline",
    "telemetry_interval": 50,
    "telemetry_dir": None,
    "step_counter": 0,
    "last_step_ts": None,
    "collect_logits_stats": True,
    "last_val_loss": None,
    "tokens_per_step": None,
    "last_global_count": None,
}

# Sentinel references populated by patch_megatron_for_router_centering()
_ORIG_TOPK_ROUTER = TopKRouter
_ORIG_FINALIZE_MODEL_GRADS = None
_ORIG_EVAL_AND_PRINT = None
_PATCHED = False


def set_router_centering_config(
    centering_mode: str = "baseline",
    telemetry_interval: int = 50,
    telemetry_dir: Optional[str] = None,
    tokens_per_step: Optional[int] = None,
) -> None:
    if centering_mode not in CENTERING_MODES:
        raise ValueError(
            f"Unknown centering_mode={centering_mode!r}; expected one of {CENTERING_MODES}"
        )
    _RUNTIME_CFG["centering_mode"] = centering_mode
    _RUNTIME_CFG["telemetry_interval"] = int(telemetry_interval)
    _RUNTIME_CFG["telemetry_dir"] = telemetry_dir
    _RUNTIME_CFG["step_counter"] = 0
    _RUNTIME_CFG["last_step_ts"] = None
    _RUNTIME_CFG["collect_logits_stats"] = True
    _RUNTIME_CFG["last_val_loss"] = None
    _RUNTIME_CFG["tokens_per_step"] = tokens_per_step
    _RUNTIME_CFG["last_global_count"] = None
    if telemetry_dir:
        os.makedirs(telemetry_dir, exist_ok=True)


def get_router_centering_config() -> Dict[str, Any]:
    return dict(_RUNTIME_CFG)


def dynamic_ema_beta(step_k: int) -> float:
    """Exact dynamic warmup decay factor beta_k = min(0.99, 1 - 1 / (k + 5)) for k >= 1."""
    if step_k < 1:
        raise ValueError(f"step_k must be >= 1, got {step_k}")
    return min(0.99, 1.0 - 1.0 / (float(step_k) + 5.0))


def _is_rank0() -> bool:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return True


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _get_token_reduce_group(router: "TokenMeanCenteredTopKRouter"):
    """Exact non-duplicate DP x CP (or TP x DP x CP when sequence_parallel=True) group."""
    if not (dist.is_available() and dist.is_initialized()):
        return None
    if getattr(router.config, "sequence_parallel", False):
        grp = getattr(router, "tp_dp_cp_group", None)
        if grp is not None:
            return grp
        try:
            return parallel_state.get_tensor_and_data_parallel_group(
                with_context_parallel=True
            )
        except Exception:
            return dist.group.WORLD if not parallel_state.model_parallel_is_initialized() else None
    try:
        return parallel_state.get_data_parallel_group(with_context_parallel=True)
    except Exception:
        return dist.group.WORLD if not parallel_state.model_parallel_is_initialized() else None


def _safe_pg_size(group) -> int:
    if group is None:
        return 1
    try:
        return int(get_pg_size(group))
    except Exception:
        try:
            return int(dist.get_world_size(group=group))
        except Exception:
            return 1


class TokenMeanCenteredTopKRouter(TopKRouter):
    """TopKRouter with token-mean centering, exact dynamic EMA warmup, and bug guards A-D.

    Modes:
      - baseline: standard logits = W_r h
      - learnable_bias: logits = W_r h + b (b in AdamW, wd=0.0, strictly pre-activation)
      - batch_mean_centered: logits = W_r (h - sg(mu_mb)) with exact FP64 microbatch all_reduce
      - ema_centered: logits = W_r (h - sg(mu_corr)) with dynamic warmup beta_k and exact P_k
    """

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
        centering_mode: Optional[str] = None,
    ) -> None:
        mode = centering_mode if centering_mode is not None else _RUNTIME_CFG["centering_mode"]
        if mode not in CENTERING_MODES:
            raise ValueError(f"Unknown centering_mode={mode!r}; expected one of {CENTERING_MODES}")

        super().__init__(config=config, pg_collection=pg_collection, is_mtp_layer=is_mtp_layer)
        self.centering_mode: str = mode
        self._folded_mode: bool = False
        self._current_padding_mask: Optional[torch.Tensor] = None

        hidden_size = int(self.config.hidden_size)
        num_experts = int(self.config.num_moe_experts)
        dev = self.weight.device

        # Learnable pre-activation router bias (for learnable_bias mode).
        # Created even when --disable-bias-linear sets config.add_bias_linear=False.
        if self.centering_mode == "learnable_bias":
            if self.bias is None:
                self.bias = torch.nn.Parameter(
                    torch.zeros(num_experts, dtype=torch.float32, device=dev)
                )
            else:
                self.bias.data = torch.zeros(num_experts, dtype=torch.float32, device=dev)
            setattr(self.bias, "sequence_parallel", bool(self.config.sequence_parallel))
            # Ensure weight_decay=0.0 convention (Megatron also catches *.bias).
            setattr(self.bias, "no_weight_decay", True)

        # Persistent buffers for ema_centered mode (protected by Guard C).
        if self.centering_mode == "ema_centered":
            self.register_buffer(
                "ema_mean",
                torch.zeros(hidden_size, dtype=torch.float32, device=dev),
                persistent=True,
            )
            self.register_buffer(
                "ema_step",
                torch.zeros((), dtype=torch.int64, device=dev),
                persistent=True,
            )
            self.register_buffer(
                "ema_zero_prod",
                torch.ones((), dtype=torch.float64, device=dev),
                persistent=True,
            )
        else:
            self.ema_mean = None
            self.ema_step = None
            self.ema_zero_prod = None

        # Non-persistent normalized Hadamard matrix buffer for hadamard_router mode (0 extra params/state_dict keys).
        if self.centering_mode == "hadamard_router":
            from megatron.core.transformer.hadamard import build_hadamard_matrix

            H_mat = build_hadamard_matrix(hidden_size, dtype=torch.float32).to(device=dev)
            self.register_buffer("_hadamard_mat", H_mat, persistent=False)
        else:
            self._hadamard_mat = None

        # Guard A: activation checkpointing recompute & eval double-count guard
        self._awaiting_bwd: bool = False
        self._last_fwd_should_accum: bool = False
        self._delta_pending_count: int = 0

        # Transient FP64 accumulators (reset after each optimizer step in finalize_model_grads)
        self._local_sum_fp64: Optional[torch.Tensor] = None
        self._local_count_fp64: Optional[torch.Tensor] = None
        self._local_sq_norm_sum_fp64: Optional[torch.Tensor] = None
        self._local_tokens_per_expert_fp64: Optional[torch.Tensor] = None
        self._local_delta_sum_fp64: Optional[torch.Tensor] = None

        # Previous step snapshots (CPU FP64) for exact 1-step bias & intercept race
        self._prev_w_cpu: Optional[torch.Tensor] = None
        self._prev_b_cpu: Optional[torch.Tensor] = None
        self._prev_b_dyn_cpu: Optional[torch.Tensor] = None
        self._prev_snapshot_step: Optional[int] = None

        # Transient telemetry accumulators for logit-norm denominator (computed on active steps)
        self._local_centered_logit_norm_sum: float = 0.0
        self._local_centered_logit_norm_sq_sum: float = 0.0
        self._local_centered_logit_norm_count: int = 0
        self._local_centered_logit_std_fallback: Optional[float] = None
        self._local_centered_logit_sum_vec: Optional[torch.Tensor] = None
        self._local_mu_corr_used_fp64: Optional[torch.Tensor] = None

        # Cached scalars from most recent step_ema()
        self._last_global_count_fp64: float = 0.0
        self._last_mu_batch_fp64: Optional[torch.Tensor] = None
        self._last_ema_lag_ratio: float = 0.0
        self._last_rho_mean: float = 0.0
        self._last_max_to_mean_load: float = 0.0
        self._last_dead_expert_frac: float = 0.0
        self._last_low_load_expert_frac: float = 0.0
        self._last_parasitic_logit_ratio: float = 0.0
        self._last_raw_W_mu_ratio: float = 0.0

    # ------------------------------------------------------------------
    # Guard C: protect FP32/FP64/INT64 buffers from Float16Module casts
    # ------------------------------------------------------------------
    def _restore_protected_dtypes(self) -> None:
        for attr, target_dtype in (
            ("expert_bias", torch.float32),
            ("local_tokens_per_expert", torch.float32),
            ("global_tokens_per_expert", torch.float32),
            ("ga_steps", torch.float32),
            ("_hadamard_mat", torch.float32),
            ("ema_mean", torch.float32),
            ("ema_zero_prod", torch.float64),
            ("ema_step", torch.int64),
        ):
            t = getattr(self, attr, None)
            if t is not None and t.dtype != target_dtype:
                t.data = t.data.to(target_dtype)
        if self.centering_mode == "learnable_bias" and self.bias is not None and not self._folded_mode:
            if self.bias.dtype != torch.float32:
                self.bias.data = self.bias.data.to(torch.float32)

    def _maintain_float32_expert_bias(self) -> None:
        super()._maintain_float32_expert_bias()
        self._restore_protected_dtypes()

    def _apply(self, fn):
        """Allow device moves via .to()/.cuda()/.cpu() while preventing bf16/fp16 downcast
        of ema_mean (fp32), ema_zero_prod (fp64), ema_step (int64), expert_bias (fp32),
        and learnable_bias self.bias (fp32)."""
        protected_dtypes: Dict[str, torch.dtype] = {}
        for attr, target_dtype in (
            ("expert_bias", torch.float32),
            ("local_tokens_per_expert", torch.float32),
            ("global_tokens_per_expert", torch.float32),
            ("ga_steps", torch.float32),
            ("_hadamard_mat", torch.float32),
            ("ema_mean", torch.float32),
            ("ema_zero_prod", torch.float64),
            ("ema_step", torch.int64),
        ):
            t = getattr(self, attr, None)
            if t is not None:
                protected_dtypes[attr] = target_dtype
        if getattr(self, "centering_mode", None) == "learnable_bias" and getattr(self, "bias", None) is not None:
            protected_dtypes["bias"] = torch.float32

        result = super()._apply(fn)

        for attr, target_dtype in protected_dtypes.items():
            t = getattr(self, attr, None)
            if t is not None and t.dtype != target_dtype:
                t.data = t.data.to(dtype=target_dtype)
        return result

    def bfloat16(self):
        res = super().bfloat16()
        self._restore_protected_dtypes()
        return res

    def half(self):
        res = super().half()
        self._restore_protected_dtypes()
        return res

    def _load_from_state_dict(self, *args, **kwargs):
        self._maintain_float32_expert_bias()
        ret = super()._load_from_state_dict(*args, **kwargs)
        self._maintain_float32_expert_bias()
        return ret

    def _save_to_state_dict(self, *args, **kwargs):
        self._maintain_float32_expert_bias()
        return super()._save_to_state_dict(*args, **kwargs)

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: Tuple[Tuple[int, int, int], ...] = (),
        metadata: Optional[dict] = None,
    ):
        self._maintain_float32_expert_bias()
        ssd = super().sharded_state_dict(
            prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata
        )
        # Verify required EMA buffers are explicitly present as replicated ShardedTensors.
        if self.centering_mode == "ema_centered":
            for buf_name, expected_dtype in (
                ("ema_mean", torch.float32),
                ("ema_step", torch.int64),
                ("ema_zero_prod", torch.float64),
            ):
                full_key = f"{prefix}{buf_name}"
                assert full_key in ssd, f"Missing EMA key {full_key!r} in sharded_state_dict!"
                assert ssd[full_key].dtype == expected_dtype, (
                    f"EMA key {full_key!r} has wrong dtype {ssd[full_key].dtype}, "
                    f"expected {expected_dtype}"
                )
        return ssd

    # ------------------------------------------------------------------
    # EMA helpers
    # ------------------------------------------------------------------
    def get_ema_mean_corrected(self) -> torch.Tensor:
        if self.centering_mode != "ema_centered" or self.ema_mean is None:
            return torch.zeros(
                self.config.hidden_size, dtype=torch.float32, device=self.weight.device
            )
        step = int(self.ema_step.item())
        if step <= 0:
            return torch.zeros_like(self.ema_mean, dtype=torch.float32)
        denom = 1.0 - float(self.ema_zero_prod.item())
        if denom <= 0.0:
            return torch.zeros_like(self.ema_mean, dtype=torch.float32)
        return (self.ema_mean.to(torch.float64) / denom).to(torch.float32)

    def reset_temporary_accumulators(self) -> None:
        self._awaiting_bwd = False
        self._last_fwd_should_accum = False
        self._delta_pending_count = 0
        if self._local_sum_fp64 is not None:
            self._local_sum_fp64.zero_()
        if self._local_count_fp64 is not None:
            self._local_count_fp64.zero_()
        if self._local_sq_norm_sum_fp64 is not None:
            self._local_sq_norm_sum_fp64.zero_()
        if self._local_tokens_per_expert_fp64 is not None:
            self._local_tokens_per_expert_fp64.zero_()
        if self._local_delta_sum_fp64 is not None:
            self._local_delta_sum_fp64.zero_()
        self._local_centered_logit_norm_sum = 0.0
        self._local_centered_logit_norm_sq_sum = 0.0
        self._local_centered_logit_norm_count = 0
        self._local_mu_corr_used_fp64 = None

    def _ensure_accumulators(self, device: torch.device) -> None:
        d = int(self.config.hidden_size)
        e = int(self.config.num_moe_experts)
        if self._local_sum_fp64 is None or self._local_sum_fp64.device != device:
            self._local_sum_fp64 = torch.zeros(d, dtype=torch.float64, device=device)
            self._local_count_fp64 = torch.zeros((), dtype=torch.float64, device=device)
            self._local_sq_norm_sum_fp64 = torch.zeros((), dtype=torch.float64, device=device)
            self._local_tokens_per_expert_fp64 = torch.zeros(e, dtype=torch.float64, device=device)
            self._local_delta_sum_fp64 = torch.zeros(e, dtype=torch.float64, device=device)

    def _router_dtype_for(self, input: torch.Tensor) -> torch.dtype:
        router_dtype = input.dtype
        if self.config.moe_router_dtype == "fp32":
            router_dtype = torch.float32
        elif self.config.moe_router_dtype == "fp64":
            router_dtype = torch.float64
        return router_dtype

    def _safe_gating_linear(
        self,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        router_dtype: torch.dtype,
    ) -> torch.Tensor:
        if inp.is_cuda:
            # Always pass bias=None to TE router_gating_linear: passing non-None bias into
            # te_general_gemm(..., out_dtype=fp32) triggers TE 2.16 cuBLASLt output corruption
            # and moe_utils.py bf16 grad_bias truncation. Add bias outside in router_dtype.
            out = router_gating_linear(inp, weight, None, router_dtype)
            if bias is not None:
                out = out + bias.to(router_dtype)
            return out
        # CPU fallback for unit tests (TE general_gemm is CUDA-only).
        inp_r = inp.to(router_dtype)
        w_r = weight.to(router_dtype)
        out = torch.matmul(inp_r, w_r.t())
        if bias is not None:
            out = out + bias.to(router_dtype)
        return out

    # ------------------------------------------------------------------
    # Forward / Gating / Routing
    # ------------------------------------------------------------------
    def gating(self, input: torch.Tensor) -> torch.Tensor:
        if self.weight.device.type == "cpu" and input.is_cuda:
            self.weight.data = self.weight.data.to(device=input.device)
        if self.bias is not None and self.bias.device.type == "cpu" and input.is_cuda:
            self.bias.data = self.bias.data.to(device=input.device)
        if self.ema_mean is not None and self.ema_mean.device != input.device:
            self.ema_mean.data = self.ema_mean.data.to(device=input.device)
            self.ema_step.data = self.ema_step.data.to(device=input.device)
            self.ema_zero_prod.data = self.ema_zero_prod.data.to(device=input.device)
        if self._hadamard_mat is not None and self._hadamard_mat.device != input.device:
            self._hadamard_mat.data = self._hadamard_mat.data.to(device=input.device)

        router_dtype = self._router_dtype_for(input)
        h = input.reshape(-1, input.shape[-1])
        padding_mask = self._current_padding_mask

        # Capture grad-enabled state BEFORE entering torch.no_grad()!
        # Guard A: accumulate strictly once per microbatch during train fwd+bwd,
        # never on eval or activation-checkpointing recomputation.
        should_accum = (
            self.training and torch.is_grad_enabled() and not self._awaiting_bwd
        )
        grad_enabled_now = torch.is_grad_enabled()

        with torch.no_grad():
            h_fp64 = h.detach().to(torch.float64)
            if padding_mask is not None:
                valid = (~padding_mask).reshape(-1)
                h_valid = h_fp64[valid]
            else:
                h_valid = h_fp64
            local_count = float(h_valid.shape[0])
            if local_count > 0.0:
                local_sum = h_valid.sum(dim=0)
                local_sq_norm = (h_valid * h_valid).sum()
            else:
                local_sum = torch.zeros(h.shape[-1], dtype=torch.float64, device=h.device)
                local_sq_norm = torch.zeros((), dtype=torch.float64, device=h.device)

            self._last_fwd_should_accum = should_accum
            if should_accum:
                self._ensure_accumulators(h.device)
                self._local_sum_fp64.add_(local_sum)
                self._local_count_fp64.add_(local_count)
                self._local_sq_norm_sum_fp64.add_(local_sq_norm)
                self._awaiting_bwd = True
                self._delta_pending_count += 1

        # Compute centered input according to mode.
        if self._folded_mode:
            logits = self._safe_gating_linear(input, self.weight, self.bias, router_dtype)
        elif self.centering_mode == "baseline":
            logits = self._safe_gating_linear(input, self.weight, None, router_dtype)
        elif self.centering_mode == "learnable_bias":
            logits = self._safe_gating_linear(input, self.weight, self.bias, router_dtype)
        elif self.centering_mode == "batch_mean_centered":
            with torch.no_grad():
                buf = torch.empty(h.shape[-1] + 1, dtype=torch.float64, device=h.device)
                buf[:-1].copy_(local_sum)
                buf[-1].fill_(local_count)
                grp = _get_token_reduce_group(self)
                if grp is not None and _safe_pg_size(grp) > 1:
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=grp)
                global_mb_count = buf[-1].clamp_min(1.0)
                mu_mb = (buf[:-1] / global_mb_count).detach()
            centered = input - mu_mb.to(input.dtype)
            logits = self._safe_gating_linear(centered, self.weight, None, router_dtype)
        elif self.centering_mode == "ema_centered":
            with torch.no_grad():
                mu_corr = self.get_ema_mean_corrected().detach()
                if should_accum:
                    self._local_mu_corr_used_fp64 = mu_corr.to(torch.float64).clone()
            centered = input - mu_corr.to(input.dtype)
            logits = self._safe_gating_linear(centered, self.weight, None, router_dtype)
        elif self.centering_mode == "hadamard_router":
            H_mat = self._hadamard_mat.to(device=input.device, dtype=input.dtype)
            h_rot = torch.nn.functional.linear(input, H_mat)
            logits = self._safe_gating_linear(h_rot, self.weight, None, router_dtype)
        else:
            raise ValueError(f"Unsupported centering_mode={self.centering_mode!r}")

        # Always register the backward hook whenever training+grad_enabled so that under
        # PyTorch's use_reentrant=False activation checkpointing (where the 1st forward
        # tensor is discarded and only the recomputed forward tensor runs backward),
        # the hook on the recomputed logits still fires to reset _awaiting_bwd=False AND
        # accumulate S_delta = sum_t grad_logits_t strictly once per microbatch!
        if self.training and torch.is_grad_enabled() and logits.requires_grad:
            _pm_flat = padding_mask.reshape(-1) if padding_mask is not None else None

            def _logits_bwd_hook(_grad):
                self._awaiting_bwd = False
                if self._delta_pending_count > 0 and _grad is not None:
                    self._delta_pending_count -= 1
                    with torch.no_grad():
                        g2d = _grad.detach().reshape(-1, _grad.shape[-1]).to(torch.float64)
                        if _pm_flat is not None:
                            g2d = g2d[~_pm_flat.to(g2d.device)]
                        self._ensure_accumulators(g2d.device)
                        self._local_delta_sum_fp64.add_(g2d.sum(dim=0))

            logits.register_hook(_logits_bwd_hook)

        # Lightweight telemetry denominator collection on active telemetry steps only.
        if (
            should_accum
            and _RUNTIME_CFG.get("collect_logits_stats", True)
            and local_count > 0.0
        ):
            with torch.no_grad():
                mu_local = (local_sum / local_count).to(torch.float32)
                h_c = (h_valid.to(torch.float32) - mu_local)
                if self.centering_mode == "hadamard_router" and not self._folded_mode:
                    h_c = torch.nn.functional.linear(
                        h_c, self._hadamard_mat.to(device=h_c.device, dtype=torch.float32)
                    )
                w_fp32 = self.weight.detach().to(torch.float32)
                l_c = torch.matmul(h_c, w_fp32.t())
                norms = l_c.norm(dim=-1)
                self._local_centered_logit_norm_sum += float(norms.sum().item())
                self._local_centered_logit_norm_sq_sum += float((norms * norms).sum().item())
                self._local_centered_logit_norm_count += int(norms.numel())

        return logits

    def routing(self, logits: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        probs, routing_map = super().routing(logits, padding_mask=padding_mask)
        if self._last_fwd_should_accum:
            with torch.no_grad():
                self._ensure_accumulators(routing_map.device)
                rm = routing_map
                if padding_mask is not None:
                    rm = routing_map & (~padding_mask.reshape(-1)).unsqueeze(-1)
                self._local_tokens_per_expert_fp64.add_(rm.sum(dim=0).to(torch.float64))
        return probs, routing_map

    def forward(self, input: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        self._current_padding_mask = padding_mask
        try:
            return super().forward(input, padding_mask=padding_mask)
        finally:
            self._current_padding_mask = None


# ------------------------------------------------------------------
# Zero-cost exact deployment folding
# ------------------------------------------------------------------
def export_folded_router(router: TokenMeanCenteredTopKRouter) -> TokenMeanCenteredTopKRouter:
    """Fold b_fold = -W_r^fp32 @ mu_corr^fp32 strictly inside linear gating()
    BEFORE softmax/sigmoid. NEVER touches post-sigmoid expert_bias!"""
    folded = TokenMeanCenteredTopKRouter(
        config=router.config,
        pg_collection=ProcessGroupCollection(
            tp=router.tp_group,
            cp=router.cp_group,
            tp_cp=router.tp_cp_group,
            tp_dp_cp=router.tp_dp_cp_group,
        ),
        is_mtp_layer=router.is_mtp_layer,
        centering_mode="baseline",
    )
    folded.layer_number = router.layer_number
    folded.training = router.training
    folded._folded_mode = True

    with torch.no_grad():
        folded.weight.data = router.weight.detach().clone()
        dev = folded.weight.device
        if router.centering_mode == "ema_centered":
            w_fp64 = router.weight.detach().to(torch.float64)
            mu_corr_fp64 = router.get_ema_mean_corrected().to(torch.float64).to(dev)
            b_fold = -(w_fp64 @ mu_corr_fp64).to(torch.float32)
            folded.bias = torch.nn.Parameter(b_fold, requires_grad=False)
        elif router.centering_mode == "hadamard_router":
            H_fp64 = router._hadamard_mat.detach().to(device=dev, dtype=torch.float64)
            w_dep = (router.weight.detach().to(torch.float64) @ H_fp64).to(router.weight.dtype)
            folded.weight.data = w_dep
            folded.bias = None
        elif router.bias is not None:
            folded.bias = torch.nn.Parameter(router.bias.detach().clone(), requires_grad=False)
        else:
            folded.bias = None

        if getattr(router, "expert_bias", None) is not None and folded.expert_bias is not None:
            folded.expert_bias.data = router.expert_bias.detach().to(
                device=dev, dtype=torch.float32
            ).clone()
        if getattr(folded, "local_tokens_per_expert", None) is not None:
            folded.local_tokens_per_expert.data = folded.local_tokens_per_expert.data.to(
                device=dev
            )
    return folded


# ------------------------------------------------------------------
# Model discovery & Guard D
# ------------------------------------------------------------------
def collect_routers(model: Any) -> List[TokenMeanCenteredTopKRouter]:
    chunks = model if isinstance(model, (list, tuple)) else [model]
    routers: List[TokenMeanCenteredTopKRouter] = []
    seen = set()
    for chunk in chunks:
        mods_fn = get_attr_wrapped_model(chunk, "modules", allow_none=True)
        if mods_fn is None:
            mods_iter = chunk.modules()
        else:
            mods_iter = mods_fn()
        for m in mods_iter:
            if isinstance(m, TokenMeanCenteredTopKRouter) and id(m) not in seen:
                seen.add(id(m))
                routers.append(m)
    routers.sort(
        key=lambda r: (
            1 if getattr(r, "is_mtp_layer", False) else 0,
            -1 if r.layer_number is None else int(r.layer_number),
        )
    )
    return routers


def _iter_optimizer_param_groups(optimizer: Any) -> List[dict]:
    groups: List[dict] = []
    if optimizer is None:
        return groups
    if hasattr(optimizer, "chained_optimizers"):
        for sub in optimizer.chained_optimizers:
            groups.extend(_iter_optimizer_param_groups(sub))
        return groups
    inner = getattr(optimizer, "optimizer", None)
    if inner is not None and hasattr(inner, "param_groups"):
        groups.extend(inner.param_groups)
    elif hasattr(optimizer, "param_groups"):
        groups.extend(optimizer.param_groups)
    return groups


def _iter_sub_optimizers(optimizer: Any) -> List[Any]:
    if optimizer is None:
        return []
    if hasattr(optimizer, "chained_optimizers"):
        out: List[Any] = []
        for sub in optimizer.chained_optimizers:
            out.extend(_iter_sub_optimizers(sub))
        return out
    return [optimizer]


def _get_dp_cp_group_safe():
    if not (dist.is_available() and dist.is_initialized()):
        return None
    try:
        return parallel_state.get_data_parallel_group(with_context_parallel=True)
    except Exception:
        return dist.group.WORLD


def assert_routers_in_adamw(model: Any, optimizer: Any) -> Dict[str, Any]:
    """Guard D (DP-shard aware): Assert NO router.weight (or router.bias) resides in a
    Muon (use_muon=True) param group, AND globally across DPxCP ALL routers reside in
    AdamW (handles DistributedOptimizer where each rank owns only 1/DP shard!)."""
    routers = collect_routers(model)
    assert len(routers) > 0, "Guard D failed: no TokenMeanCenteredTopKRouter instances found!"
    router_idx_by_wid = {id(r.weight): idx for idx, r in enumerate(routers)}
    router_idx_by_bid = {
        id(r.bias): idx for idx, r in enumerate(routers) if getattr(r, "bias", None) is not None
    }
    num_routers = len(routers)
    dev = routers[0].weight.device

    local_muon_mask = torch.zeros(num_routers, dtype=torch.int64, device=dev)
    local_adamw_mask = torch.zeros(num_routers, dtype=torch.int64, device=dev)
    local_bias_muon_mask = torch.zeros(num_routers, dtype=torch.int64, device=dev)
    muon_hits = []
    total_muon_groups = 0
    total_adamw_groups = 0

    for sub in _iter_sub_optimizers(optimizer):
        inner = getattr(sub, "optimizer", None)
        inner_groups = (
            getattr(inner, "param_groups", None)
            if inner is not None
            else getattr(sub, "param_groups", None)
        )
        if not inner_groups:
            continue
        for gi, g in enumerate(inner_groups):
            is_muon = bool(g.get("use_muon", False))
            if is_muon:
                total_muon_groups += 1
            else:
                total_adamw_groups += 1
            for p in g.get("params", []):
                if id(p) in router_idx_by_wid:
                    ridx = router_idx_by_wid[id(p)]
                    if is_muon:
                        local_muon_mask[ridx] = 1
                        muon_hits.append((gi, routers[ridx].layer_number, tuple(p.shape)))
                    else:
                        local_adamw_mask[ridx] = 1
                if id(p) in router_idx_by_bid and is_muon:
                    ridx = router_idx_by_bid[id(p)]
                    local_bias_muon_mask[ridx] = 1
                    muon_hits.append((gi, f"{routers[ridx].layer_number}.bias", tuple(p.shape)))

        # DistributedOptimizer / Float16OptimizerWithFloat16Params map inner_groups 1:1
        # to model_float16_groups / float16_groups (bf16 weights) AND model_fp32_groups
        # (fp32 router.bias). Each DP rank only holds its local 1/DP shard!
        for grp_attr in ("model_float16_groups", "float16_groups", "model_fp32_groups"):
            m_groups = getattr(sub, grp_attr, None)
            if m_groups is None or len(m_groups) != len(inner_groups):
                continue
            for gi, (m_grp, inner_grp) in enumerate(zip(m_groups, inner_groups)):
                is_muon = bool(inner_grp.get("use_muon", False))
                for p in m_grp:
                    if id(p) in router_idx_by_wid:
                        ridx = router_idx_by_wid[id(p)]
                        if is_muon:
                            local_muon_mask[ridx] = 1
                            muon_hits.append((gi, routers[ridx].layer_number, tuple(p.shape)))
                        else:
                            local_adamw_mask[ridx] = 1
                    if id(p) in router_idx_by_bid and is_muon:
                        ridx = router_idx_by_bid[id(p)]
                        local_bias_muon_mask[ridx] = 1
                        muon_hits.append((gi, f"{routers[ridx].layer_number}.bias", tuple(p.shape)))

    if muon_hits:
        raise AssertionError(
            f"Guard D FAILED! Router param(s) found in Muon param group(s): {muon_hits}. "
            f"Ensure --muon-excluded-param-name-patterns includes *router*!"
        )

    # P0-1 FIX: Aggregate ownership across dp_cp_group so ranks owning 0/L router shards
    # under DistributedOptimizer do not falsely fail, AND we globally prove ALL L/L
    # router weights reside in AdamW (0 in Muon)!
    global_muon_mask = local_muon_mask.clone()
    global_adamw_mask = local_adamw_mask.clone()
    global_bias_muon_mask = local_bias_muon_mask.clone()
    dp_grp = _get_dp_cp_group_safe()
    if dp_grp is not None and _safe_pg_size(dp_grp) > 1:
        dist.all_reduce(global_muon_mask, op=dist.ReduceOp.MAX, group=dp_grp)
        dist.all_reduce(global_adamw_mask, op=dist.ReduceOp.MAX, group=dp_grp)
        dist.all_reduce(global_bias_muon_mask, op=dist.ReduceOp.MAX, group=dp_grp)

    global_muon_hits = int(global_muon_mask.sum().item()) + int(global_bias_muon_mask.sum().item())
    global_adamw_hits = int(global_adamw_mask.sum().item())
    if global_muon_hits > 0:
        raise AssertionError(
            f"Guard D FAILED globally! {global_muon_hits} router param(s) in Muon across DP!"
        )
    if total_muon_groups > 0 and global_adamw_hits != num_routers:
        raise AssertionError(
            f"Guard D WARNING/FAIL: {total_muon_groups} Muon group(s) present, "
            f"but globally only {global_adamw_hits}/{num_routers} router weights matched in AdamW groups!"
        )

    summary = {
        "num_routers": num_routers,
        "num_muon_groups": total_muon_groups,
        "num_adamw_groups": total_adamw_groups,
        "local_adamw_router_matches": int(local_adamw_mask.sum().item()),
        "adamw_router_matches": global_adamw_hits,
        "muon_router_matches": global_muon_hits,
    }
    if _is_rank0():
        print(f"[Guard D OK] {json.dumps(summary)}", flush=True)
    return summary


# ------------------------------------------------------------------
# Telemetry math helpers
# ------------------------------------------------------------------
def _compute_r_sigma1_fp64(mat: Optional[torch.Tensor]) -> float:
    if mat is None:
        return 0.0
    g = mat.detach().to(torch.float64)
    frob_sq = float((g * g).sum().item())
    if frob_sq <= 0.0 or not math.isfinite(frob_sq):
        return 0.0
    s = torch.linalg.svdvals(g)
    sigma1_sq = float((s[0] * s[0]).item()) if s.numel() > 0 else 0.0
    return sigma1_sq / frob_sq


def _compute_expert_cos_sim_fp64(weight: torch.Tensor) -> float:
    w = weight.detach().to(torch.float64)
    e = w.shape[0]
    if e <= 1:
        return 0.0
    norms = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    wn = w / norms
    gram = torch.matmul(wn, wn.t()).abs()
    mask = ~torch.eye(e, dtype=torch.bool, device=gram.device)
    return float(gram[mask].mean().item())


def _safe_mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def _append_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


def _write_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def gather_dp_averaged_router_grads(
    model: Any,
    num_tokens: Optional[torch.Tensor] = None,
) -> Tuple[Optional[List[Optional[torch.Tensor]]], Optional[List[Optional[torch.Tensor]]]]:
    """P0-2 FIX: Pack local un-reduced router weight/bias grads BEFORE finalize_model_grads
    runs reduce_scatter + 1/DP bucket scaling, all-reduce SUM across the exact DPxCP(xSP)
    reduce group, and divide by group size (matching Megatron DDP's averaged main_grad).
    Never mutates Megatron's bucket.grad_data!"""
    routers = collect_routers(model)
    if not routers:
        return None, None
    num_layers = len(routers)
    e = int(routers[0].config.num_moe_experts)
    d = int(routers[0].config.hidden_size)
    dev = routers[0].weight.device

    w_buf = torch.zeros((num_layers, e, d), dtype=torch.float32, device=dev)
    b_buf = torch.zeros((num_layers, e), dtype=torch.float32, device=dev)
    has_w = torch.zeros(num_layers, dtype=torch.int64, device=dev)
    has_b = torch.zeros(num_layers, dtype=torch.int64, device=dev)

    for idx, r in enumerate(routers):
        gw = getattr(r.weight, "main_grad", None)
        if gw is None:
            gw = r.weight.grad
        if gw is not None:
            w_buf[idx].copy_(gw.detach().to(device=dev, dtype=torch.float32))
            has_w[idx] = 1
        if getattr(r, "bias", None) is not None:
            gb = getattr(r.bias, "main_grad", None)
            if gb is None:
                gb = r.bias.grad
            if gb is not None:
                b_buf[idx].copy_(gb.detach().to(device=dev, dtype=torch.float32))
                has_b[idx] = 1

    reduce_group = _get_token_reduce_group(routers[0])
    reduce_pg_size = _safe_pg_size(reduce_group)
    if reduce_group is not None and reduce_pg_size > 1:
        dist.all_reduce(w_buf, op=dist.ReduceOp.SUM, group=reduce_group)
        dist.all_reduce(b_buf, op=dist.ReduceOp.SUM, group=reduce_group)
        dist.all_reduce(has_w, op=dist.ReduceOp.MAX, group=reduce_group)
        dist.all_reduce(has_b, op=dist.ReduceOp.MAX, group=reduce_group)

    if num_tokens is not None:
        nt_clone = num_tokens.detach().clone().to(device=dev, dtype=torch.float64)
        dp_grp = _get_dp_cp_group_safe()
        if dp_grp is not None and _safe_pg_size(dp_grp) > 1:
            dist.all_reduce(nt_clone, op=dist.ReduceOp.SUM, group=dp_grp)
        denom = float(nt_clone.item()) if float(nt_clone.item()) > 0.0 else float(max(reduce_pg_size, 1))
    else:
        denom = float(max(reduce_pg_size, 1))

    w_buf.div_(denom)
    b_buf.div_(denom)
    w_list: List[Optional[torch.Tensor]] = [
        w_buf[i] if int(has_w[i].item()) > 0 else None for i in range(num_layers)
    ]
    b_list: List[Optional[torch.Tensor]] = [
        b_buf[i] if int(has_b[i].item()) > 0 else None for i in range(num_layers)
    ]
    return w_list, b_list


# ------------------------------------------------------------------
# Core per-step EMA update + single coalesced DPxCPxSP FP64 all_reduce
# + 10-metric telemetry logging
# ------------------------------------------------------------------
def step_all_routers_ema_and_telemetry(
    model: Any,
    config: Optional[Any] = None,
    iteration: Optional[int] = None,
    val_loss: Optional[float] = None,
    force_log: bool = False,
    telemetry_dir: Optional[str] = None,
    telemetry_interval: Optional[int] = None,
    reduced_weight_grads: Optional[Sequence[Optional[torch.Tensor]]] = None,
    reduced_bias_grads: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> Optional[Dict[str, Any]]:
    routers = collect_routers(model)
    if not routers:
        return None

    # Check if any router actually accumulated training tokens this step.
    counts = [
        float(r._local_count_fp64.item()) if r._local_count_fp64 is not None else 0.0
        for r in routers
    ]
    if all(c <= 0.0 for c in counts):
        for r in routers:
            r.reset_temporary_accumulators()
        return None

    # Increment step counter
    if iteration is not None:
        step = int(iteration)
        _RUNTIME_CFG["step_counter"] = step
    else:
        step = int(_RUNTIME_CFG["step_counter"]) + 1
        _RUNTIME_CFG["step_counter"] = step

    now_ts = time.perf_counter()
    prev_ts = _RUNTIME_CFG.get("last_step_ts")
    step_time_ms = (now_ts - prev_ts) * 1000.0 if prev_ts is not None else 0.0
    _RUNTIME_CFG["last_step_ts"] = now_ts

    t_dir = telemetry_dir if telemetry_dir is not None else _RUNTIME_CFG.get("telemetry_dir")
    t_int = (
        int(telemetry_interval)
        if telemetry_interval is not None
        else int(_RUNTIME_CFG.get("telemetry_interval", 50))
    )
    should_log = _should_log_step(step, t_int, force_log=force_log)

    num_layers = len(routers)
    d = int(routers[0].config.hidden_size)
    e = int(routers[0].config.num_moe_experts)
    dev = routers[0].weight.device

    # Guard B: single coalesced float64[num_layers, d + 1] all_reduce(SUM)
    # over exact non-duplicate DP x CP (or TP x DP x CP when sequence_parallel=True).
    # Plus coalesced float64[num_layers, 2*E + 1] for tokens_per_expert, delta_sum, sq_norm_sum.
    sum_count_buf = torch.zeros((num_layers, d + 1), dtype=torch.float64, device=dev)
    stats_buf = torch.zeros((num_layers, 2 * e + 1), dtype=torch.float64, device=dev)
    for idx, r in enumerate(routers):
        if r._local_sum_fp64 is not None:
            sum_count_buf[idx, :d].copy_(r._local_sum_fp64.to(dev))
        if r._local_count_fp64 is not None:
            sum_count_buf[idx, d].copy_(r._local_count_fp64.to(dev))
        if r._local_tokens_per_expert_fp64 is not None:
            stats_buf[idx, :e].copy_(r._local_tokens_per_expert_fp64.to(dev))
        if r._local_delta_sum_fp64 is not None:
            stats_buf[idx, e : 2 * e].copy_(r._local_delta_sum_fp64.to(dev))
        if r._local_sq_norm_sum_fp64 is not None:
            stats_buf[idx, 2 * e].copy_(r._local_sq_norm_sum_fp64.to(dev))

    reduce_group = _get_token_reduce_group(routers[0])
    reduce_pg_size = _safe_pg_size(reduce_group)
    if reduce_group is not None and reduce_pg_size > 1:
        dist.all_reduce(sum_count_buf, op=dist.ReduceOp.SUM, group=reduce_group)
        dist.all_reduce(stats_buf, op=dist.ReduceOp.SUM, group=reduce_group)

    # Also reduce logit-norm moments only if we are logging this step.
    if should_log:
        lnorm_buf = torch.zeros((num_layers, 3), dtype=torch.float64, device=dev)
        for idx, r in enumerate(routers):
            lnorm_buf[idx, 0] = r._local_centered_logit_norm_sum
            lnorm_buf[idx, 1] = r._local_centered_logit_norm_sq_sum
            lnorm_buf[idx, 2] = float(r._local_centered_logit_norm_count)
        if reduce_group is not None and reduce_pg_size > 1:
            dist.all_reduce(lnorm_buf, op=dist.ReduceOp.SUM, group=reduce_group)
    else:
        lnorm_buf = None

    max_to_mean_list: List[float] = []
    dead_frac_list: List[float] = []
    low_load_frac_list: List[float] = []
    b_dyn_l2_list: List[float] = []
    b_dyn_inf_list: List[float] = []
    b_dyn_delta_list: List[float] = []
    rho_mean_list: List[float] = []
    r_sigma1_list: List[float] = []
    expert_cos_list: List[float] = []
    parasitic_list: List[float] = []
    raw_w_mu_list: List[float] = []
    ema_lag_list: List[float] = []
    ema_steps_list: List[int] = []
    global_counts_list: List[float] = []
    # Exact Router Gradient Term A / Term B & Bias-Race Telemetry
    grad_norm_list: List[float] = []
    termA_norm_list: List[float] = []
    termB_norm_list: List[float] = []
    termA_frob_share_list: List[float] = []
    termA_to_termB_list: List[float] = []
    delta_mean_norm_list: List[float] = []
    mu_l1_norm_list: List[float] = []
    bias_grad_norm_list: List[float] = []
    bias_l2_norm_list: List[float] = []
    bias_inf_norm_list: List[float] = []
    bias_delta_l2_list: List[float] = []
    w_mu_step_delta_l2_list: List[float] = []
    delta_span_list: List[int] = []
    next_step = step + 1
    snapshot_for_next = _should_log_step(next_step, t_int)

    for idx, r in enumerate(routers):
        global_count = float(sum_count_buf[idx, d].item())
        global_counts_list.append(global_count)
        r._last_global_count_fp64 = global_count

        if global_count <= 0.0:
            r.reset_temporary_accumulators()
            continue

        mu_batch_fp64 = sum_count_buf[idx, :d] / global_count
        r._last_mu_batch_fp64 = mu_batch_fp64.detach().clone()

        # Capture pre-update mu_corr (what the forward pass of THIS step actually saw)
        mu_corr_pre_fp64 = r.get_ema_mean_corrected().to(torch.float64).to(dev)
        if r.centering_mode == "ema_centered":
            mu_norm = float(mu_batch_fp64.norm().item())
            ema_lag = float((mu_batch_fp64 - mu_corr_pre_fp64).norm().item()) / max(mu_norm, 1e-12)
            # Update EMA with exact dynamic warmup beta_k and P_k = prod beta_j
            k = int(r.ema_step.item()) + 1
            beta_k = dynamic_ema_beta(k)
            new_ema = beta_k * r.ema_mean.to(torch.float64) + (1.0 - beta_k) * mu_batch_fp64
            new_zero_prod = r.ema_zero_prod.to(torch.float64) * beta_k
            r.ema_mean.data.copy_(new_ema.to(torch.float32))
            r.ema_zero_prod.data.copy_(new_zero_prod)
            r.ema_step.data.fill_(k)
            r._last_ema_lag_ratio = ema_lag
            ema_steps_list.append(k)
        else:
            ema_lag = 0.0
            r._last_ema_lag_ratio = 0.0
            ema_steps_list.append(0)

        if should_log:
            # 2 & 3. Load balance stats
            tpe = stats_buf[idx, :e]
            total_routes = float(tpe.sum().item())
            uniform_load = total_routes / max(float(e), 1.0)
            max_load = float(tpe.max().item()) if tpe.numel() > 0 else 0.0
            max_to_mean = max_load / uniform_load if uniform_load > 0.0 else 0.0
            dead_frac = float((tpe == 0).to(torch.float64).mean().item())
            low_load_frac = (
                float((tpe < 0.01 * uniform_load).to(torch.float64).mean().item())
                if uniform_load > 0.0
                else 1.0
            )

            # 4. b_dyn norms & exact step delta (dynamic post-sigmoid expert_bias)
            if getattr(r, "expert_bias", None) is not None:
                b_dyn_fp64 = r.expert_bias.detach().to(torch.float64)
                b_dyn_l2 = float(b_dyn_fp64.norm().item())
                b_dyn_inf = float(b_dyn_fp64.abs().max().item())
                b_dyn_cpu = b_dyn_fp64.cpu()
                if r._prev_b_dyn_cpu is not None:
                    b_dyn_delta = float((b_dyn_cpu - r._prev_b_dyn_cpu).norm().item())
                else:
                    b_dyn_delta = 0.0
            else:
                b_dyn_l2 = 0.0
                b_dyn_inf = 0.0
                b_dyn_delta = 0.0

            # 5. rho_mean = ||mu_batch||_2 / RMS_t(||h_t||_2)
            sq_norm_sum = float(stats_buf[idx, 2 * e].item())
            rms_h = math.sqrt(max(sq_norm_sum / global_count, 0.0))
            rho_mean = float(mu_batch_fp64.norm().item()) / max(rms_h, 1e-12)
            mu_l1 = float(mu_batch_fp64.abs().sum().item())  # rotated below for hadamard_router

            # 6. r_sigma1_G_router from exact DP-averaged router.weight grad (P0-2 fix!)
            if reduced_weight_grads is not None and idx < len(reduced_weight_grads):
                grad_t = reduced_weight_grads[idx]
            else:
                grad_t = getattr(r.weight, "main_grad", None)
                if grad_t is None:
                    grad_t = r.weight.grad
            r_sigma1 = _compute_r_sigma1_fp64(grad_t)

            # 7. expert_cos_sim
            expert_cos = _compute_expert_cos_sim_fp64(r.weight)

            # 8. parasitic_logit_ratio & raw_W_mu_ratio
            w_fp64 = r.weight.detach().to(torch.float64)
            if r.centering_mode == "hadamard_router" and not r._folded_mode:
                H_fp64 = r._hadamard_mat.detach().to(device=dev, dtype=torch.float64)
                mu_eff_in = torch.mv(H_fp64, mu_batch_fp64)
                mu_l1 = float(mu_eff_in.abs().sum().item())
                raw_w_mu_norm = float(torch.matmul(w_fp64, mu_eff_in).norm().item())
            else:
                raw_w_mu_norm = float(torch.matmul(w_fp64, mu_batch_fp64).norm().item())
                if r.centering_mode in ("baseline", "learnable_bias") or r._folded_mode:
                    mu_eff_in = mu_batch_fp64
                elif r.centering_mode == "batch_mean_centered":
                    mu_eff_in = torch.zeros_like(mu_batch_fp64)
                else:  # ema_centered
                    mu_eff_in = mu_batch_fp64 - mu_corr_pre_fp64
            eff_w_mu_norm = float(torch.matmul(w_fp64, mu_eff_in).norm().item())

            # 8b. Exact Router Gradient Term A / Term B decomposition:
            # Megatron DDP averages main_grad across DP/CP ranks (reduce_pg_size),
            # so S_delta_avg = (sum_ranks S_delta) / reduce_pg_size matches grad_t scale!
            s_delta_avg = stats_buf[idx, e : 2 * e] / float(max(reduce_pg_size, 1))
            delta_mean_norm = float(s_delta_avg.norm().item())
            if grad_t is not None:
                g_fp64 = grad_t.detach().to(torch.float64)
                g_a = torch.outer(s_delta_avg.to(g_fp64.device), mu_eff_in.to(g_fp64.device))
                g_b = g_fp64 - g_a
                g_norm = float(g_fp64.norm().item())
                ga_norm = float(g_a.norm().item())
                gb_norm = float(g_b.norm().item())
                termA_share = (ga_norm * ga_norm) / max(g_norm * g_norm, 1e-24)
                termA_to_B = ga_norm / max(gb_norm, 1e-12)
            else:
                g_norm = 0.0
                ga_norm = 0.0
                gb_norm = 0.0
                termA_share = 0.0
                termA_to_B = 0.0

            # 8c. Bias & Weight-Intercept Step-Size Race (exact 1-step via P1-1 snapshot)
            w_cpu = w_fp64.cpu()
            if r._prev_w_cpu is not None:
                dw = w_cpu - r._prev_w_cpu
                step_delta_mu = (
                    mu_eff_in if (r.centering_mode == "hadamard_router" and not r._folded_mode)
                    else mu_batch_fp64
                ).cpu()
                w_mu_step_delta = float(torch.matmul(dw, step_delta_mu).norm().item())
                delta_span = step - int(r._prev_snapshot_step) if r._prev_snapshot_step is not None else 0
            else:
                w_mu_step_delta = 0.0
                delta_span = 0

            if r.bias is not None:
                b_fp64 = r.bias.detach().to(torch.float64)
                b_l2 = float(b_fp64.norm().item())
                b_inf = float(b_fp64.abs().max().item())
                if reduced_bias_grads is not None and idx < len(reduced_bias_grads):
                    b_grad_t = reduced_bias_grads[idx]
                else:
                    b_grad_t = getattr(r.bias, "main_grad", None)
                    if b_grad_t is None:
                        b_grad_t = r.bias.grad
                b_grad_norm = float(b_grad_t.detach().to(torch.float64).norm().item()) if b_grad_t is not None else 0.0
                b_cpu = b_fp64.cpu()
                if r._prev_b_cpu is not None:
                    b_delta_l2 = float((b_cpu - r._prev_b_cpu).norm().item())
                else:
                    b_delta_l2 = 0.0
            else:
                b_l2 = 0.0
                b_inf = 0.0
                b_grad_norm = 0.0
                b_delta_l2 = 0.0

            delta_span_list.append(delta_span)

            ln_cnt = float(lnorm_buf[idx, 2].item())
            if ln_cnt > 1.0:
                ln_mean = float(lnorm_buf[idx, 0].item()) / ln_cnt
                ln_var = max(float(lnorm_buf[idx, 1].item()) / ln_cnt - ln_mean * ln_mean, 0.0)
                logit_norm_std = max(math.sqrt(ln_var), 1e-12)
            else:
                logit_norm_std = 1.0
            parasitic_ratio = eff_w_mu_norm / logit_norm_std
            raw_w_mu_ratio = raw_w_mu_norm / logit_norm_std

            r._last_rho_mean = rho_mean
            r._last_max_to_mean_load = max_to_mean
            r._last_dead_expert_frac = dead_frac
            r._last_low_load_expert_frac = low_load_frac
            r._last_parasitic_logit_ratio = parasitic_ratio
            r._last_raw_W_mu_ratio = raw_w_mu_ratio

            max_to_mean_list.append(max_to_mean)
            dead_frac_list.append(dead_frac)
            low_load_frac_list.append(low_load_frac)
            b_dyn_l2_list.append(b_dyn_l2)
            b_dyn_inf_list.append(b_dyn_inf)
            b_dyn_delta_list.append(b_dyn_delta)
            rho_mean_list.append(rho_mean)
            r_sigma1_list.append(r_sigma1)
            expert_cos_list.append(expert_cos)
            parasitic_list.append(parasitic_ratio)
            raw_w_mu_list.append(raw_w_mu_ratio)
            ema_lag_list.append(ema_lag)
            grad_norm_list.append(g_norm)
            termA_norm_list.append(ga_norm)
            termB_norm_list.append(gb_norm)
            termA_frob_share_list.append(termA_share)
            termA_to_termB_list.append(termA_to_B)
            delta_mean_norm_list.append(delta_mean_norm)
            mu_l1_norm_list.append(mu_l1)
            bias_grad_norm_list.append(b_grad_norm)
            bias_l2_norm_list.append(b_l2)
            bias_inf_norm_list.append(b_inf)
            bias_delta_l2_list.append(b_delta_l2)
            w_mu_step_delta_l2_list.append(w_mu_step_delta)

        # P1-1 FIX: snapshot parameters on step s whenever step s+1 will log telemetry
        # (so every logged delta measures an EXACT 1-step t vs t-1 change!).
        if snapshot_for_next:
            r._prev_w_cpu = r.weight.detach().to(torch.float64).cpu()
            r._prev_b_cpu = (
                r.bias.detach().to(torch.float64).cpu() if r.bias is not None else None
            )
            r._prev_b_dyn_cpu = (
                r.expert_bias.detach().to(torch.float64).cpu()
                if getattr(r, "expert_bias", None) is not None
                else None
            )
            r._prev_snapshot_step = step

        r.reset_temporary_accumulators()

    # Keep global_count recorded for verification / telemetry
    if global_counts_list:
        _RUNTIME_CFG["last_global_count"] = global_counts_list[0]

    # Toggle logit-norm stats collection for the NEXT step
    _RUNTIME_CFG["collect_logits_stats"] = snapshot_for_next

    if not should_log:
        return None

    global_tokens = global_counts_list[0] if global_counts_list else 0.0
    tokens_per_sec = (
        global_tokens / (step_time_ms / 1000.0) if step_time_ms > 0.0 else 0.0
    )

    effective_val_loss = val_loss if val_loss is not None else _RUNTIME_CFG.get("last_val_loss")
    record: Dict[str, Any] = {
        "ts": _now_iso(),
        "step": step,
        "centering_mode": routers[0].centering_mode,
        "num_layers": num_layers,
        "global_count": global_tokens,
        "ema_step": ema_steps_list[0] if ema_steps_list else 0,
        "ema_step_per_layer": ema_steps_list,
        "val_loss": effective_val_loss,
        "max_to_mean_load": max_to_mean_list,
        "max_to_mean_load_mean": _safe_mean(max_to_mean_list),
        "dead_expert_frac": dead_frac_list,
        "dead_expert_frac_mean": _safe_mean(dead_frac_list),
        "low_load_expert_frac": low_load_frac_list,
        "low_load_expert_frac_mean": _safe_mean(low_load_frac_list),
        "b_dyn_l2_norm": b_dyn_l2_list,
        "b_dyn_l2_norm_max": max(b_dyn_l2_list) if b_dyn_l2_list else 0.0,
        "b_dyn_inf_norm": b_dyn_inf_list,
        "b_dyn_inf_norm_max": max(b_dyn_inf_list) if b_dyn_inf_list else 0.0,
        "b_dyn_delta_l2": b_dyn_delta_list,
        "b_dyn_delta_l2_mean": _safe_mean(b_dyn_delta_list),
        "rho_mean": rho_mean_list,
        "rho_mean_mean": _safe_mean(rho_mean_list),
        "r_sigma1_G_router": r_sigma1_list,
        "r_sigma1_G_router_mean": _safe_mean(r_sigma1_list),
        "expert_cos_sim": expert_cos_list,
        "expert_cos_sim_mean": _safe_mean(expert_cos_list),
        "parasitic_logit_ratio": parasitic_list,
        "parasitic_logit_ratio_mean": _safe_mean(parasitic_list),
        "raw_W_mu_ratio": raw_w_mu_list,
        "raw_W_mu_ratio_mean": _safe_mean(raw_w_mu_list),
        "ema_lag_ratio": ema_lag_list,
        "ema_lag_ratio_mean": _safe_mean(ema_lag_list),
        "router_grad_norm": grad_norm_list,
        "router_grad_norm_mean": _safe_mean(grad_norm_list),
        "router_termA_norm": termA_norm_list,
        "router_termA_norm_mean": _safe_mean(termA_norm_list),
        "router_termB_norm": termB_norm_list,
        "router_termB_norm_mean": _safe_mean(termB_norm_list),
        "router_termA_frob_share": termA_frob_share_list,
        "router_termA_frob_share_mean": _safe_mean(termA_frob_share_list),
        "router_termA_to_termB_ratio": termA_to_termB_list,
        "router_termA_to_termB_ratio_mean": _safe_mean(termA_to_termB_list),
        "router_delta_mean_norm": delta_mean_norm_list,
        "router_delta_mean_norm_mean": _safe_mean(delta_mean_norm_list),
        "router_mu_l1_norm": mu_l1_norm_list,
        "router_mu_l1_norm_mean": _safe_mean(mu_l1_norm_list),
        "router_bias_grad_norm": bias_grad_norm_list,
        "router_bias_grad_norm_mean": _safe_mean(bias_grad_norm_list),
        "router_bias_l2_norm": bias_l2_norm_list,
        "router_bias_l2_norm_mean": _safe_mean(bias_l2_norm_list),
        "router_bias_inf_norm": bias_inf_norm_list,
        "router_bias_inf_norm_max": max(bias_inf_norm_list) if bias_inf_norm_list else 0.0,
        "router_bias_delta_l2": bias_delta_l2_list,
        "router_bias_delta_l2_mean": _safe_mean(bias_delta_l2_list),
        "router_w_mu_step_delta_l2": w_mu_step_delta_l2_list,
        "router_w_mu_step_delta_l2_mean": _safe_mean(w_mu_step_delta_l2_list),
        "delta_span_steps": delta_span_list[0] if delta_span_list else 0,
        "step_time_ms": step_time_ms,
        "tokens_per_sec": tokens_per_sec,
    }

    if t_dir and _is_rank0():
        _append_jsonl(os.path.join(t_dir, "router_telemetry.jsonl"), record)
        summary_path = os.path.join(t_dir, "summary.json")
        summary = dict(record)
        summary["updated_at"] = record["ts"]
        _write_json_atomic(summary_path, summary)
    return record


def log_eval_telemetry(
    iteration: int,
    val_loss: float,
    telemetry_dir: Optional[str] = None,
    prefix: str = "",
) -> None:
    """Append an eval event carrying val_loss & prefix into router_telemetry.jsonl & summary.json."""
    _RUNTIME_CFG["last_val_loss"] = float(val_loss)
    t_dir = telemetry_dir if telemetry_dir is not None else _RUNTIME_CFG.get("telemetry_dir")
    if not (t_dir and _is_rank0()):
        return
    summary_path = os.path.join(t_dir, "summary.json")
    prev: Dict[str, Any] = {}
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
        except Exception:
            prev = {}
    event = {
        "ts": _now_iso(),
        "event": "eval",
        "prefix": str(prefix),
        "step": int(iteration),
        "val_loss": float(val_loss),
    }
    _append_jsonl(os.path.join(t_dir, "router_telemetry.jsonl"), event)
    prev["val_loss"] = float(val_loss)
    prev["last_eval_step"] = int(iteration)
    prev["last_eval_prefix"] = str(prefix)
    prev["updated_at"] = event["ts"]
    _write_json_atomic(summary_path, prev)


# ------------------------------------------------------------------
# Non-invasive monkey-patching of read-only Megatron-LM base
# ------------------------------------------------------------------
def patch_megatron_for_router_centering() -> None:
    """Replace TopKRouter & wrap finalize_model_grads / evaluate_and_print_results in-memory."""
    global _PATCHED, _ORIG_FINALIZE_MODEL_GRADS, _ORIG_EVAL_AND_PRINT
    if _PATCHED:
        return

    import megatron.core.distributed as dist_mod
    fmg_mod = importlib.import_module("megatron.core.distributed.finalize_model_grads")
    import megatron.core.transformer.moe.moe_layer as moe_layer_mod
    import megatron.core.transformer.moe.router as router_mod

    # 1. Patch TopKRouter class references (including MoESubmodules dataclass __init__
    #    baked defaults AND MoELayer.__init__ so no code path can instantiate bare TopKRouter!)
    router_mod.TopKRouter = TokenMeanCenteredTopKRouter
    moe_layer_mod.TopKRouter = TokenMeanCenteredTopKRouter
    moe_layer_mod.MoESubmodules.router = TokenMeanCenteredTopKRouter
    if hasattr(moe_layer_mod.MoESubmodules, "__dataclass_fields__"):
        fld = moe_layer_mod.MoESubmodules.__dataclass_fields__.get("router")
        if fld is not None:
            fld.default = TokenMeanCenteredTopKRouter

    _orig_moe_sub_init = moe_layer_mod.MoESubmodules.__init__

    def _patched_moe_sub_init(self, *args, **kwargs):
        _orig_moe_sub_init(self, *args, **kwargs)
        if getattr(self, "router", None) is _ORIG_TOPK_ROUTER:
            self.router = TokenMeanCenteredTopKRouter

    moe_layer_mod.MoESubmodules.__init__ = _patched_moe_sub_init

    _orig_moe_layer_init = moe_layer_mod.MoELayer.__init__

    def _patched_moe_layer_init(self, config, submodules=None, *args, **kwargs):
        if submodules is not None and getattr(submodules, "router", None) is _ORIG_TOPK_ROUTER:
            submodules.router = TokenMeanCenteredTopKRouter
        return _orig_moe_layer_init(self, config, submodules=submodules, *args, **kwargs)

    moe_layer_mod.MoELayer.__init__ = _patched_moe_layer_init

    # 2. Wrap finalize_model_grads so EMA update & G_Router SVD run right after grad reduction.
    _ORIG_FINALIZE_MODEL_GRADS = fmg_mod.finalize_model_grads

    def _wrapped_finalize_model_grads(model, *args, **kwargs):
        # P0-2 FIX: When logging this step, capture exact DP-averaged router grads
        # BEFORE Megatron's reduce_scatter + 1/DP bucket scaling shards main_grad!
        t_int = int(_RUNTIME_CFG.get("telemetry_interval", 50))
        next_step = int(_RUNTIME_CFG.get("step_counter", 0)) + 1
        red_w_grads = None
        red_b_grads = None
        routers = collect_routers(model)
        has_local_tokens = any(
            r._local_count_fp64 is not None and float(r._local_count_fp64.item()) > 0.0
            for r in routers
        )
        if has_local_tokens and _should_log_step(next_step, t_int):
            # Explicitly guard overlap_grad_reduce == False so main_grad is un-reduced pre-finalize.
            for chunk in (model if isinstance(model, (list, tuple)) else [model]):
                ddp_cfg = getattr(chunk, "ddp_config", None)
                if ddp_cfg is not None and getattr(ddp_cfg, "overlap_grad_reduce", False):
                    raise AssertionError(
                        "Pre-finalize router grad all_reduce requires "
                        "ddp_config.overlap_grad_reduce == False!"
                    )
            num_tokens_arg = args[0] if len(args) >= 1 else kwargs.get("num_tokens", None)
            red_w_grads, red_b_grads = gather_dp_averaged_router_grads(
                model, num_tokens=num_tokens_arg
            )

        res = _ORIG_FINALIZE_MODEL_GRADS(model, *args, **kwargs)
        try:
            cfg = None
            try:
                from megatron.core.utils import get_model_config
                cfg = get_model_config(model[0])
            except Exception:
                pass
            step_all_routers_ema_and_telemetry(
                model=model,
                config=cfg,
                reduced_weight_grads=red_w_grads,
                reduced_bias_grads=red_b_grads,
            )
        except Exception:
            for r in collect_routers(model):
                r.reset_temporary_accumulators()
            raise
        return res

    fmg_mod.finalize_model_grads = _wrapped_finalize_model_grads
    dist_mod.finalize_model_grads = _wrapped_finalize_model_grads

    try:
        import megatron.training.training as train_mod

        train_mod.finalize_model_grads = _wrapped_finalize_model_grads

        # Wrap evaluate_and_print_results to capture val_loss into router_telemetry.jsonl.
        _ORIG_EVAL_AND_PRINT = train_mod.evaluate_and_print_results
        _orig_eval = train_mod.evaluate

        def _wrapped_evaluate(*args, **kwargs):
            out = _orig_eval(*args, **kwargs)
            try:
                total_loss_dict = out[0]
                if isinstance(total_loss_dict, dict):
                    for k in ("lm loss", "loss"):
                        if k in total_loss_dict:
                            v = total_loss_dict[k]
                            val = float(v.item() if torch.is_tensor(v) else v)
                            _RUNTIME_CFG["last_val_loss"] = val
                            break
            except Exception:
                pass
            return out

        def _wrapped_eval_and_print(prefix, *args, **kwargs):
            res = _ORIG_EVAL_AND_PRINT(prefix, *args, **kwargs)
            val = _RUNTIME_CFG.get("last_val_loss")
            if val is not None:
                # Try to parse iteration number from args/kwargs or step_counter
                it = args[3] if len(args) >= 4 and isinstance(args[3], int) else _RUNTIME_CFG.get("step_counter", 0)
                if "iteration" in kwargs and isinstance(kwargs["iteration"], int):
                    it = kwargs["iteration"]
                if "validation" in str(prefix).lower() or "iteration" in str(prefix).lower() or "end of training" in str(prefix).lower():
                    log_eval_telemetry(iteration=it, val_loss=val, prefix=str(prefix))
            return res

        train_mod.evaluate = _wrapped_evaluate
        train_mod.evaluate_and_print_results = _wrapped_eval_and_print
    except Exception:
        pass

    _PATCHED = True
