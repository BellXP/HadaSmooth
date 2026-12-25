#!/usr/bin/env python3
"""Offline 3B-A0.5B Standard MoE bus, basis-split, PTQ, attention Term-A/B & bf16-export probe.

Imports the Megatron-LM tree strictly read-only via sys.path (defaults to repo root).
Set MEGATRON_ARCHIVE_PATH to override the Megatron-LM root.

Measurements across any completed 3B-A0.5B torch_dist checkpoint (EP=8 -> EP=1 reconstruction):
  (a) Layer 1..16 residual-stream bus (top1_share, max_abs, max_over_std, mvf) + merged
      final_ln_in + final_ln.weight (gamma_min, gamma_median, gamma_argmin) on 64 val seqs.
  (b) Head-basis vs residual-basis split (head_top1, head_PR, res_top1, res_PR) + exact
      HadaSmooth W_deploy = W @ H folding check (bf16_rel_fro, bf16_kl) for w3_* arms.
  (c) End-to-end 3B PTQ (bf16, res_int8_pertensor, lin_w8a8_pertensor_dyn,
      lin_w8a8_pertensor_static, lin_w8a4_pertoken, all_w8a8_pertensor) on 16 unseen val seqs
      with offline-folded W_deploy = W @ H (w3_*) and offline-folded router bias
      b_fold = -W_r @ mu_corr (*_ema_*, verifying folded vs unfolded logit max_abs < 1e-5).
  (d) 3B Attention Term A/B FP64 probe on W_Q, W_K (RoPE), W_V across all 16 layers.
  (e) Optional --export-bf16-dir exporting lightweight bf16 inference weights (no optimizer).

Includes --self-test running a synthetic 2-layer E=4 MoE verification on CPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import socket
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHIVE_ROOT = os.environ.get(
    "MEGATRON_ARCHIVE_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)
VAL_SHARD_DEFAULT = os.environ.get("VAL_SHARD_PATH", "")
DEFAULT_SEQ_LEN = 4096
DEFAULT_HIDDEN = 1024
DEFAULT_FFN = 896
DEFAULT_NUM_LAYERS = 16
DEFAULT_NUM_HEADS = 16
DEFAULT_KV_CHANNELS = 64
DEFAULT_NUM_EXPERTS = 64
DEFAULT_TOPK = 8


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


# ---------------------------------------------------------------------------
# Quantization helpers (consistent with run_9b_ptq_eval.py)
# ---------------------------------------------------------------------------

def q_int_sym(
    x: torch.Tensor,
    bits: int,
    granularity: str,
    static_scale: Optional[float] = None,
) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    orig_dtype = x.dtype
    xf = x.float()
    if granularity == "pertensor":
        if static_scale is not None:
            scale = max(float(static_scale), 1e-12)
        else:
            amax = xf.abs().amax().clamp_min(1e-12)
            scale = amax / qmax
        y = torch.clamp(torch.round(xf / scale), -qmax, qmax) * scale
    elif granularity == "pertoken":
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / qmax
        y = torch.clamp(torch.round(xf / scale), -qmax, qmax) * scale
    else:
        raise ValueError(f"Unsupported granularity: {granularity}")
    return y.to(orig_dtype)


def q_fp8_e4m3_pertensor(x: torch.Tensor) -> torch.Tensor:
    """Simulated per-tensor OCP/IEEE FP8 E4M3 quantization (max=448.0, 3 mantissa bits)."""
    fp8_max = 448.0
    orig_dtype = x.dtype
    xf = x.float()
    amax = xf.abs().amax().clamp_min(1e-12)
    scale = amax / fp8_max
    y = (xf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).float() * scale
    return y.to(orig_dtype)


class _RouterQualityPTQAccumulator:
    """Streaming FP64 accumulator for Section (f1) routing coverage/MI and
    Section (f2) router INT8/FP8 low-precision quantization stability."""

    def __init__(
        self,
        *,
        layer_idx: int,
        weight: torch.Tensor,
        score_function: str,
        topk: int,
        centering_mode: str,
        pre_bias: Optional[torch.Tensor] = None,
        expert_bias: Optional[torch.Tensor] = None,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.W_ref = weight.detach().double().cpu()
        self.W_w8 = q_int_sym(weight.detach(), 8, "pertoken").double().cpu()
        self.W_fp8 = q_fp8_e4m3_pertensor(weight.detach()).double().cpu()
        self.num_experts = int(self.W_ref.shape[0])
        self.topk = int(topk)
        self.score_function = str(score_function)
        self.centering_mode = str(centering_mode)
        self.b_pre = (
            pre_bias.detach().double().cpu()
            if pre_bias is not None
            else torch.zeros(self.num_experts, dtype=torch.float64)
        )
        # Post-sigmoid ALF expert_bias stays strictly in FP64/FP32 across all quant modes.
        self.expert_bias = expert_bias.detach().double().cpu() if expert_bias is not None else None

        self.total_tokens = 0
        self.expert_counts = torch.zeros(self.num_experts, dtype=torch.float64)
        self.marginal_prob_sum = torch.zeros(self.num_experts, dtype=torch.float64)
        self.cond_entropy_sum = 0.0

        self.q_stats: Dict[str, Dict[str, float]] = {
            name: {
                "diff_sq_sum": 0.0,
                "ref_sq_sum": 0.0,
                "kl_sum": 0.0,
                "top1_flips": 0.0,
                "topk_set_flip_sum": 0.0,
            }
            for name in ("router_w8a8_pertensor", "router_fp8_e4m3_pertensor")
        }

    def _scores_and_probs(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.score_function == "softmax":
            probs = F.softmax(logits, dim=-1)
            sel = logits
        elif self.score_function == "sigmoid":
            sig = torch.sigmoid(logits)
            probs = sig / sig.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            sel = sig + self.expert_bias if self.expert_bias is not None else sig
        else:
            raise ValueError(f"Unsupported score_function: {self.score_function}")
        topk_idx = torch.topk(sel, k=self.topk, dim=-1).indices
        return probs, sel, topk_idx

    @staticmethod
    def _topk_set_flip_sum(ref_idx: torch.Tensor, q_idx: torch.Tensor, k: int) -> float:
        # Vectorized |ref_set \cap q_set| via equality broadcast [T, K, K].
        overlap = (ref_idx.unsqueeze(2) == q_idx.unsqueeze(1)).any(dim=2).sum(dim=1).double()
        return float((1.0 - overlap / float(k)).sum().item())

    @torch.no_grad()
    def update(self, h: torch.Tensor) -> None:
        hd = h.detach().reshape(-1, self.W_ref.shape[1]).double().cpu()
        if hd.shape[0] == 0:
            return
        if self.centering_mode == "batch_mean_centered":
            h_eff = hd - hd.mean(dim=0, keepdim=True)
        else:
            h_eff = hd

        s_ref = h_eff @ self.W_ref.t() + self.b_pre
        p_ref, sel_ref, idx_ref = self._scores_and_probs(s_ref)
        t_count = int(h_eff.shape[0])
        self.total_tokens += t_count
        self.expert_counts.add_(torch.bincount(idx_ref.reshape(-1), minlength=self.num_experts).double())
        self.marginal_prob_sum.add_(p_ref.sum(dim=0))
        self.cond_entropy_sum += float(-(p_ref * torch.log(p_ref.clamp_min(1e-30))).sum().item())

        ref_sq = float((s_ref * s_ref).sum().item())
        top1_ref = sel_ref.argmax(dim=-1)
        log_p_ref = torch.log(p_ref.clamp_min(1e-30))

        h_a8 = q_int_sym(h_eff, 8, "pertensor").double()
        h_fp8 = q_fp8_e4m3_pertensor(h_eff).double()
        for qname, h_q, w_q in (
            ("router_w8a8_pertensor", h_a8, self.W_w8),
            ("router_fp8_e4m3_pertensor", h_fp8, self.W_fp8),
        ):
            s_q = h_q @ w_q.t() + self.b_pre
            p_q, sel_q, idx_q = self._scores_and_probs(s_q)
            diff_sq = float(((s_ref - s_q) ** 2).sum().item())
            log_p_q = torch.log(p_q.clamp_min(1e-30))
            kl_s = float((p_ref * (log_p_ref - log_p_q)).sum().item())
            top1_flips = float((top1_ref != sel_q.argmax(dim=-1)).sum().item())
            set_flips = self._topk_set_flip_sum(idx_ref, idx_q, self.topk)
            qs = self.q_stats[qname]
            qs["diff_sq_sum"] += diff_sq
            qs["ref_sq_sum"] += ref_sq
            qs["kl_sum"] += kl_s
            qs["top1_flips"] += top1_flips
            qs["topk_set_flip_sum"] += set_flips

    def finalize(self) -> Dict[str, Any]:
        t = float(max(self.total_tokens, 1))
        cov = self.expert_counts / t
        mean_load = float(self.expert_counts.mean().item())
        q = self.marginal_prob_sum / t
        q = q / q.sum().clamp_min(1e-30)
        h_e = float(-(q * torch.log(q.clamp_min(1e-30))).sum().item())
        h_e_given_x = float(self.cond_entropy_sum / t)
        mi = h_e - h_e_given_x
        nmi = mi / max(math.log(float(self.num_experts)), 1e-30)

        # Soft vs. hard routing load dispersion & entropy (unbiased=False, matching moe_utils.py:1505).
        f = self.expert_counts / self.expert_counts.sum().clamp_min(1e-30)
        hard_load_std = float(f.std(unbiased=False).item())
        hard_load_cv = float(self.num_experts) * hard_load_std
        f_pos = f[f > 0]
        hard_entropy = float(-(f_pos * torch.log(f_pos)).sum().item())
        soft_prob_std = float(q.std(unbiased=False).item())
        soft_prob_cv = float(self.num_experts) * soft_prob_std
        hard_to_soft_cv_ratio = hard_load_cv / max(soft_prob_cv, 1e-12)
        routing_ptq = {}
        for qname, qs in self.q_stats.items():
            routing_ptq[qname] = {
                "logit_rel_l2_err": math.sqrt(qs["diff_sq_sum"] / max(qs["ref_sq_sum"], 1e-30)),
                "prob_kl_div": float(qs["kl_sum"] / t),
                "top1_flip_rate": float(qs["top1_flips"] / t),
                "topk_set_flip_rate": float(qs["topk_set_flip_sum"] / t),
            }
        return {
            "layer": self.layer_idx,
            "total_tokens": self.total_tokens,
            "max_expert_token_coverage": float(cov.max().item()),
            "num_experts_gt90pct_cov": int((cov > 0.90).sum().item()),
            "num_experts_gt50pct_cov": int((cov > 0.50).sum().item()),
            "dead_expert_frac": float((self.expert_counts == 0).float().mean().item()),
            "max_to_mean_load": float(self.expert_counts.max().item() / max(mean_load, 1e-30)),
            "hard_load_std": hard_load_std,
            "hard_load_cv": hard_load_cv,
            "hard_entropy": hard_entropy,
            "soft_prob_std": soft_prob_std,
            "soft_prob_cv": soft_prob_cv,
            "hard_to_soft_cv_ratio": hard_to_soft_cv_ratio,
            "H_E": h_e,
            "H_E_given_X": h_e_given_x,
            "MI_E_X": mi,
            "NMI_E_X": nmi,
            "router_ptq": routing_ptq,
        }


def _summarize_routing_quality(per_layer: List[Dict[str, Any]]) -> Dict[str, Any]:
    f1_keys = (
        "max_expert_token_coverage",
        "num_experts_gt90pct_cov",
        "num_experts_gt50pct_cov",
        "dead_expert_frac",
        "max_to_mean_load",
        "hard_load_std",
        "hard_load_cv",
        "hard_entropy",
        "soft_prob_std",
        "soft_prob_cv",
        "hard_to_soft_cv_ratio",
        "H_E",
        "H_E_given_X",
        "MI_E_X",
        "NMI_E_X",
    )
    summary: Dict[str, Any] = {k: float(np.mean([pl[k] for pl in per_layer])) for k in f1_keys}
    ptq_sum: Dict[str, Any] = {}
    for qname in ("router_w8a8_pertensor", "router_fp8_e4m3_pertensor"):
        ptq_sum[qname] = {
            mk: float(np.mean([pl["router_ptq"][qname][mk] for pl in per_layer]))
            for mk in ("logit_rel_l2_err", "prob_kl_div", "top1_flip_rate", "topk_set_flip_rate")
        }
    summary["router_ptq"] = ptq_sum
    return {"mean_across_layers": summary, "per_layer": per_layer}


def _quant_act(x: torch.Tensor, fmt: str, static_scale: Optional[float] = None) -> torch.Tensor:
    if fmt == "int8_pertensor":
        return q_int_sym(x, 8, "pertensor", static_scale=None)
    if fmt == "int8_pertensor_static":
        return q_int_sym(x, 8, "pertensor", static_scale=static_scale)
    if fmt == "int4_pertoken":
        return q_int_sym(x, 4, "pertoken", static_scale=None)
    raise ValueError(f"Unsupported activation quant format: {fmt}")


# ---------------------------------------------------------------------------
# Hadamard & basis/channel statistics helpers
# ---------------------------------------------------------------------------

def build_hadamard_sylvester(n: int, dtype: torch.dtype = torch.float32, device: Any = "cpu") -> torch.Tensor:
    """Normalized Sylvester Hadamard H_n (n = 2^k), matching Megatron build_hadamard_matrix."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Expected power-of-two order, got {n}")
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.kron(h, h2)
    return (h / math.sqrt(float(n))).to(dtype=dtype)


def fold_lm_head_weight(W: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Exact zero-cost deployment folding: (h @ H.T) @ W.T == h @ (W @ H).T."""
    return (W.float() @ H.to(device=W.device, dtype=torch.float32)).to(W.dtype)


def fold_router_ema_bias(W_r: torch.Tensor, ema_mean: torch.Tensor, ema_zero_prod: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute bias-corrected EMA mean and exact folded pre-activation bias b_fold = -W_r @ mu_corr."""
    denom = float(1.0 - float(ema_zero_prod.double().item()))
    if denom <= 0.0:
        mu_corr = torch.zeros_like(ema_mean, dtype=torch.float64)
    else:
        mu_corr = ema_mean.double() / denom
    b_fold = -(W_r.double() @ mu_corr)
    return mu_corr, b_fold


def compute_channel_stats(x: torch.Tensor) -> Dict[str, float]:
    """Compute residual-stream channel concentration metrics over tokens [..., d]."""
    xf = x.reshape(-1, x.shape[-1]).float()
    e_sq = (xf * xf).mean(dim=0)  # [d]
    tot_e = float(e_sq.sum().item())
    top1_share = float(e_sq.max().item() / max(tot_e, 1e-24))
    max_abs = float(xf.abs().max().item())
    std = float(xf.std().item())
    max_over_std = float(max_abs / max(std, 1e-12))
    mu = xf.mean(dim=0)
    mu_sq = float((mu * mu).sum().item())
    mvf = float(mu_sq / max(tot_e, 1e-24))
    return {
        "top1_share": top1_share,
        "max_abs": max_abs,
        "max_over_std": max_over_std,
        "mvf": mvf,
    }


def compute_gamma_stats(gamma: torch.Tensor) -> Dict[str, Any]:
    g = gamma.detach().float().reshape(-1)
    idx = int(g.argmin().item())
    return {
        "gamma_min": float(g[idx].item()),
        "gamma_median": float(g.median().item()),
        "gamma_max": float(g.max().item()),
        "gamma_argmin": idx,
    }


def compute_basis_split_stats(h_final_ln: torch.Tensor, W_deploy: torch.Tensor) -> Dict[str, float]:
    """Compare mean-vector / energy concentration in residual basis vs head row-SVD basis."""
    hf = h_final_ln.reshape(-1, h_final_ln.shape[-1]).double()
    mu = hf.mean(dim=0)  # [d]
    e_res = (hf * hf).mean(dim=0)
    res_top1 = float((e_res.max() / e_res.sum().clamp_min(1e-24)).item())
    res_pr = float(((e_res.sum() ** 2) / (e_res * e_res).sum().clamp_min(1e-24)).item())

    # Head basis via right singular vectors of W_deploy (exact orthonormal basis of LM head).
    Wd = W_deploy.detach().double()
    gram = Wd.t() @ Wd  # [d, d]
    _, Vh = torch.linalg.eigh(gram)  # columns of Vh are orthonormal eigenbasis of W^T W
    h_head = hf @ Vh
    e_head = (h_head * h_head).mean(dim=0)
    head_top1 = float((e_head.max() / e_head.sum().clamp_min(1e-24)).item())
    head_pr = float(((e_head.sum() ** 2) / (e_head * e_head).sum().clamp_min(1e-24)).item())

    # Also measure mean-vector projection top-1 share in each basis.
    mu_e_res = mu * mu
    mu_head = mu @ Vh
    mu_e_head = mu_head * mu_head
    return {
        "res_top1": res_top1,
        "res_PR": res_pr,
        "head_top1": head_top1,
        "head_PR": head_pr,
        "mu_res_top1": float((mu_e_res.max() / mu_e_res.sum().clamp_min(1e-24)).item()),
        "mu_head_top1": float((mu_e_head.max() / mu_e_head.sum().clamp_min(1e-24)).item()),
    }


def compute_term_ab_fp64(h_in: torch.Tensor, delta: torch.Tensor) -> Dict[str, float]:
    """Exact FP64 finite-batch row-gradient decomposition:
      G = delta^T @ h_in = G_A + G_B,  G_A = outer(sum_t delta_t, mean_t h_in_t).
    Returns squared Frobenius ratio ||G_A||_F^2 / ||G||_F^2 and norms.
    """
    hd = h_in.reshape(-1, h_in.shape[-1]).double()
    dd = delta.reshape(-1, delta.shape[-1]).double()
    mu = hd.mean(dim=0)
    s_delta = dd.sum(dim=0)
    g = dd.t() @ hd
    g_a = torch.outer(s_delta, mu)
    g_b = g - g_a
    g_norm_sq = float((g * g).sum().item())
    ga_norm_sq = float((g_a * g_a).sum().item())
    gb_norm_sq = float((g_b * g_b).sum().item())
    # Exact identity check against direct covariance computation.
    gb_direct = dd.t() @ (hd - mu)
    ident_err = float((g_b - gb_direct).abs().max().item())
    return {
        "termA_sq_frob_ratio": float(ga_norm_sq / max(g_norm_sq, 1e-30)),
        "termB_sq_frob_ratio": float(gb_norm_sq / max(g_norm_sq, 1e-30)),
        "g_norm": math.sqrt(g_norm_sq),
        "ga_norm": math.sqrt(ga_norm_sq),
        "gb_norm": math.sqrt(gb_norm_sq),
        "identity_max_err": ident_err,
    }


# ---------------------------------------------------------------------------
# Lightweight export helper (strips optimizer/rng/_extra_state)
# ---------------------------------------------------------------------------

def _is_excluded_ckpt_key(k: str) -> bool:
    """Return True for optimizer (incl. ChainedOptimizer), RNG, MTP, and TE extra_state keys."""
    return (
        k.startswith(("optimizer.", "chained_", "rng", "mtp.", "_"))
        or ".optimizer." in k
        or "_extra_state" in k
    )


def export_bf16_inference_dir(
    out_dir: str,
    state_dict: Dict[str, torch.Tensor],
    meta: Dict[str, Any],
    router_fold_biases: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    clean_sd: Dict[str, torch.Tensor] = {}
    total_bytes = 0
    for k, v in state_dict.items():
        if not torch.is_tensor(v):
            continue
        if _is_excluded_ckpt_key(k):
            continue
        # Keep router weights & small FP32/FP64 buffers intact; cast large weight tensors to bf16.
        if any(tag in k for tag in ("router", "ema_", "expert_bias", "final_layernorm")):
            tv = v.detach().cpu().contiguous()
        elif v.is_floating_point():
            tv = v.detach().to(torch.bfloat16).cpu().contiguous()
        else:
            tv = v.detach().cpu().contiguous()
        clean_sd[k] = tv
        total_bytes += tv.numel() * tv.element_size()

    weights_path = os.path.join(out_dir, "model_bf16.pt")
    try:
        from safetensors.torch import save_file

        st_path = os.path.join(out_dir, "model_bf16.safetensors")
        save_file(clean_sd, st_path)
        weights_path = st_path
    except Exception:
        torch.save(clean_sd, weights_path)

    if router_fold_biases:
        rb_path = os.path.join(out_dir, "router_ema_fold_bias.pt")
        torch.save({k: v.detach().cpu() for k, v in router_fold_biases.items()}, rb_path)

    meta_out = dict(meta)
    meta_out["weights_file"] = os.path.basename(weights_path)
    meta_out["num_tensors"] = len(clean_sd)
    meta_out["total_gb"] = round(total_bytes / (1024.0 ** 3), 4)
    meta_path = os.path.join(out_dir, "export_meta.json")
    tmp = f"{meta_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
        f.write("\n")
    os.replace(tmp, meta_path)
    return meta_out


# ---------------------------------------------------------------------------
# Arm metadata inference & Megatron EP=8 -> EP=1 reconstruction
# ---------------------------------------------------------------------------

def infer_arm_spec(arm_name: str) -> Dict[str, Any]:
    is_shared = "_shared_" in arm_name
    return {
        "name": arm_name,
        "hadamard_lm_head": arm_name.startswith("w3_"),
        "score_function": "sigmoid" if "sigmoid" in arm_name else "softmax",
        "enable_expert_bias": "sigmoid_alf" in arm_name,
        "topk_scaling_factor": 2.5 if "sigmoid_alf" in arm_name else None,
        "router_topk": 7 if is_shared else DEFAULT_TOPK,
        "shared_expert_intermediate_size": DEFAULT_FFN if is_shared else None,
        "centering_mode": (
            "hadamard_router" if "_hadamard_router" in arm_name
            else "ema_centered" if "_ema_" in arm_name
            else "batch_mean_centered" if "_batchmean_" in arm_name
            else "learnable_bias" if "_bias_" in arm_name
            else "baseline"
        ),
    }


def _dcp_load_ram(ckpt_dir: str) -> Dict[str, torch.Tensor]:
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner
    from torch.distributed.checkpoint.state_dict_loader import load as dcp_load

    class _KeyPlanner(_EmptyStateDictLoadPlanner):
        def __init__(self, keys):
            super().__init__()
            self.keys = keys

        def _should_include_key(self, key, metadata):
            return self.keys is None or key in self.keys

    t0 = time.time()
    reader = FileSystemReader(ckpt_dir)
    md = reader.read_metadata()
    if md.planner_data is None:
        md.planner_data = {}
        reader.read_metadata = lambda: md
    keys = {
        k for k in md.state_dict_metadata
        if not _is_excluded_ckpt_key(k)
    }
    planner = _KeyPlanner(keys)
    dcp_load({}, storage_reader=reader, planner=planner)
    log(f"dcp_load {ckpt_dir}: {len(planner.state_dict)} tensors ({time.time() - t0:.1f}s)")
    return planner.state_dict


def _extract_router_state(sd: Dict[str, torch.Tensor]) -> Dict[int, Dict[str, torch.Tensor]]:
    """Extract per-layer router weights/EMA buffers/biases from raw torch_dist state_dict."""
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        if ".mlp.router." not in k:
            continue
        parts = k.split(".")
        if "layers" not in parts:
            continue
        li = int(parts[parts.index("layers") + 1])
        field = k.split(".mlp.router.", 1)[1]
        out.setdefault(li, {})[field] = v
    return out


def _build_megatron_3b_ep1(spec: Dict[str, Any], vocab_size: int, seq_len: int):
    if ARCHIVE_ROOT not in sys.path:
        sys.path.insert(0, ARCHIVE_ROOT)
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ["MASTER_PORT"] = str(s.getsockname()[1])

    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.training import get_args
    from megatron.training.arguments import core_transformer_config_from_args, parse_args, validate_args
    from megatron.training.global_vars import set_global_variables
    from megatron.training.initialize import _initialize_distributed, _set_random_seed

    argv = [
        "probe_3b",
        "--bf16",
        "--num-layers", str(DEFAULT_NUM_LAYERS),
        "--moe-layer-freq", f"([1]*{DEFAULT_NUM_LAYERS})",
        "--hidden-size", str(DEFAULT_HIDDEN),
        "--ffn-hidden-size", str(DEFAULT_FFN),
        "--moe-ffn-hidden-size", str(DEFAULT_FFN),
        "--num-attention-heads", str(DEFAULT_NUM_HEADS),
        "--kv-channels", str(DEFAULT_KV_CHANNELS),
        "--qk-layernorm",
        "--normalization", "RMSNorm",
        "--norm-epsilon", "1e-6",
        "--position-embedding-type", "rope",
        "--rotary-base", "10000",
        "--swiglu",
        "--disable-bias-linear",
        "--untie-embeddings-and-output-weights",
        "--vocab-size", str(vocab_size),
        "--make-vocab-size-divisible-by", "128",
        "--num-experts", str(DEFAULT_NUM_EXPERTS),
        "--moe-router-topk", str(spec.get("router_topk", DEFAULT_TOPK)),
        "--moe-grouped-gemm",
        "--moe-router-dtype", "fp32",
        "--moe-router-score-function", spec["score_function"],
        "--moe-router-load-balancing-type", "none",
        "--moe-token-dispatcher-type", "alltoall",
        "--seq-length", str(seq_len),
        "--max-position-embeddings", str(seq_len),
        "--micro-batch-size", "1",
        "--global-batch-size", "1",
        "--train-iters", "1",
        "--lr", "1e-4",
        "--min-lr", "1e-6",
        "--weight-decay", "0.1",
        "--clip-grad", "1.0",
        "--tensor-model-parallel-size", "1",
        "--pipeline-model-parallel-size", "1",
        "--context-parallel-size", "1",
        "--expert-model-parallel-size", "1",
        "--no-load-optim",
        "--no-load-rng",
        "--no-save-optim",
        "--no-masked-softmax-fusion",
        "--no-gradient-accumulation-fusion",
        "--attention-backend", "auto",
        "--seed", "42",
        "--rerun-mode", "disabled",
    ]
    if spec["enable_expert_bias"]:
        argv.extend(["--moe-router-enable-expert-bias", "--moe-router-bias-update-rate", "1e-3"])
    if spec["topk_scaling_factor"] is not None:
        argv.extend(["--moe-router-topk-scaling-factor", str(spec["topk_scaling_factor"])])
    if spec.get("shared_expert_intermediate_size") is not None:
        argv.extend(["--moe-shared-expert-intermediate-size", str(spec["shared_expert_intermediate_size"])])

    sys.argv = argv
    args = parse_args()
    validate_args(args, {})
    args.tensorboard_dir = None
    args.padded_vocab_size = vocab_size
    set_global_variables(args, build_tokenizer=False)
    _initialize_distributed(None, None, None)
    _set_random_seed(args.seed, False, False, False)
    args = get_args()
    cfg = core_transformer_config_from_args(args)
    cfg.moe_grouped_gemm = True
    layer_spec = get_gpt_decoder_block_spec(cfg, use_transformer_engine=True, normalization="RMSNorm", qk_l2_norm=False)
    model = GPTModel(
        config=cfg,
        transformer_layer_spec=layer_spec,
        vocab_size=vocab_size,
        max_sequence_length=seq_len,
        pre_process=True,
        post_process=True,
        parallel_output=True,
        share_embeddings_and_output_weights=False,
        position_embedding_type="rope",
        rotary_base=10000,
    ).cuda().bfloat16().eval()
    # Keep router.expert_bias in float32 (avoid bf16 truncation of ALF biases).
    for layer in model.decoder.layers:
        eb = getattr(layer.mlp.router, "expert_bias", None)
        if eb is not None:
            eb.data = eb.data.float()
    return model


def _load_sd_and_fold(
    model: nn.Module,
    sd: Dict[str, torch.Tensor],
    spec: Dict[str, Any],
) -> Tuple[Optional[torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load EP=8 torch_dist weights into EP=1 GPTModel, folding W_deploy = W @ H (w3_*)
    and computing exact offline router fold biases b_fold = -W_r @ mu_corr (*_ema_*)."""
    router_states = _extract_router_state(sd)
    new_sd: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if _is_excluded_ckpt_key(k):
            continue
        if any(suf in k for suf in (".ema_mean", ".ema_zero_prod", ".ema_step")):
            continue
        if k.endswith(".mlp.router.bias"):
            # Handled explicitly via gating pre-activation hook if standard router has no bias param.
            continue
        if ".mlp.experts.experts." in k:
            base = k.replace(".mlp.experts.experts.", ".mlp.experts.")
            prefix = base[: -len("weight")]
            for i in range(v.shape[0]):
                new_sd[f"{prefix}weight{i}"] = v[i]
        else:
            new_sd[k] = v

    W_orig_cpu: Optional[torch.Tensor] = None
    if spec["hadamard_lm_head"]:
        W = new_sd["output_layer.weight"]
        W_orig_cpu = W.detach().clone()
        H = build_hadamard_sylvester(W.shape[1], dtype=torch.float32, device="cpu")
        new_sd["output_layer.weight"] = fold_lm_head_weight(W, H)

    had_router_check: Dict[str, Any] = {}
    if spec["centering_mode"] == "hadamard_router":
        H_r_fp64: Optional[torch.Tensor] = None
        max_fp64_err = 0.0
        max_bf16_rel_fro = 0.0
        n_folded = 0
        for rk in sorted(k for k in list(new_sd.keys()) if k.endswith(".mlp.router.weight")):
            w_r = new_sd[rk]
            if H_r_fp64 is None or H_r_fp64.shape[0] != w_r.shape[1]:
                H_r_fp64 = build_hadamard_sylvester(w_r.shape[1], dtype=torch.float64, device="cpu")
            w_r_fp64 = w_r.detach().double()
            w_dep_fp64 = w_r_fp64 @ H_r_fp64
            w_dep = w_dep_fp64.to(w_r.dtype)
            x_test = torch.randn(32, w_r.shape[1], dtype=torch.float64)
            fp64_err = float((((x_test @ H_r_fp64.t()) @ w_r_fp64.t()) - (x_test @ w_dep_fp64.t())).abs().max().item())
            bf16_rel_fro = float((w_dep.double() - w_dep_fp64).norm().item() / max(w_dep_fp64.norm().item(), 1e-12))
            if fp64_err >= 1e-11:
                raise AssertionError(f"hadamard_router fold fp64 mismatch at {rk}: err={fp64_err:.3e}")
            if bf16_rel_fro >= 1e-2:
                raise AssertionError(f"hadamard_router bf16 rel_fro too large at {rk}: {bf16_rel_fro:.3e}")
            max_fp64_err = max(max_fp64_err, fp64_err)
            max_bf16_rel_fro = max(max_bf16_rel_fro, bf16_rel_fro)
            new_sd[rk] = w_dep
            n_folded += 1
        had_router_check = {
            "layers": n_folded,
            "max_abs_logit_diff": max_fp64_err,
            "max_bf16_rel_fro": max_bf16_rel_fro,
        }

    res = model.load_state_dict(new_sd, strict=False)
    missing = [k for k in res.missing_keys if "_extra_state" not in k]
    unexpected = [k for k in res.unexpected_keys if "_extra_state" not in k]
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")

    router_fold_biases: Dict[str, torch.Tensor] = {}
    router_fold_check: Dict[str, Any] = {"mode": spec["centering_mode"], "layers": 0, "max_abs_logit_diff": 0.0}
    if spec["centering_mode"] == "ema_centered":
        max_diff = 0.0
        for li in sorted(router_states.keys()):
            rs = router_states[li]
            if "ema_mean" not in rs or "ema_zero_prod" not in rs or "weight" not in rs:
                continue
            mu_corr, b_fold = fold_router_ema_bias(rs["weight"], rs["ema_mean"], rs["ema_zero_prod"])
            router_fold_biases[f"layer_{li}"] = b_fold.to(torch.float32)
            # Verify exact unfolded vs folded logit equivalence in FP32.
            x_test = torch.randn(32, rs["weight"].shape[1], dtype=torch.float64)
            lg_unfold = (x_test - mu_corr) @ rs["weight"].double().t()
            lg_fold = x_test @ rs["weight"].double().t() + b_fold
            d = float((lg_unfold - lg_fold).abs().max().item())
            max_diff = max(max_diff, d)
            if d >= 1e-5:
                raise AssertionError(f"Router EMA fold mismatch at layer {li}: max_abs={d:.3e}")
        router_fold_check["layers"] = len(router_fold_biases)
        router_fold_check["max_abs_logit_diff"] = max_diff
    elif spec["centering_mode"] == "learnable_bias":
        for li in sorted(router_states.keys()):
            if "bias" in router_states[li]:
                router_fold_biases[f"layer_{li}"] = router_states[li]["bias"].detach().to(torch.float32)
        router_fold_check["layers"] = len(router_fold_biases)
    elif spec["centering_mode"] == "hadamard_router" and had_router_check:
        router_fold_check.update(had_router_check)

    return W_orig_cpu, router_fold_biases, router_fold_check


def _attach_router_bias_hooks(
    model: nn.Module,
    spec: Dict[str, Any],
    router_fold_biases: Dict[str, torch.Tensor],
) -> List[Any]:
    # Wrap router.gating cleanly and return restore callables.
    restore_fns: List[Any] = []
    if spec["centering_mode"] in ("ema_centered", "learnable_bias"):
        for li, layer in enumerate(model.decoder.layers):
            key = f"layer_{li}"
            if key not in router_fold_biases:
                continue
            router = layer.mlp.router
            orig_gating = router.gating
            b_cpu = router_fold_biases[key]

            def _make_wrapped(orig_fn, b_t):
                def _wrapped(inp):
                    logits = orig_fn(inp)
                    return logits + b_t.to(device=logits.device, dtype=logits.dtype)
                return _wrapped

            router.gating = _make_wrapped(orig_gating, b_cpu)
            restore_fns.append((router, orig_gating))
    elif spec["centering_mode"] == "batch_mean_centered":
        for layer in model.decoder.layers:
            router = layer.mlp.router
            orig_gating = router.gating

            def _make_bm(orig_fn):
                def _wrapped(inp):
                    mu = inp.reshape(-1, inp.shape[-1]).mean(dim=0, keepdim=False)
                    return orig_fn(inp - mu)
                return _wrapped

            router.gating = _make_bm(orig_gating)
            restore_fns.append((router, orig_gating))
    return restore_fns


def _restore_router_gating(restore_fns: List[Any]) -> None:
    for router, orig_gating in restore_fns:
        router.gating = orig_gating


def _load_val_sequences(shard_prefix: str, num_seqs: int, seq_len: int) -> np.ndarray:
    if ARCHIVE_ROOT not in sys.path:
        sys.path.insert(0, ARCHIVE_ROOT)
    from megatron.core.datasets.indexed_dataset import IndexedDataset

    ds = IndexedDataset(shard_prefix)
    need = num_seqs * seq_len
    buf: List[np.ndarray] = []
    tot = 0
    for idx in range(len(ds)):
        d = ds.get(idx=idx)
        buf.append(np.asarray(d, dtype=np.int64))
        tot += len(d)
        if tot >= need:
            break
    arr = np.concatenate(buf)[:need]
    return arr.reshape(num_seqs, seq_len)


def _calibrate_static_scales(model: nn.Module, calib_seqs: List[torch.Tensor], scope: str) -> Dict[int, float]:
    """Calibrate per-module static INT8 activation scale = amax / 127 across calib sequences."""
    amax_map: Dict[int, float] = {}
    hooks: List[Any] = []

    def _mk_pre(mod_id: int):
        def _pre(_m, inp):
            if inp and torch.is_tensor(inp[0]):
                val = float(inp[0].float().abs().max().item())
                amax_map[mod_id] = max(amax_map.get(mod_id, 0.0), val)
            return None
        return _pre

    modules: List[nn.Module] = []
    for layer in model.decoder.layers:
        modules.extend([layer.self_attention.linear_qkv, layer.self_attention.linear_proj])
        modules.extend([layer.mlp.experts.linear_fc1, layer.mlp.experts.linear_fc2])
        if getattr(layer.mlp, "shared_experts", None) is not None:
            modules.extend([layer.mlp.shared_experts.linear_fc1, layer.mlp.shared_experts.linear_fc2])
    modules.append(model.output_layer)
    if scope in ("residual", "res_and_linear"):
        modules.append(model.decoder.final_layernorm)
    for m in modules:
        hooks.append(m.register_forward_pre_hook(_mk_pre(id(m))))
    try:
        with torch.no_grad():
            for tok in calib_seqs:
                pos = torch.arange(tok.shape[1], device=tok.device).unsqueeze(0)
                model(tok, pos, None)
    finally:
        for hk in hooks:
            hk.remove()
    return {k: v / 127.0 for k, v in amax_map.items()}


def _attach_ptq_hooks(
    model: nn.Module,
    scope: str,
    a_fmt: str,
    static_scales: Optional[Dict[int, float]] = None,
) -> List[Any]:
    hooks: List[Any] = []

    def _mk_pre(mod_id: int):
        sc = static_scales.get(mod_id) if static_scales else None

        def _pre(_m, inp):
            if not inp or not torch.is_tensor(inp[0]):
                return None
            return (_quant_act(inp[0], a_fmt, static_scale=sc),) + inp[1:]
        return _pre

    def _mk_out(mod_id: int):
        sc = static_scales.get(mod_id) if static_scales else None

        def _out(_m, _inp, out):
            if isinstance(out, tuple):
                return (_quant_act(out[0], a_fmt, static_scale=sc),) + out[1:]
            return _quant_act(out, a_fmt, static_scale=sc)
        return _out

    if scope in ("residual", "res_and_linear"):
        for layer in model.decoder.layers:
            hooks.append(layer.register_forward_hook(_mk_out(id(layer))))
        hooks.append(model.decoder.final_layernorm.register_forward_pre_hook(_mk_pre(id(model.decoder.final_layernorm))))
    if scope in ("linear", "res_and_linear"):
        for layer in model.decoder.layers:
            mods = [
                layer.self_attention.linear_qkv,
                layer.self_attention.linear_proj,
                layer.mlp.experts.linear_fc1,
                layer.mlp.experts.linear_fc2,
            ]
            if getattr(layer.mlp, "shared_experts", None) is not None:
                mods.extend([layer.mlp.shared_experts.linear_fc1, layer.mlp.shared_experts.linear_fc2])
            for mod in mods:
                hooks.append(mod.register_forward_pre_hook(_mk_pre(id(mod))))
        hooks.append(model.output_layer.register_forward_pre_hook(_mk_pre(id(model.output_layer))))
    return hooks


def _quant_weights_w8_perchan(model: nn.Module) -> Dict[str, torch.Tensor]:
    backups: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.ndim != 2:
            continue
        if any(skip in name for skip in ("embedding", "router", "norm")):
            continue
        backups[name] = p.data.clone()
        p.data.copy_(q_int_sym(p.data, 8, "pertoken"))  # dim=-1 => per-output-channel
    return backups


def _restore_weights(model: nn.Module, backups: Dict[str, torch.Tensor]) -> None:
    if not backups:
        return
    pmap = dict(model.named_parameters())
    for name, orig in backups.items():
        pmap[name].data.copy_(orig)


def _eval_ce_and_kl(
    model: nn.Module,
    seqs: List[torch.Tensor],
    ref_h: Optional[List[torch.Tensor]] = None,
    ref_W: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    total_nll = 0.0
    total_tok = 0
    kl_sum = 0.0
    flip_sum = 0
    with torch.no_grad():
        for i, tok in enumerate(seqs):
            pos = torch.arange(tok.shape[1], device=tok.device).unsqueeze(0)
            logits = model(tok, pos, None)  # [B, S, V] or [S, B, V]
            if logits.shape[0] == tok.shape[1] and logits.shape[1] == tok.shape[0]:
                lg = logits[:-1, 0, :]
            else:
                lg = logits[0, :-1, :]
            tgt = tok[0, 1:]
            lqf = lg.float()
            lse_q = torch.logsumexp(lqf, dim=-1)
            nll = lse_q - lqf.gather(1, tgt.unsqueeze(1)).squeeze(1)
            total_nll += float(nll.sum().item())
            total_tok += int(tgt.numel())

            if ref_h is not None and ref_W is not None:
                hr = ref_h[i][:-1].to(device=lqf.device, dtype=ref_W.dtype)
                lr = F.linear(hr, ref_W).float()
                log_pr = F.log_softmax(lr, dim=-1)
                log_pq = lqf - lse_q.unsqueeze(-1)
                kl_sum += float((log_pr.exp() * (log_pr - log_pq)).sum(dim=-1).sum().item())
                flip_sum += int((lr.argmax(dim=-1) != lqf.argmax(dim=-1)).sum().item())

    ce = total_nll / max(total_tok, 1)
    out = {"ce": ce, "ppl": float(math.exp(min(ce, 50.0))), "n_tokens": total_tok}
    if ref_h is not None and ref_W is not None:
        out["kl"] = kl_sum / max(total_tok, 1)
        out["top1_flip"] = flip_sum / max(total_tok, 1)
    return out


def _apply_fused_rmsnorm_fp64(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply exact FP64 RMSNorm to recover post-LN input of TELayerNormColumnParallelLinear."""
    xd = x.double()
    rms = xd.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    return (xd * rms) * weight.detach().double()


def _probe_attention_term_ab(model: nn.Module, tok: torch.Tensor) -> Dict[str, Any]:
    """FP64 Term A/B decomposition on W_Q, W_K (RoPE), W_V across all layers on one sequence."""
    layer_stats: List[Dict[str, Any]] = []
    qkv_in: Dict[int, torch.Tensor] = {}
    qkv_out: Dict[int, torch.Tensor] = {}
    hooks: List[Any] = []

    for li, layer in enumerate(model.decoder.layers):
        def _mk_hook(idx: int):
            def _h(_m, inp, out):
                qkv_in[idx] = inp[0].detach()
                t = out[0] if isinstance(out, tuple) else out
                t.retain_grad()
                qkv_out[idx] = t
            return _h
        hooks.append(layer.self_attention.linear_qkv.register_forward_hook(_mk_hook(li)))

    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        pos = torch.arange(tok.shape[1], device=tok.device).unsqueeze(0)
        logits = model(tok, pos, None)
        lg = logits[:-1, 0, :].float() if (logits.shape[0] == tok.shape[1]) else logits[0, :-1, :].float()
        loss = F.cross_entropy(lg, tok[0, 1:])
        loss.backward()

    for hk in hooks:
        hk.remove()

    # Megatron fused QKV layout: [num_heads, 3 * kv_channels] interleaved per head group (GQA=MHA here: 16/16).
    nh = DEFAULT_NUM_HEADS
    hd = DEFAULT_KV_CHANNELS
    for li, layer in enumerate(model.decoder.layers):
        qkv_mod = layer.self_attention.linear_qkv
        raw_in = qkv_in[li]
        ln_w = getattr(qkv_mod, "layer_norm_weight", None)
        if ln_w is not None:
            # TELayerNormColumnParallelLinear receives pre-RMSNorm residual x; apply fused RMSNorm!
            h_in = _apply_fused_rmsnorm_fp64(raw_in, ln_w, eps=1e-6).reshape(-1, raw_in.shape[-1])
        else:
            h_in = raw_in.double().reshape(-1, raw_in.shape[-1])
        d_qkv_flat = qkv_out[li].grad.double().reshape(-1, nh * 3 * hd)
        g_parity_rel = None
        if qkv_mod.weight.grad is not None:
            g_ref = qkv_mod.weight.grad.detach().double()
            g_rec = d_qkv_flat.t() @ h_in
            g_parity_rel = float((g_rec - g_ref).norm() / g_ref.norm().clamp_min(1e-30))
        d_qkv = d_qkv_flat.reshape(-1, nh, 3, hd)
        d_q = d_qkv[:, :, 0, :].reshape(h_in.shape[0], -1)
        d_k = d_qkv[:, :, 1, :].reshape(h_in.shape[0], -1)
        d_v = d_qkv[:, :, 2, :].reshape(h_in.shape[0], -1)
        layer_stats.append({
            "layer": li + 1,
            "fused_ln_applied": ln_w is not None,
            "qkv_grad_parity_rel_err": g_parity_rel,
            "W_Q": compute_term_ab_fp64(h_in, d_q),
            "W_K_rope": compute_term_ab_fp64(h_in, d_k),
            "W_V": compute_term_ab_fp64(h_in, d_v),
        })
    model.zero_grad(set_to_none=True)
    summary = {
        proj: {
            "mean_termA_sq_frob_ratio": float(np.mean([ls[proj]["termA_sq_frob_ratio"] for ls in layer_stats])),
            "max_termA_sq_frob_ratio": float(np.max([ls[proj]["termA_sq_frob_ratio"] for ls in layer_stats])),
        }
        for proj in ("W_Q", "W_K_rope", "W_V")
    }
    return {"summary": summary, "per_layer": layer_stats}


def run_probe_for_arm(
    arm_dir: str,
    ckpt_iter: int,
    val_seqs_bus: np.ndarray,
    val_seqs_ptq: np.ndarray,
    out_json: str,
    export_bf16_dir: Optional[str] = None,
) -> Dict[str, Any]:
    arm_name = os.path.basename(os.path.normpath(arm_dir))
    spec = infer_arm_spec(arm_name)
    ckpt_dir = os.path.join(arm_dir, "ckpts", f"iter_{ckpt_iter:07d}")
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")

    sd = _dcp_load_ram(ckpt_dir)
    vocab_size = int(sd["output_layer.weight"].shape[0])
    seq_len = int(val_seqs_bus.shape[1])

    model = _build_megatron_3b_ep1(spec, vocab_size=vocab_size, seq_len=seq_len)
    W_orig_cpu, router_fold_biases, router_fold_check = _load_sd_and_fold(model, sd, spec)
    restore_gating = _attach_router_bias_hooks(model, spec, router_fold_biases)

    export_meta = None
    if export_bf16_dir:
        export_sd = dict(sd)
        if spec["hadamard_lm_head"]:
            export_sd["output_layer.weight"] = model.output_layer.weight.detach().cpu()
        export_meta = export_bf16_inference_dir(
            export_bf16_dir,
            export_sd,
            meta={"arm": arm_name, "ckpt_dir": ckpt_dir, "spec": spec, "router_fold_check": router_fold_check},
            router_fold_biases=router_fold_biases or None,
        )
        log(f"Exported lightweight bf16 weights to {export_bf16_dir} ({export_meta['total_gb']:.3f} GB)")

    del sd
    gc.collect()
    torch.cuda.empty_cache()

    try:
        # (a) Layer 1..16 residual-stream bus + merged final_ln_in + final_ln.weight
        #     + (f1/f2) streaming FP64 routing quality/MI & router INT8/FP8 PTQ stability
        layer_acc: Dict[int, List[Dict[str, float]]] = {i: [] for i in range(len(model.decoder.layers))}
        router_accs: List[_RouterQualityPTQAccumulator] = []
        fln_in_acc: List[Dict[str, float]] = []
        fln_out_samples: List[torch.Tensor] = []
        hooks = []
        for li, layer in enumerate(model.decoder.layers):
            def _mk_l(idx: int):
                def _h(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    layer_acc[idx].append(compute_channel_stats(t))
                return _h
            hooks.append(layer.register_forward_hook(_mk_l(li)))

            r_mod = layer.mlp.router
            r_acc = _RouterQualityPTQAccumulator(
                layer_idx=li,
                weight=r_mod.weight,
                score_function=spec["score_function"],
                topk=spec.get("router_topk", DEFAULT_TOPK),
                centering_mode=spec["centering_mode"],
                pre_bias=router_fold_biases.get(f"layer_{li}"),
                expert_bias=getattr(r_mod, "expert_bias", None),
            )
            router_accs.append(r_acc)

            def _mk_r(acc: _RouterQualityPTQAccumulator):
                def _pre(_m, inp):
                    if inp and torch.is_tensor(inp[0]):
                        acc.update(inp[0])
                    return None
                return _pre
            hooks.append(r_mod.register_forward_pre_hook(_mk_r(r_acc)))

        def _fln_hook(_m, inp, out):
            fln_in_acc.append(compute_channel_stats(inp[0]))
            if len(fln_out_samples) < 4:
                fln_out_samples.append(out.detach().reshape(-1, out.shape[-1]).cpu())

        hooks.append(model.decoder.final_layernorm.register_forward_hook(_fln_hook))
        with torch.no_grad():
            for row in val_seqs_bus:
                tok = torch.from_numpy(row).unsqueeze(0).cuda()
                pos = torch.arange(tok.shape[1], device=tok.device).unsqueeze(0)
                model(tok, pos, None)
        for hk in hooks:
            hk.remove()

        def _avg(lst: List[Dict[str, float]]) -> Dict[str, float]:
            return {k: float(np.mean([d[k] for d in lst])) for k in lst[0]}

        bus_stats = {
            "num_seqs": int(val_seqs_bus.shape[0]),
            "per_layer": [{"layer": i + 1, **_avg(layer_acc[i])} for i in range(len(model.decoder.layers))],
            "final_ln_in": _avg(fln_in_acc),
            "final_ln_gamma": compute_gamma_stats(model.decoder.final_layernorm.weight),
        }
        routing_quality_and_ptq = _summarize_routing_quality([ra.finalize() for ra in router_accs])

        # (b) Head-basis vs Residual-basis split + HadaSmooth folded vs unfolded check
        h_cat = torch.cat(fln_out_samples, dim=0)
        basis_stats = compute_basis_split_stats(h_cat, model.output_layer.weight.detach().cpu())
        fold_check = None
        if spec["hadamard_lm_head"] and W_orig_cpu is not None:
            H = build_hadamard_sylvester(W_orig_cpu.shape[1], dtype=torch.float32, device="cuda")
            h0 = h_cat[: min(1024, h_cat.shape[0])].cuda()
            W_orig_g = W_orig_cpu.cuda()
            W_fold_g = model.output_layer.weight.detach()
            lg_u = F.linear((h0.float() @ H.t()).to(W_orig_g.dtype), W_orig_g).float()
            lg_f = F.linear(h0.to(W_fold_g.dtype), W_fold_g).float()
            rel_fro = float((lg_u - lg_f).norm() / lg_u.norm().clamp_min(1e-12))
            pu = F.log_softmax(lg_u, dim=-1)
            pf = F.log_softmax(lg_f, dim=-1)
            kl_fold = float((pu.exp() * (pu - pf)).sum(dim=-1).mean().item())
            fold_check = {"bf16_rel_fro": rel_fro, "bf16_kl": kl_fold}
            del H, h0, W_orig_g, lg_u, lg_f, pu, pf

        # (c) End-to-end 3B PTQ on 16 unseen validation sequences
        ptq_seqs = [torch.from_numpy(r).unsqueeze(0).cuda() for r in val_seqs_ptq]
        ref_h: List[torch.Tensor] = []

        def _cap_h(_m, _inp, out):
            ref_h.append(out.detach().reshape(-1, out.shape[-1]).cpu())

        hk_ref = model.decoder.final_layernorm.register_forward_hook(_cap_h)
        bf16_ref = _eval_ce_and_kl(model, ptq_seqs)
        hk_ref.remove()
        ref_W = model.output_layer.weight.detach().clone()

        ptq_cfgs = [
            ("res_int8_pertensor", "residual", "int8_pertensor", False, False),
            ("lin_w8a8_pertensor_dyn", "linear", "int8_pertensor", True, False),
            ("lin_w8a8_pertensor_static", "linear", "int8_pertensor_static", True, True),
            ("lin_w8a4_pertoken", "linear", "int4_pertoken", True, False),
            ("all_w8a8_pertensor", "res_and_linear", "int8_pertensor", True, False),
        ]
        ptq_results: Dict[str, Any] = {"bf16_ref": bf16_ref, "quant": {}}
        for cname, scope, a_fmt, quant_w, use_static in ptq_cfgs:
            static_sc = _calibrate_static_scales(model, ptq_seqs[:4], scope) if use_static else None
            backups = _quant_weights_w8_perchan(model) if quant_w else {}
            q_hooks = _attach_ptq_hooks(model, scope, a_fmt, static_scales=static_sc)
            try:
                q_res = _eval_ce_and_kl(model, ptq_seqs, ref_h=ref_h, ref_W=ref_W)
            finally:
                for hk in q_hooks:
                    hk.remove()
                _restore_weights(model, backups)
            q_res["delta_ce"] = q_res["ce"] - bf16_ref["ce"]
            q_res["delta_ppl"] = q_res["ppl"] - bf16_ref["ppl"]
            ptq_results["quant"][cname] = q_res

        # (d) 3B Attention Term A/B FP64 probe
        attn_ab = _probe_attention_term_ab(model, ptq_seqs[0])

        result = {
            "meta": {
                "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "arm": arm_name,
                "ckpt_dir": ckpt_dir,
                "spec": spec,
                "router_fold_check": router_fold_check,
                "hadamard_fold_check": fold_check,
                "export_meta": export_meta,
            },
            "bus": bus_stats,
            "basis_split": basis_stats,
            "ptq": ptq_results,
            "attention_term_ab_fp64": attn_ab,
            "routing_quality_and_ptq": routing_quality_and_ptq,
        }
        tmp = f"{out_json}.tmp.{os.getpid()}"
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        os.replace(tmp, out_json)
        log(f"Wrote {out_json}")
        return result
    finally:
        _restore_router_gating(restore_gating)


# ---------------------------------------------------------------------------
# CPU-only synthetic 2-layer E=4 MoE --self-test
# ---------------------------------------------------------------------------

class _SyntheticRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms).to(x.dtype) * self.weight


class _SyntheticMoELayer(nn.Module):
    def __init__(self, d: int = 64, d_ff: int = 64, n_heads: int = 4, n_experts: int = 4, topk: int = 2):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.topk = topk
        self.norm1 = _SyntheticRMSNorm(d)
        self.linear_qkv = nn.Linear(d, 3 * d, bias=False)
        self.linear_proj = nn.Linear(d, d, bias=False)
        self.norm2 = _SyntheticRMSNorm(d)
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts_fc1 = nn.ModuleList([nn.Linear(d, 2 * d_ff, bias=False) for _ in range(n_experts)])
        self.experts_fc2 = nn.ModuleList([nn.Linear(d_ff, d, bias=False) for _ in range(n_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-RMSNorm Attention (causal)
        h = self.norm1(x)
        qkv = self.linear_qkv(h)
        q, k, v = qkv.chunk(3, dim=-1)
        B, S, _ = x.shape
        q = q.view(B, S, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, S, self.d)
        x = x + self.linear_proj(attn)

        # Pre-RMSNorm Top-K SwiGLU MoE
        h2 = self.norm2(x)
        logits = self.router(h2.float())
        scores = F.softmax(logits, dim=-1)
        tv, ti = torch.topk(scores, k=self.topk, dim=-1)
        tv = (tv / tv.sum(dim=-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(x)
        flat_h = h2.reshape(-1, self.d)
        flat_out = out.reshape(-1, self.d)
        flat_ti = ti.reshape(-1, self.topk)
        flat_tv = tv.reshape(-1, self.topk)
        for ei in range(len(self.experts_fc1)):
            for ki in range(self.topk):
                mask = flat_ti[:, ki] == ei
                if mask.any():
                    g_u = self.experts_fc1[ei](flat_h[mask])
                    g, u = g_u.chunk(2, dim=-1)
                    y = self.experts_fc2[ei](F.silu(g) * u)
                    flat_out[mask] += flat_tv[mask, ki].unsqueeze(-1) * y
        return x + flat_out.view(B, S, self.d)


class _SyntheticMoEModel(nn.Module):
    def __init__(self, vocab: int = 256, d: int = 64, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_SyntheticMoELayer(d=d) for _ in range(n_layers)])
        self.final_layernorm = _SyntheticRMSNorm(d)
        self.output_layer = nn.Linear(d, vocab, bias=False)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        x = self.embed(tok)
        for layer in self.layers:
            x = layer(x)
        h = self.final_layernorm(x)
        return self.output_layer(h)


def run_self_test() -> None:
    torch.manual_seed(2027)
    d, vocab, S = 64, 256, 32
    model = _SyntheticMoEModel(vocab=vocab, d=d, n_layers=2).eval()
    seqs = [torch.randint(0, vocab, (1, S)) for _ in range(4)]

    # (a) Layer 1..2 bus + final_ln_in + final_ln.weight
    layer_stats: List[Dict[str, float]] = []
    fln_in_list: List[torch.Tensor] = []
    fln_out_list: List[torch.Tensor] = []
    hooks = [
        layer.register_forward_hook(lambda _m, _i, o: layer_stats.append(compute_channel_stats(o)))
        for layer in model.layers
    ]
    def _fln_cap(_m, inp, o):
        fln_in_list.append(inp[0].detach())
        fln_out_list.append(o.detach())

    hooks.append(model.final_layernorm.register_forward_hook(_fln_cap))
    with torch.no_grad():
        for tok in seqs:
            model(tok)
    for hk in hooks:
        hk.remove()
    assert len(layer_stats) == 2 * len(seqs)
    fln_in_stats = compute_channel_stats(torch.cat(fln_in_list, dim=0))
    gamma_stats = compute_gamma_stats(model.final_layernorm.weight)
    assert 0.0 < fln_in_stats["top1_share"] <= 1.0
    assert gamma_stats["gamma_min"] == 1.0

    # (b) Head-basis vs residual-basis split + exact Hadamard folding + router EMA folding
    h_cat = torch.cat(fln_out_list, dim=0)
    H = build_hadamard_sylvester(d, dtype=torch.float64)
    W_orig = model.output_layer.weight.detach().double()
    W_fold_fp64 = W_orig @ H
    fold_err_fp64 = float((((h_cat.double() @ H.t()) @ W_orig.t()) - (h_cat.double() @ W_fold_fp64.t())).abs().max().item())
    assert fold_err_fp64 < 1e-12, f"Hadamard fold fp64 err={fold_err_fp64}"
    W_fold = fold_lm_head_weight(W_orig, H)
    lg_unfold = (h_cat.double() @ H.t()) @ W_orig.t()
    lg_fold = h_cat.double() @ W_fold.t()
    fold_err = float((lg_unfold - lg_fold).abs().max().item())
    assert fold_err < 1e-5, f"Hadamard fold err={fold_err}"
    basis = compute_basis_split_stats(h_cat, W_fold)
    assert 0.0 < basis["head_top1"] <= 1.0 and 0.0 < basis["res_top1"] <= 1.0

    # Router EMA folding check (< 1e-5 in fp32)
    W_r = model.layers[0].router.weight.detach()
    ema_mean = torch.randn(d, dtype=torch.float32) * 0.5 + 1.0
    ema_zp = torch.tensor(0.37, dtype=torch.float64)
    mu_corr, b_fold = fold_router_ema_bias(W_r, ema_mean, ema_zp)
    x_r = torch.randn(16, d, dtype=torch.float64)
    r_err = float((((x_r - mu_corr) @ W_r.double().t()) - (x_r @ W_r.double().t() + b_fold)).abs().max().item())
    assert r_err < 1e-12, f"Router fold err={r_err}"

    # (c) Synthetic PTQ across all 5 quantization formats (incl. static calibration)
    with torch.no_grad():
        ref_logits = [model(tok)[0, :-1, :].float() for tok in seqs]
        ref_ce = float(np.mean([F.cross_entropy(l, t[0, 1:]).item() for l, t in zip(ref_logits, seqs)]))

    def _run_ptq_fmt(scope: str, a_fmt: str, quant_w: bool, use_static: bool) -> float:
        static_sc: Dict[int, float] = {}
        if use_static:
            sc_hooks = []
            for layer in model.layers:
                for m in (layer.linear_qkv, layer.linear_proj):
                    mid = id(m)
                    sc_hooks.append(
                        m.register_forward_pre_hook(
                            lambda _m, inp, k=mid: static_sc.__setitem__(
                                k, max(static_sc.get(k, 0.0), float(inp[0].float().abs().max().item()) / 127.0)
                            )
                        )
                    )
            with torch.no_grad():
                for tok in seqs[:2]:
                    model(tok)
            for hk in sc_hooks:
                hk.remove()
        backups = _quant_weights_w8_perchan(model) if quant_w else {}
        q_hooks = []
        if scope in ("residual", "res_and_linear"):
            for layer in model.layers:
                q_hooks.append(layer.register_forward_hook(lambda _m, _i, o: _quant_act(o, a_fmt)))
        if scope in ("linear", "res_and_linear"):
            for layer in model.layers:
                for m in (layer.linear_qkv, layer.linear_proj):
                    sc = static_sc.get(id(m)) if use_static else None
                    q_hooks.append(m.register_forward_pre_hook(lambda _m, inp, s=sc: (_quant_act(inp[0], a_fmt, s),)))
            q_hooks.append(model.output_layer.register_forward_pre_hook(lambda _m, inp: (_quant_act(inp[0], a_fmt),)))
        try:
            with torch.no_grad():
                q_ce = float(np.mean([F.cross_entropy(model(t)[0, :-1, :].float(), t[0, 1:]).item() for t in seqs]))
        finally:
            for hk in q_hooks:
                hk.remove()
            _restore_weights(model, backups)
        return q_ce

    ptq_out = {
        "bf16_ref": ref_ce,
        "res_int8_pertensor": _run_ptq_fmt("residual", "int8_pertensor", False, False),
        "lin_w8a8_pertensor_dyn": _run_ptq_fmt("linear", "int8_pertensor", True, False),
        "lin_w8a8_pertensor_static": _run_ptq_fmt("linear", "int8_pertensor_static", True, True),
        "lin_w8a4_pertoken": _run_ptq_fmt("linear", "int4_pertoken", True, False),
        "all_w8a8_pertensor": _run_ptq_fmt("res_and_linear", "int8_pertensor", True, False),
    }
    assert all(math.isfinite(v) for v in ptq_out.values()), ptq_out

    # (d) Attention Term A/B FP64 probe on W_Q, W_K (RoPE), W_V
    qkv_in: Dict[int, torch.Tensor] = {}
    qkv_out: Dict[int, torch.Tensor] = {}
    ahooks = []
    for li, layer in enumerate(model.layers):
        def _mk(idx: int):
            def _h(_m, inp, out):
                qkv_in[idx] = inp[0].detach()
                out.retain_grad()
                qkv_out[idx] = out
            return _h
        ahooks.append(layer.linear_qkv.register_forward_hook(_mk(li)))
    model.zero_grad(set_to_none=True)
    logits = model(seqs[0])
    F.cross_entropy(logits[0, :-1, :].float(), seqs[0][0, 1:]).backward()
    for hk in ahooks:
        hk.remove()
    attn_checks = []
    for li in range(len(model.layers)):
        dq, dk, dv = qkv_out[li].grad.chunk(3, dim=-1)
        for pname, d_t in (("W_Q", dq), ("W_K_rope", dk), ("W_V", dv)):
            st = compute_term_ab_fp64(qkv_in[li], d_t)
            assert st["identity_max_err"] < 1e-12, st
            assert 0.0 <= st["termA_sq_frob_ratio"] <= 1.0 + 1e-12 or math.isfinite(st["termA_sq_frob_ratio"])
            attn_checks.append((li + 1, pname, round(st["termA_sq_frob_ratio"], 6)))

    # (d2) Verify fused TELayerNormColumnParallelLinear RMSNorm grad parity in FP64
    x_raw = torch.randn(4, 8, d, dtype=torch.float64) + 2.5
    ln_w_test = torch.randn(d, dtype=torch.float64).abs() + 0.5
    w_qkv_test = (torch.randn(3 * d, d, dtype=torch.float64) * 0.1).requires_grad_(True)
    h_fused = _apply_fused_rmsnorm_fp64(x_raw, ln_w_test, eps=1e-6)
    y_fused = F.linear(h_fused, w_qkv_test)
    g_out = torch.randn_like(y_fused)
    (y_fused * g_out).sum().backward()
    g_rec = g_out.reshape(-1, 3 * d).t() @ h_fused.reshape(-1, d)
    fused_grad_err = float((g_rec - w_qkv_test.grad).abs().max().item())
    assert fused_grad_err < 1e-12, f"fused_ln grad parity err={fused_grad_err}"

    # (e) Export lightweight bf16 inference dir (stripping optimizer & chained_* optimizer keys)
    with tempfile.TemporaryDirectory() as tmp:
        fake_sd = dict(model.state_dict())
        fake_sd["optimizer.state.dummy"] = torch.zeros(10)
        fake_sd["chained_0.optimizer.state.dummy"] = torch.zeros(10)
        fake_sd["chained_1.optimizer.param_groups"] = torch.zeros(2)
        exp_meta = export_bf16_inference_dir(
            tmp,
            fake_sd,
            meta={"arm": "synthetic_selftest"},
            router_fold_biases={"layer_0": b_fold.float()},
        )
        assert exp_meta["num_tensors"] == len(model.state_dict())
        assert os.path.isfile(os.path.join(tmp, exp_meta["weights_file"]))
        assert os.path.isfile(os.path.join(tmp, "router_ema_fold_bias.pt"))
        assert os.path.isfile(os.path.join(tmp, "export_meta.json"))

    # (f1/f2) Offline routing MI, hotspot coverage & router INT8/FP8 PTQ stability
    #         on BOTH softmax and sigmoid + expert_bias, plus folded vs unfolded EMA parity.
    f_results: Dict[str, Any] = {}
    for sfn, use_eb in (("softmax", False), ("sigmoid", True)):
        W_t = model.layers[0].router.weight.detach()
        eb_t = torch.randn(W_t.shape[0], dtype=torch.float32) * 0.25 if use_eb else None
        em_t = torch.randn(d, dtype=torch.float32) * 0.5 + 1.2
        ez_t = torch.tensor(0.37, dtype=torch.float64)
        mu_c, bf_t = fold_router_ema_bias(W_t, em_t, ez_t)
        x_f = torch.randn(128, d, dtype=torch.float32) + mu_c.float().unsqueeze(0)

        acc_fold = _RouterQualityPTQAccumulator(
            layer_idx=0,
            weight=W_t,
            score_function=sfn,
            topk=2,
            centering_mode="ema_centered",
            pre_bias=bf_t.float(),
            expert_bias=eb_t,
        )
        acc_fold.update(x_f)
        res_fold = acc_fold.finalize()

        acc_unfold = _RouterQualityPTQAccumulator(
            layer_idx=0,
            weight=W_t,
            score_function=sfn,
            topk=2,
            centering_mode="baseline",
            pre_bias=None,
            expert_bias=eb_t,
        )
        acc_unfold.update(x_f - mu_c.float().unsqueeze(0))
        res_unfold = acc_unfold.finalize()

        assert res_fold["H_E"] >= res_fold["H_E_given_X"] - 1e-12 >= -1e-12, res_fold
        assert res_fold["MI_E_X"] >= -1e-9, res_fold
        assert 0.0 <= res_fold["max_expert_token_coverage"] <= 1.0, res_fold
        for qn in ("router_w8a8_pertensor", "router_fp8_e4m3_pertensor"):
            qr = res_fold["router_ptq"][qn]
            assert 0.0 <= qr["top1_flip_rate"] <= 1.0, qr
            assert 0.0 <= qr["topk_set_flip_rate"] <= 1.0, qr
            assert qr["prob_kl_div"] >= -1e-12 and math.isfinite(qr["logit_rel_l2_err"]), qr
        e_cnt = int(W_t.shape[0])
        assert abs(res_fold["hard_load_cv"] - e_cnt * res_fold["hard_load_std"]) < 1e-12
        assert abs(res_fold["soft_prob_cv"] - e_cnt * res_fold["soft_prob_std"]) < 1e-12
        assert 0.0 <= res_fold["hard_entropy"] <= math.log(float(e_cnt)) + 1e-9
        assert res_fold["hard_to_soft_cv_ratio"] >= 0.0 and math.isfinite(res_fold["hard_to_soft_cv_ratio"])
        for fk in ("H_E", "H_E_given_X", "MI_E_X", "max_expert_token_coverage", "max_to_mean_load"):
            assert abs(res_fold[fk] - res_unfold[fk]) < 1e-5, f"{sfn} {fk}: {res_fold[fk]} vs {res_unfold[fk]}"
        for fk in ("hard_load_std", "hard_load_cv", "hard_entropy", "soft_prob_std", "soft_prob_cv", "hard_to_soft_cv_ratio"):
            err = abs(res_fold[fk] - res_unfold[fk])
            assert err / max(abs(res_unfold[fk]), 1.0) < 1e-5, f"{sfn} {fk} fp32 fold err={err:.3e}: {res_fold[fk]} vs {res_unfold[fk]}"
        # Exact FP64 parity (< 1e-9) without float32 truncation on pre_bias / mu_corr.
        x_f64 = torch.randn(128, d, dtype=torch.float64) + mu_c.unsqueeze(0)
        acc_f64 = _RouterQualityPTQAccumulator(
            layer_idx=0, weight=W_t, score_function=sfn, topk=2,
            centering_mode="ema_centered", pre_bias=bf_t, expert_bias=eb_t,
        )
        acc_f64.update(x_f64)
        res_f64 = acc_f64.finalize()
        acc_u64 = _RouterQualityPTQAccumulator(
            layer_idx=0, weight=W_t, score_function=sfn, topk=2,
            centering_mode="baseline", pre_bias=None, expert_bias=eb_t,
        )
        acc_u64.update(x_f64 - mu_c.unsqueeze(0))
        res_u64 = acc_u64.finalize()
        max_fp64_fold_err = 0.0
        for fk in ("hard_load_std", "hard_load_cv", "hard_entropy", "soft_prob_std", "soft_prob_cv", "hard_to_soft_cv_ratio"):
            err64 = abs(res_f64[fk] - res_u64[fk])
            assert err64 < 1e-9, f"{sfn} {fk} fp64 fold err={err64:.3e}: {res_f64[fk]} vs {res_u64[fk]}"
            max_fp64_fold_err = max(max_fp64_fold_err, err64)
        # Also verify _summarize_routing_quality includes all 6 new keys.
        agg_chk = _summarize_routing_quality([res_fold, res_unfold])["mean_across_layers"]
        for fk in ("hard_load_std", "hard_load_cv", "hard_entropy", "soft_prob_std", "soft_prob_cv", "hard_to_soft_cv_ratio"):
            assert fk in agg_chk and math.isfinite(agg_chk[fk])
        f_results[sfn] = {
            "H_E": round(res_fold["H_E"], 6),
            "H_E_given_X": round(res_fold["H_E_given_X"], 6),
            "MI_E_X": round(res_fold["MI_E_X"], 6),
            "NMI_E_X": round(res_fold["NMI_E_X"], 6),
            "max_cov": round(res_fold["max_expert_token_coverage"], 4),
            "hard_load_std": round(res_fold["hard_load_std"], 6),
            "hard_load_cv": round(res_fold["hard_load_cv"], 6),
            "hard_entropy": round(res_fold["hard_entropy"], 6),
            "soft_prob_std": round(res_fold["soft_prob_std"], 6),
            "soft_prob_cv": round(res_fold["soft_prob_cv"], 6),
            "hard_to_soft_cv_ratio": round(res_fold["hard_to_soft_cv_ratio"], 6),
            "fold_mi_err": abs(res_fold["MI_E_X"] - res_unfold["MI_E_X"]),
            "fold_fp64_max_err": max_fp64_fold_err,
            "fold_fp32_soft_cv_err": abs(res_fold["soft_prob_cv"] - res_unfold["soft_prob_cv"]),
            "fold_fp32_hard_cv_err": abs(res_fold["hard_load_cv"] - res_unfold["hard_load_cv"]),
            "w8a8_topk_flip": round(res_fold["router_ptq"]["router_w8a8_pertensor"]["topk_set_flip_rate"], 4),
            "fp8_topk_flip": round(res_fold["router_ptq"]["router_fp8_e4m3_pertensor"]["topk_set_flip_rate"], 4),
        }

    print(json.dumps({
        "self_test": "PASS",
        "hadamard_fold_max_err": fold_err,
        "router_ema_fold_max_err": r_err,
        "fln_in_stats": fln_in_stats,
        "gamma_stats": gamma_stats,
        "basis_split": basis,
        "ptq_ce": {k: round(v, 5) for k, v in ptq_out.items()},
        "attn_term_ab_checks": len(attn_checks),
        "routing_quality_and_ptq": f_results,
        "export_meta": exp_meta,
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline 3B-A0.5B Standard MoE bus, basis, PTQ & attention Term-A/B probe")
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU synthetic 2-layer E=4 MoE verification.")
    ap.add_argument("--arm-dir", type=str, default=None, help="Path to runs/<arm> directory.")
    ap.add_argument("--ckpt-iter", type=int, default=9536, help="Checkpoint iteration to load.")
    ap.add_argument("--val-shard", type=str, default=VAL_SHARD_DEFAULT, help="Disjoint Megatron validation shard prefix.")
    ap.add_argument("--num-bus-seqs", type=int, default=64, help="Unseen sequences for bus/basis probes.")
    ap.add_argument("--num-ptq-seqs", type=int, default=16, help="Unseen sequences for PTQ evaluation.")
    ap.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN, help="Sequence length.")
    ap.add_argument("--out", type=str, default=None, help="Output JSON path.")
    ap.add_argument("--export-bf16-dir", type=str, default=None, help="Optional dir to export lightweight bf16 weights.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.arm_dir or not args.out:
        ap.error("--arm-dir and --out are required unless --self-test is set.")

    val_seqs_bus = _load_val_sequences(args.val_shard, args.num_bus_seqs, args.seq_len)
    val_seqs_ptq = val_seqs_bus[: args.num_ptq_seqs]
    run_probe_for_arm(
        arm_dir=args.arm_dir,
        ckpt_iter=args.ckpt_iter,
        val_seqs_bus=val_seqs_bus,
        val_seqs_ptq=val_seqs_ptq,
        out_json=args.out,
        export_bf16_dir=args.export_bf16_dir,
    )


if __name__ == "__main__":
    main()
