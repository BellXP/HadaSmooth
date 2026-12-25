#!/usr/bin/env python3
"""Standalone pure-PyTorch loader & verification CLI for the 3B-A0.5B standard MoE suite.

Zero dependency on Megatron-LM or Transformer Engine (requires only torch and safetensors;
transformers and huggingface_hub are optional for tokenization and Hub downloads).

Architecture: 16-layer RMSNorm Transformer (no mHC, no sandwich norm, no MLA, no MTP),
16-head MHA (kv_channels=64) with QK-RMSNorm and non-interleaved RoPE (base=10000.0),
64-expert SwiGLU MoE (ffn_hidden_size=896) with Softmax (No-Aux / Switch Aux /
1-Shared+Top-7) or DeepSeek Sigmoid+ALF routing, and optional Sylvester Hadamard H_1024.

Paper: Incoherent Feedback: Decoupling Common-Mode Gradients at Softmax Boundaries
       https://arxiv.org/abs/2612.31016
Checkpoints: https://huggingface.co/BellXP/IncoherentFeedback
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

__all__ = [
    "build_hadamard_1024",
    "fold_router_ema_bias",
    "StandardMoE3BConfig",
    "StandardMoE3BForCausalLM",
]

DEFAULT_PROMPTS = [
    "In large language models trained with orthogonalized optimizers such as Muon on trunk matrices and AdamW on the language-modeling head, late-layer residual activations can concentrate onto a single coordinate channel.",
    "The rapid expansion of renewable energy grids requires careful balancing between intermittent solar generation, utility-scale battery storage, and long-distance high-voltage transmission lines across continental regions.",
    "During the nineteenth century, advances in precision optics and spectroscopy enabled astronomers to determine the chemical composition of distant stars directly from absorption lines in their emitted light.",
    "Modern compilers optimize tensor computations by fusing elementwise activations with matrix multiplications, reducing off-chip memory traffic while preserving numerical stability across reduced-precision formats.",
]


def build_hadamard_1024(
    dtype: torch.dtype = torch.float32,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Build exact normalized Sylvester Hadamard matrix H_1024 = H_2^(x10).

    Symmetric and orthogonal: H_1024 == H_1024.T and H_1024 @ H_1024 == I.
    Bit-identical to Megatron hadamard.py:build_hadamard_matrix(1024).
    """
    H2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < 1024:
        H = torch.kron(H, H2)
    H = H / math.sqrt(1024.0)
    if dtype == torch.float64:
        return H.to(device=device)
    return H.to(torch.float32).to(device=device, dtype=dtype)


def fold_router_ema_bias(
    W_r: torch.Tensor,
    ema_mean: torch.Tensor,
    ema_zero_prod: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute bias-corrected EMA mean and folded pre-gating bias b_fold = -W_r @ mu_corr.

    Matches training-time fp64 division and matrix-vector product exactly.
    Returns ``(mu_corr_fp32, b_fold_fp32)``.
    """
    denom = float(1.0 - float(ema_zero_prod.double().item()))
    if denom <= 0.0:
        mu_corr_fp64 = torch.zeros_like(ema_mean, dtype=torch.float64)
    else:
        mu_corr_fp64 = ema_mean.double().to(device=W_r.device) / denom
    b_fold_fp32 = -(W_r.detach().double() @ mu_corr_fp64).to(torch.float32)
    return mu_corr_fp64.to(torch.float32), b_fold_fp32


@dataclass
class StandardMoE3BConfig:
    vocab_size: int = 32128
    hidden_size: int = 1024
    num_layers: int = 16
    num_attention_heads: int = 16
    kv_channels: int = 64
    qk_layernorm: bool = True
    rotary_base: float = 10000.0
    rotary_interleaved: bool = False
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    ffn_hidden_size: int = 896
    moe_layer_freq: List[int] = field(default_factory=lambda: [1] * 16)
    num_experts: int = 64
    moe_ffn_hidden_size: int = 896
    moe_router_topk: int = 8
    moe_router_score_function: str = "softmax"
    moe_router_load_balancing_type: str = "none"
    moe_aux_loss_coeff: float = 0.0
    moe_router_enable_expert_bias: bool = False
    moe_router_bias_update_rate: float = 0.0
    moe_router_topk_scaling_factor: Optional[float] = None
    moe_router_centering_mode: str = "baseline"
    moe_router_pre_softmax: bool = False
    moe_router_dtype: str = "fp32"
    moe_shared_expert_intermediate_size: Optional[int] = None
    tie_word_embeddings: bool = False
    lm_head_hadamard: bool = False
    lm_head_hadamard_folded: bool = False
    router_hadamard_folded: bool = False
    hadamard_order: int = 1024
    tokenizer_name: str = "huggyllama/llama-7b"
    diagnostic_only: bool = False

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "StandardMoE3BConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        valid = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**valid)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rmsnorm(x, self.weight, self.eps)


class LayerNormLinear(nn.Module):
    """Fused RMSNorm + bias-free Linear matching (*.layer_norm_weight, *.weight)."""

    def __init__(self, in_features: int, out_features: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.layer_norm_weight = nn.Parameter(torch.ones(in_features))
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(_rmsnorm(x, self.layer_norm_weight, self.eps), self.weight)


def _apply_rope_non_interleaved(
    t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply standard non-interleaved half-split RoPE (Megatron default)."""
    x1, x2 = t.chunk(2, dim=-1)
    return (t.float() * cos.float() + torch.cat((-x2, x1), dim=-1).float() * sin.float()).to(t.dtype)


class MultiHeadAttention(nn.Module):
    """Megatron interleaved per-query-group QKV [B, T, H, 3*D] with QK-RMSNorm + RoPE."""

    def __init__(self, cfg: StandardMoE3BConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.kv_channels
        self.qk_layernorm = bool(cfg.qk_layernorm)
        self.scale = self.head_dim ** -0.5

        qkv_out = self.num_heads * 3 * self.head_dim
        self.linear_qkv = LayerNormLinear(cfg.hidden_size, qkv_out, cfg.rms_norm_eps)
        if self.qk_layernorm:
            self.q_layernorm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
            self.k_layernorm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        else:
            self.q_layernorm = None
            self.k_layernorm = None
        self.linear_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        mixed = self.linear_qkv(x).view(B, T, self.num_heads, 3 * self.head_dim)
        q, k, v = torch.split(mixed, [self.head_dim, self.head_dim, self.head_dim], dim=-1)
        if self.q_layernorm is not None:
            q = self.q_layernorm(q)
            k = self.k_layernorm(k)
        q = _apply_rope_non_interleaved(q, cos, sin)
        k = _apply_rope_non_interleaved(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=(T > 1),
            scale=self.scale,
        )
        return self.linear_proj(out.transpose(1, 2).contiguous().view(B, T, -1))


class SharedExperts(nn.Module):
    def __init__(self, cfg: StandardMoE3BConfig):
        super().__init__()
        inter = int(cfg.moe_shared_expert_intermediate_size)
        self.linear_fc1 = nn.Linear(cfg.hidden_size, 2 * inter, bias=False)
        self.linear_fc2 = nn.Linear(inter, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.linear_fc1(x).chunk(2, dim=-1)
        return self.linear_fc2(F.silu(a) * b)


class MoERouter(nn.Module):
    """Unified fp32 MoE router supporting all 5 centering modes and Softmax/Sigmoid+ALF."""

    _PROTECTED_DTYPES = (
        ("expert_bias", torch.float32),
        ("bias", torch.float32),
        ("ema_mean", torch.float32),
        ("ema_zero_prod", torch.float64),
        ("ema_step", torch.int64),
        ("_folded_bias", torch.float32),
        ("_hadamard_mat", torch.float32),
    )

    def __init__(self, cfg: StandardMoE3BConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_experts = cfg.num_experts
        self.topk = cfg.moe_router_topk
        self.score_function = cfg.moe_router_score_function
        self.pre_softmax = bool(cfg.moe_router_pre_softmax)
        self.scaling = cfg.moe_router_topk_scaling_factor
        self.centering_mode = cfg.moe_router_centering_mode
        self.hadamard_folded = bool(cfg.router_hadamard_folded)
        self._folded_mode = False
        self._folded_bias: Optional[torch.Tensor] = None
        self._hadamard_mat: Optional[torch.Tensor] = None

        self.weight = nn.Parameter(torch.empty(cfg.num_experts, cfg.hidden_size))
        if self.centering_mode == "learnable_bias":
            self.bias: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(cfg.num_experts, dtype=torch.float32)
            )
        else:
            self.bias = None

        if cfg.moe_router_enable_expert_bias:
            self.register_buffer(
                "expert_bias",
                torch.zeros(cfg.num_experts, dtype=torch.float32),
                persistent=True,
            )
        else:
            self.expert_bias = None

        if self.centering_mode == "ema_centered":
            self.register_buffer(
                "ema_mean",
                torch.zeros(cfg.hidden_size, dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer(
                "ema_step",
                torch.zeros((), dtype=torch.int64),
                persistent=True,
            )
            self.register_buffer(
                "ema_zero_prod",
                torch.ones((), dtype=torch.float64),
                persistent=True,
            )
        else:
            self.ema_mean = None
            self.ema_step = None
            self.ema_zero_prod = None

    def _restore_protected_dtypes(self) -> None:
        for attr, target_dtype in self._PROTECTED_DTYPES:
            t = getattr(self, attr, None)
            if t is not None and t.dtype != target_dtype:
                t.data = t.data.to(dtype=target_dtype)

    def _apply(self, fn):
        saved = {}
        for attr, target_dtype in self._PROTECTED_DTYPES:
            t = getattr(self, attr, None)
            if t is not None:
                saved[attr] = target_dtype
        super()._apply(fn)
        self._restore_protected_dtypes()
        return self

    def get_ema_mean_corrected(self) -> torch.Tensor:
        if self.centering_mode != "ema_centered" or self.ema_mean is None:
            return torch.zeros(self.hidden_size, dtype=torch.float32, device=self.weight.device)
        if int(self.ema_step.item()) <= 0:
            return torch.zeros_like(self.ema_mean, dtype=torch.float32)
        denom = float(1.0 - float(self.ema_zero_prod.double().item()))
        if denom <= 0.0:
            return torch.zeros_like(self.ema_mean, dtype=torch.float32)
        return (self.ema_mean.double() / denom).to(torch.float32)

    def _get_hadamard(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._hadamard_mat is None or self._hadamard_mat.device != device:
            self._hadamard_mat = build_hadamard_1024(dtype=torch.float32, device=device)
        return self._hadamard_mat.to(dtype=dtype)

    @torch.no_grad()
    def fold_ema_bias(self) -> Optional[torch.Tensor]:
        if self.centering_mode != "ema_centered":
            return None
        if self._folded_mode:
            return self._folded_bias
        _, b_fold = fold_router_ema_bias(self.weight, self.ema_mean, self.ema_zero_prod)
        self._folded_bias = b_fold.to(device=self.weight.device, dtype=torch.float32)
        self._folded_mode = True
        return self._folded_bias

    @torch.no_grad()
    def fold_hadamard(self) -> bool:
        if self.centering_mode != "hadamard_router" or self.hadamard_folded:
            return False
        H64 = build_hadamard_1024(dtype=torch.float64, device=self.weight.device)
        w_dep = (self.weight.data.double() @ H64).to(self.weight.dtype)
        self.weight.data.copy_(w_dep)
        self.hadamard_folded = True
        self._hadamard_mat = None
        return True

    def gating_logits(self, x_flat: torch.Tensor) -> torch.Tensor:
        w32 = self.weight.float()
        if self._folded_mode:
            logits = F.linear(x_flat.float(), w32)
            if self._folded_bias is not None:
                logits = logits + self._folded_bias.to(device=x_flat.device, dtype=torch.float32)
            return logits
        if self.centering_mode == "baseline":
            return F.linear(x_flat.float(), w32)
        if self.centering_mode == "learnable_bias":
            logits = F.linear(x_flat.float(), w32)
            if self.bias is not None:
                logits = logits + self.bias.to(device=x_flat.device, dtype=torch.float32)
            return logits
        if self.centering_mode == "batch_mean_centered":
            mu_mb = x_flat.detach().double().mean(dim=0).to(x_flat.dtype)
            return F.linear((x_flat - mu_mb).float(), w32)
        if self.centering_mode == "ema_centered":
            mu_corr = self.get_ema_mean_corrected().to(device=x_flat.device, dtype=x_flat.dtype)
            return F.linear((x_flat - mu_corr).float(), w32)
        if self.centering_mode == "hadamard_router":
            if self.hadamard_folded:
                return F.linear(x_flat.float(), w32)
            H = self._get_hadamard(x_flat.device, x_flat.dtype)
            h_rot = F.linear(x_flat, H)
            return F.linear(h_rot.float(), w32)
        raise ValueError(f"Unsupported centering_mode: {self.centering_mode!r}")

    def forward(self, x_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.gating_logits(x_flat)  # [N, E] fp32
        if self.score_function == "softmax":
            if self.pre_softmax:
                scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
                w, idx = torch.topk(scores, k=self.topk, dim=-1)
            else:
                top_logits, idx = torch.topk(logits, k=self.topk, dim=-1)
                w = torch.softmax(top_logits, dim=-1, dtype=torch.float32)
        elif self.score_function == "sigmoid":
            scores = torch.sigmoid(logits)
            if self.expert_bias is not None:
                _, idx = torch.topk(scores + self.expert_bias.float(), k=self.topk, dim=-1)
                sel = torch.gather(scores, dim=-1, index=idx)
            else:
                sel, idx = torch.topk(scores, k=self.topk, dim=-1)
            w = sel / (sel.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            raise ValueError(f"Unsupported score_function: {self.score_function!r}")

        if self.scaling is not None:
            w = w * float(self.scaling)
        return w, idx


class _BatchedLinear(nn.Module):
    def __init__(self, num_experts: int, out_features: int, in_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, out_features, in_features))

    def forward(self, x: torch.Tensor, expert_id: int) -> torch.Tensor:
        return F.linear(x, self.weight[expert_id])


class _ExpertsInner(nn.Module):
    def __init__(self, cfg: StandardMoE3BConfig):
        super().__init__()
        self.linear_fc1 = _BatchedLinear(cfg.num_experts, 2 * cfg.moe_ffn_hidden_size, cfg.hidden_size)
        self.linear_fc2 = _BatchedLinear(cfg.num_experts, cfg.hidden_size, cfg.moe_ffn_hidden_size)


class _ExpertsWrapper(nn.Module):
    def __init__(self, cfg: StandardMoE3BConfig):
        super().__init__()
        self.experts = _ExpertsInner(cfg)


class MoELayer(nn.Module):
    def __init__(self, cfg: StandardMoE3BConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.router = MoERouter(cfg)
        self.experts = _ExpertsWrapper(cfg)
        if cfg.moe_shared_expert_intermediate_size is not None:
            self.shared_experts: Optional[SharedExperts] = SharedExperts(cfg)
        else:
            self.shared_experts = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        w, idx = self.router(x_flat)  # [N, K] fp32, [N, K] int64
        out = torch.zeros_like(x_flat, dtype=torch.float32)
        fc1, fc2 = self.experts.experts.linear_fc1, self.experts.experts.linear_fc2

        _, K = idx.shape
        flat_e = idx.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        counts = torch.bincount(sorted_e, minlength=self.num_experts).tolist()
        tok_ids = order // K
        weights_sorted = w.reshape(-1)[order]

        offset = 0
        for eid, cnt in enumerate(counts):
            if cnt == 0:
                continue
            sel = tok_ids[offset : offset + cnt]
            wt = weights_sorted[offset : offset + cnt].unsqueeze(-1)
            a, b = fc1(x_flat[sel], eid).chunk(2, dim=-1)
            y_e = fc2(F.silu(a) * b, eid)
            out.index_add_(0, sel, y_e.float() * wt)
            offset += cnt

        y = out.to(x.dtype).view(B, T, D)
        if self.shared_experts is not None:
            y = y + self.shared_experts(x)
        return y


class TransformerLayer(nn.Module):
    def __init__(self, cfg: StandardMoE3BConfig):
        super().__init__()
        self.self_attention = MultiHeadAttention(cfg)
        self.pre_mlp_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MoELayer(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attention(x, cos, sin)
        x = x + self.mlp(self.pre_mlp_layernorm(x))
        return x


class _EmbeddingWrapper(nn.Module):
    def __init__(self, cfg: StandardMoE3BConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)


class _Decoder(nn.Module):
    def __init__(self, cfg: StandardMoE3BConfig):
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(cfg) for _ in range(cfg.num_layers)])
        self.final_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class StandardMoE3BForCausalLM(nn.Module):
    """Pure-PyTorch 3B-A0.5B standard MoE Causal LM with exact router & Hadamard handling."""

    def __init__(self, config: StandardMoE3BConfig):
        super().__init__()
        self.config = config
        self.lm_head_hadamard = bool(config.lm_head_hadamard)
        self.lm_head_hadamard_folded = bool(config.lm_head_hadamard_folded)
        self.embedding = _EmbeddingWrapper(config)
        self.decoder = _Decoder(config)
        self.output_layer = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._H_cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def _get_H(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        if key not in self._H_cache:
            self._H_cache[key] = build_hadamard_1024(dtype=dtype, device=device)
        return self._H_cache[key]

    @torch.no_grad()
    def fold_hadamard(self) -> "StandardMoE3BForCausalLM":
        """Idempotently fold any unfolded H_1024 rotation (LM head and/or router).

        Pre-folded arms (``lm_head_hadamard_folded=True``) are NEVER double-folded.
        """
        if self.lm_head_hadamard and not self.lm_head_hadamard_folded:
            w = self.output_layer.weight
            H64 = build_hadamard_1024(dtype=torch.float64, device=w.device)
            w.data.copy_((w.data.double() @ H64).to(w.dtype))
            self.lm_head_hadamard_folded = True
            self.config.lm_head_hadamard_folded = True
            self._H_cache.clear()

        any_router_folded = False
        for layer in self.decoder.layers:
            if layer.mlp.router.fold_hadamard():
                any_router_folded = True
        if any_router_folded or (
            self.config.moe_router_centering_mode == "hadamard_router"
            and all(layer.mlp.router.hadamard_folded for layer in self.decoder.layers)
        ):
            self.config.router_hadamard_folded = True
        return self

    @torch.no_grad()
    def fold_router_ema_bias(self) -> Dict[str, torch.Tensor]:
        """Idempotently fold EMA router centering into static fp32 pre-gating bias.

        Returns ``{"layer_<i>": b_fold_cpu_fp32, ...}`` for all ``ema_centered`` layers.
        """
        biases: Dict[str, torch.Tensor] = {}
        for i, layer in enumerate(self.decoder.layers):
            b = layer.mlp.router.fold_ema_bias()
            if b is not None:
                biases[f"layer_{i}"] = b.detach().cpu().clone()
        return biases

    def _rope_cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dim = self.config.kv_channels
        inv_freq = 1.0 / (
            self.config.rotary_base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
        )
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, 64]
        return (
            torch.cos(emb).to(dtype).view(1, seq_len, 1, dim),
            torch.sin(emb).to(dtype).view(1, seq_len, 1, dim),
        )

    def forward(
        self, input_ids: torch.Tensor, return_taps: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        _, T = input_ids.shape
        x = self.embedding.word_embeddings(input_ids)
        cos, sin = self._rope_cos_sin(T, x.device, x.dtype)
        for layer in self.decoder.layers:
            x = layer(x, cos, sin)
        fln_in = x
        fln_out = self.decoder.final_layernorm(fln_in)

        if self.lm_head_hadamard and not self.lm_head_hadamard_folded:
            # Unfolded runtime rotation: apply H_1024 before raw W.
            H = self._get_H(fln_out.device, fln_out.dtype)
            head_in = F.linear(fln_out, H)
            logits = self.output_layer(head_in)
        elif self.lm_head_hadamard and self.lm_head_hadamard_folded:
            # Pre-folded output_layer.weight = W @ H_1024: NEVER double-fold!
            logits = self.output_layer(fln_out)
            head_in = F.linear(fln_out, self._get_H(fln_out.device, fln_out.dtype)) if return_taps else fln_out
        else:
            head_in = fln_out
            logits = self.output_layer(fln_out)

        if return_taps:
            return logits, {
                "final_ln_in": fln_in,
                "final_ln_out": fln_out,
                "head_in": head_in,
            }
        return logits

    @torch.no_grad()
    def generate(
        self, input_ids: torch.Tensor, max_new_tokens: int = 64, temperature: float = 0.0
    ) -> torch.Tensor:
        seq = input_ids.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(seq)[:, -1, :].float()
            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            seq = torch.cat([seq, nxt], dim=-1)
        return seq

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: Union[str, Path],
        subfolder: Optional[str] = None,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        fold_hadamard: bool = False,
        fold_router_ema: bool = False,
        token: Optional[str] = None,
    ) -> "StandardMoE3BForCausalLM":
        p = Path(path_or_repo)
        if p.exists():
            root = p / subfolder if subfolder else p
        else:
            from huggingface_hub import snapshot_download

            allow = [f"{subfolder}/*"] if subfolder else None
            local = Path(
                snapshot_download(repo_id=str(path_or_repo), allow_patterns=allow, token=token)
            )
            root = local / subfolder if subfolder else local

        cfg = StandardMoE3BConfig.from_json(root / "config.json")
        with torch.device("meta"):
            model = cls(cfg)

        index_path = root / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            state: Dict[str, torch.Tensor] = {}
            for shard_name in sorted(set(weight_map.values())):
                state.update(load_file(str(root / shard_name), device="cpu"))
        else:
            state = load_file(str(root / "model.safetensors"), device="cpu")

        # Preserve exact precision for router buffers/biases across dtype casts.
        cast_state: Dict[str, torch.Tensor] = {}
        for k, v in state.items():
            if k.endswith((
                ".mlp.router.expert_bias",
                ".mlp.router.bias",
                ".mlp.router.ema_mean",
            )):
                cast_state[k] = v.to(device=device, dtype=torch.float32)
            elif k.endswith(".mlp.router.ema_zero_prod"):
                cast_state[k] = v.to(device=device, dtype=torch.float64)
            elif k.endswith(".mlp.router.ema_step"):
                cast_state[k] = v.to(device=device, dtype=torch.int64)
            else:
                cast_state[k] = v.to(device=device, dtype=dtype)

        model.load_state_dict(cast_state, strict=True, assign=True)
        model.eval()
        if fold_hadamard:
            model.fold_hadamard()
        if fold_router_ema:
            model.fold_router_ema_bias()
        return model


# --------------------------- CLI helpers ---------------------------

def _load_tokenizer(tokenizer_name: str):
    p = Path(tokenizer_name)
    if p.is_dir() and (p / "tokenizer.json").exists():
        from transformers import PreTrainedTokenizerFast
        return PreTrainedTokenizerFast(tokenizer_file=str(p / "tokenizer.json"))
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    except Exception:
        from huggingface_hub import hf_hub_download
        from transformers import PreTrainedTokenizerFast
        return PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(tokenizer_name, "tokenizer.json"))


def _tokenize_prompts(tokenizer_name: str, prompts: List[str], max_len: int, device: str) -> torch.Tensor:
    tok = _load_tokenizer(tokenizer_name)
    ids = [tok.encode(p)[:max_len] for p in prompts]
    L = min(len(x) for x in ids)
    return torch.tensor([x[:L] for x in ids], dtype=torch.long, device=device)


def main() -> None:
    ap = argparse.ArgumentParser(description="3B-A0.5B standard MoE standalone loader & verification CLI.")
    ap.add_argument("--checkpoint", "--repo", dest="checkpoint", required=True, help="Local dir or HF repo id")
    ap.add_argument("--subfolder", default=None, help="e.g. 3B-moe/switch-hadasmooth-router-ema")
    ap.add_argument("--tokenizer", default="huggyllama/llama-7b", help="Tokenizer repo id or local dir")
    ap.add_argument("--mode", choices=["generate", "fold-check", "parity"], default="generate")
    ap.add_argument("--prompt", default=DEFAULT_PROMPTS[0])
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fold-hadamard", action="store_true")
    ap.add_argument("--fold-router-ema", action="store_true")
    ap.add_argument("--token", default=None)
    args = ap.parse_args()

    if args.mode == "generate":
        tok = _load_tokenizer(args.tokenizer)
        model = StandardMoE3BForCausalLM.from_pretrained(
            args.checkpoint,
            subfolder=args.subfolder,
            device=args.device,
            fold_hadamard=args.fold_hadamard,
            fold_router_ema=args.fold_router_ema,
            token=args.token,
        )
        inp = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=args.device)
        with torch.no_grad():
            logits = model(inp)[:, -1, :].float()
            topv, topi = torch.topk(F.softmax(logits, dim=-1), k=5)
            out = model.generate(inp, max_new_tokens=args.max_new_tokens)
        print(
            f"[{args.subfolder or args.checkpoint}] top-5 next tokens:",
            [(tok.decode([i]), round(v, 4)) for v, i in zip(topv[0].tolist(), topi[0].tolist())],
        )
        print("Generated:", tok.decode(out[0].tolist()))

    elif args.mode == "fold-check":
        ids = _tokenize_prompts(args.tokenizer, DEFAULT_PROMPTS[:2], max_len=64, device=args.device)
        model = StandardMoE3BForCausalLM.from_pretrained(
            args.checkpoint,
            subfolder=args.subfolder,
            device=args.device,
            dtype=torch.bfloat16,
            fold_hadamard=False,
            fold_router_ema=False,
            token=args.token,
        )
        with torch.no_grad():
            lg_pre, taps_pre = model(ids, return_taps=True)
            assert torch.isfinite(lg_pre).all(), "Non-finite unfolded logits"
            # Check EMA fold if applicable
            if model.config.moe_router_centering_mode == "ema_centered":
                max_logit_diff = 0.0
                x_test = taps_pre["final_ln_out"].reshape(-1, model.config.hidden_size)
                for lyr in model.decoder.layers:
                    l_un = lyr.mlp.router.gating_logits(x_test).double()
                    lyr.mlp.router.fold_ema_bias()
                    l_fo = lyr.mlp.router.gating_logits(x_test).double()
                    max_logit_diff = max(max_logit_diff, float((l_un - l_fo).abs().max().item()))
                lg_after_ema = model(ids)
                p0 = F.log_softmax(lg_pre.float(), dim=-1)
                p1 = F.log_softmax(lg_after_ema.float(), dim=-1)
                kl_ema = float((p0.exp() * (p0 - p1)).sum(-1).mean().item())
                print(
                    f"[fold-check ema {args.subfolder or args.checkpoint}] "
                    f"router_logit_max_abs={max_logit_diff:.3e} e2e_bf16_KL={kl_ema:.3e}"
                )
            # Check Hadamard router/head fold if applicable
            if model.config.moe_router_centering_mode == "hadamard_router":
                x_test = taps_pre["final_ln_out"].reshape(-1, model.config.hidden_size)
                max_r_fp64 = 0.0
                H64 = build_hadamard_1024(dtype=torch.float64, device=x_test.device)
                for lyr in model.decoder.layers:
                    w64 = lyr.mlp.router.weight.detach().double()
                    l_u = F.linear(F.linear(x_test.double(), H64), w64)
                    l_f = F.linear(x_test.double(), w64 @ H64)
                    max_r_fp64 = max(max_r_fp64, float((l_u - l_f).abs().max().item()))
                model.fold_hadamard()
                lg_after_h = model(ids)
                p0 = F.log_softmax(lg_pre.float(), dim=-1)
                p1 = F.log_softmax(lg_after_h.float(), dim=-1)
                kl_h = float((p0.exp() * (p0 - p1)).sum(-1).mean().item())
                print(
                    f"[fold-check router-hadamard {args.subfolder or args.checkpoint}] "
                    f"fp64_max_abs={max_r_fp64:.3e} e2e_bf16_KL={kl_h:.3e}"
                )
            if model.lm_head_hadamard:
                # Verify pre-folded guard does NOT modify output_layer.weight
                w_before = model.output_layer.weight.detach().clone()
                model.fold_hadamard()
                unchanged = torch.equal(w_before, model.output_layer.weight)
                print(
                    f"[fold-check lm-head {args.subfolder or args.checkpoint}] "
                    f"pre_folded={model.lm_head_hadamard_folded} idempotent_unchanged={unchanged}"
                )
                assert unchanged, "fold_hadamard() double-folded a pre-folded LM head!"

    elif args.mode == "parity":
        ids = _tokenize_prompts(args.tokenizer, DEFAULT_PROMPTS[:2], max_len=64, device=args.device)
        model = StandardMoE3BForCausalLM.from_pretrained(
            args.checkpoint,
            subfolder=args.subfolder,
            device=args.device,
            dtype=torch.bfloat16,
            fold_hadamard=args.fold_hadamard,
            fold_router_ema=args.fold_router_ema,
            token=args.token,
        )
        with torch.no_grad():
            logits, taps = model(ids, return_taps=True)
            assert torch.isfinite(logits).all(), "Non-finite logits"
            ce = float(
                F.cross_entropy(
                    logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
                    ids[:, 1:].reshape(-1),
                ).item()
            )
        print(
            f"[parity-smoke {args.subfolder or args.checkpoint}] finite=True CE={ce:.5f} "
            f"fln_max_abs={float(taps['final_ln_in'].abs().max().item()):.2f} "
            f"head_max_abs={float(taps['head_in'].abs().max().item()):.2f}"
        )


if __name__ == "__main__":
    main()
