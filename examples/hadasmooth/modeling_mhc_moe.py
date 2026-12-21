#!/usr/bin/env python3
"""Standalone pure-PyTorch loader & reproduction CLI for the HadaSmooth 9B 3-arm MoE checkpoints.

Zero dependency on Megatron-LM or Transformer Engine (requires only torch and safetensors;
transformers and huggingface_hub are optional for tokenization and Hub downloads).

Architecture: 24-layer sandwich-norm MoE (L0 dense SwiGLU, L1-23 128-expert top-8 MoE + shared
experts) with 4-stream identity-H_res Manifold-Constrained Hyper-Connections (mHC), Multi-Latent
Attention (MLA), final RMSNorm, and optional Paley-I x Sylvester Hadamard LM head H_1280 = H_20 (x) H_64.

Paper: Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining
       https://arxiv.org/abs/2612.31016
Checkpoints: https://huggingface.co/BellXP/HadaSmooth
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

__all__ = ["build_hadamard_1280", "MHCMoEConfig", "MHCMoEForCausalLM"]

DEFAULT_PROMPTS = [
    "In large language models trained with orthogonalized optimizers such as Muon on trunk matrices and AdamW on the language-modeling head, late-layer residual activations can concentrate onto a single coordinate channel.",
    "The rapid expansion of renewable energy grids requires careful balancing between intermittent solar generation, utility-scale battery storage, and long-distance high-voltage transmission lines across continental regions.",
    "During the nineteenth century, advances in precision optics and spectroscopy enabled astronomers to determine the chemical composition of distant stars directly from absorption lines in their emitted light.",
    "Modern compilers optimize tensor computations by fusing elementwise activations with matrix multiplications, reducing off-chip memory traffic while preserving numerical stability across reduced-precision formats.",
]


def build_hadamard_1280(
    dtype: torch.dtype = torch.float32,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Build exact normalized Paley-I x Sylvester Kronecker Hadamard matrix H_1280 = H_20 (x) H_64.

    Bit-identical to ``hadasmooth_torch.py:build_hadamard_matrix(1280)``.
    Note: Paley-I H_20 (q=19) is skew-symmetric (H != H.T), with H @ H.T = I.
    Training applies ``h_head = h @ H.T`` (``F.linear(h, H)``); offline folding sets ``W_deploy = W @ H``.
    """
    q = 19
    idx = torch.arange(q)
    res = torch.zeros(q, dtype=torch.bool)
    res[(idx[1:] * idx[1:]) % q] = True
    chi = torch.where(idx == 0, torch.zeros(q), torch.where(res, torch.ones(q), -torch.ones(q)))
    Q = chi[(idx[:, None] - idx[None, :]) % q]
    H20 = torch.empty(20, 20, dtype=torch.float32)
    H20[0, :] = 1.0
    H20[1:, 0] = -1.0
    H20[1:, 1:] = torch.eye(q) + Q

    H2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    H64 = torch.ones(1, 1, dtype=torch.float32)
    while H64.shape[0] < 64:
        H64 = torch.kron(H64, H2)

    H = torch.kron(H20, H64)
    if dtype == torch.float64:
        return (H.to(torch.float64) / math.sqrt(1280)).to(device=device)
    return (H / math.sqrt(1280)).to(device=device, dtype=dtype)


@dataclass
class MHCMoEConfig:
    vocab_size: int = 129280
    hidden_size: int = 1280
    num_layers: int = 24
    num_attention_heads: int = 32
    q_lora_rank: int = 384
    kv_lora_rank: int = 512
    qk_head_dim: int = 128
    qk_pos_emb_head_dim: int = 64
    v_head_dim: int = 128
    rotary_base: float = 10000.0
    rotary_interleaved: bool = False
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    use_sandwich_norm: bool = True
    mhc_num_streams: int = 4
    mhc_identity_hres: bool = True
    mhc_hc_eps: float = 1e-6
    ffn_hidden_size: int = 6400
    moe_layer_freq: List[int] = field(default_factory=lambda: [0] + [1] * 23)
    num_experts: int = 128
    moe_ffn_hidden_size: int = 640
    moe_router_topk: int = 8
    moe_router_score_function: str = "sigmoid"
    moe_router_topk_scaling_factor: float = 2.5
    moe_router_enable_expert_bias: bool = True
    moe_shared_expert_intermediate_size: int = 1280
    tie_word_embeddings: bool = False
    lm_head_hadamard: bool = False
    hadamard_order: int = 1280
    freeze_final_layernorm: bool = False
    tokenizer_name: str = "deepseek-ai/DeepSeek-V3"

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "MHCMoEConfig":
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
    """Fused RMSNorm + bias-free Linear matching checkpoint key layout (*.layer_norm_weight, *.weight)."""

    def __init__(self, in_features: int, out_features: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.layer_norm_weight = nn.Parameter(torch.ones(in_features))
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(_rmsnorm(x, self.layer_norm_weight, self.eps), self.weight)


class ManifoldHyperConnection(nn.Module):
    """4-stream identity-H_res Manifold-Constrained Hyper-Connection (all mHC math in fp32)."""

    def __init__(self, hidden_size: int, num_streams: int, norm_eps: float = 1e-6, hc_eps: float = 1e-6, collapse_only: bool = False):
        super().__init__()
        self.C = hidden_size
        self.n = num_streams
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.collapse_only = collapse_only
        nC = num_streams * hidden_size
        out_dim = num_streams if collapse_only else 2 * num_streams
        num_alpha = 1 if collapse_only else 2
        self.phi = nn.Parameter(torch.zeros(nC, out_dim))
        self.gamma = nn.Parameter(torch.ones(nC))
        self.alpha = nn.Parameter(torch.full((num_alpha,), 0.01))
        self.bias = nn.Parameter(torch.zeros(1, out_dim))

    def pre_connection(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x32 = x.float()
        h32 = x32.view(*x.shape[:-1], self.n, self.C)
        rms = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + self.norm_eps)
        raw = (x32 @ (self.gamma.float().unsqueeze(-1) * self.phi.float())) * rms
        a32, b32 = self.alpha.float(), self.bias.float()
        H_pre = torch.sigmoid(a32[0] * raw[..., : self.n] + b32[..., : self.n]) + self.hc_eps
        H_post = 2.0 * torch.sigmoid(a32[1] * raw[..., self.n : 2 * self.n] + b32[..., self.n : 2 * self.n])
        sub_in = (H_pre.unsqueeze(-1) * h32).sum(dim=-2).to(x.dtype)
        return sub_in, H_post

    def post_connection(self, x: torch.Tensor, h_o: torch.Tensor, H_post: torch.Tensor) -> torch.Tensor:
        h32 = x.float().view(*x.shape[:-1], self.n, self.C)
        h_new = h32 + H_post.unsqueeze(-1) * h_o.float().unsqueeze(-2)
        return h_new.to(x.dtype).flatten(-2)

    def collapse(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        h32 = x32.view(*x.shape[:-1], self.n, self.C)
        rms = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + self.norm_eps)
        raw = ((self.gamma.float() * x32) @ self.phi.float()) * rms
        H_pre = torch.sigmoid(self.alpha.float()[0] * raw + self.bias.float())  # no + hc_eps in collapse
        return (H_pre.unsqueeze(-1) * h32).sum(dim=-2).to(x.dtype)


def _apply_mla_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply Megatron MLA RoPE (even/odd de-interleave followed by half-split rotation)."""
    t = torch.cat((t[..., 0::2], t[..., 1::2]), dim=-1)
    x1, x2 = t.chunk(2, dim=-1)
    return t * cos + torch.cat((-x2, x1), dim=-1) * sin


class MultiLatentAttention(nn.Module):
    def __init__(self, cfg: MHCMoEConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.qk_head_dim = cfg.qk_head_dim
        self.qk_pos_emb_head_dim = cfg.qk_pos_emb_head_dim
        self.v_head_dim = cfg.v_head_dim
        self.kv_lora_rank = cfg.kv_lora_rank
        self.scale = (cfg.qk_head_dim + cfg.qk_pos_emb_head_dim) ** -0.5

        self.linear_q_down_proj = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False)
        self.linear_q_up_proj = LayerNormLinear(
            cfg.q_lora_rank, cfg.num_attention_heads * (cfg.qk_head_dim + cfg.qk_pos_emb_head_dim), cfg.rms_norm_eps
        )
        self.linear_kv_down_proj = nn.Linear(cfg.hidden_size, cfg.kv_lora_rank + cfg.qk_pos_emb_head_dim, bias=False)
        self.linear_kv_up_proj = LayerNormLinear(
            cfg.kv_lora_rank, cfg.num_attention_heads * (cfg.qk_head_dim + cfg.v_head_dim), cfg.rms_norm_eps
        )
        self.linear_proj = nn.Linear(cfg.num_attention_heads * cfg.v_head_dim, cfg.hidden_size, bias=False)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        q = self.linear_q_up_proj(self.linear_q_down_proj(h)).view(B, T, self.num_heads, self.qk_head_dim + self.qk_pos_emb_head_dim)
        q_nope, q_pe = torch.split(q, [self.qk_head_dim, self.qk_pos_emb_head_dim], dim=-1)

        kv_all = self.linear_kv_down_proj(h)
        kv_c, k_pe = torch.split(kv_all, [self.kv_lora_rank, self.qk_pos_emb_head_dim], dim=-1)
        kv = self.linear_kv_up_proj(kv_c).view(B, T, self.num_heads, self.qk_head_dim + self.v_head_dim)
        k_nope, v = torch.split(kv, [self.qk_head_dim, self.v_head_dim], dim=-1)

        q_pe = _apply_mla_rope(q_pe, cos, sin)
        k_pe = _apply_mla_rope(k_pe.unsqueeze(2), cos, sin).expand(-1, -1, self.num_heads, -1)

        q_full = torch.cat((q_nope, q_pe), dim=-1).transpose(1, 2)  # [B, H, T, 192]
        k_full = torch.cat((k_nope, k_pe), dim=-1).transpose(1, 2)  # [B, H, T, 192]
        v_t = v.transpose(1, 2)                                     # [B, H, T, 128]
        out = F.scaled_dot_product_attention(q_full, k_full, v_t, is_causal=(T > 1), scale=self.scale)
        return self.linear_proj(out.transpose(1, 2).contiguous().view(B, T, -1))


class DenseMLP(nn.Module):
    def __init__(self, cfg: MHCMoEConfig):
        super().__init__()
        self.linear_fc1 = LayerNormLinear(cfg.hidden_size, 2 * cfg.ffn_hidden_size, cfg.rms_norm_eps)
        self.linear_fc2 = nn.Linear(cfg.ffn_hidden_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.linear_fc1(x).chunk(2, dim=-1)
        return self.linear_fc2(F.silu(a) * b)


class SharedExperts(nn.Module):
    def __init__(self, cfg: MHCMoEConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(cfg.hidden_size, 2 * cfg.moe_shared_expert_intermediate_size, bias=False)
        self.linear_fc2 = nn.Linear(cfg.moe_shared_expert_intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.linear_fc1(x).chunk(2, dim=-1)
        return self.linear_fc2(F.silu(a) * b)


class MoERouter(nn.Module):
    def __init__(self, cfg: MHCMoEConfig):
        super().__init__()
        self.topk = cfg.moe_router_topk
        self.scaling = cfg.moe_router_topk_scaling_factor
        self.weight = nn.Parameter(torch.empty(cfg.num_experts, cfg.hidden_size))
        self.register_buffer("expert_bias", torch.zeros(cfg.num_experts, dtype=torch.float32))

    def _apply(self, fn):
        # Preserve float32 precision for expert_bias across .to(dtype=bfloat16) calls.
        bias_fp32 = self.expert_bias.float()
        super()._apply(fn)
        self.expert_bias = bias_fp32.to(device=self.weight.device, dtype=torch.float32)
        return self

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(x.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        _, idx = torch.topk(scores + self.expert_bias.float(), k=self.topk, dim=-1)
        w = torch.gather(scores, dim=-1, index=idx)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * self.scaling
        return w, idx


class _BatchedLinear(nn.Module):
    def __init__(self, num_experts: int, out_features: int, in_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, out_features, in_features))

    def forward(self, x: torch.Tensor, expert_id: int) -> torch.Tensor:
        return F.linear(x, self.weight[expert_id])


class _ExpertsInner(nn.Module):
    def __init__(self, cfg: MHCMoEConfig):
        super().__init__()
        self.linear_fc1 = _BatchedLinear(cfg.num_experts, 2 * cfg.moe_ffn_hidden_size, cfg.hidden_size)
        self.linear_fc2 = _BatchedLinear(cfg.num_experts, cfg.hidden_size, cfg.moe_ffn_hidden_size)


class _ExpertsWrapper(nn.Module):
    def __init__(self, cfg: MHCMoEConfig):
        super().__init__()
        self.experts = _ExpertsInner(cfg)


class MoELayer(nn.Module):
    def __init__(self, cfg: MHCMoEConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.router = MoERouter(cfg)
        self.experts = _ExpertsWrapper(cfg)
        self.shared_experts = SharedExperts(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        w, idx = self.router(x_flat)  # [N, K] fp32, [N, K] int64
        out = torch.zeros_like(x_flat, dtype=torch.float32)
        fc1, fc2 = self.experts.experts.linear_fc1, self.experts.experts.linear_fc2

        # Group tokens by routed expert id for fast batched matmuls.
        N, K = idx.shape
        flat_e = idx.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        counts = torch.bincount(sorted_e, minlength=self.num_experts).tolist()
        tok_ids = (order // K)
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

        return out.to(x.dtype).view(B, T, D) + self.shared_experts(x)


class TransformerLayer(nn.Module):
    def __init__(self, cfg: MHCMoEConfig, layer_idx: int):
        super().__init__()
        self.is_moe = bool(cfg.moe_layer_freq[layer_idx])
        self.mhc_attn = ManifoldHyperConnection(cfg.hidden_size, cfg.mhc_num_streams, cfg.rms_norm_eps, cfg.mhc_hc_eps)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attention = MultiLatentAttention(cfg)
        self.post_self_attn_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mhc_mlp = ManifoldHyperConnection(cfg.hidden_size, cfg.mhc_num_streams, cfg.rms_norm_eps, cfg.mhc_hc_eps)
        if self.is_moe:
            self.pre_mlp_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.mlp: nn.Module = MoELayer(cfg)
        else:
            self.mlp = DenseMLP(cfg)
        self.post_mlp_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        sub_in, H_post = self.mhc_attn.pre_connection(x)
        attn_out = self.post_self_attn_layernorm(self.self_attention(self.input_layernorm(sub_in), cos, sin))
        x = self.mhc_attn.post_connection(x, attn_out, H_post)

        sub_in, H_post = self.mhc_mlp.pre_connection(x)
        mlp_in = self.pre_mlp_layernorm(sub_in) if self.is_moe else sub_in
        mlp_out = self.post_mlp_layernorm(self.mlp(mlp_in))
        return self.mhc_mlp.post_connection(x, mlp_out, H_post)


class _EmbeddingWrapper(nn.Module):
    def __init__(self, cfg: MHCMoEConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)


class _Decoder(nn.Module):
    def __init__(self, cfg: MHCMoEConfig):
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(cfg, i) for i in range(cfg.num_layers)])
        self.mhc_collapse = ManifoldHyperConnection(
            cfg.hidden_size, cfg.mhc_num_streams, cfg.rms_norm_eps, cfg.mhc_hc_eps, collapse_only=True
        )
        self.final_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class MHCMoEForCausalLM(nn.Module):
    """Pure-PyTorch 9B mHC + MLA + MoE Causal LM with optional HadaSmooth LM-head rotation."""

    def __init__(self, config: MHCMoEConfig):
        super().__init__()
        self.config = config
        self.lm_head_hadamard = bool(config.lm_head_hadamard)
        self.embedding = _EmbeddingWrapper(config)
        self.decoder = _Decoder(config)
        self.output_layer = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._H_cache: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def _get_H(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        if key not in self._H_cache:
            self._H_cache[key] = build_hadamard_1280(dtype=dtype, device=device)
        return self._H_cache[key]

    @torch.no_grad()
    def fold_hadamard(self) -> "MHCMoEForCausalLM":
        """Idempotently fold H_1280 offline into output_layer.weight: W_deploy <- (W.float() @ H.float()).to(W.dtype)."""
        if not self.lm_head_hadamard:
            return self
        w = self.output_layer.weight
        H = build_hadamard_1280(dtype=torch.float32, device=w.device)
        w.data.copy_((w.data.float() @ H).to(w.dtype))
        self.lm_head_hadamard = False
        self.config.lm_head_hadamard = False
        self._H_cache.clear()
        return self

    def _rope_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        dim = self.config.qk_pos_emb_head_dim
        inv_freq = 1.0 / (self.config.rotary_base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, 64]
        return torch.cos(emb).to(dtype).view(1, seq_len, 1, dim), torch.sin(emb).to(dtype).view(1, seq_len, 1, dim)

    def forward(
        self, input_ids: torch.Tensor, return_taps: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        _, T = input_ids.shape
        h = self.embedding.word_embeddings(input_ids)
        cos, sin = self._rope_cos_sin(T, h.device, h.dtype)
        x = h.repeat(1, 1, self.config.mhc_num_streams)  # [B, T, 5120]
        for layer in self.decoder.layers:
            x = layer(x, cos, sin)
        l24_residual = x
        fln_in = self.decoder.mhc_collapse.collapse(x)
        fln_out = self.decoder.final_layernorm(fln_in)
        if self.lm_head_hadamard:
            H = self._get_H(fln_out.device, fln_out.dtype)
            head_in = F.linear(fln_out, H)
        else:
            head_in = fln_out
        logits = self.output_layer(head_in)
        if return_taps:
            return logits, {
                "l24_residual": l24_residual,
                "final_ln_in": fln_in,
                "final_ln_out": fln_out,
                "head_in": head_in,
            }
        return logits

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64, temperature: float = 0.0) -> torch.Tensor:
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
    ) -> "MHCMoEForCausalLM":
        p = Path(path_or_repo)
        if p.exists():
            root = p / subfolder if subfolder else p
        else:
            from huggingface_hub import snapshot_download
            allow = [f"{subfolder}/*"] if subfolder else None
            local = Path(snapshot_download(repo_id=str(path_or_repo), allow_patterns=allow))
            root = local / subfolder if subfolder else local

        cfg = MHCMoEConfig.from_json(root / "config.json")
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

        # Preserve float32 for router.expert_bias; cast all other tensors to requested dtype.
        cast_state: Dict[str, torch.Tensor] = {}
        for k, v in state.items():
            if k.endswith(".mlp.router.expert_bias"):
                cast_state[k] = v.to(device=device, dtype=torch.float32)
            else:
                cast_state[k] = v.to(device=device, dtype=dtype)

        model.load_state_dict(cast_state, strict=True, assign=True)
        model.eval()
        if fold_hadamard:
            model.fold_hadamard()
        return model


# --------------------------- Table 1 & Table 2 CLI helpers ---------------------------

def _q_int_sym(x: torch.Tensor, bits: int, granularity: str) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    xf = x.float()
    if granularity == "pertensor":
        scale = xf.abs().amax().clamp_min(1e-12) / qmax
    elif granularity == "pertoken":
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
    else:
        raise ValueError(granularity)
    return (torch.clamp(torch.round(xf / scale), -qmax, qmax) * scale).to(x.dtype)


def _quantize_weights_backup(model: MHCMoEForCausalLM) -> Dict[str, torch.Tensor]:
    backups: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.ndim not in (2, 3) or any(s in name for s in ("embedding", "router", "mhc", "norm")):
            continue
        backups[name] = p.data.clone()
        p.data.copy_(_q_int_sym(p.data, 8, "pertoken"))  # dim=-1 is input dim => per-output-channel W8
    return backups


def _attach_ptq_hooks(model: MHCMoEForCausalLM, mode: str) -> List[torch.utils.hooks.RemovableHandle]:
    hooks: List[torch.utils.hooks.RemovableHandle] = []
    if mode == "bf16":
        return hooks

    def mk_pre(bits: int, gran: str):
        def _pre(m, inp):
            return (_q_int_sym(inp[0], bits, gran),) + inp[1:]
        return _pre

    def mk_out(bits: int, gran: str):
        def _out(m, inp, out):
            return _q_int_sym(out, bits, gran)
        return _out

    if mode == "res_int8_pertensor":
        for layer in model.decoder.layers:
            hooks.append(layer.register_forward_hook(mk_out(8, "pertensor")))
        hooks.append(model.decoder.final_layernorm.register_forward_pre_hook(mk_pre(8, "pertensor")))
    elif mode in ("lin_w8a8_pertensor", "lin_w8a4_pertoken"):
        bits, gran = (8, "pertensor") if mode == "lin_w8a8_pertensor" else (4, "pertoken")
        for li, layer in enumerate(model.decoder.layers):
            for mod in (
                layer.self_attention.linear_q_down_proj,
                layer.self_attention.linear_q_up_proj,
                layer.self_attention.linear_kv_down_proj,
                layer.self_attention.linear_kv_up_proj,
                layer.self_attention.linear_proj,
            ):
                hooks.append(mod.register_forward_pre_hook(mk_pre(bits, gran)))
            if li == 0:
                hooks.append(layer.mlp.linear_fc1.register_forward_pre_hook(mk_pre(bits, gran)))
                hooks.append(layer.mlp.linear_fc2.register_forward_pre_hook(mk_pre(bits, gran)))
            else:
                hooks.append(layer.mlp.experts.experts.linear_fc1.register_forward_pre_hook(mk_pre(bits, gran)))
                hooks.append(layer.mlp.experts.experts.linear_fc2.register_forward_pre_hook(mk_pre(bits, gran)))
                hooks.append(layer.mlp.shared_experts.linear_fc1.register_forward_pre_hook(mk_pre(bits, gran)))
                hooks.append(layer.mlp.shared_experts.linear_fc2.register_forward_pre_hook(mk_pre(bits, gran)))
        hooks.append(model.output_layer.register_forward_pre_hook(mk_pre(bits, gran)))
    else:
        raise ValueError(f"Unknown PTQ mode: {mode}")
    return hooks


def _channel_stats(x: torch.Tensor, mod_dim: Optional[int] = None) -> Dict[str, float]:
    xf = x.float().reshape(-1, x.shape[-1])
    energy = xf.square().mean(dim=0)
    tot = energy.sum().clamp_min(1e-12)
    top_val, top_idx = energy.max(dim=0)
    mean_v = xf.mean(dim=0)
    mvf = float(mean_v.square().sum() / tot)
    pr = float((tot * tot) / energy.square().sum().clamp_min(1e-12))
    chan = int(top_idx.item() % mod_dim) if mod_dim else int(top_idx.item())
    return {
        "top1_share": float((top_val / tot).item()),
        "max_abs": float(xf.abs().max().item()),
        "mvf": mvf,
        "pr": pr,
        "top1_chan": chan,
    }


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


def _eval_ce(model: MHCMoEForCausalLM, input_ids: torch.Tensor) -> float:
    with torch.no_grad():
        logits = model(input_ids)[:, :-1, :].float()
        targets = input_ids[:, 1:]
        return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())


def main() -> None:
    ap = argparse.ArgumentParser(description="HadaSmooth 9B standalone loader & Table 1 / Table 2 CLI.")
    ap.add_argument("--checkpoint", "--repo", dest="checkpoint", required=True, help="Local dir or HF repo id (e.g. BellXP/HadaSmooth)")
    ap.add_argument("--subfolder", default=None, help="Subfolder arm (9B-baseline, 9B-hadasmooth, 9B-hadasmooth-frozen-gamma, or 'all')")
    ap.add_argument("--tokenizer", default="deepseek-ai/DeepSeek-V3", help="Tokenizer repo id or local dir")
    ap.add_argument("--mode", choices=["generate", "table1", "table2", "fold-check"], default="generate")
    ap.add_argument("--prompt", default=DEFAULT_PROMPTS[0])
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fold-hadamard", action="store_true")
    args = ap.parse_args()

    arms = (
        ["9B-baseline", "9B-hadasmooth", "9B-hadasmooth-frozen-gamma"]
        if args.subfolder == "all"
        else [args.subfolder]
    )

    if args.mode == "generate":
        tok = _load_tokenizer(args.tokenizer)
        arm = arms[0]
        model = MHCMoEForCausalLM.from_pretrained(args.checkpoint, subfolder=arm, device=args.device, fold_hadamard=args.fold_hadamard)
        inp = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=args.device)
        with torch.no_grad():
            logits = model(inp)[:, -1, :].float()
            topv, topi = torch.topk(F.softmax(logits, dim=-1), k=5)
            out = model.generate(inp, max_new_tokens=args.max_new_tokens)
        print(f"[{arm or args.checkpoint}] top-5 next tokens:", [(tok.decode([i]), round(v, 4)) for v, i in zip(topv[0].tolist(), topi[0].tolist())])
        print("Generated:", tok.decode(out[0].tolist()))

    elif args.mode == "table1":
        ids = _tokenize_prompts(args.tokenizer, DEFAULT_PROMPTS, max_len=128, device=args.device)
        print(f"{'Arm':30s} | {'L24 top1':>9s} {'L24 max|x|':>10s} {'L24 MVF':>8s} {'res_ch':>6s} | {'FLN_in':>8s} | {'Head top1':>9s} {'hd_ch':>6s} {'Head PR':>8s}")
        for arm in arms:
            model = MHCMoEForCausalLM.from_pretrained(args.checkpoint, subfolder=arm, device=args.device, fold_hadamard=False)
            with torch.no_grad():
                _, taps = model(ids, return_taps=True)
            r = _channel_stats(taps["l24_residual"], mod_dim=model.config.hidden_size)
            f = _channel_stats(taps["final_ln_in"])
            h = _channel_stats(taps["head_in"])
            print(
                f"{(arm or Path(args.checkpoint).name):30s} | {r['top1_share']:9.5f} {r['max_abs']:10.2f} {r['mvf']:8.4f} {r['top1_chan']:6d} | "
                f"{f['top1_share']:8.5f} | {h['top1_share']:9.5f} {h['top1_chan']:6d} {h['pr']:8.1f}"
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elif args.mode == "table2":
        ids = _tokenize_prompts(args.tokenizer, DEFAULT_PROMPTS, max_len=128, device=args.device)
        qmodes = ["bf16", "res_int8_pertensor", "lin_w8a8_pertensor", "lin_w8a4_pertoken"]
        print(f"{'Arm':30s} | {'Mode':20s} | {'CE':>8s} {'dCE':>9s} {'PPL':>8s}")
        for arm in arms:
            model = MHCMoEForCausalLM.from_pretrained(args.checkpoint, subfolder=arm, device=args.device, fold_hadamard=True)
            base_ce = _eval_ce(model, ids)
            for qm in qmodes:
                backups = _quantize_weights_backup(model) if qm.startswith("lin_w8") else {}
                hooks = _attach_ptq_hooks(model, qm)
                try:
                    ce = _eval_ce(model, ids)
                finally:
                    for hk in hooks:
                        hk.remove()
                    if backups:
                        pmap = dict(model.named_parameters())
                        for k, orig in backups.items():
                            pmap[k].data.copy_(orig)
                print(f"{(arm or Path(args.checkpoint).name):30s} | {qm:20s} | {ce:8.4f} {ce - base_ce:+9.4f} {math.exp(ce):8.2f}")
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elif args.mode == "fold-check":
        ids = _tokenize_prompts(args.tokenizer, DEFAULT_PROMPTS[:2], max_len=64, device=args.device)
        for arm in arms:
            model = MHCMoEForCausalLM.from_pretrained(args.checkpoint, subfolder=arm, device=args.device, fold_hadamard=False)
            if not model.lm_head_hadamard:
                print(f"[fold-check {arm or args.checkpoint}] skipped (lm_head_hadamard=False)")
                del model
                continue
            with torch.no_grad():
                lg_unfolded, taps = model(ids, return_taps=True)
                fln_out = taps["final_ln_out"]
                W_raw = model.output_layer.weight.detach().clone()
                H32 = build_hadamard_1280(dtype=torch.float32, device=fln_out.device)
                model.fold_hadamard()
                lg_folded = model(ids)
                # BF16 end-to-end unfolded vs folded
                pu = F.log_softmax(lg_unfolded.float(), dim=-1)
                pf = F.log_softmax(lg_folded.float(), dim=-1)
                kl_bf16 = float((pu.exp() * (pu - pf)).sum(-1).mean().item())
                max_bf16 = float((lg_unfolded.float() - lg_folded.float()).abs().max().item())
                # FP32 exact algebraic identity check on LM head
                l32_u = F.linear(F.linear(fln_out.float(), H32), W_raw.float())
                l32_f = F.linear(fln_out.float(), W_raw.float() @ H32)
                p32u, p32f = F.log_softmax(l32_u, dim=-1), F.log_softmax(l32_f, dim=-1)
                kl_fp32 = float((p32u.exp() * (p32u - p32f)).sum(-1).mean().item())
                max_fp32 = float((l32_u - l32_f).abs().max().item())
            print(
                f"[fold-check {arm or args.checkpoint}] bf16: KL={kl_bf16:.3e} max_abs={max_bf16:.3e} | "
                f"fp32: KL={kl_fp32:.3e} max_abs={max_fp32:.3e}"
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
