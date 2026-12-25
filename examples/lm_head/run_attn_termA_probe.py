#!/usr/bin/env python3
"""Attention Path A Offline Backward Gradient Term A / Term B Probe.

Exact online FP64 decomposition G = G_A + G_B across:
  1. Synthetic FP64 causal MHA + MLA block (--self-test, CPU-safe, verifies
     termA_frob_share(W_K_NoPE) < 1e-28 and termA_frob_share(W_UK) < 1e-28 identically).
  2. 9B MLA 16k (3 arms: baseline_16k, hadasmooth_16k [folded], detached_16k) on
     16 unseen part1 sequences (8 micro-windows of 2 packed sequences).
     Exact slicing: W_DQ, W_UQ_nope, W_UQ_rope, W_DKV, W_KR (RoPE Key), W_UK (pure NoPE Key), W_UV.
  3. 163M GPT-2 standard MHA NoPE (163m_muon_base_s1_4k.pt, optional bias_zero_s1) on
     16 unseen val.bin sequences. Exact slicing: W_Q, W_K (pure NoPE Key), W_V.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHIVE_ROOT = os.environ.get(
    "MEGATRON_ARCHIVE_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")),
)
PROBE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = Path(os.environ.get("OUT_JSON", os.path.join(PROBE_DIR, "data", "attn_termA_probe.json")))
CKPT_163M_BASE = Path(os.environ.get("CKPT_163M_BASE", "./cache/ckpts_163m/163m_muon_base_s1_4k.pt"))
CKPT_163M_BIAS = Path(os.environ.get("CKPT_163M_BIAS", "./cache/ckpts_163m/163m_muon_bias_zero_s1_4k.pt"))
VAL_BIN_163M = Path(os.environ.get("VAL_BIN_163M", "./cache/fineweb_gpt2_163m/val.bin"))

EVAL_SHARDS = ["data_272_000001", "data_100_000001", "data_300_000001", "data_0_000001"]
SEQS_PER_SHARD = 4
WINDOW_SIZE = 1  # Co-location OOM guard on GPU 6: 16 windows x 1 seq = exact same 65,536 tokens
HIDDEN_9B = 1280
VOCAB_9B = 129280


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------
# Online FP64 accumulator for y_t = W x_t -> exact G = G_A + G_B + SVD
# ----------------------------------------------------------------------
class TermAStats:
    def __init__(self, name: str, out_dim: int, in_dim: int):
        self.name = name
        self.M = int(out_dim)
        self.C = int(in_dim)
        self.N: float = 0.0
        self.S_x = torch.zeros(self.C, dtype=torch.float64)
        self.S_x2: float = 0.0
        self.S_d = torch.zeros(self.M, dtype=torch.float64)
        self.S_d2: float = 0.0
        self.S_dx = torch.zeros((self.M, self.C), dtype=torch.float64)
        self.S_dx_frob_sq: float = 0.0

    def update(self, x_2d: torch.Tensor, d_2d: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> None:
        xf = x_2d.detach().to(torch.float64)
        df = d_2d.detach().to(torch.float64)
        if valid_mask is not None:
            mk = valid_mask.reshape(-1).bool()
            xf = xf[mk]
            df = df[mk]
        n = int(xf.shape[0])
        if n == 0:
            return
        self.N += float(n)
        self.S_x += xf.sum(dim=0).cpu()
        self.S_x2 += float((xf * xf).sum().item())
        self.S_d += df.sum(dim=0).cpu()
        self.S_d2 += float((df * df).sum().item())
        self.S_dx += (df.t() @ xf).cpu()
        self.S_dx_frob_sq += float(((xf * xf).sum(dim=-1) * (df * df).sum(dim=-1)).sum().item())

    def finalize(self) -> Dict[str, float]:
        assert self.N > 0, f"{self.name}: no tokens accumulated"
        N = self.N
        mu_x = self.S_x / N
        d_bar = self.S_d / N
        G = self.S_dx / N
        G_A = torch.outer(d_bar, mu_x)
        G_B = G - G_A

        norm_G = float(G.norm().item())
        norm_GA = float(G_A.norm().item())
        norm_GB = float(G_B.norm().item())
        rms_x = math.sqrt(max(self.S_x2 / N, 0.0))
        rms_d = math.sqrt(max(self.S_d2 / N, 0.0))
        rms_dx = math.sqrt(max(self.S_dx_frob_sq / N, 0.0))

        # Exact FP64 SVD (use CPU float64; matrices are <= 4096 x 1280)
        _, S, Vh = torch.linalg.svd(G, full_matrices=False)
        s1_sq = float((S[0] * S[0]).item()) if S.numel() > 0 else 0.0
        r_sigma1 = s1_sq / max(norm_G * norm_G, 1e-30)

        sB = torch.linalg.svdvals(G_B)
        sB1_sq = float((sB[0] * sB[0]).item()) if sB.numel() > 0 else 0.0
        r_sigma1_B = sB1_sq / max(norm_GB * norm_GB, 1e-30)

        mu_norm = float(mu_x.norm().item())
        if mu_norm > 0 and Vh.shape[0] > 0:
            v1 = Vh[0]
            abs_cos_v1_mu = float(torch.dot(v1, mu_x / mu_norm).abs().item())
        else:
            abs_cos_v1_mu = 0.0

        return {
            "N": int(N),
            "out_dim": self.M,
            "in_dim": self.C,
            "delta_mean_over_rms": float(d_bar.norm().item()) / max(rms_d, 1e-30),
            "tok_grad_mean_over_rms": norm_G / max(rms_dx, 1e-30),
            "termA_frob_share": (norm_GA * norm_GA) / max(norm_G * norm_G, 1e-30),
            "termB_frob_share": (norm_GB * norm_GB) / max(norm_G * norm_G, 1e-30),
            "r_sigma1": r_sigma1,
            "r_sigma1_termB": r_sigma1_B,
            "abs_cos_v1_mu": abs_cos_v1_mu,
            "input_rho_mean": mu_norm / max(rms_x, 1e-30),
            "norm_G": norm_G,
            "norm_GA": norm_GA,
            "norm_GB": norm_GB,
        }


# ----------------------------------------------------------------------
# Synthetic FP64 self-test (CPU-only, proves exact algebraic zero on NoPE Key!)
# ----------------------------------------------------------------------
def run_self_test() -> Dict[str, dict]:
    log("=== ATTN TERMA PROBE SELF-TEST (FP64 Synthetic Causal MHA + MLA) ===")
    torch.manual_seed(42)
    B, T, d = 2, 16, 32
    H, dh = 4, 8

    # 1. Synthetic MHA NoPE
    x = (torch.randn(B, T, d, dtype=torch.float64) + 1.5).requires_grad_(False)
    W_q = torch.randn(d, d, dtype=torch.float64) * 0.2
    W_k = torch.randn(d, d, dtype=torch.float64) * 0.2
    W_v = torch.randn(d, d, dtype=torch.float64) * 0.2
    y_q = (x @ W_q.t()).detach().requires_grad_(True)
    y_k = (x @ W_k.t()).detach().requires_grad_(True)
    y_v = (x @ W_v.t()).detach().requires_grad_(True)
    q = y_q.view(B, T, H, dh).transpose(1, 2)
    k = y_k.view(B, T, H, dh).transpose(1, 2)
    v = y_v.view(B, T, H, dh).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    att = att.masked_fill(mask, -float("inf"))
    p = torch.softmax(att, dim=-1)
    out = (p @ v).transpose(1, 2).contiguous().view(B, T, d)
    # Biased upstream target to create non-zero mean delta on Q/V/KR
    g_out = torch.randn_like(out) + 0.8
    loss = (out * g_out).sum() / float(B * T)
    loss.backward()

    mha_res = {}
    for name, dy in (("W_Q", y_q.grad), ("W_K_NoPE", y_k.grad), ("W_V", y_v.grad)):
        st = TermAStats(name, d, d)
        st.update(x.reshape(-1, d), (dy * float(B * T)).reshape(-1, d))
        mha_res[name] = st.finalize()
        log(f"  [MHA {name:9s}] delta_mean/rms={mha_res[name]['delta_mean_over_rms']:.3e} termA_share={mha_res[name]['termA_frob_share']:.3e}")

    assert mha_res["W_K_NoPE"]["delta_mean_over_rms"] < 1e-14, mha_res["W_K_NoPE"]
    assert mha_res["W_K_NoPE"]["termA_frob_share"] < 1e-28, mha_res["W_K_NoPE"]
    assert mha_res["W_Q"]["termA_frob_share"] > 1e-2, mha_res["W_Q"]

    # 2. Synthetic MLA: c_kv -> W_UK (pure NoPE Key) & W_UV (Value); x -> W_KR (RoPE Key)
    c_kv = (torch.randn(B, T, 16, dtype=torch.float64) + 1.2)
    x_mla = (torch.randn(B, T, d, dtype=torch.float64) + 1.5)
    d_nope, d_rope = 6, 4
    W_UK = torch.randn(H * d_nope, 16, dtype=torch.float64) * 0.2
    W_UV = torch.randn(H * d_nope, 16, dtype=torch.float64) * 0.2
    W_KR = torch.randn(d_rope, d, dtype=torch.float64) * 0.2
    q_n = torch.randn(B, H, T, d_nope, dtype=torch.float64) + 0.5
    q_r = torch.randn(B, H, T, d_rope, dtype=torch.float64) + 0.5

    y_uk = (c_kv @ W_UK.t()).detach().requires_grad_(True)
    y_uv = (c_kv @ W_UV.t()).detach().requires_grad_(True)
    y_kr = (x_mla @ W_KR.t()).detach().requires_grad_(True)

    k_n = y_uk.view(B, T, H, d_nope).transpose(1, 2)
    v_n = y_uv.view(B, T, H, d_nope).transpose(1, 2)
    # Apply deterministic RoPE to k_r
    freqs = torch.arange(1, T + 1, dtype=torch.float64)[:, None] * torch.tensor([1.0, 0.1], dtype=torch.float64)[None, :]
    cos = freqs.cos().view(1, T, 2)
    sin = freqs.sin().view(1, T, 2)
    kr1, kr2 = y_kr[..., :2], y_kr[..., 2:]
    k_r = torch.cat([kr1 * cos - kr2 * sin, kr1 * sin + kr2 * cos], dim=-1).unsqueeze(1).expand(-1, H, -1, -1)

    att_m = (q_n @ k_n.transpose(-2, -1) + q_r @ k_r.transpose(-2, -1)) / math.sqrt(d_nope + d_rope)
    att_m = att_m.masked_fill(mask, -float("inf"))
    p_m = torch.softmax(att_m, dim=-1)
    out_m = (p_m @ v_n).transpose(1, 2).contiguous().view(B, T, H * d_nope)
    loss_m = (out_m * (torch.randn_like(out_m) + 0.9)).sum() / float(B * T)
    loss_m.backward()

    mla_res = {}
    for name, inp_t, dy, out_dim, in_dim in (
        ("W_UK", c_kv, y_uk.grad, H * d_nope, 16),
        ("W_UV", c_kv, y_uv.grad, H * d_nope, 16),
        ("W_KR", x_mla, y_kr.grad, d_rope, d),
    ):
        st = TermAStats(name, out_dim, in_dim)
        st.update(inp_t.reshape(-1, in_dim), (dy * float(B * T)).reshape(-1, out_dim))
        mla_res[name] = st.finalize()
        log(f"  [MLA {name:9s}] delta_mean/rms={mla_res[name]['delta_mean_over_rms']:.3e} termA_share={mla_res[name]['termA_frob_share']:.3e}")

    assert mla_res["W_UK"]["delta_mean_over_rms"] < 1e-14, mla_res["W_UK"]
    assert mla_res["W_UK"]["termA_frob_share"] < 1e-28, mla_res["W_UK"]
    assert mla_res["W_KR"]["termA_frob_share"] > 1e-2, mla_res["W_KR"]
    log("SELF-TEST PASSED! Algebraic zero confirmed on W_K_NoPE & W_UK (< 1e-28); non-zero on W_Q & W_KR (> 1e-2).")
    return {"mha": mha_res, "mla": mla_res}


# ----------------------------------------------------------------------
# 163M GPT-2 NoPE Probe
# ----------------------------------------------------------------------
def probe_163m(ckpt_path: Path, val_bin: Path, num_seqs: int = 16) -> dict:
    sys.path.insert(0, PROBE_DIR)
    from run_163m_vocab_bias import GPT2Cfg, GPT2Small163M, SEQ_LEN, VOCAB_SIZE

    log(f"=== PROBING 163M GPT-2 NoPE: {ckpt_path.name} ===")
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = GPT2Cfg(**ck["cfg"])
    model = GPT2Small163M(cfg).cuda()
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()

    val_mm = np.memmap(str(val_bin), dtype=np.uint16, mode="r")
    # Disjoint unseen sequences from tail of val.bin
    start_off = 300 * SEQ_LEN
    seqs = np.stack([val_mm[start_off + i * SEQ_LEN : start_off + (i + 1) * SEQ_LEN + 1] for i in range(num_seqs)]).astype(np.int64)

    stats: Dict[str, TermAStats] = {}
    layer_cache: Dict[int, Dict[str, torch.Tensor]] = {}
    for li in range(cfg.n_layers):
        for tag in ("W_Q", "W_K", "W_V"):
            stats[f"L{li}.{tag}"] = TermAStats(f"L{li}.{tag}", 768, 768)

    hooks = []
    for li, blk in enumerate(model.blocks):
        def _mk_pre(lidx: int):
            def _pre(_m, inp):
                layer_cache[lidx] = {"x": inp[0].detach()}
            return _pre

        def _mk_fwd(lidx: int):
            def _fwd(_m, _inp, out):
                out.retain_grad()
                layer_cache[lidx]["y"] = out
            return _fwd

        hooks.append(blk.attn.qkv.register_forward_pre_hook(_mk_pre(li)))
        hooks.append(blk.attn.qkv.register_forward_hook(_mk_fwd(li)))

    bs = 4
    total_tokens = float(num_seqs * SEQ_LEN)
    try:
        for i0 in range(0, num_seqs, bs):
            i1 = min(i0 + bs, num_seqs)
            bt = torch.from_numpy(seqs[i0:i1]).cuda()
            inp, tgt = bt[:, :-1], bt[:, 1:]
            model.zero_grad(set_to_none=True)
            # Run 163M probe in pure FP32 (no bf16 autocast rounding noise).
            logits, _ = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="sum") / total_tokens
            loss.backward()
            for li in range(cfg.n_layers):
                x = layer_cache[li]["x"].reshape(-1, 768)
                dy = (layer_cache[li]["y"].grad.reshape(-1, 2304)) * total_tokens
                stats[f"L{li}.W_Q"].update(x, dy[:, 0:768])
                stats[f"L{li}.W_K"].update(x, dy[:, 768:1536])
                stats[f"L{li}.W_V"].update(x, dy[:, 1536:2304])
            layer_cache.clear()
    finally:
        for hk in hooks:
            hk.remove()

    # Verify hook-vs-W.grad consistency on last window? Even better: check accumulated S_dx/N vs final layer grad check
    # Run one extra forward-backward to check exact relative error against W.grad on L11.qkv
    bt0 = torch.from_numpy(seqs[:2]).cuda()
    model.zero_grad(set_to_none=True)
    hook_x = {}
    hook_y = {}
    h1 = model.blocks[-1].attn.qkv.register_forward_pre_hook(lambda _m, inp: hook_x.setdefault("x", inp[0].detach()))
    h2 = model.blocks[-1].attn.qkv.register_forward_hook(lambda _m, _inp, out: (out.retain_grad(), hook_y.setdefault("y", out))[1])
    logits, _ = model(bt0[:, :-1])
    loss0 = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), bt0[:, 1:].reshape(-1))
    loss0.backward()
    h1.remove()
    h2.remove()
    g_hook = (hook_y["y"].grad.reshape(-1, 2304).double().t() @ hook_x["x"].reshape(-1, 768).double())
    g_ref = model.blocks[-1].attn.qkv.weight.grad.double()
    rel_err = float((g_hook - g_ref).norm().item() / max(float(g_ref.norm().item()), 1e-12))
    assert rel_err < 1e-3, f"163M hook-vs-W.grad rel_err={rel_err}"
    log(f"  [163M grad consistency] L11.qkv rel_err={rel_err:.3e}")

    per_layer = {k: st.finalize() for k, st in stats.items()}
    summary = {}
    for tag in ("W_Q", "W_K", "W_V"):
        vals = [per_layer[f"L{li}.{tag}"] for li in range(cfg.n_layers)]
        summary[tag] = {
            "mean_termA_frob_share": sum(v["termA_frob_share"] for v in vals) / len(vals),
            "max_termA_frob_share": max(v["termA_frob_share"] for v in vals),
            "mean_delta_mean_over_rms": sum(v["delta_mean_over_rms"] for v in vals) / len(vals),
            "mean_r_sigma1": sum(v["r_sigma1"] for v in vals) / len(vals),
            "mean_input_rho_mean": sum(v["input_rho_mean"] for v in vals) / len(vals),
        }
        log(f"  [163M {tag}] mean_termA_share={summary[tag]['mean_termA_frob_share']:.3e} mean_delta/rms={summary[tag]['mean_delta_mean_over_rms']:.3e}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"ckpt": str(ckpt_path), "hook_grad_rel_err": rel_err, "summary": summary, "per_layer": per_layer}


# ----------------------------------------------------------------------
# 9B MLA 16k Probe (all 24 layers, exact slicing per Spec §3.1)
# ----------------------------------------------------------------------
def probe_9b_mla(arms_to_run: List[str]) -> dict:
    sys.path.insert(0, ARCHIVE_ROOT)
    sys.path.insert(0, PROBE_DIR)
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        _s = socket.socket()
        _s.bind(("127.0.0.1", 0))
        os.environ["MASTER_PORT"] = str(_s.getsockname()[1])
        _s.close()

    from run_9b_ptq_eval import ARMS, build_base_model, load_dist_weights_ram
    from run_9b_ptq_v6_supp import (
        build_h_map,
        build_pack_windows,
        load_sd_into_model_flex,
        unfuse_te_layernorm_linear,
    )

    model = build_base_model()
    unfused_prefixes = unfuse_te_layernorm_linear(model)
    H_map = build_h_map()
    eval_windows, total_seqs = build_pack_windows(EVAL_SHARDS, SEQS_PER_SHARD, window=WINDOW_SIZE)
    log(f"Loaded {total_seqs} unseen sequences in {len(eval_windows)} micro-windows of size {WINDOW_SIZE}.")

    total_valid_tokens = float(sum(int((w[3].view(-1) > 0.5).sum().item()) for w in eval_windows))
    arm_results = {}

    proj_specs = [
        ("W_DQ", 384, 1280),
        ("W_UQ_nope", 4096, 384),
        ("W_UQ_rope", 2048, 384),
        ("W_UQ_full", 6144, 384),
        ("W_DKV", 512, 1280),
        ("W_KR", 64, 1280),
        ("W_UK", 4096, 512),
        ("W_UV", 4096, 512),
    ]

    for arm_name in arms_to_run:
        log(f"=== PROBING 9B MLA ARM: {arm_name} ===")
        spec = ARMS[arm_name]
        sd = load_dist_weights_ram(spec["ckpt_dir"])
        fold_H = H_map[HIDDEN_9B] if spec["hadamard"] else None
        load_sd_into_model_flex(model, sd, unfused_prefixes=unfused_prefixes, fold_H=fold_H)
        del sd
        gc.collect()

        # Enable grad for offline backward probe
        for p in model.parameters():
            p.requires_grad_(True)
        model.eval()

        stats: Dict[str, TermAStats] = {}
        for li in range(24):
            for tag, M, C in proj_specs:
                stats[f"L{li}.{tag}"] = TermAStats(f"L{li}.{tag}", M, C)

        cache: Dict[str, torch.Tensor] = {}
        hooks = []
        orig_core_fwds = []
        from torch.utils.checkpoint import checkpoint as _torch_ckpt
        for li, layer in enumerate(model.decoder.layers):
            attn = layer.self_attention
            # Recompute ONLY core_attention so unfused softmax matrices (~2+ GiB/layer)
            # are freed immediately without double-firing qd/qu/kvd/kvu hooks outside core_attn.
            core_attn = attn.core_attention
            _orig_ca_fwd = core_attn.forward

            def _mk_ca_ckpt(_fn):
                def _ca_ckpt(*ca_args, **ca_kwargs):
                    return _torch_ckpt(_fn, *ca_args, use_reentrant=False, **ca_kwargs)
                return _ca_ckpt

            core_attn.forward = _mk_ca_ckpt(_orig_ca_fwd)
            orig_core_fwds.append((core_attn, _orig_ca_fwd))
            q_up = attn.linear_q_up_proj.linear
            kv_up = attn.linear_kv_up_proj.linear
            for sub_tag, mod in (
                ("qd", attn.linear_q_down_proj),
                ("qu", q_up),
                ("kvd", attn.linear_kv_down_proj),
                ("kvu", kv_up),
            ):
                def _mk_pre(k: str):
                    def _pre(_m, inp):
                        cache[f"{k}.x"] = inp[0].detach()
                    return _pre

                def _mk_fwd(k: str):
                    def _fwd(_m, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        t.retain_grad()
                        cache[f"{k}.y"] = t
                    return _fwd

                hooks.append(mod.register_forward_pre_hook(_mk_pre(f"L{li}.{sub_tag}")))
                hooks.append(mod.register_forward_hook(_mk_fwd(f"L{li}.{sub_tag}")))

        try:
            for wi, (tok_g, lab_g, pos_g, lm_g, psp, _n) in enumerate(eval_windows):
                model.zero_grad(set_to_none=True)
                logits = model(tok_g, pos_g, None, packed_seq_params=psp).reshape(-1, VOCAB_9B)
                lm_flat = lm_g.view(-1) > 0.5
                lab_flat = lab_g.view(-1)
                loss = F.cross_entropy(logits[lm_flat].float(), lab_flat[lm_flat], reduction="sum") / total_valid_tokens
                loss.backward()

                mk = lm_flat
                for li in range(24):
                    # 1. q_down: [N, 384] <- [N, 1280]
                    x_qd = cache[f"L{li}.qd.x"].reshape(-1, 1280)
                    dy_qd = cache[f"L{li}.qd.y"].grad.reshape(-1, 384) * total_valid_tokens
                    stats[f"L{li}.W_DQ"].update(x_qd, dy_qd, mk)

                    # 2. q_up: [N, 32, 192] <- [N, 384]
                    x_qu = cache[f"L{li}.qu.x"].reshape(-1, 384)
                    dy_qu_full = cache[f"L{li}.qu.y"].grad.reshape(-1, 6144) * total_valid_tokens
                    dy_qu_3d = dy_qu_full.view(-1, 32, 192)
                    stats[f"L{li}.W_UQ_full"].update(x_qu, dy_qu_full, mk)
                    stats[f"L{li}.W_UQ_nope"].update(x_qu, dy_qu_3d[:, :, :128].reshape(-1, 4096), mk)
                    stats[f"L{li}.W_UQ_rope"].update(x_qu, dy_qu_3d[:, :, 128:].reshape(-1, 2048), mk)

                    # 3. kv_down: [:512] W_DKV, [512:576] W_KR (RoPE Key)
                    x_kvd = cache[f"L{li}.kvd.x"].reshape(-1, 1280)
                    dy_kvd = cache[f"L{li}.kvd.y"].grad.reshape(-1, 576) * total_valid_tokens
                    stats[f"L{li}.W_DKV"].update(x_kvd, dy_kvd[:, :512], mk)
                    stats[f"L{li}.W_KR"].update(x_kvd, dy_kvd[:, 512:576], mk)

                    # 4. kv_up: [N, 32, 256] -> [:128] W_UK (pure NoPE Key!), [128:] W_UV (Value)
                    x_kvu = cache[f"L{li}.kvu.x"].reshape(-1, 512)
                    dy_kvu_3d = (cache[f"L{li}.kvu.y"].grad.reshape(-1, 8192) * total_valid_tokens).view(-1, 32, 256)
                    stats[f"L{li}.W_UK"].update(x_kvu, dy_kvu_3d[:, :, :128].reshape(-1, 4096), mk)
                    stats[f"L{li}.W_UV"].update(x_kvu, dy_kvu_3d[:, :, 128:].reshape(-1, 4096), mk)

                cache.clear()
                log(f"  [{arm_name}] window {wi+1}/{len(eval_windows)} done")
        finally:
            for hk in hooks:
                hk.remove()
            for core_attn, _orig_ca_fwd in orig_core_fwds:
                core_attn.forward = _orig_ca_fwd

        per_layer = {k: st.finalize() for k, st in stats.items()}
        summary = {}
        for tag, _, _ in proj_specs:
            vals = [per_layer[f"L{li}.{tag}"] for li in range(24)]
            summary[tag] = {
                "mean_termA_frob_share": sum(v["termA_frob_share"] for v in vals) / len(vals),
                "max_termA_frob_share": max(v["termA_frob_share"] for v in vals),
                "mean_delta_mean_over_rms": sum(v["delta_mean_over_rms"] for v in vals) / len(vals),
                "mean_r_sigma1": sum(v["r_sigma1"] for v in vals) / len(vals),
                "mean_input_rho_mean": sum(v["input_rho_mean"] for v in vals) / len(vals),
            }
            log(f"  [9B {arm_name} {tag:10s}] mean_termA_share={summary[tag]['mean_termA_frob_share']:.3e} mean_delta/rms={summary[tag]['mean_delta_mean_over_rms']:.3e}")

        arm_results[arm_name] = {"summary": summary, "per_layer": per_layer}
        torch.cuda.empty_cache()

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return arm_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--skip-9b", action="store_true")
    parser.add_argument("--skip-163m", action="store_true")
    parser.add_argument("--arms-9b", nargs="+", default=["baseline_16k", "hadasmooth_16k", "detached_16k"])
    parser.add_argument("--out", type=str, default=str(OUT_JSON))
    args = parser.parse_args()

    out = {"meta": {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "eval_shards": EVAL_SHARDS, "seqs_per_shard": SEQS_PER_SHARD}}
    out["self_test"] = run_self_test()
    if args.self_test:
        return

    if not args.skip_163m and CKPT_163M_BASE.exists():
        out["gpt2_163m"] = {"muon_base_s1": probe_163m(CKPT_163M_BASE, VAL_BIN_163M)}
        if CKPT_163M_BIAS.exists():
            out["gpt2_163m"]["muon_bias_zero_s1"] = probe_163m(CKPT_163M_BIAS, VAL_BIN_163M)

    if not args.skip_9b:
        out["mla_9b"] = probe_9b_mla(args.arms_9b)

    out_path = Path(args.out)
    tmp = out_path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    log(f"ALL ATTN TERMA PROBES COMPLETE -> {out_path}")


if __name__ == "__main__":
    main()
