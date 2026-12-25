#!/usr/bin/env python3
"""163M GPT-2 Muon + Learnable Vocabulary Bias (zero-init & log-f init).

Matches the exact recipe of Table 3 / Table 14 (12L, d=768, H=12, d_ff=3072, V=50257,
untied lm_head, Pre-LayerNorm, learned wpe, Muon trunk + AdamW emb/head/1D/bias,
4,000 steps = 2.097B tokens on disjoint FineWeb-Edu shards).

Supports:
  --build-cache-only   CPU-only deterministic tokenization cache builder (~3 min once).
  --arms ...           Subset of arms to run (default: all 5, with per-arm auto-resume).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PARQUET_DIR = Path(os.environ.get("FINEWEB_PARQUET_DIR", "./data/fineweb-edu/100BT"))
TRAIN_PARQUETS = [PARQUET_DIR / f"000_0000{i}.parquet" for i in (0, 1, 2)]
VAL_PARQUET = PARQUET_DIR / "000_00003.parquet"

GPT2_TOK_PATH = os.environ.get("GPT2_TOKENIZER_PATH", "gpt2")

CACHE_DIR = Path(os.environ.get("FINEWEB_163M_CACHE_DIR", "./cache/fineweb_gpt2_163m"))
CKPT_DIR = Path(os.environ.get("CKPTS_163M_DIR", "./cache/ckpts_163m"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "./data/exp_163m_muon_vocab_bias.json"))

VOCAB_SIZE = 50257
EOS_ID = 50256
TARGET_TRAIN_TOKENS = 2_200_000_000
TRAIN_STEPS_TOKENS = 4000 * 524_288  # 2,097,152,000
TARGET_VAL_TOKENS = 4_194_304

SEQ_LEN = 1024
MBS = 32  # Co-location OOM guard on GPU 6 (exact identical GBS=512, 524,288 tok/step)
GRAD_ACCUM = 16
TOKENS_PER_STEP = MBS * GRAD_ACCUM * SEQ_LEN  # 524,288
TOTAL_STEPS = 4000
WARMUP_STEPS = 200
EVAL_INTERVAL = 500


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------
# Deterministic CPU-only FineWeb-Edu GPT-2 BPE cache builder
# ----------------------------------------------------------------------
def build_cache_if_needed(force: bool = False) -> Dict[str, Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_bin = CACHE_DIR / "train.bin"
    val_bin = CACHE_DIR / "val.bin"
    counts_npy = CACHE_DIR / "unigram_counts.npy"
    meta_json = CACHE_DIR / "meta.json"

    if (
        not force
        and train_bin.exists()
        and val_bin.exists()
        and counts_npy.exists()
        and meta_json.exists()
    ):
        log(f"Cache already exists at {CACHE_DIR}")
        return {"train": train_bin, "val": val_bin, "counts": counts_npy, "meta": meta_json}

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(GPT2_TOK_PATH, local_files_only=True, use_fast=True)
    assert tok.vocab_size == VOCAB_SIZE, f"Unexpected vocab_size={tok.vocab_size}"
    assert tok.eos_token_id == EOS_ID, f"Unexpected eos_token_id={tok.eos_token_id}"

    def _stream_parquet_to_bin(
        parquet_paths: List[Path], out_path: Path, max_tokens: int, count_limit: int = 0
    ) -> Tuple[int, Optional[np.ndarray]]:
        tmp_path = out_path.with_suffix(".bin.tmp")
        written = 0
        counts = np.zeros(VOCAB_SIZE, dtype=np.int64) if count_limit > 0 else None
        batch_rows = 4096
        last_log = time.time()
        with open(tmp_path, "wb") as fout:
            for p_path in parquet_paths:
                if written >= max_tokens:
                    break
                log(f"  tokenizing {p_path.name} -> {out_path.name} (written={written:,}/{max_tokens:,})")
                pf = pq.ParquetFile(str(p_path))
                for rg in range(pf.num_row_groups):
                    if written >= max_tokens:
                        break
                    table = pf.read_row_group(rg, columns=["text"])
                    texts = table.column("text").to_pylist()
                    for i0 in range(0, len(texts), batch_rows):
                        if written >= max_tokens:
                            break
                        chunk = [t for t in texts[i0 : i0 + batch_rows] if t]
                        if not chunk:
                            continue
                        enc = tok(chunk, add_special_tokens=False)["input_ids"]
                        flat_list: List[int] = []
                        for ids in enc:
                            flat_list.extend(ids)
                            flat_list.append(EOS_ID)
                        if not flat_list:
                            continue
                        arr = np.asarray(flat_list, dtype=np.uint16)
                        need = max_tokens - written
                        if arr.size > need:
                            arr = arr[:need]
                        arr.tofile(fout)
                        if counts is not None and written < count_limit:
                            c_need = count_limit - written
                            c_arr = arr[:c_need] if arr.size > c_need else arr
                            counts += np.bincount(c_arr, minlength=VOCAB_SIZE)
                        written += int(arr.size)
                        if time.time() - last_log > 15.0:
                            log(f"    progress: {written:,}/{max_tokens:,} ({100.0*written/max_tokens:.1f}%) in {time.time()-t0:.1f}s")
                            last_log = time.time()
        os.replace(tmp_path, out_path)
        return written, counts

    log("Building train.bin from disjoint shards 000_00000..000_00002 ...")
    n_train, counts = _stream_parquet_to_bin(
        TRAIN_PARQUETS, train_bin, TARGET_TRAIN_TOKENS, count_limit=TRAIN_STEPS_TOKENS
    )
    assert n_train >= TRAIN_STEPS_TOKENS, (
        f"Need at least {TRAIN_STEPS_TOKENS:,} train tokens, got {n_train:,}"
    )

    log("Building val.bin from disjoint shard 000_00003 ...")
    n_val, _ = _stream_parquet_to_bin([VAL_PARQUET], val_bin, TARGET_VAL_TOKENS, count_limit=0)
    assert n_val == TARGET_VAL_TOKENS, f"Expected {TARGET_VAL_TOKENS:,} val tokens, got {n_val:,}"

    assert counts is not None and int(counts.sum()) == TRAIN_STEPS_TOKENS, (
        f"unigram count sum={int(counts.sum()) if counts is not None else 0} != {TRAIN_STEPS_TOKENS}"
    )
    tmp_c = counts_npy.with_suffix(".npy.tmp")
    with open(tmp_c, "wb") as fc:
        np.save(fc, counts)
    os.replace(tmp_c, counts_npy)

    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tokenizer": GPT2_TOK_PATH,
        "vocab_size": VOCAB_SIZE,
        "eos_token_id": EOS_ID,
        "train_parquets": [str(p) for p in TRAIN_PARQUETS],
        "val_parquet": str(VAL_PARQUET),
        "train_tokens": n_train,
        "val_tokens": n_val,
        "unigram_counted_tokens": int(counts.sum()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log(f"Cache built in {meta['elapsed_s']}s: train={n_train:,}, val={n_val:,}, unigram_sum={meta['unigram_counted_tokens']:,}")
    return {"train": train_bin, "val": val_bin, "counts": counts_npy, "meta": meta_json}


# ----------------------------------------------------------------------
# Exact GPT-2 Small 163M Preset (untied lm_head, optional vocab bias)
# ----------------------------------------------------------------------
@dataclass
class GPT2Cfg:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 3072
    seq_len: int = SEQ_LEN
    use_vocab_bias: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPT2Cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=True)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, cfg: GPT2Cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=1e-5, bias=True)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=1e-5, bias=True)
        self.fc = nn.Linear(cfg.d_model, cfg.d_ff, bias=True)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))
        return x


class GPT2Small163M(nn.Module):
    def __init__(self, cfg: GPT2Cfg, logf_prior: Optional[torch.Tensor] = None):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wpe = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=1e-5, bias=True)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=cfg.use_vocab_bias)
        self._init_weights(logf_prior=logf_prior)

    def _init_weights(self, logf_prior: Optional[torch.Tensor] = None) -> None:
        std_res = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)  # 0.02 / sqrt(24)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            elif isinstance(mod, nn.Linear):
                if name.endswith(".proj") or name.endswith(".fc2"):
                    nn.init.normal_(mod.weight, mean=0.0, std=std_res)
                else:
                    nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
        if self.cfg.use_vocab_bias and logf_prior is not None:
            with torch.no_grad():
                self.lm_head.bias.copy_(logf_prior.to(self.lm_head.bias.dtype))

    def forward(
        self, idx: torch.Tensor, capture_stats: bool = False
    ) -> Tuple[torch.Tensor, Optional[Tuple[List[torch.Tensor], torch.Tensor]]]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device, dtype=torch.long).unsqueeze(0)
        x = self.wte(idx) + self.wpe(pos)
        blk_outs: List[torch.Tensor] = []
        for blk in self.blocks:
            x = blk(x)
            if capture_stats:
                blk_outs.append(x.detach())
        h = self.ln_f(x)
        logits = self.lm_head(h)
        if capture_stats:
            return logits, (blk_outs, h.detach())
        return logits, None


def compute_logf_prior(unigram_counts_path: Path) -> torch.Tensor:
    counts = np.load(str(unigram_counts_path)).astype(np.float64)
    assert counts.shape == (VOCAB_SIZE,)
    smoothed = np.maximum(counts, 1.0)
    pi = smoothed / smoothed.sum()
    log_pi = np.log(pi)
    log_pi_centered = log_pi - log_pi.mean()
    return torch.from_numpy(log_pi_centered.astype(np.float32))


# ----------------------------------------------------------------------
# Keller-Jordan Muon (exact 20_text_base_muon recipe)
# ----------------------------------------------------------------------
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class MuonOpt(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 2.12e-4, momentum: float = 0.95, wd: float = 0.1):
        defaults = dict(lr=lr, momentum=momentum, wd=wd)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            wd = group["wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(mom).add_(g)
                g_in = g.add(buf, alpha=mom)  # Nesterov
                u = zeropower_via_newtonschulz5(g_in, steps=5).to(p.dtype)
                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr * scale)


def cosine_lr_scale(step: int) -> float:
    if step < WARMUP_STEPS:
        return float(step + 1) / float(WARMUP_STEPS)
    if step >= TOTAL_STEPS:
        return 0.1
    prog = float(step - WARMUP_STEPS) / float(TOTAL_STEPS - WARMUP_STEPS)
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------
# Probe & validation evaluation
# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate_metrics(
    model: GPT2Small163M,
    val_mm: np.memmap,
    probe_x: torch.Tensor,
    logf_prior: torch.Tensor,
    b0: Optional[torch.Tensor],
) -> Dict[str, float]:
    model.eval()
    device = next(model.parameters()).device

    # 1. Fixed 200 x 1024 val-loss pass
    n_val_seqs = 200
    val_bs = 20
    loss_sum = 0.0
    tok_cnt = 0
    for i0 in range(0, n_val_seqs, val_bs):
        i1 = min(i0 + val_bs, n_val_seqs)
        starts = np.arange(i0, i1, dtype=np.int64) * SEQ_LEN
        batch = np.stack([val_mm[s : s + SEQ_LEN + 1] for s in starts]).astype(np.int64)
        bt = torch.from_numpy(batch).to(device, non_blocking=True)
        inp, tgt = bt[:, :-1], bt[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(inp, capture_stats=False)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="sum")
        loss_sum += float(loss.item())
        tok_cnt += int(tgt.numel())
    val_loss = loss_sum / max(tok_cnt, 1)

    # 2. Fixed 24 x 1024 probe pass (residual & head-basis concentration)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, (blk_outs, h_final) = model(probe_x.to(device), capture_stats=True)

    def _stats_of(t: torch.Tensor) -> Tuple[float, float, float, float]:
        tf = t.float().reshape(-1, t.shape[-1])  # [N, d]
        mu = tf.mean(dim=0)
        mu_sq = float((mu * mu).sum().item())
        mu1 = float((mu * mu).max().item()) / max(mu_sq, 1e-24)
        top1_idx = int((mu * mu).argmax().item())
        abs_t = tf.abs()
        med = float(abs_t.median().item())
        max_med = float(abs_t.max().item()) / max(med, 1e-12)
        rms_sq = float((tf * tf).sum(dim=-1).mean().item())
        mvf = mu_sq / max(rms_sq, 1e-24)
        return mu1, float(top1_idx), max_med, mvf

    blk_mu1s = []
    blk_max_meds = []
    for bo in blk_outs:
        m1, _, mm, _ = _stats_of(bo)
        blk_mu1s.append(m1)
        blk_max_meds.append(mm)
    final_mu1, final_top1, final_mm, mvf_last = _stats_of(blk_outs[-1])
    head_mu1, _, _, _ = _stats_of(h_final)

    out = {
        "val_loss": val_loss,
        "final_blk_mu1": final_mu1,
        "final_blk_top1": int(final_top1),
        "peak_blk_mu1": max(blk_mu1s),
        "head_basis_mu1": head_mu1,
        "max_med_ratio": max(blk_max_meds),
        "final_blk_max_med": final_mm,
        "mvf_last": mvf_last,
    }
    if model.lm_head.bias is not None:
        bf = model.lm_head.bias.detach().float().cpu()
        lf = logf_prior.float().cpu()
        bc = bf - bf.mean()
        lc = lf - lf.mean()
        corr = float((bc * lc).sum().item() / max(float(bc.norm().item() * lc.norm().item()), 1e-12))
        drift = float((bf - b0.float().cpu()).norm().item()) if b0 is not None else 0.0
        out.update(
            {
                "bias_l2_norm": float(bf.norm().item()),
                "bias_inf_norm": float(bf.abs().max().item()),
                "bias_drift_l2": drift,
                "corr_bias_logf": corr,
            }
        )
    else:
        out.update(
            {
                "bias_l2_norm": 0.0,
                "bias_inf_norm": 0.0,
                "bias_drift_l2": 0.0,
                "corr_bias_logf": 0.0,
            }
        )
    model.train()
    return out


# ----------------------------------------------------------------------
# Single arm training loop
# ----------------------------------------------------------------------
ARM_SPECS: Dict[str, dict] = {
    "muon_base_s1": dict(seed=1, use_vocab_bias=False, init_kind="none", save_ckpt=True),
    "muon_bias_zero_s1": dict(seed=1, use_vocab_bias=True, init_kind="zero", save_ckpt=True),
    "muon_bias_zero_s2": dict(seed=2, use_vocab_bias=True, init_kind="zero", save_ckpt=False),
    "muon_bias_logf_s1": dict(seed=1, use_vocab_bias=True, init_kind="logf", save_ckpt=False),
    "muon_bias_logf_s2": dict(seed=2, use_vocab_bias=True, init_kind="logf", save_ckpt=False),
}


def run_arm(
    arm_name: str,
    paths: Dict[str, Path],
    logf_prior: torch.Tensor,
    total_steps: int = TOTAL_STEPS,
    eval_interval: int = EVAL_INTERVAL,
) -> dict:
    spec = ARM_SPECS[arm_name]
    seed = spec["seed"]
    use_bias = spec["use_vocab_bias"]
    init_kind = spec["init_kind"]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    cfg = GPT2Cfg(use_vocab_bias=use_bias)
    prior_arg = logf_prior if init_kind == "logf" else None
    model = GPT2Small163M(cfg, logf_prior=prior_arg).cuda()

    n_params = sum(p.numel() for p in model.parameters())
    expected = 163_087_441 if use_bias else 163_037_184
    assert n_params == expected, f"Param count mismatch: {n_params:,} != {expected:,}"
    b0 = model.lm_head.bias.detach().float().cpu().clone() if use_bias else None

    # Partition parameters: Muon (48 2D trunk matrices) vs AdamW (emb/head wd=0.1, 1D/bias wd=0.0)
    muon_params, adam_wd, adam_nowd = [], [], []
    bias_in_adam_nowd = False
    for name, p in model.named_parameters():
        if name.startswith("blocks.") and p.ndim == 2 and name.endswith(".weight"):
            muon_params.append(p)
        elif p.ndim == 1 or name.endswith(".bias"):
            adam_nowd.append(p)
            if name == "lm_head.bias":
                bias_in_adam_nowd = True
        else:
            adam_wd.append(p)
    assert len(muon_params) == 48, f"Expected 48 Muon matrices, got {len(muon_params)}"
    if use_bias:
        assert bias_in_adam_nowd, "lm_head.bias must be in AdamW wd=0.0 group!"

    opt_muon = MuonOpt(muon_params, lr=2.12e-4, momentum=0.95, wd=0.1)
    opt_adam = torch.optim.AdamW(
        [
            {"params": adam_wd, "weight_decay": 0.1},
            {"params": adam_nowd, "weight_decay": 0.0},
        ],
        lr=6.0e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )
    all_params = list(model.parameters())

    train_mm = np.memmap(str(paths["train"]), dtype=np.uint16, mode="r")
    val_mm = np.memmap(str(paths["val"]), dtype=np.uint16, mode="r")

    # Deterministic fixed 24 x 1024 probe batch from disjoint val.bin tail (offset after 200*1024 val seqs)
    probe_start = 200 * SEQ_LEN
    probe_arr = np.stack(
        [val_mm[probe_start + i * SEQ_LEN : probe_start + (i + 1) * SEQ_LEN] for i in range(24)]
    ).astype(np.int64)
    probe_x = torch.from_numpy(probe_arr)

    # Compile inner step for speed on L20X
    use_compile = os.environ.get("T2_NO_COMPILE", "0") != "1"
    fwd_model = torch.compile(model) if use_compile else model

    max_train_start = train_mm.size - (SEQ_LEN + 1)
    log(f"=== START {arm_name} (params={n_params:,}, use_bias={use_bias}, init={init_kind}, seed={seed}, steps={total_steps}) ===")
    t0 = time.time()
    history: List[dict] = []

    for step in range(total_steps):
        lr_s = cosine_lr_scale(step)
        for g in opt_muon.param_groups:
            g["lr"] = 2.12e-4 * lr_s
        for g in opt_adam.param_groups:
            g["lr"] = 6.0e-4 * lr_s

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for _ in range(GRAD_ACCUM):
            starts = rng.integers(0, max_train_start, size=MBS, dtype=np.int64)
            batch = np.stack([train_mm[s : s + SEQ_LEN + 1] for s in starts]).astype(np.int64)
            bt = torch.from_numpy(batch).cuda(non_blocking=True)
            inp, tgt = bt[:, :-1], bt[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = fwd_model(inp, capture_stats=False)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1))
                loss_scaled = loss / GRAD_ACCUM
            loss_scaled.backward()
            loss_acc += float(loss.item()) / GRAD_ACCUM

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        opt_muon.step()
        opt_adam.step()

        cur_step = step + 1
        if cur_step == 1 or cur_step % eval_interval == 0 or cur_step == total_steps:
            metrics = evaluate_metrics(model, val_mm, probe_x, logf_prior, b0)
            metrics["step"] = cur_step
            metrics["train_loss"] = round(loss_acc, 5)
            metrics["grad_norm"] = round(grad_norm, 5)
            metrics["elapsed_s"] = round(time.time() - t0, 1)
            history.append(metrics)
            log(
                f"  [{arm_name} {cur_step:4d}/{total_steps}] "
                f"tr={loss_acc:.4f} val={metrics['val_loss']:.4f} "
                f"mu1={metrics['final_blk_mu1']:.4f} h_mu1={metrics['head_basis_mu1']:.4f} "
                f"m/m={metrics['max_med_ratio']:.1f} b_drift={metrics['bias_drift_l2']:.3f} "
                f"corr={metrics['corr_bias_logf']:.3f} ({metrics['elapsed_s']:.0f}s)"
            )

    if spec.get("save_ckpt") and total_steps == TOTAL_STEPS:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path = CKPT_DIR / f"163m_{arm_name}_4k.pt"
        torch.save(
            {
                "arm": arm_name,
                "cfg": cfg.__dict__,
                "total_steps": total_steps,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "final_metrics": history[-1],
            },
            ckpt_path,
        )
        log(f"  Saved checkpoint -> {ckpt_path}")

    return {
        "arm": arm_name,
        "seed": seed,
        "use_vocab_bias": use_bias,
        "init_kind": init_kind,
        "n_params": n_params,
        "total_steps": total_steps,
        "elapsed_s": round(time.time() - t0, 1),
        "final": history[-1],
        "history": history,
    }


def _aggregate_pairs(runs: Dict[str, dict]) -> Dict[str, dict]:
    agg: Dict[str, dict] = {}
    for prefix in ("muon_bias_zero", "muon_bias_logf"):
        vals = [runs[k]["final"] for k in (f"{prefix}_s1", f"{prefix}_s2") if k in runs]
        if not vals:
            continue
        keys = [
            "val_loss", "final_blk_mu1", "peak_blk_mu1", "head_basis_mu1",
            "max_med_ratio", "final_blk_max_med", "mvf_last",
            "bias_l2_norm", "bias_inf_norm", "bias_drift_l2", "corr_bias_logf",
        ]
        summary = {}
        for k in keys:
            arr = [float(v[k]) for v in vals]
            summary[k] = {"mean": sum(arr) / len(arr), "values": arr}
        agg[prefix] = summary
    return agg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-cache-only", action="store_true")
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--arms", nargs="+", default=list(ARM_SPECS.keys()))
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--out", type=str, default=str(OUT_JSON))
    args = parser.parse_args()

    paths = build_cache_if_needed(force=args.force_cache)
    if args.build_cache_only:
        log("--build-cache-only done.")
        return

    logf_prior = compute_logf_prior(paths["counts"])
    out_path = Path(args.out)
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "meta": {
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "vocab_size": VOCAB_SIZE,
                "seq_len": SEQ_LEN,
                "mbs": MBS,
                "grad_accum": GRAD_ACCUM,
                "tokens_per_step": TOKENS_PER_STEP,
                "total_steps": args.steps,
                "warmup_steps": WARMUP_STEPS,
                "train_parquets": [str(p) for p in TRAIN_PARQUETS],
                "val_parquet": str(VAL_PARQUET),
            },
            "runs": {},
            "aggregates": {},
        }

    for arm_name in args.arms:
        if arm_name in results["runs"] and results["runs"][arm_name].get("total_steps") == args.steps:
            log(f"Skipping already-completed arm {arm_name} (steps={args.steps})")
            continue
        results["runs"][arm_name] = run_arm(
            arm_name, paths, logf_prior, total_steps=args.steps, eval_interval=args.eval_interval
        )
        results["aggregates"] = _aggregate_pairs(results["runs"])
        results["meta"]["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _atomic_write_json(out_path, results)

    log(f"ALL 163M VOCAB-BIAS ARMS COMPLETE -> {out_path}")


if __name__ == "__main__":
    main()
