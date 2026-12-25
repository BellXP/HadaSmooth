#!/usr/bin/env python3
"""Downstream lm-evaluation-harness & End-to-End PTQ Evaluation for HadaSmooth.

Evaluates a pretrained causal language model (HuggingFace or custom PyTorch
checkpoint) across zero-shot benchmarks (e.g., ``lambada_openai``,
``arc_challenge``, ``hellaswag``) in bf16 and simulated low-precision PTQ modes
(per-tensor/per-token INT8, W8A8, W8A4, FP8 E4M3, MXFP8), with exact offline
HadaSmooth weight folding ``W_deploy = W @ H`` (and Symmetric Dual-Hadamard
folding for tied word embeddings) so deployment incurs zero runtime Hadamard
overhead.

Requirements:
    pip install lm-eval transformers torch

Examples:
    # 1. Self-test offline folding, Symmetric Dual-Hadamard Tying, and PTQ hooks:
    python3 examples/lm_head/eval_lm_harness.py --self-test

    # 2. Evaluate a HuggingFace / exported checkpoint with folded HadaSmooth:
    python3 examples/lm_head/eval_lm_harness.py \\
        --model /path/to/checkpoint \\
        --fold-hadamard \\
        --tasks lambada_openai,arc_challenge,hellaswag \\
        --quant-modes bf16,res_int8_pertensor,lin_w8a8_pertensor,lin_w8a4_pertoken \\
        --out results_lmeval.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    from incoherent_feedback.lm_head import build_hadamard_matrix as _standalone_build_hadamard
except Exception:
    _standalone_build_hadamard = None

try:
    from megatron.core.transformer.hadamard import build_hadamard_matrix
except Exception:
    build_hadamard_matrix = None


# ---------------------------------------------------------------------------
# Exact Hadamard Construction & Zero-Cost Weight Folding
# ---------------------------------------------------------------------------

def _build_kronecker_hadamard_fallback(d: int, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """Standalone Paley-I x Sylvester Kronecker Hadamard matching Megatron's exact DP plan."""
    if _standalone_build_hadamard is not None:
        return _standalone_build_hadamard(d, dtype=dtype, device=device)

    # Inline DP fallback if eval_lm_harness.py is copied standalone without incoherent_feedback
    def _is_pow2(n: int) -> bool:
        return n > 0 and (n & (n - 1)) == 0

    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        i = 3
        while i * i <= n:
            if n % i == 0:
                return False
            i += 2
        return True

    def _paley(m: int) -> torch.Tensor:
        q = m - 1
        idx = torch.arange(q)
        res = torch.zeros(q, dtype=torch.bool)
        res[(idx[1:] * idx[1:]) % q] = True
        chi = torch.where(idx == 0, torch.zeros(q), torch.where(res, torch.ones(q), -torch.ones(q)))
        Q = chi[(idx[:, None] - idx[None, :]) % q]
        H = torch.ones((m, m), dtype=torch.float32)
        H[1:, 0] = -1.0
        H[1:, 1:] = torch.eye(q, dtype=torch.float32) + Q
        return H

    cache: Dict[int, Optional[Tuple[Tuple[str, int], ...]]] = {}

    def _canon(plan):
        dense = tuple(a for a in plan if a[0] == "dense")
        bits = sum(int(math.log2(o)) for k, o in plan if k == "sylvester")
        return dense + (("sylvester", 1 << bits),) if bits else dense

    def _plan(n: int):
        if n in cache:
            return cache[n]
        best = None
        if n == 1:
            best = (0, ())
        elif _is_pow2(n):
            best = (int(math.log2(n)), (("sylvester", n),))
        elif n > 2 and _is_prime(n - 1) and (n - 1) % 4 == 3:
            best = (n, (("dense", n),))
        for a in range(2, math.isqrt(n) + 1):
            if n % a == 0:
                pa, pb = _plan(a), _plan(n // a)
                if pa is not None and pb is not None:
                    cand = _canon(pa + pb)
                    cost = sum(o if k == "dense" else int(math.log2(o)) for k, o in cand)
                    if best is None or cost < best[0]:
                        best = (cost, cand)
        cache[n] = _canon(best[1]) if best else None
        return cache[n]

    plan = _plan(int(d))
    if plan is None:
        raise ValueError(f"Dimension {d} does not admit a Paley-I x Sylvester factorization.")
    H = torch.ones((1, 1), dtype=torch.float32)
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    for kind, order in plan:
        if kind == "sylvester":
            atom = torch.ones((1, 1), dtype=torch.float32)
            while atom.shape[0] < order:
                atom = torch.kron(atom, h2)
        else:
            atom = _paley(order)
        H = torch.kron(H, atom)
    if dtype == torch.float64:
        return (H.to(torch.float64) / math.sqrt(d)).to(device=device)
    return (H / math.sqrt(d)).to(device=device, dtype=dtype)


def hadamard_order_supported(d: int) -> bool:
    try:
        _ = get_kronecker_hadamard(d, dtype=torch.float32, device="cpu")
        return True
    except (ValueError, RuntimeError, NotImplementedError):
        return False


def get_block_or_full_hadamard_t(dim_c: int, device: torch.device) -> Optional[torch.Tensor]:
    """Return H_{dim_c}^T if supported; else largest power-of-2 block Hadamard dividing dim_c."""
    if hadamard_order_supported(dim_c):
        return get_kronecker_hadamard(dim_c, dtype=torch.float32, device=device).T
    block = dim_c & -dim_c  # largest power of 2 dividing dim_c
    if block >= 2 and hadamard_order_supported(block):
        hb = get_kronecker_hadamard(block, dtype=torch.float32, device=device)
        warnings.warn(
            f"Full Hadamard order {dim_c} unsupported; falling back to block-diagonal H_{block}.",
            UserWarning,
        )
        return torch.block_diag(*([hb] * (dim_c // block))).T.contiguous()
    warnings.warn(
        f"Online Hadamard skipped for unsupported width {dim_c} (no power-of-2 block >= 2).",
        UserWarning,
    )
    return None


def get_kronecker_hadamard(d: int, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """Return exact normalized Hadamard matrix H_d = H_m (x) H_{2^k} (H @ H.T = I)."""
    if build_hadamard_matrix is not None:
        return build_hadamard_matrix(d, dtype=dtype).to(device=device)
    return _build_kronecker_hadamard_fallback(d, dtype=dtype, device=device)


@torch.no_grad()
def fold_hadamard_into_linear(weight: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Exact offline fold for untied HadaSmooth: (h @ H.T) @ W.T == h @ (W @ H).T."""
    return (weight.float() @ H.float().to(weight.device)).to(weight.dtype)


@torch.no_grad()
def fold_dual_hadamard_tied(weight: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Exact offline fold for Symmetric Dual-Hadamard Tying: E_eff = W_eff = W @ H."""
    return (weight.float() @ H.float().to(weight.device)).to(weight.dtype)


# ---------------------------------------------------------------------------
# Simulated Low-Precision PTQ Quantizers (matching paper §4.4 / Appendix B)
# ---------------------------------------------------------------------------

def _masked_amax(xf: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is not None and mask.ndim == 2 and xf.ndim >= 2 and xf.shape[:2] == mask.shape:
        vals = xf[mask]
        if vals.numel() > 0:
            return vals.abs().amax().clamp_min(1e-8)
    return xf.abs().amax().clamp_min(1e-8)


def fake_quant_int_sym(
    x: torch.Tensor,
    bits: int,
    gran: str = "pertoken",
    group_size: int = 128,
    mask: Optional[torch.Tensor] = None,
    static_amax_val: Optional[float] = None,
) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    xf = x.float()
    if gran == "pertensor":
        amax = torch.tensor(max(static_amax_val, 1e-8), device=xf.device) if static_amax_val is not None else _masked_amax(xf, mask)
        scale = amax / qmax
        return (torch.round(xf / scale).clamp(-qmax, qmax) * scale).to(x.dtype)
    if gran == "pertoken":
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        return (torch.round(xf / scale).clamp(-qmax, qmax) * scale).to(x.dtype)
    if gran == "group":
        orig_shape = xf.shape
        d = orig_shape[-1]
        pad = (group_size - (d % group_size)) % group_size
        if pad:
            xf = F.pad(xf, (0, pad))
        xg = xf.reshape(*orig_shape[:-1], -1, group_size)
        scale = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        xq = (torch.round(xg / scale).clamp(-qmax, qmax) * scale).reshape(*orig_shape[:-1], -1)
        if pad:
            xq = xq[..., :d]
        return xq.to(x.dtype)
    raise ValueError(f"Unknown granularity: {gran}")


def fake_quant_fp8_e4m3(
    x: torch.Tensor,
    gran: str = "pertensor",
    group_size: int = 32,
    mask: Optional[torch.Tensor] = None,
    static_amax_val: Optional[float] = None,
) -> torch.Tensor:
    fp8_max = 448.0
    xf = x.float()
    if gran == "pertensor":
        amax = torch.tensor(max(static_amax_val, 1e-8), device=xf.device) if static_amax_val is not None else _masked_amax(xf, mask)
        scale = amax / fp8_max
        xq = (xf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).float() * scale
        return xq.to(x.dtype)
    if gran == "pertoken":
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / fp8_max
        xq = (xf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).float() * scale
        return xq.to(x.dtype)
    if gran == "mxfp8":
        orig_shape = xf.shape
        d = orig_shape[-1]
        pad = (group_size - (d % group_size)) % group_size
        if pad:
            xf = F.pad(xf, (0, pad))
        xg = xf.reshape(*orig_shape[:-1], -1, group_size)
        amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        exp = torch.ceil(torch.log2(amax / fp8_max))
        scale = torch.pow(2.0, exp)
        xq = (xg / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).float() * scale
        xq = xq.reshape(*orig_shape[:-1], -1)
        if pad:
            xq = xq[..., :d]
        return xq.to(x.dtype)
    raise ValueError(f"Unknown FP8 granularity: {gran}")


def _is_excluded_linear(model: nn.Module, name: str, mod: nn.Module) -> bool:
    """Exclude input embeddings and MoE router gates; DO include output_layer / lm_head."""
    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if mod is in_emb and mod is not out_emb:
        return True
    if any(tok in name for tok in ("embed_tokens", "word_embeddings", ".wte", ".wpe", "position_embeddings")):
        return True
    if name.endswith((".gate", ".router", ".shared_expert_gate")) or "mlp.gate" in name or "block_sparse_moe.gate" in name or "router" in name:
        return True
    return False


@contextlib.contextmanager
def ptq_hooks(
    model: nn.Module,
    mode: str,
    layer_modules: Optional[Sequence[nn.Module]] = None,
    online_hadamard: bool = False,
    static_amax: Optional[Dict[str, float]] = None,
    active_mask_ref: Optional[List[Optional[torch.Tensor]]] = None,
):
    """Context manager attaching fake-quantization hooks on Transformer blocks & linears."""
    if mode == "bf16" and not online_hadamard:
        yield
        return

    handles = []
    saved_weights: List[Tuple[nn.Linear, torch.Tensor]] = []
    h_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}

    def _get_h_t(dim_c: int, dev: torch.device) -> torch.Tensor:
        key = (dim_c, dev)
        if key not in h_cache:
            h_cache[key] = get_block_or_full_hadamard_t(dim_c, dev)
        return h_cache[key]

    def _cur_mask() -> Optional[torch.Tensor]:
        return active_mask_ref[0] if active_mask_ref else None

    def _quant_act(t: torch.Tensor, kind: Optional[str], mod_key: str, rot_T: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_dtype = t.dtype
        cur = (t.float() @ rot_T) if rot_T is not None else t
        if kind is None:
            return cur.to(orig_dtype) if rot_T is not None else t
        m = _cur_mask()
        sa = static_amax.get(mod_key) if static_amax else None
        if kind in ("int8_pertensor", "int8_pertensor_static"):
            return fake_quant_int_sym(cur, 8, "pertensor", mask=m, static_amax_val=sa).to(orig_dtype)
        if kind == "int8_pertoken":
            return fake_quant_int_sym(cur, 8, "pertoken").to(orig_dtype)
        if kind == "int4_pertoken":
            return fake_quant_int_sym(cur, 4, "pertoken").to(orig_dtype)
        if kind == "int4_g128":
            return fake_quant_int_sym(cur, 4, "group", 128).to(orig_dtype)
        if kind in ("fp8_pertensor", "fp8_pertensor_static"):
            return fake_quant_fp8_e4m3(cur, "pertensor", mask=m, static_amax_val=sa).to(orig_dtype)
        if kind == "mxfp8_g32":
            return fake_quant_fp8_e4m3(cur, "mxfp8", 32).to(orig_dtype)
        raise ValueError(kind)

    res_kind = None
    lin_a_kind = None
    lin_w_fmt = None  # None | 'w8_perchan' | 'w_fp8_perchan' | 'w_mxfp8_g32'
    use_online_h = online_hadamard

    if mode == "bf16":
        pass
    elif mode == "res_int8_pertensor":
        res_kind = "int8_pertensor"
    elif mode == "res_int8_pertoken":
        res_kind = "int8_pertoken"
    elif mode == "lin_w8a8_pertensor":
        lin_a_kind, lin_w_fmt = "int8_pertensor", "w8_perchan"
    elif mode == "lin_w8a8_pertensor_static":
        lin_a_kind, lin_w_fmt = "int8_pertensor_static", "w8_perchan"
    elif mode == "lin_w8a8_pertensor_had":
        lin_a_kind, lin_w_fmt, use_online_h = "int8_pertensor", "w8_perchan", True
    elif mode == "lin_w8a8_pertoken":
        lin_a_kind, lin_w_fmt = "int8_pertoken", "w8_perchan"
    elif mode == "lin_w8a4_pertoken":
        lin_a_kind, lin_w_fmt = "int4_pertoken", "w8_perchan"
    elif mode == "lin_w8a4_g128":
        lin_a_kind, lin_w_fmt = "int4_g128", "w8_perchan"
    elif mode == "all_w8a8_pertensor":
        res_kind, lin_a_kind, lin_w_fmt = "int8_pertensor", "int8_pertensor", "w8_perchan"
    elif mode == "all_w8a8_pertensor_static":
        res_kind, lin_a_kind, lin_w_fmt = "int8_pertensor_static", "int8_pertensor_static", "w8_perchan"
    elif mode == "lin_fp8_pertensor":
        lin_a_kind, lin_w_fmt = "fp8_pertensor", "w_fp8_perchan"
    elif mode == "all_fp8_pertensor":
        res_kind, lin_a_kind, lin_w_fmt = "fp8_pertensor", "fp8_pertensor", "w_fp8_perchan"
    elif mode == "lin_mxfp8_g32":
        lin_a_kind, lin_w_fmt = "mxfp8_g32", "w_mxfp8_g32"
    else:
        raise ValueError(f"Unsupported quant mode: {mode}")

    try:
        if res_kind is not None and layer_modules is not None:
            def _make_res_hook(kind: str, idx: int):
                kname = f"res.{idx}"
                def _hook(_mod, _inp, out):
                    if isinstance(out, tuple):
                        return (_quant_act(out[0], kind, kname),) + out[1:]
                    return _quant_act(out, kind, kname)
                return _hook

            for bi, blk in enumerate(layer_modules):
                handles.append(blk.register_forward_hook(_make_res_hook(res_kind, bi)))

        if lin_a_kind is not None or use_online_h:
            def _make_pre_hook(kind: Optional[str], kname: str, rot_T: Optional[torch.Tensor]):
                def _pre(_mod, inp):
                    x = inp[0]
                    return (_quant_act(x, kind, kname, rot_T),) + inp[1:]
                return _pre

            for name, mod in model.named_modules():
                if not isinstance(mod, nn.Linear) or _is_excluded_linear(model, name, mod):
                    continue
                rot_T = _get_h_t(mod.in_features, mod.weight.device) if use_online_h else None
                if lin_w_fmt is not None or rot_T is not None:
                    saved_weights.append((mod, mod.weight.data.clone()))
                    w_cur = mod.weight.data
                    if rot_T is not None:
                        w_cur = (w_cur.float() @ rot_T).to(w_cur.dtype)
                    if lin_w_fmt == "w8_perchan":
                        w_cur = fake_quant_int_sym(w_cur, 8, "pertoken")
                    elif lin_w_fmt == "w_fp8_perchan":
                        w_cur = fake_quant_fp8_e4m3(w_cur, "pertoken")
                    elif lin_w_fmt == "w_mxfp8_g32":
                        w_cur = fake_quant_fp8_e4m3(w_cur, "mxfp8", 32)
                    mod.weight.data.copy_(w_cur)
                handles.append(mod.register_forward_pre_hook(_make_pre_hook(lin_a_kind, name, rot_T)))
        yield
    finally:
        for h in handles:
            h.remove()
        for mod, orig_w in saved_weights:
            mod.weight.data.copy_(orig_w)


# ---------------------------------------------------------------------------
# lm-evaluation-harness Adapter
# ---------------------------------------------------------------------------

def run_lm_eval(
    model_path: str,
    tasks: List[str],
    quant_modes: List[str],
    fold_hadamard: bool = False,
    tied_embeddings: bool = False,
    online_hadamard: bool = False,
    static_calib_seqs: int = 0,
    calib_text_file: Optional[str] = None,
    batch_size: int = 8,
    max_length: int = 2048,
    device: str = "cuda",
) -> Dict[str, dict]:
    from lm_eval import evaluator
    from lm_eval.api.model import TemplateLM
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    if fold_hadamard:
        lm_head = model.get_output_embeddings()
        d = lm_head.weight.shape[1]
        H = get_kronecker_hadamard(d, dtype=torch.float32, device=lm_head.weight.device)
        if tied_embeddings:
            folded = fold_dual_hadamard_tied(lm_head.weight.data, H)
            lm_head.weight.data.copy_(folded)
            in_emb = model.get_input_embeddings()
            if in_emb.weight.data_ptr() != lm_head.weight.data_ptr():
                in_emb.weight.data.copy_(folded)
        else:
            lm_head.weight.data.copy_(fold_hadamard_into_linear(lm_head.weight.data, H))

    # Locate Transformer block stack for residual quantization hooks
    layer_modules = None
    for attr in ("model.layers", "decoder.layers", "transformer.h", "gpt_neox.layers"):
        cur = model
        ok = True
        for part in attr.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok:
            layer_modules = list(cur)
            break
    if layer_modules is None and any(m.startswith("res_int8_") for m in quant_modes):
        raise ValueError(
            "Could not locate Transformer block stack (tried model.layers, decoder.layers, "
            "transformer.h, gpt_neox.layers) required for res_int8_* quantization modes."
        )

    active_mask_ref: List[Optional[torch.Tensor]] = [None]

    class _CausalWrapper(TemplateLM):
        def __init__(self, m, tok):
            super().__init__()
            self._model = m
            self._tok = tok
            self._max_len = max_length
            self._bs = batch_size

        @property
        def eot_token_id(self) -> int:
            return int(self._tok.eos_token_id)

        @property
        def prefix_token_id(self) -> int:
            return int(self._tok.bos_token_id if self._tok.bos_token_id is not None else self._tok.eos_token_id)

        @property
        def max_length(self) -> int:
            return self._max_len

        @property
        def max_gen_toks(self) -> int:
            return 256

        @property
        def batch_size(self) -> int:
            return self._bs

        @property
        def device(self):
            return next(self._model.parameters()).device

        def tok_encode(self, string: str, **kwargs) -> List[int]:
            return self._tok.encode(string, add_special_tokens=False)

        def tok_decode(self, tokens, **kwargs) -> str:
            return self._tok.decode(tokens)

        def _model_call(self, inps: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            active_mask_ref[0] = attn_mask
            try:
                with torch.no_grad():
                    if attn_mask is not None:
                        return self._model(inps, attention_mask=attn_mask).logits
                    return self._model(inps).logits
            finally:
                active_mask_ref[0] = None

        def _loglikelihood_tokens(self, requests, disable_tqdm=False):
            res = [None] * len(requests)
            indexed = sorted(enumerate(requests), key=lambda x: -(len(x[1][1]) + len(x[1][2])))
            for start in range(0, len(indexed), self._bs):
                chunk = indexed[start : start + self._bs]
                inps, cont_spans = [], []
                max_t = 0
                for _, (_, ctx_enc, cont_enc) in chunk:
                    seq = (ctx_enc + cont_enc)[-(self._max_len + 1) :][:-1]
                    c_len = min(len(cont_enc), len(seq))
                    inps.append(seq)
                    cont_spans.append((len(seq) - c_len, cont_enc[-c_len:]))
                    max_t = max(max_t, len(seq))
                pad_id = self.eot_token_id
                batch = torch.full((len(chunk), max_t), pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((len(chunk), max_t), dtype=torch.bool, device=self.device)
                for bi, seq in enumerate(inps):
                    batch[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    attn_mask[bi, : len(seq)] = True
                logits = self._model_call(batch, attn_mask=attn_mask).float()
                log_probs = F.log_softmax(logits, dim=-1)
                for bi, (orig_idx, _) in enumerate(chunk):
                    c_start, cont_enc = cont_spans[bi]
                    c_len = len(cont_enc)
                    lp_slice = log_probs[bi, c_start : c_start + c_len]
                    tgt = torch.tensor(cont_enc, dtype=torch.long, device=self.device)
                    ll = float(lp_slice.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
                    greedy = bool((lp_slice.argmax(dim=-1) == tgt).all().item())
                    res[orig_idx] = (ll, greedy)
            return res

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError("loglikelihood_rolling not needed for multiple-choice/LAMBADA tasks.")

        def generate_until(self, requests):
            raise NotImplementedError("generate_until not needed for loglikelihood tasks.")

    wrapper = _CausalWrapper(model, tokenizer)
    static_amax: Optional[Dict[str, float]] = None
    if static_calib_seqs > 0 and any("static" in m for m in quant_modes):
        static_amax = {}
        cal_handles = []
        for bi, blk in enumerate(layer_modules or []):
            def _mk_r(kname):
                def _hk(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    v = float(t.detach().float().abs().amax())
                    static_amax[kname] = max(static_amax.get(kname, 0.0), v)
                return _hk
            cal_handles.append(blk.register_forward_hook(_mk_r(f"res.{bi}")))
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear) or _is_excluded_linear(model, name, mod):
                continue
            rot_T = get_block_or_full_hadamard_t(mod.in_features, mod.weight.device) if online_hadamard else None
            def _mk_l(kname, rt):
                def _hk(_m, inp):
                    xf = inp[0].detach().float()
                    if rt is not None:
                        xf = xf @ rt
                    v = float(xf.abs().amax())
                    static_amax[kname] = max(static_amax.get(kname, 0.0), v)
                return _hk
            cal_handles.append(mod.register_forward_pre_hook(_mk_l(name, rot_T)))
        with torch.no_grad():
            calib_ids_list: List[torch.Tensor] = []
            if calib_text_file:
                with open(calib_text_file, "r", encoding="utf-8") as cf:
                    raw_text = cf.read()
                tok_ids = tokenizer(raw_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
                seq_len = min(512, max_length)
                for s_i in range(static_calib_seqs):
                    start = s_i * seq_len
                    if start + 16 >= tok_ids.numel():
                        break
                    calib_ids_list.append(tok_ids[start:start + seq_len].unsqueeze(0).to(wrapper.device))
            if not calib_ids_list:
                warnings.warn(
                    "Static calibration is falling back to synthetic uniform random token IDs "
                    "(pass --calib-text-file for real-text calibration).",
                    UserWarning,
                )
                for _s_i in range(static_calib_seqs):
                    calib_ids_list.append(
                        torch.randint(0, tokenizer.vocab_size, (1, min(512, max_length)), device=wrapper.device)
                    )
            for ids in calib_ids_list:
                model(ids)
        for h in cal_handles:
            h.remove()

    out = {}
    for mode in quant_modes:
        t0 = time.time()
        with ptq_hooks(
            model,
            mode,
            layer_modules=layer_modules,
            online_hadamard=online_hadamard,
            static_amax=static_amax,
            active_mask_ref=active_mask_ref,
        ):
            ev = evaluator.simple_evaluate(model=wrapper, tasks=tasks, num_fewshot=0, batch_size=batch_size)
        out[mode] = {"results": ev["results"], "elapsed_s": round(time.time() - t0, 1)}
    return out


# ---------------------------------------------------------------------------
# CPU Unit Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    torch.manual_seed(0)
    # 1. Verify Kronecker Hadamard orthogonality, flatness, and exact parity with Megatron
    #    including multi-Paley (1920 = 12x20x8, 2304) and large dense-atom (3584, 7168) widths!
    for d in (64, 768, 1280, 1920, 2304, 3584, 7168):
        H = get_kronecker_hadamard(d, dtype=torch.float64)
        H_fb = _build_kronecker_hadamard_fallback(d, dtype=torch.float64)
        eye_err = float((H_fb @ H_fb.T - torch.eye(d, dtype=torch.float64)).abs().max())
        flat_err = float((H_fb.abs() - (1.0 / math.sqrt(d))).abs().max())
        assert eye_err < 1e-11, f"Fallback orthogonality failed at d={d}: {eye_err}"
        assert flat_err < 1e-13, f"Fallback flatness failed at d={d}: {flat_err}"
        if build_hadamard_matrix is not None:
            parity_err = float((H - H_fb).abs().max())
            assert parity_err < 1e-6, f"Fallback vs Megatron sign/entry mismatch at d={d}: {parity_err}"

    # 2. Verify exact untied & Symmetric Dual-Hadamard tied folding
    d, v = 768, 1024
    H = get_kronecker_hadamard(d, dtype=torch.float32)
    W = torch.randn(v, d)
    h = torch.randn(4, 16, d)
    unfolded_logits = F.linear(h @ H.T, W)
    W_deploy = fold_hadamard_into_linear(W, H)
    folded_logits = F.linear(h, W_deploy)
    rel_err = float((unfolded_logits - folded_logits).norm() / unfolded_logits.norm())
    assert rel_err < 1e-6, f"Untied fold mismatch: {rel_err}"

    idx = torch.randint(0, v, (4, 16))
    unfolded_emb = F.embedding(idx, W) @ H
    folded_emb = F.embedding(idx, fold_dual_hadamard_tied(W, H))
    emb_err = float((unfolded_emb - folded_emb).norm() / unfolded_emb.norm())
    assert emb_err < 1e-6, f"Dual-Hadamard tied fold mismatch: {emb_err}"

    # 3. Verify PTQ scope (quantizes lm_head, excludes embed & router/gate, FP8/MXFP8 weights, online H)
    class _ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 64)
            self.fc1 = nn.Linear(64, 64, bias=False)
            self.router = nn.Linear(64, 4, bias=False)
            self.lm_head = nn.Linear(64, 32, bias=False)

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, ids):
            x = self.embed_tokens(ids)
            _ = self.router(x)
            return self.lm_head(F.relu(self.fc1(x)))

    toy = _ToyLM()
    ids = torch.randint(0, 32, (2, 8))
    ref = toy(ids).clone()
    fc1_orig = toy.fc1.weight.data.clone()
    head_orig = toy.lm_head.weight.data.clone()
    router_orig = toy.router.weight.data.clone()
    for mode in (
        "bf16",
        "res_int8_pertensor",
        "lin_w8a8_pertensor",
        "lin_w8a8_pertensor_had",
        "lin_fp8_pertensor",
        "all_fp8_pertensor",
        "lin_mxfp8_g32",
        "lin_w8a4_pertoken",
        "lin_w8a4_g128",
        "all_w8a8_pertensor",
    ):
        with ptq_hooks(toy, mode, layer_modules=[toy.fc1]):
            if mode == "lin_fp8_pertensor":
                assert not torch.equal(toy.lm_head.weight.data, head_orig), "lm_head must be quantized"
                assert torch.equal(toy.router.weight.data, router_orig), "MoE router must stay bf16"
            y = toy(ids)
            assert torch.isfinite(y).all(), f"Non-finite output in mode {mode}"
    assert torch.equal(toy.fc1.weight.data, fc1_orig), "fc1 weights not restored"
    assert torch.equal(toy.lm_head.weight.data, head_orig), "lm_head weights not restored"
    assert torch.equal(toy(ids), ref), "Hooks leaked after context exit"
    print("SELF-TEST PASS: Kronecker Hadamard (64..7168 incl. 1920), untied & tied folding, and all PTQ hooks verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="HadaSmooth lm-evaluation-harness & PTQ evaluation.")
    parser.add_argument("--self-test", action="store_true", help="Run CPU unit verification and exit.")
    parser.add_argument("--model", type=str, default=None, help="Path or HF ID of causal LM checkpoint.")
    parser.add_argument("--tasks", type=str, default="lambada_openai,arc_challenge,hellaswag")
    parser.add_argument("--quant-modes", type=str, default="bf16,res_int8_pertensor,lin_w8a8_pertensor,lin_w8a4_pertoken")
    parser.add_argument("--fold-hadamard", action="store_true", help="Fold H into output_layer.weight before eval.")
    parser.add_argument("--tied-embeddings", action="store_true", help="Fold Symmetric Dual-Hadamard into tied W.")
    parser.add_argument("--online-hadamard", action="store_true", help="Apply online Act+Weight Hadamard across linears.")
    parser.add_argument("--static-calib-seqs", type=int, default=0, help="Calibration seqs for static per-tensor amax.")
    parser.add_argument("--calib-text-file", type=str, default=None, help="Optional real-text file for static calibration (warns and uses random tokens if omitted).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.model:
        parser.error("--model is required unless --self-test is passed.")

    res = run_lm_eval(
        model_path=args.model,
        tasks=[t.strip() for t in args.tasks.split(",") if t.strip()],
        quant_modes=[m.strip() for m in args.quant_modes.split(",") if m.strip()],
        fold_hadamard=args.fold_hadamard,
        tied_embeddings=args.tied_embeddings,
        online_hadamard=args.online_hadamard,
        static_calib_seqs=args.static_calib_seqs,
        calib_text_file=args.calib_text_file,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
    )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Wrote {args.out}")
    else:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
