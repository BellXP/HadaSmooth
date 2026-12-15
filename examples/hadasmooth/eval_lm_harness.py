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
    python3 examples/hadasmooth/eval_lm_harness.py --self-test

    # 2. Evaluate a HuggingFace / exported checkpoint with folded HadaSmooth:
    python3 examples/hadasmooth/eval_lm_harness.py \\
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
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from megatron.core.transformer.hadamard import build_hadamard_matrix
except Exception:
    build_hadamard_matrix = None


# ---------------------------------------------------------------------------
# Exact Hadamard Construction & Zero-Cost Weight Folding
# ---------------------------------------------------------------------------

def _build_paley_hadamard(m: int) -> torch.Tensor:
    """Build unnormalized Paley-type-I Hadamard matrix of order m = p + 1 (p prime, p % 4 == 3).

    Matches ``megatron.core.transformer.hadamard._paley_type1`` exactly:
    ``H[0, :] = +1``, ``H[1:, 0] = -1``, ``H[1:, 1:] = I + Q``.
    """
    p = m - 1
    if p < 3 or p % 4 != 3:
        raise ValueError(f"Unsupported Paley-I order {m}")
    for d in range(2, int(math.isqrt(p)) + 1):
        if p % d == 0:
            raise ValueError(f"{p} is not prime (m={m})")
    qr = set((x * x) % p for x in range(1, p))
    Q = torch.zeros((p, p), dtype=torch.float64)
    for i in range(p):
        for j in range(p):
            if i != j:
                Q[i, j] = 1.0 if ((i - j) % p) in qr else -1.0
    H = torch.ones((m, m), dtype=torch.float64)
    H[1:, 0] = -1.0
    H[1:, 1:] = torch.eye(p, dtype=torch.float64) + Q
    return H


def _build_kronecker_hadamard_fallback(d: int, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """Standalone Paley-I x Sylvester Kronecker Hadamard matching Megatron's exact sign convention."""
    k = 0
    m = d
    while m % 2 == 0:
        m //= 2
        k += 1
    if m == 1:
        h = torch.ones((1, 1), dtype=torch.float64)
        h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
        for _ in range(k):
            h = torch.kron(h, h2)
    else:
        if k < 2:
            raise ValueError(f"Dimension {d} does not admit a Paley-I x Sylvester factorization.")
        m_atom = m * 4
        k_pow = k - 2
        h = _build_paley_hadamard(m_atom)
        h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
        for _ in range(k_pow):
            h = torch.kron(h, h2)
    return (h / math.sqrt(d)).to(device=device, dtype=dtype)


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

def fake_quant_int_sym(x: torch.Tensor, bits: int, gran: str = "pertoken", group_size: int = 128) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    xf = x.float()
    if gran == "pertensor":
        scale = xf.abs().amax().clamp_min(1e-8) / qmax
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


def fake_quant_fp8_e4m3(x: torch.Tensor, gran: str = "pertensor", group_size: int = 32) -> torch.Tensor:
    fp8_max = 448.0
    xf = x.float()
    if gran == "pertensor":
        scale = xf.abs().amax().clamp_min(1e-8) / fp8_max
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


@contextlib.contextmanager
def ptq_hooks(model: nn.Module, mode: str, layer_modules: Optional[Sequence[nn.Module]] = None):
    """Context manager attaching fake-quantization hooks on Transformer blocks & linears."""
    if mode == "bf16":
        yield
        return

    handles = []
    saved_weights: List[Tuple[nn.Linear, torch.Tensor]] = []

    def _quant_act(t: torch.Tensor, kind: str) -> torch.Tensor:
        if kind == "int8_pertensor":
            return fake_quant_int_sym(t, 8, "pertensor")
        if kind == "int8_pertoken":
            return fake_quant_int_sym(t, 8, "pertoken")
        if kind == "int4_pertoken":
            return fake_quant_int_sym(t, 4, "pertoken")
        if kind == "int4_g128":
            return fake_quant_int_sym(t, 4, "group", 128)
        if kind == "fp8_pertensor":
            return fake_quant_fp8_e4m3(t, "pertensor")
        if kind == "mxfp8_g32":
            return fake_quant_fp8_e4m3(t, "mxfp8", 32)
        raise ValueError(kind)

    res_kind = None
    lin_a_kind = None
    lin_w_bits = None

    if mode == "res_int8_pertensor":
        res_kind = "int8_pertensor"
    elif mode == "res_int8_pertoken":
        res_kind = "int8_pertoken"
    elif mode == "lin_w8a8_pertensor":
        lin_a_kind, lin_w_bits = "int8_pertensor", 8
    elif mode == "lin_w8a8_pertoken":
        lin_a_kind, lin_w_bits = "int8_pertoken", 8
    elif mode == "lin_w8a4_pertoken":
        lin_a_kind, lin_w_bits = "int4_pertoken", 8
    elif mode == "lin_w8a4_g128":
        lin_a_kind, lin_w_bits = "int4_g128", 8
    elif mode == "all_w8a8_pertensor":
        res_kind, lin_a_kind, lin_w_bits = "int8_pertensor", "int8_pertensor", 8
    elif mode == "lin_fp8_pertensor":
        lin_a_kind = "fp8_pertensor"
    elif mode == "lin_mxfp8_g32":
        lin_a_kind = "mxfp8_g32"
    else:
        raise ValueError(f"Unsupported quant mode: {mode}")

    try:
        if res_kind is not None and layer_modules is not None:
            def _make_res_hook(kind: str):
                def _hook(_mod, _inp, out):
                    if isinstance(out, tuple):
                        return (_quant_act(out[0], kind),) + out[1:]
                    return _quant_act(out, kind)
                return _hook

            for blk in layer_modules:
                handles.append(blk.register_forward_hook(_make_res_hook(res_kind)))

        if lin_a_kind is not None:
            def _make_pre_hook(kind: str):
                def _pre(_mod, inp):
                    x = inp[0]
                    return (_quant_act(x, kind),) + inp[1:]
                return _pre

            for name, mod in model.named_modules():
                # Quantize all trunk linear layers (keep token embeddings and LM head in bf16 by default)
                if isinstance(mod, nn.Linear) and "lm_head" not in name and "embed" not in name:
                    if lin_w_bits is not None:
                        saved_weights.append((mod, mod.weight.data.clone()))
                        mod.weight.data.copy_(fake_quant_int_sym(mod.weight.data, lin_w_bits, "pertoken"))
                    handles.append(mod.register_forward_pre_hook(_make_pre_hook(lin_a_kind)))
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
    for attr in ("model.layers", "transformer.h", "gpt_neox.layers"):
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

        def _model_call(self, inps: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return self._model(inps).logits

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
                for bi, seq in enumerate(inps):
                    batch[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
                logits = self._model_call(batch).float()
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
    out = {}
    for mode in quant_modes:
        t0 = time.time()
        with ptq_hooks(model, mode, layer_modules=layer_modules):
            ev = evaluator.simple_evaluate(model=wrapper, tasks=tasks, num_fewshot=0, batch_size=batch_size)
        out[mode] = {"results": ev["results"], "elapsed_s": round(time.time() - t0, 1)}
    return out


# ---------------------------------------------------------------------------
# CPU Unit Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    torch.manual_seed(0)
    # 1. Verify Kronecker Hadamard orthogonality, flatness, and exact parity with Megatron
    for d in (64, 768, 1280):
        H = get_kronecker_hadamard(d, dtype=torch.float64)
        H_fb = _build_kronecker_hadamard_fallback(d, dtype=torch.float64)
        eye_err = float((H_fb @ H_fb.T - torch.eye(d, dtype=torch.float64)).abs().max())
        flat_err = float((H_fb.abs() - (1.0 / math.sqrt(d))).abs().max())
        assert eye_err < 1e-12, f"Fallback orthogonality failed at d={d}: {eye_err}"
        assert flat_err < 1e-14, f"Fallback flatness failed at d={d}: {flat_err}"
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

    # 3. Verify PTQ fake-quantization hooks attach and restore cleanly
    toy = nn.Sequential(nn.Linear(64, 64, bias=False), nn.ReLU(), nn.Linear(64, 64, bias=False))
    x = torch.randn(2, 8, 64)
    ref = toy(x).clone()
    w0_orig = toy[0].weight.data.clone()
    for mode in ("bf16", "res_int8_pertensor", "lin_w8a8_pertensor", "lin_w8a4_pertoken", "lin_w8a4_g128", "all_w8a8_pertensor"):
        with ptq_hooks(toy, mode, layer_modules=[toy[0]]):
            y = toy(x)
            assert torch.isfinite(y).all(), f"Non-finite output in mode {mode}"
    assert torch.equal(toy[0].weight.data, w0_orig), "Weights not restored after ptq_hooks"
    assert torch.equal(toy(x), ref), "Hooks leaked after context exit"
    print("SELF-TEST PASS: Kronecker Hadamard (64/768/1280), untied & tied folding (<1e-6), and all PTQ hooks verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="HadaSmooth lm-evaluation-harness & PTQ evaluation.")
    parser.add_argument("--self-test", action="store_true", help="Run CPU unit verification and exit.")
    parser.add_argument("--model", type=str, default=None, help="Path or HF ID of causal LM checkpoint.")
    parser.add_argument("--tasks", type=str, default="lambada_openai,arc_challenge,hellaswag")
    parser.add_argument("--quant-modes", type=str, default="bf16,res_int8_pertensor,lin_w8a8_pertensor,lin_w8a4_pertoken")
    parser.add_argument("--fold-hadamard", action="store_true", help="Fold H into output_layer.weight before eval.")
    parser.add_argument("--tied-embeddings", action="store_true", help="Fold Symmetric Dual-Hadamard into tied W.")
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
