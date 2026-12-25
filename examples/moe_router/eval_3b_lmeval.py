#!/usr/bin/env python3
"""Offline 8-task zero-shot lm-evaluation-harness runner for 3B-A0.5B Standard MoE checkpoints.

Reuses probe_3b_moe_bus_and_ptq.py's Verifier-GO EP=8 -> EP=1 torch_dist DCP loader,
exact W_deploy = W @ H_1024 folding (w3_*), exact b_fold = -W_r @ mu_corr folding (*_ema_*),
and static/dynamic INT8/INT4 PTQ hooks.

Default 8 tasks (matching 9B evaluation):
  lambada_openai, arc_challenge, arc_easy, hellaswag, winogrande, piqa, boolq, openbookqa

Includes --self-test running cleanly on CPU (CUDA_VISIBLE_DEVICES="") with a synthetic
2-layer E=4 MoE wrapped in MoE3BLM, verifying loglikelihood, loglikelihood_rolling,
and exact folded vs unfolded parity (< 1e-5 in fp32).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import probe_3b_moe_bus_and_ptq as P3B

DEFAULT_TASKS = (
    "lambada_openai,arc_challenge,arc_easy,hellaswag,"
    "winogrande,piqa,boolq,openbookqa"
)
DEFAULT_TOKENIZER = os.environ.get("LLAMA_TOKENIZER_PATH", "huggyllama/llama-7b")

MODE_SPECS: Dict[str, Tuple[Optional[str], Optional[str], bool, bool]] = {
    # mode_name: (scope, a_fmt, quant_w8, use_static)
    "bf16": (None, None, False, False),
    "res_int8_pertensor": ("residual", "int8_pertensor", False, False),
    "lin_w8a8_pertensor_dyn": ("linear", "int8_pertensor", True, False),
    "lin_w8a8_pertensor_static": ("linear", "int8_pertensor_static", True, True),
    "lin_w8a4_pertoken": ("linear", "int4_pertoken", True, False),
    "all_w8a8_pertensor": ("res_and_linear", "int8_pertensor", True, False),
}

try:
    from lm_eval.api.model import TemplateLM as _BaseTemplateLM
except Exception:
    class _BaseTemplateLM:  # type: ignore[no-redef]
        def __init__(self) -> None:
            pass


def _extract_metric_and_se(td: Dict[str, Any]) -> Tuple[float, float]:
    if "acc_norm,none" in td and td["acc_norm,none"] is not None:
        return float(td["acc_norm,none"]), float(td.get("acc_norm_stderr,none") or 0.0)
    return float(td["acc,none"]), float(td.get("acc_stderr,none") or 0.0)


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


class MoE3BLM(_BaseTemplateLM):
    """Exact in-process lm-eval 0.4.13 TemplateLM wrapper for 3B-A0.5B Standard MoE."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        batch_size: int = 8,
        max_length: int = 4096,
        device: str = "cuda",
        megatron_forward: bool = True,
    ) -> None:
        super().__init__()
        self._model = model
        self.tokenizer = tokenizer
        self._batch_size = max(1, int(batch_size))
        self._max_length = int(max_length)
        self._device = torch.device(device)
        self._megatron_forward = bool(megatron_forward)
        bos = getattr(tokenizer, "bos_token_id", None)
        eos = getattr(tokenizer, "eos_token_id", None)
        self._bos_id = int(bos) if bos is not None else 1
        self._eos_id = int(eos) if eos is not None else 2

    @property
    def eot_token_id(self) -> int:
        return self._eos_id

    @property
    def prefix_token_id(self) -> int:
        return self._bos_id

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> str:
        return str(self._device)

    def tok_encode(self, string: str, add_special_tokens: bool = False, **kwargs: Any) -> List[int]:
        return self.tokenizer.encode(string, add_special_tokens=add_special_tokens)

    def tok_decode(self, tokens: List[int], **kwargs: Any) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=False)

    def _encode_pair(self, context: str, continuation: str) -> Tuple[List[int], List[int]]:
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]
        whole_enc = self.tok_encode(context + continuation, add_special_tokens=False)
        context_enc = self.tok_encode(context, add_special_tokens=False)
        continuation_enc = whole_enc[len(context_enc):]
        if len(context_enc) == 0:
            context_enc = [self._bos_id]
        return context_enc, continuation_enc

    def _forward_logits(self, tok_b_s: torch.Tensor) -> torch.Tensor:
        if self._megatron_forward:
            pos = torch.arange(tok_b_s.shape[1], device=tok_b_s.device).unsqueeze(0).expand(tok_b_s.shape[0], -1)
            logits = self._model(tok_b_s, pos, None)
            if logits.ndim == 3 and logits.shape[0] == tok_b_s.shape[1] and logits.shape[1] == tok_b_s.shape[0]:
                return logits.transpose(0, 1)  # [B, S, V]
            return logits
        return self._model(tok_b_s)  # [B, S, V]

    @torch.no_grad()
    def _score_batch(self, items: List[Tuple[int, List[int], int]]) -> List[Tuple[int, float, bool]]:
        """Score right-padded batch causally (right-pad never contaminates prefix positions)."""
        max_in_len = max(len(toks) - 1 for _, toks, _ in items)
        B = len(items)
        inp = torch.full((B, max_in_len), self._eos_id, dtype=torch.long, device=self._device)
        for bi, (_, toks, _) in enumerate(items):
            L = len(toks) - 1
            inp[bi, :L] = torch.tensor(toks[:-1], dtype=torch.long, device=self._device)

        logits = self._forward_logits(inp).float()  # [B, max_in_len, V]
        out: List[Tuple[int, float, bool]] = []
        for bi, (orig_idx, toks, cont_len) in enumerate(items):
            L = len(toks) - 1
            start = L - cont_len
            lg = logits[bi, start:L, :]  # [cont_len, V]
            tgt = torch.tensor(toks[-cont_len:], dtype=torch.long, device=self._device)
            log_probs = F.log_softmax(lg, dim=-1)
            ll = float(log_probs.gather(1, tgt.unsqueeze(1)).squeeze(1).sum().item())
            is_greedy = bool((lg.argmax(dim=-1) == tgt).all().item())
            out.append((orig_idx, ll, is_greedy))
        return out

    def _loglikelihood_tokens(
        self,
        requests: List[Tuple[Tuple[str, str], List[int], List[int]]],
        disable_tqdm: bool = False,
    ) -> List[Tuple[float, bool]]:
        indexed: List[Tuple[int, List[int], int]] = []
        for i, (_, ctx_enc, cont_enc) in enumerate(requests):
            if not cont_enc:
                indexed.append((i, [], 0))
                continue
            full = (ctx_enc + cont_enc)[-(self._max_length + 1):]
            cont_len = min(len(cont_enc), len(full) - 1)
            if cont_len <= 0:
                indexed.append((i, [], 0))
                continue
            indexed.append((i, full, cont_len))

        results: List[Optional[Tuple[float, bool]]] = [None] * len(requests)
        valid = [it for it in indexed if it[2] > 0]
        for orig_idx, _, cont_len in indexed:
            if cont_len == 0:
                results[orig_idx] = (0.0, True)

        # Sort by sequence length to minimize right padding inside batches.
        valid.sort(key=lambda x: len(x[1]), reverse=True)
        for b0 in range(0, len(valid), self._batch_size):
            batch = valid[b0 : b0 + self._batch_size]
            for orig_idx, ll, is_greedy in self._score_batch(batch):
                results[orig_idx] = (ll, is_greedy)
        return [r if r is not None else (0.0, False) for r in results]

    def loglikelihood(self, requests: List[Any], disable_tqdm: bool = False) -> List[Tuple[float, bool]]:
        encoded = []
        for req in requests:
            ctx, cont = req.args
            ctx_enc, cont_enc = self._encode_pair(ctx, cont)
            encoded.append(((ctx, cont), ctx_enc, cont_enc))
        return self._loglikelihood_tokens(encoded, disable_tqdm=disable_tqdm)

    def loglikelihood_rolling(self, requests: List[Any], disable_tqdm: bool = False) -> List[float]:
        out: List[float] = []
        for req in requests:
            (text,) = req.args
            toks = self.tok_encode(text, add_special_tokens=False)
            if len(toks) < 2:
                out.append(0.0)
                continue
            total_ll = 0.0
            stride = self._max_length
            for start in range(0, len(toks) - 1, stride):
                chunk = toks[start : start + stride + 1]
                _, ll, _ = self._score_batch([(0, chunk, len(chunk) - 1)])[0]
                total_ll += ll
            out.append(total_ll)
        return out

    def generate_until(self, requests: List[Any], disable_tqdm: bool = False) -> List[str]:
        raise NotImplementedError("generate_until is not required for 8-task 0-shot loglikelihood evaluation.")


def _run_self_test() -> None:
    torch.manual_seed(2027)
    d, vocab = 64, 256
    model = P3B._SyntheticMoEModel(vocab=vocab, d=d, n_layers=2).eval()

    class _DummyTok:
        bos_token_id = 1
        eos_token_id = 2

        def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
            return [3 + (ord(c) % (vocab - 4)) for c in s]

        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    tok = _DummyTok()
    lm = MoE3BLM(model, tok, batch_size=2, max_length=64, device="cpu", megatron_forward=False)

    # 1. Verify loglikelihood & loglikelihood_rolling produce finite results.
    ll_reqs = [
        SimpleNamespace(args=("hello world", " test")),
        SimpleNamespace(args=("", "abc")),
        SimpleNamespace(args=("context ", "continuation")),
    ]
    ll_out = lm.loglikelihood(ll_reqs)
    assert len(ll_out) == 3
    for ll, greedy in ll_out:
        assert math.isfinite(ll) and ll <= 0.0, ll_out
        assert isinstance(greedy, bool)

    roll_reqs = [
        SimpleNamespace(args=("the quick brown fox jumps over the lazy dog",)),
        SimpleNamespace(args=("another short test sequence for rolling ll",)),
    ]
    roll_out = lm.loglikelihood_rolling(roll_reqs)
    assert len(roll_out) == 2
    assert all(math.isfinite(v) and v <= 0.0 for v in roll_out), roll_out

    # 2. Verify exact folded vs unfolded parity (< 1e-5 in fp32) for Hadamard LM head AND Router EMA bias.
    H = P3B.build_hadamard_sylvester(d, dtype=torch.float32)
    W_orig = model.output_layer.weight.detach().clone()
    W_fold = P3B.fold_lm_head_weight(W_orig, H)

    W_r = model.layers[0].router.weight.detach().clone()
    ema_mean = torch.randn(d, dtype=torch.float32) * 0.5 + 1.0
    ema_zp = torch.tensor(0.37, dtype=torch.float64)
    mu_corr, b_fold = P3B.fold_router_ema_bias(W_r, ema_mean, ema_zp)

    # Check router parity directly (< 1e-5 in fp32).
    x_r = torch.randn(16, d, dtype=torch.float32)
    r_unfold = (x_r - mu_corr.float()) @ W_r.t()
    r_fold = x_r @ W_r.t() + b_fold.float()
    router_parity_err = float((r_unfold - r_fold).abs().max().item())
    assert router_parity_err < 1e-5, f"router_parity_err={router_parity_err}"

    # Check LM head parity through MoE3BLM loglikelihood (unfolded vs folded < 1e-5 in fp32).
    orig_out = model.output_layer
    try:
        class _UnfoldedHead(nn.Module):
            def __init__(self, W: torch.Tensor, Hm: torch.Tensor):
                super().__init__()
                self.W = W
                self.H = Hm

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.linear(F.linear(x, self.H), self.W)

        model.output_layer = _UnfoldedHead(W_orig, H)
        ll_unfolded = lm.loglikelihood(ll_reqs)

        folded_head = nn.Linear(d, vocab, bias=False)
        folded_head.weight.data.copy_(W_fold)
        model.output_layer = folded_head
        ll_folded = lm.loglikelihood(ll_reqs)
    finally:
        model.output_layer = orig_out

    head_ll_err = max(abs(a[0] - b[0]) for a, b in zip(ll_unfolded, ll_folded))
    assert head_ll_err < 1e-5, f"head_ll_err={head_ll_err}"

    print(json.dumps({
        "self_test": "PASS",
        "loglikelihood": [[round(v, 5), g] for v, g in ll_out],
        "loglikelihood_rolling": [round(v, 5) for v in roll_out],
        "router_fold_max_abs_err": router_parity_err,
        "head_fold_ll_max_abs_err": head_ll_err,
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="3B-A0.5B Standard MoE 8-task 0-shot lm_eval runner")
    ap.add_argument("--self-test", action="store_true", help="Run CPU synthetic MoE3BLM + folding parity self-test.")
    ap.add_argument("--arm-dir", type=str, default=None, help="Path to runs/<arm> directory.")
    ap.add_argument("--ckpt-iter", type=int, default=9536, help="Checkpoint iteration to evaluate.")
    ap.add_argument("--modes", type=str, default="bf16,lin_w8a8_pertensor_static", help="Comma-separated PTQ modes.")
    ap.add_argument("--tasks", type=str, default=DEFAULT_TASKS, help="Comma-separated lm_eval tasks.")
    ap.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER, help="Offline HuggingFace tokenizer path.")
    ap.add_argument("--val-shard", type=str, default=P3B.VAL_SHARD_DEFAULT, help="Calibration shard for static INT8.")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size for causal right-padded scoring.")
    ap.add_argument("--limit", type=int, default=None, help="Optional example limit per task (for smoke tests).")
    ap.add_argument("--out-json", type=str, default=None, help="Output JSON path (atomic write + auto-resume).")
    args = ap.parse_args()

    if args.self_test:
        _run_self_test()
        return

    if not args.arm_dir or not args.out_json:
        ap.error("--arm-dir and --out-json are required unless --self-test is set.")

    from lm_eval import evaluator
    from lm_eval.utils import handle_non_serializable
    from transformers import AutoTokenizer

    arm_name = os.path.basename(os.path.normpath(args.arm_dir))
    spec = P3B.infer_arm_spec(arm_name)
    ckpt_dir = os.path.join(args.arm_dir, "ckpts", f"iter_{args.ckpt_iter:07d}")
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in mode_list:
        if m not in MODE_SPECS:
            raise SystemExit(f"Unknown mode {m!r}; choices={list(MODE_SPECS.keys())}")

    if os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {
            "meta": {
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "arm": arm_name,
                "ckpt_dir": ckpt_dir,
                "spec": spec,
                "tasks": task_list,
                "tokenizer": args.tokenizer,
                "limit": args.limit,
            },
            "modes": {},
        }

    todo_modes = [m for m in mode_list if m not in payload["modes"]]
    if not todo_modes:
        P3B.log(f"All modes already completed in {args.out_json}; nothing to do.")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    sd = P3B._dcp_load_ram(ckpt_dir)
    vocab_size = int(sd["output_layer.weight"].shape[0])
    model = P3B._build_megatron_3b_ep1(spec, vocab_size=vocab_size, seq_len=P3B.DEFAULT_SEQ_LEN)
    _, router_fold_biases, router_fold_check = P3B._load_sd_and_fold(model, sd, spec)
    restore_gating = P3B._attach_router_bias_hooks(model, spec, router_fold_biases)
    payload["meta"]["router_fold_check"] = router_fold_check
    del sd
    gc.collect()
    torch.cuda.empty_cache()

    lm_wrapper = MoE3BLM(
        model,
        tokenizer,
        batch_size=args.batch_size,
        max_length=P3B.DEFAULT_SEQ_LEN,
        device="cuda",
        megatron_forward=True,
    )

    try:
        for mode in todo_modes:
            scope, a_fmt, quant_w, use_static = MODE_SPECS[mode]
            t0 = time.time()
            static_sc = None
            if use_static:
                calib_np = P3B._load_val_sequences(args.val_shard, num_seqs=4, seq_len=P3B.DEFAULT_SEQ_LEN)
                calib_seqs = [torch.from_numpy(r).unsqueeze(0).cuda() for r in calib_np]
                static_sc = P3B._calibrate_static_scales(model, calib_seqs, scope)
            backups = P3B._quant_weights_w8_perchan(model) if quant_w else {}
            hooks = P3B._attach_ptq_hooks(model, scope, a_fmt, static_scales=static_sc) if (scope and a_fmt) else []
            try:
                ev = evaluator.simple_evaluate(
                    model=lm_wrapper,
                    tasks=task_list,
                    num_fewshot=0,
                    limit=args.limit,
                    bootstrap_iters=1000,
                    log_samples=False,
                )
            finally:
                for hk in hooks:
                    hk.remove()
                P3B._restore_weights(model, backups)

            clean_scores = {
                tn: {k: v for k, v in td.items() if isinstance(v, (int, float, str))}
                for tn, td in ev["results"].items()
            }
            accs, ses = [], []
            for tn in task_list:
                if tn in clean_scores:
                    a, se = _extract_metric_and_se(clean_scores[tn])
                    accs.append(a)
                    ses.append(se)
            mean_acc = float(sum(accs) / len(accs)) if accs else 0.0
            mean_se = float(math.sqrt(sum(s * s for s in ses)) / len(ses)) if ses else 0.0

            payload["modes"][mode] = {
                "mean_acc": mean_acc,
                "mean_se": mean_se,
                "scores": clean_scores,
                "elapsed_s": round(time.time() - t0, 1),
            }
            payload["meta"]["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _atomic_write_json(args.out_json, json.loads(json.dumps(payload, default=handle_non_serializable)))
            P3B.log(f"[{arm_name} | {mode}] mean={mean_acc*100:.2f}% +/- {mean_se*100:.2f}% ({time.time()-t0:.1f}s)")
    finally:
        P3B._restore_router_gating(restore_gating)
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
