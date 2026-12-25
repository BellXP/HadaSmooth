#!/usr/bin/env python3
"""9B 16k Equal-47-Op Tier-B (fc2_online_H) & Tier-A+B (SQ_fc2_online_H) + 8-task lm_eval.

NEVER modifies existing lmeval_9b_16k_{part1,part2,v6_supp}*.json (reads OLD_3 scores read-only).
Writes solely to the configured output JSON (default ./data/lmeval_9b_16k.json) with atomic
.tmp replace after every (variant, qmode) and auto-resume support.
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
from typing import Dict, List, Optional, Tuple

# Ensure online-capable cache resolution BEFORE importing lm_eval / run_9b_lmeval.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
if "MASTER_PORT" not in os.environ:
    _s = socket.socket()
    _s.bind(("127.0.0.1", 0))
    os.environ["MASTER_PORT"] = str(_s.getsockname()[1])
    _s.close()

REPO = os.environ.get(
    "MEGATRON_ARCHIVE_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")),
)
PROBE_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if PROBE_DIR not in sys.path:
    sys.path.insert(0, PROBE_DIR)

import torch
from transformers import PreTrainedTokenizerFast
from lm_eval import evaluator, tasks as lm_tasks
from lm_eval.utils import handle_non_serializable

# Note: run_9b_lmeval.py sets HF_*_OFFLINE="1" on import; restore to "0" immediately after.
import run_9b_lmeval as R9L
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from run_9b_lmeval import Incohere9BLM, TOKENIZER_PATH
from run_9b_ptq_eval import ARMS, HIDDEN, build_base_model, load_dist_weights_ram, log
from run_9b_ptq_v6_supp import (
    CALIB_SHARDS,
    apply_online_h_weights,
    apply_smoothquant_folded,
    attach_v6_hooks,
    build_h_map,
    build_pack_windows,
    calibrate_static_amax,
    collect_linear_modules,
    compute_window_kl,
    load_sd_into_model_flex,
    quantize_linear_weights_unfused_backup,
    restore_weights_unfused,
    unfuse_te_layernorm_linear,
)

OLD_3 = ["lambada_openai", "arc_challenge", "hellaswag"]
NEW_5 = ["arc_easy", "winogrande", "piqa", "boolq", "openbookqa"]
ALL_8 = OLD_3 + NEW_5

OUT_JSON = os.path.join(PROBE_DIR, "lmeval_9b_16k.json")
PRIOR_JSONS = [
    os.path.join(PROBE_DIR, "lmeval_9b_16k_part1.json"),
    os.path.join(PROBE_DIR, "lmeval_9b_16k_part2.json"),
    os.path.join(PROBE_DIR, "lmeval_9b_16k_v6_supp.json"),
]

MODE_SPECS: Dict[str, Tuple[Optional[str], Optional[str], Optional[str]]] = {
    "bf16": (None, None, None),
    "res_int8_pertensor_dyn": ("residual", "int8_pertensor_dyn", None),
    "lin_w8a8_pertensor_dyn": ("linear", "int8_pertensor_dyn", "w8_perchan"),
    "lin_w8a8_pertensor_static": ("linear", "int8_pertensor_static", "w8_perchan"),
    "lin_w8a4_pertoken": ("linear", "int4_pertoken", "w8_perchan"),
}

# Exact execution matrix per Spec §1.3, grouped by arm_name so each 9B ckpt loads ONCE.
GROUP1_NEW5: List[Tuple[str, str, List[str]]] = [
    ("baseline_16k", "plain", ["bf16", "res_int8_pertensor_dyn", "lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("baseline_16k", "SQ_folded", ["lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("baseline_16k", "full_online_H", ["lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("hadasmooth_16k", "folded", ["bf16", "res_int8_pertensor_dyn", "lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("hadasmooth_16k", "SQ_folded", ["lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("hadasmooth_16k", "fc2_online_H", ["lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("freeze_hadasmooth_16k", "folded", ["bf16", "res_int8_pertensor_dyn", "lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("freeze_hadasmooth_16k", "SQ_folded", ["lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("freeze_16k", "plain", ["bf16", "lin_w8a8_pertensor_dyn"]),
    ("detached_16k", "plain", ["bf16", "lin_w8a8_pertensor_dyn"]),
]

GROUP2_ALL8: List[Tuple[str, str, List[str]]] = [
    ("baseline_16k", "fc2_online_H", ["lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("baseline_16k", "SQ_fc2_online_H", ["lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
    ("hadasmooth_16k", "SQ_fc2_online_H", ["lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]),
]


def _extract_metric_and_se(td: dict) -> Tuple[float, float]:
    if "acc_norm,none" in td and td["acc_norm,none"] is not None:
        return float(td["acc_norm,none"]), float(td.get("acc_norm_stderr,none") or 0.0)
    return float(td["acc,none"]), float(td.get("acc_stderr,none") or 0.0)


def _load_prior_old3() -> Dict[str, Dict[str, dict]]:
    """Read-only harvest of OLD_3 scores from existing lmeval_9b_16k_*.json files."""
    prior: Dict[str, Dict[str, dict]] = {}
    arm_to_vkey = {
        "baseline_16k": "baseline_16k__plain",
        "freeze_16k": "freeze_16k__plain",
        "detached_16k": "detached_16k__plain",
        "hadasmooth_16k": "hadasmooth_16k__folded",
        "freeze_hadasmooth_16k": "freeze_hadasmooth_16k__folded",
    }
    qm_alias = {
        "res_int8_pertensor": "res_int8_pertensor_dyn",
        "lin_w8a8_pertensor": "lin_w8a8_pertensor_dyn",
    }
    for p in PRIOR_JSONS:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        # Schema A: part1/part2 -> d["arms"][arm][qmode]["scores"]
        arms_dict = d.get("arms") or {}
        for arm_name, qdict in arms_dict.items():
            if not isinstance(qdict, dict):
                continue
            vkey = arm_to_vkey.get(arm_name, f"{arm_name}__plain")
            for qm, entry in qdict.items():
                if not isinstance(entry, dict) or "scores" not in entry:
                    continue
                prior.setdefault(vkey, {})[qm_alias.get(qm, qm)] = entry["scores"]
        # Schema B: v6_supp -> d["variants"][vkey][qmode]["scores"]
        variants = d.get("variants") or {}
        for vkey, qdict in variants.items():
            if not isinstance(qdict, dict):
                continue
            for qm, entry in qdict.items():
                if not isinstance(entry, dict) or "scores" not in entry:
                    continue
                prior.setdefault(vkey, {})[qm_alias.get(qm, qm)] = entry["scores"]
    return prior


def _compute_unified_8task(new_evals: dict, prior_old3: dict) -> dict:
    unified: Dict[str, dict] = {}
    for vkey, qdict in new_evals.items():
        for qm, entry in qdict.items():
            merged: Dict[str, dict] = {}
            old_sc = prior_old3.get(vkey, {}).get(qm, {})
            new_sc = entry.get("scores", {})
            for t in ALL_8:
                if t in new_sc:
                    merged[t] = new_sc[t]
                elif t in old_sc:
                    merged[t] = old_sc[t]
            if all(t in merged for t in ALL_8):
                accs = []
                ses = []
                ok = True
                for t in ALL_8:
                    try:
                        a, se = _extract_metric_and_se(merged[t])
                        if not (math.isfinite(a) and math.isfinite(se)):
                            ok = False
                        accs.append(a)
                        ses.append(se)
                    except Exception:
                        ok = False
                if ok:
                    mean8 = sum(accs) / 8.0
                    se8 = math.sqrt(sum(s * s for s in ses)) / 8.0
                    unified.setdefault(vkey, {})[qm] = {
                        "mean_8task": mean8,
                        "se_8task": se8,
                        "tasks": {t: _extract_metric_and_se(merged[t])[0] for t in ALL_8},
                        "stderrs": {t: _extract_metric_and_se(merged[t])[1] for t in ALL_8},
                    }
    return unified


def _atomic_save(path: str, payload: dict) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=handle_non_serializable)
        f.write("\n")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=OUT_JSON)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-warmup-check", action="store_true")
    parser.add_argument("--only-group2", action="store_true")
    parser.add_argument("--only-group1", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    if not args.skip_warmup_check:
        log("Pre-flight warm-cache check for ALL_8 lm_eval tasks ...")
        td = lm_tasks.get_task_dict(ALL_8)
        assert sorted(td.keys()) == sorted(ALL_8), f"Missing tasks: {set(ALL_8) - set(td.keys())}"
        log(f"Pre-flight OK: {sorted(td.keys())}")

    prior_old3 = _load_prior_old3()
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {
            "meta": {
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "old_3": OLD_3,
                "new_5": NEW_5,
                "all_8": ALL_8,
                "calib_shards": CALIB_SHARDS,
                "tokenizer": TOKENIZER_PATH,
                "limit": args.limit,
            },
            "invariance_checks": {},
            "new_evaluations": {},
            "unified_8task": {},
        }

    # Build unified plan grouped by arm_name
    plan: List[Tuple[str, str, List[str], List[str]]] = []
    if not args.only_group2:
        for arm_name, variant, qms in GROUP1_NEW5:
            plan.append((arm_name, variant, qms, NEW_5))
    if not args.only_group1:
        for arm_name, variant, qms in GROUP2_ALL8:
            plan.append((arm_name, variant, qms, ALL_8))

    # Group by arm_name to load each 9B torch_dist checkpoint ONCE
    arm_order = []
    for arm_name, _, _, _ in plan:
        if arm_name not in arm_order:
            arm_order.append(arm_name)
    plan.sort(key=lambda x: arm_order.index(x[0]))

    tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER_PATH, local_files_only=True)
    model = build_base_model()
    unfused_prefixes = unfuse_te_layernorm_linear(model)
    linear_mods = collect_linear_modules(model)
    fc2_count = sum(1 for _, _, _, is_fc2 in linear_mods if is_fc2)
    assert fc2_count == 47, f"Expected 47 fc2 modules, got {fc2_count}"
    H_map = build_h_map()
    calib_windows, n_calib = build_pack_windows(CALIB_SHARDS, seqs_per_shard=2, window=4)
    lm_wrapper = Incohere9BLM(model, tokenizer, max_pack_tokens=8192, max_length=4096)

    cached_arm: Optional[str] = None
    cached_sd = None

    for arm_name, variant, q_modes, task_list in plan:
        vkey = f"{arm_name}__{variant}"
        existing_var = results["new_evaluations"].get(vkey, {})
        todo_qms = [qm for qm in q_modes if qm not in existing_var]
        if not todo_qms:
            log(f"SKIP completed {vkey} ({q_modes})")
            continue

        spec = ARMS[arm_name]
        if cached_arm != arm_name:
            del cached_sd
            gc.collect()
            cached_sd = load_dist_weights_ram(spec["ckpt_dir"])
            cached_arm = arm_name

        log(f"=== 9B LMEVAL {vkey} (tasks={len(task_list)}, qmodes={todo_qms}) ===")
        fold_H = H_map[HIDDEN] if spec["hadamard"] else None
        load_sd_into_model_flex(model, cached_sd, unfused_prefixes=unfused_prefixes, fold_H=fold_H)

        h_scope: Optional[str] = None
        if variant == "SQ_folded":
            apply_smoothquant_folded(model, calib_windows)
        elif variant in ("fc2_online_H", "full_online_H"):
            h_scope = variant
            apply_online_h_weights(model, linear_mods, H_map, h_scope)
        elif variant == "SQ_fc2_online_H":
            # Exact Tier A+B composition order (Spec §1.2):
            _, _, ref_chunks = compute_window_kl(model, calib_windows[0], None)
            apply_smoothquant_folded(model, calib_windows)
            h_scope = "fc2_online_H"
            apply_online_h_weights(model, linear_mods, H_map, h_scope)
            inv_hooks = attach_v6_hooks(model, linear_mods, None, None, H_map=H_map, h_scope=h_scope)
            try:
                kl_val, max_abs_diff, _ = compute_window_kl(model, calib_windows[0], ref_chunks)
            finally:
                for hk in inv_hooks:
                    hk.remove()
            kl_thresh = 5e-3 if "SQ" in vkey else 1e-4
            max_abs_thresh = 5.0 if "SQ" in vkey else 5e-2
            results["invariance_checks"][vkey] = {
                "kl": kl_val,
                "max_abs_logit_diff": max_abs_diff,
                "kl_thresh": kl_thresh,
                "max_abs_thresh": max_abs_thresh,
                "passed": bool(kl_val < kl_thresh and max_abs_diff < max_abs_thresh),
            }
            log(f"  [BF16 invariance {vkey}] kl={kl_val:.3e} (<{kl_thresh:.1e}) max_abs={max_abs_diff:.3e} (<{max_abs_thresh:.1e})")
            assert kl_val < kl_thresh, f"{vkey} invariance KL failed: {kl_val:.3e} >= {kl_thresh:.1e}"
            assert max_abs_diff < max_abs_thresh, f"{vkey} invariance max_abs failed: {max_abs_diff:.3e} >= {max_abs_thresh:.1e}"

        static_amax = None
        if any("static" in qm for qm in todo_qms):
            static_amax = calibrate_static_amax(model, linear_mods, calib_windows, H_map=H_map, h_scope=h_scope)

        var_res = results["new_evaluations"].setdefault(vkey, {})
        for qm in todo_qms:
            scope, a_fmt, w_fmt = MODE_SPECS[qm]
            t_m = time.time()
            backups = quantize_linear_weights_unfused_backup(model, w_fmt) if w_fmt is not None else {}
            hooks = attach_v6_hooks(
                model, linear_mods, scope, a_fmt,
                static_amax=static_amax, H_map=H_map, h_scope=h_scope,
            )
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
                restore_weights_unfused(model, backups)

            clean_scores = {
                tn: {k: v for k, v in td.items() if isinstance(v, (int, float, str))}
                for tn, td in ev["results"].items()
            }
            var_res[qm] = {
                "tasks": task_list,
                "scores": clean_scores,
                "elapsed_s": round(time.time() - t_m, 1),
            }
            brief = " | ".join(
                f"{tn}={_extract_metric_and_se(d)[0]*100:.2f}%" for tn, d in clean_scores.items()
            )
            log(f"  [{vkey} | {qm}] {brief} ({time.time()-t_m:.1f}s)")

            results["unified_8task"] = _compute_unified_8task(results["new_evaluations"], prior_old3)
            results["meta"]["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            results["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
            _atomic_save(args.out, results)

    log(f"ALL 9B LMEVAL EVALUATIONS COMPLETE -> {args.out} ({time.time()-t_all:.1f}s)")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
