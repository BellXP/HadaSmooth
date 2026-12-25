#!/usr/bin/env python3
"""Thin isolated launcher for 3B MoE Router Token-Mean Centering.

Imports the Megatron-LM tree strictly read-only via sys.path.insert(0, ...).
Defaults to the repository root unless MEGATRON_ARCHIVE_PATH is set.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import re
import shutil
import socket
import sys
import sysconfig
import time
from functools import partial
from typing import Optional

ARCHIVE_ROOT = os.environ.get("MEGATRON_ARCHIVE_PATH", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
THIS_DIR = os.path.dirname(os.path.abspath(__file__))

if ARCHIVE_ROOT not in sys.path:
    sys.path.insert(0, ARCHIVE_ROOT)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)


def _preload_helpers_cpp_py312() -> None:
    """Preload a clean Python-3.12-compiled helpers_cpp.so from moe_router/
    when placed in helpers_cpp_py312/ (useful if the host Megatron tree lacks a
    matching Python 3.12 extension binary)."""
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    cand = os.path.join(THIS_DIR, "helpers_cpp_py312", f"helpers_cpp{suffix}")
    if os.path.isfile(cand):
        spec = importlib.util.spec_from_file_location("megatron.core.datasets.helpers_cpp", cand)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules["megatron.core.datasets.helpers_cpp"] = mod


_preload_helpers_cpp_py312()

# Patch Megatron classes & functions in-memory BEFORE pretrain_gpt imports/uses them.
import router_centering as RC  # noqa: E402

RC.patch_megatron_for_router_centering()

# Import standard Megatron pretrain_gpt entry helpers strictly read-only.
import pretrain_gpt as PG  # noqa: E402
from megatron.core.enums import ModelType  # noqa: E402
from megatron.training import get_args, inprocess_restart, pretrain, set_startup_timestamps  # noqa: E402
import megatron.training.training as megatron_training  # noqa: E402

_PROGRAM_START_TIME = time.time()
_ORIGINAL_SETUP_MODEL_AND_OPTIM = megatron_training.setup_model_and_optimizer
_ORIGINAL_SAVE_CHECKPOINT = megatron_training.save_checkpoint


def add_moe_router_ext_args(parser):
    group = parser.add_argument_group(title="moe_router_ext")
    group.add_argument(
        "--moe-router-centering-mode",
        type=str,
        default="baseline",
        choices=list(RC.CENTERING_MODES),
        help="Router token-mean centering mode.",
    )
    group.add_argument(
        "--moe-router-telemetry-interval",
        type=int,
        default=50,
        help="Step interval for router telemetry JSONL logging.",
    )
    group.add_argument(
        "--moe-router-telemetry-dir",
        type=str,
        default=None,
        help="Directory for router_telemetry.jsonl and summary.json (defaults to --save).",
    )
    group.add_argument(
        "--moe-router-max-keep-ckpts",
        type=int,
        default=0,
        help="If >0, retain only the latest N iter_* checkpoints plus final train_iters.",
    )
    return parser


def _prune_old_checkpoints(save_dir: Optional[str], max_keep: int, train_iters: int) -> None:
    if not save_dir or max_keep <= 0:
        return
    if not RC._is_rank0():
        return
    if not os.path.isdir(save_dir):
        return
    iter_dirs = []
    for name in os.listdir(save_dir):
        m = re.fullmatch(r"iter_(\d+)", name)
        if m:
            iter_dirs.append((int(m.group(1)), os.path.join(save_dir, name)))
    iter_dirs.sort(key=lambda x: x[0])
    # Never delete final train_iters or the latest max_keep dirs.
    keep_set = {path for _, path in iter_dirs[-max_keep:]}
    for it, path in iter_dirs:
        if it == int(train_iters):
            keep_set.add(path)
    for it, path in iter_dirs:
        if path not in keep_set:
            try:
                shutil.rmtree(path)
            except OSError:
                pass


def _sync_runtime_from_args() -> None:
    args = get_args()
    t_dir = args.moe_router_telemetry_dir or args.save
    RC.set_router_centering_config(
        centering_mode=args.moe_router_centering_mode,
        telemetry_interval=args.moe_router_telemetry_interval,
        telemetry_dir=t_dir,
        tokens_per_step=int(args.global_batch_size) * int(args.seq_length),
    )


def _wrapped_setup_model_and_optimizer(*args, **kwargs):
    _sync_runtime_from_args()
    m_args = get_args()
    RC._RUNTIME_CFG["save_dir"] = m_args.save
    RC._RUNTIME_CFG["train_iters"] = int(m_args.train_iters)
    model, optimizer, opt_param_scheduler = _ORIGINAL_SETUP_MODEL_AND_OPTIM(*args, **kwargs)

    # Sync step_counter with resumed iteration (if loading from checkpoint).
    start_iter = int(getattr(m_args, "iteration", 0) or 0)
    RC._RUNTIME_CFG["step_counter"] = start_iter

    # Reset stale rerun_state_machine state if a checkpoint was saved mid-rerun
    # (saved_state is None after fresh restart, which crashes _restore_state()).
    try:
        from megatron.core.rerun_state_machine import RerunState, get_rerun_state_machine

        rsm = get_rerun_state_machine()
        if rsm is not None and rsm.saved_state is None and rsm.state != RerunState.NOT_RUNNING_YET:
            if RC._is_rank0():
                print(
                    f"[moe_router_ext] Resetting stale rerun_state_machine state {rsm.state} "
                    f"-> NOT_RUNNING_YET (saved_state is None at iter={start_iter})",
                    flush=True,
                )
            rsm.state = RerunState.NOT_RUNNING_YET
            for attr in ("rerun_requested", "continue_requested", "checkpoint_requested", "restart_again_requested"):
                if hasattr(rsm, attr):
                    setattr(rsm, attr, False)
    except Exception:
        pass
    next_step = start_iter + 1
    t_int = int(m_args.moe_router_telemetry_interval)
    RC._RUNTIME_CFG["collect_logits_stats"] = RC._should_log_step(next_step, t_int)

    # Verify parameter count and Guard D (all router.weight in AdamW, NOT Muon).
    routers = RC.collect_routers(model)
    total_params = sum(p.numel() for chunk in model for p in chunk.parameters())
    guard_d = RC.assert_routers_in_adamw(model, optimizer)

    # Verify ema_centered buffers preserved right after Float16Module wrap.
    for r in routers:
        if r.centering_mode == "ema_centered":
            assert r.ema_mean.dtype == __import__("torch").float32, (
                f"ema_mean downcasted to {r.ema_mean.dtype}!"
            )
            assert r.ema_zero_prod.dtype == __import__("torch").float64, (
                f"ema_zero_prod downcasted to {r.ema_zero_prod.dtype}!"
            )
            assert r.ema_step.dtype == __import__("torch").int64, (
                f"ema_step downcasted to {r.ema_step.dtype}!"
            )

    if RC._is_rank0():
        meta = {
            "centering_mode": m_args.moe_router_centering_mode,
            "num_routers": len(routers),
            "total_params_local_rank": total_params,
            "start_iteration": start_iter,
            "train_iters": int(m_args.train_iters),
            "seq_length": int(m_args.seq_length),
            "global_batch_size": int(m_args.global_batch_size),
            "micro_batch_size": int(m_args.micro_batch_size),
            "moe_router_score_function": m_args.moe_router_score_function,
            "moe_router_load_balancing_type": m_args.moe_router_load_balancing_type,
            "moe_aux_loss_coeff": m_args.moe_aux_loss_coeff,
            "moe_router_enable_expert_bias": bool(m_args.moe_router_enable_expert_bias),
            "muon_excluded_param_name_patterns": m_args.muon_excluded_param_name_patterns,
            "guard_d": guard_d,
            "ema_step_on_start": [
                int(r.ema_step.item()) if r.ema_step is not None else 0 for r in routers
            ],
        }
        print(f"[moe_router_ext startup] {json.dumps(meta)}", flush=True)
        t_dir = m_args.moe_router_telemetry_dir or m_args.save
        if t_dir:
            os.makedirs(t_dir, exist_ok=True)
            with open(os.path.join(t_dir, "run_meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
                f.write("\n")

    return model, optimizer, opt_param_scheduler


def _wrapped_save_checkpoint(*args, **kwargs):
    res = _ORIGINAL_SAVE_CHECKPOINT(*args, **kwargs)
    try:
        m_args = get_args()
        max_keep = int(getattr(m_args, "moe_router_max_keep_ckpts", 0) or 0)
        if max_keep > 0:
            _prune_old_checkpoints(m_args.save, max_keep, int(m_args.train_iters))
    except Exception:
        pass
    return res


def _install_training_wrappers() -> None:
    megatron_training.setup_model_and_optimizer = _wrapped_setup_model_and_optimizer
    megatron_training.save_checkpoint = _wrapped_save_checkpoint

    import torch
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    if not getattr(DistributedOptimizer._set_main_param_and_optimizer_states, "_no_grad_wrapped", False):
        _orig_set_main = DistributedOptimizer._set_main_param_and_optimizer_states

        def _no_grad_set_main_param_and_optimizer_states(self, model_param, tensors):
            # Guard against RuntimeError when dst_tensors['param'] is a view of a leaf
            # fp32 nn.Parameter with requires_grad=True (e.g. router.bias on resume).
            with torch.no_grad():
                return _orig_set_main(self, model_param, tensors)

        _no_grad_set_main_param_and_optimizer_states._no_grad_wrapped = True
        DistributedOptimizer._set_main_param_and_optimizer_states = _no_grad_set_main_param_and_optimizer_states


_DIST_ENV_EXACT = {
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "GROUP_WORLD_SIZE",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "ROLE_NAME",
    "MASTER_ADDR",
    "MASTER_PORT",
    "NCCL_COMM_ID",
}
_DIST_ENV_PREFIXES = ("TORCHELASTIC_", "TORCH_ELASTIC_", "RDZV_")


def _write_json_atomic(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _read_latest_ckpt_iter(ckpt_dir: Optional[str]) -> int:
    if not ckpt_dir:
        return 0
    tracker = os.path.join(ckpt_dir, "latest_checkpointed_iteration.txt")
    if not os.path.isfile(tracker):
        return 0
    try:
        with open(tracker, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return int(txt) if txt.isdigit() else 0
    except OSError:
        return 0


def _scrub_distributed_env(env: dict) -> dict:
    clean_env = {
        k: v
        for k, v in env.items()
        if k not in _DIST_ENV_EXACT and not k.startswith(_DIST_ENV_PREFIXES)
    }
    clean_env["MOE_WAVE3_CHAINED"] = "1"
    return clean_env


def _maybe_execve_wave3_handoff(world_size: int) -> bool:
    """On Rank 0 after a completed Wave-2 run, replace this process image via
    os.execve into run_moe_router_cloud_queue.py --waves 1,3,4 --drain.

    Reuses Rank 0's OS PID so outer torchrun waits cleanly while closing
    /dev/nvidia* and releasing 100% of Rank 0's virtual memory / CUDA context.
    """
    t_dir = RC._RUNTIME_CFG.get("telemetry_dir")
    save_dir = RC._RUNTIME_CFG.get("save_dir")
    train_iters = int(RC._RUNTIME_CFG.get("train_iters") or 0)
    arm_name = os.path.basename(os.path.normpath(t_dir or ""))
    allow_test = os.environ.get("MOE_ALLOW_SHORT_HANDOFF_TEST") == "1"

    # 5-condition anti-recursion & safety guard (ALL 5 must pass):
    if not arm_name.startswith("w2_"):
        return False
    if os.environ.get("MOE_WAVE3_CHAINED") == "1":
        return False

    runs_root = (
        os.environ["MOE_WAVE3_RUNS_ROOT"]
        if (allow_test and os.environ.get("MOE_WAVE3_RUNS_ROOT"))
        else os.path.join(THIS_DIR, "runs")
    )
    stop_file = os.path.join(runs_root, ".cloud_stop.flag")
    if os.path.exists(stop_file):
        print(f"[wave3 handoff] Stop flag {stop_file} present; skipping handoff.", flush=True)
        return False

    latest_iter = _read_latest_ckpt_iter(save_dir)
    if train_iters <= 0 or latest_iter < train_iters:
        print(
            f"[wave3 handoff] Incomplete checkpoint for {arm_name}: "
            f"latest_iter={latest_iter} < train_iters={train_iters}; skipping handoff.",
            flush=True,
        )
        return False
    if train_iters != 9536 and not allow_test:
        print(
            f"[wave3 handoff] Non-production train_iters={train_iters} != 9536; skipping handoff.",
            flush=True,
        )
        return False
    if world_size != 8 and not allow_test:
        print(
            f"[wave3 handoff] Non-production world_size={world_size} != 8; skipping handoff.",
            flush=True,
        )
        return False

    _write_json_atomic(
        os.path.join(t_dir, "COMPLETED.json"),
        {
            "arm": arm_name,
            "wave": 2,
            "completed_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hostname": socket.gethostname(),
            "final_iter": latest_iter,
            "chained_to_wave3": True,
        },
    )

    clean_env = _scrub_distributed_env(dict(os.environ))
    queue_script = (
        os.environ["MOE_WAVE3_QUEUE_SCRIPT"]
        if (allow_test and os.environ.get("MOE_WAVE3_QUEUE_SCRIPT"))
        else os.path.join(THIS_DIR, "run_moe_router_cloud_queue.py")
    )
    argv = [sys.executable, "-u", queue_script, "--waves", "1,3,4", "--drain"]
    if allow_test and os.environ.get("MOE_WAVE3_RUNS_ROOT"):
        argv.extend(["--runs-root", runs_root])

    print(
        f"[wave3 handoff] Execve from {arm_name} (iter={latest_iter}, world={world_size}) -> {argv}",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, argv, clean_env)
    return True


def main() -> None:
    _install_training_wrappers()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=time.time())
    PG.train_valid_test_datasets_provider.is_distributed = True

    pretrain_fn, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)
    pretrain_fn(
        PG.train_valid_test_datasets_provider,
        partial(PG.model_provider, PG.gpt_builder),
        ModelType.encoder_or_decoder,
        PG.forward_step,
        args_defaults={"tokenizer_type": "HuggingFaceTokenizer"},
        extra_args_provider=add_moe_router_ext_args,
        store=store,
        get_embedding_ranks=PG.get_embedding_ranks,
    )

    import torch.distributed as dist

    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else int(os.environ.get("RANK", "0"))
    world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else int(os.environ.get("WORLD_SIZE", "1"))
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    if rank != 0:
        sys.stdout.flush()
        sys.stderr.flush()
        return
    _maybe_execve_wave3_handoff(world_size=world)


if __name__ == "__main__":
    main()
