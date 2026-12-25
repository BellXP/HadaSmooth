#!/usr/bin/env python3
"""Multi-node cloud queue worker for 3B MoE Router Centering.

Coordinates across arbitrary 8x-GPU cloud nodes via atomic os.mkdir locks on shared
filesystem storage:
  <runs_root>/.locks/<arm>/owner.json

Strict wave priority:
  - Wave 1 (4 arms, softmax, NO aux loss, NO expert bias, NO z-loss):
      w1_base_noaux, w1_bias_noaux, w1_batchmean_noaux, w1_ema_noaux
  - Wave 2 (4 arms, production load balancing):
      w2_base_softmax_aux, w2_ema_softmax_aux,
      w2_base_sigmoid_alf, w2_ema_sigmoid_alf
  - Wave 3 (4 arms, HadaSmooth d=1024 dense LM-head decoupling x EMA router):
      w3_hadasmooth_sigmoid_alf, w3_hadasmooth_ema_sigmoid_alf,
      w3_hadasmooth_softmax_aux, w3_hadasmooth_ema_softmax_aux
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PYTHON = os.environ.get("PYTHON_BIN", sys.executable)
EXT_DIR = Path(os.environ.get("MOE_ROUTER_EXT_DIR", str(Path(__file__).resolve().parent)))
LAUNCHER = EXT_DIR / "pretrain_moe_router.py"
ARCHIVE_ROOT = Path(os.environ.get("MEGATRON_ARCHIVE_PATH", str(EXT_DIR.parent.parent)))

RUNS_ROOT = EXT_DIR / "runs"
LOCKS_DIR = RUNS_ROOT / ".locks"
QUEUE_LOGS_DIR = RUNS_ROOT / ".queue_logs"
STOP_FILE = RUNS_ROOT / ".cloud_stop.flag"

TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", "/path/to/llama-7b-tokenizer")
DATA_DIR = os.environ.get("DATA_DIR", "/path/to/fineweb-edu-100b-shuffle")
TRAIN_SHARDS = [f"{DATA_DIR}/fineweb_text_document_{i}_text_document" for i in range(30)]
VAL_SHARD = f"{DATA_DIR}/fineweb_text_document_31_text_document"

HEARTBEAT_INTERVAL_SEC = 60
STALE_LOCK_SEC = 900  # 15 minutes

# Model & training budget (Spec §4.2: 3B-A0.5B, 10.00B tokens, ~7.5h/arm on 8x L20X)
TOTAL_ITERS = 9536
SEQ_LEN = 4096
MICRO_BATCH_SIZE = 8
GLOBAL_BATCH_SIZE = 256
SAVE_INTERVAL = 1000
EVAL_INTERVAL = 250
EVAL_ITERS = 32
TELEMETRY_INTERVAL = 50


@dataclass(frozen=True)
class ArmSpec:
    name: str
    wave: int
    centering_mode: str
    score_function: str
    load_balancing_type: str
    aux_loss_coeff: float
    enable_expert_bias: bool = False
    bias_update_rate: float = 0.0
    topk_scaling_factor: Optional[float] = None
    hadamard_lm_head: bool = False
    hadamard_transform_impl: str = "dense"
    router_topk: int = 8
    shared_expert_intermediate_size: Optional[int] = None
    description: str = ""


WAVE1_ARMS: Tuple[ArmSpec, ...] = (
    ArmSpec(
        name="w1_base_noaux",
        wave=1,
        centering_mode="baseline",
        score_function="softmax",
        load_balancing_type="none",
        aux_loss_coeff=0.0,
        description="Wave 1: Softmax, no aux, baseline",
    ),
    ArmSpec(
        name="w1_bias_noaux",
        wave=1,
        centering_mode="learnable_bias",
        score_function="softmax",
        load_balancing_type="none",
        aux_loss_coeff=0.0,
        description="Wave 1: Softmax, no aux, learnable pre-act bias",
    ),
    ArmSpec(
        name="w1_batchmean_noaux",
        wave=1,
        centering_mode="batch_mean_centered",
        score_function="softmax",
        load_balancing_type="none",
        aux_loss_coeff=0.0,
        description="Wave 1: Softmax, no aux, microbatch mean centered",
    ),
    ArmSpec(
        name="w1_ema_noaux",
        wave=1,
        centering_mode="ema_centered",
        score_function="softmax",
        load_balancing_type="none",
        aux_loss_coeff=0.0,
        description="Wave 1: Softmax, no aux, dynamic-warmup EMA centered",
    ),
)

WAVE2_ARMS: Tuple[ArmSpec, ...] = (
    ArmSpec(
        name="w2_base_softmax_aux",
        wave=2,
        centering_mode="baseline",
        score_function="softmax",
        load_balancing_type="aux_loss",
        aux_loss_coeff=1e-2,
        description="Wave 2A: Switch Softmax + aux_loss=1e-2, baseline",
    ),
    ArmSpec(
        name="w2_ema_softmax_aux",
        wave=2,
        centering_mode="ema_centered",
        score_function="softmax",
        load_balancing_type="aux_loss",
        aux_loss_coeff=1e-2,
        description="Wave 2A: Switch Softmax + aux_loss=1e-2, EMA centered",
    ),
    ArmSpec(
        name="w2_base_sigmoid_alf",
        wave=2,
        centering_mode="baseline",
        score_function="sigmoid",
        load_balancing_type="seq_aux_loss",
        aux_loss_coeff=1e-4,
        enable_expert_bias=True,
        bias_update_rate=1e-3,
        topk_scaling_factor=2.5,
        description="Wave 2B: DeepSeek-V3 Sigmoid + ALF b_dyn + seq_aux=1e-4, baseline",
    ),
    ArmSpec(
        name="w2_ema_sigmoid_alf",
        wave=2,
        centering_mode="ema_centered",
        score_function="sigmoid",
        load_balancing_type="seq_aux_loss",
        aux_loss_coeff=1e-4,
        enable_expert_bias=True,
        bias_update_rate=1e-3,
        topk_scaling_factor=2.5,
        description="Wave 2B: DeepSeek-V3 Sigmoid + ALF b_dyn + seq_aux=1e-4, EMA centered",
    ),
)

WAVE3_ARMS: Tuple[ArmSpec, ...] = (
    ArmSpec(
        name="w3_hadasmooth_sigmoid_alf",
        wave=3,
        centering_mode="baseline",
        score_function="sigmoid",
        load_balancing_type="seq_aux_loss",
        aux_loss_coeff=1e-4,
        enable_expert_bias=True,
        bias_update_rate=1e-3,
        topk_scaling_factor=2.5,
        hadamard_lm_head=True,
        hadamard_transform_impl="dense",
        description="Wave 3A: HadaSmooth + DeepSeek-V3 Sigmoid + ALF b_dyn + seq_aux=1e-4, baseline",
    ),
    ArmSpec(
        name="w3_hadasmooth_ema_sigmoid_alf",
        wave=3,
        centering_mode="ema_centered",
        score_function="sigmoid",
        load_balancing_type="seq_aux_loss",
        aux_loss_coeff=1e-4,
        enable_expert_bias=True,
        bias_update_rate=1e-3,
        topk_scaling_factor=2.5,
        hadamard_lm_head=True,
        hadamard_transform_impl="dense",
        description="Wave 3A: HadaSmooth + DeepSeek-V3 Sigmoid + ALF b_dyn + seq_aux=1e-4, EMA centered",
    ),
    ArmSpec(
        name="w3_hadasmooth_softmax_aux",
        wave=3,
        centering_mode="baseline",
        score_function="softmax",
        load_balancing_type="aux_loss",
        aux_loss_coeff=1e-2,
        hadamard_lm_head=True,
        hadamard_transform_impl="dense",
        description="Wave 3B: HadaSmooth + Switch Softmax + aux_loss=1e-2, baseline",
    ),
    ArmSpec(
        name="w3_hadasmooth_ema_softmax_aux",
        wave=3,
        centering_mode="ema_centered",
        score_function="softmax",
        load_balancing_type="aux_loss",
        aux_loss_coeff=1e-2,
        hadamard_lm_head=True,
        hadamard_transform_impl="dense",
        description="Wave 3B: HadaSmooth + Switch Softmax + aux_loss=1e-2, EMA centered",
    ),
)

WAVE4_ARMS: Tuple[ArmSpec, ...] = (
    ArmSpec(
        name="w4_bias_noaux_clean",
        wave=4,
        centering_mode="learnable_bias",
        score_function="softmax",
        load_balancing_type="none",
        aux_loss_coeff=0.0,
        description="Wave 4: Clean Softmax, no aux, learnable pre-act bias (post-_safe_gating_linear fix)",
    ),
    ArmSpec(
        name="w4_hadamard_router_noaux",
        wave=4,
        centering_mode="hadamard_router",
        score_function="softmax",
        load_balancing_type="none",
        aux_loss_coeff=0.0,
        description="Wave 4: Softmax, no aux, fixed orthogonal Sylvester H_1024 router input",
    ),
    ArmSpec(
        name="w4_shared_base_noaux",
        wave=4,
        centering_mode="baseline",
        score_function="softmax",
        load_balancing_type="none",
        aux_loss_coeff=0.0,
        router_topk=7,
        shared_expert_intermediate_size=896,
        description="Wave 4: 1 Shared (896) + Top-7 Routed (FLOP-matched), Softmax no aux, baseline",
    ),
    ArmSpec(
        name="w4_shared_ema_noaux",
        wave=4,
        centering_mode="ema_centered",
        score_function="softmax",
        load_balancing_type="none",
        aux_loss_coeff=0.0,
        router_topk=7,
        shared_expert_intermediate_size=896,
        description="Wave 4: 1 Shared (896) + Top-7 Routed (FLOP-matched), Softmax no aux, EMA centered",
    ),
)

ALL_ARMS: Tuple[ArmSpec, ...] = WAVE1_ARMS + WAVE2_ARMS + WAVE3_ARMS + WAVE4_ARMS


def _set_runs_root(runs_root: Path) -> None:
    global RUNS_ROOT, LOCKS_DIR, QUEUE_LOGS_DIR, STOP_FILE
    RUNS_ROOT = Path(runs_root)
    LOCKS_DIR = RUNS_ROOT / ".locks"
    QUEUE_LOGS_DIR = RUNS_ROOT / ".queue_logs"
    STOP_FILE = RUNS_ROOT / ".cloud_stop.flag"


def _parse_waves(waves_str: str) -> Tuple[int, ...]:
    valid = {1, 2, 3, 4}
    parsed: List[int] = []
    for tok in waves_str.split(","):
        t = tok.strip()
        if not t:
            continue
        if not t.isdigit():
            raise SystemExit(f"Invalid wave specifier {t!r} in --waves={waves_str!r}; expected 1,2,3,4")
        w = int(t)
        if w not in valid:
            raise SystemExit(f"Unsupported wave {w} in --waves={waves_str!r}; expected subset of 1,2,3,4")
        if w not in parsed:
            parsed.append(w)
    if not parsed:
        raise SystemExit(f"--waves={waves_str!r} selected no waves")
    return tuple(sorted(parsed))


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_epoch() -> float:
    return time.time()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_latest_ckpt_iter(ckpt_dir: Path) -> int:
    tracker = ckpt_dir / "latest_checkpointed_iteration.txt"
    if not tracker.exists():
        return 0
    txt = tracker.read_text(encoding="utf-8").strip()
    if txt.isdigit():
        return int(txt)
    return 0


def _arm_dir(arm: ArmSpec) -> Path:
    return RUNS_ROOT / arm.name


def _arm_ckpt_dir(arm: ArmSpec) -> Path:
    return _arm_dir(arm) / "ckpts"


def _arm_done_marker(arm: ArmSpec) -> Path:
    return _arm_dir(arm) / "COMPLETED.json"


def _lock_dir(arm: ArmSpec) -> Path:
    return LOCKS_DIR / arm.name


def is_arm_done(arm: ArmSpec) -> bool:
    if _arm_done_marker(arm).exists():
        return True
    return _read_latest_ckpt_iter(_arm_ckpt_dir(arm)) >= TOTAL_ITERS


def _sweep_stale_lock(arm: ArmSpec, host: str) -> bool:
    ld = _lock_dir(arm)
    if not ld.exists():
        return False
    owner_file = ld / "owner.json"
    if not owner_file.exists():
        try:
            age = now_epoch() - ld.stat().st_mtime
        except OSError:
            return False
        if age < 60:
            return False
        shutil.rmtree(ld, ignore_errors=True)
        return True
    try:
        owner = json.loads(owner_file.read_text(encoding="utf-8"))
    except Exception:
        return False
    hb = float(owner.get("heartbeat_epoch", 0.0) or 0.0)
    age = now_epoch() - hb if hb > 0 else float("inf")
    owner_host = str(owner.get("hostname", ""))
    owner_pid = int(owner.get("pid", -1) or -1)
    dead_local = owner_host == host and owner_pid > 0 and not _pid_alive(owner_pid)
    stale_remote = age > STALE_LOCK_SEC
    if dead_local or stale_remote:
        print(
            f"[{now_iso()}] Sweeping stale lock for {arm.name} "
            f"(owner={owner_host}:{owner_pid}, hb_age={age:.0f}s, dead_local={dead_local})",
            flush=True,
        )
        # P1-4 FIX: atomic rename before rmtree prevents two nodes simultaneously
        # sweeping a stale lock from deleting the winner's freshly created lock dir.
        swept = ld.with_name(f"{ld.name}.swept.{host}.{os.getpid()}.{int(now_epoch() * 1000)}")
        try:
            os.rename(ld, swept)
        except OSError:
            return False
        shutil.rmtree(swept, ignore_errors=True)
        return True
    return False


def try_claim_arm(arm: ArmSpec, host: str) -> Optional[Path]:
    LOCKS_DIR.mkdir(parents=True, exist_ok=True)
    _sweep_stale_lock(arm, host)
    ld = _lock_dir(arm)
    try:
        os.mkdir(ld)
    except FileExistsError:
        return None
    owner = {
        "arm": arm.name,
        "wave": arm.wave,
        "hostname": host,
        "pid": os.getpid(),
        "started_at": now_iso(),
        "heartbeat_at": now_iso(),
        "heartbeat_epoch": now_epoch(),
    }
    _write_json_atomic(ld / "owner.json", owner)
    return ld


def release_lock(ld: Path) -> None:
    shutil.rmtree(ld, ignore_errors=True)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_gpu_quiescence(timeout_sec: float = 30.0, poll_interval: float = 0.5) -> None:
    """When chained via os.execve from Wave-2 Rank 0, wait until sibling
    Wave-2 GPU processes (ranks 1..7) exit and release VRAM before spawning
    the inner 8-GPU torchrun."""
    if "CUDA_VISIBLE_DEVICES" in os.environ and os.environ["CUDA_VISIBLE_DEVICES"].strip() == "":
        return
    if shutil.which("nvidia-smi") is None:
        return
    deadline = time.monotonic() + timeout_sec
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
                timeout=10,
                stderr=subprocess.DEVNULL,
            )
        except (FileNotFoundError, subprocess.SubprocessError, OSError):
            return
        pids = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if not pids:
            return
        if time.monotonic() >= deadline:
            print(
                f"[{now_iso()}] [WARNING] GPU quiescence wait timed out after {timeout_sec:.0f}s; "
                f"remaining PIDs={pids}",
                flush=True,
            )
            return
        time.sleep(poll_interval)


def _count_visible_gpus() -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        toks = [t.strip() for t in cvd.split(",") if t.strip()]
        return len(toks)
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        text=True,
        timeout=20,
    )
    return len([ln for ln in out.splitlines() if ln.strip()])


def build_torchrun_cmd(
    arm: ArmSpec,
    *,
    nproc_per_node: int = 8,
    ep_size: int = 8,
    train_iters: int = TOTAL_ITERS,
    seq_len: int = SEQ_LEN,
    mbs: int = MICRO_BATCH_SIZE,
    gbs: int = GLOBAL_BATCH_SIZE,
    save_interval: int = SAVE_INTERVAL,
    eval_interval: int = EVAL_INTERVAL,
    eval_iters: int = EVAL_ITERS,
    telemetry_interval: int = TELEMETRY_INTERVAL,
    master_port: Optional[int] = None,
) -> List[str]:
    port = master_port if master_port is not None else _find_free_port()
    run_dir = _arm_dir(arm)
    ckpt_dir = _arm_ckpt_dir(arm)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_data_args: List[str] = ["--train-data-path"]
    for p in TRAIN_SHARDS:
        train_data_args.extend(["1.0", p])

    cmd = [
        PYTHON,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={nproc_per_node}",
        "--nnodes=1",
        "--node_rank=0",
        "--master_addr=127.0.0.1",
        f"--master_port={port}",
        str(LAUNCHER),
        # Architecture: clean standard 3B-A0.5B (NO mHC, NO sandwich-norm, NO MLA, NO MTP, NO shared expert)
        "--num-layers", "16",
        "--moe-layer-freq", "([1]*16)",
        "--hidden-size", "1024",
        "--ffn-hidden-size", "896",
        "--moe-ffn-hidden-size", "896",
        "--num-attention-heads", "16",
        "--kv-channels", "64",
        "--qk-layernorm",
        "--normalization", "RMSNorm",
        "--norm-epsilon", "1e-6",
        "--position-embedding-type", "rope",
        "--rotary-base", "10000",
        "--swiglu",
        "--disable-bias-linear",
        "--untie-embeddings-and-output-weights",
        "--make-vocab-size-divisible-by", "128",
        # MoE
        "--num-experts", "64",
        "--moe-router-topk", str(arm.router_topk),
        "--moe-grouped-gemm",
        "--moe-permute-fusion",
        "--moe-router-fusion",
        "--moe-router-dtype", "fp32",
        "--moe-token-dispatcher-type", "alltoall",
        "--moe-router-score-function", arm.score_function,
        "--moe-router-load-balancing-type", arm.load_balancing_type,
        "--moe-aux-loss-coeff", str(arm.aux_loss_coeff),
        # Router centering extension
        "--moe-router-centering-mode", arm.centering_mode,
        "--moe-router-telemetry-interval", str(telemetry_interval),
        "--moe-router-telemetry-dir", str(run_dir),
        "--moe-router-max-keep-ckpts", "1",
        # Parallelism
        "--tensor-model-parallel-size", "1",
        "--pipeline-model-parallel-size", "1",
        "--context-parallel-size", "1",
        "--expert-model-parallel-size", str(ep_size),
        # Data & Tokenizer (offline, disjoint shard 31 validation)
        "--tokenizer-type", "HuggingFaceTokenizer",
        "--tokenizer-model", TOKENIZER_PATH,
        *train_data_args,
        "--valid-data-path", "1.0", VAL_SHARD,
        "--test-data-path", "1.0", VAL_SHARD,
        "--num-workers", "4",
        "--dataloader-type", "single",
        # Training schedule (10.00B tokens)
        "--seq-length", str(seq_len),
        "--max-position-embeddings", str(seq_len),
        "--micro-batch-size", str(mbs),
        "--global-batch-size", str(gbs),
        "--train-iters", str(train_iters),
        "--lr", "6.0e-4",
        "--min-lr", "6.0e-5",
        "--lr-decay-style", "cosine",
        "--lr-warmup-iters", "400",
        "--adam-beta1", "0.9",
        "--adam-beta2", "0.95",
        "--weight-decay", "0.1",
        "--clip-grad", "1.0",
        "--seed", "42",
        "--init-method-std", "0.02",
        # Optimizer: Muon with mandatory *router* exclusion (Guard D)
        "--optimizer", "muon",
        "--muon-momentum", "0.95",
        "--muon-num-ns-steps", "5",
        "--muon-matched-adamw-rms", "0.2",
        "--muon-excluded-param-name-patterns", "*.bias", "*embedding*", "*output_layer*", "*router*",
        # Precision / Checkpointing / Logging
        "--bf16",
        "--use-distributed-optimizer",
        "--ckpt-format", "torch_dist",
        "--save", str(ckpt_dir),
        "--save-interval", str(save_interval),
        "--eval-interval", str(eval_interval),
        "--eval-iters", str(eval_iters),
        "--log-interval", "50",
        "--log-throughput",
        "--timing-log-level", "0",
        "--no-masked-softmax-fusion",
        "--attention-backend", "auto",
    ]

    if arm.enable_expert_bias:
        cmd.extend([
            "--moe-router-enable-expert-bias",
            "--moe-router-bias-update-rate", str(arm.bias_update_rate),
        ])
    if arm.topk_scaling_factor is not None:
        cmd.extend(["--moe-router-topk-scaling-factor", str(arm.topk_scaling_factor)])
    if arm.shared_expert_intermediate_size is not None:
        cmd.extend([
            "--moe-shared-expert-intermediate-size",
            str(arm.shared_expert_intermediate_size),
        ])
    if arm.hadamard_lm_head:
        if arm.hadamard_transform_impl == "fast_triton":
            raise ValueError(
                "hadamard_transform_impl='fast_triton' is unsupported at d=1024 "
                "(pure sylvester plan); use 'dense' or 'fast'."
            )
        cmd.extend([
            "--hadamard-lm-head",
            "--hadamard-transform-impl", arm.hadamard_transform_impl,
        ])

    if _read_latest_ckpt_iter(ckpt_dir) > 0:
        cmd.extend(["--load", str(ckpt_dir)])

    return cmd


class HeartbeatThread(threading.Thread):
    def __init__(self, lock_dir: Path, arm: ArmSpec, host: str):
        super().__init__(daemon=True)
        self.lock_dir = lock_dir
        self.arm = arm
        self.host = host
        self._stop_event = threading.Event()
        self.started_at = now_iso()

    def run(self) -> None:
        while not self._stop_event.wait(HEARTBEAT_INTERVAL_SEC):
            owner = {
                "arm": self.arm.name,
                "wave": self.arm.wave,
                "hostname": self.host,
                "pid": os.getpid(),
                "started_at": self.started_at,
                "heartbeat_at": now_iso(),
                "heartbeat_epoch": now_epoch(),
            }
            try:
                if self.lock_dir.exists():
                    _write_json_atomic(self.lock_dir / "owner.json", owner)
            except Exception:
                pass

    def stop(self) -> None:
        self._stop_event.set()


def print_status() -> None:
    host = socket.gethostname()
    print(f"=== 3B MoE Router Centering Cloud Queue ({now_iso()}) ===")
    print(f"Runs root : {RUNS_ROOT}")
    print(f"Stop flag : {'PRESENT (draining)' if STOP_FILE.exists() else 'absent (open)'}")
    print(f"Config    : 16L MoE E=64 K=8 d=1024 d_ff=896 seq={SEQ_LEN} MBS={MICRO_BATCH_SIZE} GBS={GLOBAL_BATCH_SIZE} iters={TOTAL_ITERS} (10.00B tok)")
    print()
    wave_labels = {
        1: "Pure Term A Isolation (Softmax, no aux)",
        2: "Production Load Balancing (Switch Aux & DeepSeek ALF)",
        3: "HadaSmooth LM-Head Decoupling (d=1024 dense) x EMA Router",
        4: "Clean Bias Rerun + Hadamard Router + 1-Shared/Top-7 Ablations",
    }
    for wave in (1, 2, 3, 4):
        arms = [a for a in ALL_ARMS if a.wave == wave]
        print(f"--- Wave {wave}: {wave_labels[wave]} ---")
        for arm in arms:
            ckpt_iter = _read_latest_ckpt_iter(_arm_ckpt_dir(arm))
            ld = _lock_dir(arm)
            if is_arm_done(arm):
                state = "DONE"
            elif ld.exists():
                owner_info = ""
                of = ld / "owner.json"
                if of.exists():
                    try:
                        o = json.loads(of.read_text(encoding="utf-8"))
                        age = int(now_epoch() - float(o.get("heartbeat_epoch", now_epoch())))
                        owner_info = f" ({o.get('hostname')}:{o.get('pid')}, hb={age}s)"
                    except Exception:
                        pass
                state = f"RUNNING{owner_info}"
            elif ckpt_iter > 0:
                state = f"PAUSED@{ckpt_iter}"
            else:
                state = "PENDING"
            summary_p = _arm_dir(arm) / "summary.json"
            metric_str = ""
            if summary_p.exists():
                try:
                    s = json.loads(summary_p.read_text(encoding="utf-8"))
                    vl = s.get("val_loss")
                    vl_s = f"{vl:.4f}" if isinstance(vl, (int, float)) else "n/a"
                    st = s.get("step", "?")
                    m2m = s.get("max_to_mean_load_mean", 0.0)
                    metric_str = f" | step={st} val={vl_s} max/mean={m2m:.2f}"
                except Exception:
                    pass
            print(f"  [{state:30s}] {arm.name:30s} iter={ckpt_iter:4d}/{TOTAL_ITERS}{metric_str}")
        print()


def _select_next_arm(host: str, allowed_waves: Tuple[int, ...] = (1, 2, 3, 4)) -> Optional[Tuple[ArmSpec, Path]]:
    # Strict Wave 1 -> Wave 2 -> Wave 3 -> Wave 4 priority within allowed_waves.
    for wave in allowed_waves:
        wave_arms = [a for a in ALL_ARMS if a.wave == wave and not is_arm_done(a)]
        # Small jitter reduces lock contention when 4 cloud nodes boot simultaneously.
        random.shuffle(wave_arms)
        for arm in wave_arms:
            ld = try_claim_arm(arm, host)
            if ld is not None:
                return arm, ld
    return None


def run_worker(
    poll_sec: int = 20,
    max_jobs: int = 0,
    allowed_waves: Tuple[int, ...] = (1, 2, 3, 4),
    drain: bool = False,
) -> None:
    host = socket.gethostname()
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    LOCKS_DIR.mkdir(parents=True, exist_ok=True)
    QUEUE_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Preflight path verification
    for p in (Path(PYTHON), LAUNCHER, ARCHIVE_ROOT, Path(TOKENIZER_PATH), Path(f"{VAL_SHARD}.idx")):
        if not p.exists():
            raise FileNotFoundError(f"Preflight missing required path: {p}")

    nproc = _count_visible_gpus()
    if nproc != 8:
        print(f"[WARNING] Expected 8 visible GPUs on cloud node, saw {nproc}.", flush=True)

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env["PYTHONPATH"] = f"{ARCHIVE_ROOT}:{EXT_DIR}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )

    active_arms = [a for a in ALL_ARMS if a.wave in allowed_waves]
    jobs_done = 0
    shutdown_flag = {"stop": False}

    def _on_signal(signum, _frame):
        print(f"[{now_iso()}] Received signal {signum}; draining after current job.", flush=True)
        shutdown_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    while not shutdown_flag["stop"]:
        if STOP_FILE.exists():
            print(f"[{now_iso()}] Stop flag {STOP_FILE} present; exiting.", flush=True)
            return
        if all(is_arm_done(a) for a in active_arms):
            print(
                f"[{now_iso()}] All {len(active_arms)} arms in waves {list(allowed_waves)} COMPLETED. Exiting.",
                flush=True,
            )
            return

        claimed = _select_next_arm(host, allowed_waves=allowed_waves)
        if claimed is None:
            if drain:
                print(
                    f"[{now_iso()}][{host}] No unclaimed arms remain in waves {list(allowed_waves)} (--drain); exiting.",
                    flush=True,
                )
                return
            print(f"[{now_iso()}][{host}] No unclaimed arms right now; sleeping {poll_sec}s.", flush=True)
            time.sleep(poll_sec)
            continue

        arm, ld = claimed
        hb = HeartbeatThread(ld, arm, host)
        hb.start()
        ts = int(time.time())
        log_path = QUEUE_LOGS_DIR / f"{host}_{arm.name}_{ts}.log"
        resume_from = _read_latest_ckpt_iter(_arm_ckpt_dir(arm))
        cmd = build_torchrun_cmd(arm, nproc_per_node=nproc, ep_size=nproc)
        print(
            f"[{now_iso()}][{host}] CLAIMED {arm.name} (wave={arm.wave}, resume_from={resume_from}) "
            f"-> log={log_path}",
            flush=True,
        )

        rc = -1
        try:
            if os.environ.get("MOE_WAVE3_CHAINED") == "1":
                _wait_for_gpu_quiescence(timeout_sec=30.0, poll_interval=0.5)
            with open(log_path, "w", encoding="utf-8") as lf:
                lf.write(f"# CMD: {' '.join(cmd)}\n")
                lf.flush()
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(EXT_DIR),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                while proc.poll() is None:
                    time.sleep(10)
                rc = int(proc.returncode or 0)
        finally:
            hb.stop()
            hb.join(timeout=5)
            release_lock(ld)

        final_iter = _read_latest_ckpt_iter(_arm_ckpt_dir(arm))
        if rc == 0 and final_iter >= TOTAL_ITERS:
            _write_json_atomic(
                _arm_done_marker(arm),
                {
                    "arm": arm.name,
                    "wave": arm.wave,
                    "completed_at": now_iso(),
                    "hostname": host,
                    "final_iter": final_iter,
                    "log_path": str(log_path),
                },
            )
            print(f"[{now_iso()}][{host}] COMPLETED {arm.name} at iter={final_iter}", flush=True)
        else:
            print(
                f"[{now_iso()}][{host}] EXITED {arm.name} rc={rc} latest_iter={final_iter}/{TOTAL_ITERS} "
                f"(lock released for auto-resume)",
                flush=True,
            )

        jobs_done += 1
        if max_jobs > 0 and jobs_done >= max_jobs:
            return
        if rc != 0:
            # Brief backoff to avoid tight crash loops
            time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser(description="3B MoE Router Centering Cloud Queue")
    parser.add_argument("--status", action="store_true", help="Print status of all 16 arms and exit.")
    parser.add_argument("--poll-sec", type=int, default=20, help="Idle poll interval in seconds.")
    parser.add_argument("--max-jobs", type=int, default=0, help="Stop after N jobs (0=unlimited).")
    parser.add_argument("--waves", type=str, default="1,2,3,4", help="Comma-separated waves to run (default: 1,2,3,4).")
    parser.add_argument(
        "--drain",
        action="store_true",
        help="Exit 0 immediately when no unclaimed arms remain in --waves.",
    )
    parser.add_argument(
        "--runs-root",
        type=str,
        default=None,
        help="Optional override for runs root directory (for isolated tests).",
    )
    parser.add_argument("--print-cmd", type=str, default=None, help="Print torchrun cmd for an arm and exit.")
    args = parser.parse_args()

    if args.runs_root:
        _set_runs_root(Path(args.runs_root))

    if args.status:
        print_status()
        return
    if args.print_cmd:
        match = [a for a in ALL_ARMS if a.name == args.print_cmd]
        if not match:
            raise SystemExit(f"Unknown arm {args.print_cmd!r}; choices={[a.name for a in ALL_ARMS]}")
        print(" ".join(build_torchrun_cmd(match[0])))
        return
    allowed_waves = _parse_waves(args.waves)
    run_worker(
        poll_sec=args.poll_sec,
        max_jobs=args.max_jobs,
        allowed_waves=allowed_waves,
        drain=args.drain,
    )


if __name__ == "__main__":
    main()
