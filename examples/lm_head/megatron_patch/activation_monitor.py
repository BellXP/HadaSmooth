# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Lightweight per-layer residual-stream channel-concentration monitor.

When ``--activation-stats-monitor`` is enabled, records on every
``--activation-stats-interval`` step (strictly no-op otherwise):

* ``activation/layer_output/layer_N/top1_channel_energy_share``:
  ``max_c sum_t x_{t,c}^2 / sum_{t,c} x_{t,c}^2``
* ``activation/layer_output/layer_N/top5_channel_energy_share``:
  sum of the top-5 channel energy shares
* ``activation/layer_output/layer_N/mean_vector_energy_frac``:
  ``||mean_t x_t||_2^2 / mean_t ||x_t||_2^2`` (token-shared mean energy fraction, mvf)
* ``activation/layer_output/layer_N/abs_max``: ``max_{t,c} |x_{t,c}|``
* ``activation/layer_output/layer_N/token_norm_{mean,rms,max,cv}``

All accumulations run in fp32 and are reduced across DPxCP (and across TP when
``sequence_parallel`` is active) before logging to TensorBoard / WandB. Under
pipeline parallelism (``PP > 1``), TensorBoard logging is only emitted on stages
that hold a non-None ``writer`` (typically the final pipeline stage).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch import Tensor

_SAMPLING_ENABLED: bool = False
# layer_number -> dict of fp32 accumulators on tensor device
_STATS: Dict[int, Dict[str, Tensor]] = {}


def should_sample_activation_stats(iteration: int, interval: int) -> bool:
    """Whether ``iteration`` should record activation channel stats."""
    interval = max(1, int(interval))
    return int(iteration) % interval == 0


def set_activation_stats_sampling(enabled: bool) -> None:
    """Enable or disable per-layer recording for the current step."""
    global _SAMPLING_ENABLED
    _SAMPLING_ENABLED = bool(enabled)


def is_activation_stats_sampling() -> bool:
    """Return True iff activation channel stats should be recorded on this forward."""
    return _SAMPLING_ENABLED


def reset_activation_stats() -> None:
    """Clear accumulated per-layer statistics."""
    _STATS.clear()


@torch.no_grad()
def save_layer_output_channel_stats(
    layer_number: int,
    hidden_states: Tensor,
    sequence_parallel: bool = False,
    tp_group=None,
    dp_cp_group=None,
) -> None:
    """Accumulate exact channel-energy & token-norm sufficient statistics for one layer."""
    if not _SAMPLING_ENABLED or hidden_states is None or hidden_states.numel() == 0:
        return
    x = hidden_states.detach()
    d = x.shape[-1]
    x2d = x.reshape(-1, d).float()
    n_tok = torch.tensor(float(x2d.shape[0]), dtype=torch.float32, device=x2d.device)
    chan_sum = x2d.sum(dim=0)
    chan_sq_sum = (x2d * x2d).sum(dim=0)
    tok_norms = x2d.norm(dim=-1)
    norm_sum = tok_norms.sum()
    norm_sq_sum = (tok_norms * tok_norms).sum()
    norm_max = tok_norms.max()
    abs_max = x2d.abs().max()

    key = int(layer_number)
    entry = _STATS.get(key)
    if entry is None:
        _STATS[key] = {
            "n_tok": n_tok,
            "chan_sum": chan_sum,
            "chan_sq_sum": chan_sq_sum,
            "norm_sum": norm_sum,
            "norm_sq_sum": norm_sq_sum,
            "norm_max": norm_max,
            "abs_max": abs_max,
            "sequence_parallel": bool(sequence_parallel),
            "tp_group": tp_group,
            "dp_cp_group": dp_cp_group,
        }
    else:
        entry["n_tok"] = entry["n_tok"] + n_tok
        entry["chan_sum"] = entry["chan_sum"] + chan_sum
        entry["chan_sq_sum"] = entry["chan_sq_sum"] + chan_sq_sum
        entry["norm_sum"] = entry["norm_sum"] + norm_sum
        entry["norm_sq_sum"] = entry["norm_sq_sum"] + norm_sq_sum
        entry["norm_max"] = torch.maximum(entry["norm_max"], norm_max)
        entry["abs_max"] = torch.maximum(entry["abs_max"], abs_max)


@torch.no_grad()
def compute_channel_metrics_from_entry(entry: Dict) -> Dict[str, float]:
    """Reduce sufficient statistics across TP (if SP) and DPxCP and return scalar metrics."""
    n_tok = entry["n_tok"].clone()
    chan_sum = entry["chan_sum"].clone()
    chan_sq_sum = entry["chan_sq_sum"].clone()
    norm_sum = entry["norm_sum"].clone()
    norm_sq_sum = entry["norm_sq_sum"].clone()
    norm_max = entry["norm_max"].clone()
    abs_max = entry["abs_max"].clone()

    groups = []
    if entry.get("sequence_parallel") and entry.get("tp_group") is not None:
        groups.append(entry["tp_group"])
    if entry.get("dp_cp_group") is not None:
        groups.append(entry["dp_cp_group"])

    for grp in groups:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_world_size(group=grp) > 1:
                vec = torch.cat(
                    [n_tok.reshape(1), norm_sum.reshape(1), norm_sq_sum.reshape(1), chan_sum, chan_sq_sum]
                )
                torch.distributed.all_reduce(vec, op=torch.distributed.ReduceOp.SUM, group=grp)
                d = chan_sum.numel()
                n_tok = vec[0]
                norm_sum = vec[1]
                norm_sq_sum = vec[2]
                chan_sum = vec[3 : 3 + d]
                chan_sq_sum = vec[3 + d : 3 + 2 * d]
                max_vec = torch.stack([norm_max, abs_max])
                torch.distributed.all_reduce(max_vec, op=torch.distributed.ReduceOp.MAX, group=grp)
                norm_max = max_vec[0]
                abs_max = max_vec[1]

    n = float(max(n_tok.item(), 1.0))
    total_energy = float(chan_sq_sum.sum().item())
    if total_energy > 0.0:
        top1_share = float(chan_sq_sum.max().item()) / total_energy
        k = min(5, chan_sq_sum.numel())
        top5_share = float(torch.topk(chan_sq_sum, k).values.sum().item()) / total_energy
        mean_vec = chan_sum / n
        mean_vec_energy = float((mean_vec * mean_vec).sum().item())
        mean_tok_energy = total_energy / n
        mvf = mean_vec_energy / mean_tok_energy if mean_tok_energy > 0.0 else 0.0
    else:
        top1_share = 0.0
        top5_share = 0.0
        mvf = 0.0

    tok_mean = float(norm_sum.item()) / n
    tok_rms = math.sqrt(max(float(norm_sq_sum.item()) / n, 0.0))
    tok_var = max((float(norm_sq_sum.item()) / n) - tok_mean * tok_mean, 0.0)
    tok_cv = math.sqrt(tok_var) / tok_mean if tok_mean > 0.0 else 0.0

    return {
        "top1_channel_energy_share": top1_share,
        "top5_channel_energy_share": top5_share,
        "mean_vector_energy_frac": mvf,
        "abs_max": float(abs_max.item()),
        "token_norm_mean": tok_mean,
        "token_norm_rms": tok_rms,
        "token_norm_max": float(norm_max.item()),
        "token_norm_cv": tok_cv,
    }


def track_activation_stats(
    iteration: int,
    writer,
    wandb_writer=None,
    total_loss_dict: Optional[Dict] = None,
) -> Dict[str, float]:
    """Emit accumulated per-layer channel metrics and reset the tracker."""
    if not _STATS:
        return {}
    logged: Dict[str, float] = {}
    for layer_num in sorted(_STATS.keys()):
        metrics = compute_channel_metrics_from_entry(_STATS[layer_num])
        prefix = f"activation/layer_output/layer_{layer_num}/"
        for name, val in metrics.items():
            tag = prefix + name
            logged[tag] = val
            if writer is not None:
                writer.add_scalar(tag, val, iteration)
            if wandb_writer is not None:
                wandb_writer.log({tag: val}, iteration)
    reset_activation_stats()
    return logged
