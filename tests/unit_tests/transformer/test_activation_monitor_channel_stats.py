# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the per-layer channel-concentration activation monitor."""

import math

import torch

from megatron.core.transformer.activation_monitor import (
    reset_activation_stats,
    save_layer_output_channel_stats,
    set_activation_stats_sampling,
    should_sample_activation_stats,
    track_activation_stats,
)


def test_activation_monitor_exact_metrics_and_microbatch_accumulation():
    reset_activation_stats()
    set_activation_stats_sampling(False)
    x_ignored = torch.randn(4, 2, 16)
    save_layer_output_channel_stats(1, x_ignored)
    assert track_activation_stats(0, writer=None) == {}

    torch.manual_seed(5)
    x1 = torch.randn(8, 2, 32, dtype=torch.bfloat16)
    x2 = torch.randn(8, 2, 32, dtype=torch.bfloat16)
    x1[:, :, 3] += 10.0
    x2[:, :, 3] += 10.0

    set_activation_stats_sampling(True)
    save_layer_output_channel_stats(24, x1)
    save_layer_output_channel_stats(24, x2)

    recorded = {}

    class _DummyWriter:
        def add_scalar(self, tag, val, step):
            recorded[tag] = (val, step)

    out = track_activation_stats(100, writer=_DummyWriter())
    assert should_sample_activation_stats(100, 100) is True
    assert should_sample_activation_stats(101, 100) is False

    # Reference fp32 computation on concatenated tensor
    cat = torch.cat([x1.reshape(-1, 32), x2.reshape(-1, 32)], dim=0).float()
    e_chan = (cat * cat).sum(0)
    e_tot = float(e_chan.sum())
    ref_top1 = float(e_chan.max()) / e_tot
    ref_top5 = float(torch.topk(e_chan, 5).values.sum()) / e_tot
    mu = cat.mean(0)
    ref_mvf = float((mu * mu).sum()) / (e_tot / cat.shape[0])
    norms = cat.norm(dim=-1)
    ref_mean = float(norms.mean())
    ref_rms = math.sqrt(float((norms * norms).mean()))
    ref_cv = float(norms.std(unbiased=False)) / ref_mean

    p = 'activation/layer_output/layer_24/'
    assert abs(out[p + 'top1_channel_energy_share'] - ref_top1) < 1e-6
    assert abs(out[p + 'top5_channel_energy_share'] - ref_top5) < 1e-6
    assert abs(out[p + 'mean_vector_energy_frac'] - ref_mvf) < 1e-6
    assert abs(out[p + 'abs_max'] - float(cat.abs().max())) < 1e-6
    assert abs(out[p + 'token_norm_mean'] - ref_mean) < 1e-5
    assert abs(out[p + 'token_norm_rms'] - ref_rms) < 1e-5
    assert abs(out[p + 'token_norm_max'] - float(norms.max())) < 1e-5
    assert abs(out[p + 'token_norm_cv'] - ref_cv) < 1e-4
    assert recorded[p + 'top1_channel_energy_share'][1] == 100
    # Reset happened after track_activation_stats
    assert track_activation_stats(101, writer=None) == {}
    set_activation_stats_sampling(False)
