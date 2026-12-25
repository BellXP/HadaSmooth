"""Unit tests for TokenMeanCenteredTopKRouter.

Covers:
  1. Exact folding equivalence (ema_centered vs export_folded_router) on both
     softmax and sigmoid + expert_bias: max_abs_prob_diff < 1e-6 (fp32), 100% top-K match.
  2. Dynamic warmup beta_k exact convex weight sum: sum_{j=1}^k w_{k,j} = 1.0 +- 1e-14
     for all k = 1..200.
  3. Activation checkpointing recompute zero double-count (use_reentrant=True & False)
     across 4 microbatches: _local_count == exact_tokens, zero double-count.
  4. Float16Module wrap dtype preservation: ema_mean.dtype == float32,
     ema_zero_prod.dtype == float64, ema_step.dtype == int64, expert_bias.dtype == float32.
  5. Eval mode does NOT accumulate tokens or update EMA.
  6. Guard D assertion catches router.weight inside a use_muon=True param group.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint as torch_ckpt

ARCHIVE_ROOT = os.environ.get("MEGATRON_ARCHIVE_PATH", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
EXT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ARCHIVE_ROOT not in sys.path:
    sys.path.insert(0, ARCHIVE_ROOT)
if EXT_DIR not in sys.path:
    sys.path.insert(0, EXT_DIR)

pytest.importorskip("megatron")

import router_centering as RC  # noqa: E402
from megatron.core.transformer.module import Float16Module  # noqa: E402
from megatron.core.transformer.moe.moe_utils import ProcessGroupCollection  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402


def _make_config(
    *,
    hidden_size: int = 32,
    num_moe_experts: int = 8,
    topk: int = 2,
    score_function: str = "softmax",
    enable_expert_bias: bool = False,
    bf16: bool = False,
    scaling_factor: float = 1.0,
    load_balancing_type: str = "none",
    aux_loss_coeff: float = 0.0,
) -> TransformerConfig:
    return TransformerConfig(
        num_layers=1,
        hidden_size=hidden_size,
        num_attention_heads=4,
        num_moe_experts=num_moe_experts,
        moe_router_topk=topk,
        moe_router_score_function=score_function,
        moe_router_enable_expert_bias=enable_expert_bias,
        moe_router_bias_update_rate=1e-3 if enable_expert_bias else 0.0,
        moe_router_load_balancing_type=load_balancing_type,
        moe_aux_loss_coeff=aux_loss_coeff,
        moe_router_topk_scaling_factor=scaling_factor if scaling_factor != 1.0 else None,
        moe_router_dtype="fp32",
        moe_router_fusion=False,
        moe_router_pre_softmax=False,
        add_bias_linear=False,
        params_dtype=torch.bfloat16 if bf16 else torch.float32,
        bf16=bf16,
        fp16=False,
        perform_initialization=True,
        init_method=lambda w: torch.nn.init.normal_(w, mean=0.0, std=0.05),
        sequence_parallel=False,
        moe_token_dispatcher_type="alltoall",
    )


def _dummy_pg() -> ProcessGroupCollection:
    return ProcessGroupCollection(tp=None, cp=None, tp_cp=None, tp_dp_cp=None)


def _make_router(cfg: TransformerConfig, mode: str) -> RC.TokenMeanCenteredTopKRouter:
    if not torch.cuda.is_available() and cfg.moe_router_enable_expert_bias:
        from unittest.mock import patch

        with patch("torch.cuda.current_device", return_value=torch.device("cpu")):
            r = RC.TokenMeanCenteredTopKRouter(
                config=cfg,
                pg_collection=_dummy_pg(),
                is_mtp_layer=False,
                centering_mode=mode,
            )
    else:
        r = RC.TokenMeanCenteredTopKRouter(
            config=cfg,
            pg_collection=_dummy_pg(),
            is_mtp_layer=False,
            centering_mode=mode,
        )
    r.set_layer_number(1)
    # Move expert_bias to CPU if Megatron created it on CUDA during unit tests on CPU.
    if r.expert_bias is not None and r.weight.device.type == "cpu":
        r.expert_bias.data = r.expert_bias.data.cpu()
        r.local_tokens_per_expert.data = r.local_tokens_per_expert.data.cpu()
    return r


def test_dynamic_beta_convex_weight_sum():
    """Verify sum_{j=1}^k w_{k,j} = 1.0 +- 1e-14 for k = 1..200."""
    # Maintain explicit per-sample coefficient vector w_k in FP64.
    weights = []
    zero_prod = 1.0
    for k in range(1, 201):
        beta_k = RC.dynamic_ema_beta(k)
        weights = [beta_k * w for w in weights]
        weights.append(1.0 - beta_k)
        zero_prod *= beta_k
        denom = 1.0 - zero_prod
        corr_weights = [w / denom for w in weights]
        s = sum(corr_weights)
        assert abs(s - 1.0) < 1e-14, f"k={k}: weight sum={s:.17g}, err={abs(s - 1.0):.3e}"

    # Also verify router buffer update reproduces the exact same weighted mean on random vectors.
    torch.manual_seed(0)
    cfg = _make_config(hidden_size=16, num_moe_experts=8, topk=2)
    r = _make_router(cfg, "ema_centered")
    samples = [torch.randn(16, dtype=torch.float64) + 3.0 for _ in range(50)]
    w_exact = []
    p_exact = 1.0
    for k, mu_k in enumerate(samples, start=1):
        bk = RC.dynamic_ema_beta(k)
        w_exact = [bk * w for w in w_exact]
        w_exact.append(1.0 - bk)
        p_exact *= bk
        # Update router via step_all_routers_ema_and_telemetry
        r._ensure_accumulators(mu_k.device)
        r._local_sum_fp64.copy_(mu_k * 10.0)
        r._local_count_fp64.fill_(10.0)
        RC.step_all_routers_ema_and_telemetry(r, iteration=k, force_log=False, telemetry_dir=None)
        expected = sum(wk * sk for wk, sk in zip(w_exact, samples)) / (1.0 - p_exact)
        got = r.get_ema_mean_corrected().to(torch.float64)
        max_err = float((got - expected).abs().max().item())
        assert max_err < 1e-5, f"k={k}: max_err={max_err}"
        assert abs(float(r.ema_zero_prod.item()) - p_exact) < 1e-15


@pytest.mark.parametrize("score_fn,use_eb,scale", [
    ("softmax", False, 1.0),
    ("sigmoid", True, 2.5),
])
def test_exact_folding_equivalence(score_fn: str, use_eb: bool, scale: float):
    """Exact equivalence between ema_centered and export_folded_router (fp32)."""
    torch.manual_seed(123)
    cfg = _make_config(
        hidden_size=32,
        num_moe_experts=16,
        topk=4,
        score_function=score_fn,
        enable_expert_bias=use_eb,
        scaling_factor=scale,
        bf16=False,
    )
    r = _make_router(cfg, "ema_centered")
    r.eval()

    # Populate non-trivial common-mode EMA mean & expert_bias.
    with torch.no_grad():
        mu_true = torch.randn(32, dtype=torch.float32) * 2.5 + 1.0
        for k in range(1, 25):
            bk = RC.dynamic_ema_beta(k)
            r.ema_mean.data.copy_((bk * r.ema_mean.double() + (1.0 - bk) * mu_true.double()).float())
            r.ema_zero_prod.data.copy_(r.ema_zero_prod.double() * bk)
            r.ema_step.data.fill_(k)
        if use_eb:
            r.expert_bias.data.copy_(torch.randn(16, dtype=torch.float32) * 0.3)

    if not torch.cuda.is_available() and use_eb:
        from unittest.mock import patch

        with patch("torch.cuda.current_device", return_value=torch.device("cpu")):
            folded = RC.export_folded_router(r)
    else:
        folded = RC.export_folded_router(r)
    folded.eval()

    # Verify folded router strictly puts bias inside gating() and leaves expert_bias identical.
    assert folded.bias is not None and folded.bias.shape == (16,)
    if use_eb:
        assert torch.equal(folded.expert_bias, r.expert_bias), "expert_bias must NOT be modified!"

    # Test with strong common-mode offset in inputs.
    x = torch.randn(16, 4, 32, dtype=torch.float32) + mu_true.view(1, 1, -1)
    with torch.no_grad():
        logits_ref = r.gating(x)
        logits_fold = folded.gating(x)
        probs_ref, map_ref = r(x)
        probs_fold, map_fold = folded(x)

    max_logit_diff = float((logits_ref - logits_fold).abs().max().item())
    max_prob_diff = float((probs_ref - probs_fold).abs().max().item())
    topk_match = float((map_ref == map_fold).all(dim=-1).float().mean().item())
    assert max_logit_diff < 1e-5, f"max_logit_diff={max_logit_diff}"
    assert max_prob_diff < 1e-6, f"max_prob_diff={max_prob_diff}"
    assert topk_match == 1.0, f"topk_match={topk_match}"


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_activation_checkpointing_zero_double_count(use_reentrant: bool):
    """Across 4 microbatches with activation checkpointing, _local_count == exact tokens."""
    torch.manual_seed(7)
    cfg = _make_config(hidden_size=16, num_moe_experts=8, topk=2, bf16=False)
    r = _make_router(cfg, "ema_centered")
    r.train()
    r.reset_temporary_accumulators()

    S, B, d = 8, 2, 16
    num_mbs = 4
    exact_tokens = S * B * num_mbs

    def _router_block(x: torch.Tensor) -> torch.Tensor:
        probs, _ = r(x)
        return probs.sum(dim=-1).view(S, B, 1) * x

    for _ in range(num_mbs):
        x = torch.randn(S, B, d, dtype=torch.float32, requires_grad=True)
        out = torch_ckpt(_router_block, x, use_reentrant=use_reentrant)
        loss = (out ** 2).mean()
        loss.backward()

    got_count = float(r._local_count_fp64.item())
    got_routes = float(r._local_tokens_per_expert_fp64.sum().item())
    assert got_count == float(exact_tokens), (
        f"use_reentrant={use_reentrant}: _local_count={got_count} != exact={exact_tokens}"
    )
    assert got_routes == float(exact_tokens * cfg.moe_router_topk), (
        f"use_reentrant={use_reentrant}: routed_tokens={got_routes} != exact={exact_tokens * cfg.moe_router_topk}"
    )
    assert r._delta_pending_count == 0, (
        f"use_reentrant={use_reentrant}: _delta_pending_count={r._delta_pending_count} != 0"
    )
    assert r._local_delta_sum_fp64 is not None and float(r._local_delta_sum_fp64.abs().sum().item()) >= 0.0


def test_eval_does_not_accumulate_or_step_ema():
    torch.manual_seed(11)
    cfg = _make_config(hidden_size=16, num_moe_experts=8, topk=2)
    r = _make_router(cfg, "ema_centered")
    r.eval()
    r.reset_temporary_accumulators()
    x = torch.randn(8, 2, 16)
    with torch.no_grad():
        r(x)
    assert r._local_count_fp64 is None or float(r._local_count_fp64.item()) == 0.0
    res = RC.step_all_routers_ema_and_telemetry(r, force_log=True, telemetry_dir=None)
    assert res is None
    assert int(r.ema_step.item()) == 0


def test_float16_module_preserves_ema_dtypes():
    """Guard C: Float16Module wrap must keep ema_mean=fp32, ema_zero_prod=fp64, ema_step=int64."""
    cfg = _make_config(
        hidden_size=16,
        num_moe_experts=8,
        topk=2,
        score_function="sigmoid",
        bf16=True,
        enable_expert_bias=True,
    )
    r = _make_router(cfg, "ema_centered")
    wrapped = Float16Module(cfg, r)
    inner = wrapped.module
    assert inner.weight.dtype == torch.bfloat16
    assert inner.ema_mean.dtype == torch.float32
    assert inner.ema_zero_prod.dtype == torch.float64
    assert inner.ema_step.dtype == torch.int64
    assert inner.expert_bias.dtype == torch.float32

    # Also check state_dict roundtrip preserves exact dtypes & values.
    inner.ema_mean.data.fill_(1.25)
    inner.ema_step.data.fill_(7)
    inner.ema_zero_prod.data.fill_(0.42)
    sd = inner.state_dict()
    assert sd["ema_mean"].dtype == torch.float32
    assert sd["ema_zero_prod"].dtype == torch.float64
    assert sd["ema_step"].dtype == torch.int64

    r2 = _make_router(cfg, "ema_centered")
    w2 = Float16Module(cfg, r2)
    w2.module.load_state_dict(sd, strict=True)
    assert w2.module.ema_mean.dtype == torch.float32
    assert w2.module.ema_zero_prod.dtype == torch.float64
    assert w2.module.ema_step.dtype == torch.int64
    assert int(w2.module.ema_step.item()) == 7
    assert abs(float(w2.module.ema_zero_prod.item()) - 0.42) < 1e-15


def test_guard_d_catches_router_in_muon():
    cfg = _make_config(hidden_size=16, num_moe_experts=8, topk=2)
    r = _make_router(cfg, "ema_centered")
    bad_opt = SimpleNamespace(param_groups=[{"params": [r.weight], "use_muon": True}])
    with pytest.raises(AssertionError, match="Guard D FAILED"):
        RC.assert_routers_in_adamw(r, bad_opt)

    good_opt = SimpleNamespace(
        param_groups=[
            {"params": [torch.nn.Parameter(torch.zeros(4, 4))], "use_muon": True},
            {"params": [r.weight], "use_muon": False},
        ]
    )
    info = RC.assert_routers_in_adamw(r, good_opt)
    assert info["muon_router_matches"] == 0
    assert info["adamw_router_matches"] == 1


@pytest.mark.parametrize("mode", ["baseline", "batch_mean_centered", "ema_centered"])
def test_exact_router_grad_termA_termB_identity(mode: str):
    """Verify exact scale identity: G_A = outer(S_delta, mu_eff_in) gives
    G_B = G - G_A == sum_t delta_t (h_eff_t - mu_eff_in)^T to < 1e-12 in FP64,
    and termA_frob_share < 1e-12 for batch_mean_centered!
    """
    torch.manual_seed(99)
    cfg = _make_config(hidden_size=16, num_moe_experts=8, topk=2, bf16=False)
    cfg.moe_router_dtype = "fp64"
    r = _make_router(cfg, mode)
    r.weight.data = r.weight.data.double()
    r.train()
    r.reset_temporary_accumulators()

    if mode == "ema_centered":
        with torch.no_grad():
            r.ema_mean.data.copy_(torch.randn(16, dtype=torch.float32) * 0.5)
            r.ema_zero_prod.data.fill_(0.5)
            r.ema_step.data.fill_(5)

    # Strong common-mode offset in inputs across 2 microbatches (non-zero mean!).
    mu_shift = torch.randn(1, 1, 16, dtype=torch.float64) * 3.0 + 2.0
    xs = [torch.randn(8, 2, 16, dtype=torch.float64) + mu_shift for _ in range(2)]
    all_h = torch.cat([x.reshape(-1, 16) for x in xs], dim=0)
    mu_batch = all_h.mean(dim=0)

    # Capture per-microbatch raw logits grad to compute independent exact reference G_B.
    captured_deltas = []
    captured_h_eff = []
    mu_corr_pre = r.get_ema_mean_corrected().to(torch.float64)

    for x in xs:
        x_in = x.clone().requires_grad_(True)
        logits = r.gating(x_in)
        w_target = torch.randn_like(logits)
        loss = (logits * w_target).sum() * 0.03125  # arbitrary loss scaling
        loss.backward()
        delta = w_target * 0.03125
        captured_deltas.append(delta.reshape(-1, 8))
        if mode == "baseline":
            captured_h_eff.append(x.reshape(-1, 16))
        elif mode == "batch_mean_centered":
            mb_mu = x.reshape(-1, 16).mean(dim=0)
            captured_h_eff.append(x.reshape(-1, 16) - mb_mu)
        else:
            captured_h_eff.append(x.reshape(-1, 16) - mu_corr_pre)

    # Run telemetry BEFORE resetting grads.
    s_delta_before_reset = r._local_delta_sum_fp64.clone()
    rec = RC.step_all_routers_ema_and_telemetry(r, iteration=1, force_log=True, telemetry_dir=None)
    assert rec is not None

    if mode == "baseline":
        mu_eff_in = mu_batch
    elif mode == "batch_mean_centered":
        mu_eff_in = torch.zeros_like(mu_batch)
    else:
        mu_eff_in = mu_batch - mu_corr_pre

    deltas = torch.cat(captured_deltas, dim=0)
    h_eff = torch.cat(captured_h_eff, dim=0)
    ref_s_delta = deltas.sum(dim=0)
    ref_g = deltas.t() @ h_eff
    ref_ga = torch.outer(ref_s_delta, mu_eff_in)
    ref_gb = deltas.t() @ (h_eff - mu_eff_in)

    assert (s_delta_before_reset - ref_s_delta).abs().max().item() < 1e-12
    assert (r.weight.grad - ref_g).abs().max().item() < 1e-12
    g_b_from_decomp = r.weight.grad - torch.outer(s_delta_before_reset, mu_eff_in)
    assert (g_b_from_decomp - ref_gb).abs().max().item() < 1e-12

    expected_share = float((ref_ga.norm() ** 2 / max(ref_g.norm() ** 2, 1e-24)).item())
    assert abs(rec["router_termA_frob_share"][0] - expected_share) < 1e-12
    if mode == "batch_mean_centered":
        assert rec["router_termA_frob_share"][0] < 1e-12
    else:
        assert rec["router_termA_frob_share"][0] > 0.1


def _dp2_worker(rank: int, world_size: int, port: int, result_queue):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # 1. P0-1 Test: Guard D with DistributedOptimizer shard ownership where
        #    rank 0 owns 0/2 routers and rank 1 owns 2/2 routers!
        cfg = _make_config(hidden_size=16, num_moe_experts=8, topk=2, bf16=False)
        cfg.moe_router_dtype = "fp64"
        r0 = _make_router(cfg, "learnable_bias")
        r1 = _make_router(cfg, "learnable_bias")
        r0.set_layer_number(1)
        r1.set_layer_number(2)
        with torch.no_grad():
            torch.manual_seed(777)
            r0.weight.data = (torch.randn(8, 16) * 0.1).double()
            r1.weight.data = (torch.randn(8, 16) * 0.1).double()
            r0.bias.data = torch.zeros(8, dtype=torch.float32)
            r1.bias.data = torch.zeros(8, dtype=torch.float32)
        model = torch.nn.ModuleList([r0, r1])

        if rank == 0:
            # Rank 0 owns 0 router weights & 0 router biases, but sees 1 Muon group!
            fake_opt = SimpleNamespace(
                optimizer=SimpleNamespace(
                    param_groups=[
                        {"params": [], "use_muon": True},
                        {"params": [], "use_muon": False},
                    ]
                ),
                model_float16_groups=[
                    [torch.nn.Parameter(torch.zeros(4, 4))],
                    [],
                ],
                model_fp32_groups=[
                    [],
                    [],
                ],
            )
        else:
            # Rank 1 owns both router weights (bf16/float16 slot) AND both router biases (fp32 slot)
            fake_opt = SimpleNamespace(
                optimizer=SimpleNamespace(
                    param_groups=[
                        {"params": [], "use_muon": True},
                        {"params": [], "use_muon": False},
                    ]
                ),
                model_float16_groups=[
                    [],
                    [r0.weight, r1.weight],
                ],
                model_fp32_groups=[
                    [],
                    [r0.bias, r1.bias],
                ],
            )

        guard_summary = RC.assert_routers_in_adamw(model, fake_opt)
        assert guard_summary["adamw_router_matches"] == 2
        assert guard_summary["muon_router_matches"] == 0
        if rank == 0:
            assert guard_summary["local_adamw_router_matches"] == 0

        # 2. P0-2 Test: Exact DP-averaged router grads captured BEFORE reduce_scatter
        #    leaves non-owned main_grad as un-reduced 1/DP * G_local_rank0!
        # Use intentionally distinct strong shifts on rank 0 vs rank 1 so local != global!
        torch.manual_seed(1000 + rank)
        shift = torch.full((1, 1, 16), 3.0 if rank == 0 else -1.0, dtype=torch.float64)
        x = torch.randn(4, 2, 16, dtype=torch.float64) + shift
        target_w = torch.randn(4, 2, 8, dtype=torch.float64) + (0.5 if rank == 0 else 0.1)

        for r in (r0, r1):
            r.train()
            r.reset_temporary_accumulators()
            r.weight.grad = None
            r.bias.grad = None

        h1 = r0.gating(x)
        h2 = r1.gating(h1.sum(dim=-1, keepdim=True).expand(-1, -1, 16) * 0.05 + x)
        loss = (h1 * target_w).sum() * 0.01 + (h2 * target_w).sum() * 0.02
        loss.backward()

        # Copy un-reduced local grads into main_grad (matching Megatron DDP before finalize_model_grads).
        for r in (r0, r1):
            r.weight.main_grad = r.weight.grad.detach().clone()
            r.bias.main_grad = r.bias.grad.detach().clone()

        # Compute reference global DP-averaged grads via explicit all_reduce(SUM)/world_size.
        ref_gw = [r.weight.main_grad.double().clone() for r in (r0, r1)]
        ref_gb = [r.bias.main_grad.double().clone() for r in (r0, r1)]
        for t in ref_gw + ref_gb:
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            t.div_(float(world_size))

        # Capture P0-2 pre-finalize reduced grads!
        red_w, red_b = RC.gather_dp_averaged_router_grads(model)

        # Simulate Megatron finalize_model_grads reduce_scatter leaving rank 0's main_grad
        # corrupted to 1/DP * G_local_rank0!
        for r in (r0, r1):
            r.weight.main_grad.mul_(1.0 / float(world_size))
            r.bias.main_grad.mul_(1.0 / float(world_size))

        rec = RC.step_all_routers_ema_and_telemetry(
            model,
            iteration=1,
            force_log=True,
            telemetry_dir=None,
            reduced_weight_grads=red_w,
            reduced_bias_grads=red_b,
        )

        # Check exact DP-averaged norm, termA_frob_share <= 1.0, and bias_grad == delta_mean!
        if rank == 0:
            errs = {}
            for i in range(2):
                ref_gn = float(ref_gw[i].norm().item())
                ref_bn = float(ref_gb[i].norm().item())
                errs[f"L{i}_g_err"] = abs(rec["router_grad_norm"][i] - ref_gn)
                errs[f"L{i}_b_err"] = abs(rec["router_bias_grad_norm"][i] - ref_bn)
                errs[f"L{i}_b_vs_delta"] = abs(
                    rec["router_bias_grad_norm"][i] - rec["router_delta_mean_norm"][i]
                )
                errs[f"L{i}_share"] = rec["router_termA_frob_share"][i]
                assert rec["router_termA_frob_share"][i] <= 1.0 + 1e-6
            result_queue.put(("OK", errs))
    finally:
        dist.destroy_process_group()


def test_dp2_sharded_guard_d_and_pre_finalize_router_grads():
    """Verify P0-1 & P0-2 fixes on a real 2-rank gloo distributed process group."""
    import socket
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_dp2_worker, args=(2, port, q), nprocs=2, join=True)
    status, errs = q.get(timeout=10)
    assert status == "OK"
    for i in range(2):
        assert errs[f"L{i}_g_err"] < 1e-6, errs
        assert errs[f"L{i}_b_err"] < 1e-6, errs
        assert errs[f"L{i}_b_vs_delta"] < 1e-6, errs
        assert 0.0 <= errs[f"L{i}_share"] <= 1.0 + 1e-6, errs


def test_d1024_hadamard_and_router_guard_d(tmp_path):
    """Verify HadamardRotator(1024, bf16, impl='dense') parity, zero params/state,
    fast_triton ValueError regression guard, Guard D with 16 routers, and
    build_torchrun_cmd for Wave 3 vs unchanged Wave 1/2."""
    import dataclasses
    import run_moe_router_cloud_queue as Q
    from megatron.core.transformer.hadamard import HadamardRotator, hadamard_transform_plan

    # 1. Confirm d=1024 plan is pure Sylvester; fast_triton either raises ValueError
    #    (frozen archive) or gracefully falls back to impl='fast' (release repo).
    plan = hadamard_transform_plan(1024)
    assert plan == (("sylvester", 1024),), f"Unexpected plan: {plan}"
    try:
        rot_fb = HadamardRotator(1024, dtype=torch.bfloat16, impl="fast_triton")
    except ValueError as exc:
        assert "fast_triton" in str(exc)
    else:
        assert rot_fb.impl == "fast", f"Expected fallback to 'fast', got {rot_fb.impl!r}"

    # 2. Verify zero parameters and zero persistent state_dict keys.
    rot_dense_bf16 = HadamardRotator(1024, dtype=torch.bfloat16, impl="dense")
    rot_fast_bf16 = HadamardRotator(1024, dtype=torch.bfloat16, impl="fast")
    assert list(rot_dense_bf16.parameters()) == []
    assert list(rot_dense_bf16.state_dict().keys()) == []

    # 3. Fwd + bwd parity (bf16 and fp32).
    torch.manual_seed(2027)
    x_bf16 = torch.randn(4, 1024, dtype=torch.bfloat16)
    xd = x_bf16.clone().detach().requires_grad_(True)
    xf = x_bf16.clone().detach().requires_grad_(True)
    yd = rot_dense_bf16(xd)
    yf = rot_fast_bf16(xf)
    g_out = torch.randn_like(yd)
    (yd * g_out).sum().backward()
    (yf * g_out).sum().backward()
    assert yd.dtype == torch.bfloat16
    fwd_diff = (yd.float() - yf.float()).abs()
    bwd_diff = (xd.grad.float() - xf.grad.float()).abs()
    assert float(fwd_diff.max().item()) <= 5e-2, f"bf16 fwd max_diff={fwd_diff.max().item()}"
    assert float(fwd_diff.mean().item()) <= 1e-2, f"bf16 fwd mean_diff={fwd_diff.mean().item()}"
    assert float(bwd_diff.max().item()) <= 5e-2, f"bf16 bwd max_diff={bwd_diff.max().item()}"
    assert float(bwd_diff.mean().item()) <= 1e-2, f"bf16 bwd mean_diff={bwd_diff.mean().item()}"

    rot_dense_fp32 = HadamardRotator(1024, dtype=torch.float32, impl="dense")
    rot_fast_fp32 = HadamardRotator(1024, dtype=torch.float32, impl="fast")
    x_fp32 = torch.randn(4, 1024, dtype=torch.float32)
    xd32 = x_fp32.clone().detach().requires_grad_(True)
    xf32 = x_fp32.clone().detach().requires_grad_(True)
    yd32 = rot_dense_fp32(xd32)
    yf32 = rot_fast_fp32(xf32)
    g32 = torch.randn_like(yd32)
    (yd32 * g32).sum().backward()
    (yf32 * g32).sum().backward()
    assert float((yd32 - yf32).abs().max().item()) < 1e-5
    assert float((xd32.grad - xf32.grad).abs().max().item()) < 1e-5

    # 4. Guard D with 16 routers (d=1024) + HadamardRotator(1024, bf16, 'dense').
    cfg = _make_config(
        hidden_size=1024,
        num_moe_experts=8,
        topk=2,
        score_function="sigmoid",
        enable_expert_bias=True,
        bf16=True,
    )
    routers = []
    for i in range(16):
        r = _make_router(cfg, "ema_centered")
        r.set_layer_number(i + 1)
        routers.append(r)
    model = torch.nn.ModuleList(list(routers) + [rot_dense_bf16])
    dummy_muon_param = torch.nn.Parameter(torch.zeros(4, 4))
    good_opt = SimpleNamespace(
        param_groups=[
            {"params": [dummy_muon_param], "use_muon": True},
            {"params": [r.weight for r in routers], "use_muon": False},
        ]
    )
    info = RC.assert_routers_in_adamw(model, good_opt)
    assert info["adamw_router_matches"] == 16
    assert info["muon_router_matches"] == 0

    # 5. build_torchrun_cmd checks using isolated tmp_path (never touch live runs/).
    orig_runs_root = Q.RUNS_ROOT
    try:
        Q._set_runs_root(tmp_path / "runs")
        assert len(Q.WAVE1_ARMS) == 4
        assert len(Q.WAVE2_ARMS) == 4
        assert len(Q.WAVE3_ARMS) == 4
        assert len(Q.WAVE4_ARMS) == 4
        assert len(Q.ALL_ARMS) == 16

        for arm in Q.WAVE1_ARMS + Q.WAVE2_ARMS:
            assert arm.hadamard_lm_head is False
            cmd = Q.build_torchrun_cmd(arm, master_port=29500)
            assert "--hadamard-lm-head" not in cmd
            assert "--hadamard-transform-impl" not in cmd

        expected_w3 = {
            "w3_hadasmooth_sigmoid_alf": ("baseline", "sigmoid", "seq_aux_loss", "0.0001", True),
            "w3_hadasmooth_ema_sigmoid_alf": ("ema_centered", "sigmoid", "seq_aux_loss", "0.0001", True),
            "w3_hadasmooth_softmax_aux": ("baseline", "softmax", "aux_loss", "0.01", False),
            "w3_hadasmooth_ema_softmax_aux": ("ema_centered", "softmax", "aux_loss", "0.01", False),
        }
        assert {a.name for a in Q.WAVE3_ARMS} == set(expected_w3.keys())
        for arm in Q.WAVE3_ARMS:
            mode, sfn, lbt, aux, use_eb = expected_w3[arm.name]
            assert arm.wave == 3
            assert arm.centering_mode == mode
            assert arm.score_function == sfn
            assert arm.load_balancing_type == lbt
            assert str(arm.aux_loss_coeff) == aux
            assert arm.enable_expert_bias is use_eb
            assert arm.hadamard_lm_head is True
            assert arm.hadamard_transform_impl == "dense"
            cmd = Q.build_torchrun_cmd(arm, master_port=29500)
            idx = cmd.index("--hadamard-lm-head")
            assert cmd[idx + 1 : idx + 3] == ["--hadamard-transform-impl", "dense"]
            assert "fast_triton" not in cmd

        bad_arm = dataclasses.replace(Q.WAVE3_ARMS[0], hadamard_transform_impl="fast_triton")
        with pytest.raises(ValueError, match="fast_triton"):
            Q.build_torchrun_cmd(bad_arm, master_port=29500)
    finally:
        Q._set_runs_root(orig_runs_root)


def test_wave3_execve_handoff_2rank_torchrun(tmp_path, monkeypatch):
    """Real 2-rank CPU gloo torchrun end-to-end test of:
      w2_mock -> barrier -> destroy_process_group -> rank 1 exit 0 ->
      rank 0 os.execve -> run_moe_router_cloud_queue.py --waves 3 --drain --runs-root <tmp> ->
      inner 2-rank gloo torchrun on a fresh port -> w3_mock/COMPLETED.json -> outer torchrun exit 0,
    plus negative safety guard checks and direct --waves 3 --drain CLI checks.
    """
    import json
    import socket
    import subprocess
    import run_moe_router_cloud_queue as Q
    import pretrain_moe_router as PM

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    # A. Verify all 5 negative safety guards return False and never call os.execve.
    execve_calls = []
    monkeypatch.setattr(os, "execve", lambda *a, **kw: execve_calls.append((a, kw)))
    runs_neg = tmp_path / "neg_runs"
    w2_neg = runs_neg / "w2_neg"
    (w2_neg / "ckpts").mkdir(parents=True, exist_ok=True)
    (w2_neg / "ckpts" / "latest_checkpointed_iteration.txt").write_text("9536\n", encoding="utf-8")

    # Guard 1: non-w2 arm
    monkeypatch.delenv("MOE_WAVE3_CHAINED", raising=False)
    monkeypatch.setenv("MOE_ALLOW_SHORT_HANDOFF_TEST", "1")
    monkeypatch.setenv("MOE_WAVE3_RUNS_ROOT", str(runs_neg))
    w1_neg = runs_neg / "w1_neg"
    (w1_neg / "ckpts").mkdir(parents=True, exist_ok=True)
    (w1_neg / "ckpts" / "latest_checkpointed_iteration.txt").write_text("9536\n", encoding="utf-8")
    RC._RUNTIME_CFG.update(telemetry_dir=str(w1_neg), save_dir=str(w1_neg / "ckpts"), train_iters=9536)
    assert PM._maybe_execve_wave3_handoff(world_size=8) is False

    # Guard 2: MOE_WAVE3_CHAINED=1 recursion breaker
    RC._RUNTIME_CFG.update(telemetry_dir=str(w2_neg), save_dir=str(w2_neg / "ckpts"), train_iters=9536)
    monkeypatch.setenv("MOE_WAVE3_CHAINED", "1")
    assert PM._maybe_execve_wave3_handoff(world_size=8) is False
    monkeypatch.delenv("MOE_WAVE3_CHAINED", raising=False)

    # Guard 3: STOP_FILE present
    stop_flag = runs_neg / ".cloud_stop.flag"
    stop_flag.write_text("", encoding="utf-8")
    assert PM._maybe_execve_wave3_handoff(world_size=8) is False
    stop_flag.unlink()

    # Guard 4a: incomplete checkpoint
    (w2_neg / "ckpts" / "latest_checkpointed_iteration.txt").write_text("5000\n", encoding="utf-8")
    assert PM._maybe_execve_wave3_handoff(world_size=8) is False

    # Guard 4b: non-9536 train_iters without test override
    (w2_neg / "ckpts" / "latest_checkpointed_iteration.txt").write_text("10\n", encoding="utf-8")
    monkeypatch.delenv("MOE_ALLOW_SHORT_HANDOFF_TEST", raising=False)
    RC._RUNTIME_CFG.update(telemetry_dir=str(w2_neg), save_dir=str(w2_neg / "ckpts"), train_iters=10)
    assert PM._maybe_execve_wave3_handoff(world_size=8) is False

    # Guard 5: world_size != 8 without test override
    (w2_neg / "ckpts" / "latest_checkpointed_iteration.txt").write_text("9536\n", encoding="utf-8")
    RC._RUNTIME_CFG.update(telemetry_dir=str(w2_neg), save_dir=str(w2_neg / "ckpts"), train_iters=9536)
    assert PM._maybe_execve_wave3_handoff(world_size=2) is False
    assert execve_calls == []

    # B. Direct real CLI test: --waves 3 --drain exits 0 immediately when all wave-3 arms are done.
    runs_cli = tmp_path / "cli_runs"
    dummy_tok = tmp_path / "dummy_tok"
    dummy_tok.mkdir(parents=True, exist_ok=True)
    dummy_data = tmp_path / "dummy_data"
    dummy_data.mkdir(parents=True, exist_ok=True)
    (dummy_data / "fineweb_text_document_31_text_document.idx").write_bytes(b"")
    for arm in Q.WAVE3_ARMS:
        ad = runs_cli / arm.name
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "COMPLETED.json").write_text(json.dumps({"arm": arm.name}) + "\n", encoding="utf-8")
    cli_env = os.environ.copy()
    cli_env["CUDA_VISIBLE_DEVICES"] = ""
    cli_env["PYTHONDONTWRITEBYTECODE"] = "1"
    cli_env["TOKENIZER_PATH"] = str(dummy_tok)
    cli_env["DATA_DIR"] = str(dummy_data)
    cli_res = subprocess.run(
        [
            sys.executable,
            "-u",
            os.path.join(EXT_DIR, "run_moe_router_cloud_queue.py"),
            "--waves",
            "3",
            "--drain",
            "--runs-root",
            str(runs_cli),
        ],
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert cli_res.returncode == 0, f"stdout={cli_res.stdout}\nstderr={cli_res.stderr}"
    assert "COMPLETED" in cli_res.stdout

    # C. Real 2-rank CPU gloo torchrun -> Rank 0 os.execve -> queue_shim(run_moe_router_cloud_queue) -> inner 2-rank torchrun.
    runs_e2e = tmp_path / "e2e_runs"
    w2_dir = runs_e2e / "w2_mock"
    w2_ckpts = w2_dir / "ckpts"
    w2_ckpts.mkdir(parents=True, exist_ok=True)
    outer_port = _free_port()

    inner_worker = tmp_path / "inner_worker.py"
    inner_worker.write_text(
        f"""
import json, os, sys
from pathlib import Path
import torch.distributed as dist

dist.init_process_group(backend="gloo")
rank = dist.get_rank()
world = dist.get_world_size()
dist.barrier()
if rank == 0:
    runs = Path(sys.argv[1])
    w3_ckpts = runs / "w3_mock" / "ckpts"
    w3_ckpts.mkdir(parents=True, exist_ok=True)
    (w3_ckpts / "latest_checkpointed_iteration.txt").write_text("1\\n", encoding="utf-8")
    (runs / "inner_meta.json").write_text(
        json.dumps({{
            "inner_port": int(os.environ["MASTER_PORT"]),
            "world": world,
            "pid": os.getpid(),
            "parent_pid": os.getppid(),
            "chained_env": os.environ.get("MOE_WAVE3_CHAINED"),
        }}) + "\\n",
        encoding="utf-8",
    )
dist.barrier()
dist.destroy_process_group()
""",
        encoding="utf-8",
    )

    queue_shim = tmp_path / "queue_shim.py"
    queue_shim.write_text(
        f"""
import json, os, socket, sys
from pathlib import Path

ext_dir = {EXT_DIR!r}
if ext_dir not in sys.path:
    sys.path.insert(0, ext_dir)
import run_moe_router_cloud_queue as Q

# Record post-execve argv and env hygiene immediately before running Q.main().
runs_root = Path({str(runs_e2e)!r})
runs_root.mkdir(parents=True, exist_ok=True)
bad_exact = [
    k for k in (
        "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
        "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE",
        "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT", "NCCL_COMM_ID",
    )
    if k in os.environ
]
bad_prefix = [
    k for k in os.environ
    if k.startswith(("TORCHELASTIC_", "TORCH_ELASTIC_", "RDZV_"))
]
(runs_root / "handoff_env_check.json").write_text(
    json.dumps({{
        "argv": sys.argv[1:],
        "pid": os.getpid(),
        "chained": os.environ.get("MOE_WAVE3_CHAINED"),
        "bad_exact": bad_exact,
        "bad_prefix": bad_prefix,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "preserved_sentinel": os.environ.get("PRESERVED_SENTINEL"),
        "nccl_ib_disable": os.environ.get("NCCL_IB_DISABLE"),
    }}) + "\\n",
    encoding="utf-8",
)

# Restrict to a single mock wave-3 arm using a real inner 2-rank gloo torchrun on a fresh port.
mock_w3 = Q.ArmSpec(
    name="w3_mock",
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
)
Q.WAVE3_ARMS = (mock_w3,)
Q.ALL_ARMS = (mock_w3,)
Q.TOTAL_ITERS = 1
Q._count_visible_gpus = lambda: 2

def _mock_cmd(arm, nproc_per_node=2, ep_size=2, **kwargs):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    return [
        sys.executable, "-m", "torch.distributed.run",
        "--nproc_per_node=2", "--nnodes=1", "--node_rank=0",
        "--master_addr=127.0.0.1", f"--master_port={{port}}",
        {str(inner_worker)!r}, str(Q.RUNS_ROOT),
    ]

Q.build_torchrun_cmd = _mock_cmd
Q.main()
""",
        encoding="utf-8",
    )

    outer_worker = tmp_path / "outer_worker.py"
    outer_worker.write_text(
        f"""
import json, os, sys
from pathlib import Path
import torch.distributed as dist

ext_dir = {EXT_DIR!r}
archive_root = {ARCHIVE_ROOT!r}
for p in (ext_dir, archive_root):
    if p not in sys.path:
        sys.path.insert(0, p)

import router_centering as RC
import pretrain_moe_router as PM

dist.init_process_group(backend="gloo")
rank = dist.get_rank()
world = dist.get_world_size()
w2_dir = Path({str(w2_dir)!r})
w2_ckpts = w2_dir / "ckpts"
RC._RUNTIME_CFG["telemetry_dir"] = str(w2_dir)
RC._RUNTIME_CFG["save_dir"] = str(w2_ckpts)
RC._RUNTIME_CFG["train_iters"] = 1

if rank == 0:
    w2_ckpts.mkdir(parents=True, exist_ok=True)
    (w2_ckpts / "latest_checkpointed_iteration.txt").write_text("1\\n", encoding="utf-8")
    (w2_dir / "outer_rank0_pid.txt").write_text(str(os.getpid()), encoding="utf-8")

dist.barrier()
dist.destroy_process_group()
if rank != 0:
    sys.stdout.flush()
    sys.stderr.flush()
    raise SystemExit(0)

# Inject extra sentinel env vars that must be scrubbed vs preserved across os.execve.
os.environ["TORCHELASTIC_TEST_SENTINEL"] = "should_scrub"
os.environ["RDZV_TEST_SENTINEL"] = "should_scrub"
os.environ["NCCL_COMM_ID"] = "127.0.0.1:12345"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["PRESERVED_SENTINEL"] = "keep_me"

PM._maybe_execve_wave3_handoff(world_size=world)
raise RuntimeError("os.execve unexpectedly returned!")
""",
        encoding="utf-8",
    )

    e2e_env = os.environ.copy()
    e2e_env["CUDA_VISIBLE_DEVICES"] = ""
    e2e_env["PYTHONDONTWRITEBYTECODE"] = "1"
    e2e_env["PYTHONPATH"] = f"{ARCHIVE_ROOT}:{EXT_DIR}"
    e2e_env["MOE_ALLOW_SHORT_HANDOFF_TEST"] = "1"
    e2e_env["MOE_WAVE3_RUNS_ROOT"] = str(runs_e2e)
    e2e_env["MOE_WAVE3_QUEUE_SCRIPT"] = str(queue_shim)
    e2e_env["TOKENIZER_PATH"] = str(dummy_tok)
    e2e_env["DATA_DIR"] = str(dummy_data)
    e2e_env.pop("MOE_WAVE3_CHAINED", None)

    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=2",
            "--nnodes=1",
            "--node_rank=0",
            "--master_addr=127.0.0.1",
            f"--master_port={outer_port}",
            str(outer_worker),
        ],
        env=e2e_env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res.returncode == 0, f"outer torchrun failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    outer_r0_pid = int((w2_dir / "outer_rank0_pid.txt").read_text(encoding="utf-8").strip())
    w2_done = json.loads((w2_dir / "COMPLETED.json").read_text(encoding="utf-8"))
    assert w2_done["arm"] == "w2_mock"
    assert w2_done["wave"] == 2
    assert w2_done["final_iter"] == 1
    assert w2_done["chained_to_wave3"] is True

    env_check = json.loads((runs_e2e / "handoff_env_check.json").read_text(encoding="utf-8"))
    assert env_check["argv"] == ["--waves", "1,3,4", "--drain", "--runs-root", str(runs_e2e)]
    assert env_check["pid"] == outer_r0_pid  # os.execve kept exact Rank 0 OS PID!
    assert env_check["chained"] == "1"
    assert env_check["bad_exact"] == [], env_check
    assert env_check["bad_prefix"] == [], env_check
    assert env_check["cuda_visible_devices"] == ""
    assert env_check["preserved_sentinel"] == "keep_me"
    assert env_check["nccl_ib_disable"] == "1"

    inner_meta = json.loads((runs_e2e / "inner_meta.json").read_text(encoding="utf-8"))
    assert inner_meta["inner_port"] != outer_port
    assert inner_meta["world"] == 2
    assert inner_meta["chained_env"] == "1"

    w3_done = json.loads((runs_e2e / "w3_mock" / "COMPLETED.json").read_text(encoding="utf-8"))
    assert w3_done["arm"] == "w3_mock"
    assert w3_done["wave"] == 3
    assert w3_done["final_iter"] == 1
    assert list((runs_e2e / ".locks").iterdir()) == []


def test_safe_gating_linear_never_passes_bias_to_te(monkeypatch):
    """Regression test: _safe_gating_linear must always pass bias=None to
    router_gating_linear on CUDA and add bias in router_dtype outside the GEMM."""
    torch.manual_seed(2027)
    cfg = _make_config(hidden_size=32, num_moe_experts=8, topk=2, bf16=True)
    r = _make_router(cfg, "learnable_bias")

    inp_cpu = torch.randn(4, 3, 32, dtype=torch.bfloat16)
    w_cpu = r.weight.detach().clone().bfloat16()
    b_zero = torch.zeros(8, dtype=torch.float32)
    b_rand = torch.randn(8, dtype=torch.float32, requires_grad=True)

    # 1. CPU fallback exactness: zero bias == None, random fp32 bias exact fwd + bwd.
    y_none = r._safe_gating_linear(inp_cpu, w_cpu, None, torch.float32)
    y_zero = r._safe_gating_linear(inp_cpu, w_cpu, b_zero, torch.float32)
    assert float((y_zero - y_none).abs().max().item()) == 0.0

    y_bias = r._safe_gating_linear(inp_cpu, w_cpu, b_rand, torch.float32)
    assert y_bias.dtype == torch.float32
    assert float(((y_bias - y_none) - b_rand).abs().max().item()) < 1e-6
    g_out = torch.randn_like(y_bias)
    (y_bias * g_out).sum().backward()
    ref_gb = g_out.sum(dim=(0, 1))
    rel_gb = float((b_rand.grad - ref_gb).abs().max().item() / ref_gb.abs().max().item())
    assert rel_gb < 1e-5, f"rel_gb={rel_gb}"

    # 2. CUDA branch spy: verify router_gating_linear receives bias=None and bias is
    #    added in router_dtype outside the GEMM with exact fp32 autograd.
    seen_bias_args = []

    def _spy_router_gating_linear(inp, weight, bias, router_dtype):
        seen_bias_args.append(bias)
        return torch.matmul(inp._t.to(router_dtype), weight.to(router_dtype).t())

    class _FakeCudaInput:
        is_cuda = True

        def __init__(self, t: torch.Tensor):
            self._t = t

    monkeypatch.setattr(RC, "router_gating_linear", _spy_router_gating_linear)
    fake_inp = _FakeCudaInput(inp_cpu)
    b_rand2 = torch.randn(8, dtype=torch.float32, requires_grad=True)
    y_cuda_none = r._safe_gating_linear(fake_inp, w_cpu, None, torch.float32)
    y_cuda_zero = r._safe_gating_linear(fake_inp, w_cpu, b_zero, torch.float32)
    y_cuda_bias = r._safe_gating_linear(fake_inp, w_cpu, b_rand2, torch.float32)
    assert seen_bias_args == [None, None, None], f"Expected bias=None always, got {seen_bias_args}"
    assert float((y_cuda_zero - y_cuda_none).abs().max().item()) == 0.0
    assert float(((y_cuda_bias - y_cuda_none) - b_rand2).abs().max().item()) < 1e-6
    (y_cuda_bias * g_out).sum().backward()
    rel_gb2 = float((b_rand2.grad - ref_gb).abs().max().item() / ref_gb.abs().max().item())
    assert rel_gb2 < 1e-5, f"rel_gb2={rel_gb2}"


def test_guard_c_protects_alf_and_hadamard_buffers():
    """[P1-1] & Wave 4 Guard C: Float16Module must keep local_tokens_per_expert,
    global_tokens_per_expert, ga_steps, and _hadamard_mat strictly in float32."""
    cfg_alf = _make_config(
        hidden_size=16,
        num_moe_experts=8,
        topk=2,
        score_function="sigmoid",
        bf16=True,
        enable_expert_bias=True,
        load_balancing_type="global_aux_loss",
        aux_loss_coeff=1e-4,
    )
    if not torch.cuda.is_available():
        from unittest.mock import patch

        with patch("torch.cuda.current_device", return_value=torch.device("cpu")):
            r_alf = RC.TokenMeanCenteredTopKRouter(
                config=cfg_alf,
                pg_collection=_dummy_pg(),
                is_mtp_layer=False,
                centering_mode="ema_centered",
            )
    else:
        r_alf = RC.TokenMeanCenteredTopKRouter(
            config=cfg_alf,
            pg_collection=_dummy_pg(),
            is_mtp_layer=False,
            centering_mode="ema_centered",
        )
    wrapped_alf = Float16Module(cfg_alf, r_alf)
    inner_alf = wrapped_alf.module
    assert inner_alf.weight.dtype == torch.bfloat16
    assert inner_alf.expert_bias.dtype == torch.float32
    assert inner_alf.local_tokens_per_expert.dtype == torch.float32
    assert inner_alf.global_tokens_per_expert.dtype == torch.float32
    assert inner_alf.ga_steps.dtype == torch.float32
    # Also verify explicit .bfloat16() call keeps all protected buffers in fp32.
    inner_alf.bfloat16()
    assert inner_alf.local_tokens_per_expert.dtype == torch.float32
    assert inner_alf.global_tokens_per_expert.dtype == torch.float32
    assert inner_alf.ga_steps.dtype == torch.float32

    # Non-power-of-two d=12 (Paley H_12) where bf16 cast would corrupt entries.
    cfg_had = _make_config(hidden_size=12, num_moe_experts=4, topk=2, bf16=True)
    r_had = _make_router(cfg_had, "hadamard_router")
    wrapped_had = Float16Module(cfg_had, r_had)
    inner_had = wrapped_had.module
    assert inner_had.weight.dtype == torch.bfloat16
    assert inner_had._hadamard_mat.dtype == torch.float32
    inner_had.bfloat16()
    assert inner_had._hadamard_mat.dtype == torch.float32


def test_hadamard_router_fwd_bwd_telemetry_and_fold():
    """Verify hadamard_router mode: zero extra params/state_dict keys, exact ||H mu||_2 == ||mu||_2,
    exact fwd/bwd vs (x @ H.T) @ W_r.T, exact FP64 Term-A/B telemetry in rotated basis,
    and exact offline folding W_deploy = W_r @ H."""
    torch.manual_seed(404)
    # 1. FP64 exactness, telemetry Term-A/B decomposition, and zero persistent buffer keys.
    cfg = _make_config(hidden_size=16, num_moe_experts=8, topk=2, bf16=False)
    cfg.moe_router_dtype = "fp64"
    r_base = _make_router(cfg, "baseline")
    r = _make_router(cfg, "hadamard_router")
    r.weight.data = r.weight.data.double()
    assert r.bias is None
    assert r.ema_mean is None
    assert set(r.state_dict().keys()) == set(r_base.state_dict().keys())
    assert sum(p.numel() for p in r.parameters()) == sum(p.numel() for p in r_base.parameters())

    H64 = r._hadamard_mat.to(torch.float64)
    mu_shift = torch.randn(1, 1, 16, dtype=torch.float64) * 3.0 + 2.0
    xs = [torch.randn(8, 2, 16, dtype=torch.float64) + mu_shift for _ in range(2)]
    all_h = torch.cat([x.reshape(-1, 16) for x in xs], dim=0)
    mu_batch = all_h.mean(dim=0)
    h_mu = torch.mv(H64, mu_batch)
    assert abs(float(h_mu.norm().item()) - float(mu_batch.norm().item())) < 1e-12

    r.train()
    r.reset_temporary_accumulators()
    captured_deltas = []
    captured_h_rot = []
    for x in xs:
        x_in = x.clone().requires_grad_(True)
        logits = r.gating(x_in)
        ref_logits = (x_in @ H64.t()) @ r.weight.t()
        assert float((logits - ref_logits).abs().max().item()) < 1e-12
        w_target = torch.randn_like(logits)
        ((logits * w_target).sum() * 0.03125).backward()
        delta = w_target * 0.03125
        captured_deltas.append(delta.reshape(-1, 8))
        captured_h_rot.append(x.reshape(-1, 16) @ H64.t())

    s_delta_before = r._local_delta_sum_fp64.clone()
    rec = RC.step_all_routers_ema_and_telemetry(r, iteration=1, force_log=True, telemetry_dir=None)
    assert rec is not None
    deltas = torch.cat(captured_deltas, dim=0)
    h_rot = torch.cat(captured_h_rot, dim=0)
    ref_s_delta = deltas.sum(dim=0)
    ref_g = deltas.t() @ h_rot
    ref_ga = torch.outer(ref_s_delta, h_mu)
    ref_gb = deltas.t() @ (h_rot - h_mu)
    assert (s_delta_before - ref_s_delta).abs().max().item() < 1e-12
    assert (r.weight.grad - ref_g).abs().max().item() < 1e-12
    g_b_decomp = r.weight.grad - torch.outer(s_delta_before, h_mu)
    assert (g_b_decomp - ref_gb).abs().max().item() < 1e-12
    expected_share = float((ref_ga.norm() ** 2 / max(ref_g.norm() ** 2, 1e-24)).item())
    assert abs(rec["router_termA_frob_share"][0] - expected_share) < 1e-12
    assert abs(rec["router_mu_l1_norm"][0] - float(h_mu.abs().sum().item())) < 1e-12

    # 2. Offline folding equivalence in FP32 (softmax, bias=None).
    cfg32 = _make_config(hidden_size=32, num_moe_experts=16, topk=4, score_function="softmax", bf16=False)
    r32 = _make_router(cfg32, "hadamard_router")
    r32.eval()
    folded32 = RC.export_folded_router(r32)
    folded32.eval()
    assert folded32.bias is None
    x32 = torch.randn(16, 4, 32, dtype=torch.float32) + 1.5
    with torch.no_grad():
        lg_ref = r32.gating(x32)
        lg_fold = folded32.gating(x32)
        pr_ref, map_ref = r32(x32)
        pr_fold, map_fold = folded32(x32)
    assert float((lg_ref - lg_fold).abs().max().item()) < 1e-5
    assert float((pr_ref - pr_fold).abs().max().item()) < 1e-6
    assert float((map_ref == map_fold).all(dim=-1).float().mean().item()) == 1.0

    # 3. d=1024 bf16 exactness (entries +-1/32 exact power of 2 in bf16).
    cfg1024 = _make_config(hidden_size=1024, num_moe_experts=64, topk=8, bf16=True)
    r1024 = _make_router(cfg1024, "hadamard_router")
    folded1024 = RC.export_folded_router(r1024)
    H1024_64 = r1024._hadamard_mat.to(torch.float64)
    w_r64 = r1024.weight.detach().to(torch.float64)
    w_dep64 = w_r64 @ H1024_64
    x1024 = torch.randn(8, 1024, dtype=torch.float64)
    fp64_err = float((((x1024 @ H1024_64.t()) @ w_r64.t()) - (x1024 @ w_dep64.t())).abs().max().item())
    bf16_rel_fro = float((folded1024.weight.double() - w_dep64).norm().item() / w_dep64.norm().item())
    assert fp64_err < 1e-11, f"fp64_err={fp64_err}"
    assert bf16_rel_fro < 1e-2, f"bf16_rel_fro={bf16_rel_fro}"


def test_wave4_arms_and_build_torchrun_cmd(tmp_path):
    """Verify WAVE4_ARMS spec, FLOP-matched shared expert flags, unchanged Waves 1-3 cmds,
    _parse_waves('1,2,3,4'), and probe_3b_moe_bus_and_ptq.infer_arm_spec (when present)."""
    import run_moe_router_cloud_queue as Q

    orig_runs_root = Q.RUNS_ROOT
    try:
        Q._set_runs_root(tmp_path / "runs")
        assert Q._parse_waves("1,2,3,4") == (1, 2, 3, 4)
        assert len(Q.WAVE4_ARMS) == 4
        assert len(Q.ALL_ARMS) == 16
        assert {a.name for a in Q.WAVE4_ARMS} == {
            "w4_bias_noaux_clean",
            "w4_hadamard_router_noaux",
            "w4_shared_base_noaux",
            "w4_shared_ema_noaux",
        }
        # Waves 1-3 keep topk=8 and zero shared expert flags.
        for arm in Q.WAVE1_ARMS + Q.WAVE2_ARMS + Q.WAVE3_ARMS:
            cmd = Q.build_torchrun_cmd(arm, master_port=29500)
            idx = cmd.index("--moe-router-topk")
            assert cmd[idx + 1] == "8"
            assert "--moe-shared-expert-intermediate-size" not in cmd

        w4_map = {a.name: a for a in Q.WAVE4_ARMS}
        assert w4_map["w4_bias_noaux_clean"].centering_mode == "learnable_bias"
        assert w4_map["w4_hadamard_router_noaux"].centering_mode == "hadamard_router"
        for s_name, s_mode in (
            ("w4_shared_base_noaux", "baseline"),
            ("w4_shared_ema_noaux", "ema_centered"),
        ):
            arm = w4_map[s_name]
            assert arm.centering_mode == s_mode
            assert arm.router_topk == 7
            assert arm.shared_expert_intermediate_size == 896
            cmd = Q.build_torchrun_cmd(arm, master_port=29500)
            assert cmd[cmd.index("--moe-router-topk") + 1] == "7"
            assert cmd[cmd.index("--moe-shared-expert-intermediate-size") + 1] == "896"
            assert "--moe-shared-expert-gate" not in cmd
            assert "--moe-shared-expert-overlap" not in cmd
    finally:
        Q._set_runs_root(orig_runs_root)

    if os.path.isfile(os.path.join(EXT_DIR, "probe_3b_moe_bus_and_ptq.py")):
        import probe_3b_moe_bus_and_ptq as P3B

        sp_h = P3B.infer_arm_spec("w4_hadamard_router_noaux")
        assert sp_h["centering_mode"] == "hadamard_router"
        assert sp_h["router_topk"] == 8
        assert sp_h["shared_expert_intermediate_size"] is None
        sp_sb = P3B.infer_arm_spec("w4_shared_base_noaux")
        assert sp_sb["centering_mode"] == "baseline"
        assert sp_sb["router_topk"] == 7
        assert sp_sb["shared_expert_intermediate_size"] == 896
        sp_se = P3B.infer_arm_spec("w4_shared_ema_noaux")
        assert sp_se["centering_mode"] == "ema_centered"
        assert sp_se["router_topk"] == 7
        assert sp_se["shared_expert_intermediate_size"] == 896
        sp_bc = P3B.infer_arm_spec("w4_bias_noaux_clean")
        assert sp_bc["centering_mode"] == "learnable_bias"
        assert sp_bc["router_topk"] == 8



