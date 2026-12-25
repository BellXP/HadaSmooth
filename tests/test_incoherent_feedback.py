"""Comprehensive CPU-only unit tests for the unified ``incoherent_feedback`` package.

Covers:
  1. ``lm_head``: FWHT orthogonality/involution, Paley-I x Sylvester Kronecker
     orthogonality, ``HadaSmoothLinear`` & ``DualHadamardEmbedding`` exact < 1e-5
     folding parity (W_deploy = W @ H), tied/untied ``apply_hadasmooth`` +
     ``fold_hadamard_weights`` round-trip, and ``RowAdam`` O(d)-equivariance.
  2. ``router_ema``: ``RouterEMACentering`` dynamic-warmup convex weight sums,
     exact EMA tracking, stop-gradient Term-A cancellation, activation-checkpointing
     safety (reentrant & non-reentrant), eval-mode immutability, exact < 1e-5 offline
     bias folding (b_fold = b_orig - W_r @ mu_corr), and state_dict round-trip.
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_ckpt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import incoherent_feedback as icf
from incoherent_feedback import (
    DualHadamardEmbedding,
    HadaSmoothLinear,
    HadamardRotation,
    RouterEMACentering,
    RowAdam,
    apply_hadasmooth,
    build_hadamard_matrix,
    fold_hadamard_weights,
    fwht,
    hadamard_order_supported,
    hadamard_transform_plan,
)


def test_package_metadata_and_exports():
    assert icf.__version__ == "2.0.0"
    for name in (
        "HadaSmoothLinear",
        "DualHadamardEmbedding",
        "HadamardRotation",
        "RouterEMACentering",
        "RowAdam",
        "apply_hadasmooth",
        "build_hadamard_matrix",
        "fold_hadamard_weights",
        "fwht",
        "hadamard_order_supported",
        "hadamard_transform_plan",
    ):
        assert hasattr(icf, name), f"Missing export: {name}"


# ---------------------------------------------------------------------------
# 1. LM-Head / Tied-Embedding Decoupling (incoherent_feedback.lm_head)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d", [16, 64, 256])
def test_fwht_orthogonality_involution_and_grad(d: int):
    torch.manual_seed(0 + d)
    x = torch.randn(8, 5, d, dtype=torch.float64, requires_grad=True)
    y = fwht(x, normalize=True)

    # Orthogonality (norm preservation)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-12, rtol=1e-12)
    # Involution (H_s^2 = I)
    z = fwht(y, normalize=True)
    assert float((z - x).abs().max().item()) < 1e-12

    # Unnormalized scaling check
    y_un = fwht(x.detach(), normalize=False)
    assert float((y_un - y.detach() * (d ** 0.5)).abs().max().item()) < 1e-11

    # Backward gradient matches symmetric orthogonal Jacobian
    g = torch.randn_like(y)
    y.backward(g)
    g_expected = fwht(g, normalize=True)
    assert float((x.grad - g_expected).abs().max().item()) < 1e-12


def test_fwht_rejects_non_pow2():
    with pytest.raises(ValueError):
        fwht(torch.randn(2, 20))


@pytest.mark.parametrize("d", [20, 64, 1280])
def test_hadamard_matrix_and_rotation_exactness(d: int):
    assert hadamard_order_supported(d)
    plan = hadamard_transform_plan(d)
    assert len(plan) >= 1

    H = build_hadamard_matrix(d, dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64)
    assert float((H @ H.T - eye).abs().max().item()) < 1e-12
    assert float((H.T @ H - eye).abs().max().item()) < 1e-12

    torch.manual_seed(17)
    x = torch.randn(4, 3, d, dtype=torch.float64)
    rot_head = HadamardRotation(d, dtype=torch.float64, transpose=False)
    rot_emb = HadamardRotation(d, dtype=torch.float64, transpose=True)

    # Head: x @ H.T; Tied embedding: x @ H
    assert float((rot_head(x) - x @ H.T).abs().max().item()) < 1e-11
    assert float((rot_emb(x) - x @ H).abs().max().item()) < 1e-11
    # Check non-symmetry of Paley-I matters: for d=20 or 1280, H != H.T
    if d in (20, 1280):
        assert float((H - H.T).abs().max().item()) > 1e-2


@pytest.mark.parametrize("d", [20, 64, 1280])
@pytest.mark.parametrize("use_bias", [False, True])
def test_hadasmooth_linear_exact_folding_parity(d: int, use_bias: bool):
    """HadaSmoothLinear folds into nn.Linear with W_deploy = W @ H (< 1e-5 in fp32)."""
    torch.manual_seed(101 + d)
    vocab = 37
    base = nn.Linear(d, vocab, bias=use_bias)
    wrapped = HadaSmoothLinear(base)
    assert wrapped.in_features == d and wrapped.out_features == vocab
    assert wrapped.weight.data_ptr() == base.weight.data_ptr()

    x = torch.randn(4, 7, d)
    with torch.no_grad():
        y_train = wrapped(x)
        folded = fold_hadamard_weights(wrapped)
        assert isinstance(folded, nn.Linear)
        y_deploy = folded(x)

    max_err = float((y_train - y_deploy).abs().max().item())
    assert max_err < 1e-5, f"d={d}, bias={use_bias}: max_err={max_err:.3e}"

    # Verify W_deploy matches exact W @ H in fp32
    H = build_hadamard_matrix(d, dtype=torch.float32)
    w_ref = base.weight.detach() @ H
    assert float((folded.weight - w_ref).abs().max().item()) < 1e-5


@pytest.mark.parametrize("d", [20, 64])
def test_dual_hadamard_embedding_exact_folding_parity(d: int):
    """DualHadamardEmbedding folds into nn.Embedding with W_deploy = W @ H (< 1e-5 in fp32)."""
    torch.manual_seed(202 + d)
    vocab = 41
    emb = nn.Embedding(vocab, d)
    wrapped = DualHadamardEmbedding(emb)
    assert wrapped.num_embeddings == vocab and wrapped.embedding_dim == d

    ids = torch.randint(0, vocab, (4, 11))
    with torch.no_grad():
        e_train = wrapped(ids)
        folded = fold_hadamard_weights(wrapped)
        assert isinstance(folded, nn.Embedding)
        e_deploy = folded(ids)

    max_err = float((e_train - e_deploy).abs().max().item())
    assert max_err < 1e-5, f"d={d}: max_err={max_err:.3e}"


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int, d: int, tied: bool) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        if tied:
            self.lm_head.weight = self.embed_tokens.weight

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(self.embed_tokens(ids)))


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("d", [20, 64])
def test_apply_and_fold_full_model_roundtrip(tied: bool, d: int):
    torch.manual_seed(303)
    vocab = 53
    model = _TinyCausalLM(vocab=vocab, d=d, tied=tied)
    ids = torch.randint(0, vocab, (3, 9))

    apply_hadasmooth(model)
    assert isinstance(model.lm_head, HadaSmoothLinear)
    if tied:
        assert isinstance(model.embed_tokens, DualHadamardEmbedding)
        assert model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    else:
        assert isinstance(model.embed_tokens, nn.Embedding)

    with torch.no_grad():
        logits_train = model(ids)
        fold_hadamard_weights(model)

    # Unwrapped back to plain nn.Linear / nn.Embedding
    assert type(model.lm_head) is nn.Linear
    assert type(model.embed_tokens) is nn.Embedding
    if tied:
        assert model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()

    with torch.no_grad():
        logits_deploy = model(ids)
    max_err = float((logits_train - logits_deploy).abs().max().item())
    # End-to-end FP32 through LayerNorm + unscaled dot product has ~1e-5..3e-5 ULP rounding.
    assert max_err < 5e-5, f"tied={tied}, d={d}: max_err={max_err:.3e}"

    # Verify exact algebraic identity (< 1e-12) in FP64.
    m64 = _TinyCausalLM(vocab=vocab, d=d, tied=tied).double()
    apply_hadasmooth(m64)
    with torch.no_grad():
        l64_train = m64(ids)
        fold_hadamard_weights(m64)
        l64_deploy = m64(ids)
    assert float((l64_train - l64_deploy).abs().max().item()) < 1e-12


def test_row_adam_orthogonal_equivariance_fp64():
    """RowAdam satisfies exact O(d)-equivariance along columns in float64."""
    torch.manual_seed(55)
    V, d = 19, 20
    H = build_hadamard_matrix(d, dtype=torch.float64)
    W1 = nn.Parameter(torch.randn(V, d, dtype=torch.float64))
    W2 = nn.Parameter(W1.detach() @ H)

    opt1 = RowAdam([W1], lr=3e-3, weight_decay=0.1)
    opt2 = RowAdam([W2], lr=3e-3, weight_decay=0.1)

    for _ in range(5):
        g = torch.randn(V, d, dtype=torch.float64)
        W1.grad = g.clone()
        W2.grad = g @ H
        opt1.step()
        opt2.step()
        assert float((W1.detach() @ H - W2.detach()).abs().max().item()) < 1e-10


# ---------------------------------------------------------------------------
# 2. Softmax MoE Router EMA Centering (incoherent_feedback.router_ema)
# ---------------------------------------------------------------------------

def test_router_ema_dynamic_warmup_convex_weights_and_tracking():
    m = RouterEMACentering(hidden_size=16, beta_max=0.99, warmup_offset=5.0)
    weights = []
    zero_prod = 1.0
    for k in range(1, 201):
        bk = m.dynamic_beta(k)
        weights = [bk * w for w in weights]
        weights.append(1.0 - bk)
        zero_prod *= bk
        s = sum(w / (1.0 - zero_prod) for w in weights)
        assert abs(s - 1.0) < 1e-14, f"k={k}: sum={s:.17g}"

    torch.manual_seed(42)
    m.train()
    samples = [torch.randn(16, dtype=torch.float64) + 3.0 for _ in range(40)]
    w_exact = []
    p_exact = 1.0
    for k, mu_k in enumerate(samples, start=1):
        bk = m.dynamic_beta(k)
        w_exact = [bk * w for w in w_exact]
        w_exact.append(1.0 - bk)
        p_exact *= bk
        m.accumulate(mu_k.unsqueeze(0).repeat(8, 1))
        st = m.step()
        assert st is not None and int(st["step"]) == k
        expected = sum(wk * sk for wk, sk in zip(w_exact, samples)) / (1.0 - p_exact)
        assert float((m.get_corrected_mean() - expected).abs().max().item()) < 1e-5
        assert abs(float(m.ema_zero_prod.item()) - p_exact) < 1e-15


def test_router_ema_stop_gradient_and_term_a_cancellation():
    torch.manual_seed(7)
    d, E = 24, 6
    centering = RouterEMACentering(hidden_size=d)
    router = nn.Linear(d, E, bias=False).double()
    centering.train()

    mu_true = torch.randn(d, dtype=torch.float64) * 3.0 + 1.5
    for _ in range(30):
        centering.accumulate(mu_true.unsqueeze(0).repeat(16, 1))
        centering.step()
    assert float((centering.get_corrected_mean() - mu_true).abs().max().item()) < 1e-5

    x_zero = torch.randn(64, d, dtype=torch.float64)
    x_zero = x_zero - x_zero.mean(dim=0, keepdim=True) + mu_true
    x_in = x_zero.clone().requires_grad_(True)
    h_c = centering(x_in)
    logits = router(h_c)
    w_tgt = torch.randn_like(logits)
    loss = (logits * w_tgt).sum() * 0.1
    loss.backward()

    assert centering.ema_mean.grad is None
    delta = (w_tgt * 0.1).detach()
    g_a = torch.outer(delta.sum(dim=0), h_c.detach().mean(dim=0))
    g_tot = router.weight.grad.detach()
    term_a_sq_ratio = float((g_a.norm() ** 2 / g_tot.norm() ** 2).item())
    assert term_a_sq_ratio < 1e-10


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_router_ema_activation_checkpointing_zero_double_count(use_reentrant: bool):
    torch.manual_seed(13)
    d = 16
    m = RouterEMACentering(hidden_size=d)
    router = nn.Linear(d, 4, bias=False)
    m.train()
    m.reset_accumulators()

    S, B, num_mbs = 8, 2, 4
    exact_tokens = S * B * num_mbs

    def _block(x: torch.Tensor) -> torch.Tensor:
        return router(m(x))

    for _ in range(num_mbs):
        x = torch.randn(S, B, d, requires_grad=True)
        out = torch_ckpt(_block, x, use_reentrant=use_reentrant)
        (out ** 2).mean().backward()

    assert m._local_count_fp64 is not None
    assert float(m._local_count_fp64.item()) == float(exact_tokens)
    st = m.step()
    assert st is not None and st["token_count"] == float(exact_tokens)

    # Eval mode must not accumulate or step
    m.eval()
    with torch.no_grad():
        m(torch.randn(S, B, d))
    assert m.step() is None
    assert int(m.ema_step.item()) == 1


@pytest.mark.parametrize("use_bias", [False, True])
def test_router_ema_fold_to_linear_exact_parity(use_bias: bool):
    """fold_to_linear() matches online centering to < 1e-5 (fp32) with b_fold = b - W_r @ mu."""
    torch.manual_seed(99)
    d, E = 32, 8
    m = RouterEMACentering(hidden_size=d)
    router = nn.Linear(d, E, bias=use_bias)
    m.train()
    mu_true = torch.randn(d) * 2.5 - 1.0
    for _ in range(25):
        m.accumulate(mu_true.unsqueeze(0).repeat(16, 1))
        m.step()
    m.eval()

    folded = m.fold_to_linear(router)
    assert isinstance(folded, nn.Linear)
    assert folded.bias is not None and folded.bias.shape == (E,)
    assert torch.equal(folded.weight, router.weight)

    x = torch.randn(64, d) + mu_true.unsqueeze(0)
    with torch.no_grad():
        y_online = router(m(x))
        y_folded = folded(x)
    max_err = float((y_online - y_folded).abs().max().item())
    assert max_err < 1e-5, f"use_bias={use_bias}: max_err={max_err:.3e}"


def test_router_ema_state_dict_roundtrip():
    m1 = RouterEMACentering(hidden_size=12)
    m1.train()
    m1.accumulate(torch.ones(10, 12) * 2.0)
    m1.step()
    m1.accumulate(torch.ones(10, 12) * 4.0)
    m1.step()

    sd = m1.state_dict()
    assert sd["ema_mean"].dtype == torch.float32
    assert sd["ema_zero_prod"].dtype == torch.float64
    assert sd["ema_step"].dtype == torch.int64

    with tempfile.NamedTemporaryFile(suffix=".pt") as tf:
        torch.save(sd, tf.name)
        loaded_sd = torch.load(tf.name, weights_only=True)

    m2 = RouterEMACentering(hidden_size=12)
    m2.load_state_dict(loaded_sd, strict=True)
    assert m2.ema_mean.dtype == torch.float32
    assert m2.ema_zero_prod.dtype == torch.float64
    assert m2.ema_step.dtype == torch.int64
    assert torch.equal(m1.ema_mean, m2.ema_mean)
    assert torch.equal(m1.ema_zero_prod, m2.ema_zero_prod)
    assert torch.equal(m1.ema_step, m2.ema_step)
    assert torch.allclose(m1.get_corrected_mean(), m2.get_corrected_mean(), atol=1e-15)
