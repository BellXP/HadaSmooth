"""Online LM-head gradient decomposition monitor (TensorBoard prefix ``lm monitor/grad/``).

Read-only diagnostic executed under ``torch.no_grad`` during forward on sampled training
steps (``iteration % interval == 0``), leaving logits, loss, and autograd gradients
bit-identical. Recomputes softmax residuals ``r = p - 1[y]`` in fp32 chunks over valid
tokens and logs:

* Head-basis mean ``mu``, ``rms(h)``, ``|mu|/rms(h)``, and L1 top-1 coordinate share
  ``max_c |mu_c| / sum_k |mu_k|`` in both head basis (``_hb``) and residual basis (``_rb``).
* Row-gradient decomposition along ``u = mu / |mu|``: ``A_j = Delta_j * |mu|`` (Term A)
  and ``B_j = G_j . u - A_j`` (Term B), overall and across 5 corpus-frequency groups
  (``g0``: 0, ``g1``: 1..5, ``g2``: 6..100, ``g3``: 101..1000, ``g4``: >1000), plus 8
  QR-orthonormalized random residual-basis control directions ``V_x``.
* Head-to-trunk push ``push u = g . u = sum_j Delta_j a_j``, signed ``Delta > 0`` /
  ``Delta < 0`` splits, calibration L1 error ``sum_j |Delta_j|``, ``p never``, and ``nll``.
"""

import hashlib
import io
import weakref
from typing import Dict, Optional

import numpy
import torch
from torch import Tensor
from torch.distributed import ProcessGroup

from megatron.core.tensor_parallel.utils import VocabUtility

# Token chunk size to bound fp32 temporary buffers.
_CHUNK_TOKENS = 1024
# Number of fixed QR-orthonormalized random control directions in residual basis.
_NUM_DIRECTIONS = 8
_GROUP_NAMES = ('g0', 'g1', 'g2', 'g3', 'g4')
# Inclusive corpus-count group edges: g0: 0, g1: 1..5, g2: 6..100, g3: 101..1000, g4: >1000.
_GROUP_EDGES = ((0, 0), (1, 5), (6, 100), (101, 1000), (1001, None))
_DEGENERATE_EPS = 1e-30


def _group_masks(counts: Tensor) -> Tensor:
    """Map int64 counts [V_local] to boolean group indicator [5, V_local]."""
    masks = []
    for lo, hi in _GROUP_EDGES:
        m = counts >= lo
        if hi is not None:
            m = m & (counts <= hi)
        masks.append(m)
    return torch.stack(masks)


def _sign_stats(A: Tensor, B: Tensor, a: Tensor, mask: Tensor) -> Tensor:
    """Reduce row quantities A, B, a ([V] or [V, K]) under boolean row mask into 7 stats."""
    mask_f = mask.to(A.dtype)
    if A.dim() == 2:
        mask_f = mask_f[:, None]
    red = lambda x: (x * mask_f).sum(0)
    sa = torch.sign(a)
    match = (torch.sign(B) == sa) & (sa != 0)
    return torch.stack(
        [red(A), red(B), red(A.abs()), red(B.abs()), red(sa * B), red(match.to(A.dtype)), mask_f.sum(0).expand(red(A).shape)]
    )


# TensorBoard tag suffixes (prefixed with 'lm monitor/grad/'). Order matches values stack.
_NAMES = [
    '|mu|', '|mu| all pos', 'rms h', '|mu|/rms h',
    'mu top1 share hb', 'mu top1 idx hb', 'mu top1 share rb', 'mu top1 idx rb',
    'u A mean', 'u B mean', 'u |B|/|A|', 'u sign(B)==sign(a) frac', 'u restoring ratio',
    'u sum A', 'u sum B', 'u abs ratio degenerate',
]
for _g in _GROUP_NAMES:
    _NAMES += [f'u A mean {_g}', f'u B mean {_g}', f'u |B|/|A| {_g}',
               f'u sign(B)==sign(a) frac {_g}', f'u restoring ratio {_g}']
_NAMES += ['v A mean', 'v B mean', 'v |B|/|A|', 'v sign(B)==sign(a) frac', 'v restoring ratio',
           'v abs ratio degenerate',
           '|g|', 'push u hb', 'push u rb', 'push u check', 'gemm u check', 'push u per token', 'push u degenerate',
           'push pos u', 'push neg u']
for _g in _GROUP_NAMES:
    _NAMES += [f'push pos u {_g}', f'push neg u {_g}']
_NAMES += ['g ec hb', 'g ec idx hb', 'push pos ec hb', 'push neg ec hb',
           'g ec rb', 'g ec idx rb', 'push pos ec rb', 'push neg ec rb',
           'cal l1', 'p never', 'p rare g1', 'nll']


class LMHeadGradMonitorHelper:
    """Step gate, micro-batch counter, and cross-microbatch accumulator for the grad monitor."""

    tracker: Dict = {}
    _NAMES = tuple(_NAMES)
    PREFIX = 'lm monitor/grad/'
    _COUNTS_CACHE: Dict = {}

    _active: bool = False
    _interval: int = 1
    _max_microbatches: int = 0
    _n_taken: int = 0

    # ---- step gate -------------------------------------------------------------------
    @classmethod
    def set_step(cls, iteration: Optional[int], interval: int, max_microbatches: int = 0) -> None:
        """Called at the start of train_step to enable sampling when iteration % interval == 0."""
        cls._interval = max(1, int(interval))
        cls._active = iteration is not None and int(iteration) % cls._interval == 0
        cls._max_microbatches = max(0, int(max_microbatches))
        cls._n_taken = 0

    @classmethod
    def is_active(cls) -> bool:
        """Whether the current micro-batch should record (max_microbatches == 0 means unlimited)."""
        return cls._active and (cls._max_microbatches <= 0 or cls._n_taken < cls._max_microbatches)

    @classmethod
    def note_microbatch(cls) -> None:
        cls._n_taken += 1

    @classmethod
    def num_taken(cls) -> int:
        return cls._n_taken

    @classmethod
    def clean_tracker(cls) -> None:
        tracker = cls.tracker
        if "values" in tracker:
            tracker["values"].zero_()
        tracker["avg_group"] = None
        tracker["pending"] = False

    @classmethod
    def save(cls, values: Tensor, avg_group: Optional[ProcessGroup]) -> None:
        tracker = cls.tracker
        assert values.numel() == len(cls._NAMES), (values.numel(), len(cls._NAMES))
        if "values" not in tracker or tracker["values"].numel() != values.numel():
            tracker["values"] = torch.zeros(values.numel(), dtype=torch.float32, device=values.device)
        tracker["values"] = tracker["values"] + values.detach().float()
        tracker["avg_group"] = avg_group
        tracker["pending"] = True

    @classmethod
    def _log_scalar(cls, name, value, iteration, writer, wandb_writer, total_loss_dict) -> None:
        tag = cls.PREFIX + name
        if total_loss_dict is not None:
            total_loss_dict[tag] = total_loss_dict.get(tag, 0) + value
        if writer is not None:
            writer.add_scalar(tag, value, iteration)
        if wandb_writer is not None:
            wandb_writer.log({tag: value}, iteration)

    @classmethod
    def track_metrics(cls, loss_scale, iteration, writer, wandb_writer=None, total_loss_dict=None) -> None:
        """Average pending micro-batch stats across DPxCP and emit to TensorBoard / WandB."""
        tracker = cls.tracker
        if not tracker.get("pending"):
            return
        values = tracker["values"].clone()
        avg_group = tracker.get("avg_group")
        if avg_group is not None:
            torch.distributed.all_reduce(values, group=avg_group, op=torch.distributed.ReduceOp.AVG)
        values = values * loss_scale
        for name, value in zip(cls._NAMES, values):
            cls._log_scalar(name, value, iteration, writer, wandb_writer, total_loss_dict)   # 0-dim tensor: training_log calls .item()
        cls.clean_tracker()

    # ---- Corpus counts loader -------------------------------------------------------
    @classmethod
    def load_counts(cls, path: Optional[str], sha1: Optional[str], vocab_size: int) -> Tensor:
        """Lazily load int64[vocab_size] .counts.npy; optionally verify file SHA-1 when pinned."""
        key = (path, sha1, int(vocab_size))
        cached = cls._COUNTS_CACHE.get(key)
        if cached is not None:
            return cached
        if not path:
            raise ValueError(
                "--lm-head-grad-monitor-counts must point to an int64[vocab] .counts.npy file when "
                "--lm-head-grad-monitor is set (the monitor groups rows by corpus count)."
            )
        with open(path, "rb") as f:
            raw = f.read()
        if sha1:
            digest = hashlib.sha1(raw).hexdigest()
            if digest != sha1:
                raise ValueError(
                    f"LM head grad monitor counts file {path}: sha1 of the file bytes is {digest}, expected the "
                    f"pinned {sha1} (--lm-head-grad-monitor-counts-sha1)."
                )
        counts = numpy.load(io.BytesIO(raw), allow_pickle=False)
        if counts.dtype != numpy.int64:
            raise ValueError(f"LM head grad monitor counts file {path}: dtype must be int64, got {counts.dtype}.")
        if counts.ndim != 1 or counts.shape[0] != vocab_size:
            raise ValueError(
                f"LM head grad monitor counts file {path}: expected a 1-D array of length vocab_size={vocab_size}, "
                f"got shape {tuple(counts.shape)}."
            )
        tensor = torch.from_numpy(numpy.ascontiguousarray(counts))
        cls._COUNTS_CACHE[key] = tensor
        return tensor


# ---- Basis-map caches -----------------------------------------------------------
_DENSE_H_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_VX_CACHE: Dict = {}


def head_basis_dense(hadamard, device) -> Optional[Tensor]:
    """Dense fp32 Hadamard matrix H (forward: h = x @ H.T) cached per rotator & device; None means H = I."""
    if hadamard is None:
        return None
    per_dev = _DENSE_H_CACHE.get(hadamard)
    if per_dev is None:
        per_dev = {}
        _DENSE_H_CACHE[hadamard] = per_dev
    key = str(device)
    if key not in per_dev:
        per_dev[key] = hadamard.dense_matrix(torch.float32).to(device=device)
    return per_dev[key]


def residual_directions(hidden_size: int, device, k: int = _NUM_DIRECTIONS) -> Tensor:
    """K QR-orthonormalized random control directions V_x [d, K] in the residual basis (seed 0)."""
    key = (int(hidden_size), int(k), str(device))
    if key not in _VX_CACHE:
        gen = torch.Generator().manual_seed(0)
        v, _ = torch.linalg.qr(torch.randn(hidden_size, k, generator=gen, dtype=torch.float32))
        _VX_CACHE[key] = v.to(device=device)
    return _VX_CACHE[key]


# ---- Core recorder --------------------------------------------------------------
_GEMM_CHECK_ROWS = 64
# Row-chunked fp32 matvec/matmul against W to avoid materializing full fp32 [V, d].
_WEIGHT_ROW_CHUNK = 8192


def _w_rows_vec(W: Tensor, vec: Tensor) -> Tensor:
    """Row-chunked (W.float() @ vec) -> [V]."""
    out = torch.empty(W.shape[0], dtype=torch.float32, device=W.device)
    for start in range(0, W.shape[0], _WEIGHT_ROW_CHUNK):
        out[start : start + _WEIGHT_ROW_CHUNK] = W[start : start + _WEIGHT_ROW_CHUNK].float() @ vec
    return out


def _w_rows_tvec(W: Tensor, vec: Tensor) -> Tensor:
    """Row-chunked (W.float().T @ vec) -> [d]."""
    out = torch.zeros(W.shape[1], dtype=torch.float32, device=W.device)
    for start in range(0, W.shape[0], _WEIGHT_ROW_CHUNK):
        out = out + W[start : start + _WEIGHT_ROW_CHUNK].float().T @ vec[start : start + _WEIGHT_ROW_CHUNK]
    return out


def _w_rows_mat(W: Tensor, mat: Tensor) -> Tensor:
    """Row-chunked (W.float() @ mat) -> [V, K]."""
    out = torch.empty(W.shape[0], mat.shape[1], dtype=torch.float32, device=W.device)
    for start in range(0, W.shape[0], _WEIGHT_ROW_CHUNK):
        out[start : start + _WEIGHT_ROW_CHUNK] = W[start : start + _WEIGHT_ROW_CHUNK].float() @ mat
    return out


def _reduce_sum(values, tp_size: int, tp_group):
    """Pack tensors into one all_reduce(SUM) across TP and unpack."""
    flat = torch.cat([v.reshape(-1).float() for v in values])
    if tp_size > 1:
        torch.distributed.all_reduce(flat, group=tp_group, op=torch.distributed.ReduceOp.SUM)
    out, offset = [], 0
    for v in values:
        n = v.numel()
        out.append(flat[offset : offset + n].reshape(v.shape))
        offset += n
    return out


def _ratio(num: Tensor, den: Tensor) -> Tensor:
    """Safe ratio num / den, returning 0 where den < _DEGENERATE_EPS."""
    return torch.where(den < _DEGENERATE_EPS, torch.zeros_like(num), num / torch.clamp(den, min=_DEGENERATE_EPS))


@torch.no_grad()
def record_lm_head_grad_monitor(
    logits: Tensor,
    labels: Tensor,
    loss_mask: Optional[Tensor],
    h_head: Tensor,
    W_shard: Tensor,
    tp_group: Optional[ProcessGroup],
    full_vocab_size: int,
    sequence_parallel: bool = False,
    dp_cp_group: Optional[ProcessGroup] = None,
    counts: Optional[Tensor] = None,
    dense_H: Optional[Tensor] = None,
    V_x: Optional[Tensor] = None,
    helper: type = LMHeadGradMonitorHelper,
    chunk_tokens: int = _CHUNK_TOKENS,
) -> Dict[str, float]:
    """Record one micro-batch of LM-head gradient decomposition metrics into ``helper``."""
    tp_size = tp_group.size() if tp_group is not None else 1
    tp_rank = tp_group.rank() if tp_group is not None else 0
    device = logits.device
    V_local = logits.size(-1)
    logits_reduce = tp_size > 1 and V_local != full_vocab_size
    if logits_reduce:
        lo, hi = VocabUtility.vocab_range_from_global_vocab_size(full_vocab_size, tp_rank, tp_size)
        V_total = full_vocab_size
    else:
        lo, hi = 0, V_local
        V_total = V_local
    shard = slice(lo, hi)
    num_groups = len(_GROUP_NAMES)

    # 1. Flatten sequence-first tensors to align logits, labels, loss_mask, and h_head.
    y = labels.transpose(0, 1).reshape(-1).long()
    T = y.numel()
    if loss_mask is None:
        m = torch.ones(T, dtype=torch.float32, device=device)
    else:
        m = loss_mask.transpose(0, 1).reshape(-1).to(device=device, dtype=torch.float32)
    B = m.sum()
    Bc = torch.clamp(B, min=1.0)

    h = h_head
    if sequence_parallel and tp_size > 1:
        from megatron.core.tensor_parallel import gather_from_sequence_parallel_region

        h = gather_from_sequence_parallel_region(h, group=tp_group)
    assert h.shape[0] * h.shape[1] == T, (
        f"lm head grad monitor: {h.shape[0] * h.shape[1]} head-input rows but {T} label rows (alignment contract)"
    )
    h_flat = h.reshape(T, h.shape[-1])
    d = h_flat.shape[1]

    # 2. Head-basis mean mu, rms(h), unit direction u, and residual-basis map H^T u.
    h_f = h_flat.float()
    mu = (m[:, None] * h_f).sum(0) / Bc
    mu_all = h_f.mean(0)
    mu_norm = mu.norm()
    rms_h = ((m[:, None] * h_f * h_f).sum() / (Bc * d)).sqrt()
    degenerate = bool(mu_norm < 1e-12)
    u = torch.zeros_like(mu) if degenerate else mu / mu_norm
    if dense_H is None:
        H_T = None
        u_r, mu_r = u, mu
    else:
        H_T = dense_H.t().to(device)
        u_r = H_T @ u
        mu_r = H_T @ mu

    # 3. Chunked fp32 softmax residuals, accumulating pbar, fhat, and G_shard = sum_t m_t r_t h_t^T.
    a = _w_rows_vec(W_shard, u)
    G_shard = torch.zeros(V_local, d, dtype=torch.float32, device=device)
    g_chunk = torch.empty_like(G_shard)  # Reused GEMM output buffer to avoid per-chunk [V, d] allocations.
    pbar = torch.zeros(V_local, dtype=torch.float32, device=device)
    fhat = torch.zeros(V_local, dtype=torch.float32, device=device)
    nll = torch.zeros((), dtype=torch.float32, device=device)
    push_tok = torch.zeros((), dtype=torch.float32, device=device)
    n_check = min(_GEMM_CHECK_ROWS, V_local)
    e_check = torch.zeros(n_check, dtype=torch.float32, device=device)
    flat_logits = logits.reshape(T, V_local)
    for start in range(0, T, chunk_tokens):
        end = min(start + chunk_tokens, T)
        lc = flat_logits[start:end]
        if logits_reduce:
            parts = [torch.empty_like(lc) for _ in range(tp_size)]
            torch.distributed.all_gather(parts, lc.contiguous(), group=tp_group)
            l = torch.cat(parts, dim=-1).float()
            del parts
        else:
            l = lc.to(dtype=torch.float32, copy=True)  # Always copy because softmax is applied in-place below.
        y_c = y[start:end]
        m_c = m[start:end]
        rows = torch.arange(end - start, device=device)
        lse = torch.logsumexp(l, dim=-1)
        nll = nll + (m_c * (lse - l[rows, y_c])).sum()
        in_shard = (y_c >= lo) & (y_c < hi) & (m_c > 0)
        if in_shard.any():
            fhat.index_add_(0, y_c[in_shard] - lo, m_c[in_shard])
        p = l.sub_(lse[:, None]).exp_()  # In-place softmax to avoid allocating an extra [chunk, V] fp32 tensor.
        pbar = pbar + (m_c[:, None] * p[:, shard]).sum(0)
        r = p[:, shard] * m_c[:, None]
        if in_shard.any():
            r[rows[in_shard], y_c[in_shard] - lo] -= m_c[in_shard]
        torch.matmul(r.T, h_f[start:end], out=g_chunk)  # Chunked fp32 GEMM into reused buffer.
        G_shard.add_(g_chunk)
        push_tok = push_tok + (r * a).sum()
        if not degenerate:
            e_check = e_check + (r[:, :n_check] * (h_f[start:end] @ u)[:, None]).sum(0)
        del l, p, r, lc

    del g_chunk

    # Normalize by valid token count B.
    pbar = pbar / Bc
    fhat = fhat / Bc
    G_shard = G_shard / Bc
    e_check = e_check / Bc

    # 4. Row-wise Term A / Term B and head-to-trunk push terms.
    Delta = pbar - fhat
    A = Delta * mu_norm
    Bj = G_shard @ u - A
    dpos = torch.clamp(Delta, min=0.0)
    dneg = -torch.clamp(Delta, max=0.0)  # Magnitude of the Delta < 0 part.
    gpos = _w_rows_tvec(W_shard, dpos)
    gneg = _w_rows_tvec(W_shard, dneg)

    # 5. Grouped statistics (g0..g4 plus an 'all' row).
    if counts is None:
        masks = torch.zeros(num_groups, V_local, dtype=torch.bool, device=device)
        masks[3] = True
    else:
        masks = _group_masks(counts.reshape(-1)[shard].to(device))
    masks_all = torch.cat([masks, torch.ones(1, V_local, dtype=torch.bool, device=device)], dim=0)
    g_stats = torch.stack([_sign_stats(A, Bj, a, mk) for mk in masks_all], dim=1)  # [7, 6]
    ALL = num_groups
    push_pos_g = (dpos[:, None] * a[:, None] * masks.T).sum(0)  # Signed Delta > 0 push per group.
    push_neg_g = (-(dneg[:, None]) * a[:, None] * masks.T).sum(0)  # Signed Delta < 0 push per group.

    # Random control directions V_x mapped to head basis V_h = H V_x.
    if V_x is None:
        v_stats = torch.zeros(6, 0, device=device)
    else:
        V_h = V_x.to(device) if dense_H is None else dense_H @ V_x.to(device)
        av = _w_rows_mat(W_shard, V_h)
        Av = Delta[:, None] * (mu @ V_h)[None, :]
        Bv = (G_shard @ V_h) - Av
        v_stats = _sign_stats(Av, Bv, av, torch.ones(V_local, dtype=torch.bool, device=device))[:6]

    # One packed TP all_reduce(SUM), plus MAX for the chunked-GEMM self-check.
    (
        A_sum, B_sum, absA_sum, absB_sum, sB_sum, match_sum, n_sum,
        gpos, gneg, push_tok, cal_l1, p_never, p_rare, push_pos_g, push_neg_g,
        vA_sum, vB_sum, vabsA_sum, vabsB_sum, vsB_sum, vmatch_sum, da_sum,
    ) = _reduce_sum(
        [
            g_stats[0], g_stats[1], g_stats[2], g_stats[3], g_stats[4], g_stats[5], g_stats[6],
            gpos, gneg, push_tok, Delta.abs().sum(), pbar[masks[0]].sum(), pbar[masks[1]].sum(),
            push_pos_g, push_neg_g,
            v_stats[0], v_stats[1], v_stats[2], v_stats[3], v_stats[4], v_stats[5],
            (Delta * a).sum(),
        ],
        tp_size,
        tp_group,
    )
    gemm_check = torch.zeros((), dtype=torch.float32, device=device)
    if not degenerate:
        gemm_check = ((G_shard[:n_check] @ u) - e_check).abs().max() / (1.0 + e_check.abs().max())
    if tp_size > 1:
        torch.distributed.all_reduce(gemm_check, group=tp_group, op=torch.distributed.ReduceOp.MAX)

    # 6. Residual-basis gradient push and top-1 coordinate indices.
    g = gpos - gneg
    if H_T is None:
        g_r, gpos_r, gneg_r = g, gpos, gneg
    else:
        g_r = H_T @ g
        gpos_r = H_T @ gpos
        gneg_r = H_T @ gneg
    c_hb = int(mu.abs().argmax())
    c_rb = int(mu_r.abs().argmax())

    def _f(x) -> Tensor:
        return x.reshape(()).float()

    n_safe = torch.clamp(n_sum, min=1)
    ratio_g = _ratio(absB_sum[:num_groups], absA_sum[:num_groups])
    restoring_g = _ratio(sB_sum[:num_groups], absB_sum[:num_groups])
    restoring_all = _ratio(sB_sum[ALL], absB_sum[ALL])
    degenerate_count = float(int((absA_sum / n_safe < _DEGENERATE_EPS).sum()))
    if V_x is not None:
        v_ratio = _ratio(vabsB_sum, vabsA_sum)
        v_degenerate_count = float(int((vabsA_sum / max(V_total, 1) < _DEGENERATE_EPS).sum()))
    else:
        v_ratio = torch.zeros(0, device=device)
        v_degenerate_count = 0.0
    ones = torch.ones((), device=device)

    values = torch.stack(
        [
            # Head & residual basis summary
            _f(mu_norm), _f(mu_all.norm()), _f(rms_h), _f(_ratio(mu_norm, rms_h)),
            _f(_ratio(mu.abs().max(), mu.abs().sum())), _f(torch.tensor(float(c_hb), device=device)),
            _f(_ratio(mu_r.abs().max(), mu_r.abs().sum())), _f(torch.tensor(float(c_rb), device=device)),
            # R1 overall (exact identities: sum Delta = 0, sum G = 0)
            _f(A_sum[ALL] / V_total), _f(B_sum[ALL] / V_total),
            _f(_ratio(absB_sum[ALL], absA_sum[ALL])), _f(match_sum[ALL] / V_total),
            _f(restoring_all), _f(A_sum[ALL]), _f(B_sum[ALL]),
            _f(torch.tensor(degenerate_count, device=device)),
        ]
        + [v for i in range(num_groups) for v in (
            _f(A_sum[i] / n_safe[i]), _f(B_sum[i] / n_safe[i]), _f(ratio_g[i]),
            _f(match_sum[i] / n_safe[i]), _f(restoring_g[i]),
        )]
        + [
            # R2 random directions averaged over K
            _f(vA_sum.mean()) if V_x is not None else _f(ones * 0),
            _f(vB_sum.mean()) if V_x is not None else _f(ones * 0),
            _f(v_ratio.mean()) if V_x is not None else _f(ones * 0),
            _f((vmatch_sum / V_total).mean()) if V_x is not None else _f(ones * 0),
            _f(_ratio(vsB_sum, vabsB_sum).mean()) if V_x is not None else _f(ones * 0),
            _f(torch.tensor(v_degenerate_count, device=device)),
        ]
        + [
            # R3
            _f(g.norm()), _f(g @ u), _f(g_r @ u_r), _f((g @ u) - da_sum), _f(gemm_check),
            _f(push_tok / Bc), _f(torch.tensor(float(degenerate), device=device)),
            _f(gpos @ u), _f(-(gneg @ u)),
        ]
        + [v for i in range(num_groups) for v in (_f(push_pos_g[i]), _f(push_neg_g[i]))]
        + [
            _f(g[c_hb]), _f(torch.tensor(float(c_hb), device=device)),
            _f(gpos[c_hb]), _f(-(gneg[c_hb])),
            _f(g_r[c_rb]), _f(torch.tensor(float(c_rb), device=device)),
            _f(gpos_r[c_rb]), _f(-(gneg_r[c_rb])),
            # R5
            _f(cal_l1), _f(p_never), _f(p_rare), _f(nll / Bc),
        ]
    )
    assert values.numel() == len(helper._NAMES), (values.numel(), len(helper._NAMES))
    helper.save(values, dp_cp_group)
    return dict(zip(helper._NAMES, [float(v) for v in values.tolist()]))
