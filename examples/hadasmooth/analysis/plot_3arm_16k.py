#!/usr/bin/env python3
"""Generate airy, zero-overlap publication figures strictly from verified JSON artifacts.

Enforces programmatic pixel-level bounding-box verification via fig.canvas.draw() +
get_window_extent(renderer) BEFORE saving every figure:
  - 0 pairwise overlaps among ALL texts, titles, tick labels, axis labels, and legends
  - 0 canvas boundary clips
  - 0 collisions between data labels (ax.texts) and plotted lines or bar patches

Outputs (300 DPI PNG + vector PDF, atomically written):
    1. analysis/cache/figs/fig_3arm_overview_16k.{png,pdf}
    2. analysis/cache/figs/fig_3arm_feedback_loop_16k.{png,pdf}
    3. analysis/cache/figs/fig_appendix_freeze_hadlmh.{png,pdf}

Usage:
    python3 examples/hadasmooth/analysis/plot_3arm_16k.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.environ.get("HADASMOOTH_FIG_DIR", os.path.join(SCRIPT_DIR, "figs"))
G3_PATH = os.path.join(SCRIPT_DIR, "data/gm_3arm_16k.json")
DATA_PATH = os.path.join(SCRIPT_DIR, "data/paper_data.json")

# Colorblind-safe Okabe-Ito palette
C_GM = "#111111"       # baseline _gm
C_DET = "#D55E00"      # detach-only _lmdetach_gm
C_HAD = "#0072B2"      # Hadamard _hadlmh_gm
C_FRZ = "#009E73"      # freeze+Hadamard _freezefinaln_hadlmh
C_GRAY = "#6B7280"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.titlepad": 15,
        "axes.labelsize": 11.0,
        "legend.fontsize": 10.0,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "lines.linewidth": 2.2,
        "lines.markersize": 4.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ------------------------- Pixel-level geometry & zero-overlap gate -------------------------

def _bboxes_overlap(a, b, tol_px: float = 0.5) -> bool:
    return (
        (a.x0 + tol_px < b.x1)
        and (b.x0 + tol_px < a.x1)
        and (a.y0 + tol_px < b.y1)
        and (b.y0 + tol_px < a.y1)
    )


def _seg_intersects_aabb(x0: float, y0: float, x1: float, y1: float, bx0: float, by0: float, bx1: float, by1: float) -> bool:
    """Exact Liang-Barsky line-segment vs AABB intersection test in display pixels."""
    dx = x1 - x0
    dy = y1 - y0
    p = (-dx, dx, -dy, dy)
    q = (x0 - bx0, bx1 - x0, y0 - by0, by1 - y0)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-12:
            if qi < 0.0:
                return False
        else:
            t = qi / pi
            if pi < 0.0:
                if t > u1:
                    u1 = t
            else:
                if t < u2:
                    u2 = t
            if u1 > u2:
                return False
    return True


def assert_no_overlaps(fig: plt.Figure, name: str) -> None:
    """Strict pixel-level overlap & clipping verification across the entire figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer)
    W, H = float(fig_bb.width), float(fig_bb.height)

    items: list[tuple[str, object]] = []

    if fig._suptitle is not None and fig._suptitle.get_visible() and fig._suptitle.get_text().strip():
        items.append((f"suptitle:{fig._suptitle.get_text()[:30]}", fig._suptitle.get_window_extent(renderer)))
    for li, leg in enumerate(fig.legends):
        if leg.get_visible():
            items.append((f"fig_legend[{li}]", leg.get_window_extent(renderer)))

    for ai, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        if ax.title.get_visible() and ax.title.get_text().strip():
            items.append((f"ax{ai}.title:{ax.title.get_text()[:28]}", ax.title.get_window_extent(renderer)))
        if ax.xaxis.label.get_visible() and ax.xaxis.label.get_text().strip():
            items.append((f"ax{ai}.xlabel:{ax.xaxis.label.get_text()[:24]}", ax.xaxis.label.get_window_extent(renderer)))
        if ax.yaxis.label.get_visible() and ax.yaxis.label.get_text().strip():
            items.append((f"ax{ai}.ylabel:{ax.yaxis.label.get_text()[:24]}", ax.yaxis.label.get_window_extent(renderer)))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            items.append((f"ax{ai}.legend", leg.get_window_extent(renderer)))

        # Visible tick labels within view limits
        ax_bb = ax.get_window_extent(renderer)
        for tl in ax.get_xticklabels():
            if tl.get_visible() and tl.get_text().strip():
                bb = tl.get_window_extent(renderer)
                if bb.width > 0 and bb.height > 0 and bb.x1 >= ax_bb.x0 - 25 and bb.x0 <= ax_bb.x1 + 25:
                    items.append((f"ax{ai}.xtick:{tl.get_text()}", bb))
        for tl in ax.get_yticklabels():
            if tl.get_visible() and tl.get_text().strip():
                bb = tl.get_window_extent(renderer)
                if bb.width > 0 and bb.height > 0 and bb.y1 >= ax_bb.y0 - 25 and bb.y0 <= ax_bb.y1 + 25:
                    items.append((f"ax{ai}.ytick:{tl.get_text()}", bb))

        # ax.texts
        for ti, txt in enumerate(ax.texts):
            if txt.get_visible() and txt.get_text().strip():
                bb = txt.get_window_extent(renderer)
                items.append((f"ax{ai}.text[{ti}]:{txt.get_text()[:28]}", bb))

    # 1. Canvas clipping check
    clips = []
    for label, bb in items:
        if bb.x0 < 0.5 or bb.y0 < 0.5 or bb.x1 > W - 0.5 or bb.y1 > H - 0.5:
            clips.append((label, (round(bb.x0, 1), round(bb.y0, 1), round(bb.x1, 1), round(bb.y1, 1))))
    if clips:
        raise AssertionError(f"[{name}] Canvas clips ({W:.0f}x{H:.0f}): {clips}")

    # 2. All-pairs text/legend overlap check across entire figure
    overlaps = []
    for i in range(len(items)):
        la, ba = items[i]
        for j in range(i + 1, len(items)):
            lb, bb = items[j]
            if _bboxes_overlap(ba, bb, tol_px=0.5):
                overlaps.append((
                    la, lb,
                    (round(ba.x0, 1), round(ba.y0, 1), round(ba.x1, 1), round(ba.y1, 1)),
                    (round(bb.x0, 1), round(bb.y0, 1), round(bb.x1, 1), round(bb.y1, 1)),
                ))
    if overlaps:
        msg = "\n".join(f"  OVERLAP: {a} vs {b} | {ba} vs {bb}" for a, b, ba, bb in overlaps[:15])
        raise AssertionError(f"[{name}] {len(overlaps)} text/legend overlaps:\n{msg}")

    # 3. Check ax.texts vs plotted curves (ax.lines) and bar patches (ax.patches)
    artist_hits = []
    for ai, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        for ti, txt in enumerate(ax.texts):
            if not (txt.get_visible() and txt.get_text().strip()):
                continue
            tbb = txt.get_window_extent(renderer)
            # Expand slightly (+1px) for crisp clearance
            tx0, ty0, tx1, ty1 = tbb.x0 - 1.0, tbb.y0 - 1.0, tbb.x1 + 1.0, tbb.y1 + 1.0

            # Check plotted curves (skip reference lines & leader connectors)
            for li, line in enumerate(ax.lines):
                if not line.get_visible() or getattr(line, "_skip_overlap_check", False):
                    continue
                xy = line.get_xydata()
                if len(xy) < 2:
                    continue
                pts = line.get_transform().transform(xy)
                for k in range(len(pts) - 1):
                    if _seg_intersects_aabb(pts[k, 0], pts[k, 1], pts[k + 1, 0], pts[k + 1, 1], tx0, ty0, tx1, ty1):
                        artist_hits.append((f"ax{ai}.text[{ti}]:{txt.get_text()[:24]}", f"ax{ai}.line[{li}] seg {k}"))
                        break

            # Check bar patches
            for pi, patch in enumerate(ax.patches):
                if not patch.get_visible():
                    continue
                pbb = patch.get_window_extent(renderer)
                if _bboxes_overlap(tbb, pbb, tol_px=-1.0):
                    artist_hits.append((f"ax{ai}.text[{ti}]:{txt.get_text()[:24]}", f"ax{ai}.patch[{pi}]"))

    if artist_hits:
        msg = "\n".join(f"  HIT: {a} vs {b}" for a, b in artist_hits[:15])
        raise AssertionError(f"[{name}] {len(artist_hits)} label-vs-curve/bar collisions:\n{msg}")

    print(
        f"ZERO-OVERLAP PASS [{name}]: {len(items)} text/legend bboxes checked, "
        f"0 pairwise overlaps, 0 canvas clips, 0 curve/bar collisions"
    )


def place_repelled_right_labels(
    ax: plt.Axes,
    entries: list[tuple[float, str, str]],
    x_data_end: float = 16.0,
    x_text: float = 16.45,
    fontsize: float = 8.9,
    min_gap_frac: float = 0.095,
    pad_frac: float = 0.04,
) -> None:
    """Place non-overlapping end-of-line labels in dedicated right whitespace margin.

    entries: list of (y_data_value, text_string, color)
    Repulsion runs in axes-fraction y coordinates [pad_frac, 1 - pad_frac] (automatically
    handles both linear and log y-scales cleanly!), drawing subtle connector lines when needed.
    """
    ax.figure.canvas.draw()
    trans_data_to_ax = ax.transData + ax.transAxes.inverted()

    # Convert each y_data to axes-y fraction
    pts = []
    for y_val, text, col in entries:
        _, y_ax = trans_data_to_ax.transform((x_data_end, y_val))
        pts.append([float(y_ax), float(y_ax), text, col, float(y_val)])

    # Sort bottom-to-top and apply iterative symmetric repulsion + clamping
    pts.sort(key=lambda r: r[0])
    n = len(pts)
    ys = [p[0] for p in pts]
    lo, hi = pad_frac, 1.0 - pad_frac
    for _ in range(120):
        changed = False
        for i in range(n - 1):
            gap = ys[i + 1] - ys[i]
            if gap < min_gap_frac:
                push = 0.5 * (min_gap_frac - gap) + 1e-4
                ys[i] -= push
                ys[i + 1] += push
                changed = True
        if ys[0] < lo:
            ys[0] = lo
            changed = True
        if ys[-1] > hi:
            ys[-1] = hi
            changed = True
        for i in range(1, n):
            if ys[i] < ys[i - 1] + min_gap_frac:
                ys[i] = ys[i - 1] + min_gap_frac
        for i in range(n - 2, -1, -1):
            if ys[i] > ys[i + 1] - min_gap_frac:
                ys[i] = ys[i + 1] - min_gap_frac
        if not changed:
            break

    # Convert repelled axes-y back to data-y for placing text & leader connector
    trans_ax_to_data = ax.transAxes + ax.transData.inverted()
    for p, y_ax_new in zip(pts, ys):
        _, y_orig_ax, text, col, y_orig_data = p
        _, y_data_new = trans_ax_to_data.transform((0.5, y_ax_new))
        # Subtle connector line from curve endpoint to label left edge
        conn = ax.plot(
            [x_data_end + 0.08, x_text - 0.12],
            [y_orig_data, y_data_new],
            color=col, linewidth=0.85, linestyle="-", alpha=0.55,
        )[0]
        conn._skip_overlap_check = True
        ax.text(
            x_text, y_data_new, text,
            color=col, fontsize=fontsize, fontweight="bold", va="center", ha="left",
        )


def atomic_savefig(fig: plt.Figure, stem: str) -> list[str]:
    assert_no_overlaps(fig, stem)
    os.makedirs(FIG_DIR, exist_ok=True)
    written = []
    for ext in ("png", "pdf"):
        target = os.path.join(FIG_DIR, f"{stem}.{ext}")
        fd, tmp = tempfile.mkstemp(prefix=f".{stem}_", suffix=f".{ext}.tmp", dir=FIG_DIR)
        os.close(fd)
        try:
            kwargs = {"format": ext}
            if ext == "png":
                kwargs["dpi"] = 300
            fig.savefig(tmp, **kwargs)
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
            os.chmod(tmp, 0o644)
            os.replace(tmp, target)
            written.append(target)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    plt.close(fig)
    return written


# ------------------------- Figure 1: 3-Arm 16k Overview -------------------------

def plot_fig1_overview(g3: dict) -> list[str]:
    xs = np.array(g3["xs"], dtype=float) / 1000.0
    i2k = g3["xs"].index(2000)
    i16k = g3["xs"].index(16000)

    arms = [
        ("gm", "Baseline (_gm)", C_GM, "-", "o"),
        ("lmdetach_gm", "Detach-only (_lmdetach_gm)", C_DET, "-", "s"),
        ("hadlmh_gm", "Hadamard (_hadlmh_gm)", C_HAD, "-", "^"),
        ("freezefinaln_hadlmh", "Freeze-γ + H (appendix)", C_FRZ, "--", "D"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5), constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.81, bottom=0.08, wspace=0.28, hspace=0.42)

    handles = [
        Line2D([0], [0], color=col, linestyle=ls, marker=mk, linewidth=2.3, markersize=5.5, label=lab)
        for _, lab, col, ls, mk in arms
    ]
    fig.suptitle(
        "Three-Arm 16k Overview (+ Freeze-γ Hadamard Appendix Reference)",
        y=0.970, fontsize=14.5, fontweight="bold",
    )
    fig.legend(
        handles=handles, ncol=4, loc="upper center",
        bbox_to_anchor=(0.5, 0.916), frameon=False, fontsize=10.4, columnspacing=1.8,
    )

    vdual = g3["val_16000_dual"]

    # (a) Validation loss (2k..16k, ZERO inset, crisp right-margin labels)
    ax = axes[0, 0]
    for r, _, col, ls, mk in arms:
        y = np.array(g3["tags"]["val loss"][r], dtype=float)
        ax.plot(xs[i2k:], y[i2k:], color=col, linestyle=ls, marker=mk)
    vl = ax.axvline(10.0, color=C_GRAY, linestyle=":", linewidth=1.2, alpha=0.8)
    vl._skip_overlap_check = True
    ax.set_xlim(1.6, 20.8)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_ylim(2.03, 2.57)
    ax.set_xlabel("Training step (×1k)")
    ax.set_ylabel("Val cross-entropy (nat)")
    ax.set_title(
        "(a) Validation loss (mix part1, periodic eval)\n"
        f"16k final: _gm {vdual['gm']['final_1']:.4f} · hadlmh {vdual['hadlmh_gm']['final_1']:.4f} · "
        f"freeze+H {vdual['freezefinaln_hadlmh']['final_1']:.4f} · detach {vdual['lmdetach_gm']['final_1']:.4f}",
        fontsize=9.6, loc="left",
    )
    place_repelled_right_labels(
        ax,
        [
            (vdual["gm"]["periodic_0"], f"_gm {vdual['gm']['periodic_0']:.4f}", C_GM),
            (vdual["hadlmh_gm"]["periodic_0"], f"hadlmh {vdual['hadlmh_gm']['periodic_0']:.4f}", C_HAD),
            (vdual["freezefinaln_hadlmh"]["periodic_0"], f"freeze+H {vdual['freezefinaln_hadlmh']['periodic_0']:.4f}", C_FRZ),
            (vdual["lmdetach_gm"]["periodic_0"], f"detach {vdual['lmdetach_gm']['periodic_0']:.4f}", C_DET),
        ],
        x_data_end=16.0, x_text=16.45, fontsize=8.8, min_gap_frac=0.095,
    )

    # (b) L24 top-1 channel energy share (log scale)
    ax = axes[0, 1]
    for r, _, col, ls, mk in arms:
        y = np.array(g3["tags"]["L24 top1 share"][r], dtype=float)
        ax.plot(xs, y, color=col, linestyle=ls, marker=mk)
    vl = ax.axvline(10.0, color=C_GRAY, linestyle=":", linewidth=1.2, alpha=0.8)
    vl._skip_overlap_check = True
    ax.set_yscale("log")
    ax.set_xlim(-0.3, 21.4)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(1.4e-4, 1.1)
    ax.set_xlabel("Training step (×1k)")
    ax.set_ylabel("Top-1 channel energy share (log)")
    y_gm = g3["tags"]["L24 top1 share"]["gm"][i16k]
    y_hd = g3["tags"]["L24 top1 share"]["hadlmh_gm"][i16k]
    y_dt = g3["tags"]["L24 top1 share"]["lmdetach_gm"][i16k]
    y_fz = g3["tags"]["L24 top1 share"]["freezefinaln_hadlmh"][i16k]
    ax.set_title(
        "(b) L24 top-1 channel energy share (log scale)\n"
        f"@16k: Hadamard & detach {y_gm / y_hd:.0f}× below _gm; freeze+H {y_gm / y_fz:.0f}× below _gm",
        fontsize=9.6, loc="left",
    )
    place_repelled_right_labels(
        ax,
        [
            (y_gm, f"_gm {y_gm:.3f}", C_GM),
            (y_dt, f"detach {y_dt:.4f}", C_DET),
            (y_hd, f"hadlmh {y_hd:.4f}", C_HAD),
            (y_fz, f"freeze+H {y_fz:.4f}", C_FRZ),
        ],
        x_data_end=16.0, x_text=16.45, fontsize=8.8, min_gap_frac=0.105,
    )

    # (c) Residual L24 max |x|
    ax = axes[1, 0]
    for r, _, col, ls, mk in arms:
        y = np.array(g3["tags"]["L24 max"][r], dtype=float)
        ax.plot(xs, y, color=col, linestyle=ls, marker=mk)
    vl = ax.axvline(10.0, color=C_GRAY, linestyle=":", linewidth=1.2, alpha=0.8)
    vl._skip_overlap_check = True
    ax.set_xlim(-0.3, 21.0)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(-3.0, 100.0)
    ax.set_xlabel("Training step (×1k)")
    ax.set_ylabel("L24 max |x|")
    m_gm = g3["tags"]["L24 max"]["gm"][i16k]
    m_hd = g3["tags"]["L24 max"]["hadlmh_gm"][i16k]
    m_fz = g3["tags"]["L24 max"]["freezefinaln_hadlmh"][i16k]
    m_dt = g3["tags"]["L24 max"]["lmdetach_gm"][i16k]
    ax.set_title(
        "(c) Residual L24 max |x|\n"
        f"@16k: _gm {m_gm:.1f} vs Hadamard {m_hd:.1f} ({m_gm / m_hd:.1f}× lower; dotted = 10k decay)",
        fontsize=9.6, loc="left",
    )
    place_repelled_right_labels(
        ax,
        [
            (m_gm, f"_gm {m_gm:.1f}", C_GM),
            (m_hd, f"hadlmh {m_hd:.1f}", C_HAD),
            (m_fz, f"freeze+H {m_fz:.1f}", C_FRZ),
            (m_dt, f"detach {m_dt:.1f}", C_DET),
        ],
        x_data_end=16.0, x_text=16.45, fontsize=8.8, min_gap_frac=0.095,
    )

    # (d) Gauge-invariant shift-free spread (logZ - mean)
    ax = axes[1, 1]
    for r, _, col, ls, mk in arms:
        y = np.array(g3["tags"]["shift-free spread (logZ - mean)"][r], dtype=float)
        ax.plot(xs, y, color=col, linestyle=ls, marker=mk)
    vl = ax.axvline(10.0, color=C_GRAY, linestyle=":", linewidth=1.2, alpha=0.8)
    vl._skip_overlap_check = True
    ax.set_xlim(-0.3, 21.2)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(11.8, 26.2)
    ax.set_xlabel("Training step (×1k)")
    ax.set_ylabel("Shift-free spread (nat)")
    s_gm = g3["tags"]["shift-free spread (logZ - mean)"]["gm"][i16k]
    s_hd = g3["tags"]["shift-free spread (logZ - mean)"]["hadlmh_gm"][i16k]
    s_fz = g3["tags"]["shift-free spread (logZ - mean)"]["freezefinaln_hadlmh"][i16k]
    s_dt = g3["tags"]["shift-free spread (logZ - mean)"]["lmdetach_gm"][i16k]
    ax.set_title(
        "(d) Gauge-invariant shift-free spread (logZ − mean)\n"
        f"@16k: hadlmh ≈ _gm ({s_hd - s_gm:+.2f} nat); freeze+H {s_fz - s_hd:+.2f}; detach {s_dt - s_gm:+.2f}",
        fontsize=9.6, loc="left",
    )
    place_repelled_right_labels(
        ax,
        [
            (s_gm, f"_gm {s_gm:.2f}", C_GM),
            (s_hd, f"hadlmh {s_hd:.2f}", C_HAD),
            (s_fz, f"freeze+H {s_fz:.2f}", C_FRZ),
            (s_dt, f"detach {s_dt:.2f}", C_DET),
        ],
        x_data_end=16.0, x_text=16.45, fontsize=8.8, min_gap_frac=0.095,
    )

    return atomic_savefig(fig, "fig_3arm_overview_16k")


# ------------------------- Figure 2: 3-Arm Gradient Monitor Mechanism -------------------------

def plot_fig2_feedback(g3: dict) -> list[str]:
    xs = np.array(g3["xs"], dtype=float) / 1000.0
    i500 = g3["xs"].index(500)
    i10k = g3["xs"].index(10000)
    i16k = g3["xs"].index(16000)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.08, wspace=0.30, hspace=0.46)

    arm_handles = [
        Line2D([0], [0], color=C_GM, marker="o", linewidth=2.3, markersize=5.5, label="Baseline (_gm)"),
        Line2D([0], [0], color=C_DET, marker="s", linewidth=2.3, markersize=5.5, label="Detach-only (_lmdetach_gm)"),
        Line2D([0], [0], color=C_HAD, marker="^", linewidth=2.3, markersize=5.5, label="Hadamard (_hadlmh_gm)"),
    ]
    fig.suptitle(
        "Three-Arm Gradient-Monitor Mechanism: Basis Relocation, Trunk Push & Term B (16k)",
        y=0.970, fontsize=14.4, fontweight="bold",
    )
    fig.legend(
        handles=arm_handles, ncol=3, loc="upper center",
        bbox_to_anchor=(0.5, 0.916), frameon=False, fontsize=10.8, columnspacing=2.4,
    )

    # (a) Basis relocation: mu top1 share (_hb vs _rb, linear y-scale for unmistakable gap)
    ax = axes[0, 0]
    y_gm = np.array(g3["tags"]["mu top1 share hb"]["gm"], dtype=float)
    y_dt = np.array(g3["tags"]["mu top1 share hb"]["lmdetach_gm"], dtype=float)
    y_hd_hb = np.array(g3["tags"]["mu top1 share hb"]["hadlmh_gm"], dtype=float)
    y_hd_rb = np.array(g3["tags"]["mu top1 share rb"]["hadlmh_gm"], dtype=float)
    gm_idx = int(round(g3["tags"]["mu top1 idx hb"]["gm"][i16k]))
    hd_idx = int(round(g3["tags"]["mu top1 idx hb"]["hadlmh_gm"][i16k]))
    split_x = y_hd_hb[i16k] / y_hd_rb[i16k]

    ax.plot(xs, y_gm, color=C_GM, linestyle="-", marker="o")
    ax.plot(xs, y_dt, color=C_DET, linestyle="-", marker="s")
    ax.plot(xs, y_hd_hb, color=C_HAD, linestyle="--", marker="^", linewidth=2.4)
    ax.plot(xs, y_hd_rb, color=C_HAD, linestyle="-", marker="v", linewidth=2.1)
    vl = ax.axvline(10.0, color=C_GRAY, linestyle=":", linewidth=1.2, alpha=0.8)
    vl._skip_overlap_check = True
    ax.set_xlim(-0.3, 22.0)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(-0.004, 0.092)
    ax.set_xlabel("Training step (×1k)")
    ax.set_ylabel("mu top-1 L1 share (max|μ| / Σ|μ|)")
    ax.set_title(
        "(a) Basis relocation: mu top-1 L1 share (_hb vs _rb)\n"
        f"Hadamard head (_hb, dashed) vs residual (_rb, solid): {split_x:.1f}× split @16k",
        fontsize=9.5, loc="left",
    )
    place_repelled_right_labels(
        ax,
        [
            (y_hd_hb[i16k], f"hb {y_hd_hb[i16k]:.4f} (ch {hd_idx})", C_HAD),
            (y_gm[i16k], f"_gm {y_gm[i16k]:.4f} (ch {gm_idx})", C_GM),
            (y_dt[i16k], f"detach {y_dt[i16k]:.4f}", C_DET),
            (y_hd_rb[i16k], f"rb {y_hd_rb[i16k]:.4f} ({split_x:.1f}×)", C_HAD),
        ],
        x_data_end=16.0, x_text=16.45, fontsize=8.6, min_gap_frac=0.105,
    )

    # (b) Signed trunk push along u (pos solid, neg dashed; full range from step 200)
    ax = axes[0, 1]
    for r, col, mk in [("gm", C_GM, "o"), ("hadlmh_gm", C_HAD, "^"), ("lmdetach_gm", C_DET, "s")]:
        yp = np.array(g3["tags"]["push pos u"][r], dtype=float)
        yn = np.array(g3["tags"]["push neg u"][r], dtype=float)
        ax.plot(xs, yp, color=col, linestyle="-", marker=mk, markersize=4.2)
        ax.plot(xs, yn, color=col, linestyle="--", marker=mk, markersize=3.6, alpha=0.80)
    hl = ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.1, alpha=0.85, zorder=1)
    hl._skip_overlap_check = True
    vl = ax.axvline(10.0, color=C_GRAY, linestyle=":", linewidth=1.2, alpha=0.8)
    vl._skip_overlap_check = True
    ax.set_xlim(-0.3, 22.0)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(-0.025, 0.022)
    ax.set_xlabel("Training step (×1k)")
    ax.set_ylabel("Signed trunk push along u")

    dg_gm = g3["sign_frac_diagnostic"]["gm"]
    dg_hd = g3["sign_frac_diagnostic"]["hadlmh_gm"]
    gm_g4_lo = min(dg_gm["g4_share_pos_win_2k_to_16k"] + dg_gm["g4_share_neg_win_2k_to_16k"]) * 100
    gm_g4_hi = max(dg_gm["g4_share_pos_win_2k_to_16k"] + dg_gm["g4_share_neg_win_2k_to_16k"]) * 100
    hd_g4_lo = min(dg_hd["g4_share_pos_win_2k_to_16k"] + dg_hd["g4_share_neg_win_2k_to_16k"]) * 100
    hd_g4_hi = max(dg_hd["g4_share_pos_win_2k_to_16k"] + dg_hd["g4_share_neg_win_2k_to_16k"]) * 100
    net200_gm = g3["tags"]["push u hb"]["gm"][0]
    net200_hd = g3["tags"]["push u hb"]["hadlmh_gm"][0]
    ax.set_title(
        "(b) Trunk push along u (from 0.2k): pos (solid) & neg (dashed)\n"
        f"0.2k net {net200_gm:+.3f}/{net200_hd:+.3f}; g4 {hd_g4_lo:.0f}–{hd_g4_hi:.0f}% (had) & {gm_g4_lo:.0f}–{gm_g4_hi:.0f}% (_gm)",
        fontsize=9.3, loc="left",
    )
    place_repelled_right_labels(
        ax,
        [
            (g3["tags"]["push pos u"]["lmdetach_gm"][i16k], f"detach pos {g3['tags']['push pos u']['lmdetach_gm'][i16k]:+.4f}", C_DET),
            (g3["tags"]["push neg u"]["hadlmh_gm"][i16k], f"hadlmh neg {g3['tags']['push neg u']['hadlmh_gm'][i16k]:+.4f}", C_HAD),
            (g3["tags"]["push neg u"]["gm"][i16k], f"_gm neg {g3['tags']['push neg u']['gm'][i16k]:+.4f}", C_GM),
            (g3["tags"]["push pos u"]["gm"][i16k], f"_gm pos {g3['tags']['push pos u']['gm'][i16k]:+.4f}", C_GM),
            (g3["tags"]["push pos u"]["hadlmh_gm"][i16k], f"hadlmh pos {g3['tags']['push pos u']['hadlmh_gm'][i16k]:+.4f}", C_HAD),
            (g3["tags"]["push neg u"]["lmdetach_gm"][i16k], f"detach neg {g3['tags']['push neg u']['lmdetach_gm'][i16k]:+.4f}", C_DET),
        ],
        x_data_end=16.0, x_text=16.45, fontsize=8.2, min_gap_frac=0.105,
    )

    # (c) Term B vs Term A magnitude: u (solid) vs random v (dashed)
    ax = axes[1, 0]
    for r, col, mk in [("gm", C_GM, "o"), ("lmdetach_gm", C_DET, "s"), ("hadlmh_gm", C_HAD, "^")]:
        yu = np.array(g3["tags"]["u |B|/|A|"][r], dtype=float)
        yv = np.array(g3["tags"]["v |B|/|A|"][r], dtype=float)
        ax.plot(xs, yu, color=col, linestyle="-", marker=mk, markersize=4.4)
        ax.plot(xs, yv, color=col, linestyle="--", marker=mk, markersize=3.6, alpha=0.75)
    hl = ax.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.0, alpha=0.8)
    hl._skip_overlap_check = True
    vl = ax.axvline(10.0, color=C_GRAY, linestyle=":", linewidth=1.2, alpha=0.8)
    vl._skip_overlap_check = True
    ax.set_yscale("log")
    ax.set_xlim(-0.3, 21.8)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(0.04, 85.0)
    ax.set_xlabel("Training step (×1k)")
    ax.set_ylabel("|B| / |A| ratio (log)")

    max_u_ge1k = max(
        g3["tags"]["u |B|/|A|"][r][i]
        for r in ("gm", "lmdetach_gm", "hadlmh_gm")
        for i, step in enumerate(g3["xs"])
        if step >= 1000
    )
    all_v_ba = [
        g3["tags"]["v |B|/|A|"][r][i]
        for r in ("gm", "lmdetach_gm", "hadlmh_gm")
        for i in range(len(g3["xs"]))
    ]
    ax.set_title(
        "(c) Term B vs Term A magnitude (log scale)\n"
        f"u (solid): Term A dominates (≤ {max_u_ge1k:.2f})  |  v (dashed): Term B ({min(all_v_ba):.1f}–{max(all_v_ba):.1f}×)",
        fontsize=9.5, loc="left",
    )
    place_repelled_right_labels(
        ax,
        [
            (g3["tags"]["v |B|/|A|"]["gm"][i16k], f"_gm v {g3['tags']['v |B|/|A|']['gm'][i16k]:.1f}", C_GM),
            (g3["tags"]["v |B|/|A|"]["hadlmh_gm"][i16k], f"hadlmh v {g3['tags']['v |B|/|A|']['hadlmh_gm'][i16k]:.1f}", C_HAD),
            (g3["tags"]["v |B|/|A|"]["lmdetach_gm"][i16k], f"detach v {g3['tags']['v |B|/|A|']['lmdetach_gm'][i16k]:.1f}", C_DET),
            (g3["tags"]["u |B|/|A|"]["hadlmh_gm"][i16k], f"hadlmh u {g3['tags']['u |B|/|A|']['hadlmh_gm'][i16k]:.2f}", C_HAD),
            (g3["tags"]["u |B|/|A|"]["gm"][i16k], f"_gm u {g3['tags']['u |B|/|A|']['gm'][i16k]:.2f}", C_GM),
            (g3["tags"]["u |B|/|A|"]["lmdetach_gm"][i16k], f"detach u {g3['tags']['u |B|/|A|']['lmdetach_gm'][i16k]:.2f}", C_DET),
        ],
        x_data_end=16.0, x_text=16.45, fontsize=8.3, min_gap_frac=0.105,
    )

    # (d) Self-limiting sign frac: u (solid) vs v (dashed)
    ax = axes[1, 1]
    for r, col, mk in [("gm", C_GM, "o"), ("lmdetach_gm", C_DET, "s"), ("hadlmh_gm", C_HAD, "^")]:
        yu = np.array(g3["tags"]["u sign(B)==sign(a) frac"][r], dtype=float)
        yv = np.array(g3["tags"]["v sign(B)==sign(a) frac"][r], dtype=float)
        ax.plot(xs, yu, color=col, linestyle="-", marker=mk, markersize=4.4)
        ax.plot(xs, yv, color=col, linestyle="--", marker=mk, markersize=3.4, alpha=0.68)
    hl = ax.axhline(0.50, color="black", linestyle=":", linewidth=1.1, alpha=0.7)
    hl._skip_overlap_check = True
    vl = ax.axvline(10.0, color=C_GRAY, linestyle=":", linewidth=1.2, alpha=0.8)
    vl._skip_overlap_check = True
    ax.set_xlim(-0.3, 21.8)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(0.30, 1.04)
    ax.set_xlabel("Training step (×1k)")
    ax.set_ylabel("Fraction with sign(B) == sign(a)")

    dg_dt = g3["sign_frac_diagnostic"]["lmdetach_gm"]
    u10_hd = g3["tags"]["u sign(B)==sign(a) frac"]["hadlmh_gm"][i10k]
    ax.set_title(
        "(d) Self-limiting sign frac: u (solid) vs v (dashed)\n"
        f"detach u > v on {dg_dt['ge_8k_count_u_gt_v']}/{dg_dt['ge_8k_n']} ≥ 8k  |  hadlmh < 0.50 ({u10_hd:.3f} @10k)",
        fontsize=9.5, loc="left",
    )
    place_repelled_right_labels(
        ax,
        [
            (g3["tags"]["u sign(B)==sign(a) frac"]["lmdetach_gm"][i16k], f"detach u {g3['tags']['u sign(B)==sign(a) frac']['lmdetach_gm'][i16k]:.3f}", C_DET),
            (g3["tags"]["v sign(B)==sign(a) frac"]["gm"][i16k], f"_gm v {g3['tags']['v sign(B)==sign(a) frac']['gm'][i16k]:.3f}", C_GM),
            (g3["tags"]["u sign(B)==sign(a) frac"]["gm"][i16k], f"_gm u {g3['tags']['u sign(B)==sign(a) frac']['gm'][i16k]:.3f}", C_GM),
            (g3["tags"]["v sign(B)==sign(a) frac"]["hadlmh_gm"][i16k], f"hadlmh v {g3['tags']['v sign(B)==sign(a) frac']['hadlmh_gm'][i16k]:.3f}", C_HAD),
            (g3["tags"]["v sign(B)==sign(a) frac"]["lmdetach_gm"][i16k], f"detach v {g3['tags']['v sign(B)==sign(a) frac']['lmdetach_gm'][i16k]:.3f}", C_DET),
            (g3["tags"]["u sign(B)==sign(a) frac"]["hadlmh_gm"][i16k], f"hadlmh u {g3['tags']['u sign(B)==sign(a) frac']['hadlmh_gm'][i16k]:.3f}", C_HAD),
        ],
        x_data_end=16.0, x_text=16.45, fontsize=8.3, min_gap_frac=0.105,
    )

    return atomic_savefig(fig, "fig_3arm_feedback_loop_16k")


# ------------------------- Figure 3: Appendix Freeze-γ + Hadamard -------------------------

def plot_fig3_appendix_freeze(data: dict) -> list[str]:
    app = data["appendix_freeze_hadlmh"]
    d3 = app["postH_head_basis_D3"]
    rp = app["residual_probe_64seqs"]
    pw = app["paired_4window_spread_probe"]
    tb_sum = app["tb_16k_summary"]

    fig = plt.figure(figsize=(17.5, 6.8), constrained_layout=False)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.11, wspace=0.34)
    outer = GridSpec(1, 3, figure=fig, left=0.06, right=0.97, top=0.80, bottom=0.11, wspace=0.34)

    fig.suptitle(
        "Appendix Mechanism Extension: Freezing Final-LN γ ≡ 1 on Top of Hadamard (Single Seed)",
        y=0.955, fontsize=14.4, fontweight="bold",
    )

    labels_x = ["hadlmh @10k", "freeze+H @10k", "freeze+H @16k"]
    x_pos = np.arange(3)
    bar_cols = [C_HAD, C_FRZ, "#2B8CBE"]

    # Column 1: stacked subgridspec (NO twinx collisions!)
    gs0 = outer[0].subgridspec(2, 1, hspace=0.58)
    ax0_top = fig.add_subplot(gs0[0])
    bus_pct = [
        d3["hadlmh_10k"]["bus_energy_share"] * 100.0,
        d3["freeze_hadlmh_10k"]["bus_energy_share"] * 100.0,
        d3["freeze_hadlmh_16k"]["bus_energy_share"] * 100.0,
    ]
    chs = [
        d3["hadlmh_10k"]["bus_channel"],
        d3["freeze_hadlmh_10k"]["bus_channel"],
        d3["freeze_hadlmh_16k"]["bus_channel"],
    ]
    ax0_top.bar(x_pos, bus_pct, width=0.52, color=bar_cols, alpha=0.92)
    ax0_top.set_ylim(0, 44.0)
    ax0_top.set_xticks(x_pos)
    ax0_top.set_xticklabels(labels_x, fontsize=9.0)
    ax0_top.set_ylabel("Top post-H ch (%)")
    ax0_top.set_title("(a1) Post-H head-basis bus eliminated (D3)", fontsize=10.6)
    for xi, val, ch in zip(x_pos, bus_pct, chs):
        ax0_top.text(xi, val + 2.2, f"{val:.2f}% (ch {ch})", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax0_bot = fig.add_subplot(gs0[1])
    prs = [
        d3["hadlmh_10k"]["PR_post_pertok"],
        d3["freeze_hadlmh_10k"]["PR_post_pertok"],
        d3["freeze_hadlmh_16k"]["PR_post_pertok"],
    ]
    ax0_bot.bar(x_pos, prs, width=0.52, color="#E69F00", alpha=0.88)
    ax0_bot.set_ylim(0, 540.0)
    ax0_bot.set_xticks(x_pos)
    ax0_bot.set_xticklabels(labels_x, fontsize=9.0)
    ax0_bot.set_ylabel("PR_post_pertok")
    pr_ratio = prs[1] / prs[0]
    ax0_bot.set_title(f"(a2) Post-H participation ratio ({pr_ratio:.0f}× rise)", fontsize=10.6)
    for xi, pr in zip(x_pos, prs):
        ax0_bot.text(xi, pr + 22.0, f"{pr:.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#7C4D00")

    # Column 2: stacked subgridspec for residual probe (NO twinx collisions!)
    gs1 = outer[1].subgridspec(2, 1, hspace=0.58)
    ax1_top = fig.add_subplot(gs1[0])
    l24_top1_pct = [
        rp["hadlmh_10k"]["L24_top1"] * 100.0,
        rp["freeze_hadlmh_10k"]["L24_top1"] * 100.0,
        rp["freeze_hadlmh_16k"]["L24_top1"] * 100.0,
    ]
    ax1_top.bar(x_pos, l24_top1_pct, width=0.52, color="#CC79A7", alpha=0.90)
    ax1_top.set_ylim(0, 0.36)
    ax1_top.set_xticks(x_pos)
    ax1_top.set_xticklabels(labels_x, fontsize=9.0)
    ax1_top.set_ylabel("L24 top-1 (%)")
    ax1_top.set_title("(b1) Residual probe L24 top-1 share (64 seqs)", fontsize=10.6)
    for xi, v in zip(x_pos, l24_top1_pct):
        ax1_top.text(xi, v + 0.016, f"{v:.3f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#7A325A")

    ax1_bot = fig.add_subplot(gs1[1])
    mvf = [
        rp["hadlmh_10k"]["final_ln_in_mvf"],
        rp["freeze_hadlmh_10k"]["final_ln_in_mvf"],
        rp["freeze_hadlmh_16k"]["final_ln_in_mvf"],
    ]
    ax1_bot.bar(x_pos, mvf, width=0.52, color=bar_cols, alpha=0.92)
    ax1_bot.set_ylim(0, 0.64)
    ax1_bot.set_xticks(x_pos)
    ax1_bot.set_xticklabels(labels_x, fontsize=9.0)
    ax1_bot.set_ylabel("final_ln_in mvf")
    ax1_bot.set_title("(b2) Shared mean-vector energy frac (64 seqs)", fontsize=10.6)
    for xi, v in zip(x_pos, mvf):
        ax1_bot.text(xi, v + 0.026, f"{v:.3f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    # Column 3: Paired 4-window spread slopegraph (ZERO floating boxes!)
    ax2 = fig.add_subplot(outer[2])
    w_had = pw["hadlmh_10k_windows"]
    w_frz = pw["freeze_hadlmh_10k_windows"]
    diffs = pw["paired_diffs_10k"]
    win_cols = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    for idx in range(4):
        ax2.plot([0, 1], [w_had[idx], w_frz[idx]], color=win_cols[idx], marker="o", linewidth=2.4, markersize=6.5)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["hadlmh @10k", "freeze+H @10k"], fontsize=10.0)
    ax2.set_xlim(-0.42, 1.56)
    ax2.set_ylim(20.1, 24.4)
    ax2.set_ylabel("Shift-free spread m − mean (nat)")
    n_neg = sum(d < 0.0 for d in diffs)
    ax2.set_title(
        f"(c) Paired 4-window spread ({n_neg}/{len(diffs)} lower)\n"
        f"10k {pw['paired_mean_10k']:+.3f} nat · 16k TB {tb_sum['spread_delta_16k_vs_hadlmh_gm']:+.2f} · val Δ {tb_sum['val_delta_vs_hadlmh_gm_periodic']:+.4f}",
        fontsize=9.4, loc="left",
    )

    # Pixel-repelled left labels (W1..W4) and right labels (paired diffs)
    fig.canvas.draw()
    trans_d2a = ax2.transData + ax2.transAxes.inverted()
    trans_a2d = ax2.transAxes + ax2.transData.inverted()

    def repel_side(vals, labels, cols, x_anchor, x_txt, ha):
        pts = sorted([(float(trans_d2a.transform((x_anchor, v))[1]), v, l, c) for v, l, c in zip(vals, labels, cols)])
        ys = [p[0] for p in pts]
        gap = 0.085
        for _ in range(80):
            for i in range(len(ys) - 1):
                if ys[i + 1] - ys[i] < gap:
                    d = 0.5 * (gap - (ys[i + 1] - ys[i])) + 1e-4
                    ys[i] -= d
                    ys[i + 1] += d
            ys[0] = max(ys[0], 0.05)
            ys[-1] = min(ys[-1], 0.95)
        for (_, v, l, c), y_ax in zip(pts, ys):
            y_d = float(trans_a2d.transform((0.5, y_ax))[1])
            ax2.text(x_txt, y_d, l, color=c, fontsize=9.0, fontweight="bold", va="center", ha=ha)

    repel_side(w_had, [f"W{i+1}" for i in range(4)], win_cols, 0.0, -0.09, "right")
    repel_side(w_frz, [f"{diffs[i]:+.2f} nat" for i in range(4)], win_cols, 1.0, 1.09, "left")

    return atomic_savefig(fig, "fig_appendix_freeze_hadlmh")


def main() -> int:
    configure_style()
    with open(G3_PATH, "r", encoding="utf-8") as f:
        g3 = json.load(f)
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    written: list[str] = []
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        written.extend(plot_fig1_overview(g3))
        written.extend(plot_fig2_feedback(g3))
        written.extend(plot_fig3_appendix_freeze(data))
        if wrec:
            for w in wrec:
                print(f"WARNING: {w.category.__name__}: {w.message}", file=sys.stderr)
            return 2

    for p in written:
        print(f"Wrote {p} ({os.path.getsize(p)} bytes)")
    print(f"OK: {len(written)} files written, 0 matplotlib warnings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
