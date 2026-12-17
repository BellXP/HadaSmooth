#!/usr/bin/env python3
"""Generate Uno-style publication vector PDFs & 350-DPI PNGs for Incoherent Feedback.

User-Approved Uno Curve Craft (Example D + Liberation Sans unhinted typography):
  - 100% unified Liberation Sans (1:1 Helvetica/Arial) with `text.hinting = "none"`
    for balanced capital proportions (slender `S` in `Step (×10³)`, cap-aligned `Peak |x|`)
    and custom upright mathtext (ZERO thin STIX serif fallback, ZERO single-letter italics).
  - Solid high-contrast ink (#111111 primary, #27272A secondary — zero washed-out pale gray).
  - Confident `1.65–1.85 pt` curves with white-haloed markers & rounded `#F8FAFC` legend cards.
  - `fig_9b_depth`: `Deep amp.` redundant text removed; crisp upright `Peak |x|`.
  - `fig_appendix_freeze_gamma`: Distinct tap palette in Panel (c) (zero method-color collision).
  - Strict pixel-level zero-overlap verification before atomic save.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
PROJECT_ROOT = os.environ.get("INCOHERE_ROOT", os.path.dirname(SCRIPT_DIR))

def _resolve_json(data_rel: str, root_rel: str) -> str:
    p_data = os.path.join(DATA_DIR, data_rel)
    if os.path.exists(p_data):
        return p_data
    return os.path.join(PROJECT_ROOT, root_rel)

G3_PATH = _resolve_json("gm_3arm_16k.json", "analysis/cache/gm_3arm_2026-12-10_16k.json")
PROBE_2X2_PATH = _resolve_json("probe_9b_16k_2x2_and_orthov.json", "analysis/probe/probe_9b_16k_2x2_and_orthov.json")
PTQ_PATH = _resolve_json("ptq_9b_16k_eval.json", "analysis/probe/ptq_9b_16k_eval.json")
PTQ_SUPP_PATH = _resolve_json("ptq_9b_16k_v6_supp.json", "analysis/probe/ptq_9b_16k_v6_supp.json")
LMEVAL_P1_PATH = _resolve_json("lmeval_9b_16k_part1.json", "analysis/probe/lmeval_9b_16k_part1.json")
LMEVAL_P2_PATH = _resolve_json("lmeval_9b_16k_part2.json", "analysis/probe/lmeval_9b_16k_part2.json")
LMEVAL_SUPP_PATH = _resolve_json("lmeval_9b_16k_v6_supp.json", "analysis/probe/lmeval_9b_16k_v6_supp.json")

_default_fig_dir = os.path.join(SCRIPT_DIR, "figs") if os.path.isdir(DATA_DIR) else os.path.join(PROJECT_ROOT, "paper/IncoherentFeedback/figures")
FIG_DIR = os.environ.get("HADASMOOTH_FIG_DIR", _default_fig_dir)
PDF_DIR = os.environ.get("HADASMOOTH_PDF_DIR", FIG_DIR)
PNG_DIR = os.environ.get("HADASMOOTH_PNG_DIR", _default_fig_dir if os.path.isdir(DATA_DIR) else os.path.join(PROJECT_ROOT, "analysis/cache/figs"))
REVIEW_PNG_DIR = os.environ.get("FIGURES_REVIEW_DIR", "")

# Uno-Aligned Colorblind-Safe Academic Palette
BLACK = "#111111"
DARK = "#27272A"
C_BASE = "#27272A"     # Baseline (solid deep charcoal)
C_FBASE = "#D97706"    # Baseline + Frozen-gamma (warm amber-ochre)
C_DET = "#D95F0E"      # Mean-Detached (vermilion orange)
C_HAD = "#1D5FD6"      # HadaSmooth (Uno vibrant cobalt blue)
C_FRZ = "#0F766E"      # HadaSmooth + Frozen-gamma (deep emerald-teal)
C_QUAR = "#7C3AED"     # Baseline + Post-hoc Act. H (royal plum)

# Distinct tap colors for Fig 6(c) (never collides with method colors)
C_TAP_L24 = "#3F3F46"  # Solid zinc-charcoal (L24 4-stream)
C_TAP_FLN = "#38BDF8"  # Crisp sky-cyan (Final-LN input)

C_SPINE = "#27272A"
C_GRID = "#E4E7EC"
C_LEG_FC = "#F8FAFC"
C_LEG_EC = "#D4D4D8"


def configure_style() -> None:
    fn = None
    font_candidates = []
    env_font_dir = os.environ.get("HADASMOOTH_FONT_DIR", "")
    if env_font_dir:
        font_candidates.append((env_font_dir, "InterPlot"))
    font_candidates.extend([
        (os.path.expanduser("~/.fonts/inter-plot"), "InterPlot"),
        (os.path.expanduser("~/.fonts/liberation-sans"), "Liberation Sans"),
        ("/usr/share/fonts/truetype/liberation", "Liberation Sans"),
        ("/usr/share/fonts/truetype/liberation2", "Liberation Sans"),
    ])
    for d, cand in font_candidates:
        if os.path.isdir(d):
            ttfs = sorted(glob.glob(os.path.join(d, "*.ttf")))
            if ttfs:
                for p in ttfs:
                    fm.fontManager.addfont(p)
                try:
                    fn = fm.FontProperties(fname=ttfs[0]).get_name()
                except Exception:
                    fn = cand
                break
    if fn is None:
        avail = {f.name for f in fm.fontManager.ttflist}
        for cand in ("InterPlot", "Liberation Sans", "Helvetica", "Arial", "DejaVu Sans"):
            if cand in avail:
                fn = cand
                break
        if fn is None:
            fn = "DejaVu Sans"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [fn, "Liberation Sans", "Helvetica", "Arial", "DejaVu Sans"],
        "text.hinting": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": fn,
        "mathtext.it": fn,
        "mathtext.bf": f"{fn}:bold",
        "mathtext.bfit": f"{fn}:bold",
        "mathtext.cal": f"{fn}:bold",
        "mathtext.fallback": "stixsans",
        "font.size": 6.8,
        "axes.titlesize": 7.45,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.2,
        "axes.labelsize": 6.8,
        "axes.labelpad": 3.2,
        "axes.labelcolor": BLACK,
        "legend.fontsize": 6.70,
        "legend.fancybox": True,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "xtick.color": "#18181B",
        "ytick.color": "#18181B",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.80,
        "ytick.major.width": 0.80,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.88,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.alpha": 1.0,
        "grid.linestyle": "-",
        "grid.linewidth": 0.55,
        "lines.linewidth": 1.70,
        "lines.markersize": 4.1,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_line_axis(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#F1F3F7", linestyle="-", linewidth=0.45)
    ax.yaxis.grid(True, color=C_GRID, linestyle="-", linewidth=0.55)


def style_bar_axis(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color=C_GRID, linestyle="-", linewidth=0.55)


def panel_title(ax: plt.Axes, letter: str, text: str) -> None:
    ax.set_title(f"({letter}) {text}", loc="left", fontweight="bold", color=BLACK)


def rounded_legend(ax: plt.Axes, **kwargs) -> plt.Legend:
    defaults = dict(
        frameon=True,
        fancybox=True,
        framealpha=0.95,
        facecolor="#FFFFFF",
        edgecolor="#DCE2EC",
        borderpad=0.25,
        labelspacing=0.19,
        handletextpad=0.38,
    )
    defaults.update(kwargs)
    leg = ax.legend(**defaults)
    leg.get_frame().set_linewidth(0.65)
    return leg


def top_shared_legend(fig: plt.Figure, handles: list, ncol: int, **kwargs) -> plt.Legend:
    defaults = dict(
        handles=handles,
        ncol=ncol,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.992),
        frameon=True,
        fancybox=True,
        facecolor="#FAFBFC",
        edgecolor="#DCE2EC",
        fontsize=6.70,
        borderpad=0.26,
        columnspacing=1.20,
        handlelength=1.90,
        handletextpad=0.45,
    )
    defaults.update(kwargs)
    leg = fig.legend(**defaults)
    leg.get_frame().set_linewidth(0.70)
    return leg


def span_down_arrow(
    ax: plt.Axes,
    x_val: float,
    y_top: float,
    y_bot: float,
    *,
    color: str = C_HAD,
    lw: float = 1.40,
    head_len_pt: float = 4.4,
    head_w_pt: float = 4.7,
    cap_half_pt: float = 2.6,
    top_gap_pt: float = 3.2,
    bot_gap_pt: float = 3.0,
) -> float:
    """Physical-point vertical downward span arrow from `y_top` down to `y_bot`; returns midpoint y."""
    fig = ax.figure
    fw_in, fh_in = fig.get_size_inches()
    pos = ax.get_position()
    ax_w_pt = max(fw_in * pos.width * 72.0, 1.0)
    ax_h_pt = max(fh_in * pos.height * 72.0, 1.0)
    x0, x1 = ax.get_xlim()
    dx_per_pt = (x1 - x0) / ax_w_pt

    is_log = ax.get_yscale() == "log"
    y0, y1 = ax.get_ylim()
    if is_log:
        ly0, ly1 = np.log10(y0), np.log10(y1)
        dly_per_pt = (ly1 - ly0) / ax_h_pt
        ly_start = np.log10(y_top) - top_gap_pt * dly_per_pt
        ly_tip = np.log10(y_bot) + bot_gap_pt * dly_per_pt
        ly_base = ly_tip + head_len_pt * dly_per_pt
        ly_shaft = ly_tip + head_len_pt * 0.75 * dly_per_pt
        ys_start, ys_tip, ys_base, ys_shaft = 10**ly_start, 10**ly_tip, 10**ly_base, 10**ly_shaft
        y_mid = 10 ** (0.5 * (ly_start + ly_tip))
    else:
        dy_per_pt = (y1 - y0) / ax_h_pt
        ys_start = y_top - top_gap_pt * dy_per_pt
        ys_tip = y_bot + bot_gap_pt * dy_per_pt
        ys_base = ys_tip + head_len_pt * dy_per_pt
        ys_shaft = ys_tip + head_len_pt * 0.75 * dy_per_pt
        y_mid = 0.5 * (ys_start + ys_tip)

    if cap_half_pt > 0:
        cap_dx = cap_half_pt * dx_per_pt
        l_cap, = ax.plot([x_val - cap_dx, x_val + cap_dx], [ys_start, ys_start],
                         color=color, lw=lw, solid_capstyle="round", zorder=4.5)
        l_cap._skip_overlap_check = False
    l_sh, = ax.plot([x_val, x_val], [ys_start, ys_shaft],
                    color=color, lw=lw, solid_capstyle="round", zorder=4.5)
    l_sh._skip_overlap_check = False
    hw_dx = (head_w_pt * 0.5) * dx_per_pt
    tri = Polygon([(x_val, ys_tip), (x_val - hw_dx, ys_base), (x_val + hw_dx, ys_base)],
                  closed=True, facecolor=color, edgecolor=color, lw=0.35, joinstyle="round", zorder=4.6)
    ax.add_patch(tri)
    return float(y_mid)


def span_double_arrow(
    ax: plt.Axes,
    x_val: float,
    y_top: float,
    y_bot: float,
    *,
    color: str = C_HAD,
    lw: float = 1.35,
    head_len_pt: float = 4.0,
    head_w_pt: float = 4.4,
    gap_pt: float = 2.6,
) -> float:
    """Physical-point vertical double-headed span arrow between `y_top` and `y_bot`."""
    fig = ax.figure
    fw_in, fh_in = fig.get_size_inches()
    pos = ax.get_position()
    ax_w_pt = max(fw_in * pos.width * 72.0, 1.0)
    ax_h_pt = max(fh_in * pos.height * 72.0, 1.0)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx_per_pt = (x1 - x0) / ax_w_pt
    dy_per_pt = (y1 - y0) / ax_h_pt

    yt_tip = y_top - gap_pt * dy_per_pt
    yt_base = yt_tip - head_len_pt * dy_per_pt
    yt_shaft = yt_tip - head_len_pt * 0.75 * dy_per_pt

    yb_tip = y_bot + gap_pt * dy_per_pt
    yb_base = yb_tip + head_len_pt * dy_per_pt
    yb_shaft = yb_tip + head_len_pt * 0.75 * dy_per_pt

    ax.plot([x_val, x_val], [yb_shaft, yt_shaft], color=color, lw=lw, solid_capstyle="round", zorder=4.5)
    hw_dx = (head_w_pt * 0.5) * dx_per_pt
    for tip_y, base_y in ((yt_tip, yt_base), (yb_tip, yb_base)):
        tri = Polygon([(x_val, tip_y), (x_val - hw_dx, base_y), (x_val + hw_dx, base_y)],
                      closed=True, facecolor=color, edgecolor=color, lw=0.35, joinstyle="round", zorder=4.6)
        ax.add_patch(tri)
    return float(0.5 * (yt_tip + yb_tip))


def _clean_marker_indices(xs: np.ndarray, targets_k: tuple[float, ...] = (0, 2, 4, 6, 8, 10, 12, 14, 16)) -> list[int]:
    idxs = []
    for t in targets_k:
        if t < xs[0] - 0.15 or t > xs[-1] + 0.15:
            continue
        i = int(np.argmin(np.abs(xs - t)))
        if i not in idxs:
            idxs.append(i)
    return idxs


def _bboxes_overlap(a, b, tol_px: float = 0.5) -> bool:
    return (
        (a.x0 + tol_px < b.x1)
        and (b.x0 + tol_px < a.x1)
        and (a.y0 + tol_px < b.y1)
        and (b.y0 + tol_px < a.y1)
    )


def _seg_intersects_aabb(x0, y0, x1, y1, bx0, by0, bx1, by1) -> bool:
    dx, dy = x1 - x0, y1 - y0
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
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer)
    W, H = float(fig_bb.width), float(fig_bb.height)

    items = []
    if fig._suptitle is not None and fig._suptitle.get_visible() and fig._suptitle.get_text().strip():
        raise AssertionError(f"[{name}] suptitle is banned in publication figures")
    for li, leg in enumerate(fig.legends):
        if leg.get_visible():
            items.append((f"fig_legend[{li}]", leg.get_window_extent(renderer)))

    for ai, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        if ax.title.get_visible() and ax.title.get_text().strip():
            if "\n" in ax.title.get_text():
                raise AssertionError(f"[{name}] multi-line conclusion title banned on ax{ai}")
            items.append((f"ax{ai}.title:{ax.title.get_text()[:28]}", ax.title.get_window_extent(renderer)))
        if ax.xaxis.label.get_visible() and ax.xaxis.label.get_text().strip():
            items.append((f"ax{ai}.xlabel:{ax.xaxis.label.get_text()[:24]}", ax.xaxis.label.get_window_extent(renderer)))
        if ax.yaxis.label.get_visible() and ax.yaxis.label.get_text().strip():
            items.append((f"ax{ai}.ylabel:{ax.yaxis.label.get_text()[:24]}", ax.yaxis.label.get_window_extent(renderer)))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            leg_bb = leg.get_window_extent(renderer)
            items.append((f"ax{ai}.legend", leg_bb))
            for pi, patch in enumerate(ax.patches):
                if not patch.get_visible() or getattr(patch, "_skip_overlap_check", False):
                    continue
                pbb = patch.get_window_extent(renderer)
                if pbb.width > 0 and pbb.height > 0 and _bboxes_overlap(leg_bb, pbb, tol_px=0.5):
                    raise AssertionError(f"[{name}] Legend overlaps bar {pi} on ax{ai}")

        ax_bb = ax.get_window_extent(renderer)
        for ti, txt in enumerate(ax.texts):
            if not txt.get_visible() or not txt.get_text().strip():
                continue
            bb = txt.get_window_extent(renderer)
            if bb.width <= 0 or bb.height <= 0:
                continue
            items.append((f"ax{ai}.text[{ti}]:{txt.get_text()[:24]!r}", bb))
            for li, line in enumerate(ax.lines):
                if not line.get_visible() or getattr(line, "_skip_overlap_check", False):
                    continue
                xy = line.get_xydata()
                if xy is None or len(xy) < 2:
                    continue
                disp = ax.transData.transform(xy)
                for k in range(len(disp) - 1):
                    x0, y0 = disp[k]
                    x1, y1 = disp[k + 1]
                    if not (np.isfinite(x0) and np.isfinite(y0) and np.isfinite(x1) and np.isfinite(y1)):
                        continue
                    if _seg_intersects_aabb(x0, y0, x1, y1, bb.x0 + 1.0, bb.y0 + 1.0, bb.x1 - 1.0, bb.y1 - 1.0):
                        raise AssertionError(f"[{name}] Label {txt.get_text()!r} overlaps curve {li} on ax{ai}")
            for pi, patch in enumerate(ax.patches):
                if not patch.get_visible() or getattr(patch, "_skip_overlap_check", False):
                    continue
                pbb = patch.get_window_extent(renderer)
                if pbb.width > 0 and pbb.height > 0 and _bboxes_overlap(bb, pbb, tol_px=1.0):
                    raise AssertionError(f"[{name}] Label {txt.get_text()!r} overlaps bar {pi} on ax{ai}")

        for tick in ax.get_xticklabels():
            if tick.get_visible() and tick.get_text().strip():
                bb = tick.get_window_extent(renderer)
                if bb.width > 0 and bb.height > 0 and bb.x0 >= ax_bb.x0 - 40 and bb.x1 <= ax_bb.x1 + 40:
                    items.append((f"ax{ai}.xtick:{tick.get_text()[:16]}", bb))

    violations = []
    for lbl, bb in items:
        if bb.x0 < -2.0 or bb.y0 < -2.0 or bb.x1 > W + 2.0 or bb.y1 > H + 2.0:
            violations.append(f"CLIP {lbl}: ({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) vs ({W:.1f},{H:.1f})")
    for i in range(len(items)):
        li, bi = items[i]
        for j in range(i + 1, len(items)):
            lj, bj = items[j]
            if _bboxes_overlap(bi, bj, tol_px=0.5):
                violations.append(f"OVERLAP {li} <-> {lj}")
    if violations:
        raise AssertionError(f"[{name}] {len(violations)} layout violations:\n" + "\n".join(violations[:12]))
    print(f"  [ZERO-OVERLAP PASS] {name}: {len(items)} bboxes verified, 0 violations")


def atomic_savefig(fig: plt.Figure, stem: str) -> list[str]:
    assert_no_overlaps(fig, stem)
    written = []
    targets = [(PDF_DIR, ".pdf", 350)]
    if PNG_DIR != PDF_DIR:
        targets.append((PNG_DIR, ".png", 350))
    else:
        targets.append((PNG_DIR, ".png", 350))
    if REVIEW_PNG_DIR:
        targets.append((REVIEW_PNG_DIR, ".png", 350))
    for folder, ext, dpi in targets:
        os.makedirs(folder, exist_ok=True)
        dst = os.path.join(folder, stem + ext)
        fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=ext, dir=folder)
        os.close(fd)
        try:
            fig.savefig(tmp, dpi=dpi, format=ext.lstrip("."), facecolor="white")
            os.chmod(tmp, 0o644)
            os.replace(tmp, dst)
            written.append(dst)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    plt.close(fig)
    return written


# ---------------- Figure 2 (1x3): 9B 16k Pretraining Overview ----------------
def plot_fig2_overview(g3: dict) -> list[str]:
    xs = np.array(g3["xs"], dtype=float) / 1000.0
    mk_idx = _clean_marker_indices(xs, (0, 2, 4, 6, 8, 10, 12, 14, 16))
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.08))
    fig.subplots_adjust(left=0.095, right=0.988, top=0.76, bottom=0.20, wspace=0.35)

    handles = [
        Line2D([0], [0], color=C_BASE, marker="o", mfc=C_BASE, mec="white", mew=0.65, lw=1.70, ms=4.3, label="Baseline"),
        Line2D([0], [0], color=C_DET, marker="s", mfc=C_DET, mec="white", mew=0.65, lw=1.70, ms=4.1, label="Mean-Detached"),
        Line2D([0], [0], color=C_HAD, marker="^", mfc=C_HAD, mec="white", mew=0.65, lw=1.90, ms=4.7, label="HadaSmooth (Ours)"),
        Line2D([0], [0], color=C_FRZ, marker="D", mfc="white", mec=C_FRZ, mew=1.05, lw=1.55, ms=3.7,
               linestyle="--", label="HadaSmooth + Frozen-γ"),
    ]
    top_shared_legend(fig, handles, ncol=4, columnspacing=1.15)

    arm_specs = [
        ("gm", C_BASE, "o", "-", 1.70, C_BASE, "white", 0.60, 4.1, 2.6),
        ("lmdetach_gm", C_DET, "s", "-", 1.70, C_DET, "white", 0.60, 4.0, 2.8),
        ("hadlmh_gm", C_HAD, "^", "-", 1.90, C_HAD, "white", 0.60, 4.6, 3.5),
        ("freezefinaln_hadlmh", C_FRZ, "D", "--", 1.50, "white", C_FRZ, 1.00, 3.6, 3.2),
    ]

    # (a) Validation Loss Delta vs Baseline (3k-16k)
    ax = axes[0]
    style_line_axis(ax)
    m3k = xs >= 3.0
    xs3 = xs[m3k]
    mk3 = _clean_marker_indices(xs3, (3, 4, 6, 8, 10, 12, 14, 16))
    y_base = np.array(g3["tags"]["val loss"]["gm"], dtype=float)
    hl = ax.axhline(0.0, color="#71717A", linestyle=":", linewidth=0.90, zorder=1)
    hl._skip_overlap_check = True
    for r, col, mk, ls, lw, mfc, mec, mew, ms, zo in arm_specs[1:]:
        y = np.array(g3["tags"]["val loss"][r], dtype=float) - y_base
        ax.plot(xs3, y[m3k], color=col, marker=mk, mfc=mfc, mec=mec, mew=mew, ms=ms,
                markevery=mk3, linestyle=ls, linewidth=lw, zorder=zo)
    vl = ax.axvline(10.0, color="#A1A1AA", linestyle="--", linewidth=0.90, zorder=1)
    vl._skip_overlap_check = True
    ax.text(10.30, 0.0101, "LR decay", fontsize=6.25, fontweight="bold", color="#475569", ha="left", va="center")
    ax.set_xlim(2.6, 16.6)
    ax.set_xticks([4, 8, 12, 16])
    ax.set_ylim(-0.0028, 0.0116)
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel("ΔVal CE vs. Base (nat)")
    panel_title(ax, "a", "Validation Loss Delta")

    # (b) Layer-24 top-1 share
    ax = axes[1]
    style_line_axis(ax)
    for r, col, mk, ls, lw, mfc, mec, mew, ms, zo in arm_specs:
        y = np.array(g3["tags"]["L24 top1 share"][r], dtype=float)
        ax.plot(xs, y, color=col, marker=mk, mfc=mfc, mec=mec, mew=mew, ms=ms,
                markevery=mk_idx, linestyle=ls, linewidth=lw, zorder=zo)
    vl = ax.axvline(10.0, color="#A1A1AA", linestyle="--", linewidth=0.90, zorder=1)
    vl._skip_overlap_check = True
    ax.set_yscale("log")
    ax.set_xlim(-0.4, 16.6)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(3e-4, 0.58)
    ax.minorticks_off()
    yb15 = float(np.interp(15.0, xs, g3["tags"]["L24 top1 share"]["gm"]))
    yh15 = float(np.interp(15.0, xs, g3["tags"]["L24 top1 share"]["hadlmh_gm"]))
    ym15 = span_down_arrow(ax, 15.0, yb15, yh15, color=C_HAD)
    ax.text(14.42, ym15, "54×", fontsize=6.5, fontweight="bold",
            color=C_HAD, ha="right", va="center")
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel("Top-1 energy share (log)")
    panel_title(ax, "b", "Layer-24 Top-1 Share")

    # (c) Layer-24 Peak |x|
    ax = axes[2]
    style_line_axis(ax)
    for r, col, mk, ls, lw, mfc, mec, mew, ms, zo in arm_specs:
        y = np.array(g3["tags"]["L24 max"][r], dtype=float)
        ax.plot(xs, y, color=col, marker=mk, mfc=mfc, mec=mec, mew=mew, ms=ms,
                markevery=mk_idx, linestyle=ls, linewidth=lw, zorder=zo)
    vl = ax.axvline(10.0, color="#A1A1AA", linestyle="--", linewidth=0.90, zorder=1)
    vl._skip_overlap_check = True
    ax.set_xlim(-0.4, 16.6)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(-2.5, 93.0)
    yb15c = float(np.interp(15.0, xs, g3["tags"]["L24 max"]["gm"]))
    yh15c = float(np.interp(15.0, xs, g3["tags"]["L24 max"]["hadlmh_gm"]))
    ym15c = span_down_arrow(ax, 15.0, yb15c, yh15c, color=C_HAD)
    ax.text(14.42, ym15c, "8.5×", fontsize=6.5, fontweight="bold",
            color=C_HAD, ha="right", va="center")
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel("Peak residual max |x|")
    panel_title(ax, "c", "Layer-24 Peak |x|")

    return atomic_savefig(fig, "fig_9b_overview")


# ---------------- Figure 3 (1x3): Online Monitor & Orthogonal Restoring Force ----------------
def plot_fig3_monitor(g3: dict, probe2x2: dict) -> list[str]:
    xs = np.array(g3["xs"], dtype=float) / 1000.0
    mk_idx = _clean_marker_indices(xs, (0, 2, 4, 6, 8, 10, 12, 14, 16))
    mk_push = _clean_marker_indices(xs, (2, 4, 6, 8, 10, 12, 14, 16))
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.10))
    fig.subplots_adjust(left=0.095, right=0.988, top=0.76, bottom=0.20, wspace=0.36)

    arm_handles = [
        Line2D([0], [0], color=C_BASE, marker="o", mfc=C_BASE, mec="white", mew=0.65, lw=1.70, ms=4.3, label="Baseline"),
        Line2D([0], [0], color=C_DET, marker="s", mfc=C_DET, mec="white", mew=0.65, lw=1.70, ms=4.1, label="Mean-Detached"),
        Line2D([0], [0], color=C_HAD, marker="^", mfc=C_HAD, mec="white", mew=0.65, lw=1.85, ms=4.6,
               label="HadaSmooth (head: dashed, res.: solid)"),
    ]
    top_shared_legend(fig, arm_handles, ncol=3, columnspacing=1.35)

    # (a) Basis relocation
    ax = axes[0]
    style_line_axis(ax)
    y_gm = np.array(g3["tags"]["mu top1 share hb"]["gm"], dtype=float)
    y_dt = np.array(g3["tags"]["mu top1 share hb"]["lmdetach_gm"], dtype=float)
    y_hd_hb = np.array(g3["tags"]["mu top1 share hb"]["hadlmh_gm"], dtype=float)
    y_hd_rb = np.array(g3["tags"]["mu top1 share rb"]["hadlmh_gm"], dtype=float)

    ax.plot(xs, y_gm, color=C_BASE, ls="-", lw=1.70, marker="o", mfc=C_BASE, mec="white", mew=0.60, ms=4.0, markevery=mk_idx)
    ax.plot(xs, y_dt, color=C_DET, ls="-", lw=1.70, marker="s", mfc=C_DET, mec="white", mew=0.60, ms=3.9, markevery=mk_idx)
    ax.plot(xs, y_hd_hb, color=C_HAD, ls="--", lw=1.70, marker="^", mfc="white", mec=C_HAD, mew=1.05, ms=4.0, markevery=mk_idx)
    ax.plot(xs, y_hd_rb, color=C_HAD, ls="-", lw=1.85, marker="v", mfc=C_HAD, mec="white", mew=0.60, ms=4.3, markevery=mk_idx, zorder=3.5)
    vl = ax.axvline(10.0, color="#A1A1AA", linestyle="--", linewidth=0.90, zorder=1)
    vl._skip_overlap_check = True
    ax.set_xlim(-0.4, 17.40)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(-0.004, 0.088)
    span_double_arrow(ax, 16.78, float(y_hd_hb[-1]), float(y_hd_rb[-1]), color=C_HAD, gap_pt=1.8)
    ax.text(16.02, 0.0345, "35.7×\nsplit", fontsize=6.4, fontweight="bold",
            color=C_HAD, ha="right", va="center", linespacing=1.14)
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel(r"Mean top-1 $\mathrm{L}_1$ share")
    panel_title(ax, "a", "Head vs. Residual Basis")

    # (b) Head-to-Trunk Push
    ax = axes[1]
    style_line_axis(ax)
    for r, col, mk in [("gm", C_BASE, "o"), ("hadlmh_gm", C_HAD, "^"), ("lmdetach_gm", C_DET, "s")]:
        yp = np.array(g3["tags"]["push pos u"][r], dtype=float)
        yn = np.array(g3["tags"]["push neg u"][r], dtype=float)
        ax.plot(xs, yp, color=col, ls="-", lw=1.65, marker=mk, mfc=col, mec="white", mew=0.55, markevery=mk_push, ms=3.8)
        ax.plot(xs, yn, color=col, ls="--", lw=1.45, marker=mk, mfc="white", mec=col, mew=0.95, markevery=mk_push, ms=3.3)
    hl = ax.axhline(0.0, color="#71717A", linestyle="-", linewidth=0.80, zorder=1)
    hl._skip_overlap_check = True
    vl = ax.axvline(10.0, color="#A1A1AA", linestyle="--", linewidth=0.90, zorder=1)
    vl._skip_overlap_check = True
    ax.text(15.9, 0.0176, "Δ < 0 (dashed)", fontsize=6.25, fontweight="bold", color=DARK, ha="right", va="center")
    ax.text(15.9, -0.0206, "Δ > 0 (solid)", fontsize=6.25, fontweight="bold", color=DARK, ha="right", va="center")
    ax.set_xlim(-0.55, 16.6)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(-0.025, 0.022)
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel("Push along u (pos / neg)")
    panel_title(ax, "b", "Head-to-Trunk Push")

    # (c) Orthogonal Restoring
    ax = axes[2]
    style_bar_axis(ax)
    arm_keys = ["baseline_16k", "hadasmooth_16k", "detached_16k"]
    arm_labels = ["Base", "Hada.", "Det."]
    u_rms = [probe2x2["arms"][a]["ortho_v_probe"]["unconfounded_B_comparison"]["norm_cov_p_u_over_rms"] for a in arm_keys]
    v_rms = [probe2x2["arms"][a]["ortho_v_probe"]["unconfounded_B_comparison"]["norm_cov_p_v_ortho_over_rms"] for a in arm_keys]
    u_sd = [probe2x2["arms"][a]["ortho_v_probe"]["unconfounded_B_comparison"]["norm_cov_p_u_over_sd"] for a in arm_keys]
    ratios = [v / u for v, u in zip(v_rms, u_rms)]

    x = np.arange(len(arm_keys))
    w = 0.25
    bar_kw = dict(edgecolor="#FFFFFF", linewidth=0.70, zorder=3)
    ax.bar(x - w, u_rms, width=w, color="#3F3F46", label="u (RMS)", **bar_kw)
    ax.bar(x, v_rms, width=w, color=C_HAD, label="v ⊥ u (RMS)", **bar_kw)
    ax.bar(x + w, u_sd, width=w, color="#93C5FD", label="u (SD)", **bar_kw)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels)
    max_bar = max(max(v_rms), max(u_sd))
    ax.set_ylim(0.0, max(1.22, max_bar * 1.62))
    ax.set_ylabel("Restoring sensitivity")
    ax.set_title("(c) Restoring (u vs. v ⊥ u)", loc="left", fontweight="bold", color=BLACK)
    rounded_legend(ax, loc="upper right", fontsize=6.2, ncol=2, columnspacing=0.65, handlelength=1.0)
    for xi, vr, us, rt in zip(x, v_rms, u_sd, ratios):
        ax.text(xi, max(vr, us) + 0.032, f"{rt:.1f}×",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=BLACK)

    return atomic_savefig(fig, "fig_9b_monitor")


# ---------------- Figure 4 (1x2): Depth Localization Across Layers 1-24 ----------------
def plot_fig4_depth(probe2x2: dict) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.00))
    fig.subplots_adjust(left=0.092, right=0.988, top=0.76, bottom=0.20, wspace=0.28)

    handles = [
        Line2D([0], [0], color=C_BASE, marker="o", mfc=C_BASE, mec="white", mew=0.6, lw=1.70, ms=4.1, label="Baseline"),
        Line2D([0], [0], color=C_FBASE, marker="v", mfc="white", mec=C_FBASE, mew=1.0, lw=1.50, ms=3.7,
               linestyle="-.", label="Base + Frz-γ"),
        Line2D([0], [0], color=C_DET, marker="s", mfc=C_DET, mec="white", mew=0.6, lw=1.60, ms=3.8, linestyle=":", label="Mean-Detached"),
        Line2D([0], [0], color=C_HAD, marker="^", mfc=C_HAD, mec="white", mew=0.6, lw=1.90, ms=4.6, label="HadaSmooth (Ours)"),
        Line2D([0], [0], color=C_FRZ, marker="D", mfc="white", mec=C_FRZ, mew=1.0, lw=1.50, ms=3.6,
               linestyle="--", label="Hada. + Frz-γ"),
    ]
    top_shared_legend(fig, handles, ncol=5, fontsize=6.65, columnspacing=0.95, handlelength=1.75)

    layers = np.arange(1, 25)
    arm_specs = [
        ("baseline_16k", C_BASE, "o", "-", 1.70, C_BASE, "white", 0.60, 4.0, 2.8),
        ("freeze_16k", C_FBASE, "v", "-.", 1.50, "white", C_FBASE, 1.00, 3.6, 2.7),
        ("detached_16k", C_DET, "s", ":", 1.60, C_DET, "white", 0.60, 3.8, 2.9),
        ("hadasmooth_16k", C_HAD, "^", "-", 1.90, C_HAD, "white", 0.60, 4.5, 3.6),
        ("freeze_hadasmooth_16k", C_FRZ, "D", "--", 1.50, "white", C_FRZ, 1.00, 3.5, 3.4),
    ]

    # (a) Top-1 Share by Layer (clean L17-L24 shaded band, ZERO redundant 'Deep amp.' text!)
    ax = axes[0]
    style_line_axis(ax)
    sp = ax.axvspan(16.5, 24.5, color="#EFF4FB", alpha=1.0, zorder=0)
    sp._skip_overlap_check = True
    for a, col, mk, ls, lw, mfc, mec, mew, ms, zo in arm_specs:
        ys = [probe2x2["arms"][a]["layers"][f"layer_{L}"]["top1_chan_energy_share"]["mean"] for L in layers]
        ax.plot(layers, ys, color=col, marker=mk, mfc=mfc, mec=mec, mew=mew, markevery=2,
                linestyle=ls, linewidth=lw, markersize=ms, zorder=zo)
    ax.set_yscale("log")
    ax.set_xlim(0.5, 24.6)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(1e-3, 0.58)
    ax.minorticks_off()
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Top-1 energy share (log)")
    panel_title(ax, "a", "Top-1 Share by Layer")

    # (b) Peak |x| by Layer (crisp cap-aligned |x|, ZERO text clutter!)
    ax = axes[1]
    style_line_axis(ax)
    sp = ax.axvspan(16.5, 24.5, color="#EFF4FB", alpha=1.0, zorder=0)
    sp._skip_overlap_check = True
    for a, col, mk, ls, lw, mfc, mec, mew, ms, zo in arm_specs:
        ys = [probe2x2["arms"][a]["layers"][f"layer_{L}"]["absmax"]["mean"] for L in layers]
        ax.plot(layers, ys, color=col, marker=mk, mfc=mfc, mec=mec, mew=mew, markevery=2,
                linestyle=ls, linewidth=lw, markersize=ms, zorder=zo)
    ax.set_xlim(0.5, 24.6)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(-2.5, 84.0)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Peak residual max |x|")
    panel_title(ax, "b", "Peak |x| by Layer")

    return atomic_savefig(fig, "fig_9b_depth")


# ---------------- Figure 5 (1x2): 9B End-to-End PTQ & Zero-Shot Downstream ----------------
def _avg3(lmeval_arms: dict, arm: str, mode: str) -> float:
    m = lmeval_arms[arm][mode]["scores"]
    return 100.0 * (
        m["lambada_openai"]["acc,none"]
        + m["arc_challenge"]["acc_norm,none"]
        + m["hellaswag"]["acc_norm,none"]
    ) / 3.0


def _avg3_v(variants: dict, lmeval_arms: dict, variant: str, mode: str) -> float:
    if variant in variants and mode in variants[variant]:
        m = variants[variant][mode]["scores"]
    else:
        arm = variant.split("__", 1)[0]
        m = lmeval_arms[arm][mode]["scores"]
    return 100.0 * (
        m["lambada_openai"]["acc,none"]
        + m["arc_challenge"]["acc_norm,none"]
        + m["hellaswag"]["acc_norm,none"]
    ) / 3.0


def plot_fig5_ptq(ptq_supp: dict, lmeval_arms: dict, lmeval_supp: dict) -> list[str]:
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.22))
    fig.subplots_adjust(left=0.088, right=0.988, top=0.72, bottom=0.19, wspace=0.27)

    C_BSQ = "#D97706"      # Base + SQ (Tier A)
    C_HF2 = "#0284C7"      # Hada. + fc2 H (Tier B)
    methods = [
        ("Base Plain", C_BASE, "baseline_16k__plain"),
        ("Base + SQ (A)", C_BSQ, "baseline_16k__SQ_folded"),
        ("Base + Full H (B)", C_QUAR, "baseline_16k__full_online_H"),
        ("Hada. Folded (Ours)", C_HAD, "hadasmooth_16k__folded"),
        ("Hada. + SQ (A)", C_FRZ, "hadasmooth_16k__SQ_folded"),
        ("Hada. + fc2 H (B)", C_HF2, "hadasmooth_16k__fc2_online_H"),
    ]
    handles = [
        Patch(facecolor=col, edgecolor="#FFFFFF", linewidth=0.5, label=lbl)
        for lbl, col, _ in methods
    ]
    top_shared_legend(fig, handles, ncol=3, fontsize=6.45, columnspacing=1.25, handlelength=1.2)

    bar_kw = dict(edgecolor="#FFFFFF", linewidth=0.50, zorder=3)
    pv = ptq_supp["variants"]
    lv = lmeval_supp["variants"]

    # (a) Integer PTQ Delta-CE vs bf16
    ax = axes[0]
    style_bar_axis(ax)
    fmt_keys = ["lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken", "all_w8a8_pertensor_static"]
    fmt_labels = ["Lin W8A8\n(dyn)", "Lin W8A8\n(static)", "Lin W8A4\n(per-tok)", "All W8A8\n(static)"]

    x = np.arange(len(fmt_keys))
    w = 0.125
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(methods))
    max_ce = 0.0
    for (lbl, col, vkey), off in zip(methods, offsets):
        vals = [pv[vkey]["quant"][k]["delta_ce"] for k in fmt_keys]
        max_ce = max(max_ce, max(vals))
        ax.bar(x + off, vals, width=w * 0.90, color=col, **bar_kw)

    base_all_s = pv["baseline_16k__plain"]["quant"]["all_w8a8_pertensor_static"]["delta_ce"]
    hfc2_all_s = pv["hadasmooth_16k__fc2_online_H"]["quant"]["all_w8a8_pertensor_static"]["delta_ce"]
    ratio_all = base_all_s / hfc2_all_s
    x_base_top = 3 + offsets[0] + w * 0.45
    x_hfc2_ctr = 3 + offsets[5]
    ax.set_xticks(x)
    ax.set_xticklabels(fmt_labels, fontsize=6.25)
    ax.set_ylim(0.0, max(1.88, max_ce * 1.18))
    ref_l, = ax.plot([x_base_top, x_hfc2_ctr + 0.02], [base_all_s, base_all_s],
                     color=C_HF2, ls=":", lw=1.05, zorder=4.2)
    ref_l._skip_overlap_check = True
    span_down_arrow(ax, x_hfc2_ctr, base_all_s, hfc2_all_s, color=C_HF2,
                    cap_half_pt=0.0, top_gap_pt=0.5, bot_gap_pt=2.5)
    ax.text(x_hfc2_ctr - 0.06, 0.92, f"{ratio_all:.0f}×",
            ha="right", va="center", fontsize=6.4, fontweight="bold", color=C_HF2)
    ax.set_ylabel("Quantization ΔCE (nat)")
    panel_title(ax, "a", "Integer PTQ Degradation by Tier")

    # (b) Zero-Shot Downstream 3-Task Average Accuracy
    ax = axes[1]
    style_bar_axis(ax)
    modes = ["lin_w8a8_pertensor_dyn", "lin_w8a8_pertensor_static", "lin_w8a4_pertoken"]
    m_labels = ["Lin W8A8\n(dyn)", "Lin W8A8\n(static)", "Lin W8A4\n(per-tok)"]
    x2 = np.arange(len(modes))
    w2 = 0.125
    off2 = np.linspace(-2.5 * w2, 2.5 * w2, len(methods))

    bf16_had = _avg3(lmeval_arms, "hadasmooth_16k", "bf16")
    hl_bf16 = ax.axhline(bf16_had, color="#52525B", ls="--", lw=1.0, zorder=2)
    hl_bf16._skip_overlap_check = True

    max_acc = bf16_had
    for (lbl, col, vkey), off in zip(methods, off2):
        vals = [_avg3_v(lv, lmeval_arms, vkey, m) for m in modes]
        max_acc = max(max_acc, max(vals))
        ax.bar(x2 + off, vals, width=w2 * 0.90, color=col, **bar_kw)

    ax.text(2.40, bf16_had + 0.85, f"BF16 ref ({bf16_had:.1f}%)",
            ha="right", va="bottom", fontsize=6.0, fontweight="bold", color="#3F3F46")
    w8s_hfc2 = _avg3_v(lv, lmeval_arms, "hadasmooth_16k__fc2_online_H", "lin_w8a8_pertensor_static")
    x_win = 1 + off2[5]
    y_lbl = bf16_had + 1.05
    tick_l, = ax.plot([x_win, x_win], [w8s_hfc2 + 0.15, y_lbl - 0.15], color=C_HF2, lw=0.80, zorder=4.2)
    tick_l._skip_overlap_check = True
    ax.text(x_win, y_lbl, f"{w8s_hfc2:.1f}",
            ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_HF2)

    ax.set_xticks(x2)
    ax.set_xticklabels(m_labels, fontsize=6.25)
    ax.set_ylim(30.0, max(66.5, max_acc + 6.5))
    ax.set_ylabel("3-Task 0-shot accuracy (%)")
    panel_title(ax, "b", "Zero-Shot Downstream Accuracy")

    return atomic_savefig(fig, "fig_9b_ptq")


# ---------------- Figure 6 (Appendix, 1x3): Symmetric 9B 2x2 Factorial at 16k ----------------
def plot_fig6_2x2_16k(probe2x2: dict) -> list[str]:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.12))
    fig.subplots_adjust(left=0.090, right=0.988, top=0.84, bottom=0.23, wspace=0.36)

    arms = ["baseline_16k", "freeze_16k", "hadasmooth_16k", "freeze_hadasmooth_16k"]
    labels = ["Base", "Base\n+Frz-γ", "Hada.", "Hada.\n+Frz-γ"]
    cols = [C_BASE, C_FBASE, C_HAD, C_FRZ]
    x = np.arange(4)
    bar_kw = dict(edgecolor="#FFFFFF", linewidth=0.65, zorder=3)

    # (a) Head-basis top channel share
    ax = axes[0]
    style_bar_axis(ax)
    bus_pct = [probe2x2["arms"][a]["postH_head_basis_D3"]["mid_decile_100"]["bus_energy_share"] * 100.0 for a in arms]
    chs = [probe2x2["arms"][a]["postH_head_basis_D3"]["mid_decile_100"]["bus_channel"] for a in arms]
    ax.bar(x, bus_pct, width=0.48, color=cols, **bar_kw)
    ax.set_ylim(0, max(46.5, max(bus_pct) * 1.38))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.35)
    ax.set_ylabel("Top head-basis share (%)")
    panel_title(ax, "a", "Head-Basis Top-1 Share")
    for xi, v, ch, col in zip(x, bus_pct, chs, cols):
        ax.text(xi, v + 1.2, f"{v:.1f}%\n(c{ch})", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", linespacing=1.08, color=col)

    # (b) Head-basis participation ratio
    ax = axes[1]
    style_bar_axis(ax)
    prs = [probe2x2["arms"][a]["postH_head_basis_D3"]["mid_decile_100"]["PR_post_pertok"] for a in arms]
    ax.bar(x, prs, width=0.48, color=cols, **bar_kw)
    ax.set_ylim(0, max(465.0, max(prs) * 1.20))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.35)
    ax.set_ylabel("Participation ratio")
    panel_title(ax, "b", "Head-Basis Effective Width")
    for xi, pr, col in zip(x, prs, cols):
        ax.text(xi, pr + 11.5, f"{pr:.1f}", ha="center", va="bottom",
                fontsize=6.4, fontweight="bold", color=col)

    # (c) Residual top-1 share by tap (distinct tap palette)
    ax = axes[2]
    style_bar_axis(ax)
    l24_t1 = [probe2x2["arms"][a]["layers"]["layer_24"]["top1_chan_energy_share"]["mean"] * 100.0 for a in arms]
    fln_t1 = [probe2x2["arms"][a]["layers"]["final_ln_input"]["top1_chan_energy_share"]["mean"] * 100.0 for a in arms]
    w = 0.34
    ax.bar(x - w / 2, l24_t1, width=w, color=C_TAP_L24, label="L24 4-stream", **bar_kw)
    ax.bar(x + w / 2, fln_t1, width=w, color=C_TAP_FLN, label="Final-LN in", **bar_kw)
    ax.set_yscale("log")
    ax.set_ylim(0.06, 290.0)
    ax.minorticks_off()
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.35)
    ax.set_ylabel("Residual top-1 share (%, log)")
    panel_title(ax, "c", "Residual Share by Tap")
    rounded_legend(ax, loc="upper right", fontsize=6.2, handlelength=1.0)

    return atomic_savefig(fig, "fig_appendix_freeze_gamma")


def main() -> int:
    configure_style()
    with open(G3_PATH, "r", encoding="utf-8") as f:
        g3 = json.load(f)
    with open(PROBE_2X2_PATH, "r", encoding="utf-8") as f:
        probe2x2 = json.load(f)
    with open(PTQ_PATH, "r", encoding="utf-8") as f:
        ptq = json.load(f)
    with open(PTQ_SUPP_PATH, "r", encoding="utf-8") as f:
        ptq_supp = json.load(f)
    lmeval_arms = {}
    for p in (LMEVAL_P1_PATH, LMEVAL_P2_PATH):
        with open(p, "r", encoding="utf-8") as f:
            lmeval_arms.update(json.load(f)["arms"])
    with open(LMEVAL_SUPP_PATH, "r", encoding="utf-8") as f:
        lmeval_supp = json.load(f)

    written: list[str] = []
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        written.extend(plot_fig2_overview(g3))
        written.extend(plot_fig3_monitor(g3, probe2x2))
        written.extend(plot_fig4_depth(probe2x2))
        written.extend(plot_fig5_ptq(ptq_supp, lmeval_arms, lmeval_supp))
        written.extend(plot_fig6_2x2_16k(probe2x2))
        if wrec:
            for w in wrec:
                print(f"WARNING: {w.category.__name__}: {w.message}", file=sys.stderr)
            return 2
    for p in written:
        print(f"Wrote {p} ({os.path.getsize(p)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
