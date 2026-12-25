#!/usr/bin/env python3
"""Generate publication-grade Type 42 vector PDFs and 350-DPI PNGs.

Covers Main Figs. 2-4 and Appendix Figs. C.1-C.3:
  - fig_3b_moe_dichotomy      (Fig. 2, 1x3, 6.75 x 2.10 in)
  - fig_9b_overview           (Fig. 3, 1x3, 6.75 x 2.08 in)
  - fig_9b_ptq                (Fig. 4, 1x2, 6.75 x 2.18 in)
  - fig_9b_monitor            (Fig. C.1, 1x2, 6.75 x 2.00 in)
  - fig_9b_depth              (Fig. C.2, 1x2, 6.75 x 1.98 in)
  - fig_appendix_freeze_gamma (Fig. C.3, 1x3, 6.75 x 2.10 in)

Typography & QA:
  - Pure static Type 42 InterPlot (Regular + Bold), text.hinting='none',
    custom upright mathtext, zero DejaVu/Type3/decorative italics.
  - Display-space isotropic arrowheads for linear and log axes.
  - Slender multi-curve stroke hierarchy & strict zero-overlap verification.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("INCOHERE_DATA_DIR", os.environ.get("HADASMOOTH_DATA_DIR", os.path.join(SCRIPT_DIR, "data")))

FIG_DIR = os.environ.get("INCOHERE_FIG_DIR", os.environ.get("HADASMOOTH_FIG_DIR", os.path.join(SCRIPT_DIR, "figs")))
PDF_DIR = os.environ.get("INCOHERE_PDF_DIR", os.environ.get("HADASMOOTH_PDF_DIR", FIG_DIR))
PNG_DIR = os.environ.get("INCOHERE_PNG_DIR", os.environ.get("HADASMOOTH_PNG_DIR", FIG_DIR))

# Bundled sanitized data sources under examples/paper_figures/data/
G3_PATH = os.path.join(DATA_DIR, "gm_3arm_16k.json")
PROBE_2X2_PATH = os.path.join(DATA_DIR, "probe_9b_16k_2x2_and_orthov.json")
PTQ_SUPP_PATH = os.path.join(DATA_DIR, "ptq_9b_16k_v6_supp.json")
LMEVAL_8TASK_PATH = os.path.join(DATA_DIR, "lmeval_9b_16k.json")
LATENCY_PATH = os.path.join(DATA_DIR, "bench_9b_int8_latency.json")
MOE_TELEMETRY_DIR = os.path.join(DATA_DIR, "moe_3b_telemetry")
MOE_RUNS_DIR = os.environ.get("MOE_RUNS_DIR", "")
MOE_EXPORTS_DIR = os.environ.get("MOE_EXPORTS_DIR", "")
MOE_GEOM_CACHE_PATH = os.path.join(DATA_DIR, "shift_invariance_router_geometry.json")

# High-Contrast Colorblind-Safe Palette
BLACK = "#111111"
DARK = "#27272A"
C_BASE = "#27272A"      # Baseline (deep charcoal)
C_BASE_LT = "#52525B"   # Baseline W8A8 bar (medium charcoal)
C_FBASE = "#D97706"     # Amber-ochre (+SQ / +Learn. Bias / +Frz-gamma / W8A4 Base)
C_DET = "#D95F0E"       # Vermilion orange (Mean-Detached)
C_HAD = "#1D5FD6"       # Vibrant cobalt blue (HadaSmooth / Router EMA Softmax)
C_FRZ = "#0F766E"       # Deep emerald-teal (Hada. + Frz-gamma / Hada. + SQ / W8A4 Hada.)
C_QUAR = "#7C3AED"      # Royal plum (+Router H / Base + fc2 H)
C_HFC2 = "#0284C7"      # Crisp ocean cyan (Hada. + fc2 H)
C_UNCENT = "#94A3B8"    # Slate gray (Uncentered bar)
C_CRIMSON = "#DC2626"   # Crimson (Sigmoid+ALF EMA collapse)

# Distinct tap colors for Fig. C.3(c)
C_TAP_L24 = "#3F3F46"   # Zinc-charcoal (L24 4-stream)
C_TAP_FLN = "#38BDF8"   # Sky-cyan (Final-LN input)

C_SPINE = "#27272A"
C_GRID = "#E4E7EC"
C_GRID_X = "#F1F3F7"
C_LEG_FC = "#FAFBFC"
C_LEG_EC = "#DCE2EC"


def register_interplot() -> str:
    """Register pure-static InterPlot TTFs (never fall back to DejaVu Sans)."""
    env_dir = os.environ.get(
        "INCOHERE_FONT_DIR",
        os.environ.get("HADASMOOTH_FONT_DIR", os.environ.get("LAB_FONTS_DIR", "")),
    ).strip()
    candidates = (
        env_dir,
        os.path.join(env_dir, "inter-plot") if env_dir else "",
        os.path.join(SCRIPT_DIR, "fonts"),
        os.path.expanduser("~/.fonts/inter-plot"),
    )
    seen: set[str] = set()
    for d in candidates:
        if not d or d in seen:
            continue
        seen.add(d)
        if os.path.isdir(d):
            ttfs = sorted(glob.glob(os.path.join(d, "*.ttf")))
            if ttfs:
                for p in ttfs:
                    fm.fontManager.addfont(p)
                return "InterPlot"
    raise RuntimeError(
        "Pure-static InterPlot TTFs not found in INCOHERE_FONT_DIR, ./fonts, or ~/.fonts/inter-plot"
    )


def configure_style() -> None:
    fn = register_interplot()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [fn, "Liberation Sans", "Helvetica", "Arial"],
        "text.hinting": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": fn,
        "mathtext.it": fn,
        "mathtext.bf": f"{fn}:bold",
        "mathtext.bfit": f"{fn}:bold",
        "mathtext.cal": f"{fn}:bold",
        "mathtext.fallback": "stixsans",
        "axes.unicode_minus": True,
        "font.size": 6.8,
        "axes.titlesize": 7.45,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.0,
        "axes.labelsize": 6.8,
        "axes.labelpad": 3.0,
        "axes.labelcolor": BLACK,
        "legend.fontsize": 6.45,
        "legend.fancybox": True,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "xtick.color": "#18181B",
        "ytick.color": "#18181B",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.78,
        "ytick.major.width": 0.78,
        "xtick.major.pad": 2.1,
        "ytick.major.pad": 2.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.85,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.alpha": 1.0,
        "grid.linestyle": "-",
        "grid.linewidth": 0.55,
        "lines.linewidth": 1.25,
        "lines.markersize": 3.4,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_line_axis(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=C_GRID_X, linestyle="-", linewidth=0.45)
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
        framealpha=0.96,
        facecolor="#FFFFFF",
        edgecolor=C_LEG_EC,
        borderpad=0.22,
        labelspacing=0.16,
        handletextpad=0.34,
        handlelength=1.1,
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
        bbox_to_anchor=(0.50, 0.992),
        frameon=True,
        fancybox=True,
        facecolor=C_LEG_FC,
        edgecolor=C_LEG_EC,
        framealpha=1.0,
        borderpad=0.24,
        columnspacing=1.0,
        handlelength=1.50,
        handletextpad=0.38,
        labelspacing=0.18,
    )
    defaults.update(kwargs)
    leg = fig.legend(**defaults)
    leg.get_frame().set_linewidth(0.65)
    return leg


def span_arrow(
    ax: plt.Axes,
    x_val: float,
    y_start: float,
    y_end: float,
    *,
    color: str = C_HAD,
    lw: float = 1.25,
    head_len_pt: float = 4.3,
    head_w_pt: float = 4.6,
    gap_pt: float = 2.0,
    both: bool = False,
    zorder: float = 4.8,
) -> float:
    """Display-space isotropic vertical span arrow (exact on linear and log axes)."""
    ax.figure.canvas.draw()
    px_per_pt = ax.figure.dpi / 72.0
    p0 = np.asarray(ax.transData.transform((x_val, y_start)), dtype=float)
    p1 = np.asarray(ax.transData.transform((x_val, y_end)), dtype=float)
    delta = p1 - p0
    dist = float(np.hypot(delta[0], delta[1]))
    u = np.array([0.0, 1.0 if y_end >= y_start else -1.0]) if dist < 1e-9 else delta / dist
    n = np.array([-u[1], u[0]])

    gap_px = gap_pt * px_per_pt
    hl_px = head_len_pt * px_per_pt
    hw_px = (head_w_pt * 0.5) * px_per_pt

    t_start = p0 + u * gap_px
    t_end = p1 - u * gap_px
    s_start = (t_start + u * (hl_px * 0.85)) if both else t_start
    s_end = t_end - u * (hl_px * 0.85)

    if float(np.dot(s_end - s_start, u)) > 0.5:
        d_s, d_e = ax.transData.inverted().transform(np.vstack([s_start, s_end]))
        ln, = ax.plot(
            [d_s[0], d_e[0]], [d_s[1], d_e[1]],
            color=color, lw=lw, solid_capstyle="butt", zorder=zorder,
        )
        ln._skip_overlap_check = True

    def _add_head(tip: np.ndarray, direction: np.ndarray) -> None:
        base = tip - direction * hl_px
        tri_px = np.vstack([tip, base + n * hw_px, base - n * hw_px])
        tri_d = ax.transData.inverted().transform(tri_px)
        poly = Polygon(tri_d, closed=True, facecolor=color, edgecolor="none", zorder=zorder + 0.2)
        poly._skip_overlap_check = True
        ax.add_patch(poly)

    _add_head(t_end, u)
    if both:
        _add_head(t_start, -u)

    mid_px = 0.5 * (t_start + t_end)
    return float(ax.transData.inverted().transform(mid_px)[1])


def _clean_marker_indices(xs: np.ndarray, targets: tuple[float, ...]) -> list[int]:
    idxs: list[int] = []
    for t in targets:
        i = int(np.argmin(np.abs(xs - t)))
        if i not in idxs:
            idxs.append(i)
    return idxs


def _bboxes_overlap(a, b, tol_px: float = 0.4) -> bool:
    return (
        a.x0 + tol_px < b.x1
        and b.x0 + tol_px < a.x1
        and a.y0 + tol_px < b.y1
        and b.y0 + tol_px < a.y1
    )


def assert_no_overlaps(fig: plt.Figure, name: str, max_legend_area_ratio: float = 0.25) -> None:
    """Assert zero text/pill-text, text-legend, and text/pill-bar collisions."""
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_text().strip():
        raise AssertionError(f"{name}: remove fig.suptitle() banner")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    collisions: list[tuple[int, str, str]] = []
    for idx, ax in enumerate(fig.axes):
        ax_bb = ax.get_window_extent(rend)
        ax_area = max(ax_bb.width * ax_bb.height, 1.0)
        leg = ax.get_legend()
        leg_bb = leg.get_window_extent(rend) if (leg is not None and leg.get_visible()) else None
        if leg_bb is not None:
            ratio = (leg_bb.width * leg_bb.height) / ax_area
            if ratio > max_legend_area_ratio:
                raise AssertionError(
                    f"{name} ax#{idx}: legend occupies {ratio:.1%} of plot area (> {max_legend_area_ratio:.0%})"
                )
        bar_bbs = [
            p.get_window_extent(rend)
            for p in ax.patches
            if isinstance(p, Rectangle) and p.get_visible() and not getattr(p, "_skip_overlap_check", False)
            and p.get_height() > 0 and p.get_width() > 0
        ]
        # Exclude axes background patch if present
        bar_bbs = [
            bb for bb in bar_bbs
            if not (abs(bb.x0 - ax_bb.x0) < 1.0 and abs(bb.x1 - ax_bb.x1) < 1.0
                    and abs(bb.y0 - ax_bb.y0) < 1.0 and abs(bb.y1 - ax_bb.y1) < 1.0)
        ]
        tboxes = []
        for t in ax.texts:
            if not (t.get_visible() and t.get_text().strip()):
                continue
            bp = t.get_bbox_patch()
            bb = bp.get_window_extent(rend) if (bp is not None and bp.get_visible()) else t.get_window_extent(rend)
            tboxes.append((t.get_text().strip().replace("\n", " ")[:40], bb))
        for i in range(len(tboxes)):
            li, b = tboxes[i]
            if leg_bb is not None and _bboxes_overlap(b, leg_bb, tol_px=0.5):
                collisions.append((idx, li, "<legend>"))
            for bi, bbb in enumerate(bar_bbs):
                if _bboxes_overlap(b, bbb, tol_px=0.5):
                    collisions.append((idx, li, f"<bar#{bi}>"))
            for j in range(i + 1, len(tboxes)):
                lj, b2 = tboxes[j]
                if _bboxes_overlap(b, b2, tol_px=0.5):
                    collisions.append((idx, li, lj))
    if collisions:
        raise AssertionError(f"{name}: text/pill/bar/legend collisions: {collisions}")


def verify_pdf_type42_fonts(pdf_path: Path) -> list[str]:
    b = pdf_path.read_bytes()
    if b"/Subtype /Type3" in b or b"/Subtype/Type3" in b:
        raise AssertionError(f"Type 3 bitmap font detected in {pdf_path}")
    fonts = sorted({
        m.decode("latin1").split("+")[-1]
        for m in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_]+)", b)
    })
    bad = [f for f in fonts if f not in ("InterPlot-Bold", "InterPlot-Regular")]
    if bad:
        raise AssertionError(f"Unexpected fonts in {pdf_path}: {fonts} (allowed: InterPlot-Bold, InterPlot-Regular)")
    return fonts


def atomic_savefig(fig: plt.Figure, stem: str, *, max_legend_area_ratio: float = 0.25) -> list[str]:
    assert_no_overlaps(fig, stem, max_legend_area_ratio=max_legend_area_ratio)
    out_paths: list[str] = []
    targets = [
        (os.path.join(PDF_DIR, f"{stem}.pdf"), {"facecolor": "white"}),
        (os.path.join(PNG_DIR, f"{stem}.png"), {"dpi": 350, "facecolor": "white"}),
    ]
    for path_str, kw in targets:
        os.makedirs(os.path.dirname(path_str), exist_ok=True)
        suffix = Path(path_str).suffix
        fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path_str), prefix=f".tmp_{stem}_", suffix=suffix)
        os.close(fd)
        try:
            fig.savefig(tmp_path, **kw)
            with open(tmp_path, "rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp_path, path_str)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        out_paths.append(path_str)
    plt.close(fig)
    fonts = verify_pdf_type42_fonts(Path(out_paths[0]))
    print(f"FONT_OK {stem}.pdf: {fonts}")
    return out_paths


# ---------------- Data Helpers for Fig. 2 (3B MoE Router) ----------------
def load_router_telemetry(arm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load non-eval, resume-deduplicated router telemetry ordered by step."""
    bundled = os.path.join(MOE_TELEMETRY_DIR, f"{arm}.jsonl")
    p = bundled if os.path.isfile(bundled) else os.path.join(MOE_RUNS_DIR, arm, "router_telemetry.jsonl")
    by_step: dict[int, dict] = {}
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("event") == "eval":
                continue
            by_step[int(r["step"])] = r
    steps = sorted(by_step)
    xs = np.array(steps, dtype=float) / 1000.0
    term_a = np.array([float(by_step[s]["router_termA_frob_share_mean"]) for s in steps], dtype=float)
    dead_pct = np.array([float(by_step[s]["dead_expert_frac_mean"]) * 100.0 for s in steps], dtype=float)
    return xs, term_a, dead_pct


def load_row_mean_share_pct(arms: list[str]) -> dict[str, float]:
    """Read 16-layer mean E*||wbar||^2 / ||W||_F^2 (%) from bf16_exports (cache fallback)."""
    out: dict[str, float] = {}
    all_exist = bool(MOE_EXPORTS_DIR) and all(os.path.isfile(os.path.join(MOE_EXPORTS_DIR, a, "model_bf16.safetensors")) for a in arms)
    if all_exist:
        import torch
        from safetensors import safe_open
        for arm in arms:
            st_path = os.path.join(MOE_EXPORTS_DIR, arm, "model_bf16.safetensors")
            vals = []
            with safe_open(st_path, framework="pt", device="cpu") as f:
                for layer in range(16):
                    W = f.get_tensor(f"decoder.layers.{layer}.mlp.router.weight").to(dtype=torch.float64)
                    E = W.shape[0]
                    wbar = W.mean(dim=0)
                    share = 100.0 * float(E) * float((wbar * wbar).sum().item()) / float((W * W).sum().item())
                    vals.append(share)
            out[arm] = float(np.mean(vals))
        return out
    with open(MOE_GEOM_CACHE_PATH, "r", encoding="utf-8") as f:
        cache = json.load(f)
    for arm in arms:
        out[arm] = float(cache["arms"][arm]["row_mean_energy_share_pct_mean"])
    return out


# ---------------- Fig. 2 (1x3): 3B MoE Router Dichotomy ----------------
def plot_fig2_3b_moe() -> list[str]:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.10))
    fig.subplots_adjust(left=0.082, right=0.988, top=0.75, bottom=0.20, wspace=0.34)

    arm_specs = [
        ("w1_base_noaux", "No-Aux Base", C_BASE, "-", 1.15, "o", C_BASE, "white", 0.50, 3.1, 2.6),
        ("w4_bias_noaux_clean", "+ Learn. Bias", C_FBASE, "-.", 1.10, "v", "white", C_FBASE, 0.95, 2.8, 2.7),
        ("w4_hadamard_router_noaux", "+ Router H", C_QUAR, ":", 1.10, "s", "white", C_QUAR, 0.95, 2.7, 2.8),
        ("w1_ema_noaux", "+ Router EMA (Ours)", C_HAD, "-", 1.50, "^", C_HAD, "white", 0.50, 3.5, 3.5),
    ]
    handles = [
        Line2D([0], [0], color=col, ls=ls, lw=lw, marker=mk, mfc=mfc, mec=mec, mew=mew, ms=ms, label=lbl)
        for _, lbl, col, ls, lw, mk, mfc, mec, mew, ms, _ in arm_specs
    ]
    top_shared_legend(fig, handles, ncol=4, bbox_to_anchor=(0.50, 0.992), fontsize=6.25, columnspacing=0.88, handlelength=1.40)

    loaded = {a: load_router_telemetry(a) for a, *_ in arm_specs}
    xs_ref = loaded["w1_base_noaux"][0]
    mk_idx = _clean_marker_indices(xs_ref, (0.5, 2.0, 4.0, 6.0, 8.0, 9.5))

    # (a) No-Aux Router Term A
    ax = axes[0]
    style_line_axis(ax)
    for arm, _, col, ls, lw, mk, mfc, mec, mew, ms, zo in arm_specs:
        xs, term_a, _ = loaded[arm]
        mk_a = _clean_marker_indices(xs, (0.5, 2.0, 4.0, 6.0, 8.0, 9.5))
        ax.plot(xs, term_a, color=col, ls=ls, lw=lw, marker=mk, mfc=mfc, mec=mec,
                mew=mew, ms=ms, markevery=mk_a, zorder=zo)
    ax.set_yscale("log")
    ax.set_xlim(-0.3, 10.35)
    ax.set_xticks([0, 2, 4, 6, 8, 9.5])
    ax.set_xticklabels(["0", "2", "4", "6", "8", "9.5"])
    ax.set_ylim(1.5e-4, 1.15)
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax.minorticks_off()
    yb_ta = float(loaded["w1_base_noaux"][1][-1])
    ye_ta = float(loaded["w1_ema_noaux"][1][-1])
    ta_ratio = yb_ta / ye_ta
    ldr_a, = ax.plot([9.56, 9.94], [yb_ta, yb_ta], color=C_HAD, ls=":", lw=0.80, zorder=4.2)
    ldr_a._skip_overlap_check = True
    span_arrow(ax, 9.88, yb_ta, ye_ta, color=C_HAD, lw=1.30, gap_pt=1.8)
    ax.text(9.35, 0.011, f"{ta_ratio:.0f}\u00d7", fontsize=6.45, fontweight="bold",
            color=C_HAD, ha="right", va="center")
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel("Router Term-A share (log)")
    panel_title(ax, "a", "No-Aux Router Term A")

    # (b) Dead-Expert Trajectory
    ax = axes[1]
    style_line_axis(ax)
    for arm, _, col, ls, lw, mk, mfc, mec, mew, ms, zo in arm_specs:
        xs, _, dead_pct = loaded[arm]
        mk_b = _clean_marker_indices(xs, (0.5, 2.0, 4.0, 6.0, 8.0, 9.5))
        ax.plot(xs, dead_pct, color=col, ls=ls, lw=lw, marker=mk, mfc=mfc, mec=mec,
                mew=mew, ms=ms, markevery=mk_b, zorder=zo)
    ax.set_xlim(-0.3, 10.35)
    ax.set_xticks([0, 2, 4, 6, 8, 9.5])
    ax.set_xticklabels(["0", "2", "4", "6", "8", "9.5"])
    ax.set_ylim(-0.35, 6.10)
    ax.set_yticks([0, 2, 4, 6])
    yb_dead = float(loaded["w1_base_noaux"][2][-1])
    ye_dead = float(loaded["w1_ema_noaux"][2][-1])
    ldr_b, = ax.plot([9.56, 9.94], [yb_dead, yb_dead], color=C_HAD, ls=":", lw=0.80, zorder=4.2)
    ldr_b._skip_overlap_check = True
    span_arrow(ax, 9.88, yb_dead, ye_dead, color=C_HAD, lw=1.30, gap_pt=1.8)
    ax.text(9.10, 1.45, f"{yb_dead:.1f}% \u2192 {ye_dead:.0f}%", fontsize=6.30,
            fontweight="bold", color=C_HAD, ha="right", va="center")
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel("Dead experts (%)")
    panel_title(ax, "b", "No-Aux Dead Experts")

    # (c) Shift-Invariance Boundary
    ax = axes[2]
    style_bar_axis(ax)
    groups = [
        ("No-Aux\nSoftmax", "w1_base_noaux", "w1_ema_noaux", C_HAD),
        ("Switch\nSoftmax", "w2_base_softmax_aux", "w2_ema_softmax_aux", C_HAD),
        ("Switch\n+Hada.", "w3_hadasmooth_softmax_aux", "w3_hadasmooth_ema_softmax_aux", C_HAD),
        ("Sigmoid\n+ALF", "w2_base_sigmoid_alf", "w2_ema_sigmoid_alf", C_CRIMSON),
    ]
    all_geom_arms = [a for _, a0, a1, _ in groups for a in (a0, a1)]
    geom = load_row_mean_share_pct(all_geom_arms)

    x = np.arange(len(groups))
    w = 0.34
    bar_kw = dict(edgecolor="#FFFFFF", linewidth=0.60, zorder=3)
    uncent_vals = [geom[a0] for _, a0, _, _ in groups]
    ema_vals = [geom[a1] for _, _, a1, _ in groups]
    ema_cols = [c for _, _, _, c in groups]

    ax.bar(x - w / 2, uncent_vals, width=w, color=C_UNCENT, **bar_kw)
    for xi, val, col in zip(x, ema_vals, ema_cols):
        ax.bar(xi + w / 2, val, width=w, color=col, **bar_kw)

    hl_iso = ax.axhline(100.0 / 64.0, color="#64748B", ls=":", lw=0.85, zorder=2.5)
    hl_iso._skip_overlap_check = True
    ax.text(0.02, 100.0 / 64.0 + 3.0, "1.6% iso.", fontsize=5.65, color="#475569", ha="left", va="bottom")

    # Value labels on Sigmoid+ALF group (right-align 13.9% cleanly left of tall red bar)
    ax.text(3 - 0.08, uncent_vals[3] + 1.8, f"{uncent_vals[3]:.1f}%",
            ha="right", va="bottom", fontsize=5.65, fontweight="bold", color="#475569")
    ax.text(3 + w / 2, ema_vals[3] + 1.6, f"{ema_vals[3]:.1f}%",
            ha="center", va="bottom", fontsize=5.80, fontweight="bold", color=C_CRIMSON)

    leg_handles = [
        Patch(facecolor=C_UNCENT, edgecolor="white", linewidth=0.4, label="Uncentered"),
        Patch(facecolor=C_HAD, edgecolor="white", linewidth=0.4, label="+ EMA (Softmax)"),
        Patch(facecolor=C_CRIMSON, edgecolor="white", linewidth=0.4, label="+ EMA (Sigmoid)"),
    ]
    rounded_legend(ax, handles=leg_handles, loc="upper left", fontsize=5.65,
                   borderpad=0.20, labelspacing=0.14, handlelength=0.95, handletextpad=0.30)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, *_ in groups], fontsize=5.85)
    ax.set_ylim(0.0, 73.0)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Row-mean weight share (%)")
    panel_title(ax, "c", "Shift-Invariance Boundary")

    print(
        f"STATS Fig2: termA_base={yb_ta:.6f} termA_ema={ye_ta:.6f} ratio={ta_ratio:.2f}x | "
        f"dead_base={yb_dead:.2f}% dead_ema={ye_dead:.2f}% | "
        f"geom_uncent={[round(v, 2) for v in uncent_vals]} geom_ema={[round(v, 2) for v in ema_vals]}"
    )
    return atomic_savefig(fig, "fig_3b_moe_dichotomy", max_legend_area_ratio=0.22)


# ---------------- Fig. 3 (1x3): 9B 16k Overview & Basis Relocation ----------------
def plot_fig3_9b_overview(g3: dict, probe2x2: dict) -> list[str]:
    xs = np.array(g3["xs"], dtype=float) / 1000.0
    mk_idx = _clean_marker_indices(xs, (0, 2, 4, 6, 8, 10, 12, 14, 16))
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.08))
    fig.subplots_adjust(left=0.088, right=0.988, top=0.76, bottom=0.20, wspace=0.35)

    handles = [
        Line2D([0], [0], color=C_BASE, marker="o", mfc=C_BASE, mec="white", mew=0.50, lw=1.20, ms=3.3, label="Baseline"),
        Line2D([0], [0], color=C_DET, marker="s", mfc=C_DET, mec="white", mew=0.50, lw=1.20, ms=3.2, label="Mean-Detached"),
        Line2D([0], [0], color=C_HAD, marker="^", mfc=C_HAD, mec="white", mew=0.50, lw=1.50, ms=3.7, label="HadaSmooth (Ours)"),
        Line2D([0], [0], color=C_FRZ, marker="D", mfc="white", mec=C_FRZ, mew=0.95, lw=1.25, ms=2.9,
               linestyle="--", label="HadaSmooth + Frozen-γ"),
    ]
    top_shared_legend(fig, handles, ncol=4, bbox_to_anchor=(0.50, 0.992), fontsize=6.45, columnspacing=1.10)

    arm_specs = [
        ("gm", C_BASE, "o", "-", 1.20, C_BASE, "white", 0.50, 3.3, 2.6),
        ("lmdetach_gm", C_DET, "s", "-", 1.20, C_DET, "white", 0.50, 3.2, 2.8),
        ("hadlmh_gm", C_HAD, "^", "-", 1.50, C_HAD, "white", 0.50, 3.7, 3.5),
        ("freezefinaln_hadlmh", C_FRZ, "D", "--", 1.25, "white", C_FRZ, 0.95, 2.9, 3.2),
    ]

    # (a) Validation Loss Delta (3k-16k)
    ax = axes[0]
    style_line_axis(ax)
    m3k = xs >= 3.0
    xs3 = xs[m3k]
    mk3 = _clean_marker_indices(xs3, (3, 4, 6, 8, 10, 12, 14, 16))
    y_base = np.array(g3["tags"]["val loss"]["gm"], dtype=float)
    hl = ax.axhline(0.0, color="#71717A", linestyle=":", linewidth=0.85, zorder=1)
    hl._skip_overlap_check = True
    for r, col, mk, ls, lw, mfc, mec, mew, ms, zo in arm_specs[1:]:
        y = np.array(g3["tags"]["val loss"][r], dtype=float) - y_base
        ax.plot(xs3, y[m3k], color=col, marker=mk, mfc=mfc, mec=mec, mew=mew, ms=ms,
                markevery=mk3, linestyle=ls, linewidth=lw, zorder=zo)
    vl = ax.axvline(10.0, color="#A1A1AA", linestyle="--", linewidth=0.85, zorder=1)
    vl._skip_overlap_check = True
    ax.text(10.30, 0.0100, "LR decay", fontsize=6.15, fontweight="bold", color="#475569", ha="left", va="center")
    ax.set_xlim(2.6, 16.6)
    ax.set_xticks([4, 8, 12, 16])
    ax.set_ylim(-0.0028, 0.0116)
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel("ΔVal CE vs. Base (nat)")
    panel_title(ax, "a", "Validation Loss Delta")

    # (b) Layer-24 Top-1 Share
    ax = axes[1]
    style_line_axis(ax)
    for r, col, mk, ls, lw, mfc, mec, mew, ms, zo in arm_specs:
        y = np.array(g3["tags"]["L24 top1 share"][r], dtype=float)
        ax.plot(xs, y, color=col, marker=mk, mfc=mfc, mec=mec, mew=mew, ms=ms,
                markevery=mk_idx, linestyle=ls, linewidth=lw, zorder=zo)
    vl = ax.axvline(10.0, color="#A1A1AA", linestyle="--", linewidth=0.85, zorder=1)
    vl._skip_overlap_check = True
    ax.set_yscale("log")
    ax.set_xlim(-0.4, 16.6)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(2.2e-4, 0.58)
    ax.minorticks_off()
    yb16 = float(np.interp(16.0, xs, g3["tags"]["L24 top1 share"]["gm"]))
    yh16 = float(np.interp(16.0, xs, g3["tags"]["L24 top1 share"]["hadlmh_gm"]))
    ratio_l24 = yb16 / yh16
    ym16 = span_arrow(ax, 16.0, yb16, yh16, color=C_HAD, lw=1.25, gap_pt=2.4)
    ax.text(15.42, ym16, f"{ratio_l24:.0f}\u00d7", fontsize=6.45, fontweight="bold",
            color=C_HAD, ha="right", va="center")
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel("Top-1 energy share (log)")
    panel_title(ax, "b", "Layer-24 Top-1 Share")

    # (c) Head vs. Residual Basis
    ax = axes[2]
    style_line_axis(ax)
    y_gm = np.array(g3["tags"]["mu top1 share hb"]["gm"], dtype=float)
    y_dt = np.array(g3["tags"]["mu top1 share hb"]["lmdetach_gm"], dtype=float)
    y_hd_hb = np.array(g3["tags"]["mu top1 share hb"]["hadlmh_gm"], dtype=float)
    y_hd_rb = np.array(g3["tags"]["mu top1 share rb"]["hadlmh_gm"], dtype=float)

    ax.plot(xs, y_gm, color=C_BASE, ls="-", lw=1.20, marker="o", mfc=C_BASE, mec="white", mew=0.50, ms=3.3, markevery=mk_idx, zorder=2.6)
    ax.plot(xs, y_dt, color=C_DET, ls="-", lw=1.20, marker="s", mfc=C_DET, mec="white", mew=0.50, ms=3.2, markevery=mk_idx, zorder=2.8)
    ax.plot(xs, y_hd_hb, color=C_HAD, ls="--", lw=1.30, marker="^", mfc="white", mec=C_HAD, mew=0.95, ms=3.1, markevery=mk_idx, zorder=3.2)
    ax.plot(xs, y_hd_rb, color=C_HAD, ls="-", lw=1.50, marker="v", mfc=C_HAD, mec="white", mew=0.50, ms=3.5, markevery=mk_idx, zorder=3.5)
    vl = ax.axvline(10.0, color="#A1A1AA", linestyle="--", linewidth=0.85, zorder=1)
    vl._skip_overlap_check = True
    ax.set_xlim(-0.4, 17.45)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(-0.004, 0.089)
    split_ratio = float(y_hd_hb[-1]) / float(y_hd_rb[-1])
    span_arrow(ax, 16.80, float(y_hd_hb[-1]), float(y_hd_rb[-1]), color=C_HAD, lw=1.25, both=True, gap_pt=1.8)
    ax.text(16.02, 0.036, f"{split_ratio:.1f}\u00d7\nsplit", fontsize=6.30, fontweight="bold",
            color=C_HAD, ha="right", va="center", linespacing=1.12)
    ch_had = int(probe2x2["arms"]["hadasmooth_16k"]["postH_head_basis_D3"]["mid_decile_100"]["bus_channel"])
    basis_handles = [
        Line2D([0], [0], color=C_HAD, ls="--", lw=1.25, marker="^", mfc="white", mec=C_HAD, mew=0.90, ms=2.9, label=f"Hada. head (ch {ch_had})"),
        Line2D([0], [0], color=C_HAD, ls="-", lw=1.40, marker="v", mfc=C_HAD, mec="white", mew=0.45, ms=3.3, label="Hada. residual"),
    ]
    rounded_legend(ax, handles=basis_handles, loc="upper left", fontsize=5.75,
                   borderpad=0.20, labelspacing=0.14, handlelength=1.35, handletextpad=0.32)
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel(r"Mean top-1 $\mathrm{L}_1$ share")
    panel_title(ax, "c", "Head vs. Residual Basis")

    print(
        f"STATS Fig3: L24_base={yb16:.5f} L24_hada={yh16:.5f} ratio={ratio_l24:.2f}x | "
        f"head={float(y_hd_hb[-1]):.5f} res={float(y_hd_rb[-1]):.5f} split={split_ratio:.2f}x"
    )
    return atomic_savefig(fig, "fig_9b_overview", max_legend_area_ratio=0.18)


# ---------------- Fig. 4 (1x2): 9B PTQ & 8-Task Equal-Op Deployment Ladder ----------------
def plot_fig4_9b_ptq(ptq_supp: dict, lmeval_8task: dict, latency: dict) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.18))
    fig.subplots_adjust(left=0.084, right=0.988, top=0.73, bottom=0.20, wspace=0.25)
    bar_kw = dict(edgecolor="#FFFFFF", linewidth=0.50, zorder=3)

    # (a) Integer PTQ Degradation (4 formats x 6 equal-op series)
    ax = axes[0]
    style_bar_axis(ax)
    formats = [
        "lin_w8a8_pertensor_dyn",
        "lin_w8a8_pertensor_static",
        "lin_w8a4_pertoken",
        "all_w8a8_pertensor_static",
    ]
    fmt_labels = ["Lin W8A8\n(dyn)", "Lin W8A8\n(static)", "Lin W8A4\n(per-tok)", "All W8A8\n(static)"]
    series_a = [
        ("Base Plain (0 op)", C_BASE, "baseline_16k__plain"),
        ("Base + SQ (0 op)", C_FBASE, "baseline_16k__SQ_folded"),
        ("Base + fc2 H (47 op)", C_QUAR, "baseline_16k__fc2_online_H"),
        ("Hada. Folded (0 op)", C_HAD, "hadasmooth_16k__folded"),
        ("Hada. + SQ (0 op)", C_FRZ, "hadasmooth_16k__SQ_folded"),
        ("Hada. + fc2 H (47 op)", C_HFC2, "hadasmooth_16k__fc2_online_H"),
    ]
    x1 = np.arange(len(formats), dtype=float)
    w1 = 0.125
    off1 = (np.arange(len(series_a)) - (len(series_a) - 1) / 2.0) * w1

    handles_a = []
    for (lbl, col, vkey), off in zip(series_a, off1):
        vals = [float(ptq_supp["variants"][vkey]["quant"][fmt]["delta_ce"]) for fmt in formats]
        ax.bar(x1 + off, vals, width=w1 * 0.90, color=col, **bar_kw)
        handles_a.append(Patch(facecolor=col, edgecolor="white", linewidth=0.4, label=lbl))

    top_shared_legend(fig, [handles_a[i] for i in (0, 3, 1, 4, 2, 5)], ncol=3, bbox_to_anchor=(0.285, 0.992),
                      fontsize=5.80, columnspacing=0.65, handlelength=0.95, handletextpad=0.30, labelspacing=0.22)

    ax.set_xticks(x1)
    ax.set_xticklabels(fmt_labels, fontsize=6.05)
    ax.set_xlim(-0.52, 3.74)
    ax.set_ylim(0.0, 1.86)
    ax.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax.set_ylabel("Quantization ΔCE (nat)")
    panel_title(ax, "a", "Integer PTQ Degradation")

    # Set limits STRICTLY before span_arrow so arrowhead is 100% isotropic
    bp_all = float(ptq_supp["variants"]["baseline_16k__plain"]["quant"]["all_w8a8_pertensor_static"]["delta_ce"])
    hf_all = float(ptq_supp["variants"]["hadasmooth_16k__fc2_online_H"]["quant"]["all_w8a8_pertensor_static"]["delta_ce"])
    ptq_ratio = bp_all / hf_all
    x_bp = 3.0 + float(off1[0])
    x_hf = 3.0 + float(off1[5])
    ldr, = ax.plot([x_bp, x_hf], [bp_all, bp_all], color="#64748B", ls=":", lw=0.85, zorder=3.8)
    ldr._skip_overlap_check = True
    ym_ptq = span_arrow(ax, x_hf, bp_all, hf_all, color=C_HFC2, lw=1.20, head_len_pt=3.8, head_w_pt=4.0, gap_pt=2.0)
    ax.text(x_hf + 0.085, ym_ptq, f"{ptq_ratio:.0f}\u00d7",
            fontsize=6.15, fontweight="bold", color=C_HFC2, ha="left", va="center")

    # (b) 8-Task Equal-Op Deployment Ladder
    ax = axes[1]
    style_bar_axis(ax)
    n16 = latency["full_forward_24L"]["N_16"]
    lat0 = float(n16["folded"]["overhead_pct_vs_folded"])
    lat47 = float(n16["fc2_online_h"]["overhead_pct_vs_folded"])

    tiers = [
        (f"Plain / Folded\n(0 op, {lat0:.1f}%)", "baseline_16k__plain", "hadasmooth_16k__folded"),
        (f"+ SQ Folded\n(0 op, {lat0:.1f}%)", "baseline_16k__SQ_folded", "hadasmooth_16k__SQ_folded"),
        (f"+ fc2 Online H\n(47 op, +{lat47:.1f}%)", "baseline_16k__fc2_online_H", "hadasmooth_16k__fc2_online_H"),
        (f"+ SQ + fc2 H\n(47 op, +{lat47:.1f}%)", "baseline_16k__SQ_fc2_online_H", "hadasmooth_16k__SQ_fc2_online_H"),
    ]
    u8 = lmeval_8task["unified_8task"]
    series_b = [
        ("Base W8A8 (static)", C_BASE_LT, 0, "lin_w8a8_pertensor_static"),
        ("Hada. W8A8 (static)", C_HAD, 1, "lin_w8a8_pertensor_static"),
        ("Base W8A4 (per-tok)", C_FBASE, 0, "lin_w8a4_pertoken"),
        ("Hada. W8A4 (per-tok)", C_FRZ, 1, "lin_w8a4_pertoken"),
    ]
    x2 = np.arange(len(tiers), dtype=float)
    w2 = 0.185
    off2 = (np.arange(len(series_b)) - (len(series_b) - 1) / 2.0) * w2

    handles_b = []
    err_kw = dict(ecolor="#18181B", elinewidth=0.65, capsize=1.35, capthick=0.65, zorder=4)
    vals_by_series = {}
    for (lbl, col, is_had, mode), off in zip(series_b, off2):
        vals = []
        ses = []
        for _, bv, hv in tiers:
            vk = hv if is_had else bv
            vals.append(float(u8[vk][mode]["mean_8task"]) * 100.0)
            ses.append(float(u8[vk][mode]["se_8task"]) * 100.0)
        vals_by_series[lbl] = vals
        ax.bar(x2 + off, vals, width=w2 * 0.90, color=col, yerr=ses, error_kw=err_kw, **bar_kw)
        handles_b.append(Patch(facecolor=col, edgecolor="white", linewidth=0.4, label=lbl))

    top_shared_legend(fig, handles_b, ncol=2, bbox_to_anchor=(0.787, 0.992),
                      fontsize=5.95, columnspacing=0.85, handlelength=0.95, handletextpad=0.32, labelspacing=0.22)

    ax.set_xticks(x2)
    ax.set_xticklabels([t[0] for t in tiers], fontsize=5.75)
    ax.set_xlim(-0.52, 3.52)
    ax.set_ylim(43.0, 65.2)
    ax.set_yticks([45, 50, 55, 60, 65])
    ax.set_ylabel("8-Task 0-shot accuracy (%)")
    panel_title(ax, "b", "8-Task Deployment Ladder")

    # Set limits STRICTLY before span_arrow so arrowhead is 100% isotropic
    bf16_h = float(u8["hadasmooth_16k__folded"]["bf16"]["mean_8task"]) * 100.0
    hl_bf16 = ax.axhline(bf16_h, color=C_BASE, ls="--", lw=0.95, zorder=2.5)
    hl_bf16._skip_overlap_check = True
    ax.text(-0.42, bf16_h + 0.65, f"BF16 ({bf16_h:.1f}%)",
            ha="left", va="bottom", fontsize=5.95, fontweight="bold", color=DARK)

    # Upward span arrow on Tier 3 (+ fc2 Online H) W8A4 (47.93% -> 58.12%)
    w4_base_t3 = vals_by_series["Base W8A4 (per-tok)"][2]
    w4_hada_t3 = vals_by_series["Hada. W8A4 (per-tok)"][2]
    se_base_t3 = float(u8["baseline_16k__fc2_online_H"]["lin_w8a4_pertoken"]["se_8task"]) * 100.0
    se_hada_t3 = float(u8["hadasmooth_16k__fc2_online_H"]["lin_w8a4_pertoken"]["se_8task"]) * 100.0
    gain_pp = w4_hada_t3 - w4_base_t3
    x_w4b = 2.0 + float(off2[2])
    x_w4h = 2.0 + float(off2[3])
    # Truncate dotted guide strictly left of teal bar edge (never touch teal bar or ±SE stem)
    tick_t3, = ax.plot([x_w4b, x_w4h - w2 * 0.48], [w4_hada_t3, w4_hada_t3], color=C_FRZ, ls=":", lw=0.80, zorder=3.8)
    tick_t3._skip_overlap_check = True
    span_arrow(ax, x_w4b, w4_base_t3 + se_base_t3 + 0.25, w4_hada_t3, color=C_FRZ, lw=1.20,
               head_len_pt=4.0, head_w_pt=4.4, gap_pt=1.2)
    # Place +10.2 pp cleanly in open whitespace above Tier 3 teal bar (below BF16 line)
    ax.text(x_w4h, w4_hada_t3 + se_hada_t3 + 0.45, f"+{gain_pp:.1f} pp",
            ha="center", va="bottom", fontsize=5.35, fontweight="bold", color=C_FRZ, zorder=5.2)

    print(
        f"STATS Fig4: ptq_all_w8a8_base={bp_all:.4f} hada_fc2={hf_all:.4f} ratio={ptq_ratio:.2f}x | "
        f"bf16_hada={bf16_h:.2f}% | lat0={lat0:.1f}% lat47=+{lat47:.1f}% | "
        f"t3_w8a4_base={w4_base_t3:.2f}% hada={w4_hada_t3:.2f}% gain=+{gain_pp:.2f}pp"
    )
    return atomic_savefig(fig, "fig_9b_ptq")


# ---------------- Fig. C.1 (Appendix, 1x2): Head-to-Trunk Push & Restoring Asymmetry ----------------
def plot_figC1_monitor(g3: dict, probe2x2: dict) -> list[str]:
    xs = np.array(g3["xs"], dtype=float) / 1000.0
    mk_push = _clean_marker_indices(xs, (2, 4, 6, 8, 10, 12, 14, 16))
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.00))
    fig.subplots_adjust(left=0.088, right=0.988, top=0.75, bottom=0.20, wspace=0.28)

    arm_handles = [
        Line2D([0], [0], color=C_BASE, marker="o", mfc=C_BASE, mec="white", mew=0.45, lw=1.10, ms=3.0, label="Baseline"),
        Line2D([0], [0], color=C_DET, marker="s", mfc=C_DET, mec="white", mew=0.45, lw=1.10, ms=2.9, label="Mean-Detached"),
        Line2D([0], [0], color=C_HAD, marker="^", mfc=C_HAD, mec="white", mew=0.45, lw=1.25, ms=3.3, label="HadaSmooth (Ours)"),
    ]
    top_shared_legend(fig, arm_handles, ncol=3, bbox_to_anchor=(0.50, 0.992), fontsize=6.45, columnspacing=1.35)

    # (a) Head-to-Trunk Push (6 curves, slender <=1.25 pt hierarchy)
    ax = axes[0]
    style_line_axis(ax)
    push_specs = [
        ("gm", C_BASE, "o", 1.10, 1.00, 2.8, 2.3),
        ("lmdetach_gm", C_DET, "s", 1.10, 1.00, 2.7, 2.4),
        ("hadlmh_gm", C_HAD, "^", 1.25, 1.12, 3.1, 2.6),
    ]
    for r, col, mk, lw_pos, lw_neg, ms, mew_ms in push_specs:
        yp = np.array(g3["tags"]["push pos u"][r], dtype=float)
        yn = np.array(g3["tags"]["push neg u"][r], dtype=float)
        ax.plot(xs, yp, color=col, ls="-", lw=lw_pos, marker=mk, mfc=col, mec="white",
                mew=0.45, markevery=mk_push, ms=ms, zorder=3.0)
        ax.plot(xs, yn, color=col, ls="--", lw=lw_neg, marker=mk, mfc="white", mec=col,
                mew=0.85, markevery=mk_push, ms=mew_ms, zorder=2.8)
    hl = ax.axhline(0.0, color="#71717A", linestyle="-", linewidth=0.75, zorder=1)
    hl._skip_overlap_check = True
    vl = ax.axvline(10.0, color="#A1A1AA", linestyle="--", linewidth=0.80, zorder=1)
    vl._skip_overlap_check = True
    ax.text(15.9, 0.0176, "Δ < 0 (dashed)", fontsize=6.05, fontweight="bold", color=DARK, ha="right", va="center")
    ax.text(15.9, -0.0206, "Δ > 0 (solid)", fontsize=6.05, fontweight="bold", color=DARK, ha="right", va="center")
    ax.set_xlim(-0.55, 16.6)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(-0.025, 0.022)
    ax.set_xlabel(r"Step ($\times 10^3$)")
    ax.set_ylabel("Push along u (pos / neg)")
    panel_title(ax, "a", "Head-to-Trunk Push")

    # (b) Restoring Asymmetry
    ax = axes[1]
    style_bar_axis(ax)
    arm_keys = ["baseline_16k", "hadasmooth_16k", "detached_16k"]
    arm_labels = ["Base", "Hada.", "Det."]
    u_rms = [float(probe2x2["arms"][a]["ortho_v_probe"]["unconfounded_B_comparison"]["norm_cov_p_u_over_rms"]) for a in arm_keys]
    v_rms = [float(probe2x2["arms"][a]["ortho_v_probe"]["unconfounded_B_comparison"]["norm_cov_p_v_ortho_over_rms"]) for a in arm_keys]
    u_sd = [float(probe2x2["arms"][a]["ortho_v_probe"]["unconfounded_B_comparison"]["norm_cov_p_u_over_sd"]) for a in arm_keys]
    ratios = [v / u for v, u in zip(v_rms, u_rms)]

    x = np.arange(len(arm_keys))
    w = 0.25
    bar_kw = dict(edgecolor="#FFFFFF", linewidth=0.60, zorder=3)
    ax.bar(x - w, u_rms, width=w, color="#3F3F46", label="u (RMS)", **bar_kw)
    ax.bar(x, v_rms, width=w, color=C_HAD, label="v ⊥ u (RMS)", **bar_kw)
    ax.bar(x + w, u_sd, width=w, color="#93C5FD", label="u (SD)", **bar_kw)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=6.4)
    max_bar = max(max(v_rms), max(u_sd))
    ax.set_ylim(0.0, max(1.22, max_bar * 1.56))
    ax.set_ylabel("Restoring sensitivity")
    panel_title(ax, "b", "Restoring Asymmetry")
    rounded_legend(ax, loc="upper right", fontsize=5.90, ncol=2, columnspacing=0.65, handlelength=0.95)
    for xi, vr, us, rt in zip(x, v_rms, u_sd, ratios):
        ax.text(xi, max(vr, us) + 0.032, f"{rt:.1f}\u00d7",
                ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=BLACK)

    print(f"STATS FigC1: restoring_ratios={[round(r, 2) for r in ratios]}")
    return atomic_savefig(fig, "fig_9b_monitor", max_legend_area_ratio=0.22)


# ---------------- Fig. C.2 (Appendix, 1x2): Depth Localization Across Layers 1-24 ----------------
def plot_figC2_depth(probe2x2: dict) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.98))
    fig.subplots_adjust(left=0.090, right=0.988, top=0.75, bottom=0.20, wspace=0.28)

    handles = [
        Line2D([0], [0], color=C_BASE, marker="o", mfc=C_BASE, mec="white", mew=0.45, lw=1.00, ms=2.8, label="Baseline"),
        Line2D([0], [0], color=C_FBASE, marker="v", mfc="white", mec=C_FBASE, mew=0.85, lw=0.95, ms=2.5,
               linestyle="-.", label="Base + Frz-γ"),
        Line2D([0], [0], color=C_DET, marker="s", mfc=C_DET, mec="white", mew=0.45, lw=1.00, ms=2.7,
               linestyle=":", label="Mean-Detached"),
        Line2D([0], [0], color=C_HAD, marker="^", mfc=C_HAD, mec="white", mew=0.50, lw=1.45, ms=3.4, label="HadaSmooth (Ours)"),
        Line2D([0], [0], color=C_FRZ, marker="D", mfc="white", mec=C_FRZ, mew=0.90, lw=1.25, ms=2.6,
               linestyle="--", label="Hada. + Frz-γ"),
    ]
    top_shared_legend(fig, handles, ncol=5, bbox_to_anchor=(0.50, 0.992), fontsize=6.40, columnspacing=0.90, handlelength=1.65)

    layers = np.arange(1, 25)
    arm_specs = [
        ("baseline_16k", C_BASE, "o", "-", 1.00, C_BASE, "white", 0.45, 2.8, 2.8),
        ("freeze_16k", C_FBASE, "v", "-.", 0.95, "white", C_FBASE, 0.85, 2.5, 2.7),
        ("detached_16k", C_DET, "s", ":", 1.00, C_DET, "white", 0.45, 2.7, 2.9),
        ("hadasmooth_16k", C_HAD, "^", "-", 1.45, C_HAD, "white", 0.50, 3.4, 3.6),
        ("freeze_hadasmooth_16k", C_FRZ, "D", "--", 1.25, "white", C_FRZ, 0.90, 2.6, 3.4),
    ]

    # (a) Top-1 Share by Layer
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

    # (b) Peak |x| by Layer
    ax = axes[1]
    style_line_axis(ax)
    sp = ax.axvspan(16.5, 24.5, color="#EFF4FB", alpha=1.0, zorder=0)
    sp._skip_overlap_check = True
    for a, col, mk, ls, lw, mfc, mec, mew, ms, zo in arm_specs:
        ys = [probe2x2["arms"][a]["layers"][f"layer_{L}"]["absmax"]["mean"] for L in layers]
        ax.plot(layers, ys, color=col, marker=mk, mfc=mfc, mec=mec, mew=mew, markevery=2,
                linestyle=ls, linewidth=lw, markersize=ms, zorder=zo)
    ax.set_yscale("log")
    ax.set_xlim(0.5, 24.6)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_ylim(0.20, 125.0)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 40, 80])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "40", "80"])
    ax.minorticks_off()
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Peak residual max |x| (log)")
    panel_title(ax, "b", "Peak |x| by Layer")

    return atomic_savefig(fig, "fig_9b_depth")


# ---------------- Fig. C.3 (Appendix, 1x3): Symmetric 9B 2x2 Frozen-gamma Factorial ----------------
def plot_figC3_2x2_16k(probe2x2: dict) -> list[str]:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.10))
    fig.subplots_adjust(left=0.088, right=0.988, top=0.84, bottom=0.22, wspace=0.36)

    arms = ["baseline_16k", "freeze_16k", "hadasmooth_16k", "freeze_hadasmooth_16k"]
    labels = ["Base", "Base\n+Frz-γ", "Hada.", "Hada.\n+Frz-γ"]
    cols = [C_BASE, C_FBASE, C_HAD, C_FRZ]
    x = np.arange(4)
    bar_kw = dict(edgecolor="#FFFFFF", linewidth=0.60, zorder=3)

    # (a) Head-basis top channel share
    ax = axes[0]
    style_bar_axis(ax)
    bus_pct = [probe2x2["arms"][a]["postH_head_basis_D3"]["mid_decile_100"]["bus_energy_share"] * 100.0 for a in arms]
    chs = [probe2x2["arms"][a]["postH_head_basis_D3"]["mid_decile_100"]["bus_channel"] for a in arms]
    ax.bar(x, bus_pct, width=0.48, color=cols, **bar_kw)
    ax.set_ylim(0, max(46.5, max(bus_pct) * 1.38))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.25)
    ax.set_ylabel("Top head-basis share (%)")
    panel_title(ax, "a", "Head-Basis Top-1 Share")
    for xi, v, ch, col in zip(x, bus_pct, chs, cols):
        ax.text(xi, v + 1.2, f"{v:.1f}%\n(c{ch})", ha="center", va="bottom",
                fontsize=6.05, fontweight="bold", linespacing=1.08, color=col)

    # (b) Head-basis participation ratio
    ax = axes[1]
    style_bar_axis(ax)
    prs = [probe2x2["arms"][a]["postH_head_basis_D3"]["mid_decile_100"]["PR_post_pertok"] for a in arms]
    ax.bar(x, prs, width=0.48, color=cols, **bar_kw)
    ax.set_ylim(0, max(465.0, max(prs) * 1.20))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.25)
    ax.set_ylabel("Participation ratio")
    panel_title(ax, "b", "Head-Basis Effective Width")
    for xi, pr, col in zip(x, prs, cols):
        ax.text(xi, pr + 11.5, f"{pr:.1f}", ha="center", va="bottom",
                fontsize=6.25, fontweight="bold", color=col)

    # (c) Residual top-1 share by tap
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
    ax.set_xticklabels(labels, fontsize=6.25)
    ax.set_ylabel("Residual top-1 share (%, log)")
    panel_title(ax, "c", "Residual Share by Tap")
    rounded_legend(ax, loc="upper right", fontsize=5.95, handlelength=0.95)

    return atomic_savefig(fig, "fig_appendix_freeze_gamma", max_legend_area_ratio=0.18)


def main() -> int:
    configure_style()
    with open(G3_PATH, "r", encoding="utf-8") as f:
        g3 = json.load(f)
    with open(PROBE_2X2_PATH, "r", encoding="utf-8") as f:
        probe2x2 = json.load(f)
    with open(PTQ_SUPP_PATH, "r", encoding="utf-8") as f:
        ptq_supp = json.load(f)
    with open(LMEVAL_8TASK_PATH, "r", encoding="utf-8") as f:
        lmeval_8task = json.load(f)
    with open(LATENCY_PATH, "r", encoding="utf-8") as f:
        latency = json.load(f)

    written: list[str] = []
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        written.extend(plot_fig2_3b_moe())
        written.extend(plot_fig3_9b_overview(g3, probe2x2))
        written.extend(plot_fig4_9b_ptq(ptq_supp, lmeval_8task, latency))
        written.extend(plot_figC1_monitor(g3, probe2x2))
        written.extend(plot_figC2_depth(probe2x2))
        written.extend(plot_figC3_2x2_16k(probe2x2))
        if wrec:
            for w in wrec:
                print(f"WARNING: {w.category.__name__}: {w.message}", file=sys.stderr)
            return 2

    for p in written:
        print(f"Wrote {p} ({os.path.getsize(p)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
