#!/usr/bin/env python3
"""Unified Top-Venue / Uno-Inspired Publication Figure Engine (`pub_fig_kit.py`).

Battle-tested across multi-panel schematics, attention-mask mosaics, training trajectories,
Pareto frontiers, and quantization bar charts:
  1. 100% unified neo-grotesque sans-serif (`InterPlot` pure-static Type 42 or `Liberation Sans`)
     with `text.hinting = "none"` (eliminates autohinted oversized capitals) and custom upright
     mathtext (zero faint/decorative single-letter italics, zero `DejaVu Sans` fallback).
  2. Calibrated print-scale font hierarchy (`7.45 / 6.80 / 6.40 pt` on multi-panel plots).
  3. Exact-bounds cubic-Bezier rounded cards (`rrect`, zero `FancyBboxPatch` pad inflation)
     and physical-point-proportioned mini-pills (`draw_module_card`) & milestone rings (`physical_circle`).
  4. Display-space isotropic Keynote/Figma equilateral arrows (`keynote_arrow`, `span_arrow`)
     that remain 100% undistorted on linear, wide-aspect, and `log` axes.
  5. Programmatic zero-overlap bbox auditor + PDF `/BaseFont` Type 42 verifier.
"""

from __future__ import annotations

import glob
import math
import os
import re
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np

_ENV_FONT_DIR = os.environ.get("LAB_FONTS_DIR", "").strip()
DEFAULT_FONT_DIRS: tuple[str, ...] = tuple(
    d for d in (
        os.path.join(_ENV_FONT_DIR, "inter-plot") if _ENV_FONT_DIR else "",
        os.path.expanduser("~/.fonts/inter-plot"),
        "/workspace/.fonts/inter-plot",
        os.path.join(_ENV_FONT_DIR, "liberation-sans") if _ENV_FONT_DIR else "",
        os.path.expanduser("~/.fonts/liberation-sans"),
        "/workspace/.fonts/liberation-sans",
    ) if d
)

# High-contrast Uno / Okabe-Ito-compatible semantic palette (zero washed-out gray text)
BLACK = "#111111"
DARK = "#27272A"
ARROW_DARK = "#52525B"
GRID_LIGHT = "#E4E7EC"
LEGEND_BG = "#FFFFFF"
LEGEND_EDGE = "#DCE2EC"

PALETTE = {
    "black": BLACK,
    "dark": DARK,
    "baseline": "#18181B",
    "ours": "#2563EB",        # Uno vibrant cobalt blue
    "ours_dark": "#1D5FD6",
    "ours_alt": "#0F766E",    # deep emerald-teal
    "ablation": "#C2410C",    # crisp vermilion
    "control": "#D97706",     # warm amber-ochre
    "purple": "#7C3AED",      # post-hoc / secondary control
    "muted": "#64748B",       # solid slate
    "faded": "#CBD5E1",       # strictly for explicitly unused streams/guides
}

CARD_STYLES = {
    "neutral": ("#F3F4F6", "#6B7280", "#4B5563"),
    "blue":    ("#D9EAFC", "#2B74E2", "#2563EB"),
    "gold":    ("#FEF4DC", "#B87A14", "#B4690E"),
    "soft_blue": ("#F6F9FF", "#93C5FD", "#2563EB"),
    "soft_orange": ("#FFF7ED", "#C2410C", "#C2410C"),
}

TOK_PALETTE: list[tuple[str, str]] = [
    ("#FEF0B8", "#C0880D"),  # t1: warm gold
    ("#FDDDB8", "#C86719"),  # t2: soft apricot
    ("#D3EEDC", "#398452"),  # t3: crisp sage
    ("#E6DDFA", "#6A51AE"),  # t4: soft lavender
]


def register_fonts(extra_dirs: Sequence[str] = ()) -> str:
    """Register pure-static InterPlot or Liberation Sans TTFs if available; never prefer DejaVu Sans."""
    for d in tuple(extra_dirs) + DEFAULT_FONT_DIRS:
        if os.path.isdir(d):
            ttfs = sorted(glob.glob(os.path.join(d, "*.ttf")))
            if ttfs:
                for p in ttfs:
                    fm.fontManager.addfont(p)
                return "InterPlot" if "inter-plot" in d.lower() else "Liberation Sans"
    installed = {f.name for f in fm.fontManager.ttflist}
    for cand in ("InterPlot", "Liberation Sans", "Helvetica", "Arial"):
        if cand in installed:
            return cand
    return "Arial"


def apply_pub_style(
    *,
    axes_lw: float = 0.88,
    base_size: float = 7.6,
    subplot_mode: bool = True,
    extra_font_dirs: Sequence[str] = (),
) -> str:
    """Configure unhinted Type 42 sans-serif + 100% upright custom mathtext & restrained sizing."""
    fn = register_fonts(extra_font_dirs)
    title_sz = 7.45 if subplot_mode else base_size + 1.0
    label_sz = 6.80 if subplot_mode else base_size + 0.1
    tick_sz = 6.40 if subplot_mode else base_size - 0.6
    leg_sz = 6.60 if subplot_mode else base_size - 0.6
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [fn, "Liberation Sans", "Helvetica", "Arial"],
        "text.hinting": "none",        # Critical: prevents autohinted oversized capitals ('Step' S)
        "mathtext.fontset": "custom",  # Critical: keeps math upright & matched to primary sans font
        "mathtext.rm": fn,
        "mathtext.it": fn,
        "mathtext.bf": f"{fn}:bold",
        "mathtext.bfit": f"{fn}:bold",
        "mathtext.cal": f"{fn}:bold",
        "mathtext.fallback": "stixsans",
        "font.size": label_sz if subplot_mode else base_size,
        "axes.titlesize": title_sz,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.2,
        "axes.labelsize": label_sz,
        "axes.labelpad": 3.2,
        "axes.labelcolor": BLACK,
        "xtick.labelsize": tick_sz,
        "ytick.labelsize": tick_sz,
        "xtick.color": "#18181B",
        "ytick.color": "#18181B",
        "legend.fontsize": leg_sz,
        "legend.fancybox": True,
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
        "axes.edgecolor": DARK,
        "axes.linewidth": axes_lw,
        "axes.axisbelow": True,
        "axes.unicode_minus": True,
        "hatch.linewidth": 0.62,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return fn


def sci_upright(val: float, decimals: int = 1) -> str:
    """Format scientific notation (e.g. 2.8e-07 -> '2.8 × $10^{-7}$') in 100% upright font."""
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return f"{mant:.{decimals}f} \u00d7 " + rf"$10^{{{exp}}}$"


def pt_to_data_scale(ax: plt.Axes) -> tuple[float, float]:
    """Return `(data_units_per_pt_x, data_units_per_pt_y)` on linear axes."""
    fig = ax.figure
    fw_in, fh_in = fig.get_size_inches()
    pos = ax.get_position()
    ax_w_pt = max(fw_in * pos.width * 72.0, 1.0)
    ax_h_pt = max(fh_in * pos.height * 72.0, 1.0)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return abs(x1 - x0) / ax_w_pt, abs(y1 - y0) / ax_h_pt


def rrect(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    r_pt: float = 7.0,
    facecolor: str = "white",
    edgecolor: str = "#6B7280",
    linewidth: float = 1.5,
    linestyle: str | tuple = "-",
    hatch: str | None = None,
    alpha: float = 1.0,
    zorder: float = 3.0,
) -> PathPatch:
    """Exact-bounds `(x, y, w, h)` cubic-Bezier rounded rectangle (zero `FancyBboxPatch` pad inflation)."""
    sx, sy = pt_to_data_scale(ax)
    rx = min(r_pt * sx, w * 0.46)
    ry = min(r_pt * sy, h * 0.46)
    if rx <= 1e-9 or ry <= 1e-9:
        rx = ry = 0.0
    k = 0.5522847498
    x0, y0, x1, y1 = x, y, x + w, y + h
    verts = [
        (x0 + rx, y0), (x1 - rx, y0),
        (x1 - rx * (1 - k), y0), (x1, y0 + ry * (1 - k)), (x1, y0 + ry),
        (x1, y1 - ry),
        (x1, y1 - ry * (1 - k)), (x1 - rx * (1 - k), y1), (x1 - rx, y1),
        (x0 + rx, y1),
        (x0 + rx * (1 - k), y1), (x0, y1 - ry * (1 - k)), (x0, y1 - ry),
        (x0, y0 + ry),
        (x0, y0 + ry * (1 - k)), (x0 + rx * (1 - k), y0), (x0 + rx, y0),
        (x0 + rx, y0),
    ]
    codes = [
        MplPath.MOVETO, MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
    ]
    p = PathPatch(
        MplPath(verts, codes),
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=linewidth, linestyle=linestyle, hatch=hatch,
        alpha=alpha, joinstyle="round", capstyle="round", zorder=zorder,
    )
    ax.add_patch(p)
    return p


def physical_circle(
    ax: plt.Axes,
    x: float,
    y: float,
    *,
    radius_pt: float = 1.75,
    facecolor: str = "white",
    edgecolor: str = "#B4690E",
    lw: float = 1.35,
    zorder: float = 5.0,
) -> Polygon:
    """Draw a true isotropic physical-point circle (e.g. `radius_pt=1.75` -> `3.5 pt` diameter < arrowhead)."""
    px_per_pt = ax.figure.dpi / 72.0
    c_px = np.asarray(ax.transData.transform((x, y)), dtype=float)
    angles = np.linspace(0.0, 2.0 * np.pi, 49)[:-1]
    ring_px = c_px[None, :] + (radius_pt * px_per_pt) * np.column_stack([np.cos(angles), np.sin(angles)])
    ring_data = ax.transData.inverted().transform(ring_px)
    poly = Polygon(ring_data, closed=True, facecolor=facecolor, edgecolor=edgecolor,
                   linewidth=lw, joinstyle="round", zorder=zorder)
    ax.add_patch(poly)
    return poly


def draw_module_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    name: str,
    pill_txt: str | None = None,
    subtitle: str | None = None,
    *,
    fc: str = "#F3F4F6",
    ec: str = "#6B7280",
    pill_col: str | None = "#4B5563",
    r_pt: float = 7.5,
    lw: float = 1.60,
    name_fs: float = 8.0,
    pill_fs: float = 5.80,
    sub_fs: float = 6.60,
    pill_padx_pt: float = 2.8,
    pill_h_pt: float | None = None,
    zorder: float = 3.5,
) -> PathPatch:
    """Draw a rounded Uno module card with physical-point-proportioned `[Name]` + `[Mini-Pill]`."""
    card = rrect(ax, x, y, w, h, r_pt=r_pt, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    cx = x + w / 2.0
    yt = y + h * (0.67 if subtitle else 0.50)

    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    sx, sy = pt_to_data_scale(ax)
    px_to_pt = 72.0 / fig.dpi

    if pill_txt and pill_col:
        t_name = ax.text(cx, yt, name, ha="left", va="center",
                         fontsize=name_fs, fontweight="bold", color=BLACK, zorder=zorder + 1.0)
        t_pill = ax.text(cx, yt, pill_txt, ha="center", va="center",
                         fontsize=pill_fs, fontweight="bold", color="white", zorder=zorder + 1.2)
        fig.canvas.draw()
        nw = (t_name.get_window_extent(rend).width * px_to_pt) * sx
        pw_pt = (t_pill.get_window_extent(rend).width * px_to_pt) + 2.0 * pill_padx_pt
        ph_pt = pill_h_pt if pill_h_pt is not None else (pill_fs * 1.22)
        pw = pw_pt * sx
        ph = ph_pt * sy
        gap = 3.2 * sx
        tot = nw + gap + pw
        xl = cx - tot / 2.0
        t_name.set_position((xl, yt))
        px0 = xl + nw + gap
        pill_patch = rrect(ax, px0, yt - ph / 2.0, pw, ph, r_pt=2.7,
                           facecolor=pill_col, edgecolor="none", linewidth=0.0, zorder=zorder + 0.9)
        pill_patch._pfk_is_pill = True
        t_pill._pfk_inside_pill = pill_patch
        t_pill.set_position((px0 + pw / 2.0, yt))
    else:
        ax.text(cx, yt, name, ha="center", va="center",
                fontsize=name_fs, fontweight="bold", color=BLACK, zorder=zorder + 1.0)

    if subtitle:
        ax.text(cx, y + h * 0.25, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=DARK, zorder=zorder + 1.0)
    return card


def draw_stage_header(
    ax: plt.Axes,
    x: float,
    w: float,
    y_mid: float,
    title: str,
    pill_txt: str,
    pill_col: str,
    *,
    title_fs: float = 5.55,
    pill_fs: float = 4.65,
    margin_x: float = 1.8,
    pill_padx_pt: float = 2.0,
    r_pt: float = 2.4,
    min_gap_pt: float = 4.8,
    zorder: float = 5.0,
) -> PathPatch:
    """Draw a stage/card header with left title + right physical-point mini-pill and hard `min_gap_pt` clearance check."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    sx, sy = pt_to_data_scale(ax)
    px_to_pt = 72.0 / fig.dpi

    t_title = ax.text(x + margin_x, y_mid, title, ha="left", va="center",
                      fontsize=title_fs, fontweight="bold", color=BLACK, zorder=zorder)
    t_pill = ax.text(x + w - margin_x, y_mid, pill_txt, ha="center", va="center",
                     fontsize=pill_fs, fontweight="bold", color="white", zorder=zorder + 0.3)
    fig.canvas.draw()
    pw_pt = (t_pill.get_window_extent(rend).width * px_to_pt) + 2.0 * pill_padx_pt
    ph_pt = pill_fs * 1.26
    pw = pw_pt * sx
    ph = ph_pt * sy
    px0 = x + w - margin_x - pw
    pill_patch = rrect(ax, px0, y_mid - ph / 2.0, pw, ph, r_pt=r_pt,
                       facecolor=pill_col, edgecolor="none", linewidth=0.0, zorder=zorder + 0.1)
    pill_patch._pfk_is_pill = True
    t_pill._pfk_inside_pill = pill_patch
    t_pill.set_position((px0 + pw / 2.0, y_mid))
    fig.canvas.draw()

    title_bb = t_title.get_window_extent(rend)
    pill_bb = pill_patch.get_window_extent(rend)
    gap_pt = (pill_bb.x0 - title_bb.x1) * px_to_pt
    if gap_pt < min_gap_pt:
        raise AssertionError(
            f"Stage header '{title}' grazes pill '{pill_txt}': gap {gap_pt:.2f} pt < {min_gap_pt:.1f} pt "
            "— widen stage box, tighten title_fs/margin_x, or shorten header label."
        )
    return pill_patch


def keynote_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = ARROW_DARK,
    lw: float = 1.25,
    head_len_pt: float = 4.4,
    head_w_pt: float = 4.8,
    ls: str | tuple = "-",
    alpha: float = 1.0,
    zorder: float = 4.0,
) -> None:
    """Display-space isotropic Keynote/Figma arrow (100% undistorted on linear AND log axes).

    Call AFTER finalizing `xlim`, `ylim`, `xscale`, `yscale`, and subplot positions.
    """
    px_per_pt = ax.figure.dpi / 72.0
    p0_px = np.asarray(ax.transData.transform((x0, y0)), dtype=float)
    p1_px = np.asarray(ax.transData.transform((x1, y1)), dtype=float)
    d_pt = (p1_px - p0_px) / px_per_pt
    dist_pt = float(np.hypot(d_pt[0], d_pt[1]))
    if dist_pt < 1e-6:
        return
    u = d_pt / dist_pt
    n = np.array([-u[1], u[0]])

    hl = min(head_len_pt, dist_pt * 0.55)
    hw = head_w_pt * (hl / max(head_len_pt, 1e-6))

    inv = ax.transData.inverted().transform
    shaft_end_px = p1_px - (hl * 0.78 * px_per_pt) * u
    ts = np.linspace(0.0, 1.0, 24)[:, None]
    seg_data = inv(p0_px * (1.0 - ts) + shaft_end_px * ts)
    ax.plot(seg_data[:, 0], seg_data[:, 1], color=color, linewidth=lw, linestyle=ls,
            alpha=alpha, solid_capstyle="round", zorder=zorder)

    base_px = p1_px - (hl * px_per_pt) * u
    pl_px = base_px + (hw * 0.5 * px_per_pt) * n
    pr_px = base_px - (hw * 0.5 * px_per_pt) * n
    tri_data = inv(np.vstack([p1_px, pl_px, pr_px]))
    ax.add_patch(Polygon(tri_data, closed=True, facecolor=color, edgecolor=color,
                         linewidth=0.4, alpha=alpha, joinstyle="round", zorder=zorder + 0.1))


def span_arrow(
    ax: plt.Axes,
    x: float,
    y_start: float,
    y_end: float,
    *,
    bidirectional: bool = False,
    tip_gap_pt: float = 3.2,
    color: str = "#2563EB",
    lw: float = 1.35,
    head_len_pt: float = 4.3,
    head_w_pt: float = 4.7,
    zorder: float = 4.5,
) -> None:
    """Vertical gain/reduction span arrow (e.g. `54×`, `8.5×`, `5.8×`, `35.7× split`), log-y safe."""
    px_per_pt = ax.figure.dpi / 72.0
    p0_px = np.asarray(ax.transData.transform((x, y_start)), dtype=float)
    p1_px = np.asarray(ax.transData.transform((x, y_end)), dtype=float)
    vec = p1_px - p0_px
    dist_px = float(np.hypot(vec[0], vec[1]))
    if dist_px <= 2.0 * tip_gap_pt * px_per_pt:
        return
    u = vec / dist_px
    inv = ax.transData.inverted().transform
    q0 = inv(p0_px + (tip_gap_pt * px_per_pt if bidirectional else 0.0) * u)
    q1 = inv(p1_px - (tip_gap_pt * px_per_pt) * u)
    if bidirectional:
        mid = inv(0.5 * (p0_px + p1_px))
        keynote_arrow(ax, float(mid[0]), float(mid[1]), float(q1[0]), float(q1[1]),
                      color=color, lw=lw, head_len_pt=head_len_pt, head_w_pt=head_w_pt, zorder=zorder)
        keynote_arrow(ax, float(mid[0]), float(mid[1]), float(q0[0]), float(q0[1]),
                      color=color, lw=lw, head_len_pt=head_len_pt, head_w_pt=head_w_pt, zorder=zorder)
    else:
        keynote_arrow(ax, float(q0[0]), float(q0[1]), float(q1[0]), float(q1[1]),
                      color=color, lw=lw, head_len_pt=head_len_pt, head_w_pt=head_w_pt, zorder=zorder)


def keynote_curved_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    rad: float = 0.14,
    color: str = ARROW_DARK,
    lw: float = 1.20,
    head_len_pt: float = 4.4,
    head_w_pt: float = 4.8,
    zorder: float = 4.0,
) -> None:
    """Quadratic Bezier arc in physical points ending in an isotropic equilateral Keynote head."""
    sx, sy = pt_to_data_scale(ax)
    p0 = np.array([x0 / sx, y0 / sy], dtype=float)
    p2 = np.array([x1 / sx, y1 / sy], dtype=float)
    chord = p2 - p0
    dist_pt = float(np.linalg.norm(chord))
    if dist_pt < 1e-6:
        return
    perp = np.array([chord[1], -chord[0]]) / dist_pt
    ctrl = 0.5 * (p0 + p2) + rad * dist_pt * perp

    tan_end = p2 - ctrl
    t_norm = float(np.linalg.norm(tan_end))
    ux, uy = tan_end[0] / t_norm, tan_end[1] / t_norm
    nx, ny = -uy, ux

    hl = min(head_len_pt, dist_pt * 0.45)
    hw = head_w_pt * (hl / max(head_len_pt, 1e-6))

    ts = np.linspace(0.0, 1.0, 64)
    pts_pt = ((1 - ts)[:, None] ** 2) * p0 + 2 * ((1 - ts) * ts)[:, None] * ctrl + (ts[:, None] ** 2) * p2
    keep = np.hypot(pts_pt[:, 0] - p2[0], pts_pt[:, 1] - p2[1]) >= hl * 0.76
    shaft_pt = np.vstack([pts_pt[keep], p2 - hl * 0.76 * np.array([ux, uy])])
    ax.plot(shaft_pt[:, 0] * sx, shaft_pt[:, 1] * sy, color=color, linewidth=lw,
            solid_capstyle="round", zorder=zorder)

    base_cx = x1 - hl * ux * sx
    base_cy = y1 - hl * uy * sy
    p_l = (base_cx + (hw * 0.5) * nx * sx, base_cy + (hw * 0.5) * ny * sy)
    p_r = (base_cx - (hw * 0.5) * nx * sx, base_cy - (hw * 0.5) * ny * sy)
    ax.add_patch(Polygon([(x1, y1), p_l, p_r], closed=True, facecolor=color, edgecolor=color,
                         linewidth=0.4, joinstyle="round", zorder=zorder + 0.1))


def keynote_elbow_arrow(
    ax: plt.Axes,
    pts: Sequence[tuple[float, float]],
    *,
    r_pt: float = 6.5,
    color: str = ARROW_DARK,
    lw: float = 1.25,
    head_len_pt: float = 4.4,
    head_w_pt: float = 4.8,
    ls: str | tuple = "-",
    zorder: float = 4.0,
) -> None:
    """Smooth rounded-elbow orthogonal path ending in an isotropic Keynote triangle head."""
    sx, sy = pt_to_data_scale(ax)
    p_prev, p_end = pts[-2], pts[-1]
    dx_pt = (p_end[0] - p_prev[0]) / sx
    dy_pt = (p_end[1] - p_prev[1]) / sy
    dist_pt = float(np.hypot(dx_pt, dy_pt))
    if dist_pt < 1e-6:
        return
    ux, uy = dx_pt / dist_pt, dy_pt / dist_pt
    nx, ny = -uy, ux

    hl = min(head_len_pt, dist_pt * 0.55)
    hw = head_w_pt * (hl / max(head_len_pt, 1e-6))
    shaft_end = (p_end[0] - hl * 0.78 * ux * sx, p_end[1] - hl * 0.78 * uy * sy)

    path_pts = list(pts[:-1]) + [shaft_end]
    verts = [path_pts[0]]
    codes = [MplPath.MOVETO]
    for i in range(1, len(path_pts) - 1):
        a0 = np.array([path_pts[i - 1][0] / sx, path_pts[i - 1][1] / sy])
        a1 = np.array([path_pts[i][0] / sx, path_pts[i][1] / sy])
        a2 = np.array([path_pts[i + 1][0] / sx, path_pts[i + 1][1] / sy])
        v1, v2 = a0 - a1, a2 - a1
        d1, d2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        r = min(r_pt, d1 * 0.45, d2 * 0.45)
        pa = a1 + (v1 / d1) * r
        pb = a1 + (v2 / d2) * r
        verts.append((pa[0] * sx, pa[1] * sy))
        codes.append(MplPath.LINETO)
        verts.extend([(a1[0] * sx, a1[1] * sy), (pb[0] * sx, pb[1] * sy)])
        codes.extend([MplPath.CURVE3, MplPath.CURVE3])
    verts.append(path_pts[-1])
    codes.append(MplPath.LINETO)

    ax.add_patch(PathPatch(
        MplPath(verts, codes),
        facecolor="none", edgecolor=color, linewidth=lw, linestyle=ls,
        capstyle="round", joinstyle="round", zorder=zorder,
    ))
    base_cx = p_end[0] - hl * ux * sx
    base_cy = p_end[1] - hl * uy * sy
    p_l = (base_cx + (hw * 0.5) * nx * sx, base_cy + (hw * 0.5) * ny * sy)
    p_r = (base_cx - (hw * 0.5) * nx * sx, base_cy - (hw * 0.5) * ny * sy)
    ax.add_patch(Polygon([p_end, p_l, p_r], closed=True, facecolor=color, edgecolor=color,
                         linewidth=0.4, joinstyle="round", zorder=zorder + 0.1))


def uno_span_bar(ax: plt.Axes, x0: float, x1: float, y: float, *, color: str = "#6B7280", lw: float = 1.2) -> None:
    """Horizontal summary span bar with crisp square end-stops."""
    sx, sy = pt_to_data_scale(ax)
    ax.plot([x0, x1], [y, y], color=color, lw=lw, zorder=3)
    sq_w, sq_h = 1.9 * sx, 1.9 * sy
    for xc in (x0, x1):
        ax.add_patch(Rectangle((xc - sq_w, y - sq_h), 2 * sq_w, 2 * sq_h,
                               facecolor=color, edgecolor="none", zorder=3.5))


def compact_legend(
    ax_or_fig,
    handles,
    *,
    fontsize: float = 6.25,
    loc: str = "best",
    ncol: int = 1,
    bbox_to_anchor=None,
    facecolor: str = LEGEND_BG,
    edgecolor: str = LEGEND_EDGE,
):
    """Add a sleek, low-footprint legend card (`<= 20%` plot area, `lw=0.65`)."""
    kw = dict(
        handles=handles,
        fontsize=fontsize,
        ncol=ncol,
        loc=loc,
        frameon=True,
        fancybox=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        borderpad=0.24,
        labelspacing=0.17,
        handlelength=1.40,
        handletextpad=0.36,
        columnspacing=1.35,
    )
    if bbox_to_anchor is not None:
        kw["bbox_to_anchor"] = bbox_to_anchor
    leg = ax_or_fig.legend(**kw)
    leg.get_frame().set_linewidth(0.65)
    return leg


def assert_guide_clears_markers(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    exempt_points: Sequence[tuple[float, float]] = (),
    min_clear_pt: float = 4.5,
    exempt_tol_pt: float = 3.5,
) -> None:
    """Assert a guide/leader segment `(x0,y0)->(x1,y1)` does not slice across unrelated scatter points."""
    ax.figure.canvas.draw()
    px_per_pt = ax.figure.dpi / 72.0
    p0 = np.asarray(ax.transData.transform((x0, y0)), dtype=float)
    p1 = np.asarray(ax.transData.transform((x1, y1)), dtype=float)
    seg = p1 - p0
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 < 1e-9:
        return
    exempt_px = [np.asarray(ax.transData.transform(pt), dtype=float) for pt in exempt_points]
    for coll in ax.collections:
        if not coll.get_visible() or not hasattr(coll, "get_offsets"):
            continue
        offs = np.asarray(coll.get_offsets(), dtype=float)
        if offs.ndim != 2 or offs.shape[0] == 0 or offs.shape[1] != 2:
            continue
        for pt_data in offs:
            if not np.all(np.isfinite(pt_data)):
                continue
            q = np.asarray(ax.transData.transform(tuple(pt_data)), dtype=float)
            if any(float(np.hypot(*(q - ep))) <= exempt_tol_pt * px_per_pt for ep in exempt_px):
                continue
            t = float(np.clip(np.dot(q - p0, seg) / seg_len2, 0.0, 1.0))
            proj = p0 + t * seg
            dist_pt = float(np.hypot(*(q - proj))) / px_per_pt
            if dist_pt < min_clear_pt:
                raise AssertionError(
                    f"Guide line ({x0:.3g},{y0:.3g})->({x1:.3g},{y1:.3g}) pierces unrelated marker at "
                    f"({pt_data[0]:.3g},{pt_data[1]:.3g}) (clearance {dist_pt:.2f} pt < {min_clear_pt:.1f} pt)."
                )


def audit_axes_congestion(
    fig: plt.Figure,
    *,
    max_thick_curves: int = 2,
    baseline_lw_cap: float = 1.32,
    focal_lw_cap: float = 1.65,
    linear_pancake_band: float = 0.10,
    linear_pancake_min_curves: int = 3,
) -> None:
    """Reject thick multi-curve sausages and linear-axis bottom/top trajectory pancakes."""
    for idx, ax in enumerate(fig.axes):
        if not ax.axison:
            continue
        trajs = []
        for ln in ax.lines:
            if not ln.get_visible():
                continue
            xd = np.asarray(ln.get_xdata(), dtype=float)
            yd = np.asarray(ln.get_ydata(), dtype=float)
            mask = np.isfinite(xd) & np.isfinite(yd)
            if int(mask.sum()) < 3:
                continue
            if float(np.ptp(xd[mask])) <= 0.0:
                continue
            trajs.append((ln, xd[mask], yd[mask]))
        if len(trajs) >= 5:
            lws = [float(ln.get_linewidth()) for ln, _, _ in trajs]
            if max(lws) > focal_lw_cap:
                raise AssertionError(
                    f"Axis #{idx} has {len(trajs)} curves with max lw={max(lws):.2f} pt (> {focal_lw_cap:.2f} pt) "
                    "— thin multi-curve plots to <=1.05 pt baselines and <=1.40 pt focal series."
                )
            n_thick = sum(w > baseline_lw_cap for w in lws)
            if n_thick > max_thick_curves:
                raise AssertionError(
                    f"Axis #{idx} has {n_thick} thick curves (lw > {baseline_lw_cap:.2f} pt) among {len(trajs)} series "
                    f"(max {max_thick_curves} allowed) — causes muddy overlapping line bundles."
                )
        if ax.get_yscale() == "linear" and len(trajs) >= 4:
            ylo, yhi = min(ax.get_ylim()), max(ax.get_ylim())
            yspan = max(yhi - ylo, 1e-12)
            has_tall_spike = any((float(np.max(yd)) - ylo) / yspan > 0.48 for _, _, yd in trajs)
            if has_tall_spike:
                n_bottom_pancake = sum(
                    float(np.mean((yd - ylo) / yspan <= linear_pancake_band)) >= 0.75
                    for _, _, yd in trajs
                )
                if n_bottom_pancake >= linear_pancake_min_curves:
                    raise AssertionError(
                        f"Axis #{idx} crushes {n_bottom_pancake} trajectories into the bottom {linear_pancake_band:.0%} "
                        "of a linear y-axis due to outlier spikes — switch y-axis to log/symlog scale or add an inset."
                    )


def assert_no_text_overlaps(
    fig: plt.Figure,
    *,
    tol_px: float = 0.5,
    max_legend_area_ratio: float = 0.28,
    min_pill_gap_pt: float = 3.8,
) -> None:
    """Assert zero text-text / text-legend / text-pill collisions and flag bloated in-plot legend footprints."""
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_text().strip():
        raise AssertionError("Remove fig.suptitle() banner — move takeaway to LaTeX \\caption.")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    pill_gap_px = min_pill_gap_pt * px_per_pt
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
                    f"Axis #{idx} legend occupies {ratio:.1%} of plot area (> {max_legend_area_ratio:.0%}) "
                    "— shrink legend font/padding or move to shared top legend."
                )
        pill_patches = [p for p in ax.patches if getattr(p, "_pfk_is_pill", False) and p.get_visible()]
        pill_bbs = [(p, p.get_window_extent(rend)) for p in pill_patches]
        tboxes = [
            (t, t.get_text().strip().replace("\n", " ")[:40], t.get_window_extent(rend))
            for t in ax.texts
            if t.get_visible() and t.get_text().strip()
        ]
        for i in range(len(tboxes)):
            ti, li, b = tboxes[i]
            if leg_bb is not None:
                if (b.x0 + tol_px < leg_bb.x1 and leg_bb.x0 + tol_px < b.x1
                        and b.y0 + tol_px < leg_bb.y1 and leg_bb.y0 + tol_px < b.y1):
                    collisions.append((idx, li, "<legend>"))
            for pp, pbb in pill_bbs:
                if getattr(ti, "_pfk_inside_pill", None) is pp:
                    continue
                if (b.y0 + tol_px < pbb.y1 and pbb.y0 + tol_px < b.y1):
                    if (b.x0 - pill_gap_px < pbb.x1 and pbb.x0 - pill_gap_px < b.x1):
                        collisions.append((idx, li, "<mini-pill>"))
            for j in range(i + 1, len(tboxes)):
                _, lj, b2 = tboxes[j]
                if (b.x0 + tol_px < b2.x1 and b2.x0 + tol_px < b.x1
                        and b.y0 + tol_px < b2.y1 and b2.y0 + tol_px < b.y1):
                    collisions.append((idx, li, lj))
    if collisions:
        raise AssertionError(f"Text/pill/legend collisions detected: {collisions}")


def verify_pdf_type42_fonts(pdf_paths: Iterable[str | Path], *, ban_dejavu: bool = True) -> dict[str, list[str]]:
    """Inspect raw PDF `/BaseFont` names without external `pdffonts` CLI dependency."""
    report: dict[str, list[str]] = {}
    for p in pdf_paths:
        path = Path(p)
        b = path.read_bytes()
        if b"/Subtype /Type3" in b or b"/Subtype/Type3" in b:
            raise AssertionError(f"Type 3 bitmap font detected in {path} (ensure pdf.fonttype=42)!")
        fonts = sorted({m.decode("latin1").split("+")[-1] for m in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_]+)", b)})
        if ban_dejavu and any("DejaVu" in f for f in fonts):
            raise AssertionError(f"Banned DejaVu fallback font embedded in {path}: {fonts}")
        report[path.name] = fonts
    return report


def save_pub_figure(
    fig: plt.Figure,
    pdf_path: str | Path,
    *,
    png_path: str | Path | None = None,
    dpi: int = 350,
    check_overlaps: bool = True,
    check_congestion: bool = True,
    max_legend_area_ratio: float = 0.28,
) -> dict[str, list[str]]:
    """Run zero-overlap + pill-clearance + curve-congestion checks, save vector PDF (+ 350 DPI PNG), and verify Type 42 fonts."""
    if check_overlaps:
        assert_no_text_overlaps(fig, max_legend_area_ratio=max_legend_area_ratio)
    if check_congestion:
        audit_axes_congestion(fig)
    out_pdf = Path(pdf_path)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, facecolor="white")
    if png_path is not None:
        out_png = Path(png_path)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=dpi, facecolor="white")
    plt.close(fig)
    return verify_pdf_type42_fonts([out_pdf])
