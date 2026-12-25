#!/usr/bin/env python3
"""Unified Three-Boundary Mechanism Schematic (Fig. 1).

Renders `fig_mechanism_schematic.{pdf,png}` (exact 1:1 two-column
width 6.75 x 2.88 in, isotropic 1 du == 18.0 pt) with pure static Type 42
InterPlot typography and six programmatic overlap/stroke/font audit gates.
"""

from __future__ import annotations

import glob
import math
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Bbox
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FIG_DIR = os.path.join(SCRIPT_DIR, "figs")
FIG_BASE_DIR = os.environ.get("INCOHERE_FIG_DIR", os.environ.get("HADASMOOTH_FIG_DIR", DEFAULT_FIG_DIR))
PDF_DIR = os.environ.get("INCOHERE_PDF_DIR", os.environ.get("HADASMOOTH_PDF_DIR", FIG_BASE_DIR))
PNG_DIR = os.environ.get("INCOHERE_PNG_DIR", os.environ.get("HADASMOOTH_PNG_DIR", FIG_BASE_DIR))
STEM = "fig_mechanism_schematic"

# Semantic Palette (High-Contrast Ink & Colorblind-Safe Lanes)
BLACK = "#111111"
DARK = "#27272A"
SLATE = "#64748B"
MUTED = "#94A3B8"
DIVIDER = "#E2E8F0"
SIG_INK = "#334155"
ROUTER_EDGE = "#475569"

COBALT = "#1D5FD6"
COBALT_HI = "#2563EB"
COBALT_SOFT = "#EFF6FF"
COBALT_LANE = "#F6F9FF"
COBALT_EDGE = "#93C5FD"
BADGE_BLUE = "#DBEAFE"

TEAL = "#0F766E"
TEAL_EDGE = "#0D9488"
TEAL_LANE = "#F2FBF9"
TEAL_CELL = "#CCFBF1"
TEAL_ROW_HI = "#99F6E4"

AMBER = "#D97706"
AMBER_DARK = "#B45309"
AMBER_SOFT = "#FFFBEB"

CRIMSON = "#DC2626"
CRIMSON_DARK = "#B91C1C"
CRIMSON_SOFT = "#FEF2F2"

TRUNK_FILL = "#F8FAFC"
TRUNK_DIV = "#CBD5E1"
ROUTER_LANE = "#FAFAFA"
WHITE = "#FFFFFF"


def register_interplot() -> str:
    """Register pure-static InterPlot TTFs from standard lab locations."""
    env_dir = os.environ.get(
        "INCOHERE_FONT_DIR",
        os.environ.get("HADASMOOTH_FONT_DIR", os.environ.get("LAB_FONTS_DIR", "")),
    ).strip()
    raw_dirs = (
        env_dir,
        os.path.join(env_dir, "inter-plot") if env_dir else "",
        os.path.join(SCRIPT_DIR, "fonts"),
        os.path.expanduser("~/.fonts/inter-plot"),
    )
    seen: set[str] = set()
    for d in raw_dirs:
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
        "InterPlot TTFs not found in INCOHERE_FONT_DIR, HADASMOOTH_FONT_DIR, LAB_FONTS_DIR, ./fonts, or ~/.fonts/inter-plot"
    )


def apply_style() -> str:
    """Configure unhinted Type 42 InterPlot typography and upright custom mathtext."""
    fn = register_interplot()
    matplotlib.rcParams.update({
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
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
    })
    return fn


def pt_to_data_scale(ax: plt.Axes) -> tuple[float, float]:
    """Return (data_units_per_pt_x, data_units_per_pt_y) on linear axes."""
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
    facecolor: str = WHITE,
    edgecolor: str = SLATE,
    linewidth: float = 1.2,
    linestyle: str | tuple = "-",
    zorder: float = 2.0,
) -> PathPatch:
    """Exact-bounds cubic-Bezier rounded rectangle (zero pad inflation)."""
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
    patch = PathPatch(
        MplPath(verts, codes),
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        joinstyle="round",
        capstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def physical_circle(
    ax: plt.Axes,
    x: float,
    y: float,
    *,
    radius_pt: float = 1.75,
    facecolor: str = WHITE,
    edgecolor: str = WHITE,
    lw: float = 0.80,
    zorder: float = 6.0,
) -> Polygon:
    """Draw a true isotropic physical-point circle."""
    px_per_pt = ax.figure.dpi / 72.0
    c_px = np.asarray(ax.transData.transform((x, y)), dtype=float)
    angles = np.linspace(0.0, 2.0 * np.pi, 49)[:-1]
    ring_px = c_px[None, :] + (radius_pt * px_per_pt) * np.column_stack(
        [np.cos(angles), np.sin(angles)]
    )
    ring_data = ax.transData.inverted().transform(ring_px)
    poly = Polygon(
        ring_data,
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(poly)
    return poly


def uno_span_bar(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    *,
    color: str = TEAL,
    lw: float = 1.05,
    zorder: float = 3.5,
) -> None:
    """Horizontal summary span bar with crisp square end-stops."""
    sx, sy = pt_to_data_scale(ax)
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)
    sq_w, sq_h = 1.9 * sx, 1.9 * sy
    for xc in (x0, x1):
        ax.add_patch(
            Rectangle(
                (xc - sq_w, y - sq_h),
                2.0 * sq_w,
                2.0 * sq_h,
                facecolor=color,
                edgecolor="none",
                zorder=zorder + 0.5,
            )
        )


def keynote_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str,
    lw: float = 1.25,
    head_len_pt: float = 4.1,
    head_w_pt: float = 4.5,
    ls: str | tuple = "-",
    zorder: float = 4.0,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Display-space isotropic Keynote arrow; returns shaft segments for collision audits."""
    px_per_pt = ax.figure.dpi / 72.0
    p0_px = np.asarray(ax.transData.transform((x0, y0)), dtype=float)
    p1_px = np.asarray(ax.transData.transform((x1, y1)), dtype=float)
    d_pt = (p1_px - p0_px) / px_per_pt
    dist_pt = float(np.hypot(d_pt[0], d_pt[1]))
    if dist_pt < 1e-6:
        return []
    u = d_pt / dist_pt
    n = np.array([-u[1], u[0]])
    hl = min(head_len_pt, dist_pt * 0.55)
    hw = head_w_pt * (hl / max(head_len_pt, 1e-6))

    inv = ax.transData.inverted().transform
    shaft_end_px = p1_px - (hl * 0.78 * px_per_pt) * u
    ts = np.linspace(0.0, 1.0, 24)[:, None]
    seg_data = inv(p0_px * (1.0 - ts) + shaft_end_px * ts)
    ax.plot(
        seg_data[:, 0],
        seg_data[:, 1],
        color=color,
        linewidth=lw,
        linestyle=ls,
        solid_capstyle="round",
        zorder=zorder,
    )

    base_px = p1_px - (hl * px_per_pt) * u
    pl_px = base_px + (hw * 0.5 * px_per_pt) * n
    pr_px = base_px - (hw * 0.5 * px_per_pt) * n
    tri_data = inv(np.vstack([p1_px, pl_px, pr_px]))
    ax.add_patch(
        Polygon(
            tri_data,
            closed=True,
            facecolor=color,
            edgecolor=color,
            linewidth=0.4,
            joinstyle="round",
            zorder=zorder + 0.1,
        )
    )
    return [((x0, y0), (x1, y1))]


def keynote_elbow_arrow(
    ax: plt.Axes,
    pts: Sequence[tuple[float, float]],
    *,
    r_pt: float = 4.2,
    color: str,
    lw: float = 1.20,
    head_len_pt: float = 4.2,
    head_w_pt: float = 4.6,
    ls: str | tuple = "-",
    zorder: float = 4.0,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Smooth rounded-elbow orthogonal arrow; returns polyline segments for collision audits."""
    sx, sy = pt_to_data_scale(ax)
    p_prev, p_end = pts[-2], pts[-1]
    dx_pt = (p_end[0] - p_prev[0]) / sx
    dy_pt = (p_end[1] - p_prev[1]) / sy
    dist_pt = float(np.hypot(dx_pt, dy_pt))
    if dist_pt < 1e-6:
        return []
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

    ax.add_patch(
        PathPatch(
            MplPath(verts, codes),
            facecolor="none",
            edgecolor=color,
            linewidth=lw,
            linestyle=ls,
            capstyle="round",
            joinstyle="round",
            zorder=zorder,
        )
    )
    base_cx = p_end[0] - hl * ux * sx
    base_cy = p_end[1] - hl * uy * sy
    p_l = (base_cx + (hw * 0.5) * nx * sx, base_cy + (hw * 0.5) * ny * sy)
    p_r = (base_cx - (hw * 0.5) * nx * sx, base_cy - (hw * 0.5) * ny * sy)
    ax.add_patch(
        Polygon(
            [p_end, p_l, p_r],
            closed=True,
            facecolor=color,
            edgecolor=color,
            linewidth=0.4,
            joinstyle="round",
            zorder=zorder + 0.1,
        )
    )
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def draw_stage_header(
    ax: plt.Axes,
    parent_id: str,
    x: float,
    w: float,
    y_mid: float,
    title: str,
    title_col: str,
    title_fs: float,
    pill_txt: str,
    pill_col: str,
    pill_fs: float,
    pill_h_mult: float,
    margin_x: float,
    *,
    pill_padx_pt: float = 2.6,
    r_pt: float = 2.6,
    min_gap_pt: float = 4.8,
    zorder: float = 5.0,
) -> tuple[plt.Text, plt.Text, PathPatch, float]:
    """Draw left header title + right physical-point mini-pill with gap verification."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    sx, sy = pt_to_data_scale(ax)
    px_to_pt = 72.0 / fig.dpi

    t_title = ax.text(
        x + margin_x,
        y_mid,
        title,
        ha="left",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=title_col,
        zorder=zorder,
    )
    t_pill = ax.text(
        x + w - margin_x,
        y_mid,
        pill_txt,
        ha="center",
        va="center",
        fontsize=pill_fs,
        fontweight="bold",
        color=WHITE,
        zorder=zorder + 0.3,
    )
    fig.canvas.draw()
    pw_pt = (t_pill.get_window_extent(rend).width * px_to_pt) + 2.0 * pill_padx_pt
    ph_pt = pill_fs * pill_h_mult
    pw = pw_pt * sx
    ph = ph_pt * sy
    px0 = x + w - margin_x - pw
    pill_patch = rrect(
        ax,
        px0,
        y_mid - ph / 2.0,
        pw,
        ph,
        r_pt=r_pt,
        facecolor=pill_col,
        edgecolor="none",
        linewidth=0.0,
        zorder=zorder + 0.1,
    )
    t_pill.set_position((px0 + pw / 2.0, y_mid))
    fig.canvas.draw()

    title_bb = t_title.get_window_extent(rend)
    pill_bb = pill_patch.get_window_extent(rend)
    gap_pt = (pill_bb.x0 - title_bb.x1) * px_to_pt
    if gap_pt < min_gap_pt:
        raise AssertionError(
            f"Header '{parent_id}' grazes pill '{pill_txt}': {gap_pt:.2f} pt < {min_gap_pt:.1f} pt"
        )
    return t_title, t_pill, pill_patch, gap_pt


def _rect_overlaps(a: Bbox, b: Bbox, tol: float = 0.0) -> bool:
    return (
        a.x0 + tol < b.x1
        and b.x0 + tol < a.x1
        and a.y0 + tol < b.y1
        and b.y0 + tol < a.y1
    )


def _segment_intersects_bbox(
    p0: tuple[float, float],
    p1: tuple[float, float],
    bb: Bbox,
    pad: float = 0.0,
) -> bool:
    """Liang-Barsky segment-vs-AABB intersection check in display pixels."""
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    xmin, ymin = bb.x0 - pad, bb.y0 - pad
    xmax, ymax = bb.x1 + pad, bb.y1 + pad

    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def run_six_gate_audit(
    fig: plt.Figure,
    ax: plt.Axes,
    *,
    cards: dict[str, tuple[float, float, float, float, bool]],
    child_texts: list[tuple[plt.Text, str]],
    pill_records: list[tuple[str, plt.Text, PathPatch, float]],
    bars_and_cells: list[Rectangle],
    rail_segments: list[tuple[tuple[float, float], tuple[float, float]]],
    min_canvas_px: float = 2.0,
    min_child_px: float = 1.25,
    min_leaf_gap_px: float = 2.0,
    min_pill_gap_pt: float = 4.8,
    max_pill_h_ratio: float = 0.28,
    tol_px: float = 0.0,
) -> dict[str, object]:
    """Run all 6 programmatic overlap, containment, clearance, and proportion checks."""
    # Gate 1: Zero suptitle and zero canvas clipping (>= 2.0 px from all 4 edges)
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_text().strip():
        raise AssertionError("Gate 1 failed: fig.suptitle() is forbidden.")

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fig_bb = fig.bbox
    px_per_pt = fig.dpi / 72.0
    px_to_pt = 72.0 / fig.dpi

    def data_box_to_px(rect: tuple[float, float, float, float]) -> Bbox:
        x, y, w, h = rect
        p0 = ax.transData.transform((x, y))
        p1 = ax.transData.transform((x + w, y + h))
        return Bbox.from_extents(p0[0], p0[1], p1[0], p1[1])

    sx, sy = pt_to_data_scale(ax)
    if abs(sx - 1.0 / 18.0) > 1e-9 or abs(sy - 1.0 / 18.0) > 1e-9:
        raise AssertionError(f"Isotropic scale check failed: sx={sx}, sy={sy} (expected 1/18)")

    card_px = {cid: data_box_to_px((x, y, w, h)) for cid, (x, y, w, h, _) in cards.items()}
    for cid, bb in card_px.items():
        if (
            bb.x0 - fig_bb.x0 < min_canvas_px
            or bb.y0 - fig_bb.y0 < min_canvas_px
            or fig_bb.x1 - bb.x1 < min_canvas_px
            or fig_bb.y1 - bb.y1 < min_canvas_px
        ):
            raise AssertionError(f"Gate 1 failed: card '{cid}' clips canvas edge.")

    all_texts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
    text_bbs = [(t, t.get_window_extent(rend)) for t in all_texts]
    for t, bb in text_bbs:
        if (
            bb.x0 - fig_bb.x0 < min_canvas_px
            or bb.y0 - fig_bb.y0 < min_canvas_px
            or fig_bb.x1 - bb.x1 < min_canvas_px
            or fig_bb.y1 - bb.y1 < min_canvas_px
        ):
            raise AssertionError(f"Gate 1 failed: text '{t.get_text()}' clips canvas edge.")

    # Gate 2: Zero text-text overlaps + pill clearance (>= 4.8 pt) + pill height <= 28%
    for i in range(len(text_bbs)):
        ti, bi = text_bbs[i]
        for j in range(i + 1, len(text_bbs)):
            tj, bj = text_bbs[j]
            if _rect_overlaps(bi, bj, tol=tol_px):
                raise AssertionError(
                    f"Gate 2 failed: text overlap '{ti.get_text()}' vs '{tj.get_text()}'"
                )

    pill_gap_px = min_pill_gap_pt * px_per_pt
    pill_h_ratios: dict[str, float] = {}
    pill_gaps_pt: dict[str, float] = {}
    for parent_id, t_pill, p_patch, gap_pt in pill_records:
        pbb = p_patch.get_window_extent(rend)
        parent_bb = card_px[parent_id]
        ratio = pbb.height / max(parent_bb.height, 1e-9)
        pill_h_ratios[parent_id] = ratio
        pill_gaps_pt[parent_id] = gap_pt
        if ratio > max_pill_h_ratio:
            raise AssertionError(
                f"Gate 2 failed: pill on '{parent_id}' height ratio {ratio:.3f} > {max_pill_h_ratio:.2f}"
            )
        if gap_pt < min_pill_gap_pt:
            raise AssertionError(
                f"Gate 2 failed: pill on '{parent_id}' gap {gap_pt:.2f} pt < {min_pill_gap_pt:.1f} pt"
            )
        for t, tbb in text_bbs:
            if t is t_pill:
                continue
            if tbb.y0 + tol_px < pbb.y1 and pbb.y0 + tol_px < tbb.y1:
                if tbb.x0 - pill_gap_px < pbb.x1 and pbb.x0 - pill_gap_px < tbb.x1:
                    raise AssertionError(
                        f"Gate 2 failed: text '{t.get_text()}' violates pill clearance on '{parent_id}'"
                    )

    # Gate 3: 100% of direct child texts inside assigned parent box (>= min_child_px padding)
    min_child_pad = float("inf")
    for t, parent_id in child_texts:
        tbb = t.get_window_extent(rend)
        pbb = card_px[parent_id]
        pad_l = tbb.x0 - pbb.x0
        pad_r = pbb.x1 - tbb.x1
        pad_b = tbb.y0 - pbb.y0
        pad_t = pbb.y1 - tbb.y1
        pad_min = float(min(pad_l, pad_r, pad_b, pad_t))
        min_child_pad = min(min_child_pad, pad_min)
        if pad_min < min_child_px:
            raise AssertionError(
                f"Gate 3 failed: text '{t.get_text()}' in '{parent_id}' padding "
                f"(l={pad_l:.2f}, r={pad_r:.2f}, b={pad_b:.2f}, t={pad_t:.2f}) < {min_child_px:.2f} px"
            )

    # Gate 4: Zero leaf-box collisions (>= 2.0 px gap)
    leaf_ids = [cid for cid, (_, _, _, _, is_container) in cards.items() if not is_container]
    for i in range(len(leaf_ids)):
        id_a = leaf_ids[i]
        ba = card_px[id_a]
        ba_exp = Bbox.from_extents(
            ba.x0 - min_leaf_gap_px * 0.5,
            ba.y0 - min_leaf_gap_px * 0.5,
            ba.x1 + min_leaf_gap_px * 0.5,
            ba.y1 + min_leaf_gap_px * 0.5,
        )
        for j in range(i + 1, len(leaf_ids)):
            id_b = leaf_ids[j]
            bb = card_px[id_b]
            bb_exp = Bbox.from_extents(
                bb.x0 - min_leaf_gap_px * 0.5,
                bb.y0 - min_leaf_gap_px * 0.5,
                bb.x1 + min_leaf_gap_px * 0.5,
                bb.y1 + min_leaf_gap_px * 0.5,
            )
            if _rect_overlaps(ba_exp, bb_exp, tol=0.0):
                raise AssertionError(
                    f"Gate 4 failed: leaf boxes '{id_a}' and '{id_b}' violate {min_leaf_gap_px:.1f} px gap"
                )

    # Gate 5: Zero text-bar/cell collisions
    bar_bbs = [rect.get_window_extent(rend) for rect in bars_and_cells]
    for t, tbb in text_bbs:
        for b_idx, bbb in enumerate(bar_bbs):
            if _rect_overlaps(tbb, bbb, tol=tol_px):
                raise AssertionError(
                    f"Gate 5 failed: text '{t.get_text()}' overlaps bar/cell #{b_idx}"
                )

    # Gate 6: Zero text-rail segment intersections (25/25 segments)
    seg_px = [
        (
            tuple(ax.transData.transform(p0)),
            tuple(ax.transData.transform(p1)),
        )
        for p0, p1 in rail_segments
    ]
    for t, tbb in text_bbs:
        for s_idx, (sp0, sp1) in enumerate(seg_px):
            if _segment_intersects_bbox(sp0, sp1, tbb, pad=0.0):
                raise AssertionError(
                    f"Gate 6 failed: text '{t.get_text()}' intersects rail segment #{s_idx}"
                )

    return {
        "n_texts": len(text_bbs),
        "n_cards": len(cards),
        "n_pills": len(pill_records),
        "n_bars_cells": len(bars_and_cells),
        "n_rail_segments": len(rail_segments),
        "min_pill_gap_pt": round(float(min(pill_gaps_pt.values())), 2),
        "max_pill_h_ratio": round(float(max(pill_h_ratios.values())), 3),
        "min_child_pad_px_100dpi": round(min_child_pad, 2),
        "px_to_pt": round(float(px_to_pt), 4),
    }


def verify_pdf_type42_fonts(
    pdf_paths: Iterable[str | Path],
    *,
    expected_fonts: Sequence[str] = ("InterPlot-Bold", "InterPlot-Regular"),
) -> dict[str, list[str]]:
    """Verify raw PDF contains only expected pure-static Type 42 InterPlot fonts."""
    report: dict[str, list[str]] = {}
    expected = sorted(expected_fonts)
    for p in pdf_paths:
        path = Path(p)
        raw = path.read_bytes()
        if b"/Subtype /Type3" in raw or b"/Subtype/Type3" in raw:
            raise AssertionError(f"Type 3 bitmap font detected in {path}!")
        fonts = sorted({
            m.decode("latin1").split("+")[-1]
            for m in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_]+)", raw)
        })
        if fonts != expected:
            raise AssertionError(
                f"Unexpected embedded PDF fonts in {path}: got {fonts}, expected {expected}"
            )
        report[path.name] = fonts
    return report


def _atomic_savefig(fig: plt.Figure, out_path: Path, **savefig_kw) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.stem}_", suffix=out_path.suffix, dir=out_path.parent)
    os.close(fd)
    try:
        fig.savefig(tmp_name, **savefig_kw)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def build_figure() -> tuple[plt.Figure, dict[str, object]]:
    apply_style()

    fig = plt.figure(figsize=(6.75, 2.88), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 27.0)
    ax.set_ylim(0.0, 11.52)
    ax.axis("off")

    # Table A: All 23 rounded cards, formula chips, and physical-point operator badges
    card_specs: list[tuple[str, float, float, float, float, float, str, str, float, float, bool]] = [
        ("L.outer", 0.18, 0.20, 5.88, 11.12, 7.5, TRUNK_FILL, SLATE, 1.45, 1.0, True),
        ("L.bars", 0.42, 5.02, 5.40, 4.34, 5.8, WHITE, TRUNK_DIV, 1.10, 2.0, False),
        ("L.grad", 0.42, 0.44, 5.40, 4.38, 5.8, WHITE, MUTED, 1.15, 2.0, True),
        ("L.termA", 0.64, 0.70, 4.96, 2.08, 4.5, CRIMSON_SOFT, CRIMSON, 1.15, 3.0, False),
        ("A.lane", 6.66, 7.78, 14.14, 3.54, 7.2, COBALT_LANE, COBALT_EDGE, 1.30, 1.0, True),
        ("A.opH", 7.64, 9.34, 0.88, 0.88, 3.4, BADGE_BLUE, COBALT, 1.45, 3.0, False),
        ("A.hbasis", 9.24, 8.90, 4.92, 1.76, 5.4, WHITE, COBALT, 1.35, 2.5, False),
        ("A.head", 14.88, 8.90, 5.66, 1.76, 5.4, WHITE, COBALT, 1.35, 2.5, False),
        ("A.opHT", 12.84, 7.96, 0.72, 0.72, 3.0, BADGE_BLUE, COBALT, 1.35, 3.0, False),
        ("B.lane", 6.66, 3.99, 14.14, 3.54, 7.2, ROUTER_LANE, MUTED, 1.25, 1.0, True),
        ("B.opMu", 7.44, 5.12, 0.88, 0.88, 3.4, BADGE_BLUE, COBALT, 1.45, 3.0, False),
        ("B.router", 9.00, 4.86, 2.38, 1.40, 5.2, WHITE, ROUTER_EDGE, 1.35, 2.5, False),
        ("B.softmax", 12.26, 5.76, 8.28, 1.12, 4.8, COBALT_SOFT, COBALT, 1.25, 2.5, False),
        ("B.sigmoid", 12.26, 4.10, 8.28, 1.54, 4.8, AMBER_SOFT, AMBER, 1.25, 2.5, False),
        ("C.lane", 6.66, 0.20, 14.14, 3.54, 7.2, TEAL_LANE, TEAL_EDGE, 1.25, 1.0, True),
        ("C.nope", 10.16, 1.76, 10.38, 1.28, 4.8, WHITE, TEAL, 1.30, 2.5, False),
        ("C.rope", 10.16, 0.34, 10.38, 1.28, 4.8, AMBER_SOFT, AMBER, 1.25, 2.5, False),
        ("R.head", 21.54, 7.78, 5.28, 3.54, 7.2, COBALT_SOFT, COBALT, 1.40, 1.5, True),
        ("R.head_chip", 21.80, 9.48, 4.76, 0.88, 4.2, WHITE, COBALT_EDGE, 1.00, 2.5, False),
        ("R.router", 21.54, 3.99, 5.28, 3.54, 7.2, COBALT_SOFT, COBALT, 1.40, 1.5, True),
        ("R.router_chip", 21.80, 5.82, 4.76, 0.84, 4.2, WHITE, COBALT_EDGE, 1.00, 2.5, False),
        ("R.attn", 21.54, 0.20, 5.28, 3.54, 7.2, TEAL_LANE, TEAL, 1.35, 1.5, True),
        ("R.attn_chip", 21.80, 1.98, 4.76, 0.84, 4.2, WHITE, TEAL_ROW_HI, 1.00, 2.5, False),
    ]
    cards: dict[str, tuple[float, float, float, float, bool]] = {}
    for cid, x, y, w, h, r_pt, fc, ec, lw, z, is_container in card_specs:
        rrect(ax, x, y, w, h, r_pt=r_pt, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        cards[cid] = (x, y, w, h, is_container)

    # Table B: All 9 stage/card headers with right-aligned mini-pills
    child_texts: list[tuple[plt.Text, str]] = []
    pill_records: list[tuple[str, plt.Text, PathPatch, float]] = []

    header_specs = [
        ("L.outer", 0.18, 5.88, 10.92, "Residual Trunk", BLACK, 7.20, "Muon", ROUTER_EDGE, 5.30, 1.30, 0.26),
        ("A.lane", 6.66, 14.14, 10.94, "(a) Output Softmax \u2014 LM Head W (V \u00d7 d)", COBALT, 7.05, "Shift-invariant: 1$^\\top$\u03b4$_t$ = 0", COBALT, 5.20, 1.42, 0.28),
        ("B.lane", 6.66, 14.14, 7.15, "(b) MoE Router W$_r$ (E \u00d7 d)", BLACK, 7.05, "\u2016H\u03bc\u2016$_2$ = \u2016\u03bc\u2016$_2$ \u2192 Input Centering", SIG_INK, 5.15, 1.45, 0.28),
        ("C.lane", 6.66, 14.14, 3.38, "(c) Causal Attention \u2014 z$_{t,s}$ = q$_t^\\top$k$_s$ / \u221ad$_h$", TEAL, 7.05, "Row sum \u2211$_{s \u2264 t}$ \u03b3$_{t,s}$ = 0", TEAL, 5.15, 1.45, 0.28),
        ("C.nope", 10.16, 10.38, 2.65, "Unrotated Key (W$_K^{\\mathbf{NoPE}}$ / MLA W$_{\\mathbf{UK}}$)", TEAL, 5.85, "Exact Self-Decoupling", TEAL, 4.70, 1.26, 0.22),
        ("C.rope", 10.16, 10.38, 1.23, "RoPE Key (W$_K^{\\mathbf{RoPE}}$, W$_{\\mathbf{KR}}$) & Query / Value", AMBER_DARK, 5.85, "Symmetry Broken", AMBER_DARK, 4.70, 1.26, 0.22),
        ("R.head", 21.54, 5.28, 10.90, "Folded Head", COBALT, 6.75, "0 ops", COBALT, 5.15, 1.32, 0.24),
        ("R.router", 21.54, 5.28, 7.12, "Folded Bias", COBALT, 6.75, "0 ops", COBALT, 5.15, 1.32, 0.24),
        ("R.attn", 21.54, 5.28, 3.38, "Unmodified Graph", TEAL, 6.35, "0 ops", TEAL, 5.10, 1.32, 0.22),
    ]
    for pid, x, w, y_mid, title, t_col, t_fs, p_txt, p_col, p_fs, p_mult, mx in header_specs:
        t_title, t_pill, p_patch, gap_pt = draw_stage_header(
            ax, pid, x, w, y_mid, title, t_col, t_fs, p_txt, p_col, p_fs, p_mult, mx,
            pill_padx_pt=2.6, r_pt=2.6, min_gap_pt=4.8, zorder=5.0,
        )
        child_texts.append((t_title, pid))
        child_texts.append((t_pill, pid))
        pill_records.append((pid, t_pill, p_patch, gap_pt))

    # Table E: Micro-visuals (track all 47 bars & mask cells for Gate 5)
    bars_and_cells: list[Rectangle] = []

    # 1. Left L.bars micro-spectra
    ax.plot([3.12, 3.12], [5.34, 8.62], color=DIVIDER, lw=0.75, zorder=2.6)
    y_base_l, max_h_l = 5.96, 1.88
    step_l = 2.08 / 7.0
    bw_l = 0.64 * step_l
    ax.plot([0.68, 2.88], [y_base_l, y_base_l], color=DARK, lw=0.75, zorder=3.0)
    ax.plot([3.36, 5.56], [y_base_l, y_base_l], color=DARK, lw=0.75, zorder=3.0)
    h_coupled = [0.14, 0.18, 0.13, 0.96, 0.16, 0.19, 0.14]
    h_decoupled = [0.24, 0.26, 0.23, 0.25, 0.24, 0.26, 0.23]
    bx3_right = 0.0
    for i, hv in enumerate(h_coupled):
        bx = 0.74 + i * step_l + 0.5 * (step_l - bw_l)
        col = CRIMSON if i == 3 else MUTED
        rect = Rectangle((bx, y_base_l), bw_l, hv * max_h_l, facecolor=col, edgecolor="none", zorder=2.8)
        ax.add_patch(rect)
        bars_and_cells.append(rect)
        if i == 3:
            bx3_right = bx + bw_l
    for i, hv in enumerate(h_decoupled):
        bx = 3.42 + i * step_l + 0.5 * (step_l - bw_l)
        rect = Rectangle((bx, y_base_l), bw_l, hv * max_h_l, facecolor=COBALT_HI, edgecolor="none", zorder=2.8)
        ax.add_patch(rect)
        bars_and_cells.append(rect)

    # 2. Lane (a) A.hbasis spectrum & A.head bipolar bars
    y_base_a, max_h_a = 9.40, 0.52
    step_a = (13.76 - 9.64) / 9.0
    bw_a = 0.62 * step_a
    ax.plot([9.58, 13.82], [y_base_a, y_base_a], color=DARK, lw=0.70, zorder=3.0)
    h_basis = [0.16, 0.20, 0.15, 0.19, 0.96, 0.18, 0.21, 0.15, 0.17]
    bx4_right = 0.0
    for i, hv in enumerate(h_basis):
        bx = 9.64 + i * step_a + 0.5 * (step_a - bw_a)
        col = COBALT_HI if i == 4 else MUTED
        rect = Rectangle((bx, y_base_a), bw_a, hv * max_h_a, facecolor=col, edgecolor="none", zorder=3.1)
        ax.add_patch(rect)
        bars_and_cells.append(rect)
        if i == 4:
            bx4_right = bx + bw_a

    ax.plot([17.71, 17.71], [9.46, 10.02], color=SLATE, lw=0.75, ls=(0, (1.8, 1.5)), zorder=3.0)
    pos_bar = Rectangle((17.77, 9.79), 1.58, 0.17, facecolor=TEAL, edgecolor="none", zorder=3.2)
    neg_bar = Rectangle((16.07, 9.52), 1.58, 0.17, facecolor=AMBER, edgecolor="none", zorder=3.2)
    ax.add_patch(pos_bar)
    ax.add_patch(neg_bar)
    bars_and_cells.extend([pos_bar, neg_bar])

    # 3. Lane (b) B.softmax balanced bars & B.sigmoid curve
    y_base_sm, max_h_sm = 5.94, 0.50
    step_sm = (20.26 - 18.28) / 6.0
    bw_sm = 0.64 * step_sm
    ax.plot([18.22, 20.32], [y_base_sm, y_base_sm], color=DARK, lw=0.70, zorder=3.0)
    for i, hv in enumerate([0.84, 0.90, 0.82, 0.88, 0.86, 0.87]):
        bx = 18.28 + i * step_sm + 0.5 * (step_sm - bw_sm)
        rect = Rectangle((bx, y_base_sm), bw_sm, hv * max_h_sm, facecolor=COBALT_HI, edgecolor="none", zorder=3.1)
        ax.add_patch(rect)
        bars_and_cells.append(rect)

    z_min, z_max = -5.4, 3.0
    sx0, sx1 = 16.44, 20.32
    y_sig_base, y_sig_h = 4.28, 1.12

    def sig_xy(zv: float) -> tuple[float, float]:
        xp = sx0 + (zv - z_min) / (z_max - z_min) * (sx1 - sx0)
        yp = y_sig_base + y_sig_h / (1.0 + math.exp(-zv))
        return xp, yp

    zs = np.linspace(z_min, z_max, 120)
    xs = sx0 + (zs - z_min) / (z_max - z_min) * (sx1 - sx0)
    ys = y_sig_base + y_sig_h / (1.0 + np.exp(-zs))
    ax.plot([sx0, sx1], [y_sig_base, y_sig_base], color=MUTED, lw=0.65, zorder=3.0)
    x_z0, y_half = sig_xy(0.0)
    x_anc, y_anc = sig_xy(-3.1)
    ax.plot([x_z0, x_z0], [y_sig_base, 5.46], color=SLATE, lw=0.65, ls=(0, (1.6, 1.5)), zorder=3.0)
    ax.plot([sx0, x_z0], [y_half, y_half], color=SLATE, lw=0.65, ls=(0, (1.6, 1.5)), zorder=3.0)
    ax.plot(xs, ys, color=SIG_INK, lw=1.25, solid_capstyle="round", zorder=3.5)
    physical_circle(ax, x_anc, y_anc, radius_pt=1.75, facecolor=TEAL, edgecolor=WHITE, lw=0.80, zorder=6.0)
    physical_circle(ax, x_z0, y_half, radius_pt=1.75, facecolor=AMBER, edgecolor=WHITE, lw=0.80, zorder=6.0)

    # 4. Lane (c) 4x4 lower-triangular causal mask matrix (no top colored bar)
    mx0, my0, cell = 7.74, 1.02, 0.40
    for r_idx in range(4):
        for c_idx in range(4):
            if c_idx <= r_idx and r_idx == 2:
                fc_cell = TEAL_ROW_HI
            elif c_idx <= r_idx:
                fc_cell = TEAL_CELL
            else:
                fc_cell = WHITE
            rect = Rectangle(
                (mx0 + c_idx * cell, my0 + (3 - r_idx) * cell),
                cell,
                cell,
                facecolor=fc_cell,
                edgecolor=MUTED,
                linewidth=0.45,
                zorder=3.2,
            )
            ax.add_patch(rect)
            bars_and_cells.append(rect)
    ax.add_patch(
        Rectangle((mx0, my0), 1.60, 1.60, facecolor="none", edgecolor=BLACK, linewidth=1.05, zorder=4.2)
    )
    sx_m, sy_m = pt_to_data_scale(ax)
    mask_frame_guard = Rectangle(
        (mx0 - 0.525 * sx_m, my0 - 0.525 * sy_m),
        1.60 + 1.05 * sx_m,
        1.60 + 1.05 * sy_m,
        facecolor="none",
        edgecolor="none",
        linewidth=0.0,
        zorder=0.0,
    )
    ax.add_patch(mask_frame_guard)
    bars_and_cells.append(mask_frame_guard)
    uno_span_bar(ax, 7.74, 9.34, 0.84, color=TEAL, lw=1.05, zorder=3.8)

    # Table D: All straight & elbow Keynote arrows (25 segments total)
    rail_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    # Lane (a)
    rail_segments += keynote_arrow(ax, 6.10, 9.78, 7.58, 9.78, color=COBALT, lw=1.30, head_len_pt=4.3, head_w_pt=4.7)
    rail_segments += keynote_arrow(ax, 8.58, 9.78, 9.18, 9.78, color=COBALT, lw=1.30, head_len_pt=3.8, head_w_pt=4.2)
    rail_segments += keynote_arrow(ax, 14.22, 9.78, 14.82, 9.78, color=COBALT, lw=1.30, head_len_pt=3.8, head_w_pt=4.2)
    rail_segments += keynote_elbow_arrow(
        ax, [(17.71, 8.84), (17.71, 8.32), (13.63, 8.32)],
        r_pt=4.2, color=COBALT, lw=1.20, head_len_pt=4.2, head_w_pt=4.6,
    )
    rail_segments += keynote_arrow(ax, 12.77, 8.32, 6.10, 8.32, color=COBALT, lw=1.20, head_len_pt=4.3, head_w_pt=4.7)
    # Lane (b)
    rail_segments += keynote_arrow(ax, 6.10, 5.56, 7.38, 5.56, color=COBALT, lw=1.30, head_len_pt=4.3, head_w_pt=4.7)
    rail_segments += keynote_arrow(ax, 8.38, 5.56, 8.94, 5.56, color=COBALT, lw=1.25, head_len_pt=3.8, head_w_pt=4.2)
    rail_segments += keynote_elbow_arrow(
        ax, [(11.44, 5.72), (11.80, 5.72), (11.80, 6.32), (12.20, 6.32)],
        r_pt=4.2, color=COBALT, lw=1.20, head_len_pt=4.1, head_w_pt=4.5,
    )
    rail_segments += keynote_elbow_arrow(
        ax, [(11.44, 5.40), (11.80, 5.40), (11.80, 4.85), (12.20, 4.85)],
        r_pt=4.2, color=AMBER_DARK, lw=1.20, head_len_pt=4.1, head_w_pt=4.5,
    )
    rail_segments += keynote_arrow(
        ax, x_anc + 0.19, y_anc + 0.08, x_z0 - 0.19, y_half - 0.07,
        color=AMBER_DARK, lw=1.05, head_len_pt=3.3, head_w_pt=3.7, zorder=4.8,
    )
    # Lane (c)
    rail_segments += keynote_arrow(ax, 6.10, 1.82, 7.36, 1.82, color=TEAL, lw=1.30, head_len_pt=4.3, head_w_pt=4.7)
    rail_segments += keynote_elbow_arrow(
        ax, [(9.44, 1.96), (9.76, 1.96), (9.76, 2.40), (10.10, 2.40)],
        r_pt=4.2, color=TEAL, lw=1.20, head_len_pt=4.1, head_w_pt=4.5,
    )
    rail_segments += keynote_elbow_arrow(
        ax, [(9.44, 1.66), (9.76, 1.66), (9.76, 0.98), (10.10, 0.98)],
        r_pt=4.2, color=AMBER_DARK, lw=1.20, head_len_pt=4.1, head_w_pt=4.5,
    )
    # Zone 3 deployment channel
    rail_segments += keynote_arrow(ax, 20.85, 9.55, 21.48, 9.55, color=COBALT, lw=1.35, head_len_pt=4.1, head_w_pt=4.5)
    rail_segments += keynote_arrow(ax, 20.85, 6.32, 21.48, 6.32, color=COBALT, lw=1.35, head_len_pt=4.1, head_w_pt=4.5)
    rail_segments += keynote_arrow(
        ax, 20.85, 2.40, 21.48, 2.40, color=TEAL, lw=1.30, ls=(0, (3.0, 2.0)), head_len_pt=4.1, head_w_pt=4.5
    )

    # Table C: All 56 body, badge, and micro-visual text elements (va="center")
    body_specs: list[tuple[str, float, float, str, float, str, str, str]] = [
        # Left zone
        ("L.outer", 3.12, 10.34, "center", 6.45, "bold", BLACK, r"$\mathbf{h}_t = \mathbf{\mu} + \tilde{\mathbf{h}}_t$"),
        ("L.outer", 3.12, 9.72, "center", 5.75, "normal", DARK, "Shared mean \u03bc = E[h$_t$] \u2260 0"),
        ("L.bars", 3.12, 9.00, "center", 6.20, "bold", BLACK, "Late-Layer Channel Energy"),
        ("L.bars", 1.78, 8.46, "center", 5.85, "bold", CRIMSON, "Coupled"),
        ("L.bars", 4.46, 8.46, "center", 5.85, "bold", COBALT, "Decoupled"),
        ("L.bars", bx3_right + 0.10, y_base_l + 0.96 * max_h_l - 0.12, "left", 5.80, "bold", CRIMSON, r"$\mathbf{e}_{\mathbf{k}^*}$"),
        ("L.bars", 4.46, 6.94, "center", 5.75, "bold", COBALT, "1 / d"),
        ("L.bars", 1.78, 5.48, "center", 5.55, "normal", DARK, "1-ch spike"),
        ("L.bars", 4.46, 5.48, "center", 5.55, "normal", DARK, "flat trunk"),
        ("L.grad", 3.12, 4.42, "center", 6.15, "bold", BLACK, "Universal Boundary Gradient"),
        ("L.grad", 3.12, 3.90, "center", 5.60, "normal", DARK, r"Projection $\mathrm{z}_t = \mathrm{W}\mathrm{h}_t$ (AdamW)"),
        ("L.grad", 3.12, 3.26, "center", 6.25, "bold", BLACK, r"$\mathbf{G} = \bar{\mathbf{\delta}}\mathbf{\mu}^\top + \mathbf{Cov}(\mathbf{\delta}_t, \mathbf{h}_t)$"),
        ("L.termA", 3.12, 2.34, "center", 6.45, "bold", CRIMSON_DARK, r"$\mathbf{G}_{\mathbf{A}} = \bar{\mathbf{\delta}}\mathbf{\mu}^\top$"),
        ("L.termA", 3.12, 1.74, "center", 5.80, "bold", CRIMSON, "Rank-1 Common Mode"),
        ("L.termA", 3.12, 1.14, "center", 5.55, "normal", DARK, r"Bias loses $\|\mu\|_1 : 1$ race"),
        # Lane (a)
        ("A.lane", 7.14, 10.14, "center", 5.80, "bold", COBALT, "h$_{\\mathrm{res}}$"),
        ("A.lane", 15.68, 8.63, "center", 5.45, "bold", COBALT, "AdamW + \u03b3 return push"),
        ("A.lane", 9.72, 8.63, "center", 5.45, "bold", COBALT, "\u00b1d$^{-1/2}$ incoherent scatter (no spike)"),
        ("A.opH", 8.08, 9.78, "center", 7.25, "bold", COBALT, "H"),
        ("A.opHT", 13.20, 8.32, "center", 6.10, "bold", COBALT, "H$^\\top$"),
        ("A.hbasis", 11.70, 10.34, "center", 6.20, "bold", COBALT, "Head Basis Hh$_{\\mathrm{res}}$"),
        ("A.hbasis", bx4_right + 0.09, 9.79, "left", 5.35, "bold", COBALT, "prior spike"),
        ("A.hbasis", 11.70, 9.17, "center", 5.35, "normal", DARK, "rotated spike preserved"),
        ("A.head", 17.71, 10.34, "center", 6.30, "bold", COBALT, "LM Head W"),
        ("A.head", 17.57, 9.875, "right", 5.45, "bold", TEAL, "Freq. > 0"),
        ("A.head", 17.85, 9.605, "left", 5.45, "bold", AMBER_DARK, "Rare < 0"),
        ("A.head", 17.71, 9.19, "center", 5.35, "bold", DARK, "Tied E = W: input H$^\\top$"),
        # Lane (b)
        ("B.lane", 7.06, 5.92, "center", 5.80, "bold", DARK, "h$_{\\mathrm{res}}$"),
        ("B.lane", 7.88, 4.74, "center", 5.55, "bold", COBALT, r"$\mathbf{h}_t - \hat{\mathbf{\mu}}_{\mathbf{corr}}$"),
        ("B.lane", 7.88, 4.28, "center", 5.35, "normal", DARK, "EMA mean"),
        ("B.opMu", 7.88, 5.56, "center", 6.45, "bold", COBALT, "\u2212$\\hat{\\mathbf{\\mu}}$"),
        ("B.router", 10.19, 5.78, "center", 6.25, "bold", BLACK, "Router W$_r$"),
        ("B.router", 10.19, 5.24, "center", 5.55, "normal", DARK, "AdamW"),
        ("B.softmax", 12.48, 6.54, "left", 5.75, "bold", COBALT, "Shift-Invariant Softmax (1$^\\top$\u03b4$_t$ = 0)"),
        ("B.softmax", 12.48, 6.04, "left", 5.50, "bold", BLACK, "Term A \u2192 0 \u00b7 0% dead experts"),
        ("B.softmax", 19.27, 6.62, "center", 5.25, "bold", COBALT, "balanced"),
        ("B.sigmoid", 12.48, 5.27, "left", 5.70, "bold", AMBER_DARK, "Sigmoid + ALF (1$^\\top$\u03b4$_t$ > 0)"),
        ("B.sigmoid", 12.48, 4.80, "left", 5.35, "bold", TEAL, "z \u2248 \u22123.1: sparse anchor"),
        ("B.sigmoid", 12.48, 4.37, "left", 5.35, "bold", AMBER_DARK, "z \u2248 0: \u03c3(0) = 0.5 collapse"),
        ("B.sigmoid", 19.92, 4.66, "center", 5.40, "bold", SIG_INK, "\u03c3(z)"),
        # Lane (c)
        ("C.lane", 7.12, 2.24, "center", 5.80, "bold", TEAL, "h$_{\\mathrm{res}}$"),
        ("C.lane", 8.54, 2.89, "center", 5.40, "bold", BLACK, "Key pos s"),
        ("C.lane", 7.59, 1.82, "right", 5.60, "bold", BLACK, "t"),
        ("C.lane", 8.54, 0.52, "center", 5.50, "bold", TEAL, "\u2211$_{s \u2264 t}$ \u03b3$_{t,s}$ = 0"),
        ("C.nope", 10.38, 2.09, "left", 5.45, "bold", BLACK, "Shared \u03bc factors out: (\u2211$_{s \u2264 t}$ \u03b3$_{t,s}$)\u03bc$^\\top$ = 0 \u21d2 G$_{\\mathrm{A}}$ = 0"),
        ("C.rope", 10.38, 0.67, "left", 5.40, "normal", DARK, "Position R$_s^\\top$ blocks cancellation: \u2211$_{s \u2264 t}$ \u03b3$_{t,s}$R$_s^\\top$ \u2260 0 \u21d2 G$_{\\mathrm{A}}$ \u2260 0"),
        # Right zone
        ("R.head_chip", 24.18, 9.92, "center", 6.45, "bold", COBALT, "W$_{\\mathbf{deploy}}$ \u2190 WH"),
        ("R.head", 24.18, 8.88, "center", 5.80, "bold", BLACK, "0 extra parameters"),
        ("R.head", 24.18, 8.30, "center", 5.65, "normal", DARK, "+0.0% runtime latency"),
        ("R.router_chip", 24.18, 6.24, "center", 6.30, "bold", COBALT, "b$_{\\mathbf{fold}}$ \u2190 \u2212W$_{\\mathbf{r}}$$\\hat{\\mathbf{\\mu}}_{\\mathbf{corr}}$"),
        ("R.router", 24.18, 5.38, "center", 5.75, "bold", BLACK, "Static pre-softmax bias"),
        ("R.router", 24.18, 4.89, "center", 5.60, "normal", DARK, "+0.0% runtime latency"),
        ("R.router", 24.18, 4.40, "center", 5.55, "bold", AMBER_DARK, "Softmax routers only"),
        ("R.attn_chip", 24.18, 2.40, "center", 6.05, "bold", TEAL, "NoPE Key Self-Cancels"),
        ("R.attn", 24.18, 1.40, "center", 5.80, "bold", BLACK, "0 intervention needed"),
        ("R.attn", 24.18, 0.82, "center", 5.65, "normal", DARK, "+0.0% runtime latency"),
    ]
    for parent_id, tx, ty, ha, fs, fw, col, txt in body_specs:
        t_obj = ax.text(
            tx, ty, txt, ha=ha, va="center", fontsize=fs, fontweight=fw, color=col, zorder=5.2
        )
        child_texts.append((t_obj, parent_id))

    metrics = run_six_gate_audit(
        fig,
        ax,
        cards=cards,
        child_texts=child_texts,
        pill_records=pill_records,
        bars_and_cells=bars_and_cells,
        rail_segments=rail_segments,
        # 1.25 px at 100 DPI (~0.90 pt) absorbs FreeType 2.6 vs 2.14 mathtext superscript/radical bbox variance.
        min_child_px=1.25,
        tol_px=0.0,
    )
    return fig, metrics


def main() -> int:
    pdf_path = Path(PDF_DIR) / f"{STEM}.pdf"
    png_path = Path(PNG_DIR) / f"{STEM}.png"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, metrics = build_figure()
        _atomic_savefig(fig, pdf_path, facecolor=WHITE)
        _atomic_savefig(fig, png_path, dpi=350, facecolor=WHITE)
        plt.close(fig)

    mpl_warnings = [
        f"{w.category.__name__}: {w.message}"
        for w in caught
        if "matplotlib" in (w.filename or "").lower() or "font" in str(w.message).lower()
    ]
    if mpl_warnings or caught:
        all_msgs = [f"{w.category.__name__}: {w.message}" for w in caught]
        raise RuntimeError(f"Warnings detected during figure rendering: {all_msgs}")

    font_report = verify_pdf_type42_fonts([pdf_path])
    print(f"AUDIT_METRICS: {metrics}")
    print(f"FONT_REPORT: {font_report}")
    print(f"WROTE_PDF: {pdf_path} ({pdf_path.stat().st_size} bytes)")
    print(f"WROTE_PNG: {png_path} ({png_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
