#!/usr/bin/env python3
"""Figure 1: Three-Link Feedback & Controlled Cuts (Uno-Inspired Visual Schematic).

User-Approved Uno Visual Craft (Example A / C-a + Liberation Sans unhinted typography):
  - 100% unified Liberation Sans (1:1 Helvetica/Arial) with `text.hinting = "none"`
    and custom upright mathtext (ZERO thin STIX serif fallback, ZERO single-letter italics!).
  - Solid high-contrast ink (#111111 primary, #27272A secondary — zero washed-out pale gray).
  - Generous rounded module cards (`r_pt = 6.5 pt`, `1.45 pt` borders) & rounded operator tiles.
  - Physical-point Keynote/Figma isotropic equilateral arrows & smooth rounded-elbow rails.
  - Pure white 3-lane circuit + unboxed right-hand visual outcome column with rounded L24 gauges.
  - Strict pixel-level zero-overlap verification across all texts, boxes, bars, and rails.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
G3_PATH = os.environ.get("HADASMOOTH_G3_PATH", os.path.join(DATA_DIR, "gm_3arm_16k.json"))
DATA_PATH = os.environ.get("HADASMOOTH_DATA_PATH", os.path.join(DATA_DIR, "paper_data.json"))
FIG_DIR = os.environ.get("HADASMOOTH_FIG_DIR", os.path.join(SCRIPT_DIR, "figs"))
PDF_DIR = os.environ.get("HADASMOOTH_PDF_DIR", FIG_DIR)
PNG_DIR = os.environ.get("HADASMOOTH_PNG_DIR", FIG_DIR)
REVIEW_PNG_DIR = os.environ.get("FIGURES_REVIEW_DIR", "")

# Uno-Aligned Colorblind-Safe Semantic Palette
BLACK = "#111111"
DARK = "#27272A"
C_BASE = "#27272A"       # Baseline charcoal
C_SPIKE = "#DC2626"      # Concentrated channel spike
C_DET = "#C2410C"        # Mean-Detached vermilion
C_DET_BAR = "#EA580C"
C_DET_SOFT = "#FFF7ED"
C_HAD = "#1D5FD6"        # HadaSmooth Uno vibrant cobalt
C_HAD_HI = "#2563EB"
C_HAD_BAR = "#3B82F6"
C_HAD_SOFT = "#EFF6FF"
C_POS = "#0F766E"        # Frequent tokens (+) — deep teal
C_NEG = "#D97706"        # Rare / unseen tokens (-) — warm amber
C_MUTE = "#94A3B8"
C_DIV = "#E4E7EC"


def register_fonts() -> str:
    env_dir = os.environ.get("HADASMOOTH_FONT_DIR", "")
    candidates = []
    if env_dir:
        candidates.append((env_dir, "InterPlot"))
    candidates.extend([
        (os.path.expanduser("~/.fonts/inter-plot"), "InterPlot"),
        (os.path.expanduser("~/.fonts/liberation-sans"), "Liberation Sans"),
        ("/usr/share/fonts/truetype/liberation", "Liberation Sans"),
        ("/usr/share/fonts/truetype/liberation2", "Liberation Sans"),
    ])
    for d, cand in candidates:
        if os.path.isdir(d):
            ttfs = sorted(glob.glob(os.path.join(d, "*.ttf")))
            if ttfs:
                for p in ttfs:
                    fm.fontManager.addfont(p)
                return cand
    avail = {f.name for f in fm.fontManager.ttflist}
    for cand in ("InterPlot", "Liberation Sans", "Helvetica", "Arial", "DejaVu Sans"):
        if cand in avail:
            return cand
    return "DejaVu Sans"


def sci_upright(val: float) -> str:
    """Format 2.8e-07 in 100% upright custom mathtext 2.8 × 10^{-7} (Liberation Sans)."""
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return f"{mant:.1f} × " + rf"$10^{{{exp}}}$"


def _pt_to_data_scale(ax: plt.Axes) -> tuple[float, float]:
    fig = ax.figure
    fw_in, fh_in = fig.get_size_inches()
    pos = ax.get_position()
    ax_w_pt = max(fw_in * pos.width * 72.0, 1.0)
    ax_h_pt = max(fh_in * pos.height * 72.0, 1.0)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return abs(x1 - x0) / ax_w_pt, abs(y1 - y0) / ax_h_pt


def rrect(
    ax: plt.Axes, x: float, y: float, w: float, h: float,
    *, r_pt: float = 6.5, facecolor: str = "white", edgecolor: str = "#6B7280",
    linewidth: float = 1.45, zorder: float = 2.0,
) -> PathPatch:
    sx, sy = _pt_to_data_scale(ax)
    rx = min(r_pt * sx, w * 0.45)
    ry = min(r_pt * sy, h * 0.45)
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
        MplPath(verts, codes), facecolor=facecolor, edgecolor=edgecolor,
        linewidth=linewidth, joinstyle="round", capstyle="round", zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_rail(
    ax: plt.Axes, pts: list[tuple[float, float]], col: str, ls: str,
    rail_segments: list, rtag: str, lw: float = 1.20,
    head_len_pt: float = 4.2, head_w_pt: float = 4.6, r_pt: float = 4.5,
) -> None:
    """Smooth rounded-elbow Keynote rail ending in an isotropic equilateral triangle head."""
    for i in range(len(pts) - 1):
        rail_segments.append((f"{rtag}.s{i}", ax, pts[i], pts[i + 1]))

    sx, sy = _pt_to_data_scale(ax)
    p_prev = pts[-2]
    p_end = pts[-1]
    dx_pt = (p_end[0] - p_prev[0]) / sx
    dy_pt = (p_end[1] - p_prev[1]) / sy
    dist_pt = float(np.hypot(dx_pt, dy_pt))
    ux, uy = dx_pt / dist_pt, dy_pt / dist_pt
    nx, ny = -uy, ux

    hl = min(head_len_pt, dist_pt * 0.55)
    hw = head_w_pt * (hl / max(head_len_pt, 1e-6))
    shaft_end = (p_end[0] - hl * 0.78 * ux * sx, p_end[1] - hl * 0.78 * uy * sy)

    if len(pts) == 2:
        ax.plot([pts[0][0], shaft_end[0]], [pts[0][1], shaft_end[1]],
                color=col, linestyle=ls, linewidth=lw, solid_capstyle="round", zorder=3)
    else:
        path_pts = list(pts[:-1]) + [shaft_end]
        verts = [path_pts[0]]
        codes = [MplPath.MOVETO]
        for i in range(1, len(path_pts) - 1):
            a0 = np.array([path_pts[i - 1][0] / sx, path_pts[i - 1][1] / sy])
            a1 = np.array([path_pts[i][0] / sx, path_pts[i][1] / sy])
            a2 = np.array([path_pts[i + 1][0] / sx, path_pts[i + 1][1] / sy])
            v1, v2 = a0 - a1, a2 - a1
            d1, d2 = np.linalg.norm(v1), np.linalg.norm(v2)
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
            MplPath(verts, codes), facecolor="none", edgecolor=col,
            linewidth=lw, linestyle=ls, capstyle="round", joinstyle="round", zorder=3,
        ))

    base_cx = p_end[0] - hl * ux * sx
    base_cy = p_end[1] - hl * uy * sy
    p_l = (base_cx + (hw * 0.5) * nx * sx, base_cy + (hw * 0.5) * ny * sy)
    p_r = (base_cx - (hw * 0.5) * nx * sx, base_cy - (hw * 0.5) * ny * sy)
    ax.add_patch(Polygon([p_end, p_l, p_r], closed=True, facecolor=col, edgecolor=col,
                         linewidth=0.35, joinstyle="round", zorder=3.2))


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


def assert_schematic_no_overlaps(
    fig: plt.Figure,
    name: str,
    node_records: list,
    bar_records: list,
    rail_segments: list,
) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer)
    W, H = float(fig_bb.width), float(fig_bb.height)

    texts = []
    if fig._suptitle is not None and fig._suptitle.get_visible() and fig._suptitle.get_text().strip():
        raise AssertionError(f"[{name}] suptitle is banned in publication figures")
    for ai, ax in enumerate(fig.axes):
        for ti, txt in enumerate(ax.texts):
            if txt.get_visible() and txt.get_text().strip():
                texts.append((f"ax{ai}.t[{ti}]:{txt.get_text()[:26]}", txt, txt.get_window_extent(renderer)))

    for lab, _, bb in texts:
        if bb.x0 < 1.0 or bb.y0 < 1.0 or bb.x1 > W - 1.0 or bb.y1 > H - 1.0:
            raise AssertionError(f"[{name}] Canvas clip: {lab} -> {bb}")

    for i in range(len(texts)):
        la, _, ba = texts[i]
        for j in range(i + 1, len(texts)):
            lb, _, bb = texts[j]
            if _bboxes_overlap(ba, bb, tol_px=0.5):
                raise AssertionError(f"[{name}] Text overlap: {la} vs {lb} | {ba} vs {bb}")

    node_bbs = [(bname, patch.get_window_extent(renderer), kids) for bname, patch, kids in node_records]
    for i in range(len(node_bbs)):
        na, ba, _ = node_bbs[i]
        for j in range(i + 1, len(node_bbs)):
            nb, bb, _ = node_bbs[j]
            if _bboxes_overlap(ba, bb, tol_px=-2.5):
                raise AssertionError(f"[{name}] Box overlap (<2.5px gap): {na} vs {nb} | {ba} vs {bb}")

    kid_ids = {id(k) for _, _, kids in node_records for k in kids}
    for bname, bbb, kids in node_bbs:
        for k in kids:
            kbb = k.get_window_extent(renderer)
            pad = 2.5
            if not (
                kbb.x0 >= bbb.x0 + pad
                and kbb.x1 <= bbb.x1 - pad
                and kbb.y0 >= bbb.y0 + pad
                and kbb.y1 <= bbb.y1 - pad
            ):
                raise AssertionError(
                    f"[{name}] Text escapes box {bname} (need >= {pad}px margin): "
                    f"text=({kbb.x0:.1f},{kbb.y0:.1f},{kbb.x1:.1f},{kbb.y1:.1f}) "
                    f"box=({bbb.x0:.1f},{bbb.y0:.1f},{bbb.x1:.1f},{bbb.y1:.1f}) | {k.get_text()!r}"
                )

    for lab, txt, tbb in texts:
        if id(txt) in kid_ids:
            continue
        for bname, bbb, _ in node_bbs:
            if _bboxes_overlap(tbb, bbb, tol_px=-1.0):
                raise AssertionError(f"[{name}] Outer text {lab} collides with box {bname}")

    bar_bbs = [(bname, rect.get_window_extent(renderer)) for bname, rect in bar_records]
    for lab, _, tbb in texts:
        for bname, rbb in bar_bbs:
            if _bboxes_overlap(tbb, rbb, tol_px=-1.0):
                raise AssertionError(f"[{name}] Text {lab} collides with bar {bname} | {tbb} vs {rbb}")

    for lab, txt, tbb in texts:
        if getattr(txt, "_on_rail_badge", False):
            continue
        tx0, ty0, tx1, ty1 = tbb.x0 - 1.0, tbb.y0 - 1.0, tbb.x1 + 1.0, tbb.y1 + 1.0
        for rname, ax, p0, p1 in rail_segments:
            q0 = ax.transData.transform(p0)
            q1 = ax.transData.transform(p1)
            if _seg_intersects_aabb(q0[0], q0[1], q1[0], q1[1], tx0, ty0, tx1, ty1):
                raise AssertionError(f"[{name}] Text {lab} collides with rail {rname}")

    print(
        f"ZERO-OVERLAP PASS [{name}]: {len(texts)} texts, {len(node_bbs)} modules, "
        f"{len(bar_bbs)} bars, {len(rail_segments)} rail segments checked — 0 violations"
    )


def atomic_savefig(fig: plt.Figure, stem: str, node_records: list, bar_records: list, rail_segments: list) -> list[str]:
    assert_schematic_no_overlaps(fig, stem, node_records, bar_records, rail_segments)
    written = []
    targets = [
        (PDF_DIR, "pdf", {"facecolor": "white"}),
        (PNG_DIR, "png", {"dpi": 350, "facecolor": "white"}),
    ]
    if REVIEW_PNG_DIR:
        targets.append((REVIEW_PNG_DIR, "png", {"dpi": 350, "facecolor": "white"}))
    for out_dir, ext, extra in targets:
        os.makedirs(out_dir, exist_ok=True)
        target = os.path.join(out_dir, f"{stem}.{ext}")
        fd, tmp = tempfile.mkstemp(prefix=f".{stem}_", suffix=f".{ext}.tmp", dir=out_dir)
        os.close(fd)
        try:
            fig.savefig(tmp, format=ext, **extra)
            os.chmod(tmp, 0o644)
            os.replace(tmp, target)
            written.append(target)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    plt.close(fig)
    return written


def setup_swimlane(ax: plt.Axes, panel_tag: str, subtitle: str, accent_col: str, *, draw_bottom_rule: bool, is_ours: bool = False) -> None:
    ax.set_xlim(0.0, 24.0)
    ax.set_ylim(0.0, 5.85)
    ax.axis("off")
    if is_ours:
        rrect(ax, 0.10, 0.08, 23.80, 5.66, r_pt=8.0, facecolor="#F6F9FF", edgecolor="#93C5FD", linewidth=1.25, zorder=0)
    elif draw_bottom_rule:
        ax.plot([0.20, 23.80], [0.04, 0.04], color=C_DIV, linewidth=0.95, zorder=0.5)

    t1 = ax.text(0.34, 5.36, panel_tag, fontsize=8.1, fontweight="bold", color=accent_col, ha="left", va="center", zorder=5)
    fig = ax.figure
    fig.canvas.draw()
    w_du = (t1.get_window_extent(fig.canvas.get_renderer()).width / (fig.get_size_inches()[0] * ax.get_position().width * fig.dpi)) * 24.0
    ax.text(0.34 + w_du + 0.25, 5.36, subtitle, fontsize=7.4, fontweight="bold" if is_ours else "normal",
            color=DARK, ha="left", va="center", zorder=5)

    ax.plot([18.02, 18.02], [0.42, 4.92], color=C_DIV, linestyle="-", linewidth=0.90, zorder=1)


def add_spectrum_node(
    ax: plt.Axes, x0: float, w: float, title: str, bottom_line: str,
    bar_heights: list[float], bar_colors: list[str],
    spike_idx: int | None, spike_label: str | None,
    fc: str, ec: str, title_col: str,
    node_records: list, bar_records: list, tag: str,
) -> None:
    y0, h = 1.18, 2.72
    patch = rrect(ax, x0, y0, w, h, r_pt=6.5, facecolor=fc, edgecolor=ec, linewidth=1.45, zorder=2)
    xc = x0 + w / 2.0
    t_top = ax.text(xc, 3.49, title, fontsize=6.9, fontweight="bold", color=title_col,
                    ha="center", va="center", zorder=5)
    t_bot = ax.text(xc, 1.62, bottom_line, fontsize=5.65, color=DARK,
                    ha="center", va="center", zorder=5)
    kids = [t_top, t_bot]

    n_bars = len(bar_heights)
    pad_x = 0.38
    avail_w = w - 2 * pad_x
    step_x = avail_w / n_bars
    bw = step_x * 0.62
    base_y = 1.98
    max_bar_h = 0.96

    ax.plot([x0 + pad_x - 0.06, x0 + w - pad_x + 0.06], [base_y, base_y],
            color="#64748B", linewidth=0.75, zorder=3)
    for i, (bh, bc) in enumerate(zip(bar_heights, bar_colors)):
        bx = x0 + pad_x + i * step_x + (step_x - bw) / 2.0
        rect = Rectangle((bx, base_y), bw, bh * max_bar_h, facecolor=bc, edgecolor="none", zorder=4)
        ax.add_patch(rect)
        bar_records.append((f"{tag}.bar{i}", rect))
        if spike_idx is not None and i == spike_idx and spike_label:
            t_sp = ax.text(
                bx + bw + 0.12, base_y + bh * max_bar_h - 0.13, spike_label,
                fontsize=5.85, fontweight="bold", color=bc, ha="left", va="center", zorder=5,
            )
            kids.append(t_sp)

    node_records.append((tag, patch, kids))


def add_lm_head_node(
    ax: plt.Axes, x0: float, w: float, vocab_sz: int, bottom_line: str,
    aligned: bool, fc: str, ec: str, title_col: str,
    node_records: list, bar_records: list, tag: str,
) -> None:
    y0, h = 1.18, 2.72
    patch = rrect(ax, x0, y0, w, h, r_pt=6.5, facecolor=fc, edgecolor=ec, linewidth=1.45, zorder=2)
    xc = x0 + w / 2.0
    t_top = ax.text(xc, 3.49, f"LM Head W ({vocab_sz:,} rows)", fontsize=6.8,
                    fontweight="bold", color=title_col, ha="center", va="center", zorder=5)
    t_bot = ax.text(xc, 1.63, bottom_line, fontsize=5.85, color=DARK,
                    ha="center", va="center", zorder=5)
    kids = [t_top, t_bot]

    ax.plot([xc, xc], [1.96, 3.14], color="#64748B", linewidth=0.75, linestyle=":", zorder=3)
    bar_h = 0.30
    if aligned:
        r_pos = Rectangle((xc + 0.06, 2.68), w * 0.32, bar_h, facecolor=C_POS, edgecolor="none", zorder=4)
        r_neg = Rectangle((xc - 0.06 - w * 0.32, 2.08), w * 0.32, bar_h, facecolor=C_NEG, edgecolor="none", zorder=4)
        t_pos = ax.text(xc - 0.14, 2.83, r"Freq. $\mathrm{a}_{\mathrm{j}}$ > 0", fontsize=5.85, fontweight="bold", color=C_POS,
                        ha="right", va="center", zorder=5)
        t_neg = ax.text(xc + 0.14, 2.23, r"Rare $\mathrm{a}_{\mathrm{j}}$ < 0", fontsize=5.85, fontweight="bold", color=C_NEG,
                        ha="left", va="center", zorder=5)
    else:
        r_pos = Rectangle((xc + 0.06, 2.68), w * 0.11, bar_h, facecolor=C_MUTE, edgecolor="none", zorder=4)
        r_neg = Rectangle((xc - 0.06 - w * 0.11, 2.08), w * 0.11, bar_h, facecolor=C_MUTE, edgecolor="none", zorder=4)
        t_pos = ax.text(xc - 0.14, 2.83, "Freq. ≈ 0", fontsize=5.85, fontweight="bold", color=DARK,
                        ha="right", va="center", zorder=5)
        t_neg = ax.text(xc + 0.14, 2.23, "Rare ≈ 0", fontsize=5.85, fontweight="bold", color=DARK,
                        ha="left", va="center", zorder=5)

    ax.add_patch(r_pos)
    ax.add_patch(r_neg)
    bar_records.append((f"{tag}.bipolar_pos", r_pos))
    bar_records.append((f"{tag}.bipolar_neg", r_neg))
    kids.extend([t_pos, t_neg])
    node_records.append((tag, patch, kids))


def add_visual_outcome(
    ax: plt.Axes,
    header: str,
    val_str: str,
    spike_frac: float,
    spike_label: str,
    note_line1: str,
    note_line2: str,
    accent_col: str,
    bar_col: str,
    bar_records: list,
    tag: str,
) -> None:
    x0 = 18.36
    w_track = 5.15

    ax.text(x0, 4.46, header, fontsize=6.8, fontweight="bold", color=accent_col, ha="left", va="center", zorder=5)
    ax.text(x0, 3.74, val_str, fontsize=6.2, color=BLACK, ha="left", va="center", zorder=5)

    ax.text(x0, 2.98, spike_label, fontsize=6.15, fontweight="bold", color=bar_col, ha="left", va="center", zorder=5)
    rrect(ax, x0, 2.32, w_track, 0.24, r_pt=1.5, facecolor="#E5E8EE", edgecolor="none", linewidth=0, zorder=2)
    fill_w = max(0.18, min(1.0, spike_frac) * w_track)
    bar = rrect(ax, x0, 2.32, fill_w, 0.24, r_pt=1.5, facecolor=bar_col, edgecolor="none", linewidth=0, zorder=3)
    bar_records.append((f"{tag}.gauge", bar))

    ax.text(x0, 1.54, note_line1, fontsize=6.0, color=DARK, ha="left", va="center", zorder=5)
    ax.text(x0, 0.88, note_line2, fontsize=6.05, fontweight="bold" if "fold" in note_line2 else "normal",
            color=accent_col if "fold" in note_line2 else DARK, ha="left", va="center", zorder=5)


def build_figure(g3: dict, data: dict) -> list[str]:
    fn = register_fonts()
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
        "font.size": 6.6,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    i16 = g3["xs"].index(16000)
    tags = g3["tags"]
    vdual = g3["val_16000_dual"]
    diag = g3["sign_frac_diagnostic"]
    vocab_sz = int(data["labels.prefix_proxy_16k"]["vocab"])

    gm_hb = tags["mu top1 share hb"]["gm"][i16]
    dt_hb = tags["mu top1 share hb"]["lmdetach_gm"][i16]
    hd_hb = tags["mu top1 share hb"]["hadlmh_gm"][i16]
    hd_rb = tags["mu top1 share rb"]["hadlmh_gm"][i16]
    gm_idx = int(round(tags["mu top1 idx hb"]["gm"][i16]))
    hd_idx = int(round(tags["mu top1 idx hb"]["hadlmh_gm"][i16]))
    split_x = hd_hb / hd_rb

    gm_top1 = tags["L24 top1 share"]["gm"][i16]
    dt_top1 = tags["L24 top1 share"]["lmdetach_gm"][i16]
    hd_top1 = tags["L24 top1 share"]["hadlmh_gm"][i16]
    gm_max = tags["L24 max"]["gm"][i16]
    dt_max = tags["L24 max"]["lmdetach_gm"][i16]
    hd_max = tags["L24 max"]["hadlmh_gm"][i16]
    gm_mvf = tags["L24 mean-vec frac"]["gm"][i16]

    gm_val = vdual["gm"]["periodic_0"]
    dt_val = vdual["lmdetach_gm"]["periodic_0"]
    hd_val = vdual["hadlmh_gm"]["periodic_0"]
    dt_mu_rms = tags["|mu|/rms h"]["lmdetach_gm"][i16]

    gm_pnev = tags["p never"]["gm"][i16]
    dt_pnev = tags["p never"]["lmdetach_gm"][i16]
    hd_pnev = tags["p never"]["hadlmh_gm"][i16]

    pp_gm, pn_gm = tags["push pos u"]["gm"][i16], tags["push neg u"]["gm"][i16]
    pp_dt, pn_dt = tags["push pos u"]["lmdetach_gm"][i16], tags["push neg u"]["lmdetach_gm"][i16]
    pp_hd, pn_hd = tags["push pos u"]["hadlmh_gm"][i16], tags["push neg u"]["hadlmh_gm"][i16]

    gm_freq_lo = min(diag["gm"]["g4_share_pos_win_2k_to_16k"] + diag["gm"]["g4_share_neg_win_2k_to_16k"]) * 100
    gm_freq_hi = max(diag["gm"]["g4_share_pos_win_2k_to_16k"] + diag["gm"]["g4_share_neg_win_2k_to_16k"]) * 100
    hd_freq_lo = min(diag["hadlmh_gm"]["g4_share_pos_win_2k_to_16k"] + diag["hadlmh_gm"]["g4_share_neg_win_2k_to_16k"]) * 100
    hd_freq_hi = max(diag["hadlmh_gm"]["g4_share_pos_win_2k_to_16k"] + diag["hadlmh_gm"]["g4_share_neg_win_2k_to_16k"]) * 100

    ab_ratios_gm = [1.0 / v for v in tags["u |B|/|A|"]["gm"]]
    ab_lo, ab_hi = min(ab_ratios_gm), max(ab_ratios_gm)
    max_net_dt_ge3k = max(
        abs(tags["push pos u"]["lmdetach_gm"][i] + tags["push neg u"]["lmdetach_gm"][i])
        for i, step in enumerate(g3["xs"])
        if step >= 3000
    )

    fig, axes = plt.subplots(3, 1, figsize=(7.20, 4.85))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.992, bottom=0.008, hspace=0.06)

    node_records: list = []
    bar_records: list = []
    rail_segments: list = []
    h_spike = [0.15, 0.19, 0.13, 0.17, 0.96, 0.16, 0.20, 0.14, 0.16]
    h_flat = [0.22, 0.26, 0.20, 0.25, 0.28, 0.21, 0.27, 0.19, 0.24]

    # =====================================================================
    # Row (a): Baseline — Closed Feedback Loop
    # =====================================================================
    ax = axes[0]
    setup_swimlane(ax, "(a) Baseline", "All Three Links Intact (Closed Feedback Loop)", BLACK, draw_bottom_rule=True)
    add_spectrum_node(
        ax, 0.36, 4.86, r"Residual Stream $\mathrm{h}_{\mathrm{res}}$",
        f"L24 top-1 = {gm_top1:.3f}  ·  max = {gm_max:.1f}",
        h_spike, [C_MUTE] * 4 + [C_SPIKE] + [C_MUTE] * 4,
        spike_idx=4, spike_label=f"ch {gm_idx}",
        fc="#F8FAFC", ec="#6B7280", title_col=BLACK,
        node_records=node_records, bar_records=bar_records, tag="A.res",
    )
    op_a = rrect(ax, 6.22, 1.84, 5.22, 1.40, r_pt=6.0, facecolor="#F3F4F6", edgecolor="#6B7280", linewidth=1.35, zorder=3)
    ta1 = ax.text(8.83, 2.80, "Shared Coordinate Basis", fontsize=6.6, fontweight="bold",
                  color=BLACK, ha="center", va="center", zorder=5)
    ta2 = ax.text(8.83, 2.24, r"$\mathrm{h}_{\mathrm{head}}$ = $\mathrm{h}_{\mathrm{res}}$ (Link 3 intact)",
                  fontsize=5.95, color=DARK, ha="center", va="center", zorder=5)
    node_records.append(("A.op", op_a, [ta1, ta2]))
    draw_rail(ax, [(5.32, 2.54), (6.12, 2.54)], C_BASE, "-", rail_segments, "A.midL")
    draw_rail(ax, [(11.54, 2.54), (12.30, 2.54)], C_BASE, "-", rail_segments, "A.midR")
    add_lm_head_node(
        ax, 12.40, 5.18, vocab_sz,
        f"Unseen prob. = {sci_upright(gm_pnev)}",
        aligned=True, fc="#F8FAFC", ec="#6B7280", title_col=BLACK,
        node_records=node_records, bar_records=bar_records, tag="A.head",
    )
    draw_rail(ax, [(2.80, 3.96), (2.80, 4.30), (15.00, 4.30), (15.00, 3.96)], C_BASE, "-", rail_segments, "A.top")
    ax.text(
        8.90, 4.66,
        rf"Link 1 (Term A): ($\bar{{\mathrm{{p}}}}$ − f) μ dominates Term B {ab_lo:.0f}–{ab_hi:.0f}× along u",
        fontsize=6.2, fontweight="bold", color=BLACK, ha="center", va="center",
    )
    draw_rail(ax, [(15.00, 1.12), (15.00, 0.78), (2.80, 0.78), (2.80, 1.12)], C_BASE, "-", rail_segments, "A.bot")
    ax.text(
        8.90, 0.36,
        f"Return push (16k): {pp_gm:+.4f} / {pn_gm:+.4f}  (frequent tokens carry {gm_freq_lo:.0f}–{gm_freq_hi:.0f}%)",
        fontsize=6.05, color=DARK, ha="center", va="center",
    )
    add_visual_outcome(
        ax,
        "9B Outcome (16k steps)",
        f"Val CE: {gm_val:.4f} nat (ref)",
        1.00,
        f"L24 Top-1: {gm_top1 * 100:.1f}% (spike!)",
        rf"Head $\mathrm{{L}}_1$: {gm_hb * 100:.2f}% on ch {gm_idx}",
        f"Peak |x| = {gm_max:.1f} · MVF = {gm_mvf:.2f}",
        BLACK, C_SPIKE, bar_records, "A.out",
    )

    # =====================================================================
    # Row (b): Mean-Detached — Link-1 Cut
    # =====================================================================
    ax = axes[1]
    setup_swimlane(ax, "(b) Mean-Detached", "Link-1 Cut (Term A Removed from Head Gradient)", C_DET, draw_bottom_rule=True)
    add_spectrum_node(
        ax, 0.36, 4.86, r"Residual Stream $\mathrm{h}_{\mathrm{res}}$",
        f"L24 top-1 = {dt_top1:.4f}  ·  max = {dt_max:.1f}",
        h_flat, [C_DET_BAR] * 9, spike_idx=None, spike_label=None,
        fc="#FFFFFF", ec=C_DET, title_col=C_DET,
        node_records=node_records, bar_records=bar_records, tag="B.res",
    )
    op_b = rrect(ax, 6.36, 1.84, 4.94, 1.40, r_pt=6.0, facecolor=C_DET_SOFT, edgecolor=C_DET, linewidth=1.40, zorder=3)
    tb1 = ax.text(8.83, 2.80, r"h − sg($\hat{\mu}$)", fontsize=7.1, fontweight="bold",
                  color="#9A3412", ha="center", va="center", zorder=5)
    tb2 = ax.text(8.83, 2.24, "head weight grad only", fontsize=5.95, color=DARK,
                  ha="center", va="center", zorder=5)
    node_records.append(("B.op", op_b, [tb1, tb2]))
    draw_rail(ax, [(5.32, 2.54), (6.26, 2.54)], C_DET, "-", rail_segments, "B.midL")
    draw_rail(ax, [(11.40, 2.54), (12.30, 2.54)], C_DET, "-", rail_segments, "B.midR")
    add_lm_head_node(
        ax, 12.40, 5.18, vocab_sz,
        f"Unseen = {sci_upright(dt_pnev)} ({dt_pnev / gm_pnev:.1f}× higher)",
        aligned=False, fc="#FFFFFF", ec=C_DET, title_col=C_DET,
        node_records=node_records, bar_records=bar_records, tag="B.head",
    )
    draw_rail(ax, [(2.80, 3.96), (2.80, 4.30), (15.00, 4.30), (15.00, 3.96)], C_DET, (0, (3.2, 2.0)), rail_segments, "B.top")
    sx_b, sy_b = _pt_to_data_scale(ax)
    cut_w, cut_h = 8.4 * sx_b, 8.4 * sy_b
    rrect(ax, 8.83 - cut_w / 2, 4.30 - cut_h / 2, cut_w, cut_h, r_pt=2.1,
          facecolor=C_SPIKE, edgecolor="none", linewidth=0, zorder=5.5)
    tx = ax.text(8.83, 4.30, "×", color="white", fontsize=7.2, fontweight="bold",
                 ha="center", va="center", zorder=6)
    tx._on_rail_badge = True
    ax.text(
        12.75, 4.66,
        r"Term A cut via sg($\hat{\mu}$)",
        fontsize=6.2, fontweight="bold", color=C_DET, ha="center", va="center",
    )
    draw_rail(ax, [(15.00, 1.12), (15.00, 0.78), (2.80, 0.78), (2.80, 1.12)], C_DET, (0, (3.2, 2.0)), rail_segments, "B.bot")
    ax.text(
        8.90, 0.36,
        f"Flipped return push: {pp_dt:+.4f} / {pn_dt:+.4f}  (|net| ≤ {max_net_dt_ge3k:.4f})",
        fontsize=6.05, fontweight="bold", color=C_DET, ha="center", va="center",
    )
    add_visual_outcome(
        ax,
        "Link-1 Cut Outcome",
        f"Val CE: {dt_val:.4f} ({dt_val - gm_val:+.4f} nat)",
        dt_top1 / gm_top1,
        f"L24 Top-1: {dt_top1 * 100:.2f}% (flat)",
        f"Both bases flat ({dt_hb * 100:.2f}%)",
        rf"Shared ||$\hat{{\mu}}$|| / rms = {dt_mu_rms:.1f} (costly)",
        C_DET, C_DET_BAR, bar_records, "B.out",
    )

    # =====================================================================
    # Row (c): HadaSmooth (Ours) — Link-3 Orthogonal Basis Decoupling
    # =====================================================================
    ax = axes[2]
    setup_swimlane(ax, "(c) HadaSmooth (Ours)", "Link-3 Cut — Fixed Hadamard Rotation H Decouples Bases", C_HAD, draw_bottom_rule=False, is_ours=True)
    add_spectrum_node(
        ax, 0.36, 4.64, r"Residual Stream $\mathrm{h}_{\mathrm{res}}$",
        f"L24 top-1 = {hd_top1:.4f} · max = {hd_max:.1f}",
        h_flat, [C_HAD_BAR] * 9, spike_idx=None, spike_label=None,
        fc="#FFFFFF", ec=C_HAD, title_col=C_HAD,
        node_records=node_records, bar_records=bar_records, tag="C.res",
    )
    op_h = rrect(ax, 5.74, 2.05, 0.88, 0.96, r_pt=3.6, facecolor="#D9EAFC", edgecolor=C_HAD, linewidth=1.45, zorder=3)
    th_txt = ax.text(6.18, 2.53, "H", fontsize=7.6, fontweight="bold", color=C_HAD, ha="center", va="center", zorder=5)
    node_records.append(("C.opH", op_h, [th_txt]))
    draw_rail(ax, [(5.08, 2.53), (5.66, 2.53)], C_HAD, "-", rail_segments, "C.mid1", head_len_pt=3.5, head_w_pt=3.9)
    draw_rail(ax, [(6.70, 2.53), (7.28, 2.53)], C_HAD, "-", rail_segments, "C.mid2", head_len_pt=3.5, head_w_pt=3.9)
    add_spectrum_node(
        ax, 7.36, 4.38, r"Head Basis H$\mathrm{h}_{\mathrm{res}}$",
        rf"Head $\mathrm{{L}}_1$ = {hd_hb:.4f} ({split_x:.1f}×)",
        h_spike, [C_MUTE] * 4 + [C_HAD_HI] + [C_MUTE] * 4,
        spike_idx=4, spike_label=f"ch {hd_idx}",
        fc="#FFFFFF", ec=C_HAD, title_col=C_HAD,
        node_records=node_records, bar_records=bar_records, tag="C.hbasis",
    )
    draw_rail(ax, [(11.82, 2.53), (12.44, 2.53)], C_HAD, "-", rail_segments, "C.mid3", head_len_pt=3.5, head_w_pt=3.9)
    add_lm_head_node(
        ax, 12.52, 5.06, vocab_sz,
        f"Unseen = {sci_upright(hd_pnev)} (matched)",
        aligned=True, fc="#FFFFFF", ec=C_HAD, title_col=C_HAD,
        node_records=node_records, bar_records=bar_records, tag="C.head",
    )
    draw_rail(ax, [(9.55, 3.96), (9.55, 4.30), (15.05, 4.30), (15.05, 3.96)], C_HAD, "-", rail_segments, "C.top")
    ax.text(
        12.30, 4.66,
        "Term A intact after H (confined to head basis)",
        fontsize=6.2, fontweight="bold", color=C_HAD, ha="center", va="center",
    )
    op_ht = rrect(ax, 5.70, 0.38, 0.96, 0.80, r_pt=3.4, facecolor="#D9EAFC", edgecolor=C_HAD, linewidth=1.40, zorder=4)
    tht = ax.text(6.18, 0.78, r"H$^{\mathrm{T}}$", fontsize=6.6, fontweight="bold", color=C_HAD, ha="center", va="center", zorder=6)
    node_records.append(("C.opHT", op_ht, [tht]))
    draw_rail(ax, [(15.05, 1.12), (15.05, 0.78), (6.74, 0.78)], C_HAD, "-", rail_segments, "C.botR")
    draw_rail(ax, [(5.62, 0.78), (2.68, 0.78), (2.68, 1.12)], C_HAD, "-", rail_segments, "C.botL")
    ax.text(
        12.32, 0.36,
        rf"H$^{{\mathrm{{T}}}}$ decoheres return push ({pp_hd:+.4f} / {pn_hd:+.4f}, freq. {hd_freq_lo:.0f}–{hd_freq_hi:.0f}%)",
        fontsize=6.0, fontweight="bold", color=C_HAD, ha="center", va="center",
    )
    add_visual_outcome(
        ax,
        "HadaSmooth (0 extra params)",
        f"Val CE: {hd_val:.4f} ({hd_val - gm_val:+.4f} nat)",
        hd_top1 / gm_top1,
        f"L24 Top-1: {hd_top1 * 100:.2f}% ({gm_top1 / hd_top1:.0f}× lower)",
        f"Basis split: {split_x:.1f}× · Peak {hd_max:.1f}",
        "Zero-cost fold: W' = WH",
        C_HAD, C_HAD_HI, bar_records, "C.out",
    )

    return atomic_savefig(fig, "fig_mechanism_schematic", node_records, bar_records, rail_segments)


def main() -> int:
    with open(G3_PATH, "r", encoding="utf-8") as f:
        g3 = json.load(f)
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        written = build_figure(g3, data)
        if wrec:
            for w in wrec:
                print(f"WARNING: {w.category.__name__}: {w.message}", file=sys.stderr)
            return 2
    for p in written:
        print(f"Wrote {p} ({os.path.getsize(p)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
