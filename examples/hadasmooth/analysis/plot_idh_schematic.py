#!/usr/bin/env python3
"""3x1 Stacked Visual Mechanism Schematic: analysis/cache/figs/idh_grad_schematic.{png,pdf}.

Standard blog/paper aspect ratio (13.8 x 10.6 in, 1.30:1) with 3 full-width horizontal rows:
  (A) Baseline (_gm) — Closed Feedback Loop
  (B) Detach-only (_lmdetach_gm) — Cut Term A (Loop Broken)
  (C) Hadamard (_hadlmh_gm) — Incoherent Feedback (Basis Split)

Consistent 4-column visual layout per row:
  Col 1: Residual Stream h_res (mini 9-bar channel spectrum)
  Col 2: Operator / Head-Basis Zone (Same Basis / h - sg(mu) / H + ch 862 Head-Basis spectrum)
  Col 3: LM Head W (bipolar g4/g0 projection sketch + p never)
  Col 4: 16k Outcome Summary Card

Enforces strict programmatic pixel-level bounding-box verification BEFORE saving:
  - 0 pairwise text-vs-text overlaps across the entire figure
  - 0 canvas clips
  - 0 text-vs-bar collisions and 0 text-vs-rail collisions (Liang-Barsky)
  - Every inner text strictly inside its parent node/card (>= 6px margin on all 4 sides)
  - 0 sibling box-vs-box overlaps (>= 6px gap)
  - ZERO hardcoded experimental numbers (100% loaded from gm_3arm_2026-12-10_16k.json & paper/data.json)

Usage:
    python3 examples/hadasmooth/analysis/plot_idh_schematic.py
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
from matplotlib.patches import FancyBboxPatch, Rectangle

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.environ.get("HADASMOOTH_FIG_DIR", os.path.join(SCRIPT_DIR, "figs"))
G3_PATH = os.path.join(SCRIPT_DIR, "data/gm_3arm_16k.json")
DATA_PATH = os.path.join(SCRIPT_DIR, "data/paper_data.json")

# Colorblind-safe visual palette
C_GM = "#1E293B"        # slate navy
C_GM_SPIKE = "#DC2626"  # crimson spike
C_DET = "#C2410C"       # burnt orange
C_DET_BAR = "#FB923C"
C_HAD = "#0369A1"       # deep blue
C_HAD_BAR = "#38BDF8"
C_POS = "#15803D"       # green g4 (+)
C_NEG = "#B91C1C"       # red g0 (-)
C_MUTE = "#94A3B8"      # muted slate


# ------------------------- Pixel-level verification engine -------------------------

def _bboxes_overlap(a, b, tol_px: float = 0.5) -> bool:
    return (
        (a.x0 + tol_px < b.x1)
        and (b.x0 + tol_px < a.x1)
        and (a.y0 + tol_px < b.y1)
        and (b.y0 + tol_px < a.y1)
    )


def _seg_intersects_aabb(x0: float, y0: float, x1: float, y1: float, bx0: float, by0: float, bx1: float, by1: float) -> bool:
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


def assert_schematic_no_overlaps(
    fig: plt.Figure,
    name: str,
    node_records: list[tuple[str, FancyBboxPatch, list[plt.Text]]],
    bar_records: list[tuple[str, Rectangle]],
    rail_segments: list[tuple[str, plt.Axes, tuple[float, float], tuple[float, float]]],
) -> None:
    """Verify 0 text overlaps, 0 box overlaps, >= 6px inner padding, 0 bar/rail hits, 0 clips."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer)
    W, H = float(fig_bb.width), float(fig_bb.height)

    # 1. Gather all visible texts
    texts: list[tuple[str, plt.Text, object]] = []
    if fig._suptitle is not None and fig._suptitle.get_visible() and fig._suptitle.get_text().strip():
        texts.append(("suptitle", fig._suptitle, fig._suptitle.get_window_extent(renderer)))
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

    # 2. Sibling node/card box-vs-box check + >= 6px inner containment check
    node_bbs = [(bname, patch.get_window_extent(renderer), kids) for bname, patch, kids in node_records]
    for i in range(len(node_bbs)):
        na, ba, _ = node_bbs[i]
        for j in range(i + 1, len(node_bbs)):
            nb, bb, _ = node_bbs[j]
            if _bboxes_overlap(ba, bb, tol_px=-6.0):
                raise AssertionError(f"[{name}] Box overlap (<6px gap): {na} vs {nb} | {ba} vs {bb}")

    kid_ids = {id(k) for _, _, kids in node_records for k in kids}
    for bname, bbb, kids in node_bbs:
        for k in kids:
            kbb = k.get_window_extent(renderer)
            pad = 6.0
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
            if _bboxes_overlap(tbb, bbb, tol_px=-2.0):
                raise AssertionError(f"[{name}] Outer text {lab} collides with box {bname}")

    # 3. Text-vs-bar-patch check
    bar_bbs = [(bname, rect.get_window_extent(renderer)) for bname, rect in bar_records]
    for lab, _, tbb in texts:
        for bname, rbb in bar_bbs:
            if _bboxes_overlap(tbb, rbb, tol_px=-2.0):
                raise AssertionError(f"[{name}] Text {lab} collides with bar {bname} | {tbb} vs {rbb}")

    # 4. Text-vs-rail-segment check
    for lab, txt, tbb in texts:
        if getattr(txt, "_on_rail_badge", False):
            continue
        tx0, ty0, tx1, ty1 = tbb.x0 - 2.0, tbb.y0 - 2.0, tbb.x1 + 2.0, tbb.y1 + 2.0
        for rname, ax, p0, p1 in rail_segments:
            q0 = ax.transData.transform(p0)
            q1 = ax.transData.transform(p1)
            if _seg_intersects_aabb(q0[0], q0[1], q1[0], q1[1], tx0, ty0, tx1, ty1):
                raise AssertionError(f"[{name}] Text {lab} collides with rail {rname}")

    print(
        f"ZERO-OVERLAP PASS [{name}]: {len(texts)} texts, {len(node_bbs)} nodes/cards, "
        f"{len(bar_bbs)} bars, {len(rail_segments)} rail segments checked — "
        f"0 text overlaps, 0 box overlaps, 0 bar/rail hits, all inner texts >= 6px inside boxes, 0 clips"
    )


def atomic_savefig(fig: plt.Figure, stem: str, node_records: list, bar_records: list, rail_segments: list) -> list[str]:
    assert_schematic_no_overlaps(fig, stem, node_records, bar_records, rail_segments)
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


# ------------------------- Visual primitive helpers -------------------------

def add_row_container(ax: plt.Axes, header: str, accent_col: str) -> None:
    ax.set_xlim(0.0, 24.0)
    ax.set_ylim(0.0, 5.75)
    ax.axis("off")
    # Rounded row background frame
    bg = FancyBboxPatch(
        (0.18, 0.10), 23.64, 5.52,
        boxstyle="round,pad=0.0,rounding_size=0.22",
        facecolor="#FAFBFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=0,
    )
    ax.add_patch(bg)
    # Left colored accent strip
    strip = FancyBboxPatch(
        (0.18, 0.10), 0.28, 5.52,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=accent_col, edgecolor="none", zorder=1,
    )
    ax.add_patch(strip)
    # Row header at top-left
    ax.text(0.75, 5.20, header, fontsize=12.0, fontweight="bold", color=accent_col, ha="left", va="center", zorder=5)
    # Subtle vertical dashed divider before Col 4 (16k Outcome Card)
    ax.plot([17.92, 17.92], [0.38, 5.25], color="#CBD5E1", linestyle="--", linewidth=1.2, zorder=1)


def add_spectrum_node(
    ax: plt.Axes,
    x0: float,
    w: float,
    title: str,
    bottom_line: str,
    bar_heights: list[float],
    bar_colors: list[str],
    spike_idx: int | None,
    spike_label: str | None,
    fc: str,
    ec: str,
    title_col: str,
    node_records: list,
    bar_records: list,
    tag: str,
) -> None:
    y0, h = 1.25, 2.55
    patch = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2,
    )
    ax.add_patch(patch)
    xc = x0 + w / 2.0
    t_top = ax.text(xc, 3.48, title, fontsize=10.6, fontweight="bold", color=title_col, ha="center", va="center", zorder=5)
    t_bot = ax.text(xc, 1.54, bottom_line, fontsize=9.2, fontweight="bold", color="#334155", ha="center", va="center", zorder=5)
    kids = [t_top, t_bot]

    # Miniature 9-bar channel-energy spectrum inside y in [1.92, 2.90]
    n_bars = len(bar_heights)
    pad_x = 0.36
    avail_w = w - 2 * pad_x
    step_x = avail_w / n_bars
    bw = step_x * 0.64
    base_y = 1.92
    max_bar_h = 0.96

    ax.plot([x0 + pad_x - 0.08, x0 + w - pad_x + 0.08], [base_y, base_y], color="#64748B", linewidth=1.0, zorder=3)

    for i, (bh, bc) in enumerate(zip(bar_heights, bar_colors)):
        bx = x0 + pad_x + i * step_x + (step_x - bw) / 2.0
        rect = Rectangle((bx, base_y), bw, bh * max_bar_h, facecolor=bc, edgecolor="none", zorder=4)
        ax.add_patch(rect)
        bar_records.append((f"{tag}.bar{i}", rect))
        if spike_idx is not None and i == spike_idx and spike_label:
            # Place spike label cleanly to the right of spike top so it has huge clearance from title!
            t_sp = ax.text(
                bx + bw + 0.14, base_y + bh * max_bar_h - 0.14, spike_label,
                fontsize=9.2, fontweight="bold", color=bc, ha="left", va="center", zorder=5,
            )
            kids.append(t_sp)

    node_records.append((tag, patch, kids))


def add_lm_head_node(
    ax: plt.Axes,
    x0: float,
    w: float,
    vocab_sz: int,
    bottom_line: str,
    aligned: bool,
    fc: str,
    ec: str,
    title_col: str,
    node_records: list,
    bar_records: list,
    tag: str,
) -> None:
    y0, h = 1.25, 2.55
    patch = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2,
    )
    ax.add_patch(patch)
    xc = x0 + w / 2.0
    t_top = ax.text(xc, 3.48, f"LM Head W ({vocab_sz:,} rows)", fontsize=10.2, fontweight="bold", color=title_col, ha="center", va="center", zorder=5)
    t_bot = ax.text(xc, 1.54, bottom_line, fontsize=9.2, fontweight="bold", color="#334155", ha="center", va="center", zorder=5)
    kids = [t_top, t_bot]

    # Bipolar horizontal bars around vertical zero line at x = xc
    ax.plot([xc, xc], [1.90, 3.12], color="#64748B", linewidth=1.1, linestyle=":", zorder=3)
    bar_h = 0.34
    if aligned:
        r_pos = Rectangle((xc + 0.06, 2.66), w * 0.35, bar_h, facecolor=C_POS, alpha=0.88, zorder=4)
        r_neg = Rectangle((xc - 0.06 - w * 0.35, 2.06), w * 0.35, bar_h, facecolor=C_NEG, alpha=0.88, zorder=4)
        t_pos = ax.text(xc - 0.18, 2.83, "g4: a_j > 0", fontsize=9.0, fontweight="bold", color=C_POS, ha="right", va="center", zorder=5)
        t_neg = ax.text(xc + 0.18, 2.23, "g0: a_j < 0", fontsize=9.0, fontweight="bold", color=C_NEG, ha="left", va="center", zorder=5)
    else:
        r_pos = Rectangle((xc + 0.06, 2.66), w * 0.13, bar_h, facecolor=C_MUTE, alpha=0.75, zorder=4)
        r_neg = Rectangle((xc - 0.06 - w * 0.13, 2.06), w * 0.13, bar_h, facecolor=C_MUTE, alpha=0.75, zorder=4)
        t_pos = ax.text(xc - 0.18, 2.83, "g4 ≈ 0", fontsize=9.0, fontweight="bold", color="#64748B", ha="right", va="center", zorder=5)
        t_neg = ax.text(xc + 0.18, 2.23, "g0 ≈ 0", fontsize=9.0, fontweight="bold", color="#64748B", ha="left", va="center", zorder=5)

    ax.add_patch(r_pos)
    ax.add_patch(r_neg)
    bar_records.append((f"{tag}.bipolar_pos", r_pos))
    bar_records.append((f"{tag}.bipolar_neg", r_neg))
    kids.extend([t_pos, t_neg])
    node_records.append((tag, patch, kids))


def add_outcome_card(
    ax: plt.Axes,
    title: str,
    lines: list[str],
    fc: str,
    ec: str,
    title_col: str,
    node_records: list,
    tag: str,
) -> None:
    x0, y0, w, h = 18.20, 0.52, 5.38, 4.10
    patch = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2,
    )
    ax.add_patch(patch)
    xc = x0 + w / 2.0
    t_hd = ax.text(xc, y0 + h - 0.52, title, fontsize=9.8, fontweight="bold", color=title_col, ha="center", va="center", zorder=5)
    t_bd = ax.text(
        x0 + 0.28, y0 + h - 1.12, "\n".join(lines),
        fontsize=9.3, color="#1E293B", ha="left", va="top", linespacing=1.62, zorder=5,
    )
    node_records.append((tag, patch, [t_hd, t_bd]))


def draw_rail(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    col: str,
    ls: str,
    rail_segments: list,
    rtag: str,
) -> None:
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        rail_segments.append((f"{rtag}.s{i}", ax, p0, p1))
        if i < len(pts) - 2:
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, linestyle=ls, linewidth=2.1, zorder=3)
        else:
            ax.annotate(
                "", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.1, linestyle=ls, mutation_scale=14),
                zorder=3,
            )


# ------------------------- Main figure builder -------------------------

def build_figure(g3: dict, data: dict) -> list[str]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    i16 = g3["xs"].index(16000)
    tags = g3["tags"]
    vdual = g3["val_16000_dual"]
    diag = g3["sign_frac_diagnostic"]
    vocab_sz = int(data["labels.prefix_proxy_16k"]["vocab"])

    # Verified 16k values loaded programmatically (ZERO hardcoded experimental numbers)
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

    gm_val = vdual["gm"]["periodic_0"]
    dt_val = vdual["lmdetach_gm"]["periodic_0"]
    idh_val = vdual["idh"]["periodic_0"]
    hd_val = vdual["hadlmh_gm"]["periodic_0"]
    dt_mu_rms = tags["|mu|/rms h"]["lmdetach_gm"][i16]
    gm_spr = tags["shift-free spread (logZ - mean)"]["gm"][i16]
    hd_spr = tags["shift-free spread (logZ - mean)"]["hadlmh_gm"][i16]

    gm_pnev = tags["p never"]["gm"][i16]
    dt_pnev = tags["p never"]["lmdetach_gm"][i16]
    hd_pnev = tags["p never"]["hadlmh_gm"][i16]

    pp_gm, pn_gm = tags["push pos u"]["gm"][i16], tags["push neg u"]["gm"][i16]
    pp_dt, pn_dt = tags["push pos u"]["lmdetach_gm"][i16], tags["push neg u"]["lmdetach_gm"][i16]
    pp_hd, pn_hd = tags["push pos u"]["hadlmh_gm"][i16], tags["push neg u"]["hadlmh_gm"][i16]

    gm_g4_lo = min(diag["gm"]["g4_share_pos_win_2k_to_16k"] + diag["gm"]["g4_share_neg_win_2k_to_16k"]) * 100
    gm_g4_hi = max(diag["gm"]["g4_share_pos_win_2k_to_16k"] + diag["gm"]["g4_share_neg_win_2k_to_16k"]) * 100
    hd_g4_lo = min(diag["hadlmh_gm"]["g4_share_pos_win_2k_to_16k"] + diag["hadlmh_gm"]["g4_share_neg_win_2k_to_16k"]) * 100
    hd_g4_hi = max(diag["hadlmh_gm"]["g4_share_pos_win_2k_to_16k"] + diag["hadlmh_gm"]["g4_share_neg_win_2k_to_16k"]) * 100

    ab_ratios_gm = [1.0 / v for v in tags["u |B|/|A|"]["gm"]]
    ab_lo, ab_hi = min(ab_ratios_gm), max(ab_ratios_gm)

    max_net_dt_ge3k = max(
        abs(tags["push pos u"]["lmdetach_gm"][i] + tags["push neg u"]["lmdetach_gm"][i])
        for i, step in enumerate(g3["xs"])
        if step >= 3000
    )

    fig, axes = plt.subplots(3, 1, figsize=(13.8, 10.6), gridspec_kw={"hspace": 0.14})
    fig.subplots_adjust(left=0.015, right=0.985, top=0.91, bottom=0.015, hspace=0.14)

    fig.suptitle(
        "Incoherent Feedback: Visual Mechanism of Residual Channel Concentration, Detach & Hadamard Relocation",
        y=0.962, fontsize=14.0, fontweight="bold",
    )

    node_records: list = []
    bar_records: list = []
    rail_segments: list = []

    h_spike = [0.15, 0.19, 0.13, 0.17, 0.96, 0.16, 0.20, 0.14, 0.16]
    h_flat = [0.22, 0.26, 0.20, 0.25, 0.28, 0.21, 0.27, 0.19, 0.24]

    # ================== Row A: Baseline (_gm) ==================
    ax = axes[0]
    add_row_container(ax, "(A) Baseline (_gm) — Closed Feedback Loop", C_GM)

    # Col 1: Residual Stream (red spike ch 903)
    add_spectrum_node(
        ax, 0.75, 4.70, "Residual Stream h_res",
        f"L24 top-1 = {gm_top1:.3f}  ·  max = {gm_max:.1f}",
        h_spike, [C_MUTE] * 4 + [C_GM_SPIKE] + [C_MUTE] * 4,
        spike_idx=4, spike_label=f"ch {gm_idx}",
        fc="#FFFFFF", ec=C_GM, title_col=C_GM,
        node_records=node_records, bar_records=bar_records, tag="A.res",
    )

    # Col 2: Same Coordinate Basis pill + connecting arrows
    op_a = FancyBboxPatch(
        (6.45, 1.98), 5.05, 1.08,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.4, zorder=3,
    )
    ax.add_patch(op_a)
    ta1 = ax.text(8.975, 2.68, "Same Coordinate Basis", fontsize=10.2, fontweight="bold", color=C_GM, ha="center", va="center", zorder=5)
    ta2 = ax.text(8.975, 2.26, "h_head = h_res  (no rotation)", fontsize=9.0, color="#475569", ha="center", va="center", zorder=5)
    node_records.append(("A.op", op_a, [ta1, ta2]))
    draw_rail(ax, [(5.52, 2.52), (6.38, 2.52)], C_GM, "-", rail_segments, "A.midL")
    draw_rail(ax, [(11.57, 2.52), (12.38, 2.52)], C_GM, "-", rail_segments, "A.midR")

    # Col 3: LM Head W
    add_lm_head_node(
        ax, 12.45, 5.10, vocab_sz,
        f"p never = {gm_pnev:.1e}",
        aligned=True, fc="#FFFFFF", ec=C_GM, title_col=C_GM,
        node_records=node_records, bar_records=bar_records, tag="A.head",
    )

    # Top & Bottom feedback rails (Cols 1..3 only)
    draw_rail(ax, [(3.10, 3.84), (3.10, 4.24), (15.00, 4.24), (15.00, 3.84)], C_GM, "-", rail_segments, "A.top")
    ax.text(
        9.05, 4.58,
        f"Term A: (p̄ − f̂) μ̂ dominates Term B {ab_lo:.0f}–{ab_hi:.0f}× along u",
        fontsize=9.6, fontweight="bold", color=C_GM, ha="center", va="center",
    )
    draw_rail(ax, [(15.00, 1.21), (15.00, 0.78), (3.10, 0.78), (3.10, 1.21)], C_GM, "-", rail_segments, "A.bot")
    ax.text(
        9.05, 0.38,
        f"Trunk push @16k: {pp_gm:+.4f} / {pn_gm:+.4f}   (g4 carries {gm_g4_lo:.0f}–{gm_g4_hi:.0f}%)",
        fontsize=9.4, fontweight="bold", color=C_GM, ha="center", va="center",
    )

    # Col 4: 16k Outcome Card
    add_outcome_card(
        ax, "16k Outcome (Baseline)",
        [
            f"• Val loss: {gm_val:.4f} (periodic)",
            f"• Bus locked on ch {gm_idx}",
            f"  mu top-1 = {gm_hb:.4f}, max {gm_max:.1f}",
            f"• Shift-free spread: {gm_spr:.2f} nat",
        ],
        fc="#F1F5F9", ec="#94A3B8", title_col=C_GM, node_records=node_records, tag="A.out",
    )

    # ================== Row B: Detach-only (_lmdetach_gm) ==================
    ax = axes[1]
    add_row_container(ax, "(B) Detach-only (_lmdetach_gm) — Cut Term A (Loop Broken)", C_DET)

    # Col 1: Residual Stream (flat orange bars)
    add_spectrum_node(
        ax, 0.75, 4.70, "Residual Stream h_res",
        f"L24 top-1 = {dt_top1:.4f}  ·  max = {dt_max:.1f}",
        h_flat, [C_DET_BAR] * 9, spike_idx=None, spike_label=None,
        fc="#FFF7ED", ec=C_DET, title_col=C_DET,
        node_records=node_records, bar_records=bar_records, tag="B.res",
    )

    # Col 2: Detach operator box
    op_b = FancyBboxPatch(
        (6.65, 1.88), 4.65, 1.28,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor="#FFEDD5", edgecolor=C_DET, linewidth=1.7, zorder=3,
    )
    ax.add_patch(op_b)
    tb1 = ax.text(8.975, 2.74, "h − sg(μ̂)", fontsize=11.4, fontweight="bold", color="#9A3412", ha="center", va="center", zorder=5)
    tb2 = ax.text(8.975, 2.24, "head weight grad only (no bias)", fontsize=9.2, color="#7C2D12", ha="center", va="center", zorder=5)
    node_records.append(("B.op", op_b, [tb1, tb2]))
    draw_rail(ax, [(5.52, 2.52), (6.58, 2.52)], C_DET, "-", rail_segments, "B.midL")
    draw_rail(ax, [(11.37, 2.52), (12.38, 2.52)], C_DET, "-", rail_segments, "B.midR")

    # Col 3: LM Head W (muted unaligned)
    add_lm_head_node(
        ax, 12.45, 5.10, vocab_sz,
        f"p never = {dt_pnev:.1e} ({dt_pnev / gm_pnev:.1f}× worse)",
        aligned=False, fc="#FFF7ED", ec=C_DET, title_col=C_DET,
        node_records=node_records, bar_records=bar_records, tag="B.head",
    )

    # Top (broken dashed + red X) & Bottom rails
    draw_rail(ax, [(3.10, 3.84), (3.10, 4.24), (15.00, 4.24), (15.00, 3.84)], C_DET, "--", rail_segments, "B.top")
    tx = ax.text(
        8.975, 4.24, "✕", color="#DC2626", fontsize=14.0, fontweight="bold", ha="center", va="center", zorder=6,
        bbox=dict(boxstyle="circle,pad=0.12", facecolor="white", edgecolor="#DC2626", lw=1.5),
    )
    tx._on_rail_badge = True
    ax.text(
        13.20, 4.60,
        "Term A cut via sg(μ̂)",
        fontsize=9.6, fontweight="bold", color=C_DET, ha="center", va="center",
    )
    draw_rail(ax, [(15.00, 1.21), (15.00, 0.78), (3.10, 0.78), (3.10, 1.21)], C_DET, "--", rail_segments, "B.bot")
    ax.text(
        9.05, 0.38,
        f"Flipped push: {pp_dt:+.4f} / {pn_dt:+.4f}   (non-decaying, |net| ≤ {max_net_dt_ge3k:.4f})",
        fontsize=9.4, fontweight="bold", color=C_DET, ha="center", va="center",
    )

    # Col 4: 16k Outcome Card
    add_outcome_card(
        ax, "16k Outcome (Mechanism Probe)",
        [
            f"• Val: {dt_val:.4f} ({dt_val - gm_val:+.4f} ≈ _idh {idh_val:.4f})",
            f"• Both bases flat: hb = rb = {dt_hb:.4f}",
            f"• Shared |μ̂|/rms = {dt_mu_rms:.1f} persists",
            "• Proves demand route; not remedy",
        ],
        fc="#FFEDD5", ec=C_DET, title_col="#9A3412", node_records=node_records, tag="B.out",
    )

    # ================== Row C: Hadamard (_hadlmh_gm) ==================
    ax = axes[2]
    add_row_container(ax, "(C) Hadamard (_hadlmh_gm) — Incoherent Feedback (Basis Split)", C_HAD)

    # Col 1: Residual Stream (flat blue bars)
    add_spectrum_node(
        ax, 0.75, 4.70, "Residual Stream h_res",
        f"rb = {hd_rb:.4f}  ·  max = {hd_max:.1f}",
        h_flat, [C_HAD_BAR] * 9, spike_idx=None, spike_label=None,
        fc="#EFF6FF", ec=C_HAD, title_col=C_HAD,
        node_records=node_records, bar_records=bar_records, tag="C.res",
    )

    # Col 2: Bold square H + Head-Basis spectrum box (ch 862 spike!)
    op_h = FancyBboxPatch(
        (5.95, 1.98), 1.15, 1.08,
        boxstyle="round,pad=0.0,rounding_size=0.16",
        facecolor=C_HAD, edgecolor="#0C4A6E", linewidth=1.6, zorder=3,
    )
    ax.add_patch(op_h)
    th_txt = ax.text(6.525, 2.52, "H", fontsize=16.0, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    node_records.append(("C.opH", op_h, [th_txt]))
    draw_rail(ax, [(5.52, 2.52), (5.88, 2.52)], C_HAD, "-", rail_segments, "C.mid1")
    draw_rail(ax, [(7.17, 2.52), (7.52, 2.52)], C_HAD, "-", rail_segments, "C.mid2")

    add_spectrum_node(
        ax, 7.60, 4.30, "Head Basis H h_res",
        f"hb = {hd_hb:.4f}  ({split_x:.1f}× split)",
        h_spike, [C_MUTE] * 4 + [C_HAD] + [C_MUTE] * 4,
        spike_idx=4, spike_label=f"ch {hd_idx}",
        fc="#FFFFFF", ec=C_HAD, title_col=C_HAD,
        node_records=node_records, bar_records=bar_records, tag="C.hbasis",
    )
    draw_rail(ax, [(11.97, 2.52), (12.38, 2.52)], C_HAD, "-", rail_segments, "C.mid3")

    # Col 3: LM Head W (intact bipolar alignment)
    add_lm_head_node(
        ax, 12.45, 5.10, vocab_sz,
        f"p never = {hd_pnev:.1e} (matches base)",
        aligned=True, fc="#FFFFFF", ec=C_HAD, title_col=C_HAD,
        node_records=node_records, bar_records=bar_records, tag="C.head",
    )

    # Top rail confined post-H (Head Basis -> LM Head)
    draw_rail(ax, [(9.75, 3.84), (9.75, 4.24), (15.00, 4.24), (15.00, 3.84)], C_HAD, "-", rail_segments, "C.top")
    ax.text(
        12.38, 4.58,
        "Term A intact after H (confined to head basis)",
        fontsize=9.4, fontweight="bold", color=C_HAD, ha="center", va="center",
    )

    # Bottom return rail passing through bold blue H^T badge at x in [5.95, 7.10], y in [0.46, 1.06]
    op_ht = FancyBboxPatch(
        (5.95, 0.46), 1.15, 0.60,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=C_HAD, edgecolor="#0C4A6E", linewidth=1.4, zorder=4,
    )
    ax.add_patch(op_ht)
    tht = ax.text(6.525, 0.76, "Hᵀ", fontsize=11.5, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    node_records.append(("C.opHT", op_ht, [tht]))
    draw_rail(ax, [(15.00, 1.21), (15.00, 0.76), (7.17, 0.76)], C_HAD, "-", rail_segments, "C.botR")
    draw_rail(ax, [(5.88, 0.76), (3.10, 0.76), (3.10, 1.21)], C_HAD, "-", rail_segments, "C.botL")
    ax.text(
        12.20, 0.36,
        f"Hᵀ decoheres return push ({pp_hd:+.4f} / {pn_hd:+.4f}, g4 {hd_g4_lo:.0f}–{hd_g4_hi:.0f}%)",
        fontsize=9.2, fontweight="bold", color=C_HAD, ha="center", va="center",
    )

    # Col 4: 16k Outcome Card
    add_outcome_card(
        ax, "16k Outcome (Zero-Cost Remedy)",
        [
            f"• Val: {hd_val:.4f} ({hd_val - gm_val:+.4f}; 0 params)",
            f"• hb/rb = {split_x:.1f}× split (ch {hd_idx})",
            f"• L24 top-1 {hd_top1:.4f} ({gm_top1 / hd_top1:.0f}× lower)",
            f"• Spread {hd_spr:.2f} ≈ {gm_spr:.2f}; W → W H",
        ],
        fc="#DBEAFE", ec=C_HAD, title_col="#075985", node_records=node_records, tag="C.out",
    )

    return atomic_savefig(fig, "idh_grad_schematic", node_records, bar_records, rail_segments)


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
    print(f"OK: {len(written)} files written, 0 matplotlib warnings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
