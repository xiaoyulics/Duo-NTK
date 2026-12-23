"""
Generates an authentic Excalidraw / GoodNotes Hand-Sketched Architecture Diagram for Duo-NTK:
  - Dot-grid warm sketchbook paper (#FCFBF7)
  - True Rough.js-style multi-pass bowed cubic Bezier ink strokes with slight corner overshoots
  - 45-degree colored-pencil / marker hachure shading & chisel-tip highlighter swooshes
  - Native macOS hand-lettering typography (Noteworthy, Chalkboard SE, Bradley Hand)
  - Hand-drawn circled 1/2/3 badges, lightning bolt, paper airplane, flashlight, & checkmark!
  - Exports lossless vector PDF (`fig0_duontk_architecture.pdf`) + high-DPI PNG (`fig0_duontk_architecture.png`)
"""

import os
import math
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.patches as mpatches
from matplotlib import font_manager as fm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "paper", "figures")
ART_DIR = os.path.join(ROOT, "assets")
os.makedirs(ART_DIR, exist_ok=True)

NOTEWORTHY_PATH = "/System/Library/Fonts/Noteworthy.ttc"
BRADLEY_PATH = "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf"
CHALK_PATH = "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc"

f_title = fm.FontProperties(fname=NOTEWORTHY_PATH, weight="bold") if os.path.exists(NOTEWORTHY_PATH) else fm.FontProperties(family="sans-serif", weight="bold")
f_hand  = fm.FontProperties(fname=CHALK_PATH) if os.path.exists(CHALK_PATH) else f_title
f_note  = fm.FontProperties(fname=BRADLEY_PATH) if os.path.exists(BRADLEY_PATH) else f_hand
f_mono  = fm.FontProperties(fname="/System/Library/Fonts/Menlo.ttc") if os.path.exists("/System/Library/Fonts/Menlo.ttc") else fm.FontProperties(family="monospace")

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["mathtext.fontset"] = "cm"

PAPER_BG   = "#FCFBF7"
DOT_GRID   = "#DFDBD0"
INK        = "#262522"
INK_SOFT   = "#5C5850"
INK_MUTED  = "#8E897E"

BLUE_INK   = "#1E4E8C"
BLUE_MARK  = "#6C9BD2"
RED_INK    = "#C0392B"
RED_MARK   = "#E88375"
GOLD_HIGH  = "#FCE265"
AMBER_INK  = "#9C5700"
GREEN_INK  = "#1E7E48"

rng = np.random.default_rng(202608)


def rough_segment(ax, x1, y1, x2, y2, color=INK, lw=1.35, roughness=0.028, passes=2, alpha=0.92, ls="-", zorder=4):
    length = math.hypot(x2 - x1, y2 - y1)
    amp = roughness * min(1.3, max(0.25, length * 0.22))
    for p in range(passes):
        ox1, oy1 = rng.normal(0, amp * 0.45), rng.normal(0, amp * 0.45)
        ox2, oy2 = rng.normal(0, amp * 0.45), rng.normal(0, amp * 0.45)
        mx1 = x1 + (x2 - x1) * 0.33 + rng.normal(0, amp)
        my1 = y1 + (y2 - y1) * 0.33 + rng.normal(0, amp)
        mx2 = x1 + (x2 - x1) * 0.67 + rng.normal(0, amp)
        my2 = y1 + (y2 - y1) * 0.67 + rng.normal(0, amp)
        verts = [(x1 + ox1, y1 + oy1), (mx1, my1), (mx2, my2), (x2 + ox2, y2 + oy2)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
        ax.add_patch(mpatches.PathPatch(
            Path(verts, codes), facecolor="none", edgecolor=color,
            lw=lw * (1.0 if p == 0 else 0.72), alpha=alpha * (1.0 if p == 0 else 0.68),
            linestyle=ls, capstyle="round", joinstyle="round", zorder=zorder
        ))


def hachure_rect(ax, x, y, w, h, color=BLUE_MARK, spacing=0.14, angle_deg=42, lw=1.05, alpha=0.38, zorder=2):
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad), math.sin(rad)
    nx, ny = -dy, dx
    corners = [(0, 0), (w, 0), (0, h), (w, h)]
    proj = [cx * nx + cy * ny for cx, cy in corners]
    for c in np.arange(min(proj) + spacing * 0.5, max(proj), spacing):
        pts = []
        if abs(ny) > 1e-6:
            for u in (0.0, w):
                v = (c - nx * u) / ny
                if -1e-5 <= v <= h + 1e-5:
                    pts.append((x + u, y + v))
        if abs(nx) > 1e-6:
            for v in (0.0, h):
                u = (c - ny * v) / nx
                if 1e-5 < u < w - 1e-5:
                    pts.append((x + u, y + v))
        if len(pts) >= 2:
            rough_segment(ax, pts[0][0], pts[0][1], pts[1][0], pts[1][1],
                          color=color, lw=lw, roughness=0.018, passes=1, alpha=alpha, zorder=zorder)


def rough_box(ax, x, y, w, h, stroke=INK, fill_bg=None, hatch_color=None, hatch_spacing=0.15,
              lw=1.4, roughness=0.026, passes=2, ls="-", zorder=4):
    if fill_bg is not None:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=fill_bg, edgecolor="none", zorder=zorder - 2
        ))
    if hatch_color is not None:
        hachure_rect(ax, x + 0.02, y + 0.02, w - 0.04, h - 0.04, color=hatch_color, spacing=hatch_spacing, zorder=zorder - 1)
    ov = 0.022
    rough_segment(ax, x - ov, y, x + w + ov, y, color=stroke, lw=lw, roughness=roughness, passes=passes, ls=ls, zorder=zorder)
    rough_segment(ax, x + w, y - ov, x + w, y + h + ov, color=stroke, lw=lw, roughness=roughness, passes=passes, ls=ls, zorder=zorder)
    rough_segment(ax, x + w + ov, y + h, x - ov, y + h, color=stroke, lw=lw, roughness=roughness, passes=passes, ls=ls, zorder=zorder)
    rough_segment(ax, x, y + h + ov, x, y - ov, color=stroke, lw=lw, roughness=roughness, passes=passes, ls=ls, zorder=zorder)


def rough_circle(ax, cx, cy, r, stroke=INK, fill_bg=None, lw=1.35, passes=2, zorder=4):
    if fill_bg is not None:
        ax.add_patch(mpatches.Circle((cx, cy), r * 0.98, facecolor=fill_bg, edgecolor="none", zorder=zorder - 1))
    for p in range(passes):
        angles = np.linspace(0, 2 * np.pi * 1.04, 28) + rng.uniform(0, 0.5)
        rr = r + rng.normal(0, r * 0.032, size=len(angles))
        ax.plot(cx + rr * np.cos(angles), cy + rr * np.sin(angles),
                color=stroke, lw=lw * (1.0 if p == 0 else 0.7), alpha=0.92 if p == 0 else 0.6,
                solid_capstyle="round", zorder=zorder)


def highlighter_stroke(ax, x1, y1, x2, y2, color=GOLD_HIGH, width=10.5, alpha=0.58, zorder=2):
    mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5 + rng.uniform(-0.02, 0.02)
    ax.add_patch(mpatches.PathPatch(
        Path([(x1, y1), (mx, my + 0.025), (x2, y2)], [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
        facecolor="none", edgecolor=color, lw=width, alpha=alpha, capstyle="butt", zorder=zorder
    ))


def rough_arrow(ax, pts, color=INK, lw=1.45, head_len=0.16, ls="-", zorder=5):
    for i in range(len(pts) - 1):
        rough_segment(ax, pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1],
                      color=color, lw=lw, roughness=0.022, passes=2 if ls == "-" else 1, ls=ls, zorder=zorder)
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    for wing in (2.62, -2.62):
        rough_segment(ax, x2, y2, x2 + head_len * math.cos(ang + wing), y2 + head_len * math.sin(ang + wing),
                      color=color, lw=lw * 1.05, roughness=0.012, passes=2, zorder=zorder + 1)


def rough_curved_arrow(ax, x1, y1, x2, y2, bend=0.28, color=INK, lw=1.45, head_len=0.16, zorder=5):
    mx = (x1 + x2) * 0.5 - (y2 - y1) * bend
    my = (y1 + y2) * 0.5 + (x2 - x1) * bend
    t = np.linspace(0, 1, 18)
    for p in range(2):
        jx, jy = rng.normal(0, 0.012), rng.normal(0, 0.012)
        xs = (1 - t)**2 * x1 + 2 * (1 - t) * t * (mx + jx) + t**2 * x2
        ys = (1 - t)**2 * y1 + 2 * (1 - t) * t * (my + jy) + t**2 * y2
        ax.plot(xs, ys, color=color, lw=lw * (1.0 if p == 0 else 0.68), alpha=0.92 if p == 0 else 0.6,
                solid_capstyle="round", zorder=zorder)
    ang = math.atan2(y2 - my, x2 - mx)
    for wing in (2.60, -2.60):
        rough_segment(ax, x2, y2, x2 + head_len * math.cos(ang + wing), y2 + head_len * math.sin(ang + wing),
                      color=color, lw=lw, roughness=0.01, passes=2, zorder=zorder + 1)


def draw_step_badge(ax, cx, cy, num_str, bg=GOLD_HIGH, stroke=INK):
    rough_circle(ax, cx, cy, 0.22, stroke=stroke, fill_bg=bg, lw=1.35, zorder=6)
    ax.text(cx, cy - 0.01, num_str, ha="center", va="center", fontproperties=f_title, fontsize=10.5, color=stroke, zorder=7)


def draw_lightning(ax, cx, cy, scale=1.0, zorder=6):
    pts = [
        (cx + 0.05 * scale, cy + 0.18 * scale),
        (cx - 0.11 * scale, cy + 0.01 * scale),
        (cx + 0.01 * scale, cy + 0.01 * scale),
        (cx - 0.06 * scale, cy - 0.18 * scale),
        (cx + 0.12 * scale, cy + 0.02 * scale),
        (cx + 0.01 * scale, cy + 0.02 * scale),
    ]
    ax.add_patch(mpatches.Polygon(pts, facecolor=GOLD_HIGH, edgecolor=AMBER_INK, lw=1.1, joinstyle="round", zorder=zorder))


def draw_checkmark(ax, cx, cy, color=GREEN_INK, zorder=7):
    rough_segment(ax, cx - 0.14, cy + 0.01, cx - 0.03, cy - 0.11, color=color, lw=2.1, roughness=0.01, passes=2, zorder=zorder)
    rough_segment(ax, cx - 0.03, cy - 0.11, cx + 0.18, cy + 0.14, color=color, lw=2.1, roughness=0.01, passes=2, zorder=zorder)


def draw_paper_plane(ax, cx, cy, color=AMBER_INK, zorder=6):
    pts = [(cx - 0.22, cy + 0.11), (cx + 0.24, cy), (cx - 0.18, cy - 0.13), (cx - 0.08, cy - 0.01)]
    ax.add_patch(mpatches.Polygon(pts, facecolor="#FFF6C4", edgecolor=color, lw=1.15, joinstyle="round", zorder=zorder))
    rough_segment(ax, cx - 0.08, cy - 0.01, cx + 0.22, cy, color=color, lw=0.9, passes=1, zorder=zorder + 1)


# ============================================================================
# BUILD THE SKETCHBOOK CANVAS (22.0 x 9.2 Units)
# ============================================================================
fig, ax = plt.subplots(figsize=(16.5, 6.9), dpi=300)
W, H = 22.0, 9.25
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
fig.patch.set_facecolor(PAPER_BG)

# Dot-Grid Sketchbook Page
gx, gy = np.meshgrid(np.arange(0.35, W, 0.45), np.arange(0.35, H, 0.45))
ax.scatter(gx.ravel(), gy.ravel(), s=1.8, color=DOT_GRID, alpha=0.85, zorder=0)

rough_segment(ax, 5.45, 0.35, 5.45, 8.20, color=INK_MUTED, lw=1.0, ls="--", passes=1, alpha=0.55, zorder=1)
rough_segment(ax, 16.35, 0.35, 16.35, 8.20, color=INK_MUTED, lw=1.0, ls="--", passes=1, alpha=0.55, zorder=1)

# ============================================================================
# HAND-DRAWN NUMBERED SECTION HEADERS (ZERO MISSING GLYPHS!)
# ============================================================================
highlighter_stroke(ax, 0.92, 8.08, 4.70, 8.08, color=GOLD_HIGH, width=11, alpha=0.55)
draw_step_badge(ax, 0.64, 8.09, "1", bg=GOLD_HIGH, stroke=INK)
ax.text(0.96, 8.00, "Long Doc & Two Head Types", fontproperties=f_title, fontsize=12.2, color=INK, zorder=6)

highlighter_stroke(ax, 6.46, 8.08, 12.95, 8.08, color="#DCE9F8", width=11, alpha=0.85)
draw_step_badge(ax, 6.18, 8.09, "2", bg="#DCE9F8", stroke=BLUE_INK)
ax.text(6.50, 8.00, "Duo-NTK Dual-Regime Sketchbook", fontproperties=f_title, fontsize=12.2, color=INK, zorder=6)

highlighter_stroke(ax, 17.26, 8.08, 20.92, 8.08, color=GOLD_HIGH, width=11, alpha=0.55)
draw_step_badge(ax, 16.98, 8.09, "3", bg=GOLD_HIGH, stroke=INK)
ax.text(17.30, 8.00, "Exact LSE Mixer & Answer", fontproperties=f_title, fontsize=12.2, color=INK, zorder=6)

# Overhead Swooping Express Bridge (Lands at x = 21.32, completely clear of Header 3!)
rough_arrow(ax, [(4.68, 7.36), (4.68, 8.80), (21.32, 8.80), (21.32, 7.58)], color=AMBER_INK, lw=1.5, zorder=5)
ax.add_patch(mpatches.FancyBboxPatch((8.10, 8.58), 8.25, 0.42, boxstyle="round,pad=0.04", facecolor=PAPER_BG, edgecolor="none", zorder=5))
highlighter_stroke(ax, 8.65, 8.78, 16.20, 8.78, color=GOLD_HIGH, width=9, alpha=0.50, zorder=5)
draw_paper_plane(ax, 8.35, 8.80, color=AMBER_INK, zorder=6)
ax.text(12.48, 8.70, "VIP Express Pass: Sink (32) + Tail (64)  -->  Keep Exact!",
        ha="center", fontproperties=f_hand, fontsize=9.6, color=AMBER_INK, zorder=6)


# ============================================================================
# COLUMN 1: PAPER CHUNKS, POCKET WATCHES, & DOODLE HEATMAPS
# ============================================================================
ax.text(0.45, 7.50, "Chunked Document Stream:", fontproperties=f_hand, fontsize=9.4, color=INK_SOFT, zorder=6)

rough_box(ax, 0.45, 6.72, 0.68, 0.60, stroke=AMBER_INK, fill_bg="#FEF5D4", hatch_color=GOLD_HIGH, hatch_spacing=0.14, lw=1.35)
ax.text(0.79, 6.95, "Sink", ha="center", fontproperties=f_hand, fontsize=8.5, color=AMBER_INK, zorder=6)

for bx, lbl, hc in [(1.24, "$I_1$", BLUE_MARK), (1.92, "$I_2$", RED_MARK), (2.60, "$I_3$", BLUE_MARK), (3.62, "$I_C$", RED_MARK)]:
    rough_box(ax, bx, 6.72, 0.58, 0.60, stroke=INK, fill_bg="#FFFFFF", hatch_color=hc, hatch_spacing=0.18, lw=1.25)
    ax.text(bx + 0.29, 6.94, lbl, ha="center", fontsize=9.5, color=INK, zorder=6)
ax.text(3.40, 7.00, "...", ha="center", fontproperties=f_title, fontsize=12, color=INK_SOFT, zorder=6)

rough_box(ax, 4.32, 6.72, 0.72, 0.60, stroke=AMBER_INK, fill_bg="#FEF5D4", hatch_color=GOLD_HIGH, hatch_spacing=0.14, lw=1.35)
ax.text(4.68, 6.95, "Tail", ha="center", fontproperties=f_hand, fontsize=8.5, color=AMBER_INK, zorder=6)

# --- 1B: Cute Hand-Drawn Pocket Watches ---
rough_segment(ax, 0.45, 6.42, 5.10, 6.42, color=DOT_GRID, lw=1.0, passes=1)
ax.text(0.45, 6.08, "Target-RoPE: Wind clocks to user pos!", fontproperties=f_hand, fontsize=9.3, color=RED_INK, zorder=6)

for cx, ang, t_lbl in [(0.88, 145, "$t_1$"), (1.76, 98, "$t_2$"), (2.64, 52, "$t_3$")]:
    rough_circle(ax, cx, 5.42, 0.31, stroke=INK_SOFT, fill_bg="#F6F4EC", lw=1.2)
    rough_segment(ax, cx - 0.06, 5.76, cx + 0.06, 5.76, color=INK_SOFT, lw=1.3, passes=1)
    rad = math.radians(ang)
    rough_arrow(ax, [(cx, 5.42), (cx + 0.23 * math.cos(rad), 5.42 + 0.23 * math.sin(rad))], color=INK_SOFT, lw=1.2, head_len=0.09)
    ax.text(cx, 4.86, t_lbl, ha="center", fontsize=9, color=INK_MUTED, zorder=6)

rough_curved_arrow(ax, 3.04, 5.52, 3.92, 5.54, bend=-0.30, color=RED_INK, lw=1.4, head_len=0.13)
ax.text(3.48, 5.76, "align!", ha="center", fontproperties=f_note, fontsize=9.8, color=RED_INK, zorder=6)

rough_circle(ax, 4.38, 5.42, 0.34, stroke=RED_INK, fill_bg="#FDECE8", lw=1.5)
rough_segment(ax, 4.30, 5.80, 4.46, 5.80, color=RED_INK, lw=1.5, passes=1)
rough_arrow(ax, [(4.38, 5.42), (4.65, 5.49)], color=RED_INK, lw=1.5, head_len=0.11)
ax.text(4.38, 4.82, r"$\mathcal{R}_p \tilde{q}_t$", ha="center", fontsize=10.5, color=RED_INK, zorder=6)

# --- 1C: Two Hand-Sketched Attention Grids ---
rough_segment(ax, 0.45, 4.54, 5.10, 4.54, color=DOT_GRID, lw=1.0, passes=1)
ax.text(0.45, 4.24, "Two Very Different Head Personalities:", fontproperties=f_hand, fontsize=9.3, color=INK, zorder=6)

gx0, gy0, cell = 0.52, 2.08, 0.27
rough_box(ax, gx0, gy0, 7 * cell, 7 * cell, stroke=BLUE_INK, fill_bg="#F6F9FD", lw=1.25)
for r in range(7):
    for c in range(r + 1):
        op = 0.50 if c == 0 else max(0.14, 0.38 - (r - c) * 0.04)
        ax.add_patch(mpatches.Rectangle((gx0 + c * cell + 0.02, gy0 + (6 - r) * cell + 0.02),
                                        cell - 0.04, cell - 0.04, facecolor=BLUE_INK, alpha=op, zorder=3))
wx = np.linspace(gx0, gx0 + 7 * cell, 40)
ax.plot(wx, 1.66 + 0.08 * np.sin((wx - gx0) * 5.0), color=BLUE_INK, lw=1.8, zorder=5)
ax.text(gx0 + 3.5 * cell, 1.24, "65% Streaming", ha="center", fontproperties=f_title, fontsize=10.2, color=BLUE_INK, zorder=6)
ax.text(gx0 + 3.5 * cell, 0.88, '"chill gist vibe ~"', ha="center", fontproperties=f_note, fontsize=9.4, color=INK_SOFT, zorder=6)
ax.text(gx0 + 3.5 * cell, 0.52, "(diffuse cloud)", ha="center", fontproperties=f_hand, fontsize=8.2, color=INK_MUTED, zorder=6)

rx0, ry0 = 2.98, 2.08
rough_box(ax, rx0, ry0, 7 * cell, 7 * cell, stroke=RED_INK, fill_bg="#FFF9F7", lw=1.25)
needles = {(2, 1), (4, 1), (5, 3), (6, 2), (6, 4), (3, 0)}
for r in range(7):
    for c in range(r + 1):
        is_n = (r, c) in needles
        ax.add_patch(mpatches.Rectangle(
            (rx0 + c * cell + 0.02, ry0 + (6 - r) * cell + 0.02),
            cell - 0.04, cell - 0.04,
            facecolor=RED_INK if is_n else "#E8E2D5", alpha=0.88 if is_n else 0.32, zorder=3
        ))
sx = [rx0, rx0 + 0.42, rx0 + 0.54, rx0 + 0.66, rx0 + 1.18, rx0 + 1.30, rx0 + 1.42, rx0 + 7 * cell]
sy = [1.60, 1.60, 1.88, 1.60, 1.60, 1.90, 1.60, 1.60]
ax.plot(sx, sy, color=RED_INK, lw=1.7, zorder=5)
ax.text(rx0 + 3.5 * cell, 1.24, "35% Retrieval", ha="center", fontproperties=f_title, fontsize=10.2, color=RED_INK, zorder=6)
ax.text(rx0 + 3.5 * cell, 0.88, '"sharp fact hunters!"', ha="center", fontproperties=f_note, fontsize=9.4, color=INK_SOFT, zorder=6)
ax.text(rx0 + 3.5 * cell, 0.52, "(verbatim needles)", ha="center", fontproperties=f_hand, fontsize=8.2, color=INK_MUTED, zorder=6)


# ============================================================================
# COLUMN 2A (TOP): STREAMING HEADS — FUNNEL SQUEEZE + STRAINER WAVE FILTER
# ============================================================================
rough_box(ax, 5.95, 4.35, 9.95, 3.35, stroke=BLUE_INK, fill_bg="#F5F8FC", lw=1.55)
ax.text(6.20, 7.30, "2A. Streaming Heads (65%)  -->  Tiny Matrix Operator!", fontproperties=f_title, fontsize=10.8, color=BLUE_INK, zorder=6)
rough_box(ax, 13.55, 7.18, 2.12, 0.38, stroke=BLUE_INK, fill_bg="#E2ECF9", hatch_color=BLUE_MARK, hatch_spacing=0.14, lw=1.2)
ax.text(14.61, 7.30, "0 KV Slots!", ha="center", fontproperties=f_title, fontsize=9.5, color=BLUE_INK, zorder=6)

rough_box(ax, 6.25, 5.42, 0.82, 1.28, stroke=BLUE_INK, fill_bg="#FFFFFF", hatch_color=BLUE_MARK, hatch_spacing=0.13, lw=1.25)
ax.text(6.66, 5.12, "Big KV", ha="center", fontproperties=f_hand, fontsize=8.5, color=INK_SOFT, zorder=6)

funnel_pts = [(7.20, 6.65), (8.00, 6.22), (8.00, 5.88), (7.20, 5.45), (7.20, 6.65)]
ax.add_patch(mpatches.Polygon(funnel_pts[:-1], facecolor="#DCE8F8", edgecolor="none", zorder=2))
for i in range(4):
    rough_segment(ax, funnel_pts[i][0], funnel_pts[i][1], funnel_pts[i+1][0], funnel_pts[i+1][1], color=BLUE_INK, lw=1.2)
rough_arrow(ax, [(7.28, 6.05), (7.92, 6.05)], color=BLUE_INK, lw=1.3, head_len=0.11)
ax.text(7.60, 6.62, "squeeze!", ha="center", fontproperties=f_note, fontsize=9.5, color=BLUE_INK, zorder=6)

rough_box(ax, 8.14, 5.45, 0.36, 1.22, stroke=BLUE_INK, fill_bg="#2B5B9E", lw=1.3)
ax.text(8.32, 6.06, "$A_c$", ha="center", va="center", fontsize=9.5, color="#FFFFFF", fontweight="bold", zorder=6)
ax.text(8.68, 6.06, r"$\times$", ha="center", va="center", fontsize=12, color=BLUE_INK, zorder=6)
rough_box(ax, 8.88, 5.88, 1.48, 0.36, stroke=BLUE_INK, fill_bg="#3A6FB5", lw=1.3)
ax.text(9.62, 6.06, "$B_c$ (r=6)", ha="center", va="center", fontproperties=f_hand, fontsize=8.5, color="#FFFFFF", zorder=6)

ax.text(6.25, 4.66, "Size:", fontproperties=f_hand, fontsize=8.5, color=INK_SOFT, zorder=6)
rough_box(ax, 6.88, 4.62, 3.10, 0.18, stroke=INK_MUTED, fill_bg="#E2DDD2", lw=0.9, passes=1)
rough_box(ax, 6.88, 4.62, 0.24, 0.18, stroke=BLUE_INK, fill_bg=BLUE_INK, lw=1.1, passes=1)
ax.text(8.55, 4.86, ">95% smaller via Cholesky SVD!", ha="center", fontproperties=f_note, fontsize=9.2, color=BLUE_INK, zorder=6)

rough_segment(ax, 10.68, 4.55, 10.68, 7.00, color=BLUE_MARK, lw=1.0, ls="--", passes=1, alpha=0.6)
rough_arrow(ax, [(10.42, 6.06), (10.95, 6.06)], color=BLUE_INK, lw=1.4, head_len=0.13)

ax.text(11.02, 6.82, "Wiener Filter (damps noisy drift):", fontproperties=f_hand, fontsize=8.8, color=INK_SOFT, zorder=6)
nx = [11.02, 11.16, 11.28, 11.42, 11.55, 11.68, 11.82, 11.95]
ny = [5.95, 6.52, 5.42, 6.45, 5.38, 6.36, 5.65, 5.98]
ax.plot(nx, ny, color=RED_INK, lw=1.45, zorder=5)
ax.text(11.48, 5.08, '"zzzt! noise"', ha="center", fontproperties=f_note, fontsize=9.0, color=RED_INK, zorder=6)

rough_box(ax, 12.22, 5.48, 1.82, 0.96, stroke=BLUE_INK, fill_bg="#FFFFFF", hatch_color=GOLD_HIGH, hatch_spacing=0.22, lw=1.35)
ax.text(13.13, 5.96, r"$\gamma_h^* = \frac{R_h^2}{R_h^2 + \eta_h^2}$", ha="center", va="center", fontsize=11.5, color=BLUE_INK, zorder=6)

rough_arrow(ax, [(11.98, 5.96), (12.18, 5.96)], color=BLUE_INK, lw=1.2, head_len=0.10)
rough_arrow(ax, [(14.08, 5.96), (14.34, 5.96)], color=BLUE_INK, lw=1.2, head_len=0.10)

swx = np.linspace(14.38, 15.65, 40)
ax.plot(swx, 5.96 + 0.32 * np.sin((swx - 14.38) * 5.2), color=BLUE_INK, lw=2.3, zorder=5)
ax.text(15.02, 5.08, '"smooth gist!"', ha="center", fontproperties=f_note, fontsize=9.4, color=BLUE_INK, zorder=6)
ax.text(13.35, 4.62, "+ calibrated RoPE log-mass offset", ha="center", fontproperties=f_hand, fontsize=8.2, color=INK_SOFT, zorder=6)


# ============================================================================
# COLUMN 2B (BOTTOM): RETRIEVAL HEADS — STICKY TABS + FLASHLIGHT ROUTER!
# ============================================================================
rough_box(ax, 5.95, 0.42, 9.95, 3.52, stroke=RED_INK, fill_bg="#FDF7F5", lw=1.55)
ax.text(6.20, 3.52, "2B. Retrieval Heads (35%)  -->  Sticky Spans + Flashlight!", fontproperties=f_title, fontsize=10.8, color=RED_INK, zorder=6)
rough_box(ax, 13.05, 3.40, 2.62, 0.38, stroke=RED_INK, fill_bg="#FCE4DF", hatch_color=RED_MARK, hatch_spacing=0.15, lw=1.2)
ax.text(14.36, 3.52, "2.86x More Anchors!", ha="center", fontproperties=f_title, fontsize=9.2, color=RED_INK, zorder=6)

ax.text(6.22, 3.04, "Keep intact 5-gram spans (no averaging!):", fontproperties=f_hand, fontsize=8.6, color=INK_SOFT, zorder=6)
rough_box(ax, 6.88, 1.48, 0.88, 1.32, stroke=RED_INK, fill_bg="#FFF6C4", lw=1.15, passes=1)
rough_box(ax, 8.68, 1.48, 0.88, 1.32, stroke=RED_INK, fill_bg="#FFF6C4", lw=1.15, passes=1)

bar_heights = [0.18, 0.14, 0.22, 0.86, 1.12, 0.96, 0.78, 0.18, 0.13, 0.22, 0.16, 0.88, 1.18, 1.02, 0.82, 0.18, 0.14]
for i, bh in enumerate(bar_heights):
    bx = 6.30 + i * 0.21
    is_peak = (3 <= i <= 6) or (11 <= i <= 14)
    ax.add_patch(mpatches.Rectangle((bx, 1.50), 0.13, bh, facecolor=RED_INK if is_peak else INK_MUTED,
                                    alpha=0.88 if is_peak else 0.45, zorder=4))
rough_segment(ax, 6.24, 1.50, 10.02, 1.50, color=INK, lw=1.2, passes=1)

highlighter_stroke(ax, 6.86, 1.18, 7.82, 1.18, color=GOLD_HIGH, width=8, alpha=0.65)
ax.text(7.34, 1.12, '"Atacama"', ha="center", fontproperties=f_mono, fontsize=8.2, color=RED_INK, zorder=6)
highlighter_stroke(ax, 8.64, 1.18, 9.70, 1.18, color=GOLD_HIGH, width=8, alpha=0.65)
ax.text(9.17, 1.12, '"7492-KILO"', ha="center", fontproperties=f_mono, fontsize=8.2, color=RED_INK, zorder=6)
ax.text(8.15, 0.66, "Scored by: Tail + Target-RoPE + Leverage", ha="center", fontproperties=f_hand, fontsize=8.2, color=INK_SOFT, zorder=6)

rough_segment(ax, 10.42, 0.65, 10.42, 3.22, color=RED_MARK, lw=1.0, ls="--", passes=1, alpha=0.6)
rough_arrow(ax, [(10.12, 2.15), (10.72, 2.15)], color=RED_INK, lw=1.4, head_len=0.13)

rough_box(ax, 12.62, 2.74, 1.06, 0.34, stroke=INK, fill_bg=GOLD_HIGH, lw=1.3)
ax.text(13.15, 2.85, "Query q", ha="center", fontproperties=f_title, fontsize=8.8, color=INK, zorder=6)

ax.add_patch(mpatches.Polygon([(12.95, 2.72), (11.55, 1.92), (12.18, 1.92)], facecolor=GOLD_HIGH, alpha=0.45, zorder=2))
ax.add_patch(mpatches.Polygon([(13.35, 2.72), (13.98, 1.92), (14.62, 1.92)], facecolor=GOLD_HIGH, alpha=0.45, zorder=2))
rough_arrow(ax, [(12.95, 2.72), (11.86, 1.96)], color=RED_INK, lw=1.25, head_len=0.12)
rough_arrow(ax, [(13.35, 2.72), (14.30, 1.96)], color=RED_INK, lw=1.25, head_len=0.12)

for cx, active, clbl in [
    (11.05, False, "$I_1$"), (11.86, True, "$I_2^{\\star}$"), (12.67, False, "$I_3$"),
    (13.48, False, "$I_4$"), (14.29, True, "$I_5^{\\star}$"), (15.10, False, "$I_C$"),
]:
    if active:
        rough_box(ax, cx - 0.30, 1.26, 0.60, 0.64, stroke=RED_INK, fill_bg="#E04836", hatch_color=GOLD_HIGH, hatch_spacing=0.16, lw=1.5)
        ax.text(cx, 1.56, clbl, ha="center", va="center", fontsize=10, color="#FFFFFF", fontweight="bold", zorder=6)
    else:
        rough_box(ax, cx - 0.28, 1.28, 0.56, 0.60, stroke=INK_MUTED, fill_bg="#F5F3EC", lw=1.0, passes=1, ls="--")
        ax.text(cx, 1.56, clbl, ha="center", va="center", fontsize=9, color=INK_MUTED, zorder=6)
        ax.text(cx + 0.14, 2.00, "zZz", ha="center", fontproperties=f_note, fontsize=8.0, color=INK_MUTED, zorder=6)

ax.text(13.15, 0.68, "Top-k spotlight only!  -->  139 slots (vs. 658 SnapKV)",
        ha="center", fontproperties=f_hand, fontsize=8.5, color=RED_INK, zorder=6)


# ============================================================================
# COLUMN 3: FLASHATTENTION + EQUALIZER LSE MIXER + STICKY ANSWER NOTE!
# ============================================================================
rough_box(ax, 16.75, 6.20, 4.85, 1.32, stroke=AMBER_INK, fill_bg="#FFF9E6", hatch_color=GOLD_HIGH, hatch_spacing=0.22, lw=1.4)
draw_lightning(ax, 17.08, 7.22, scale=0.92, zorder=7)
ax.text(17.28, 7.14, "Native FlashAttention", fontproperties=f_title, fontsize=10.2, color=AMBER_INK, zorder=6)

for tx, tlbl in [(17.00, "Sink 32"), (18.42, "Tail 64"), (19.84, "Live Query")]:
    rough_box(ax, tx, 6.38, 1.24, 0.50, stroke=AMBER_INK, fill_bg="#FFFFFF", lw=1.1, passes=1)
    ax.text(tx + 0.62, 6.62, tlbl, ha="center", va="center", fontproperties=f_hand, fontsize=8.4, color=INK, zorder=6)

rough_box(ax, 16.75, 2.68, 4.85, 3.12, stroke=INK, fill_bg="#FFFFFF", lw=1.45)
ax.text(17.00, 5.42, "Exact LSE Weight Mixer:", fontproperties=f_title, fontsize=10.2, color=INK, zorder=6)

for by, blbl, bw, bstroke, bhatch in [
    (4.92, "Live",      0.85, AMBER_INK, GOLD_HIGH),
    (4.42, "Stream",    0.65, BLUE_INK,  BLUE_MARK),
    (3.92, "Retrieval", 2.05, RED_INK,   RED_MARK),
]:
    ax.text(16.96, by + 0.08, blbl, fontproperties=f_hand, fontsize=8.6, color=bstroke, zorder=6)
    rough_box(ax, 18.08, by, 2.25, 0.24, stroke=DOT_GRID, fill_bg="#F7F5EE", lw=0.8, passes=1)
    rough_box(ax, 18.08, by, bw, 0.24, stroke=bstroke, fill_bg="#FFFFFF", hatch_color=bhatch, hatch_spacing=0.09, lw=1.2, passes=1)

rough_circle(ax, 21.02, 4.54, 0.34, stroke=INK, fill_bg="#FFF6C4", lw=1.5)
ax.text(21.02, 4.54, r"$\oplus$", ha="center", va="center", fontsize=15, color=INK, zorder=6)

rough_arrow(ax, [(20.38, 5.04), (20.70, 4.72)], color=AMBER_INK, lw=1.15, head_len=0.10)
rough_arrow(ax, [(20.38, 4.54), (20.66, 4.54)], color=BLUE_INK, lw=1.15, head_len=0.10)
rough_arrow(ax, [(20.38, 4.04), (20.70, 4.36)], color=RED_INK, lw=1.15, head_len=0.10)
rough_arrow(ax, [(21.02, 6.18), (21.02, 4.92)], color=AMBER_INK, lw=1.3, head_len=0.12)

highlighter_stroke(ax, 16.95, 3.36, 21.38, 3.36, color=GOLD_HIGH, width=11, alpha=0.48)
ax.text(19.17, 3.32, r"$\widehat{\mathrm{Attn}}(q) = w_{\mathrm{live}}O_{\mathrm{live}}^* + \sum_{c \in \mathcal{T}_k} w_c \widehat{O}_c(q)$",
        ha="center", va="center", fontsize=10.2, color=INK, zorder=6)
ax.text(19.17, 2.88, '"Off-topic query? Prefix auto-mutes to ~0!"',
        ha="center", fontproperties=f_note, fontsize=9.0, color=INK_SOFT, zorder=6)

rough_arrow(ax, [(19.17, 2.66), (19.17, 2.24)], color=INK, lw=1.45, head_len=0.13)
rough_box(ax, 17.05, 1.54, 4.25, 0.64, stroke=GREEN_INK, fill_bg="#EAFAF0", hatch_color="#82E0AA", hatch_spacing=0.18, lw=1.45)
ax.text(18.96, 1.84, 'Answer: "7492-KILO"', ha="center", va="center", fontproperties=f_title, fontsize=10.8, color=GREEN_INK, zorder=6)
draw_checkmark(ax, 20.68, 1.86, color=GREEN_INK, zorder=7)

for tx, big, sub, col in [
    (17.42, "8x",    "Less RAM",    BLUE_INK),
    (19.18, "4.7x",  "Fewer Slots", RED_INK),
    (20.94, "O(1)",  "Doc Speed",   AMBER_INK),
]:
    rough_circle(ax, tx, 0.92, 0.42, stroke=col, fill_bg="#FFFFFF", lw=1.3)
    ax.text(tx, 0.92, big, ha="center", va="center", fontproperties=f_title, fontsize=10.5, color=col, zorder=6)
    ax.text(tx, 0.30, sub, ha="center", fontproperties=f_hand, fontsize=8.2, color=INK_SOFT, zorder=6)


# ============================================================================
# COLLISION-FREE SKETCHY INTER-COLUMN ROUTING ARROWS!
# ============================================================================
# Token stream -> 2A & 2B
rough_arrow(ax, [(5.08, 7.12), (5.58, 7.12), (5.58, 6.25), (5.92, 6.25)], color=BLUE_INK, lw=1.35, head_len=0.13)
rough_arrow(ax, [(5.08, 6.90), (5.30, 6.90), (5.30, 2.38), (5.92, 2.38)], color=RED_INK, lw=1.35, head_len=0.13)

# Target-RoPE clock -> 2A & 2B
rough_arrow(ax, [(4.78, 5.42), (5.72, 5.42), (5.72, 5.75), (5.92, 5.75)], color=RED_INK, lw=1.1, ls="--", head_len=0.11)
rough_arrow(ax, [(5.72, 5.42), (5.72, 2.02), (5.92, 2.02)], color=RED_INK, lw=1.1, ls="--", head_len=0.11)

# Streaming grid -> routes ABOVE Retrieval grid (y = 4.10) so ZERO overlap with Retrieval grid!
rough_arrow(ax, [(2.15, 3.98), (2.15, 4.10), (5.82, 4.10), (5.82, 5.15), (5.92, 5.15)], color=BLUE_INK, lw=1.25, head_len=0.12)
rough_arrow(ax, [(4.90, 2.85), (5.56, 2.85), (5.56, 1.62), (5.92, 1.62)], color=RED_INK, lw=1.25, head_len=0.12)

# Col 2 -> Col 3
rough_arrow(ax, [(15.92, 5.96), (16.32, 5.96), (16.32, 4.54), (16.72, 4.54)], color=BLUE_INK, lw=1.45, head_len=0.14)
rough_arrow(ax, [(15.92, 1.85), (16.46, 1.85), (16.46, 4.04), (16.72, 4.04)], color=RED_INK, lw=1.45, head_len=0.14)

plt.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
pdf_out = os.path.join(FIG_DIR, "fig0_duontk_architecture.pdf")
png_out = os.path.join(FIG_DIR, "fig0_duontk_architecture.png")
fig.savefig(pdf_out, bbox_inches="tight", facecolor=PAPER_BG)
fig.savefig(png_out, dpi=260, bbox_inches="tight", facecolor=PAPER_BG)
plt.close(fig)

shutil.copyfile(pdf_out, os.path.join(ART_DIR, "duontk_architecture.pdf"))
shutil.copyfile(png_out, os.path.join(ART_DIR, "duontk_architecture.png"))
print("Successfully generated zero-warning hand-drawn vector PDF & Retina PNG!")
