#!/usr/bin/env python3
"""Render intuitive 4-panel v0.2.0 Cryo-EM structural biology workflow schematic
matching the exact visual style of `figures/fig_workflow_comparison.png`.

Output: `assets/v020/fig_v020_refinement_workflow.png` (300 DPI, pure CPU Matplotlib).
"""

from __future__ import annotations

import math
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "v020"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact color tokens matched to `figures/fig_workflow_comparison.png`
C_RAMP0 = "#004B87"    # Deep navy
C_RAMP1 = "#2E6A9B"    # Steel blue
C_RAMP2 = "#5D88B0"    # Slate blue
C_ACC1 = "#C78A49"     # Warm amber/gold
C_ACC2 = "#98629C"     # Muted plum
C_TEAL = "#2A7B76"     # Deep teal
C_WARN = "#C44536"     # Soft coral-red
C_WARN_BG = "#FDF1EF"  # Pale coral tint
C_OK_BG = "#EDF6F5"    # Pale teal tint
C_CARD_BLUE = "#F2F7FB"
C_CARD_EDGE = "#A5C4DF"
C_CARD_WARM = "#FCF7F6"
C_WARM_EDGE = "#E5C2BC"
C_TEXT = "#1E242B"
C_SUB = "#4E5965"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "text.color": C_TEXT,
    "mathtext.default": "regular",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})


def _draw_iso_cube(
    ax: plt.Axes,
    cx: float,
    cy: float,
    s: float,
    fc_top: str,
    fc_left: str,
    fc_right: str,
    ec: str,
    lw: float = 1.0,
) -> None:
    dx = s * 0.866
    dy = s * 0.50
    top = mpatches.Polygon(
        [[cx, cy + s], [cx + dx, cy + dy], [cx, cy], [cx - dx, cy + dy]],
        closed=True, facecolor=fc_top, edgecolor=ec, linewidth=lw,
    )
    left = mpatches.Polygon(
        [[cx - dx, cy + dy], [cx, cy], [cx, cy - s], [cx - dx, cy - dy]],
        closed=True, facecolor=fc_left, edgecolor=ec, linewidth=lw,
    )
    right = mpatches.Polygon(
        [[cx, cy], [cx + dx, cy + dy], [cx + dx, cy - dy], [cx, cy - s]],
        closed=True, facecolor=fc_right, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(left)
    ax.add_patch(right)
    ax.add_patch(top)


def build_v020_refinement_schematic() -> pathlib.Path:
    fig = plt.figure(figsize=(12.6, 7.0), dpi=300)
    gs = GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.0, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.075, hspace=0.17,
        left=0.015, right=0.985, top=0.935, bottom=0.028,
    )

    # =========================================================================
    # Panel a: Multi-Scale Local Refine3D + Bayesian Marginalization & CtfRefine
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    ax.add_patch(mpatches.FancyBboxPatch(
        (1, 1), 98, 50, boxstyle="round,pad=0.4,rounding_size=2.6",
        facecolor=C_CARD_BLUE, edgecolor=C_CARD_EDGE, linewidth=1.4,
    ))
    ax.text(
        2.5, 54.6,
        "a   Coarse-to-Fine Local Refine3D, Bayesian Soft Weighting & CtfRefine",
        fontsize=9.9, fontweight="bold", color=C_RAMP0, va="top",
    )

    # Box 1: Multi-scale resolution pyramid (D=128 -> 192 -> 360)
    b1 = mpatches.FancyBboxPatch(
        (3.8, 15.0), 27.5, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor="white", edgecolor=C_RAMP1, linewidth=1.4,
    )
    ax.add_patch(b1)
    ax.text(17.55, 43.4, "Multi-Scale Pyramid", fontsize=7.9, fontweight="bold", color=C_RAMP0, ha="center")
    _draw_iso_cube(ax, 9.2, 33.0, 2.3, "#DCE8F3", "#9BBAD6", "#6D97BE", C_RAMP0, lw=0.85)
    _draw_iso_cube(ax, 17.2, 33.0, 3.1, "#C6DCF0", "#7FA9CE", "#497AA5", C_RAMP0, lw=0.9)
    _draw_iso_cube(ax, 26.2, 33.0, 4.0, "#B0CEE9", "#5D92C1", "#2E6A9B", C_RAMP0, lw=1.0)
    ax.text(9.2, 26.8, "128³", fontsize=6.6, fontweight="bold", color=C_SUB, ha="center")
    ax.text(17.2, 26.8, "192³", fontsize=6.6, fontweight="bold", color=C_SUB, ha="center")
    ax.text(26.2, 26.8, "360³", fontsize=6.8, fontweight="bold", color=C_RAMP0, ha="center")
    ax.text(
        17.55, 20.6,
        "Gold-Standard Half 1 / 2\n12.0° -> 0.58° Blind Pose",
        fontsize=6.9, fontweight="bold", color=C_TEAL, ha="center", va="center",
    )

    ax.annotate("", xy=(36.2, 30.6), xytext=(31.8, 30.6),
                arrowprops=dict(arrowstyle="-|>", color=C_RAMP0, lw=2.0))

    # Box 2: Local 0.32 deg Cone + Bayesian Top-K Soft Weights
    b2 = mpatches.FancyBboxPatch(
        (36.6, 15.0), 32.2, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor="#E5F0F9", edgecolor=C_RAMP0, linewidth=1.5,
    )
    ax.add_patch(b2)
    ax.text(52.7, 43.4, "Bayesian Orientation Weights", fontsize=7.8, fontweight="bold", color=C_RAMP0, ha="center")
    # Draw angular cone + Top-K probability dots
    cx_c, cy_c = 45.2, 32.0
    for r_ring, alp in ((6.0, 0.18), (4.0, 0.28), (2.0, 0.45)):
        ax.add_patch(mpatches.Circle((cx_c, cy_c), r_ring, facecolor=C_RAMP1, alpha=alp, edgecolor=C_RAMP0, lw=0.8))
    pts = [(0, 0, 3.6, C_WARN), (1.7, 1.2, 2.7, C_ACC1), (-1.6, 1.3, 2.5, C_ACC1),
           (1.3, -1.8, 2.2, C_RAMP1), (-2.1, -1.1, 2.0, C_RAMP1), (2.9, -0.3, 1.6, C_RAMP2)]
    for dx_p, dy_p, sz, col_p in pts:
        ax.plot(cx_c + dx_p, cy_c + dy_p, marker="o", markersize=sz, color=col_p)
    # Probability bar mini-chart
    bar_x0 = 54.8
    bar_hs = [10.2, 7.6, 5.1, 3.3, 2.0]
    for bi, bh in enumerate(bar_hs):
        ax.add_patch(mpatches.Rectangle(
            (bar_x0 + bi * 2.4, 26.8), 1.8, bh,
            facecolor=C_TEAL if bi < 3 else C_RAMP2, edgecolor="none",
        ))
    ax.text(60.0, 39.2, "Top-K P(φ|X)", fontsize=6.7, fontweight="bold", color=C_TEAL, ha="center")
    ax.text(
        52.7, 20.4,
        "0.32° Cone + Sub-px Shifts\nSoft Marginalized M-Step",
        fontsize=6.85, fontweight="bold", color=C_TEXT, ha="center", va="center",
    )

    ax.annotate("", xy=(73.6, 30.6), xytext=(69.3, 30.6),
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=2.0))

    # Box 3: Per-Particle CtfRefine (1D Defocus)
    b3 = mpatches.FancyBboxPatch(
        (74.0, 15.0), 22.2, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor=C_OK_BG, edgecolor=C_TEAL, linewidth=1.5,
    )
    ax.add_patch(b3)
    ax.text(85.1, 43.4, "Per-Particle", fontsize=7.7, fontweight="bold", color=C_TEAL, ha="center")
    ax.text(85.1, 39.9, "CtfRefine (Δz)", fontsize=7.7, fontweight="bold", color=C_TEAL, ha="center")
    # CTF oscillation curve icon
    xs_ctf = [76.5 + 0.35 * k for k in range(50)]
    ys_ctf = [32.2 + 4.0 * math.sin(0.45 * k) * math.exp(-0.022 * k) for k in range(50)]
    ax.plot(xs_ctf, ys_ctf, color=C_ACC1, lw=1.6)
    ax.text(
        85.1, 20.6,
        "1D Defocus Scan\nPhase Recovery",
        fontsize=6.9, fontweight="bold", color=C_TEXT, ha="center", va="center",
    )

    pill_a = mpatches.FancyBboxPatch(
        (3.8, 4.0), 92.4, 7.6, boxstyle="round,pad=0.3,rounding_size=1.8",
        facecolor=C_TEAL, edgecolor="none",
    )
    ax.add_patch(pill_a)
    ax.text(
        50.0, 7.8,
        "80S Ribosome (93.4k ptcls):  3.125 Å Polished FSC_0.143  |  3.260 Å Blind Closed-Loop Convergence",
        fontsize=7.0, fontweight="bold", color="white", ha="center", va="center",
    )

    # =========================================================================
    # Panel b: Membrane Protein Detergent Micelle Suppression & Radial Whitening
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    ax.add_patch(mpatches.FancyBboxPatch(
        (1, 1), 98, 50, boxstyle="round,pad=0.4,rounding_size=2.6",
        facecolor=C_CARD_WARM, edgecolor=C_WARM_EDGE, linewidth=1.35,
    ))
    ax.text(
        2.5, 54.6,
        "b   Membrane Protein Detergent Micelle Suppression & Noise Whitening",
        fontsize=9.9, fontweight="bold", color=C_WARN, va="top",
    )

    # Left: Raw GPCR buried in bright detergent micelle belt
    m1 = mpatches.FancyBboxPatch(
        (3.8, 15.0), 28.0, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor="white", edgecolor="#D9A39B", linewidth=1.35,
    )
    ax.add_patch(m1)
    ax.text(17.8, 43.4, "Raw Membrane Particle", fontsize=7.6, fontweight="bold", color=C_WARN, ha="center")
    # Bright orange/coral micelle oval dominating faint TM helices
    ax.add_patch(mpatches.Ellipse((17.8, 32.2), 18.5, 11.2, facecolor="#FAD4C8", edgecolor=C_WARN, lw=1.7))
    for hx in (14.6, 16.7, 18.9, 21.0):
        ax.add_patch(mpatches.FancyBboxPatch(
            (hx - 0.65, 28.0), 1.3, 8.6, boxstyle="round,pad=0.1,rounding_size=0.5",
            facecolor=C_RAMP1, edgecolor="none", alpha=0.55,
        ))
    ax.text(
        17.8, 20.3,
        "Bright 16–50 Å Micelle\nMisaligns Pose Search!",
        fontsize=6.85, fontweight="bold", color=C_WARN, ha="center", va="center",
    )

    ax.annotate("", xy=(36.6, 30.6), xytext=(32.3, 30.6),
                arrowprops=dict(arrowstyle="-|>", color=C_WARN, lw=2.0))

    # Middle: Low-res Micelle Shell Subtraction + ~4.5 A Lipid Ring Whitening
    m2 = mpatches.FancyBboxPatch(
        (37.0, 15.0), 30.5, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor="#EEF4F9", edgecolor=C_RAMP0, linewidth=1.45,
    )
    ax.add_patch(m2)
    ax.text(52.25, 43.4, "Two-Band Fourier Filter", fontsize=7.7, fontweight="bold", color=C_RAMP0, ha="center")
    # Annular ring graphic in 2D Fourier space
    ax.add_patch(mpatches.Wedge((52.25, 33.0), 6.2, 0, 360, width=2.8,
                                facecolor="#F7D9B9", edgecolor=C_ACC1, lw=1.2))
    ax.add_patch(mpatches.Circle((52.25, 33.0), 7.6, facecolor="none", edgecolor=C_TEAL, lw=1.2, linestyle="--"))
    ax.text(
        52.25, 20.5,
        "1) Subtract 16–50 Å Shell\n2) Whiten ~4.5 Å Alkyl Ring",
        fontsize=6.75, fontweight="bold", color=C_TEXT, ha="center", va="center",
    )

    ax.annotate("", xy=(72.3, 30.6), xytext=(68.0, 30.6),
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=2.0))

    # Right: Clean 7-TM Helix Alignment
    m3 = mpatches.FancyBboxPatch(
        (72.8, 15.0), 23.4, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor=C_OK_BG, edgecolor=C_TEAL, linewidth=1.5,
    )
    ax.add_patch(m3)
    ax.text(84.5, 43.4, "7-TM Helix Lock", fontsize=7.7, fontweight="bold", color=C_TEAL, ha="center")
    # Crisp 7-TM helices with subdued dashed micelle ghost
    ax.add_patch(mpatches.Ellipse((84.5, 32.5), 16.0, 9.6, facecolor="none", edgecolor="#9AB8B4", lw=1.0, linestyle=":"))
    for hx in (79.1, 80.9, 82.7, 84.5, 86.3, 88.1, 89.9):
        ax.add_patch(mpatches.FancyBboxPatch(
            (hx - 0.58, 27.8), 1.16, 9.4, boxstyle="round,pad=0.08,rounding_size=0.45",
            facecolor=C_TEAL, edgecolor="white", lw=0.4,
        ))
    ax.text(
        84.5, 20.5,
        "Aligns True TM Core\n(+28.6% Blind 3D SSNR)",
        fontsize=6.8, fontweight="bold", color=C_TEAL, ha="center", va="center",
    )

    pill_b = mpatches.FancyBboxPatch(
        (3.8, 4.0), 92.4, 7.6, boxstyle="round,pad=0.3,rounding_size=1.8",
        facecolor=C_RAMP0, edgecolor="none",
    )
    ax.add_patch(pill_b)
    ax.text(
        50.0, 7.8,
        "~135 kDa Class A GPCR (NK1R–miniGs/q70):  3.712 Å Gold-Standard FSC  |  CC = 0.947 vs EMD-24572",
        fontsize=6.95, fontweight="bold", color="white", ha="center", va="center",
    )

    # =========================================================================
    # Panel c: Consumer-Desktop Streaming (Compact FP16 Spectra + In-VRAM FP64)
    # =========================================================================
    ax = fig.add_subplot(gs[1, 0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    ax.add_patch(mpatches.FancyBboxPatch(
        (1, 1), 98, 50, boxstyle="round,pad=0.4,rounding_size=2.6",
        facecolor=C_CARD_BLUE, edgecolor=C_CARD_EDGE, linewidth=1.4,
    ))
    ax.text(
        2.5, 54.6,
        "c   32 GB Desktop Streaming: Compact Particle Cache & In-VRAM FP64",
        fontsize=9.9, fontweight="bold", color=C_RAMP0, va="top",
    )

    # Left: 45.5 GiB -> 16.5 GiB circular-masked FP16 cache
    c1 = mpatches.FancyBboxPatch(
        (3.8, 15.0), 28.5, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor="white", edgecolor=C_RAMP1, linewidth=1.4,
    )
    ax.add_patch(c1)
    ax.text(18.05, 43.4, "Circular-Mask FP16 Cache", fontsize=7.6, fontweight="bold", color=C_RAMP0, ha="center")
    ax.add_patch(mpatches.Rectangle((11.5, 28.0), 13.0, 11.8, facecolor="#F5E6E4", edgecolor=C_WARN, lw=1.0, linestyle="--"))
    ax.add_patch(mpatches.Circle((18.0, 33.9), 5.2, facecolor="#D6E8F7", edgecolor=C_RAMP0, lw=1.4))
    ax.text(18.0, 33.9, "r_cut", fontsize=6.7, fontweight="bold", color=C_RAMP0, ha="center", va="center")
    ax.text(
        18.05, 20.5,
        "45.5 GiB -> 16.5 GiB\nFits 32 GB Desktop RAM!",
        fontsize=6.85, fontweight="bold", color=C_TEAL, ha="center", va="center",
    )

    ax.annotate("", xy=(37.2, 30.6), xytext=(32.8, 30.6),
                arrowprops=dict(arrowstyle="-|>", color=C_RAMP0, lw=2.0))

    # Middle: Persistent In-VRAM FP64 / TwoSum 3D Fourier Accumulator
    c2 = mpatches.FancyBboxPatch(
        (37.6, 15.0), 33.4, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor="#E5F0F9", edgecolor=C_RAMP0, linewidth=1.5,
    )
    ax.add_patch(c2)
    ax.text(54.3, 43.4, "Persistent In-VRAM FP64", fontsize=7.8, fontweight="bold", color=C_RAMP0, ha="center")
    _draw_iso_cube(ax, 47.0, 33.2, 4.3, "#B7D6F0", "#6AA0CE", "#2E6A9B", C_RAMP0, lw=1.0)
    _draw_iso_cube(ax, 61.5, 33.2, 4.3, "#BCE3DF", "#68B5AE", "#2A7B76", C_TEAL, lw=1.0)
    ax.text(47.0, 26.2, "G_num (FP64)", fontsize=6.6, fontweight="bold", color=C_RAMP0, ha="center")
    ax.text(61.5, 26.2, "G_den (FP64)", fontsize=6.6, fontweight="bold", color=C_TEAL, ha="center")
    ax.text(
        54.3, 19.6,
        "537 MiB Total @ 360³\n0 Per-Batch PCIe Bounce!",
        fontsize=6.85, fontweight="bold", color=C_TEXT, ha="center", va="center",
    )

    ax.annotate("", xy=(75.8, 30.6), xytext=(71.5, 30.6),
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=2.0))

    # Right: One-shot Wiener 3D Map + PostProcess
    c3 = mpatches.FancyBboxPatch(
        (76.2, 15.0), 20.0, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor=C_OK_BG, edgecolor=C_TEAL, linewidth=1.5,
    )
    ax.add_patch(c3)
    ax.text(86.2, 43.2, "3D Wiener &", fontsize=7.6, fontweight="bold", color=C_TEAL, ha="center")
    ax.text(86.2, 39.8, "PostProcess", fontsize=7.6, fontweight="bold", color=C_TEAL, ha="center")
    _draw_iso_cube(ax, 86.2, 31.8, 4.6, "#C7E8E5", "#6CB7B1", "#2A7B76", C_TEAL, lw=1.0)
    ax.text(
        86.2, 20.4,
        "1× Readback\nGuinier Sharpen",
        fontsize=6.8, fontweight="bold", color=C_TEXT, ha="center", va="center",
    )

    pill_c = mpatches.FancyBboxPatch(
        (3.8, 4.0), 92.4, 7.6, boxstyle="round,pad=0.3,rounding_size=1.8",
        facecolor=C_TEAL, edgecolor="none",
    )
    ax.add_patch(pill_c)
    ax.text(
        50.0, 7.8,
        "Eliminates ~96 GiB/iter PCIe Traffic  |  Full 93.4k Ribosome 6-Stage Refinement on 16 GB Consumer GPU",
        fontsize=6.95, fontweight="bold", color="white", ha="center", va="center",
    )

    # =========================================================================
    # Panel d: Point-Group Symmetry Engine & Drop-In RELION 4 / 5 CLI Bridge
    # =========================================================================
    ax = fig.add_subplot(gs[1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    ax.add_patch(mpatches.FancyBboxPatch(
        (1, 1), 98, 50, boxstyle="round,pad=0.4,rounding_size=2.6",
        facecolor=C_CARD_BLUE, edgecolor=C_CARD_EDGE, linewidth=1.4,
    ))
    ax.text(
        2.5, 54.6,
        "d   Point-Group Symmetry Folding & Drop-In RELION 4 / 5 Integration",
        fontsize=9.9, fontweight="bold", color=C_RAMP0, va="top",
    )

    # Left half: 133 Point-Group Symmetry Settings (Cn, Dn, T, O, I)
    d1 = mpatches.FancyBboxPatch(
        (3.8, 15.0), 43.2, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor="white", edgecolor=C_RAMP1, linewidth=1.4,
    )
    ax.add_patch(d1)
    ax.text(25.4, 43.4, "Point-Group Symmetry (Cn, Dn, T, O, I)", fontsize=7.6, fontweight="bold", color=C_RAMP0, ha="center")
    # Symmetry rosette / fundamental wedge icon
    cx_s, cy_s = 14.5, 32.0
    ax.add_patch(mpatches.Circle((cx_s, cy_s), 6.2, facecolor="#EEF4F9", edgecolor=C_RAMP1, lw=1.1))
    ax.add_patch(mpatches.Wedge((cx_s, cy_s), 6.2, 15, 75, facecolor="#B7D6F0", edgecolor=C_RAMP0, lw=1.3))
    for ang_s in range(15, 375, 60):
        rad_s = math.radians(ang_s)
        ax.plot([cx_s, cx_s + 6.2 * math.cos(rad_s)], [cy_s, cy_s + 6.2 * math.sin(rad_s)],
                color=C_RAMP2, lw=0.85, linestyle="--")
    ax.text(
        22.8, 32.2,
        "• 133 Standard Settings\n• 1/|G| Angular Wedge\n• Exact Cubic-Lattice\n   3D Folding (0 Blur)",
        fontsize=6.85, fontweight="bold", color=C_TEXT, ha="left", va="center",
    )
    ax.text(25.4, 18.8, "Auto Symmetry Detection from C1 Half-Maps", fontsize=6.7, fontweight="bold", color=C_TEAL, ha="center")

    # Right half: Drop-In RELION 4 / 5 External Reconstruct CLI
    d2 = mpatches.FancyBboxPatch(
        (50.5, 15.0), 45.7, 31.2, boxstyle="round,pad=0.3,rounding_size=2.0",
        facecolor=C_OK_BG, edgecolor=C_TEAL, linewidth=1.5,
    )
    ax.add_patch(d2)
    ax.text(73.35, 43.4, "Drop-In RELION 4 / 5 Bridge", fontsize=7.8, fontweight="bold", color=C_TEAL, ha="center")

    rel_box = mpatches.FancyBboxPatch(
        (53.2, 27.0), 16.5, 12.2, boxstyle="round,pad=0.25,rounding_size=1.5",
        facecolor="white", edgecolor=C_RAMP1, linewidth=1.2,
    )
    ax.add_patch(rel_box)
    ax.text(61.45, 33.1, "RELION GUI\nRefine3D /\n.star File", fontsize=6.8, fontweight="bold", color=C_RAMP0, ha="center", va="center")

    ax.annotate("", xy=(75.8, 33.1), xytext=(70.2, 33.1),
                arrowprops=dict(arrowstyle="<|-|>", color=C_TEAL, lw=1.9))

    tri_box = mpatches.FancyBboxPatch(
        (76.2, 27.0), 17.4, 12.2, boxstyle="round,pad=0.25,rounding_size=1.5",
        facecolor="#D7EFECE8", edgecolor=C_TEAL, linewidth=1.3,
    )
    ax.add_patch(tri_box)
    ax.text(84.9, 33.1, "triton-cryoem\n-relion\n(ROCm / CUDA)", fontsize=6.7, fontweight="bold", color=C_TEAL, ha="center", va="center")

    ax.text(
        73.35, 20.2,
        "RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE\nZero C++ Build  |  AMD & NVIDIA Plug-and-Play",
        fontsize=6.65, fontweight="bold", color=C_TEXT, ha="center", va="center",
    )

    pill_d = mpatches.FancyBboxPatch(
        (3.8, 4.0), 92.4, 7.6, boxstyle="round,pad=0.3,rounding_size=1.8",
        facecolor=C_RAMP0, edgecolor="none",
    )
    ax.add_patch(pill_d)
    ax.text(
        50.0, 7.8,
        "Standard RELION Euler / Origin / CTF Conventions  |  228 Automated GPU & Symmetry Verification Tests",
        fontsize=6.95, fontweight="bold", color="white", ha="center", va="center",
    )

    out_png = OUT_DIR / "fig_v020_refinement_workflow.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[Saved] {out_png}")
    return out_png


if __name__ == "__main__":
    build_v020_refinement_schematic()
