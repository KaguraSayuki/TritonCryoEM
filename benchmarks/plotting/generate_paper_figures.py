"""Generate publication-grade 300-DPI PNG + vector PDF figures for TritonCryoEM:
  - fig1_overview_and_80S_ribosome.{png,pdf}: Referee-isolated architecture + D=192 80S validation
  - fig_workflow_comparison.{png,pdf}: Intuitive illustrative/cartoon comparison of Conventional vs TritonCryoEM E/M-step workflows
  - fig2_cross_vendor_bridge_and_roofline.{png,pdf}: 6-GPU throughput bridge + small/large-buffer copy bandwidth & MSRP value
  - fig3_infinity_cache_phase_transition.{png,pdf}: Cross-GPU operator scaling across 5 cache tiers + working VRAM compression
"""

from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
from matplotlib.gridspec import GridSpec
from PIL import Image


ROOT = pathlib.Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Dopely Retro Blues + coordinated Dopely accent tokens (100% consistent across all 5 figures)
C_RAMP0 = "#004B87"   # Primary deep navy (RX 9070 XT / TritonCryoEM primary)
C_RAMP1 = "#2E6A9B"   # Steel blue (Full 80S Ribosome / accents)
C_RAMP2 = "#5D88B0"   # Slate blue (RTX 4060 Ti)
C_RAMP3 = "#8CA7C4"   # Light slate
C_RAMP4 = "#C5D2E0"   # Soft cool bar fill
C_ACC1 = "#C78A49"    # Warm amber/gold (Tesla T4 V2 / Half-Map B / CTF accent)
C_ACC2 = "#98629C"    # Muted plum (torch-projectors baseline / 1x Cubic)
C_4080 = "#B05A3A"    # Terracotta (RTX 4080)
C_4090 = "#3D5A80"    # Dark slate navy (RTX 4090)
C_TEAL = "#2A7B76"    # Deep teal (RTX 5090 / Lock-free success badge)
C_WARN = "#C44536"    # Soft coral-red (Bottleneck / atomic collision / OOM alert)
C_WARN_BG = "#FDF1EF" # Pale coral tint
C_OK_BG = "#EDF6F5"   # Pale teal tint
C_NAVY_BG = "#EEF4F9" # Pale navy tint
C_CTX = "#D8E1EA"
C_TEXT = "#1E242B"
C_SUB = "#4E5965"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT,
    "ytick.color": C_TEXT,
    "axes.edgecolor": "#7A8694",
    "axes.linewidth": 0.95,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.9,
    "mathtext.default": "regular",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})


def crop_whitespace_uniform(imgs: list[Image.Image], pad_px: int = 18) -> tuple[list[Image.Image], int]:
    xmin, ymin, xmax, ymax = 10**9, 10**9, 0, 0
    for im in imgs:
        arr = np.asarray(im.convert("RGB"))
        non_white = np.any(arr < 248, axis=-1)
        ys, xs = np.where(non_white)
        if len(xs) > 0:
            xmin = min(xmin, int(xs.min()))
            xmax = max(xmax, int(xs.max()))
            ymin = min(ymin, int(ys.min()))
            ymax = max(ymax, int(ys.max()))
    w, h = imgs[0].size
    obj_span = max(xmax - xmin, ymax - ymin)
    side = obj_span + 2 * pad_px
    cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2
    x0 = max(0, cx - side // 2)
    y0 = max(0, cy - side // 2)
    x1 = min(w, x0 + side)
    y1 = min(h, y0 + side)
    return [im.crop((x0, y0, x1, y1)) for im in imgs], obj_span


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color="#E5ECF2", linewidth=0.75, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: Dual-Agent Architecture & D=192 Sub-Stack Validation
# ---------------------------------------------------------------------------
def build_figure_1(emp: dict) -> None:
    fig = plt.figure(figsize=(13.2, 6.45), dpi=300)
    gs = GridSpec(
        2, 3, figure=fig,
        width_ratios=[1.30, 1.00, 1.12],
        height_ratios=[1.10, 0.96],
        wspace=0.27, hspace=0.33,
        left=0.022, right=0.935, top=0.93, bottom=0.09,
    )

    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.axis("off")
    ax_a.text(0.5, 99.8, "a   Referee-Isolated Architecture & Cross-Vendor Pipeline",
              fontsize=10.2, fontweight="bold", va="top", ha="left", color=C_TEXT)

    def draw_box(x, y, w, h, title, lines, fc, ec, title_color=C_TEXT, lw=1.35, fs_title=7.75, fs_body=6.85, line_step=3.45):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.45,rounding_size=2.0",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax_a.add_patch(box)
        ax_a.text(x + w / 2, y + h - 1.9, title, fontsize=fs_title, fontweight="bold",
                  ha="center", va="top", color=title_color)
        for idx, ln in enumerate(lines):
            ax_a.text(x + w / 2, y + h - 5.6 - idx * line_step, ln, fontsize=fs_body,
                      ha="center", va="top", color=C_TEXT)

    draw_box(1.0, 78.5, 47.0, 15.2, "Mathematical Contract",
             ["Fourier slice & Friedel symmetry", "8-coeff astigmatic CTF model", "SPEC.md (SHA-256 locked)"],
             "#F4F7FA", C_RAMP1, C_RAMP0)
    draw_box(52.0, 78.5, 47.0, 15.2, "Independent Physics Referee",
             ["<P V, Y>_R = <V, P* Y>_R", "24-pose chiral SO(3) oracle", "cryo_bench_harness.py (locked)"],
             "#FDF8F2", C_ACC1, "#8A561E")

    ax_a.annotate("", xy=(51.8, 86.1), xytext=(48.2, 86.1),
                  arrowprops=dict(arrowstyle="<->", color=C_RAMP0, lw=1.4))

    draw_box(1.0, 52.0, 98.0, 21.0, "Single-Source Python / Triton Kernels (Zero C++ Build)",
             ["1. Fused E-Step: 2D Morton order + M pose-shared slices +",
              "   hoisted CTF & shifts (avoids [N, M, D, H] 4D tensor)",
              "2. Lock-Free M-Step: O(N·D²) plane-to-brick CSR Gather +",
              "   kx = 0 Hermitian symmetry (0 interior core atomics)",
              "3. Compile-time hooks: HAS_SHIFTS, 1× cubic & auto-dispatch"],
             C_NAVY_BG, C_RAMP0, C_RAMP0, lw=1.5, fs_title=8.0, fs_body=7.15, line_step=3.32)

    ax_a.annotate("", xy=(49, 73.5), xytext=(24.5, 78.3),
                  arrowprops=dict(arrowstyle="->", color=C_RAMP1, lw=1.3))
    ax_a.annotate("", xy=(51, 73.5), xytext=(75.5, 78.3),
                  arrowprops=dict(arrowstyle="->", color=C_ACC1, lw=1.3))

    draw_box(1.0, 25.0, 47.0, 21.0, "AMD ROCm (IS_HIP=True)",
             ["MI50 (gfx906, Wave64 HBM2)", "780M (gfx1103) | 9070 XT", "waves_per_eu in {1, 2, 4}",
              "9070 XT: 1144 GB/s (8 MiB)", "0 VGPR spills | 292 W"],
             "#EBF2F7", C_RAMP0, C_RAMP0, fs_title=7.7, fs_body=6.80, line_step=3.32)
    draw_box(52.0, 25.0, 47.0, 21.0, "NVIDIA CUDA (IS_HIP=False)",
             ["T4 (sm_75) | 4060Ti / 4080 / 4090", "RTX 5090 ×2 (Linux & Win11)", "Omit waves_per_eu; stages {1,2}",
              "4 / 32 / 64 / 72 / 96 MiB L2", "0 kernel source edits (8 GPUs)"],
             "#FBF4EC", C_ACC1, "#8A561E", fs_title=7.7, fs_body=6.80, line_step=3.32)

    ax_a.annotate("", xy=(24.5, 46.3), xytext=(42, 51.8),
                  arrowprops=dict(arrowstyle="->", color=C_RAMP0, lw=1.4))
    ax_a.annotate("", xy=(75.5, 46.3), xytext=(58, 51.8),
                  arrowprops=dict(arrowstyle="->", color=C_ACC1, lw=1.4))

    draw_box(1.0, 2.5, 98.0, 17.0, "Verified 8-GPU / 6-Architecture Equivalence",
             ["FP32 Adjointness: eps_norm <= 5.3e-9 (eps_pair <= 9.3e-8)",
              "Chiral Benchmark (SNR=0.2): 100.0% SO(3) recovery (9 systems)",
              "EMPIAR-10028 80S: D=192 7.23 Å | Full D=360 FSC_true = 3.35 Å"],
             "#F5F1F7", C_ACC2, "#5E3562", fs_title=8.0, fs_body=7.10, line_step=3.50)

    ax_a.annotate("", xy=(38, 19.8), xytext=(25, 24.8),
                  arrowprops=dict(arrowstyle="->", color=C_ACC2, lw=1.3))
    ax_a.annotate("", xy=(62, 19.8), xytext=(75, 24.8),
                  arrowprops=dict(arrowstyle="->", color=C_ACC2, lw=1.3))

    # Panel b: Full 80S Ribosome (D=192 sub-stack) + 100 A scale bar
    ax_b = fig.add_subplot(gs[0, 1])
    im_full = Image.open(FIG_DIR / "empiar10028_80S_full_primary.png")
    cropped_list, obj_span = crop_whitespace_uniform([im_full], pad_px=75)
    im_full_c = cropped_list[0]
    ax_b.imshow(im_full_c)
    ax_b.axis("off")
    ax_b.set_title("b   EMPIAR-10028 80S Ribosome (D=192)", loc="left", pad=6)
    H_im, W_im = im_full_c.size[1], im_full_c.size[0]
    ax_b.annotate("40S small\nsubunit", xy=(W_im * 0.31, H_im * 0.26), xytext=(W_im * 0.11, H_im * 0.12),
                  fontsize=8.3, fontweight="bold", color=C_RAMP0, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_RAMP0, lw=1.0, shrinkB=2))
    ax_b.annotate("60S large\nsubunit", xy=(W_im * 0.72, H_im * 0.73), xytext=(W_im * 0.91, H_im * 0.91),
                  fontsize=8.2, fontweight="bold", color=C_RAMP0, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_RAMP0, lw=1.0, shrinkB=2))
    ax_b.annotate("Intersubunit\ncleft", xy=(W_im * 0.55, H_im * 0.43), xytext=(W_im * 0.86, H_im * 0.15),
                  fontsize=8.1, color=C_TEXT, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_SUB, lw=1.0, shrinkB=3))
    # Approximate 50 Å scale bar (~280 Å ribosome diameter)
    sb_px = obj_span * (50.0 / 280.0)
    sb_x0, sb_y0 = W_im * 0.06, H_im * 0.91
    ax_b.plot([sb_x0, sb_x0 + sb_px], [sb_y0, sb_y0], color=C_TEXT, lw=2.5)
    ax_b.text(sb_x0 + sb_px * 0.5, sb_y0 - H_im * 0.035, "50 Å", fontsize=8.4, fontweight="bold",
              ha="center", va="bottom", color=C_TEXT)
    ax_b.text(0.50, -0.03,
              "1,578 ptcls | HAS_SHIFTS=True | 2.51 Å/px | C_ref filtered",
              transform=ax_b.transAxes, fontsize=8.8, fontweight="bold", color="#222222", ha="center", va="top")

    # Panel c: Disjoint Half-Maps A/B (exact recorded M-step GPU times 12.8 / 11.8 ms!)
    ax_c = fig.add_subplot(gs[1, 1])
    im_hA = Image.open(FIG_DIR / "empiar10028_80S_halfA_common_cam.png")
    im_hB = Image.open(FIG_DIR / "empiar10028_80S_halfB_common_cam.png")
    (c_hA, c_hB), _ = crop_whitespace_uniform([im_hA, im_hB], pad_px=42)
    side = c_hA.size[0]
    gap = int(side * 0.10)
    top_pad = int(side * 0.13)
    canvas = Image.new("RGB", (2 * side + gap, side + top_pad), (255, 255, 255))
    canvas.paste(c_hA.convert("RGB"), (0, top_pad))
    canvas.paste(c_hB.convert("RGB"), (side + gap, top_pad))
    ax_c.imshow(canvas)
    ax_c.axis("off")
    ax_c.set_title("c   Disjoint Even/Odd Half-Maps", loc="left", pad=6)
    ax_c.text(side * 0.5, top_pad * 0.12, "Half-Set A (789 even)", fontsize=8.3,
              fontweight="bold", color=C_RAMP0, ha="center", va="top")
    ax_c.text(side + gap + side * 0.5, top_pad * 0.12, "Half-Set B (789 odd)", fontsize=8.3,
              fontweight="bold", color="#9E6324", ha="center", va="top")
    t_hA = emp.get("mstep_halfA_gpu_ms", 12.8)
    t_hB = emp.get("mstep_halfB_gpu_ms", 11.8)
    ax_c.text(0.50, -0.04,
              f"M-step GPU: {t_hA:.1f} / {t_hB:.1f} ms | kx=0 Hermitian phase err: 0.000°",
              transform=ax_c.transAxes, fontsize=8.7, fontweight="bold", color="#222222", ha="center", va="top")

    # Panel d: Spherical-Masked Half-Map FSC (no synthetic flat line!)
    ax_d = fig.add_subplot(gs[0, 2])
    style_ax(ax_d, "both")
    fsc_lin = emp["consensus_gold_standard_fsc_masked"]
    fsc_cub = emp["consensus_cubic_gold_standard_fsc_masked"]
    sf = np.array(fsc_lin["spatial_freq_invA"])
    ax_d.plot(sf, np.array(fsc_lin["fsc"]), color=C_RAMP0, linewidth=2.2,
              label=f"Masked Trilinear (FSC0.143 = {fsc_lin['fsc_0143_A']:.2f} Å)")
    ax_d.plot(sf, np.array(fsc_cub["fsc"]), color=C_ACC2, linewidth=1.8, linestyle="--",
              label=f"Masked 1x Cubic (FSC0.143 = {fsc_cub['fsc_0143_A']:.2f} Å)")
    ax_d.axhline(0.143, color=C_ACC1, linestyle="-.", linewidth=1.2)
    f0143_sf = 1.0 / float(fsc_lin["fsc_0143_A"])
    ax_d.axvline(f0143_sf, color=C_ACC1, linestyle=":", linewidth=1.1)
    ax_d.scatter([f0143_sf], [0.143], color=C_ACC1, s=38, zorder=5)
    ax_d.annotate("7.23 Å\n(FSC = 0.143)", xy=(f0143_sf, 0.143),
                  xytext=(f0143_sf + 0.015, 0.30), fontsize=8.3, fontweight="bold",
                  color="#8A561E", arrowprops=dict(arrowstyle="->", color=C_ACC1, lw=1.0))
    ax_d.text(0.97, 0.95, "V2 Gather vs V1 Scatter\nCross-FSC = 1.00000",
              transform=ax_d.transAxes, ha="right", va="top", fontsize=7.6, fontweight="bold",
              color=C_TEAL, bbox=dict(boxstyle="round,pad=0.25", facecolor=C_OK_BG, edgecolor="#B8DCD9"))
    ax_d.set_xlim(0.0, max(sf) * 1.02)
    ax_d.set_ylim(-0.04, 1.06)
    ax_d.set_xlabel(r"Spatial frequency (Å$^{-1}$)")
    ax_d.set_ylabel("Masked Half-Map FSC")
    ax_d.set_title("d   Disjoint Half-Map FSC (Supplied Poses)", loc="left", pad=6)
    ax_d.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, edgecolor=C_CTX)

    # Panel e: Local SO(3) Refinement Trajectory (unclipped right axis!)
    ax_e = fig.add_subplot(gs[1, 2])
    style_ax(ax_e, "y")
    traj = emp["local_em_refinement_trajectory"]
    iters = [t["iteration"] for t in traj]
    med_deg = [t["pose_err_median_deg"] for t in traj]
    res_A = [t["half_map_fsc_0143_A"] for t in traj]
    ax_e.plot(iters, med_deg, marker="o", markersize=6.2, linewidth=2.2, color=C_RAMP0,
              label="Median angular dev. (deg)")
    for x_i, y_i in zip(iters, med_deg):
        ax_e.annotate(f"{y_i:.2f}°", (x_i, y_i), textcoords="offset points", xytext=(0, 7),
                      ha="center", fontsize=8.2, fontweight="bold", color=C_RAMP0)
    ax_e.set_xticks(iters)
    ax_e.set_xticklabels(["Iter 0\n(Perturb)", "Iter 1\n(±4.0°)", "Iter 2\n(±2.2°)", "Iter 3\n(±1.1°)"])
    ax_e.set_xlim(-0.32, 3.28)
    ax_e.set_ylim(0.8, 4.18)
    ax_e.set_ylabel("Median dev. from supplied poses (°)", color=C_RAMP0)
    ax_e.set_title("e   Local SO(3) Pose Recovery Trajectory", loc="left", pad=6)

    ax_e2 = ax_e.twinx()
    ax_e2.spines["top"].set_visible(False)
    ax_e2.plot(iters, res_A, marker="s", markersize=6.0, linewidth=2.0, linestyle="--", color=C_ACC1,
               label="Half-map FSC0.143 (Å)")
    for idx_i, (x_i, r_i) in enumerate(zip(iters, res_A)):
        dy_pt = 9 if idx_i == 0 else -13
        dx_pt = 8 if idx_i == 0 else 0
        ax_e2.annotate(f"{r_i:.2f} Å", (x_i, r_i), textcoords="offset points", xytext=(dx_pt, dy_pt),
                       ha="center", fontsize=8.0, fontweight="bold", color="#8A561E")
    ax_e2.set_ylim(7.5, 10.98)
    ax_e2.invert_yaxis()
    ax_e2.set_ylabel("Half-map FSC0.143 (Å; inverted)", color="#8A561E")

    lines1, labels1 = ax_e.get_legend_handles_labels()
    lines2, labels2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=True,
                facecolor="white", framealpha=0.94, edgecolor=C_CTX, fontsize=7.5)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_overview_and_80S_ribosome.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("[Fig 1] Saved upgraded fig1_overview_and_80S_ribosome.png/.pdf")


# ---------------------------------------------------------------------------
# NEW Figure 2: Intuitive Cartoon-Style Old vs. New Algorithm Workflow Comparison
# ---------------------------------------------------------------------------
def _draw_iso_cube(ax: plt.Axes, cx: float, cy: float, s: float, fc_top: str, fc_left: str, fc_right: str, ec: str, lw: float = 1.1) -> None:
    dx = s * 0.866
    dy = s * 0.50
    top = mpatches.Polygon([[cx, cy + s], [cx + dx, cy + dy], [cx, cy], [cx - dx, cy + dy]],
                           closed=True, facecolor=fc_top, edgecolor=ec, linewidth=lw)
    left = mpatches.Polygon([[cx - dx, cy + dy], [cx, cy], [cx, cy - s], [cx - dx, cy - dy]],
                            closed=True, facecolor=fc_left, edgecolor=ec, linewidth=lw)
    right = mpatches.Polygon([[cx, cy], [cx + dx, cy + dy], [cx + dx, cy - dy], [cx, cy - s]],
                             closed=True, facecolor=fc_right, edgecolor=ec, linewidth=lw)
    ax.add_patch(left)
    ax.add_patch(right)
    ax.add_patch(top)


def _draw_dram_cylinder(ax: plt.Axes, cx: float, cy: float, w: float, h: float, fc: str, ec: str) -> None:
    body = mpatches.FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                   boxstyle="round,pad=0.1,rounding_size=1.8",
                                   facecolor=fc, edgecolor=ec, linewidth=1.6)
    ax.add_patch(body)
    for frac in (-0.22, 0.04, 0.30):
        ax.plot([cx - w * 0.42, cx + w * 0.42], [cy + h * frac, cy + h * frac],
                color=ec, lw=0.9, alpha=0.55, linestyle="--")


def build_workflow_comparison_figure() -> None:
    fig = plt.figure(figsize=(12.2, 6.8), dpi=300)
    gs = GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.0, 1.06],
        height_ratios=[1.0, 1.0],
        wspace=0.08, hspace=0.18,
        left=0.015, right=0.985, top=0.93, bottom=0.03,
    )

    # ---- Panel a: Conventional Modular E-Step (4D DRAM Materialization Bottleneck) ----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    bg_a = mpatches.FancyBboxPatch((1, 1), 98, 50, boxstyle="round,pad=0.4,rounding_size=2.6",
                                   facecolor="#FCF7F6", edgecolor="#E5C2BC", linewidth=1.3)
    ax.add_patch(bg_a)
    ax.text(2.5, 54.5, "a   Conventional Modular E-Step (Unfused 3-Kernel DRAM Pipeline)",
            fontsize=10.2, fontweight="bold", color=C_WARN, va="top")

    # 3D Volume Cube + Slicing plane
    _draw_iso_cube(ax, 14, 28, 7.2, "#DCE8F3", "#9BBAD6", "#6D97BE", C_RAMP0, lw=1.2)
    slice_poly = mpatches.Polygon([[8.5, 31], [19.5, 33.5], [19.5, 22.5], [8.5, 20]],
                                  closed=True, facecolor=C_ACC1, alpha=0.42, edgecolor="#8A561E", lw=1.2)
    ax.add_patch(slice_poly)
    ax.text(14, 15.5, "3D Volume V_ref\n(Projector Kernel #1)", fontsize=7.9, fontweight="bold", ha="center", va="top")

    # Bulging Off-Chip 4D Slice DRAM Stack
    ax.annotate("", xy=(33.5, 28), xytext=(22.5, 28),
                arrowprops=dict(arrowstyle="-|>", color=C_WARN, lw=2.3, mutation_scale=14))
    ax.text(28.0, 31.5, "Write\nN×M slices", fontsize=7.3, fontweight="bold", color=C_WARN, ha="center")

    _draw_dram_cylinder(ax, 48.0, 28.0, 26.0, 24.0, C_WARN_BG, C_WARN)
    # Stacked 2D sheet cards inside DRAM
    for k_sh in range(4):
        sh_card = mpatches.Rectangle((38.5 + k_sh * 1.4, 21.0 + k_sh * 1.3), 13.5, 8.2,
                                     facecolor="#FFE4DF", edgecolor=C_WARN, lw=0.95, alpha=0.9)
        ax.add_patch(sh_card)
    ax.text(48.0, 38.2, "Off-Chip GDDR6 / HBM", fontsize=7.8, fontweight="bold", color=C_WARN, ha="center")
    ax.text(48.0, 18.8, "4D Tensor [N, M, D, H]", fontsize=8.0, fontweight="bold", color=C_TEXT, ha="center")
    # Alert pill
    pill_oom = mpatches.FancyBboxPatch((34.5, 4.2), 27.0, 7.5, boxstyle="round,pad=0.3,rounding_size=1.8",
                                       facecolor=C_WARN, edgecolor="none")
    ax.add_patch(pill_oom)
    ax.text(48.0, 7.95, "25.2 GiB Theoretical (D=320)\n1.15 GiB Even Chunked!", fontsize=7.3,
            fontweight="bold", color="white", ha="center", va="center")

    # Separate Kernel #2 (CTF) and Kernel #3 (L2 Score) re-reading DRAM
    ax.annotate("", xy=(70.5, 34.5), xytext=(62.0, 32.0),
                arrowprops=dict(arrowstyle="<|-|>", color=C_WARN, lw=1.8))
    k2 = mpatches.FancyBboxPatch((71.0, 29.5), 25.0, 12.0, boxstyle="round,pad=0.3,rounding_size=1.8",
                                 facecolor="white", edgecolor="#C98A80", lw=1.2)
    ax.add_patch(k2)
    ax.text(83.5, 35.5, "Kernel #2: Polar CTF\natan2 + cos(2θ) + DRAM I/O", fontsize=7.6,
            fontweight="bold", ha="center", va="center", color=C_TEXT)

    ax.annotate("", xy=(83.5, 19.5), xytext=(83.5, 29.0),
                arrowprops=dict(arrowstyle="-|>", color=C_WARN, lw=1.8))
    k3 = mpatches.FancyBboxPatch((71.0, 7.0), 25.0, 12.0, boxstyle="round,pad=0.3,rounding_size=1.8",
                                 facecolor="white", edgecolor="#C98A80", lw=1.2)
    ax.add_patch(k3)
    ax.text(83.5, 13.0, "Kernel #3: L2 Reduction\n3× Off-Chip Traffic -> Slow!", fontsize=7.6,
            fontweight="bold", ha="center", va="center", color=C_WARN)

    # ---- Panel b: TritonCryoEM Fused E-Step (On-Chip Cache + 2D Register Tile) ----
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    bg_b = mpatches.FancyBboxPatch((1, 1), 98, 50, boxstyle="round,pad=0.4,rounding_size=2.6",
                                   facecolor="#F2F7FB", edgecolor="#A5C4DF", linewidth=1.4)
    ax.add_patch(bg_b)
    ax.text(2.5, 54.5, "b   TritonCryoEM Fused E-Step (Morton Cache + In-Register Contraction)",
            fontsize=10.2, fontweight="bold", color=C_RAMP0, va="top")

    # On-Chip Cache Vault holding 1x Volume + 2D Morton Z-curve
    vault = mpatches.FancyBboxPatch((4.0, 16.5), 25.5, 28.5, boxstyle="round,pad=0.3,rounding_size=2.2",
                                    facecolor="#E2EEF8", edgecolor=C_RAMP0, linewidth=1.6)
    ax.add_patch(vault)
    ax.text(16.75, 42.5, "On-Chip Cache Vault", fontsize=8.0, fontweight="bold", color=C_RAMP0, ha="center")
    ax.text(16.75, 39.0, "64 MiB IC / 32-96 MiB L2", fontsize=7.1, color=C_SUB, ha="center")
    _draw_iso_cube(ax, 12.0, 28.5, 5.2, "#B7D2EA", "#6C9BC3", "#2E6A9B", C_RAMP0, lw=1.0)
    # Draw actual 2D Morton Z-order curve icon!
    zx = [19.5, 23.0, 19.5, 23.0, 24.5, 27.5, 24.5, 27.5]
    zy = [32.5, 32.5, 29.0, 29.0, 32.5, 32.5, 29.0, 29.0]
    ax.plot(zx, zy, color=C_ACC1, lw=1.8, marker="o", markersize=2.6)
    ax.text(23.5, 24.5, "2D Morton\nZ-curve", fontsize=7.0, fontweight="bold", color="#8A561E", ha="center")
    ax.text(16.75, 19.0, "1× Half-Vol (27.3 MiB @192)", fontsize=7.2, fontweight="bold", color=C_RAMP0, ha="center")

    # Compact Pose-Shared Stream + Hoisted 8-Coeff CTF Thon Rings -> Register Tile
    ax.annotate("", xy=(36.5, 31.0), xytext=(30.2, 31.0),
                arrowprops=dict(arrowstyle="-|>", color=C_RAMP0, lw=2.1))
    ax.text(33.3, 34.5, "Only M\nslices!", fontsize=7.2, fontweight="bold", color=C_RAMP0, ha="center")

    reg_box = mpatches.FancyBboxPatch((37.0, 15.0), 36.0, 31.0, boxstyle="round,pad=0.35,rounding_size=2.2",
                                      facecolor="white", edgecolor=C_TEAL, linewidth=1.7)
    ax.add_patch(reg_box)
    ax.text(55.0, 43.3, "GPU On-Chip VGPR Register Tile", fontsize=8.2, fontweight="bold", color=C_TEAL, ha="center")

    # Astigmatic Thon-ring icon inside Register Box
    for rad_x, rad_y in ((4.5, 3.1), (3.0, 2.1), (1.5, 1.05)):
        ell = mpatches.Ellipse((45.0, 34.5), rad_x * 2, rad_y * 2, angle=28,
                               facecolor="none", edgecolor=C_ACC1, lw=1.25)
        ax.add_patch(ell)
    ax.text(45.0, 27.6, "8-Coeff Quadratic\nCTF + HAS_SHIFTS", fontsize=7.1, fontweight="bold",
            color="#8A561E", ha="center", va="top")

    # 16 x 32 Register Contraction Grid icon
    gx0, gy0 = 57.5, 29.0
    for r_i in range(4):
        for c_i in range(5):
            cell = mpatches.Rectangle((gx0 + c_i * 2.4, gy0 + r_i * 2.4), 2.1, 2.1,
                                      facecolor=C_RAMP1 if (r_i + c_i) % 2 == 0 else "#9EC2E0",
                                      edgecolor="white", lw=0.5)
            ax.add_patch(cell)
    ax.text(63.5, 27.6, "[16 × 32] Tile\nL2 Contraction", fontsize=7.1, fontweight="bold",
            color=C_RAMP0, ha="center", va="top")
    ax.text(55.0, 17.0, "0 VGPR Spills | Unsplit 1-Wave Ada Dispatch", fontsize=7.0,
            fontweight="bold", color=C_TEAL, ha="center")

    # Output tiny [N, M] Score Card + Success Pill
    ax.annotate("", xy=(80.0, 30.5), xytext=(73.6, 30.5),
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=2.2))
    out_nm = mpatches.FancyBboxPatch((80.5, 21.5), 16.0, 18.0, boxstyle="round,pad=0.3,rounding_size=1.8",
                                     facecolor=C_OK_BG, edgecolor=C_TEAL, lw=1.5)
    ax.add_patch(out_nm)
    ax.text(88.5, 32.5, "[N, M]\nScores", fontsize=8.6, fontweight="bold", color=C_TEAL, ha="center", va="center")
    ax.text(88.5, 24.5, "256 KiB!", fontsize=7.6, fontweight="bold", color=C_TEXT, ha="center")

    pill_ok = mpatches.FancyBboxPatch((4.0, 4.2), 92.0, 7.5, boxstyle="round,pad=0.3,rounding_size=1.8",
                                      facecolor=C_TEAL, edgecolor="none")
    ax.add_patch(pill_ok)
    ax.text(50.0, 7.95, "ZERO 4D Slice Tensor!  486 MiB Working VRAM (-57.6% vs T4 Chunked) | 34.8×–40.1× Faster",
            fontsize=7.0, fontweight="bold", color="white", ha="center", va="center")

    # ---- Panel c: Conventional Scatter M-Step (DC Spherical-Core Atomic Contention) ----
    ax = fig.add_subplot(gs[1, 0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    bg_c = mpatches.FancyBboxPatch((1, 1), 98, 50, boxstyle="round,pad=0.4,rounding_size=2.6",
                                   facecolor="#FCF7F6", edgecolor="#E5C2BC", linewidth=1.3)
    ax.add_patch(bg_c)
    ax.text(2.5, 54.5, "c   Conventional Scatter M-Step (DC Spherical-Core Atomic Serialization)",
            fontsize=10.2, fontweight="bold", color=C_WARN, va="top")

    # Intersecting 2D central slices colliding at glowing DC core (k = 0)
    cx_dc, cy_dc = 26.0, 29.0
    for r_sh, al in ((14.5, 0.14), (10.0, 0.22), (5.5, 0.40)):
        circ = mpatches.Circle((cx_dc, cy_dc), r_sh, facecolor=C_WARN, alpha=al, edgecolor=C_WARN, lw=0.9)
        ax.add_patch(circ)
    for ang_deg in (-62, -24, 18, 55, 92):
        rad = math.radians(ang_deg)
        ax.plot([cx_dc - 16 * math.cos(rad), cx_dc + 16 * math.cos(rad)],
                [cy_dc - 16 * math.sin(rad), cy_dc + 16 * math.sin(rad)],
                color=C_RAMP1, lw=1.6, alpha=0.80)
    # Starburst at DC origin
    star = mpatches.RegularPolygon((cx_dc, cy_dc), numVertices=8, radius=3.8,
                                   facecolor="#FFB703", edgecolor=C_WARN, lw=1.4)
    ax.add_patch(star)
    ax.text(cx_dc, cy_dc, "DC\nk=0", fontsize=6.8, fontweight="bold", color=C_TEXT, ha="center", va="center")
    ax.text(cx_dc, 10.8, "All N Central Slices\nCross Near DC Origin!", fontsize=7.9,
            fontweight="bold", color=C_WARN, ha="center", va="top")

    # Queued threads waiting at Padlock Tollbooth (atomicAdd queue)
    for idx_t, ty_q in enumerate((38.5, 32.0, 25.5, 19.0)):
        t_pill = mpatches.FancyBboxPatch((47.5, ty_q - 2.1), 15.5, 4.2, boxstyle="round,pad=0.2,rounding_size=1.2",
                                         facecolor="white", edgecolor=C_RAMP1, lw=1.1)
        ax.add_patch(t_pill)
        ax.text(55.25, ty_q, f"Slice Thread #{idx_t+1}", fontsize=7.1, fontweight="bold", ha="center", va="center")
        ax.annotate("", xy=(71.5, 29.0), xytext=(63.5, ty_q),
                    arrowprops=dict(arrowstyle="-|>", color=C_WARN, lw=1.5))

    # Cartoon Padlock Tollbooth
    lock_arc = mpatches.Arc((82.5, 34.5), 8.0, 9.0, angle=0, theta1=0, theta2=180,
                            edgecolor=C_WARN, lw=2.8)
    ax.add_patch(lock_arc)
    lock_body = mpatches.FancyBboxPatch((75.0, 21.0), 15.0, 13.5, boxstyle="round,pad=0.3,rounding_size=2.0",
                                        facecolor="#FFE3DE", edgecolor=C_WARN, lw=1.8)
    ax.add_patch(lock_body)
    ax.text(82.5, 28.0, "atomicAdd\nLOCK QUEUE", fontsize=7.6, fontweight="bold",
            color=C_WARN, ha="center", va="center")

    pill_c = mpatches.FancyBboxPatch((47.5, 4.2), 48.0, 7.5, boxstyle="round,pad=0.3,rounding_size=1.8",
                                     facecolor=C_WARN, edgecolor="none")
    ax.add_patch(pill_c)
    ax.text(71.5, 7.95, "24 Global FP32 Atomics / Frequency!\nHardware Serialization at Low-Frequency Core",
            fontsize=7.3, fontweight="bold", color="white", ha="center", va="center")

    # ---- Panel d: TritonCryoEM Lock-Free CSR Brick-Gather M-Step ----
    ax = fig.add_subplot(gs[1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    bg_d = mpatches.FancyBboxPatch((1, 1), 98, 50, boxstyle="round,pad=0.4,rounding_size=2.6",
                                   facecolor="#F2F7FB", edgecolor="#A5C4DF", linewidth=1.4)
    ax.add_patch(bg_d)
    ax.text(2.5, 54.5, "d   TritonCryoEM Lock-Free Plane-to-Brick CSR Gather M-Step",
            fontsize=10.2, fontweight="bold", color=C_RAMP0, va="top")

    # CSR Incidence Clipboard (O(N * D^2) two-axis enumeration!)
    clip = mpatches.FancyBboxPatch((4.0, 16.0), 28.0, 29.0, boxstyle="round,pad=0.3,rounding_size=2.0",
                                   facecolor="white", edgecolor=C_RAMP1, lw=1.5)
    ax.add_patch(clip)
    clip_top = mpatches.FancyBboxPatch((11.0, 43.2), 14.0, 3.2, boxstyle="round,pad=0.2,rounding_size=1.0",
                                       facecolor=C_RAMP0, edgecolor="none")
    ax.add_patch(clip_top)
    ax.text(18.0, 44.8, "CSR Table", fontsize=7.2, fontweight="bold", color="white", ha="center", va="center")
    ax.text(18.0, 39.2, "O(N · D²) 2-Axis Index", fontsize=7.6, fontweight="bold", color=C_RAMP0, ha="center")
    csr_rows = [
        "Brick #0 -> [P1, P4, P9]",
        "Brick #1 -> [P2, P7]",
        "Brick #2 -> [P1, P3, P8]",
        "(No O(N·D³) full scan!)",
    ]
    for r_idx, r_txt in enumerate(csr_rows):
        ax.text(18.0, 34.0 - r_idx * 4.2, r_txt, fontsize=7.0,
                fontweight="bold" if r_idx < 3 else "normal",
                color=C_TEXT if r_idx < 3 else C_TEAL, ha="center")

    ax.annotate("", xy=(38.5, 30.5), xytext=(32.6, 30.5),
                arrowprops=dict(arrowstyle="-|>", color=C_RAMP0, lw=2.0))

    # 2x2 Grid of Exclusive 4x4x4 Lego-Style Isometric Voxel Bricks!
    brick_box = mpatches.FancyBboxPatch((39.0, 14.8), 34.0, 31.8, boxstyle="round,pad=0.3,rounding_size=2.2",
                                        facecolor="#E6F0F8", edgecolor=C_RAMP0, lw=1.5)
    ax.add_patch(brick_box)
    ax.text(56.0, 44.3, "Exclusive 4×4×4 Voxel Bricks", fontsize=7.9, fontweight="bold", color=C_RAMP0, ha="center")
    brick_centers = [(48.0, 35.2, "#B7D6F0", "#6AA0CE", "#2E6A9B"),
                     (63.5, 35.2, "#F9E2C4", "#E2AF73", "#C78A49"),
                     (48.0, 23.0, "#C7E8E5", "#6CB7B1", "#2A7B76"),
                     (63.5, 23.0, "#E2D4E6", "#B696BE", "#98629C")]
    for idx_b, (bx, by, ct, cl, cr) in enumerate(brick_centers):
        _draw_iso_cube(ax, bx, by, 3.4, ct, cl, cr, C_TEXT, lw=0.9)
        ax.text(bx, by - 4.0, f"WG #{idx_b} (64 thr)", fontsize=6.5, fontweight="bold", ha="center", va="top", color=C_TEXT)

    # Output 3D Volume + Hermitian Mirror + Device-Aware Auto-Dispatch Badge
    ax.annotate("", xy=(79.5, 30.5), xytext=(73.5, 30.5),
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=2.1))
    out_3d = mpatches.FancyBboxPatch((80.0, 16.0), 17.0, 29.0, boxstyle="round,pad=0.3,rounding_size=2.0",
                                     facecolor=C_OK_BG, edgecolor=C_TEAL, lw=1.5)
    ax.add_patch(out_3d)
    _draw_iso_cube(ax, 88.5, 34.5, 5.0, "#BCE3DF", "#68B5AE", "#2A7B76", C_TEAL, lw=1.0)
    ax.text(88.5, 25.0, "G_num, G_den\n+ kx=0 Mirror\n-> Wiener 3D", fontsize=7.3,
            fontweight="bold", color=C_TEAL, ha="center", va="center")

    pill_d = mpatches.FancyBboxPatch((3.5, 4.2), 93.0, 7.5, boxstyle="round,pad=0.3,rounding_size=1.8",
                                     facecolor=C_TEAL, edgecolor="none")
    ax.add_patch(pill_d)
    ax.text(50.0, 7.95, "0 Interior FP32 Atomics!  10.5× M-Step on RX 9070 XT | 1.58×–1.71× @ D=320 on 4090/5090 + v0.1.2 Auto-Dispatch",
            fontsize=6.85, fontweight="bold", color="white", ha="center", va="center")

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig_workflow_comparison.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("[Fig 2-New] Saved intuitive cartoon workflow comparison fig_workflow_comparison.png/.pdf")


# ---------------------------------------------------------------------------
# Figure 3 (file: fig2_cross_vendor_bridge_and_roofline): 6-GPU Throughput & Copy BW
# ---------------------------------------------------------------------------
def build_figure_2(t4: dict, g4060: dict, g4080: dict, gfx: dict, g4090: dict, g5090: dict, g5090w: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.35), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.87, bottom=0.16, wspace=0.25)

    boxes = [128, 192, 320]
    x = np.arange(len(boxes))
    w = 0.118

    # Panel a: 6-GPU + C++ Baseline E-step Pose Search Throughput (log scale)
    ax = axes[0]
    style_ax(ax, "y")
    series_e = [
        ("T4: chunked torch-proj. C++", C_ACC2, [t4["benchmarks"][f"D_{d}"]["implementations"]["torch_projectors"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("T4: Triton V2 (4 MiB L2)", C_ACC1, [t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RTX 4060 Ti: V2 (32 MiB)", C_RAMP2, [g4060["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RTX 4080: V2 (64 MiB)", C_4080, [g4080["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RTX 4090: V2 (72 MiB)", C_4090, [g4090["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RX 9070 XT: V2 (64 MiB IC)", C_RAMP0, [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
        ("RTX 5090 (Linux cu128): V2", C_TEAL, [g5090["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["pose_particles_per_sec"] / 1e6 for d in boxes]),
    ]
    offsets = [-3 * w, -2 * w, -w, 0.0, w, 2 * w, 3 * w]
    for (lbl, col, vals), off in zip(series_e, offsets):
        bars = ax.bar(x + off, vals, w, color=col, label=lbl)
        if col in (C_ACC2, C_ACC1, C_RAMP0, C_TEAL):
            for bar in bars:
                v = bar.get_height()
                txt = f"{v:.2f}" if v < 1.0 else (f"{v:.1f}" if v < 10.0 else f"{v:.0f}")
                ax.text(bar.get_x() + bar.get_width() / 2, v * 1.15, txt,
                        ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=col, rotation=90)

    ax.set_yscale("log")
    ax.set_ylim(0.035, 3600.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D = {d}" for d in boxes])
    ax.set_ylabel("E-Step (MPose-Particles / s, log)")
    ax.set_title("a   6-GPU Fused E-Step Throughput", loc="left", pad=7)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor=C_CTX, fontsize=6.7)

    # Panel b: 6-GPU M-Step Weighted Backprojection Throughput (kSlices / s)
    ax = axes[1]
    style_ax(ax, "y")
    series_m = [
        ("T4: torch-projectors C++", C_ACC2, [t4["benchmarks"][f"D_{d}"]["implementations"]["torch_projectors"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("T4: Triton V2 Gather", C_ACC1, [t4["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RTX 4060 Ti: V2 Gather", C_RAMP2, [g4060["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RTX 4080: V2 Gather", C_4080, [g4080["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RX 9070 XT: V2 Gather", C_RAMP0, [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RTX 4090: V2 Gather", C_4090, [g4090["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
        ("RTX 5090 (Win11 cu132): V2", C_TEAL, [g5090w["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["mstep"]["slices_per_sec"] / 1e3 for d in boxes]),
    ]
    for (lbl, col, vals), off in zip(series_m, offsets):
        bars = ax.bar(x + off, vals, w, color=col, label=lbl)
        if col in (C_RAMP0, C_4090, C_TEAL):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 6.0, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col, rotation=90)

    ax.set_ylim(0, 495.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D = {d}" for d in boxes])
    ax.set_ylabel("M-Step (kSlices / s)")
    ax.set_title("b   6-GPU Lock-Free CSR Gather M-Step", loc="left", pad=7)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor=C_CTX, fontsize=6.7)

    # Panel c: Small- (8 MiB) & Large-Buffer (512 MiB) Copy Bandwidth & Cost Value
    ax = axes[2]
    style_ax(ax, "y")
    gpu_labels = ["T4\n(4M)", "4060Ti\n(32M)", "4080\n(64M)", "9070XT\n(64M)", "4090\n(72M)", "5090*\n(96M)"]
    xg = np.arange(len(gpu_labels))
    cache_gbps = [234.42, 1493.53, 1351.82, 1144.29, 2114.06, 4037.02]
    dram_gbps = [243.27, 248.92, 585.52, 546.35, 894.29, 1530.33]
    wb = 0.36

    b_c = ax.bar(xg - wb / 2, cache_gbps, wb, color=C_RAMP0, label="8 MiB Buffer Copy (GB/s)")
    b_d = ax.bar(xg + wb / 2, dram_gbps, wb, color=C_ACC1, label="512 MiB DRAM Copy (GB/s)")

    for bar in b_c:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 55, f"{v:.0f}",
                ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_RAMP0)
    for bar in b_d:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 55, f"{v:.0f}",
                ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#8A561E")

    ax.set_xticks(xg)
    ax.set_xticklabels(gpu_labels, fontsize=8.0)
    ax.set_ylim(0, 4800)
    ax.set_ylabel("Measured Copy Bandwidth (GB / s)")
    ax.set_title("c   Small- & Large-Buffer Copy Bandwidth", loc="left", pad=7)

    em_9070 = 1000.0 / (2.267 + 9.887)
    em_4090 = 1000.0 / (3.046 + 5.087)
    em_5090w = 1000.0 / (1.679 + 3.989)
    em_5090l = 1000.0 / (1.457 + 5.357)
    ax.text(0.03, 0.76,
            f"D=192 V2 Iter/s per 1k USD MSRP:\n"
            f"• RX 9070 XT (599): {em_9070/0.599:.1f}/1k ({em_9070:.1f}/s)\n"
            f"• 5090 Win/Linux:   {em_5090w/1.999:.1f}–{em_5090l/1.999:.1f}/1k*\n"
            f"• RTX 4090 (1,599): {em_4090/1.599:.1f}/1k ({em_4090:.1f}/s)\n"
            f"• 780M Laptop APU:  8.3/s (3.16x T4 C++)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#F6F9FC", edgecolor=C_CTX))
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_CTX, fontsize=7.1)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_cross_vendor_bridge_and_roofline.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("[Fig 3] Saved upgraded fig2_cross_vendor_bridge_and_roofline.png/.pdf")


# ---------------------------------------------------------------------------
# Figure 4 (file: fig3_infinity_cache_phase_transition): Scaling & VRAM
# ---------------------------------------------------------------------------
def build_figure_3(t4: dict, g4060: dict, g4080: dict, gfx: dict, g4090: dict, g5090w: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.35), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.87, bottom=0.17, wspace=0.23)

    boxes = [64, 128, 192, 256, 320]
    vols_mib = [d * d * (d // 2 + 1) * 8 / (1024 ** 2) for d in boxes]
    log_vols = np.log(vols_mib)
    xp = np.arange(len(boxes), dtype=np.float64)

    def tot_v2_eager(doc, d):
        im = doc["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]
        return im["estep"]["avg_ms"] + im["mstep"]["avg_ms"]

    sp_4060 = [tot_v2_eager(t4, d) / tot_v2_eager(g4060, d) for d in boxes]
    sp_4080 = [tot_v2_eager(t4, d) / tot_v2_eager(g4080, d) for d in boxes]
    sp_9070 = [tot_v2_eager(t4, d) / tot_v2_eager(gfx, d) for d in boxes]
    sp_4090 = [tot_v2_eager(t4, d) / tot_v2_eager(g4090, d) for d in boxes]
    sp_5090w = [tot_v2_eager(t4, d) / tot_v2_eager(g5090w, d) for d in boxes]

    style_ax(ax1, "both")
    # Mathematically interpolated x-coordinates where half-volume footprint equals 4, 32, 64, 72, 96 MiB!
    for cap_mib, col_c, ls_c, lbl_c, y_lbl, ha_c in (
        (4.0, C_ACC1, "--", "4 MiB\n(T4)", 7.7, "left"),
        (32.0, C_RAMP2, "--", "32 MiB\n(4060Ti)", 11.2, "left"),
        (64.0, C_RAMP0, "--", "64 MiB\n(9070XT/4080)", 10.1, "right"),
        (72.0, C_4090, ":", "72 MiB\n(4090)", 9.1, "left"),
        (96.0, C_TEAL, "--", "96 MiB\n(5090)", 11.0, "left"),
    ):
        x_cap = float(np.interp(math.log(cap_mib), log_vols, xp))
        ax1.axvline(x_cap, color=col_c, linestyle=ls_c, linewidth=1.1)
        dx_t = -0.05 if ha_c == "right" else 0.05
        ax1.text(x_cap + dx_t, y_lbl, lbl_c, fontsize=7.0, fontweight="bold", color=col_c, ha=ha_c)

    ax1.plot(xp, sp_5090w, marker="^", markersize=6.2, linewidth=2.2, color=C_TEAL,
             label="RTX 5090 (Win11 cu132, 96 MiB L2)")
    ax1.plot(xp, sp_4090, marker="P", markersize=6.0, linewidth=2.0, color=C_4090,
             label="RTX 4090 (72 MiB L2, USD 1,599)")
    ax1.plot(xp, sp_9070, marker="o", markersize=6.4, linewidth=2.3, color=C_RAMP0,
             label="RX 9070 XT (64 MiB IC, USD 599)")
    ax1.plot(xp, sp_4080, marker="v", markersize=5.4, linewidth=1.7, linestyle="-.", color=C_4080,
             label="RTX 4080 (Eager V2, 64 MiB L2)")
    ax1.plot(xp, sp_4060, marker="s", markersize=5.4, linewidth=1.8, color=C_RAMP2,
             label="RTX 4060 Ti (32 MiB L2, USD 399)")

    for i, yv in enumerate(sp_5090w):
        off_xy = (19, -5) if i == 0 else (0, 6)
        ax1.annotate(f"{yv:.2f}x", (xp[i], yv), textcoords="offset points", xytext=off_xy,
                     ha="center", fontsize=7.3, fontweight="bold", color=C_TEAL)
    for i, yv in enumerate(sp_9070):
        off_xy = (0, 8) if i == 0 else ((0, -13) if i in (1, 2, 3) else (0, 6))
        ax1.annotate(f"{yv:.2f}x", (xp[i], yv), textcoords="offset points", xytext=off_xy,
                     ha="center", fontsize=7.4, fontweight="bold", color=C_RAMP0)

    ax1.set_xticks(xp)
    ax1.set_xticklabels([f"D={d}\n({v:.1f} MiB)" for d, v in zip(boxes, vols_mib)], fontsize=8.2)
    ax1.set_ylim(0.5, 12.8)
    ax1.set_xlabel("Box Size D (3D Complex64 Half-Volume Size)")
    ax1.set_ylabel("Eager V2 E+M Speedup vs. Tesla T4")
    ax1.set_title("a   Cross-GPU Scaling Across 5 Cache Tiers", loc="left", pad=7)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_CTX, fontsize=6.9)

    # Panel b: Theoretical 4D Tensor Size vs Measured Working VRAM
    style_ax(ax2, "y")
    unfused_gib = [1024 * 64 * d * (d // 2 + 1) * 8 / (1024 ** 3) for d in boxes]
    v2_estep_gib = [gfx["benchmarks"][f"D_{d}"]["implementations"]["triton_v2"]["estep"]["working_vram_delta_mib"] / 1024.0 for d in boxes]
    t4_base_gib = [t4["benchmarks"][f"D_{d}"]["implementations"]["torch_projectors"]["estep"]["working_vram_delta_mib"] / 1024.0 for d in boxes]

    wb = 0.27
    ax2.bar(xp - wb, unfused_gib, wb, color=C_RAMP4, edgecolor=C_RAMP2, linewidth=0.85,
            label="Theoretical Full 4D Tensor [N, M, D, H]")
    ax2.bar(xp, t4_base_gib, wb, color=C_ACC2, alpha=0.88,
            label="Measured Chunked C++ Baseline (T4)")
    ax2.bar(xp + wb, v2_estep_gib, wb, color=C_RAMP0,
            label="Measured Triton V2 Working VRAM")

    ax2.axhline(8.0, color=C_RAMP2, linestyle=":", linewidth=1.2)
    ax2.axhline(16.0, color=C_WARN, linestyle="--", linewidth=1.2)
    ax2.text(0.02, 8.5, "8 GiB Card Limit (RTX 4060 Ti)", fontsize=7.5, fontweight="bold", color=C_RAMP2)
    ax2.text(0.02, 16.6, "16 GiB Card Limit (RX 9070 XT / 4080 / T4)", fontsize=7.5, fontweight="bold", color=C_WARN)

    for i, (ug, bg_m, vg) in enumerate(zip(unfused_gib, t4_base_gib, v2_estep_gib)):
        ax2.text(xp[i] - wb, ug + 0.45, f"{ug:.1f}\nGiB", ha="center", va="bottom", fontsize=7.1, color=C_SUB)
        ax2.text(xp[i] + wb, vg + 0.45, f"{vg*1024:.0f}\nMiB", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=C_RAMP0)

    ax2.text(0.03, 0.78,
             "Measured D=320 Incremental VRAM (T4):\n"
             "• Chunked C++ baseline: 1,147 MiB\n"
             "• Triton V2 stream:       486 MiB (-57.6%)\n"
             "• Triton V1 direct reg:     0.25 MiB",
             transform=ax2.transAxes, ha="left", va="top", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.28", facecolor=C_OK_BG, edgecolor="#B8DCD9"))

    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"D={d}" for d in boxes])
    ax2.set_ylim(0, 31.0)
    ax2.set_xlabel("Box Size D (N = 1,024 Particles, M = 64 Poses)")
    ax2.set_ylabel("E-Step Memory Footprint (GiB)")
    ax2.set_title("b   4D Tensor Avoidance & Measured Working VRAM", loc="left", pad=7)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_CTX, fontsize=7.1)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_infinity_cache_phase_transition.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("[Fig 4] Saved upgraded fig3_infinity_cache_phase_transition.png/.pdf")


def main() -> None:
    res_dir = ROOT / "benchmarks" / "results"
    gfx = json.loads((res_dir / "benchmark_results_gfx1201.json").read_text(encoding="utf-8"))
    t4 = json.loads((res_dir / "benchmark_results_T4.json").read_text(encoding="utf-8"))
    g4060 = json.loads((res_dir / "benchmark_results_RTX4060TI.json").read_text(encoding="utf-8"))
    g4080 = json.loads((res_dir / "benchmark_results_RTX4080.json").read_text(encoding="utf-8"))
    g4090 = json.loads((res_dir / "benchmark_results_RTX4090.json").read_text(encoding="utf-8"))
    g5090 = json.loads((res_dir / "benchmark_results_RTX5090.json").read_text(encoding="utf-8"))
    g5090w = json.loads((res_dir / "benchmark_results_RTX5090_WIN_CU132.json").read_text(encoding="utf-8"))
    emp = json.loads((ROOT / "benchmarks" / "results" / "empiar10028_v012" / "empiar10028_validation_results.json").read_text(encoding="utf-8"))

    build_figure_1(emp)
    build_workflow_comparison_figure()
    build_figure_2(t4, g4060, g4080, gfx, g4090, g5090, g5090w)
    build_figure_3(t4, g4060, g4080, gfx, g4090, g5090w)


if __name__ == "__main__":
    main()
