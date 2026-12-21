"""Generate publication-grade bilingual Figure 7 (EN & ZH) for TritonCryoEM v0.2.3.

Matches the exact Dopely Retro Blues palette, 4-panel rounded-card geometry,
and 2520x1520 resolution of ``paper/fig6_v023_cross_platform_{en,zh}.png``.

Inputs:
  - benchmarks/results/autograd_rtx4090_v023/autograd_gpu_rtx4090_d64.json
  - benchmarks/results/autograd_rtx4090_v023/autograd_gpu_rtx4090_d128_warm.json
  - benchmarks/results/autograd_rtx4090_v023/autograd_fig7_data_d128.npz
  - benchmarks/results/autograd_rtx4090_v023/autograd_fig7_meta_d128.json

Outputs:
  - paper/fig7_v023_differentiable_en.png
  - paper/fig7_v023_differentiable_zh.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "benchmarks" / "results" / "autograd_rtx4090_v023"
PAPER_DIR = ROOT / "paper"

# Unified Dopely Retro Blues palette (identical to manuscript_v023_draft.tex & Fig. 6)
C_NAVY = "#004B87"
C_STEEL = "#2E6A9B"
C_SLATE = "#5D88B0"
C_TEAL = "#2A7B76"
C_AMBER = "#C78A49"
C_CORAL = "#C44536"
C_TEXT = "#1E242B"
C_MUTED = "#52606D"
C_BORDER = "#D4E0EC"
C_GRID = "#E6EDF4"
C_PILL_OK = "#EAF5F3"
C_PILL_NAVY = "#EEF4FA"
C_PILL_WARN = "#FDF1EF"

# Clean cryo-EM diverging colormap for conformational difference maps (navy - white - coral/amber)
CMAP_DIFF = LinearSegmentedColormap.from_list(
    "cryo_diff",
    ["#004B87", "#5D92BE", "#F7F9FB", "#D88955", "#B5382A"],
    N=256,
)
# Clean cryo-EM sequential density colormap (deep charcoal-navy to warm ivory/cyan-white)
CMAP_DENS = LinearSegmentedColormap.from_list(
    "cryo_dens",
    ["#101923", "#1C3F60", "#2F6D8E", "#6CA7B8", "#C8DCE6", "#F7FAFC"],
    N=256,
)


def _add_card(ax_bg: plt.Axes, fig: plt.Figure, x: float, y: float, w: float, h: float, letter: str, title: str) -> None:
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        transform=ax_bg.transAxes,
        facecolor="#FFFFFF",
        edgecolor=C_BORDER,
        linewidth=1.35,
        zorder=1,
    )
    ax_bg.add_patch(rect)
    fig.text(
        x + 0.014, y + h - 0.019, letter,
        fontsize=11.4, fontweight="bold", color=C_NAVY,
        va="top", ha="left", zorder=10,
    )
    fig.text(
        x + 0.031, y + h - 0.019, title,
        fontsize=10.3, fontweight="bold", color=C_TEXT,
        va="top", ha="left", zorder=10,
    )


def _add_pill(ax_bg: plt.Axes, fig: plt.Figure, x: float, y: float, w: float, h: float, text: str, fc: str = C_PILL_OK, tc: str = C_TEAL) -> None:
    pill = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.007",
        transform=ax_bg.transAxes,
        facecolor=fc,
        edgecolor="none",
        zorder=2,
    )
    ax_bg.add_patch(pill)
    fig.text(
        x + w / 2.0, y + h / 2.0, text,
        fontsize=7.35, fontweight="bold", color=tc,
        va="center", ha="center", zorder=10,
    )


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8A98A8")
    ax.spines["bottom"].set_color("#8A98A8")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(colors=C_TEXT, labelsize=8.0, length=3.0, width=0.8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def render_figure(lang: str, d64: dict, d128: dict, meta: dict, npz: dict) -> Path:
    is_zh = lang == "zh"
    if is_zh:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.default"] = "regular"

    # 12.6 x 7.6 in at 200 dpi = exact 2520 x 1520 px (identical to Fig. 6)
    fig = plt.figure(figsize=(12.6, 7.6), dpi=200, facecolor="#FFFFFF")
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-10)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    # Card bounds (figure coordinates)
    mx, my, gx, gy = 0.015, 0.018, 0.016, 0.022
    cw = (1.0 - 2 * mx - gx) / 2.0
    ch = (1.0 - 2 * my - gy) / 2.0
    xL, xR = mx, mx + cw + gx
    yB, yT = my, my + ch + gy

    # =========================================================================
    # CARD A: Steady-State Forward+Backward Latency & Exact Adjointness
    # =========================================================================
    _add_card(
        ax_bg, fig, xL, yT, cw, ch, "a",
        "精确伴随可微算子稳态耗时与伴随精度（RTX 4090）" if is_zh
        else "Exact-Adjoint Operator Latency & Adjointness (RTX 4090)",
    )

    # Sub-panel a1: Grouped latency bars (D=64 vs D=128)
    ax_a1 = fig.add_axes([xL + 0.055, yT + 0.104, 0.200, 0.246], zorder=5)
    _style_ax(ax_a1, grid_axis="y")
    labels_op = (
        ["三线性\nCSR FP32\n(220 MiB)", "三线性\nOp-8 FP64\n(272 MiB)", "1× 三次\nCatmull–Rom\n(195 MiB)"] if is_zh
        else ["Trilinear\nCSR FP32\n(220 MiB)", "Trilinear\nOp-8 FP64\n(272 MiB)", "1× Tricubic\nCatmull–Rom\n(195 MiB)"]
    )
    t64 = [
        d64["throughput"]["linear_csr_fp32"]["steady_median_ms"],
        d64["throughput"]["linear_op8_fp64"]["steady_median_ms"],
        d64["throughput"]["cubic_catmull_rom"]["steady_median_ms"],
    ]
    t128 = [
        d128["throughput"]["linear_csr_fp32"]["steady_median_ms"],
        d128["throughput"]["linear_op8_fp64"]["steady_median_ms"],
        d128["throughput"]["cubic_catmull_rom"]["steady_median_ms"],
    ]
    xi = np.arange(3)
    bw = 0.34
    b1 = ax_a1.bar(xi - bw / 2, t64, bw, color=C_SLATE, edgecolor="none",
                   label="D=64, N=256", zorder=3)
    b2 = ax_a1.bar(xi + bw / 2, t128, bw, color=C_NAVY, edgecolor="none",
                   label="D=128, N=512", zorder=3)
    for rect, val in zip(b1, t64):
        ax_a1.text(rect.get_x() + rect.get_width() / 2, val + 0.35, f"{val:.2f}",
                   ha="center", va="bottom", fontsize=7.2, color=C_MUTED, fontweight="bold")
    for rect, val in zip(b2, t128):
        ax_a1.text(rect.get_x() + rect.get_width() / 2, val + 0.35, f"{val:.2f}",
                   ha="center", va="bottom", fontsize=7.4, color=C_NAVY, fontweight="bold")
    ax_a1.set_xticks(xi)
    ax_a1.set_xticklabels(labels_op, fontsize=7.15)
    ax_a1.set_ylim(0, 17.5)
    ax_a1.set_ylabel("前向+反向单步耗时 (ms)" if is_zh else "Fwd + Bwd step latency (ms)", fontsize=8.2)
    ax_a1.set_title("稳态耗时（3 轮×12 步）" if is_zh else "Steady-State Step (3×12 iters)",
                    fontsize=8.5, fontweight="bold", color=C_NAVY, pad=22)
    ax_a1.legend(frameon=False, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.48, 1.00),
                 ncol=2, columnspacing=0.9, handlelength=1.4, handletextpad=0.4)

    # Sub-panel a2: Adjointness eps_pair & gradient parity on log scale
    ax_a2 = fig.add_axes([xL + 0.312, yT + 0.104, 0.152, 0.246], zorder=5)
    _style_ax(ax_a2, grid_axis="x")
    eps_vals = [
        d128["parity_and_adjoint"]["linear_fp32_csr"]["eps_pair"],
        d128["parity_and_adjoint"]["linear_op8_fp64"]["eps_pair"],
        d128["parity_and_adjoint"]["cubic_catmull_rom"]["eps_pair"],
    ]
    grad_vals = [
        d128["parity_and_adjoint"]["linear_fp32_csr"]["grad_e2"],
        d128["parity_and_adjoint"]["linear_op8_fp64"]["grad_e2"],
        d128["parity_and_adjoint"]["cubic_catmull_rom"]["grad_e2"],
    ]
    y_pos = np.arange(3)[::-1]
    h_bar = 0.32
    ax_a2.barh(y_pos + h_bar / 2, eps_vals, height=h_bar, color=C_TEAL,
               label=(r"伴随 $\varepsilon_{\mathrm{pair}}$" if is_zh else r"Adjoint $\varepsilon_{\mathrm{pair}}$"), zorder=3)
    ax_a2.barh(y_pos - h_bar / 2, grad_vals, height=h_bar, color=C_AMBER,
               label=(r"梯度 $e_2$" if is_zh else r"Grad $e_2$"), zorder=3)
    ax_a2.axvline(1e-5, color=C_CORAL, linestyle="--", linewidth=1.1, zorder=4)
    ax_a2.text(1.4e-5, 2.42, r"$10^{-5}$" + "\n" + ("验收限" if is_zh else "tol."),
               fontsize=6.7, color=C_CORAL, fontweight="bold", va="top", ha="left")
    for yp, ev, gv in zip(y_pos, eps_vals, grad_vals):
        ax_a2.text(ev * 1.55, yp + h_bar / 2, f"{ev:.1e}", va="center", ha="left", fontsize=6.5, color=C_TEAL, fontweight="bold")
        # Place amber value cleanly INSIDE the bar in white so it never hits the 1e-5 dashed line
        ax_a2.text(gv * 0.62, yp - h_bar / 2, f"{gv:.1e}", va="center", ha="right", fontsize=6.4, color="#FFFFFF", fontweight="bold")
    ax_a2.set_xscale("log")
    ax_a2.set_xlim(3e-10, 2.5e-4)
    ax_a2.set_ylim(-0.55, 2.58)
    ax_a2.set_yticks(y_pos)
    ax_a2.set_yticklabels(["CSR FP32", "Op-8 FP64", "1× Cubic"] if not is_zh else ["CSR FP32", "Op-8 FP64", "1× 三次"], fontsize=7.5)
    ax_a2.set_xlabel("相对误差（对数刻度）" if is_zh else "Relative error (log scale)", fontsize=8.0)
    ax_a2.set_title("伴随一致性与参考梯度误差" if is_zh else "Adjointness & Grad Parity",
                    fontsize=8.5, fontweight="bold", color=C_NAVY, pad=22)
    ax_a2.legend(frameon=False, fontsize=6.9, loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
                 columnspacing=0.9, handlelength=1.4, handletextpad=0.4)

    _add_pill(
        ax_bg, fig, xL + 0.014, yT + 0.014, cw - 0.028, 0.035,
        r"$D=128$ 峰值显存 195–272 MiB · 轮间漂移 $\leq 0.52\%$ · 全算子通过复双精度有限差分梯度检验（含 $D_2/O$ 与 $\Pi_n$）" if is_zh
        else r"$D=128$ peak VRAM 195–272 MiB · drift $\leq 0.52\%$ · finite-diff. gradient check PASS (core, shifts, CTF, $D_2/O$, $\Pi_n$)",
        fc=C_PILL_NAVY, tc=C_NAVY,
    )

    # =========================================================================
    # CARD B: Missing-Cone Regularized Reconstruction (Real XZ Slices + L-BFGS)
    # =========================================================================
    _add_card(
        ax_bg, fig, xR, yT, cw, ch, "b",
        r"优势取向缺失锥正则化重构与 $k_x=0$ 对照（倾角 $\leq 25^\circ, D=128$）" if is_zh
        else r"Missing-Cone Regularized Reconstruction & $k_x=0$ Control (Tilt $\leq 25^\circ, D=128$)",
    )

    # 4 real central XZ orthogonal slices cropped to central 92x92 region
    sl_keys = [
        ("a_gt_xz", "真实参考密度" if is_zh else "Ground truth", "参考模型" if is_zh else "Reference", C_TEXT),
        ("a_wiener_xz", "维纳反投影" if is_zh else "Wiener backproj.", "CC = 0.909", C_AMBER),
        ("a_exact_xz", "精确伴随 L-BFGS+TV" if is_zh else "Exact L-BFGS+TV", "CC = 0.970", C_TEAL),
        ("a_broken_xz", r"$k_x=0$ 缺因子对照" if is_zh else r"Broken $k_x=0$ ctrl", "CC = 0.948", C_CORAL),
    ]
    crop = slice(18, 110)
    vmax_a = float(np.percentile(npz["a_gt_xz"][crop, crop], 99.8))
    sl_w = 0.097
    sl_h = 0.138
    sl_gap = 0.013
    sl_x0 = xR + 0.022
    sl_y0 = yT + 0.270
    for idx, (k, ttl, badge, col) in enumerate(sl_keys):
        ax_s = fig.add_axes([sl_x0 + idx * (sl_w + sl_gap), sl_y0, sl_w, sl_h], zorder=5)
        img = np.clip(npz[k][crop, crop], 0.0, vmax_a)
        ax_s.imshow(img, origin="lower", cmap=CMAP_DENS, vmin=0.0, vmax=vmax_a, interpolation="bilinear")
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_edgecolor(col if idx > 0 else "#9AA8B6")
            sp.set_linewidth(1.5 if idx == 2 else 1.05)
        ax_s.set_title(ttl, fontsize=7.6, fontweight="bold", color=C_TEXT, pad=3)
        # Badge inside bottom-right
        ax_s.text(
            0.50, 0.06, badge, transform=ax_s.transAxes,
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=col, edgecolor="none", alpha=0.88),
        )
        if idx == 0:
            # Show X / Z orientation axes cleanly in top-left of Ground truth slice
            ax_s.annotate("", xy=(14, 78), xytext=(14, 58),
                          arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.1))
            ax_s.annotate("", xy=(34, 58), xytext=(14, 58),
                          arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.1))
            ax_s.text(14, 81, "z", color="#FFFFFF", fontsize=7.3, fontweight="bold", ha="center", va="bottom")
            ax_s.text(37, 58, "x", color="#FFFFFF", fontsize=7.3, fontweight="bold", ha="left", va="center")
        if idx == 1:
            # Subtle vertical elongation cue
            ax_s.text(0.50, 0.93, "65° 缺失锥拉长" if is_zh else "65° cone stretch",
                      transform=ax_s.transAxes, ha="center", va="top",
                      fontsize=6.5, color="#FCE8C8", fontweight="bold")

    # Bottom of Card B: Real L-BFGS convergence trajectory (CC vs function evaluations)
    ax_b = fig.add_axes([xR + 0.056, yT + 0.050, cw - 0.078, 0.160], zorder=5)
    _style_ax(ax_b, grid_axis="both")
    cc_fp64 = meta["demo_a_cc_hist"]["op8_fp64"]
    cc_fp32 = meta["demo_a_cc_hist"]["csr_fp32"]
    cc_brk = meta["demo_a_cc_hist"]["broken_kx0"]
    ev_64 = np.arange(1, len(cc_fp64) + 1)
    ev_32 = np.arange(1, len(cc_fp32) + 1)
    ev_bk = np.arange(1, len(cc_brk) + 1)

    ax_b.axhline(meta["demo_a_cc"]["wiener"], color=C_AMBER, linestyle=":", linewidth=1.25,
                 label=("维纳基线 (0.909)" if is_zh else "Wiener baseline (0.909)"), zorder=2)
    ax_b.axvspan(1, 24, color=C_PILL_WARN, alpha=0.85, zorder=1)
    ax_b.plot(ev_64, cc_fp64, color=C_NAVY, linewidth=2.1,
              label=("Op-8 FP64 (0.970, 0.84 s)" if is_zh else "Op-8 FP64 (0.970, 0.84 s)"), zorder=4)
    ax_b.plot(ev_32, cc_fp32, color=C_TEAL, linewidth=1.6, linestyle="--",
              label=("CSR FP32 (0.970, 1.03 s)" if is_zh else "CSR FP32 (0.970, 1.03 s)"), zorder=5)
    ax_b.plot(ev_bk, cc_brk, color=C_CORAL, linewidth=1.8,
              label=(r"$k_x=0$ 缺因子对照 (0.948)" if is_zh else r"Broken $k_x=0$ ctrl (0.948)"), zorder=4)
    ax_b.text(12.5, 0.956, "强 Wolfe 线搜索停滞\n（前 24 步无下降）" if is_zh else "Strong-Wolfe stall\n(flat for 24 evals)",
              ha="center", va="center", fontsize=6.9, color=C_CORAL, fontweight="bold")
    ax_b.annotate("", xy=(13.5, 0.910), xytext=(12.5, 0.942),
                  arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.95))
    ax_b.set_xlim(1, 57)
    ax_b.set_ylim(0.902, 0.976)
    ax_b.set_xlabel("L-BFGS 强 Wolfe 目标函数评估次数" if is_zh else "L-BFGS strong-Wolfe function evaluations", fontsize=7.9)
    ax_b.set_ylabel("三维皮尔逊 CC" if is_zh else "3D map CC", fontsize=8.0)
    # Place legend cleanly ABOVE curve with zero overlap against any trajectory
    ax_b.legend(frameon=False, fontsize=6.7, loc="lower center", bbox_to_anchor=(0.49, 1.01),
                ncol=2, columnspacing=1.1, handlelength=1.8, handletextpad=0.45)

    # =========================================================================
    # CARD C: Differentiable 3DVA Latent Coordinate Recovery (Real Scatter)
    # =========================================================================
    _add_card(
        ax_bg, fig, xL, yB, cw, ch, "c",
        "去污剂胶束干扰下三维变异性分析（3DVA）构象坐标恢复" if is_zh
        else "Continuous 3D Variability (3DVA) Coordinate Recovery in Micelle Noise",
    )

    z_true = npz["b_z_true"]
    z_plain = npz["b_z_plain"]
    z_defl = npz["b_z_defl"]

    ax_c1 = fig.add_axes([xL + 0.056, yB + 0.102, 0.175, 0.278], zorder=5)
    _style_ax(ax_c1, grid_axis="both")
    ax_c1.plot([-1.35, 1.35], [-1.35, 1.35], color="#9AA8B6", linestyle="--", linewidth=1.0, zorder=2)
    ax_c1.scatter(z_true, z_plain, s=9.5, alpha=0.58, color=C_AMBER, edgecolors="none", zorder=3)
    ax_c1.set_xlim(-1.35, 1.35)
    ax_c1.set_ylim(-1.65, 1.65)
    ax_c1.set_title(r"常规 $L_2$ 目标（无胶束抑制）" if is_zh else r"Plain $L_2$ Objective (No Deflation)",
                    fontsize=8.2, fontweight="bold", color="#8C5820", pad=6)
    ax_c1.set_xlabel(r"真实构象坐标 $z_{\mathrm{true}}$" if is_zh else r"True coordinate $z_{\mathrm{true}}$", fontsize=7.9)
    ax_c1.set_ylabel(r"估计构象坐标 $\hat{z}$（标准化）" if is_zh else r"Recovered $\hat{z}$ (standardized)", fontsize=7.9)
    ax_c1.text(0.06, 0.93, f"|r| = {meta['demo_b_metrics']['plain_z_corr']:.3f}",
               transform=ax_c1.transAxes, ha="left", va="top", fontsize=8.2, fontweight="bold", color=C_CORAL,
               bbox=dict(boxstyle="round,pad=0.26", facecolor=C_PILL_WARN, edgecolor=C_CORAL, lw=0.8))

    ax_c2 = fig.add_axes([xL + 0.280, yB + 0.102, 0.175, 0.278], zorder=5)
    _style_ax(ax_c2, grid_axis="both")
    ax_c2.scatter(z_true, z_defl, s=11.0, alpha=0.45, color=C_TEAL, edgecolors="none", zorder=3)
    ax_c2.plot([-1.35, 1.35], [-1.35, 1.35], color="#FFFFFF", linestyle="--", linewidth=0.9, zorder=4)
    ax_c2.plot([-1.35, 1.35], [-1.35, 1.35], color="#64748B", linestyle=":", linewidth=0.85, zorder=2)
    ax_c2.set_xlim(-1.35, 1.35)
    ax_c2.set_ylim(-1.65, 1.65)
    ax_c2.set_title(r"联合秩 5 环形胶束抑制 $\Pi_n$" if is_zh else r"With Rank-5 Micelle Deflation $\Pi_n$",
                    fontsize=8.2, fontweight="bold", color=C_TEAL, pad=6)
    ax_c2.set_xlabel(r"真实构象坐标 $z_{\mathrm{true}}$" if is_zh else r"True coordinate $z_{\mathrm{true}}$", fontsize=7.9)
    ax_c2.text(0.06, 0.93, f"|r| = {meta['demo_b_metrics']['defl_z_corr']:.3f}",
               transform=ax_c2.transAxes, ha="left", va="top", fontsize=8.2, fontweight="bold", color=C_TEAL,
               bbox=dict(boxstyle="round,pad=0.26", facecolor=C_PILL_OK, edgecolor=C_TEAL, lw=0.8))

    _add_pill(
        ax_bg, fig, xL + 0.014, yB + 0.014, cw - 0.028, 0.035,
        r"$D=128, N=512$ 颗粒 · 16–50 Å 强去污剂胶束涨落 · 120 步变量投影 3DVA 耗时 1.55 s（显存 421.7 MiB）" if is_zh
        else r"$D=128, N=512$ particles · 16–50 Å micelle fluctuations · 120-step 3DVA in 1.55 s (421.7 MiB VRAM)",
        fc=C_PILL_OK, tc=C_TEAL,
    )

    # =========================================================================
    # CARD D: Recovered 3D Conformational Difference Map (Real XY Slices + Bar)
    # =========================================================================
    _add_card(
        ax_bg, fig, xR, yB, cw, ch, "d",
        r"三维构象差异图恢复对比（$\Delta V$，中心 XY 切片）与定量汇总" if is_zh
        else r"Recovered 3D Conformational Difference Map ($\Delta V$, XY Slice) & Metrics",
    )

    # 3 real XY slices at z_slice_idx (cropped around dipole: y in [26:114], x in [34:122])
    u_true = npz["b_u_true_xy"]
    u_plain = npz["b_u_plain_xy"]
    u_defl = npz["b_u_defl_xy"]
    cy, cx = slice(26, 114), slice(34, 122)

    def _norm_sym(arr: np.ndarray) -> np.ndarray:
        s = float(np.percentile(np.abs(arr), 99.6)) + 1e-12
        return np.clip(arr / s, -1.0, 1.0)

    diff_slices = [
        (_norm_sym(u_true[cy, cx]), r"真实构象差异 $\Delta V$" if is_zh else r"True mode $\Delta V$",
         "结构域位移偶极" if is_zh else "Domain shift", C_TEXT),
        (_norm_sym(u_plain[cy, cx]), r"常规 $L_2$ 3DVA" if is_zh else r"Plain $L_2$ 3DVA",
         f"Mode CC = {meta['demo_b_metrics']['plain_mode_cc']:.3f}", C_AMBER),
        (_norm_sym(u_defl[cy, cx]), r"联合 $\Pi_n$ 抑制 3DVA" if is_zh else r"$\Pi_n$-deflated 3DVA",
         f"Mode CC = {meta['demo_b_metrics']['defl_mode_cc']:.3f}", C_TEAL),
    ]
    dw = 0.122
    dh = 0.176
    dgap = 0.017
    dx0 = xR + 0.025
    dy0 = yB + 0.226
    im_ref = None
    for idx, (arr, ttl, badge, col) in enumerate(diff_slices):
        ax_d = fig.add_axes([dx0 + idx * (dw + dgap), dy0, dw, dh], zorder=5)
        im_ref = ax_d.imshow(arr, origin="lower", cmap=CMAP_DIFF, vmin=-1.0, vmax=1.0, interpolation="bilinear")
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        for sp in ax_d.spines.values():
            sp.set_edgecolor(col if idx > 0 else "#9AA8B6")
            sp.set_linewidth(1.6 if idx == 2 else 1.05)
        ax_d.set_title(ttl, fontsize=7.9, fontweight="bold", color=C_TEXT, pad=4)
        ax_d.text(
            0.50, 0.05, badge, transform=ax_d.transAxes,
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=col, edgecolor="none", alpha=0.88),
        )
        if idx == 0:
            ax_d.text(0.06, 0.93, "z = 55", transform=ax_d.transAxes, ha="left", va="top",
                      fontsize=6.9, fontweight="bold", color=C_TEXT,
                      bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="none", alpha=0.82))

    # Slim vertical colorbar to the right of the 3rd slice
    cax = fig.add_axes([dx0 + 3 * dw + 2 * dgap + 0.008, dy0 + 0.012, 0.010, dh - 0.024], zorder=5)
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["-", "0", "+"])
    cb.ax.tick_params(labelsize=7.5, length=2.0)
    cb.outline.set_edgecolor("#9AA8B6")
    cb.outline.set_linewidth(0.75)

    # Bottom of Card D: Horizontal quantitative comparison bars for Demo B
    ax_db = fig.add_axes([xR + 0.122, yB + 0.095, cw - 0.148, 0.088], zorder=5)
    _style_ax(ax_db, grid_axis="x")
    m_labels = (
        [r"三维模式 CC ($\Delta V$)", r"构象坐标 $|r(\hat{z}, z)|$"] if is_zh
        else [r"3D mode CC ($\Delta V$)", r"Coord. $|r(\hat{z}, z)|$"]
    )
    plain_v = [meta["demo_b_metrics"]["plain_mode_cc"], meta["demo_b_metrics"]["plain_z_corr"]]
    defl_v = [meta["demo_b_metrics"]["defl_mode_cc"], meta["demo_b_metrics"]["defl_z_corr"]]
    ym = np.arange(2)
    bh = 0.34
    ax_db.barh(ym - bh / 2, plain_v, height=bh, color=C_AMBER,
               label=(r"常规 $L_2$（无胶束抑制）" if is_zh else r"Plain $L_2$ (no deflation)"), zorder=3)
    ax_db.barh(ym + bh / 2, defl_v, height=bh, color=C_TEAL,
               label=(r"联合秩 5 胶束抑制 $\Pi_n$" if is_zh else r"With rank-5 $\Pi_n$ deflation"), zorder=3)
    for y0, pv, dv in zip(ym, plain_v, defl_v):
        ax_db.text(pv + 0.02, y0 - bh / 2, f"{pv:.3f}", va="center", ha="left", fontsize=7.5, color="#8C5820", fontweight="bold")
        ax_db.text(dv + 0.02, y0 + bh / 2, f"{dv:.3f}", va="center", ha="left", fontsize=7.5, color=C_TEAL, fontweight="bold")
    ax_db.set_xlim(0.0, 1.18)
    ax_db.set_yticks(ym)
    ax_db.set_yticklabels(m_labels, fontsize=7.6)
    ax_db.set_xlabel("与真实构象模式相关系数" if is_zh else "Correlation with ground truth", fontsize=7.7, labelpad=2)
    ax_db.legend(frameon=False, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.45, 1.03),
                 ncol=2, columnspacing=1.2, handlelength=1.5, handletextpad=0.45)

    _add_pill(
        ax_bg, fig, xR + 0.014, yB + 0.014, cw - 0.028, 0.035,
        r"秩 5 算子 $\Pi_n$ 将构象坐标 $|r|$ 由 0.407 提至 1.000，三维差异图 CC 由 0.197 提至 0.999" if is_zh
        else r"Rank-5 $\Pi_n$ raises conformational $|r|$ from 0.407 to 1.000 and 3D mode CC from 0.197 to 0.999",
        fc=C_PILL_OK, tc=C_TEAL,
    )

    out_path = PAPER_DIR / f"fig7_v023_differentiable_{lang}.png"
    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def main() -> None:
    d64 = json.loads((RES_DIR / "autograd_gpu_rtx4090_d64.json").read_text(encoding="utf-8"))
    d128 = json.loads((RES_DIR / "autograd_gpu_rtx4090_d128_warm.json").read_text(encoding="utf-8"))
    meta = json.loads((RES_DIR / "autograd_fig7_meta_d128.json").read_text(encoding="utf-8"))
    npz = dict(np.load(RES_DIR / "autograd_fig7_data_d128.npz"))

    for lang in ("en", "zh"):
        p = render_figure(lang, d64, d128, meta, npz)
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
