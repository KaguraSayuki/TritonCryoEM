"""Generate publication-grade bilingual Figure 8 (EN & ZH) for TritonCryoEM v0.2.3.

Visualizes the K=3 replicate four-model CryoAgentBench-8 v2 evaluation from
benchmarks/results/agent_eval_v023/summary_k3_v2.json in the exact Dopely Retro
Blues palette and 2520x1520 rounded-card layout of Figures 6 and 7, with all
legends strictly outside plot areas.

Outputs:
  - paper/fig8_v023_agent_interface_en.png
  - paper/fig8_v023_agent_interface_zh.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = ROOT / "benchmarks" / "results" / "agent_eval_v023" / "summary_k3_v2.json"
PAPER_DIR = ROOT / "paper"

C_NAVY = "#004B87"
C_STEEL = "#2E6A9B"
C_SLATE = "#5D88B0"
C_TEAL = "#2A7B76"
C_TEAL_LT = "#8CC7C1"
C_AMBER = "#C78A49"
C_AMBER_LT = "#E9C79B"
C_CORAL = "#C44536"
C_TEXT = "#1E242B"
C_MUTED = "#52606D"
C_BORDER = "#D4E0EC"
C_GRID = "#E6EDF4"
C_PILL_OK = "#EAF5F3"
C_PILL_NAVY = "#EEF4FA"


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
    fig.text(x + 0.014, y + h - 0.018, letter, fontsize=11.4, fontweight="bold", color=C_NAVY, va="top", ha="left", zorder=10)
    fig.text(x + 0.031, y + h - 0.018, title, fontsize=10.1, fontweight="bold", color=C_TEXT, va="top", ha="left", zorder=10)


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
    fig.text(x + w / 2.0, y + h / 2.0, text, fontsize=7.15, fontweight="bold", color=tc, va="center", ha="center", zorder=10)


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8A98A8")
    ax.spines["bottom"].set_color("#8A98A8")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(colors=C_TEXT, labelsize=7.7, length=3.0, width=0.8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def render_figure(lang: str, summary: dict) -> Path:
    is_zh = lang == "zh"
    if is_zh:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.default"] = "regular"

    models = summary["models"]
    pooled = summary["pooled"]
    short_names = [m["short"] for m in models]

    fig = plt.figure(figsize=(12.6, 7.6), dpi=200, facecolor="#FFFFFF")
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-10)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    mx, my, gx, gy = 0.015, 0.018, 0.016, 0.022
    cw = (1.0 - 2 * mx - gx) / 2.0
    ch = (1.0 - 2 * my - gy) / 2.0
    xL, xR = mx, mx + cw + gx
    yB, yT = my, my + ch + gy

    # =========================================================================
    # CARD A: Overall Pass@1 (mean +/- SD over K=3 trials) + Pooled Total
    # =========================================================================
    _add_card(
        ax_bg, fig, xL, yT, cw, ch, "a",
        "四模型三轮重复通过率（CryoAgentBench-8，K = 3，均值 ± 标准差）" if is_zh
        else "Task Completion Over K = 3 Replicate Trials (pass@1, mean ± SD)",
    )

    ax_a = fig.add_axes([xL + 0.056, yT + 0.098, cw - 0.078, 0.258], zorder=5)
    _style_ax(ax_a, grid_axis="y")
    names_a = [
        ("DeepSeek\nV4.1 Flash", "DeepSeek\nV4.1 Flash"),
        ("DeepSeek\nV4 Pro", "DeepSeek\nV4 Pro"),
        ("GLM-5.3\nFlash", "GLM-5.3\nFlash"),
        ("GLM-5.3\n旗舰版", "GLM-5.3\nFlagship"),
        ("四模型合并\n(96 题次/侧)", "Pooled\n(96 runs/side)"),
    ]
    xlabels_a = [z if is_zh else e for z, e in names_a]
    bare_m = [m["bare_no_kit"]["pass1_pct_mean"] for m in models] + [pooled["bare_pass1_pct_mean"]]
    bare_s = [m["bare_no_kit"]["pass1_pct_sd"] for m in models] + [pooled["bare_pass1_pct_sd"]]
    kit_m = [m["with_agent_kit"]["pass1_pct_mean"] for m in models] + [pooled["kit_pass1_pct_mean"]]
    kit_s = [m["with_agent_kit"]["pass1_pct_sd"] for m in models] + [pooled["kit_pass1_pct_sd"]]

    xi = np.arange(5)
    bw = 0.34
    ax_a.axvline(3.5, color="#C8D6E5", linestyle="--", linewidth=1.0, zorder=1)
    ek_b = dict(ecolor="#7A4C1A", elinewidth=1.0, capsize=2.8, capthick=1.0)
    ek_k = dict(ecolor="#174D49", elinewidth=1.0, capsize=2.8, capthick=1.0)
    b1 = ax_a.bar(xi - bw / 2, bare_m, bw, yerr=bare_s, error_kw=ek_b, color=C_AMBER, edgecolor="none",
                  label=("裸跑（无程序接口）" if is_zh else "Bare (no interface)"), zorder=3)
    b2 = ax_a.bar(xi + bw / 2, kit_m, bw, yerr=kit_s, error_kw=ek_k, color=C_TEAL, edgecolor="none",
                  label=("接入标准化程序接口" if is_zh else "With standardized interface"), zorder=3)
    b2[-1].set_color(C_NAVY)

    for rect, m_val, s_val in zip(b1, bare_m, bare_s):
        top = m_val + s_val
        lbl = f"{m_val:.1f}%\n(±{s_val:.1f})" if s_val > 0 else f"{m_val:.1f}%"
        ax_a.text(rect.get_x() + rect.get_width() / 2, top + 2.2, lbl,
                  ha="center", va="bottom", fontsize=6.4, color="#8C5820", fontweight="bold")
    for idx, (rect, m_val, s_val) in enumerate(zip(b2, kit_m, kit_s)):
        col = C_NAVY if idx == 4 else C_TEAL
        top = m_val + s_val
        lbl = f"{m_val:.1f}%\n(±{s_val:.1f})" if s_val > 0 else f"{m_val:.1f}%\n(±0.0)"
        ax_a.text(rect.get_x() + rect.get_width() / 2, top + 2.2, lbl,
                  ha="center", va="bottom", fontsize=6.5, color=col, fontweight="bold")

    ax_a.set_xticks(xi)
    ax_a.set_xticklabels(xlabels_a, fontsize=7.5)
    ax_a.set_ylim(0, 114)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_a.set_ylabel("pass@1 通过率（%）" if is_zh else "pass@1 rate (%)", fontsize=8.1)
    ax_a.legend(frameon=False, fontsize=7.6, loc="lower center", bbox_to_anchor=(0.48, 1.02),
                ncol=2, columnspacing=1.6, handlelength=1.6, handletextpad=0.5)

    _add_pill(
        ax_bg, fig, xL + 0.014, yT + 0.014, cw - 0.028, 0.035,
        "总通过率 25.0% → 71.9% (±3.1%, 2.88×; McNemar p = 2.1×$10^{-10}$) · 5 项常规任务：25.0% → 95.0% (57/60)" if is_zh
        else "Pooled pass@1: 25.0% → 71.9% (±3.1%, 2.88×; McNemar p = 2.1×$10^{-10}$) · 5 operational tasks: 25% → 95% (57/60)",
        fc=C_PILL_OK, tc=C_TEAL,
    )

    # =========================================================================
    # CARD B: Per-Task K=3 Pass-Count Heatmap (T1-T8 x 4 Models)
    # =========================================================================
    _add_card(
        ax_bg, fig, xR, yT, cw, ch, "b",
        "八项单颗粒任务三轮通过次数矩阵（k/3，裸跑 vs. 标准化接口）" if is_zh
        else "Per-Task Pass Consistency Over K = 3 Trials (k/3, Bare vs. Interface)",
    )

    ax_b = fig.add_axes([xR + 0.130, yT + 0.056, cw - 0.148, 0.300], zorder=5)
    ax_b.set_xlim(0.0, 8.35)
    ax_b.set_ylim(0.0, 8.0)
    ax_b.invert_yaxis()
    ax_b.axis("off")

    task_labels = (
        [
            "T1 半集泄漏审计",
            "T2 可溶阴性对照",
            "T3 胶束阳性盲检",
            "T4 光学/CTF 计算",
            "T5 FSC + D2 对称",
            "T6 Guinier 锐化",
            "T7 伴随梯度脚本",
            "T8 75° 缺失锥重构",
        ]
        if is_zh
        else [
            "T1 Half-set leak",
            "T2 Soluble neg. ctrl",
            "T3 Micelle detect",
            "T4 Optics/CTF ctrl",
            "T5 FSC + D2 sym.",
            "T6 Guinier sharpen",
            "T7 Adjoint + FD",
            "T8 75° missing cone",
        ]
    )

    col_x = [0.0, 1.0, 2.0, 3.0, 4.35, 5.35, 6.35, 7.35]
    ax_b.text(2.0, -0.78, "裸跑（无程序接口）" if is_zh else "Bare (No Interface)",
              ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#8C5820")
    ax_b.text(6.35, -0.78, "接入标准化程序接口" if is_zh else "With Standardized Interface",
              ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax_b.plot([0.05, 3.95], [-0.66, -0.66], color=C_AMBER, linewidth=1.3, clip_on=False)
    ax_b.plot([4.40, 8.30], [-0.66, -0.66], color=C_TEAL, linewidth=1.3, clip_on=False)

    for ci in range(8):
        ax_b.text(col_x[ci] + 0.48, -0.14, short_names[ci % 4], ha="center", va="bottom",
                  fontsize=7.2, fontweight="bold", color=C_TEXT)

    for ri in range(8):
        ax_b.text(-0.14, ri + 0.50, task_labels[ri], ha="right", va="center",
                  fontsize=7.3, fontweight="bold" if ri in (0, 1, 2, 4, 5) else "normal",
                  color=C_TEXT if ri in (0, 1, 2, 4, 5) else C_MUTED)
        for ci in range(8):
            m_idx = ci % 4
            cond = "bare_no_kit" if ci < 4 else "with_agent_kit"
            cnt = models[m_idx][cond]["per_task_passes"][ri]
            n_len = models[m_idx][cond]["per_task_len_trunc"][ri]

            if cnt == 3:
                fc, ec, txt, tc = "#CBE8E3", C_TEAL, "3/3", "#15544F"
                lw, fw = 1.05, "bold"
            elif cnt == 2:
                fc, ec, txt, tc = "#E5F4F1", "#66ACA6", "2/3", C_TEAL
                lw, fw = 0.90, "bold"
            elif cnt == 1:
                fc, ec, txt, tc = "#FBF1E3", C_AMBER, "1/3", "#8C5820"
                lw, fw = 0.85, "bold"
            elif n_len >= 2:
                fc, ec, txt, tc = "#FDF1EF", "#D98A80", "len", C_CORAL
                lw, fw = 0.80, "normal"
            else:
                fc, ec, txt, tc = "#F3F6FA", "#DCE4EE", "0/3", "#8A98A8"
                lw, fw = 0.70, "normal"

            box = mpatches.FancyBboxPatch(
                (col_x[ci] + 0.06, ri + 0.10), 0.84, 0.80,
                boxstyle="round,pad=0.0,rounding_size=0.12",
                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
            )
            ax_b.add_patch(box)
            ax_b.text(col_x[ci] + 0.48, ri + 0.51, txt, ha="center", va="center",
                      fontsize=7.0, fontweight=fw, color=tc, zorder=4)

    _add_pill(
        ax_bg, fig, xR + 0.014, yT + 0.014, cw - 0.028, 0.035,
        "DS-P 接入接口后 T1–T7 连续三轮全过 (pass$^3$ = 7/8) · len = ≥2/3 轮次触发 4,096 token 单轮思维链截断" if is_zh
        else "DS-P passes T1–T7 in 3/3 trials (pass$^3$ = 7/8) · len = ≥2/3 trials hit 4,096-tok single-turn CoT limit",
        fc=C_PILL_NAVY, tc=C_NAVY,
    )

    # =========================================================================
    # CARD C: Completion Tokens (CoT + Visible) & 8-Task Wall Time (mean +/- SD)
    # =========================================================================
    _add_card(
        ax_bg, fig, xL, yB, cw, ch, "c",
        "输出 Token（含思维链拆解）与总墙钟耗时（K = 3 均值 ± 标准差）" if is_zh
        else "Output Tokens (Reasoning CoT vs. Visible) & Wall Time (K = 3)",
    )

    # Sub-panel c1: Stacked CoT + Visible completion tokens with total SD error bar
    ax_c1 = fig.add_axes([xL + 0.055, yB + 0.100, 0.200, 0.232], zorder=5)
    _style_ax(ax_c1, grid_axis="y")
    xm = np.arange(4)
    bw4 = 0.35
    b_reas = np.array([m["bare_no_kit"]["reas_tok_mean"] / 1e3 for m in models])
    b_vis = np.array([m["bare_no_kit"]["vis_tok_mean"] / 1e3 for m in models])
    b_tot = b_reas + b_vis
    b_sd = np.array([m["bare_no_kit"]["comp_tok_sd"] / 1e3 for m in models])

    k_reas = np.array([m["with_agent_kit"]["reas_tok_mean"] / 1e3 for m in models])
    k_vis = np.array([m["with_agent_kit"]["vis_tok_mean"] / 1e3 for m in models])
    k_tot = k_reas + k_vis
    k_sd = np.array([m["with_agent_kit"]["comp_tok_sd"] / 1e3 for m in models])

    ax_c1.bar(xm - bw4 / 2, b_reas, bw4, color=C_AMBER, label=("裸跑 CoT" if is_zh else "Bare CoT"), zorder=3)
    ax_c1.bar(xm - bw4 / 2, b_vis, bw4, bottom=b_reas, color=C_AMBER_LT, yerr=b_sd,
              error_kw=dict(ecolor="#7A4C1A", elinewidth=0.9, capsize=2.3, capthick=0.9),
              label=("裸跑可见" if is_zh else "Bare vis."), zorder=3)
    ax_c1.bar(xm + bw4 / 2, k_reas, bw4, color=C_TEAL, label=("接口 CoT" if is_zh else "Kit CoT"), zorder=3)
    ax_c1.bar(xm + bw4 / 2, k_vis, bw4, bottom=k_reas, color=C_TEAL_LT, yerr=k_sd,
              error_kw=dict(ecolor="#174D49", elinewidth=0.9, capsize=2.3, capthick=0.9),
              label=("接口可见" if is_zh else "Kit vis."), zorder=3)

    for idx in range(4):
        ax_c1.text(xm[idx] - bw4 / 2, b_tot[idx] + b_sd[idx] + 1.4, f"{b_tot[idx]:.1f}",
                   ha="center", va="bottom", fontsize=6.3, color="#8C5820", fontweight="bold")
        ax_c1.text(xm[idx] + bw4 / 2 + 0.04, k_tot[idx] + k_sd[idx] + 1.4, f"{k_tot[idx]:.1f}\n({b_tot[idx]/k_tot[idx]:.1f}×)",
                   ha="center", va="bottom", fontsize=6.0, color=C_TEAL, fontweight="bold")
    ax_c1.set_xticks(xm)
    ax_c1.set_xticklabels(short_names, fontsize=7.5)
    ax_c1.set_ylim(0, 78)
    ax_c1.set_ylabel("输出 Token（千）" if is_zh else "Output tokens (×10³)", fontsize=7.9)
    ax_c1.set_title("输出与思维链消耗" if is_zh else "Output & CoT Tokens", fontsize=8.3, fontweight="bold", color=C_NAVY, pad=30)
    ax_c1.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2,
                 columnspacing=0.8, handlelength=1.2, handletextpad=0.35, labelspacing=0.25)

    # Sub-panel c2: Wall-clock time (mean +/- SD)
    ax_c2 = fig.add_axes([xL + 0.305, yB + 0.100, 0.165, 0.232], zorder=5)
    _style_ax(ax_c2, grid_axis="y")
    wt_b = np.array([m["bare_no_kit"]["wall_s_mean"] for m in models])
    wt_bs = np.array([m["bare_no_kit"]["wall_s_sd"] for m in models])
    wt_k = np.array([m["with_agent_kit"]["wall_s_mean"] for m in models])
    wt_ks = np.array([m["with_agent_kit"]["wall_s_sd"] for m in models])

    ax_c2.bar(xm - bw4 / 2, wt_b, bw4, yerr=wt_bs,
              error_kw=dict(ecolor=C_MUTED, elinewidth=0.9, capsize=2.3, capthick=0.9),
              color=C_SLATE, label=("裸跑" if is_zh else "Bare"), zorder=3)
    ax_c2.bar(xm + bw4 / 2, wt_k, bw4, yerr=wt_ks,
              error_kw=dict(ecolor="#002F57", elinewidth=0.9, capsize=2.3, capthick=0.9),
              color=C_NAVY, label=("标准化接口" if is_zh else "Interface"), zorder=3)
    for idx in range(4):
        ax_c2.text(xm[idx] - bw4 / 2, wt_b[idx] + wt_bs[idx] + 18, f"{wt_b[idx]:.0f}",
                   ha="center", va="bottom", fontsize=6.3, color=C_MUTED, fontweight="bold")
        tag = f"{wt_k[idx]:.0f}\n({wt_b[idx]/wt_k[idx]:.1f}×)" if wt_b[idx] > wt_k[idx] else f"{wt_k[idx]:.0f}"
        ax_c2.text(xm[idx] + bw4 / 2 + 0.04, wt_k[idx] + wt_ks[idx] + 18, tag,
                   ha="center", va="bottom", fontsize=6.0, color=C_NAVY, fontweight="bold")
    ax_c2.set_xticks(xm)
    ax_c2.set_xticklabels(short_names, fontsize=7.5)
    ax_c2.set_ylim(0, 920)
    ax_c2.set_ylabel("总墙钟耗时 (s)" if is_zh else "Total wall time (s)", fontsize=7.9)
    ax_c2.set_title("8 题累计耗时" if is_zh else "8-Task Wall Time", fontsize=8.3, fontweight="bold", color=C_NAVY, pad=22)
    ax_c2.legend(frameon=False, fontsize=6.9, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2,
                 columnspacing=0.9, handlelength=1.3, handletextpad=0.35)

    _add_pill(
        ax_bg, fig, xL + 0.014, yB + 0.014, cw - 0.028, 0.035,
        f"四模型均值合计输出：{pooled['bare_comp_tok_mean']/1e3:.1f}k → {pooled['kit_comp_tok_mean']/1e3:.1f}k（省 {pooled['comp_reduction_ratio']:.2f}×；其中 CoT 降 {pooled['reas_reduction_ratio']:.2f}×）· 耗时降 {pooled['wall_speedup_ratio']:.2f}×" if is_zh
        else f"Pooled output tokens: {pooled['bare_comp_tok_mean']/1e3:.1f}k → {pooled['kit_comp_tok_mean']/1e3:.1f}k ({pooled['comp_reduction_ratio']:.2f}× fewer; CoT {pooled['reas_reduction_ratio']:.2f}× fewer) · Wall time {pooled['wall_speedup_ratio']:.2f}× faster",
        fc=C_PILL_NAVY, tc=C_NAVY,
    )

    # =========================================================================
    # CARD D: Estimated API Cost (USD, 6.70 FX) & Accuracy-vs-Cost Shift
    # =========================================================================
    _add_card(
        ax_bg, fig, xR, yB, cw, ch, "d",
        "官方单价测算费用（USD，6.70 汇率）与精度—成本迁移（K = 3）" if is_zh
        else "Estimated API Cost (USD, 6.70 FX) & Accuracy-vs-Cost Shift (K = 3)",
    )

    # Sub-panel d1: Horizontal USD bars with +/- SD error bars
    ax_d1 = fig.add_axes([xR + 0.056, yB + 0.100, 0.178, 0.232], zorder=5)
    _style_ax(ax_d1, grid_axis="x")
    y_pos = np.arange(4)[::-1]
    usd_b = np.array([m["bare_no_kit"]["usd_mean"] for m in models])
    usd_bs = np.array([m["bare_no_kit"]["usd_sd"] for m in models])
    usd_k = np.array([m["with_agent_kit"]["usd_mean"] for m in models])
    usd_ks = np.array([m["with_agent_kit"]["usd_sd"] for m in models])
    hb = 0.34
    ax_d1.barh(y_pos + hb / 2, usd_b, height=hb, xerr=usd_bs,
               error_kw=dict(ecolor="#7A4C1A", elinewidth=0.9, capsize=2.2, capthick=0.9),
               color=C_AMBER, label=("裸跑" if is_zh else "Bare"), zorder=3)
    ax_d1.barh(y_pos - hb / 2, usd_k, height=hb, xerr=usd_ks,
               error_kw=dict(ecolor="#174D49", elinewidth=0.9, capsize=2.2, capthick=0.9),
               color=C_TEAL, label=("标准化接口" if is_zh else "Interface"), zorder=3)
    for yp, ub, ubs, uk, uks in zip(y_pos, usd_b, usd_bs, usd_k, usd_ks):
        pct = (uk - ub) / ub * 100.0
        ax_d1.text(ub + ubs + 0.008, yp + hb / 2, f"${ub:.3f}", va="center", ha="left",
                   fontsize=6.4, color="#8C5820", fontweight="bold")
        ax_d1.text(uk + uks + 0.008, yp - hb / 2, f"${uk:.3f} ({pct:.0f}%)", va="center", ha="left",
                   fontsize=6.3, color=C_TEAL, fontweight="bold")
    ax_d1.set_xlim(0.0, 0.49)
    ax_d1.set_yticks(y_pos)
    ax_d1.set_yticklabels(short_names, fontsize=7.5)
    ax_d1.set_xlabel("8 题测算费用 (USD)" if is_zh else "Estimated 8-task cost (USD)", fontsize=7.8)
    ax_d1.set_title("美元费用对比（均值 ± SD）" if is_zh else "Cost (USD, mean ± SD)",
                    fontsize=8.3, fontweight="bold", color=C_NAVY, pad=22)
    ax_d1.legend(frameon=False, fontsize=6.9, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2,
                 columnspacing=0.9, handlelength=1.3, handletextpad=0.35)

    # Sub-panel d2: Pareto accuracy vs log(USD) arrow plot
    ax_d2 = fig.add_axes([xR + 0.292, yB + 0.100, 0.178, 0.232], zorder=5)
    _style_ax(ax_d2, grid_axis="both")
    ax_d2.scatter(usd_b, [m["bare_no_kit"]["pass1_pct_mean"] for m in models], s=42, color=C_AMBER, marker="o",
                  edgecolors="#FFFFFF", linewidths=0.7, label=("裸跑" if is_zh else "Bare"), zorder=4)
    ax_d2.scatter(usd_k, [m["with_agent_kit"]["pass1_pct_mean"] for m in models], s=50, color=C_TEAL, marker="D",
                  edgecolors="#FFFFFF", linewidths=0.7, label=("标准化接口" if is_zh else "Interface"), zorder=5)
    offsets = {
        "DS-F": (0.025, 76.5),
        "DS-P": (0.085, 92.5),
        "GLM-F": (0.0115, 55.5),
        "GLM-P": (0.195, 61.5),
    }
    for m in models:
        x0, y0 = m["bare_no_kit"]["usd_mean"], m["bare_no_kit"]["pass1_pct_mean"]
        x1, y1 = m["with_agent_kit"]["usd_mean"], m["with_agent_kit"]["pass1_pct_mean"]
        ax_d2.annotate("", xy=(x1, y1), xytext=(x0, y0),
                       arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.35, shrinkA=5, shrinkB=6), zorder=3)
        lx, ly = offsets[m["short"]]
        ax_d2.text(lx, ly, m["short"], fontsize=6.8, fontweight="bold", color=C_NAVY, ha="center", va="bottom")
    ax_d2.set_xscale("log")
    ax_d2.set_xlim(0.0075, 0.48)
    ax_d2.set_ylim(0, 106)
    ax_d2.set_yticks([0, 25, 50, 75, 100])
    ax_d2.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_d2.set_xlabel("测算费用 (USD，对数)" if is_zh else "Est. cost (USD, log)", fontsize=7.8)
    ax_d2.set_ylabel("通过率" if is_zh else "Pass rate", fontsize=7.8, labelpad=2)
    ax_d2.set_title("精度—成本迁移（左上方更优）" if is_zh else "Accuracy vs. Cost (Up-Left Better)",
                    fontsize=8.1, fontweight="bold", color=C_NAVY, pad=22)
    ax_d2.legend(frameon=False, fontsize=6.9, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2,
                 columnspacing=0.9, handlelength=1.2, handletextpad=0.35)

    _add_pill(
        ax_bg, fig, xR + 0.014, yB + 0.014, cw - 0.028, 0.035,
        f"四模型合计测算费用：USD {pooled['bare_usd_mean']:.3f} (±{pooled['bare_usd_sd']:.3f}) → {pooled['kit_usd_mean']:.3f} (±{pooled['kit_usd_sd']:.3f}, −{pooled['usd_reduction_pct']:.1f}%) · 费用方差缩窄 12.8×" if is_zh
        else f"Pooled est. API cost: USD {pooled['bare_usd_mean']:.3f} (±{pooled['bare_usd_sd']:.3f}) → {pooled['kit_usd_mean']:.3f} (±{pooled['kit_usd_sd']:.3f}, −{pooled['usd_reduction_pct']:.1f}%) · 12.8× tighter cost SD",
        fc=C_PILL_OK, tc=C_TEAL,
    )

    out_path = PAPER_DIR / f"fig8_v023_agent_interface_{lang}.png"
    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    for lang in ("en", "zh"):
        p = render_figure(lang, summary)
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
