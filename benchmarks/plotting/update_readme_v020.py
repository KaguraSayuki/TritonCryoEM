#!/usr/bin/env python3
"""Refresh only the marked v0.2.0 biological benchmark blocks in both READMEs (stdlib, CPU only).

Auto-detects F:/triton_cryoem_data on Windows and /mnt/f/triton_cryoem_data
on Linux/WSL. Missing reports remain pending; existing PNGs are embedded on
the next run. No timestamps or absolute machine paths enter the output.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile


BEGIN = "<!-- BEGIN_V020_TRIAD -->"
END = "<!-- END_V020_TRIAD -->"
REPORTS = {
    "ribosome": "results_empiar10028_v020/report_empiar10028_v020.json",
    "gpcr": "empiar10786_gpcr/report_gpcr_10786_v020.json",
}
FIGURES = {
    "ribosome": "figures/v020/fig_v020_ribosome_10028_closed_loop.png",
    "gpcr": "figures/v020/fig_v020_gpcr_10786_membrane.png",
}
TRUE_FSC = "chen2013_fsc_true_0143_A"


def data_roots(explicit: Path | None = None) -> list[Path]:
    if explicit is not None:
        return [explicit]
    windows = Path("F:/triton_cryoem_data")
    linux = Path("/mnt/f/triton_cryoem_data")
    return [windows, linux] if os.name == "nt" else [linux, windows]


def read_reports(roots: list[Path]) -> dict[str, dict]:
    reports = {}
    for name, relative in REPORTS.items():
        reports[name] = {}
        for root in roots:
            path = root / relative
            if not path.is_file():
                continue
            try:
                report = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(report, dict):
                    raise ValueError("report root must be an object")
            except (OSError, ValueError) as exc:
                # A producing benchmark may still be writing its report.
                print(f"Warning: report unavailable ({path}): {exc}", file=sys.stderr)
                continue
            reports[name] = report
            break
    return reports


def nested(value: dict, *keys: str):
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def positive_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def nonnegative_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def sum_measured(records: list[dict], key: str) -> float | None:
    """Sum complete measured series; never turn a missing measurement into zero."""
    values = [nonnegative_number(record.get(key)) for record in records]
    return sum(values) if values and all(value is not None for value in values) else None


def seconds(value, missing: str) -> str:
    value = nonnegative_number(value)
    return f"{value:,.3f} s" if value is not None else missing


def stage_time(stage: dict, key: str) -> float | None:
    value = nonnegative_number(stage.get(key))
    return value if value is not None else sum_measured(stage.get("half_stats", []), key)


def runtime_lines(ribo: dict, gpcr: dict, stages: list[dict], chinese: bool) -> list[str]:
    """Keep fixed-pose reconstruction, EM iterations and ablation scopes explicit."""
    missing = "未记录" if chinese else "Not recorded"
    part_a = nested(ribo, "part_a_resolution_ceiling_push", "step3_fine_032deg_soft_marginalized_polish") or {}
    halves = part_a.get("half_stats", [])
    part_b = ribo.get("part_b_closed_loop", {})
    ablation = nested(gpcr, "anti_pose_collapse_ablation_12to15deg", "arms") or {}
    gpcr_e = sum_measured(list(ablation.values()), "runtime_s")
    gpcr_m = nonnegative_number(gpcr.get("pure_gpu_fft_plus_mstep_s"))
    rows = [
        ("EMPIAR-10028 Part A: local Refine3D + CtfRefine (1 iter)" if not chinese else "EMPIAR-10028 Part A：局部精修 + 单颗粒欠焦精修（单轮）",
         sum_measured(halves, "gpu_estep_sec"), sum_measured(halves, "gpu_mstep_sec"),
         sum_measured(halves, "wall_sec"), "Local SSD compact cache (both half-sets)" if not chinese else "本地 SSD 紧凑缓存（双半集合计）"),
    ]
    if stages:
        rows.append((f"EMPIAR-10028 Part B: {len(stages)}-stage blind closed-loop Refine3D" if not chinese else f"EMPIAR-10028 Part B：{len(stages)} 阶段盲收敛闭环精修",
                     sum_measured([{"e": stage_time(s, "gpu_estep_sec")} for s in stages], "e"),
                     sum_measured([{"m": stage_time(s, "gpu_mstep_sec")} for s in stages], "m"),
                     sum_measured(stages, "stage_wall_sec"),
                     "Local SSD compact cache (6 stages)" if not chinese else "本地 SSD 紧凑缓存（6 阶段工作循环合计）"))
    rows += [
        ("EMPIAR-10786 GPCR: streaming 3D reconstruction" if not chinese else "EMPIAR-10786 GPCR：流式三维重构", 0.0 if gpcr_m is not None else None, gpcr_m,
         gpcr.get("end_to_end_http_stream_wall_s"), "Remote EBI HTTP Range stream (no local stack)" if not chinese else "EBI 远端 HTTP 流式拉取（零原始栈落盘）"),
    ]
    lines = ["### E + M GPU Runtime & End-to-End Wall-Clock" if not chinese else "### E + M GPU 耗时与端到端总耗时（Wall-Clock）", "",
             "| Benchmark Workload | E-step GPU | M-step GPU | E + M GPU Total | End-to-End Wall-Clock | I/O Path |" if not chinese else "| 实测任务 | E-step GPU | M-step GPU | E + M GPU 合计 | 端到端总耗时 | 数据读取路径 |",
             "|---|---:|---:|---:|---:|---|"]
    for label, e, m, wall, scope in rows:
        total = e + m if e is not None and m is not None else None
        lines.append(f"| {label} | {seconds(e, missing)} | {seconds(m, missing)} | **{seconds(total, missing)}** | **{seconds(wall, missing)}** | {scope} |")
    lines.append("")
    if stages:
        controller = part_b.get("resume_controller_timing", {})
        enclosing = {row.get("stage"): row for row in controller.get("stages", [])}
        lines += ["| 80S Blind Refine3D Stage | E-step GPU | M-step GPU | E + M GPU | Disk + H2D I/O | Stage Loop Wall |" if not chinese else "| 80S 盲收敛精修阶段 | E-step GPU | M-step GPU | E + M GPU | 读盘与 H2D | 阶段循环总耗时 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for index, stage in enumerate(stages, 1):
            e, m = stage_time(stage, "gpu_estep_sec"), stage_time(stage, "gpu_mstep_sec")
            total = e + m if e is not None and m is not None else None
            label = f"S{index} (`D={stage.get('D_next', '?')}`)"
            lines.append(f"| {label} | {seconds(e, missing)} | {seconds(m, missing)} | {seconds(total, missing)} | {seconds(stage_time(stage, 'io_sec'), missing)} | {seconds(stage.get('stage_wall_sec'), missing)} |")
        lines += ["", (
            f"*计时说明：核糖体全集 6 阶段累计（含初始种子建模）E+M GPU 耗时 **{seconds(part_b.get('total_pure_gpu_sec'), missing)}**，工作循环总耗时 **{seconds(part_b.get('total_end_to_end_wall_sec'), missing)}**（外层子进程隔离与阶段间 FSC 另见实验 JSON）。GPCR 主图按给定姿态远端 HTTP 流式重构（GPU 反投影 `{gpcr_m:.3f} s`，含跨洋网络下载与 CPU 2D FFT 总耗时 `{seconds(gpcr.get('end_to_end_http_stream_wall_s'), missing)}`；另含 `2,048` 颗粒三组盲搜除胶束消融 `{gpcr_e:.3f} s`）。*"
            if chinese else
            f"*Timing notes: Including initial seed reconstruction, all 6 blind ribosome stages total **{seconds(part_b.get('total_pure_gpu_sec'), missing)}** GPU compute (**{seconds(part_b.get('total_end_to_end_wall_sec'), missing)}** inside worker loops; subprocess isolation overhead is logged in the report JSON). The GPCR map streams raw byte ranges directly from EBI over HTTP (`{gpcr_m:.3f} s` GPU backprojection inside `{seconds(gpcr.get('end_to_end_http_stream_wall_s'), missing)}` network + CPU 2D FFT wall-clock, plus `{gpcr_e:.3f} s` for a 2,048-particle 3-arm blind micelle-suppression ablation).*"
        ), ""]
    return lines


def number(value, unit: str, pending: str, digits: int = 3) -> str:
    val = positive_number(value)
    return f"{val:.{digits}f} {unit}" if val is not None else pending


def particle_count(value, pending: str) -> str:
    val = positive_number(value)
    return f"{int(val):,}" if val is not None and val.is_integer() else pending


def part_a_best(report: dict) -> tuple[float | None, str | None]:
    part_a = report.get("part_a_resolution_ceiling_push", {})
    candidates = []
    if isinstance(part_a, dict):
        for name, step in part_a.items():
            value = positive_number(nested(step, "fsc", TRUE_FSC))
            if value is not None:
                candidates.append((value, name))
    return min(candidates) if candidates else (None, None)


def render_block(reports: dict[str, dict], repo: Path, chinese: bool) -> str:
    pending = "待完成" if chinese else "Pending"
    ribo, gpcr = (reports[key] for key in REPORTS)
    best, best_step = part_a_best(ribo)
    gpcr_fsc = gpcr.get("res_chen2013_fsc_true_0143_A")
    lines = [BEGIN, "", "## 真实电镜数据集验证（80S 核糖体与 GPCR 膜蛋白）" if chinese else "## Experimental Cryo-EM Benchmarks (80S Ribosome & Class A GPCR)", ""]
    alts = (
        ("图 4 — EMPIAR-10028 80S 核糖体全集局部精修（3.125 Å）与 6 阶段盲收敛闭环（3.260 Å）",
         "Figure 4 — EMPIAR-10028 80S Ribosome Local Refine3D (3.125 Å) & 6-Stage Blind Convergence (3.260 Å)"),
        ("图 5 — EMPIAR-10786 A 类 GPCR 膜蛋白复合物三维重构（3.712 Å）与胶束背景抑制消融",
         "Figure 5 — EMPIAR-10786 Class A GPCR Membrane Complex Reconstruction (3.712 Å) & Micelle Suppression"),
    )
    for (name, relative), (cap_zh, cap_en) in zip(FIGURES.items(), alts):
        if (repo / relative).is_file():
            cap = cap_zh if chinese else cap_en
            lines += [
                f"![{cap}]({relative})",
                f'<p align="center"><sub><em>{cap}</em></sub></p>',
                "",
            ]
    if chinese:
        lines += [
            "下表分辨率均按金标准双半图高分辨率相位随机化校正（Chen et al., 2013 / RELION `PostProcess` 标准，$\\mathrm{FSC}_{\\mathrm{true},0.143}$）测定：",
            "",
            "| 数据集 | 生物样品 | 对称性 | 颗粒数 | 金标准 $\\mathrm{FSC}_{0.143}$ | 重构与精修模式 |",
            "|---|---|---|---:|---:|---|",
        ]
        biology = ("恶性疟原虫 80S 核糖体（3.2 MDa）", "A 类 GPCR NK1R–miniGs/q70（~135 kDa，LMNG/GDN/CHS 胶束）")
        scope = ("局部精修（0.32° 贝叶斯加权 + 单颗粒欠焦精修）" if best else pending,
                 "320³ 原生网格三维重构" if positive_number(gpcr_fsc) else pending)
    else:
        lines += [
            "All resolutions below report Gold-Standard half-map $\\mathrm{FSC}_{0.143}$ with high-resolution phase-randomization mask correction (Chen et al., 2013 / RELION `PostProcess` standard):",
            "",
            "| Dataset | Macromolecular Target | Symmetry | Particles | Gold-Standard $\\mathrm{FSC}_{0.143}$ | Reconstruction Protocol |",
            "|---|---|---|---:|---:|---|",
        ]
        biology = ("*P. falciparum* 80S ribosome (3.2 MDa)", "Class A GPCR NK1R–miniGs/q70 (~135 kDa, LMNG/GDN/CHS micelle)")
        scope = ("Local Refine3D (0.32° Bayesian weighting + CtfRefine)" if best else pending,
                 "Native 320³ 3D reconstruction" if positive_number(gpcr_fsc) else pending)
    rows = zip(("10028", "10786"), biology, ("C1", "C1"),
               (ribo.get("n_total"), gpcr.get("n_particles_streamed")),
               (best, gpcr_fsc), scope)
    for accession, target, group, count, resolution, status in rows:
        lines.append(f"| **EMPIAR-{accession}** | {target} | `{group}` | {particle_count(count, pending)} | **{number(resolution, 'Å', pending)}** | {status} |")
    lines.append("")

    part_b = ribo.get("part_b_closed_loop", {})
    stages = part_b.get("stages", []) if isinstance(part_b, dict) else []
    stages = stages if isinstance(stages, list) else []
    if stages:
        latest = stages[-1] if isinstance(stages[-1], dict) else {}
        metric = positive_number(nested(latest, "fsc", TRUE_FSC))
        initial_medians = [positive_number(half.get("median_deg")) for half in part_b.get("init_pose_err", [])]
        final_medians = [positive_number(nested(latest, f"pose_error_half{half}", "median_deg")) for half in (0, 1)]
        if metric is not None and len(initial_medians) == 2 and all(v is not None for v in initial_medians + final_medians):
            initial, final = sum(initial_medians) / 2, sum(final_medians) / 2
            oversampled = nested(ribo, "part_a_resolution_ceiling_push", "step4_540cubed_oversampled_deapodized", "fsc", TRUE_FSC)
            over_txt_zh = f"（1.5× `540³` 超采样重构为 `{oversampled:.3f} Å`）" if positive_number(oversampled) else ""
            over_txt_en = f" (`{oversampled:.3f} Å` at 1.5× `540³` oversampling)" if positive_number(oversampled) else ""
            lines += [(
                f"- **80S 核糖体双模式验证：** 从给定姿态做局部角度与单颗粒欠焦精修（Part A）达 **`{best:.3f} Å`**{over_txt_zh}；从 **`{initial:.2f}°` 大角度随机扰动**出发，两个独立半集经 6 阶段多尺度盲收敛闭环（Part B，`128³ → 192³ → 360³`，Top-8 贝叶斯姿态加权）收敛至 **`{final:.2f}°` 中位角度误差**与 **`{metric:.3f} Å`** 分辨率。"
                if chinese else
                f"- **Two complementary 80S ribosome protocols:** Local `Refine3D` + per-particle `CtfRefine` from consensus poses (Part A) reaches **`{best:.3f} Å`**{over_txt_en}, while 6-stage blind multi-scale refinement from **`{initial:.2f}°` initial angular perturbation** (Part B, `128³ → 192³ → 360³`, Top-8 Bayesian orientation weighting across independent half-sets) converges to **`{final:.2f}°` median angular error** and **`{metric:.3f} Å`**."
            ), ""]

    lines += runtime_lines(ribo, gpcr, stages, chinese)
    lines.append(END)
    return "\n".join(lines)


def replace_block(source: str, block: str) -> str:
    if source.count(BEGIN) != 1 or source.count(END) != 1:
        raise ValueError("Expected exactly one BEGIN_V020_TRIAD / END_V020_TRIAD pair")
    start, stop = source.index(BEGIN), source.index(END)
    if stop < start:
        raise ValueError("Benchmark markers are reversed")
    newline = "\r\n" if "\r\n" in source else "\n"
    return source[:start] + block.replace("\n", newline) + source[stop + len(END):]


def atomic_write(path: Path, payload: bytes) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--check", action="store_true", help="Exit 1 if either README needs updating; do not write")
    args = parser.parse_args(argv)
    reports = read_reports(data_roots(args.data_root))
    changes = []
    # Validate both documents before writing either document.
    for filename, chinese in (("README.md", False), ("README_ZH.md", True)):
        path = args.repo_root / filename
        original = path.read_bytes()
        updated = replace_block(original.decode("utf-8"), render_block(reports, args.repo_root, chinese)).encode("utf-8")
        if original != updated:
            changes.append((path, updated))
    for path, payload in changes:
        if not args.check:
            atomic_write(path, payload)
        print(f"{'Needs update' if args.check else 'Updated'}: {path.name}")
    if not changes:
        print("Both v0.2.0 biological benchmark blocks are up to date.")
    print("Reports available: " + ", ".join(name for name, report in reports.items() if report) if any(reports.values()) else "Reports available: none (all pending).")
    return 1 if args.check and changes else 0


if __name__ == "__main__":
    raise SystemExit(main())
