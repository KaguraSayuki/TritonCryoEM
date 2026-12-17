"""Universal 1-Click Friend GPU Benchmark Runner & Telemetry Bundler for TritonCryoEM v0.2.3.

Executes the exact SHA-256 locked `01_probe_roofline.py` and `cryo_bench_harness.py`
across D in {64, 128, 192, 256, 320} (using per-box subprocess isolation on Windows to
prevent Windows virtual-memory/pagefile commit exhaustion at D=320) while sampling live
GPU power (Watts), boost clocks (MHz), and temperatures (C), then writes a Chinese
performance report and a single ~40 KB `.zip` bundle ready to send back.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile


EXPECTED_HARNESS_SHA256 = "746AA49B5557EF12256AE3F6024CCF1AA3E92BF278699DA1B50929B1B5872162"
EXPECTED_SPEC_SHA256 = "5F6AE2E81EE062DF4F41460E4EBF95DD0517C899934F7938EC83C1A3A3CDBCEE"
EXPECTED_PROBE_SHA256 = "A855E008844EA96BD3DC21196A32C1C058DB02540E150CB58712C096F52B0EEF"

# Embedded reference baselines (measured under identical SHA-256 referee) so friend sees an instant comparison!
REFERENCE_BASELINES = {
    "RX9070XT_V2": {
        "label": "AMD Radeon RX 9070 XT (64MB IC, ~292W)",
        "cache_8mb_gbps": 1144.29,
        "dram_512mb_gbps": 546.35,
        "estep_ms": {64: 0.376, 128: 1.207, 192: 2.267, 256: 4.100, 320: 6.779},
        "mstep_ms": {64: 1.479, 128: 4.358, 192: 9.887, 256: 16.220, 320: 28.412},
    },
    "TeslaT4_V2": {
        "label": "NVIDIA Tesla T4 (Colab 4MB L2, 70W)",
        "cache_8mb_gbps": 234.42,
        "dram_512mb_gbps": 243.27,
        "estep_ms": {64: 0.894, 128: 3.064, 192: 7.996, 256: 15.350, 320: 25.806},
        "mstep_ms": {64: 8.012, 128: 22.090, 192: 36.775, 256: 63.124, 320: 99.478},
    },
    "TeslaT4_CPP": {
        "label": "Tesla T4 torch-projectors (CUDA C++)",
        "cache_8mb_gbps": 234.42,
        "dram_512mb_gbps": 243.27,
        "estep_ms": {64: 34.134, 128: 122.778, 192: 292.174, 256: 576.198, 320: 897.486},
        "mstep_ms": {64: 4.157, 128: 24.745, 192: 89.469, 256: 154.684, 320: 327.784},
    },
}


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def sanitize_gpu_tag(raw_name: str) -> str:
    up = raw_name.upper()
    for prefix in ("NVIDIA GEFORCE ", "NVIDIA ", "AMD RADEON ", "AMD ", "TESLA "):
        if up.startswith(prefix):
            up = up[len(prefix):]
    tag = re.sub(r"[^A-Z0-9]+", "", up)
    return tag or "GPU"


def query_nvidia_smi_snapshot() -> dict[str, str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {}
    fields = (
        "name,driver_version,vbios_version,pstate,power.draw,power.limit,"
        "power.default_limit,power.max_limit,clocks.current.graphics,"
        "clocks.current.memory,clocks.max.graphics,clocks.max.memory,"
        "temperature.gpu,utilization.gpu,utilization.memory,"
        "pcie.link.gen.current,pcie.link.width.current"
    )
    try:
        r = subprocess.run(
            [smi, f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        line = (r.stdout or "").strip().splitlines()[0]
        vals = [v.strip() for v in line.split(",")]
        keys = [k.strip() for k in fields.split(",")]
        return dict(zip(keys, vals)) if len(vals) == len(keys) else {}
    except Exception:
        return {}


class LiveGpuTelemetrySampler:
    """Background 5 Hz GPU power/clock/temperature sampler during benchmark execution."""

    def __init__(self, interval_sec: float = 0.20) -> None:
        self.interval_sec = interval_sec
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not shutil.which("nvidia-smi"):
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        t0 = time.perf_counter()
        while not self._stop.is_set():
            snap = query_nvidia_smi_snapshot()
            if snap:
                rec: dict[str, float | str] = {"t_sec": round(time.perf_counter() - t0, 2)}
                for k, field in (
                    ("power_w", "power.draw"),
                    ("power_limit_w", "power.limit"),
                    ("default_limit_w", "power.default_limit"),
                    ("gfx_mhz", "clocks.current.graphics"),
                    ("mem_mhz", "clocks.current.memory"),
                    ("temp_c", "temperature.gpu"),
                    ("util_gpu_pct", "utilization.gpu"),
                    ("util_mem_pct", "utilization.memory"),
                ):
                    try:
                        rec[k] = float(snap[field])
                    except (KeyError, ValueError):
                        pass
                self.samples.append(rec)
            self._stop.wait(self.interval_sec)

    def stop_and_summarize(self, idle_snap: dict[str, str]) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        active = [s for s in self.samples if float(s.get("util_gpu_pct", 0.0)) >= 25.0]
        pool = active if active else self.samples

        def stat(key: str, fn, default=None):
            vals = [float(s[key]) for s in pool if key in s]
            return round(fn(vals), 2) if vals else default

        return {
            "idle_snapshot": idle_snap,
            "total_samples": len(self.samples),
            "active_load_samples": len(active),
            "power_limit_watts": stat("power_limit_w", max),
            "default_power_limit_watts": stat("default_limit_w", max),
            "mean_loaded_power_watts": stat("power_w", lambda v: sum(v) / len(v)),
            "peak_loaded_power_watts": stat("power_w", max),
            "mean_loaded_gfx_clock_mhz": stat("gfx_mhz", lambda v: sum(v) / len(v)),
            "peak_loaded_gfx_clock_mhz": stat("gfx_mhz", max),
            "mem_clock_mhz": stat("mem_mhz", max),
            "peak_temp_c": stat("temp_c", max),
        }


def try_optional_torch_projectors_build() -> bool:
    """Optionally build warpem/torch-projectors==0.13.1 if nvcc + C++ toolchain exist."""
    try:
        import torch
        import torch_projectors

        v = torch.zeros((1, 8, 8, 5), dtype=torch.complex64, device="cuda")
        r = torch.eye(3, dtype=torch.float32, device="cuda").view(1, 1, 3, 3)
        _ = torch_projectors.project_3d_to_2d_forw(v, r)
        torch.cuda.synchronize()
        print("[Optional Baseline] CUDA torch_projectors is already available!")
        return True
    except Exception:
        pass

    import torch
    if torch.version.hip is not None or not shutil.which("nvcc"):
        print("[Optional Baseline] nvcc not installed on this machine — skipping C++ torch-projectors build (TritonCryoEM needs zero C++/nvcc!).")
        return False
    if os.name == "nt" and not shutil.which("cl"):
        print("[Optional Baseline] MSVC cl.exe not in PATH — skipping C++ torch-projectors build (TritonCryoEM needs zero Visual Studio!).")
        return False

    props = torch.cuda.get_device_properties(0)
    sm_arch = f"{props.major}.{props.minor}"
    print(f"[Optional Baseline] Found nvcc! Attempting 45s CUDA C++ torch-projectors build for SM {sm_arch}...")
    env = os.environ.copy()
    env["TORCH_PROJECTORS_BUILD_BACKEND"] = "cuda"
    env["TORCH_CUDA_ARCH_LIST"] = sm_arch
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "pybind11", "ninja", "setuptools", "wheel"],
            check=True,
            timeout=120,
        )
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install",
                "--no-build-isolation", "--no-binary", "torch-projectors",
                "--no-deps", "--force-reinstall", "torch-projectors==0.13.1",
            ],
            env=env,
            check=True,
            timeout=240,
        )
        return True
    except Exception as exc:
        print(f"[Optional Baseline] C++ torch-projectors build skipped ({exc}); continuing with Triton V1/V2 & PyTorch baselines.")
        return False


def render_friend_markdown_report(
    tag: str,
    bench_doc: dict,
    probe_doc: dict,
    telemetry: dict,
    zip_name: str,
) -> str:
    env = bench_doc["environment"]
    gpu_name = env["gpu_name"]
    arch = env["arch_code"]
    cache_bw = float(env.get("measured_cache_peak_gbps", 0.0))
    dram_bw = float(env.get("measured_dram_peak_gbps", 0.0))

    gemm_info = probe_doc.get("gemm_4096_tflops", probe_doc.get("gemm_tflops", {}))
    mean_w = telemetry.get("mean_loaded_power_watts")
    peak_w = telemetry.get("peak_loaded_power_watts")
    limit_w = telemetry.get("power_limit_watts")
    def_limit_w = telemetry.get("default_power_limit_watts")
    peak_mhz = telemetry.get("peak_loaded_gfx_clock_mhz")
    mem_mhz = telemetry.get("mem_clock_mhz")
    peak_temp = telemetry.get("peak_temp_c")
    idle_snap = telemetry.get("idle_snapshot", {})

    pwr_str = (
        f"平均满载 **{mean_w} W** / 峰值 **{peak_w} W**（当前 BIOS 功耗墙 `{limit_w} W`，公版默认 `{def_limit_w} W`）"
        if mean_w is not None
        else "未采集到板卡功耗（WSL/虚拟化或非 NVIDIA SMI 环境）"
    )
    clk_str = (
        f"核心峰值 Boost **{peak_mhz} MHz** | 显存频率 **{mem_mhz} MHz** | 峰值温度 **{peak_temp} °C**"
        if peak_mhz is not None
        else "—"
    )

    lines = [
        f"# TritonCryoEM v0.2.3 显卡跨平台实测战报 —— `{gpu_name}`",
        "",
        f"> **测试完成时间**：`{bench_doc['timestamp_utc']}`  ",
        f"> **物理裁判锁校验**：`cryo_bench_harness.py` (`{bench_doc['harness_sha256'][:16]}...`) —— **100% 校验通过**  ",
        f"> **请发回给朋友的文件**：同目录下的 **`{zip_name}`**（仅约 40 KB，直接拖进微信/QQ即可！）",
        "",
        "---",
        "",
        "## 一、 你的显卡硬件体质与实测 Roofline 带宽",
        "",
        f"* **显卡型号与架构**：`{gpu_name}` (`{arch}`) | 驱动 `{idle_snap.get('driver_version', '—')}` | VBIOS `{idle_snap.get('vbios_version', '—')}`",
        f"* **操作系统与软件栈**：`{env['os']}` | Python `{env['python_version']}` | PyTorch `{env['torch_version']}`",
        f"* **运行期实测功耗（区分公版/非公超频）**：{pwr_str}",
        f"* **运行期实测频率与温度**：{clk_str}",
        f"* **8 MiB 片上缓存（L2 / Infinity Cache）实测带宽**：**`{cache_bw:.2f} GB/s`**（参考：RX 9070 XT `1144.29 GB/s`，Tesla T4 `234.42 GB/s`）",
        f"* **512 MiB 显存直读（GDDR6X / GDDR7 / GDDR6）实测带宽**：**`{dram_bw:.2f} GB/s`**（参考：RX 9070 XT `546.35 GB/s`，Tesla T4 `243.27 GB/s`）",
        f"* **片上缓存 / 显存带宽放大倍率**：**`{cache_bw / max(dram_bw, 1e-6):.2f}×`**",
        "",
        "---",
        "",
        "## 二、 五档盒尺寸冷冻电镜 E-M 精修性能天梯对比（$N=1024$ 颗粒，$M=64$ 姿态）",
        "",
        "| 盒尺寸 $D$（3D 体积） | **你的显卡 `Triton V2` (E / M 耗时)** | 你的显卡完整迭代 (`Iter/s`) | 对比 **RX 9070 XT `V2`** (总速度比) | 对比 **Colab Tesla T4 `V2`** (总速度比) | 姿态精度 / $\\text{FSC}_{0.143}$ |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    rx_ref = REFERENCE_BASELINES["RX9070XT_V2"]
    t4_ref = REFERENCE_BASELINES["TeslaT4_V2"]

    for D in (64, 128, 192, 256, 320):
        bkey = f"D_{D}"
        if bkey not in bench_doc["benchmarks"]:
            continue
        vol_mib = D * D * (D // 2 + 1) * 8 / (1024 ** 2)
        impls = bench_doc["benchmarks"][bkey]["implementations"]
        v2 = impls["triton_v2"]
        e_ms = float(v2["estep"]["avg_ms"])
        m_ms = float(v2["mstep"]["avg_ms"])
        tot_ms = e_ms + m_ms
        iter_s = 1000.0 / max(tot_ms, 1e-9)

        rx_tot = rx_ref["estep_ms"][D] + rx_ref["mstep_ms"][D]
        t4_tot = t4_ref["estep_ms"][D] + t4_ref["mstep_ms"][D]
        vs_rx = rx_tot / max(tot_ms, 1e-9)
        vs_t4 = t4_tot / max(tot_ms, 1e-9)

        acc = float(v2["pose_accuracy"]["exact_match_rate"]) * 100.0
        fsc = float(v2["fsc_vs_gt"]["fsc_0143_nyquist_frac"])
        lines.append(
            f"| **{D}** (`{vol_mib:.1f} MiB`) | **`{e_ms:.3f} ms` / `{m_ms:.3f} ms`** | "
            f"**`{iter_s:.1f} iter/s`** | **`{vs_rx:.2f}×`** (`9070XT`: `{rx_tot:.2f}ms`) | "
            f"**`{vs_t4:.2f}×`** (`T4`: `{t4_tot:.2f}ms`) | `{acc:.1f}%` / `{fsc:.3f} Nyq` |"
        )

    # Also show per-suite detail on this GPU
    lines.extend([
        "",
        "---",
        "",
        "## 三、 本卡各算子后端详细耗时与伴随精度校验",
        "",
        f"* **GPU FP32 物理伴随恒等式相对误差 (`triton_v2`)**：`{bench_doc['verification']['check1b_gpu_fp32_suites']['triton_v2']['gpu_fp32_corr_eps_pair']:.3e}`（要求 `< 1e-5`）",
        f"* **$k_x = 0$ 厄米共轭边界面误差 (`triton_v2`)**：`{bench_doc['verification']['check1b_gpu_fp32_suites']['triton_v2']['hermitian_boundary_err']:.3e}`",
        "",
        "| 盒尺寸 $D$ | 后端 (`Suite`) | E-Step (ms) | E-Step (`MPose/s`) | M-Step (ms) | M-Step (`kSlices/s`) | CUDA/HIP Graph E+M (ms) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])

    for D in (64, 128, 192, 256, 320):
        bkey = f"D_{D}"
        if bkey not in bench_doc["benchmarks"]:
            continue
        for sname, s in bench_doc["benchmarks"][bkey]["implementations"].items():
            gr = s.get("cuda_hip_graph_replay", {})
            g_txt = f"{gr['graph_em_iter_ms']:.3f}" if gr.get("supported") else "—"
            lines.append(
                f"| {D} | `{sname}` | {s['estep']['avg_ms']:.3f} | {s['estep']['pose_particles_per_sec']/1e6:.2f} | "
                f"{s['mstep']['avg_ms']:.3f} | {s['mstep']['slices_per_sec']/1e3:.2f} | {g_txt} |"
            )

    lines.extend([
        "",
        "---",
        f"感谢帮忙跑分！请把 **`results_out/{zip_name}`** 发回即可~",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="TritonCryoEM 1-Click Friend GPU Benchmark Runner")
    ap.add_argument("--gpu-tag", default="auto", help="Optional custom GPU tag")
    ap.add_argument("--boxes", type=int, nargs="+", default=[64, 128, 192, 256, 320])
    ap.add_argument("--skip-cpp-build", action="store_true", help="Skip optional torch-projectors C++ source build")
    ap.add_argument("--per-box-subprocess", action="store_true", help="Force isolated subprocess per box size (auto-enabled on Windows)")
    ap.add_argument("--no-open-explorer", action="store_true", help="Do not open Explorer window on completion")
    args = ap.parse_args()

    kit_dir = pathlib.Path(__file__).resolve().parent
    work_root = kit_dir if (kit_dir / "cryo_bench_harness.py").exists() else kit_dir.parent
    is_repo_layout = work_root != kit_dir
    os.chdir(work_root)

    # 1. Verify immutable SHA-256 locks so friend's data is 100% paper-compliant
    for fname, exp_sha in (
        ("cryo_bench_harness.py", EXPECTED_HARNESS_SHA256),
        ("SPEC.md", EXPECTED_SPEC_SHA256),
        ("01_probe_roofline.py", EXPECTED_PROBE_SHA256),
    ):
        got = sha256_file(work_root / fname)
        if got != exp_sha:
            raise RuntimeError(f"SHA-256 integrity mismatch on {fname}: got {got}, expected {exp_sha}")
    print("[1/5] SHA-256 referee integrity verified!")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 CUDA / ROCm 独立显卡 (torch.cuda.is_available() == False)！")

    gpu_raw_name = torch.cuda.get_device_name(0)
    tag = sanitize_gpu_tag(gpu_raw_name) if args.gpu_tag == "auto" else args.gpu_tag
    print(f"[2/5] Detected GPU: {gpu_raw_name} -> Tag: {tag}")

    out_dir = kit_dir / "results_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Dump full nvidia-smi -q if available
    smi_q_path = out_dir / f"nvidia_smi_q_{tag}.txt"
    if shutil.which("nvidia-smi"):
        try:
            rq = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, timeout=10.0)
            smi_q_path.write_text(rq.stdout or "", encoding="utf-8")
        except Exception:
            pass

    if not args.skip_cpp_build:
        try_optional_torch_projectors_build()

    # 3. Run Roofline Probe (8MB Cache vs 512MB DRAM copy + 4096^3 GEMM)
    print("[3/5] Running Roofline cache/DRAM bandwidth & GEMM probe (01_probe_roofline.py)...")
    orig_probe_json = (work_root / "hardware_probe.json").read_bytes() if is_repo_layout and (work_root / "hardware_probe.json").exists() else None
    orig_probe_md = (work_root / "HARDWARE_FACTS.md").read_bytes() if is_repo_layout and (work_root / "HARDWARE_FACTS.md").exists() else None
    subprocess.run([sys.executable, str(work_root / "01_probe_roofline.py")], check=True)
    probe_json_dst = out_dir / f"hardware_probe_{tag}.json"
    probe_md_dst = out_dir / f"HARDWARE_FACTS_{tag}.md"
    shutil.copyfile(work_root / "hardware_probe.json", probe_json_dst)
    shutil.copyfile(work_root / "HARDWARE_FACTS.md", probe_md_dst)
    if orig_probe_json is not None:
        (work_root / "hardware_probe.json").write_bytes(orig_probe_json)
    if orig_probe_md is not None:
        (work_root / "HARDWARE_FACTS.md").write_bytes(orig_probe_md)

    # 4. Start live power/clock sampler and run 5-box locked referee
    idle_snap = query_nvidia_smi_snapshot()
    sampler = LiveGpuTelemetrySampler(interval_sec=0.20)
    sampler.start()
    env = os.environ.copy()
    use_split_boxes = (os.name == "nt" or args.per_box_subprocess) and len(args.boxes) > 1
    if use_split_boxes:
        print(
            f"[4/5] Running {len(args.boxes)}-box Cryo-EM E-M benchmark ({args.boxes}) in isolated per-box subprocesses "
            "(prevents Windows pagefile/virtual-memory commit exhaustion at D=320)..."
        )
        merged_doc: dict | None = None
        for idx_b, b in enumerate(args.boxes, start=1):
            part_tag = f"{tag}_partD{b}"
            print(f"  -> [{idx_b}/{len(args.boxes)}] Benchmarking D={b} in fresh process...", flush=True)
            cmd_b = [
                sys.executable,
                str(work_root / "cryo_bench_harness.py"),
                "--gpu-tag", part_tag,
                "--boxes", str(b),
                "--require-triton",
            ]
            subprocess.run(cmd_b, env=env, check=True)
            part_path = work_root / f"benchmark_results_{part_tag}.json"
            part_doc = json.loads(part_path.read_text(encoding="utf-8"))
            if merged_doc is None:
                merged_doc = part_doc
                merged_doc["gpu_tag"] = tag
            else:
                merged_doc["benchmarks"].update(part_doc["benchmarks"])
                merged_doc["timestamp_utc"] = part_doc["timestamp_utc"]
            part_path.unlink(missing_ok=True)
        assert merged_doc is not None
        (work_root / f"benchmark_results_{tag}.json").write_text(
            json.dumps(merged_doc, indent=2), encoding="utf-8"
        )
    else:
        print(f"[4/5] Running 5-box Cryo-EM E-M benchmark ({args.boxes}) — takes ~2–4 minutes...")
        cmd = [
            sys.executable,
            str(work_root / "cryo_bench_harness.py"),
            "--gpu-tag", tag,
            "--boxes", *[str(b) for b in args.boxes],
            "--require-triton",
        ]
        subprocess.run(cmd, env=env, check=True)
    telemetry_summary = sampler.stop_and_summarize(idle_snap)

    bench_src = work_root / f"benchmark_results_{tag}.json"
    bench_dst = out_dir / f"benchmark_results_{tag}.json"
    shutil.copyfile(bench_src, bench_dst)
    if is_repo_layout:
        bench_src.unlink(missing_ok=True)

    tel_dst = out_dir / f"gpu_live_telemetry_{tag}.json"
    tel_dst.write_text(
        json.dumps(
            {
                "gpu_tag": tag,
                "gpu_name": gpu_raw_name,
                "host_platform": platform.platform(),
                "summary": telemetry_summary,
                "raw_samples": sampler.samples,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 5. Generate human-readable Chinese Markdown report + single return .zip
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_name = f"回传结果包_{tag}_{ts}.zip"
    zip_path = out_dir / zip_name

    bench_doc = json.loads(bench_dst.read_text(encoding="utf-8"))
    probe_doc = json.loads(probe_json_dst.read_text(encoding="utf-8"))
    report_md_text = render_friend_markdown_report(tag, bench_doc, probe_doc, telemetry_summary, zip_name)
    report_md_path = out_dir / f"性能测试报告_{tag}.md"
    report_md_path.write_text(report_md_text, encoding="utf-8")

    files_to_pack = [bench_dst, probe_json_dst, probe_md_dst, tel_dst, report_md_path]
    if smi_q_path.exists():
        files_to_pack.append(smi_q_path)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files_to_pack:
            zf.write(fp, arcname=fp.name)

    print("\n" + "=" * 78)
    print(f" [测试全部完成！] 显卡: {gpu_raw_name}")
    print(f" 1. 直观对比战报: {report_md_path}")
    print(f" 2. 请发回此压缩包 (~{zip_path.stat().st_size // 1024} KB): {zip_path}")
    print("=" * 78 + "\n")

    if os.name == "nt" and not args.no_open_explorer:
        try:
            subprocess.Popen(["explorer.exe", f"/select,{zip_path}"])
        except Exception:
            pass


if __name__ == "__main__":
    main()
