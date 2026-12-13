"""Extended cross-vendor GPU hardware & power/clock telemetry probe (Red Line #6)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import platform
import shutil
import subprocess
import time

import torch


def _run_cmd(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + ("\n" + r.stderr if r.stderr else "")
    except Exception as exc:
        return f"ERROR: {exc!r}"


def _query_nvidia_telemetry() -> dict:
    if not shutil.which("nvidia-smi"):
        return {}
    fields = (
        "name,driver_version,pstate,power.draw,power.limit,power.default_limit,"
        "power.max_limit,clocks.current.graphics,clocks.current.sm,clocks.current.memory,"
        "clocks.max.graphics,clocks.max.memory,temperature.gpu,pcie.link.gen.current,pcie.link.width.current"
    )
    csv_out = _run_cmd(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    line = csv_out.strip().splitlines()[0] if csv_out.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    keys = [k.strip() for k in fields.split(",")]
    parsed = dict(zip(keys, parts)) if len(parts) == len(keys) else {"raw": csv_out}
    return parsed


def _query_rocm_telemetry() -> dict:
    if shutil.which("amd-smi"):
        return {"amd_smi_metric": _run_cmd(["amd-smi", "metric", "--json"])[:4000]}
    if shutil.which("rocm-smi"):
        return {"rocm_smi": _run_cmd(["rocm-smi", "-a", "--json"])[:4000]}
    return {}


def measure_copy_bandwidth_gbps(num_bytes: int, reps: int = 40) -> float:
    n_floats = num_bytes // 4
    src = torch.randn(n_floats, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    for _ in range(8):
        dst.copy_(src)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(reps):
        dst.copy_(src)
    ev1.record()
    torch.cuda.synchronize()
    ms = ev0.elapsed_time(ev1) / reps
    # Read + write = 2 * num_bytes
    return (2.0 * num_bytes) / (ms * 1e-3) / 1e9


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture GPU hardware, clocks, power wall, and cache/DRAM bandwidth.")
    ap.add_argument("--gpu-tag", default="auto", help="Tag for output JSON")
    ap.add_argument("--out", default="", help="Explicit output JSON path")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA/ROCm GPU not available!"
    props = torch.cuda.get_device_properties(0)
    is_hip = torch.version.hip is not None
    arch = str(getattr(props, "gcnArchName", "")) if is_hip else f"sm_{props.major}{props.minor}"
    tag = arch if args.gpu_tag == "auto" else args.gpu_tag

    idle_nv = _query_nvidia_telemetry() if not is_hip else {}
    bw_8mb = measure_copy_bandwidth_gbps(8 * 1024 * 1024, reps=80)
    bw_512mb = measure_copy_bandwidth_gbps(512 * 1024 * 1024, reps=20)

    # Sample loaded clocks & power right after a short 400ms FP32 matmul burst
    a = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    b = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    t0 = time.time()
    power_samples = []
    while time.time() - t0 < 0.6:
        _ = a @ b
        torch.cuda.synchronize()
        if not is_hip and shutil.which("nvidia-smi"):
            nv_now = _query_nvidia_telemetry()
            try:
                power_samples.append(float(nv_now.get("power.draw", "nan")))
            except ValueError:
                pass

    load_nv = _query_nvidia_telemetry() if not is_hip else {}
    rocm_info = _query_rocm_telemetry() if is_hip else {}

    import triton
    doc = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu_tag": tag,
        "gpu_name": props.name,
        "arch_code": arch,
        "is_hip": is_hip,
        "total_vram_mib": round(props.total_memory / (1024 * 1024), 2),
        "multi_processor_count": props.multi_processor_count,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "triton_version": getattr(triton, "__version__", "unknown"),
        "cuda_version": torch.version.cuda,
        "rocm_hip_version": torch.version.hip,
        "measured_8mib_cache_copy_gbps": round(bw_8mb, 2),
        "measured_512mib_dram_copy_gbps": round(bw_512mb, 2),
        "cache_to_dram_bw_ratio": round(bw_8mb / max(bw_512mb, 1e-6), 3),
        "nvidia_smi_idle": idle_nv,
        "nvidia_smi_loaded": load_nv,
        "sampled_mean_power_watts": round(sum(power_samples) / len(power_samples), 2) if power_samples else None,
        "sampled_peak_power_watts": round(max(power_samples), 2) if power_samples else None,
        "rocm_telemetry": rocm_info,
    }

    out_path = pathlib.Path(args.out) if args.out else pathlib.Path(f"hardware_telemetry_{tag}.json")
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"[Probe] Wrote extended GPU telemetry -> {out_path}")
    print(json.dumps({k: doc[k] for k in ("gpu_name", "arch_code", "measured_8mib_cache_copy_gbps", "measured_512mib_dram_copy_gbps", "sampled_mean_power_watts", "sampled_peak_power_watts")}, indent=2))


if __name__ == "__main__":
    main()
