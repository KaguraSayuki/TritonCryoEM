"""Core cold-start vs multi-round steady-state operator benchmarking helpers.

Enforces TritonCryoEM's timing protocol across AMD ROCm, NVIDIA CUDA, Intel XPU,
Apple Silicon Metal/MPS, and CPU:
1. Measure cold first call separately (captures Triton JIT / Metal shader compile & autotune).
2. Run at least ``warmup`` discarded warmup iterations (default 3).
3. Run ``rounds`` independent steady-state measurement rounds (default 2) of ``iters``
   device-event timed calls each (default 12), reporting cold, per-round medians,
   overall steady median/mean/min, round-to-round drift, and peak VRAM.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import torch


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def _reset_and_read_peak_mib(device: torch.device, *, reset: bool) -> float | None:
    if device.type == "cuda" and torch.cuda.is_available():
        if reset:
            torch.cuda.reset_peak_memory_stats(device)
            return None
        return round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    if device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        if reset and hasattr(torch.xpu, "reset_peak_memory_stats"):
            torch.xpu.reset_peak_memory_stats(device)
            return None
        if hasattr(torch.xpu, "max_memory_allocated"):
            return round(torch.xpu.max_memory_allocated(device) / (1024 ** 2), 2)
    return None


def _time_one_call_ms(fn: Callable[[], Any], device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize(device)
            return float(ev0.elapsed_time(ev1))
    if device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available() and hasattr(torch.xpu, "Event"):
        ev0 = torch.xpu.Event(enable_timing=True)
        ev1 = torch.xpu.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.xpu.synchronize(device)
        return float(ev0.elapsed_time(ev1))
    _sync_device(device)
    t0 = time.perf_counter()
    fn()
    _sync_device(device)
    return 1e3 * (time.perf_counter() - t0)


def benchmark_operator_steady_state(
    fn: Callable[[], Any],
    *,
    device: torch.device | str = "cuda",
    warmup: int = 3,
    iters: int = 12,
    rounds: int = 2,
) -> dict[str, Any]:
    """Measure cold first-call compile latency separately from multi-round steady-state timings."""
    if warmup < 1 or iters < 3 or rounds < 1:
        raise ValueError("Require warmup >= 1, iters >= 3, and rounds >= 1")
    dev = torch.device(device)

    _sync_device(dev)
    t_cold = time.perf_counter()
    fn()
    _sync_device(dev)
    cold_ms = 1e3 * (time.perf_counter() - t_cold)

    for _ in range(warmup):
        fn()
    _sync_device(dev)

    _reset_and_read_peak_mib(dev, reset=True)
    round_medians: list[float] = []
    all_samples: list[float] = []
    for _ in range(rounds):
        samples = [_time_one_call_ms(fn, dev) for _ in range(iters)]
        samples_sorted = sorted(samples)
        round_medians.append(round(samples_sorted[len(samples_sorted) // 2], 3))
        all_samples.extend(samples)

    all_sorted = sorted(all_samples)
    steady_med = all_sorted[len(all_sorted) // 2]
    steady_mean = sum(all_samples) / len(all_samples)
    drift_pct = (
        100.0 * (max(round_medians) - min(round_medians)) / max(min(round_medians), 1e-9)
        if len(round_medians) >= 2
        else 0.0
    )
    return {
        "cold_first_call_ms": round(cold_ms, 2),
        "steady_median_ms": round(steady_med, 3),
        "steady_mean_ms": round(steady_mean, 3),
        "steady_min_ms": round(all_sorted[0], 3),
        "round_medians_ms": round_medians,
        "round_drift_pct": round(drift_pct, 2),
        "warmup": int(warmup),
        "iters_per_round": int(iters),
        "rounds": int(rounds),
        "peak_alloc_mib": _reset_and_read_peak_mib(dev, reset=False),
    }


__all__ = ["benchmark_operator_steady_state"]
