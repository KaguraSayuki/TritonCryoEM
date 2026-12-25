"""Optional per-device tuning of a full direct-FP32 hard-assignment E/M pass."""

import hashlib
import json
import math
import os
import platform
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict
from functools import lru_cache, partial
from pathlib import Path
from statistics import median

import torch

from . import _HAS_KERNEL_BACKEND
from ._schedule import Hardware, Shape, candidates, faster

if _HAS_KERNEL_BACKEND:
    from . import _kernels_impl as op
else:
    op = None

_PUBLIC = ("public", "public")
_TOL = 1.0e-5


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def _implementation():
    # Key only the code that affects these operators. No project scan or git executable.
    files = [
        "autotune.py",
        "_schedule.py",
        "_metal_impl.py",
        "_kernels_impl.py",
        "_hard_em.py",
        "_kernels_v1.py",
        "_kernels_v2.py",
        "metal/ops.py",
        "metal/operators.metal",
    ]
    h = hashlib.sha256()
    for file in files:
        path = Path(__file__).parent / file
        if path.is_file():
            h.update(path.read_bytes())
    return h.hexdigest()[:20]


def _windows_driver(backend):
    """Use installed display-driver versions when Torch lacks a device version."""
    vendor = {"cuda": "VEN_10DE", "hip": "VEN_1002", "xpu": "VEN_8086"}.get(backend)
    if vendor is None:
        return None
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    versions = set()
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as root:
            for i in range(winreg.QueryInfoKey(root)[0]):
                name = winreg.EnumKey(root, i)
                if not name.isdecimal():
                    continue
                try:
                    with winreg.OpenKey(root, name) as adapter:
                        match = winreg.QueryValueEx(adapter, "MatchingDeviceId")[0]
                        if vendor in str(match).upper():
                            version = winreg.QueryValueEx(adapter, "DriverVersion")[0]
                            if version:
                                versions.add(str(version))
                except OSError:
                    continue
    except (ImportError, OSError):
        return None
    # A same-vendor multi-GPU machine may have several installed versions.
    return ",".join(sorted(versions)) or None


def _driver_version(props, backend):
    driver = getattr(props, "driver_version", None)
    if driver:
        return str(driver)
    if platform.system() == "Windows":
        return _windows_driver(backend)
    if backend in ("cuda", "hip"):
        module = "nvidia" if backend == "cuda" else "amdgpu"
        paths = [Path(f"/sys/module/{module}/version")]
        if backend == "cuda":
            paths.append(Path("/proc/driver/nvidia/version"))
        else:
            paths.append(Path("/sys/module/amdgpu/srcversion"))
        for path in paths:
            try:
                value = path.read_text().strip()
            except OSError:
                continue
            if value:
                return value.splitlines()[0]
    return None


@lru_cache(maxsize=16)
def _hardware(device):
    backend = device.type
    versions = {
        "torch": str(torch.__version__),
        "os": platform.system(),
        "build": _implementation(),
    }
    if backend == "mps":
        mps = torch.backends.mps
        name = getattr(mps, "get_name", lambda: "Metal")()
        cores = getattr(mps, "get_core_count", lambda: 0)()
        hw = Hardware("mps", units=cores, lanes=32)
        versions.update(driver=platform.mac_ver()[0], memory=torch.mps.recommended_max_memory())
    else:
        import triton

        p = getattr(torch, backend).get_device_properties(device)
        name = p.name
        if backend == "cuda" and torch.version.hip:
            backend = "hip"
        hw = Hardware(
            backend,
            units=getattr(p, "multi_processor_count", 0) or getattr(p, "max_compute_units", 0),
            cache=getattr(p, "L2_cache_size", 0) or getattr(p, "last_level_cache_size", 0),
            lanes=getattr(p, "warp_size", 0) or min(getattr(p, "sub_group_sizes", []) or [0]),
            max_threads=getattr(p, "max_threads_per_block", 0)
            or getattr(p, "max_work_group_size", 0),
        )
        versions.update(
            target=op._target_key(device),
            runtime=getattr(torch.version, backend, None),
            driver=_driver_version(p, backend),
            triton=str(triton.__version__),
            memory=p.total_memory,
            device_id=_digest(str(getattr(p, "uuid", device)))[:16],
        )
    return hw, {"device": name, **asdict(hw), **versions}


def _read(path, key, es, ms):
    try:
        if path.stat().st_size > 4096:
            return None
        data = json.loads(path.read_bytes())
        e, m = data["e"], data["m"]
        if data["key"] == key and e in es and m in ms:
            return e, m
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return None


def _save(path, key, plan):
    # Only a key and two locally enumerated names. Never load pickles or kernel kwargs.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_text(json.dumps({"key": key, "e": plan[0], "m": plan[1]}) + "\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _estep(args, options, packed):
    if args[0].device.type == "mps" or (not options and not packed):
        return None, op.triton_estep_pose_search(*args, **options)
    from . import _hard_em as kernels

    # Contracting c * s - p can flip argmin even outside the near-tie window.
    fusion = bool(options) and not options.get("guard")
    if "width" in options:
        batch, table = kernels.streamed(
            *args, options["width"], block=options["block"], fusion=fusion
        )
    else:
        batch = kernels.prepare(*args)
        table = kernels.scores(
            batch, match_dispatch=not options, tile=options.get("tile"), fusion=fusion
        )
    if options.get("guard"):
        table = kernels.repair_near(batch, table, 2 * _TOL, split=options["split"])
    return batch, table


def _mstep(args, batch, labels, method, options):
    _, particles, rotations, ctf = args
    if "config" in options:
        from ._hard_em import _grouped_from_argmin

        # Both the reference used for screening and the hot path use argmin(1).
        return _grouped_from_argmin(batch, labels, **options)
    fn = op.triton_mstep_backproject
    if not options:
        if method == "scatter":
            fn = op.triton_mstep_backproject_v1
        elif method == "gather":
            fn = op.triton_mstep_backproject_v2
    return fn(particles, rotations[labels].contiguous(), ctf, **options)


def _run(args, plan, es, ms):
    e, m = plan
    packed = "config" in ms[m]
    batch, table = _estep(args, es[e], packed)
    labels = table.argmin(1)
    if not packed:
        batch = None
    return table, labels, *_mstep(args, batch, labels, m, ms[m])


def _error(a, b):
    if a.is_complex():
        a, b = torch.view_as_real(a), torch.view_as_real(b)
    norm = torch.linalg.vector_norm
    # Rescale first to avoid overflowing a finite reference's squared FP32 norm.
    scale = b.abs().amax().clamp_min(1e-30)
    return float((norm((a - b) / scale) / norm(b / scale).clamp_min(1e-30)).item())


def _check_e(table, reference):
    err = _error(table, reference[0])
    if (
        not err < _TOL
        or not bool((table >= 0).all())
        or not torch.equal(table.argmin(1), reference[1])
    ):
        raise ArithmeticError("failed FP32 scores or exact top-1 agreement")
    return {"scores": err}


def _check_m(result, reference):
    num, den = result
    a, b = _error(num, reference[2]), _error(den, reference[3])
    if not (a < _TOL and b < _TOL and bool((den >= 0).all())):
        raise ArithmeticError("failed FP32 numerator or coverage")
    return {"num": a, "den": b}


def _check(output, reference):
    if not torch.equal(output[1], reference[1]):
        raise ArithmeticError("changed top-1 assignments")
    return {**_check_e(output[0], reference), **_check_m(output[2:], reference)}


def _measure(fns, device, rounds):
    """Rotate the first launch. Exclude JIT and synchronize the current device only."""
    api = getattr(torch, device.type)
    host = device.type == "mps"
    samples = {name: [] for name in fns}
    order = list(fns)
    events = []
    for fn in fns.values():
        fn()
    api.synchronize()
    for _ in range(rounds):
        for name in order:
            if host:
                start = time.perf_counter_ns()
                fns[name]()
                api.synchronize()
                samples[name].append((time.perf_counter_ns() - start) * 1.0e-6)
            else:
                a, b = api.Event(enable_timing=True), api.Event(enable_timing=True)
                a.record()
                fns[name]()
                b.record()
                events.append((name, a, b))
        order = order[1:] + order[:1]
    api.synchronize()
    for name, a, b in events:
        samples[name].append(a.elapsed_time(b))
    return samples


def _recoverable(exc):
    if isinstance(exc, (torch.OutOfMemoryError, ArithmeticError, MemoryError)):
        return True
    cls = type(exc)
    if cls.__module__.startswith("triton.") and cls.__name__ in (
        "OutOfResources",
        "CompilationError",
        "PTXASError",
        "UnsupportedLanguageConstruct",
    ):
        return True
    # Some allocators and older Torch builds only provide RuntimeError.
    return isinstance(exc, RuntimeError) and any(
        s in str(exc).lower()
        for s in ("out of memory", "too many resources requested", "out of resource")
    )


def _screen(fns, check, device, skipped):
    valid = {}
    for name, fn in fns.items():
        try:
            check(fn())
        except Exception as exc:
            if not _recoverable(exc):
                raise
            skipped[str(name)] = (
                str(exc) if isinstance(exc, ArithmeticError) else type(exc).__name__
            )
        else:
            valid[name] = fn
    if not valid:
        return {}
    samples = _measure(valid, device, 4)
    times = {}
    for name, ts in samples.items():
        if all(math.isfinite(t) and t > 0 for t in ts):
            times[name] = median(ts)
        else:
            skipped[str(name)] = "invalid timing"
    return times


def _select(args, es, ms, report):
    device = args[0].device
    run = partial(_run, args, es=es, ms=ms)
    ref = run(_PUBLIC)
    skipped = report["skipped"]
    # Shortlist E and M independently, using the very same assignments for all M trials.
    e = {name: partial(_estep, args, cfg, False) for name, cfg in es.items()}
    et = report["e_ms"] = _screen(e, lambda value: _check_e(value[1], ref), device, skipped)
    batch = None
    if any("config" in cfg for cfg in ms.values()):
        from ._hard_em import prepare

        batch = prepare(*args)
    m = {name: partial(_mstep, args, batch, ref[1], name, cfg) for name, cfg in ms.items()}
    mt = report["m_ms"] = _screen(m, lambda value: _check_m(value, ref), device, skipped)
    del m, batch
    # Charge the real pipeline for projections, reductions, reordering and fresh zeros.
    # The full-pass race also catches a mismatch between independently good stages.
    shortlist = {
        (a, b): partial(run, (a, b))
        for a in sorted(et, key=et.get)[:2]
        for b in sorted(mt, key=mt.get)[:2]
        if (a, b) != _PUBLIC
    }
    times = _screen(shortlist, lambda value: _check(value, ref), device, skipped)
    report["em_ms"] = {"/".join(k): v for k, v in times.items()}
    if not times:
        report["reason"] = "no eligible challenger"
        return _PUBLIC
    winner = min(times, key=times.get)
    trial = shortlist[winner]
    # Fresh balanced pairs for acceptance. Keep the public implementation on a tie.
    comparison = _measure({"public": partial(run, _PUBLIC), "trial": trial}, device, 8)
    if all(math.isfinite(t) and t > 0 for seq in comparison.values() for t in seq):
        report["paired_ms"] = comparison
    report["challenger"] = winner
    if not faster(comparison["public"], comparison["trial"]):
        report["reason"] = "insufficient or inconsistent speedup"
        return _PUBLIC
    report["relative_l2"] = _check(trial(), ref)
    return winner


def _enough_memory(device, s):
    # The cold pass retains a reference, packed observations and a trial with
    # temporary norm buffers. This is a prefilter, not a reservation.
    api = getattr(torch, device.type)
    if device.type == "mps":
        free = int(0.8 * api.recommended_max_memory()) - api.current_allocated_memory()
    elif hasattr(api, "mem_get_info"):
        free = api.mem_get_info()[0] + api.memory_reserved() - api.memory_allocated()
    else:
        return True
    volume = 12 * s.d * s.d * (s.d // 2 + 1)
    features = (12 * s.n + 8 * s.m) * ((s.k + 127) // 128 * 128)
    return free > 3 * volume + 2 * features + 16 * s.n * s.m


class AutoHardEM:
    """Tune and reuse an FP32 E -> argmin -> M plan for a shared pose bank.

    Create one instance per workload and reuse it. Inputs match the public
    contiguous, unshifted, linear operators at the default radius and unit weight.
    The first call may compile, synchronize and time alternatives. Warm before
    CUDA graph capture. The default keeps the public E reduction for all rows.
    Set preserve_scores=False to tune E with a relative near-tie check on
    Triton. Additionally setting guard_scores=False permits FMA and unguarded
    reordering. Both alternative E policies can change argmin on new inputs.
    cache_only runs the public pair on a miss. workload separates different
    assignment distributions of the same shape. Use retune=True to refresh.
    """

    def __init__(
        self,
        cache_dir=None,
        *,
        preserve_scores=True,
        guard_scores=True,
        cache_only=False,
        max_partial_bytes=64 << 20,
        workload="",
    ):
        if type(max_partial_bytes) is not int or max_partial_bytes < 0:
            raise ValueError("max_partial_bytes must be a nonnegative integer")
        if not isinstance(workload, str):
            raise TypeError("workload must be a string")
        if cache_dir is None:
            cache_dir = (
                Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
                / "triton-cryoem"
                / "hard-em"
            )
        self._cache = Path(cache_dir)
        self._preserve = bool(preserve_scores)
        self._guard = bool(guard_scores) and not self._preserve
        self._cache_only = bool(cache_only)
        self._limit = max_partial_bytes
        self._workload = _digest(workload)
        self._plans = {}
        self.last_report = {}

    def _choose(self, args, shape, retune):
        device = args[0].device
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise ValueError("Warm up AutoHardEM for this shape before graph capture")
        hw, identity = _hardware(device)
        key = _digest(
            [identity, asdict(shape), self._preserve, self._guard, self._limit, self._workload]
        )
        path = self._cache / (key + ".json")
        # Split-K determines how to retry a row, not which schedules may compete.
        metal = hw.backend == "mps"
        split = not metal and op._estep_use_split_v2(shape.n, shape.m, shape.k, device)
        fixed = self._preserve or (self._guard and metal)
        es, ms = candidates(hw, shape, partial_limit=self._limit, preserve_scores=fixed)
        if self._guard and not fixed:
            es = {
                name: dict(cfg, guard=True, split=split) if cfg else {} for name, cfg in es.items()
            }
        if metal:
            from .metal.ops import _brick_capacity

            if shape.n > _brick_capacity(shape.d, shape.k):
                ms = {k: v for k, v in ms.items() if v.get("mode") != "bricks"}
        report = {
            "key": key,
            "hardware": identity,
            "shape": asdict(shape),
            "score_policy": "preserve" if fixed else "guarded" if self._guard else "fast",
            "public_reduction": "metal" if metal else "split-atomic" if split else "direct",
            "e_candidates": list(es),
            "skipped": {},
        }
        persistent = bool(identity.get("driver"))
        if not persistent:
            report["cache_disabled"] = "unknown GPU driver version"
        plan = _read(path, key, es, ms) if persistent and not retune else None
        if plan:
            report["source"] = "disk"
        elif self._cache_only and not retune:
            report.update(source="fallback", reason="cache miss")
            plan = _PUBLIC
        elif not _enough_memory(device, shape):
            report.update(source="fallback", reason="limited calibration memory")
            plan = _PUBLIC
        else:
            report["source"] = "calibrated"
            try:
                plan = _select(args, es, ms, report)
            except Exception as exc:
                if not _recoverable(exc):
                    raise
                report.update(source="fallback", reason=type(exc).__name__)
                plan = _PUBLIC
            else:
                try:
                    if persistent:
                        _save(path, key, plan)
                except OSError as exc:
                    report["cache_error"] = type(exc).__name__
        report["plan"] = plan
        return plan, es, ms, report

    def __call__(
        self, volume, particles, rotations, ctf_params=None, *, retune=False, verify=False
    ):
        """Return all FP32 scores, hard labels, numerator and coverage.

        With verify=True, also compare this batch to a fresh public pass and
        return the reference if an accuracy check fails. This synchronizes.
        """
        device = volume.device
        if device.type not in ("cuda", "xpu", "mps"):
            raise ValueError("AutoHardEM requires a supported GPU backend")
        args = volume, particles, rotations, ctf_params
        signature = device, len(volume), len(particles), len(rotations), ctf_params is not None
        ctx = nullcontext() if device.type == "mps" else getattr(torch, device.type).device(device)
        with ctx:
            if verify and device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise ValueError("verify=True synchronizes and cannot run in a CUDA graph")
            entry = self._plans.get(signature)
            if entry is None or retune:
                entry = self._choose(args, Shape(*signature[1:]), retune)
                self._plans[signature] = entry
                self.last_report = entry[3].copy()
            elif (
                self.last_report.get("key") != entry[3]["key"]
                or self.last_report.get("source") != "memory"
            ):
                self.last_report = dict(entry[3], source="memory")
            plan, es, ms, report = entry
            try:
                output = _run(args, plan, es, ms)
            except Exception as exc:
                if plan == _PUBLIC or not _recoverable(exc):
                    raise
                self.last_report = dict(
                    report, plan=_PUBLIC, source="fallback", reason=type(exc).__name__
                )
                self._plans[signature] = (_PUBLIC, es, ms, self.last_report)
                return _run(args, _PUBLIC, es, ms)
            if verify and plan != _PUBLIC:
                reference = _run(args, _PUBLIC, es, ms)
                try:
                    _check(output, reference)
                except ArithmeticError as exc:
                    self.last_report = dict(
                        report, plan=_PUBLIC, source="fallback", reason=str(exc)
                    )
                    self._plans[signature] = (_PUBLIC, es, ms, self.last_report)
                    # A later batch contradicted the calibration. Do not keep
                    # serving that same winner to a new process.
                    key = report["key"]
                    path = self._cache / (key + ".json")
                    if "cache_disabled" not in report and _read(path, key, es, ms) == plan:
                        try:
                            _save(path, key, _PUBLIC)
                        except OSError as write_error:
                            self.last_report["cache_error"] = type(write_error).__name__
                    return reference
            return output
