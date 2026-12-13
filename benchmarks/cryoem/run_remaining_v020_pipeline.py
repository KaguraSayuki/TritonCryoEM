"""Resume the v0.2.0 release pipeline AFTER the live GPCR job and renderer exit.

WSL2 usage (from the repository):
    /root/rocm_env/bin/python -u benchmarks/cryoem/run_remaining_v020_pipeline.py

This parent imports only the standard library. Every GPU task gets a fresh
process; checkpoint inspection and PyMOL rendering run with all GPU visibility
variables empty. Starting this script is an explicit post-GPCR action: it does
not launch, poll, or interrupt the currently running GPCR job.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import math


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("/mnt/f/triton_cryoem_data")
FAST_PACK = Path("/root/empiar10028_compact_fast")
STAGE_NAMES = (
    "stage1_D128_28A", "stage2_D128_12A", "stage3_D192_7p8A",
    "stage4_D192_5p1A", "stage5_D360_3p9A", "stage6_D360_3p3A",
)

# Executed ONLY in a disposable, GPU-hidden child. Never import torch here.
# The committed checkpoint is authoritative if a worker was interrupted between
# its atomic checkpoint replacement and its atomic JSON-report replacement.
CHECKPOINT_PROBE = r'''
import json
from pathlib import Path
import sys
import torch

checkpoint, report_path = map(Path, sys.argv[1:3])
expected_names = json.loads(sys.argv[3])
state = torch.load(checkpoint, map_location="cpu", weights_only=False)
stages = state["closed_loop_stages"]
for stage in stages:
    for key in ("gpu_estep_sec", "gpu_mstep_sec", "io_sec"):
        stage[key] = round(sum(half.get(key, 0.0) for half in stage.get("half_stats", [])), 3)
if not isinstance(stages, list) or not 0 <= len(stages) <= len(expected_names):
    raise ValueError("Checkpoint must contain 0..6 committed closed-loop stages")
if [stage.get("stage") for stage in stages] != expected_names[:len(stages)]:
    raise ValueError("Checkpoint contains out-of-order or unexpected stages")
report = json.loads(report_path.read_text(encoding="utf-8"))
if "part_a_resolution_ceiling_push" not in report:
    raise ValueError("The completed Part A report is required for the ribosome figure")
part_b = {
    "init_pose_err": state["init_pose_err"],
    "init_blind_lowpass_timings": state["init_timings"],
    "stages": stages,
    "total_end_to_end_wall_sec": round(float(state["cum_wall"]), 3),
    "total_pure_gpu_sec": round(float(state["cum_gpu"]), 3),
}
runtime_path = report_path.with_name("closed_loop_runtime.json")
if runtime_path.is_file():
    part_b["resume_controller_timing"] = json.loads(runtime_path.read_text(encoding="utf-8"))
if report.get("part_b_closed_loop") != part_b:
    report["part_b_closed_loop"] = part_b
    temporary = report_path.with_name(report_path.name + ".new")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(report_path)
print(json.dumps({"n_done": len(stages)}))
'''


def cpu_environment() -> dict[str, str]:
    env = os.environ.copy()
    for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        env[name] = ""
    # Bound host-side rendering contention while the sequential GPU workers run.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "2"
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    return env


def run_checked(command: list[str], *, repo: Path, cpu: bool = False,
                timeout: float | None = None, retries: int = 0) -> dict:
    print("[run] " + " ".join(command), flush=True)
    started = time.perf_counter()
    for attempt in range(retries + 1):
        try:
            # subprocess.run kills AND reaps a timed-out child before returning.
            subprocess.run(command, cwd=repo, env=cpu_environment() if cpu else None,
                           check=True, timeout=timeout)
            return {"wall_sec": time.perf_counter() - started, "attempts": attempt + 1}
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            if attempt == retries:
                raise
            print(f"[retry {attempt + 1}/{retries}] Reaped failed worker: {exc}", flush=True)


def resume_ribosome(*, repo: Path, pack: Path, report: Path, base: list[str], python: str,
                    part_size: int = 1024, worker_timeout: float = 240) -> None:
    controller_started = time.perf_counter()
    n_done = inspect_checkpoint(python, pack, report, repo)
    if n_done == len(STAGE_NAMES):
        return
    # Discard only uncommitted work from an earlier controller invocation.
    clear_interrupted_temporaries(pack)
    metadata = json.loads(report.read_text(encoding="utf-8"))
    counts = [int(metadata["n_half0"]), int(metadata["n_half1"])]
    runtime_path = report.with_name("closed_loop_runtime.json")
    runtime = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else {
        "first_stage": n_done + 1, "stages": [], "total_end_to_end_wall_sec": 0.0,
        "scope": "sequential resumed stages: worker startup, local SSD I/O, E+M, checkpoint transfer, FSC, and retries; excludes earlier stages, figure rendering and interrupted historical attempts",
    }
    base = base + ["--part-size", str(part_size)]
    for stage in range(n_done, len(STAGE_NAMES)):
        print(f"[GPU stage {stage + 1}/6] {STAGE_NAMES[stage]}", flush=True)
        started = time.perf_counter()
        worker_wall = 0.0
        attempts = 0
        for half in (0, 1):
            for part in range(math.ceil(counts[half] / part_size)):
                timing = run_checked(base + ["--worker-stage", str(stage), "--worker-half", str(half),
                                             "--worker-part", str(part)], repo=repo,
                                     timeout=worker_timeout, retries=2)
                worker_wall += timing["wall_sec"]
                attempts += timing["attempts"]
        committed = inspect_checkpoint(python, pack, report, repo)
        if committed != stage + 1:
            raise RuntimeError(f"Stage {stage} failed to commit exactly once: {committed}")
        clear_interrupted_temporaries(pack)
        elapsed = time.perf_counter() - started
        runtime["stages"].append({"stage": STAGE_NAMES[stage], "end_to_end_wall_sec": round(elapsed, 3),
                                  "worker_process_wall_sec": round(worker_wall, 3), "attempts": attempts,
                                  "part_size": part_size, "worker_timeout_sec": worker_timeout})
        runtime["total_end_to_end_wall_sec"] = round(sum(s["end_to_end_wall_sec"] for s in runtime["stages"]), 3)
        temporary = runtime_path.with_suffix(".json.new")
        temporary.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
        temporary.replace(runtime_path)
        inspect_checkpoint(python, pack, report, repo)

    # The sum of stage timers omits the first probe and inter-stage bookkeeping.
    # Record this invocation separately; a later resume may start after first_stage.
    runtime["controller_first_stage"] = n_done + 1
    runtime["controller_process_wall_sec"] = round(time.perf_counter() - controller_started, 3)
    runtime["controller_wall_scope"] = (
        "monotonic resume_ribosome invocation: before initial checkpoint probe through final report synchronization; "
        "includes inter-stage bookkeeping; excludes interpreter startup and final timing-record persistence"
    )
    temporary = runtime_path.with_suffix(".json.new")
    temporary.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    temporary.replace(runtime_path)
    synchronized_report = json.loads(report.read_text(encoding="utf-8"))
    synchronized_report.setdefault("part_b_closed_loop", {})["resume_controller_timing"] = runtime
    temporary = report.with_name(report.name + ".new")
    temporary.write_text(json.dumps(synchronized_report, indent=2), encoding="utf-8")
    temporary.replace(report)


def inspect_checkpoint(python: str, pack: Path, report: Path, repo: Path) -> int:
    result = subprocess.run(
        [python, "-B", "-c", CHECKPOINT_PROBE, str(pack / "_closed_loop_state.pt"),
         str(report), json.dumps(STAGE_NAMES)],
        cwd=repo, env=cpu_environment(), check=True, capture_output=True, text=True,
    )
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr, flush=True)
    payload = json.loads(result.stdout)
    n_done = payload["n_done"]
    if type(n_done) is not int or not 0 <= n_done <= len(STAGE_NAMES):
        raise ValueError(f"Invalid checkpoint stage count: {n_done!r}")
    print(f"[checkpoint] {n_done}/6 committed stages; report synchronized", flush=True)
    return n_done


def clear_interrupted_temporaries(pack: Path) -> None:
    """Discard incomplete work only; never remove the committed checkpoint."""
    root = pack.resolve(strict=True)
    for name in ("_part_h0_tmp.pt", "_part_h1_tmp.pt", "_half0_tmp.pt", "_closed_loop_state.pt.new"):
        candidate = root / name
        if candidate.is_symlink() or candidate.resolve().parent != root:
            raise ValueError(f"Refusing temporary outside the checkpoint directory: {candidate}")
        if candidate.exists():
            if not candidate.is_file():
                raise ValueError(f"Expected a temporary file, found: {candidate}")
            candidate.unlink()
            print(f"[resume] Removed incomplete {name}", flush=True)


def assert_no_active_benchmarks(proc: Path = Path("/proc")) -> None:
    """Refuse an early launch while a known benchmark GPU job or renderer is alive."""
    names = {
        "run_gpcr_10786_membrane.py",
        "run_empiar10028_closed_loop_v2.py", "render_v020_triad_figures.py",
    }
    for entry in proc.iterdir():
        if not entry.name.isdecimal() or int(entry.name) == os.getpid():
            continue
        try:
            argv = entry.joinpath("cmdline").read_bytes().decode("utf-8", errors="replace").split("\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        active = names.intersection(Path(arg).name for arg in argv if arg)
        if active:
            raise RuntimeError(
                f"Wait for the existing benchmark job and renderer to exit: PID {entry.name}, {sorted(active)}"
            )


@contextmanager
def pipeline_lock(pack: Path):
    # Linux-only, OS-released lock: an interrupted parent cannot strand a lock.
    import fcntl

    with (pack / "_remaining_v020_pipeline.lock").open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another remaining-v0.2.0 sequencer already holds this checkpoint") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def sync_versions(repo: Path) -> None:
    """Called only after all benchmark and renderer child processes have exited."""
    pattern = re.compile(r'(?m)^(__version__\s*=\s*)([\'"])[^\'"\r\n]+\2')
    replacements = []
    for relative in ("triton_cryoem/kernels.py",):
        path = repo / relative
        original = path.read_bytes().decode("utf-8")
        updated, count = pattern.subn(lambda match: match[1] + match[2] + "0.2.0" + match[2], original)
        if count == 0:
            continue  # Compatibility re-export modules need not own a version.
        if count != 1:
            raise ValueError(f"Expected exactly one __version__ assignment in {path}; found {count}")
        replacements.append((path, original, updated))
    # Preserve every other byte; the flat kernel implementation is not edited.
    for path, original, updated in replacements:
        if updated == original:
            continue
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".new", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(updated.encode("utf-8"))
            os.chmod(temporary, path.stat().st_mode)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f"[version] {path.relative_to(repo)} -> 0.2.0", flush=True)


def run_pipeline(*, repo: Path, data_root: Path, pack: Path, python: str, pytest: str) -> None:
    benchmark = repo / "benchmarks"
    ribosome_dir = data_root / "results_empiar10028_v020"
    ribosome_report = ribosome_dir / "report_empiar10028_v020.json"
    renderer = [python, "-B", "-u", str(benchmark / "plotting" / "render_v020_triad_figures.py")]

    # Fail before spending GPU work if the requested resume inputs are absent.
    for required in (pack / "_closed_loop_state.pt", ribosome_report,
                     data_root / "empiar10786_gpcr" / "report_gpcr_10786_v020.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Post-GPCR pipeline prerequisite missing: {required}")

    print("[1/3] Sequential GPU ribosome resume", flush=True)
    base = [
        python, "-B", "-u", str(benchmark / "cryoem" / "run_empiar10028_closed_loop_v2.py"),
        "--pack-dir", str(pack), "--meta-dir", str(data_root / "empiar10028_meta"),
        "--out-dir", str(ribosome_dir),
    ]
    resume_ribosome(repo=repo, pack=pack, report=ribosome_report, base=base, python=python)

    print("[2/3] CPU ribosome and GPCR figures", flush=True)
    run_checked(renderer + ["--target", "ribosome"], repo=repo, cpu=True)
    run_checked(renderer + ["--target", "gpcr"], repo=repo, cpu=True)
    for name in ("ribosome_10028_closed_loop", "gpcr_10786_membrane"):
        if not (repo / "figures/v020" / f"fig_v020_{name}.png").is_file():
            raise RuntimeError(f"Renderer did not produce the required figure: {name}")

    print("[3/3] Version sync, README update, and full GPU test suite", flush=True)
    sync_versions(repo)
    run_checked([python, "-B", str(benchmark / "plotting" / "update_readme_v020.py")], repo=repo, cpu=True)
    run_checked([pytest, "-q", "tests/"], repo=repo)
    print("[complete] v0.2.0 biological benchmarks, six committed ribosome stages, README tables, and tests", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack-dir", type=Path, help="Override compact pack/checkpoint directory")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("This GPU sequencer runs only inside WSL2 after the current GPCR task finishes")
    pack = args.pack_dir or (FAST_PACK if FAST_PACK.is_dir() else DATA_ROOT / "empiar10028_compact")
    if not pack.is_dir():
        parser.error(f"Compact pack directory does not exist: {pack}")
    with pipeline_lock(pack):
        assert_no_active_benchmarks()
        run_pipeline(repo=ROOT, data_root=DATA_ROOT, pack=pack, python=sys.executable,
                     pytest="/root/rocm_env/bin/pytest")


if __name__ == "__main__":
    main()
