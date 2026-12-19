"""Run the full suite in isolated processes or test kernels with the Triton CPU interpreter."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


# These modules import empiar10335_fused_refine at collection or during a test.
# The hook it installs cannot be removed. In particular, it rejects run_data.star
# even when an unrelated RELION test needs to create a synthetic file in tmp_path.
GUARDED = (
    "tests/test_fused_refine.py",
    "tests/test_phase2_noise.py",
    "tests/test_polar_symmetry.py",
    "tests/test_repro10335.py",
)


INTERPRETER = (
    "tests/test_estep_cone_cpu.py",
    "tests/test_estep_quadrant_cpu.py",
    "tests/test_estep_real_fft_cpu.py",
    "tests/test_mstep_factorized_cpu.py",
)


def run(root: Path, *, verbose=False, collect_only=False, interpreter_only=False) -> int:
    command = [sys.executable, "-B", "-m", "pytest"]
    if verbose:
        command.append("-v")
    if collect_only:
        command.append("--collect-only")

    if interpreter_only:
        # These tests require interpreter mode before the first Triton import.
        env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="",
                   HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                   ONEAPI_DEVICE_SELECTOR="*:cpu")
        return subprocess.run([*command, *INTERPRETER], cwd=root, env=env).returncode

    status = 0
    for label, targets in (
        ("General tests", ["tests", *(f"--ignore={path}" for path in GUARDED)]),
        ("Blind refinement tests", GUARDED),
    ):
        print(label, flush=True)
        code = subprocess.run([*command, *targets], cwd=root).returncode
        if code not in (0, 1):  # Interrupt, collection error or invalid configuration.
            return code
        status = max(status, code)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--interpreter-only", action="store_true",
                        help="Run only the CPU interpreter checks. Requires Triton.")
    args = parser.parse_args()
    sys.exit(run(Path(__file__).resolve().parents[2], **vars(args)))
