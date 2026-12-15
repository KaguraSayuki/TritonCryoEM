"""Refine the D2 result with four rounds of local EM and final defocus fitting."""

import argparse
import json
import os
from pathlib import Path
import sys

from . import guard_evaluation, paths


def check_inputs(root):
    folders = paths(root)
    p2 = folders["p2"]
    jitter = folders["prepare"] / "jittered"
    for file in (
        p2 / "state.pt",
        p2 / "global_5_half1.pt",
        p2 / "global_5_half2.pt",
        root / "blind" / "half_ids.npy",
        jitter / "spectra.npy",
        jitter / "ctf.npy",
        jitter / "math_v3" / "noise_regression.npy",
        jitter / "math_v3" / "signal_prior_regression.npy",
    ):
        if not file.is_file():
            raise FileNotFoundError(file)
    info = json.loads((p2 / "metrics.json").read_text(encoding="utf-8-sig"))
    prov = json.loads((p2 / "provenance.json").read_text(encoding="utf-8-sig"))
    if not (
        info["complete"]
        and info["symmetry"] == "D2"
        and info["peak_rounds"] == [1, 2, 3, 4]
        and info["inherit_phase1_symmetry"]
        and info["fundamental_domain"]
        and info["noise_control"]
        and not prov["phase1_used_oracle_shifts"]
        and Path(prov["particle_input"]) == jitter
        and Path(prov["half_ids"]) == root / "blind" / "half_ids.npy"
    ):
        raise ValueError("Phase 2 must be the completed D2 round-4 selection run in this workspace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--check-only", action="store_true", help="Validate input paths and Phase 2 metadata"
    )
    args = parser.parse_args()
    root = args.data.expanduser().resolve()
    check_inputs(root)
    if args.check_only:
        print("Phase 2 D2 inputs found")
        return
    if not __debug__:
        parser.error("Run without -O to keep the numerical checks enabled")
    os.environ["TRITON_CRYOEM_DATA"] = str(root)
    from . import _local as worker

    if worker.out != paths(root)["p3"]:
        raise RuntimeError("Launch Phase 3 in a fresh process with python -m")
    sys.addaudithook(guard_evaluation)
    worker.out.mkdir(parents=True, exist_ok=False)
    try:
        worker.run()
    except BaseException as exc:
        worker.report(stage="failed", error=f"{type(exc).__name__} {str(exc)[:140]}")
        raise


if __name__ == "__main__":
    main()
