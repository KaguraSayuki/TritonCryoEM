"""Reproduce the streptavidin translation challenge from EMPIAR-10335.

Stages run in separate processes to isolate data access and GPU allocations.
"""
import os
from pathlib import Path

JITTER = "inputs"
P1 = "phase1"
P2 = "phase2"
P3 = "phase3"


def guard_evaluation(event, args):
    """Keep calibration, labels and the reference model out of the three fit workers."""
    if event not in ("open", "os.listdir", "os.scandir") or not args:
        return
    if isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.realpath(os.fsdecode(args[0])).replace("\\", "/").lower() + "/"
        if any(part in path for part in ("/evaluation/", "/calibrated/", "/oracle_ground_truth/",
                                          "/run_data.star/", "/6j6k.pdb/")):
            raise PermissionError("Reconstruction cannot open calibration data, labels or the model")


def paths(root: Path) -> dict[str, Path]:
    return {
        "prepare": root / JITTER,
        "p1": root / P1,
        "p2": root / P2,
        "p3": root / P3,
        "post": root / P3 / "postprocess",
    }
