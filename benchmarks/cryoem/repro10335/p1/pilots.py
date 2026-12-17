"""Opt-in Phase 1 two-start policy for a predeclared D2 target.

Compare the weakest twofold-axis correlations of two *unconstrained*
volumes. This ranks the starts only. The existing symmetry screen and
new-band verification remain the only way to enable D2 in the fit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import torch

from . import early_d2 as ed

PAUSE = 480
OFFSET = 100


def seeds(primary):
    if type(primary) is not int or not 0 <= primary < 2**63 - OFFSET:
        raise ValueError("Supply a nonnegative primary seed with room for the second RNG stream")
    return primary, primary + OFFSET


def _read(folder, step):
    state = torch.load(Path(folder) / f"phase1_{step:03d}.pt", map_location="cpu",
                       weights_only=True)
    if state["step"] != step:
        raise ValueError("Mismatched pilot step")
    switched = state["switched_after"]
    if not ((state["symmetry"] == "C1" and switched == 0)
            or (step == PAUSE and state["symmetry"] == "D2" and switched == 420)):
        raise ValueError("Inconsistent Phase 1 symmetry history")
    v = state["V"]
    if (v.shape != (128, 128, 65) or v.dtype != torch.complex64
            or not torch.isfinite(v).all() or not v.abs().amax() > 0):
        raise ValueError("Expected a finite, nonzero 128-box Fourier volume")
    return v, switched


def _score(volume, step):
    radius = 18 if step == PAUSE else 16
    # Match the detector's precision before windowing and recentering. A
    # few ulps in the FFT can otherwise send the axis search to a different
    # local optimum, changing the winner on another CPU backend.
    prepared = ed.prep(volume.to(torch.complex128), radius)
    report = ed.detect(*prepared, step, radius, True, stable_axis_ties=True)
    score = float(ed.d2(report)["score"])
    if not math.isfinite(score) or abs(score) > 1.00001:
        raise ValueError("Invalid weakest-axis correlation")
    return score


def select(first, second):
    """Return the winning index, common C1 step and scores in input order.

    The snapshot at 480 precedes verification at 480. Either run might have
    switched at 420. In that event use the common C1 snapshots from 360.
    """
    if Path(first).resolve() == Path(second).resolve():
        raise ValueError("Expected two distinct pilot directories")
    paths = (first, second)
    step = PAUSE
    maps = [_read(path, step) for path in paths]
    if any(switched for _, switched in maps):
        step = ed.POLICY["screen"]
        maps = [_read(path, step) for path in paths]
    scores = [_score(v, step) for v, _ in maps]
    return int(scores[1] > scores[0]), step, scores


def fit_pair(output, primary, start):
    """Run two sequential pilots on one device and finish only the winner.

    start(folder, seed) yields the completed step number once, keeping all
    optimizer state and random streams local to its own suspended iterator.
    The decision goes to disk before a fit can proceed beyond the pause.
    """
    pair = seeds(primary)
    paths = [output / f"seed_{s}" for s in pair]
    chosen = output / "selection.json"
    if chosen.exists() or any(p.exists() for p in paths):
        raise FileExistsError("Use a fresh directory for a pilot pair")
    t0 = time.perf_counter()
    runs = []
    try:
        for path, seed in zip(paths, pair):
            run = start(path, seed)
            runs.append(run)
            if next(run, None) != PAUSE:
                raise RuntimeError(f"Pilot failed to pause at step {PAUSE}")
        winner, step, scores = select(*paths)
        decision = dict(seeds=pair, pause=PAUSE, step=step, scores=scores,
                        winner=pair[winner], directory=paths[winner].name,
                        score_prep_dtype="complex128",
                        pilot_seconds=time.perf_counter()-t0)
        tmp = chosen.with_suffix(".writing")
        tmp.write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n", encoding="utf8")
        tmp.replace(chosen)
        runs[1-winner].close()
        for _ in runs[winner]:
            raise RuntimeError("Unexpected second pause")
        return paths[winner]
    finally:
        for run in runs:
            run.close()
