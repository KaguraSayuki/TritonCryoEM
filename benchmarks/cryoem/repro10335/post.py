"""Compare native and oversampled maps with the same pre-refinement mask."""

import argparse
import json
import os
from pathlib import Path

import mrcfile
import numpy as np
from scipy import fft
import torch

from . import paths
from .robust import D, PIXEL, envelope, estimate


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_map(path, array):
    with mrcfile.new(path, overwrite=False) as target:
        target.set_data(np.asarray(array, dtype=np.float32))
        target.voxel_size = PIXEL
        target.update_header_stats()


def real_pair(volumes):
    maps = np.stack([fft.fftshift(fft.irfftn(v.numpy(), axes=(0, 1, 2))) for v in volumes])
    if maps.shape != (2, D, D, D) or not np.isfinite(maps).all():
        raise ValueError("Expected two finite 128³ maps")
    return maps


def shift_errors(shifts, offsets):
    if shifts.shape != offsets.shape or shifts.ndim != 2 or shifts.shape[1] != 2:
        raise ValueError("Expected matching (dy, dx) offsets")
    e = np.linalg.norm(shifts - offsets, axis=1)
    if not np.isfinite(e).all():
        raise ValueError("Invalid shift estimates")
    return dict(
        median_px=float(np.median(e)),
        p90_px=float(np.percentile(e, 90)),
        rmse_px=float(np.sqrt(np.mean(e**2))),
        above_4px=int((e > 4).sum()),
    )


def check_inputs(dirs):
    p2, p3 = dirs["p2"], dirs["p3"]
    for folder in (p2, p3):
        if not read_json(folder / "metrics.json")["complete"]:
            raise ValueError(f"Incomplete experiment in {folder}")
        if not (folder / "state.pt").is_file():
            raise FileNotFoundError(folder / "state.pt")
    for i in range(1, 5):
        for h in (1, 2):
            file = p3 / f"local_{i}_half{h}.pt"
            if not file.is_file():
                raise FileNotFoundError(file)


def curves(pairs, masks, out):
    from benchmarks.cryoem.empiar10335_fused_refine import gold_standard_fsc
    from benchmarks.cryoem.run_empiar10335_fused_blind import jsave
    from triton_cryoem.blind_diagnostics import first_fsc_crossing

    reports = {}
    for name, mask in masks.items():
        reports[name] = {}
        for t in ("0", "5", "4", "1", "2", "3") if name == "fixed" else ("0", "5", "4"):
            row = gold_standard_fsc(*pairs[t], mask=mask, replicates=8)
            row["independence"] = (
                "Calibrated 4 px challenge. Shared 6 A Phase 1 seed and shift estimates. "
                "Disjoint particles during Phases 2 and 3."
            )
            row["masked143"] = first_fsc_crossing(row["masked"], 0.143, PIXEL)
            reports[name][t] = row
        print(f"Finished the {name} mask", flush=True)
    jsave(out / "j3_fsc.json", reports)
    return reports["fixed"]


def run(root):
    from benchmarks.cryoem.empiar10335_fused_refine import _soft_fsc_mask
    from benchmarks.cryoem.run_empiar10335_fused_blind import jsave

    dirs = paths(root)
    p2, p3, out = dirs["p2"], dirs["p3"], dirs["post"]

    def load(path):
        # These local stage snapshots also contain NumPy arrays and nested statistics.
        # Use only workspaces produced by this experiment on a trusted machine.
        return torch.load(path, map_location="cpu", weights_only=False)

    start, end = load(p2 / "state.pt"), load(p3 / "state.pt")
    split = np.load(root / "blind/half_ids.npy", allow_pickle=False)
    if (
        start["completed_passes"] != 6
        or end["completed_iterations"] != 4
        or start["symmetry"] != "D2"
        or end["symmetry"] != "D2"
        or not np.array_equal(split, end["half"])
        or np.bincount(split).tolist() != [5701, 5701]
    ):
        raise ValueError("Inconsistent Phase 2/3 checkpoints")
    pairs = {"0": real_pair(start["V"]), "5": np.stack(end["final"])}
    shifts = {"p2": start["S"].numpy()}
    for i in range(1, 5):
        halves = [load(p3 / f"local_{i}_half{h}.pt") for h in (1, 2)]
        pairs[str(i)] = real_pair([half["V"] for half in halves])
        s = np.empty_like(shifts["p2"])
        for h, half in enumerate(halves):
            ids = np.flatnonzero(split == h)
            if not np.array_equal(half["ids"], ids) or not half["done"]:
                raise ValueError("Unexpected half-set order")
            s[ids] = half["S"].numpy()
        shifts[f"local_{i}"] = s
    if not np.array_equal(shifts["local_4"], end["S"]):
        raise ValueError("The final shift estimates do not match the saved local halves")

    out.mkdir(exist_ok=False)
    pre, native, padded = (pairs[key].mean(0) for key in ("0", "4", "5"))
    fixed, updated = envelope(pre), envelope(padded)
    maps = {
        "fixed_mask": fixed,
        "post_mask": updated,
        "phase2_fixed_masked": pre * fixed,
        "native_masked": native * fixed,
        "phase3_post_masked": padded * updated,
        "phase3_fixed_masked": padded * fixed,
    }
    for name, array in maps.items():
        write_map(out / f"j3_{name}.mrc", array)
    original = _soft_fsc_mask(*pairs["0"], PIXEL)
    ref = curves(pairs, {"fixed": fixed, "p3mask": updated, "defaultP2": original}, out)
    robust = estimate(pairs, fixed, ref)
    jsave(out / "j3_robust.json", robust)

    # Labels are first opened here, after the maps and all FSC estimates are fixed.
    labels = np.load(dirs["prepare"] / "evaluation/jitter_yx_px.npy", allow_pickle=False)
    initial = np.load(dirs["p1"] / "shift_mean_600.npy", allow_pickle=False)
    residuals = {k: shift_errors(v, labels) for k, v in {"p1": initial, **shifts}.items()}
    p1_time = read_json(dirs["p1"] / "trajectory.json")[-1]["seconds"]
    seconds = dict(
        p1=p1_time,
        p2=read_json(p2 / "metrics.json")["seconds"],
        p3=read_json(p3 / "metrics.json")["seconds"],
    )
    estimates = {
        name: robust["rows"][key]["estimate"]
        for name, key in (("phase2", "0"), ("native", "4"), ("padded", "5"))
    }
    jsave(
        out / "summary.json",
        dict(
            complete=True,
            particles=len(split),
            symmetry="D2",
            pixel_A=PIXEL,
            corrected_fsc0143_A=estimates,
            native_MC95_A=robust["rows"]["4"]["MC95"],
            phase_seconds=seconds,
            phase_sum_seconds=sum(seconds.values()),
            shift_errors=residuals,
            interpretation="Fixed pre-refinement mask. Null means no supported crossing in shells 43–58. "
            "MC95 covers phase-randomization Monte Carlo error only.",
        ),
    )
    print("Corrected half-map FSC 0.143 (A)", estimates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--check-only", action="store_true", help="Check input metadata and checkpoint paths"
    )
    args = parser.parse_args()
    root = args.data.expanduser().resolve()
    dirs = paths(root)
    check_inputs(dirs)
    if args.check_only:
        print("Phase 3 inputs found")
        return
    if dirs["post"].exists():
        raise FileExistsError(dirs["post"])
    os.environ["TRITON_CRYOEM_DATA"] = str(root)
    run(root)


if __name__ == "__main__":
    main()
