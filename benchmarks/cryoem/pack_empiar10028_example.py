"""Pack the v0.2.3 Pf80S example from local, full-size EMPIAR-10028 stacks.

See docs/EMPIAR_10028.md. The TSV records runs of equal CTF in cache order.
Each of its last two fields lists zero-based STAR row IDs for one half.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mrcfile
import numpy as np
import torch

from benchmarks.cryoem.build_empiar10028_compact_ext4 import (
    build_radial_morton_table,
    quantize_band_int16,
)
from triton_cryoem.relion_bridge import read_star

SELECTION = Path(__file__).with_name("empiar10028_example.tsv")
SELECTION_SHA256 = "bfd6a7dcc3d67469cdd61abce88f1897cdbd13c38694ce504dd65f36bf5a1a15"
COUNTS = (46705, 46691)
STAR_ROWS = 105247
ALLOC = 47000


def selection():
    text = SELECTION.read_text(encoding="ascii")  # Normalize Git's CRLF on Windows.
    if hashlib.sha256(text.encode("ascii")).hexdigest() != SELECTION_SHA256:
        raise ValueError(f"Unexpected benchmark selection in {SELECTION}")
    groups = csv.reader(text.splitlines(), delimiter="\t")
    next(groups)
    result = []
    for *params, left, right in groups:
        rows = tuple(np.array(ids.split(","), dtype=np.int64) for ids in (left, right))
        result.append((np.array(params, dtype=np.float32), rows))
    ids = [np.concatenate([rows[h] for _, rows in result]) for h in (0, 1)]
    if tuple(map(len, ids)) != COUNTS or np.unique(np.concatenate(ids)).size != sum(COUNTS):
        raise ValueError("Incorrect half sizes or repeated particle IDs")
    return result


def stack_plan(data: Path, groups):
    star = data / "Particles" / "shiny_2sets.star"
    loops = [loop for block in read_star(star) for loop in block.loops
             if "_rlnImageName" in loop.columns]
    if len(loops) != 1 or len(loops[0].rows) != STAR_ROWS:
        raise ValueError(f"Expected the original 105,247-row image loop in {star}")
    names = [r["_rlnImageName"] for r in loops[0].rows]
    plan = []
    seen = set()
    for ctf, rows in groups:
        stacks, slices = set(), []
        for half in rows:
            indices = []
            for row in half:
                number, name = names[row].split("@", 1)
                index = int(number) - 1
                rel = Path(name)
                if rel.anchor or ".." in rel.parts or rel.parts[:1] != ("Particles",):
                    raise ValueError(f"Expected a relative Particles/ path at row {row}")
                if index < 0 or (rel, index) in seen:
                    raise ValueError(f"Invalid or duplicate image at row {row}")
                seen.add((rel, index))
                stacks.add(rel)
                indices.append(index)
            slices.append(indices)
        if len(stacks) != 1:
            raise ValueError("CTF group spans stacks. Check the original STAR row order.")
        path = data / stacks.pop()
        if not path.is_file():
            raise FileNotFoundError(path)
        plan.append((path, slices, ctf, rows))
    return plan


def pack(plan, cache: Path, device="cuda"):
    table = build_radial_morton_table()
    idx = torch.as_tensor(table["flat_rfft_idx"], device=device, dtype=torch.long)
    borders = table["band_splits"]
    sizes = np.diff(borders).tolist()
    cache.mkdir(parents=True, exist_ok=False)
    torch.save({k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
                for k, v in table.items()}, cache / "coord_table.pt")
    bands = [[np.memmap(cache / f"half{h}_band{j}.i16", mode="w+", dtype=np.int16,
                        shape=(ALLOC, width, 2)) for j, width in enumerate(sizes)] for h in (0, 1)]
    scales = np.zeros((2, ALLOC, 3), dtype=np.float32)
    meta = [{"N": n, "row_ids": torch.empty(n, dtype=torch.int64),
             "CTF": torch.empty(n, 9, dtype=torch.float32)} for n in COUNTS]
    cursor = [0, 0]
    for i, (path, slices, ctf, rows) in enumerate(plan, 1):
        with mrcfile.mmap(path, mode="r", permissive=False) as stack:
            images = stack.data
            if images.ndim != 3 or images.shape[1:] != (360, 360):
                raise ValueError(f"Expected native 360 x 360 particles in {path}")
            for h, indices in enumerate(slices):
                data = np.ascontiguousarray(images[indices], dtype=np.float32)
                if not np.isfinite(data).all() or np.abs(data).max() >= 1e4:
                    raise ValueError(f"Invalid particle data in {path}")
                pixels = -torch.from_numpy(data).to(device)
                fourier = torch.fft.rfft2(torch.fft.fftshift(pixels, dim=(-2, -1)))
                disk = fourier.flatten(1).index_select(1, idx)
                target = slice(cursor[h], cursor[h] + len(indices))
                for j, (lo, hi) in enumerate(zip(borders, borders[1:])):
                    quantized, scale = quantize_band_int16(disk[:, lo:hi])
                    bands[h][j][target] = quantized
                    scales[h, target, j] = scale
                meta[h]["row_ids"][target] = torch.from_numpy(rows[h])
                meta[h]["CTF"][target] = torch.from_numpy(ctf)
                cursor[h] = target.stop
        if i % 100 == 0:
            print(f"Packed {i}/{len(plan)} groups", flush=True)
    if tuple(cursor) != COUNTS:
        raise ValueError(f"Incomplete cache, found {cursor}")
    for h in (0, 1):
        for band in bands[h]:
            band.flush()
        scales[h].tofile(cache / f"half{h}_scales.f32")
        torch.save(meta[h], cache / f"half{h}_meta.pt")
    summary = dict(n_half0=cursor[0], n_half1=cursor[1], n_total=sum(cursor),
                   max_per_half_alloc=ALLOC, band_lengths=sizes,
                   prefix_counts=table["prefix_counts"], selection_sha256=SELECTION_SHA256)
    (cache / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Packed {sum(cursor):,} images in {cache}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing Particles/")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="Check selection and stack paths")
    mode.add_argument("--cache", type=Path, help="New directory for the compact cache")
    args = parser.parse_args()
    plan = stack_plan(args.data, selection())
    print(f"Found {len(plan)} groups, {COUNTS[0]} + {COUNTS[1]} particles", flush=True)
    if not args.check_only:
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("ROCm device unavailable")
        pack(plan, args.cache)


if __name__ == "__main__":
    main()
