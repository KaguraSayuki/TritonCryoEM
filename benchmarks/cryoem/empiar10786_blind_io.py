"""Isolate acquisition fields from the unaligned EMPIAR-10786 compact cache.

Run prepare() in a separate interpreter. Reconstruction opens only the sanitized
bundle and read-only quantized spectra and scales. Deterministic half assignment
and in-half row order are preserved throughout.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


_BUNDLE = "blind_gpcr_inputs.pt"
_RECORD = "blind_gpcr_provenance.json"
_D0 = 320
_H0 = _D0 // 2 + 1
_R_MAX = 159
_APIX = 0.835
_TOTAL = 59_926
_TIERS = (0, 24, 40, 62, 94, 124, 159)
_BAND_CAPS = (62, 94, 159)


def _load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _coordinates(cache: Path) -> dict:
    src = _load(cache / "coord_table.pt")
    keys = (
        "D0", "H0", "r_max", "rows", "cols", "kx", "ky", "rsq", "shell_r",
        "beta", "flat_rfft_idx", "prefix_counts", "band_splits",
    )
    tbl = {key: src[key] for key in keys}
    if (int(tbl["D0"]), int(tbl["H0"]), int(tbl["r_max"])) != (_D0, _H0, _R_MAX):
        raise ValueError("Unexpected compact EMPIAR-10786 grid dimensions")
    prefix = {int(k): int(v) for k, v in tbl["prefix_counts"].items()}
    if tuple(sorted(prefix)) != _TIERS:
        raise ValueError(f"Unexpected EMPIAR-10786 tier caps: {sorted(prefix)}")
    expected_splits = [0, prefix[62], prefix[94], prefix[159]]
    if list(tbl["band_splits"]) != expected_splits:
        raise ValueError("Unexpected EMPIAR-10786 band splits")
    x, y = (tbl[key].numpy().astype(np.int64) for key in ("kx", "ky"))
    sq = x * x + y * y
    idx = (y % _D0) * _H0 + x
    if (
        x.shape != (expected_splits[-1],)
        or y.shape != x.shape
        or np.any((x < 0) | ((x == 0) & (y < 0)) | (sq > _R_MAX ** 2))
        or np.unique(idx).size != len(x)
    ):
        raise ValueError("Missing, duplicated or noncanonical half-spectrum coordinates")
    for key, expected in (
        ("rsq", sq),
        ("shell_r", np.rint(np.sqrt(sq))),
        ("beta", np.where(sq == 0, 1, 2)),
        ("flat_rfft_idx", idx),
        ("rows", y % _D0),
        ("cols", x),
    ):
        if not np.array_equal(tbl[key].numpy(), expected):
            raise ValueError(f"Inconsistent compact coordinate field {key}")
    for radius, n in prefix.items():
        if np.any(sq[:n] > radius ** 2) or np.any(sq[n:] <= radius ** 2):
            raise ValueError(f"Incorrect disk prefix at radius {radius}")
    tbl["prefix_counts"] = prefix
    return tbl


def _scales(cache: Path, half: int, alloc: int, n: int, lengths: list[int], sel: np.ndarray | None = None) -> np.ndarray:
    prefix = f"half{half}_"
    path = cache / (prefix + "scales.f32")
    if path.stat().st_size != alloc * 3 * 4:
        raise ValueError(f"Incorrect size of {path.name}")
    for j, length in enumerate(lengths):
        slab = cache / (prefix + f"band{j}.i16")
        if slab.stat().st_size != alloc * length * 2 * 2:
            raise ValueError(f"Incorrect size of {slab.name}")
    mm = np.memmap(path, mode="r", dtype=np.float32, shape=(alloc, 3))
    scales = mm[sel].copy() if sel is not None else mm[:n].copy()
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError(f"Missing or invalid scales in half {half}")
    return np.asarray(scales)


def prepare(cache: Path, out: Path, *, pilot: bool = False) -> dict:
    """Export N, CTF and source row IDs without reading any pose or shift fields."""
    cache, out = Path(cache), Path(out)
    if cache.resolve() == out.resolve():
        raise ValueError("Use a separate directory for sanitized inputs")
    summary_file = cache / ("pilot_summary.json" if pilot else "summary.json")
    info = json.loads(summary_file.read_text(encoding="utf-8"))
    summary = {
        k: info[k]
        for k in ("n_half0", "n_half1", "n_total", "max_per_half_alloc", "band_lengths", "prefix_counts")
    }
    summary["pilot"] = bool(pilot)
    alloc = int(summary["max_per_half_alloc"])
    counts = [int(summary[f"n_half{h}"]) for h in (0, 1)]
    tbl = _coordinates(cache)
    if (
        (not pilot and (sum(counts) != _TOTAL or int(summary["n_total"]) != _TOTAL))
        or (pilot and sum(counts) != int(summary["n_total"]))
        or not all(0 < n <= alloc for n in counts)
        or list(summary["band_lengths"]) != np.diff(tbl["band_splits"]).tolist()
        or {int(k): int(v) for k, v in summary["prefix_counts"].items()} != tbl["prefix_counts"]
    ):
        raise ValueError("Incomplete or incompatible EMPIAR-10786 cache")
    halves = []
    for h, n in enumerate(counts):
        meta = _load(cache / f"half{h}_meta.pt")
        if set(meta.keys()) != {"N", "CTF", "row_ids"}:
            raise ValueError(f"Unexpected metadata keys in half {h}: {sorted(meta.keys())}")
        ctf, rows = meta["CTF"], meta["row_ids"]
        sel_arr = np.asarray(info[f"populated_half{h}"], dtype=np.int64) if pilot else None
        if sel_arr is not None:
            if len(sel_arr) != n:
                raise ValueError(f"Pilot index length mismatch in half {h}")
            sel_t = torch.from_numpy(sel_arr)
            ctf = ctf.index_select(0, sel_t)
            rows = rows.index_select(0, sel_t)
        elif int(meta["N"]) != n:
            raise ValueError(f"Invalid metadata count for half {h}")
        if (
            ctf.shape != (n, 9)
            or rows.shape != (n,)
            or ctf.dtype != torch.float32
            or rows.dtype != torch.int64
            or not torch.isfinite(ctf).all()
            or not torch.allclose(ctf[:, 6], torch.full((n,), _APIX), rtol=0, atol=1e-4)
            or (rows < 0).any()
        ):
            raise ValueError(f"Invalid acquisition metadata for half {h}")
        entry = {"N": n, "CTF": ctf.clone(), "row_ids": rows.clone()}
        if sel_arr is not None:
            entry["cache_indices"] = torch.from_numpy(sel_arr.copy())
        halves.append(entry)
        del meta, ctf, rows
        _scales(cache, h, alloc, n, summary["band_lengths"], sel=sel_arr)
    if np.unique(np.concatenate([half["row_ids"].numpy() for half in halves])).size != sum(counts):
        raise ValueError("Duplicate particle IDs within or across halves")
    out.mkdir(parents=True, exist_ok=True)
    bundle = out / _BUNDLE
    tmp = bundle.with_suffix(".pt.tmp")
    torch.save({"summary": summary, "tbl": tbl, "halves": halves}, tmp)
    tmp.replace(bundle)
    record = dict(
        dataset="EMPIAR-10786",
        pilot=bool(pilot),
        cache=str(cache.resolve()),
        particles=sum(counts),
        counts=counts,
        metadata_whitelist=["N", "CTF", "row_ids"] + (["cache_indices"] if pilot else []),
        half_assignment="Deterministic even/odd 0-based rows",
        spectra="Unaligned rfft2(fftshift(-image)), int16 complex 3-band with per-row scales",
        bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),
    )
    (out / _RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


class Stream:
    """CompactHalfStreamer interface restricted to prepared GPCR acquisition data."""

    def __init__(self, cache: Path, out: Path, h: int, *, subset_n: int | None = None):
        if h not in (0, 1):
            raise ValueError("Expected half 0 or 1")
        self.pack_dir, self.half_id = Path(cache), int(h)
        record = json.loads((Path(out) / _RECORD).read_text(encoding="utf-8"))
        bundle = Path(out) / _BUNDLE
        if (
            Path(record["cache"]) != self.pack_dir.resolve()
            or hashlib.sha256(bundle.read_bytes()).hexdigest() != record["bundle_sha256"]
        ):
            raise ValueError("Compact cache path or sanitized inputs changed")
        data = _load(bundle)
        self.tbl, self.summary, self.meta = data["tbl"], data["summary"], data["halves"][h]
        allowed = {"N", "CTF", "row_ids", "cache_indices"}
        if not set(self.meta).issubset(allowed) or not {"N", "CTF", "row_ids"}.issubset(self.meta):
            raise ValueError("Unexpected fields in prepared metadata")
        full_n = int(self.meta["N"])
        self.max_alloc = int(self.summary["max_per_half_alloc"])
        self.b0, self.b1, self.b2, self.b3 = self.tbl["band_splits"]
        self.band_lens = list(self.summary["band_lengths"])
        self.len0, self.len1, self.len2 = self.band_lens
        self.prefix_counts = {int(k): int(v) for k, v in self.tbl["prefix_counts"].items()}
        base_sel = self.meta["cache_indices"].numpy() if "cache_indices" in self.meta else None
        full_scales = _scales(self.pack_dir, h, self.max_alloc, full_n, self.band_lens, sel=base_sel)

        if subset_n is not None and 0 < subset_n < full_n:
            sel = np.linspace(0, full_n - 1, subset_n, dtype=np.int64)
            self._sel: np.ndarray | None = base_sel[sel] if base_sel is not None else sel
            self.N = int(len(sel))
            self.ctf = self.meta["CTF"][sel].clone()
            self.row_ids = self.meta["row_ids"][sel].clone()
            self.scales = full_scales[sel].copy()
        else:
            self._sel = base_sel
            self.N = full_n
            self.ctf = self.meta["CTF"]
            self.row_ids = self.meta["row_ids"]
            self.scales = full_scales

        self.p_band = [self.pack_dir / f"half{h}_band{j}.i16" for j in range(3)]
        self._bands = [
            np.memmap(path, mode="r", dtype=np.int16, shape=(self.max_alloc, length, 2))
            for path, length in zip(self.p_band, self.band_lens)
        ]

    def count_for_radius(self, r_cut: int) -> int:
        for cap in sorted(self.prefix_counts):
            if r_cut <= cap:
                return self.prefix_counts[cap]
        return self.b3

    def read_compact_batch(self, i0: int, i1: int, k_needed: int, device) -> torch.Tensor:
        if not (0 <= i0 <= i1 <= self.N and 0 <= k_needed <= self.b3):
            raise ValueError("Compact batch outside allocated particle or frequency range")
        if not k_needed:
            return torch.empty((i1 - i0, 0), dtype=torch.complex64, device=device)
        scales = torch.from_numpy(self.scales[i0:i1]).to(device)
        idx = slice(i0, i1) if self._sel is None else self._sel[i0:i1]
        parts = []
        rem = k_needed
        for j, slab in enumerate(self._bands):
            take = min(rem, self.band_lens[j])
            q = torch.from_numpy(np.array(slab[idx, :take], copy=True, order="C")).to(device).float()
            parts.append(torch.view_as_complex(q.mul_(scales[:, j, None, None])))
            rem -= take
            if rem == 0:
                break
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def dense128(st: Stream, device, progress=None) -> torch.Tensor:
    """Unscaled rFFT grid through r=62 (128x65 complex64, exact D=128 box)."""
    k = st.count_for_radius(62)
    x, y = st.tbl["kx"][:k].long(), st.tbl["ky"][:k].long()
    idx = ((y % 128) * 65 + x).to(device)
    pos = torch.where((x == 0) & (y > 0))[0]
    neg_idx = (((-y[pos]) % 128) * 65).to(device)
    pos = pos.to(device)
    dense = torch.zeros((st.N, 128, 65), dtype=torch.complex64, device=device)
    for i0 in range(0, st.N, 512):
        i1 = min(st.N, i0 + 512)
        batch = st.read_compact_batch(i0, i1, k, device)
        flat = dense[i0:i1].flatten(1)
        flat.index_copy_(1, idx, batch)
        flat.index_copy_(1, neg_idx, batch.index_select(1, pos).conj_physical())
        flat[:, 0] = 0
        if progress is not None:
            progress(i1, st.N)
    return dense
