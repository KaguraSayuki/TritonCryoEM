"""Isolate acquisition fields from the unaligned EMPIAR-10028 compact cache.

Run prepare() in a separate process. Reconstruction only opens the sanitized
bundle and read-only quantized spectra and scales. The two stored half sets
and their in-half row order are preserved throughout.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


_BUNDLE = "blind_80s_inputs.pt"
_RECORD = "blind_80s_provenance.json"
_TOTAL = 93_396
_PREFIX = {0: 1, 17: 451, 40: 2513, 62: 6031, 94: 13865,
           124: 24151, 148: 34389, 179: 50311}
_SPLITS = [0, 6031, 13865, 50311]


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _coordinates(cache):
    src = _load(cache / "coord_table.pt")
    keys = ("D0", "H0", "r_max", "rows", "cols", "kx", "ky", "rsq", "shell_r",
            "beta", "flat_rfft_idx", "prefix_counts", "band_splits")
    tbl = {key: src[key] for key in keys}
    if (tbl["D0"], tbl["H0"], tbl["r_max"]) != (360, 181, 179) or (
        list(tbl["band_splits"]) != _SPLITS or tbl["prefix_counts"] != _PREFIX
    ):
        raise ValueError("Unexpected compact EMPIAR-10028 grid")
    x, y = (tbl[key].numpy().astype(np.int64) for key in ("kx", "ky"))
    sq = x*x + y*y
    idx = (y % 360) * 181 + x
    if (x.shape != (_SPLITS[-1],) or y.shape != x.shape
            or np.any((x < 0) | ((x == 0) & (y < 0)) | (sq > 179**2))
            or np.unique(idx).size != len(x)):
        raise ValueError("Missing, duplicated or noncanonical half-spectrum coordinates")
    for key, expected in (("rsq", sq), ("shell_r", np.rint(np.sqrt(sq))),
                          ("beta", np.where(sq == 0, 1, 2)), ("flat_rfft_idx", idx),
                          ("rows", y % 360), ("cols", x)):
        if not np.array_equal(tbl[key].numpy(), expected):
            raise ValueError(f"Inconsistent compact coordinate field {key}")
    for radius, n in _PREFIX.items():
        if np.any(sq[:n] > radius**2) or np.any(sq[n:] <= radius**2):
            raise ValueError(f"Incorrect disk prefix at radius {radius}")
    return tbl


def _scales(cache, half, alloc, n, lengths):
    prefix = f"half{half}_"
    path = cache / (prefix + "scales.f32")
    if path.stat().st_size != alloc * 3 * 4:
        raise ValueError(f"Incorrect size of {path.name}")
    for j, length in enumerate(lengths):
        slab = cache / (prefix + f"band{j}.i16")
        if slab.stat().st_size != alloc * length * 2 * 2:
            raise ValueError(f"Incorrect size of {slab.name}")
    scales = np.memmap(path, mode="r", dtype=np.float32, shape=(alloc, 3))[:n].copy()
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError(f"Missing or invalid scales in half {half}")
    return np.asarray(scales)


def prepare(cache: Path, out: Path) -> dict:
    """Export N, CTF and source row IDs without indexing pose or shift tensors."""
    cache, out = Path(cache), Path(out)
    if cache.resolve() == out.resolve():
        raise ValueError("Use a separate directory for sanitized inputs")
    info = json.loads((cache / "summary.json").read_text(encoding="utf-8"))
    summary = {k: info[k] for k in ("n_half0", "n_half1", "n_total", "max_per_half_alloc",
                                   "band_lengths", "prefix_counts")}
    alloc = int(summary["max_per_half_alloc"])
    counts = [int(summary[f"n_half{h}"]) for h in (0, 1)]
    if (sum(counts) != _TOTAL or summary["n_total"] != _TOTAL
            or not all(0 < n <= alloc for n in counts)
            or summary["band_lengths"] != np.diff(_SPLITS).tolist()
            or {int(k): v for k, v in summary["prefix_counts"].items()} != _PREFIX):
        raise ValueError("Incomplete or incompatible EMPIAR-10028 cache")
    tbl = _coordinates(cache)
    halves = []
    for h, n in enumerate(counts):
        # mmap opens the original container lazily. Clone only allowed tensors,
        # ensuring no shared storage from a metadata container is serialized.
        meta = _load(cache / f"half{h}_meta.pt")
        ctf, rows = meta["CTF"], meta["row_ids"]
        if (int(meta["N"]) != n or ctf.shape != (n, 9) or rows.shape != (n,)
                or ctf.dtype != torch.float32 or rows.dtype != torch.int64
                or not torch.isfinite(ctf).all() or not torch.allclose(
                    ctf[:, 6], torch.full((n,), 1.34), rtol=0, atol=1e-5)
                or (rows < 0).any()):
            raise ValueError(f"Invalid acquisition metadata for half {h}")
        halves.append({"N": n, "CTF": ctf.clone(), "row_ids": rows.clone()})
        del meta, ctf, rows
        _scales(cache, h, alloc, n, summary["band_lengths"])
    if np.unique(np.concatenate([half["row_ids"].numpy() for half in halves])).size != _TOTAL:
        raise ValueError("Duplicate particle IDs within or across halves")
    out.mkdir(parents=True, exist_ok=True)
    bundle = out / _BUNDLE
    tmp = bundle.with_suffix(".pt.tmp")
    torch.save({"summary": summary, "tbl": tbl, "halves": halves}, tmp)
    tmp.replace(bundle)
    record = dict(
        cache=str(cache.resolve()), particles=sum(counts), counts=counts,
        metadata_whitelist=["N", "CTF", "row_ids"],
        metadata_access="Preparation mapped mixed containers without indexing R_gt or S_gt",
        half_assignment="Original compact halves and row order",
        spectra="Unaligned rfft2(fftshift(-image)), int16 complex bands with per-row scales",
        bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),
    )
    (out / _RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


class Stream:
    """CompactHalfStreamer interface restricted to prepared acquisition data."""

    def __init__(self, cache: Path, out: Path, h: int):
        if h not in (0, 1):
            raise ValueError("Expected half 0 or 1")
        self.pack_dir, self.half_id = Path(cache), int(h)
        record = json.loads((Path(out) / _RECORD).read_text(encoding="utf-8"))
        bundle = Path(out) / _BUNDLE
        if (Path(record["cache"]) != self.pack_dir.resolve()
                or hashlib.sha256(bundle.read_bytes()).hexdigest() != record["bundle_sha256"]):
            raise ValueError("Compact cache path or sanitized inputs changed")
        data = _load(bundle)
        self.tbl, self.summary, self.meta = data["tbl"], data["summary"], data["halves"][h]
        if set(self.meta) != {"N", "CTF", "row_ids"}:
            raise ValueError("Unexpected fields in prepared metadata")
        self.N = self.meta["N"]
        self.ctf = self.meta["CTF"]
        self.row_ids = self.meta["row_ids"]
        self.max_alloc = self.summary["max_per_half_alloc"]
        self.b0, self.b1, self.b2, self.b3 = self.tbl["band_splits"]
        self.band_lens = self.summary["band_lengths"]
        self.len0, self.len1, self.len2 = self.band_lens
        self.prefix_counts = self.tbl["prefix_counts"]
        self.scales = _scales(self.pack_dir, h, self.max_alloc, self.N, self.band_lens)
        self.p_band = [self.pack_dir / f"half{h}_band{j}.i16" for j in range(3)]
        self._bands = [np.memmap(path, mode="r", dtype=np.int16,
                                 shape=(self.max_alloc, length, 2))
                       for path, length in zip(self.p_band, self.band_lens)]

    def count_for_radius(self, r_cut: int) -> int:
        """Return a covering prefix. Only tier boundaries are exact disks."""
        for cap in sorted(self.prefix_counts):
            if r_cut <= cap:
                return self.prefix_counts[cap]
        return self.b3

    def read_compact_batch(self, i0: int, i1: int, k_needed: int, device) -> torch.Tensor:
        if not (0 <= i0 <= i1 <= self.N and 0 <= k_needed <= self.b3):
            raise ValueError("Compact batch outside allocated particle or frequency range")
        if not k_needed:
            return torch.empty((i1-i0, 0), dtype=torch.complex64, device=device)
        scales = torch.from_numpy(self.scales[i0:i1]).to(device)
        parts = []
        for j, slab in enumerate(self._bands):
            take = min(k_needed, self.band_lens[j])
            q = torch.from_numpy(slab[i0:i1, :take].copy(order="C")).to(device).float()
            parts.append(torch.view_as_complex(q.mul_(scales[:, j, None, None])))
            k_needed -= take
            if k_needed == 0:
                break
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def dense128(st: Stream, device, progress=None) -> torch.Tensor:
    """Unscaled rFFT grid through r=62. beta is a quadrature weight only."""
    k = st.count_for_radius(62)
    x, y = st.tbl["kx"][:k].long(), st.tbl["ky"][:k].long()
    idx = ((y % 128) * 65 + x).to(device)
    # The cache omits negative ky on x=0. The rFFT grid needs both signs.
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
