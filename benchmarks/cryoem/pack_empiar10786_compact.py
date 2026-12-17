"""Stream-pack all 59,926 EMPIAR-10786 GPCR particles (D=320, 0.835 A/px) from EBI into a blind compact int16 cache.

Strictly reads acquisition metadata only (image slice index and CTF parameters);
never indexes or writes deposited poses or origin shifts.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
import urllib.parse

import numpy as np
from scipy import fft as sp_fft
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.cryoem.build_empiar10028_compact_ext4 import morton2d_u16
from triton_cryoem.relion_bridge import read_star, wavelength_A

D0 = 320
H0 = D0 // 2 + 1
R_MAX = 159
APIX = 0.835
TOTAL_PARTICLES = 59926
COUNTS = (29963, 29963)
ALLOC = 30000
TIER_CAPS = (0, 24, 40, 62, 94, 124, 159)
BAND_CAPS = (62, 94, 159)

SUBDIR_ENC = urllib.parse.quote("SP6-11-NK1R-miniGsq70 final particle stack and .star file/")
MRCS_URI = f"/empiar/world_availability/10786/data/{SUBDIR_ENC}SP6-11-NK1R-miniGsq70_final_stack.mrcs"
MRCS_URL = f"http://ftp.ebi.ac.uk{MRCS_URI}"
DEFAULT_STAR = Path(
    "F:/triton_cryoem_data/empiar10786_gpcr/SP-6-11-NK1R-miniGsq70_final_star.star"
    if os.name == "nt"
    else "/mnt/f/triton_cryoem_data/empiar10786_gpcr/SP-6-11-NK1R-miniGsq70_final_star.star"
)
DEFAULT_CACHE = Path(
    "F:/triton_cryoem_data/empiar10786_compact"
    if os.name == "nt"
    else "/mnt/f/triton_cryoem_data/empiar10786_compact"
)

_tls = threading.local()


def _fetch_range_bytes(uri: str, start: int, end_inclusive: int, *, proxy: tuple[str, int] | None = None) -> bytes:
    expected = end_inclusive - start + 1
    buf = bytearray()
    for attempt in range(32):
        cur = start + len(buf)
        if cur > end_inclusive:
            break
        try:
            conn = getattr(_tls, "conn", None)
            if conn is None:
                if proxy is not None:
                    conn = http.client.HTTPConnection(proxy[0], proxy[1], timeout=30)
                else:
                    conn = http.client.HTTPConnection("ftp.ebi.ac.uk", 80, timeout=30)
                _tls.conn = conn
            req_target = f"http://ftp.ebi.ac.uk{uri}" if proxy is not None else uri
            conn.request(
                "GET",
                req_target,
                headers={
                    "Host": "ftp.ebi.ac.uk",
                    "Connection": "keep-alive",
                    "Range": f"bytes={cur}-{end_inclusive}",
                    "User-Agent": "TritonCryoEM-GPCRPack/0.2.3",
                },
            )
            resp = conn.getresponse()
            if resp.status == 404:
                _ = resp.read()
                raise FileNotFoundError(f"HTTP 404 for {req_target}")
            if resp.status not in (200, 206):
                _ = resp.read()
                raise RuntimeError(f"HTTP {resp.status}")
            got = 0
            while len(buf) < expected:
                chunk = resp.read(min(262144, expected - len(buf)))
                if not chunk:
                    break
                buf.extend(chunk)
                got += len(chunk)
            if len(buf) < expected:
                raise IOError(f"Short read +{got} bytes ({len(buf)}/{expected})")
        except FileNotFoundError:
            raise
        except Exception:
            conn = getattr(_tls, "conn", None)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
                _tls.conn = None
            time.sleep(min(1.0 * (attempt + 1), 6.0))
    if len(buf) != expected:
        raise IOError(f"Incomplete Range fetch {len(buf)}/{expected} bytes")
    return bytes(buf)


def build_gpcr_radial_morton_table(d0: int = D0, r_max: int = R_MAX) -> dict:
    """Build non-redundant circular half-disk table in tiered 2D Morton order."""
    h0 = d0 // 2 + 1
    rows, cols, kxs, kys, r_sqs, betas = [], [], [], [], [], []
    for r_idx in range(d0):
        ky = r_idx if r_idx < d0 // 2 else r_idx - d0
        for c_idx in range(h0):
            kx = c_idx
            rsq = kx * kx + ky * ky
            if rsq > r_max * r_max:
                continue
            if kx == 0 and ky < 0:
                continue
            rows.append(r_idx)
            cols.append(c_idx)
            kxs.append(kx)
            kys.append(ky)
            r_sqs.append(rsq)
            betas.append(1.0 if (kx == 0 and ky == 0) else 2.0)

    rows_a = np.array(rows, dtype=np.int32)
    cols_a = np.array(cols, dtype=np.int32)
    kx_a = np.array(kxs, dtype=np.int32)
    ky_a = np.array(kys, dtype=np.int32)
    rsq_a = np.array(r_sqs, dtype=np.int32)
    rad_a = np.sqrt(rsq_a.astype(np.float64))
    beta_a = np.array(betas, dtype=np.float32)

    tier_id = np.zeros_like(rsq_a)
    for idx in range(len(rsq_a)):
        rr = rad_a[idx]
        for t_i, cap in enumerate(TIER_CAPS):
            if rr <= cap + 1e-9:
                tier_id[idx] = t_i
                break

    morton = morton2d_u16(kx_a, ky_a + d0 // 2)
    order = np.lexsort((morton, tier_id))
    rows_a, cols_a = rows_a[order], cols_a[order]
    kx_a, ky_a = kx_a[order], ky_a[order]
    rsq_a, rad_a, beta_a = rsq_a[order], rad_a[order], beta_a[order]

    flat_rfft_idx = rows_a * h0 + cols_a
    prefix_counts = {int(cap): int(np.sum(rad_a <= cap + 1e-9)) for cap in TIER_CAPS}
    k0, k1, k2 = (prefix_counts[c] for c in BAND_CAPS)
    return {
        "D0": d0,
        "H0": h0,
        "r_max": r_max,
        "rows": rows_a,
        "cols": cols_a,
        "kx": kx_a,
        "ky": ky_a,
        "rsq": rsq_a,
        "shell_r": np.rint(rad_a).astype(np.int32),
        "beta": beta_a,
        "flat_rfft_idx": flat_rfft_idx,
        "prefix_counts": prefix_counts,
        "band_splits": [0, k0, k1, k2],
    }


def load_acquisition_metadata(star_path: Path) -> tuple[np.ndarray, list[dict]]:
    """Read ONLY slice index and CTF acquisition parameters; never touch pose/origin columns."""
    blocks = read_star(star_path)
    p_loop = None
    optics_meta = {}
    for b in blocks:
        if b.name == "optics" and b.loops:
            for r in b.loops[0].rows:
                optics_meta[int(float(r.get("_rlnOpticsGroup", "1")))] = r
        for lp in b.loops:
            if "_rlnImageName" in lp.columns:
                p_loop = lp
    if p_loop is None or len(p_loop.rows) != TOTAL_PARTICLES:
        raise ValueError(f"Expected {TOTAL_PARTICLES} rows in {star_path}")

    slices = np.empty(TOTAL_PARTICLES, dtype=np.int64)
    ctf_all = np.empty((TOTAL_PARTICLES, 9), dtype=np.float32)
    for i, row in enumerate(p_loop.rows):
        og = int(float(row.get("_rlnOpticsGroup", "1")))
        m = {**optics_meta.get(og, {}), **row}
        slc = int(m["_rlnImageName"].split("@", 1)[0]) - 1
        if slc != i:
            raise ValueError(f"Expected contiguous slice order at row {i}, got {slc}")
        slices[i] = slc
        apix = (
            float(m["_rlnImagePixelSize"])
            if "_rlnImagePixelSize" in m
            else 1e4 * float(m["_rlnDetectorPixelSize"]) / float(m["_rlnMagnification"])
        )
        if abs(apix - APIX) > 1e-4:
            raise ValueError(f"Unexpected apix {apix} at row {i}")
        kv = float(m["_rlnVoltage"])
        cs_a = float(m["_rlnSphericalAberration"]) * 1e7
        wa = float(m["_rlnAmplitudeContrast"])
        ph0 = math.radians(float(m.get("_rlnPhaseShift", 0.0)))
        ctf_all[i] = (
            float(m["_rlnDefocusU"]),
            float(m["_rlnDefocusV"]),
            math.radians(float(m["_rlnDefocusAngle"])),
            float(wavelength_A(kv)),
            cs_a,
            wa,
            apix,
            0.0,
            ph0,
        )

    # Strictly balanced deterministic gold-standard halves: even rows -> half 0, odd rows -> half 1.
    halves = []
    for h in (0, 1):
        row_ids = np.arange(h, TOTAL_PARTICLES, 2, dtype=np.int64)
        if len(row_ids) != COUNTS[h]:
            raise ValueError(f"Half {h} count mismatch: {len(row_ids)}")
        halves.append(
            {
                "N": int(len(row_ids)),
                "row_ids": torch.from_numpy(row_ids),
                "CTF": torch.from_numpy(ctf_all[row_ids].copy()),
            }
        )
    return slices, halves


def quantize_band_np(c_band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode complex64 [B, K] -> (int16 [B, K, 2], scale_fp32 [B]) without clipping."""
    ri = np.stack((c_band.real, c_band.imag), axis=-1).astype(np.float32, copy=False)
    peak = np.maximum(np.max(np.abs(ri), axis=(1, 2)), 1e-30).astype(np.float32)
    scale = (peak / 32767.0).astype(np.float32)
    q = np.clip(np.rint(ri / scale[:, None, None]), -32767.0, 32767.0).astype(np.int16)
    return q, scale


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def _parse_proxy(proxy_str: str | None) -> tuple[str, int] | None:
    if not proxy_str:
        return None
    u = urllib.parse.urlparse(proxy_str if "://" in proxy_str else f"http://{proxy_str}")
    if not u.hostname or not u.port:
        raise ValueError(f"Invalid proxy specification: {proxy_str}")
    return (u.hostname, int(u.port))


def pack(
    star_path: Path,
    cache: Path,
    *,
    chunk_size: int = 64,
    workers: int = 20,
    max_chunks: int | None = None,
    sample_chunks: int | None = None,
    proxy: str | None = None,
) -> None:
    if chunk_size % 2 != 0:
        raise ValueError("chunk_size must be even for aligned half writes")
    proxy_hp = _parse_proxy(proxy)
    t0 = time.perf_counter()
    cache.mkdir(parents=True, exist_ok=True)
    slices, halves_meta = load_acquisition_metadata(star_path)

    hdr = _fetch_range_bytes(MRCS_URI, 0, 1023, proxy=proxy_hp)
    nx, ny, nz_tot, mode = struct.unpack("<iiii", hdr[:16])
    nsymbt = struct.unpack("<i", hdr[92:96])[0]
    if (nx, ny, nz_tot, mode) != (D0, D0, TOTAL_PARTICLES, 2):
        raise ValueError(f"Unexpected remote MRCS header: {(nx, ny, nz_tot, mode)}")
    hdr_off = 1024 + nsymbt
    bytes_per_img = D0 * D0 * 4

    table = build_gpcr_radial_morton_table()
    flat_idx = table["flat_rfft_idx"]
    borders = table["band_splits"]
    band_lens = np.diff(borders).tolist()
    torch.save({k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in table.items()}, cache / "coord_table.pt")
    for h in (0, 1):
        torch.save(halves_meta[h], cache / f"half{h}_meta.pt")

    cp_path = cache / "pack_checkpoint.json"
    done_chunks: set[int] = set()
    corrupt_rows: list[int] = []
    if cp_path.exists():
        cp = json.loads(cp_path.read_text(encoding="utf-8"))
        if cp.get("chunk_size") != chunk_size or cp.get("band_splits") != borders:
            raise ValueError("Incompatible existing pack_checkpoint.json")
        done_chunks = set(int(x) for x in cp.get("done_chunks", []))
        corrupt_rows = list(int(x) for x in cp.get("corrupt_rows", []))

    mode_mm = "r+" if done_chunks and (cache / "half0_band0.i16").exists() else "w+"
    bands = [
        [
            np.memmap(cache / f"half{h}_band{j}.i16", mode=mode_mm, dtype=np.int16, shape=(ALLOC, width, 2))
            for j, width in enumerate(band_lens)
        ]
        for h in (0, 1)
    ]
    scales = [
        np.memmap(cache / f"half{h}_scales.f32", mode=mode_mm, dtype=np.float32, shape=(ALLOC, 3))
        for h in (0, 1)
    ]

    all_chunks = [(cid, cid * chunk_size, min(TOTAL_PARTICLES, (cid + 1) * chunk_size))
                  for cid in range((TOTAL_PARTICLES + chunk_size - 1) // chunk_size)]
    if sample_chunks is not None:
        # Pick evenly-spaced full-size chunks across the entire stack (excluding final partial chunk if possible).
        full_ids = [cid for cid, i0, i1 in all_chunks if (i1 - i0) == chunk_size]
        pick = set(int(full_ids[k]) for k in np.linspace(0, len(full_ids) - 1, min(sample_chunks, len(full_ids)), dtype=int))
        target_chunks = [c for c in all_chunks if c[0] in pick]
    else:
        target_chunks = all_chunks
    todo = [c for c in target_chunks if c[0] not in done_chunks]
    if max_chunks is not None:
        todo = todo[:max_chunks]

    print(
        f"[GPCR-Pack] D={D0}, r_max={R_MAX}, K={borders[-1]} (bands={band_lens}), "
        f"chunks todo={len(todo)}/{len(all_chunks)}, workers={workers}",
        flush=True,
    )

    def _worker(item: tuple[int, int, int]):
        cid, i0, i1 = item
        n = i1 - i0
        b_start = hdr_off + int(slices[i0]) * bytes_per_img
        b_end = hdr_off + (int(slices[i1 - 1]) + 1) * bytes_per_img - 1
        raw = _fetch_range_bytes(MRCS_URI, b_start, b_end, proxy=proxy_hp)
        arr = np.frombuffer(raw, dtype=np.float32).reshape(n, D0, D0)
        bad = ~(np.isfinite(arr).all(axis=(1, 2)) & (np.max(np.abs(arr), axis=(1, 2)) < 1e4))
        bad_ids = [i0 + int(k) for k in np.flatnonzero(bad)]
        if bad_ids:
            arr = arr.copy()
            arr[bad] = 0.0
        # Even D0=320: fftshift == ifftshift; negate contrast so protein density is positive.
        spec = sp_fft.rfft2(np.fft.fftshift(-arr, axes=(-2, -1)), axes=(-2, -1), workers=1).astype(np.complex64, copy=False)
        disk = spec.reshape(n, D0 * H0)[:, flat_idx]
        packed = []
        for h in (0, 1):
            sub = disk[h::2]
            qs, scs = [], []
            for j in range(3):
                q, s = quantize_band_np(sub[:, borders[j]:borders[j + 1]])
                qs.append(q)
                scs.append(s)
            packed.append((qs, np.stack(scs, axis=1)))
        return cid, i0, i1, packed, bad_ids

    completed_this_run = 0
    bytes_fetched = 0
    chunk_failures: dict[int, int] = {}
    pending = list(todo)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        inflight: dict[concurrent.futures.Future, tuple[int, int, int]] = {}
        while pending and len(inflight) < workers * 2:
            item = pending.pop(0)
            inflight[pool.submit(_worker, item)] = item

        while inflight or pending:
            while pending and len(inflight) < workers * 2:
                nxt = pending.pop(0)
                inflight[pool.submit(_worker, nxt)] = nxt
            done_futs, _ = concurrent.futures.wait(inflight, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done_futs:
                item = inflight.pop(fut)
                try:
                    cid, i0, i1, packed, bad_ids = fut.result()
                except Exception as exc:
                    cid = item[0]
                    chunk_failures[cid] = chunk_failures.get(cid, 0) + 1
                    if chunk_failures[cid] > 6:
                        raise
                    print(
                        f"[GPCR-Pack] WARN chunk {cid} failed ({type(exc).__name__}: {exc}), "
                        f"re-queueing attempt {chunk_failures[cid]}/6",
                        flush=True,
                    )
                    pending.append(item)
                    time.sleep(2.0)
                    continue
                corrupt_rows.extend(bad_ids)
                for h in (0, 1):
                    qs, sc = packed[h]
                    dst0 = i0 // 2
                    dst1 = dst0 + len(sc)
                    for j in range(3):
                        bands[h][j][dst0:dst1] = qs[j]
                    scales[h][dst0:dst1] = sc
                done_chunks.add(cid)
                completed_this_run += 1
                bytes_fetched += (i1 - i0) * bytes_per_img

                if completed_this_run % 16 == 0 or (not inflight and not pending):
                    for h in (0, 1):
                        for j in range(3):
                            bands[h][j].flush()
                        scales[h].flush()
                    atomic_json(
                        cp_path,
                        {
                            "chunk_size": chunk_size,
                            "band_splits": borders,
                            "done_chunks": sorted(done_chunks),
                            "total_chunks": len(all_chunks),
                            "corrupt_rows": sorted(set(corrupt_rows)),
                        },
                    )
                    dt = max(time.perf_counter() - t0, 1e-6)
                    mib_s = (bytes_fetched / (1024 ** 2)) / dt
                    pct = 100.0 * len(done_chunks) / len(all_chunks)
                    print(
                        f"[GPCR-Pack] {len(done_chunks)}/{len(all_chunks)} chunks ({pct:.1f}%) | "
                        f"{mib_s:.2f} MiB/s | elapsed={dt:.1f}s | corrupt={len(corrupt_rows)}",
                        flush=True,
                    )

    if len(done_chunks) == len(all_chunks):
        summary = {
            "dataset": "EMPIAR-10786",
            "box_D0": D0,
            "apix": APIX,
            "r_max": R_MAX,
            "n_half0": COUNTS[0],
            "n_half1": COUNTS[1],
            "n_total": TOTAL_PARTICLES,
            "max_per_half_alloc": ALLOC,
            "band_lengths": band_lens,
            "band_splits": borders,
            "prefix_counts": {str(k): v for k, v in table["prefix_counts"].items()},
            "corrupt_rows": sorted(set(corrupt_rows)),
            "half_split": "deterministic even/odd 0-based rows",
            "spectra": "unaligned rfft2(fftshift(-image)), int16 complex 3-band with per-row scales",
            "pack_wall_seconds": round(time.perf_counter() - t0, 2),
        }
        atomic_json(cache / "summary.json", summary)
        print(f"[GPCR-Pack] COMPLETE -> {cache} in {summary['pack_wall_seconds']}s", flush=True)
    else:
        # Write verified populated indices for fast Stage 0 pilot on already-packed chunks.
        pop_h0, pop_h1 = [], []
        for cid in sorted(done_chunks):
            _, i0, i1 = all_chunks[cid]
            dst0 = i0 // 2
            n0 = (i1 - i0 + 1) // 2
            n1 = (i1 - i0) // 2
            pop_h0.extend(range(dst0, dst0 + n0))
            pop_h1.extend(range(dst0, dst0 + n1))
        pilot = {
            "dataset": "EMPIAR-10786",
            "box_D0": D0,
            "apix": APIX,
            "r_max": R_MAX,
            "n_half0": len(pop_h0),
            "n_half1": len(pop_h1),
            "n_total": len(pop_h0) + len(pop_h1),
            "full_n_half0": COUNTS[0],
            "full_n_half1": COUNTS[1],
            "max_per_half_alloc": ALLOC,
            "band_lengths": band_lens,
            "band_splits": borders,
            "prefix_counts": {str(k): v for k, v in table["prefix_counts"].items()},
            "populated_half0": pop_h0,
            "populated_half1": pop_h1,
            "done_chunks": len(done_chunks),
            "total_chunks": len(all_chunks),
            "corrupt_rows": sorted(set(corrupt_rows)),
        }
        atomic_json(cache / "pilot_summary.json", pilot)
        print(
            f"[GPCR-Pack] Partial pack complete ({len(done_chunks)}/{len(all_chunks)} chunks, "
            f"{pilot['n_total']} particles -> pilot_summary.json)",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--star", type=Path, default=DEFAULT_STAR)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--max-chunks", type=int, default=None)
    p.add_argument("--sample-chunks", type=int, default=None, help="Pack N evenly-strided chunks first for Stage 0 pilot")
    p.add_argument("--proxy", type=str, default=None, help="Optional HTTP proxy host:port (e.g. 127.0.0.1:7897)")
    a = p.parse_args()
    pack(
        a.star,
        a.cache,
        chunk_size=a.chunk_size,
        workers=a.workers,
        max_chunks=a.max_chunks,
        sample_chunks=a.sample_chunks,
        proxy=a.proxy,
    )


if __name__ == "__main__":
    main()
