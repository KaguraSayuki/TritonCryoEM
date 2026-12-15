"""One-time streaming packer for EMPIAR-10028 (93,650 particles, D=360, 1.34 A/px) onto native WSL2 ext4.

Follows Astra SPEC_v0.2.0 §3.5-3.9:
- Packs UNALIGNED centered-real-space `rfft2(fftshift(-img))` spectra (zero pose/shift baked in!).
- Non-redundant circular disk `|k| <= 179` (`K_total = 50,311` including DC), partitioned into 3 contiguous
  band-major slabs per Gold-Standard half-set (`Half 0` and `Half 1`):
    * Band 0 (`|k| <= 62`, `K0 = 6,031`): sub-ordered into exact prefixes `|k|<=17` (`K=451`), `17<|k|<=40` (`K=2,513`), `40<|k|<=62` (`K=6,031`), 2D Morton Z-order within each sub-annulus (`~1.05 GiB/half`).
    * Band 1 (`62 < |k| <= 94`, `K1_len = 7,834`, cumulative `13,865`): 2D Morton Z-order (`~1.37 GiB/half`).
    * Band 2 (`94 < |k| <= 179`, `K2_len = 36,446`, cumulative `50,311`): sub-ordered into `94<|k|<=124`, `124<|k|<=148`, `148<|k|<=179`, 2D Morton Z-order within each sub-annulus (`~6.36 GiB/half`).
- Encodes each `(particle, band)` with an exact non-clipping FP32 peak scale `scale_nb = max(|Re|, |Im|) / 32767.0`
  into `int16[..., 2]` (`-32767..+32767`, reserving `-32768`), achieving >74 dB quantization SNR in every band
  without low-frequency ice power stealing bits from high-frequency 2.7-3.5 A shells!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import pickle
import queue
import sys
import threading
import time

import mrcfile
import numpy as np
import torch

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def morton2d_u16(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32) & 0xFFFF
    y = y.astype(np.uint32) & 0xFFFF

    def part1by1(v: np.ndarray) -> np.ndarray:
        v = (v | (v << 8)) & 0x00FF00FF
        v = (v | (v << 4)) & 0x0F0F0F0F
        v = (v | (v << 2)) & 0x33333333
        v = (v | (v << 1)) & 0x55555555
        return v

    return (part1by1(y) << 1) | part1by1(x)


def build_radial_morton_table(D0: int = 360, r_max: int = 179) -> dict:
    """Construct exact SPEC_v0.2.0 §3.5 non-redundant disk coordinates & prefix cutoffs."""
    H0 = D0 // 2 + 1
    rows = []
    cols = []
    kxs = []
    kys = []
    r_sqs = []
    betas = []

    for r_idx in range(D0):
        ky = r_idx if r_idx < D0 // 2 else r_idx - D0
        for c_idx in range(H0):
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

    # Sub-annulus tiers guaranteeing exact contiguous prefixes at r = {0, 17, 40, 62, 94, 124, 148, 179}
    tier_caps = [0, 17, 40, 62, 94, 124, 148, 179]
    tier_id = np.zeros_like(rsq_a)
    for idx in range(len(rsq_a)):
        rr = rad_a[idx]
        for t_i, cap in enumerate(tier_caps):
            if rr <= cap + 1e-9:
                tier_id[idx] = t_i
                break

    morton = morton2d_u16(kx_a, ky_a + D0 // 2)
    order = np.lexsort((morton, tier_id))

    rows_a = rows_a[order]
    cols_a = cols_a[order]
    kx_a = kx_a[order]
    ky_a = ky_a[order]
    rsq_a = rsq_a[order]
    rad_a = rad_a[order]
    beta_a = beta_a[order]
    tier_id = tier_id[order]

    flat_rfft_idx = rows_a * H0 + cols_a
    prefix_counts = {int(cap): int(np.sum(rad_a <= cap + 1e-9)) for cap in tier_caps}
    k0 = prefix_counts[62]
    k1 = prefix_counts[94]
    k2 = prefix_counts[179]
    assert k0 == 6031 and k1 == 13865 and k2 == 50311, f"Unexpected disk counts: {prefix_counts}"

    return {
        "D0": D0,
        "H0": H0,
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


def quantize_band_int16(c_band: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Encode complex64 `[B, K_band]` -> (`int16[B, K_band, 2]`, `scale_fp32[B]`) with 0 clipping."""
    ri = torch.view_as_real(c_band)  # [B, K_band, 2] float32
    peak = torch.amax(ri.abs(), dim=(1, 2)).clamp(min=1e-30)
    scale = peak / 32767.0
    q = torch.round(ri / scale[:, None, None]).clamp(-32767.0, 32767.0).to(torch.int16)
    return q.cpu().numpy(), scale.cpu().numpy().astype(np.float32)


def main() -> None:
    from benchmarks.cryoem.reconstruct_empiar10028_full_360 import (
        download_one_stack,
        relativistic_wavelength_A,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--out-dir", default="/root/empiar10028_compact_ext4")
    ap.add_argument("--stage-dir", default="/tmp/empiar10028_stage")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    t0 = time.perf_counter()
    meta_dir = pathlib.Path(args.meta_dir)
    out_dir = pathlib.Path(args.out_dir)
    stage_dir = pathlib.Path(args.stage_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    D = 360
    apix = 1.34
    tbl = build_radial_morton_table(D0=D, r_max=179)
    b0, b1, b2, b3 = tbl["band_splits"]
    len0, len1, len2 = b1 - b0, b2 - b1, b3 - b2
    print(f"[CompactPacker] Disk counts verified: K62={b1}, K94={b2}, K179={b3} | prefixes={tbl['prefix_counts']}", flush=True)

    torch.save({k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in tbl.items()}, out_dir / "coord_table.pt")

    rots_all, trans_all = pickle.loads((meta_dir / "poses.pkl").read_bytes())
    ctfs_all = pickle.loads((meta_dir / "ctf.pkl").read_bytes())
    filt_arr = np.asarray(pickle.loads((meta_dir / "filtered.ind.pkl").read_bytes()), dtype=np.int64)
    half_map_by_row: dict[int, int] = {int(r_idx): (rank % 2) for rank, r_idx in enumerate(filt_arr.tolist())}

    stacks_particles: dict[str, list[tuple[int, int, int]]] = {}
    with open(meta_dir / "shiny_2sets.star", "r", encoding="utf-8") as f:
        row_idx = 0
        for line in f:
            s = line.strip()
            if not s or s.startswith(("data_", "loop_", "_rln", "#")):
                continue
            half_id = half_map_by_row.get(row_idx)
            if half_id is not None:
                slc_str, stack_rel = s.split()[9].split("@")
                stacks_particles.setdefault(stack_rel, []).append((row_idx, int(slc_str) - 1, half_id))
            row_idx += 1

    all_stack_keys = sorted(stacks_particles.keys(), key=lambda k: (0 if "MRC_1901" in k else 1, k))
    max_per_half = 47000

    ckpt_p = out_dir / "pack_checkpoint.pt"
    mode_mm = "r+" if ckpt_p.exists() else "w+"
    mm_b0 = [np.memmap(out_dir / f"half{h}_band0.i16", dtype=np.int16, mode=mode_mm, shape=(max_per_half, len0, 2)) for h in (0, 1)]
    mm_b1 = [np.memmap(out_dir / f"half{h}_band1.i16", dtype=np.int16, mode=mode_mm, shape=(max_per_half, len1, 2)) for h in (0, 1)]
    mm_b2 = [np.memmap(out_dir / f"half{h}_band2.i16", dtype=np.int16, mode=mode_mm, shape=(max_per_half, len2, 2)) for h in (0, 1)]
    mm_sc = [np.memmap(out_dir / f"half{h}_scales.f32", dtype=np.float32, mode=mode_mm, shape=(max_per_half, 3)) for h in (0, 1)]

    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        done_stacks: set[str] = set(ck["done_stacks"])
        cursors = list(ck["cursors"])
        meta_lists = ck["meta_lists"]
        gpu_fft_ms = float(ck["gpu_fft_ms"])
        dl_bytes = int(ck["dl_bytes"])
        prev_wall = float(ck["elapsed_wall_sec"])
        quant_snr_db_samples = list(ck["quant_snr_db_samples"])
        print(f"[Resume] Resumed at {len(done_stacks)}/{len(all_stack_keys)} stacks | cursors={cursors}", flush=True)
    else:
        done_stacks = set()
        cursors = [0, 0]
        meta_lists = [
            {"row_ids": [], "stack_idx": [], "R_gt": [], "S_gt": [], "CTF": []},
            {"row_ids": [], "stack_idx": [], "R_gt": [], "S_gt": [], "CTF": []},
        ]
        gpu_fft_ms = 0.0
        dl_bytes = 0
        prev_wall = 0.0
        quant_snr_db_samples = []

    todo_keys = [k for k in all_stack_keys if k not in done_stacks]
    stack_key_to_id = {k: idx for idx, k in enumerate(all_stack_keys)}
    local_cache_1901 = meta_dir / "stacks"

    device = torch.device("cuda")
    flat_idx_gpu = torch.from_numpy(tbl["flat_rfft_idx"]).to(device=device, dtype=torch.long)

    sem = threading.Semaphore(max(36, args.workers + 8))
    ready_q: queue.Queue = queue.Queue()

    def producer() -> None:
        def fetch_task(rel_k: str) -> None:
            try:
                p_file, del_after, b_dl = download_one_stack(rel_k, stage_dir, local_cache_1901)
                ready_q.put((rel_k, p_file, del_after, b_dl, None))
            except Exception as exc:
                sem.release()
                ready_q.put((rel_k, None, False, 0, exc))

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = []
            for rel_k in todo_keys:
                sem.acquire()
                futs.append(pool.submit(fetch_task, rel_k))
            concurrent.futures.wait(futs)

    threading.Thread(target=producer, daemon=True).start()
    t_dl0 = time.perf_counter()
    sess_dl = 0

    for idx_t in range(len(todo_keys)):
        rel_k, p_file, del_after, b_dl, err = ready_q.get()
        if err is not None or p_file is None:
            print(f"[WARN] Skipping {rel_k}: {err}", flush=True)
            continue

        dl_bytes += b_dl
        sess_dl += b_dl
        try:
            items = stacks_particles[rel_k]
            with mrcfile.open(str(p_file), mode="r", permissive=False) as m:
                raw_data = np.asarray(m.data, dtype=np.float32)
            if raw_data.ndim == 2:
                raw_data = raw_data[None, :, :]

            st_id = stack_key_to_id[rel_k]
            for h in (0, 1):
                sub_items = [it for it in items if it[2] == h and 0 <= it[1] < raw_data.shape[0]]
                if not sub_items:
                    continue
                cand_slices = np.ascontiguousarray(raw_data[[it[1] for it in sub_items]], dtype=np.float32)
                ok_mask = np.isfinite(cand_slices).all(axis=(1, 2)) & (np.max(np.abs(cand_slices), axis=(1, 2)) < 1.0e4)
                if not bool(ok_mask.all()):
                    sub_items = [it for it, keep in zip(sub_items, ok_mask.tolist()) if keep]
                    cand_slices = np.ascontiguousarray(cand_slices[ok_mask], dtype=np.float32)
                if not sub_items:
                    continue

                row_ids = [it[0] for it in sub_items]
                K_sub = len(sub_items)

                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                imgs_gpu = -torch.from_numpy(cand_slices).to(device)
                ev0.record()
                P_gpu = torch.fft.rfft2(torch.fft.fftshift(imgs_gpu, dim=(-2, -1))).to(torch.complex64)
                P_flat = P_gpu.reshape(K_sub, -1).index_select(1, flat_idx_gpu)
                q0, sc0 = quantize_band_int16(P_flat[:, b0:b1])
                q1, sc1 = quantize_band_int16(P_flat[:, b1:b2])
                q2, sc2 = quantize_band_int16(P_flat[:, b2:b3])
                ev1.record()
                torch.cuda.synchronize()
                gpu_fft_ms += ev0.elapsed_time(ev1)

                if len(quant_snr_db_samples) < 6:
                    # Verify quantization SNR in dB across Band 2 (high-frequency 5.1->2.68 A!)
                    ref_b2 = torch.view_as_real(P_flat[:, b2:b3]).cpu().numpy()
                    rec_b2 = q2.astype(np.float32) * sc2[:, None, None]
                    err_p = float(np.mean((ref_b2 - rec_b2) ** 2))
                    sig_p = float(np.mean(ref_b2 ** 2))
                    snr_db = 10.0 * math.log10(max(sig_p, 1e-30) / max(err_p, 1e-30))
                    quant_snr_db_samples.append(round(snr_db, 2))

                del imgs_gpu, P_gpu, P_flat

                c_start = cursors[h]
                c_end = c_start + K_sub
                mm_b0[h][c_start:c_end] = q0
                mm_b1[h][c_start:c_end] = q1
                mm_b2[h][c_start:c_end] = q2
                mm_sc[h][c_start:c_end, 0] = sc0
                mm_sc[h][c_start:c_end, 1] = sc1
                mm_sc[h][c_start:c_end, 2] = sc2
                cursors[h] = c_end

                R_np = np.swapaxes(rots_all[row_ids], -1, -2).astype(np.float32)
                t_sub = trans_all[row_ids]
                S_np = np.stack([-t_sub[:, 1] * D, -t_sub[:, 0] * D], axis=-1).astype(np.float32)
                c_rows = ctfs_all[row_ids]
                C_np = np.column_stack([
                    c_rows[:, 2],
                    c_rows[:, 3],
                    np.deg2rad(c_rows[:, 4]),
                    np.array([relativistic_wavelength_A(float(kv)) for kv in c_rows[:, 5]], dtype=np.float32),
                    c_rows[:, 6] * 1e7,
                    c_rows[:, 7],
                    np.full((K_sub,), apix, dtype=np.float32),
                    np.zeros((K_sub,), dtype=np.float32),
                    np.deg2rad(c_rows[:, 8]),
                ]).astype(np.float32)

                meta_lists[h]["row_ids"].append(np.array(row_ids, dtype=np.int64))
                meta_lists[h]["stack_idx"].append(np.full((K_sub,), st_id, dtype=np.int32))
                meta_lists[h]["R_gt"].append(R_np)
                meta_lists[h]["S_gt"].append(S_np)
                meta_lists[h]["CTF"].append(C_np)

            done_stacks.add(rel_k)
        finally:
            if del_after and p_file is not None:
                p_file.unlink(missing_ok=True)
            sem.release()

        n_done = len(done_stacks)
        if n_done % 25 == 0 or n_done == len(all_stack_keys):
            for h in (0, 1):
                mm_b0[h].flush()
                mm_b1[h].flush()
                mm_b2[h].flush()
                mm_sc[h].flush()
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                for fn in ("band0.i16", "band1.i16", "band2.i16", "scales.f32"):
                    for h_f in (0, 1):
                        fd_ev = os.open(out_dir / f"half{h_f}_{fn}", os.O_RDONLY)
                        try:
                            os.posix_fadvise(fd_ev, 0, 0, os.POSIX_FADV_DONTNEED)
                        finally:
                            os.close(fd_ev)
            cur_wall = prev_wall + (time.perf_counter() - t0)
            mb_s = (sess_dl / 1048576.0) / max(time.perf_counter() - t_dl0, 1e-3)
            tmp_ckpt = out_dir / "pack_checkpoint.pt.tmp"
            torch.save(
                {
                    "done_stacks": list(done_stacks),
                    "cursors": cursors,
                    "meta_lists": meta_lists,
                    "gpu_fft_ms": gpu_fft_ms,
                    "dl_bytes": dl_bytes,
                    "elapsed_wall_sec": cur_wall,
                    "quant_snr_db_samples": quant_snr_db_samples,
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, ckpt_p)
            print(
                f"[Pack {n_done:4d}/{len(all_stack_keys)}] HalfA={cursors[0]} HalfB={cursors[1]} | "
                f"GPU FFT+Quant={gpu_fft_ms/1000.0:.2f}s | Net={mb_s:.1f} MiB/s | Wall={cur_wall:.1f}s | "
                f"Band2 QuantSNR={quant_snr_db_samples} dB",
                flush=True,
            )

    # Save finalized consolidated metadata tensors per half
    summary = {
        "n_half0": int(cursors[0]),
        "n_half1": int(cursors[1]),
        "n_total": int(cursors[0] + cursors[1]),
        "max_per_half_alloc": max_per_half,
        "band_lengths": [len0, len1, len2],
        "prefix_counts": tbl["prefix_counts"],
        "gpu_fft_and_quant_sec": round(gpu_fft_ms / 1000.0, 3),
        "total_downloaded_gib": round(dl_bytes / (1024 ** 3), 3),
        "elapsed_wall_sec": round(prev_wall + (time.perf_counter() - t0), 2),
        "band2_quant_snr_db": quant_snr_db_samples,
    }
    for h in (0, 1):
        torch.save(
            {
                "N": int(cursors[h]),
                "row_ids": torch.from_numpy(np.concatenate(meta_lists[h]["row_ids"])),
                "stack_idx": torch.from_numpy(np.concatenate(meta_lists[h]["stack_idx"])),
                "R_gt": torch.from_numpy(np.concatenate(meta_lists[h]["R_gt"])),
                "S_gt": torch.from_numpy(np.concatenate(meta_lists[h]["S_gt"])),
                "CTF": torch.from_numpy(np.concatenate(meta_lists[h]["CTF"])),
            },
            out_dir / f"half{h}_meta.pt",
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[CompactPacker DONE]", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
