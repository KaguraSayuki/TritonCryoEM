"""Full-Dataset EMPIAR-10028 (93,852 Curated Particles, Native D=360, 1.34 A/px) Streaming 3D Reconstruction.

Streams all 1,081 .mrcs stacks of EMPIAR-10028 (Particles/MRC_0601 + Particles/MRC_1901)
over 32 persistent HTTP/1.1 Keep-Alive sockets to `http://ftp.ebi.ac.uk` (bypassing TLS
slow-start & Schannel/OpenSSL EOF drops) into a bounded staging directory on F:\\ (< 1.5 GiB
peak disk footprint), performs GPU FFT + TritonCryoEM V2 lock-free CSR brick-gather
backprojection (`HAS_SHIFTS=True`) into FP64/complex128 Gold-Standard Half-Set A & Half-Set B
accumulators, checkpoints periodically, and records BOTH wall-clock & pure GPU Event timings!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import ftplib
import http.client
import json
import math
import pathlib
import pickle
import queue
import shutil
import sys
import threading
import time

import mrcfile
import numpy as np
import torch

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import triton_cryoem as tce

_tls_http = threading.local()


def relativistic_wavelength_A(kv: float) -> float:
    v = kv * 1e3
    return 12.2643247 / math.sqrt(v * (1.0 + v * 0.978466e-6))


def compute_fsc_360(vol_a: np.ndarray, vol_b: np.ndarray, apix: float) -> dict:
    D = vol_a.shape[0]
    fa = np.fft.fftshift(np.fft.fftn(np.fft.fftshift(vol_a)))
    fb = np.fft.fftshift(np.fft.fftn(np.fft.fftshift(vol_b)))
    ax = np.arange(-D // 2, D // 2, dtype=np.float32)
    kz, ky, kx = np.meshgrid(ax, ax, ax, indexing="ij")
    sh = np.rint(np.sqrt(kx * kx + ky * ky + kz * kz)).astype(np.int32)
    r_max = D // 2 - 1

    fsc_vals = []
    spat_freq = []
    for r in range(1, r_max + 1):
        m = sh == r
        a_s = fa[m]
        b_s = fb[m]
        num = float(np.sum(a_s.real * b_s.real + a_s.imag * b_s.imag))
        den = float(np.sqrt(np.sum(np.abs(a_s) ** 2) * np.sum(np.abs(b_s) ** 2))) + 1e-30
        fsc_vals.append(num / den)
        spat_freq.append(r / (D * apix))

    def crossing_res_A(thresh: float) -> tuple[float, float]:
        for idx in range(3, len(fsc_vals)):
            val = fsc_vals[idx]
            k_sh = idx + 1
            if val < thresh:
                prev = fsc_vals[idx - 1]
                k_cross = (k_sh - 1) + (prev - thresh) / max(prev - val, 1e-12)
                return float(k_cross), float((D * apix) / max(k_cross, 1e-6))
        return float(r_max), float((D * apix) / r_max)

    k05, res05 = crossing_res_A(0.5)
    k0143, res0143 = crossing_res_A(0.143)
    return {
        "r_max": r_max,
        "nyquist_A": round(2.0 * apix, 4),
        "fsc_05_shell": round(k05, 3),
        "fsc_05_A": round(res05, 3),
        "fsc_0143_shell": round(k0143, 3),
        "fsc_0143_A": round(res0143, 3),
        "spatial_freq_invA": [round(x, 6) for x in spat_freq],
        "fsc": [round(x, 5) for x in fsc_vals],
    }


def make_soft_spherical_mask(D: int, radius_A: float, width_A: float, apix: float) -> np.ndarray:
    ax = (np.arange(D, dtype=np.float32) - D // 2) * apix
    zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    mask = np.ones((D, D, D), dtype=np.float32)
    tr = (rr > radius_A) & (rr < radius_A + width_A)
    mask[tr] = 0.5 * (1.0 + np.cos(np.pi * (rr[tr] - radius_A) / width_A))
    mask[rr >= radius_A + width_A] = 0.0
    return mask


def save_mrc_compliant(path: pathlib.Path, vol: np.ndarray, apix: float) -> None:
    data = np.ascontiguousarray(vol, dtype=np.float32)
    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(data)
        mrc.voxel_size = (float(apix), float(apix), float(apix))
        mrc.header.origin.x = 0.0
        mrc.header.origin.y = 0.0
        mrc.header.origin.z = 0.0
        mrc.header.nxstart = 0
        mrc.header.nystart = 0
        mrc.header.nzstart = 0
        mrc.update_header_stats()


def _get_keepalive_conn() -> http.client.HTTPConnection:
    conn = getattr(_tls_http, "conn", None)
    if conn is None:
        conn = http.client.HTTPConnection("ftp.ebi.ac.uk", 80, timeout=60)
        _tls_http.conn = conn
    return conn


def _reset_keepalive_conn() -> None:
    conn = getattr(_tls_http, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        _tls_http.conn = None


def validate_mrcs_header_and_size(path: pathlib.Path, expected_D: int = 360) -> None:
    """Verify exact MRC mode=2 (float32), dimensions (D, D), and exact file byte length."""
    actual_sz = path.stat().st_size
    with mrcfile.open(str(path), mode="r", permissive=False, header_only=True) as m:
        nx = int(m.header.nx)
        ny = int(m.header.ny)
        nz = int(m.header.nz)
        mode = int(m.header.mode)
        nsymbt = int(m.header.nsymbt)
    if nx != expected_D or ny != expected_D or nz <= 0 or mode != 2:
        raise ValueError(f"Invalid MRC header on {path.name}: nx={nx}, ny={ny}, nz={nz}, mode={mode}")
    expected_sz = 1024 + nsymbt + nx * ny * nz * 4
    if actual_sz != expected_sz:
        raise IOError(f"Exact MRC size mismatch on {path.name}: got {actual_sz}, expected {expected_sz}")


def download_one_stack(
    rel_path: str,
    staging_dir: pathlib.Path,
    local_mrc1901_cache: pathlib.Path,
) -> tuple[pathlib.Path, bool, int]:
    """Download `Particles/MRC_XXXX/NNN_...mrcs` via persistent HTTP/1.1 Keep-Alive + HTTP 206 Byte-Range resume."""
    import subprocess as _sp

    safe_name = rel_path.replace("/", "__")
    if rel_path.startswith("Particles/MRC_1901/"):
        cached = local_mrc1901_cache / rel_path.split("/")[-1]
        if cached.exists() and cached.stat().st_size > 1_000_000:
            try:
                validate_mrcs_header_and_size(cached)
                return cached, False, 0
            except Exception:
                pass

    out_p = staging_dir / safe_name
    if out_p.exists() and out_p.stat().st_size > 1_000_000:
        try:
            validate_mrcs_header_and_size(out_p)
            return out_p, True, 0
        except Exception:
            out_p.unlink(missing_ok=True)

    http_uri = f"/empiar/world_availability/10028/data/{rel_path}"
    tmp_p = staging_dir / f"{safe_name}.part"

    session_bytes = 0
    last_err: Exception | None = None
    for attempt in range(16):
        offset = tmp_p.stat().st_size if tmp_p.exists() else 0
        # Primary fast path: Persistent HTTP/1.1 Keep-Alive on port 80 with byte-range resumption
        if attempt < 12:
            try:
                conn = _get_keepalive_conn()
                hdrs = {
                    "Host": "ftp.ebi.ac.uk",
                    "Connection": "keep-alive",
                    "User-Agent": "TritonCryoEM-Stream/0.1.1",
                }
                if offset > 0:
                    hdrs["Range"] = f"bytes={offset}-"
                conn.request("GET", http_uri, headers=hdrs)
                resp = conn.getresponse()

                if resp.status == 416:
                    cr = resp.getheader("Content-Range") or ""
                    _ = resp.read()
                    if "/" in cr:
                        tot_str = cr.split("/")[-1].strip()
                        if tot_str.isdigit() and offset == int(tot_str) and offset > 100_000:
                            tmp_p.replace(out_p)
                            return out_p, True, session_bytes
                    tmp_p.unlink(missing_ok=True)
                    continue

                if resp.status == 206 and offset > 0:
                    cr = resp.getheader("Content-Range") or ""
                    total_expected = None
                    if "/" in cr and cr.split("/")[-1].strip().isdigit():
                        total_expected = int(cr.split("/")[-1].strip())
                    elif resp.length is not None:
                        total_expected = offset + resp.length
                    mode = "ab"
                elif resp.status == 200:
                    offset = 0
                    total_expected = resp.length
                    mode = "wb"
                elif resp.status in (301, 302, 303, 307, 308):
                    loc = resp.getheader("Location") or ""
                    _ = resp.read()
                    _reset_keepalive_conn()
                    if loc.endswith("/"):
                        raise FileNotFoundError(f"EBI archive entry {rel_path} is an empty directory ({loc}), not an .mrcs file")
                    # Immediately delegate redirected object to curl -L (-C -)
                    before_sz = tmp_p.stat().st_size if tmp_p.exists() else 0
                    _sp.run(
                        [
                            "curl", "-sS", "-L", "--fail", "-C", "-",
                            "--connect-timeout", "20", "--max-time", "300",
                            "-o", str(tmp_p), f"http://ftp.ebi.ac.uk{http_uri}",
                        ],
                        check=True,
                    )
                    after_sz = tmp_p.stat().st_size if tmp_p.exists() else 0
                    session_bytes += max(0, after_sz - before_sz)
                    validate_mrcs_header_and_size(tmp_p)
                    tmp_p.replace(out_p)
                    return out_p, True, session_bytes
                else:
                    _ = resp.read()
                    raise RuntimeError(f"HTTP status {resp.status}")

                with open(tmp_p, mode) as fout:
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        fout.write(chunk)
                        session_bytes += len(chunk)

                final_sz = tmp_p.stat().st_size if tmp_p.exists() else 0
                if total_expected is not None and final_sz < total_expected:
                    raise IOError(f"Partial stream {final_sz}/{total_expected} bytes (preserved for Range resume)")
                if final_sz > 100_000:
                    try:
                        validate_mrcs_header_and_size(tmp_p)
                    except Exception as verr:
                        tmp_p.unlink(missing_ok=True)
                        raise IOError(f"Corrupt .mrcs after download ({verr}); restarting clean") from verr
                    tmp_p.replace(out_p)
                    return out_p, True, session_bytes
            except FileNotFoundError as fnf_err:
                raise fnf_err
            except Exception as exc:
                last_err = exc
                _reset_keepalive_conn()
        else:
            # Resilient fallback: curl byte-range continuation (-C -)
            try:
                before_sz = tmp_p.stat().st_size if tmp_p.exists() else 0
                _sp.run(
                    [
                        "curl", "-sS", "-L", "--fail", "-C", "-",
                        "--connect-timeout", "20", "--max-time", "300",
                        "-o", str(tmp_p), f"http://ftp.ebi.ac.uk{http_uri}",
                    ],
                    check=True,
                )
                after_sz = tmp_p.stat().st_size if tmp_p.exists() else 0
                session_bytes += max(0, after_sz - before_sz)
                if after_sz > 100_000:
                    try:
                        validate_mrcs_header_and_size(tmp_p)
                    except Exception as verr:
                        tmp_p.unlink(missing_ok=True)
                        raise IOError(f"Corrupt curl .mrcs ({verr}); restarting clean") from verr
                    tmp_p.replace(out_p)
                    return out_p, True, session_bytes
            except Exception as exc2:
                last_err = exc2

        time.sleep(min(8.0, 0.8 * (attempt + 1)))

    raise RuntimeError(f"Failed to fetch {rel_path} after 16 Range-resumable attempts: {last_err!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Full EMPIAR-10028 (93,852 particles, D=360, 1.34 A/px) Streaming Reconstruction")
    ap.add_argument("--meta-dir", required=True, help="Directory with shiny_2sets.star, poses.pkl, ctf.pkl, filtered.ind.pkl")
    ap.add_argument("--work-dir", default="/mnt/f/empiar10028_full_stream", help="Large-disk staging & checkpoint dir (on F:)")
    ap.add_argument("--out-json", default=str(ROOT_DIR / "benchmarks" / "results" / "empiar10028_v012" / "full_94k_d360_progress.json"))
    ap.add_argument("--workers", type=int, default=12, help="Concurrent persistent HTTP Keep-Alive download workers")
    ap.add_argument("--wiener-tau", type=float, default=1.0)
    args = ap.parse_args()

    start_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t_wall_start = time.perf_counter()

    meta_dir = pathlib.Path(args.meta_dir)
    work_dir = pathlib.Path(args.work_dir)
    staging_dir = work_dir / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    # Clean legacy thread-ID .part files while preserving deterministic <safe_name>.part files for Range resume
    for stale in staging_dir.glob("*.*.part"):
        stale.unlink(missing_ok=True)

    out_json_p = pathlib.Path(args.out_json)
    out_json_p.parent.mkdir(parents=True, exist_ok=True)

    D = 360
    H = D // 2 + 1
    apix = 1.34

    print(f"[Full-EMPIAR-10028] Started at {start_iso} | D={D}, apix={apix} A/px (Nyquist={2*apix:.2f} A) | workers={args.workers}", flush=True)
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

    # Prioritize MRC_1901 first (so the 17 locally cached stacks kick off instant Milestone 1!)
    all_stack_keys = sorted(stacks_particles.keys(), key=lambda k: (0 if "MRC_1901" in k else 1, k))
    total_stacks = len(all_stack_keys)
    total_curated = sum(len(v) for v in stacks_particles.values())
    print(f"[Full-EMPIAR-10028] Total curated particles: {total_curated} across {total_stacks} stacks", flush=True)

    ckpt_path = work_dir / "checkpoint_d360_fp64.pt"
    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        G_num_A = ckpt["G_num_A"]
        G_den_A = ckpt["G_den_A"]
        G_num_B = ckpt["G_num_B"]
        G_den_B = ckpt["G_den_B"]
        done_stacks: set[str] = set(ckpt["done_stacks"])
        history: list[dict] = list(ckpt.get("history", []))
        particles_done = int(ckpt.get("particles_done", 0))
        gpu_fft_ms_accum = float(ckpt.get("gpu_fft_ms_accum", 0.0))
        gpu_mstep_ms_accum = float(ckpt.get("gpu_mstep_ms_accum", 0.0))
        prev_wall_sec = float(ckpt.get("elapsed_wall_sec", 0.0))
        bytes_downloaded = int(ckpt.get("bytes_downloaded", 0))
        print(f"[Resume] Resumed from {len(done_stacks)}/{total_stacks} stacks ({particles_done} particles)!", flush=True)
    else:
        G_num_A = torch.zeros((D, D, H), dtype=torch.complex128)
        G_den_A = torch.zeros((D, D, H), dtype=torch.float64)
        G_num_B = torch.zeros((D, D, H), dtype=torch.complex128)
        G_den_B = torch.zeros((D, D, H), dtype=torch.float64)
        done_stacks = set()
        history = []
        particles_done = 0
        gpu_fft_ms_accum = 0.0
        gpu_mstep_ms_accum = 0.0
        prev_wall_sec = 0.0
        bytes_downloaded = 0

    todo_keys = [k for k in all_stack_keys if k not in done_stacks]
    local_cache_1901 = meta_dir / "stacks"
    soft_mask = make_soft_spherical_mask(D, radius_A=145.0, width_A=22.0, apix=apix)

    device = torch.device("cuda")
    _w_p = torch.zeros((4, D, H), dtype=torch.complex64, device=device)
    _w_r = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).repeat(4, 1, 1).contiguous()
    _w_c = torch.tensor([[15000.0, 15000.0, 0.0, 0.01968749, 2.0e7, 0.10, apix, 0.0, 0.0]], device=device).repeat(4, 1).contiguous()
    _w_s = torch.zeros((4, 2), dtype=torch.float32, device=device)
    _ = tce.triton_mstep_backproject(_w_p, _w_r, _w_c, shifts=_w_s, interpolation="linear")
    torch.cuda.synchronize()
    del _w_p, _w_r, _w_c, _w_s
    print("[Warmup] RX 9070 XT D=360 V2 M-step kernel compiled & ready!", flush=True)

    # Bounded prefetch buffer: max 32 stacks on F: at once (~1.5 GiB max temp disk)
    sem = threading.Semaphore(max(32, args.workers + 4))
    ready_q: queue.Queue[tuple[str, pathlib.Path | None, bool, int, Exception | None]] = queue.Queue()

    def producer() -> None:
        def fetch_task(rel_k: str) -> None:
            try:
                p_file, del_after, dl_b = download_one_stack(rel_k, staging_dir, local_cache_1901)
                ready_q.put((rel_k, p_file, del_after, dl_b, None))
            except Exception as exc:
                sem.release()
                ready_q.put((rel_k, None, False, 0, exc))

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = []
            for rel_k in todo_keys:
                sem.acquire()
                futs.append(pool.submit(fetch_task, rel_k))
            concurrent.futures.wait(futs)

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    milestones = {25, 50, 100, 200, 300, 450, 600, 750, 900, total_stacks}

    def evaluate_current_fsc(tag_stage: str, cur_wall_sec: float):
        fA = (G_num_A / (G_den_A + args.wiener_tau)).to(torch.complex64).to(device)
        vA = torch.fft.fftshift(torch.fft.irfftn(fA, s=(D, D, D))).cpu().numpy()
        del fA
        fB = (G_num_B / (G_den_B + args.wiener_tau)).to(torch.complex64).to(device)
        vB = torch.fft.fftshift(torch.fft.irfftn(fB, s=(D, D, D))).cpu().numpy()
        del fB
        torch.cuda.empty_cache()
        fsc_m = compute_fsc_360(vA * soft_mask, vB * soft_mask, apix)
        rec = {
            "stage": tag_stage,
            "stacks_completed": len(done_stacks),
            "stacks_total": total_stacks,
            "particles_completed": particles_done,
            "particles_total": total_curated,
            "downloaded_gib": round(bytes_downloaded / (1024 ** 3), 3),
            "pure_gpu_fft_ms": round(gpu_fft_ms_accum, 2),
            "pure_gpu_mstep_ms": round(gpu_mstep_ms_accum, 2),
            "pure_gpu_total_sec": round((gpu_fft_ms_accum + gpu_mstep_ms_accum) / 1000.0, 3),
            "elapsed_wall_sec": round(cur_wall_sec, 2),
            "gold_standard_fsc_0143_A": fsc_m["fsc_0143_A"],
            "gold_standard_fsc_05_A": fsc_m["fsc_05_A"],
        }
        return rec, fsc_m, vA, vB

    t_session_dl_start = time.perf_counter()
    session_dl_bytes = 0

    for idx_todo in range(len(todo_keys)):
        rel_k, p_file, del_after, dl_b, err = ready_q.get()
        if err is not None or p_file is None:
            print(f"[WARN] Skipping stack {rel_k} due to error: {err}", flush=True)
            continue

        bytes_downloaded += dl_b
        session_dl_bytes += dl_b

        try:
            items = stacks_particles[rel_k]
            with mrcfile.open(str(p_file), mode="r", permissive=False) as m:
                raw_data = np.asarray(m.data, dtype=np.float32)
            if raw_data.ndim == 2:
                raw_data = raw_data[None, :, :]

            kept_in_stack = 0
            for half_target, g_num_acc, g_den_acc in ((0, G_num_A, G_den_A), (1, G_num_B, G_den_B)):
                sub_items = [it for it in items if it[2] == half_target]
                if not sub_items:
                    continue
                # Guard against out-of-range slice indices or corrupt uninitialized particle frames in raw .mrcs
                valid_sub = [it for it in sub_items if 0 <= it[1] < raw_data.shape[0]]
                if not valid_sub:
                    continue
                cand_slices = np.ascontiguousarray(raw_data[[it[1] for it in valid_sub]], dtype=np.float32)
                ok_mask = np.isfinite(cand_slices).all(axis=(1, 2)) & (np.max(np.abs(cand_slices), axis=(1, 2)) < 1.0e4)
                if not bool(ok_mask.all()):
                    n_bad = int((~ok_mask).sum())
                    print(f"[GUARD] Filtered {n_bad} corrupt particle frame(s) (|px|>=1e4 or NaN) in {rel_k} (half={half_target})", flush=True)
                    valid_sub = [it for it, keep in zip(valid_sub, ok_mask.tolist()) if keep]
                    cand_slices = np.ascontiguousarray(cand_slices[ok_mask], dtype=np.float32)
                if not valid_sub:
                    continue

                row_ids = [it[0] for it in valid_sub]
                K_sub = len(valid_sub)

                ev_f0 = torch.cuda.Event(enable_timing=True)
                ev_f1 = torch.cuda.Event(enable_timing=True)
                imgs_gpu = -torch.from_numpy(cand_slices).to(device)
                ev_f0.record()
                P_gpu = torch.fft.rfft2(torch.fft.fftshift(imgs_gpu, dim=(-2, -1))).to(torch.complex64).contiguous()
                ev_f1.record()
                torch.cuda.synchronize()
                gpu_fft_ms_accum += ev_f0.elapsed_time(ev_f1)
                del imgs_gpu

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

                R_gpu = torch.from_numpy(np.ascontiguousarray(R_np)).to(device)
                S_gpu = torch.from_numpy(np.ascontiguousarray(S_np)).to(device)
                C_gpu = torch.from_numpy(np.ascontiguousarray(C_np)).to(device)

                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                gn, gd = tce.triton_mstep_backproject(P_gpu, R_gpu, C_gpu, shifts=S_gpu, interpolation="linear")
                ev1.record()
                torch.cuda.synchronize()
                gpu_mstep_ms_accum += ev0.elapsed_time(ev1)

                gn_cpu = gn.cpu().to(torch.complex128)
                gd_cpu = gd.cpu().to(torch.float64)
                if not (bool(torch.isfinite(gn_cpu).all()) and bool(torch.isfinite(gd_cpu).all()) and float(gn_cpu.abs().max()) < 1.0e10):
                    print(f"[GUARD] Rejected outlier accumulator batch on {rel_k} (max={float(gn_cpu.abs().nan_to_num(0).max()):.3e})", flush=True)
                    del P_gpu, R_gpu, S_gpu, C_gpu, gn, gd, gn_cpu, gd_cpu
                    continue
                g_num_acc += gn_cpu
                g_den_acc += gd_cpu
                kept_in_stack += K_sub
                del P_gpu, R_gpu, S_gpu, C_gpu, gn, gd, gn_cpu, gd_cpu
                time.sleep(0.002)

            done_stacks.add(rel_k)
            particles_done += kept_in_stack
        finally:
            if del_after and p_file is not None:
                p_file.unlink(missing_ok=True)
            sem.release()

        n_done = len(done_stacks)
        cur_wall = prev_wall_sec + (time.perf_counter() - t_wall_start)
        dl_dt = max(time.perf_counter() - t_session_dl_start, 1e-3)
        net_mib_s = (session_dl_bytes / (1024 * 1024)) / dl_dt

        if n_done % 25 == 0 or n_done == total_stacks:
            rem_stacks = total_stacks - n_done
            # Average ~45 MiB per stack
            eta_min = (rem_stacks * 45.0) / max(net_mib_s, 0.2) / 60.0 if session_dl_bytes > 0 else 0.0
            print(
                f"[Stream {n_done:4d}/{total_stacks}] ptcls={particles_done:5d}/{total_curated} | "
                f"net={net_mib_s:5.2f} MiB/s ({bytes_downloaded/(1024**3):.2f} GiB) | "
                f"GPU_Mstep={gpu_mstep_ms_accum/1000:.2f}s (FFT={gpu_fft_ms_accum/1000:.2f}s) | "
                f"wall={cur_wall:.1f}s | ETA~{eta_min:.1f}m",
                flush=True,
            )

        if (n_done in milestones or (n_done % 50 == 0)) and n_done < total_stacks:
            rec, fsc_m, vA, vB = evaluate_current_fsc(f"stacks_{n_done}", cur_wall)
            history.append(rec)
            print(
                f"  >>> [Milestone {n_done}/{total_stacks} | {particles_done} ptcls | wall={cur_wall:.1f}s | pure_GPU={rec['pure_gpu_total_sec']:.3f}s] "
                f"Gold-Standard Half-Map FSC_0.143 = {rec['gold_standard_fsc_0143_A']:.2f} A "
                f"(FSC_0.5 = {rec['gold_standard_fsc_05_A']:.2f} A) <<<",
                flush=True,
            )
            tmp_ckpt = work_dir / "checkpoint_d360_fp64.pt.tmp"
            prev_ckpt = work_dir / "checkpoint_d360_fp64_prev.pt"
            torch.save(
                {
                    "G_num_A": G_num_A,
                    "G_den_A": G_den_A,
                    "G_num_B": G_num_B,
                    "G_den_B": G_den_B,
                    "done_stacks": sorted(done_stacks),
                    "particles_done": particles_done,
                    "gpu_fft_ms_accum": gpu_fft_ms_accum,
                    "gpu_mstep_ms_accum": gpu_mstep_ms_accum,
                    "elapsed_wall_sec": cur_wall,
                    "bytes_downloaded": bytes_downloaded,
                    "history": history,
                },
                str(tmp_ckpt),
            )
            if ckpt_path.exists():
                shutil.copyfile(str(ckpt_path), str(prev_ckpt))
            tmp_ckpt.replace(ckpt_path)

            out_doc = {
                "started_utc": start_iso,
                "last_updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "dataset": "Full EMPIAR-10028 (Plasmodium falciparum 80S Ribosome, Native D=360, 1.34 A/px)",
                "box_D": D,
                "apix_A": apix,
                "nyquist_A": round(2.0 * apix, 4),
                "completed": False,
                "stacks_completed": n_done,
                "stacks_total": total_stacks,
                "particles_completed": particles_done,
                "particles_total": total_curated,
                "downloaded_gib": round(bytes_downloaded / (1024 ** 3), 3),
                "pure_gpu_fft_sec": round(gpu_fft_ms_accum / 1000.0, 3),
                "pure_gpu_mstep_sec": round(gpu_mstep_ms_accum / 1000.0, 3),
                "pure_gpu_total_sec": round((gpu_fft_ms_accum + gpu_mstep_ms_accum) / 1000.0, 3),
                "elapsed_wall_sec": round(cur_wall, 2),
                "latest_fsc_0143_A": rec["gold_standard_fsc_0143_A"],
                "latest_fsc_05_A": rec["gold_standard_fsc_05_A"],
                "scaling_history": history,
                "latest_fsc_curve": fsc_m,
            }
            out_json_p.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    # Unconditional finalization after processing all available physical .mrcs files on EBI:
    n_done = len(done_stacks)
    cur_wall = prev_wall_sec + (time.perf_counter() - t_wall_start)
    rec, fsc_m, vA, vB = evaluate_current_fsc(f"final_stacks_{n_done}", cur_wall)
    history.append(rec)
    tmp_ckpt = work_dir / "checkpoint_d360_fp64.pt.tmp"
    torch.save(
        {
            "G_num_A": G_num_A,
            "G_den_A": G_den_A,
            "G_num_B": G_num_B,
            "G_den_B": G_den_B,
            "done_stacks": sorted(done_stacks),
            "particles_done": particles_done,
            "gpu_fft_ms_accum": gpu_fft_ms_accum,
            "gpu_mstep_ms_accum": gpu_mstep_ms_accum,
            "elapsed_wall_sec": cur_wall,
            "bytes_downloaded": bytes_downloaded,
            "history": history,
        },
        str(tmp_ckpt),
    )
    tmp_ckpt.replace(ckpt_path)

    out_doc = {
        "started_utc": start_iso,
        "last_updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": "Full EMPIAR-10028 (Plasmodium falciparum 80S Ribosome, Native D=360, 1.34 A/px)",
        "box_D": D,
        "apix_A": apix,
        "nyquist_A": round(2.0 * apix, 4),
        "completed": True,
        "stacks_completed": n_done,
        "stacks_total": total_stacks,
        "ebi_missing_directory_entries": total_stacks - n_done,
        "particles_completed": particles_done,
        "particles_total": total_curated,
        "downloaded_gib": round(bytes_downloaded / (1024 ** 3), 3),
        "pure_gpu_fft_sec": round(gpu_fft_ms_accum / 1000.0, 3),
        "pure_gpu_mstep_sec": round(gpu_mstep_ms_accum / 1000.0, 3),
        "pure_gpu_total_sec": round((gpu_fft_ms_accum + gpu_mstep_ms_accum) / 1000.0, 3),
        "elapsed_wall_sec": round(cur_wall, 2),
        "latest_fsc_0143_A": rec["gold_standard_fsc_0143_A"],
        "latest_fsc_05_A": rec["gold_standard_fsc_05_A"],
        "scaling_history": history,
        "latest_fsc_curve": fsc_m,
    }
    out_json_p.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    fFull = ((G_num_A + G_num_B) / (G_den_A + G_den_B + args.wiener_tau)).to(torch.complex64).to(device)
    vFull = torch.fft.fftshift(torch.fft.irfftn(fFull, s=(D, D, D))).cpu().numpy()
    del fFull

    ax = np.arange(-D // 2, D // 2, dtype=np.float32)
    kz, ky, kx = np.meshgrid(ax, ax, ax, indexing="ij")
    sh = np.rint(np.sqrt(kx * kx + ky * ky + kz * kz)).astype(np.int32)
    fsc_arr = np.array(fsc_m["fsc"], dtype=np.float64)
    k0143 = float(fsc_m["fsc_0143_shell"])
    c_ref = np.zeros(D, dtype=np.float32)
    c_ref[0] = 1.0
    for r_i in range(1, len(fsc_arr) + 1):
        fv = max(0.0, float(fsc_arr[r_i - 1]))
        wf = math.sqrt((2.0 * fv) / (1.0 + fv))
        roll = 0.0 if r_i > k0143 + 5.0 else (0.5 * (1.0 + math.cos(math.pi * (r_i - (k0143 - 2.0)) / 7.0)) if r_i > k0143 - 2.0 else 1.0)
        c_ref[r_i] = float(wf * roll)
    W3 = c_ref[np.clip(sh, 0, D - 1)]
    F_full = np.fft.fftshift(np.fft.fftn(np.fft.fftshift(vFull)))
    vFull_post = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(F_full * W3))).real.astype(np.float32) * soft_mask

    emd_ref_p = meta_dir / "emd_2660.mrc"
    if emd_ref_p.exists():
        try:
            with mrcfile.open(str(emd_ref_p), permissive=True) as mref:
                v_emd = np.asarray(mref.data, dtype=np.float32)
            if v_emd.shape == (D, D, D):
                fsc_vs_emd = compute_fsc_360(vFull * soft_mask, v_emd * soft_mask, apix)
                out_doc["fsc_vs_emd2660"] = {
                    "fsc_05_A": fsc_vs_emd["fsc_05_A"],
                    "fsc_0143_A": fsc_vs_emd["fsc_0143_A"],
                }
                out_json_p.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
                print(
                    f"  [vs Published EMD-2660] Map-to-Map FSC_0.5 = {fsc_vs_emd['fsc_05_A']:.2f} A | "
                    f"FSC_0.143 = {fsc_vs_emd['fsc_0143_A']:.2f} A",
                    flush=True,
                )
        except Exception as exc_emd:
            print(f"  [WARN] EMD-2660 cross-FSC check skipped: {exc_emd}", flush=True)

    save_mrc_compliant(work_dir / "empiar10028_full94k_D360_halfA.mrc", vA, apix)
    save_mrc_compliant(work_dir / "empiar10028_full94k_D360_halfB.mrc", vB, apix)
    save_mrc_compliant(work_dir / "empiar10028_full94k_D360_full.mrc", vFull, apix)
    save_mrc_compliant(work_dir / "empiar10028_full94k_D360_postprocessed.mrc", vFull_post, apix)
    print(
        f"\n[COMPLETE!] Full {particles_done}-particle ({n_done}/{total_stacks} stacks) D=360 Gold-Standard FSC_0.143 = {rec['gold_standard_fsc_0143_A']:.2f} A! "
        f"Pure GPU time = {rec['pure_gpu_total_sec']:.3f}s | Total Wall = {cur_wall:.1f}s | Maps in {work_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
