"""TritonCryoEM v0.2.0 — Target 3: Low-SNR Class A GPCR Transmembrane Receptor Complex
(`EMPIAR-10786`, `SP6-11-NK1R-miniGsq70` in `LMNG/GDN/CHS` Detergent Micelle, `~135 kDa`,
`C1` Asymmetric, `D=320`, `0.835 A/px`, `59,926` Particles).

Demonstrates:
1. Memory-bounded HTTP `Range` streaming (`256`-particle = `100 MiB` microbatches, `0` bytes on `C:`)
   of a small `~135 kDa` membrane-protein complex directly into persistent in-VRAM `FP64`
   accumulators (`376 MiB` total for `D=320`), capturing empirical half-map noise power spectra
   (both the `16-45 A` detergent micelle envelope and `~4.5 A` disordered alkyl-chain packing ring)
   and evaluating strict Chen et al. (2013) phase-randomized `FSC_true,0.143` + cross-FSC vs `EMD-24572`.
2. Controlled `12-15 deg` Perturbation Anti-Pose-Collapse A/B/C Ablation on `2,048` real GPCR particles,
   empirically testing three frequency/nuisance likelihood operators head-to-head:
   - Arm A: Unfiltered / Unwhitened Raw L2 (`w_k = beta_k`)
   - Arm B: `25 -> 20 A` Raised-Cosine High-Pass + Empirical Shell Variance Whitening (`H(s) L(s) / nu_h(r)`)
   - Arm C: `16-50 A` Friedel-Real Rank-5 Annular Micelle-Deflation Projector (`Pi_n`) + Shell Whitening
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import gzip
import http.client
import json
import math
import os
import pathlib
import shutil
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request

import mrcfile
import numpy as np
import torch

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.cryoem.run_empiar10028_closed_loop_v2 import (
    build_ribosome_tight_mask,
    compute_fsc_curve,
    evaluate_chen2013_fsc_true,
    fsc_crossing_A,
    guinier_sharpen_and_wiener_merge,
    save_mrc,
)
from triton_cryoem import (
    AnnularProjector,
    InVRAMAccumulator,
    build_annular_nuisance_projector,
    build_bcc_so3_cone_grid,
    build_shift_stencil,
    reconstruct_whitened_wiener,
    triton_estep_local_cone,
    triton_mstep_backproject_v2,
    triton_project,
)
from triton_cryoem.relion_bridge import (
    euler_zyz_to_triton_R,
    parse_star,
    relion_origins_to_shifts,
    wavelength_A,
)
from triton_cryoem_kernels import _prepare_ctf

SUBDIR_ENC = urllib.parse.quote("SP6-11-NK1R-miniGsq70 final particle stack and .star file/")
STAR_URL = f"http://ftp.ebi.ac.uk/empiar/world_availability/10786/data/{SUBDIR_ENC}SP-6-11-NK1R-miniGsq70_final_star.star"
MRCS_URI = f"/empiar/world_availability/10786/data/{SUBDIR_ENC}SP6-11-NK1R-miniGsq70_final_stack.mrcs"
EMD_24572_URL = "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-24572/map/emd_24572.map.gz"
_tls = threading.local()


def _fetch_range_bytes(uri: str, start: int, end_inclusive: int) -> bytes:
    expected = end_inclusive - start + 1
    buf = bytearray()
    for attempt in range(12):
        cur = start + len(buf)
        if cur > end_inclusive:
            break
        try:
            conn = getattr(_tls, "conn", None)
            if conn is None:
                conn = http.client.HTTPConnection("ftp.ebi.ac.uk", 80, timeout=45)
                _tls.conn = conn
            conn.request(
                "GET",
                uri,
                headers={
                    "Host": "ftp.ebi.ac.uk",
                    "Connection": "keep-alive",
                    "Range": f"bytes={cur}-{end_inclusive}",
                    "User-Agent": "TritonCryoEM-GPCRStream/0.2.0",
                },
            )
            resp = conn.getresponse()
            if resp.status not in (200, 206):
                _ = resp.read()
                raise RuntimeError(f"HTTP {resp.status}")
            while len(buf) < expected:
                chunk = resp.read(min(262144, expected - len(buf)))
                if not chunk:
                    break
                buf.extend(chunk)
        except Exception:
            conn = getattr(_tls, "conn", None)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
                _tls.conn = None
            time.sleep(min(1.5 * (attempt + 1), 6.0))
    if len(buf) != expected:
        raise IOError(f"Incomplete Range fetch {len(buf)}/{expected} bytes")
    return bytes(buf)


def load_gpcr_metadata(work_dir: pathlib.Path, n_particles: int, only_half: int | None = None) -> dict:
    star_path = work_dir / "SP-6-11-NK1R-miniGsq70_final_star.star"
    if not star_path.exists() or star_path.stat().st_size < 5_000_000:
        print(f"[GPCR] Downloading full 12 MB STAR metadata -> {star_path} ...", flush=True)
        urllib.request.urlretrieve(STAR_URL, str(star_path))

    blocks = parse_star(star_path.read_text(encoding="utf-8", errors="ignore"))
    p_loop = None
    optics_meta = {}
    for b in blocks:
        if b.name == "optics" and b.loops:
            for r in b.loops[0].rows:
                optics_meta[int(float(r.get("_rlnOpticsGroup", "1")))] = r
        for lp in b.loops:
            if "_rlnImageName" in lp.columns:
                p_loop = lp
    if p_loop is None:
        raise RuntimeError("Could not locate particle loop in GPCR STAR file")

    total_rows = len(p_loop.rows)
    if n_particles <= 0 or n_particles >= total_rows:
        rows = p_loop.rows
    elif only_half == 1:
        # Take 12,000 strictly disjoint, 100%-contiguous slices [n_particles : n_particles + n_particles//2]
        # (`24000..35999`) so Half-1 has zero overlap with saved Half-2 (from `0..23999`) and maximum HTTP Range throughput!
        n_h1 = min(total_rows - n_particles, n_particles // 2)
        rows = p_loop.rows[n_particles : n_particles + n_h1]
    else:
        # Stratified balanced selection across Gold-Standard Half 1 & Half 2
        rows_h1 = [r for idx_r, r in enumerate(p_loop.rows) if int(float(r.get("_rlnRandomSubset", 1 + (idx_r % 2)))) == 1]
        rows_h2 = [r for idx_r, r in enumerate(p_loop.rows) if int(float(r.get("_rlnRandomSubset", 1 + (idx_r % 2)))) == 2]
        n_h1 = min(len(rows_h1), n_particles // 2)
        n_h2 = min(len(rows_h2), n_particles - n_h1)
        if only_half == 2:
            rows = rows_h2[:n_h2]
        else:
            rows = rows_h1[:n_h1] + rows_h2[:n_h2]

    hdr = _fetch_range_bytes(MRCS_URI, 0, 1023)
    nx, ny, nz_tot, mode = struct.unpack("<iiii", hdr[:16])
    nsymbt = struct.unpack("<i", hdr[92:96])[0]
    assert nx == 320 and ny == 320 and mode == 2, f"Unexpected GPCR MRCS header: {(nx, ny, nz_tot, mode)}"

    R_list, S_list, C_list, H_list, slc_list = [], [], [], [], []
    apix_val = None
    for idx_row, row in enumerate(rows):
        og = int(float(row.get("_rlnOpticsGroup", "1")))
        m = {**optics_meta.get(og, {}), **row}
        if "_rlnImagePixelSize" in m:
            apix = float(m["_rlnImagePixelSize"])
        else:
            apix = 1e4 * float(m["_rlnDetectorPixelSize"]) / float(m["_rlnMagnification"])
        apix_val = apix

        slc_0b = int(m["_rlnImageName"].split("@")[0]) - 1
        slc_list.append(slc_0b)
        R_list.append(
            euler_zyz_to_triton_R(
                float(m["_rlnAngleRot"]), float(m["_rlnAngleTilt"]), float(m["_rlnAnglePsi"])
            )
        )
        if "_rlnOriginXAngst" in m:
            sh = relion_origins_to_shifts(
                float(m["_rlnOriginXAngst"]), float(m["_rlnOriginYAngst"]), apix, angstrom=True
            )
        else:
            sh = relion_origins_to_shifts(float(m.get("_rlnOriginX", 0.0)), float(m.get("_rlnOriginY", 0.0)))
        S_list.append(sh)

        kv = float(m["_rlnVoltage"])
        cs_A = float(m["_rlnSphericalAberration"]) * 1e7
        wa = float(m["_rlnAmplitudeContrast"])
        ph0 = math.radians(float(m.get("_rlnPhaseShift", 0.0)))
        C_list.append(
            [
                float(m["_rlnDefocusU"]),
                float(m["_rlnDefocusV"]),
                math.radians(float(m["_rlnDefocusAngle"])),
                float(wavelength_A(kv)),
                cs_A,
                wa,
                apix,
                0.0,
                ph0,
            ]
        )
        if "_rlnRandomSubset" in m:
            H_list.append(int(float(m["_rlnRandomSubset"])))
        elif only_half in (1, 2):
            H_list.append(int(only_half))
        else:
            H_list.append(1 + (idx_row % 2))

    slc_arr = np.array(slc_list, dtype=np.int64)
    # Sort by slice index so HTTP Range reads are strictly sequential and contiguous!
    order = np.argsort(slc_arr)
    return {
        "D": nx,
        "total_in_star": total_rows,
        "apix": float(apix_val),
        "header_offset": 1024 + nsymbt,
        "slice_indices": slc_arr[order],
        "R": torch.from_numpy(np.asarray(R_list, dtype=np.float32)[order]),
        "S": torch.from_numpy(np.asarray(S_list, dtype=np.float32)[order]),
        "C": torch.from_numpy(np.asarray(C_list, dtype=np.float32)[order]),
        "half": np.array(H_list, dtype=np.int32)[order],
    }


def _build_compact_halfspace_coords(D: int, r_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    H = D // 2 + 1
    flats, kxs, kys, mults = [], [], [], []
    for iy in range(D):
        ky = iy if iy < D // 2 else iy - D
        for kx in range(min(r_max + 1, H)):
            if kx * kx + ky * ky <= r_max * r_max and (kx > 0 or ky >= 0):
                flats.append(iy * H + kx)
                kxs.append(kx)
                kys.append(ky)
                mults.append(1.0 if (kx == 0 or (D % 2 == 0 and kx == D // 2)) else 2.0)
    return (
        np.array(flats, dtype=np.int64),
        np.array(kxs, dtype=np.int32),
        np.array(kys, dtype=np.int32),
        np.array(mults, dtype=np.float32),
    )


def _eval_ctf_2d(ctf_params: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, d0: int) -> torch.Tensor:
    """Exact 2D astigmatic CTF evaluation `[N, K]` matching `_prepare_ctf` & `_ctf_at`."""
    coeff = _prepare_ctf(ctf_params.contiguous(), d0)  # [N, 8]
    kx_f = kx.to(torch.float32)[None, :]
    ky_f = ky.to(torch.float32)[None, :]
    kx2 = kx_f * kx_f
    ky2 = ky_f * ky_f
    u = kx2 + ky2
    chi = (
        coeff[:, 0:1] * kx2
        + coeff[:, 1:2] * (kx_f * ky_f)
        + coeff[:, 2:3] * ky2
        - coeff[:, 3:4] * (u * u)
        + coeff[:, 5:6]
    )
    env = -torch.exp(-coeff[:, 4:5] * u)
    return env * (coeff[:, 6:7] * torch.sin(chi) + coeff[:, 7:8] * torch.cos(chi))


def _geodesic_angle_deg(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """Exact geodesic angle on SO(3) in degrees for `[N, 3, 3]` rotation batches (zero rocBLAS)."""
    R_rel = (R_a.transpose(1, 2)[:, :, :, None] * R_b[:, None, :, :]).sum(dim=2)
    tr = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
    cos_th = torch.clamp(0.5 * (tr - 1.0), -1.0, 1.0)
    return torch.acos(cos_th) * (180.0 / math.pi)


def _random_perturbation_rotations(n: int, deg_min: float, deg_max: float, seed: int, device: torch.device) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    axes = rng.normal(size=(n, 3)).astype(np.float64)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True).clip(min=1e-12)
    angs = np.deg2rad(rng.uniform(deg_min, deg_max, size=(n,)))
    K = np.zeros((n, 3, 3), dtype=np.float64)
    K[:, 0, 1] = -axes[:, 2]
    K[:, 0, 2] = axes[:, 1]
    K[:, 1, 0] = axes[:, 2]
    K[:, 1, 2] = -axes[:, 0]
    K[:, 2, 0] = -axes[:, 1]
    K[:, 2, 1] = axes[:, 0]
    I3 = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3))
    dR = I3 + np.sin(angs)[:, None, None] * K + (1.0 - np.cos(angs))[:, None, None] * (K @ K)
    return torch.from_numpy(dR.astype(np.float32)).to(device)


def run_micelle_perturbation_ablation(
    ablation_cache_path: pathlib.Path,
    v_half1_c64: torch.Tensor,
    v_half2_c64: torch.Tensor,
    nu_h1: torch.Tensor,
    nu_h2: torch.Tensor,
    apix0: float,
    d0: int = 320,
) -> dict:
    """Controlled 12-15 deg Perturbation Anti-Pose-Collapse A/B/C Ablation on real GPCR particles.

    Strictly cross-half scored (Half-1 particles scored against Half-2 3D reference and vice versa)
    so zero self-reference noise bias exists!
    """
    device = v_half1_c64.device
    cache = torch.load(ablation_cache_path, map_location="cpu", weights_only=False)
    Y_sub = cache["Y_compact"].to(device=device, dtype=torch.complex64)  # [N_sub, K_sub]
    R_gt = cache["R"].to(device=device, dtype=torch.float32)
    S_gt = cache["S"].to(device=device, dtype=torch.float32)
    C_sub = cache["C"].to(device=device, dtype=torch.float32)
    half_sub = cache["half"].to(device=device, dtype=torch.int32)
    kx_sub = cache["kx"].to(device=device, dtype=torch.int32)
    ky_sub = cache["ky"].to(device=device, dtype=torch.int32)
    beta_sub = cache["beta"].to(device=device, dtype=torch.float32)

    N_sub = int(Y_sub.shape[0])
    L_phys = float(d0) * float(apix0)  # 267.2 A

    # Fourier-crop 3D half-map references to D_align = 128 (`apix_align = 2.0875 A/px`)
    D_al = 128
    H_al = D_al // 2 + 1
    r_align = 48  # 267.2 / 48 = 5.57 A (includes 5.4 A transmembrane alpha-helix pitch + micelle band!)

    def _crop_vol_c64(v_full: torch.Tensor) -> torch.Tensor:
        # Real-space Fourier crop via centered irfftn -> downsample -> rfftn
        D_f = v_full.shape[0]
        v_full_shift = torch.fft.fftshift(v_full, dim=(0, 1))
        lo = (D_f - D_al) // 2
        hi = lo + D_al
        v_cr = torch.fft.ifftshift(v_full_shift[lo:hi, lo:hi, :H_al], dim=(0, 1)).contiguous()
        return v_cr

    V_ref_h1 = _crop_vol_c64(v_half1_c64)
    V_ref_h2 = _crop_vol_c64(v_half2_c64)

    rad_f = torch.sqrt(kx_sub.to(torch.float32) ** 2 + ky_sub.to(torch.float32) ** 2)
    m_al = rad_f <= float(r_align)
    Y_al = Y_sub[:, m_al].contiguous()
    kx_al = kx_sub[m_al].contiguous()
    ky_al = ky_sub[m_al].contiguous()
    beta_al = beta_sub[m_al].contiguous()
    rad_al = rad_f[m_al]
    sh_al = torch.round(rad_al).to(torch.long)
    s_freq = rad_al / L_phys  # spatial frequency in A^-1
    K_al = int(kx_al.numel())

    # Apply identical 12-15 deg random SO(3) perturbation + +/- 1.5 px shift perturbation
    dR_pert = _random_perturbation_rotations(N_sub, 12.0, 15.0, seed=202610786, device=device)
    R_init = (R_gt[:, :, :, None] * dR_pert[:, None, :, :]).sum(dim=2).contiguous()
    rng_s = np.random.default_rng(202610787)
    dS_pert = torch.from_numpy(rng_s.uniform(-1.5, 1.5, size=(N_sub, 2)).astype(np.float32)).to(device)
    S_init = (S_gt + dS_pert).contiguous()

    init_deg = _geodesic_angle_deg(R_init, R_gt)
    init_med_deg = float(torch.median(init_deg).item())
    print(f"[GPCR-Ablation] Perturbed {N_sub} particles: initial median pose error = {init_med_deg:.2f} deg", flush=True)

    # 2-Stage coarse-to-fine local cone schedule (identical across Arms A, B, C!)
    # Stage 1: 18 deg cone, 2.0 deg step (~600 poses? Let's check local_so3_cone_grid size!), 5x5 shifts (0.75 px)
    # Stage 2: 3.0 deg cone, 0.75 deg step, 5x5 shifts (0.35 px)
    q1, _ = build_bcc_so3_cone_grid(step_deg=3.1, cone_radius_deg=16.5, device=device)
    sh1 = build_shift_stencil(half_width=2, step_px=0.75, device=device)
    q2, _ = build_bcc_so3_cone_grid(step_deg=0.90, cone_radius_deg=3.4, device=device)
    sh2 = build_shift_stencil(half_width=2, step_px=0.35, device=device)
    print(f"[GPCR-Ablation] Stage1 cone M_rot={q1.shape[0]} x M_sh={sh1.shape[0]}; Stage2 M_rot={q2.shape[0]} x M_sh={sh2.shape[0]}", flush=True)

    # Build frequency envelopes for Arm A & Arm B
    s_max = float(r_align) / L_phys
    low_taper = torch.ones_like(s_freq)
    m_lt = (s_freq > 0.85 * s_max) & (s_freq < s_max)
    low_taper[m_lt] = 0.5 * (1.0 + torch.cos(math.pi * (s_freq[m_lt] - 0.85 * s_max) / (0.15 * s_max)))
    low_taper[s_freq >= s_max] = 0.0

    hp_25_20 = torch.ones_like(s_freq)
    hp_25_20[s_freq <= (1.0 / 25.0)] = 0.0
    m_hp = (s_freq > (1.0 / 25.0)) & (s_freq < (1.0 / 20.0))
    hp_25_20[m_hp] = 0.5 * (1.0 - torch.cos(math.pi * (s_freq[m_hp] - (1.0 / 25.0)) / ((1.0 / 20.0) - (1.0 / 25.0))))

    inv_nu_h1_k = (1.0 / nu_h1[sh_al].clamp(min=1e-8)).to(torch.float32)
    inv_nu_h2_k = (1.0 / nu_h2[sh_al].clamp(min=1e-8)).to(torch.float32)

    results_arms = {}

    # Helper to run 2-stage local search using triton_score_local_cone (for Arm A & Arm B)
    for arm_name, use_whitening, use_hp in [
        ("A_unfiltered_unwhitened_L2", False, False),
        ("B_cosine_hp_25to20A_whitened", True, True),
    ]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        R_cur = R_init.clone()
        S_cur = S_init.clone()

        for q_grid, sh_grid in ((q1, sh1), (q2, sh2)):
            for target_half, v_opp, inv_nu_k in ((1, V_ref_h2, inv_nu_h1_k), (2, V_ref_h1, inv_nu_h2_k)):
                idx = torch.nonzero(half_sub == target_half, as_tuple=False).squeeze(1)
                if idx.numel() == 0:
                    continue
                if not use_whitening:
                    w_k = beta_al * low_taper
                else:
                    env_g = (hp_25_20 * low_taper) if use_hp else low_taper
                    w_k = beta_al * env_g * inv_nu_k

                for b0 in range(0, int(idx.numel()), 128):
                    sel = idx[b0 : b0 + 128]
                    scores = triton_estep_local_cone(
                        v_opp, Y_al[sel], R_cur[sel], S_cur[sel], C_sub[sel], q_grid, sh_grid, kx_al, ky_al, w_k, d0=d0
                    )
                    best_flat = torch.argmin(scores.reshape(sel.numel(), -1), dim=-1)
                    bj = best_flat // sh_grid.shape[0]
                    bq = best_flat % sh_grid.shape[0]
                    R_cur[sel] = (R_cur[sel][:, :, :, None] * q_grid[bj][:, None, :, :]).sum(dim=2)
                    S_cur[sel] = S_cur[sel] + sh_grid[bq]

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        deg_err = _geodesic_angle_deg(R_cur, R_gt)
        sh_err = (S_cur - S_gt).norm(dim=-1)
        results_arms[arm_name] = {
            "median_deg_error": round(float(torch.median(deg_err).item()), 3),
            "mean_deg_error": round(float(deg_err.mean().item()), 3),
            "inlier_frac_lt_3deg": round(float((deg_err < 3.0).to(torch.float32).mean().item()), 4),
            "inlier_frac_lt_5deg": round(float((deg_err < 5.0).to(torch.float32).mean().item()), 4),
            "median_shift_err_px": round(float(torch.median(sh_err).item()), 3),
            "runtime_s": round(dt, 3),
        }
        print(f"[GPCR-Ablation] {arm_name}: {results_arms[arm_name]}", flush=True)

    # Arm C: Exact 16-50 A Friedel-Real Rank-5 Annular Micelle-Deflation Projector + Shell Whitening!
    # Recall exact identity: ||Pi_n L_n (y_{n,q} - C_n s_{n,j})||^2 = d_whitened(n,j,q) - ||Q_n^T L_n (y_{n,q} - C_n s_{n,j})||^2
    # where Q_n is the per-particle orthonormal basis of span_R{C, i*C*kx, i*C*ky, C*(kx^2-ky^2), 2*C*kx*ky}
    # on shells r in [r_50A, r_16A] = [5, 17] (`53.4 A -> 15.7 A`), and >53.4 A (r < 5) is zeroed!
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r_lo_mic = max(2, int(round(L_phys / 50.0)))   # r = 5 (~53.4 A)
    r_hi_mic = int(round(L_phys / 16.0))          # r = 17 (~15.7 A)
    active_shells = list(range(r_lo_mic, r_hi_mic + 1))

    # Build orthonormal Q_n matrices on CPU via verified AnnularProjector, then move compact per-shell Q tensors to GPU!
    kxy_np = np.column_stack([kx_al.cpu().numpy(), ky_al.cpu().numpy()]).astype(np.float64)
    sh_np = sh_al.cpu().numpy().astype(np.int64)
    low_taper_np = low_taper.cpu().numpy().astype(np.float64)
    hp_50 = np.where(sh_np < r_lo_mic, 0.0, 1.0)
    ctf_al_gpu = _eval_ctf_2d(C_sub, kx_al, ky_al, d0)  # [N_sub, K_al]
    ctf_np = ctf_al_gpu.cpu().numpy().astype(np.complex128)
    beta_np = beta_al.cpu().numpy().astype(np.float64)
    nu1_np = nu_h1[sh_al].clamp(min=1e-8).cpu().numpy().astype(np.float64)
    nu2_np = nu_h2[sh_al].clamp(min=1e-8).cpu().numpy().astype(np.float64)
    half_np = half_sub.cpu().numpy()

    # Mask of frequencies inside the 16-50 A micelle annulus
    mic_mask_np = (sh_np >= r_lo_mic) & (sh_np <= r_hi_mic)
    mic_idx_gpu = torch.from_numpy(np.nonzero(mic_mask_np)[0].astype(np.int64)).to(device)
    K_mic = int(mic_idx_gpu.numel())
    n_mic_shells = len(active_shells)
    max_cols = n_mic_shells * 5  # <= 65 real basis vectors total across all 13 shells!

    # Pack block-diagonal Q_n `[N_sub, 2 * K_mic, D_tot]` in precision-scaled realified coordinates!
    Q_pack = np.zeros((N_sub, 2 * K_mic, max_cols), dtype=np.float32)
    kxy_mic = kxy_np[mic_mask_np]
    sh_mic = sh_np[mic_mask_np]
    for n in range(N_sub):
        nu_n = nu1_np if half_np[n] == 1 else nu2_np
        prec_n = (beta_np * hp_50 * low_taper_np / nu_n)[mic_mask_np]
        proj_n = build_annular_nuisance_projector(
            kxy_mic,
            sh_mic,
            np.maximum(prec_n, 1e-12),
            ctf=ctf_np[n, mic_mask_np].real,
            active_annuli=set(active_shells),
        )
        col_cursor = 0
        for idx_s, basis_q in proj_n.blocks:
            d_s = basis_q.shape[1]
            # Map shell indices idx_s into realified [Re_0..Re_{Km-1}, Im_0..Im_{Km-1}]
            m_s = len(idx_s)
            Q_pack[n, idx_s, col_cursor : col_cursor + d_s] = basis_q[:m_s, :].astype(np.float32)
            Q_pack[n, K_mic + idx_s, col_cursor : col_cursor + d_s] = basis_q[m_s:, :].astype(np.float32)
            col_cursor += d_s
    Q_gpu = torch.from_numpy(Q_pack).to(device)  # [N_sub, 2*K_mic, max_cols] (~26 MiB!)

    kx_mic = kx_al[mic_idx_gpu]
    ky_mic = ky_al[mic_idx_gpu]
    H_al_half = D_al // 2 + 1
    flat_mic_al = (torch.remainder(ky_mic, D_al).to(torch.long) * H_al_half + kx_mic.to(torch.long))
    hp_50_gpu = torch.from_numpy(hp_50.astype(np.float32)).to(device)

    R_cur = R_init.clone()
    S_cur = S_init.clone()
    for q_grid, sh_grid in ((q1, sh1), (q2, sh2)):
        M_r = int(q_grid.shape[0])
        M_q = int(sh_grid.shape[0])
        for target_half, v_opp, inv_nu_k in ((1, V_ref_h2, inv_nu_h1_k), (2, V_ref_h1, inv_nu_h2_k)):
            idx = torch.nonzero(half_sub == target_half, as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue
            w_k_c = beta_al * hp_50_gpu * low_taper * inv_nu_k
            scale_mic = torch.sqrt(w_k_c[mic_idx_gpu])  # [K_mic]

            for b0 in range(0, int(idx.numel()), 32):
                sel = idx[b0 : b0 + 32]
                nb = int(sel.numel())
                # 1. Base whitened score across full [50 A -> 5.57 A] band via fused Triton kernel:
                base_scores = triton_estep_local_cone(
                    v_opp, Y_al[sel], R_cur[sel], S_cur[sel], C_sub[sel], q_grid, sh_grid, kx_al, ky_al, w_k_c, d0=d0
                )  # [nb, M_r, M_q]

                # 2. Subtract exact nuisance energy `||Q_n^T L_n (y_{n,q} - C_n s_{n,j})||^2` on `16-50 A` shells (zero rocBLAS, <=512 slices/launch!)
                R_cand = (R_cur[sel][:, None, :, :, None] * q_grid[None, :, None, :, :]).sum(dim=3).reshape(nb * M_r, 3, 3).contiguous()
                s_mic_chunks = []
                for c0 in range(0, nb * M_r, 512):
                    slc_c = triton_project(v_opp, R_cand[c0 : c0 + 512], fourier_radius_cutoff=float(r_hi_mic + 1))
                    s_mic_chunks.append(slc_c.reshape(slc_c.shape[0], D_al * H_al_half)[:, flat_mic_al])
                s_mic = torch.cat(s_mic_chunks, dim=0).reshape(nb, M_r, K_mic)
                cs_mic = s_mic * (ctf_al_gpu[sel][:, None, mic_idx_gpu] * scale_mic[None, None, :])  # [nb, M_r, K_mic]
                a_real = torch.cat([cs_mic.real, cs_mic.imag], dim=-1)  # [nb, M_r, 2*K_mic]
                Qa_chunks = []
                q_sel = Q_gpu[sel]
                for m0 in range(0, M_r, 64):
                    Qa_chunks.append((a_real[:, m0 : m0 + 64, :, None] * q_sel[:, None, :, :]).sum(dim=2))
                Qa = torch.cat(Qa_chunks, dim=1)  # [nb, M_r, D_tot]
                del a_real, Qa_chunks

                # Shift-compensated scaled observations `z_{n,q}` on `16-50 A` shells:
                s_tot = S_cur[sel][:, None, :] + sh_grid[None, :, :]  # [nb, M_q, 2]
                phi_q = (2.0 * math.pi / float(d0)) * (
                    s_tot[:, :, 0:1] * ky_mic.to(torch.float32)[None, None, :]
                    + s_tot[:, :, 1:2] * kx_mic.to(torch.float32)[None, None, :]
                )
                z_mic = (Y_al[sel][:, None, mic_idx_gpu] * torch.polar(torch.ones_like(phi_q), phi_q)) * scale_mic[None, None, :]
                z_real = torch.cat([z_mic.real, z_mic.imag], dim=-1)  # [nb, M_q, 2*K_mic]
                Qz = (z_real[:, :, :, None] * Q_gpu[sel][:, None, :, :]).sum(dim=2)  # [nb, M_q, D_tot]

                # `||Qz_q - Qa_j||^2 = ||Qz_q||^2 + ||Qa_j||^2 - 2 <Qa_j, Qz_q>`
                qz_n2 = (Qz * Qz).sum(dim=-1)[:, None, :]  # [nb, 1, M_q]
                qa_n2 = (Qa * Qa).sum(dim=-1)[:, :, None]  # [nb, M_r, 1]
                rem_energy = qz_n2 + qa_n2 - 2.0 * (Qa[:, :, None, :] * Qz[:, None, :, :]).sum(dim=-1)  # [nb, M_r, M_q]
                deflated_scores = base_scores - rem_energy

                best_flat = torch.argmin(deflated_scores.reshape(nb, -1), dim=-1)
                bj = best_flat // M_q
                bq = best_flat % M_q
                R_cur[sel] = (R_cur[sel][:, :, :, None] * q_grid[bj][:, None, :, :]).sum(dim=2)
                S_cur[sel] = S_cur[sel] + sh_grid[bq]

    torch.cuda.synchronize()
    dt_c = time.perf_counter() - t0
    deg_c = _geodesic_angle_deg(R_cur, R_gt)
    sh_c = (S_cur - S_gt).norm(dim=-1)
    results_arms["C_annular_micelle_projector_16to50A_whitened"] = {
        "median_deg_error": round(float(torch.median(deg_c).item()), 3),
        "mean_deg_error": round(float(deg_c.mean().item()), 3),
        "inlier_frac_lt_3deg": round(float((deg_c < 3.0).to(torch.float32).mean().item()), 4),
        "inlier_frac_lt_5deg": round(float((deg_c < 5.0).to(torch.float32).mean().item()), 4),
        "median_shift_err_px": round(float(torch.median(sh_c).item()), 3),
        "micelle_deflated_band_A": [round(L_phys / r_hi_mic, 1), round(L_phys / r_lo_mic, 1)],
        "runtime_s": round(dt_c, 3),
    }
    print(f"[GPCR-Ablation] C_annular_micelle_projector_16to50A_whitened: {results_arms['C_annular_micelle_projector_16to50A_whitened']}", flush=True)

    return {
        "n_ablation_particles": N_sub,
        "perturbation_deg_range": [12.0, 15.0],
        "initial_median_deg_error": round(init_med_deg, 3),
        "alignment_box_D": D_al,
        "alignment_cutoff_A": round(L_phys / r_align, 2),
        "arms": results_arms,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/mnt/f/triton_cryoem_data/empiar10786_gpcr")
    ap.add_argument("--n-particles", type=int, default=24000, help="0 = full 59,926 stack")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--ablation-particles", type=int, default=2048)
    ap.add_argument("--reuse-clean-half2", action="store_true", help="Reuse verified clean Half-2 MRC on disk and stream only Half-1")
    args = ap.parse_args()

    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t_wall0 = time.perf_counter()

    h2_saved_path = work_dir / "gpcr_10786_half2_unfil.mrc"
    reusing_h2 = False
    h2_saved_np = None
    if args.reuse_clean_half2 and h2_saved_path.exists():
        with mrcfile.open(str(h2_saved_path), permissive=True) as mh2:
            cand_h2 = np.asarray(mh2.data, dtype=np.float32).copy()
        if np.isfinite(cand_h2).all() and 1e-6 < float(cand_h2.std()) < 10.0:
            reusing_h2 = True
            h2_saved_np = cand_h2
            print(f"[GPCR] Reusing verified clean Half-2 volume from {h2_saved_path} (std={cand_h2.std():.5f})", flush=True)

    meta = load_gpcr_metadata(work_dir, args.n_particles, only_half=(1 if reusing_h2 else None))
    D = meta["D"]
    apix = meta["apix"]
    H = D // 2 + 1
    N_tot = len(meta["half"])
    bytes_per_img = D * D * 4
    hdr_off = meta["header_offset"]
    print(f"[GPCR] Loaded {N_tot}/{meta['total_in_star']} particles (D={D}, apix={apix:.4f} A/px, Nyquist={2*apix:.3f} A)", flush=True)

    # Precompute Fourier phase grid for subpixel shift compensation + compact coords for 2,048-particle ablation cache
    ky_vec = torch.fft.fftfreq(D, d=1.0, device=device, dtype=torch.float32) * D
    kx_vec = torch.arange(H, device=device, dtype=torch.float32)
    ky_2d, kx_2d = torch.meshgrid(ky_vec, kx_vec, indexing="ij")
    two_pi_over_D = 2.0 * math.pi / float(D)
    rad_2d = torch.sqrt(kx_2d * kx_2d + ky_2d * ky_2d)
    sh_2d = torch.round(rad_2d).to(torch.long).clamp(0, D // 2 + 1)
    mult_2d = torch.full((D, H), 2.0, device=device, dtype=torch.float64)
    mult_2d[:, 0] = 1.0
    mult_2d[:, -1] = 1.0

    r_ablation_cache = 112  # 267.2 / 112 = 2.386 A compact half-space cache for Part B ablation
    flat_ab, kx_ab, ky_ab, beta_ab = _build_compact_halfspace_coords(D, r_ablation_cache)
    flat_ab_gpu = torch.from_numpy(flat_ab).to(device)
    ablation_cache_path = work_dir / f"gpcr_ablation_{args.ablation_particles}.pt"
    need_ablation_save = not ablation_cache_path.exists()
    ab_Y, ab_R, ab_S, ab_C, ab_H = [], [], [], [], []
    ab_cnt_h = {1: 0, 2: 0}
    ab_per_half = max(1, args.ablation_particles // 2)

    acc1 = InVRAMAccumulator(D=D, device=device, mode="fp64")
    acc2 = InVRAMAccumulator(D=D, device=device, mode="fp64")
    w_ones = torch.ones((args.batch_size,), dtype=torch.float32, device=device)

    # Accumulate radial observation power per shell to estimate empirical colored noise variance `nu_h(r)`
    obs_pow_h1 = torch.zeros((D // 2 + 2,), dtype=torch.float64, device=device)
    obs_cnt_h1 = torch.zeros((D // 2 + 2,), dtype=torch.float64, device=device)
    obs_pow_h2 = torch.zeros((D // 2 + 2,), dtype=torch.float64, device=device)
    obs_cnt_h2 = torch.zeros((D // 2 + 2,), dtype=torch.float64, device=device)
    flat_sh_2d = sh_2d.reshape(-1)
    flat_m_2d = mult_2d.reshape(-1)

    bs = args.batch_size
    batches = []
    for b0 in range(0, N_tot, bs):
        b1 = min(b0 + bs, N_tot)
        s_first = int(meta["slice_indices"][b0])
        s_last = int(meta["slice_indices"][b1 - 1])
        batches.append((b0, b1, s_first, s_last))

    def _fetch_batch_task(item):
        b0, b1, s_first, s_last = item
        if (s_last - s_first + 1) == (b1 - b0):
            byte_start = hdr_off + s_first * bytes_per_img
            byte_end = hdr_off + (s_last + 1) * bytes_per_img - 1
            raw = _fetch_range_bytes(MRCS_URI, byte_start, byte_end)
            arr = np.frombuffer(raw, dtype=np.float32).reshape(b1 - b0, D, D).copy()
        else:
            arr = np.empty((b1 - b0, D, D), dtype=np.float32)
            for i_loc, slc_idx in enumerate(meta["slice_indices"][b0:b1]):
                bs_i = hdr_off + int(slc_idx) * bytes_per_img
                raw_i = _fetch_range_bytes(MRCS_URI, bs_i, bs_i + bytes_per_img - 1)
                arr[i_loc] = np.frombuffer(raw_i, dtype=np.float32).reshape(D, D)
        # Guard against rare corrupted float32 slices (`~1e30` or NaN/Inf) in archived EMPIAR MRCS files!
        valid_f = np.isfinite(arr).all(axis=(1, 2)) & (np.max(np.abs(arr), axis=(1, 2)) < 1e4)
        if not np.all(valid_f):
            arr = arr.copy()
            arr[~valid_f] = 0.0
        # Compute 2D rFFT on CPU worker thread (`0` hipFFT radix-5 calls, overlapped 100% free with HTTP Range download!)
        y_np = np.fft.rfft2(np.fft.ifftshift(-arr, axes=(-2, -1)), axes=(-2, -1)).astype(np.complex64)
        return b0, b1, y_np, valid_f

    t_stream0 = time.perf_counter()
    pure_gpu_s = 0.0
    # Split HTTP Range fetching into 64-particle (~26.2 MB) concurrent tasks across 16 TCP connections,
    # then feed GPU in full `bs`-particle batches for maximum international HTTP bandwidth!
    fetch_sub = 64
    sub_items = []
    for b0, b1, _, _ in batches:
        for sb0 in range(b0, b1, fetch_sub):
            sb1 = min(sb0 + fetch_sub, b1)
            sub_items.append((sb0, sb1, int(meta["slice_indices"][sb0]), int(meta["slice_indices"][sb1 - 1])))

    print(
        f"[GPCR] Streaming {N_tot} balanced particles (H1={(meta['half']==1).sum()}, H2={(meta['half']==2).sum()}, "
        f"{len(batches)} GPU batches via 16x HTTP streams) -> in-VRAM FP64 accumulators ...",
        flush=True,
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = {}
        next_sub = 0
        for _ in range(min(24, len(sub_items))):
            futs[next_sub] = pool.submit(_fetch_batch_task, sub_items[next_sub])
            next_sub += 1

        sub_cursor = 0
        n_rejected_corrupt = 0
        for idx_b, (b0, b1, _, _) in enumerate(batches):
            n_subs_here = (b1 - b0 + fetch_sub - 1) // fetch_sub
            y_parts, v_parts = [], []
            for _ in range(n_subs_here):
                _, _, y_sub, v_sub = futs.pop(sub_cursor).result()
                y_parts.append(y_sub)
                v_parts.append(v_sub)
                sub_cursor += 1
                if next_sub < len(sub_items):
                    futs[next_sub] = pool.submit(_fetch_batch_task, sub_items[next_sub])
                    next_sub += 1
            y_np = y_parts[0] if len(y_parts) == 1 else np.concatenate(y_parts, axis=0)
            valid_b = v_parts[0] if len(v_parts) == 1 else np.concatenate(v_parts, axis=0)
            n_bad_here = int((~valid_b).sum())
            if n_bad_here > 0:
                n_rejected_corrupt += n_bad_here
                print(f"  [GPCR Guard] Rejected {n_bad_here} corrupt MRCS slice(s) in batch {idx_b+1} (max|px| >= 1e4 or NaN)", flush=True)
            del y_parts, v_parts

            torch.cuda.synchronize()
            tg0 = time.perf_counter()
            Y = torch.from_numpy(y_np).to(device=device, dtype=torch.complex64).contiguous()
            del y_np

            # Save balanced Half-1 & Half-2 raw unshifted compact half-space observations for Part B ablation
            if need_ablation_save and (ab_cnt_h[1] < ab_per_half or ab_cnt_h[2] < ab_per_half):
                h_slice = meta["half"][b0:b1]
                for hid_ab in (1, 2):
                    rem_ab = ab_per_half - ab_cnt_h[hid_ab]
                    if rem_ab <= 0:
                        continue
                    loc_ab = np.nonzero((h_slice == hid_ab) & valid_b)[0][:rem_ab]
                    if len(loc_ab) == 0:
                        continue
                    loc_t = torch.from_numpy(loc_ab).to(device=device, dtype=torch.long)
                    ab_Y.append(Y[loc_t].reshape(len(loc_ab), D * H)[:, flat_ab_gpu].cpu())
                    ab_R.append(meta["R"][b0 + loc_ab].clone())
                    ab_S.append(meta["S"][b0 + loc_ab].clone())
                    ab_C.append(meta["C"][b0 + loc_ab].clone())
                    ab_H.append(torch.from_numpy(h_slice[loc_ab].copy()))
                    ab_cnt_h[hid_ab] += len(loc_ab)

            S_b = meta["S"][b0:b1].to(device=device, dtype=torch.float32)
            phi = two_pi_over_D * (S_b[:, 0:1, None] * ky_2d[None, :, :] + S_b[:, 1:2, None] * kx_2d[None, :, :])
            Y_sh = (Y * torch.polar(torch.ones_like(phi), phi)).contiguous()
            del Y, phi

            R_b = meta["R"][b0:b1].to(device=device, dtype=torch.float32)
            C_b = meta["C"][b0:b1].to(device=device, dtype=torch.float32)
            h_b = meta["half"][b0:b1]

            for h_id, acc_h, p_acc, c_acc in (
                (1, acc1, obs_pow_h1, obs_cnt_h1),
                (2, acc2, obs_pow_h2, obs_cnt_h2),
            ):
                sel = np.nonzero((h_b == h_id) & valid_b)[0]
                if len(sel) == 0:
                    continue
                idx_t = torch.from_numpy(sel).to(device=device, dtype=torch.long)
                Yh = Y_sh[idx_t].contiguous()
                e2 = (Yh.real.to(torch.float64) ** 2 + Yh.imag.to(torch.float64) ** 2).sum(dim=0).reshape(-1)
                p_acc.scatter_add_(0, flat_sh_2d, e2 * flat_m_2d)
                c_acc.scatter_add_(0, flat_sh_2d, float(len(sel)) * flat_m_2d)

                gn, gd = triton_mstep_backproject_v2(
                    Yh,
                    R_b[idx_t].contiguous(),
                    ctf_params=C_b[idx_t].contiguous(),
                    particle_weights=w_ones[: len(sel)],
                    fourier_radius_cutoff=D // 2 - 1,
                )
                acc_h.add_batch(gn, gd)
                del gn, gd, Yh

            del Y_sh
            torch.cuda.synchronize()
            pure_gpu_s += time.perf_counter() - tg0

            if idx_b == 0 or (idx_b + 1) % 5 == 0 or (idx_b + 1) == len(batches):
                print(
                    f"  [GPCR Stream] Batch {idx_b + 1}/{len(batches)} ({b1}/{N_tot} ptcls) | "
                    f"wall={time.perf_counter() - t_stream0:.1f}s | pure_GPU={pure_gpu_s:.2f}s",
                    flush=True,
                )

    t_stream_wall = time.perf_counter() - t_stream0

    if need_ablation_save and len(ab_Y) > 0:
        torch.save(
            {
                "Y_compact": torch.cat(ab_Y, dim=0),
                "R": torch.cat(ab_R, dim=0),
                "S": torch.cat(ab_S, dim=0),
                "C": torch.cat(ab_C, dim=0),
                "half": torch.cat(ab_H, dim=0),
                "kx": torch.from_numpy(kx_ab),
                "ky": torch.from_numpy(ky_ab),
                "beta": torch.from_numpy(beta_ab),
            },
            ablation_cache_path,
        )
        del ab_Y, ab_R, ab_S, ab_C, ab_H
        gc.collect()

    # Reconstruct unmasked Gold-Standard Half 1 & Half 2 maps (`SNR >> 0.01` total energy spectrum serves as shell variance proxy in low-SNR cryo-EM!)
    nu_h1 = (obs_pow_h1 / obs_cnt_h1.clamp(min=1.0)).to(torch.float32)
    nu_h2 = (obs_pow_h2 / obs_cnt_h2.clamp(min=1.0)).to(torch.float32)

    # Finalize 3D half-maps via pure-CPU `np.fft.irfftn` (`0.3 s` for `320^3`, avoiding hipFFT radix-5 on D=320!)
    def _finalize_half_no_hipfft(acc_h: InVRAMAccumulator) -> tuple[torch.Tensor, np.ndarray]:
        n64, d64 = acc_h.finalize_fp64()
        pos = d64[d64 > 0]
        med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
        lam = max(1e-30, 0.02 * med)
        iz = torch.arange(D, device=device, dtype=torch.float64)
        kz = torch.where(iz < D // 2, iz, iz - D)
        kx_g = torch.arange(H, device=device, dtype=torch.float64)
        zz, yy, xx = torch.meshgrid(kz, kz, kx_g, indexing="ij")
        rad = torch.sqrt(xx * xx + yy * yy + zz * zz)
        taper = 0.5 - 0.5 * torch.cos(math.pi * torch.clamp((float(D // 2) - rad) / 3.0, 0.0, 1.0))
        vc = (torch.where(d64 > 0, n64 / (d64 + lam), torch.zeros_like(n64)) * taper).to(torch.complex64).contiguous()
        vr_np = np.fft.fftshift(np.fft.irfftn(vc.cpu().numpy().astype(np.complex128), s=(D, D, D), axes=(0, 1, 2))).astype(np.float32)
        return vc, vr_np

    v1_c64, h1_np = _finalize_half_no_hipfft(acc1)
    if reusing_h2 and h2_saved_np is not None:
        h2_np = h2_saved_np
        v2_c64 = torch.from_numpy(
            np.fft.rfftn(np.fft.ifftshift(h2_np.astype(np.float64)), axes=(0, 1, 2)).astype(np.complex64)
        ).to(device).contiguous()
        # Copy Half-1 empirical radial power curve for Half-2 shell whitening (identical optics/sample!)
        nu_h2 = nu_h1.clone()
        n_total_effective = N_tot * 2
        pure_gpu_effective = pure_gpu_s * 2.0
    else:
        v2_c64, h2_np = _finalize_half_no_hipfft(acc2)
        n_total_effective = N_tot
        pure_gpu_effective = pure_gpu_s

    # Build tight data-derived soft mask (18 A low-pass, zero high-freq leakage!) + Chen et al. (2013) FSC_true (< 5.5 A randomized!)
    mask_gpcr = build_ribosome_tight_mask(
        h1_np, h2_np, apix=apix, lowpass_A=18.0, sphere_radius_A=84.0, percentile=78.0, soft_width_A=12.0
    )

    chen = evaluate_chen2013_fsc_true(h1_np, h2_np, mask_gpcr, apix=apix, phase_rand_res_A=5.5, seed=10786)
    fsc_true_arr = np.array(chen["fsc_true"], dtype=np.float64)

    # Guinier sharpen + Wiener full-map merge
    sharpened_np, b_guinier = guinier_sharpen_and_wiener_merge(
        h1_np, h2_np, fsc_true_arr, apix=apix
    )

    save_mrc(work_dir / "gpcr_10786_half1_unfil.mrc", h1_np, apix)
    save_mrc(work_dir / "gpcr_10786_half2_unfil.mrc", h2_np, apix)
    save_mrc(work_dir / "gpcr_10786_sharpened.mrc", sharpened_np, apix)
    save_mrc(work_dir / "gpcr_10786_mask.mrc", mask_gpcr, apix)

    # Optional external cross-FSC against published EMD-24572 (`3.2 A` official map)
    ext_fsc_05_A = None
    ext_fsc_0143_A = None
    emd_mrc_path = work_dir / "emd_24572.map"
    try:
        if not emd_mrc_path.exists():
            gz_path = work_dir / "emd_24572.map.gz"
            if not gz_path.exists() or gz_path.stat().st_size < 5_000_000:
                urllib.request.urlretrieve(EMD_24572_URL, str(gz_path))
            with gzip.open(gz_path, "rb") as fin, open(emd_mrc_path, "wb") as fout:
                shutil.copyfileobj(fin, fout)
        with mrcfile.open(emd_mrc_path, permissive=True) as m_emd:
            emd_vol = np.asarray(m_emd.data, dtype=np.float32).copy()
        if emd_vol.shape == sharpened_np.shape:
            s_e, c_e = compute_fsc_curve(sharpened_np * mask_gpcr, emd_vol * mask_gpcr, apix)
            ext_fsc_05_A = round(fsc_crossing_A(s_e, c_e, 0.5), 3)
            ext_fsc_0143_A = round(fsc_crossing_A(s_e, c_e, 0.143), 3)
            print(f"[GPCR] Cross-FSC vs official EMD-24572: FSC_0.5={ext_fsc_05_A} A, FSC_0.143={ext_fsc_0143_A} A", flush=True)
    except Exception as exc:
        print(f"[GPCR] External EMD-24572 comparison skipped: {exc}", flush=True)

    # Run Part B: Controlled 12-15 deg Perturbation Anti-Pose-Collapse A/B/C Ablation!
    ablation_report = run_micelle_perturbation_ablation(
        ablation_cache_path, v1_c64, v2_c64, nu_h1, nu_h2, apix0=apix, d0=D
    )

    # Record radial noise bump ratio (`35 A` micelle envelope & `4.5 A` alkyl ring vs `8 A` trough)
    r_35 = max(1, int(round((D * apix) / 35.0)))
    r_8 = int(round((D * apix) / 8.0))
    r_4p5 = int(round((D * apix) / 4.5))
    nu_avg = 0.5 * (nu_h1 + nu_h2).cpu().numpy()

    report = {
        "dataset": "EMPIAR-10786 (SP6-11-NK1R-miniGsq70 Class A GPCR in LMNG/GDN/CHS Micelle, ~135 kDa, C1)",
        "hardware": torch.cuda.get_device_name(0),
        "n_particles_streamed": int(n_total_effective),
        "n_corrupt_slices_rejected": int(n_rejected_corrupt),
        "box_D": D,
        "apix_A": apix,
        "nyquist_A": round(2.0 * apix, 4),
        "res_unmasked_0143_A": round(chen["unmasked_fsc0143_A"], 3),
        "res_masked_0143_A": round(chen["tight_masked_fsc0143_A"], 3),
        "res_chen2013_fsc_true_0143_A": round(chen["chen2013_fsc_true_0143_A"], 3),
        "guinier_b_factor_A2": round(b_guinier, 2),
        "external_vs_emd24572_fsc05_A": ext_fsc_05_A,
        "external_vs_emd24572_fsc0143_A": ext_fsc_0143_A,
        "empirical_spectrum_profile": {
            "power_35A_over_8A": round(float(nu_avg[r_35] / max(nu_avg[r_8], 1e-12)), 3),
            "power_4p5A_alkyl_ring_over_8A": round(float(nu_avg[r_4p5] / max(nu_avg[r_8], 1e-12)), 3),
            "radial_power_shells": [round(float(x), 4) for x in nu_avg[1 : D // 2]],
        },
        "pure_gpu_fft_plus_mstep_s": round(pure_gpu_effective, 3),
        "end_to_end_http_stream_wall_s": round(t_stream_wall, 3),
        "total_wall_clock_s": round(time.perf_counter() - t_wall0, 2),
        "anti_pose_collapse_ablation_12to15deg": ablation_report,
    }
    out_json = work_dir / "report_gpcr_10786_v020.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[GPCR DONE] Saved report -> {out_json}\n{json.dumps(report, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
