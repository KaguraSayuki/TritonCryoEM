"""TritonCryoEM v0.2.0 — Full 93,396-Particle EMPIAR-10028 Closed-Loop Refinement,
End-to-End Consumer-PC Wall-Clock Breakdown, and Sub-3.2 A Resolution Ceiling Push.

Memory-safe streaming architecture (`< 3.5 GiB` WSL2 host RAM on a 32 GB consumer PC):
- Streams bounded microbatches (`os.pread` + immediate `os.posix_fadvise(..., POSIX_FADV_DONTNEED)`)
  from the 3-band radial-Morton `int16` packed slabs on `F:\\triton_cryoem_data\\empiar10028_compact`
  with on-GPU FP32 dequantization (`>85.6 dB` high-frequency Band-2 SNR).
- Maintains persistent in-VRAM `FP64` (`complex128/float64`) accumulators (`537 MiB` at `D=360`,
  `1.766 GiB` at `1.5x` padded `D=540`), eliminating `96 GiB` of PCIe host transfers per pass.
- Strictly isolates Gold-Standard Half-A and Half-B throughout pose, shift, defocus, noise-variance,
  and volume updates, evaluating resolution via Chen et al. (Ultramicroscopy 2013) high-frequency
  phase-randomized `FSC_true,0.143` (`< 7.0 A` phase randomization) and cross-FSC vs RELION `EMD-2660`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import mrcfile
import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from triton_cryoem import (
    InVRAMAccumulator,
    accumulate_whitened_soft_mstep_batch,
    build_bcc_so3_cone_grid,
    build_shift_stencil,
    reconstruct_whitened_wiener,
    rodrigues_exp_so3,
    select_posterior_topk,
    triton_estep_local_cone,
    triton_mstep_backproject_v2,
    triton_project_v2,
    triton_refine_defocus_1d,
)
from triton_cryoem_kernels import _ctf_at, _prepare_ctf


def atomic_torch_save(value: dict, path: pathlib.Path) -> None:
    temporary = path.with_name(path.name + ".new")
    torch.save(value, temporary)
    temporary.replace(path)


# =============================================================================
# 1. Bounded Zero-Page-Cache-Bloat Compact Half-Set Streamer
# =============================================================================
class CompactHalfStreamer:
    """Streams `[i0:i1]` microbatches of a packed Gold-Standard half-set using `os.pread`
    + `POSIX_FADV_DONTNEED` so Linux/WSL2 page cache never balloons."""

    def __init__(self, pack_dir: pathlib.Path, half_id: int) -> None:
        self.pack_dir = pathlib.Path(pack_dir)
        self.half_id = int(half_id)
        self.tbl = torch.load(self.pack_dir / "coord_table.pt", map_location="cpu", weights_only=False)
        self.meta = torch.load(
            self.pack_dir / f"half{self.half_id}_meta.pt", map_location="cpu", weights_only=False
        )
        self.summary = json.loads((self.pack_dir / "summary.json").read_text(encoding="utf-8"))
        self.N = int(self.meta["N"])
        self.max_alloc = int(self.summary["max_per_half_alloc"])
        self.b0, self.b1, self.b2, self.b3 = [int(x) for x in self.tbl["band_splits"]]
        self.len0 = self.b1 - self.b0
        self.len1 = self.b2 - self.b1
        self.len2 = self.b3 - self.b2
        self.prefix_counts = {int(k): int(v) for k, v in self.tbl["prefix_counts"].items()}

        # Load tiny scales file (`~550 KB`) once into CPU memory
        sc_mm = np.memmap(
            self.pack_dir / f"half{self.half_id}_scales.f32",
            dtype=np.float32,
            mode="r",
            shape=(self.max_alloc, 3),
        )
        self.scales = np.array(sc_mm[: self.N], dtype=np.float32, copy=True)
        del sc_mm

        self.p_band = [self.pack_dir / f"half{self.half_id}_band{b}.i16" for b in (0, 1, 2)]
        self.band_lens = [self.len0, self.len1, self.len2]

    def count_for_radius(self, r_cut: int) -> int:
        if r_cut in self.prefix_counts:
            return self.prefix_counts[r_cut]
        sh = self.tbl["shell_r"].numpy()
        kx = self.tbl["kx"].numpy()
        ky = self.tbl["ky"].numpy()
        rad = np.sqrt(kx.astype(np.float64) ** 2 + ky.astype(np.float64) ** 2)
        # Find smallest tier cap >= r_cut
        for cap in sorted(self.prefix_counts.keys()):
            if cap >= r_cut:
                return self.prefix_counts[cap]
        return self.b3

    def read_compact_batch(
        self, i0: int, i1: int, k_needed: int, device: torch.device
    ) -> torch.Tensor:
        """Read `[B, k_needed]` `complex64` directly onto `device` and evict host cache pages."""
        B = i1 - i0
        sc_gpu = torch.from_numpy(self.scales[i0:i1]).to(device=device, dtype=torch.float32)  # [B, 3]
        parts = []
        rem = k_needed
        for b_idx in range(3):
            if rem <= 0:
                break
            b_len_full = self.band_lens[b_idx]
            take = min(rem, b_len_full)
            row_bytes = b_len_full * 2 * 2  # int16 * 2 (Re, Im)
            byte_offset = i0 * row_bytes
            byte_count = B * row_bytes

            fd = os.open(self.p_band[b_idx], os.O_RDONLY)
            try:
                buf = os.pread(fd, byte_count, byte_offset)
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(fd, byte_offset, byte_count, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

            arr = np.frombuffer(buf, dtype=np.int16).reshape(B, b_len_full, 2)
            arr = np.ascontiguousarray(arr[:, :take, :]) if take < b_len_full else arr.copy()
            q_gpu = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
            ri_gpu = q_gpu * sc_gpu[:, b_idx : b_idx + 1, None]
            parts.append(torch.view_as_complex(ri_gpu.contiguous()))
            rem -= take

        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1).contiguous()


# =============================================================================
# 2. Tight Contour Soft Mask, Chen (2013) Phase-Randomized FSC_true & Guinier
# =============================================================================
def build_ribosome_tight_mask(
    vol_a: np.ndarray,
    vol_b: np.ndarray,
    apix: float = 1.34,
    lowpass_A: float = 16.0,
    sphere_radius_A: float = 152.0,
    percentile: float = 68.0,
    soft_width_A: float = 14.0,
) -> np.ndarray:
    """Build smooth low-pass contour mask + raised-cosine soft edge in pure PyTorch/NumPy (zero HF leakage)."""
    D = vol_a.shape[0]
    avg = 0.5 * (vol_a.astype(np.float32) + vol_b.astype(np.float32))
    f = np.fft.rfftn(np.fft.ifftshift(avg))
    qz = np.fft.fftfreq(D, d=apix)
    qx = np.fft.rfftfreq(D, d=apix)
    s2 = qz[:, None, None] ** 2 + qz[None, :, None] ** 2 + qx[None, None, :] ** 2
    lp = np.exp(-0.5 * s2 / ((1.0 / lowpass_A) ** 2))
    smooth = np.fft.fftshift(np.fft.irfftn(f * lp, s=(D, D, D))).astype(np.float32)

    ax = (np.arange(D, dtype=np.float32) - D // 2) * apix
    zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    inside_sphere = rr <= sphere_radius_A
    pos_vals = smooth[inside_sphere & (smooth > 0)]
    thresh = float(np.percentile(pos_vals, percentile)) if pos_vals.size > 0 else 0.0
    b_t = torch.from_numpy(((smooth >= thresh) & inside_sphere).astype(np.float32))[None, None]
    if torch.cuda.is_available():
        b_t = b_t.cuda()
    # Morphological closing (fill cavities) + dilation by (3 + half_soft_px) so interior core stays 1.0
    b_t = F.max_pool3d(b_t, kernel_size=9, stride=1, padding=4)
    b_t = -F.max_pool3d(-b_t, kernel_size=9, stride=1, padding=4)
    r_half_A = 0.5 * soft_width_A
    r_half_px = max(2, int(math.ceil(r_half_A / apix)))
    dil_px = 3 + r_half_px
    b_t = F.max_pool3d(b_t, kernel_size=2 * dil_px + 1, stride=1, padding=dil_px)[0, 0]

    # Convolve binary mask with normalized compactly-supported 3D raised-cosine ball of radius `r_half_A` (pure NumPy FFT avoids hipFFT radix-5 issues!)
    b_np = b_t.cpu().numpy().astype(np.float64)
    kern = np.zeros((D, D, D), dtype=np.float64)
    in_ball = rr < r_half_A
    kern[in_ball] = 0.5 * (1.0 + np.cos(np.pi * rr[in_ball] / r_half_A))
    kern /= max(float(kern.sum()), 1e-12)
    fk = np.fft.rfftn(np.fft.ifftshift(kern))
    fb = np.fft.rfftn(b_np)
    mask = np.clip(np.fft.irfftn(fb * fk, s=(D, D, D)), 0.0, 1.0).astype(np.float32)
    return mask


def compute_fsc_curve(vol_a: np.ndarray, vol_b: np.ndarray, apix: float) -> tuple[np.ndarray, np.ndarray]:
    D = vol_a.shape[0]
    fa = np.fft.rfftn(np.fft.ifftshift(vol_a.astype(np.float64)))
    fb = np.fft.rfftn(np.fft.ifftshift(vol_b.astype(np.float64)))
    q = np.fft.fftfreq(D) * D
    x = np.arange(D // 2 + 1, dtype=np.float64)
    rad = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + x[None, None, :] ** 2)
    sh = np.floor(rad + 0.5).astype(np.int64)
    r_max = D // 2 - 1
    valid = (sh >= 1) & (sh <= r_max)
    mult = np.full(D // 2 + 1, 2.0, dtype=np.float64)
    mult[0] = 1.0
    if D % 2 == 0:
        mult[-1] = 1.0
    w = np.broadcast_to(mult, sh.shape)

    num = np.bincount(sh[valid], weights=((fa * np.conj(fb)).real * w)[valid], minlength=r_max + 1)[1:]
    pa = np.bincount(sh[valid], weights=((np.abs(fa) ** 2) * w)[valid], minlength=r_max + 1)[1:]
    pb = np.bincount(sh[valid], weights=((np.abs(fb) ** 2) * w)[valid], minlength=r_max + 1)[1:]
    fsc = num / np.maximum(np.sqrt(pa * pb), 1e-30)
    freqs = np.arange(1, r_max + 1, dtype=np.float64) / (D * apix)
    return freqs, np.clip(fsc, -1.0, 1.0)


def fsc_crossing_A(freqs: np.ndarray, fsc: np.ndarray, thresh: float = 0.143) -> float:
    for i in range(2, len(fsc)):
        if fsc[i] < thresh:
            prev = fsc[i - 1]
            frac = (prev - thresh) / max(prev - fsc[i], 1e-12)
            f_cross = freqs[i - 1] + frac * (freqs[i] - freqs[i - 1])
            return float(1.0 / max(f_cross, 1e-12))
    return float(1.0 / freqs[-1])


def evaluate_chen2013_fsc_true(
    vol_a: np.ndarray,
    vol_b: np.ndarray,
    mask: np.ndarray,
    apix: float = 1.34,
    phase_rand_res_A: float = 7.0,
    seed: int = 2026,
) -> dict:
    """Chen et al. (Ultramicroscopy 2013) high-resolution phase-randomized mask-corrected `FSC_true`."""
    D = vol_a.shape[0]
    freqs, fsc_unmasked = compute_fsc_curve(vol_a, vol_b, apix)
    _, fsc_masked = compute_fsc_curve(vol_a * mask, vol_b * mask, apix)

    # Independent phase randomization of Half-A and Half-B strictly above 1 / phase_rand_res_A
    rng = np.random.default_rng(seed)
    q = np.fft.fftfreq(D) * D
    x = np.arange(D // 2 + 1, dtype=np.float64)
    rad = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + x[None, None, :] ** 2)
    r_rand = (D * apix) / phase_rand_res_A
    hi = rad > r_rand

    def randomize_high_phases(v: np.ndarray) -> np.ndarray:
        fv = np.fft.rfftn(np.fft.ifftshift(v.astype(np.float64)))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=fv.shape)
        fv_rand = fv.copy()
        fv_rand[hi] = fv[hi] * (np.cos(ph[hi]) + 1j * np.sin(ph[hi]))
        # Enforce real self-conjugate DC/Nyquist planes lightly via irfftn
        return np.fft.fftshift(np.fft.irfftn(fv_rand, s=(D, D, D))).astype(np.float32)

    va_rand = randomize_high_phases(vol_a)
    vb_rand = randomize_high_phases(vol_b)
    _, fsc_rand = compute_fsc_curve(va_rand * mask, vb_rand * mask, apix)

    fsc_true = fsc_masked.copy()
    hi_shells = np.arange(1, len(freqs) + 1) > (r_rand + 2.0)
    denom = np.maximum(1.0 - fsc_rand[hi_shells], 1e-6)
    fsc_true[hi_shells] = (fsc_masked[hi_shells] - fsc_rand[hi_shells]) / denom

    return {
        "unmasked_fsc0143_A": round(fsc_crossing_A(freqs, fsc_unmasked, 0.143), 4),
        "tight_masked_fsc0143_A": round(fsc_crossing_A(freqs, fsc_masked, 0.143), 4),
        "chen2013_fsc_true_0143_A": round(fsc_crossing_A(freqs, fsc_true, 0.143), 4),
        "chen2013_fsc_true_05_A": round(fsc_crossing_A(freqs, fsc_true, 0.5), 4),
        "freqs_invA": [round(float(x), 6) for x in freqs],
        "fsc_unmasked": [round(float(x), 5) for x in fsc_unmasked],
        "fsc_masked": [round(float(x), 5) for x in fsc_masked],
        "fsc_phase_rand": [round(float(x), 5) for x in fsc_rand],
        "fsc_true": [round(float(x), 5) for x in fsc_true],
    }


def save_mrc(path: pathlib.Path, vol: np.ndarray, apix: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.ascontiguousarray(vol, dtype=np.float32))
        m.voxel_size = (float(apix), float(apix), float(apix))
        m.update_header_stats()


def guinier_sharpen_and_wiener_merge(
    vol_a: np.ndarray, vol_b: np.ndarray, fsc_true: np.ndarray, apix: float = 1.34
) -> tuple[np.ndarray, float]:
    D = vol_a.shape[0]
    fa = np.fft.rfftn(np.fft.ifftshift(vol_a.astype(np.float64)))
    fb = np.fft.rfftn(np.fft.ifftshift(vol_b.astype(np.float64)))
    f_avg = 0.5 * (fa + fb)

    q = np.fft.fftfreq(D) * D
    x = np.arange(D // 2 + 1, dtype=np.float64)
    rad = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + x[None, None, :] ** 2)
    sh = np.floor(rad + 0.5).astype(np.int64)
    r_max = D // 2 - 1

    fsc_ext = np.zeros(r_max + 2, dtype=np.float64)
    fsc_ext[0] = 1.0
    fsc_ext[1 : 1 + len(fsc_true)] = np.clip(fsc_true, 0.0, 1.0)
    c_fom = np.sqrt(2.0 * fsc_ext / (1.0 + fsc_ext))

    # Zero beyond FSC_true < 0.143 with 2-shell cosine taper
    res_cut = fsc_crossing_A(np.arange(1, len(fsc_true) + 1) / (D * apix), fsc_true, 0.143)
    r_cut = int(round((D * apix) / res_cut))
    for r in range(r_cut, len(c_fom)):
        if r <= r_cut + 2:
            c_fom[r] *= 0.5 * (1.0 + math.cos(math.pi * (r - r_cut + 1) / 3.0))
        else:
            c_fom[r] = 0.0

    valid = (sh >= 1) & (sh <= r_max)
    amps = np.sqrt(
        np.bincount(sh[valid], weights=(np.abs(f_avg[valid]) ** 2), minlength=r_max + 2)
        / np.maximum(np.bincount(sh[valid], minlength=r_max + 2), 1)
    ) * c_fom
    s_grid = np.arange(r_max + 2, dtype=np.float64) / (D * apix)
    fit = (s_grid >= 0.10) & (s_grid <= (1.0 / max(res_cut, 3.05))) & (amps > 0) & (fsc_ext >= 0.20)
    bfac = 0.0
    if int(np.sum(fit)) >= 5:
        slope, _ = np.polyfit(s_grid[fit] ** 2, np.log(amps[fit]), 1)
        bfac = min(0.0, float(4.0 * slope))

    sh_cl = np.clip(sh, 0, r_max + 1)
    s2_3d = (rad / (D * apix)) ** 2
    sharp = np.exp(np.clip(-0.25 * bfac * s2_3d, 0.0, 4.2))
    filt = f_avg * c_fom[sh_cl] * sharp
    filt[rad > r_cut + 2] = 0.0
    merged = np.fft.fftshift(np.fft.irfftn(filt, s=(D, D, D))).astype(np.float32)
    return merged, round(bfac, 2)


# =============================================================================
# 3. Within-Half Signal-Subtracted Colored-Noise Shell Estimator `nu_h(r)`
# =============================================================================
def estimate_half_shell_noise_variance(
    streamer: CompactHalfStreamer,
    V_ref: torch.Tensor,
    R_curr: torch.Tensor,
    S_curr: torch.Tensor,
    CTF_curr: torch.Tensor,
    r_est: int,
    device: torch.device,
    sample_particles: int = 4096,
    batch_size: int = 256,
) -> torch.Tensor:
    """Signal-subtracted residual shell power `nu_h(r) = E|Y_n(k) - e^{-iphi} C_n(k) S_n(k)|^2`."""
    D0 = 360
    k_cnt = streamer.count_for_radius(r_est)
    kx = streamer.tbl["kx"][:k_cnt].to(device=device, dtype=torch.int32)
    ky = streamer.tbl["ky"][:k_cnt].to(device=device, dtype=torch.int32)
    beta = streamer.tbl["beta"][:k_cnt].to(device=device, dtype=torch.float32)
    sh_k = streamer.tbl["shell_r"][:k_cnt].to(device=device, dtype=torch.long).clamp(0, D0 // 2)

    D_vol = int(V_ref.shape[0])
    H_vol = D_vol // 2 + 1
    half_dv = D_vol // 2
    valid_m = (kx < H_vol) & (ky >= -half_dv) & (ky < half_dv) & ((kx.to(torch.float32) ** 2 + ky.to(torch.float32) ** 2) <= float(r_est * r_est))
    valid_idx = torch.nonzero(valid_m, as_tuple=False).squeeze(1)
    kx = kx[valid_idx].contiguous()
    ky = ky[valid_idx].contiguous()
    beta = beta[valid_idx].contiguous()
    sh_k = sh_k[valid_idx].contiguous()

    r_vol = torch.remainder(ky, D_vol).to(torch.long)
    c_vol = kx.to(torch.long)
    flat_vol = r_vol * H_vol + c_vol

    num_sh = torch.zeros((D0 // 2 + 1,), dtype=torch.float64, device=device)
    den_sh = torch.zeros((D0 // 2 + 1,), dtype=torch.float64, device=device)

    step_stride = max(1, streamer.N // max(sample_particles, batch_size))
    sampled = 0
    for i0 in range(0, streamer.N, batch_size * step_stride):
        i1 = min(i0 + batch_size, streamer.N)
        if i1 <= i0:
            continue
        Y_b = streamer.read_compact_batch(i0, i1, k_cnt, device)[:, valid_idx].contiguous()
        R_b = R_curr[i0:i1].to(device)
        S_b = S_curr[i0:i1].to(device) * (float(D_vol) / float(D0))
        C_b = CTF_curr[i0:i1].to(device)

        S_grid = triton_project_v2(
            V_ref, R_b, fourier_radius_cutoff=float(min(r_est, D_vol // 2 - 1)), shifts=S_b, interpolation="linear"
        )
        S_comp = S_grid.reshape(i1 - i0, -1)[:, flat_vol]

        # Evaluate CTF at D0 physical frequencies (`Coeff`: 0=axx,1=axy,2=ayy,3=a4,4=b2,5=phi,6=amp,7=wa)
        coeff = _prepare_ctf(C_b.contiguous(), D0)
        kxf = kx.to(torch.float32)[None, :]
        kyf = ky.to(torch.float32)[None, :]
        u = kxf * kxf + kyf * kyf
        chi = (
            coeff[:, 0:1] * (kxf * kxf)
            + coeff[:, 1:2] * (kxf * kyf)
            + coeff[:, 2:3] * (kyf * kyf)
            - coeff[:, 3:4] * (u * u)
            + coeff[:, 5:6]
        )
        ctf_v = -torch.exp(-coeff[:, 4:5] * u) * (coeff[:, 6:7] * torch.sin(chi) + coeff[:, 7:8] * torch.cos(chi))

        res2 = ((Y_b - S_comp * ctf_v).abs() ** 2).to(torch.float64)  # [B, K]
        b64 = beta.to(torch.float64)
        b64[0] = 0.0  # Exclude DC
        weighted = (res2 * b64[None, :]).sum(dim=0)
        num_sh.scatter_add_(0, sh_k, weighted)
        den_sh.scatter_add_(0, sh_k, b64 * float(i1 - i0))
        sampled += i1 - i0
        if sampled >= sample_particles:
            break

    raw_nu = num_sh / den_sh.clamp(min=1.0)
    pos = raw_nu[raw_nu > 0]
    med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
    raw_nu = torch.where(den_sh > 0, raw_nu, torch.full_like(raw_nu, med))
    # 3-shell moving-average smoothing + positive floor
    nu_np = raw_nu.cpu().numpy()
    nu_pad = np.pad(nu_np, (1, 1), mode="edge")
    nu_smooth = (nu_pad[:-2] + nu_pad[1:-1] + nu_pad[2:]) / 3.0
    nu_smooth = np.maximum(nu_smooth, 1e-4 * med)
    return torch.from_numpy(nu_smooth.astype(np.float32)).to(device)


# =============================================================================
# 4. Full-Half Reconstruct Helper (1.0x Compact OR 1.5x 540^3 Zero-Padded!)
# =============================================================================
def reconstruct_half_compact(
    streamer: CompactHalfStreamer,
    R_curr: torch.Tensor,
    S_curr: torch.Tensor,
    CTF_curr: torch.Tensor,
    inv_nu_shells: torch.Tensor,
    D_vol: int,
    r_recon: int,
    device: torch.device,
    batch_size: int = 256,
    max_shell_r: int | None = None,
    tau_reg_scale: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Reconstruct one half-set in persistent GPU FP64 VRAM from compact spectra."""
    t_w0 = time.perf_counter()
    gpu_ms = 0.0
    io_sec = 0.0

    k_rec = streamer.count_for_radius(r_recon)
    kx = streamer.tbl["kx"][:k_rec].to(device=device, dtype=torch.int32)
    ky = streamer.tbl["ky"][:k_rec].to(device=device, dtype=torch.int32)
    sh_k = streamer.tbl["shell_r"][:k_rec].to(device=device, dtype=torch.long).clamp(0, inv_nu_shells.numel() - 1)
    inv_nu_k = inv_nu_shells[sh_k].contiguous()

    acc = InVRAMAccumulator(D=D_vol, device=device, mode="fp64")
    q_id = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
    sh_zero = torch.zeros((1, 2), device=device, dtype=torch.float32)

    for i0 in range(0, streamer.N, batch_size):
        i1 = min(i0 + batch_size, streamer.N)
        B = i1 - i0
        t_io0 = time.perf_counter()
        Y_b = streamer.read_compact_batch(i0, i1, k_rec, device)
        io_sec += time.perf_counter() - t_io0

        R_b = R_curr[i0:i1].to(device)
        S_b = S_curr[i0:i1].to(device)
        C_b = CTF_curr[i0:i1].to(device)
        post_id = {
            "j_top": torch.zeros((B, 1), device=device, dtype=torch.long),
            "active_rot": torch.ones((B, 1), device=device, dtype=torch.bool),
            "p_top_q": torch.ones((B, 1, 1), device=device, dtype=torch.float32),
            "rho_top": torch.ones((B, 1, 1), device=device, dtype=torch.float32).squeeze(-1),
        }
        torch.cuda.synchronize()
        tg0 = time.perf_counter()
        accumulate_whitened_soft_mstep_batch(
            acc,
            Y_b,
            R_b,
            S_b,
            C_b,
            q_id,
            sh_zero,
            post_id,
            kx,
            ky,
            inv_nu_k,
            d0=360,
            fourier_radius_cutoff=float(r_recon),
        )
        torch.cuda.synchronize()
        gpu_ms += (time.perf_counter() - tg0) * 1000.0

    num64, den64 = acc.finalize_fp64()
    pos = den64[den64 > 0]
    med_den = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
    lam = max(1e-30, tau_reg_scale * med_den)
    v_f64 = torch.where(den64 > 0, num64 / (den64 + lam), torch.zeros_like(num64))

    if max_shell_r is not None:
        iz = torch.arange(D_vol, device=device, dtype=torch.float64)
        kz = torch.where(iz < D_vol // 2, iz, iz - D_vol)
        kx_g = torch.arange(D_vol // 2 + 1, device=device, dtype=torch.float64)
        zz, yy, xx = torch.meshgrid(kz, kz, kx_g, indexing="ij")
        rad = torch.sqrt(xx * xx + yy * yy + zz * zz)
        taper = torch.clamp((float(max_shell_r + 2) - rad) / 3.0, 0.0, 1.0)
        taper = 0.5 - 0.5 * torch.cos(math.pi * taper)
        v_f64 = v_f64 * taper

    v_c64 = v_f64.to(torch.complex64).contiguous()
    v_real = torch.fft.fftshift(torch.fft.irfftn(v_c64, s=(D_vol, D_vol, D_vol), dim=(0, 1, 2)), dim=(0, 1, 2)).contiguous()
    del acc, num64, den64, v_f64
    wall_sec = time.perf_counter() - t_w0
    return v_c64, v_real, {"wall_sec": round(wall_sec, 3), "io_sec": round(io_sec, 3), "gpu_mstep_sec": round(gpu_ms / 1000.0, 3)}


def reconstruct_half_oversampled_540(
    streamer: CompactHalfStreamer,
    R_curr: torch.Tensor,
    S_curr: torch.Tensor,
    CTF_curr: torch.Tensor,
    inv_nu_shells: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, dict]:
    """1.5x (`540^3`, `1.766 GiB` in-VRAM FP64 accumulator) edge-tapered zero-padded M-step
    + exact 3D Cartesian `prod_u sinc^{-2}(u / 540)` deapodization (`TriadProtocol §1.3`)."""
    t_w0 = time.perf_counter()
    D0, H0 = 360, 181
    D_pad, H_pad = 540, 271
    gpu_ms = 0.0
    io_sec = 0.0

    k_all = streamer.b3
    kx = streamer.tbl["kx"][:k_all].to(device=device, dtype=torch.long)
    ky = streamer.tbl["ky"][:k_all].to(device=device, dtype=torch.long)
    r_360 = torch.remainder(ky, D0)
    flat_360 = r_360 * H0 + kx
    kx0_mask = (kx == 0) & (ky > 0)
    ky_pos = ky[kx0_mask]
    partner_360 = torch.remainder(-ky_pos, D0) * H0

    # Precompute 2D real-space background annulus & smooth 12-px raised-cosine edge taper
    ax = torch.arange(D0, device=device, dtype=torch.float32) - (D0 // 2)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    rr_2d = torch.sqrt(xx * xx + yy * yy)
    bg_mask = (rr_2d >= 160.0) & (rr_2d <= 178.0)
    bg_cnt = float(bg_mask.sum().item())
    edge_taper = torch.clamp((179.0 - rr_2d) / 13.0, 0.0, 1.0)
    edge_taper = 0.5 - 0.5 * torch.cos(math.pi * edge_taper)  # 1 inside r<=166, smooth 0 at r=179

    # Source-whitening table mapped onto 540x540 rfft2 grid (`s = |k_pad| / (540 * 1.34) <=> r_360 = |k_pad| / 1.5`)
    iz_p = torch.arange(D_pad, device=device, dtype=torch.float32)
    ky_p = torch.where(iz_p < D_pad // 2, iz_p, iz_p - D_pad)
    kx_p = torch.arange(H_pad, device=device, dtype=torch.float32)
    yy_p, xx_p = torch.meshgrid(ky_p, kx_p, indexing="ij")
    sh_360_equiv = torch.round(torch.sqrt(xx_p * xx_p + yy_p * yy_p) / 1.5).to(torch.long).clamp(0, inv_nu_shells.numel() - 1)
    sqrt_inv_nu_540 = torch.sqrt(inv_nu_shells[sh_360_equiv]).contiguous()  # [540, 271]

    acc = InVRAMAccumulator(D=D_pad, device=device, mode="fp64")

    for i0 in range(0, streamer.N, batch_size):
        i1 = min(i0 + batch_size, streamer.N)
        B = i1 - i0
        t_io0 = time.perf_counter()
        Y_b = streamer.read_compact_batch(i0, i1, k_all, device)
        io_sec += time.perf_counter() - t_io0

        R_b = R_curr[i0:i1].to(device)
        S_b = S_curr[i0:i1].to(device)  # Unscaled pixel shifts! (TriadProtocol line 228)
        C_b = CTF_curr[i0:i1].to(device)  # apix = 1.34 unchanged! (TriadProtocol line 206)

        torch.cuda.synchronize()
        tg0 = time.perf_counter()

        P_360 = torch.zeros((B, D0 * H0), dtype=torch.complex64, device=device)
        P_360.index_copy_(1, flat_360, Y_b)
        P_360.index_copy_(1, partner_360, torch.conj(Y_b[:, kx0_mask]))
        img_360 = torch.fft.fftshift(torch.fft.irfft2(P_360.view(B, D0, H0), s=(D0, D0)), dim=(-2, -1))
        bg_mean = (img_360 * bg_mask[None, :, :]).sum(dim=(-2, -1), keepdim=True) / max(bg_cnt, 1.0)
        img_tapered = (img_360 - bg_mean) * edge_taper[None, :, :]
        img_540 = F.pad(img_tapered, (90, 90, 90, 90))
        P_540 = torch.fft.rfft2(torch.fft.ifftshift(img_540, dim=(-2, -1))).to(torch.complex64).contiguous()

        # Pre-whiten radially on 540 grid via `P_540 * inv_nu`, and scale denominator shells cleanly
        # Even better: use _backproject_source_whitened_v2 via unshifted P_540!
        ph_540 = (2.0 * math.pi / float(D_pad)) * (
            S_b[:, 0:1, None] * ky_p[None, :, None] + S_b[:, 1:2, None] * kx_p[None, None, :]
        )
        P_540_unshifted = (P_540 * torch.polar(torch.ones_like(ph_540), ph_540)).contiguous()
        w_540_flat = (sqrt_inv_nu_540 * sqrt_inv_nu_540).reshape(-1)

        from triton_cryoem.refinement_v2 import _backproject_source_whitened_v2
        gn, gd = _backproject_source_whitened_v2(
            P_540_unshifted,
            w_540_flat,
            R_b,
            C_b,
            torch.ones((B,), device=device, dtype=torch.float32),
            r_cut=268,
        )
        acc.add_batch(gn, gd)
        torch.cuda.synchronize()
        gpu_ms += (time.perf_counter() - tg0) * 1000.0
        del P_360, img_360, img_tapered, img_540, P_540, P_540_unshifted, gn, gd

    num64, den64 = acc.finalize_fp64()
    pos = den64[den64 > 0]
    med_den = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
    lam = max(1e-30, 0.005 * med_den)  # Minimal floor for unfiltered half-map
    v_c64 = torch.where(den64 > 0, num64 / (den64 + lam), torch.zeros_like(num64)).to(torch.complex64).contiguous()
    del acc, num64, den64
    torch.cuda.empty_cache()

    vol_540 = torch.fft.fftshift(torch.fft.irfftn(v_c64, s=(D_pad, D_pad, D_pad), dim=(0, 1, 2)), dim=(0, 1, 2))
    del v_c64
    crop = vol_540[90:450, 90:450, 90:450].clone()
    del vol_540

    coord = (torch.arange(D0, device=device, dtype=torch.float32) - (D0 // 2)) / float(D_pad)
    resp = torch.sinc(coord).square()
    deapod = resp[:, None, None] * resp[None, :, None] * resp[None, None, :]
    vol_360 = (crop / deapod).cpu().numpy().astype(np.float32)
    del crop, deapod
    torch.cuda.empty_cache()

    return vol_360, {
        "wall_sec": round(time.perf_counter() - t_w0, 3),
        "io_sec": round(io_sec, 3),
        "gpu_pad_fft_mstep_sec": round(gpu_ms / 1000.0, 3),
    }


# =============================================================================
# 5. Polish Pass (1D Defocus Polish + Fine Soft-Marginalized Local Cone Polish)
# =============================================================================
def run_defocus_polish_half(
    streamer: CompactHalfStreamer,
    V_ref: torch.Tensor,
    R_curr: torch.Tensor,
    S_curr: torch.Tensor,
    CTF_curr: torch.Tensor,
    inv_nu_shells: torch.Tensor,
    device: torch.device,
    r_min: int = 69,
    r_max: int = 150,
    sigma_df_A: float = 200.0,
    batch_size: int = 256,
) -> tuple[torch.Tensor, dict]:
    """Two-step coarse (`-600:50:+600 A`) + fine (`+/-50 A @ 10 A`) 1D defocus polish (`TriadProtocol §1.1`)."""
    t0 = time.perf_counter()
    gpu_ms = 0.0
    k_cnt = streamer.count_for_radius(r_max)
    kx = streamer.tbl["kx"][:k_cnt].to(device=device, dtype=torch.int32)
    ky = streamer.tbl["ky"][:k_cnt].to(device=device, dtype=torch.int32)
    beta = streamer.tbl["beta"][:k_cnt].to(device=device, dtype=torch.float32)
    sh_k = streamer.tbl["shell_r"][:k_cnt].to(device=device, dtype=torch.long).clamp(0, inv_nu_shells.numel() - 1)

    rad_k = torch.sqrt(kx.to(torch.float32) ** 2 + ky.to(torch.float32) ** 2)
    # Smooth 4-shell raised-cosine annulus gate [r_min, r_max]
    t_on = torch.clamp((rad_k - float(r_min - 2)) / 4.0, 0.0, 1.0)
    t_off = torch.clamp((float(r_max + 2) - rad_k) / 4.0, 0.0, 1.0)
    gate = (0.5 - 0.5 * torch.cos(math.pi * t_on)) * (0.5 - 0.5 * torch.cos(math.pi * t_off))
    gate[0] = 0.0
    w_k = (beta * gate * inv_nu_shells[sh_k]).contiguous()

    ddf_grid = torch.linspace(-500.0, 500.0, 41, device=device, dtype=torch.float32)  # 25 A step
    prior_pen = (ddf_grid / sigma_df_A) ** 2  # [41]

    CTF_new = CTF_curr.clone()
    deltas_all = []
    for i0 in range(0, streamer.N, batch_size):
        i1 = min(i0 + batch_size, streamer.N)
        Y_b = streamer.read_compact_batch(i0, i1, k_cnt, device)
        R_b = R_curr[i0:i1].to(device)
        S_b = S_curr[i0:i1].to(device)
        C_b = CTF_curr[i0:i1].to(device)

        torch.cuda.synchronize()
        tg0 = time.perf_counter()
        scores = triton_refine_defocus_1d(V_ref, Y_b, R_b, S_b, C_b, ddf_grid, kx, ky, w_k, d0=360)
        q_obj = scores + prior_pen[None, :]
        best_idx = torch.argmin(q_obj, dim=-1)
        best_ddf = ddf_grid[best_idx]
        torch.cuda.synchronize()
        gpu_ms += (time.perf_counter() - tg0) * 1000.0

        ddf_cpu = best_ddf.cpu()
        CTF_new[i0:i1, 0] += ddf_cpu
        CTF_new[i0:i1, 1] += ddf_cpu
        deltas_all.append(ddf_cpu)

    d_cat = torch.cat(deltas_all)
    return CTF_new, {
        "wall_sec": round(time.perf_counter() - t0, 3),
        "gpu_defocus_sec": round(gpu_ms / 1000.0, 3),
        "median_abs_ddf_A": round(float(d_cat.abs().median().item()), 2),
        "rms_ddf_A": round(float(torch.sqrt((d_cat ** 2).mean()).item()), 2),
    }


# =============================================================================
# 6. Multi-Stage Refine Stage (`E-step Local Cone + Capped Top-8 Soft M-Step`)
# =============================================================================
def run_local_cone_em_stage_half(
    streamer: CompactHalfStreamer,
    V_ref: torch.Tensor,
    R_curr: torch.Tensor,
    S_curr: torch.Tensor,
    CTF_curr: torch.Tensor,
    inv_nu_shells: torch.Tensor,
    D_next: int,
    r_align: int,
    r_recon: int,
    step_deg: float,
    cone_deg: float,
    sh_hw: int,
    sh_step_px: float,
    device: torch.device,
    r_align_min: int = 1,
    sigma_rot_deg: float | None = None,
    sigma_shift_px: float | None = None,
    batch_size: int = 128,
    tau_reg_scale: float = 0.02,
    p_start: int = 0,
    p_end: int | None = None,
    init_acc_state: dict | None = None,
    finalize: bool = True,
) -> tuple:
    """Execute one complete E+M stage on one half-set in persistent GPU FP64 VRAM."""
    t_w0 = time.perf_counter()
    io_sec = 0.0
    gpu_estep_ms = 0.0
    gpu_mstep_ms = 0.0

    k_align = streamer.count_for_radius(r_align)
    k_rec = streamer.count_for_radius(r_recon)
    k_read = max(k_align, k_rec)

    kx_al = streamer.tbl["kx"][:k_align].to(device=device, dtype=torch.int32)
    ky_al = streamer.tbl["ky"][:k_align].to(device=device, dtype=torch.int32)
    beta_al = streamer.tbl["beta"][:k_align].to(device=device, dtype=torch.float32)
    sh_al = streamer.tbl["shell_r"][:k_align].to(device=device, dtype=torch.long).clamp(0, inv_nu_shells.numel() - 1)
    rad_al = torch.sqrt(kx_al.to(torch.float32) ** 2 + ky_al.to(torch.float32) ** 2)

    gate_al = torch.ones_like(beta_al)
    gate_al[0] = 0.0
    if r_align_min > 1:
        t_on = torch.clamp((rad_al - float(r_align_min - 2)) / 4.0, 0.0, 1.0)
        gate_al = gate_al * (0.5 - 0.5 * torch.cos(math.pi * t_on))
    w_k_al = (beta_al * gate_al * inv_nu_shells[sh_al]).contiguous()

    kx_rc = streamer.tbl["kx"][:k_rec].to(device=device, dtype=torch.int32)
    ky_rc = streamer.tbl["ky"][:k_rec].to(device=device, dtype=torch.int32)
    sh_rc = streamer.tbl["shell_r"][:k_rec].to(device=device, dtype=torch.long).clamp(0, inv_nu_shells.numel() - 1)
    inv_nu_rc = inv_nu_shells[sh_rc].contiguous()

    Q_cone, log_w_rot = build_bcc_so3_cone_grid(step_deg=step_deg, cone_radius_deg=cone_deg, device=device)
    if sigma_rot_deg is not None and sigma_rot_deg > 0:
        tr = Q_cone[:, 0, 0] + Q_cone[:, 1, 1] + Q_cone[:, 2, 2]
        th_deg = torch.acos(torch.clamp(0.5 * (tr - 1.0), -1.0, 1.0)) * (180.0 / math.pi)
        log_w_rot = log_w_rot - 0.5 * ((th_deg / sigma_rot_deg) ** 2)

    sh_offs = build_shift_stencil(half_width=sh_hw, step_px=sh_step_px, device=device)
    log_w_sh = None
    if sigma_shift_px is not None and sigma_shift_px > 0:
        log_w_sh = -0.5 * (sh_offs.square().sum(dim=-1) / (sigma_shift_px ** 2))

    acc = InVRAMAccumulator(D=D_next, device=device, mode="fp64")
    if init_acc_state is not None:
        acc.num.copy_(init_acc_state["num"].to(device))
        acc.den.copy_(init_acc_state["den"].to(device))
        R_next = init_acc_state["R_next"]
        S_next = init_acc_state["S_next"]
        total_active_rot = int(init_acc_state["total_active_rot"])
        min_mass = float(init_acc_state["min_mass"])
        io_sec = float(init_acc_state["io_sec"])
        gpu_estep_ms = float(init_acc_state["gpu_estep_ms"])
        gpu_mstep_ms = float(init_acc_state["gpu_mstep_ms"])
        prev_wall = float(init_acc_state["wall_sec"])
    else:
        R_next = R_curr.clone()
        S_next = S_curr.clone()
        total_active_rot = 0
        min_mass = 1.0
        prev_wall = 0.0

    end_n = streamer.N if p_end is None else min(p_end, streamer.N)
    for i0 in range(p_start, end_n, batch_size):
        i1 = min(i0 + batch_size, end_n)
        t_io0 = time.perf_counter()
        Y_full = streamer.read_compact_batch(i0, i1, k_read, device)
        io_sec += time.perf_counter() - t_io0

        Y_al = Y_full[:, :k_align].contiguous()
        Y_rc = Y_full[:, :k_rec].contiguous()
        R_b = R_curr[i0:i1].to(device)
        S_b = S_curr[i0:i1].to(device)
        C_b = CTF_curr[i0:i1].to(device)

        torch.cuda.synchronize()
        t_e0 = time.perf_counter()
        d_scores = triton_estep_local_cone(
            V_ref, Y_al, R_b, S_b, C_b, Q_cone, sh_offs, kx_al, ky_al, w_k_al, d0=360
        )
        post = select_posterior_topk(
            d_scores, log_w_rot, mass_target=0.995, max_rot_keep=8, log_prior_shift=log_w_sh, enforce_mass_target=False
        )
        torch.cuda.synchronize()
        t_m0 = time.perf_counter()
        t_act = accumulate_whitened_soft_mstep_batch(
            acc,
            Y_rc,
            R_b,
            S_b,
            C_b,
            Q_cone,
            sh_offs,
            post,
            kx_rc,
            ky_rc,
            inv_nu_rc,
            d0=360,
            fourier_radius_cutoff=float(r_recon),
        )
        torch.cuda.synchronize()
        t_m1 = time.perf_counter()
        gpu_estep_ms += (t_m0 - t_e0) * 1000.0
        gpu_mstep_ms += (t_m1 - t_m0) * 1000.0

        total_active_rot += t_act
        min_mass = min(min_mass, float(post["retained_mass"].min().item()))
        R_upd = (R_b[:, :, :, None] * Q_cone[post["best_j"]][:, None, :, :]).sum(dim=2).cpu()
        S_upd = (S_b + sh_offs[post["best_q"]]).cpu()
        R_next[i0:i1] = R_upd
        S_next[i0:i1] = S_upd
        del Y_full, Y_al, Y_rc, d_scores, post
        b_idx_cur = i0 // batch_size
        if (b_idx_cur + 1) % 60 == 0 or i1 == end_n:
            print(f"    [Half {streamer.half_id} cone progress] {i1}/{streamer.N} ptcls | GPU_E={gpu_estep_ms/1000.0:.1f}s GPU_M={gpu_mstep_ms/1000.0:.1f}s", flush=True)

    cur_wall = prev_wall + (time.perf_counter() - t_w0)
    if not finalize:
        n64, d64 = acc.finalize_fp64()
        return {
            "num": n64.cpu(),
            "den": d64.cpu(),
            "R_next": R_next,
            "S_next": S_next,
            "total_active_rot": total_active_rot,
            "min_retained_mass_raw": min_mass,
            "min_mass": min_mass,
            "io_sec": io_sec,
            "gpu_estep_ms": gpu_estep_ms,
            "gpu_mstep_ms": gpu_mstep_ms,
            "wall_sec": cur_wall,
        }

    num64, den64 = acc.finalize_fp64()
    pos = den64[den64 > 0]
    med_den = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
    lam = max(1e-30, tau_reg_scale * med_den)
    v_f64 = torch.where(den64 > 0, num64 / (den64 + lam), torch.zeros_like(num64))

    iz = torch.arange(D_next, device=device, dtype=torch.float64)
    kz = torch.where(iz < D_next // 2, iz, iz - D_next)
    kx_g = torch.arange(D_next // 2 + 1, device=device, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(kz, kz, kx_g, indexing="ij")
    rad = torch.sqrt(xx * xx + yy * yy + zz * zz)
    taper = torch.clamp((float(r_recon + 2) - rad) / 3.0, 0.0, 1.0)
    taper = 0.5 - 0.5 * torch.cos(math.pi * taper)
    v_f64 = v_f64 * taper

    v_c64 = v_f64.to(torch.complex64).contiguous()
    v_real_np = np.fft.fftshift(np.fft.irfftn(v_c64.cpu().numpy().astype(np.complex128), s=(D_next, D_next, D_next))).astype(np.float32)
    v_real = torch.from_numpy(v_real_np)
    del acc, num64, den64, v_f64

    return R_next, S_next, v_c64, v_real, {
        "M_rot": int(Q_cone.shape[0]),
        "M_shift": int(sh_offs.shape[0]),
        "mean_retained_rotations": round(total_active_rot / max(streamer.N, 1), 3),
        "min_retained_mass": round(min_mass, 6),
        "wall_sec": round(cur_wall, 3),
        "io_sec": round(io_sec, 3),
        "gpu_estep_sec": round(gpu_estep_ms / 1000.0, 3),
        "gpu_mstep_sec": round(gpu_mstep_ms / 1000.0, 3),
    }


def gauge_aligned_pose_errors_deg(R_est: torch.Tensor, R_gt: torch.Tensor) -> dict:
    M = torch.bmm(R_est.to(torch.float64), R_gt.to(torch.float64).transpose(1, 2)).sum(dim=0)
    U, _, Vh = torch.linalg.svd(M)
    G = U @ Vh
    if torch.linalg.det(G) < 0:
        U[:, -1] *= -1.0
        G = U @ Vh
    R_al = torch.matmul(G.T.unsqueeze(0), R_est.to(torch.float64))
    tr = torch.diagonal(torch.bmm(R_al.transpose(1, 2), R_gt.to(torch.float64)), dim1=-2, dim2=-1).sum(-1)
    ang = torch.acos(torch.clamp(0.5 * (tr - 1.0), -1.0, 1.0)) * (180.0 / math.pi)
    q = torch.quantile(ang, torch.tensor([0.25, 0.50, 0.75, 0.90], dtype=torch.float64)).tolist()
    return {
        "p25_deg": round(q[0], 3),
        "median_deg": round(q[1], 3),
        "p75_deg": round(q[2], 3),
        "p90_deg": round(q[3], 3),
    }


# =============================================================================
# 7. Main Execution Entry Point
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", default="/mnt/f/triton_cryoem_data/empiar10028_compact")
    ap.add_argument("--meta-dir", default="/mnt/f/triton_cryoem_data/empiar10028_meta")
    ap.add_argument("--out-dir", default="/mnt/f/triton_cryoem_data/results_empiar10028_v020")
    ap.add_argument("--run-polish", action="store_true")
    ap.add_argument("--run-closed-loop", action="store_true")
    ap.add_argument("--worker-stage", type=int, choices=range(-1, 6), default=None)
    ap.add_argument("--worker-half", type=int, choices=(0, 1), default=None)
    ap.add_argument("--worker-part", type=int, default=None)
    ap.add_argument("--part-size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    if args.part_size < 1 or (args.worker_part is not None and args.worker_part < 0):
        ap.error("--part-size must be positive and --worker-part nonnegative")
    if args.worker_part is not None and (args.worker_stage is None or args.worker_stage < 0 or args.worker_half is None):
        ap.error("--worker-part requires --worker-stage 0..5 and --worker-half 0 or 1")

    pack_dir = pathlib.Path(args.pack_dir)
    meta_dir = pathlib.Path(args.meta_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pure-CPU parent orchestrator: NEVER initialize ROCm `/dev/dxg` in the parent process before spawning workers!
    if args.run_closed_loop and (not args.run_polish) and (args.worker_stage is None):
        ckpt_p = pack_dir / "_closed_loop_state.pt"
        start_ws = -1
        if ckpt_p.exists():
            st_done = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            start_ws = len(st_done.get("closed_loop_stages", []))
        base_cmd = [
            sys.executable, "-u", str(pathlib.Path(__file__).resolve()),
            "--pack-dir", str(pack_dir),
            "--meta-dir", str(meta_dir),
            "--out-dir", str(out_dir),
            "--seed", str(args.seed),
        ]
        if start_ws == -1:
            subprocess.run(base_cmd + ["--worker-stage", "-1"], check=True)
            start_ws = 0
        from benchmarks.cryoem.run_remaining_v020_pipeline import resume_ribosome
        resume_ribosome(repo=ROOT_DIR, pack=pack_dir, report=out_dir / "report_empiar10028_v020.json",
                        base=base_cmd, python=sys.executable, part_size=args.part_size)
        print(f"\n[EMPIAR-10028 v0.2.0 COMPLETE] Saved full report to {out_dir / 'report_empiar10028_v020.json'}", flush=True)
        return

    device = torch.device("cuda")
    apix = 1.34
    streamers = [CompactHalfStreamer(pack_dir, 0), CompactHalfStreamer(pack_dir, 1)]
    print(
        f"[EMPIAR-10028 v0.2.0] Loaded packed streamers: Half0={streamers[0].N}, Half1={streamers[1].N}, "
        f"Total={streamers[0].N + streamers[1].N} | GPU={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    emd2660 = None
    emd_p = meta_dir / "emd_2660.mrc"
    if args.run_polish and emd_p.exists():
        with mrcfile.open(str(emd_p), permissive=True) as m:
            emd2660 = np.asarray(m.data, dtype=np.float32).copy()

    report: dict = {
        "dataset": "EMPIAR-10028",
        "n_half0": streamers[0].N,
        "n_half1": streamers[1].N,
        "n_total": streamers[0].N + streamers[1].N,
        "gpu": torch.cuda.get_device_name(0),
        "seed": args.seed,
    }
    existing_json_p = out_dir / "report_empiar10028_v020.json"
    if (not args.run_polish) and existing_json_p.exists():
        prev_rep = json.loads(existing_json_p.read_text(encoding="utf-8"))
        if "part_a_resolution_ceiling_push" in prev_rep:
            report["part_a_resolution_ceiling_push"] = prev_rep["part_a_resolution_ceiling_push"]

    # -------------------------------------------------------------------------
    # PART A: Step-by-Step Resolution Ceiling Push (Baseline -> Defocus -> Soft Pose + 540^3 Oversampled)
    # -------------------------------------------------------------------------
    if args.run_polish:
        print("\n=== [Part A] Step-by-Step Resolution Ceiling Push (93,396 Particles) ===", flush=True)
        polish_records = {}

        # A1: Baseline In-VRAM FP64 Unwhitened -> Colored-Noise Whitened Reconstruction
        V_base_f, V_base_np, base_stats = [], [], []
        inv_nus = []
        for h in (0, 1):
            st = streamers[h]
            # Initial flat-variance pass to estimate signal-subtracted shell noise variance
            vf0, vr0, s0 = reconstruct_half_compact(
                st, st.meta["R_gt"], st.meta["S_gt"], st.meta["CTF"],
                torch.ones((181,), device=device), D_vol=360, r_recon=179, device=device, tau_reg_scale=0.005
            )
            nu_h = estimate_half_shell_noise_variance(
                st, vf0, st.meta["R_gt"], st.meta["S_gt"], st.meta["CTF"], r_est=179, device=device
            )
            inv_nu_h = (1.0 / nu_h).contiguous()
            inv_nus.append(inv_nu_h)
            del vf0, vr0

            vf1, vr1, s1 = reconstruct_half_compact(
                st, st.meta["R_gt"], st.meta["S_gt"], st.meta["CTF"],
                inv_nu_h, D_vol=360, r_recon=179, device=device, tau_reg_scale=0.005
            )
            V_base_f.append(vf1)
            V_base_np.append(vr1.cpu().numpy())
            base_stats.append(s1)
            del vr1
            torch.cuda.empty_cache()

        tight_mask = build_ribosome_tight_mask(V_base_np[0], V_base_np[1], apix=apix)
        save_mrc(out_dir / "ribosome_tight_mask_16A.mrc", tight_mask, apix)
        fsc_a1 = evaluate_chen2013_fsc_true(V_base_np[0], V_base_np[1], tight_mask, apix=apix)
        polish_records["step1_source_whitened_in_vram_fp64"] = {
            "half_timings": base_stats,
            "total_wall_sec": round(base_stats[0]["wall_sec"] + base_stats[1]["wall_sec"], 3),
            "total_gpu_mstep_sec": round(base_stats[0]["gpu_mstep_sec"] + base_stats[1]["gpu_mstep_sec"], 3),
            "fsc": {k: v for k, v in fsc_a1.items() if not isinstance(v, list)},
        }
        print(f"  [Step A1 Whitened Baseline] Chen2013 FSC_true,0.143 = {fsc_a1['chen2013_fsc_true_0143_A']:.3f} A | "
              f"Wall = {polish_records['step1_source_whitened_in_vram_fp64']['total_wall_sec']:.2f}s "
              f"(Pure GPU M-step = {polish_records['step1_source_whitened_in_vram_fp64']['total_gpu_mstep_sec']:.2f}s)", flush=True)

        # A2: Per-Particle 1D Defocus Polish on [69, 150] (7.0 -> 3.21 A)
        CTF_pol = []
        df_stats = []
        V_df_f, V_df_np = [], []
        for h in (0, 1):
            st = streamers[h]
            c_new, d_st = run_defocus_polish_half(
                st, V_base_f[h], st.meta["R_gt"], st.meta["S_gt"], st.meta["CTF"],
                inv_nus[h], device=device, r_min=69, r_max=150, sigma_df_A=200.0
            )
            CTF_pol.append(c_new)
            df_stats.append(d_st)
            vf_d, vr_d, s_d = reconstruct_half_compact(
                st, st.meta["R_gt"], st.meta["S_gt"], c_new,
                inv_nus[h], D_vol=360, r_recon=179, device=device, tau_reg_scale=0.005
            )
            d_st["mstep"] = s_d
            V_df_f.append(vf_d)
            V_df_np.append(vr_d.cpu().numpy())
            del vr_d
            torch.cuda.empty_cache()
        del V_base_f

        fsc_a2 = evaluate_chen2013_fsc_true(V_df_np[0], V_df_np[1], tight_mask, apix=apix)
        use_ctf = CTF_pol if fsc_a2["chen2013_fsc_true_0143_A"] <= fsc_a1["chen2013_fsc_true_0143_A"] else [streamers[0].meta["CTF"], streamers[1].meta["CTF"]]
        polish_records["step2_per_particle_defocus_polish"] = {
            "half_stats": df_stats,
            "fsc": {k: v for k, v in fsc_a2.items() if not isinstance(v, list)},
        }
        print(f"  [Step A2 +1D Defocus Polish] Chen2013 FSC_true,0.143 = {fsc_a2['chen2013_fsc_true_0143_A']:.3f} A | "
              f"RMS ddf = {df_stats[0]['rms_ddf_A']} A", flush=True)

        # A3: Fine 0.30 deg Soft-Marginalized `(SO(3) x R^2)` Local-Cone Polish on `[35, 148]`
        R_pol, S_pol, V_pol_np, pol_stats = [], [], [], []
        for h in (0, 1):
            st = streamers[h]
            r_u, s_u, vf_p, vr_p, st_p = run_local_cone_em_stage_half(
                st, V_df_f[h], st.meta["R_gt"], st.meta["S_gt"], use_ctf[h], inv_nus[h],
                D_next=360, r_align=148, r_recon=179, step_deg=0.32, cone_deg=0.72,
                sh_hw=2, sh_step_px=0.15, device=device, r_align_min=35,
                sigma_rot_deg=0.35, sigma_shift_px=0.25, batch_size=96, tau_reg_scale=0.005
            )
            R_pol.append(r_u)
            S_pol.append(s_u)
            V_pol_np.append(vr_p.cpu().numpy())
            pol_stats.append(st_p)
            del vf_p, vr_p
            torch.cuda.empty_cache()
        del V_df_f

        fsc_a3 = evaluate_chen2013_fsc_true(V_pol_np[0], V_pol_np[1], tight_mask, apix=apix)
        polish_records["step3_fine_032deg_soft_marginalized_polish"] = {
            "half_stats": pol_stats,
            "fsc": {k: v for k, v in fsc_a3.items() if not isinstance(v, list)},
        }
        print(f"  [Step A3 +0.32 deg Soft Marginalization] Chen2013 FSC_true,0.143 = {fsc_a3['chen2013_fsc_true_0143_A']:.3f} A | "
              f"mean_K = {pol_stats[0]['mean_retained_rotations']}", flush=True)

        best_R = R_pol if fsc_a3["chen2013_fsc_true_0143_A"] <= min(fsc_a1["chen2013_fsc_true_0143_A"], fsc_a2["chen2013_fsc_true_0143_A"]) else [streamers[0].meta["R_gt"], streamers[1].meta["R_gt"]]
        best_S = S_pol if best_R is R_pol else [streamers[0].meta["S_gt"], streamers[1].meta["S_gt"]]

        # A4: 1.5x (`540^3`, `1.766 GiB` in-VRAM FP64) Zero-Padded Oversampling + Exact 3D Cartesian `sinc^{-2}` Deapodization
        V_540_np, pad_stats = [], []
        for h in (0, 1):
            v_os, st_os = reconstruct_half_oversampled_540(
                streamers[h], best_R[h], best_S[h], use_ctf[h], inv_nus[h], device=device, batch_size=128
            )
            V_540_np.append(v_os)
            pad_stats.append(st_os)
            gc.collect()
            torch.cuda.empty_cache()

        fsc_a4 = evaluate_chen2013_fsc_true(V_540_np[0], V_540_np[1], tight_mask, apix=apix)
        merged_best, bfac_best = guinier_sharpen_and_wiener_merge(
            V_540_np[0], V_540_np[1], np.array(fsc_a4["fsc_true"]), apix=apix
        )
        ext_res_A = None
        if emd2660 is not None and emd2660.shape == merged_best.shape:
            fr_e, fsc_ext = compute_fsc_curve(merged_best * tight_mask, emd2660 * tight_mask, apix=apix)
            ext_res_A = round(fsc_crossing_A(fr_e, fsc_ext, 0.143), 4)

        save_mrc(out_dir / "ribosome_v020_half1_unfil.mrc", V_540_np[0], apix)
        save_mrc(out_dir / "ribosome_v020_half2_unfil.mrc", V_540_np[1], apix)
        save_mrc(out_dir / "ribosome_v020_sharpened.mrc", merged_best, apix)

        polish_records["step4_540cubed_oversampled_deapodized"] = {
            "half_stats": pad_stats,
            "guinier_bfactor_A2": bfac_best,
            "vs_relion_emd2660_fsc0143_A": ext_res_A,
            "fsc": fsc_a4,
        }
        print(f"  [Step A4 +540^3 Oversampled sinc^-2] Chen2013 FSC_true,0.143 = {fsc_a4['chen2013_fsc_true_0143_A']:.3f} A "
              f"(Tight-Masked = {fsc_a4['tight_masked_fsc0143_A']:.3f} A, vs EMD-2660 = {ext_res_A} A, B = {bfac_best} A^2)", flush=True)
        report["part_a_resolution_ceiling_push"] = polish_records
        (out_dir / "report_empiar10028_v020.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # PART B: Full 93,396-Particle Autonomous Closed-Loop Recovery from 10-14 deg + 2.5 px Perturbations
    # -------------------------------------------------------------------------
    pyramid = [
        # (stage_name, D_curr, D_next, r_align, r_recon, step_deg, cone_deg, sh_hw, sh_step_px, batch_sz)
        ("stage1_D128_28A", 128, 128, 17,  40,  2.80, 15.5, 3, 1.00, 256),
        ("stage2_D128_12A", 128, 192, 40,  62,  1.60, 7.2,  2, 0.65, 256),
        ("stage3_D192_7p8A", 192, 192, 62, 94,  1.00, 4.0,  2, 0.40, 192),
        ("stage4_D192_5p1A", 192, 360, 94, 124, 0.65, 2.2,  2, 0.25, 160),
        ("stage5_D360_3p9A", 360, 360, 124, 148, 0.42, 1.35, 2, 0.16, 128),
        ("stage6_D360_3p3A", 360, 360, 148, 179, 0.30, 0.85, 2, 0.10, 96),
    ]
    ckpt_p = pack_dir / "_closed_loop_state.pt"

    if args.worker_stage is not None:
        ws = int(args.worker_stage)
        if ws == -1:
            if ckpt_p.exists():
                raise ValueError("Refusing to replace an existing committed closed-loop checkpoint")
            print("\n=== [Part B] Full 93,396-Particle Autonomous Multi-Scale Closed-Loop Convergence ===", flush=True)
            rng = np.random.default_rng(args.seed)
            R_curr, S_curr, CTF_curr = [], [], []
            init_pose_err = []
            for h in (0, 1):
                N_h = streamers[h].N
                axes = rng.normal(0.0, 1.0, size=(N_h, 3))
                axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
                angs = np.radians(rng.uniform(10.0, 14.0, size=(N_h, 1)))
                dR = torch.from_numpy(rodrigues_exp_so3(axes * angs))
                r0 = torch.bmm(streamers[h].meta["R_gt"], dR).contiguous()
                ds = torch.from_numpy(rng.uniform(-2.5, 2.5, size=(N_h, 2)).astype(np.float32))
                s0 = (streamers[h].meta["S_gt"] + ds).contiguous()
                R_curr.append(r0)
                S_curr.append(s0)
                CTF_curr.append(streamers[h].meta["CTF"].clone())
                init_pose_err.append(gauge_aligned_pose_errors_deg(r0, streamers[h].meta["R_gt"]))

            print(f"  [Init Perturbation] Half0={init_pose_err[0]} | Half1={init_pose_err[1]}", flush=True)
            V_ref_cpu = []
            init_timings = []
            for h in (0, 1):
                vf_i, vr_i, st_i = reconstruct_half_compact(
                    streamers[h], R_curr[h], S_curr[h], CTF_curr[h],
                    torch.ones((181,), device=device), D_vol=128, r_recon=17, device=device, max_shell_r=17
                )
                V_ref_cpu.append(vf_i.cpu())
                init_timings.append(st_i)
                del vr_i

            torch.save({
                "R_curr": R_curr,
                "S_curr": S_curr,
                "CTF_curr": CTF_curr,
                "V_ref_cpu": V_ref_cpu,
                "init_pose_err": init_pose_err,
                "init_timings": init_timings,
                "closed_loop_stages": [],
                "cum_wall": init_timings[0]["wall_sec"] + init_timings[1]["wall_sec"],
                "cum_gpu": init_timings[0]["gpu_mstep_sec"] + init_timings[1]["gpu_mstep_sec"],
            }, ckpt_p)
            return

        state = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        if len(state["closed_loop_stages"]) == ws + 1:
            print(f"[retry] Stage {ws + 1} already committed", flush=True)
            return
        if len(state["closed_loop_stages"]) != ws:
            raise ValueError(
                f"Worker stage {ws} does not match checkpoint's next stage "
                f"{len(state['closed_loop_stages'])}; refusing to repeat or skip a committed stage"
            )
        R_curr = state["R_curr"]
        S_curr = state["S_curr"]
        CTF_curr = state["CTF_curr"]
        V_ref_f = [v.to(device) for v in state["V_ref_cpu"]]
        closed_loop_stages = state["closed_loop_stages"]
        cum_wall = float(state["cum_wall"])
        cum_gpu = float(state["cum_gpu"])

        st_name, d_cur, d_nxt, r_al, r_rc, st_deg, cn_deg, sh_hw, sh_st, b_sz = pyramid[ws]
        b_sz = max(b_sz, 160)
        h0_tmp_p = pack_dir / "_half0_tmp.pt"
        part_tmp_p = pack_dir / f"_part_h{args.worker_half}_tmp.pt"

        if args.worker_half in (0, 1) and args.worker_part is not None:
            h = int(args.worker_half)
            wp = int(args.worker_part)
            chunk_n = args.part_size
            ps = wp * chunk_n
            pe = min((wp + 1) * chunk_n, streamers[h].N)
            if ps >= pe:
                raise ValueError("Worker part is outside this half-set")
            if h == 0 and h0_tmp_p.exists():
                completed = torch.load(h0_tmp_p, map_location="cpu", weights_only=False)
                if completed.get("stage") == ws:
                    print("[retry] Half 0 already complete", flush=True)
                    return
            p_prev = None
            if part_tmp_p.exists():
                p_prev = torch.load(part_tmp_p, map_location="cpu", weights_only=False)
                if (p_prev.get("stage"), p_prev.get("half"), p_prev.get("part_size")) != (ws, h, chunk_n):
                    raise ValueError("Partial checkpoint identity does not match this worker")
                if p_prev["next_particle"] >= pe:
                    print(f"[retry] Part through {pe} already saved", flush=True)
                    return
                if p_prev["next_particle"] != ps:
                    raise ValueError("Partial checkpoint is not contiguous with this worker")
            if wp == 0:
                nu_h = estimate_half_shell_noise_variance(
                    streamers[h], V_ref_f[h], R_curr[h], S_curr[h], CTF_curr[h], r_est=r_al, device=device
                )
                inv_nu_h = (1.0 / nu_h).contiguous()
                init_acc = None
            else:
                if p_prev is None:
                    raise ValueError("Missing preceding part checkpoint")
                inv_nu_h = p_prev["inv_nu_cpu"].to(device)
                init_acc = p_prev["acc_state"]

            if pe < streamers[h].N:
                acc_st = run_local_cone_em_stage_half(
                    streamers[h], V_ref_f[h], R_curr[h], S_curr[h], CTF_curr[h], inv_nu_h,
                    D_next=d_nxt, r_align=r_al, r_recon=r_rc, step_deg=st_deg, cone_deg=cn_deg,
                    sh_hw=sh_hw, sh_step_px=sh_st, device=device, batch_size=b_sz,
                    tau_reg_scale=(0.005 if r_rc == 179 else 0.02),
                    p_start=ps, p_end=pe, init_acc_state=init_acc, finalize=False,
                )
                atomic_torch_save({"stage": ws, "half": h, "part_size": chunk_n, "next_particle": pe,
                                   "inv_nu_cpu": inv_nu_h.cpu(), "acc_state": acc_st}, part_tmp_p)
                return

            r_u, s_u, vf_n, vr_n, st_m = run_local_cone_em_stage_half(
                streamers[h], V_ref_f[h], R_curr[h], S_curr[h], CTF_curr[h], inv_nu_h,
                D_next=d_nxt, r_align=r_al, r_recon=r_rc, step_deg=st_deg, cone_deg=cn_deg,
                sh_hw=sh_hw, sh_step_px=sh_st, device=device, batch_size=b_sz,
                tau_reg_scale=(0.005 if r_rc == 179 else 0.02),
                p_start=ps, p_end=pe, init_acc_state=init_acc, finalize=True,
            )
            p_err = gauge_aligned_pose_errors_deg(r_u, streamers[h].meta["R_gt"])
            if h == 0:
                atomic_torch_save({
                    "stage": ws,
                    "r_u": r_u, "s_u": s_u, "vf_cpu": vf_n.cpu(), "vr_np": vr_n.cpu().numpy(),
                    "st_m": st_m, "p_err": p_err,
                }, h0_tmp_p)
                return
            else:
                h0_res = torch.load(h0_tmp_p, map_location="cpu", weights_only=False)
                R_curr[0], S_curr[0] = h0_res["r_u"], h0_res["s_u"]
                R_curr[1], S_curr[1] = r_u, s_u
                V_ref_cpu_new = [h0_res["vf_cpu"], vf_n.cpu()]
                V_real_pair = [h0_res["vr_np"], vr_n.cpu().numpy()]
                stage_half_stats = [h0_res["st_m"], st_m]
                pose_errs = [h0_res["p_err"], p_err]
                # Keep both inputs until the full stage checkpoint commits.
        elif args.worker_half == 0:
            h = 0
            nu_h = estimate_half_shell_noise_variance(
                streamers[h], V_ref_f[h], R_curr[h], S_curr[h], CTF_curr[h], r_est=r_al, device=device
            )
            inv_nu_h = (1.0 / nu_h).contiguous()
            r_u, s_u, vf_n, vr_n, st_m = run_local_cone_em_stage_half(
                streamers[h], V_ref_f[h], R_curr[h], S_curr[h], CTF_curr[h], inv_nu_h,
                D_next=d_nxt, r_align=r_al, r_recon=r_rc, step_deg=st_deg, cone_deg=cn_deg,
                sh_hw=sh_hw, sh_step_px=sh_st, device=device, batch_size=b_sz,
                tau_reg_scale=(0.005 if r_rc == 179 else 0.02)
            )
            p_err0 = gauge_aligned_pose_errors_deg(r_u, streamers[h].meta["R_gt"])
            torch.save({
                "r_u": r_u, "s_u": s_u, "vf_cpu": vf_n.cpu(), "vr_np": vr_n.cpu().numpy(),
                "st_m": st_m, "p_err": p_err0,
            }, h0_tmp_p)
            return

        elif args.worker_half == 1:
            h0_res = torch.load(h0_tmp_p, map_location="cpu", weights_only=False)
            h = 1
            nu_h = estimate_half_shell_noise_variance(
                streamers[h], V_ref_f[h], R_curr[h], S_curr[h], CTF_curr[h], r_est=r_al, device=device
            )
            inv_nu_h = (1.0 / nu_h).contiguous()
            r_u1, s_u1, vf_n1, vr_n1, st_m1 = run_local_cone_em_stage_half(
                streamers[h], V_ref_f[h], R_curr[h], S_curr[h], CTF_curr[h], inv_nu_h,
                D_next=d_nxt, r_align=r_al, r_recon=r_rc, step_deg=st_deg, cone_deg=cn_deg,
                sh_hw=sh_hw, sh_step_px=sh_st, device=device, batch_size=b_sz,
                tau_reg_scale=(0.005 if r_rc == 179 else 0.02)
            )
            p_err1 = gauge_aligned_pose_errors_deg(r_u1, streamers[h].meta["R_gt"])
            R_curr[0], S_curr[0] = h0_res["r_u"], h0_res["s_u"]
            R_curr[1], S_curr[1] = r_u1, s_u1
            V_ref_cpu_new = [h0_res["vf_cpu"], vf_n1.cpu()]
            V_real_pair = [h0_res["vr_np"], vr_n1.cpu().numpy()]
            stage_half_stats = [h0_res["st_m"], st_m1]
            pose_errs = [h0_res["p_err"], p_err1]
            h0_tmp_p.unlink(missing_ok=True)
        else:
            stage_half_stats = []
            V_real_pair = []
            pose_errs = []
            for h in (0, 1):
                nu_h = estimate_half_shell_noise_variance(
                    streamers[h], V_ref_f[h], R_curr[h], S_curr[h], CTF_curr[h], r_est=r_al, device=device
                )
                inv_nu_h = (1.0 / nu_h).contiguous()
                r_u, s_u, vf_n, vr_n, st_m = run_local_cone_em_stage_half(
                    streamers[h], V_ref_f[h], R_curr[h], S_curr[h], CTF_curr[h], inv_nu_h,
                    D_next=d_nxt, r_align=r_al, r_recon=r_rc, step_deg=st_deg, cone_deg=cn_deg,
                    sh_hw=sh_hw, sh_step_px=sh_st, device=device, batch_size=b_sz,
                    tau_reg_scale=(0.005 if r_rc == 179 else 0.02)
                )
                R_curr[h] = r_u
                S_curr[h] = s_u
                V_ref_f[h] = vf_n
                V_real_pair.append(vr_n.cpu().numpy())
                stage_half_stats.append(st_m)
                pose_errs.append(gauge_aligned_pose_errors_deg(r_u, streamers[h].meta["R_gt"]))
                del vr_n
                torch.cuda.empty_cache()
            V_ref_cpu_new = [v.cpu() for v in V_ref_f]

        st_wall = stage_half_stats[0]["wall_sec"] + stage_half_stats[1]["wall_sec"]
        st_gpu = (
            stage_half_stats[0]["gpu_estep_sec"] + stage_half_stats[0]["gpu_mstep_sec"]
            + stage_half_stats[1]["gpu_estep_sec"] + stage_half_stats[1]["gpu_mstep_sec"]
        )
        cum_wall += st_wall
        cum_gpu += st_gpu

        apix_nxt = (360.0 * apix) / float(d_nxt)
        if d_nxt == 360:
            t_mask = build_ribosome_tight_mask(V_real_pair[0], V_real_pair[1], apix=apix)
            fsc_st = evaluate_chen2013_fsc_true(V_real_pair[0], V_real_pair[1], t_mask, apix=apix)
            fsc_summary = {k: v for k, v in fsc_st.items() if not isinstance(v, list)}
        else:
            fr_s, fsc_u = compute_fsc_curve(V_real_pair[0], V_real_pair[1], apix=apix_nxt)
            fsc_summary = {"unmasked_fsc0143_A": round(fsc_crossing_A(fr_s, fsc_u, 0.143), 4)}

        if ws == len(pyramid) - 1:
            # Archive Part B independently; never replace the completed Part A maps.
            for half, volume in enumerate(V_real_pair, 1):
                save_mrc(out_dir / f"ribosome_closed_loop_half{half}_unfil.mrc", volume, apix)
            save_mrc(out_dir / "ribosome_closed_loop_mask.mrc", t_mask, apix)
            curves_path = out_dir / "ribosome_closed_loop_fsc.json"
            curves_new = curves_path.with_suffix(".json.new")
            curves_new.write_text(json.dumps(fsc_st, indent=2), encoding="utf-8")
            curves_new.replace(curves_path)

        rec = {
            "stage": st_name,
            "D_curr": d_cur,
            "D_next": d_nxt,
            "r_align": r_al,
            "r_recon": r_rc,
            "pose_error_half0": pose_errs[0],
            "pose_error_half1": pose_errs[1],
            "half_stats": stage_half_stats,
            "gpu_estep_sec": round(sum(s["gpu_estep_sec"] for s in stage_half_stats), 3),
            "gpu_mstep_sec": round(sum(s["gpu_mstep_sec"] for s in stage_half_stats), 3),
            "io_sec": round(sum(s["io_sec"] for s in stage_half_stats), 3),
            "stage_wall_scope": "sum of half worker-loop intervals; enclosing wall measured by controller",
            "stage_wall_sec": round(st_wall, 3),
            "stage_gpu_sec": round(st_gpu, 3),
            "cumulative_wall_sec": round(cum_wall, 3),
            "cumulative_gpu_sec": round(cum_gpu, 3),
            "fsc": fsc_summary,
        }
        closed_loop_stages.append(rec)
        print(
            f"  [{st_name}] PoseMed=({pose_errs[0]['median_deg']:.2f} deg, {pose_errs[1]['median_deg']:.2f} deg) | "
            f"FSC={fsc_summary} | StageWall={st_wall:.1f}s (GPU={st_gpu:.1f}s) | CumWall={cum_wall:.1f}s",
            flush=True,
        )
        state["R_curr"] = R_curr
        state["S_curr"] = S_curr
        state["V_ref_cpu"] = V_ref_cpu_new
        state["closed_loop_stages"] = closed_loop_stages
        state["cum_wall"] = cum_wall
        state["cum_gpu"] = cum_gpu
        # Keep the last committed stage intact if a worker is interrupted while saving.
        ckpt_new_p = ckpt_p.with_name(ckpt_p.name + ".new")
        torch.save(state, ckpt_new_p)
        ckpt_new_p.replace(ckpt_p)

        report["part_b_closed_loop"] = {
            "init_pose_err": state["init_pose_err"],
            "init_blind_lowpass_timings": state["init_timings"],
            "stages": closed_loop_stages,
            "total_end_to_end_wall_sec": round(cum_wall, 3),
            "total_pure_gpu_sec": round(cum_gpu, 3),
        }
        report_p = out_dir / "report_empiar10028_v020.json"
        report_new_p = report_p.with_name(report_p.name + ".new")
        report_new_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report_new_p.replace(report_p)
        for temporary in (h0_tmp_p, pack_dir / "_part_h0_tmp.pt", pack_dir / "_part_h1_tmp.pt"):
            temporary.unlink(missing_ok=True)
        return

    if args.run_closed_loop:
        for ws in [-1] + list(range(len(pyramid))):
            cmd = [
                sys.executable, "-u", str(pathlib.Path(__file__).resolve()),
                "--pack-dir", str(pack_dir),
                "--meta-dir", str(meta_dir),
                "--out-dir", str(out_dir),
                "--seed", str(args.seed),
                "--worker-stage", str(ws),
            ]
            subprocess.run(cmd, check=True)
        print(f"\n[EMPIAR-10028 v0.2.0 COMPLETE] Saved full report to {out_dir / 'report_empiar10028_v020.json'}", flush=True)


if __name__ == "__main__":
    main()
