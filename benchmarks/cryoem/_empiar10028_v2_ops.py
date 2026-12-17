"""Compact streamer, Chen (2013) FSC, Guinier sharpening, noise variance, and M-step reconstruction helpers."""
from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import time

import mrcfile
import numpy as np
import torch
import torch.nn.functional as F

from triton_cryoem import (
    InVRAMAccumulator,
    accumulate_whitened_soft_mstep_batch,
    reconstruct_whitened_wiener,
    triton_mstep_backproject_v2,
    triton_project_v2,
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


