"""Friedel-real Rank-5 Annular Micelle Deflation & Blind 2D Spectral Diagnostics.

Promoted from the v0.2.3 EMPIAR-10786 Class A GPCR blind pipeline into the core
`triton_cryoem` package so `triton-cryoem-relion` and Python callers can suppress
disordered 16–50 A detergent micelle / nanodisc halos on AMD ROCm, NVIDIA CUDA,
and CPU without external benchmark imports.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ._refinement_common import fp64_device

from .ab_initio import evaluate_ctf, project_fourier


@torch.no_grad()
def diagnose_micelle_spectrum(
    obs: torch.Tensor,
    fov: float,
    *,
    threshold: float = 2.5,
    max_samples: int = 4096,
) -> dict:
    """Blind 2D radial power diagnostic for 16-50 A micelle form-factor peak and ~4.5 A alkyl ring.

    Parameters
    ----------
    obs:
        Complex rFFT particle spectra of shape ``[N, D, D // 2 + 1]``.
    fov:
        Physical field of view ``D * pixel_size`` in Angstroms.
    threshold:
        Minimum ``P(35 A) / P(8 A)`` shell-power ratio to flag a micelle halo.
    max_samples:
        Maximum uniformly subsampled particles used for the radial power estimate.
    """
    if obs.ndim != 3 or not obs.is_complex():
        raise ValueError("obs must be a complex [N, D, D//2+1] rFFT tensor")
    d = int(obs.shape[-2])
    h = int(obs.shape[-1])
    if d < 8 or d % 2 or h != d // 2 + 1 or len(obs) == 0:
        raise ValueError("obs must have nonempty even cubic rFFT layout [N, D, D//2+1]")
    if not math.isfinite(float(fov)) or float(fov) <= 0:
        raise ValueError("fov must be finite and positive")

    # MPS has no FP64. Only the selected power samples need a host reduction.
    device = fp64_device(obs.device)
    ky = torch.fft.fftfreq(d, device=device) * d
    kx = torch.arange(h, device=device, dtype=ky.dtype)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    sh = torch.sqrt(xx * xx + yy * yy).round().long().clamp(0, d // 2)

    mult = torch.full((d, h), 2.0, device=device, dtype=torch.float64)
    mult[:, 0] = 1.0
    mult[:, -1] = 1.0

    n_sub = min(int(max_samples), len(obs))
    ids = torch.linspace(0, len(obs) - 1, n_sub, device=device).round().long()
    p_mean = obs[ids.to(obs.device)].abs().square().to(device).double().mean(dim=0)
    flat_sh = sh.reshape(-1)
    num = torch.zeros(d // 2 + 1, dtype=torch.float64, device=device).scatter_add_(
        0, flat_sh, (p_mean * mult).reshape(-1)
    )
    den = torch.zeros(d // 2 + 1, dtype=torch.float64, device=device).scatter_add_(
        0, flat_sh, mult.reshape(-1)
    )
    prof = (num / den.clamp_min(1.0)).cpu().numpy()

    lo_shell = 1
    hi_shell = max(1, d // 2 - 1)
    r35 = int(np.clip(round(float(fov) / 35.0), lo_shell, hi_shell))
    r8 = int(np.clip(round(float(fov) / 8.0), lo_shell, hi_shell))
    r4p5 = int(np.clip(round(float(fov) / 4.5), lo_shell, hi_shell))
    p35_over_8 = float(prof[r35] / max(float(prof[r8]), 1e-30))
    p4p5_over_8 = float(prof[r4p5] / max(float(prof[r8]), 1e-30))
    resolvable = r35 < r8
    return {
        "r_35A": r35,
        "r_8A": r8,
        "r_4p5A": r4p5,
        "power_35A_over_8A": round(p35_over_8, 3),
        "power_4p5A_over_8A": round(p4p5_over_8, 3),
        "threshold": float(threshold),
        "micelle_detected": bool(resolvable and p35_over_8 >= float(threshold)),
    }


def _orthonormalize_small(a: torch.Tensor, rtol: float = 1e-6) -> torch.Tensor:
    """Two-pass Modified Gram-Schmidt for ``[B, M, C]`` (C <= 3) in FP64 without SVD."""
    b, _, c = a.shape
    a64 = a.to(torch.float64)
    col_norms = torch.linalg.vector_norm(a64, dim=1, keepdim=True)
    valid_col = col_norms > 0
    v = torch.where(valid_col, a64 / col_norms.clamp_min(1e-30), torch.zeros_like(a64))
    q_cols = []
    max_norm = torch.ones((b, 1), dtype=torch.float64, device=a.device)
    for j in range(c):
        col = v[:, :, j]
        for _ in range(2):
            for prev in q_cols:
                proj = (col * prev).sum(dim=1, keepdim=True)
                col = col - proj * prev
        nrm = torch.linalg.vector_norm(col, dim=1, keepdim=True)
        keep = valid_col[:, 0, j : j + 1] & (nrm > (rtol * max_norm))
        q_cols.append(torch.where(keep, col / nrm.clamp_min(1e-30), torch.zeros_like(col)))
    return torch.stack(q_cols, dim=-1).to(torch.float32)


class AnnularMicelleDeflator:
    """Exact Friedel-real Rank-5 Annular Micelle-Deflation Operator ``Pi_n`` on low-res shells.

    Exploits Friedel parity block separation (3 purely real even modes ``{1, u^2-v^2, 2uv}``
    and 2 purely imaginary odd modes ``{i*u, i*v}``) for zero-SVD GPU/CPU basis construction
    and cropped-volume batched deflation:
        ``chi^2_Pi(n, j, q) = d_base(n, j, q) - ||Q_n^T L_n (y_{n,q} - C_n s_{n,j})||^2``.

    Note: ``w_al`` must already include half-spectrum multiplicity (typically ``2 / nu(r)``
    away from DC, ``0`` at DC), matching the weighting of ``base_scores``.
    """

    def __init__(
        self,
        V_ref: torch.Tensor,
        kx_al: torch.Tensor,
        ky_al: torch.Tensor,
        w_al: torch.Tensor,
        *,
        d0: int,
        fov: float,
        band_A: tuple[float, float] = (16.0, 50.0),
        coordinate_scale: float = 1.0,
    ) -> None:
        lo_A, hi_A = float(band_A[0]), float(band_A[1])
        if not (math.isfinite(lo_A) and math.isfinite(hi_A) and 0 < lo_A < hi_A):
            raise ValueError("band_A must satisfy 0 < low_A < high_A")
        if not (math.isfinite(float(fov)) and float(fov) > 0):
            raise ValueError("fov must be finite and positive")
        if not (math.isfinite(float(coordinate_scale)) and float(coordinate_scale) > 0):
            raise ValueError("coordinate_scale must be finite and positive")

        self.d0 = int(d0)
        self.fov = float(fov)
        self.band_A = (lo_A, hi_A)
        self.coordinate_scale = float(coordinate_scale)
        self.r_lo = max(2, int(round(self.fov / hi_A)))
        self.r_hi = int(round(self.fov / lo_A))

        sh_al = torch.sqrt(kx_al.float().square() + ky_al.float().square()).round().long()
        mic_mask = (sh_al >= self.r_lo) & (sh_al <= self.r_hi) & (w_al > 0)
        self.mic_idx = torch.nonzero(mic_mask, as_tuple=False).squeeze(1).contiguous()
        self.k_mic = int(self.mic_idx.numel())
        self.active = self.k_mic > 0
        if not self.active:
            self.n_shells = 0
            return

        self.kx_mic = kx_al.index_select(0, self.mic_idx).contiguous()
        self.ky_mic = ky_al.index_select(0, self.mic_idx).contiguous()
        self.coords_mic = torch.stack((self.kx_mic, self.ky_mic), dim=-1).to(torch.long).contiguous()
        self.scale_mic = torch.sqrt(w_al.index_select(0, self.mic_idx).clamp_min(0.0)).contiguous()

        # The small shell bases require FP64 orthogonalization. The large
        # projection and score contractions stay on the particle device.
        wide = fp64_device(kx_al.device)
        x = self.kx_mic.to(wide).double()
        y = self.ky_mic.to(wide).double()
        rmax = torch.hypot(x, y).clamp_min(1.0)
        u, v = x / rmax, y / rmax
        self.even_modes = torch.stack((torch.ones_like(u), u * u - v * v, 2.0 * u * v), dim=-1)
        self.odd_modes = torch.stack((u, v), dim=-1)

        sh_mic = sh_al.index_select(0, self.mic_idx).to(wide)
        self.shell_slices: list[torch.Tensor] = []
        for r_val in range(self.r_lo, self.r_hi + 1):
            ids = torch.nonzero(sh_mic == r_val, as_tuple=False).squeeze(1).contiguous()
            if ids.numel() > 0:
                self.shell_slices.append(ids)
        self.n_shells = len(self.shell_slices)

        # Crop V_ref once to a tiny cubic grid covering the scaled micelle annulus for L1-resident sampling.
        d_full = int(V_ref.shape[0])
        r_max_mic = int(math.ceil(float(sh_mic.max().item()) * self.coordinate_scale))
        d_mic = min(d_full, max(16, 2 * (r_max_mic + 4)))
        if d_mic % 2:
            d_mic += 1
        d_mic = min(d_mic, d_full)
        h_mic = d_mic // 2 + 1
        v_shift = torch.fft.fftshift(V_ref, dim=(0, 1))
        lo = (d_full - d_mic) // 2
        hi = lo + d_mic
        self.v_mic = torch.fft.ifftshift(v_shift[lo:hi, lo:hi, :h_mic], dim=(0, 1)).contiguous()

    @torch.no_grad()
    def build_batch_basis(self, ctf_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(Q_re [B, K_mic, 3*S], Q_im [B, K_mic, 2*S], ctf_mic [B, K_mic])``."""
        b = len(ctf_batch)
        ctf_mic = evaluate_ctf(ctf_batch.contiguous(), self.coords_mic, self.d0).to(torch.float32)
        sc = (ctf_mic * self.scale_mic[None, :]).to(self.even_modes.device).double()
        q_re = torch.zeros((b, self.k_mic, self.n_shells * 3), dtype=torch.float32, device=sc.device)
        q_im = torch.zeros((b, self.k_mic, self.n_shells * 2), dtype=torch.float32, device=sc.device)
        for s_idx, ids in enumerate(self.shell_slices):
            sc_s = sc[:, ids, None]
            a_re = sc_s * self.even_modes[ids][None, :, :]
            a_im = sc_s * self.odd_modes[ids][None, :, :]
            q_re[:, ids, 3 * s_idx : 3 * s_idx + 3] = _orthonormalize_small(a_re)
            q_im[:, ids, 2 * s_idx : 2 * s_idx + 2] = _orthonormalize_small(a_im)
        return q_re.to(ctf_mic.device), q_im.to(ctf_mic.device), ctf_mic

    @torch.no_grad()
    def deflate_scores(
        self,
        base_scores: torch.Tensor,
        raw_al: torch.Tensor,
        r_base: torch.Tensor,
        shifts_base: torch.Tensor,
        ctf_batch: torch.Tensor,
        cone: torch.Tensor,
        offsets: torch.Tensor,
        *,
        concurrent: bool = False,
    ) -> torch.Tensor:
        """Subtract exact nuisance energy ``||Q_n^T L_n (y_{n,q} - C_n s_{n,j})||^2`` from ``base_scores``."""
        if not self.active:
            return base_scores
        nb, m_r, _ = base_scores.shape
        q_re, q_im, ctf_mic = self.build_batch_basis(ctf_batch)
        w_ctf = (ctf_mic * self.scale_mic[None, :])[:, None, :]

        def _mm3(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
            if concurrent and left.is_cuda:
                # Zero-BLAS contraction avoids per-stream cuBLAS/hipBLAS workspaces.
                out = left.new_zeros((left.shape[0], left.shape[1], right.shape[2]))
                for col in range(right.shape[2]):
                    out[:, :, col] = (left * right[:, None, :, col]).sum(dim=-1)
                return out
            return torch.bmm(left, right)

        r_cand = (r_base[:, None, :, :, None] * cone[None, :, None, :, :]).sum(dim=3).reshape(nb * m_r, 3, 3)
        if self.coordinate_scale != 1.0:
            r_cand = r_cand * self.coordinate_scale
        s_chunks = []
        chunk_rot = 4096
        for c0 in range(0, nb * m_r, chunk_rot):
            s_chunks.append(project_fourier(self.v_mic, r_cand[c0 : c0 + chunk_rot], self.coords_mic))
        s_mic = torch.cat(s_chunks, dim=0).reshape(nb, m_r, self.k_mic)
        cs_mic = s_mic * w_ctf
        qa = torch.cat((_mm3(cs_mic.real, q_re), _mm3(cs_mic.imag, q_im)), dim=-1)
        del s_chunks, s_mic, cs_mic

        s_tot = shifts_base[:, None, :] + offsets[None, :, :]
        phi_q = (2.0 * math.pi / float(self.d0)) * (
            s_tot[:, :, 0:1] * self.ky_mic.float()[None, None, :]
            + s_tot[:, :, 1:2] * self.kx_mic.float()[None, None, :]
        )
        y_mic = raw_al.index_select(1, self.mic_idx)
        z_mic = (y_mic[:, None, :] * torch.polar(torch.ones_like(phi_q), phi_q)) * self.scale_mic[None, None, :]
        qz = torch.cat((_mm3(z_mic.real, q_re), _mm3(z_mic.imag, q_im)), dim=-1)

        if concurrent and qa.is_cuda:
            cross = (qa[:, :, None, :] * qz[:, None, :, :]).sum(dim=-1)
        else:
            cross = torch.bmm(qa, qz.transpose(1, 2))
        rem = (
            qz.square().sum(dim=-1)[:, None, :]
            + qa.square().sum(dim=-1)[:, :, None]
            - 2.0 * cross
        ).clamp_min(0.0)
        return (base_scores - rem).clamp_min(0.0)


__all__ = [
    "AnnularMicelleDeflator",
    "diagnose_micelle_spectrum",
]
