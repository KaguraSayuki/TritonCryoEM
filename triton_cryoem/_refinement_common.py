"""Device-independent refinement geometry, posterior and Wiener filter."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .refinement_v2 import InVRAMAccumulator


def fp64_device(device: torch.device) -> torch.device:
    """Stage double-precision reductions on the host for MPS tensors."""
    return torch.device("cpu") if device.type == "mps" else device


def rodrigues_exp_so3(omega: np.ndarray) -> np.ndarray:
    """Exact exponential map `so(3) -> SO(3)` for `[M, 3]` axis-angle vectors (radians)."""
    omega = np.asarray(omega, dtype=np.float64)
    theta = np.linalg.norm(omega, axis=-1, keepdims=True)  # [M, 1]
    small = theta < 1e-8
    safe_t = np.where(small, 1.0, theta)
    k = np.where(small, 0.0, omega / safe_t)
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    K = np.zeros((omega.shape[0], 3, 3), dtype=np.float64)
    K[:, 0, 1], K[:, 0, 2] = -kz, ky
    K[:, 1, 0], K[:, 1, 2] = kz, -kx
    K[:, 2, 0], K[:, 2, 1] = -ky, kx
    K2 = K @ K
    th = theta[:, 0]
    s = np.where(small[:, 0], th - (th**3) / 6.0, np.sin(th))
    c1 = np.where(small[:, 0], 0.5 * (th**2) - (th**4) / 24.0, 1.0 - np.cos(th))
    identity = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    R = identity + s[:, None, None] * K + c1[:, None, None] * K2
    return R.astype(np.float32)


def build_bcc_so3_cone_grid(
    step_deg: float,
    cone_radius_deg: float,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct BCC tangent-space local `SO(3)` grid & log Haar quadrature weights (SPEC §2.11)."""
    if cone_radius_deg <= 0.0 or step_deg <= 0.0:
        q = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0)
        lw = torch.zeros((1,), dtype=torch.float32, device=device)
        return q, lw

    delta = math.radians(step_deg)
    r_cone = math.radians(cone_radius_deg)
    a = 2.0 * delta / math.sqrt(3.0)
    rho_cov = math.sqrt(5.0 / 12.0) * delta
    r_keep = min(math.pi, r_cone + rho_cov)
    n_max = int(math.ceil(r_keep / a)) + 1

    grid_rng = np.arange(-n_max, n_max + 1, dtype=np.float64)
    gx, gy, gz = np.meshgrid(grid_rng, grid_rng, grid_rng, indexing="ij")
    simple = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1) * a
    body = (np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1) + 0.5) * a
    pts = np.concatenate([simple, body], axis=0)

    norms = np.linalg.norm(pts, axis=-1)
    keep = norms <= r_keep + 1e-12
    pts = pts[keep]
    norms = norms[keep]

    # Put identity (0, 0, 0) first for clean monitoring
    order = np.argsort(norms)
    pts = pts[order]
    norms = norms[order]

    Q = rodrigues_exp_so3(pts)
    half_th = 0.5 * norms
    sinc_half = np.where(
        half_th < 1e-8, 1.0 - (half_th**2) / 6.0, np.sin(half_th) / np.maximum(half_th, 1e-30)
    )
    haar_w = np.maximum(sinc_half**2, 1e-12)
    haar_w = haar_w / np.sum(haar_w)
    log_w = np.log(haar_w).astype(np.float32)

    return (
        torch.from_numpy(Q).to(device=device, dtype=torch.float32).contiguous(),
        torch.from_numpy(log_w).to(device=device, dtype=torch.float32).contiguous(),
    )


def build_shift_stencil(
    half_width: int,
    step_px: float,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build `[M_shift, 2]` Cartesian `(delta_row, delta_col)` stencil with `(0, 0)` at index 0."""
    if half_width <= 0 or step_px <= 0.0:
        return torch.zeros((1, 2), dtype=torch.float32, device=device)
    offs = (
        [0.0]
        + [k * step_px for k in range(1, half_width + 1)]
        + [-k * step_px for k in range(1, half_width + 1)]
    )
    # Sort by Euclidean distance so index 0 is (0.0, 0.0)
    pairs = [(dr, dc) for dr in offs for dc in offs]
    pairs.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], p[0], p[1]))
    return torch.tensor(pairs, dtype=torch.float32, device=device).contiguous()


def build_octahedral_group(device: torch.device | str = "cpu") -> torch.Tensor:
    """Return all 24 exact proper rotation matrices (`det = +1`) of the Octahedral group `O`."""
    mats = []
    for perm in itertools.permutations((0, 1, 2)):
        # Parity of permutation
        inv = sum(1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j])
        p_sign = -1 if (inv % 2 == 1) else 1
        for sx, sy, sz in itertools.product((1, -1), repeat=3):
            if p_sign * sx * sy * sz == 1:
                M = np.zeros((3, 3), dtype=np.float32)
                M[0, perm[0]] = float(sx)
                M[1, perm[1]] = float(sy)
                M[2, perm[2]] = float(sz)
                mats.append(M)
    # Put Identity first
    mats.sort(key=lambda m: -float(np.trace(m)))
    assert len(mats) == 24
    return (
        torch.from_numpy(np.stack(mats, axis=0)).to(device=device, dtype=torch.float32).contiguous()
    )


def select_posterior_topk(
    d_scores: torch.Tensor,
    log_prior_rot: torch.Tensor,
    mass_target: float = 0.999,
    max_rot_keep: int = 8,
    log_prior_shift: torch.Tensor | None = None,
    enforce_mass_target: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute exact discrete posterior `p_{njq}` (`SPEC §2.1 & §2.7`), aggregate shift mixtures
    per rotation (`SPEC §2.8`), and dynamically expand `k_rot` up to `M_rot` when needed so
    pre-renormalization retained posterior mass genuinely satisfies `>= mass_target`."""
    N_b, M_rot, M_shift = d_scores.shape
    if d_scores.device.type == "mps":
        # A common offset can be tens of thousands of noise terms. Remove it
        # before adding log-priors, so small differences survive in FP32.
        d_scores = d_scores - d_scores.amin(dim=(1, 2), keepdim=True)
    ell = -0.5 * d_scores + log_prior_rot[None, :, None]  # [N_b, M_rot, M_shift]
    if log_prior_shift is not None:
        ell = ell + log_prior_shift[None, None, :]
    ell_flat = ell.reshape(N_b, M_rot * M_shift)
    lse = torch.logsumexp(ell_flat, dim=-1, keepdim=True)
    p_flat = torch.exp(ell_flat - lse)
    p_njq = p_flat.reshape(N_b, M_rot, M_shift)

    # Best MAP state (for next-iteration cone center proposal!)
    best_flat = torch.argmax(ell_flat, dim=-1)
    best_j = best_flat // M_shift
    best_q = best_flat % M_shift

    # Marginal rotation probability rho_{nj} = sum_q p_{njq}
    rho_nj = p_njq.sum(dim=-1)  # [N_b, M_rot]
    k_rot = min(max(1, max_rot_keep), M_rot)
    while True:
        rho_top, j_top = torch.topk(rho_nj, k=k_rot, dim=-1, largest=True, sorted=True)
        cum_mass = torch.cumsum(rho_top, dim=-1)
        prev_mass = torch.cat(
            [torch.zeros((N_b, 1), device=d_scores.device, dtype=rho_top.dtype), cum_mass[:, :-1]],
            dim=-1,
        )
        active_rot = (prev_mass < mass_target) & (rho_top > 0.0)
        active_rot[:, 0] = True
        raw_retained_mass = (rho_top * active_rot.to(rho_top.dtype)).sum(dim=-1)
        if (
            (not enforce_mass_target)
            or k_rot >= M_rot
            or bool((raw_retained_mass >= mass_target - 1e-7).all())
        ):
            break
        k_rot = min(k_rot * 2, M_rot)

    # Gather shift probabilities for the retained rotations: [N_b, k_rot, M_shift]
    j_exp = j_top.unsqueeze(-1).expand(-1, -1, M_shift)
    p_top_q = torch.gather(p_njq, dim=1, index=j_exp) * active_rot.unsqueeze(-1).to(p_njq.dtype)
    denom_mass = p_top_q.sum(dim=(1, 2)).clamp(min=1e-12)
    p_top_q = p_top_q / denom_mass[:, None, None]  # Consistent renormalization (SPEC §2.7 Eq. 896)

    return {
        "best_j": best_j,
        "best_q": best_q,
        "j_top": j_top,
        "active_rot": active_rot,
        "p_top_q": p_top_q,  # [N_b, k_rot, M_shift] normalized to sum to 1 per particle
        "rho_top": p_top_q.sum(dim=-1),  # [N_b, k_rot]
        "retained_mass": raw_retained_mass,  # Exact pre-renormalization retained posterior mass!
    }


def reconstruct_whitened_wiener(
    acc: InVRAMAccumulator,
    inv_nu_shells: torch.Tensor | None = None,
    ssnr_shells: torch.Tensor | None = None,
    tau_floor: float = 1e-30,
    max_shell_r: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finalize persistent GPU accumulator -> `(V_fourier_c64[D,D,H], V_real_centered_f32[D,D,D])`.
    Both `num64` and `den64` are already exact source-frequency whitened prior to trilinear gridding."""
    D = acc.D
    H = acc.H
    num64, den64 = acc.finalize_fp64()
    device = num64.device

    iz = torch.arange(D, device=device, dtype=torch.float64)
    kz = torch.where(iz < D // 2, iz, iz - D)
    ky = kz
    kx = torch.arange(H, device=device, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(kz, ky, kx, indexing="ij")
    rad = torch.sqrt(xx * xx + yy * yy + zz * zz)
    n_shells = int(ssnr_shells.numel()) if ssnr_shells is not None else (D // 2 + 2)
    sh = torch.round(rad).to(torch.long).clamp(0, n_shells - 1)

    if ssnr_shells is not None:
        ssnr_3d = ssnr_shells.to(device).double()[sh].clamp(min=1e-6)
        mult = torch.full((H,), 2.0, dtype=torch.float64, device=device)
        mult[0] = 1.0
        if D % 2 == 0:
            mult[-1] = 1.0
        m3d = mult[None, None, :].expand(D, D, H)
        supported = den64 > 0
        shell_den_mean = torch.zeros((n_shells,), dtype=torch.float64, device=device)
        shell_counts = torch.zeros((n_shells,), dtype=torch.float64, device=device)
        shell_den_mean.scatter_add_(0, sh[supported], (den64 * m3d)[supported])
        shell_counts.scatter_add_(0, sh[supported], m3d[supported])
        d_bar = (shell_den_mean / shell_counts.clamp(min=1.0)).clamp(min=tau_floor)
        lam_3d = (d_bar[sh] / ssnr_3d).clamp(min=1e-6 * d_bar[sh])
    else:
        med_den = float(torch.median(den64[den64 > 0]).item()) if bool((den64 > 0).any()) else 1.0
        lam_3d = torch.full_like(den64, max(tau_floor, 0.02 * med_den))

    v_f64 = torch.where(den64 > 0, num64 / (den64 + lam_3d), torch.zeros_like(num64))
    if max_shell_r is not None:
        taper = torch.clamp((float(max_shell_r + 2) - rad) / 3.0, 0.0, 1.0)
        taper = 0.5 - 0.5 * torch.cos(math.pi * taper)
        v_f64 = v_f64 * taper

    v_c64 = v_f64.to(torch.complex64).contiguous()
    v_real = torch.fft.fftshift(
        torch.fft.irfftn(v_c64, s=(D, D, D), dim=(0, 1, 2)), dim=(0, 1, 2)
    ).contiguous()
    return v_c64.to(acc.device), v_real.to(acc.device)
