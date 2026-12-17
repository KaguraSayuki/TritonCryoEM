"""In-VRAM compensated FP64/TwoSum M-step accumulators, BCC SO(3) local cones, and shift stencils."""
from __future__ import annotations

import itertools
import math
from typing import Literal

import numpy as np
import torch
import triton
import triton.language as tl

from ._kernels_impl import _real_view


@triton.jit
def _twosum_accum_kernel(
    Hi,
    Lo,
    Batch,
    N_ELEM,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N_ELEM
    a = tl.load(Hi + idx, mask, 0.0)
    lo = tl.load(Lo + idx, mask, 0.0)
    b = tl.load(Batch + idx, mask, 0.0)

    # Error-free Knuth TwoSum (valid regardless of |a| vs |b|; fusion disabled at launch)
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    lo_new = lo + e

    # Renormalize once so `Hi` always holds the leading rounded sum
    s_final = s + lo_new
    lo_final = lo_new - (s_final - s)

    tl.store(Hi + idx, s_final, mask)
    tl.store(Lo + idx, lo_final, mask)


def twosum_add_inplace(hi: torch.Tensor, lo: torch.Tensor, batch: torch.Tensor) -> None:
    """In-VRAM error-free Knuth TwoSum update `hi + lo += batch` (FP32 tensors or real views)."""
    if hi.shape != lo.shape or hi.shape != batch.shape:
        raise ValueError(f"Mismatched TwoSum shapes: {hi.shape}, {lo.shape}, {batch.shape}")
    if hi.is_complex():
        twosum_add_inplace(torch.view_as_real(hi), torch.view_as_real(lo), torch.view_as_real(batch))
        return
    n_elem = hi.numel()
    _twosum_accum_kernel[(triton.cdiv(n_elem, 256),)](
        hi.reshape(-1),
        lo.reshape(-1),
        batch.reshape(-1),
        n_elem,
        BLOCK=256,
        enable_fp_fusion=False,
    )


class InVRAMAccumulator:
    """Persistent GPU-resident M-step accumulator (eliminates 96 GiB PCIe round-trips)."""

    def __init__(
        self,
        D: int,
        device: torch.device | str = "cuda",
        mode: Literal["fp64", "twosum_fp32"] = "fp64",
    ) -> None:
        self.D = int(D)
        self.H = self.D // 2 + 1
        self.device = torch.device(device)
        self.mode = mode
        if mode == "fp64":
            self.num = torch.zeros((self.D, self.D, self.H), dtype=torch.complex128, device=self.device)
            self.den = torch.zeros((self.D, self.D, self.H), dtype=torch.float64, device=self.device)
            self.num_lo = None
            self.den_lo = None
        elif mode == "twosum_fp32":
            self.num = torch.zeros((self.D, self.D, self.H), dtype=torch.complex64, device=self.device)
            self.num_lo = torch.zeros((self.D, self.D, self.H), dtype=torch.complex64, device=self.device)
            self.den = torch.zeros((self.D, self.D, self.H), dtype=torch.float32, device=self.device)
            self.den_lo = torch.zeros((self.D, self.D, self.H), dtype=torch.float32, device=self.device)
        else:
            raise ValueError(f"Unsupported accumulator mode: {mode}")

    def zero_(self) -> None:
        self.num.zero_()
        self.den.zero_()
        if self.num_lo is not None:
            self.num_lo.zero_()
            self.den_lo.zero_()

    def add_batch(self, gn_fp32: torch.Tensor, gd_fp32: torch.Tensor) -> None:
        if self.mode == "fp64":
            self.num.add_(gn_fp32.to(torch.complex128))
            self.den.add_(gd_fp32.to(torch.float64))
        else:
            twosum_add_inplace(self.num, self.num_lo, gn_fp32)
            twosum_add_inplace(self.den, self.den_lo, gd_fp32)

    def finalize_fp64(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "fp64":
            return self.num, self.den
        num64 = self.num.to(torch.complex128) + self.num_lo.to(torch.complex128)
        den64 = self.den.to(torch.float64) + self.den_lo.to(torch.float64)
        return num64, den64


# =============================================================================
# 2. BCC Tangent-Space SO(3) Cone Grid & 24-Fold Octahedral O Symmetry Group
# =============================================================================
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
    s = np.where(small[:, 0], th - (th ** 3) / 6.0, np.sin(th))
    c1 = np.where(small[:, 0], 0.5 * (th ** 2) - (th ** 4) / 24.0, 1.0 - np.cos(th))
    I = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    R = I + s[:, None, None] * K + c1[:, None, None] * K2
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
    sinc_half = np.where(half_th < 1e-8, 1.0 - (half_th ** 2) / 6.0, np.sin(half_th) / np.maximum(half_th, 1e-30))
    haar_w = np.maximum(sinc_half ** 2, 1e-12)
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
    offs = [0.0] + [k * step_px for k in range(1, half_width + 1)] + [-k * step_px for k in range(1, half_width + 1)]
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
    return torch.from_numpy(np.stack(mats, axis=0)).to(device=device, dtype=torch.float32).contiguous()


# =============================================================================
# 3. Particle-Major Fused Local-Cone `(SO(3) x R^2)` E-Step Kernel (SPEC §1.2-1.5)
# =============================================================================
