"""TritonCryoEM v0.2.0 — Closed-Loop Local-Cone Refinement, Colored-Noise Whitening,
Bayesian Soft Marginalization, In-VRAM Compensated Accumulation, Per-Particle Defocus
Refinement, and Point-Group Symmetry (Octahedral O / Cn / Dn).

Implements Astra SPEC_v0.2.0:
1. `triton_estep_local_cone`: Particle-major fused in-register `(SO(3) x R^2)` local-cone
   likelihood kernel using the exact `T_{nj}` / `Z_{nj} H_q` rotation-translation
   factorization (zero 4D intermediate slice materialization, zero atomics, zero VGPR spills).
2. `triton_refine_defocus_1d`: Per-particle 1D defocus offset refinement in registers
   (`chi + pi * lambda * s^2 * delta_df`) without re-interpolating the 3D volume.
3. `soft_mstep_microbatch_v2`: Shell-whitened (`1 / nu_h(r)`), shift-mixture-aggregated
   Top-K (`>= 99.9%` retained posterior mass) lock-free CSR Brick-Gather M-step accumulating
   directly in GPU VRAM (`complex128/float64` or Knuth 6-FLOP `TwoSum` `float32 x 2`).
4. `build_bcc_so3_cone_grid` & `build_octahedral_group`: Body-centered cubic tangent-space
   `SO(3)` local grids with Haar measure weights, plus exact 24-element Octahedral `O`
   symmetry group for general point-symmetric reconstruction.
"""

from __future__ import annotations

import itertools
import math
from typing import Callable, Literal

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._kernels_impl import (
    IS_HIP,
    _brick_gather_v2,
    _ctf_at,
    _gather_geometry_v2,
    _gather_sources_v2,
    _plane_bricks_v2,
    _prepare_ctf,
    _real_view,
    _shift_phase_v2,
    _symmetrize_backproject_kernel,
    _target_key,
    triton_mstep_backproject_v2,
)


def _cone_autotune_configs() -> list[triton.Config]:
    configs = []
    for bk, warps in ((64, 2), (128, 4), (64, 4)):
        if IS_HIP:
            for wpe in (2, 4):
                configs.append(
                    triton.Config({"BLOCK_K": bk, "waves_per_eu": wpe}, num_warps=warps, num_stages=1)
                )
        else:
            for stg in (1, 2):
                configs.append(
                    triton.Config({"BLOCK_K": bk}, num_warps=warps, num_stages=stg)
                )
    return configs


# =============================================================================
# 1. Exact Knuth 6-FLOP TwoSum In-VRAM Compensated Accumulator (SPEC_v0.2.0 §3.2)
# =============================================================================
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
@triton.jit
def _prep_local_cone_features_kernel(
    Y_ri,          # [N_b, K, 2] float32 compact unaligned particle spectra
    Coeff,         # [N_b, 8] float32 hoisted CTF polynomial coefficients (scaled to D0!)
    Shifts,        # [N_b, 2] float32 current particle shifts (shift_r, shift_c) in D0 pixels
    KX,            # [K] int32 wave-numbers
    KY,            # [K] int32 wave-numbers
    W_k,           # [K] float32 = beta_k * g(k) / nu_h(r(k)) (0 at DC!)
    A_out,         # [N_b, K] float32 = w_k * C_n(k)^2
    B_out,         # [N_b, K, 2] float32 = w_k * C_n(k) * conj(Y_n(k) * exp(+i phi(k, s_n)))
    E_part,        # [N_b, cdiv(K, BLOCK)] float32 partial weighted observation energy
    D0: tl.constexpr,
    K_ACT,
    BLOCK: tl.constexpr,
):
    pid_k = tl.program_id(0)
    n = tl.program_id(1)
    k = pid_k * BLOCK + tl.arange(0, BLOCK)
    active = k < K_ACT

    kx = tl.load(KX + k, active, 0)
    ky = tl.load(KY + k, active, 0)
    wk = tl.load(W_k + k, active, 0.0)

    yr = tl.load(Y_ri + 2 * (n * K_ACT + k), active, 0.0)
    yi = tl.load(Y_ri + 2 * (n * K_ACT + k) + 1, active, 0.0)

    sr = tl.load(Shifts + 2 * n)
    sc = tl.load(Shifts + 2 * n + 1)
    phase = _shift_phase_v2(kx, ky, sr, sc, D0)
    cs, sn = libdevice.cos(phase), libdevice.sin(phase)
    # Unshifted observation Y_un = (yr + i*yi) * (cs + i*sn)
    ur = yr * cs - yi * sn
    ui = yi * cs + yr * sn

    ctf = _ctf_at(Coeff, n, kx, ky, True)
    wc = wk * ctf
    tl.store(A_out + n * K_ACT + k, wc * ctf, active)
    # conj(Y_un) = ur - i*ui
    tl.store(B_out + 2 * (n * K_ACT + k), wc * ur, active)
    tl.store(B_out + 2 * (n * K_ACT + k) + 1, -wc * ui, active)

    e_val = tl.sum(tl.where(active, wk * (yr * yr + yi * yi), 0.0), axis=0)
    n_tiles = tl.num_programs(0)
    tl.store(E_part + n * n_tiles + pid_k, e_val)


def _cone_shift_pairs(offsets: torch.Tensor):
    """Match exact opposites in any order, preserving input indices for scatter."""
    if len(offsets) < 3 or len(offsets) % 2 == 0:
        return None
    rows = offsets.detach().tolist()
    index = {tuple(row): i for i, row in enumerate(rows)}
    if len(index) != len(rows) or (0, 0) not in index:
        return None
    pos, neg = [], []
    for (r, c), i in index.items():
        opposite = index.get((-r, -c))
        if opposite is None or not (math.isfinite(r) and math.isfinite(c)):
            return None
        if i < opposite:
            pos.append(i)
            neg.append(opposite)
    pad = [-1] * (_next_pow2(len(pos)) - len(pos))
    return torch.tensor(pos + pad + neg + pad + [index[0, 0]],
                        dtype=torch.int32, device=offsets.device)


@triton.jit
def _paired_cone_phases(Offsets, Pairs, KX, KY, H, K, D0: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(1)
    idx = tl.load(Pairs + p)
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = lane < K
    dr = tl.load(Offsets + 2 * idx, idx >= 0, 0.).to(tl.float64)
    dc = tl.load(Offsets + 2 * idx + 1, idx >= 0, 0.).to(tl.float64)
    ky = tl.load(KY + lane, active, 0).to(tl.float64)
    kx = tl.load(KX + lane, active, 0).to(tl.float64)
    phase = ((ky * dr + kx * dc) * (2.0 * math.pi / D0)).to(tl.float32)
    loc = 2 * (p * K + lane)
    tl.store(H + loc, libdevice.cos(phase), active)
    tl.store(H + loc + 1, libdevice.sin(phase), active)


@triton.autotune(
    configs=_cone_autotune_configs(),
    key=["D_VOL", "M_SHIFT", "PAIRED", "TARGET_ARCH"],
)
@triton.jit
def _local_cone_score_kernel(
    V,             # [D_VOL, D_VOL, D_VOL//2 + 1, 2] float32 3D half-volume
    R_base,        # [N_b, 9] float32 per-particle center rotation R_n
    Q_cone,        # [M_rot, 9] float32 tangent-space local rotations Q_j
    KX,            # [K] int32 wave-numbers
    KY,            # [K] int32 wave-numbers
    A_feat,        # [N_b, K] float32
    B_feat,        # [N_b, K, 2] float32
    H_shift,       # [M_SHIFT, K, 2] float32 = (cos(dphi_q), sin(dphi_q))
    E_vec,         # [N_b] float32 observation energy E_n
    Scores,        # [N_b, M_rot, OUT_WIDTH] float32 output squared whitened distance d_{njq}
    Pairs,         # optional [positive IDs, negative IDs, center ID]
    Projection,    # optional [N_b, M_rot, K, 2], after Hermitian reflection and DC handling
    PROJECTION_MODE: tl.constexpr,  # 0 direct, 1 save for this batch, 2 replay
    K_ACT,
    M_ROT,
    D_VOL: tl.constexpr,
    M_SHIFT: tl.constexpr,  # padded number of phase rows (one per pair when paired)
    OUT_WIDTH: tl.constexpr,
    PAIRED: tl.constexpr,
    TARGET_ARCH: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    n = tl.program_id(0)
    j = tl.program_id(1)
    H_VOL: tl.constexpr = D_VOL // 2 + 1

    if PROJECTION_MODE != 2:
        # Compose R_{nj} = R_n @ Q_j once per (particle, pose).
        r00 = tl.load(R_base + n * 9 + 0)
        r01 = tl.load(R_base + n * 9 + 1)
        r02 = tl.load(R_base + n * 9 + 2)
        r10 = tl.load(R_base + n * 9 + 3)
        r11 = tl.load(R_base + n * 9 + 4)
        r12 = tl.load(R_base + n * 9 + 5)
        r20 = tl.load(R_base + n * 9 + 6)
        r21 = tl.load(R_base + n * 9 + 7)
        r22 = tl.load(R_base + n * 9 + 8)

        # Only columns 0 and 1 of Q_j multiply (kx, ky, 0)^T!
        q00 = tl.load(Q_cone + j * 9 + 0)
        q01 = tl.load(Q_cone + j * 9 + 1)
        q10 = tl.load(Q_cone + j * 9 + 3)
        q11 = tl.load(Q_cone + j * 9 + 4)
        q20 = tl.load(Q_cone + j * 9 + 6)
        q21 = tl.load(Q_cone + j * 9 + 7)

        m00 = r00 * q00 + r01 * q10 + r02 * q20
        m01 = r00 * q01 + r01 * q11 + r02 * q21
        m10 = r10 * q00 + r11 * q10 + r12 * q20
        m11 = r10 * q01 + r11 * q11 + r12 * q21
        m20 = r20 * q00 + r21 * q10 + r22 * q20
        m21 = r20 * q01 + r21 * q11 + r22 * q21

    t_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    # The paired branch accumulates one even and one odd sum per phase row.
    q_idx = tl.arange(0, M_SHIFT)[:, None]
    x_acc = tl.zeros((M_SHIFT, BLOCK_K), dtype=tl.float32)
    if PAIRED:
        y_acc = tl.zeros((M_SHIFT, BLOCK_K), dtype=tl.float32)
        center_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)

    for k0 in range(0, K_ACT, BLOCK_K):
        lane = k0 + tl.arange(0, BLOCK_K)
        active = lane < K_ACT
        if PROJECTION_MODE == 2:
            idx = 2 * ((n * M_ROT + j) * K_ACT + lane)
            sr = tl.load(Projection + idx, active, 0.0)
            si = tl.load(Projection + idx + 1, active, 0.0)
        else:
            kxi = tl.load(KX + lane, active, 0)
            kyi = tl.load(KY + lane, active, 0)
            kx = kxi.to(tl.float32)
            ky = kyi.to(tl.float32)

            qx = m00 * kx + m01 * ky
            qy = m10 * kx + m11 * ky
            qz = m20 * kx + m21 * ky

            neg = qx < 0.0
            qx = tl.where(neg, -qx, qx)
            qy = tl.where(neg, -qy, qy)
            qz = tl.where(neg, -qz, qz)

            bx, by, bz = tl.floor(qx), tl.floor(qy), tl.floor(qz)
            tx, ty, tz = qx - bx, qy - by, qz - bz
            ix, iy, iz = bx.to(tl.int32), by.to(tl.int32), bz.to(tl.int32)

            sr = tl.zeros((BLOCK_K,), dtype=tl.float32)
            si = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for ez in tl.static_range(2):
                wz = tz if ez else (1.0 - tz)
                zz = (iz + ez + D_VOL) % D_VOL
                for ey in tl.static_range(2):
                    wzy = wz * (ty if ey else (1.0 - ty))
                    yy = (iy + ey + D_VOL) % D_VOL
                    for ex in tl.static_range(2):
                        w = wzy * (tx if ex else (1.0 - tx))
                        xx = ix + ex
                        addr = (zz * D_VOL + yy) * H_VOL + xx
                        m_ld = active & (w > 0.0) & (xx < H_VOL)
                        sr += tl.load(V + 2 * addr, m_ld, 0.0) * w
                        si += tl.load(V + 2 * addr + 1, m_ld, 0.0) * w

            si = tl.where(neg, -si, si)
            is_dc = (kxi == 0) & (kyi == 0)
            si = tl.where(is_dc, 0.0, si)
            if PROJECTION_MODE == 1:
                idx = 2 * ((n * M_ROT + j) * K_ACT + lane)
                tl.store(Projection + idx, sr, active)
                tl.store(Projection + idx + 1, si, active)

        ak = tl.load(A_feat + n * K_ACT + lane, active, 0.0)
        br = tl.load(B_feat + 2 * (n * K_ACT + lane), active, 0.0)
        bi = tl.load(B_feat + 2 * (n * K_ACT + lane) + 1, active, 0.0)

        t_acc += ak * (sr * sr + si * si)
        # Z_{nj}(k) = (sr + i*si) * (br + i*bi)
        zr = sr * br - si * bi
        zi = sr * bi + si * br

        # H_shift stores (cos(dphi_q), sin(dphi_q)); Re(Z * exp(-i*dphi_q)) = zr*cos + zi*sin
        h_off = 2 * (q_idx * K_ACT + lane[None, :])
        m_2d = active[None, :]
        hc = tl.load(H_shift + h_off, m_2d, 0.0)
        hs = tl.load(H_shift + h_off + 1, m_2d, 0.0)
        if PAIRED:
            # X(+t) = A + B and X(-t) = A - B, with X(0) = sum(zr).
            x_acc += zr[None, :] * hc
            y_acc += zi[None, :] * hs
            center_acc += zr
        else:
            x_acc += zr[None, :] * hc + zi[None, :] * hs

    t_tot = tl.sum(t_acc, axis=0)
    x_tot = tl.sum(x_acc, axis=1)  # [M_SHIFT]
    e_n = tl.load(E_vec + n)
    out = Scores + (n * M_ROT + j) * OUT_WIDTH
    ids = tl.arange(0, M_SHIFT)
    if PAIRED:
        y_tot = tl.sum(y_acc, axis=1)
        pos = tl.load(Pairs + ids)
        neg = tl.load(Pairs + M_SHIFT + ids)
        center = tl.load(Pairs + 2 * M_SHIFT)
        tl.store(out + pos, e_n + t_tot - 2.0 * (x_tot + y_tot), pos >= 0)
        tl.store(out + neg, e_n + t_tot - 2.0 * (x_tot - y_tot), neg >= 0)
        tl.store(out + center, e_n + t_tot - 2.0 * tl.sum(center_acc, axis=0))
    else:
        tl.store(out + ids, e_n + t_tot - 2.0 * x_tot)


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def triton_estep_local_cone(
    volume: torch.Tensor,
    y_compact: torch.Tensor,
    r_base: torch.Tensor,
    shifts_base: torch.Tensor,
    ctf_params_d0: torch.Tensor,
    q_cone: torch.Tensor,
    shift_Offsets_d0: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    w_k: torch.Tensor,
    d0: int = 360,
    *,
    paired_shifts: bool = True,
) -> torch.Tensor:
    """Evaluate whitened squared residuals `d_{njq}` `[N_b, M_rot, M_shift]` in-register.

    Note: `ctf_params_d0[:, 6]` must hold `apix_0` (`1.34` for EMPIAR-10028) so `D0 * apix_0 = L`
    matches the exact physical wave-numbers `(kx, ky)` at every pyramid box size `D_vol <= D0`!

    The default shares cosine and sine contractions between opposite
    offsets. Only symmetric stencils with unique offsets and a single center
    qualify. Pair detection reads the small stencil on the host. Other stencils
    and graph capture use the original path, as does `paired_shifts=False`.
    FP32 summation order may differ.
    """
    return _evaluate_local_cone(
        volume, y_compact, r_base, shifts_base, ctf_params_d0, q_cone,
        shift_Offsets_d0, kx, ky, w_k, d0, paired_shifts,
    )[0]


def triton_estep_local_cone_rescorable(
    volume: torch.Tensor,
    y_compact: torch.Tensor,
    r_base: torch.Tensor,
    shifts_base: torch.Tensor,
    ctf_params_d0: torch.Tensor,
    q_cone: torch.Tensor,
    shift_Offsets_d0: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    w_k: torch.Tensor,
    d0: int = 360,
    *,
    paired_shifts: bool = True,
    max_cache_bytes: int = 256 * 1024**2,
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """Score a fixed cone, returning a one-use scorer for the updated CTF.

    Only the interpolation S[n,j,k] and offset phases are shared. Use on the
    same stream without modifying the input tensors between calls. Exceeding
    the storage budget, untracked inputs, or a tracked in-place change forces
    full recomputation. No projection survives a rescore or enters a global cache.
    """
    before = (volume, y_compact, r_base, shifts_base)
    after = (q_cone, shift_Offsets_d0, kx, ky, w_k)
    fixed = before + after
    versions = None
    if (volume.dtype == torch.complex64
            and r_base.dtype == q_cone.dtype == torch.float32
            and not any(t.is_inference() for t in fixed)
            and not (volume.is_cuda and torch.cuda.is_current_stream_capturing())):
        versions = tuple(t._version for t in fixed)
    first, saved = _evaluate_local_cone(
        *before, ctf_params_d0, *after, d0, paired_shifts,
        max_cache_bytes=max_cache_bytes if versions is not None else 0,
    )
    ctf_spec = (ctf_params_d0.shape, ctf_params_d0.dtype, ctf_params_d0.device)
    consumed = False

    def rescore(updated_ctf: torch.Tensor) -> torch.Tensor:
        nonlocal saved, consumed
        if consumed:
            raise RuntimeError("The local cone can only be rescored once")
        if (updated_ctf.shape, updated_ctf.dtype, updated_ctf.device) != ctf_spec:
            raise ValueError("The updated CTF must keep its shape, dtype and device")
        consumed = True
        if saved is not None and versions != tuple(t._version for t in fixed):
            saved = None
        try:
            return _evaluate_local_cone(
                *before, updated_ctf, *after, d0, paired_shifts, saved=saved,
            )[0]
        finally:
            saved = None

    return first, rescore


def _evaluate_local_cone(
    volume, y_compact, r_base, shifts_base, ctf_params_d0, q_cone, shift_Offsets_d0,
    kx, ky, w_k, d0, paired_shifts, *, max_cache_bytes=0, saved=None,
):
    device = volume.device
    D_vol = int(volume.shape[0])
    N_b, K_act = int(y_compact.shape[0]), int(y_compact.shape[1])
    M_rot = int(q_cone.shape[0])
    M_shift = int(shift_Offsets_d0.shape[0])
    pairs = None
    projection = None
    mode = 0
    if saved is not None:
        projection, H_shift, pairs = saved
        mode = 2
    elif paired_shifts and not (volume.is_cuda and torch.cuda.is_current_stream_capturing()):
        pairs = _cone_shift_pairs(shift_Offsets_d0)
    M_shift_pad = _next_pow2(M_shift) if pairs is None else M_shift

    y_ri = torch.view_as_real(y_compact.contiguous()) if y_compact.is_complex() else y_compact.contiguous()
    coeff = _prepare_ctf(ctf_params_d0.contiguous(), d0)

    A_feat = torch.empty((N_b, K_act), dtype=torch.float32, device=device)
    B_feat = torch.empty((N_b, K_act, 2), dtype=torch.float32, device=device)
    n_k_tiles = triton.cdiv(K_act, 256)
    E_part = torch.empty((N_b, n_k_tiles), dtype=torch.float32, device=device)

    _prep_local_cone_features_kernel[(n_k_tiles, N_b)](
        y_ri,
        coeff,
        shifts_base.contiguous(),
        kx.contiguous(),
        ky.contiguous(),
        w_k.contiguous(),
        A_feat,
        B_feat,
        E_part,
        D0=d0,
        K_ACT=K_act,
        BLOCK=256,
        enable_fp_fusion=False,
    )
    E_vec = E_part.sum(dim=1)

    if saved is not None:
        phase_rows = H_shift.shape[0]
    elif pairs is not None:
        phase_rows = (pairs.numel() - 1) // 2
        H_shift = torch.empty((phase_rows, K_act, 2), dtype=torch.float32, device=device)
        _paired_cone_phases[(n_k_tiles, phase_rows)](
            shift_Offsets_d0.contiguous(), pairs, kx.contiguous(), ky.contiguous(), H_shift,
            K_act, d0, 256, enable_fp_fusion=False,
        )
    else:
        phase_rows = M_shift_pad
        H_shift = torch.zeros((M_shift_pad, K_act, 2), dtype=torch.float32, device=device)
        dr = shift_Offsets_d0[:, 0:1].to(torch.float64)
        dc = shift_Offsets_d0[:, 1:2].to(torch.float64)
        dphi = ((ky[None, :].to(torch.float64) * dr + kx[None, :].to(torch.float64) * dc) * (2.0 * math.pi / d0)).to(torch.float32)
        H_shift[:M_shift, :, 0] = torch.cos(dphi)
        H_shift[:M_shift, :, 1] = torch.sin(dphi)

    if max_cache_bytes > 0:
        size = 2 * N_b * M_rot * K_act
        plan_bytes = H_shift.numel() * H_shift.element_size()
        if pairs is not None:
            plan_bytes += pairs.numel() * pairs.element_size()
        if size < 2**31 and 4 * size + plan_bytes <= max_cache_bytes:
            try:
                projection = torch.empty(
                    (N_b, M_rot, K_act, 2), dtype=torch.float32, device=device,
                )
            except torch.OutOfMemoryError:
                pass
            else:
                saved = (projection, H_shift, pairs)
                mode = 1

    scores_pad = torch.empty((N_b, M_rot, M_shift_pad), dtype=torch.float32, device=device)
    _local_cone_score_kernel[(N_b, M_rot)](
        _real_view(volume.contiguous()),
        r_base.contiguous().reshape(N_b, 9),
        q_cone.contiguous().reshape(M_rot, 9),
        kx.contiguous(),
        ky.contiguous(),
        A_feat,
        B_feat,
        H_shift,
        E_vec,
        scores_pad,
        pairs,
        # A dummy FP32 pointer keeps all three modes on the same autotune key
        # and BLOCK_K reduction order. Mode 0 never dereferences this argument.
        projection if projection is not None else H_shift,
        PROJECTION_MODE=mode,
        K_ACT=K_act,
        M_ROT=M_rot,
        D_VOL=D_vol,
        M_SHIFT=phase_rows,
        OUT_WIDTH=M_shift_pad,
        PAIRED=pairs is not None,
        TARGET_ARCH=_target_key(device),
        enable_fp_fusion=False,
    )
    return scores_pad[:, :, :M_shift], saved


# =============================================================================
# 4. Per-Particle 1D Defocus Refinement via Exact 4-Harmonic Trig Factorization
#    (Zero 3D Re-Interpolation, Zero Loops, Zero VGPR Spills!)
# =============================================================================
@triton.jit
def _prep_defocus_trig_features_kernel(
    V,             # [D_VOL, D_VOL, H_VOL, 2]
    Y_ri,          # [N_c, K_ACT, 2]
    R_curr,        # [N_c, 9]
    Shifts,        # [N_c, 2] in D0 pixels
    Coeff,         # [N_c, 8] from _prepare_ctf(ctf_params_d0, D0)
    KX,            # [K_ACT] int32
    KY,            # [K_ACT] int32
    W_k,           # [K_ACT] or [N_c, K_ACT] float32
    T_feat,        # [N_c, 4, K_ACT] float32 harmonic sufficient statistics
    E_part,        # [N_c, n_k_tiles] float32 constant baseline partial sums
    D_VOL: tl.constexpr,
    D0: tl.constexpr,
    K_ACT: tl.constexpr,
    W_IS_2D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile_k = tl.program_id(0)
    n = tl.program_id(1)
    H_VOL: tl.constexpr = D_VOL // 2 + 1
    lane = tile_k * BLOCK + tl.arange(0, BLOCK)
    active = lane < K_ACT

    kxi = tl.load(KX + lane, active, 0)
    kyi = tl.load(KY + lane, active, 0)
    kx = kxi.to(tl.float32)
    ky = kyi.to(tl.float32)
    if W_IS_2D:
        wk = tl.load(W_k + n * K_ACT + lane, active, 0.0)
    else:
        wk = tl.load(W_k + lane, active, 0.0)

    r00 = tl.load(R_curr + n * 9 + 0)
    r01 = tl.load(R_curr + n * 9 + 1)
    r10 = tl.load(R_curr + n * 9 + 3)
    r11 = tl.load(R_curr + n * 9 + 4)
    r20 = tl.load(R_curr + n * 9 + 6)
    r21 = tl.load(R_curr + n * 9 + 7)

    # Interpolate 3D volume ONCE per (particle, frequency)
    qx = r00 * kx + r01 * ky
    qy = r10 * kx + r11 * ky
    qz = r20 * kx + r21 * ky
    neg = qx < 0.0
    qx = tl.where(neg, -qx, qx)
    qy = tl.where(neg, -qy, qy)
    qz = tl.where(neg, -qz, qz)
    bx, by, bz = tl.floor(qx), tl.floor(qy), tl.floor(qz)
    tx, ty, tz = qx - bx, qy - by, qz - bz
    ix, iy, iz = bx.to(tl.int32), by.to(tl.int32), bz.to(tl.int32)

    vr = tl.zeros((BLOCK,), dtype=tl.float32)
    vi = tl.zeros((BLOCK,), dtype=tl.float32)
    for ez in tl.static_range(2):
        wz = tz if ez else (1.0 - tz)
        zz = (iz + ez + D_VOL) % D_VOL
        for ey in tl.static_range(2):
            wzy = wz * (ty if ey else (1.0 - ty))
            yy = (iy + ey + D_VOL) % D_VOL
            for ex in tl.static_range(2):
                w = wzy * (tx if ex else (1.0 - tx))
                xx = ix + ex
                addr = (zz * D_VOL + yy) * H_VOL + xx
                m_ld = active & (w > 0.0) & (xx < H_VOL)
                vr += tl.load(V + 2 * addr, m_ld, 0.0) * w
                vi += tl.load(V + 2 * addr + 1, m_ld, 0.0) * w
    vi = tl.where(neg, -vi, vi)
    vi = tl.where((kxi == 0) & (kyi == 0), 0.0, vi)

    sr_px = tl.load(Shifts + 2 * n)
    sc_px = tl.load(Shifts + 2 * n + 1)
    yr = tl.load(Y_ri + 2 * (n * K_ACT + lane), active, 0.0)
    yi = tl.load(Y_ri + 2 * (n * K_ACT + lane) + 1, active, 0.0)
    ph = _shift_phase_v2(kxi, kyi, sr_px, sc_px, D0)
    cs_p, sn_p = libdevice.cos(ph), libdevice.sin(ph)
    ur = yr * cs_p - yi * sn_p
    ui = yi * cs_p + yr * sn_p

    axx = tl.load(Coeff + 8 * n + 0)
    axy = tl.load(Coeff + 8 * n + 1)
    ayy = tl.load(Coeff + 8 * n + 2)
    a4 = tl.load(Coeff + 8 * n + 3)
    b2 = tl.load(Coeff + 8 * n + 4)
    phi0 = tl.load(Coeff + 8 * n + 5)
    amp = tl.load(Coeff + 8 * n + 6)
    wa = tl.load(Coeff + 8 * n + 7)

    kx2 = kx * kx
    ky2 = ky * ky
    u = kx2 + ky2
    chi_base = axx * kx2 + axy * (kx * ky) + ayy * ky2 - a4 * (u * u) + phi0
    env = -libdevice.exp(-b2 * u)
    sb = libdevice.sin(chi_base)
    cb = libdevice.cos(chi_base)

    # Exact Rank-2 linear CTF basis C(delta) = c0*cos(delta*alpha_k) + c1*sin(delta*alpha_k)
    c0 = env * (amp * sb + wa * cb)
    c1 = env * (amp * cb - wa * sb)

    u2 = ur * ur + ui * ui
    v2 = vr * vr + vi * vi
    uv = ur * vr + ui * vi
    c0_sq = c0 * c0
    c1_sq = c1 * c1

    t0 = tl.where(active, wk * (u2 + 0.5 * v2 * (c0_sq + c1_sq)), 0.0)
    tl.store(E_part + n * tl.num_programs(0) + tile_k, tl.sum(t0, axis=0))

    tl.store(T_feat + (n * 4 + 0) * K_ACT + lane, (-2.0 * wk) * uv * c0, active)
    tl.store(T_feat + (n * 4 + 1) * K_ACT + lane, (-2.0 * wk) * uv * c1, active)
    tl.store(T_feat + (n * 4 + 2) * K_ACT + lane, (0.5 * wk) * v2 * (c0_sq - c1_sq), active)
    tl.store(T_feat + (n * 4 + 3) * K_ACT + lane, wk * v2 * (c0 * c1), active)


@triton.jit
def _defocus_pair_basis(KX, KY, Rates, B, K: tl.constexpr, SHELLS: tl.constexpr,
                        BLOCK: tl.constexpr):
    pair = tl.program_id(1)
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    radius2 = tl.load(KX + k, k < K, 0.).to(tl.float64)
    if not SHELLS:
        y = tl.load(KY + k, k < K, 0.).to(tl.float64)
        radius2 = radius2 * radius2 + y * y
    phase = tl.load(Rates + pair) * radius2
    c, s = libdevice.cos(phase), libdevice.sin(phase)
    dst = B + pair * (4 * K) + k
    tl.store(dst, c, k < K)
    tl.store(dst + K, s, k < K)
    tl.store(dst + 2 * K, c * c - s * s, k < K)
    tl.store(dst + 3 * K, 2. * c * s, k < K)


@triton.jit
def _defocus_pair_sums(T, B, Order, Partial, K: tl.constexpr, M: tl.constexpr,
                       BLOCK: tl.constexpr):
    """Reduce the even and odd parts once for both signs of each offset."""
    tile, pair, n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    tiles = tl.num_programs(0)
    k = tile * BLOCK + tl.arange(0, BLOCK)
    t = T + n * (4 * K) + k
    a = tl.load(t, k < K, 0.)
    c = tl.load(t + 2 * K, k < K, 0.)
    lo = tl.load(Order + pair)
    dst = Partial + n * M * tiles + tile
    if pair < M // 2:
        b = tl.load(t + K, k < K, 0.)
        d = tl.load(t + 3 * K, k < K, 0.)
        basis = B + pair * (4 * K) + k
        even = tl.sum(a * tl.load(basis, k < K, 0.) +
                      c * tl.load(basis + 2 * K, k < K, 0.), axis=0)
        odd = tl.sum(b * tl.load(basis + K, k < K, 0.) +
                     d * tl.load(basis + 3 * K, k < K, 0.), axis=0)
        hi = tl.load(Order + M - 1 - pair)
        tl.store(dst + lo * tiles, even - odd)
        tl.store(dst + hi * tiles, even + odd)
    else:
        tl.store(dst + lo * tiles, tl.sum(a + c, axis=0))


def _paired_defocus_reduce(features, basis, order, shell):
    n, _, k = features.shape
    if shell is not None:
        # Equal squared radii share x, but the four coefficients retain astigmatism.
        merged = features.new_zeros((n, 4, basis.shape[-1]))
        features = merged.scatter_add_(2, shell.expand(n, 4, k), features)
        k = features.shape[-1]
    m = order.numel()
    tiles = triton.cdiv(k, 256)
    partial = features.new_empty((n, m, tiles))
    _defocus_pair_sums[(tiles, (m + 1) // 2, n)](
        features, basis, order, partial, k, m, 256, enable_fp_fusion=False,
    )
    return partial.sum(-1)


def triton_refine_defocus_1d(
    volume: torch.Tensor,
    y_compact: torch.Tensor,
    r_curr: torch.Tensor,
    shifts_curr: torch.Tensor,
    ctf_params_d0: torch.Tensor,
    delta_df_A: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    w_k: torch.Tensor,
    d0: int = 360,
    chunk_size: int = 64,
    *,
    method: Literal["baseline", "paired", "paired_shell"] = "paired",
) -> torch.Tensor:
    """Evaluate [N_b, M_df] whitened residuals with one projection per particle.

    The baseline uses the original chunked FP32 reduction. The default reuses
    sine/cosine terms for symmetric offset sets in arbitrary order. Asymmetric
    grids fall back to the baseline. The optional shell sum uses FP32 scatter
    additions whose order may vary. Close ties can change under rounding.
    """
    if method not in ("baseline", "paired", "paired_shell"):
        raise ValueError("method must be baseline, paired or paired_shell")
    device = volume.device
    D_vol = int(volume.shape[0])
    N_b, K_act = int(y_compact.shape[0]), int(y_compact.shape[1])
    M_df = int(delta_df_A.numel())

    y_ri = torch.view_as_real(y_compact.contiguous()) if y_compact.is_complex() else y_compact.contiguous()
    v_ri = _real_view(volume.contiguous())
    r_flat = r_curr.contiguous().reshape(N_b, 9)
    shifts_c = shifts_curr.contiguous()
    ctf_c = ctf_params_d0.contiguous()
    kx_c = kx.contiguous()
    ky_c = ky.contiguous()
    w_c = w_k.contiguous()
    w_is_2d = w_c.ndim == 2

    order = shell = None
    if method != "baseline" and M_df > 1 and N_b:
        # Small metadata arrays only. Avoid a device-wide sync per scalar check.
        delta = delta_df_A.detach().to(device="cpu", dtype=torch.float64).numpy()
        perm = np.argsort(delta)
        offsets = delta[perm]
        if np.array_equal(offsets, -offsets[::-1]):
            groups = {}
            for i, row in enumerate(ctf_c.tolist()):
                groups.setdefault((row[3], row[6]), []).append(i)
            if len(groups) > 1:
                # Process one optics group at a time to bound phase-table memory.
                result = torch.empty((N_b, M_df), device=device, dtype=torch.float32)
                for indices in groups.values():
                    idx = torch.tensor(indices, device=device)
                    result[idx] = triton_refine_defocus_1d(
                        volume, y_compact[idx], r_curr[idx], shifts_curr[idx],
                        ctf_c[idx], delta_df_A, kx_c, ky_c,
                        w_c[idx] if w_is_2d else w_c, d0, chunk_size, method=method,
                    )
                return result
            lam, px = next(iter(groups))
            rates = -offsets[:M_df // 2] * (math.pi * lam / (d0 * px)**2)
            rates = torch.as_tensor(rates, device=device)
            order = torch.as_tensor(perm, dtype=torch.int32, device=device)
            x_grid = kx_c
            if method == "paired_shell":
                r2 = kx_c.double().square() + ky_c.double().square()
                x_grid, shell = torch.unique(r2, return_inverse=True)
            width = x_grid.numel()
            B_mat = torch.empty((M_df // 2, 4, width), device=device, dtype=torch.float32)
            _defocus_pair_basis[(triton.cdiv(width, 256), M_df // 2)](
                x_grid, ky_c, rates, B_mat, width, shell is not None, 256, enable_fp_fusion=False,
            )

    coeff_all = _prepare_ctf(ctf_c, d0)
    if order is None:
        u_f64 = kx_c.to(torch.float64) ** 2 + ky_c.to(torch.float64) ** 2
        ddf_f64 = delta_df_A.to(device=device, dtype=torch.float64)
        same_optics = bool(
            torch.allclose(ctf_c[:, 3], ctf_c[0:1, 3], rtol=0.0, atol=1e-9)
            and torch.allclose(ctf_c[:, 6], ctf_c[0:1, 6], rtol=0.0, atol=1e-9)
        )
        if same_optics:
            lam0 = float(ctf_c[0, 3].item())
            px0 = float(ctf_c[0, 6].item())
            alpha_k = (math.pi * lam0 / ((float(d0) * px0) ** 2)) * u_f64  # [K_act]
            x = alpha_k[:, None] * ddf_f64[None, :]  # [K_act, M_df]
            B_mat = torch.cat(
                [torch.cos(x), torch.sin(x), torch.cos(2.0 * x), torch.sin(2.0 * x)],
                dim=0,
            ).to(torch.float32).contiguous()  # [4 * K_act, M_df]
        else:
            B_mat = None

    n_k_tiles = triton.cdiv(K_act, 256)
    out = torch.empty((N_b, M_df), dtype=torch.float32, device=device)

    for start in range(0, N_b, chunk_size):
        end = min(start + chunk_size, N_b)
        nc = end - start
        T_feat = torch.empty((nc, 4, K_act), dtype=torch.float32, device=device)
        E_part = torch.empty((nc, n_k_tiles), dtype=torch.float32, device=device)
        w_slice = w_c[start:end] if w_is_2d else w_c

        _prep_defocus_trig_features_kernel[(n_k_tiles, nc)](
            v_ri,
            y_ri[start:end],
            r_flat[start:end],
            shifts_c[start:end],
            coeff_all[start:end],
            kx_c,
            ky_c,
            w_slice,
            T_feat,
            E_part,
            D_VOL=D_vol,
            D0=d0,
            K_ACT=K_act,
            W_IS_2D=w_is_2d,
            BLOCK=256,
            enable_fp_fusion=False,
        )
        e_const = E_part.sum(dim=1, keepdim=True)  # [nc, 1]
        if order is not None:
            out[start:end] = e_const + _paired_defocus_reduce(T_feat, B_mat, order, shell)
            continue
        t_flat = T_feat.reshape(nc, 4 * K_act)
        if B_mat is not None:
            # Pure chunked elementwise contraction (`k_step=4096`, fits 64 MB Infinity Cache, zero rocBLAS Split-K!)
            acc_m = torch.zeros((nc, M_df), dtype=torch.float32, device=device)
            for k0 in range(0, 4 * K_act, 4096):
                k1 = min(k0 + 4096, 4 * K_act)
                acc_m = acc_m + (t_flat[:, k0:k1, None] * B_mat[None, k0:k1, :]).sum(dim=1)
            out[start:end] = e_const + acc_m
        else:
            for i in range(nc):
                lam_i = float(ctf_c[start + i, 3].item())
                px_i = float(ctf_c[start + i, 6].item())
                xi = ((math.pi * lam_i / ((float(d0) * px_i) ** 2)) * u_f64)[:, None] * ddf_f64[None, :]
                bi = torch.cat(
                    [torch.cos(xi), torch.sin(xi), torch.cos(2.0 * xi), torch.sin(2.0 * xi)],
                    dim=0,
                ).to(torch.float32)
                acc_i = torch.zeros((M_df,), dtype=torch.float32, device=device)
                for k0 in range(0, 4 * K_act, 4096):
                    k1 = min(k0 + 4096, 4 * K_act)
                    acc_i = acc_i + (t_flat[i, k0:k1, None] * bi[k0:k1, :]).sum(dim=0)
                out[start + i] = e_const[i] + acc_i

    return out


# =============================================================================
# 5. Posterior Integration (99.9% Mass Retention) & Whitened Soft CSR M-Step
# =============================================================================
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
        if (not enforce_mass_target) or k_rot >= M_rot or bool((raw_retained_mass >= mass_target - 1e-7).all()):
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
        "p_top_q": p_top_q,                  # [N_b, k_rot, M_shift] normalized to sum to 1 per particle
        "rho_top": p_top_q.sum(dim=-1),      # [N_b, k_rot]
        "retained_mass": raw_retained_mass,  # Exact pre-renormalization retained posterior mass!
    }


def _backproject_source_whitened_v2(
    p_grid: torch.Tensor,
    w_src_flat: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor,
    particle_weights: torch.Tensor,
    r_cut: int,
    symmetry_group: torch.Tensor | None = None,
    brick: int = 4,
    warps: int = 2,
    max_slices: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CSR Brick-Gather M-step applying exact 2D source-frequency weights `w_src_flat` (`1 / nu(k)`)
    to BOTH numerator and denominator BEFORE trilinear interpolation, with packed-source reuse across
    off-lattice symmetry mates when `symmetry_group` is supplied. Automatically chunks `N > max_slices`
    so 32-bit offsets and WDDM kernel durations stay strictly bounded."""
    N, D, H = p_grid.shape
    if max_slices <= 0:
        max_slices = 512
    device = p_grid.device
    if N > max_slices:
        num_acc = torch.zeros((D, D, H), dtype=torch.complex64, device=device)
        den_acc = torch.zeros((D, D, H), dtype=torch.float32, device=device)
        for s0 in range(0, N, max_slices):
            s1 = min(s0 + max_slices, N)
            w_sub = w_src_flat if w_src_flat.ndim == 1 else w_src_flat[s0:s1]
            gn_s, gd_s = _backproject_source_whitened_v2(
                p_grid[s0:s1], w_sub, rotations[s0:s1], ctf_params[s0:s1], particle_weights[s0:s1],
                r_cut=r_cut, symmetry_group=symmetry_group, brick=brick, warps=warps, max_slices=max_slices,
            )
            num_acc.add_(gn_s)
            den_acc.add_(gd_s)
        return num_acc, den_acc

    r_eff = max(0, min(int(r_cut), D // 2 - 1))
    coeff = _prepare_ctf(ctf_params.contiguous(), D)

    x = torch.empty((N, D * H, 3), dtype=torch.float32, device=device)
    # Pack `[Re(rho * C * z), Im(rho * C * z), rho * C^2]` ONCE, then apply exact 2D source `1 / nu(k)`!
    _gather_sources_v2[(triton.cdiv(D * H, 256), N)](
        _real_view(p_grid.contiguous()),
        coeff,
        particle_weights.contiguous(),
        x,
        rotations,
        D,
        r_eff,
        True,
        True,
        False,
        256,
        enable_fp_fusion=False,
    )
    if w_src_flat.ndim == 1:
        x.mul_(w_src_flat[None, :, None])
    else:
        x.mul_(w_src_flat[:, :, None])

    return _gather_packed(x, rotations, D, r_eff, symmetry_group, brick, warps)


def _gather_packed(x, rotations, D, r_eff, symmetry_group=None, brick=4, warps=2, *,
                   centered=False):
    """Grid a packed source triple. All independent entries through r_eff must be defined."""
    N, H, device = len(rotations), D // 2 + 1, x.device
    bx, by = triton.cdiv(D // 2, brick), triton.cdiv(D, brick)
    count = bx * by * by
    counts = torch.zeros((count,), dtype=torch.int32, device=device)
    ids = torch.empty((N * by * by * 6,), dtype=torch.int32, device=device)
    geometry = torch.empty((N, 16), dtype=torch.float32, device=device)
    if symmetry_group is None:
        mates = [rotations.contiguous()]
        scale = 1.0
    else:
        mates = [torch.matmul(g.unsqueeze(0), rotations).contiguous() for g in symmetry_group.to(device=device, dtype=torch.float32)]
        scale = 1.0 / float(len(mates))

    if not centered or len(mates) > 1:
        num_tot = torch.zeros((D, D, H), dtype=torch.complex64, device=device)
        den_tot = torch.zeros((D, D, H), dtype=torch.float32, device=device)

    for r_mate in mates:
        num = torch.zeros((D, D, H), dtype=torch.complex64, device=device)
        den = torch.zeros((D, D, H), dtype=torch.float32, device=device)
        counts.zero_()
        _gather_geometry_v2[(triton.cdiv(N, 128),)](
            r_mate, geometry, N, 128, num_warps=4, enable_fp_fusion=False
        )
        _plane_bricks_v2[(triton.cdiv(by * by, 128), N)](
            geometry, counts, counts, ids, D, N, r_eff, brick, False, 128, num_warps=4, enable_fp_fusion=False
        )
        ends = torch.cumsum(counts, 0, dtype=torch.int32)
        counts.zero_()
        _plane_bricks_v2[(triton.cdiv(by * by, 128), N)](
            geometry, counts, ends, ids, D, N, r_eff, brick, True, 128, num_warps=4, enable_fp_fusion=False
        )
        options = dict(WIDE_ACC=True, LOCAL_TENT=True) if centered else {}
        _brick_gather_v2[(count,)](
            x, geometry, ends, ids, _real_view(num), den, D, r_eff, brick,
            num_warps=warps, enable_fp_fusion=False, **options
        )
        _symmetrize_backproject_kernel[(triton.cdiv(D * D, 256), 2)](
            _real_view(num), den, D, 256, num_warps=4
        )
        if centered and len(mates) == 1:
            return num, den
        if scale == 1.0:
            num_tot.add_(num)
            den_tot.add_(den)
        else:
            num_tot.add_(num, alpha=scale)
            den_tot.add_(den, alpha=scale)

    return num_tot, den_tot


@triton.jit
def _shift_mixture_sources_kernel(
    Y, N_IDX, SHIFTS, P_Q, RHO, COS_OFF, SIN_OFF, KX, KY, Z,
    K_ACT, M_SHIFT: tl.constexpr, D0: tl.constexpr,
    Y_STRIDE_N: tl.constexpr, Y_STRIDE_K: tl.constexpr,
    IDX_STRIDE: tl.constexpr, SHIFT_STRIDE_N: tl.constexpr,
    SHIFT_STRIDE_Q: tl.constexpr, P_STRIDE_T: tl.constexpr,
    P_STRIDE_Q: tl.constexpr, RHO_STRIDE: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_Q: tl.constexpr,
):
    """One bounded tile of the conditional shift mixture and positive base phase."""
    t = tl.program_id(0)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    q = tl.arange(0, BLOCK_Q)
    n = tl.load(N_IDX + t * IDX_STRIDE)
    rho = tl.load(RHO + t * RHO_STRIDE)
    p = tl.load(P_Q + t * P_STRIDE_T + q * P_STRIDE_Q, q < M_SHIFT, 0.0)
    w = p / rho
    off = q[:, None] * K_ACT + k[None, :]
    mask = (q[:, None] < M_SHIFT) & (k[None, :] < K_ACT)
    co = tl.load(COS_OFF + off, mask, 0.0)
    si = tl.load(SIN_OFF + off, mask, 0.0)
    mix_re = tl.sum(w[:, None] * co, axis=0)
    mix_im = tl.sum(w[:, None] * si, axis=0)

    sy = tl.load(SHIFTS + n * SHIFT_STRIDE_N)
    sx = tl.load(SHIFTS + n * SHIFT_STRIDE_N + SHIFT_STRIDE_Q)
    ky = tl.load(KY + k, k < K_ACT, 0.0)
    kx = tl.load(KX + k, k < K_ACT, 0.0)
    phase = (sy * ky + sx * kx) * (2.0 * math.pi / D0)
    base_re = libdevice.cos(phase)
    base_im = libdevice.sin(phase)
    y_off = 2 * (n * Y_STRIDE_N + k * Y_STRIDE_K)
    yr = tl.load(Y + y_off, k < K_ACT, 0.0)
    yi = tl.load(Y + y_off + 1, k < K_ACT, 0.0)
    shifted_re = yr * base_re - yi * base_im
    shifted_im = yr * base_im + yi * base_re
    zr = shifted_re * mix_re - shifted_im * mix_im
    zi = shifted_re * mix_im + shifted_im * mix_re
    z_off = 2 * (t * K_ACT + k)
    tl.store(Z + z_off, zr, k < K_ACT)
    tl.store(Z + z_off + 1, zi, k < K_ACT)


def _shift_mixture_sources(
    y_compact: torch.Tensor,
    n_idx: torch.Tensor,
    shifts_base: torch.Tensor,
    p_q: torch.Tensor,
    rho: torch.Tensor,
    cos_off: torch.Tensor,
    sin_off: torch.Tensor,
    kx_f: torch.Tensor,
    ky_f: torch.Tensor,
    d0: int,
) -> torch.Tensor:
    """Fuse shift reduction, observation gather, and base-phase application.

    The posterior slice chunk remains bounded by the caller. Each program holds
    only ``next_power_of_2(M_shift) * 64`` mixture elements, independent of K.
    This avoids six launches per 2048-frequency block and its large temporary.
    """
    T_act, K_act = n_idx.numel(), y_compact.shape[1]
    z = torch.empty((T_act, K_act), dtype=torch.complex64, device=y_compact.device)
    if T_act == 0 or K_act == 0:
        return z
    _shift_mixture_sources_kernel[(T_act, triton.cdiv(K_act, 64))](
        torch.view_as_real(y_compact), n_idx, shifts_base, p_q, rho,
        cos_off, sin_off, kx_f, ky_f, torch.view_as_real(z),
        K_act, p_q.shape[1], d0,
        y_compact.stride(0), y_compact.stride(1), n_idx.stride(0),
        shifts_base.stride(0), shifts_base.stride(1),
        p_q.stride(0), p_q.stride(1), rho.stride(0),
        BLOCK_K=64, BLOCK_Q=triton.next_power_of_2(p_q.shape[1]),
        num_warps=4, enable_fp_fusion=False,
    )
    return z


def accumulate_whitened_soft_mstep_batch(
    acc: InVRAMAccumulator,
    y_compact: torch.Tensor,        # [N_b, K_act] complex64
    r_base: torch.Tensor,           # [N_b, 3, 3]
    shifts_base_d0: torch.Tensor,   # [N_b, 2]
    ctf_params_d0: torch.Tensor,    # [N_b, 9] (col 6 = apix_0 at grid size d0)
    q_cone: torch.Tensor,           # [M_rot, 3, 3]
    shift_offsets_d0: torch.Tensor, # [M_shift, 2]
    post: dict[str, torch.Tensor],  # Output of select_posterior_topk
    kx: torch.Tensor,               # [K_act] int32
    ky: torch.Tensor,               # [K_act] int32
    inv_nu_k: torch.Tensor,         # [K_act] or [N_b, K_act] float32 = 1.0 / nu_h(k)
    d0: int = 360,
    fourier_radius_cutoff: float | None = None,
    symmetry_group: torch.Tensor | None = None,
    *,
    method: Literal["legacy", "auto", "centered", "scatter64", "factorized"] = "auto",
) -> int:
    """Apply source-frequency whitening before adjoint interpolation.

    On contiguous FP64 C1 accumulators and ordered compact disks with four
    opposite shift pairs plus zero, `auto` selects direct FP64 scatter.
    For integer coordinates it uses `factorized` to share axis phases,
    precontract shift weights and partition the central scatter.
    `centered` keeps the CSR gather and uses voxel-relative tent coordinates.
    Unsupported layouts, crops, weights and shift sets retain the legacy path.

    Note on `d0` and `ctf_params_d0[:, 6]`:
    - `d0` is the grid size on which `(kx, ky)` and `shifts_base_d0` are defined (`L_phys = d0 * apix_d0`).
    - For Fourier cropping (`D_vol < d0` at fixed physical box `L_phys = 482.4 A`), pass `d0 = 360` and
      `apix_d0 = 1.34`; `ctf_sel[:, 6]` is scaled to `1.34 * (360 / D_vol)` so `D_vol * apix_vol == 482.4 A`.
    - For real-space zero-padding (`540x540` padded FFT at `apix = 1.34`), pass `d0 = 540`, `acc.D = 540`,
      and `apix_d0 = 1.34` (`L_pad = 540 * 1.34 = 723.6 A`); pixel shifts remain unscaled!
    """
    if method not in ("legacy", "auto", "centered", "scatter64", "factorized"):
        raise ValueError(f"Unknown M-step method {method!r}")
    device = acc.device
    D_vol = acc.D
    H_vol = acc.H
    if kx.numel() == 0:
        return 0
    j_top = post["j_top"]            # [N_b, k_rot]
    active_rot = post["active_rot"]  # [N_b, k_rot]
    p_top_q = post["p_top_q"]        # [N_b, k_rot, M_shift]
    rho_top = post["rho_top"]        # [N_b, k_rot]

    # Strictly filter source frequencies that fit inside target `D_vol` half-space `[D_vol, H_vol]`
    # (`0 <= kx < H_vol` and `-D_vol//2 <= ky < D_vol//2`) so `flat_vol` can NEVER exceed `D_vol * H_vol - 1`!
    half_d = D_vol // 2
    in_box = (kx >= 0) & (kx < H_vol) & (ky >= -half_d) & (ky < half_d)
    if fourier_radius_cutoff is not None:
        r_lim2 = float(fourier_radius_cutoff) * float(fourier_radius_cutoff)
        in_box = in_box & ((kx.to(torch.float32) ** 2 + ky.to(torch.float32) ** 2) <= r_lim2 + 1e-4)
    if not bool(in_box.all()):
        y_compact = y_compact[:, in_box].contiguous()
        kx = kx[in_box].contiguous()
        ky = ky[in_box].contiguous()
        inv_nu_k = (inv_nu_k[in_box] if inv_nu_k.ndim == 1 else inv_nu_k[:, in_box]).contiguous()
    if kx.numel() == 0:
        return 0

    n_idx_all, r_slot_all = torch.nonzero(active_rot, as_tuple=True)
    T_total = int(n_idx_all.numel())
    if T_total == 0:
        return 0

    r_vol = torch.remainder(ky, D_vol).to(torch.long)
    c_vol = kx.to(torch.long)
    flat_vol = r_vol * H_vol + c_vol
    # The compact path consumes the same row-major independent disk as compact_disk.
    # Holes are allowed. Duplicates and redundant conjugates require legacy index_copy_.
    indexable = kx.dtype in (torch.int32, torch.int64) and ky.dtype in (torch.int32, torch.int64)
    if (method != "legacy" and acc.mode == "fp64" and D_vol == d0 and D_vol % 2 == 0
            and fourier_radius_cutoff is not None and 0 <= fourier_radius_cutoff < half_d - 1
            and float(fourier_radius_cutoff).is_integer() and inv_nu_k.ndim == 1
            and shift_offsets_d0.shape == (9, 2) and p_top_q.shape[-1] == 9
            and (method == "centered" or symmetry_group is None)
            and (method != "auto" or (acc.num.is_contiguous() and acc.den.is_contiguous()))
            and (method != "factorized" or indexable)
            and bool(((kx > 0) | (ky >= 0)).all() & (flat_vol[1:] > flat_vol[:-1]).all())):
        pairs = _cone_shift_pairs(shift_offsets_d0)
        if pairs is not None:
            from ._mstep import local_mstep
            if method == "auto":
                method = "factorized" if indexable else "scatter64"
            local_mstep(acc, y_compact, r_base, shifts_base_d0, ctf_params_d0, q_cone,
                        shift_offsets_d0, post, kx, ky, inv_nu_k, d0, int(fourier_radius_cutoff),
                        method, pairs, n_idx_all, r_slot_all, symmetry_group)
            return T_total
    ky_f = ky.to(torch.float32)
    kx_f = kx.to(torch.float32)
    phi_off = (2.0 * math.pi / float(d0)) * (
        shift_offsets_d0[:, 0:1] * ky_f[None, :] + shift_offsets_d0[:, 1:2] * kx_f[None, :]
    )  # [M_shift, K_act]
    cos_off = torch.cos(phi_off)
    sin_off = torch.sin(phi_off)
    K_act = int(ky.numel())
    r_cut_int = (D_vol // 2 - 1) if fourier_radius_cutoff is None else int(math.floor(fourier_radius_cutoff))

    if inv_nu_k.ndim == 1:
        w_src_1d = torch.zeros((D_vol * H_vol,), dtype=torch.float32, device=device)
        w_src_1d.index_copy_(0, flat_vol, inv_nu_k.to(torch.float32))
    else:
        w_src_1d = None

    # Bound active posterior source slices and CSR indices independently of the
    # particle worker size. Shift mixtures are fused without a [T, Q, K] tensor.
    slice_chunk = 512
    for t0 in range(0, T_total, slice_chunk):
        t1 = min(t0 + slice_chunk, T_total)
        T_act = t1 - t0
        n_idx = n_idx_all[t0:t1]
        r_slot = r_slot_all[t0:t1]

        j_sel = j_top[n_idx, r_slot]
        rho_sel = rho_top[n_idx, r_slot].clamp(min=1e-8)
        p_q_sel = p_top_q[n_idx, r_slot, :]
        # Pure elementwise 3x3 matmul (`0` rocBLAS calls)
        R_sel = (r_base[n_idx][:, :, :, None] * q_cone[j_sel][:, None, :, :]).sum(dim=2).contiguous()

        ctf_sel = ctf_params_d0[n_idx].clone()
        ctf_sel[:, 6] = ctf_sel[:, 6] * (float(d0) / float(D_vol))

        z_unwhitened = _shift_mixture_sources(
            y_compact, n_idx, shifts_base_d0, p_q_sel, rho_sel,
            cos_off, sin_off, kx_f, ky_f, d0,
        )

        T_pad = ((T_act + 127) // 128) * 128
        P_grid = torch.zeros((T_pad, D_vol * H_vol), dtype=torch.complex64, device=device)
        P_grid[:T_act].index_copy_(1, flat_vol, z_unwhitened)
        P_grid = P_grid.view(T_pad, D_vol, H_vol)

        if T_pad > T_act:
            tail = T_pad - T_act
            R_pad = torch.cat([R_sel, R_sel[:1].expand(tail, 3, 3)], dim=0).contiguous()
            ctf_pad = torch.cat([ctf_sel, ctf_sel[:1].expand(tail, 9)], dim=0).contiguous()
            rho_pad = torch.zeros((T_pad,), dtype=torch.float32, device=device)
            rho_pad[:T_act] = rho_sel
        else:
            R_pad, ctf_pad, rho_pad = R_sel, ctf_sel, rho_sel

        if w_src_1d is not None:
            w_src_flat = w_src_1d
        else:
            w_src_flat = torch.zeros((T_pad, D_vol * H_vol), dtype=torch.float32, device=device)
            w_src_flat[:T_act].index_copy_(1, flat_vol, inv_nu_k[n_idx].to(torch.float32))

        gn, gd = _backproject_source_whitened_v2(
            P_grid,
            w_src_flat,
            R_pad,
            ctf_pad,
            rho_pad,
            r_cut=r_cut_int,
            symmetry_group=symmetry_group,
        )
        acc.add_batch(gn, gd)

    return T_total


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
    device = acc.device
    num64, den64 = acc.finalize_fp64()

    iz = torch.arange(D, device=device, dtype=torch.float64)
    kz = torch.where(iz < D // 2, iz, iz - D)
    ky = kz
    kx = torch.arange(H, device=device, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(kz, ky, kx, indexing="ij")
    rad = torch.sqrt(xx * xx + yy * yy + zz * zz)
    n_shells = int(ssnr_shells.numel()) if ssnr_shells is not None else (D // 2 + 2)
    sh = torch.round(rad).to(torch.long).clamp(0, n_shells - 1)

    if ssnr_shells is not None:
        ssnr_3d = ssnr_shells.to(device=device, dtype=torch.float64)[sh].clamp(min=1e-6)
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
    v_real = torch.fft.fftshift(torch.fft.irfftn(v_c64, s=(D, D, D), dim=(0, 1, 2)), dim=(0, 1, 2)).contiguous()
    return v_c64, v_real
