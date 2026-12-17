"""Triton kernels for paired local-cone E-step, symmetric 1D defocus, and shift-mixture sources."""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._kernels_impl import IS_HIP, _ctf_at, _shift_phase_v2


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

