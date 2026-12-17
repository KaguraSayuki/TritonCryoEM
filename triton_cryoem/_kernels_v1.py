"""Triton V1 GPU kernels (projector, CTF, E-step, and atomic-scatter M-step)."""
from itertools import product
import math
import sys

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice

_IS_HIP_INIT = (torch.version.hip is not None)


def _v1_autotune_configs(kernel: str) -> list[triton.Config]:
    configs = []
    for bk, bm, warps in product((128, 256), (1, 2, 4) if kernel == "estep" else (None,), (4, 8)):
        for backend_value in ((1, 2, 4) if _IS_HIP_INIT else (1, 2)):
            kwargs = {"BLOCK_K": bk}
            if bm is not None:
                kwargs["BLOCK_M"] = bm
            if _IS_HIP_INIT:
                kwargs["waves_per_eu"] = backend_value
            configs.append(triton.Config(kwargs, num_warps=warps,
                                         num_stages=1 if _IS_HIP_INIT else backend_value))
    return configs


def _target_key(device):
    mod = sys.modules.get("triton_cryoem._kernels_impl")
    if mod is not None and hasattr(mod, "_target_key"):
        return mod._target_key(device)
    if device.type == "xpu":
        return "xpu:" + torch.xpu.get_device_name(device)
    props = torch.cuda.get_device_properties(device)
    if _IS_HIP_INIT:
        return f"hip:{getattr(props, 'gcnArchName', 'unknown').split(':')[0]}"
    return f"cuda:sm_{props.major}{props.minor}"


_frequency_cache = {}


def _coords(device, D, r):
    key = (device.type, device.index, D, r)
    coords = _frequency_cache.get(key)
    if coords is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise ValueError("Warm up each (device,D,radius) before graph capture")
        H = D // 2 + 1
        entries = []
        for iy in range(D):
            ky = iy if iy < D // 2 else iy - D
            for kx in range(r + 1):
                if kx * kx + ky * ky <= r * r and (kx > 0 or ky >= 0):
                    entries.append((iy * H + kx, kx, ky))
        # Build on the CPU using exact integers, with no GPU nonzero/sync.
        coords = tuple(torch.tensor(v, device=device, dtype=torch.int32)
                       for v in zip(*entries))
        _frequency_cache[key] = coords
    return coords


def _real_view(t):
    view = torch.view_as_real(t)
    if view.stride(-1) != 1 or view.stride(-2) != 2:
        raise ValueError("Complex ABI requires interleaved contiguous float32")
    return view


@triton.autotune(configs=_v1_autotune_configs("project"), key=["D", "M", "K", "TARGET_ARCH"])
@triton.jit
def _project_kernel(V, R, Flat, KX, KY, S,
                    D: tl.constexpr, M: tl.constexpr, K: tl.constexpr, TARGET_ARCH: tl.constexpr,
                    BLOCK_K: tl.constexpr):
    lane = tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)
    pose = tl.program_id(1)
    active = lane < K
    flat = tl.load(Flat + lane, active, 0)
    kx = tl.load(KX + lane, active, 0).to(tl.float32)
    ky = tl.load(KY + lane, active, 0).to(tl.float32)
    qx = tl.load(R + pose * 9) * kx + tl.load(R + pose * 9 + 1) * ky
    qy = tl.load(R + pose * 9 + 3) * kx + tl.load(R + pose * 9 + 4) * ky
    qz = tl.load(R + pose * 9 + 6) * kx + tl.load(R + pose * 9 + 7) * ky
    negative = qx < 0.0
    qx = tl.where(negative, -qx, qx)
    qy = tl.where(negative, -qy, qy)
    qz = tl.where(negative, -qz, qz)
    bx, by, bz = tl.floor(qx), tl.floor(qy), tl.floor(qz)
    tx, ty, tz = qx - bx, qy - by, qz - bz
    ix, iy, iz = bx.to(tl.int32), by.to(tl.int32), bz.to(tl.int32)
    re = tl.full((BLOCK_K,), 0.0, tl.float32)
    im = tl.full((BLOCK_K,), 0.0, tl.float32)
    for ez in tl.static_range(2):
        wz = tz if ez else 1.0 - tz
        zz = (iz + ez + D) % D
        for ey in tl.static_range(2):
            wzy = wz * (ty if ey else 1.0 - ty)
            yy = (iy + ey + D) % D
            for ex in tl.static_range(2):
                w = wzy * (tx if ex else 1.0 - tx)
                xx = ix + ex
                addr = (zz * D + yy) * (D // 2 + 1) + xx
                mask = active & (w > 0.0) & (xx <= D // 2)
                re += tl.load(V + 2 * addr, mask, 0.0) * w
                im += tl.load(V + 2 * addr + 1, mask, 0.0) * w
    im = tl.where(negative, -im, im)
    im = tl.where(flat == 0, 0.0, im)
    addr = pose * D * (D // 2 + 1) + flat
    tl.store(S + 2 * addr, re, active)
    tl.store(S + 2 * addr + 1, im, active)
    partner = pose * D * (D // 2 + 1) + (D - ky.to(tl.int32)) * (D // 2 + 1)
    pair = active & (kx == 0) & (ky > 0)
    tl.store(S + 2 * partner, re, pair)
    tl.store(S + 2 * partner + 1, -im, pair)




@triton.jit
def _ctf_coeff_kernel(Params, Coeff, N: tl.constexpr, D: tl.constexpr,
                      BLOCK: tl.constexpr):
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = n < N
    du = tl.load(Params + 9 * n + 0, valid, 0.0)
    dv = tl.load(Params + 9 * n + 1, valid, 0.0)
    alpha = tl.load(Params + 9 * n + 2, valid, 0.0)
    lam = tl.load(Params + 9 * n + 3, valid, 1.0)
    cs = tl.load(Params + 9 * n + 4, valid, 0.0)
    wa = tl.load(Params + 9 * n + 5, valid, 0.0)
    px = tl.load(Params + 9 * n + 6, valid, 1.0)
    bfac = tl.load(Params + 9 * n + 7, valid, 0.0)
    phi = tl.load(Params + 9 * n + 8, valid, 0.0)
    d0 = 0.5 * (du + dv)
    da = 0.5 * (du - dv)
    ca = libdevice.cos(2.0 * alpha)
    sa = libdevice.sin(2.0 * alpha)
    scale = tl.div_rn(1.0, D * px)
    scale2 = scale * scale
    axx = ((math.pi * lam) * scale2) * (d0 + da * ca)
    axy = (((2.0 * math.pi) * lam) * scale2) * da * sa
    ayy = ((math.pi * lam) * scale2) * (d0 - da * ca)
    a4 = ((0.5 * math.pi) * cs) * ((lam * lam) * lam) * (scale2 * scale2)
    b2 = (0.25 * bfac) * scale2
    amp = tl.sqrt(tl.maximum(0.0, 1.0 - wa * wa))
    tl.store(Coeff + 8 * n + 0, axx, valid)
    tl.store(Coeff + 8 * n + 1, axy, valid)
    tl.store(Coeff + 8 * n + 2, ayy, valid)
    tl.store(Coeff + 8 * n + 3, a4, valid)
    tl.store(Coeff + 8 * n + 4, b2, valid)
    tl.store(Coeff + 8 * n + 5, phi, valid)
    tl.store(Coeff + 8 * n + 6, amp, valid)
    tl.store(Coeff + 8 * n + 7, wa, valid)


def _prepare_ctf(ctf_params, D):
    """Prepare eight FP32 coefficients per particle, using current parameter values."""
    if ctf_params is None:
        return None
    N = ctf_params.shape[0]
    coeff = torch.empty((N, 8), dtype=torch.float32, device=ctf_params.device)
    _ctf_coeff_kernel[(triton.cdiv(N, 128),)](
        ctf_params, coeff, N, D, BLOCK=128, enable_fp_fusion=False,
    )
    return coeff


@triton.jit
def _ctf_at(Coeff, n, kx, ky, HAS_CTF: tl.constexpr):
    if HAS_CTF:
        axx = tl.load(Coeff + 8 * n + 0)
        axy = tl.load(Coeff + 8 * n + 1)
        ayy = tl.load(Coeff + 8 * n + 2)
        a4 = tl.load(Coeff + 8 * n + 3)
        b2 = tl.load(Coeff + 8 * n + 4)
        phi = tl.load(Coeff + 8 * n + 5)
        amp = tl.load(Coeff + 8 * n + 6)
        wa = tl.load(Coeff + 8 * n + 7)
        kxf = kx.to(tl.float32)
        kyf = ky.to(tl.float32)
        kx2 = kxf * kxf
        ky2 = kyf * kyf
        u = kx2 + ky2
        chi = axx * kx2 + axy * (kxf * kyf) + ayy * ky2 - a4 * (u * u) + phi
        return -libdevice.exp(-b2 * u) * (amp * libdevice.sin(chi) + wa * libdevice.cos(chi))
    else:
        return tl.full(kx.shape, 1.0, tl.float32)


@triton.autotune(configs=_v1_autotune_configs("estep"),
                 key=["D", "N", "M", "K", "HAS_CTF", "TARGET_ARCH"])
@triton.jit
def _estep_kernel(Slices, Particles, Coeff, Flat, Kx, Ky, Partial,
                  D: tl.constexpr, N: tl.constexpr, M: tl.constexpr,
                  K: tl.constexpr, NT: tl.constexpr, HAS_CTF: tl.constexpr, TARGET_ARCH: tl.constexpr,
                  BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr):
    # Each program reduces one fixed 256-frequency partition.  All autotune
    # configurations therefore overwrite exactly the same partial output.
    tile = tl.program_id(0)
    m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.program_id(2)
    total = tl.full((BLOCK_M,), 0.0, tl.float32)
    for sub in range(256 // BLOCK_K):
        k = tile * 256 + sub * BLOCK_K + tl.arange(0, BLOCK_K)
        valid = k < K
        flat = tl.load(Flat + k, valid, 0)
        kx = tl.load(Kx + k, valid, 0)
        ky = tl.load(Ky + k, valid, 0)
        beta = tl.where(flat == 0, 1.0, 2.0)
        ctf = _ctf_at(Coeff, n, kx, ky, HAS_CTF)
        poff = 2 * (n * (D * (D // 2 + 1)) + flat)
        pr = tl.load(Particles + poff, valid, 0.0)
        pi = tl.load(Particles + poff + 1, valid, 0.0)
        soff = 2 * (m[:, None] * (D * (D // 2 + 1)) + flat[None, :])
        smask = (m[:, None] < M) & valid[None, :]
        sr = tl.load(Slices + soff, smask, 0.0)
        si = tl.load(Slices + soff + 1, smask, 0.0)
        dr = ctf[None, :] * sr - pr[None, :]
        di = ctf[None, :] * si - pi[None, :]
        terms = (dr * dr + di * di) * beta[None, :]
        total += tl.sum(tl.where(smask, terms, 0.0), axis=1)
    tl.store(Partial + (n * M + m) * NT + tile, total, m < M)


@triton.jit
def _estep_finish(Partial, Scores, NM: tl.constexpr, NT: tl.constexpr,
                   REDUCE_K: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    t = tl.arange(0, REDUCE_K)
    values = tl.load(Partial + row[:, None] * NT + t[None, :],
                     (row[:, None] < NM) & (t[None, :] < NT), 0.0)
    sums = tl.sum(values, axis=1)
    tl.store(Scores + row, sums, row < NM)


def _estep_from_slices(slices, particles, coeff, flat, kx, ky):
    """Stable squared residuals; only [N,M,ceil(K/256)] partials are stored."""
    N, D, H = particles.shape
    M = slices.shape[0]
    K = flat.numel()
    nt = triton.cdiv(K, 256)
    partial = torch.empty((N, M, nt), dtype=torch.float32, device=particles.device)
    scores = torch.empty((N, M), dtype=torch.float32, device=particles.device)
    sr = _real_view(slices)
    pr = _real_view(particles)
    _estep_kernel[lambda meta: (nt, triton.cdiv(M, meta["BLOCK_M"]), N)](
        sr, pr, coeff if coeff is not None else flat, flat, kx, ky, partial,
        D, N, M, K, nt, coeff is not None, _target_key(particles.device), enable_fp_fusion=False,
    )
    _estep_finish[(triton.cdiv(N * M, 4),)](
        partial, scores, N * M, nt, triton.next_power_of_2(nt), 4,
        enable_fp_fusion=False,
    )
    return scores


@triton.jit
def _scatter_corner(
    G_num, G_den, cx, ry, dz, a, y_re, y_im, w_den, beta, valid,
    D: tl.constexpr,
):
    """SPEC 4.4: weighted real adjoint in the half-volume Hilbert space."""
    H: tl.constexpr = D // 2 + 1
    # Continuous-point Friedel inversion has made cx nonnegative.  The
    # complete axes are periodic, including the possible Nyquist corners.
    iy = ((ry % D) + D) % D
    iz = ((dz % D) + D) % D
    jy = (D - iy) % D
    jz = (D - iz) % D
    boundary = (cx == 0) | (cx == D // 2)
    self_conjugate = boundary & (iy == jy) & (iz == jz)
    addr = (iz * D + iy) * H + cx
    partner = (jz * D + jy) * H + cx
    active = valid & (a > 0.0) & (cx >= 0) & (cx < H)
    # Ordinary points receive beta/2, because their missing conjugate is
    # either implicit (interior) or explicitly written below (boundary).
    # A self-conjugate target instead receives beta once, in its real part.
    scale = beta * a * tl.where(self_conjugate, 1.0, 0.5)
    vr = scale * y_re
    vi = scale * y_im
    vd = scale * w_den
    tl.atomic_add(G_num + 2 * addr, vr, active, sem="relaxed")
    tl.atomic_add(G_num + 2 * addr + 1, vi,
                  active & ~self_conjugate, sem="relaxed")
    tl.atomic_add(G_den + addr, vd, active, sem="relaxed")
    paired = active & boundary & ~self_conjugate
    tl.atomic_add(G_num + 2 * partner, vr, paired, sem="relaxed")
    tl.atomic_add(G_num + 2 * partner + 1, -vi, paired, sem="relaxed")
    tl.atomic_add(G_den + partner, vd, paired, sem="relaxed")


@triton.autotune(
    configs=_v1_autotune_configs("backproject"),
    key=["D", "K", "N", "HAS_CTF", "HAS_WEIGHTS", "TARGET_ARCH"],
    reset_to_zero=["G_num", "G_den"],
)
@triton.jit
def _backproject_kernel(
    P, R, CTF_COEFF, Weights, KX, KY, Flat, G_num, G_den,
    D: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    HAS_CTF: tl.constexpr, HAS_WEIGHTS: tl.constexpr,
    TARGET_ARCH: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One source-frequency tile of one particle; no 4D intermediates."""
    H: tl.constexpr = D // 2 + 1
    n = tl.program_id(1)
    kk = tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)
    valid = kk < K
    kx = tl.load(KX + kk, valid, other=0).to(tl.float32)
    ky = tl.load(KY + kk, valid, other=0).to(tl.float32)
    src = tl.load(Flat + kk, valid, other=0)
    beta = tl.where((kx == 0.0) & (ky == 0.0), 1.0, 2.0)

    qx = tl.load(R + n * 9 + 0) * kx + tl.load(R + n * 9 + 1) * ky
    qy = tl.load(R + n * 9 + 3) * kx + tl.load(R + n * 9 + 4) * ky
    qz = tl.load(R + n * 9 + 6) * kx + tl.load(R + n * 9 + 7) * ky
    flip = qx < 0.0
    qx = tl.where(flip, -qx, qx)
    qy = tl.where(flip, -qy, qy)
    qz = tl.where(flip, -qz, qz)
    bx = tl.floor(qx).to(tl.int32)
    by = tl.floor(qy).to(tl.int32)
    bz = tl.floor(qz).to(tl.int32)
    tx = qx - bx
    ty = qy - by
    tz = qz - bz

    p_re = tl.load(P + 2 * (n * D * H + src), valid, other=0.0)
    p_im = tl.load(P + 2 * (n * D * H + src) + 1, valid, other=0.0)
    ctf = _ctf_at(CTF_COEFF, n, kx, ky, HAS_CTF)
    if HAS_WEIGHTS:
        eta = tl.load(Weights + n)
    else:
        eta = 1.0
    # Match the specified order X=(P*C)*eta, W=(C*C)*eta.
    y_re = (p_re * ctf) * eta
    y_im = (p_im * ctf) * eta
    y_im = tl.where(flip, -y_im, y_im)
    w_den = (ctf * ctf) * eta
    valid = valid & (eta != 0.0)

    for ez in tl.static_range(2):
        wz = tz if ez == 1 else 1.0 - tz
        for ey in tl.static_range(2):
            wzy = wz * (ty if ey == 1 else 1.0 - ty)
            for ex in tl.static_range(2):
                a = wzy * (tx if ex == 1 else 1.0 - tx)
                _scatter_corner(
                    G_num, G_den, bx + ex, by + ey, bz + ez,
                    a, y_re, y_im, w_den, beta, valid, D,
                )


@triton.jit
def _symmetrize_backproject_kernel(
    G_num, G_den, D: tl.constexpr, BLOCK: tl.constexpr,
):
    """Remove atomic-order rounding asymmetry, with one writer per pair."""
    H: tl.constexpr = D // 2 + 1
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    iz = j // D
    iy = j % D
    partner = ((D - iz) % D) * D + ((D - iy) % D)
    active = (j < D * D) & (j <= partner)
    c = tl.program_id(1) * (D // 2)
    addr = j * H + c
    paddr = partner * H + c
    ar = tl.load(G_num + 2 * addr, active, other=0.0)
    ai = tl.load(G_num + 2 * addr + 1, active, other=0.0)
    br = tl.load(G_num + 2 * paddr, active, other=0.0)
    bi = tl.load(G_num + 2 * paddr + 1, active, other=0.0)
    ad = tl.load(G_den + addr, active, other=0.0)
    bd = tl.load(G_den + paddr, active, other=0.0)
    re = 0.5 * (ar + br)
    im = 0.5 * (ai - bi)
    den = 0.5 * (ad + bd)
    tl.store(G_num + 2 * addr, re, active)
    tl.store(G_num + 2 * addr + 1, im, active)
    tl.store(G_den + addr, den, active)
    distinct = active & (j != partner)
    tl.store(G_num + 2 * paddr, re, distinct)
    tl.store(G_num + 2 * paddr + 1, -im, distinct)
    tl.store(G_den + paddr, den, distinct)


def _backproject(particles, rotations, coeff, weights, flat, kx, ky):
    N, D, H = particles.shape
    K = flat.numel()
    num = torch.zeros((D, D, H), dtype=torch.complex64, device=particles.device)
    den = torch.zeros((D, D, H), dtype=torch.float32, device=particles.device)
    p_ri = _real_view(particles)
    num_ri = _real_view(num)
    _backproject_kernel[lambda meta: (triton.cdiv(K, meta["BLOCK_K"]), N)](
        p_ri, rotations, coeff if coeff is not None else rotations,
        weights if weights is not None else rotations,
        kx, ky, flat, num_ri, den,
        D=D, K=K, N=N, HAS_CTF=coeff is not None,
        HAS_WEIGHTS=weights is not None, TARGET_ARCH=_target_key(particles.device), enable_fp_fusion=False,
    )
    _symmetrize_backproject_kernel[(triton.cdiv(D * D, 256), 2)](
        num_ri, den, D=D, BLOCK=256, num_warps=4,
    )
    return num, den


