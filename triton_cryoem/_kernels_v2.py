"""Triton V2 GPU kernels (shifted/cubic projector, compact tiled E-step, and CSR brick-gather M-step)."""
import math
import sys
import weakref

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice

from ._kernels_v1 import (
    _IS_HIP_INIT,
    _coords,
    _ctf_at,
    _real_view,
    _scatter_corner,
    _symmetrize_backproject_kernel,
    _target_key,
    _v1_autotune_configs,
)

IS_HIP = _IS_HIP_INIT
_frequency_cache_v2 = {}


def _is_hip() -> bool:
    mod = sys.modules.get("triton_cryoem._kernels_impl")
    return bool(mod.IS_HIP) if mod is not None and hasattr(mod, "IS_HIP") else bool(IS_HIP)


def _get_validation_cache() -> dict:
    mod = sys.modules.get("triton_cryoem._kernels_impl")
    return mod._validation_cache if mod is not None and hasattr(mod, "_validation_cache") else {}


def _radius(D, value):
    mod = sys.modules.get("triton_cryoem._kernels_impl")
    return mod._radius(D, value)


def _tensor(t, name, dtype, device=None):
    mod = sys.modules.get("triton_cryoem._kernels_impl")
    return mod._tensor(t, name, dtype, device)


def _radius_v2(D, value, interpolation):
    """Validate the interpolation selector and its integer safe support radius."""
    if not isinstance(interpolation, str):
        raise TypeError("interpolation must be a string")
    if interpolation not in ("linear", "cubic"):
        raise ValueError("interpolation must be 'linear' or 'cubic'")
    if interpolation == "linear":
        return _radius(D, value)
    if D < 6 or D % 2:
        raise ValueError("cubic interpolation requires an even box size D >= 6")
    maximum = D // 2 - 2
    if value is None:
        return maximum
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("fourier_radius_cutoff must be a Python int, float or None")
    if not math.isfinite(value) or value != math.floor(value) or not 0 <= value <= maximum:
        raise ValueError(f"cubic fourier_radius_cutoff must be a finite integer in [0, {maximum}]")
    return int(value)


def _shifts_v2(shifts, count, D, device):
    """Validate pixel shifts in (row, column) order, once per tensor version."""
    if shifts is None:
        return
    _tensor(shifts, "shifts", torch.float32, device)
    if shifts.ndim != 2 or shifts.shape != (count, 2):
        raise ValueError(f"shifts must have shape [{count},2]")
    try:
        version = shifts._version
    except RuntimeError:
        version = None
    key = (id(shifts), "shifts", D)
    cache = _get_validation_cache()
    cached = cache.get(key)
    if cached is not None and cached[0]() is shifts and cached[1] == version:
        return
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise ValueError("Warm up each parameter tensor/version before graph capture")
    if not bool(torch.isfinite(shifts).all().item()):
        raise ValueError("shifts must contain only finite values")
    ref = weakref.ref(shifts, lambda dead, k=key: cache.pop(k, None))
    cache[key] = (ref, version)


@triton.jit
def _shift_phase_v2(kx, ky, shift_r, shift_c, D: tl.constexpr):
    # Integer Fourier indices make real-space shifts D-periodic. Reduce
    # finite shifts first, then form the modular dot in FP64: FP32 loses
    # phase accuracy for legal box-scale shifts at large D. Only the small
    # bounded phase is cast to FP32 for sin/cos. HAS_SHIFTS=False removes
    # this entire helper, including every FP64 instruction and register.
    sr = libdevice.fmod(shift_r, float(D)).to(tl.float64)
    sc = libdevice.fmod(shift_c, float(D)).to(tl.float64)
    dot = ky.to(tl.float64) * sr + kx.to(tl.float64) * sc
    dot = libdevice.fmod(dot, tl.full((), D, tl.float64))
    return (dot * (2.0 * math.pi / D)).to(tl.float32)


@triton.jit
def _cubic_weight_v2(t, offset: tl.constexpr):
    """Separable Catmull-Rom weights (a=-0.5), retaining negative lobes."""
    if offset == -1:
        result = -0.5 * t * (1.0 - t) * (1.0 - t)
    elif offset == 0:
        result = 1.0 - 2.5 * t * t + 1.5 * t * t * t
    elif offset == 1:
        result = 0.5 * t * (1.0 + 4.0 * t - 3.0 * t * t)
    else:
        result = -0.5 * t * t * (1.0 - t)
    return result


def _coords_v2(device, D, r, brick=0):
    """Exact independent frequencies ordered along a 2-D Morton curve.

    The curve clusters nearby source points and rotation preserves their
    distances. Mask compaction and tile boundaries can span several local
    squares; no guarantee of a single destination brick is required.
    """
    key = (device.type, device.index, D, r, brick)
    coords = _frequency_cache_v2.get(key)
    if coords is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise ValueError("Warm up each (device,D,radius) before graph capture")
        H = D // 2 + 1
        bits = max(1, (2 * r + 1).bit_length())
        def morton(x, y):
            value = 0
            for bit in range(bits):
                value |= ((x >> bit) & 1) << (2 * bit)
                value |= ((y >> bit) & 1) << (2 * bit + 1)
            return value
        entries = []
        for ky in range(-r, r + 1):
            for kx in range(r + 1):
                if kx * kx + ky * ky <= r * r and (kx > 0 or ky >= 0):
                    entries.append(((ky % D) * H + kx, kx, ky))
        if brick:
            # Morton order of source bricks, contiguous x runs inside each
            # brick: spatial locality plus coalesced particle/output access.
            entries.sort(key=lambda p: (morton(p[1] // brick, (p[2] + r) // brick),
                                        (p[2] + r) % brick, p[1] % brick))
        else:
            entries.sort(key=lambda p: morton(p[1], p[2] + r))
        coords = tuple(torch.tensor(v, device=device, dtype=torch.int32)
                       for v in zip(*entries))
        _frequency_cache_v2[key] = coords
    return coords


@triton.autotune(configs=_v1_autotune_configs("project"),
                 key=["D", "M", "K", "COMPACT", "HAS_SHIFTS", "CUBIC", "TARGET_ARCH"])
@triton.jit
def _project_kernel_v2(V, R, Flat, KX, KY, S, Shifts,
                       D: tl.constexpr, M: tl.constexpr, K: tl.constexpr,
                       KP: tl.constexpr, COMPACT: tl.constexpr,
                       HAS_SHIFTS: tl.constexpr, CUBIC: tl.constexpr,
                       TARGET_ARCH: tl.constexpr, BLOCK_K: tl.constexpr):
    lane = tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)
    pose = tl.program_id(1)
    active = lane < K
    flat = tl.load(Flat + lane, active, 0)
    kx = tl.load(KX + lane, active, 0).to(tl.float32)
    ky = tl.load(KY + lane, active, 0).to(tl.float32)
    qx = tl.load(R + pose * 9) * kx + tl.load(R + pose * 9 + 1) * ky
    qy = tl.load(R + pose * 9 + 3) * kx + tl.load(R + pose * 9 + 4) * ky
    qz = tl.load(R + pose * 9 + 6) * kx + tl.load(R + pose * 9 + 7) * ky
    if CUBIC:
        # Fold each corner separately: the -1 x corner can cross the
        # half-spectrum boundary even when the continuous point has qx >= 0.
        bx, by, bz = tl.floor(qx), tl.floor(qy), tl.floor(qz)
        tx, ty, tz = qx - bx, qy - by, qz - bz
        ix, iy, iz = bx.to(tl.int32), by.to(tl.int32), bz.to(tl.int32)
        re = tl.full((BLOCK_K,), 0.0, tl.float32)
        im = tl.full((BLOCK_K,), 0.0, tl.float32)
        for ez in tl.static_range(-1, 3):
            wz = _cubic_weight_v2(tz, ez)
            for ey in tl.static_range(-1, 3):
                wzy = wz * _cubic_weight_v2(ty, ey)
                for ex in tl.static_range(-1, 3):
                    w = wzy * _cubic_weight_v2(tx, ex)
                    cx, cy, cz = ix + ex, iy + ey, iz + ez
                    negative = cx < 0
                    xx = tl.where(negative, -cx, cx)
                    yy = (tl.where(negative, -cy, cy) + D) % D
                    zz = (tl.where(negative, -cz, cz) + D) % D
                    addr = (zz * D + yy) * (D // 2 + 1) + xx
                    mask = active & (w != 0.0) & (xx <= D // 2)
                    re += tl.load(V + 2 * addr, mask, 0.0) * w
                    vi = tl.load(V + 2 * addr + 1, mask, 0.0)
                    im += tl.where(negative, -vi, vi) * w
    else:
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
    if HAS_SHIFTS:
        sr = tl.load(Shifts + pose * 2)
        sc = tl.load(Shifts + pose * 2 + 1)
        phase = _shift_phase_v2(kx, ky, sr, sc, D)
        cosine, sine = libdevice.cos(phase), libdevice.sin(phase)
        re, im = re * cosine + im * sine, im * cosine - re * sine
    im = tl.where(flat == 0, 0.0, im)
    if COMPACT:
        tl.store(S + (pose * 2) * KP + lane, re, active)
        tl.store(S + (pose * 2 + 1) * KP + lane, im, active)
    else:
        addr = pose * D * (D // 2 + 1) + flat
        tl.store(S + 2 * addr, re, active)
        tl.store(S + 2 * addr + 1, im, active)
        partner = pose * D * (D // 2 + 1) + (D - ky.to(tl.int32)) * (D // 2 + 1)
        pair = active & (kx == 0) & (ky > 0)
        tl.store(S + 2 * partner, re, pair)
        tl.store(S + 2 * partner + 1, -im, pair)



@triton.jit
def _estep_pack_v2(P, Coeff, Flat, KX, KY, F, Shifts,
                    D: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
                    HAS_CTF: tl.constexpr, HAS_SHIFTS: tl.constexpr,
                    BLOCK: tl.constexpr):
    n = tl.program_id(1)
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = k < K
    flat = tl.load(Flat + k, active, 0)
    kx = tl.load(KX + k, active, 0)
    ky = tl.load(KY + k, active, 0)
    pr = tl.load(P + 2 * (n * D * (D // 2 + 1) + flat), active, 0.0)
    pi = tl.load(P + 2 * (n * D * (D // 2 + 1) + flat) + 1, active, 0.0)
    if HAS_SHIFTS:
        sr = tl.load(Shifts + n * 2)
        sc = tl.load(Shifts + n * 2 + 1)
        phase = _shift_phase_v2(kx, ky, sr, sc, D)
        cosine, sine = libdevice.cos(phase), libdevice.sin(phase)
        pr, pi = pr * cosine - pi * sine, pi * cosine + pr * sine
    # Evaluate once per (particle,frequency). Keeping sin/cos separately
    # also preserves large-phase accuracy: FP32 chi+asin(wa) can absorb
    # the shift completely for finite phases allowed by the interface.
    ctf = _ctf_at(Coeff, n, kx, ky, HAS_CTF)
    tl.store(F + (n * 3) * KP + k, pr, active)
    tl.store(F + (n * 3 + 1) * KP + k, pi, active)
    tl.store(F + (n * 3 + 2) * KP + k, ctf, active)


def _estep_configs_v2():
    is_hip = _is_hip()
    configs = []
    for bn, bm, bk, warps in ((4, 16, 64, 4), (4, 32, 64, 8),
                               (8, 16, 64, 8), (8, 32, 32, 8),
                               (16, 16, 32, 8), (16, 32, 16, 8),
                               (16, 16, 64, 8), (16, 32, 32, 8)):
        for backend_value in ((1, 2, 4) if is_hip else (1, 2)):
            kw = {"BLOCK_N": bn, "BLOCK_M": bm, "BLOCK_K": bk}
            if is_hip:
                kw["waves_per_eu"] = backend_value
            configs.append(triton.Config(kw, num_warps=warps,
                num_stages=1 if is_hip else backend_value))
    return configs


_estep_sms_v2 = {}




def _estep_split_configs_v2():
    is_hip = _is_hip()
    configs = []
    for bn, bm, bk, warps in ((1, 4, 256, 4), (4, 8, 128, 4),
                               (4, 8, 256, 8), (8, 8, 128, 8)):
        for backend_value in ((1, 2, 4) if is_hip else (1, 2)):
            kw = {"BLOCK_N": bn, "BLOCK_M": bm, "BLOCK_K": bk}
            if is_hip:
                kw["waves_per_eu"] = backend_value
            configs.append(triton.Config(kw, num_warps=warps,
                num_stages=1 if is_hip else backend_value))
    return configs


@triton.autotune(configs=_estep_split_configs_v2(),
                 key=["N", "M", "K", "TARGET_ARCH"], reset_to_zero=["Scores"])
@triton.jit
def _estep_scores_split_v2(F, S, Flat, Scores,
                            N: tl.constexpr, M: tl.constexpr, K: tl.constexpr,
                            KP: tl.constexpr, TARGET_ARCH: tl.constexpr,
                            BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    k = tl.program_id(2) * BLOCK_K + tl.arange(0, BLOCK_K)
    pmask = (n[:, None] < N) & (k[None, :] < K)
    smask = (m[:, None] < M) & (k[None, :] < K)
    pr = tl.load(F + (n[:, None] * 3) * KP + k[None, :], pmask, 0.0)
    pi = tl.load(F + (n[:, None] * 3 + 1) * KP + k[None, :], pmask, 0.0)
    ctf = tl.load(F + (n[:, None] * 3 + 2) * KP + k[None, :], pmask, 0.0)
    sr = tl.load(S + (m[:, None] * 2) * KP + k[None, :], smask, 0.0)
    si = tl.load(S + (m[:, None] * 2 + 1) * KP + k[None, :], smask, 0.0)
    flat = tl.load(Flat + k, k < K, 0)
    beta = tl.where(flat == 0, 1.0, 2.0)
    dr = ctf[:, None, :] * sr[None, :, :] - pr[:, None, :]
    di = ctf[:, None, :] * si[None, :, :] - pi[:, None, :]
    result = tl.sum((dr * dr + di * di) * beta[None, None, :], axis=2)
    tl.atomic_add(Scores + n[:, None] * M + m[None, :], result,
                  (n[:, None] < N) & (m[None, :] < M), sem="relaxed")


@triton.jit
def _score_tiles_v2(F, S, Flat, Scores, Near,
                    N: tl.constexpr, M: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
                    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
                    REPAIR: tl.constexpr):
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    if REPAIR:
        retry = tl.load(Near + n, n < N, 0)
        if tl.max(retry, axis=0) == 0:
            return
    m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs = tl.arange(0, BLOCK_K)
    total = tl.full((BLOCK_N, BLOCK_M, BLOCK_K), 0.0, tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        k = start * BLOCK_K + offs
        pmask = (n[:, None] < N) & (k[None, :] < K)
        smask = (m[:, None] < M) & (k[None, :] < K)
        pr = tl.load(F + (n[:, None] * 3) * KP + k[None, :], pmask, 0.0)
        pi = tl.load(F + (n[:, None] * 3 + 1) * KP + k[None, :], pmask, 0.0)
        ctf = tl.load(F + (n[:, None] * 3 + 2) * KP + k[None, :], pmask, 0.0)
        sr = tl.load(S + (m[:, None] * 2) * KP + k[None, :], smask, 0.0)
        si = tl.load(S + (m[:, None] * 2 + 1) * KP + k[None, :], smask, 0.0)
        flat = tl.load(Flat + k, k < K, 0)
        beta = tl.where(flat == 0, 1.0, 2.0)
        dr = ctf[:, None, :] * sr[None, :, :] - pr[:, None, :]
        di = ctf[:, None, :] * si[None, :, :] - pi[:, None, :]
        total += (dr * dr + di * di) * beta[None, None, :]
    result = tl.sum(total, axis=2)
    active = (n[:, None] < N) & (m[None, :] < M)
    if REPAIR:
        active = active & (retry[:, None] != 0)
    tl.store(Scores + n[:, None] * M + m[None, :], result, active)


@triton.autotune(configs=_estep_configs_v2(), key=["N", "M", "K", "TARGET_ARCH"])
@triton.jit
def _estep_scores_v2(F, S, Flat, Scores,
                      N: tl.constexpr, M: tl.constexpr, K: tl.constexpr,
                      KP: tl.constexpr, TARGET_ARCH: tl.constexpr,
                      BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    _score_tiles_v2(F, S, Flat, Scores, Flat, N, M, K, KP, BLOCK_N, BLOCK_M, BLOCK_K, False)


@triton.jit
def _estep_sample_v2(V, R, m, kx, ky, flat, active,
                      D: tl.constexpr, M: tl.constexpr,
                      BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    valid = active[None, :] & (m[:, None] < M)
    r00 = tl.load(R + 9 * m + 0, m < M, 0.0)
    r01 = tl.load(R + 9 * m + 1, m < M, 0.0)
    r10 = tl.load(R + 9 * m + 3, m < M, 0.0)
    r11 = tl.load(R + 9 * m + 4, m < M, 0.0)
    r20 = tl.load(R + 9 * m + 6, m < M, 0.0)
    r21 = tl.load(R + 9 * m + 7, m < M, 0.0)
    qx = r00[:, None] * kx[None, :] + r01[:, None] * ky[None, :]
    qy = r10[:, None] * kx[None, :] + r11[:, None] * ky[None, :]
    qz = r20[:, None] * kx[None, :] + r21[:, None] * ky[None, :]
    negative = qx < 0.0
    qx = tl.where(negative, -qx, qx)
    qy = tl.where(negative, -qy, qy)
    qz = tl.where(negative, -qz, qz)
    bx, by, bz = tl.floor(qx), tl.floor(qy), tl.floor(qz)
    tx, ty, tz = qx - bx, qy - by, qz - bz
    ix, iy, iz = bx.to(tl.int32), by.to(tl.int32), bz.to(tl.int32)
    re = tl.full((BLOCK_M, BLOCK_K), 0.0, tl.float32)
    im = tl.full((BLOCK_M, BLOCK_K), 0.0, tl.float32)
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
                mask = valid & (w > 0.0) & (xx <= D // 2)
                re += tl.load(V + 2 * addr, mask, 0.0) * w
                im += tl.load(V + 2 * addr + 1, mask, 0.0) * w
    im = tl.where(negative, -im, im)
    return re, tl.where(flat[None, :] == 0, 0.0, im)


def _estep_fused_configs_v2():
    # Ablation only: keep the representative layout that won at small and
    # medium scales; production uses compact reusable slices.
    return [c for c in _estep_configs_v2()
            if c.kwargs["BLOCK_N"] == 16 and c.kwargs["BLOCK_M"] == 32
            and c.kwargs["BLOCK_K"] == 16]


@triton.autotune(configs=_estep_fused_configs_v2(), key=["D", "N", "M", "K", "TARGET_ARCH"])
@triton.jit
def _estep_scores_fused_v2(F, V, R, Flat, KX, KY, Scores,
                            D: tl.constexpr, N: tl.constexpr, M: tl.constexpr,
                            K: tl.constexpr, KP: tl.constexpr, TARGET_ARCH: tl.constexpr,
                            BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs = tl.arange(0, BLOCK_K)
    total = tl.full((BLOCK_N, BLOCK_M, BLOCK_K), 0.0, tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        k = start * BLOCK_K + offs
        pmask = (n[:, None] < N) & (k[None, :] < K)
        pr = tl.load(F + (n[:, None] * 3) * KP + k[None, :], pmask, 0.0)
        pi = tl.load(F + (n[:, None] * 3 + 1) * KP + k[None, :], pmask, 0.0)
        ctf = tl.load(F + (n[:, None] * 3 + 2) * KP + k[None, :], pmask, 0.0)
        flat = tl.load(Flat + k, k < K, 0)
        kx = tl.load(KX + k, k < K, 0).to(tl.float32)
        ky = tl.load(KY + k, k < K, 0).to(tl.float32)
        sr, si = _estep_sample_v2(V, R, m, kx, ky, flat, k < K, D, M, BLOCK_M, BLOCK_K)
        beta = tl.where(flat == 0, 1.0, 2.0)
        dr = ctf[:, None, :] * sr[None, :, :] - pr[:, None, :]
        di = ctf[:, None, :] * si[None, :, :] - pi[:, None, :]
        total += (dr * dr + di * di) * beta[None, None, :]
    result = tl.sum(total, axis=2)
    tl.store(Scores + n[:, None] * M + m[None, :], result,
             (n[:, None] < N) & (m[None, :] < M))




@triton.jit
def _gather_geometry_v2(R, Geometry, N: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = n < N
    a = tl.load(R + n * 9, valid, 1.0)
    b = tl.load(R + n * 9 + 1, valid, 0.0)
    c = tl.load(R + n * 9 + 2, valid, 0.0)
    d = tl.load(R + n * 9 + 3, valid, 0.0)
    e = tl.load(R + n * 9 + 4, valid, 1.0)
    f = tl.load(R + n * 9 + 5, valid, 0.0)
    g = tl.load(R + n * 9 + 6, valid, 0.0)
    h = tl.load(R + n * 9 + 7, valid, 0.0)
    j = tl.load(R + n * 9 + 8, valid, 1.0)
    aa, ab, ac = e * j - f * h, c * h - b * j, b * f - c * e
    ba, bb, bc = f * g - d * j, a * j - c * g, c * d - a * f
    ca, cb, cc = d * h - e * g, b * g - a * h, a * e - b * d
    det = a * aa + b * ba + c * ca
    tl.store(Geometry + 16 * n, a, valid)
    tl.store(Geometry + 16 * n + 1, b, valid)
    tl.store(Geometry + 16 * n + 2, d, valid)
    tl.store(Geometry + 16 * n + 3, e, valid)
    tl.store(Geometry + 16 * n + 4, g, valid)
    tl.store(Geometry + 16 * n + 5, h, valid)
    tl.store(Geometry + 16 * n + 6, aa / det, valid)
    tl.store(Geometry + 16 * n + 7, ab / det, valid)
    tl.store(Geometry + 16 * n + 8, ac / det, valid)
    tl.store(Geometry + 16 * n + 9, ba / det, valid)
    tl.store(Geometry + 16 * n + 10, bb / det, valid)
    tl.store(Geometry + 16 * n + 11, bc / det, valid)
    tl.store(Geometry + 16 * n + 12, ca, valid)
    tl.store(Geometry + 16 * n + 13, cb, valid)
    tl.store(Geometry + 16 * n + 14, cc, valid)


@triton.jit
def _gather_sources_v2(P, Coeff, Weights, X, Shifts, D: tl.constexpr,
                       RADIUS: tl.constexpr, HAS_CTF: tl.constexpr,
                       HAS_WEIGHTS: tl.constexpr, HAS_SHIFTS: tl.constexpr,
                       BLOCK: tl.constexpr):
    H: tl.constexpr = D // 2 + 1
    n = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = i % H
    y = i // H
    y = tl.where(y < D // 2, y, y - D)
    mask = (i < D * H) & (x * x + y * y <= RADIUS * RADIUS)
    mask &= (x > 0) | (y >= 0)
    c = _ctf_at(Coeff, n, x, y, HAS_CTF)
    if HAS_WEIGHTS:
        w = tl.load(Weights + n)
    else:
        w = 1.0
    pr = tl.load(P + 2 * (n * D * H + i), mask, 0.0)
    pi = tl.load(P + 2 * (n * D * H + i) + 1, mask, 0.0)
    if HAS_SHIFTS:
        phase = _shift_phase_v2(x, y, tl.load(Shifts + 2 * n),
                               tl.load(Shifts + 2 * n + 1), D)
        cs, sn = libdevice.cos(phase), libdevice.sin(phase)
        pr, pi = pr * cs - pi * sn, pi * cs + pr * sn
    off = 3 * (n * D * H + i)
    tl.store(X + off, (pr * c) * w, mask)
    tl.store(X + off + 1, (pi * c) * w, mask)
    tl.store(X + off + 2, (c * c) * w, mask)


@triton.jit
def _plane_bricks_v2(R, Counts, Ends, List, D: tl.constexpr,
                     N: tl.constexpr, RADIUS: tl.constexpr,
                     BRICK: tl.constexpr, FILL: tl.constexpr, BLOCK: tl.constexpr):
    BX: tl.constexpr = triton.cdiv(D // 2, BRICK)
    BY: tl.constexpr = triton.cdiv(D, BRICK)
    n = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = i % BY
    b = i // BY
    nx = tl.load(R + n * 16 + 12)
    ny = tl.load(R + n * 16 + 13)
    nz = tl.load(R + n * 16 + 14)
    ax, ay, az = tl.abs(nx), tl.abs(ny), tl.abs(nz)
    axis = tl.where((ax >= ay) & (ax >= az), 0, tl.where(ay >= az, 1, 2))
    half: tl.constexpr = (BRICK - 1) * 0.5
    # a,b index the two non-dominant axes. For axis x: (y,z),
    # for axis y: (x,z), for axis z: (x,y).
    ua = a * BRICK + half - tl.where(axis == 0, D // 2, 0)
    ub = b * BRICK + half - D // 2
    na = tl.where(axis == 0, ny, nx)
    nb = tl.where(axis == 2, ny, nz)
    nc = tl.where(axis == 0, nx, tl.where(axis == 1, ny, nz))
    origin = half - tl.where(axis == 0, 0, D // 2)
    solution = -(na * ua + nb * ub) / nc
    base = tl.floor((solution - origin) / BRICK).to(tl.int32)
    limit = tl.where(axis == 0, BX, BY)
    abvalid = (b < BY) & (a < tl.where(axis == 0, BY, BX))
    # Projection of the voxel brick expanded by the tent support. Using the
    # exact cross product of the stored columns handles rounded SO(3) input.
    width = (ax + ay + az) * (half + 1.0) + (2e-6 * D + 1e-5)
    sphere: tl.constexpr = RADIUS * (1.0 + 2e-5) + 2.0 + 0.866026 * BRICK
    for delta in tl.static_range(-2, 4):
        c = base + delta
        uc = c * BRICK + origin
        valid = abvalid & (c >= 0) & (c < limit)
        valid &= tl.abs(na * ua + nb * ub + nc * uc) < width
        valid &= ua * ua + ub * ub + uc * uc <= sphere * sphere
        ix = tl.where(axis == 0, c, a)
        iy = tl.where(axis == 0, a, tl.where(axis == 1, c, b))
        iz = tl.where(axis == 2, c, b)
        brick_id = (iz * BY + iy) * BX + ix
        slot = tl.atomic_add(Counts + brick_id, 1, valid, sem="relaxed")
        if FILL:
            start = tl.load(Ends + brick_id - 1, valid & (brick_id > 0), 0)
            tl.store(List + start + slot, n, valid)


@triton.jit
def _local_tent_v2(a, b, x0, y0, u, dx, dy):
    # Subtract the voxel once per lane in FP64. The 16 offsets are small
    # and shared across lanes, even for voxels far from the volume origin.
    origin = (a*x0.to(tl.float64) + b*y0.to(tl.float64) - u).to(tl.float32)
    delta = a*dx + b*dy
    return tl.maximum(1.0 - tl.abs(origin[None, :] + delta[:, None]), 0.0)


@triton.jit
def _brick_gather_v2(X, R, Ends, List, G_num, G_den,
                     D: tl.constexpr, RADIUS: tl.constexpr, BRICK: tl.constexpr,
                     WIDE_ACC: tl.constexpr = False, LOCAL_TENT: tl.constexpr = False):
    BX: tl.constexpr = triton.cdiv(D // 2, BRICK)
    BY: tl.constexpr = triton.cdiv(D, BRICK)
    H: tl.constexpr = D // 2 + 1
    brick = tl.program_id(0)
    lane = tl.arange(0, BRICK * BRICK * BRICK)
    ux = (brick % BX) * BRICK + lane % BRICK
    uy = ((brick // BX) % BY) * BRICK + (lane // BRICK) % BRICK - D // 2
    uz = (brick // (BX * BY)) * BRICK + lane // (BRICK * BRICK) - D // 2
    # Nyquist planes are handled by the exact periodic scatter below.
    active = (ux < D // 2) & (uy > -D // 2) & (uy < D // 2)
    active &= (uz > -D // 2) & (uz < D // 2)
    active &= ux * ux + uy * uy + uz * uz <= (RADIUS * (1.0 + 2e-5) + 2.0) ** 2
    start = tl.load(Ends + brick - 1, brick > 0, 0)
    end = tl.load(Ends + brick)
    acc_type: tl.constexpr = tl.float64 if WIDE_ACC else tl.float32
    out_r = tl.full((BRICK * BRICK * BRICK,), 0.0, acc_type)
    out_i = tl.full((BRICK * BRICK * BRICK,), 0.0, acc_type)
    out_d = tl.full((BRICK * BRICK * BRICK,), 0.0, acc_type)
    candidates = tl.arange(0, 16)
    for offset in range(start, end):
        n = tl.load(List + offset)
        a, b = tl.load(R + n * 16), tl.load(R + n * 16 + 1)
        d, e = tl.load(R + n * 16 + 2), tl.load(R + n * 16 + 3)
        g, h = tl.load(R + n * 16 + 4), tl.load(R + n * 16 + 5)
        # Actual matrix inverse, not R^T: the support test is valid for the
        # caller's rounded rotation rather than an ideal orthogonal surrogate.
        aa, ab, ac = tl.load(R + n * 16 + 6), tl.load(R + n * 16 + 7), tl.load(R + n * 16 + 8)
        ba, bb, bc = tl.load(R + n * 16 + 9), tl.load(R + n * 16 + 10), tl.load(R + n * 16 + 11)
        ca, cb, cc = tl.load(R + n * 16 + 12), tl.load(R + n * 16 + 13), tl.load(R + n * 16 + 14)
        ix = aa * ux + ab * uy + ac * uz
        iy = ba * ux + bb * uy + bc * uz
        distance = tl.abs(ca * ux + cb * uy + cc * uz)
        hit = active & (distance < tl.abs(ca) + tl.abs(cb) + tl.abs(cc) + (2e-6 * D + 1e-5))
        x0, y0 = tl.floor(ix).to(tl.int32), tl.floor(iy).to(tl.int32)
        dx, dy = candidates % 4 - 1, candidates // 4 - 1
        kx = x0[None, :] + dx[:, None]
        ky = y0[None, :] + dy[:, None]
        valid = hit[None, :] & (kx * kx + ky * ky <= RADIUS * RADIUS)
        if LOCAL_TENT:
            weight = _local_tent_v2(a, b, x0, y0, ux, dx, dy)
            weight *= _local_tent_v2(d, e, x0, y0, uy, dx, dy)
            weight *= _local_tent_v2(g, h, x0, y0, uz, dx, dy)
        else:
            qx = a * kx + b * ky
            qy = d * kx + e * ky
            qz = g * kx + h * ky
            weight = tl.maximum(1.0 - tl.abs(qx - ux[None, :]), 0.0)
            weight *= tl.maximum(1.0 - tl.abs(qy - uy[None, :]), 0.0)
            weight *= tl.maximum(1.0 - tl.abs(qz - uz[None, :]), 0.0)
        valid &= weight > 0.0
        negative = (kx < 0) | ((kx == 0) & (ky < 0))
        sx, sy = tl.where(negative, -kx, kx), tl.where(negative, -ky, ky)
        src = 3 * (n * D * H + ((sy + D) % D) * H + sx)
        vr = tl.load(X + src, valid, 0.0)
        vi = tl.load(X + src + 1, valid, 0.0)
        vd = tl.load(X + src + 2, valid, 0.0)
        vi = tl.where(negative, -vi, vi)
        out_r += tl.sum(vr * weight, axis=0)
        out_i += tl.sum(vi * weight, axis=0)
        out_d += tl.sum(vd * weight, axis=0)
    addr = (((uz + D) % D) * D + (uy + D) % D) * H + ux
    tl.store(G_num + 2 * addr, out_r, active)
    tl.store(G_num + 2 * addr + 1, out_i, active)
    tl.store(G_den + addr, out_d, active)


@triton.jit
def _nyquist_scatter_v2(P, R, Coeff, Weights, KX, KY, Flat, G_num, G_den, Shifts,
                        D: tl.constexpr, K: tl.constexpr,
                        HAS_CTF: tl.constexpr, HAS_WEIGHTS: tl.constexpr,
                        HAS_SHIFTS: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(1)
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = k < K
    x, y = tl.load(KX + k, valid, 0), tl.load(KY + k, valid, 0)
    qx = tl.load(R + n * 9) * x + tl.load(R + n * 9 + 1) * y
    qy = tl.load(R + n * 9 + 3) * x + tl.load(R + n * 9 + 4) * y
    qz = tl.load(R + n * 9 + 6) * x + tl.load(R + n * 9 + 7) * y
    near = (tl.abs(qx) > D // 2 - 1) | (tl.abs(qy) > D // 2 - 1) | (tl.abs(qz) > D // 2 - 1)
    if tl.sum((near & valid).to(tl.int32), 0) > 0:
        valid &= near
        src = tl.load(Flat + k, valid, 0)
        pr = tl.load(P + 2 * (n * D * (D // 2 + 1) + src), valid, 0.0)
        pi = tl.load(P + 2 * (n * D * (D // 2 + 1) + src) + 1, valid, 0.0)
        if HAS_SHIFTS:
            phase = _shift_phase_v2(x, y, tl.load(Shifts + 2 * n),
                                   tl.load(Shifts + 2 * n + 1), D)
            cs, sn = libdevice.cos(phase), libdevice.sin(phase)
            pr, pi = pr * cs - pi * sn, pi * cs + pr * sn
        ctf = _ctf_at(Coeff, n, x, y, HAS_CTF)
        if HAS_WEIGHTS:
            eta = tl.load(Weights + n)
        else:
            eta = 1.0
        flip = qx < 0.0
        qx, qy, qz = tl.where(flip, -qx, qx), tl.where(flip, -qy, qy), tl.where(flip, -qz, qz)
        bx, by, bz = tl.floor(qx).to(tl.int32), tl.floor(qy).to(tl.int32), tl.floor(qz).to(tl.int32)
        tx, ty, tz = qx - bx, qy - by, qz - bz
        yr, yi, wd = (pr * ctf) * eta, (pi * ctf) * eta, (ctf * ctf) * eta
        yi = tl.where(flip, -yi, yi)
        beta = tl.where((x == 0) & (y == 0), 1.0, 2.0)
        for ez in tl.static_range(2):
            wz = tz if ez else 1.0 - tz
            for ey in tl.static_range(2):
                wzy = wz * (ty if ey else 1.0 - ty)
                for ex in tl.static_range(2):
                    weight = wzy * (tx if ex else 1.0 - tx)
                    edge = (bx + ex == D // 2) | (tl.abs(by + ey) == D // 2) | (tl.abs(bz + ez) == D // 2)
                    _scatter_corner(G_num, G_den, bx + ex, by + ey, bz + ez,
                                    weight, yr, yi, wd, beta, valid & edge, D)


def _backproject_gather_v2(particles, rotations, coeff, weights, r, brick=4, warps=2, *, shifts=None):
    """O(D^3 + N D^2) work with a bounded sparse incidence allocation.

    Four-voxel bricks and two warps are a portable, measured compromise.
    They are independent of the input box size, particle count and GPU name.
    Brick and warp parameters are retained for reproducible ablations.
    """
    N, D, H = particles.shape
    bx, by = triton.cdiv(D // 2, brick), triton.cdiv(D, brick)
    count = bx * by * by
    counts = torch.zeros((count,), dtype=torch.int32, device=particles.device)
    ids = torch.empty((N * by * by * 6,), dtype=torch.int32, device=particles.device)
    geometry = torch.empty((N, 16), dtype=torch.float32, device=particles.device)
    x = torch.empty((N, D * H, 3), dtype=torch.float32, device=particles.device)
    num = torch.zeros((D, D, H), dtype=torch.complex64, device=particles.device)
    den = torch.zeros((D, D, H), dtype=torch.float32, device=particles.device)
    _gather_geometry_v2[(triton.cdiv(N, 128),)](rotations, geometry, N, 128,
                                             num_warps=4, enable_fp_fusion=False)
    _gather_sources_v2[(triton.cdiv(D * H, 256), N)](
        _real_view(particles), coeff if coeff is not None else rotations,
        weights if weights is not None else rotations, x,
        shifts if shifts is not None else rotations, D, r,
        coeff is not None, weights is not None, shifts is not None, 256,
        enable_fp_fusion=False)
    _plane_bricks_v2[(triton.cdiv(by * by, 128), N)](
        geometry, counts, counts, ids, D, N, r, brick, False, 128,
        num_warps=4, enable_fp_fusion=False)
    ends = torch.cumsum(counts, 0, dtype=torch.int32)
    counts.zero_()
    _plane_bricks_v2[(triton.cdiv(by * by, 128), N)](
        geometry, counts, ends, ids, D, N, r, brick, True, 128,
        num_warps=4, enable_fp_fusion=False)
    _brick_gather_v2[(count,)](x, geometry, ends, ids, _real_view(num), den,
                               D, r, brick, num_warps=warps, enable_fp_fusion=False)
    flat, kx, ky = _coords(particles.device, D, r)
    _nyquist_scatter_v2[(triton.cdiv(flat.numel(), 256), N)](
        _real_view(particles), rotations, coeff if coeff is not None else rotations,
        weights if weights is not None else rotations, kx, ky, flat,
        _real_view(num), den, shifts if shifts is not None else rotations,
        D, flat.numel(), coeff is not None, weights is not None, shifts is not None,
        256, num_warps=4, enable_fp_fusion=False)
    _symmetrize_backproject_kernel[(triton.cdiv(D * D, 256), 2)](
        _real_view(num), den, D, 256, num_warps=4)
    return num, den



@triton.jit
def _scatter_cubic_corner_v2(G_num, G_den, cx, ry, dz, a, yr, yi, wd,
                             beta, valid, D: tl.constexpr):
    """Per-corner Friedel fold; signed numerator and nonnegative denominator."""
    H: tl.constexpr = D // 2 + 1
    flip = cx < 0
    cx, ry, dz = tl.where(flip, -cx, cx), tl.where(flip, -ry, ry), tl.where(flip, -dz, dz)
    yi = tl.where(flip, -yi, yi)
    iy, iz = (ry + D) % D, (dz + D) % D
    jy, jz = (D - iy) % D, (D - iz) % D
    boundary = (cx == 0) | (cx == D // 2)
    self_conjugate = boundary & (iy == jy) & (iz == jz)
    addr = (iz * D + iy) * H + cx
    partner = (jz * D + jy) * H + cx
    active = valid & (a != 0.0) & (cx < H)
    measure = beta * tl.where(self_conjugate, 1.0, 0.5)
    vr, vi, vd = (measure * a) * yr, (measure * a) * yi, (measure * tl.abs(a)) * wd
    tl.atomic_add(G_num + 2 * addr, vr, active, sem="relaxed")
    tl.atomic_add(G_num + 2 * addr + 1, vi, active & ~self_conjugate, sem="relaxed")
    tl.atomic_add(G_den + addr, vd, active, sem="relaxed")
    paired = active & boundary & ~self_conjugate
    tl.atomic_add(G_num + 2 * partner, vr, paired, sem="relaxed")
    tl.atomic_add(G_num + 2 * partner + 1, -vi, paired, sem="relaxed")
    tl.atomic_add(G_den + partner, vd, paired, sem="relaxed")


@triton.jit
def _backproject_cubic_kernel_v2(P, R, Coeff, Weights, Shifts, KX, KY, Flat,
                                 G_num, G_den, D: tl.constexpr, K: tl.constexpr,
                                 HAS_CTF: tl.constexpr, HAS_WEIGHTS: tl.constexpr,
                                 HAS_SHIFTS: tl.constexpr, BLOCK: tl.constexpr):
    H: tl.constexpr = D // 2 + 1
    n = tl.program_id(1)
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = k < K
    x = tl.load(KX + k, valid, 0).to(tl.float32)
    y = tl.load(KY + k, valid, 0).to(tl.float32)
    src = tl.load(Flat + k, valid, 0)
    qx = tl.load(R + n * 9) * x + tl.load(R + n * 9 + 1) * y
    qy = tl.load(R + n * 9 + 3) * x + tl.load(R + n * 9 + 4) * y
    qz = tl.load(R + n * 9 + 6) * x + tl.load(R + n * 9 + 7) * y
    bx, by, bz = tl.floor(qx).to(tl.int32), tl.floor(qy).to(tl.int32), tl.floor(qz).to(tl.int32)
    tx, ty, tz = qx - bx, qy - by, qz - bz
    pr = tl.load(P + 2 * (n * D * H + src), valid, 0.0)
    pi = tl.load(P + 2 * (n * D * H + src) + 1, valid, 0.0)
    if HAS_SHIFTS:
        phase = _shift_phase_v2(x, y, tl.load(Shifts + 2 * n),
                               tl.load(Shifts + 2 * n + 1), D)
        cs, sn = libdevice.cos(phase), libdevice.sin(phase)
        pr, pi = pr * cs - pi * sn, pi * cs + pr * sn
    ctf = _ctf_at(Coeff, n, x, y, HAS_CTF)
    if HAS_WEIGHTS:
        eta = tl.load(Weights + n)
    else:
        eta = 1.0
    yr, yi, wd = (pr * ctf) * eta, (pi * ctf) * eta, (ctf * ctf) * eta
    valid &= eta != 0.0
    beta = tl.where((x == 0) & (y == 0), 1.0, 2.0)
    for ez in tl.static_range(-1, 3):
        wz = _cubic_weight_v2(tz, ez)
        for ey in tl.static_range(-1, 3):
            wzy = wz * _cubic_weight_v2(ty, ey)
            for ex in tl.static_range(-1, 3):
                a = wzy * _cubic_weight_v2(tx, ex)
                _scatter_cubic_corner_v2(G_num, G_den, bx + ex, by + ey, bz + ez,
                                         a, yr, yi, wd, beta, valid, D)


def _backproject_cubic_v2(particles, rotations, coeff, weights, r, shifts):
    """Optional original-box Catmull-Rom adjoint; no oversampled volume."""
    N, D, H = particles.shape
    flat, kx, ky = _coords_v2(particles.device, D, r)
    num = torch.zeros((D, D, H), dtype=torch.complex64, device=particles.device)
    den = torch.zeros((D, D, H), dtype=torch.float32, device=particles.device)
    _backproject_cubic_kernel_v2[(triton.cdiv(flat.numel(), 128), N)](
        _real_view(particles), rotations, coeff if coeff is not None else rotations,
        weights if weights is not None else rotations, shifts if shifts is not None else rotations,
        kx, ky, flat, _real_view(num), den, D, flat.numel(),
        coeff is not None, weights is not None, shifts is not None, 128,
        num_warps=4, enable_fp_fusion=False)
    _symmetrize_backproject_kernel[(triton.cdiv(D * D, 256), 2)](
        _real_view(num), den, D, 256, num_warps=4)
    return num, den

