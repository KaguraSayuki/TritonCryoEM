"""FP32 Triton V1 operators for the immutable companion SPEC.md.

The projector and transpose use the independent half-plane C.  Frequency
tables are immutable, device-local and cached by (device, D, integer radius).
CTF coefficients and outputs are recomputed on every invocation.  Warm up
each shape/input-parameter set before CUDA/HIP graph capture.

Value validation is performed once per parameter tensor version (and D).
That first-use preprocessing reads a scalar validation result; cached steady
calls only inspect Python metadata and enqueue work on the current stream.
As with PyTorch version tracking, writes through untracked pointers, including
mutation of versionless inference tensors, require a fresh parameter tensor
to revalidate the values.  Parameter arithmetic itself is never cached.
"""

import hashlib
import json
import math
import os
import platform
import weakref
from itertools import product
from functools import lru_cache, wraps
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice


IS_HIP = (torch.version.hip is not None)


def make_autotune_configs(kernel: str) -> list[triton.Config]:
    """Return fresh configs; read IS_HIP at call time for contract auditing."""
    if kernel not in ("project", "estep", "backproject"):
        raise ValueError(f"Unknown kernel: {kernel!r}")
    configs = []
    for bk, bm, warps in product((128, 256), (1, 2, 4) if kernel == "estep" else (None,), (4, 8)):
        for backend_value in ((1, 2, 4) if IS_HIP else (1, 2)):
            kwargs = {"BLOCK_K": bk}
            if bm is not None:
                kwargs["BLOCK_M"] = bm
            if IS_HIP:
                kwargs["waves_per_eu"] = backend_value
            configs.append(triton.Config(kwargs, num_warps=warps,
                                         num_stages=1 if IS_HIP else backend_value))
    return configs


_frequency_cache = {}
_validation_cache = {}
_target_cache = {}


def _target_key(device):
    key = (device.type, device.index)
    if key not in _target_cache:
        props = torch.cuda.get_device_properties(device)
        if torch.version.hip is not None:
            arch = "hip:" + str(props.gcnArchName)
        else:
            arch = f"cuda:sm_{props.major}{props.minor}"
        _target_cache[key] = arch
    return _target_cache[key]


def _on_input_device(fn):
    first_name = fn.__code__.co_varnames[0]
    @wraps(fn)
    def invoke(*args, **kwargs):
        first = args[0] if args else kwargs.get(first_name)
        if isinstance(first, torch.Tensor) and first.device.type == "cuda":
            with torch.cuda.device(first.device):
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)
    return invoke


def _radius(D, value):
    if value is None:
        return D // 2 - 1
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("fourier_radius_cutoff must be a Python int, float or None")
    if value < 0 or value > D // 2 - 1:
        raise ValueError(f"fourier_radius_cutoff must be in [0, {D // 2 - 1}]")
    if not math.isfinite(value) or value != math.floor(value):
        raise ValueError("fourier_radius_cutoff must be a finite integer")
    r = int(value)
    if not 0 <= r <= D // 2 - 1:
        raise ValueError(f"fourier_radius_cutoff must be in [0, {D // 2 - 1}]")
    return r


def _tensor(t, name, dtype, device=None):
    if not isinstance(t, torch.Tensor) or t.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if t.device.type != "cuda" or (device is not None and t.device != device):
        raise ValueError(f"{name} must be on the same CUDA/HIP device")
    if not t.is_contiguous() or t.is_conj() or t.is_neg():
        raise ValueError(f"{name} must be contiguous with resolved view bits")


def _box(t, name, is_volume):
    _tensor(t, name, torch.complex64)
    if t.ndim != 3:
        raise ValueError(f"{name} must have three dimensions")
    D, H = t.shape[-2:]
    if D < 4 or D % 2 or H != D // 2 + 1 or (is_volume and t.shape[0] != D) or t.shape[0] < 1:
        raise ValueError(f"Invalid {name} half-spectrum shape {tuple(t.shape)}")
    return D


def _rotations(rotations, device, N=None):
    _tensor(rotations, "rotations", torch.float32, device)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or rotations.shape[0] < 1:
        raise ValueError("rotations must have shape [count,3,3] with count >= 1")
    if N is not None and rotations.shape[0] != N:
        raise ValueError("M-step needs one rotation per particle")


def _check_values_once(t, kind, D):
    # Hold no strong reference to user tensors.  The callback prevents stale
    # id reuse and unbounded accumulation when short-lived inputs are used.
    try:
        version = t._version
    except RuntimeError:  # Inference tensors have no mutation version counter.
        version = None
    key = (id(t), kind, D)
    cached = _validation_cache.get(key)
    if cached is not None and cached[0]() is t and cached[1] == version:
        return
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("Warm up each parameter tensor/version before graph capture")
    valid = torch.isfinite(t).all()
    if kind == "weights":
        valid = valid & (t >= 0).all()
    else:
        valid = valid & (t[:, 3] > 0).all() & (t[:, 4] >= 0).all()
        valid = valid & ((t[:, 5] >= 0) & (t[:, 5] <= 1)).all()
        valid = valid & (t[:, 6] > 0).all() & (t[:, 7] >= 0).all()
        # Check the actual FP32 preprocessing and supported phase envelope,
        # including overflow from tiny pixel sizes or extreme physical inputs.
        coeff = _prepare_ctf(t, D)
        u = float((D // 2 - 1) ** 2)
        phase_bound = (coeff[:, :3].abs().sum(dim=1) * u
                       + coeff[:, 3].abs() * (u * u) + coeff[:, 5].abs())
        valid = valid & torch.isfinite(coeff).all() & torch.isfinite(phase_bound).all()
    if not bool(valid.item()):
        raise ValueError(f"Invalid or overflowing {kind} parameters")
    ref = weakref.ref(t, lambda dead, k=key: _validation_cache.pop(k, None))
    _validation_cache[key] = (ref, version)


def _parameters(ctf_params, particle_weights, N, D, device):
    if ctf_params is not None:
        _tensor(ctf_params, "ctf_params", torch.float32, device)
        if ctf_params.shape != (N, 9):
            raise ValueError("ctf_params must have shape [N,9]")
        _check_values_once(ctf_params, "CTF", D)
    if particle_weights is not None:
        _tensor(particle_weights, "particle_weights", torch.float32, device)
        if particle_weights.shape != (N,):
            raise ValueError("particle_weights must have shape [N]")
        _check_values_once(particle_weights, "weights", D)


def _coords(device, D, r):
    key = (device.type, device.index, D, r)
    coords = _frequency_cache.get(key)
    if coords is None:
        if torch.cuda.is_current_stream_capturing():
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


@triton.autotune(configs=make_autotune_configs("project"), key=["D", "M", "K", "TARGET_ARCH"])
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


@_on_input_device
def triton_project(volume: torch.Tensor, rotations: torch.Tensor, *,
                   fourier_radius_cutoff: float | None = None) -> torch.Tensor:
    D = _box(volume, "volume", True)
    _rotations(rotations, volume.device)
    r = _radius(D, fourier_radius_cutoff)
    flat, kx, ky = _coords(volume.device, D, r)
    M, K = rotations.shape[0], flat.numel()
    output = torch.zeros((M, D, D // 2 + 1), dtype=torch.complex64, device=volume.device)
    _project_kernel[lambda meta: (triton.cdiv(K, meta["BLOCK_K"]), M)](
        _real_view(volume), rotations, flat, kx, ky, _real_view(output),
        D, M, K, _target_key(volume.device), enable_fp_fusion=False)
    return output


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


@triton.autotune(configs=make_autotune_configs("estep"),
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
    configs=make_autotune_configs("backproject"),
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


@_on_input_device
def triton_estep_pose_search(
    volume: torch.Tensor,
    particles: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor | None = None,
    *,
    fourier_radius_cutoff: float | None = None,
) -> torch.Tensor:
    """Full nonnegative, multiplicity-weighted squared residuals [N,M]."""
    D = _box(volume, "volume", True)
    if _box(particles, "particles", False) != D or particles.device != volume.device:
        raise ValueError("particles and volume must have the same box size and device")
    _rotations(rotations, volume.device)
    r = _radius(D, fourier_radius_cutoff)
    _parameters(ctf_params, None, particles.shape[0], D, volume.device)
    flat, kx, ky = _coords(volume.device, D, r)
    slices = triton_project(volume, rotations, fourier_radius_cutoff=r)
    coeff = _prepare_ctf(ctf_params, D)
    return _estep_from_slices(slices, particles, coeff, flat, kx, ky)


@_on_input_device
def triton_mstep_backproject(
    particles: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor | None = None,
    *,
    particle_weights: torch.Tensor | None = None,
    fourier_radius_cutoff: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strict real adjoint numerator and linear-weight coverage denominator."""
    D = _box(particles, "particles", False)
    N = particles.shape[0]
    _rotations(rotations, particles.device, N)
    r = _radius(D, fourier_radius_cutoff)
    _parameters(ctf_params, particle_weights, N, D, particles.device)
    flat, kx, ky = _coords(particles.device, D, r)
    coeff = _prepare_ctf(ctf_params, D)
    return _backproject(particles, rotations, coeff, particle_weights, flat, kx, ky)


triton_project_v1 = triton_project
triton_estep_pose_search_v1 = triton_estep_pose_search
triton_mstep_backproject_v1 = triton_mstep_backproject


# ---------------------------------------------------------------------------
# V2 additions. The entire V1 source above remains byte-for-byte unchanged.
# Freeze the V1 E-step's global projector lookup before rebinding the defaults.
# Without this, the V1 alias would silently benchmark the V2 projector.
import types as _types_v2

_v1_estep_impl = triton_estep_pose_search_v1.__wrapped__
_v1_estep_globals = dict(_v1_estep_impl.__globals__)
_v1_estep_globals["triton_project"] = triton_project_v1
_v1_estep_frozen = _types_v2.FunctionType(
    _v1_estep_impl.__code__, _v1_estep_globals, _v1_estep_impl.__name__,
    _v1_estep_impl.__defaults__, _v1_estep_impl.__closure__)
_v1_estep_frozen.__kwdefaults__ = _v1_estep_impl.__kwdefaults__
_v1_estep_frozen.__annotations__ = _v1_estep_impl.__annotations__
triton_estep_pose_search_v1 = _on_input_device(_v1_estep_frozen)

# V2 projection and E-step. Appended to triton_cryoem_kernels.py after V1.
_frequency_cache_v2 = {}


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
    cached = _validation_cache.get(key)
    if cached is not None and cached[0]() is shifts and cached[1] == version:
        return
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("Warm up each parameter tensor/version before graph capture")
    if not bool(torch.isfinite(shifts).all().item()):
        raise ValueError("shifts must contain only finite values")
    ref = weakref.ref(shifts, lambda dead, k=key: _validation_cache.pop(k, None))
    _validation_cache[key] = (ref, version)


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


@triton.autotune(configs=make_autotune_configs("project"),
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

@_on_input_device
def triton_project_v2(volume: torch.Tensor, rotations: torch.Tensor, *,
                      fourier_radius_cutoff: float | None = None,
                      shifts: torch.Tensor | None = None,
                      interpolation: str = "linear") -> torch.Tensor:
    """Project with optional pixel shifts (row, column) and cubic interpolation."""
    D = _box(volume, "volume", True)
    _rotations(rotations, volume.device)
    r = _radius_v2(D, fourier_radius_cutoff, interpolation)
    _shifts_v2(shifts, rotations.shape[0], D, volume.device)
    flat, kx, ky = _coords_v2(volume.device, D, r)
    M, K = rotations.shape[0], flat.numel()
    output = torch.zeros((M, D, D // 2 + 1), dtype=torch.complex64, device=volume.device)
    _project_kernel_v2[lambda meta: (triton.cdiv(K, meta["BLOCK_K"]), M)](
        _real_view(volume), rotations, flat, kx, ky, _real_view(output),
        shifts if shifts is not None else flat,
        D, M, K, K, False, shifts is not None, interpolation == "cubic",
        _target_key(volume.device), enable_fp_fusion=False)
    return output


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
    configs = []
    for bn, bm, bk, warps in ((4, 16, 64, 4), (4, 32, 64, 8),
                               (8, 16, 64, 8), (8, 32, 32, 8),
                               (16, 16, 32, 8), (16, 32, 16, 8),
                               (16, 16, 64, 8), (16, 32, 32, 8)):
        for backend_value in ((1, 2, 4) if IS_HIP else (1, 2)):
            kw = {"BLOCK_N": bn, "BLOCK_M": bm, "BLOCK_K": bk}
            if IS_HIP:
                kw["waves_per_eu"] = backend_value
            configs.append(triton.Config(kw, num_warps=warps,
                num_stages=1 if IS_HIP else backend_value))
    return configs


_estep_sms_v2 = {}


def _estep_use_split_v2(N, M, K, device):
    """Give small score grids parallelism along K, using no partial buffer."""
    key = (device.type, device.index)
    if key not in _estep_sms_v2:
        _estep_sms_v2[key] = torch.cuda.get_device_properties(device).multi_processor_count
    score_tiles = triton.cdiv(N, 16) * triton.cdiv(M, 32)
    # On Ada the 1024 x 64 score grid already has 128 direct CTAs at
    # the largest tile size. Prefer register accumulation from one wave
    # onward there; retain the two-wave crossover on other targets.
    waves = 1 if _target_key(device) == "cuda:sm_89" else 2
    return K > 256 and score_tiles < waves * _estep_sms_v2[key]


def _estep_split_configs_v2():
    configs = []
    for bn, bm, bk, warps in ((1, 4, 256, 4), (4, 8, 128, 4),
                               (4, 8, 256, 8), (8, 8, 128, 8)):
        for backend_value in ((1, 2, 4) if IS_HIP else (1, 2)):
            kw = {"BLOCK_N": bn, "BLOCK_M": bm, "BLOCK_K": bk}
            if IS_HIP:
                kw["waves_per_eu"] = backend_value
            configs.append(triton.Config(kw, num_warps=warps,
                num_stages=1 if IS_HIP else backend_value))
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


@triton.autotune(configs=_estep_configs_v2(), key=["N", "M", "K", "TARGET_ARCH"])
@triton.jit
def _estep_scores_v2(F, S, Flat, Scores,
                      N: tl.constexpr, M: tl.constexpr, K: tl.constexpr,
                      KP: tl.constexpr, TARGET_ARCH: tl.constexpr,
                      BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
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
    tl.store(Scores + n[:, None] * M + m[None, :], result,
             (n[:, None] < N) & (m[None, :] < M))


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


@_on_input_device
def _estep_fused_experiment_v2(volume, particles, rotations, ctf_params=None, *,
                               fourier_radius_cutoff=None):
    """Ablation: sample once per particle tile with no global slice buffer."""
    D = _box(volume, "volume", True)
    if _box(particles, "particles", False) != D or particles.device != volume.device:
        raise ValueError("particles and volume must have the same box size and device")
    _rotations(rotations, volume.device)
    r = _radius(D, fourier_radius_cutoff)
    N, M = particles.shape[0], rotations.shape[0]
    _parameters(ctf_params, None, N, D, volume.device)
    flat, kx, ky = _coords_v2(volume.device, D, r)
    K = flat.numel()
    KP = triton.cdiv(K, 128) * 128
    coeff = _prepare_ctf(ctf_params, D)
    features = torch.empty((N, 3, KP), dtype=torch.float32, device=volume.device)
    scores = torch.empty((N, M), dtype=torch.float32, device=volume.device)
    _estep_pack_v2[(triton.cdiv(K, 256), N)](
        _real_view(particles), coeff if coeff is not None else flat,
        flat, kx, ky, features, flat, D, K, KP, coeff is not None, False,
        BLOCK=256, num_warps=4, enable_fp_fusion=False)
    _estep_scores_fused_v2[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),
                                           triton.cdiv(M, meta["BLOCK_M"]))](
        features, _real_view(volume), rotations, flat, kx, ky, scores,
        D, N, M, K, KP, _target_key(volume.device), enable_fp_fusion=False)
    return scores


@_on_input_device
def triton_estep_pose_search_v2(volume: torch.Tensor, particles: torch.Tensor,
                                rotations: torch.Tensor,
                                ctf_params: torch.Tensor | None = None, *,
                                fourier_radius_cutoff: float | None = None,
                                shifts: torch.Tensor | None = None,
                                interpolation: str = "linear") -> torch.Tensor:
    """Direct FP32 squared residuals with particle/pose reuse and no partials."""
    D = _box(volume, "volume", True)
    if _box(particles, "particles", False) != D or particles.device != volume.device:
        raise ValueError("particles and volume must have the same box size and device")
    _rotations(rotations, volume.device)
    r = _radius_v2(D, fourier_radius_cutoff, interpolation)
    N, M = particles.shape[0], rotations.shape[0]
    _shifts_v2(shifts, N, D, volume.device)
    _parameters(ctf_params, None, N, D, volume.device)
    flat, kx, ky = _coords_v2(volume.device, D, r)
    K = flat.numel()
    KP = triton.cdiv(K, 128) * 128
    coeff = _prepare_ctf(ctf_params, D)
    features = torch.empty((N, 3, KP), dtype=torch.float32, device=volume.device)
    slices = torch.empty((M, 2, KP), dtype=torch.float32, device=volume.device)
    split = _estep_use_split_v2(N, M, K, volume.device)
    # Every invocation (including every graph replay) starts the additive
    # small-grid path at zero. The autotuner separately resets each trial.
    scores = (torch.zeros if split else torch.empty)(
        (N, M), dtype=torch.float32, device=volume.device)
    _estep_pack_v2[(triton.cdiv(K, 256), N)](
        _real_view(particles), coeff if coeff is not None else flat,
        flat, kx, ky, features, shifts if shifts is not None else flat,
        D, K, KP, coeff is not None, shifts is not None,
        BLOCK=256, num_warps=4, enable_fp_fusion=False)
    target = _target_key(volume.device)
    _project_kernel_v2[lambda meta: (triton.cdiv(K, meta["BLOCK_K"]), M)](
        _real_view(volume), rotations, flat, kx, ky, slices, flat,
        D, M, K, KP, True, False, interpolation == "cubic", target,
        enable_fp_fusion=False)
    if split:
        _estep_scores_split_v2[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),
                                               triton.cdiv(M, meta["BLOCK_M"]),
                                               triton.cdiv(K, meta["BLOCK_K"]))](
            features, slices, flat, scores, N, M, K, KP, target,
            enable_fp_fusion=False)
    else:
        _estep_scores_v2[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),
                                         triton.cdiv(M, meta["BLOCK_M"]))](
            features, slices, flat, scores, N, M, K, KP, target,
            enable_fp_fusion=False)
    return scores

@_on_input_device
def triton_mstep_backproject_v2(particles: torch.Tensor, rotations: torch.Tensor,
                                ctf_params: torch.Tensor | None = None, *,
                                particle_weights: torch.Tensor | None = None,
                                fourier_radius_cutoff: float | None = None,
                                shifts: torch.Tensor | None = None,
                                interpolation: str = "linear"):
    """Strict adjoint with sparse plane/brick target gather and periodic edges."""
    D = _box(particles, "particles", False)
    N = particles.shape[0]
    _rotations(rotations, particles.device, N)
    r = _radius_v2(D, fourier_radius_cutoff, interpolation)
    _shifts_v2(shifts, N, D, particles.device)
    _parameters(ctf_params, particle_weights, N, D, particles.device)
    coeff = _prepare_ctf(ctf_params, D)
    if interpolation == "cubic":
        return _backproject_cubic_v2(particles, rotations, coeff, particle_weights, r, shifts)
    return _backproject_gather_v2(particles, rotations, coeff, particle_weights, r,
                                shifts=shifts)


# Exact target gather with a plane-to-brick
# sparse incidence list. Each plane enumerates a 2D brick grid along its two
# non-dominant normal axes; it never tests every volume brick against all N.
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


triton_project = triton_project_v2
triton_estep_pose_search = triton_estep_pose_search_v2


# Exact desktop device names and sampled box sizes from the upstream timing matrix.
# The workload has CTF, unit weights, full linear support and no shifts.
_SCATTER_BOXES = {
    ("Tesla T4", 1024): (64, 128),
    ("NVIDIA GeForce RTX 4060 Ti", 1024): (64, 128, 192, 256),
    ("NVIDIA GeForce RTX 4060 Ti", 512): (192,),
    ("NVIDIA GeForce RTX 4080", 1024): (64, 128, 192, 256, 320),
    ("NVIDIA GeForce RTX 4090", 1024): (64,),
    ("NVIDIA GeForce RTX 5090", 1024): (64, 128),
}


def _mstep_calibration_path(device, N, D):
    props = torch.cuda.get_device_properties(device)
    if (props.name != "NVIDIA GeForce RTX 5090" or IS_HIP
            or N != 1024 or D not in (192, 256, 320)):
        return None
    # Bump the cache schema when the timed algorithms or workload change.
    key = (props.name, str(getattr(props, "uuid", "")), _target_key(device),
           platform.system(), platform.release(), torch.__version__,
           torch.version.cuda, triton.__version__, N, D)
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "triton-cryoem" / "mstep-v1" / (digest + ".txt")


@lru_cache(maxsize=128)
def _prefer_mstep_scatter(device, N, D):
    name = torch.cuda.get_device_properties(device).name
    if D in _SCATTER_BOXES.get((name, N), ()):
        return True
    path = _mstep_calibration_path(device, N, D)
    if path is not None:
        try:
            return path.read_bytes() == b"v1\n"
        except OSError:
            pass
    return False


def triton_mstep_backproject(particles: torch.Tensor, rotations: torch.Tensor,
                             ctf_params: torch.Tensor | None = None, *,
                             particle_weights: torch.Tensor | None = None,
                             fourier_radius_cutoff: float | None = None,
                             shifts: torch.Tensor | None = None,
                             interpolation: str = "linear") -> tuple[torch.Tensor, torch.Tensor]:
    """Choose scatter or gather for the input device and supported options."""
    if (not IS_HIP and shifts is None and ctf_params is not None and particle_weights is None
            and isinstance(interpolation, str) and interpolation == "linear"):
        D = _box(particles, "particles", False)
        if (_radius(D, fourier_radius_cutoff) == D // 2 - 1
                and _prefer_mstep_scatter(particles.device, particles.shape[0], D)):
            return triton_mstep_backproject_v1(
                particles, rotations, ctf_params, particle_weights=particle_weights,
                fourier_radius_cutoff=fourier_radius_cutoff)
    return triton_mstep_backproject_v2(
        particles, rotations, ctf_params, particle_weights=particle_weights,
        fourier_radius_cutoff=fourier_radius_cutoff, shifts=shifts,
        interpolation=interpolation)
