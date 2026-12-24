"""Differentiable PyTorch autograd interfaces for TritonCryoEM core operators.

Provides mathematically exact real-inner-product adjoint wrappers compatible with
``torch.autograd`` and ``torch.autograd.gradcheck``:

1. ``project_3d_to_2d`` / ``backproject_2d_to_3d``:
   Forward 3D->2D Fourier central slicing (``triton_project_v2``) and exact adjoint
   2D->3D backprojection (``triton_mstep_backproject_v2`` or Op-8 FP64 ``global_mstep``)
   with exact Euclidean <-> Parseval boundary multiplicity conversion (``m_c in {1, 2}``),
   supporting both trilinear and Catmull-Rom tricubic interpolation, differentiable 2D
   shifts, differentiable astigmatic CTF, and portable CPU / complex128 fallbacks.
2. ``micelle_deflate_residual`` / ``micelle_deflated_loss``:
   Differentiable Friedel-real Rank-5 annular detergent-micelle deflation layer
   (``Pi_n = I - Q_n Q_n^T``) built atop ``AnnularMicelleDeflator``.
3. ``symmetrize_cubic``:
   Exact self-adjoint autograd wrapper for interpolation-free cubic-lattice point-group
   symmetrization (``symmetrize_halfspace_cubic_exact``) with ``m_3`` boundary handling.
4. Re-exports of natively differentiable ``evaluate_ctf`` and ``ShiftProposalCNN``.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Literal

import torch

from ._ab_initio_geometry import evaluate_ctf
from .cnn_center import ShiftProposalCNN
from .micelle import AnnularMicelleDeflator
from .symmetry import is_exact_cubic_lattice_group, symmetrize_halfspace_cubic_exact

_HAS_TRITON = importlib.util.find_spec("triton") is not None


# ---------------------------------------------------------------------------
# Hermitian half-space projections & Parseval real inner products (SPEC §3)
# ---------------------------------------------------------------------------

def parseval_multiplicity(
    box_size: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return 1D half-spectrum Parseval multiplicity ``m_c`` of shape ``[D//2 + 1]``."""
    h = int(box_size) // 2 + 1
    m = torch.full((h,), 2.0, device=device, dtype=dtype)
    m[0] = 1.0
    m[-1] = 1.0
    return m


def hermitian_project_2d(slices: torch.Tensor) -> torch.Tensor:
    """Orthogonally project ``[..., D, D//2+1]`` half-spectra onto ``H_2`` (SPEC §3.3)."""
    d, h = int(slices.shape[-2]), int(slices.shape[-1])
    if d < 4 or d % 2 or h != d // 2 + 1:
        raise ValueError(f"Invalid 2D half-spectrum shape {tuple(slices.shape)}")
    neg_y = (-torch.arange(d, device=slices.device)) % d
    c0 = slices[..., :, 0]
    ch = slices[..., :, -1]
    p0 = 0.5 * (c0 + c0.index_select(-1, neg_y).conj())
    ph = 0.5 * (ch + ch.index_select(-1, neg_y).conj())
    if h == 2:
        return torch.stack((p0, ph), dim=-1)
    return torch.cat((p0.unsqueeze(-1), slices[..., :, 1:-1], ph.unsqueeze(-1)), dim=-1)


def hermitian_project_3d(volume: torch.Tensor) -> torch.Tensor:
    """Orthogonally project ``[D, D, D//2+1]`` rFFT half-volume onto ``H_3`` (SPEC §3.3)."""
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D half-volume, got shape {tuple(volume.shape)}")
    d, h = int(volume.shape[0]), int(volume.shape[2])
    if d < 4 or d % 2 or volume.shape != (d, d, d // 2 + 1):
        raise ValueError(f"Invalid 3D half-volume shape {tuple(volume.shape)}")
    neg = (-torch.arange(d, device=volume.device)) % d
    p0 = volume[:, :, 0]
    ph = volume[:, :, -1]
    p0_sym = 0.5 * (p0 + p0.index_select(0, neg).index_select(1, neg).conj())
    ph_sym = 0.5 * (ph + ph.index_select(0, neg).index_select(1, neg).conj())
    if h == 2:
        return torch.stack((p0_sym, ph_sym), dim=-1)
    return torch.cat((p0_sym.unsqueeze(-1), volume[:, :, 1:-1], ph_sym.unsqueeze(-1)), dim=-1)


def parseval_real_inner_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Parseval real inner product ``<A, B>_{R,2}`` on ``[..., D, D//2+1]``."""
    m = parseval_multiplicity(a.shape[-2], device=a.device, dtype=a.real.dtype)
    return (m * (a.real * b.real + a.imag * b.imag)).sum()


def parseval_real_inner_3d(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact Parseval real inner product ``<U, V>_{R,3}`` on ``[D, D, D//2+1]``."""
    m = parseval_multiplicity(u.shape[0], device=u.device, dtype=u.real.dtype)
    return (m * (u.real * v.real + u.imag * v.imag)).sum()


# ---------------------------------------------------------------------------
# Portable CPU / FP64 reference projector & exact adjoint (linear + cubic)
# ---------------------------------------------------------------------------

def _validate_radius(d: int, radius: int | float | None, interpolation: str) -> int:
    if interpolation not in ("linear", "cubic"):
        raise ValueError("interpolation must be 'linear' or 'cubic'")
    if d < 4 or d % 2:
        raise ValueError("box size D must be an even integer >= 4")
    if interpolation == "cubic" and d < 6:
        raise ValueError("cubic interpolation requires even box size D >= 6")
    max_r = d // 2 - (2 if interpolation == "cubic" else 1)
    if radius is None:
        return max_r
    if isinstance(radius, bool) or not isinstance(radius, (int, float)):
        raise TypeError("fourier_radius_cutoff must be an int, float, or None")
    if not math.isfinite(radius) or radius != math.floor(radius):
        raise ValueError("fourier_radius_cutoff must be a finite integer")
    r = int(radius)
    if not 0 <= r <= max_r:
        raise ValueError(f"fourier_radius_cutoff must be in [0, {max_r}] for {interpolation}")
    return r


def _disk_independent_coords(d: int, r: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return independent half-disk ``C`` coordinates ``(iy_idx, kx, ky)``."""
    h = d // 2 + 1
    ky_vals = torch.fft.fftfreq(d, device=device) * d
    ky_vals = ky_vals.round().to(torch.long)
    kx_vals = torch.arange(h, device=device, dtype=torch.long)
    yy, xx = torch.meshgrid(ky_vals, kx_vals, indexing="ij")
    mask = (xx * xx + yy * yy <= r * r) & ((xx > 0) | (yy >= 0))
    iy_idx = torch.nonzero(mask, as_tuple=False)
    iy, ix = iy_idx[:, 0], iy_idx[:, 1]
    return iy, ix, ky_vals[iy]


def _cubic_weights_1d(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Catmull-Rom separable weights (a = -0.5) matching ``_cubic_weight_v2``."""
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    return (
        -0.5 * t * om * om,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t * (1.0 + 4.0 * t - 3.0 * t2),
        -0.5 * t2 * om,
    )


def _clean_contiguous(t: torch.Tensor) -> torch.Tensor:
    """Resolve PyTorch conjugate/negation view bits and enforce C-contiguity (SPEC §8.2)."""
    if t.is_conj():
        t = t.resolve_conj()
    if t.is_neg():
        t = t.resolve_neg()
    return t.contiguous()


def _mps_shift_product(offset: torch.Tensor, freq: torch.Tensor, d: int) -> torch.Tensor:
    """Bound the phase value while differentiating the original linear shift."""
    z = offset.detach()
    reduced = z.fmod(d)
    whole = reduced.round()
    # Match shift_by in operators.metal. FP32 can lose whole pixels in
    # e.g. 8191 * 4093. Integral cycles must be reduced before the cast.
    cycles = (whole.to(torch.int32) * freq.to(torch.int32)).fmod(d)
    fraction = (reduced - whole) + (offset - z)
    return cycles.to(freq.dtype) + fraction * freq


def _shift_phase_grid(
    d: int,
    shifts: torch.Tensor,
    *,
    sign: float,
    real_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute shift phase factor ``exp(sign * i * 2*pi*(ky*sr + kx*sc)/D)`` of shape ``[M, D, H]``."""
    h = d // 2 + 1
    mps = shifts.device.type == "mps"
    phase_dtype = torch.float32 if mps else torch.float64
    ky = (torch.fft.fftfreq(d, device=shifts.device, dtype=phase_dtype) * d).round()
    kx = torch.arange(h, device=shifts.device, dtype=phase_dtype)

    offsets = shifts.to(phase_dtype)
    if mps:
        row = _mps_shift_product(offsets[:, 0:1], ky, d)
        col = _mps_shift_product(offsets[:, 1:2], kx, d)
    else:
        row = offsets[:, 0:1] * ky
        col = offsets[:, 1:2] * kx
    angle = (sign * 2.0 * math.pi / float(d)) * (row[:, :, None] + col[:, None, :])
    return torch.complex(torch.cos(angle).to(real_dtype), torch.sin(angle).to(real_dtype))


def _ctf_grid_2d(
    ctf_params: torch.Tensor,
    d: int,
    r: int,
    *,
    real_dtype: torch.dtype,
) -> torch.Tensor:
    """Evaluate differentiable 2D CTF ``[M, D, H]`` on the active disk ``|k| <= r``."""
    h = d // 2 + 1
    ky = (torch.fft.fftfreq(d, device=ctf_params.device, dtype=real_dtype) * d).round()
    kx = torch.arange(h, device=ctf_params.device, dtype=real_dtype)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    disk = (xx * xx + yy * yy) <= float(r * r)
    coords = torch.stack((xx[disk], yy[disk]), dim=-1)
    vals = evaluate_ctf(ctf_params.to(real_dtype), coords, d)
    out = ctf_params.new_zeros((ctf_params.shape[0], d, h), dtype=real_dtype)
    out[:, disk] = vals
    return out


def _fixed_shift_angle(
    shifts: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor, d: int, real_dtype: torch.dtype,
) -> torch.Tensor:
    """Match _shift_phase_v2 on the independent disk, including large offsets."""
    s = shifts.to(device=ky.device, dtype=torch.float64).fmod(d)
    dot = (s[:, 0:1] * ky + s[:, 1:2] * kx).fmod(d)
    return (dot * (2.0 * math.pi / d)).to(real_dtype)


def _move_metadata(t: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Keep the FP64 part of a host leaf's backward pass off MPS."""
    if device.type == "mps" and t.dtype == torch.float64:
        # A fused device/dtype copy tries to cast the gradient to FP64 on MPS.
        return t.to(dtype).to(device)
    return t.to(device=device, dtype=dtype)


def _shift_remainder(shifts: torch.Tensor, d: int) -> torch.Tensor:
    """Center FP64 offsets before a possible FP32 cast at a box boundary."""
    r = shifts.fmod(d)
    if shifts.dtype == torch.float64:
        # D - epsilon can round to D in FP32. Subtract the nearest box
        # directly, without first adding D/2 to a small residual.
        half = 0.5 * d
        r = torch.where(r >= half, r - d, torch.where(r < -half, r + d, r))
    return r


def _split_shifts(
    data: torch.Tensor, shifts: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return the fixed kernel shifts or the differentiable phase offsets."""
    if shifts is None:
        return None, None
    d = data.shape[-2]
    if shifts.requires_grad:
        if shifts.device.type == data.device.type == "mps":
            # The native MPS phase grid already splits whole and fractional pixels.
            return None, shifts
        # Reduce the phase at a detached base point, including when a large
        # CPU offset is moved to a lower-precision device. The derivative is 1.
        z = shifts.detach()
        bounded = _shift_remainder(z, d) + (shifts - z)
        dtype = torch.float32 if data.device.type == "mps" else shifts.dtype
        return None, _move_metadata(bounded, data.device, dtype)
    if data.device.type != "cpu" and data.dtype == torch.complex64 and shifts.dtype == torch.float64:
        # Both directions need the same FP32 representative, even in FP64 sums.
        shifts = _move_metadata(_shift_remainder(shifts, d), data.device, torch.float32)
    return shifts, None


@torch.no_grad()
def _project_torch_ref(
    volume: torch.Tensor,
    rotations: torch.Tensor,
    r: int,
    *,
    shifts: torch.Tensor | None = None,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Exact SPEC §4.3 projector matching ``triton_project_v2`` in FP32 or FP64."""
    d, h = int(volume.shape[0]), int(volume.shape[2])
    m = int(rotations.shape[0])
    real_dtype = volume.real.dtype
    iy, ix, ky = _disk_independent_coords(d, r, volume.device)
    kx_f = ix.to(real_dtype)
    ky_f = ky.to(real_dtype)
    rot = rotations.to(device=volume.device, dtype=real_dtype)

    qx = rot[:, 0:1, 0] * kx_f[None, :] + rot[:, 0:1, 1] * ky_f[None, :]
    qy = rot[:, 1:2, 0] * kx_f[None, :] + rot[:, 1:2, 1] * ky_f[None, :]
    qz = rot[:, 2:3, 0] * kx_f[None, :] + rot[:, 2:3, 1] * ky_f[None, :]

    acc = volume.new_zeros((m, ix.numel()))
    if interpolation == "linear":
        neg = qx < 0.0
        qx = torch.where(neg, -qx, qx)
        qy = torch.where(neg, -qy, qy)
        qz = torch.where(neg, -qz, qz)
        bx, by, bz = qx.floor(), qy.floor(), qz.floor()
        tx, ty, tz = qx - bx, qy - by, qz - bz
        ix0, iy0, iz0 = bx.to(torch.long), by.to(torch.long), bz.to(torch.long)
        for ez in (0, 1):
            wz = tz if ez else (1.0 - tz)
            zz = (iz0 + ez) % d
            for ey in (0, 1):
                wzy = wz * (ty if ey else (1.0 - ty))
                yy = (iy0 + ey) % d
                for ex in (0, 1):
                    w = wzy * (tx if ex else (1.0 - tx))
                    xx = ix0 + ex
                    valid = (w > 0.0) & (xx <= d // 2)
                    val = volume[zz, yy, xx.clamp(0, h - 1)]
                    acc = acc + torch.where(valid, val * w, torch.zeros_like(val))
        acc = torch.where(neg, acc.conj(), acc)
    else:
        bx, by, bz = qx.floor(), qy.floor(), qz.floor()
        tx, ty, tz = qx - bx, qy - by, qz - bz
        ix0, iy0, iz0 = bx.to(torch.long), by.to(torch.long), bz.to(torch.long)
        wxs = _cubic_weights_1d(tx)
        wys = _cubic_weights_1d(ty)
        wzs = _cubic_weights_1d(tz)
        for iz_i, ez in enumerate((-1, 0, 1, 2)):
            wz = wzs[iz_i]
            cz = iz0 + ez
            for iy_i, ey in enumerate((-1, 0, 1, 2)):
                wzy = wz * wys[iy_i]
                cy = iy0 + ey
                for ix_i, ex in enumerate((-1, 0, 1, 2)):
                    w = wzy * wxs[ix_i]
                    cx = ix0 + ex
                    neg = cx < 0
                    xx = torch.where(neg, -cx, cx)
                    yy = torch.where(neg, -cy, cy) % d
                    zz = torch.where(neg, -cz, cz) % d
                    valid = (w != 0.0) & (xx <= d // 2)
                    val = volume[zz, yy, xx.clamp(0, h - 1)]
                    val = torch.where(neg, val.conj(), val)
                    acc = acc + torch.where(valid, val * w, torch.zeros_like(val))

    if shifts is not None:
        phase_f = _fixed_shift_angle(shifts, ky, ix, d, real_dtype)
        acc = acc * torch.complex(torch.cos(phase_f), -torch.sin(phase_f))

    dc = (ix == 0) & (ky == 0)
    if bool(dc.any()):
        acc[:, dc] = torch.complex(acc[:, dc].real, torch.zeros_like(acc[:, dc].real))

    out = volume.new_zeros((m, d, h))
    out[:, iy, ix] = acc
    pair = (ix == 0) & (ky > 0)
    if bool(pair.any()):
        out[:, (d - ky[pair]) % d, 0] = acc[:, pair].conj()
    return out


@torch.no_grad()
def _backproject_torch_ref(
    particles: torch.Tensor,
    rotations: torch.Tensor,
    r: int,
    *,
    shifts: torch.Tensor | None = None,
    interpolation: str = "linear",
    acc_dtype: torch.dtype | None = None,
    return_weights: bool = False,
    den_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact SPEC §4.4 adjoint matching ``triton_mstep_backproject_v2`` (linear + cubic)."""
    n, d, h = int(particles.shape[0]), int(particles.shape[1]), int(particles.shape[2])
    # Keep the same interpolation cells, sign decisions and weights as the
    # forward projector. acc_dtype affects only the scatter sums.
    real_dtype = particles.real.dtype
    sum_real = acc_dtype if acc_dtype is not None else real_dtype
    sum_complex = torch.complex128 if sum_real == torch.float64 else torch.complex64

    iy, ix, ky = _disk_independent_coords(d, r, particles.device)
    kx_f = ix.to(real_dtype)
    ky_f = ky.to(real_dtype)
    rot = rotations.to(device=particles.device, dtype=real_dtype)
    src = particles[:, iy, ix]
    src_den = None if not return_weights else (
        torch.ones((n, ix.numel()), dtype=real_dtype, device=particles.device)
        if den_weights is None
        else den_weights[:, iy, ix].to(real_dtype)
    )
    if shifts is not None:
        phase_f = _fixed_shift_angle(shifts, ky, ix, d, real_dtype)
        src = src * torch.complex(torch.cos(phase_f), torch.sin(phase_f))

    beta = torch.where((ix == 0) & (ky == 0), 1.0, 2.0).to(real_dtype)[None, :]
    qx = rot[:, 0:1, 0] * kx_f[None, :] + rot[:, 0:1, 1] * ky_f[None, :]
    qy = rot[:, 1:2, 0] * kx_f[None, :] + rot[:, 1:2, 1] * ky_f[None, :]
    qz = rot[:, 2:3, 0] * kx_f[None, :] + rot[:, 2:3, 1] * ky_f[None, :]

    g_num = torch.zeros(d * d * h, dtype=sum_complex, device=particles.device)
    g_den = torch.zeros(d * d * h, dtype=sum_real, device=particles.device) if return_weights else None

    def _scatter_corner(cx: torch.Tensor, cy: torch.Tensor, cz: torch.Tensor, a: torch.Tensor, y: torch.Tensor, active: torch.Tensor) -> None:
        flip = cx < 0
        xx = torch.where(flip, -cx, cx)
        yy = torch.where(flip, -cy, cy) % d
        zz = torch.where(flip, -cz, cz) % d
        yc = torch.where(flip, y.conj(), y)
        jy = (-yy) % d
        jz = (-zz) % d
        boundary = (xx == 0) | (xx == d // 2)
        self_conj = boundary & (yy == jy) & (zz == jz)
        ok = active & (xx < h)
        measure = beta * torch.where(self_conj, 1.0, 0.5)
        w_num = torch.where(ok, measure * a, torch.zeros_like(a))
        val = w_num * yc
        val = torch.where(self_conj, torch.complex(val.real, torch.zeros_like(val.real)), val).to(sum_complex)
        addr = ((zz * d + yy) * h + xx.clamp(0, h - 1)).reshape(-1)
        g_num.scatter_add_(0, addr, val.reshape(-1))
        if g_den is not None:
            w_den = torch.where(ok, measure * a.abs() * src_den, torch.zeros_like(a)).to(sum_real)
            g_den.scatter_add_(0, addr, w_den.reshape(-1))
        paired = ok & boundary & ~self_conj
        if bool(paired.any()):
            p_addr = ((jz * d + jy) * h + xx.clamp(0, h - 1)).reshape(-1)
            p_val = torch.where(paired, val.conj(), torch.zeros_like(val))
            g_num.scatter_add_(0, p_addr, p_val.reshape(-1))
            if g_den is not None:
                p_den = torch.where(paired, w_den, torch.zeros_like(w_den))
                g_den.scatter_add_(0, p_addr, p_den.reshape(-1))

    if interpolation == "linear":
        neg = qx < 0.0
        qx = torch.where(neg, -qx, qx)
        qy = torch.where(neg, -qy, qy)
        qz = torch.where(neg, -qz, qz)
        src_f = torch.where(neg, src.conj(), src)
        bx, by, bz = qx.floor(), qy.floor(), qz.floor()
        tx, ty, tz = qx - bx, qy - by, qz - bz
        ix0, iy0, iz0 = bx.to(torch.long), by.to(torch.long), bz.to(torch.long)
        for ez in (0, 1):
            wz = tz if ez else (1.0 - tz)
            for ey in (0, 1):
                wzy = wz * (ty if ey else (1.0 - ty))
                for ex in (0, 1):
                    a = wzy * (tx if ex else (1.0 - tx))
                    _scatter_corner(ix0 + ex, iy0 + ey, iz0 + ez, a, src_f, a > 0.0)
    else:
        bx, by, bz = qx.floor(), qy.floor(), qz.floor()
        tx, ty, tz = qx - bx, qy - by, qz - bz
        ix0, iy0, iz0 = bx.to(torch.long), by.to(torch.long), bz.to(torch.long)
        wxs = _cubic_weights_1d(tx)
        wys = _cubic_weights_1d(ty)
        wzs = _cubic_weights_1d(tz)
        for iz_i, ez in enumerate((-1, 0, 1, 2)):
            wz = wzs[iz_i]
            for iy_i, ey in enumerate((-1, 0, 1, 2)):
                wzy = wz * wys[iy_i]
                for ix_i, ex in enumerate((-1, 0, 1, 2)):
                    a = wzy * wxs[ix_i]
                    _scatter_corner(ix0 + ex, iy0 + ey, iz0 + ez, a, src, a != 0.0)

    num_out = hermitian_project_3d(g_num.reshape(d, d, h)).to(particles.dtype)
    den_out = g_den.reshape(d, d, h).to(real_dtype) if g_den is not None else None
    return num_out, den_out


def _check_metal_accumulation(t: torch.Tensor, acc_dtype: torch.dtype | None) -> None:
    if t.device.type == "mps" and acc_dtype == torch.float64:
        raise ValueError("Metal backprojection requires FP32 accumulation. Use CPU for FP64.")


def _metal_param(t: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    return None if t is None else _clean_contiguous(t.to(device=device, dtype=torch.float32))


def _gpu_project(
    volume: torch.Tensor,
    rotations: torch.Tensor,
    r: int,
    shifts: torch.Tensor | None,
    interpolation: str,
) -> torch.Tensor:
    if _HAS_TRITON and volume.device.type in ("cuda", "xpu") and volume.dtype == torch.complex64:
        from ._kernels_impl import triton_project_v2

        return triton_project_v2(
            _clean_contiguous(volume),
            _clean_contiguous(rotations.to(device=volume.device, dtype=torch.float32)),
            fourier_radius_cutoff=r,
            shifts=None if shifts is None else _clean_contiguous(shifts.to(device=volume.device, dtype=torch.float32)),
            interpolation=interpolation,
        )
    if volume.device.type == "mps" and volume.dtype == torch.complex64:
        from .metal import project

        return project(
            _clean_contiguous(volume),
            _metal_param(rotations, volume.device),
            fourier_radius_cutoff=r,
            shifts=_metal_param(shifts, volume.device),
            interpolation=interpolation,
        )
    return _project_torch_ref(volume, rotations, r, shifts=shifts, interpolation=interpolation)


def _gpu_backproject(
    particles: torch.Tensor,
    rotations: torch.Tensor,
    r: int,
    shifts: torch.Tensor | None,
    interpolation: str,
    acc_dtype: torch.dtype | None,
    return_weights: bool = False,
    *,
    ctf_params: torch.Tensor | None = None,
    particle_weights: torch.Tensor | None = None,
    den_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if _HAS_TRITON and particles.device.type in ("cuda", "xpu") and particles.dtype == torch.complex64:
        def param(t: torch.Tensor) -> torch.Tensor:
            return _clean_contiguous(t.to(device=particles.device, dtype=torch.float32))

        if acc_dtype == torch.float64:
            if interpolation == "cubic" or particles.device.type == "xpu":
                # The factorized FP64 accumulator below requires CUDA/HIP.
                # Keep XPU FP64 accumulation on the input device via PyTorch.
                return _backproject_torch_ref(
                    particles,
                    rotations,
                    r,
                    shifts=shifts,
                    interpolation=interpolation,
                    acc_dtype=torch.float64,
                    return_weights=return_weights,
                    den_weights=den_weights,
                )
            from ._mstep import global_mstep
            from ._refinement_accum import InVRAMAccumulator

            n, d, h = particles.shape
            with torch.cuda.device(particles.device):
                acc = InVRAMAccumulator(d, device=particles.device, mode="fp64")
                ct = (
                    particles.real.new_tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, math.pi]])
                    .repeat(n, 1)
                    .contiguous()
                    if ctf_params is None
                    else param(ctf_params)
                )
                s = (
                    particles.real.new_zeros((n, 2))
                    if shifts is None
                    else param(shifts)
                )
                post = (
                    particles.real.new_ones((n, 1))
                    if particle_weights is None
                    else param(particle_weights)[:, None]
                )
                prec = particles.real.new_ones((d * h,))
                global_mstep(
                    acc,
                    _clean_contiguous(particles),
                    ct,
                    param(rotations)[:, None],
                    _clean_contiguous(s[:, None]),
                    post,
                    prec,
                    r,
                    method="factorized",
                )
                num64, den64 = acc.finalize_fp64()
            return num64.to(torch.complex64), (den64.to(torch.float32) if return_weights else None)
        from ._kernels_impl import triton_mstep_backproject_v2

        num, den = triton_mstep_backproject_v2(
            _clean_contiguous(particles),
            param(rotations),
            ctf_params=None if ctf_params is None else param(ctf_params),
            particle_weights=None if particle_weights is None else param(particle_weights),
            fourier_radius_cutoff=r,
            shifts=None if shifts is None else param(shifts),
            interpolation=interpolation,
        )
        return num, (den if return_weights else None)
    if particles.device.type == "mps" and particles.dtype == torch.complex64:
        from .metal import mstep_backproject

        num, den = mstep_backproject(
            _clean_contiguous(particles),
            _metal_param(rotations, particles.device),
            ctf_params=_metal_param(ctf_params, particles.device),
            particle_weights=_metal_param(particle_weights, particles.device),
            fourier_radius_cutoff=r,
            shifts=_metal_param(shifts, particles.device),
            interpolation=interpolation,
        )
        return num, (den if return_weights else None)
    return _backproject_torch_ref(
        particles,
        rotations,
        r,
        shifts=shifts,
        interpolation=interpolation,
        acc_dtype=acc_dtype,
        return_weights=return_weights,
        den_weights=den_weights,
    )


# ---------------------------------------------------------------------------
# 1. Core autograd.Functions: project_3d_to_2d & backproject_2d_to_3d
# ---------------------------------------------------------------------------

class _FourierProjectFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        volume: torch.Tensor,
        rotations: torch.Tensor,
        shifts: torch.Tensor | None,
        radius: int,
        interpolation: str,
        acc_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        vol_h = hermitian_project_3d(volume)
        ctx.save_for_backward(rotations, shifts if shifts is not None else torch.empty(0, device=volume.device))
        ctx.has_shifts = shifts is not None
        ctx.radius = radius
        ctx.interpolation = interpolation
        ctx.acc_dtype = acc_dtype
        return _gpu_project(vol_h, rotations, radius, shifts, interpolation)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        rotations, shifts_saved = ctx.saved_tensors
        shifts = shifts_saved if ctx.has_shifts else None
        d = int(grad_output.shape[-2])
        m = parseval_multiplicity(d, device=grad_output.device, dtype=grad_output.real.dtype)
        # Convert PyTorch Euclidean Wirtinger gradient -> Parseval H_2 dual -> H_3 -> Euclidean.
        y_dual = hermitian_project_2d(grad_output / m)
        g_vol, _ = _gpu_backproject(
            y_dual,
            rotations,
            ctx.radius,
            shifts,
            ctx.interpolation,
            ctx.acc_dtype,
            return_weights=False,
        )
        grad_volume = g_vol * m
        return grad_volume, None, None, None, None, None


class _FourierBackprojectFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        particles: torch.Tensor,
        rotations: torch.Tensor,
        shifts: torch.Tensor | None,
        radius: int,
        interpolation: str,
        acc_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        part_h = hermitian_project_2d(particles)
        ctx.save_for_backward(rotations, shifts if shifts is not None else torch.empty(0, device=particles.device))
        ctx.has_shifts = shifts is not None
        ctx.radius = radius
        ctx.interpolation = interpolation
        num, _ = _gpu_backproject(
            part_h, rotations, radius, shifts, interpolation, acc_dtype, return_weights=False
        )
        return num

    @staticmethod
    def backward(ctx, grad_num: torch.Tensor):
        rotations, shifts_saved = ctx.saved_tensors
        shifts = shifts_saved if ctx.has_shifts else None
        d = int(grad_num.shape[0])
        m = parseval_multiplicity(d, device=grad_num.device, dtype=grad_num.real.dtype)
        v_dual = hermitian_project_3d(grad_num / m)
        g_part = _gpu_project(v_dual, rotations, ctx.radius, shifts, ctx.interpolation)
        grad_particles = g_part * m
        return grad_particles, None, None, None, None, None


def project_3d_to_2d(
    volume: torch.Tensor,
    rotations: torch.Tensor,
    *,
    shifts: torch.Tensor | None = None,
    ctf_params: torch.Tensor | None = None,
    fourier_radius_cutoff: int | float | None = None,
    interpolation: Literal["linear", "cubic"] = "linear",
    acc_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Differentiable 3D->2D Fourier central-slice projection ``P(V)``.

    Gradients flow into ``volume`` through the adjoint backprojector, as well as
    ``shifts`` and ``ctf_params`` when they require gradients. Metal uses FP32
    accumulation for complex64 inputs.
    """
    if volume.ndim != 3 or not volume.is_complex():
        raise ValueError("volume must be a 3D complex rFFT half-volume [D, D, D//2+1]")
    d = int(volume.shape[0])
    _check_metal_accumulation(volume, acc_dtype)
    r = _validate_radius(d, fourier_radius_cutoff, interpolation)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or rotations.shape[0] < 1:
        raise ValueError("rotations must have shape [M, 3, 3]")
    if rotations.requires_grad:
        raise NotImplementedError(
            "Differentiation with respect to 3D rotations is not enabled in v0.2.3; "
            "detach rotations or optimize shifts/ctf_params/volume."
        )
    if shifts is not None and shifts.shape != (rotations.shape[0], 2):
        raise ValueError(f"shifts must have shape {(rotations.shape[0], 2)}")
    if ctf_params is not None and ctf_params.shape != (rotations.shape[0], 9):
        raise ValueError(f"ctf_params must have shape {(rotations.shape[0], 9)}")

    fixed_shifts, diff_shifts = _split_shifts(volume, shifts)
    slices = _FourierProjectFn.apply(
        volume,
        rotations,
        fixed_shifts,
        r,
        interpolation,
        acc_dtype,
    )
    if diff_shifts is not None:
        slices = slices * _shift_phase_grid(d, diff_shifts, sign=-1.0, real_dtype=volume.real.dtype)
    if ctf_params is not None:
        ctf_params = _move_metadata(ctf_params, volume.device, volume.real.dtype)
        slices = slices * _ctf_grid_2d(ctf_params, d, r, real_dtype=volume.real.dtype)
    return slices


def backproject_2d_to_3d(
    particles: torch.Tensor,
    rotations: torch.Tensor,
    *,
    ctf_params: torch.Tensor | None = None,
    particle_weights: torch.Tensor | None = None,
    shifts: torch.Tensor | None = None,
    fourier_radius_cutoff: int | float | None = None,
    interpolation: Literal["linear", "cubic"] = "linear",
    acc_dtype: torch.dtype | None = None,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 2D->3D Fourier adjoint backprojection ``P*(w * C * Y)``.

    Supports arbitrary signed ``particle_weights`` (e.g. 3DVA latent coordinates) when
    ``return_weights=False``, and exact autograd into ``particles``, ``particle_weights``,
    ``ctf_params``, and ``shifts``.
    """
    if particles.ndim != 3 or not particles.is_complex():
        raise ValueError("particles must be a 3D complex tensor [N, D, D//2+1]")
    n, d, _ = particles.shape
    _check_metal_accumulation(particles, acc_dtype)
    r = _validate_radius(d, fourier_radius_cutoff, interpolation)
    if rotations.shape != (n, 3, 3):
        raise ValueError(f"rotations must have shape {(n, 3, 3)}")
    if rotations.requires_grad:
        raise NotImplementedError("Differentiation with respect to 3D rotations is not enabled in v0.2.3")
    if shifts is not None and shifts.shape != (n, 2):
        raise ValueError(f"shifts must have shape {(n, 2)}")
    if ctf_params is not None and ctf_params.shape != (n, 9):
        raise ValueError(f"ctf_params must have shape {(n, 9)}")
    if particle_weights is not None and particle_weights.shape != (n,):
        raise ValueError(f"particle_weights must have shape {(n,)}")

    real_dtype = particles.real.dtype
    weighted = particles
    ctf_grid = None
    if ctf_params is not None:
        ctf_params = _move_metadata(ctf_params, particles.device, real_dtype)
        ctf_grid = _ctf_grid_2d(ctf_params, d, r, real_dtype=real_dtype)
        weighted = weighted * ctf_grid
    if particle_weights is not None:
        particle_weights = _move_metadata(particle_weights, particles.device, real_dtype)
        weighted = weighted * particle_weights[:, None, None]

    fixed_shifts, diff_shifts = _split_shifts(particles, shifts)
    if diff_shifts is not None:
        weighted = weighted * _shift_phase_grid(d, diff_shifts, sign=+1.0, real_dtype=real_dtype)

    num = _FourierBackprojectFn.apply(
        weighted,
        rotations,
        fixed_shifts,
        r,
        interpolation,
        acc_dtype,
    )
    if not return_weights:
        return num

    with torch.no_grad():
        if particle_weights is not None and bool((particle_weights < 0).any()):
            raise ValueError("return_weights=True requires nonnegative particle_weights")
        den_w = particles.real.new_ones(particles.shape)
        if ctf_grid is not None:
            den_w = den_w * ctf_grid.detach().square()
        if particle_weights is not None:
            den_w = den_w * particle_weights.detach()[:, None, None]
        _, den = _gpu_backproject(
            particles.detach(),
            rotations.detach(),
            r,
            None,
            interpolation,
            acc_dtype,
            return_weights=True,
            ctf_params=None if ctf_params is None else ctf_params.detach(),
            particle_weights=None if particle_weights is None else particle_weights.detach(),
            den_weights=den_w,
        )
    return num, den


# ---------------------------------------------------------------------------
# 2. Differentiable Rank-5 Annular Micelle Deflation (Pi_n = I - Q_n Q_n^T)
# ---------------------------------------------------------------------------

def build_micelle_basis(
    deflator: AnnularMicelleDeflator,
    ctf_batch: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    sqrt_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build detached orthonormal Friedel-real micelle bases ``(Q_re, Q_im, ctf_mic)``.

    Pass ``sqrt_weights`` (1D ``[K]``/``[K_mic]`` or 2D ``[B, K]``/``[B, K_mic]``)
    whenever the residual whitening precision differs from the static ``w_al`` used to
    instantiate ``deflator`` so the orthonormal basis spans ``col(W^(1/2) U)`` under the
    shared MGS rank contract (exact ``H_inf`` within the retained effective subspace).
    """
    target_dtype = ctf_batch.dtype if dtype is None else dtype
    return deflator.build_batch_basis(ctf_batch.detach(), sqrt_weights=sqrt_weights, dtype=target_dtype)


def micelle_deflate_residual(
    whitened_residual: torch.Tensor,
    deflator: AnnularMicelleDeflator,
    ctf_batch: torch.Tensor,
    *,
    basis: tuple[torch.Tensor, torch.Tensor] | None = None,
    sqrt_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply differentiable orthogonal micelle deflation ``Pi_n z = z - Q_n (Q_n^T z)``.

    ``whitened_residual`` has shape ``[B, K]`` (complex, already multiplied by ``sqrt(w)``)
    aligned with the frequency coordinates used to construct ``deflator``. Pass
    ``sqrt_weights`` (1D ``[K]``/``[K_mic]`` or 2D ``[B, K]``/``[B, K_mic]``) if
    ``whitened_residual`` was whitened with weights different from ``deflator.scale_mic``.
    A precomputed ``basis`` must match ``whitened_residual.real.dtype`` and is validated
    against the reference basis built at that target precision. When shells reach Nyquist
    on even boxes, self-conjugate bins always remain real; non-self-conjugate ``kx=D/2``
    conjugate pairing is preserved whenever the effective scalar ``ctf * sqrt_w`` is
    conjugate-symmetric on ``kx=D/2``.
    """
    if whitened_residual.ndim != 2 or not whitened_residual.is_complex():
        raise ValueError("whitened_residual must be a complex [B, K] tensor")
    if not deflator.active:
        return whitened_residual
    dev = whitened_residual.device
    real_dtype = whitened_residual.real.dtype
    if basis is None:
        q_re, q_im, _ = build_micelle_basis(
            deflator, ctf_batch.to(dev), dtype=real_dtype, sqrt_weights=sqrt_weights
        )
    else:
        if not (isinstance(basis, (tuple, list)) and len(basis) == 2):
            raise ValueError("basis must be a (Q_re, Q_im) tuple")
        raw_re, raw_im = basis[0], basis[1]
        if raw_re.dtype != real_dtype or raw_im.dtype != real_dtype:
            raise ValueError(
                f"Precomputed micelle basis dtype {(raw_re.dtype, raw_im.dtype)} must match "
                f"whitened_residual real dtype {real_dtype}; rebuild via "
                f"build_micelle_basis(deflator, ctf_batch, dtype={real_dtype}, sqrt_weights=sqrt_weights)."
            )
        deflator.validate_precomputed_basis(
            raw_re, raw_im, ctf_batch, sqrt_weights=sqrt_weights, ref_dtype=real_dtype
        )
        q_re = raw_re.detach().to(device=dev, dtype=real_dtype)
        q_im = raw_im.detach().to(device=dev, dtype=real_dtype)

    mic_idx = deflator.mic_idx.to(dev)
    z_mic = whitened_residual.index_select(1, mic_idx)
    proj_re = torch.bmm(q_re, torch.bmm(q_re.transpose(1, 2), z_mic.real.unsqueeze(-1))).squeeze(-1)
    proj_im = torch.bmm(q_im, torch.bmm(q_im.transpose(1, 2), z_mic.imag.unsqueeze(-1))).squeeze(-1)
    delta = torch.complex(proj_re, proj_im)
    return whitened_residual.index_add(1, mic_idx, -delta)


def micelle_deflated_loss(
    pred_compact: torch.Tensor,
    obs_compact: torch.Tensor,
    sqrt_weights: torch.Tensor,
    deflator: AnnularMicelleDeflator,
    ctf_batch: torch.Tensor,
    *,
    basis: tuple[torch.Tensor, torch.Tensor] | None = None,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Differentiable micelle-invariant quadratic loss ``||Pi_n W^(1/2) (pred - obs)||_2^2``.

    Accepts full-disk ``sqrt_weights`` of shape ``[K]`` or ``[B, K]`` only (rejecting
    annulus-only ``[K_mic]``/``[B, K_mic]`` when ``K_mic < K``) and ensures the deflation
    subspace ``col(W^(1/2) U)`` matches ``sqrt_weights`` under the target-dtype MGS
    numerical rank contract (exact ``H_inf`` within the retained effective subspace).
    """
    if sqrt_weights.ndim == 1:
        if sqrt_weights.shape[0] != pred_compact.shape[1]:
            raise ValueError(
                f"1D sqrt_weights length {sqrt_weights.shape[0]} != residual width {pred_compact.shape[1]}"
            )
        sw = sqrt_weights.to(device=pred_compact.device, dtype=pred_compact.real.dtype)[None, :]
    elif sqrt_weights.ndim == 2:
        if tuple(sqrt_weights.shape) != tuple(pred_compact.shape):
            raise ValueError(
                f"2D sqrt_weights shape {tuple(sqrt_weights.shape)} != residual shape {tuple(pred_compact.shape)}"
            )
        sw = sqrt_weights.to(device=pred_compact.device, dtype=pred_compact.real.dtype)
    else:
        raise ValueError(f"sqrt_weights must be 1D [K] or 2D [B, K], got shape {tuple(sqrt_weights.shape)}")
    if not bool(torch.isfinite(sw).all()) or bool((sw < 0).any()):
        raise ValueError("sqrt_weights must be finite and nonnegative")
    z = (pred_compact - obs_compact) * sw
    z_def = micelle_deflate_residual(
        z, deflator, ctf_batch, basis=basis, sqrt_weights=sqrt_weights
    )
    per_particle = z_def.real.square().sum(dim=-1) + z_def.imag.square().sum(dim=-1)
    if reduction == "none":
        return per_particle
    if reduction == "sum":
        return per_particle.sum()
    if reduction == "mean":
        return per_particle.mean()
    raise ValueError(f"Unsupported reduction {reduction!r}")


# ---------------------------------------------------------------------------
# 3. Differentiable exact self-adjoint cubic point-group symmetrization
# ---------------------------------------------------------------------------

class _SymmetrizeCubicFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, volume: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        if not is_exact_cubic_lattice_group(group):
            raise ValueError("symmetrize_cubic requires an exact cubic lattice subgroup (C1, C2, C4, D2, D4, T_cubic, O)")
        vol_h = hermitian_project_3d(volume)
        ctx.save_for_backward(group)
        zero_den = torch.zeros(vol_h.shape, dtype=torch.float64, device=vol_h.device)
        sym64, _ = symmetrize_halfspace_cubic_exact(vol_h.to(torch.complex128), zero_den, group, average=True)
        return sym64.to(volume.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (group,) = ctx.saved_tensors
        d = int(grad_output.shape[0])
        m = parseval_multiplicity(d, device=grad_output.device, dtype=torch.float64)
        # S_G is self-adjoint in Parseval <., .>_{R,3}; convert Euclidean <-> Parseval across m_3.
        g_dual = hermitian_project_3d(grad_output.to(torch.complex128) / m)
        zero_den = torch.zeros(g_dual.shape, dtype=torch.float64, device=g_dual.device)
        sym_grad64, _ = symmetrize_halfspace_cubic_exact(g_dual, zero_den, group, average=True)
        grad_volume = (sym_grad64 * m).to(grad_output.dtype)
        return grad_volume, None


def symmetrize_cubic(volume: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """Differentiable interpolation-free cubic point-group symmetrization ``S_G(V)``."""
    return _SymmetrizeCubicFn.apply(volume, group)


__all__ = [
    "ShiftProposalCNN",
    "backproject_2d_to_3d",
    "build_micelle_basis",
    "evaluate_ctf",
    "hermitian_project_2d",
    "hermitian_project_3d",
    "micelle_deflate_residual",
    "micelle_deflated_loss",
    "parseval_multiplicity",
    "parseval_real_inner_2d",
    "parseval_real_inner_3d",
    "project_3d_to_2d",
    "symmetrize_cubic",
]
