"""Portable CPU reference Cryo-EM E/M, local-cone, and 1D defocus operators."""
from __future__ import annotations

import math

import torch


def _cpu_coordinates(D, radius, interpolation="linear"):
    if interpolation != "linear":
        raise NotImplementedError("CPU reference currently supports linear interpolation")
    radius = D // 2 - 1 if radius is None else radius
    if D < 4 or D % 2 or not math.isfinite(float(radius)) or int(radius) != radius or not 0 <= radius <= D // 2 - 1:
        raise ValueError("CPU Fourier grids require even D >= 4 and integer radius in [0,D/2-1]")
    r = int(radius)
    entries = [(x, y if y < D // 2 else y - D) for y in range(D) for x in range(r + 1)
               if x * x + (y if y < D // 2 else y - D) ** 2 <= r * r
               and (x > 0 or (y if y < D // 2 else y - D) >= 0)]
    return torch.tensor(entries, dtype=torch.long)


def _cpu_ctf(params, coords, D):
    """Match the core FP32 CTF coefficient preprocessing and evaluation order."""
    p = params.float()
    du, dv, alpha, lam, cs, wa, px, bfac, phi = (p[:, j:j + 1] for j in range(9))
    dm, da = 0.5 * (du + dv), 0.5 * (du - dv)
    scale2 = (1.0 / (D * px)).square()
    ca, sa = torch.cos(2.0 * alpha), torch.sin(2.0 * alpha)
    axx = ((math.pi * lam) * scale2) * (dm + da * ca)
    axy = (((2.0 * math.pi) * lam) * scale2) * da * sa
    ayy = ((math.pi * lam) * scale2) * (dm - da * ca)
    a4 = ((0.5 * math.pi) * cs) * ((lam * lam) * lam) * (scale2 * scale2)
    b2 = (0.25 * bfac) * scale2
    x, y = coords[:, 0].float()[None], coords[:, 1].float()[None]
    u = x * x + y * y
    chi = axx * (x * x) + axy * (x * y) + ayy * (y * y) - a4 * (u * u) + phi
    return -torch.exp(-b2 * u) * ((1.0 - wa * wa).clamp_min(0).sqrt() * chi.sin() + wa * chi.cos())


def _cpu_phase(coords, shifts, D):
    sr, sc = torch.fmod(shifts[:, 0:1], float(D)).double(), torch.fmod(shifts[:, 1:2], float(D)).double()
    dot = coords[:, 1].double()[None] * sr + coords[:, 0].double()[None] * sc
    phi = (torch.fmod(dot, float(D)) * (2.0 * math.pi / D)).float()
    return torch.complex(phi.cos(), phi.sin())


def _cpu_project(volume, rotations, coords):
    D, H = volume.shape[0], volume.shape[-1]
    k = coords.to(dtype=rotations.dtype)
    q = rotations[:, None, :, 0] * k[None, :, 0, None] + rotations[:, None, :, 1] * k[None, :, 1, None]
    negative = q[..., 0] < 0
    q = torch.where(negative[..., None], -q, q)
    base = q.floor().long()
    frac = q - base
    out = torch.zeros(q.shape[:-1], dtype=volume.dtype, device=volume.device)
    for ez in (0, 1):
        for ey in (0, 1):
            for ex in (0, 1):
                x, y, z = base[..., 0] + ex, (base[..., 1] + ey) % D, (base[..., 2] + ez) % D
                w = (frac[..., 2] if ez else 1 - frac[..., 2]) * (frac[..., 1] if ey else 1 - frac[..., 1])
                w = w * (frac[..., 0] if ex else 1 - frac[..., 0])
                out = out + volume[z, y, x.clamp(0, H - 1)] * (w * ((x >= 0) & (x < H)))
    out = torch.where(negative, out.conj(), out)
    return torch.where((coords.square().sum(-1) == 0)[None], out.real.to(out.dtype), out)


def _cpu_estep(volume, particles, rotations, ctf_params=None, *, fourier_radius_cutoff=None,
               shifts=None, interpolation="linear"):
    D = int(volume.shape[0])
    coords = _cpu_coordinates(D, fourier_radius_cutoff, interpolation)
    obs = particles[:, coords[:, 1] % D, coords[:, 0]]
    if shifts is not None:
        obs = obs * _cpu_phase(coords, shifts, D)
    ctf = torch.ones_like(obs.real) if ctf_params is None else _cpu_ctf(ctf_params, coords, D)
    projected = _cpu_project(volume, rotations, coords)
    beta = torch.where(coords.square().sum(-1) == 0, 1.0, 2.0)
    # Bound reference temporary memory independently of M, as the native adapter does.
    out = torch.empty((particles.shape[0], rotations.shape[0]), dtype=obs.real.dtype)
    for j in range(rotations.shape[0]):
        residual = ctf * projected[j][None] - obs
        out[:, j] = ((residual.real.square() + residual.imag.square()) * beta).sum(-1)
    return out


def _cpu_backproject(particles, rotations, ctf_params=None, *, particle_weights=None,
                     fourier_radius_cutoff=None, shifts=None, interpolation="linear"):
    D, H = int(particles.shape[1]), int(particles.shape[2])
    coords = _cpu_coordinates(D, fourier_radius_cutoff, interpolation)
    y = particles[:, coords[:, 1] % D, coords[:, 0]]
    if shifts is not None:
        y = y * _cpu_phase(coords, shifts, D)
    C = torch.ones_like(y.real) if ctf_params is None else _cpu_ctf(ctf_params, coords, D)
    eta = torch.ones((len(particles), 1), dtype=y.real.dtype) if particle_weights is None else particle_weights[:, None]
    k = coords.to(dtype=rotations.dtype)
    q = rotations[:, None, :, 0] * k[None, :, 0, None] + rotations[:, None, :, 1] * k[None, :, 1, None]
    flip = q[..., 0] < 0
    q = torch.where(flip[..., None], -q, q)
    b, t = q.floor().long(), q - q.floor()
    source = (y * C) * eta
    source = torch.where(flip, source.conj(), source)
    coverage = (C * C) * eta
    beta = torch.where(coords.square().sum(-1) == 0, 1.0, 2.0)[None]
    num = torch.zeros(D * D * H, dtype=particles.dtype)
    den = torch.zeros(D * D * H, dtype=particles.real.dtype)
    for ez in (0, 1):
        for ey in (0, 1):
            for ex in (0, 1):
                x, y, z = b[..., 0] + ex, (b[..., 1] + ey) % D, (b[..., 2] + ez) % D
                a = (t[..., 2] if ez else 1 - t[..., 2]) * (t[..., 1] if ey else 1 - t[..., 1])
                a = a * (t[..., 0] if ex else 1 - t[..., 0])
                boundary = (x == 0) | (x == D // 2)
                self_conjugate = boundary & (y == (-y) % D) & (z == (-z) % D)
                valid = (x >= 0) & (x < H)
                w = beta * a * torch.where(self_conjugate, 1.0, 0.5) * valid
                index = ((z * D + y) * H + x.clamp(0, H - 1)).flatten()
                value = w * source
                value = torch.where(self_conjugate, value.real.to(value.dtype), value)
                num.scatter_add_(0, index, value.flatten())
                den.scatter_add_(0, index, (w * coverage).flatten())
                paired = boundary & ~self_conjugate
                partner = (((-z) % D * D + (-y) % D) * H + x.clamp(0, H - 1)).flatten()
                num.scatter_add_(0, partner, (value.conj() * paired).flatten())
                den.scatter_add_(0, partner, (w * coverage * paired).flatten())
    num, den = num.reshape(D, D, H), den.reshape(D, D, H)
    j = (-torch.arange(D)) % D
    for col in (0, D // 2):
        a, b = num[:, :, col].clone(), den[:, :, col].clone()
        num[:, :, col] = 0.5 * (a + a[j[:, None], j[None]].conj())
        den[:, :, col] = 0.5 * (b + b[j[:, None], j[None]])
    return num, den


def _cpu_local_cone(volume, y_compact, r_base, shifts_base, ctf_params_d0, q_cone,
                    shift_Offsets_d0, kx, ky, w_k, d0=360):
    coords = torch.stack((kx, ky), dim=-1).long()
    ctf = _cpu_ctf(ctf_params_d0, coords, d0)
    y = y_compact if y_compact.is_complex() else torch.view_as_complex(y_compact.contiguous())
    out = torch.empty((len(y), len(q_cone), len(shift_Offsets_d0)), dtype=torch.float32)
    for n in range(len(y)):
        rotations = (r_base[n][None, :, :, None] * q_cone[:, None, :, :]).sum(2)
        pred = _cpu_project(volume, rotations, coords) * ctf[n][None]
        for j, delta in enumerate(shift_Offsets_d0):
            obs = y[n][None] * _cpu_phase(coords, shifts_base[n:n + 1] + delta[None], d0)
            out[n, :, j] = ((pred - obs).abs().square() * w_k).sum(-1)
    return out


def _cpu_refine_defocus(volume, y_compact, r_curr, shifts_curr, ctf_params_d0,
                        delta_df_A, kx, ky, w_k, d0=360, chunk_size=64):
    coords = torch.stack((kx, ky), dim=-1).long()
    y = y_compact if y_compact.is_complex() else torch.view_as_complex(y_compact.contiguous())
    obs = y * _cpu_phase(coords, shifts_curr, d0)
    projected = _cpu_project(volume, r_curr, coords)
    out = torch.empty((len(y), len(delta_df_A)), dtype=torch.float32)
    for j, delta in enumerate(delta_df_A):
        cp = ctf_params_d0.clone()
        cp[:, :2] += delta
        pred = projected * _cpu_ctf(cp, coords, d0)
        out[:, j] = ((pred - obs).abs().square() * w_k).sum(-1)
    return out

