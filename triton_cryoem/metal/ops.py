"""Metal implementations of half-spectrum Fourier operators, forward only."""

import math
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _lib():
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError("An Apple GPU and PyTorch with torch.mps.compile_shader are required")
    return torch.mps.compile_shader(Path(__file__).with_name("operators.metal").read_text())


def _check(t, name, shape, dtype=torch.float32):
    if not isinstance(t, torch.Tensor) or t.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if t.device.type != "mps" or not t.is_contiguous() or t.is_conj() or t.is_neg():
        raise ValueError(f"{name} must be contiguous on MPS with resolved view bits")
    if t.ndim != len(shape) or any(
        not a or b is not None and a != b for a, b in zip(t.shape, shape)
    ):
        raise ValueError(f"expected {name} shape {shape}, got {tuple(t.shape)}")
    if t.numel() > 0x7FFFFFFF:
        raise ValueError(f"{name} exceeds the kernel index range")


def _geometry(t, rotations, radius, interpolation, volume):
    if interpolation not in ("linear", "cubic"):
        raise ValueError("expected linear or cubic interpolation")
    _check(t, "volume" if volume else "particles", (None, None, None), torch.complex64)
    n, d, h = t.shape
    if d < 4 or d % 2 or h != d // 2 + 1 or (volume and n != d):
        raise ValueError("expected even D >= 4, H = D//2+1 and a cubic volume")
    _check(rotations, "rotations", (None if volume else n, 3, 3))
    if max(d, n, len(rotations)) * d * h > 0x7FFFFFFF:
        raise ValueError("output exceeds the kernel index range")
    limit = d // 2 - (2 if interpolation == "cubic" else 1)
    if d == 4 and interpolation == "cubic":
        raise ValueError("cubic requires D >= 6")
    if radius is None:
        radius = limit
    if type(radius) not in (int, float):
        raise TypeError("radius must be a Python int or float")
    if not (0 <= radius <= limit and int(radius) == radius):
        raise ValueError("invalid Fourier radius")
    return d, _grid(d, int(radius))


@lru_cache(maxsize=12)
def _grid(d, r):
    h = d // 2 + 1
    # One representative per Friedel pair. Keep x adjacent in memory.
    entries = [
        (x, y, (y % d) * h + x, (d - y) * h if x == 0 and y > 0 else -1)
        for y in range(-r, r + 1)
        for x in range(int(y < 0), math.isqrt(r * r - y * y) + 1)
    ]
    return torch.tensor(entries, dtype=torch.int32, device="mps")


def _params(t, name, shape):
    _check(t, name, shape)
    t = t.cpu()
    if not torch.isfinite(t).all():
        raise ValueError(f"{name} must be finite")
    return t


def _coefficients(ctf, n, d):
    # Only the N x 9 parameters visit the host. Match the CPU FP32 algebra
    # exactly before the parallel evaluation over all independent frequencies.
    du, dv, alpha, lam, cs, wa, px, b, phase = _params(ctf, "ctf_params", (n, 9)).unbind(1)
    if ((lam <= 0) | (cs < 0) | (wa < 0) | (wa > 1) | (px <= 0) | (b < 0)).any():
        raise ValueError("invalid CTF parameters")
    scale = (1.0 / (d * px)).square()
    dm, da = 0.5 * (du + dv), 0.5 * (du - dv)
    ast = da * torch.cos(2 * alpha)
    coeff = torch.stack(
        (
            math.pi * lam * scale * (dm + ast),
            2 * math.pi * lam * scale * da * torch.sin(2 * alpha),
            math.pi * lam * scale * (dm - ast),
            0.5 * math.pi * cs * (lam * lam * lam) * (scale * scale),
            0.25 * b * scale,
            phase,
            (1 - wa * wa).sqrt(),
            wa,
        ),
        dim=1,
    )
    u = (d // 2 - 1) ** 2
    bound = coeff[:, :3].abs().sum(1) * u + coeff[:, 3].abs() * (u * u) + phase.abs()
    if not torch.isfinite(coeff).all() or not torch.isfinite(bound).all():
        raise ValueError("overflow in CTF coefficients")
    return coeff.to("mps")


def _shift(shifts, n, d, dummy):
    if shifts is None:
        return dummy
    return _params(shifts, "shifts", (n, 2)).fmod(d).to("mps")


def _inputs(p, ctf, shifts, weights):
    n, d, _ = p.shape
    dummy = torch.view_as_real(p)
    coeff = _coefficients(ctf, n, d) if ctf is not None else dummy
    shift = _shift(shifts, n, d, dummy)
    if weights is not None and (_params(weights, "particle_weights", (n,)) < 0).any():
        raise ValueError("negative particle weight")
    flags = int(ctf is not None) + 2 * (shifts is not None) + 4 * (weights is not None)
    return coeff, shift, flags


def _project(v, r, grid, shifts, compact, interpolation="linear"):
    d, m, k = v.shape[0], len(r), len(grid)
    shift = _shift(shifts, m, d, r)
    out = (
        torch.empty((m, k), dtype=v.dtype, device=v.device)
        if compact
        else torch.zeros((m, d, d // 2 + 1), dtype=v.dtype, device=v.device)
    )
    _lib().project_slice(
        torch.view_as_real(v),
        r,
        grid,
        shift,
        torch.view_as_real(out),
        d,
        k,
        int(compact) | (2 if interpolation == "cubic" else 0),
        int(shifts is not None),
        threads=m * k,
    )
    return out


@torch.no_grad()
def project(volume, rotations, *, fourier_radius_cutoff=None, shifts=None, interpolation="linear"):
    """Return [M,D,H] Fourier slices, optionally shifted by (row, column) pixels."""
    _, grid = _geometry(volume, rotations, fourier_radius_cutoff, interpolation, True)
    return _project(volume, rotations, grid, shifts, False, interpolation)


def _choose(n, m, k):
    tile = (4, 8) if m >= 8 and n >= 4 else (2, 4)
    groups = math.ceil(n / tile[0]) * math.ceil(m / tile[1])
    splits = min(16, max(1, k // 256), math.ceil(1024 / groups))
    return tile, splits


@torch.no_grad()
def estep_pose_search(
    volume,
    particles,
    rotations,
    ctf_params=None,
    *,
    fourier_radius_cutoff=None,
    shifts=None,
    interpolation="linear",
    tile=None,
    splits=None,
):
    """Return [N,M] full weighted squared distances. Optional tile/splits are for tuning."""
    d, grid = _geometry(volume, rotations, fourier_radius_cutoff, interpolation, True)
    _check(particles, "particles", (None, d, d // 2 + 1), torch.complex64)
    n, m, k = len(particles), len(rotations), len(grid)
    auto_tile, auto_splits = _choose(n, m, k)
    a, b = auto_tile if tile is None else tile
    splits = auto_splits if splits is None else splits
    if (
        type(a) is not int
        or type(b) is not int
        or (a, b) not in ((1, 1), (2, 4), (4, 4), (4, 8), (8, 8))
        or type(splits) is not int
        or not 1 <= splits <= 32
    ):
        raise ValueError("unsupported SIMD tile or split count")
    if (
        n * m * splits > 0x7FFFFFFF
        or math.ceil(n / a) * math.ceil(m / b) * splits * 32 > 0xFFFFFFFF
    ):
        raise ValueError("score matrix too large")
    coeff, shift, flags = _inputs(particles, ctf_params, shifts, None)
    s = _project(volume, rotations, grid, None, True, interpolation)
    f = torch.empty((n, k, 4), device=volume.device, dtype=torch.float32)
    lib = _lib()
    lib.pack_obs(torch.view_as_real(particles), coeff, shift, grid, f, d, k, flags, threads=n * k)
    out = torch.empty((n, m, splits), device=volume.device, dtype=torch.float32)
    groups = math.ceil(n / a) * math.ceil(m / b) * splits
    kernel = getattr(lib, f"score{a}{b}")
    kernel(f, torch.view_as_real(s), out, n, m, k, splits, threads=groups * 32, group_size=128)
    return out.view(n, m) if splits == 1 else out.sum(-1)


def _brick_layout(d, n, k, *, cubic=False):
    groups = ((d + 7) // 8) * ((d + 3) // 4) ** 2
    cells = d * d * (d // 2 + 1)
    scratch = 4 * cells + 32 * n * k + (0 if cubic else 12 * 125 * groups)
    return groups, cells, scratch


def _brick_capacity(d, k, *, cubic=False):
    """Maximum number of source planes under the temporary-memory budget."""
    _, cells, fixed = _brick_layout(d, 0, 0, cubic=cubic)
    limit = torch.mps.recommended_max_memory()
    free = int(0.8 * limit) - torch.mps.current_allocated_memory() - 12 * cells
    budget = min(2 * 1024**3, limit // 5, free)
    return max(0, (budget - fixed) // (32 * k))


def _prefer_bricks(d, n, k, *, cubic=False):
    # Measured on M2 Pro. Sparse work and tight memory favor direct scatter.
    _, cells, _ = _brick_layout(d, n, k)
    if cubic:
        return n >= 32 and n * k >= cells // 10 and n <= _brick_capacity(d, k, cubic=True)
    return n >= 128 and n * k >= cells // 2 and n <= _brick_capacity(d, k)


def _plan(rotations, grid, mode):
    """Group byte-identical rows only. Limit run length for load balance and precision."""
    n = len(rotations)
    if mode not in ("auto", "scatter", "grouped", "bricks"):
        raise ValueError("unknown M-step mode")
    if mode in ("scatter", "bricks") or (mode == "auto" and n < 128):
        return grid, grid, n, 0
    bins = {}
    rows = rotations.detach().cpu().numpy()
    for i, row in enumerate(rows):
        bins.setdefault(row.tobytes(), []).append(i)
    if mode == "auto" and len(bins) * 8 > n:
        return grid, grid, n, 0
    order, offsets = [], [0]
    for ids in bins.values():
        for j in range(0, len(ids), 32):
            order.extend(ids[j : j + 32])
            offsets.append(len(order))
    plan = torch.tensor(order + offsets, dtype=torch.int32, device=rotations.device)
    return plan[:n], plan[n:], len(offsets) - 1, 8


@torch.no_grad()
def mstep_backproject(
    particles,
    rotations,
    ctf_params=None,
    *,
    particle_weights=None,
    fourier_radius_cutoff=None,
    shifts=None,
    interpolation="linear",
    group_size=128,
    mode="auto",
):
    """Return numerator and coverage [D,D,H] for one assigned pose per particle."""
    d, grid = _geometry(particles, rotations, fourier_radius_cutoff, interpolation, False)
    if type(group_size) is not int or group_size not in (32, 64, 128, 256):
        raise ValueError("invalid scatter group size")
    k = len(grid)
    coeff, shift, flags = _inputs(particles, ctf_params, shifts, particle_weights)
    shape = (d, d, d // 2 + 1)
    if interpolation == "cubic":
        flags |= 16
    order, offsets, count, grouped = _plan(rotations, grid, mode)
    if mode == "bricks" or (
        mode == "auto"
        and (not grouped or interpolation == "cubic")
        and _prefer_bricks(d, count, k, cubic=interpolation == "cubic")
    ):
        return _bricks(
            particles,
            rotations,
            grid,
            coeff,
            shift,
            particle_weights,
            flags | grouped,
            group_size,
            order,
            offsets,
            count,
        )
    num = torch.zeros(shape, dtype=particles.dtype, device=particles.device)
    den = torch.zeros(shape, dtype=torch.float32, device=particles.device)
    real_num = torch.view_as_real(num)
    lib = _lib()
    lib.scatter_plane(
        torch.view_as_real(particles),
        rotations,
        grid,
        coeff,
        shift,
        particle_weights if particle_weights is not None else rotations,
        real_num,
        den,
        order,
        offsets,
        d,
        k,
        flags | grouped,
        threads=count * k,
        group_size=group_size,
    )
    lib.fold_boundary(real_num, den, d, threads=d * d)
    return num, den


def _bricks(p, r, grid, coeff, shift, weights, flags, group_size, order, offsets, n):
    _, d, h = p.shape
    k = len(grid)
    groups, cells, _ = _brick_layout(d, n, k)
    if groups * 125 > 0xFFFFFFFF:
        raise ValueError("too many brick vertices")
    lib = _lib()
    device = p.device
    heads = torch.zeros(cells, dtype=torch.int32, device=device)
    records = torch.empty((n * k, 8), dtype=torch.int32, device=device)
    lib.index_cells(
        torch.view_as_real(p),
        r,
        grid,
        coeff,
        shift,
        weights if weights is not None else r,
        heads,
        records,
        order,
        offsets,
        d,
        k,
        flags,
        threads=n * k,
        group_size=group_size,
    )
    if flags & 16:
        num = torch.zeros((d, d, h), dtype=p.dtype, device=device)
        den = torch.zeros((d, d, h), dtype=torch.float32, device=device)
        real = torch.view_as_real(num)
        lib.reduce_cubic(heads, records, real, den, d, threads=groups * 64, group_size=64)
        lib.fold_boundary(real, den, d, threads=d * d)
        return num, den
    return _gather_cells(heads, records, d, group_size)


def _gather_cells(heads, records, d, group_size=128):
    """Collapse indexed linear sources independently of how they were produced."""
    lib = _lib()
    device = heads.device
    h = d // 2 + 1
    groups, cells, _ = _brick_layout(d, 0, 0)
    corners = torch.empty((groups, 125, 3), dtype=torch.float32, device=device)
    lib.reduce_bricks(heads, records, corners, d, threads=groups * 64, group_size=64)
    del records, heads
    num = torch.empty((d, d, h), dtype=torch.complex64, device=device)
    den = torch.empty((d, d, h), dtype=torch.float32, device=device)
    real_num = torch.view_as_real(num)
    lib.gather_bricks(corners, real_num, den, d, threads=cells, group_size=group_size)
    lib.fold_boundary(real_num, den, d, threads=d * d)
    return num, den


@torch.no_grad()
def d2_average(volume, normal=None):
    """Axis-aligned D2 orbit averages for complex data and an optional real metric.

    Project the numerator and normal separately, before the SGD division. The
    identity and three 180-degree rotations permute the original Fourier grid.
    """
    _check(volume, "D2 input", (None, None, None), torch.complex64)
    d = len(volume)
    if d < 4 or d % 2 or volume.shape != (d, d, d // 2 + 1):
        raise ValueError("expected an even cubic rFFT grid")
    if normal is not None:
        _check(normal, "D2 normal", volume.shape)
    out = torch.empty_like(volume)
    weight = torch.empty_like(normal) if normal is not None else None
    src, dst = torch.view_as_real(volume), torch.view_as_real(out)
    _lib().d2_average(
        src, normal if normal is not None else src,
        dst, weight if normal is not None else dst,
        d, int(normal is not None), threads=volume.numel(),
    )
    return out, weight
