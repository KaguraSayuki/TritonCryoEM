"""Compact Fourier refinement operators on the current MPS stream."""

from functools import lru_cache
import math

import numpy as np
import torch
from .ops import _check, _coefficients, _lib, _project, _shift


def compact_grid(x, y):
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError("expected two nonempty frequency vectors")
    if any(t.device.type != "mps" or t.dtype not in (torch.int32, torch.int64) for t in (x, y)):
        raise TypeError("integer frequency vectors on MPS required")
    # g.z is used only as a DC indicator on compact arrays.
    return torch.stack((x, y, (x != 0) | (y != 0), torch.full_like(x, -1)), 1).int().contiguous()


def _check_grid(grid, d0):
    if type(d0) is not int or d0 < 1 or d0 > 32768:
        raise ValueError("invalid detector size")
    _check(grid, "frequency grid", (None, 4), torch.int32)


def features(y, ctf, shifts, grid, weights, d0, *, quadrature=False):
    _check_grid(grid, d0)
    if not y.is_complex():
        y = torch.view_as_complex(y.contiguous())
    y = y.contiguous()
    n, k = y.shape
    _check(y, "spectra", (n, len(grid)), torch.complex64)
    _check(weights, "frequency weights", (n, k) if weights.ndim == 2 else (k,))
    coeff = _coefficients(ctf.contiguous(), n, d0)
    shift = _shift(shifts.contiguous(), n, d0, grid)
    f = torch.empty((n, k, 4), dtype=torch.float32, device=y.device)
    _lib().compact_features(
        torch.view_as_real(y),
        coeff,
        shift,
        grid,
        weights,
        f,
        k,
        d0,
        k if weights.ndim == 2 else 0,
        int(quadrature),
        threads=n * k,
    )
    return f


def phase_table(grid, offsets, d0):
    _check_grid(grid, d0)
    q, k = len(offsets), len(grid)
    if not q or q * k > 0x7FFFFFFF:
        raise ValueError("empty or oversized translation table")
    offsets = _shift(offsets.contiguous(), q, d0, grid)
    phases = torch.empty((q, k, 2), device=grid.device, dtype=torch.float32)
    _lib().phase_table(grid, offsets, phases, k, d0, threads=q * k)
    return phases


def _volume(v):
    d = len(v)
    _check(v, "volume", (d, d, d // 2 + 1), torch.complex64)
    if d % 2 or d < 4:
        raise ValueError("need even box >= 4")
    return d


def _cone_shift_pairs(offsets):
    """Indices of exact opposites in the padded layout used by the public API."""
    if len(offsets) < 3 or len(offsets) % 2 == 0:
        return None
    pairs = {tuple(value): i for i, value in enumerate(offsets.cpu().tolist())}
    if len(pairs) != len(offsets) or (0.0, 0.0) not in pairs:
        return None
    pos = [p for p in pairs if p > (0.0, 0.0)]
    neg = [(-a, -b) for a, b in pos]
    if len(pos) * 2 + 1 != len(pairs) or not all(p in pairs for p in neg):
        return None
    pad = [-1] * ((1 << (len(pos) - 1).bit_length()) - len(pos))
    order = [pairs[p] for p in pos] + pad + [pairs[p] for p in neg] + pad + [pairs[0.0, 0.0]]
    return torch.tensor(order, dtype=torch.int32, device=offsets.device)


@lru_cache(maxsize=8)
def _spatial_grid(data, force):
    """Keep one SIMD group near a single patch of the interpolated volume.

    Cache by coordinate bytes: batches can reuse or mutate the caller's
    buffers. An already-local disk (e.g. Morton order) needs no permutation.
    """
    xy = np.frombuffer(data, dtype=np.int32).reshape(-1, 2)
    if not force and np.abs(np.diff(xy, axis=0)).sum() <= 4 * len(xy):
        return None
    x, y = xy.T
    order = np.lexsort((x, y, x // 4, y // 4))
    result = np.empty((len(xy), 4), dtype=np.int32)
    result[:, :2] = xy[order]
    result[:, 2] = (result[:, :2] != 0).any(axis=1)
    result[:, 3] = order
    return torch.from_numpy(result).to("mps")


@torch.no_grad()
def local_cone(
    volume,
    y_compact,
    r_base,
    shifts_base,
    ctf_params_d0,
    q_cone,
    shift_Offsets_d0,
    kx,
    ky,
    w_k,
    d0=360,
    *,
    paired_shifts=True,
    shared=False,
    frequency_order="auto",
):
    """Score all pose/translation pairs, with an optional shared rotation bank."""
    score = _prepare_cone(
        volume,
        y_compact,
        r_base,
        shifts_base,
        q_cone,
        shift_Offsets_d0,
        kx,
        ky,
        w_k,
        d0,
        paired_shifts=paired_shifts,
        shared=shared,
        frequency_order=frequency_order,
    )
    return score(ctf_params_d0)


@torch.no_grad()
def _prepare_cone(
    volume,
    y_compact,
    r_base,
    shifts_base,
    q_cone,
    shift_Offsets_d0,
    kx,
    ky,
    w_k,
    d0,
    *,
    paired_shifts,
    shared=False,
    frequency_order="auto",
    cache=False,
):
    """Build an invocation-scoped plan; retain projections only for a bounded replay."""
    d = _volume(volume)
    grid = compact_grid(kx, ky)
    n, k, m, q = len(y_compact), len(grid), len(q_cone), len(shift_Offsets_d0)
    if frequency_order not in ("input", "tiled", "auto"):
        raise ValueError("frequency_order must be input, tiled or auto")
    if frequency_order == "tiled" or (
        frequency_order == "auto" and 1024 <= k <= 500000 and n * m * k >= 4_000_000
    ):
        ordered = _spatial_grid(grid[:, :2].cpu().numpy().tobytes(), frequency_order == "tiled")
        if ordered is not None:
            grid = ordered
    _check(q_cone, "rotations", (m, 3, 3))
    if shared:
        rotations = q_cone
    else:
        _check(r_base, "base rotations", (n, 3, 3))
        rotations = (r_base[:, None] @ q_cone[None]).contiguous().reshape(-1, 3, 3)
    _check(shift_Offsets_d0, "translation offsets", (q, 2))
    threads = n * m * ((q + 7) // 8) * 32
    if threads > 0xFFFFFFFF or n * m * q > 0x7FFFFFFF:
        raise ValueError("split the local search into smaller batches")
    order = _cone_shift_pairs(shift_Offsets_d0) if paired_shifts and q == 9 else None
    if order is not None:
        order = order.roll(1)
        phases = phase_table(grid, shift_Offsets_d0[order[1:5].long()], d0)
    else:
        phases = phase_table(grid, shift_Offsets_d0, d0)
    if cache:
        volume = _project(volume, rotations, grid, None, True)
        d = 0

    @torch.no_grad()
    def score(ctf):
        f = features(y_compact, ctf, shifts_base, grid, w_k.contiguous(), d0)
        scores = torch.empty((n, m, q), device=volume.device, dtype=torch.float32)
        if order is not None:
            _lib().local_nine(
                torch.view_as_real(volume),
                rotations,
                grid,
                f,
                phases,
                order,
                scores,
                d,
                k,
                m,
                int(shared),
                threads=n * m * 32,
                group_size=128,
            )
        else:
            _lib().local_scores(
                torch.view_as_real(volume),
                rotations,
                grid,
                f,
                phases,
                scores,
                d,
                k,
                m,
                q,
                int(shared),
                threads=threads,
                group_size=128,
            )
        return scores

    return score


def _defocus_table(delta, ctf, grid, d0, shell):
    """For symmetric offsets and shared optics, prepare one phase table per batch."""
    q, k = len(delta), len(grid)
    offsets, order = delta.cpu().sort(descending=True)
    if q < 2 or not torch.equal(offsets, -offsets.flip(0)):
        return None
    optics = ctf.cpu()[:, (3, 6)]
    if not torch.equal(optics, optics[:1].expand_as(optics)):
        return None
    wavelength, pixel = optics[0].tolist()
    if pixel <= 0 or wavelength <= 0:
        raise ValueError("invalid wavelength or pixel size")
    count = (q + 1) // 2
    width = k
    if shell:
        # Integer table indexing requires a safe upper bound, including
        # for compact disks whose frequency order is arbitrary.
        xy = grid[:, :2]
        if float(xy.float().abs().max()) > 32767:
            return None
        width = 1 + int(xy.square().sum(1).max())
    if width * count > 16_000_000:
        return None
    rates = (offsets[:count].double() * (math.pi * wavelength / (d0 * pixel) ** 2)).float()
    if not torch.isfinite(rates).all():
        raise ValueError("invalid phase increment")
    table = torch.empty((count, width, 2), device=grid.device, dtype=torch.float32)
    _lib().defocus_basis(
        grid, rates.to(grid.device), table, width, int(shell), threads=width * count
    )
    return table, order.int().to(grid.device)


@torch.no_grad()
def refine_defocus(
    volume,
    y_compact,
    r_curr,
    shifts_curr,
    ctf_params_d0,
    delta_df_A,
    kx,
    ky,
    w_k,
    d0=360,
    chunk_size=64,
    *,
    method="paired",
):
    if method not in ("baseline", "paired", "paired_shell") or chunk_size < 1:
        raise ValueError("invalid defocus scoring options")
    _volume(volume)
    n, q = len(y_compact), len(delta_df_A)
    _check(r_curr, "rotations", (n, 3, 3))
    _check(delta_df_A, "defocus offsets", (q,))
    grid = compact_grid(kx, ky)
    _check_grid(grid, d0)
    _check(ctf_params_d0.contiguous(), "ctf_params_d0", (n, 9))
    k = len(grid)
    if n * q > 0x7FFFFFFF or n * k > 0x7FFFFFFF:
        raise ValueError("split defocus search into smaller batches")
    weights = w_k.contiguous()
    shell = method == "paired_shell"
    paired = None
    if method != "baseline":
        paired = _defocus_table(delta_df_A, ctf_params_d0, grid, d0, shell)
    f = features(
        y_compact, ctf_params_d0, shifts_curr, grid, weights, d0, quadrature=paired is not None
    )
    projection = _project(volume, r_curr, grid, None, True)
    if paired is not None:
        basis, order = paired
        stripes = min(16, max(1, (k + 2047) // 2048))
        threads = n * ((q + 7) // 8) * stripes * 32
        if threads > 0xFFFFFFFF or n * q * stripes > 0x7FFFFFFF:
            raise ValueError("split defocus search into smaller batches")
        partial = torch.empty((n, q, stripes), device=volume.device, dtype=torch.float32)
        _lib().defocus_pairs(
            torch.view_as_real(projection),
            f,
            weights,
            basis,
            grid,
            order,
            partial,
            k,
            q,
            basis.shape[1],
            int(shell),
            k if weights.ndim == 2 else 0,
            stripes,
            threads=threads,
            group_size=128,
        )
        return partial.sum(-1) if stripes > 1 else partial[..., 0]
    pieces = []
    for delta in delta_df_A.split(chunk_size):
        a = len(delta)
        ct = ctf_params_d0[:, None, :].expand(-1, a, -1).clone()
        ct[:, :, :2] += delta[None, :, None]
        coeff = _coefficients(ct.reshape(-1, 9).contiguous(), n * a, d0)
        out = torch.empty((n, a), device=volume.device, dtype=torch.float32)
        _lib().defocus_scores(
            torch.view_as_real(projection),
            f,
            coeff,
            grid,
            out,
            len(grid),
            a,
            threads=n * a * 32,
            group_size=128,
        )
        pieces.append(out)
    return torch.cat(pieces, dim=1)


def grid_sources(num, den, rotations, grid, d):
    """Adjoint of the compact projector with independently preweighted numerator and coverage."""
    _check_grid(grid, d)
    n, k = len(rotations), len(grid)
    if d < 4 or d % 2 or d * d * (d // 2 + 1) > 0x7FFFFFFF:
        raise ValueError("invalid volume size")
    _check(num, "sources", (n, k), torch.complex64)
    _check(den, "coverage", (n, k))
    _check(rotations, "rotations", (n, 3, 3))
    out = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex64, device=grid.device)
    weight = torch.zeros_like(out.real, memory_format=torch.contiguous_format)
    lib = _lib()
    lib.scatter_plane(
        torch.view_as_real(num),
        rotations,
        grid,
        den,
        rotations,
        rotations,
        torch.view_as_real(out),
        weight,
        grid,
        grid,
        d,
        k,
        32,
        threads=n * k,
        group_size=128,
    )
    lib.fold_boundary(torch.view_as_real(out), weight, d, threads=d * d)
    return out, weight


@torch.no_grad()
def compact_project(volume, rotations, coords):
    """Evaluate only independent frequencies supplied by the caller."""
    _volume(volume)
    _check(rotations, "rotations", (None, 3, 3))
    return _project(volume, rotations, compact_grid(*coords.T), None, True)


@torch.no_grad()
def bank_search(volume, y, coords, ctf, rotations, shifts, d0, top_b, chunk_size, weights):
    """Factor the squared error into per-image energies and two matrix products.

    Each Metal slice is computed once per rotation chunk. Real and imaginary
    components share a single MPS matrix multiply across particles and shifts.
    """
    n, q, _ = shifts.shape
    k = len(coords)
    if min(n, q, chunk_size, top_b) < 1 or top_b > len(rotations):
        raise ValueError("empty bank search or invalid batch size")
    if y.shape != (n, k) or ctf.shape != (n, k) or weights.shape != (k,):
        raise ValueError("inconsistent spectra, CTF or weight shape")
    grid = compact_grid(*coords.T)
    _volume(volume)
    _check(rotations, "rotations", (None, 3, 3))
    score_y = (y.abs().square() * weights).sum(-1)
    power = ctf.square() * weights
    source = y * (ctf * weights)
    # Bound both the shifted observations and the [N,Q,M] correlation scratch.
    chunk_size = min(chunk_size, max(1, 16_000_000 // k))
    block = max(1, min(q, 16_000_000 // (max(chunk_size, k) * n)))

    def shifted(start):
        s = shifts[:, start : start + block]
        if s.stride(0) == 0:
            phase = torch.view_as_complex(phase_table(grid, s[0], d0))[None]
        else:
            phase = torch.view_as_complex(phase_table(grid, s.reshape(-1, 2), d0)).reshape(n, -1, k)
        return torch.view_as_real(source[:, None, :] * phase).reshape(-1, 2 * k)

    prepared = shifted(0) if block == q else None
    rows = torch.arange(n, device=y.device)[:, None]
    best = None
    for start in range(0, len(rotations), chunk_size):
        r = rotations[start : start + chunk_size]
        proj = _project(volume, r, grid, None, True)
        norm = score_y[:, None] + power @ proj.abs().square().T
        basis = torch.view_as_real(proj).reshape(len(r), -1).T
        for j in range(0, q, block):
            obs = prepared if prepared is not None else shifted(j)
            corr, index = (obs @ basis).reshape(n, -1, len(r)).max(dim=1)
            if j == 0:
                peak, winner = corr, index
            else:
                winner = torch.where(corr > peak, index + j, winner)
                peak = torch.maximum(peak, corr)
        score = norm - 2 * peak
        idx = torch.arange(start, start + len(r), device=y.device).expand(n, -1)
        if best is not None:
            score, idx, winner = (
                torch.cat((a, b), dim=1) for a, b in zip(best, (score, idx, winner))
            )
        val, chosen = score.topk(min(top_b, score.shape[1]), largest=False, dim=1)
        best = val, idx.gather(1, chosen), winner.gather(1, chosen)
    vals, index, offset = best
    # In a clean synthetic match the two terms can cancel down to negative
    # FP32 roundoff. Evaluate such finalists with direct complex residuals.
    near = (vals[:, 0] <= score_y * 1.0e-4) & (score_y > 0)
    if bool(near.any()):
        a, b = (near[:, None] & (vals <= score_y[:, None] * 1.0e-4)).nonzero(as_tuple=True)
        step = max(1, 2_000_000 // k)
        for start in range(0, len(a), step):
            ia, ib = a[start : start + step], b[start : start + step]
            r = rotations[index[ia, ib]].contiguous()
            p = _project(volume, r, grid, None, True)
            phase = torch.view_as_complex(phase_table(grid, shifts[ia, offset[ia, ib]], d0))
            err = p * ctf[ia] - y[ia] * phase
            vals[ia, ib] = (err.abs().square() * weights).sum(-1)
        vals, order = vals.sort(dim=1)
        index, offset = index.gather(1, order), offset.gather(1, order)
    return {
        "scores": vals,
        "rotations": rotations[index],
        "shifts": shifts[rows, offset],
        "indices": index,
        "diagnostics": {
            "backend": "metal",
            "method": "exhaustive",
            "finite_bank_exhaustive": True,
            "continuous_optimum_certified": False,
            "rotation_count": len(rotations),
            "shift_count": q,
        },
    }
