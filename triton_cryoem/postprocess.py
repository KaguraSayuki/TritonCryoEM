"""Gold-Standard soft solvent masking, 1D radial Wiener filtering, and Chen (2013) FSC postprocessing.

Promoted from the v0.2.3 EMPIAR-10028 and EMPIAR-10786 blind pipelines into the core
`triton_cryoem` package so `triton-cryoem-relion` and standalone workflows share exact,
leakage-free per-half masking and phase-randomization-corrected FSC measurement.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def _cosine_taper(x: np.ndarray) -> np.ndarray:
    return 0.5 + 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))


def _rfftn(x: np.ndarray) -> np.ndarray:
    try:
        from scipy import fft as sp_fft

        return sp_fft.rfftn(x, workers=2)
    except ImportError:
        return np.fft.rfftn(x)


def _irfftn(x: np.ndarray, s: tuple[int, int, int]) -> np.ndarray:
    try:
        from scipy import fft as sp_fft

        return sp_fft.irfftn(x, s=s, overwrite_x=False, workers=2)
    except ImportError:
        return np.fft.irfftn(x, s=s)


def _shell_grid(n: int) -> np.ndarray:
    k2 = np.square(np.rint(np.fft.fftfreq(n) * n).astype(np.float32))
    yz = k2[:, None] + k2[None, : n // 2 + 1]
    shell = np.empty((n, *yz.shape), np.int16)
    for i, z2 in enumerate(k2):
        shell[i] = np.floor(np.sqrt(z2 + yz) + 0.5)
    return shell


def _validate_pair(half1: np.ndarray, half2: np.ndarray, pixel: float):
    a = np.asarray(half1, dtype=np.float32)
    b = np.asarray(half2, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 3 or len(set(a.shape)) != 1 or len(a) < 4 or len(a) % 2:
        raise ValueError("Expected two matching even cubic half-maps")
    if not math.isfinite(float(pixel)) or float(pixel) <= 0:
        raise ValueError("Pixel size must be finite and positive")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Half-maps must be finite")
    return a, b


def _fsc_curve(fa: np.ndarray, fb: np.ndarray, shell: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return full-sphere (fsc[0..n//2], rms[0..n//2], counts[0..n//2]) from rFFT half grids."""
    n = len(shell)
    n_shells = n // 2 + 1
    w = np.full(fa.shape[-1], 2.0, np.float32)
    w[0] = 1.0
    if n % 2 == 0:
        w[-1] = 1.0
    counts, aa, bb, ab = np.zeros((4, n_shells), np.float64)
    for start in range(0, n, 8):
        block = slice(start, start + 8)
        ids = shell[block].ravel().astype(np.intp)
        keep = ids < n_shells
        ids = ids[keep]
        x = fa[block]
        y = fb[block]
        wb = np.broadcast_to(w, x.shape).ravel()[keep]
        xr, xi = x.real.ravel()[keep], x.imag.ravel()[keep]
        yr, yi = y.real.ravel()[keep], y.imag.ravel()[keep]
        counts += np.bincount(ids, wb, minlength=n_shells)
        aa += np.bincount(ids, wb * (xr * xr + xi * xi), minlength=n_shells)
        bb += np.bincount(ids, wb * (yr * yr + yi * yi), minlength=n_shells)
        ab += np.bincount(ids, wb * (xr * yr + xi * yi), minlength=n_shells)

    denom = np.sqrt(aa * bb)
    peak_a = float(aa[1:].max()) if n_shells > 1 else 0.0
    peak_b = float(bb[1:].max()) if n_shells > 1 else 0.0
    good = (denom > 0.0) & (aa > peak_a * 1e-13) & (bb > peak_b * 1e-13)
    good[0] = denom[0] > 0.0
    fsc = np.divide(ab, denom, out=np.zeros_like(ab), where=good)
    fsc = np.clip(fsc, -1.0, 1.0)
    rms = np.sqrt(np.maximum(aa + bb + 2.0 * ab, 0.0) / (4.0 * np.maximum(counts, 1.0)))
    return fsc, rms, counts


def _first_crossing(fsc_shells: np.ndarray, fov: float, threshold: float, *, require_run: bool = False) -> tuple[float | None, int | None]:
    """Interpolate the first crossing below ``threshold`` on shells ``1 .. n//2``."""
    curve = fsc_shells[1:]
    if len(curve) == 0:
        return None, None
    start_idx = 0
    if require_run and len(curve) >= 6:
        run = 0
        found = False
        for i, val in enumerate(curve):
            run = run + 1 if (np.isfinite(val) and val >= threshold) else 0
            if run >= 3:
                start_idx = i
                found = True
                break
            if i >= min(11, len(curve) - 1):
                return None, None
        if not found:
            return None, None
    for j in range(start_idx, len(curve)):
        if not np.isfinite(curve[j]):
            return None, None
        if curve[j] < threshold:
            shell_idx = j + 1
            if shell_idx <= 1:
                return None, shell_idx
            left = float(fsc_shells[shell_idx - 1])
            right = float(fsc_shells[shell_idx])
            frac = (left - threshold) / max(left - right, 1e-12)
            freq_inv_a = ((shell_idx - 1) + frac) / fov
            return (float(1.0 / freq_inv_a) if freq_inv_a > 0 else None), shell_idx
    return None, None


def _randomize_phases(f: np.ndarray, shell: np.ndarray, start: int, rng: np.random.Generator) -> np.ndarray:
    """Randomize high-frequency phases (``shell > start``) while preserving Hermitian boundary planes."""
    n = len(f)
    result = f.copy()
    end = -1 if n % 2 == 0 else None
    for z in range(0, n, 8):
        idx = np.s_[z : z + 8, :, 1:end]
        block = result[idx]
        theta = rng.random(block.shape, dtype=np.float32) * (2.0 * np.pi)
        ph = np.empty_like(block)
        np.cos(theta, out=ph.real)
        np.sin(theta, out=ph.imag)
        np.multiply(block, ph, out=block, where=shell[idx] > start)

    k = (-np.arange(n)) % n
    pair = (k[:, None] * n + k).ravel()
    keep = np.flatnonzero(np.arange(n * n) < pair)
    fixed = np.flatnonzero(np.arange(n * n) == pair)
    for x in ((0, -1) if n % 2 == 0 else (0,)):
        phase = np.empty(n * n, np.complex64)
        phase[keep] = np.exp(2j * np.pi * rng.random(len(keep)))
        phase[pair[keep]] = phase[keep].conj()
        phase[fixed] = rng.choice((-1.0, 1.0), len(fixed))
        plane = result[..., x]
        np.multiply(plane, phase.reshape(n, n), out=plane, where=shell[..., x] > start)
    return result


def _masked_randomized_fft(
    f: np.ndarray, shell: np.ndarray, start: int, rng: np.random.Generator, mask: np.ndarray
) -> np.ndarray:
    randomized = _randomize_phases(f, shell, start, rng)
    vol = _irfftn(randomized, s=mask.shape).astype(np.float32, copy=False)
    vol = vol * mask
    return _rfftn(vol)


def build_half_solvent_mask(
    v_real: np.ndarray,
    pixel_size: float,
    *,
    lp_A: tuple[float, float] = (20.0, 15.0),
    threshold_frac: float = 0.15,
    expand_A: float = 8.0,
    edge_A: float = 12.0,
    radius_limit_A: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Build a strictly single-volume soft solvent mask from one low-passed density map.

    Using each half-map independently prevents cross-half mask leakage during iterative
    refinement. Falls back cleanly to a smooth spherical cosine mask if morphology yields
    an empty/tiny region or if ``scipy.ndimage`` is unavailable.
    """
    v = np.asarray(v_real, dtype=np.float32)
    if v.ndim != 3 or len(set(v.shape)) != 1 or v.shape[0] < 4 or v.shape[0] % 2:
        raise ValueError("Expected an even cubic 3D real-space volume")
    if not math.isfinite(float(pixel_size)) or float(pixel_size) <= 0 or not np.isfinite(v).all():
        raise ValueError("Volume must be finite and pixel_size positive")

    n = int(v.shape[0])
    apix = float(pixel_size)
    fov = float(n) * apix
    shell = _shell_grid(n)

    freq = np.arange(n + 1, dtype=np.float32) / fov
    lp_lo, lp_hi = float(lp_A[0]), float(lp_A[1])
    lp = _cosine_taper((freq - 1.0 / lp_lo) / max(1.0 / lp_hi - 1.0 / lp_lo, 1e-6)).astype(np.float32)
    f = _rfftn(v)
    f *= lp[shell]
    smooth = _irfftn(f, s=(n, n, n)).astype(np.float32, copy=False)

    r_lim = 0.38 * n if radius_limit_A is None else min(float(radius_limit_A) / apix, 0.38 * n)
    expand_px = min(float(expand_A) / apix, 0.06 * n)
    edge_px = max(1.0, min(float(edge_A) / apix, 0.10 * n))
    extent = min(int(math.ceil(r_lim + expand_px + edge_px)), (n - 1) // 2)
    box = (slice(n // 2 - extent, n // 2 + extent + 1),) * 3
    x2 = np.arange(-extent, extent + 1, dtype=np.float32) ** 2
    rad = np.sqrt(x2[:, None, None] + x2[None, :, None] + x2)
    inside = rad <= r_lim
    if not bool(inside.any()):
        mask = np.ones((n, n, n), dtype=np.float32)
        return mask, {
            "mask_fraction": 1.0,
            "threshold_frac": float(threshold_frac),
            "expand_A": round(float(expand_px * apix), 2),
            "edge_A": round(float(edge_px * apix), 2),
            "lp_A": [lp_lo, lp_hi],
            "sphere_fallback": True,
        }

    lo, hi = np.percentile(smooth[box][inside], [0.1, 99.95])
    sign = 1 if hi >= -lo else -1
    peak = max(float(hi), float(-lo))
    thr = float(threshold_frac) * peak
    binary = (smooth[box] * sign > thr) & inside

    mask = np.zeros((n, n, n), dtype=np.float32)
    fallback = True
    try:
        from scipy import ndimage

        labels, _ = ndimage.label(binary, structure=np.ones((3, 3, 3), dtype=bool))
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        largest = int(sizes.argmax()) if sizes.size > 1 else 0
        fallback = (largest == 0) or (int(sizes[largest]) < max(8, int(inside.sum() * 0.002)))
        if not fallback:
            core = ndimage.binary_fill_holes(labels == largest)
            dist = ndimage.distance_transform_edt(~core).astype(np.float32)
            mask[box] = _cosine_taper((dist - expand_px) / max(edge_px, 1.0))
    except ImportError:
        fallback = True

    if fallback:
        mask[box] = _cosine_taper((rad - r_lim) / max(edge_px, 1.0))

    info = {
        "mask_fraction": round(float(mask.mean(dtype=np.float64)), 5),
        "threshold_frac": float(threshold_frac),
        "expand_A": round(float(expand_px * apix), 2),
        "edge_A": round(float(edge_px * apix), 2),
        "lp_A": [lp_lo, lp_hi],
        "sphere_fallback": bool(fallback),
    }
    return mask, info


def compute_gold_standard_wiener_filter(
    v1_real: np.ndarray,
    v2_real: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
    pixel_size: float,
    *,
    seed: int = 1078601,
    repeats: int = 2,
    min_zero_shell: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Compute a 1D radial gold-standard ``FSC_true(r)`` Wiener filter without 3D phase sharing."""
    a, b = _validate_pair(v1_real, v2_real, pixel_size)
    m1 = np.asarray(m1, dtype=np.float32)
    m2 = np.asarray(m2, dtype=np.float32)
    if m1.shape != a.shape or m2.shape != a.shape:
        raise ValueError("Mask shapes must match half-maps")

    n = int(a.shape[0])
    fov = float(n) * float(pixel_size)
    shell = _shell_grid(n)
    fa = _rfftn(a)
    fb = _rfftn(b)
    raw, _, _ = _fsc_curve(fa, fb, shell)
    masked, _, _ = _fsc_curve(_rfftn(a * m1), _rfftn(b * m2), shell)

    h = np.arange(1, n // 2 + 1)
    raw_nz = raw[1:]
    masked_nz = masked[1:]
    min_start = min(8, max(2, n // 8))
    hits = h[(h >= min_start) & (raw_nz < 0.8)]
    start = min(int(hits[0]) if hits.size else max(2, n // 6), max(2, n // 2 - 4))

    rng = np.random.default_rng(int(seed))
    nulls = np.stack(
        [
            _fsc_curve(
                _masked_randomized_fft(fa, shell, start, rng, m1),
                _masked_randomized_fft(fb, shell, start, rng, m2),
                shell,
            )[0][1:]
            for _ in range(max(1, int(repeats)))
        ]
    )
    null = nulls.mean(axis=0)
    true_nz = masked_nz.copy()
    hi = h > start + 2
    true_nz[hi] = np.divide(
        masked_nz[hi] - null[hi],
        1.0 - null[hi],
        out=np.full_like(null[hi], np.nan),
        where=null[hi] < 1.0 - 1e-6,
    )
    true_nz = np.clip(true_nz, -1.0, 1.0)
    true_full = np.concatenate(([1.0], true_nz))

    t_fill = np.nan_to_num(true_nz, nan=0.0).astype(np.float64)
    pad = np.pad(t_fill, (1, 1), mode="edge")
    t_sm = 0.25 * pad[:-2] + 0.50 * pad[1:-1] + 0.25 * pad[2:]

    min_sh = min(10, max(3, n // 12)) if min_zero_shell is None else int(min_zero_shell)
    r_zero = len(t_sm)
    for idx in range(max(min_sh - 1, 0), len(t_sm)):
        if (not np.isfinite(true_nz[idx])) or t_sm[idx] < 0.05:
            r_zero = idx + 1
            break

    wiener = np.zeros(n // 2 + 1, dtype=np.float32)
    wiener[0] = 1.0
    for r in range(1, min(r_zero + 3, n // 2 + 1)):
        w_val = float(np.clip(t_sm[r - 1], 0.0, 1.0))
        if r > r_zero - 1:
            t_roll = (r - (r_zero - 1)) / 3.0
            w_val *= float(_cosine_taper(np.array(t_roll, dtype=np.float64)))
        wiener[r] = w_val

    res_true_0143, _ = _first_crossing(true_full, fov, 0.143)
    res_true_05, _ = _first_crossing(true_full, fov, 0.5)
    res_raw_0143, _ = _first_crossing(raw, fov, 0.143)
    res_raw_05, _ = _first_crossing(raw, fov, 0.5)
    res_mask_0143, _ = _first_crossing(masked, fov, 0.143)
    r_fsc0143 = int(math.ceil(fov / res_true_0143)) if res_true_0143 is not None else None
    stats = {
        "unmasked_fsc0143_A": res_raw_0143,
        "unmasked_fsc05_A": res_raw_05,
        "masked_fsc0143_A": res_mask_0143,
        "fsc_true_0143_A": res_true_0143,
        "fsc_true_05_A": res_true_05,
        "r_fsc0143": r_fsc0143,
        "r_zero": int(r_zero),
        "randomization_start_shell": int(start),
    }
    return wiener, stats


@torch.no_grad()
def apply_mask_and_wiener(
    v_fourier: torch.Tensor,
    mask_np: np.ndarray | None,
    wiener_shells: np.ndarray | None = None,
) -> torch.Tensor:
    """Apply a real-space soft solvent mask and/or 1D radial Wiener filter on GPU or CPU."""
    device = v_fourier.device
    d = int(v_fourier.shape[0])
    if mask_np is not None:
        v_real = torch.fft.fftshift(torch.fft.irfftn(v_fourier, s=(d, d, d)))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_np, dtype=np.float32)).to(device=device)
        out = torch.fft.rfftn(torch.fft.ifftshift(v_real * mask_t))
    else:
        out = v_fourier.clone()

    if wiener_shells is not None:
        w_t = torch.from_numpy(np.ascontiguousarray(wiener_shells, dtype=np.float32)).to(device=device)
        k = torch.fft.fftfreq(d, device=device) * d
        k2 = k * k
        kx2 = torch.arange(d // 2 + 1, device=device, dtype=torch.float32).square()
        yz = k2[:, None] + kx2[None, :]
        max_sh = len(w_t) - 1
        for lo in range(0, d, 32):
            sl = slice(lo, lo + 32)
            sh = (k2[sl, None, None] + yz).sqrt().round().long().clamp_max(max_sh)
            out[sl].mul_(w_t[sh])
    return out.to(torch.complex64).resolve_conj().resolve_neg().contiguous()


def postprocess_half_maps(
    half1: np.ndarray,
    half2: np.ndarray,
    pixel: float,
    *,
    mask: np.ndarray | None = None,
    auto_mask: bool = False,
    randomize_repeats: int = 4,
    seed: int = 1002804,
    radius_limit_A: float | None = None,
    return_mask: bool = False,
):
    """Measure unmasked and optional Chen (2013) phase-randomized masked FSC, and build display map.

    Half-maps themselves are NEVER modified or filtered. When ``mask`` is None and
    ``auto_mask`` is False, preserves the exact legacy unmasked Wiener + Guinier display
    map and JSON schema.
    """
    a, b = _validate_pair(half1, half2, pixel)
    n = int(a.shape[0])
    apix = float(pixel)
    fov = float(n) * apix

    f1 = np.fft.rfftn(np.fft.ifftshift(a))
    f2 = np.fft.rfftn(np.fft.ifftshift(b))
    q = np.fft.fftfreq(n) * n
    x = np.arange(n // 2 + 1)
    radius = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + x[None, None, :] ** 2)
    shell = np.floor(radius + 0.5).astype(np.int64)
    valid = shell <= n // 2
    multiplicity = np.full(n // 2 + 1, 2.0)
    multiplicity[0] = multiplicity[-1] = 1.0
    weight = np.broadcast_to(multiplicity, shell.shape)

    def shells(values):
        return np.bincount(shell[valid], weights=(values * weight)[valid], minlength=n // 2 + 1)

    count = shells(np.ones_like(radius))
    cross = shells((f1 * f2.conj()).real)
    power1 = shells(np.abs(f1) ** 2)
    power2 = shells(np.abs(f2) ** 2)
    denominator = np.sqrt(power1 * power2)
    fsc = np.divide(cross, denominator, out=np.zeros_like(cross), where=denominator > 0)
    fsc = np.clip(fsc, -1.0, 1.0)
    frequency = np.arange(len(fsc)) / fov

    crossings = np.flatnonzero(fsc[1:] < 0.143) + 1
    crossing = int(crossings[0]) if len(crossings) else None
    resolution = None
    if crossing is not None and crossing > 1:
        left = crossing - 1
        fraction = (fsc[left] - 0.143) / (fsc[left] - fsc[crossing])
        interpolated = frequency[left] + fraction * (frequency[crossing] - frequency[left])
        resolution = float(1.0 / interpolated)

    used_mask = None
    mask_info = None
    fsc_masked = None
    fsc_true = None
    chen_res_0143 = None
    chen_res_05 = None
    masked_res_0143 = None
    rand_start = None
    mask_label = None

    if mask is not None:
        used_mask = np.asarray(mask, dtype=np.float32)
        if used_mask.shape != a.shape or not np.isfinite(used_mask).all():
            raise ValueError("Mask must be a finite cubic 3D array matching the half-maps")
        if used_mask.min() < -1e-6 or used_mask.max() > 1.0 + 1e-6:
            raise ValueError("Mask values must lie in [0, 1]")
        used_mask = np.clip(used_mask, 0.0, 1.0)
        mask_info = {"source": "user", "mask_fraction": round(float(used_mask.mean(dtype=np.float64)), 5)}
        mask_label = "user"
    elif auto_mask:
        avg_real = 0.5 * (a + b)
        used_mask, mask_info = build_half_solvent_mask(avg_real, apix, radius_limit_A=radius_limit_A)
        mask_info["source"] = "auto"
        mask_label = "auto"

    if used_mask is not None:
        shell_i16 = _shell_grid(n)
        fa = _rfftn(a)
        fb = _rfftn(b)
        raw_curve, _, _ = _fsc_curve(fa, fb, shell_i16)
        masked_curve, _, _ = _fsc_curve(_rfftn(a * used_mask), _rfftn(b * used_mask), shell_i16)
        h = np.arange(1, n // 2 + 1)
        min_start = min(8, max(2, n // 8))
        hits = h[(h >= min_start) & (raw_curve[1:] < 0.8)]
        rand_start = min(int(hits[0]) if hits.size else max(2, n // 6), max(2, n // 2 - 4))
        rng = np.random.default_rng(int(seed))
        nulls = np.stack(
            [
                _fsc_curve(
                    _masked_randomized_fft(fa, shell_i16, rand_start, rng, used_mask),
                    _masked_randomized_fft(fb, shell_i16, rand_start, rng, used_mask),
                    shell_i16,
                )[0][1:]
                for _ in range(max(1, int(randomize_repeats)))
            ]
        )
        null = nulls.mean(axis=0)
        true_nz = masked_curve[1:].copy()
        hi = h > rand_start + 2
        true_nz[hi] = np.divide(
            masked_curve[1:][hi] - null[hi],
            1.0 - null[hi],
            out=np.full_like(null[hi], np.nan),
            where=null[hi] < 1.0 - 1e-6,
        )
        true_nz = np.clip(true_nz, -1.0, 1.0)
        fsc_masked = masked_curve
        fsc_true = np.concatenate(([1.0], true_nz))
        masked_res_0143, _ = _first_crossing(fsc_masked, fov, 0.143)
        chen_res_0143, true_crossing = _first_crossing(fsc_true, fov, 0.143)
        chen_res_05, _ = _first_crossing(fsc_true, fov, 0.5)
        active_fsc = np.nan_to_num(fsc_true, nan=0.0)
        active_crossing = true_crossing
    else:
        active_fsc = fsc
        active_crossing = crossing

    positive_fsc = np.clip(active_fsc, 0.0, 1.0)
    wiener = 2.0 * positive_fsc / (1.0 + positive_fsc)
    if active_crossing is not None:
        wiener[active_crossing + 2 :] = 0.0
        for j in range(active_crossing, min(active_crossing + 2, len(wiener))):
            wiener[j] *= 0.5 * (1.0 + math.cos(math.pi * (j - active_crossing + 1) / 3.0))

    mean = (f1 + f2) / 2.0
    amplitude = np.sqrt(shells(np.abs(mean) ** 2) / np.maximum(count, 1.0)) * wiener
    fit = (frequency >= 0.1) & (active_fsc >= 0.5) & (amplitude > 0) & (count >= 20)
    bfactor = 0.0
    if np.count_nonzero(fit) >= 5:
        slope, _ = np.polyfit(frequency[fit] ** 2, np.log(amplitude[fit]), 1)
        bfactor = min(0.0, float(4.0 * slope))
    sharpening = np.exp(np.clip(-bfactor * (frequency ** 2) / 4.0, 0.0, math.log(100.0)))
    transfer = wiener * sharpening
    filter3d = np.zeros_like(radius)
    filter3d[valid] = transfer[shell[valid]]
    merged = np.fft.fftshift(np.fft.irfftn(mean * filter3d, s=a.shape, axes=(0, 1, 2))).astype(np.float32)
    if used_mask is not None:
        merged = (merged * used_mask).astype(np.float32, copy=False)

    summary = {
        "frequency_inv_A": frequency.tolist(),
        "fsc": fsc.tolist(),
        "fsc_0143_resolution_A": resolution,
        "no_0143_crossing_before_nyquist": crossing is None,
        "nyquist_A": 2.0 * apix,
        "guinier_B_A2": bfactor,
        "guinier_fit_shells": int(np.count_nonzero(fit)),
        "maximum_sharpening_gain": 100,
        "fsc_mask": mask_label,
        "half_maps_filtered": False,
    }
    if used_mask is not None:
        summary.update(
            {
                "fsc_masked": [float(v) if np.isfinite(v) else None for v in fsc_masked],
                "fsc_true": [float(v) if np.isfinite(v) else None for v in fsc_true],
                "masked_fsc0143_A": masked_res_0143,
                "chen2013_fsc_true_0143_A": chen_res_0143,
                "chen2013_fsc_true_05_A": chen_res_05,
                "mask_info": mask_info,
                "randomization_start_shell": int(rand_start),
                "phase_randomization_repeats": int(max(1, int(randomize_repeats))),
                "phase_randomization_seed": int(seed),
            }
        )
    if return_mask:
        return merged, summary, used_mask
    return merged, summary


__all__ = [
    "apply_mask_and_wiener",
    "build_half_solvent_mask",
    "compute_gold_standard_wiener_filter",
    "postprocess_half_maps",
]
