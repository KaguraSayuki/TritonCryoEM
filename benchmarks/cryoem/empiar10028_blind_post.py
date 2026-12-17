"""Half-map validation and postprocessing for centered, cubic 80S maps.

The two input maps must already be in one coordinate frame. No alignment,
sharpening, or masking of the input halves precedes the raw FSC measurement.
All curves omit the DC and Nyquist shells. An unresolved crossing is None.
"""

import json
from pathlib import Path

import mrcfile
import numpy as np
from scipy import fft, ndimage


def _inputs(a, b, pixel):
    a, b = (np.asarray(x, dtype=np.float32) for x in (a, b))
    if a.shape != b.shape or a.ndim != 3 or len(set(a.shape)) != 1 or len(a) < 12:
        raise ValueError("Expected two matching cubic half maps of side >= 12")
    if not np.isfinite(pixel) or pixel <= 0 or not all(np.isfinite(x).all() for x in (a, b)):
        raise ValueError("Half maps must be finite and pixel size positive")
    n = len(a)
    k2 = np.square(np.rint(fft.fftfreq(n) * n).astype(np.float32))
    yz = k2[:, None] + k2[None, :n // 2 + 1]
    shell = np.empty((n, *yz.shape), np.int16)
    for i, z2 in enumerate(k2):
        shell[i] = np.floor(np.sqrt(z2 + yz) + 0.5)
    # A common real-space shift cancels in the shell cross-products. Keeping
    # the input array origin also avoids two large fftshift copies per pair.
    return a, b, shell, fft.rfftn(a, workers=2), fft.rfftn(b, workers=2)


def _curve(fa, fb, shell):
    """Full-sphere FSC and RMS average-map amplitude from an rFFT half grid."""
    n = len(shell)
    w = np.full(fa.shape[-1], 2.0, np.float32)
    w[0] = 1
    if n % 2 == 0:
        w[-1] = 1
    counts, aa, bb, ab = np.zeros((4, n // 2), np.float64)
    for start in range(0, n, 8):
        block = slice(start, start + 8)
        ids = shell[block].ravel().astype(np.intp)
        x, y = fa[block], fb[block]

        def add(buf, values):
            buf += np.bincount(ids, values.ravel(), minlength=len(buf))[:len(buf)]

        add(counts, np.broadcast_to(w, x.shape))
        add(aa, w * (x.real**2 + x.imag**2))
        add(bb, w * (y.real**2 + y.imag**2))
        add(ab, w * (x.real * y.real + x.imag * y.imag))

    # FFT roundoff beyond an earlier reconstruction cutoff carries no evidence.
    good = (aa > aa[1:].max() * 1e-13) & (bb > bb[1:].max() * 1e-13)
    fsc = np.divide(ab, np.sqrt(aa * bb), out=np.full_like(ab, np.nan), where=good)
    rms = np.sqrt(np.maximum(aa + bb + 2 * ab, 0) / (4 * np.maximum(counts, 1)))
    return np.clip(fsc[1:], -1, 1), rms[1:]


def _crossing(curve, fov, threshold):
    # Require a low-frequency signal band. A lone upward noise spike or a
    # missing shell beyond the reconstruction band cannot define a resolution.
    run = 0
    for i, value in enumerate(curve):
        run = run + 1 if value >= threshold else 0
        if run >= 3:
            break
        if i >= 11:
            return None
    else:
        return None
    for j in range(i + 1, len(curve)):
        if not np.isfinite(curve[j]):
            return None
        if curve[j] < threshold:
            t = (curve[j - 1] - threshold) / (curve[j - 1] - curve[j])
            return float(fov / (j + t))
    return None


def _raw_summary(curve, fov):
    return {"unmasked_fsc0143_A": _crossing(curve, fov, 0.143),
            "unmasked_fsc05_A": _crossing(curve, fov, 0.5)}


def raw_fsc(a, b, box_apix):
    """Return scalar unmasked resolutions at the current grid's pixel size."""
    a, b, shell, fa, fb = _inputs(a, b, box_apix)
    return _raw_summary(_curve(fa, fb, shell)[0], len(a) * box_apix)


def _taper(x):
    return 0.5 + 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


def _mask(fa, fb, shell, pixel, *, radius_limit_A=152.0):
    """Low-pass molecular contour, with Euclidean expansion on a bounded subvolume."""
    n = len(shell)
    fov = n * pixel
    f = (fa + fb) * 0.5
    freq = np.arange(n + 1) / fov
    lp = _taper((freq - 1 / 18) / (1 / 14 - 1 / 18)).astype(np.float32)
    f *= lp[shell]
    smooth = fft.irfftn(f, s=(n,) * 3, overwrite_x=True, workers=2)
    del f
    r = 0.32 * n if radius_limit_A is None else min(float(radius_limit_A) / pixel, 0.32 * n)
    expand, edge = min(4 / pixel, n * 0.04), min(10 / pixel, n * 0.09)
    extent = min(int(np.ceil(r + expand + edge)), (n - 1) // 2)
    box = (slice(n // 2 - extent, n // 2 + extent + 1),) * 3
    x2 = np.arange(-extent, extent + 1, dtype=np.float32)**2
    rad = np.sqrt(x2[:, None, None] + x2[None, :, None] + x2)
    inside = rad <= r
    lo, hi = np.percentile(smooth[box][inside], [0.1, 99.9])
    sign = 1 if hi >= -lo else -1
    threshold = 0.2 * max(hi, -lo)
    binary = (smooth[box] * sign > threshold) & inside
    del smooth
    labels, _ = ndimage.label(binary, structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = int(sizes.argmax())
    fallback = sizes[largest] < max(8, int(inside.sum() * 0.002))
    mask = np.zeros((n,) * 3, np.float32)
    if fallback:
        mask[box] = _taper((rad - r) / edge)
    else:
        core = ndimage.binary_fill_holes(labels == largest)
        del labels, rad, binary, inside
        distance = ndimage.distance_transform_edt(~core).astype(np.float32)
        mask[box] = _taper((distance - expand) / edge)
    return mask, {"radius_limit_A": float(r * pixel), "polarity": sign,
                  "threshold": float(threshold), "sphere_fallback": bool(fallback),
                  "lowpass_A": [18, 14], "expansion_A": float(expand * pixel),
                  "edge_A": float(edge * pixel)}


def _randomized(f, shell, start, rng):
    """Rotate high-frequency phases independently, respecting both boundary planes."""
    n = len(f)
    result = f.copy()
    end = -1 if n % 2 == 0 else None
    for z in range(0, n, 8):
        idx = np.s_[z:z + 8, :, 1:end]
        block = result[idx]
        theta = rng.random(block.shape, dtype=np.float32) * (2 * np.pi)
        ph = np.empty_like(block)
        np.cos(theta, out=ph.real)
        np.sin(theta, out=ph.imag)
        np.multiply(block, ph, out=block, where=shell[idx] > start)
    # Conjugate modes on the stored planes need opposite phase increments.
    # The self-conjugate modes receive a random sign.
    k = (-np.arange(n)) % n
    pair = (k[:, None] * n + k).ravel()
    keep = np.flatnonzero(np.arange(n*n) < pair)
    fixed = np.flatnonzero(np.arange(n*n) == pair)
    for x in ((0, -1) if n % 2 == 0 else (0,)):
        phase = np.empty(n*n, np.complex64)
        phase[keep] = np.exp(2j * np.pi * rng.random(len(keep)))
        phase[pair[keep]] = phase[keep].conj()
        phase[fixed] = rng.choice((-1, 1), len(fixed))
        plane = result[..., x]
        np.multiply(plane, phase.reshape(n, n), out=plane, where=shell[..., x] > start)
    return result


def _masked_fft(f, shell, start, rng, mask):
    randomized = _randomized(f, shell, start, rng)
    v = fft.irfftn(randomized, s=mask.shape, overwrite_x=True, workers=2)
    del randomized
    v *= mask
    return fft.rfftn(v, workers=2)


def _save(path, v, pixel):
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.ascontiguousarray(v, dtype=np.float32))
        m.voxel_size = float(pixel)
        m.update_header_stats()


def postprocess(a, b, box_apix, out, *, radius_limit_A=152.0, seed=1002804):
    """Measure half-map FSC first, then write a raw average and a display map."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    a, b, shell, fa, fb = _inputs(a, b, box_apix)
    n, fov = len(a), len(a) * float(box_apix)
    raw, rms = _curve(fa, fb, shell)
    summary = _raw_summary(raw, fov)
    mask, mask_info = _mask(fa, fb, shell, box_apix, radius_limit_A=radius_limit_A)
    masked, _ = _curve(fft.rfftn(a * mask, workers=2), fft.rfftn(b * mask, workers=2), shell)
    h = np.arange(1, len(raw) + 1)
    # High-resolution noise substitution (Chen et al., 2013). Leave two
    # transition shells uncorrected after phase randomization begins.
    hits = h[(h >= 8) & (raw < 0.8)]
    start = min(int(hits[0]) if hits.size else n // 6, n // 2 - 4)
    rng = np.random.default_rng(seed)
    nulls = np.stack([_curve(_masked_fft(fa, shell, start, rng, mask),
                             _masked_fft(fb, shell, start, rng, mask), shell)[0]
                      for _ in range(4)])
    null = nulls.mean(0)
    true = masked.copy()
    hi = h > start + 2
    true[hi] = np.divide(masked[hi] - null[hi], 1 - null[hi],
                         out=np.full_like(null[hi], np.nan), where=null[hi] < 1 - 1e-6)
    true[~np.isfinite(raw)] = np.nan
    true = np.clip(true, -1.0, 1.0)
    resolution = _crossing(true, fov, 0.143)
    summary.update(tight_masked_fsc0143_A=_crossing(masked, fov, 0.143),
                   tight_masked_fsc05_A=_crossing(masked, fov, 0.5),
                   chen2013_fsc_true_0143_A=resolution,
                   chen2013_fsc_true_05_A=_crossing(true, fov, 0.5),
                   mask_fraction=float(mask.mean(dtype=np.float64)),
                   randomization_start_shell=int(start))

    # Full-map signal weighting followed by a bounded Guinier amplitude fit.
    _save(out / "mask.mrc", mask, box_apix)
    average = (a + b) * 0.5
    _save(out / "average.mrc", average, box_apix)
    freq = h / fov
    bfit, nfit = 0.0, 0
    final = average
    if resolution is not None:
        del final, average
        rho = np.clip(np.nan_to_num(true), 0, 1)
        fom = np.sqrt(2 * rho / (1 + rho))
        fit = (freq >= 0.1) & (freq <= 1 / resolution) & (rho >= 0.2) & (rms > 0)
        nfit = int(fit.sum())
        if nfit >= 5:
            slope = np.polyfit(freq[fit]**2, np.log(rms[fit] * fom[fit]), 1)[0]
            bfit = min(0.0, float(4 * slope))
        gain = np.exp(np.clip(-0.25 * bfit * freq**2, 0, 4.2))
        weights = np.zeros(n + 1, np.float32)
        weights[h] = fom * gain * _taper((h - fov / resolution + 1) / 3)
        fa += fb
        del fb
        fa *= 0.5
        fa *= weights[shell]
        final = fft.irfftn(fa, s=a.shape, overwrite_x=True, workers=2)
    final *= mask
    _save(out / "final.mrc", final, box_apix)
    summary.update(sharpening_B_A2=bfit, guinier_shells=nfit)

    def values(curve):
        return [float(v) if np.isfinite(v) else None for v in curve]

    report = dict(summary, box_size=n, apix_A=float(box_apix), mask=mask_info,
                  correction_start_shell=int(start + 3), phase_randomization_seed=int(seed),
                  phase_randomization_repeats=4, freqs_invA=values(freq),
                  fsc_unmasked=values(raw), fsc_masked=values(masked),
                  fsc_phase_rand=values(null), fsc_phase_rand_sd=values(nulls.std(0, ddof=1)),
                  fsc_true=values(true), final_filter="masked average" if resolution is None
                  else "FSC-weighted, Guinier-sharpened, tapered at corrected FSC 0.143, masked")
    temp = out / "fsc.json.new"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out / "fsc.json")
    return summary
