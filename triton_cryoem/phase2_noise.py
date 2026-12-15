"""Bandwise noise control for signed real-density maps in rFFT storage.

During refinement both inputs must come from the SAME particle half. For a
standalone merged output the mean and half-difference of the two final maps
can be used. That output must never be used for FSC or as an alignment target.
"""
from __future__ import annotations

import math

import torch


def split_noise_numerator(b1, d1, b2, d2):
    """Noise proxy on the scale of b1+b2 before their common ridge solve.

    For b_j = d_j*S + e_j with independent Var(e_j) proportional to d_j,
    (d2*b1 - d1*b2)/sqrt(d1*d2) cancels S and matches Var(e1+e2).
    Trilinear gridding and fitted poses make this a variance approximation.
    Unpaired coefficients supply no evidence for shrinkage.
    """
    if not (b1.shape == b2.shape == d1.shape == d2.shape):
        raise ValueError("Expected matching split statistics")
    product = d1*d2
    scale = product.clamp_min(torch.finfo(product.dtype).tiny).sqrt()
    return torch.where((d1 > 0) & (d2 > 0), (d2*b1-d1*b2)/scale, 0.)


def local_band_wiener(volume, noise, *, radius, protected_radius, sigma_px=4.):
    """Estimate local signal power separately in overlapping frequency bands.

    The analysis and synthesis windows form a squared partition of unity.
    The synthesis step prevents local multiplication from writing into the
    shared low-resolution seed band or outside the current spherical cutoff.
    """
    import numpy as np
    from scipy import fft
    from scipy.ndimage import gaussian_filter

    d = volume.shape[0]
    if (volume.shape != (d, d, d//2+1) or noise.shape != volume.shape
            or not volume.is_complex() or volume.dtype != noise.dtype
            or volume.device != noise.device):
        raise ValueError("Expected matching complex cubic rFFT maps")
    if not (0 <= protected_radius <= radius <= d/2 and math.isfinite(sigma_px) and sigma_px > 0):
        raise ValueError("Invalid noise-control band or window width")
    v, e = (a.detach().cpu().numpy() for a in (volume, noise))
    if not (np.isfinite(v).all() and np.isfinite(e).all()):
        raise ValueError("Noise control requires finite maps")
    k = fft.fftfreq(d)*d
    r = np.sqrt(k[:, None, None]**2+k[None, :, None]**2+np.arange(d//2+1)**2)
    out = np.where(r <= radius, v, 0)
    if radius == protected_radius or not np.any(e):
        return torch.from_numpy(out).to(volume.device), []

    # Smooth power estimates in unshifted, periodic box coordinates.
    def power(u):
        return gaussian_filter(u*u, sigma_px, mode="wrap", truncate=3.)

    # One band per ~7 Fourier shells, with 2-shell cosine crossovers.
    bands = max(1, round((radius-protected_radius)/7))
    width = min(2., (radius-protected_radius)/bands)
    def rise(start):
        return np.sin(.5*np.pi*np.clip((r-start)/width, 0., 1.))**2

    rising = rise(protected_radius)
    out *= 1.-rising
    stats = []
    edges = np.linspace(protected_radius, radius, bands+1)
    for i, (start, end) in enumerate(zip(edges, edges[1:])):
        falling = rise(end) if i+1 < bands else (r > radius)
        w = np.sqrt(np.maximum(rising-falling, 0.)).astype(v.real.dtype)
        x = fft.irfftn(w*v, s=(d,)*3)
        n = fft.irfftn(w*e, s=(d,)*3)
        px, pn = power(x), power(n)
        gain = np.clip(1.-pn/np.maximum(px, np.finfo(px.dtype).tiny), 0., 1.)
        out += w*fft.rfftn(gain*x)
        rising = falling
        stats.append(dict(start_shell=float(start), end_shell=float(end),
                          mean_gain=float(gain.mean()), noise_power=float((n*n).mean()),
                          input_power=float((x*x).mean())))
    out[r <= protected_radius] = v[r <= protected_radius]
    out[r > radius] = 0
    return torch.from_numpy(out).to(volume.device), stats
