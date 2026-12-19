"""Optional single-template translation refinement before a local pose search."""
from __future__ import annotations

import math

import torch

from ._ab_initio_geometry import _phase, _validate_coords
from .coarse_center import fit_coarse_filter
from .protein_size import size_search_weight


@torch.no_grad()
def refine_radial_centers(y, ctf, coord, noise, *, box_size, pixel_size,
                          diameter_angstrom, sigma_px, iterations=60,
                          device="cpu", return_posterior=False):
    """Fit one real radial profile, marginalizing each particle's translation.

    Supply **one half set** at a time. The initial coarse fit and power
    estimates use the whole input. Inputs are compact complex64 spectra y
    and real float32 CTF values [N,K], independent integer (kx,ky) frequencies
    [K,2] excluding DC and Nyquist, and float32 noise variances by shell.
    Statistics are initialized on CPU. The dense E and M steps run on device.

    Returns a CPU dict with mean [N,2] in (dy,dx) pixels, the grid [Q,2],
    the profile [K] used for the last E step and optionally its posterior
    [N,Q]. Applying a positive Fourier phase for mean leaves residual shifts.
    Add mean back to residual estimates before comparing to original origins.

    The grid uses a two-pixel spacing and a Gaussian log-prior cutoff of -7.
    Start at Fourier radius six and include one more shell per iteration up
    to the supplied band. Each iteration includes one posterior calculation.
    Dense storage scales with N*Q + K*Q + N*K. Use a compact low-pass band.

    Example for an uncentered 128-pixel stack, given rFFT spectra, per-image
    CTF parameters, integer half labels and per-half shell noise on CPU:

        c = fourier_coordinates(128, 18)
        c = c[c.square().sum(1) > 0]
        centers = torch.empty(len(spectra), 2)
        for h in (0, 1):
            i = torch.where(half_ids == h)[0]
            y = spectra[i[:, None], c[:, 1] % 128, c[:, 0]]
            ct = evaluate_ctf(ctf_params[i], c, 128)
            fit = refine_radial_centers(y, ct, c, noise[h], box_size=128,
                                        pixel_size=1.072, diameter_angstrom=48.,
                                        sigma_px=10., device="cpu")
            centers[i] = fit["mean"]

    Both geometry helpers are available in triton_cryoem.ab_initio.
    """
    if (not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 1
            or not math.isfinite(sigma_px) or sigma_px <= 0
            or not isinstance(box_size, int) or box_size < 6 or box_size % 2):
        raise ValueError("Expected positive iterations, shift scale and an even box of size >= 6")
    y, ctf, coord, noise = (torch.as_tensor(x, device="cpu") for x in (y, ctf, coord, noise))
    coord = _validate_coords(coord, box_size)
    if (y.ndim != 2 or not y.numel() or y.shape != ctf.shape or y.shape[1] != len(coord)
            or y.dtype != torch.complex64 or ctf.dtype != torch.float32
            or noise.ndim != 1 or noise.dtype != torch.float32):
        raise ValueError("Expected compact complex64 observations, float32 CTF and shell noise")
    if not (torch.isfinite(y).all() and torch.isfinite(ctf).all()
            and torch.isfinite(noise).all() and (noise > 0).all()):
        raise ValueError("Expected finite inputs and positive noise")
    radius = coord.float().norm(dim=1)
    shell = radius.round().long()
    if shell.max() >= len(noise):
        raise ValueError("Missing noise variance for an active shell")
    target, precision, _ = fit_coarse_filter(
        y, ctf, coord, noise, box_size=box_size, pixel_size=pixel_size,
        diameter_angstrom=diameter_angstrom, sigma_px=sigma_px)

    # Pool the data-driven radial model in half-shell bins. Bound coherent
    # power by the available CTF-corrected signal in each bin.
    bins = (2 * radius).round().long()
    pool = torch.nn.functional.one_hot(bins).float().T.contiguous()
    count = pool.sum(1).clamp_min(1)

    def average(values):
        return ((pool @ values) / count)[bins]

    nu = noise[shell]
    power = average(y.abs().square().mean(0) - nu)
    signal = (power / average(ctf.square().mean(0)).clamp_min(1e-10)).clamp_min(0.)
    taper = size_search_weight(radius, diameter_angstrom=diameter_angstrom,
                               box_angstrom=box_size * pixel_size)

    extent = (box_size - 1) // 4
    axis = 2 * torch.arange(-extent, extent + 1, dtype=torch.float32)
    grid = torch.cartesian_prod(axis, axis)
    prior = (-.5 * (grid.double() / sigma_px).square().sum(1)).float()
    keep = prior >= -7.
    grid, prior = grid[keep], prior[keep].to(device)
    # Use the Metal phase table on Apple. Other backends can reuse a single
    # host phase table, including devices without native double precision.
    table_device = device if torch.device(device).type == "mps" else "cpu"
    phase = _phase(coord.to(table_device), grid.to(table_device), box_size)
    basis = torch.view_as_real(phase)
    basis[..., 1].neg_()
    basis = basis.flatten(1).contiguous().to(device)

    data = torch.view_as_real(y * ctf).to(device)
    c2 = ctf.square().to(device)
    target, precision, taper, nu, signal, pool, bins, radius = (
        x.to(device) for x in (target, precision, taper, nu, signal, pool, bins, radius))
    for step in range(iterations):
        src = data * precision[..., None]
        active = target * (radius <= 6 + step)
        score = (src * active[None, :, None]).flatten(1) @ basis.T
        # Each independent non-DC coefficient represents a conjugate pair.
        posterior = (2 * score + prior).softmax(1)
        if step + 1 == iterations:
            break

        # E[phase(s)] keeps all modes of the posterior, including broad or
        # symmetric peaks that would collapse under phase(E[s]).
        adjoint = (posterior @ basis).view_as(src)
        numerator = pool @ (adjoint * src).sum((0, 2))
        denominator = pool @ (c2 * precision).sum(0)
        proposed = (numerator / (denominator + 1.e-8))[bins]
        target = proposed.sign() * torch.minimum(signal.sqrt(), proposed.abs())
        residual = torch.maximum(signal - target.square(), .1 * signal)
        precision = taper / (nu + c2 * residual)

    mean = (posterior @ grid.to(device)).cpu()
    if not torch.isfinite(mean).all():
        raise ArithmeticError("Nonfinite translation estimates")
    result = dict(mean=mean, profile=active.cpu(), grid=grid)
    if return_posterior:
        result["posterior"] = posterior.cpu()
    return result
