"""Blind radial matched filter for the first, wide translation search."""

import math

import torch

from .protein_size import size_search_weight


def sphere_projection(x):
    """Central Fourier section of a unit-mass uniform sphere, x = pi*d*f."""
    small = x.abs() < 0.05
    safe = torch.where(small, 1., x)
    analytic = 3 * (safe.sin() - safe * safe.cos()) / safe.pow(3)
    return torch.where(small, 1 - x.square() / 10 + x.pow(4) / 280, analytic)


def fit_coarse_filter(y, ctf, coord, noise, *, box_size, pixel_size,
                      diameter_angstrom, sigma_px):
    """Fit one signed radial template and a CTF-dependent residual precision.

    y and real ctf have shape [particle, frequency]. coord is the (kx, ky)
    half-plane, excluding DC and Nyquist. sigma_px is the per-axis width
    of the same zero-centered prior used in the subsequent search.
    """
    if y.ndim != 2 or y.shape != ctf.shape or coord.shape != (y.shape[1], 2):
        raise ValueError("invalid coarse observation shapes")
    if not all(math.isfinite(v) and v > 0 for v in
               (box_size, pixel_size, diameter_angstrom, sigma_px)):
        raise ValueError("invalid coarse geometry or translation prior")
    radius = coord.double().norm(dim=-1)
    if not bool(((radius > 0) & (radius < box_size / 2) & (coord[:, 0] >= 0)).all()):
        raise ValueError("coarse frequencies must be interior rFFT samples without DC")
    shell = radius.round().long()
    h = torch.where(coord[:, 0] == 0, 1., 2.).double()

    def pool(z):
        return torch.zeros_like(noise, dtype=torch.float64).scatter_add_(0, shell, h * z.double())

    # Power is invariant to translation. Estimate the total per-shell signal
    # in object units once, with a nonnegative residual for weak shells.
    n = noise[shell].double()
    c2 = ctf.square()
    exposure = c2.mean(0, dtype=torch.float64)
    power = y.abs().square().mean(0, dtype=torch.float64)
    denom = pool(exposure)
    signal = (pool(power - n) / denom.clamp_min(1e-20)).clamp_min(0)
    signal = torch.where(denom > 0, signal, 0.)
    box = box_size * pixel_size
    taper = size_search_weight(radius, diameter_angstrom=diameter_angstrom, box_angstrom=box)
    shape = sphere_projection(math.pi * diameter_angstrom * radius / box)

    # Fit E[Re(Y)] = C * a * shape * E[cos(k.s)] by weighted least squares.
    # Forward model the blur in this fit only. Never divide individual shells
    # by a vanishing characteristic function or infer signs from |Y|^2.
    phi = torch.exp(-0.5 * (2 * math.pi * sigma_px * radius / box_size).square())
    design = shape * phi
    weight = taper / (n + c2 * signal[shell])
    num = (h * design * (weight * ctf * y.real).mean(0)).sum()
    den = (h * design.square() * (weight * c2).mean(0)).sum()
    amplitude = (num / den.clamp_min(1e-20)).clamp_min(0.)
    template = amplitude * shape
    # A coherent component cannot exceed all signal power. Pool with the
    # same CTF exposure as above, including partial shells near the cutoff.
    predicted = pool(exposure * template.square()) / denom.clamp_min(1e-20)
    cap = (signal / predicted.clamp_min(1e-20)).clamp(max=1.).sqrt()
    target = template * cap[shell]
    residual = (signal - predicted * cap.square()).clamp_min(0.)
    precision = taper / (n + c2 * residual[shell])
    if not bool(torch.isfinite(target).all() & torch.isfinite(precision).all()):
        raise ValueError("nonfinite coarse model")
    return target.to(y.real.dtype), precision.to(y.real.dtype), {
        "amplitude": amplitude, "total_power": signal, "residual_power": residual,
        "coherent_power": predicted * cap.square(),
    }


def translation_proposals(y, ctf, coord, noise, *, box_size, pixel_size,
                          diameter_angstrom, sigma_px, grid, score_shell=5, cnn=None,
                          sigma_limit_px=None, return_posterior=False):
    """Propose fine-grid locations. Scores never enter the class likelihood.

    Fit on the whole supplied interior band. Only rounded shells 1..score_shell
    contribute to the translation score. Coordinates are (kx,ky), shifts (y,x).
    The optional CNN replaces only the score, keeping the grid and gates fixed.
    Set return_posterior=True to retain the coarse distribution for
    shift_budget.budget_shifts. Fit each half separately in a split search.
    """
    if grid.ndim != 2 or grid.shape[1] != 2 or score_shell < 1:
        raise ValueError("expected a square shift grid and positive scoring cutoff")
    side = math.isqrt(len(grid))
    if side < 3 or side**2 != len(grid) or side % 2 == 0:
        raise ValueError("expected an odd square shift grid")
    step = grid[1, 1] - grid[0, 1]
    axis = (torch.arange(side, device=grid.device) - side//2) * step
    if not (step > 0 and axis[-1] < box_size/2 and
            torch.equal(grid, torch.cartesian_prod(axis, axis)) and
            torch.equal(grid, grid.round()) and torch.equal(coord, coord.round())):
        raise ValueError("expected centered integral detector grid and FFT coordinates")
    target, precision, model = fit_coarse_filter(
        y, ctf, coord, noise, box_size=box_size, pixel_size=pixel_size,
        diameter_angstrom=diameter_angstrom, sigma_px=sigma_px)
    keep = coord.norm(dim=1).round() <= score_shell
    diagnostics = dict(model=model, scored_samples=int(keep.sum()))
    if cnn is None:
        cross = y * (ctf * target).conj() * precision * keep
        score, relative = _matched_scores(cross, coord, grid, box_size)
        diagnostics["fft_relative_max"] = float(relative)
    else:
        score = cnn.score_grid(y[:, keep], ctf[:, keep], coord[keep], target[keep],
                               precision[:, keep], box_size=box_size, grid=grid,
                               diameter_fraction=diameter_angstrom / (box_size * pixel_size))
        diagnostics.update(cnn=cnn.version, cnn_side=box_size // int(step))
    if sigma_limit_px is None:
        sigma_limit_px = 4. if cnn is None else step
    if not 0 < sigma_limit_px < float("inf"):
        raise ValueError("Invalid proposal sigma limit")
    info = decode_proposals(score, grid, sigma_px, step, axis[-1], sigma_limit=sigma_limit_px,
                            return_posterior=return_posterior)
    return info, diagnostics


def _matched_scores(cross, coord, grid, box_size):
    kx, ky = coord.long().unbind(1)
    iy, ix = grid.long().unbind(1)
    scores = []
    for batch in cross.split(256):
        buf = cross.new_zeros((len(batch), box_size, box_size//2 + 1))
        buf[:, ky % box_size, kx] = batch
        score = torch.fft.irfft2(buf, s=(box_size, box_size), norm="forward")[:, iy % box_size, ix % box_size]
        if not scores:
            # Check sign, axis order and Hermitian multiplicity against a dot product.
            phase = (2*math.pi / box_size) * (grid.double().flip(1) @ coord.double().T)
            direct = ((batch[:4] * torch.where(kx == 0, 1., 2.)) @
                      torch.polar(torch.ones_like(phase), phase).to(cross.dtype).T).real
            relative = (direct - score[:4]).abs().max() / direct.abs().max().clamp_min(1e-6)
            if not relative < 1e-4:
                raise ValueError("coarse shift FFT disagrees with explicit correlation")
        scores.append(score)
    return torch.cat(scores), relative


def decode_proposals(score, grid, sigma_px, step, extent, *, sigma_limit, return_posterior=False):
    posterior = (score - grid.square().sum(1)/(2*sigma_px**2)).softmax(1)
    mode = grid[posterior.argmax(1)]
    weight = posterior * ((grid[None] - mode[:, None]).abs().amax(-1) <= step)
    mass = weight.sum(1)
    estimate = (weight[..., None] * grid).sum(1) / mass[:, None]
    mean = (posterior[..., None] * grid).sum(1)
    sigma = (.5 * (posterior * (grid[None]-mean[:, None]).square().sum(-1)).sum(1)).sqrt()
    boundary = (posterior * (grid.abs().amax(1) == extent)).sum(1)
    # A narrow prior alone can meet all three concentration thresholds.
    informative = score.amax(1) > score.amin(1)
    use = informative & (mass >= .5) & (sigma <= sigma_limit) & (boundary < .05)
    # Keep the former +/-6 px mass for calibration diagnostics only.
    window_mass = (posterior * ((grid[None]-estimate[:, None]).abs().amax(-1) <= 6)).sum(1)
    if not torch.isfinite(estimate).all():
        raise ValueError("nonfinite coarse translation proposal")
    info = dict(estimate=estimate, sigma=sigma, peak_mass=mass, boundary=boundary,
                proposed=use, anchor=torch.where(use[:, None], estimate, 0.),
                window_mass=window_mass)
    if return_posterior:
        info["posterior"] = posterior
    return info
