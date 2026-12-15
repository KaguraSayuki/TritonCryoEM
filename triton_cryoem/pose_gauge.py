"""Bounded class translations from posterior moments in the template frame."""
import torch


def _fit(moments, weights, variance, radius):
    # M-step responsibilities are fixed. Average the posterior covariance
    # *within each particle*, keeping variations of particle means out of it.
    mass = weights.sum(0)
    w = weights / mass.clamp_min(torch.finfo(weights.dtype).tiny)
    x, y, diff, twice_xy, norm2 = moments.unbind(-1)
    cov = torch.stack((.5*(norm2 + diff) - x*x, .5*twice_xy - x*y,
                       .5*(norm2 - diff) - y*y), -1)
    xx, xy, yy = (w[..., None] * cov).sum(0).unbind(-1)
    mu = (w[..., None] * moments[..., :2]).sum(0)
    # sigma^2 times negative Hessian. Invert only positive-definite blocks.
    precision = torch.eye(2, device=w.device, dtype=w.dtype) - torch.stack(
        (xx, xy, xy, yy), -1).reshape(-1, 2, 2) / variance
    smallest = torch.linalg.eigvalsh(precision)[:, 0]
    ok = smallest > 1e-8
    safe = torch.where(ok[:, None, None], precision, torch.eye(2, device=w.device, dtype=w.dtype))
    raw = torch.linalg.solve(safe, mu[..., None]).squeeze(-1)
    raw = torch.where(ok[:, None], raw, 0.)
    step = raw * (radius / raw.norm(dim=-1, keepdim=True).clamp_min(radius))
    return mass, mu, precision, smallest, raw, step


@torch.no_grad()
def gauge_center_shift(moments, probabilities, edge_mass, *, sigma, max_shift_px=1.,
                       deadband_px=.5, edge_limit=.05, min_half_mass=16.):
    """Fit in (x,y), return a single template translation in (y,x).

    Inputs are in the same shuffled particle order. The two halves share
    templates. Both must support the proposed displacement on interior data.
    The check is a local prior-gain test, not a new likelihood evaluation.
    """
    if (probabilities.ndim != 2 or moments.shape != (*probabilities.shape, 5)
            or edge_mass.shape != (len(probabilities),) or not sigma > 0
            or not 0 <= deadband_px < max_shift_px or not 0 < edge_limit <= 1
            or not min_half_mass > 0):
        raise ValueError("Invalid gauge inputs or trust region")
    if (not moments.isfinite().all() or not (probabilities >= 0).all()
            or not edge_mass.isfinite().all() or not torch.allclose(
                probabilities.sum(1), torch.ones_like(edge_mass), atol=1e-4)):
        raise ValueError("Invalid posterior moments or responsibilities")
    w = probabilities.double() * (edge_mass < edge_limit)[:, None]
    var = sigma**2
    m = moments.double()
    mass, mu, precision, eig, raw, step = _fit(m, w, var, max_shift_px)
    valid = eig > 1e-8
    half_gains = []
    half_mass = []
    for i in (0, 1):
        count, mean, h, curvature, _, _ = _fit(m[i::2], w[i::2], var, max_shift_px)
        gain = (step * (mean - .5 * (h @ step[..., None]).squeeze(-1))).sum(-1) / var
        half_gains.append(gain)
        half_mass.append(count)
        valid &= (count >= min_half_mass) & (curvature > 1e-8) & (gain > 0)
    use = valid & (raw.norm(dim=-1) > deadband_px)
    # v=R_a s, s'=s-R_a^T delta. The prior gradient points along +E[v].
    delta = torch.where(use[:, None], step.flip(-1), 0.)
    return delta, dict(interior_mass=mass, mean_xy_px=mu, min_precision=eig,
                       half_mass=torch.stack(half_mass, -1), half_gain=torch.stack(half_gains, -1),
                       raw_px=raw.flip(-1), trusted=valid, applied=use)
