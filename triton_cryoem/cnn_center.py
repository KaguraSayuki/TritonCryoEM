"""Steerable Fourier CNN for proposing a Stage0 translation on a periodic grid."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ShiftProposalCNN(nn.Module):
    """Two radial filters, a rank-two quadratic activation and a 3x3 readout.

    The analytic initialization integrates two Gaussian shape coefficients.
    There are 16 trainable scalars, shared across particles and translations.
    The score map is unnormalized, with zero displacement at index (0, 0).
    """

    version = "spin2_physical_v2"
    knots = 5

    def __init__(self, weights=None):
        super().__init__()
        self.radial = nn.Parameter(torch.ones(2, self.knots))
        # Per input channel: center, axial neighbor, diagonal neighbor.
        self.readout = nn.Parameter(torch.tensor([[1., 0., 0.], [1., 0., 0.]]))
        self.register_buffer("_orbit", torch.tensor([[2, 1, 2], [1, 0, 1], [2, 1, 2]]),
                             persistent=False)
        if weights is not None:
            if (not isinstance(weights, dict) or weights.get("version") != self.version
                    or set(weights) != {"version", "radial", "readout"}):
                raise ValueError(f"expected {self.version} CNN weights 'radial' and 'readout'")
            with torch.no_grad():
                for name, parameter in self.named_parameters():
                    value = parameter.new_tensor(weights[name])
                    if value.shape != parameter.shape or not torch.isfinite(value).all():
                        raise ValueError(f"invalid CNN weights for {name}")
                    parameter.copy_(value)

    def export_weights(self):
        """Small JSON-compatible state, also stored in the Stage0 configuration."""
        return dict(version=self.version, **{name: p.detach().cpu().tolist()
                                             for name, p in self.named_parameters()})

    def forward(self, y, ctf, coord, target, precision, *, side=32, sample_at=None,
                diameter_fraction=None):
        """Return [B, side, side] logits for an interior rFFT band without DC.

        y, real signed ctf and precision are [B,K], target is [K]. Frequencies
        are (kx,ky) in cycles/box. A pixel here spans box_size/side input pixels.
        diameter_fraction is the particle diameter divided by the box length.
        With geometry omitted the outermost sample is assigned the last knot.
        Optional (iy,ix) samples return [B,Q] with bounded FFT workspace.
        """
        if (y.ndim != 2 or not len(y) or not y.is_complex() or ctf.shape != y.shape
                or precision.shape != y.shape or coord.shape != (y.shape[1], 2)
                or ctf.is_complex() or target.is_complex() or precision.is_complex()
                or not y.shape[1] or target.shape != (y.shape[1],) or side < 3):
            raise ValueError("invalid CNN input shapes or undersampled Fourier grid")
        kx, ky = coord.unbind(1)
        r2 = kx.square() + ky.square()
        if not bool(((r2 > 0) & (r2 < (side/2)**2) & (kx >= 0)
                     & (kx == kx.round()) & (ky == ky.round())).all()):
            raise ValueError("expected nonzero integer rFFT samples below the grid Nyquist limit")
        radius = r2.sqrt()
        if diameter_fraction is None:
            diameter_fraction = 2. / radius.max()
        elif not math.isfinite(diameter_fraction) or not 0 < diameter_fraction < 1:
            raise ValueError("expected a particle smaller than the box")
        # Five knots from 0 to 2 cycles per particle diameter, independent of
        # the original pixel size and the number of measured Fourier shells.
        position = (radius * diameter_fraction * ((self.knots - 1) / 2)).clamp_max(self.knots - 1)
        lo = position.long().clamp_max(self.knots - 2)
        gains = torch.lerp(self.radial[:, lo], self.radial[:, lo + 1],
                           (position - lo).to(self.radial.dtype))
        g0, g2 = gains.unbind(0)
        t0 = target * g0
        q = .2 * target * g2 / r2
        tc, ts = q * (kx.square() - ky.square()), q * (2 * kx * ky)
        bank = torch.stack((t0, tc, ts))
        layout = (ky.long() % side, kx.long(), (1 + (kx != 0).to(ctf.dtype)))
        if sample_at is None:
            return self._maps(y, ctf, precision, side, layout, bank)
        scores = []
        iy, ix = sample_at
        for start in range(0, len(y), 256):
            batch = slice(start, start+256)
            maps = self._maps(y[batch], ctf[batch], precision[batch], side, layout, bank)
            scores.append(maps[:, iy, ix])
        return torch.cat(scores)

    def _maps(self, y, ctf, precision, side, layout, bank):
        ky, kx, multiplicity = layout
        t0, tc, ts = bank.unbind(0)
        # Three circular convolutions. The inverse real FFT supplies conjugate
        # multiplicity and the positive phase of the detector-shift score.
        cross = y * (ctf * precision)
        buf = y.new_zeros(len(y), 3, side, side // 2 + 1)
        buf[:, :, ky, kx] = cross[:, None] * bank
        h0, hc, hs = torch.fft.irfft2(buf, s=(side, side), norm="forward").unbind(1)

        # Exact two-variable Gaussian elimination for each CTF. Compute the
        # Schur complement as a sum of squares to avoid subtractive cancellation.
        w = ctf.square() * precision * multiplicity
        a = 1 + (w * tc.square()).sum(1)
        slope = (w * tc * ts).sum(1) / a
        residual = ts - slope[:, None] * tc
        d = 1 + slope.square() + (w * residual.square()).sum(1)
        hc = hc - (w * t0 * tc).sum(1)[:, None, None]
        hs = hs - (w * t0 * ts).sum(1)[:, None, None]
        hs = hs - slope[:, None, None] * hc
        energy = hc.square() / a[:, None, None] + hs.square() / d[:, None, None]

        features = torch.stack((h0, .5 * energy), 1)
        kernel = self.readout[:, self._orbit].unsqueeze(0)
        return F.conv2d(F.pad(features, (1, 1, 1, 1), mode="circular"), kernel)[:, 0]

    def score_grid(self, y, ctf, coord, target, precision, *, box_size, grid,
                   diameter_fraction=None):
        """Sample a centered, regularly spaced (dy,dx) grid in original pixels."""
        if grid.ndim != 2 or grid.shape[1] != 2 or len(grid) < 2:
            raise ValueError("expected a (dy,dx) grid with at least two points")
        step = int(grid[1, 1] - grid[0, 1])
        if step <= 0 or box_size % step or not bool((grid % step == 0).all()):
            raise ValueError("CNN grid step must divide the input box and all shifts")
        side = box_size // step
        iy, ix = ((grid.long() // step) % side).unbind(1)
        return self(y, ctf, coord, target, precision, side=side, sample_at=(iy, ix),
                    diameter_fraction=diameter_fraction)
