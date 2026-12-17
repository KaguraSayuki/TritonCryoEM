import math

import torch

from triton_cryoem.coarse_center import fit_coarse_filter, sphere_projection, translation_proposals
from triton_cryoem.protein_size import size_search_weight


def test_sphere_projection_origin_and_signed_lobes():
    x = torch.tensor([0., 1e-8, math.pi, 2*math.pi], dtype=torch.float64)
    expected = x.new_tensor([1., 1., 3/math.pi**2, -3/(2*math.pi)**2])
    torch.testing.assert_close(sphere_projection(x), expected)


def test_forward_blur_fit_and_residual_precision():
    coord = torch.tensor([[0, 1], [0, -1], [1, 1], [3, 0], [5, 1]], dtype=torch.float64)
    r = coord.norm(dim=-1)
    shell = r.round().long()
    noise = torch.full((33,), 0.12, dtype=torch.float64)
    ctf = torch.tensor([[0.4], [-0.6], [0.8], [-1.]], dtype=r.dtype).expand(4, len(r))
    target = 3 * sphere_projection(math.pi * 20 * r / 64)
    # The two opposite phases have exactly the Gaussian average phasor.
    phi = torch.exp(-0.5 * (2 * math.pi * 4 * r / 64).square())
    sign = r.new_tensor([1., -1., 1., -1.])[:, None]
    signal = ctf * target * torch.complex(phi, sign * (1 - phi.square()).sqrt())
    extra = noise[shell] + 0.7 * ctf.square()
    # Average opposite residuals so that signal-noise cross terms cancel.
    y = torch.cat([signal + 1j * extra.sqrt(), signal - 1j * extra.sqrt()])
    c = ctf.repeat(2, 1)
    t, w, data = fit_coarse_filter(y, c, coord, noise, box_size=64,
                                    pixel_size=1., diameter_angstrom=20., sigma_px=4.)
    torch.testing.assert_close(t, target)
    torch.testing.assert_close(data["residual_power"][shell], torch.full_like(r, 0.7))
    g = size_search_weight(r, diameter_angstrom=20., box_angstrom=64.)
    torch.testing.assert_close(w, g / (noise[shell] + 0.7 * c.square()))
    torch.testing.assert_close(data["total_power"], data["residual_power"] + data["coherent_power"])


def test_no_support_gives_no_preferred_shift():
    coord = torch.tensor([[0., 1.], [1., 2.]])
    noise = torch.ones(33)
    y = torch.ones((3, 2), dtype=torch.complex64)
    for c in (torch.zeros_like(y.real), torch.ones_like(y.real)):
        t, w, data = fit_coarse_filter(y, c, coord, noise, box_size=64,
                                       pixel_size=1., diameter_angstrom=20., sigma_px=4.)
        assert not t.any()
        assert torch.isfinite(w).all()
        assert (data["residual_power"] >= 0).all()


def test_matched_filter_recovers_detector_yx_shifts():
    d = 64
    ky, kx = torch.meshgrid(torch.fft.fftfreq(d) * d, torch.arange(d//2+1, dtype=torch.float32), indexing="ij")
    radius = torch.hypot(ky, kx)
    band = (radius > 0) & (radius <= 9)
    coord = torch.stack([kx[band], ky[band]], dim=1)
    offsets = torch.tensor([[0., 0.], [0., 0.], [4., -8.], [-8., 4.]])
    ctf = torch.cos(0.18 * radius[band].square()).expand(len(offsets), -1)
    x = math.pi * 20 * radius[band] / d
    phase = (-2 * math.pi / d) * offsets.flip(1) @ coord.T
    y = ctf * sphere_projection(x) * torch.polar(torch.ones_like(phase), phase)
    t, w, _ = fit_coarse_filter(y, ctf, coord, torch.full((33,), 0.001),
                                 box_size=d, pixel_size=1., diameter_angstrom=20., sigma_px=4.)
    spectrum = y.new_zeros((len(y), d, d//2+1))
    spectrum[:, band] = y * ctf * t * w
    peak = torch.fft.irfft2(spectrum, norm="forward").flatten(1).argmax(1)
    recovered = torch.stack([peak // d, peak % d], dim=1)
    assert torch.equal(recovered, offsets.long() % d)


def test_proposal_scores_rounded_shells_and_preserves_global_hypotheses():
    from triton_cryoem.class2d import adaptive_shift_grid

    d = 64
    ky, kx = torch.meshgrid(torch.fft.fftfreq(d)*d, torch.arange(d//2+1).float(), indexing="ij")
    radius = torch.hypot(kx, ky)
    band = (radius > 0) & (radius <= 9)
    coord = torch.stack([kx[band], ky[band]], 1)
    r = radius[band]
    offsets = torch.tensor([[0., 0.], [0., 0.], [4., -8.], [-8., 4.]])
    phase = (-2*math.pi/d) * offsets.flip(1) @ coord.T
    y = sphere_projection(math.pi * 16 * r / d) * torch.polar(torch.ones_like(phase), phase)
    axis = torch.arange(-16., 17., 4.)
    grid = torch.cartesian_prod(axis, axis)

    def propose(obs, **options):
        return translation_proposals(obs, torch.ones_like(obs.real), coord, torch.full((33,), .001),
                                     box_size=d, pixel_size=1., diameter_angstrom=16.,
                                     sigma_px=4., grid=grid, **options)

    info, diag = propose(y)
    full, _ = propose(y, return_posterior=True)
    posterior = full.pop("posterior")
    torch.testing.assert_close(info, full)
    assert posterior.shape == (len(y), len(grid))
    torch.testing.assert_close(posterior.sum(-1), torch.ones(len(y)))
    assert diag["scored_samples"] == int((r.round() <= 5).sum()) > int((r <= 5).sum())
    assert diag["fft_relative_max"] < 1e-4 and info["proposed"].all()
    torch.testing.assert_close(info["anchor"], offsets, atol=.01, rtol=0.)
    # Reflect the translations in shells 6-9. Power and real means in the
    # amplitude fit stay unchanged, so proposals must stay identical too.
    other, _ = propose(torch.where(r.round() > 5, y.conj(), y))
    torch.testing.assert_close(other["estimate"], info["estimate"])
    empty, _ = propose(torch.zeros_like(y))
    assert not empty["proposed"].any() and not empty["anchor"].any()
    shifts, lp, _ = adaptive_shift_grid(info["anchor"], torch.zeros(len(y), dtype=torch.bool), refine=True)
    assert (shifts == 24.).all(-1).any(1).all() and (shifts == -24.).all(-1).any(1).all()
    torch.testing.assert_close(lp.exp().sum(1), torch.ones(len(y)))
