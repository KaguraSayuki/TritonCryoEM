import pytest
import torch
from triton_cryoem.class2d import PolarClass2DNormal, scorer_from_2d_templates
from triton_cryoem.polar_ring_fft import (
    PolarRingGrid, _resample_particles, _resample_shifted_particles,
)


def test_cartesian_shift_across_padding_seam():
    grid = PolarRingGrid(20, radius=5, n_rings=8, bandlimit=5, n_phi=32,
                         device="cpu", dtype=torch.float64)
    original = torch.zeros((1, 20, 20), dtype=torch.float64)
    original[0, 9, -9] = 1.
    moved = torch.roll(original, shifts=(4, -5), dims=(-2, -1))
    shifts = torch.tensor([[4., -5.]], dtype=torch.float64)
    actual = _resample_shifted_particles(torch.fft.rfft2(moved), shifts, grid)
    expected = _resample_particles(torch.fft.rfft2(original), grid)
    torch.testing.assert_close(actual[:, 0], expected, atol=1e-11, rtol=1e-11)


def test_cartesian_shift_scores_lse_and_em_identity():
    d, dtype = 20, torch.float64
    grid = PolarRingGrid(d, radius=5, n_rings=8, bandlimit=5, n_phi=32,
                         device="cpu", dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(92)
    raw = torch.fft.rfft2(torch.randn((2, d, d), generator=gen, dtype=dtype))
    t = torch.fft.rfft2(torch.randn((2, d, d), generator=gen, dtype=dtype))
    c = torch.randn((2, 8, 32), generator=gen, dtype=dtype)
    w = torch.rand(c.shape, generator=gen, dtype=dtype)
    shifts = torch.tensor([[[.25, -.75], [14.5, -17.25], [-23., 31.5]],
                           [[-1.5, 2.25], [-16.75, 22.5], [29.25, -34.5]]],
                          dtype=dtype)
    scorer = scorer_from_2d_templates(t, grid=grid, matrix_dtype=dtype)
    scores = scorer.score(raw, shifts=shifts, ctf=c, weights=w,
                          shift_chunk_size=2)
    assert scores.shape == (2, 3, 2, 32)
    fr = torch.fft.fftfreq(d, dtype=dtype)[:, None]
    fc = torch.fft.rfftfreq(d, dtype=dtype)[None, :]
    independent = []
    for q in range(3):
        dr = shifts[:, q, 0, None, None]
        dc = shifts[:, q, 1, None, None]
        phase = torch.exp(+2j * torch.pi * (fr * dr + fc * dc))
        independent.append(scorer.score(raw * phase, ctf=c, weights=w))
    torch.testing.assert_close(scores, torch.stack(independent, dim=1),
                               atol=1e-10, rtol=1e-10)
    online = scorer.score_online_lse(raw, shifts=shifts, ctf=c, weights=w,
                                    shift_chunk_size=2, view_chunk_size=1, topk=3)
    torch.testing.assert_close(online.lse, scores.flatten(1).logsumexp(1),
                               atol=1e-10, rtol=1e-10)
    cls = torch.tensor([[1, 0, 1], [0, 0, 1]])
    angles = torch.tensor([[3, 16, 31], [25, 0, 7]])
    ht = t.real.new_tensor([[.2, .5, .1], [.4, .2, .6]])
    op = PolarClass2DNormal(grid, len(t))
    op.accumulate(None, c, w, cls, angles, shifts, ht,
                  raw_particles=raw, pose_chunk_size=3)
    selected = scores[torch.arange(2)[:, None], torch.arange(3), cls, angles]
    expected = torch.stack([(selected * ht)[cls == i].sum() for i in range(len(t))])
    rings = op.forward(t)
    terms = (op.cross * rings.conj()).real - .5 * op.energy * rings.abs().square()
    torch.testing.assert_close((terms * grid.quadrature_weights).sum((-2, -1)),
                               expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", ["cpu"] + [
    name for name in ("cuda", "xpu", "mps")
    if getattr(getattr(torch, name, None), "is_available", lambda: False)()
])
@pytest.mark.parametrize("d", [127, 128])
def test_fractional_shift_matches_real_part_of_full_inverse(d, device, monkeypatch):
    """Real particles can have nonzero Nyquist coefficients before the phase ramp."""
    from triton_cryoem import _polar_grid as polar

    rng = torch.Generator().manual_seed(412)
    raw = torch.fft.rfft2(torch.randn(4, d, d, generator=rng), norm="ortho")
    shifts = torch.rand(4, 9, 2, generator=rng) * 4 - 2
    grid = PolarRingGrid(d, radius=8, n_rings=16, bandlimit=63, n_phi=256, device=device)
    reverse = (-torch.arange(d)) % d

    # Complete the interior columns by conjugation. Taking the real part of a
    # full inverse is well defined even when the ramp breaks a boundary pair.
    fr = torch.fft.fftfreq(d, dtype=torch.float64)[:, None]
    fc = torch.fft.rfftfreq(d, dtype=torch.float64)[None, :]
    dr, dc = shifts.double().unbind(-1)
    phase = 2 * torch.pi * (dr[..., None, None] * fr + dc[..., None, None] * fc)
    half = raw[:, None] * torch.exp(1j * phase)
    interior = half.index_select(-2, reverse)[..., 1:(d+1)//2]
    full = torch.cat((half, interior.flip(-1).conj()), -1)
    real = torch.fft.ifft2(full).real.reshape(-1, d, d)
    cpu = PolarRingGrid(d, radius=8, n_rings=16, bandlimit=63, n_phi=256, device="cpu")
    expected = _resample_particles(torch.fft.rfft2(real).cfloat(), cpu)

    pad = polar._pad_half
    boundaries = []

    def inspect(spectrum, ndim, oversample):
        if d % 2 == 0:
            boundaries.append(spectrum[..., [0, d//2]].cpu())
        return pad(spectrum, ndim, oversample)

    monkeypatch.setattr(polar, "_pad_half", inspect)
    y = raw.to(device)
    actual = _resample_shifted_particles(y, shifts.to(device), grid)
    torch.testing.assert_close(y.cpu(), raw, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu().flatten(0, 1), expected, atol=2e-5, rtol=2e-5)
    if d % 2 == 0:
        edges = torch.cat(boundaries)
        torch.testing.assert_close(edges, edges.index_select(-2, reverse).conj(), atol=0, rtol=0)
