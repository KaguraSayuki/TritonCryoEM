"""CPU tests for the real angular FFT in the global E-step observation bank."""

import copy
import os

import pytest
import torch


def _reference(y, nh):
    # Separate transforms of the stored real and imaginary parts, no folding.
    f = torch.fft.rfft(y.real.double())[..., :nh]
    f[..., 1::2] = torch.fft.rfft(y.imag.double())[..., 1:nh:2]
    return f


def _rel(x, ref):
    return ((x-ref).norm()/ref.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("angles,nh", [(70, 18), (256, 64)])
def test_real_fft_parity(angles, nh):
    # Deliberately non-Hermitian and non-centrosymmetric inputs.
    rng = torch.Generator().manual_seed(38)
    y = torch.randn(7, 5, angles, dtype=torch.complex64, generator=rng)
    y[0].zero_()
    y[1].imag.zero_()
    y[2].real.zero_()
    ref = _reference(y, nh)
    h = torch.arange(nh)
    for dtype in (torch.complex128, torch.complex64):
        z = y.to(dtype)
        f = torch.fft.fft(z)
        p, m = f[..., h], f[..., -h].conj()
        old = torch.where(h % 2 == 0, .5*(p+m), -.5j*(p-m))
        lo, hi = z.chunk(2, -1)
        u = .5*(lo.real + hi.real)
        v = .5*(lo.imag - hi.imag)
        new = torch.fft.rfft(torch.cat((u+v, u-v), -1))[..., :nh]
        errors = _rel(old, ref), _rel(new, ref)
        print(angles, dtype, "complex/real FFT rel", *errors)
        assert max(errors) < (2e-14 if dtype == torch.complex128 else 5e-7)


def test_stencils_share_energy_and_keep_local_ids():
    from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer
    rng = torch.Generator().manual_seed(63)
    grid = PolarRingGrid(16, radius=5, n_rings=6, n_phi=32, bandlimit=7, device="cpu")
    volume = torch.fft.rfftn(torch.randn(16,16,16,generator=rng))
    model = PolarRingScorer(volume, grid=grid, n_views=4)
    particles = torch.fft.rfft2(torch.randn(2,16,16,generator=rng))
    shifts = torch.randn(2,12,2,generator=rng)
    ctf = torch.randn(2,6,32,generator=rng)
    shared = model.prepare_observations(particles, shifts=shifts, ctf=ctf, stencil_count=4)
    assert len(shared) == 4
    for part, s in zip(shared, shifts.chunk(4,1)):
        single = model.prepare_observations(particles, shifts=s.contiguous(), ctf=ctf)
        assert part.energy_harmonics is shared[0].energy_harmonics
        assert part.shifts == part.shift_chunk_size == 3
        assert part.cross_harmonics[0][:2] == (0,3)
        assert torch.equal(part.cross_harmonics[0][2]["packed"],single.cross_harmonics[0][2]["packed"])
        a,b = (model.score_online_lse(None,prepared_observations=p) for p in (part,single))
        for key in ("top_indices", "top_scores", "lse"):
            assert torch.equal(getattr(a,key),getattr(b,key))
    with pytest.raises(ValueError, match="equal Cartesian"):
        model.prepare_observations(particles, shifts=shifts, stencil_count=5)


@pytest.mark.parametrize("permuted", [False, True])
def test_real_fft_bank_interpreter(permuted):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires a fresh TRITON_INTERPRET=1 process")
    from triton_cryoem import _polar_shift_wmma as wm
    from triton_cryoem import polar_ring_fft as pol

    assert not torch.cuda.is_initialized()
    assert type(wm._polar_ctf).__name__ == "InterpretedFunction"
    rng = torch.Generator().manual_seed(370)
    # A partial angular block, an incomplete tile of modes, and a short Q tail.
    g = pol.PolarRingGrid(128, radius=4., n_rings=5, n_phi=70, bandlimit=17)
    raw = torch.fft.rfft2(torch.randn(1, 128, 128, generator=rng))
    a = torch.randn(1, g.n_rings, g.n_phi, generator=rng)
    a[:, 0] = 0
    axis = torch.arange(-1, 2, dtype=torch.float32)
    ss = torch.cartesian_prod(axis, axis)
    if permuted:
        ss = ss[torch.randperm(len(ss), generator=rng)] + torch.tensor([.25, -.375])
    fine = copy.copy(g)
    fine.coords = g.coords.double()
    y = pol._resample_shifted_particles(raw.cdouble(), ss, fine) * a[:, None].double()
    ref = _reference(y, g.bandlimit + 1).conj().permute(3, 0, 1, 2)
    ref = ref * g.radial_weights.double()
    errors = []
    for real_fft in (False, True):
        tiles = wm.prepare_shifted_cross(raw, a, g, ss, 5, real_fft=real_fft)
        assert [(lo, hi) for lo, hi, _ in tiles] == [(0, 5), (5, 9)]
        data = torch.cat([t["packed"].float()*t["scale"][..., None]
                          for _, _, t in tiles], 1)
        got = torch.complex(*data.chunk(2, -1)).view_as(ref)
        errors.append(_rel(got, ref))
    print("permuted", permuted, "packed complex/real rel", *errors)
    assert max(errors) < 4e-4
    assert not torch.cuda.is_initialized()
