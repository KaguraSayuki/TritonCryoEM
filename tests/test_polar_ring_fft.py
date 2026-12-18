"""Independent Fourier/interval checks; polar and Cartesian models stay distinct."""
import math

import pytest
import torch

from triton_cryoem.polar_ring_fft import (
    PolarRingGrid, PolarRingScorer, PolarTranslationFTK,
    score_so3_polar_ring_fft, _gather_half, _oversampled_half,
)
from triton_cryoem.ab_initio import evaluate_ctf, super_fibonacci_so3


def _polar_phantom(d=24, dtype=torch.float64):
    axis = (torch.arange(d,dtype=dtype)-d//2)
    z,y,x = torch.meshgrid(axis,axis,axis,indexing="ij")
    volume = torch.zeros_like(x)
    for cx,cy,cz,amp,sigma in ((-2.1,-1.4,.8,1.,1.1),(1.7,.8,2.4,.7,.9),
                               (.3,2.8,-1.9,.5,1.3)):
        volume += amp*torch.exp(-((x-cx)**2+(y-cy)**2+(z-cz)**2)/(2*sigma*sigma))
    return torch.fft.rfftn(torch.fft.ifftshift(volume))


def test_polar_grid_alias_bound_and_fibonacci_frames():
    grid = PolarRingGrid(24,bandlimit=6,radius=6,dtype=torch.float64)
    assert grid.n_phi >= 26 and grid.n_phi & (grid.n_phi-1) == 0
    torch.testing.assert_close(grid.quadrature_weights.sum(),torch.tensor(math.pi*36,dtype=torch.float64))
    frames = grid.fibonacci_frames(17)
    torch.testing.assert_close(frames@frames.transpose(-1,-2),torch.eye(3,dtype=torch.float64).expand_as(frames),atol=1e-14,rtol=0)
    assert bool((torch.linalg.det(frames)>0.999999999).all())
    for n in (24,25,27):
        with pytest.raises(ValueError,match="n_phi"):
            PolarRingGrid(24,bandlimit=6,n_phi=n)


def test_dual_term_fft_matches_direct_rotated_ring_scores_astigmatic_shifts():
    grid = PolarRingGrid(24,bandlimit=9,n_phi=64,n_rings=12,radius=7,dtype=torch.float64)
    v = _polar_phantom()
    frames = grid.fibonacci_frames(3)
    scorer = PolarRingScorer(v,frames,grid,oversample=2)
    params = torch.tensor([[9000.,28000.,.37,.0197,2.7e7,.1,1.1,0.,.2],
                           [24000.,8000.,-.71,.0197,2.7e7,.07,1.3,0.,-.1]],dtype=torch.float64)
    c = evaluate_ctf(params,grid.coords.reshape(-1,2),24).reshape(2,12,64)
    shifts = torch.tensor([[.65,-1.1],[-.5,.8],[0.,0.]],dtype=torch.float64)
    truth = [(0,11,0),(2,37,1)]
    rings=[]
    for n,(vi,ai,si) in enumerate(truth):
        phase = torch.exp((-2j*math.pi/24)*(grid.coords[...,1]*shifts[si,0]+grid.coords[...,0]*shifts[si,1]))
        rings.append(c[n]*torch.roll(scorer.template_rings[vi],-ai,-1)*phase)
    y = torch.stack(rings)
    scores,info = scorer.score(None,params,particle_rings=y,shifts=shifts,return_diagnostics=True)
    direct = torch.empty_like(scores)
    for qi,s in enumerate(shifts):
        phase = torch.exp((2j*math.pi/24)*(grid.coords[...,1]*s[0]+grid.coords[...,0]*s[1]))
        a = c*y*phase
        for ai in range(grid.n_phi):
            rotated = torch.roll(scorer.template_rings,-ai,-1)
            direct[:,qi,:,ai] = ((a.conj()[:,None]*rotated[None]).real*grid.quadrature_weights).sum((-1,-2))-.5*((c.square()[:,None]*rotated.abs().square()[None])*grid.quadrature_weights).sum((-1,-2))
    torch.testing.assert_close(scores,direct,rtol=2e-12,atol=2e-10)
    for n,(vi,ai,si) in enumerate(truth):
        assert int(scores[n].argmax()) == (si*len(frames)+vi)*grid.n_phi+ai
    assert info["energy_contractions"] == 1
    # Astigmatic energy is not constant in angle; deleting it fails this test.
    energy = scorer._correlate(c.square(),scorer._h)
    assert float(energy.std(-1).max()) > 1
    retained_spectrum = torch.fft.fft(scorer.template_rings.abs().square(),dim=-1)
    freq = torch.fft.fftfreq(grid.n_phi)*grid.n_phi
    assert float(retained_spectrum[...,freq.abs()>2*grid.bandlimit].abs().max()) < 1e-10


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA/ROCm"))])
@pytest.mark.parametrize("matrix_dtype,tolerance", [(torch.float32, 1e-5), (torch.float16, 5e-4)])
def test_strong_astigmatism_energy_retains_zero_through_twice_bandlimit(device, matrix_dtype, tolerance):
    """Upper energy modes must survive the compact even-harmonic contraction."""
    import copy

    grid = PolarRingGrid(24, bandlimit=9, n_phi=64, n_rings=12, radius=7,
                         dtype=torch.float64)
    reference = PolarRingScorer(_polar_phantom(), grid=grid, n_views=3, oversample=1)
    # Deliberately populate the upper angular modes. A smooth low-resolution
    # phantom alone can hide an erroneous L rather than 2L energy cutoff.
    phi = grid.angles[None, None, :] + torch.tensor([0., .17, -.29])[:, None, None]
    radial = (.5 + grid.radii / grid.radius)[None, :, None]
    rings = radial * torch.complex(.7 + .3 * torch.cos(2 * phi) + .6 * torch.cos(8 * phi),
                                   .4 * torch.sin(3 * phi) + .8 * torch.sin(9 * phi))
    modes = torch.arange(grid.bandlimit + 1)
    reference._g = torch.where(modes.remainder(2).bool(),
        torch.fft.rfft(rings.imag, dim=-1)[..., :len(modes)],
        torch.fft.rfft(rings.real, dim=-1)[..., :len(modes)]).permute(2, 1, 0).contiguous()
    reference._h_even = torch.fft.rfft(rings.abs().square(), dim=-1)[
        ..., :2 * grid.bandlimit + 1:2].permute(2, 1, 0).contiguous()
    reference._prepare_harmonic_caches()
    params = torch.tensor([[9000., 28000., .37, .0197, 2.7e7, .1, 1.1, 0., .2],
                           [26000., 10000., -.71, .0197, 2.7e7, .07, 1.3, 0., -.1]],
                          dtype=torch.float64)
    assert bool(((params[:, 0] - params[:, 1]).abs() >= 12000).all())
    ctf = evaluate_ctf(params, grid.coords.reshape(-1, 2), grid.box_size).reshape(2, 12, 64)
    exact = torch.stack([((ctf.square()[:, None] * torch.roll(rings, -angle, -1)
        .abs().square()[None]) * grid.quadrature_weights).sum((-1, -2))
        for angle in range(grid.n_phi)], dim=-1)
    torch.testing.assert_close(reference._energy(ctf.square()), exact, rtol=2e-13, atol=2e-12)
    truncated = reference._correlate(ctf.square(), reference._h[:grid.bandlimit + 1])
    assert float((truncated - exact).norm() / exact.norm()) > 1e-3

    actual_model = copy.copy(reference)
    actual_model.grid = PolarRingGrid(24, bandlimit=9, n_phi=64, n_rings=12, radius=7,
                                     device=device, dtype=torch.float32)
    actual_model.matrix_dtype = matrix_dtype
    actual_model._g = reference._g.to(device=device, dtype=torch.complex64)
    actual_model._h_even = reference._h_even.to(device=device, dtype=torch.complex64)
    actual_model._prepare_harmonic_caches()
    actual = actual_model._energy(ctf.square().to(device=device, dtype=torch.float32)).cpu().double()
    assert float((actual - exact).norm() / exact.norm()) < tolerance


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
@pytest.mark.parametrize("q,v", [(1, 1), (1, 3), (3, 3), (1, 65), (3, 64)])
def test_fused_top16_preserves_single_row_winners_and_exact_ties(q, v):
    from triton_cryoem.distributed import PoseShardSummary
    from triton_cryoem.polar_ring_fft import _fused_dft_summary

    angles, harmonics = 64, 4
    coeff = torch.zeros((2, q, v, harmonics), device="cuda", dtype=torch.complex64)
    # The second particle has all sixteen winners in one (q,v) row even when
    # the bank contains many rows. Row Top2 alone cannot retain this posterior.
    coeff[1, ..., 0] = -10.
    coeff[1, q - 1, v - 1, 0] = 10.
    coeff[1, q - 1, v - 1, 1] = .5 + .17j
    phase = (torch.arange(harmonics, device="cuda", dtype=torch.float64)[:, None]
             * torch.arange(angles, device="cuda", dtype=torch.float64)[None]
             * (2 * math.pi / angles))
    basis = torch.cat((torch.ones_like(phase[:1]), 2 * phase[1:].cos(),
                       -2 * phase[1:].sin()), 0).float().contiguous()
    energy = torch.zeros((2, v, angles), device="cuda")
    qlo, vlo, fullv = 2, 7, v + 11
    ids = (((torch.arange(q, device="cuda") + qlo)[:, None, None] * fullv
            + (torch.arange(v, device="cuda") + vlo)[None, :, None]) * angles
           + torch.arange(angles, device="cuda")[None, None, :]).flatten()
    dense = torch.fft.irfft(coeff, n=angles, dim=-1) * (2 * math.pi / angles)
    expected = PoseShardSummary.from_scores(dense.flatten(1), 16, global_indices=ids)
    actual = _fused_dft_summary(coeff, energy, basis, 16, 1., qlo, vlo, fullv, angles)
    assert torch.equal(actual.top_indices, expected.top_indices)
    torch.testing.assert_close(actual.top_scores, expected.top_scores, rtol=3e-6, atol=2e-7)
    torch.testing.assert_close(actual.lse, expected.lse, rtol=3e-6, atol=2e-6)
    assert actual.top_scores.dtype == actual.lse.dtype == torch.float64
    assert actual.top_indices.dtype == torch.int64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
def test_compact_fp16_bank_releases_sources_and_lazily_reconstructs_diagnostics(monkeypatch):
    import copy

    grid = PolarRingGrid(16, bandlimit=7, n_phi=32, n_rings=8, radius=5, device="cuda")
    reference = PolarRingScorer(_polar_phantom(16, torch.float32).cuda(), grid=grid,
                                n_views=7, oversample=1, matrix_dtype=torch.float32)
    model = copy.copy(reference)
    model.matrix_dtype = torch.float16
    model._prepare_harmonic_caches()
    assert "_g" not in vars(model) and "_h_even" not in vars(model)
    # Two complex FP16 banks plus one FP32 scale per harmonic/view/bank.
    expected_bytes = 2 * (8 * 8 * 7 * 4 + 8 * 7 * 4)
    assert model.harmonic_bank_bytes == expected_bytes
    assert model.scorer_resident_bytes < reference.scorer_resident_bytes
    source_g, source_h = model._g, model._h_even
    assert float((model.template_rings - reference.template_rings).norm()
                 / reference.template_rings.norm()) < 5e-4
    assert float((model._h - reference._h).norm() / reference._h.norm()) < 5e-4
    assert "_g" not in vars(model) and "_h_even" not in vars(model)
    retained = model.scorer_resident_bytes
    model._prepare_harmonic_caches()
    torch.testing.assert_close(model._g, source_g, rtol=0, atol=0)
    torch.testing.assert_close(model._h_even, source_h, rtol=0, atol=0)
    assert model.scorer_resident_bytes == retained

    # A later FP32 cast uses the represented FP16 model and safely restores
    # aliased source access; it cannot recover discarded FP32 precision.
    model.matrix_dtype = torch.float32
    model._prepare_harmonic_caches()
    torch.testing.assert_close(model._g, source_g, rtol=0, atol=0)
    torch.testing.assert_close(model._h_even, source_h, rtol=0, atol=0)
    assert model._g.data_ptr() == model._cross_bank["packed"].data_ptr()
    model.matrix_dtype = torch.float16
    model._prepare_harmonic_caches()
    monkeypatch.setattr(PolarRingScorer, "__getattr__", lambda *args:
                        pytest.fail("scoring materialized a discarded diagnostic bank"))
    y = torch.ones((2, grid.n_rings, grid.n_phi), device="cuda", dtype=torch.complex64)
    dense = model.score(None, particle_rings=y)
    summary, info = model.score_online_lse(None, particle_rings=y, return_diagnostics=True)
    assert torch.isfinite(dense).all() and torch.isfinite(summary.lse).all()
    assert info["stored_energy_harmonics"] == info["active_cross_harmonics"] == 8
    assert model.scorer_resident_bytes == retained


def test_oversampled_cubic_friedel_and_high_frequency_phase_accuracy():
    # A shifted real-space impulse has an exact Cartesian Fourier phase at
    # arbitrary frequencies. Radius 12.8 at D=32, apix=1 corresponds to 2.5 A.
    d = 32
    real = torch.zeros((d,d),dtype=torch.float64)
    real[3,5] = 1
    half = torch.fft.rfft2(real)[None]
    phi = torch.linspace(.03,2*math.pi+.03,127,dtype=torch.float64)
    points = torch.stack((12.8*phi.cos(),12.8*phi.sin()),-1)
    truth = torch.exp((-2j*math.pi/d)*(5*points[:,0]+3*points[:,1]))
    errors=[]
    for over in (1,2,4):
        values = _gather_half(_oversampled_half(half,2,over),points*over,2)[0]
        errors.append(float((values-truth).abs().max()))
        opposite = _gather_half(_oversampled_half(half,2,over),-points*over,2)[0]
        torch.testing.assert_close(opposite,values.conj(),atol=1e-13,rtol=1e-13)
    assert errors[2] < errors[1] < errors[0]
    assert errors[1] < .003
    # Centered padding preserves all original Fourier nodes exactly.
    yy,xx = torch.meshgrid(torch.arange(d,dtype=torch.float64),torch.arange(d//2+1,dtype=torch.float64),indexing="ij")
    points_integer = torch.stack((xx,yy),-1)
    actual = _gather_half(_oversampled_half(half,2,2),points_integer*2,2)
    torch.testing.assert_close(actual,half,atol=1e-14,rtol=1e-13)


def test_polar_vs_direct_cartesian_dft_at_exact_3d_rotated_poses():
    # Independent exact DFT of three real-space point masses at Cartesian
    # coordinates. Both use the same area quadrature, isolating resampling.
    d=32
    masses=torch.tensor([[2.,1.,0.,1.],[0.,-2.,1.,.7],[-1.,0.,-2.,.4]],dtype=torch.float64)
    real=torch.zeros((d,d,d),dtype=torch.float64)
    for x,y,z,amp in masses:
        real[int(z)%d,int(y)%d,int(x)%d]=amp
    v=torch.fft.rfftn(real)
    grid=PolarRingGrid(d,bandlimit=20,n_phi=128,n_rings=18,radius=12.8,dtype=torch.float64)
    frames=grid.fibonacci_frames(2)
    rotations=grid.rotations(frames)
    k=grid.coords.reshape(-1,2)
    points=torch.einsum("vaic,kc->vaki",rotations[...,:2],k)
    direct_slices=(torch.exp((-2j*math.pi/d)*torch.einsum("vaki,mi->vakm",points,masses[:,:3]))*masses[:,3]).sum(-1)
    params=torch.tensor([[12000.,26000.,.39,.0197,2.7e7,.1,1.,0.,.2]],dtype=torch.float64)
    c=evaluate_ctf(params,k,d)
    shifts=torch.tensor([[.4,-.7],[0.,0.]],dtype=torch.float64)
    phase=torch.exp((2j*math.pi/d)*(shifts[:,:1]*k[:,1]+shifts[:,1:]*k[:,0]))
    y=(c*direct_slices[1,27]*phase[0].conj()).reshape(1,grid.n_rings,grid.n_phi)
    direct=(torch.einsum("qk,vak,k->qva",(c*y.flatten(1)*phase).conj(),direct_slices,grid.quadrature_weights.flatten().to(torch.complex128)).real
            -.5*torch.einsum("k,vak,k->va",c[0].square(),direct_slices.abs().square(),grid.quadrature_weights.flatten())[None])
    errors=[]
    for over in (1,2):
        scorer=PolarRingScorer(v,frames,grid,oversample=over)
        actual=scorer.score(None,params,shifts=shifts,particle_rings=y)[0]
        errors.append(float((actual-direct).norm()/direct.norm()))
        assert int(actual.argmax()) == 1*grid.n_phi+27
    assert errors[1] < errors[0]
    assert errors[1] < 1e-3


def test_ftk_ring_integration_and_invariant_energy():
    grid=PolarRingGrid(24,bandlimit=8,n_phi=64,n_rings=8,radius=5,dtype=torch.float64)
    scorer=PolarRingScorer(_polar_phantom(),grid.fibonacci_frames(2),grid)
    torch.manual_seed(120)
    y=torch.randn((2,8,64),dtype=torch.complex128)
    shifts=torch.rand((21,2),dtype=torch.float64)*.2-.1
    ftk=PolarTranslationFTK(grid.coords.reshape(-1,2),shifts,box_size=24,
        weights=grid.quadrature_weights.flatten(),tolerance=1e-4)
    actual,info=scorer.score(None,particle_rings=y,translation_ftk=ftk,return_diagnostics=True)
    expected=scorer.score(None,particle_rings=y,shifts=shifts)
    assert info["translation_mode"] == "ftk"
    assert info["translation_contractions"] < len(shifts)
    assert info["energy_contractions"] == 1
    assert bool(((actual-expected).abs().amax((-1,-2))<=info["ftk_score_error_bound"]+1e-10).all())
    fallback=PolarTranslationFTK(grid.coords.reshape(-1,2),shifts[:2]*100,box_size=24,tolerance=0,
        weights=grid.quadrature_weights.flatten())
    actual,info=scorer.score(None,particle_rings=y,translation_ftk=fallback,return_diagnostics=True)
    expected=scorer.score(None,particle_rings=y,shifts=shifts[:2]*100)
    torch.testing.assert_close(actual,expected)
    assert info["translation_contractions"] == 2 and info["translation_mode"] == "direct"


def test_particle_preparation_reuse_and_wrapper():
    grid=PolarRingGrid(16,bandlimit=4,n_phi=32,n_rings=4,radius=3)
    volume=_polar_phantom(16,torch.float32)
    frames=grid.fibonacci_frames(2)
    torch.manual_seed(43)
    particles=torch.fft.rfft2(torch.randn(3,16,16))
    scorer=PolarRingScorer(volume,frames,grid)
    rings=scorer.resample_particles(particles)
    prepared,info=scorer.score(None,particle_rings=rings,return_diagnostics=True)
    direct=score_so3_polar_ring_fft(volume,particles,frames,grid=grid)
    torch.testing.assert_close(direct,prepared)
    assert info["particle_resampling_batches"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA/ROCm")
def test_polar_harmonic_fp16_fp32_gpu_matches_float64_cpu():
    torch.manual_seed(329)
    v=_polar_phantom(16,torch.float32)
    particles=torch.fft.rfft2(torch.randn(2,16,16))
    params=torch.tensor([[10000.,25000.,.43,.0197,2.7e7,.1,1.2,0.,.2]]).repeat(2,1)
    shifts=torch.tensor([[.3,-.8],[1.1,.2]])
    cpu_grid=PolarRingGrid(16,bandlimit=7,n_phi=32,n_rings=8,radius=5)
    gpu_grid=PolarRingGrid(16,bandlimit=7,n_phi=32,n_rings=8,radius=5,device="cuda")
    frames=cpu_grid.fibonacci_frames(5)
    expected=PolarRingScorer(v,frames,cpu_grid,matrix_dtype=torch.float64).score(particles,params,shifts=shifts)
    for dtype in (torch.float32,torch.float16):
        actual=PolarRingScorer(v.cuda(),frames.cuda(),gpu_grid,matrix_dtype=dtype).score(particles.cuda(),params.cuda(),shifts=shifts.cuda())
        assert actual.dtype == torch.float32
        assert float((actual.cpu().double()-expected).norm()/expected.norm()) < (1e-3 if dtype==torch.float16 else 2e-5)


def test_ftk_rejects_different_grid_even_with_small_coordinate_error():
    grid=PolarRingGrid(16,bandlimit=4,n_phi=32,n_rings=4,radius=3,dtype=torch.float64)
    shifts=torch.zeros((3,2),dtype=torch.float64)
    wrong=grid.coords.reshape(-1,2).clone()
    wrong[0,0]+=1e-8
    ftk=PolarTranslationFTK(wrong,shifts,box_size=16,tolerance=1e-7,weights=grid.quadrature_weights.flatten())
    scorer=PolarRingScorer(_polar_phantom(16),grid=grid,n_views=1)
    with pytest.raises(ValueError,match="coordinates"):
        scorer.score(None,particle_rings=torch.ones((1,4,32),dtype=torch.complex128),translation_ftk=ftk)


def test_shared_fp16_exact_ties_rescore_entire_bank():
    from triton_cryoem.polar_ring_fft import score_shared_rotations_fp16_gemm
    v=torch.zeros((8,8,5),dtype=torch.complex64)
    coords=torch.tensor([[1.,0.],[2.,1.]])
    y=torch.ones((2,2),dtype=torch.complex64)
    rotations=torch.eye(3)[None].repeat(5,1,1)
    scores,info=score_shared_rotations_fp16_gemm(v,y,coords,rotations=rotations,
        shifts=torch.tensor([[0.,0.],[.1,.2]]),top_b=2,return_diagnostics=True)
    assert bool(info["rescored_mask"].all()) and bool((scores==0).all())
from triton_cryoem.polar_ring_fft import score_shared_rotations_fp16_gemm, _scaled_mm
from triton_cryoem.ab_initio import evaluate_ctf, fourier_coordinates, project_fourier, super_fibonacci_so3


def _gemm_problem(device="cpu"):
    gen = torch.Generator().manual_seed(1927)
    d, n, j = 16, 4, 13
    real = torch.randn((d, d, d), generator=gen) * 35
    volume = torch.fft.rfftn(real).to(device)
    rotations = super_fibonacci_so3(j, device=device)
    coords = fourier_coordinates(d, 5, device=device)
    shifts = torch.tensor([[0., 0.], [1.25, -0.75], [-1., 1.5]], device=device)
    params = torch.tensor([[12000., 26000., 0.43, .0197, 2.7e7, .1, 1.25, 0., .2]], device=device).repeat(n, 1)
    params[:, 2] += torch.arange(n, device=device) * .3
    ctf = evaluate_ctf(params, coords, d)
    signal = ctf * project_fourier(volume, rotations[:n], coords)
    noise = torch.complex(torch.randn(signal.shape, generator=gen), torch.randn(signal.shape, generator=gen)).to(device)
    noise *= (signal.abs().square().mean() / (1e-3 * noise.abs().square().mean())).sqrt()
    images = signal + noise
    weights = torch.linspace(.2, 2., len(coords), device=device)
    return volume, images, coords, params, rotations, shifts, weights


def _gemm_reference(volume, images, coords, params, rotations, shifts, weights):
    s = project_fourier(volume.to(torch.complex128), rotations.double(), coords)
    c = evaluate_ctf(params.double(), coords, volume.shape[0])
    theta = (2 * math.pi / volume.shape[0]) * (shifts.double()[:, :1] * coords.double()[:, 1]
                                               + shifts.double()[:, 1:] * coords.double()[:, 0])
    phase = torch.polar(torch.ones_like(theta), theta)
    a = (weights.double() * c * images.to(torch.complex128))[:, None] * phase
    return torch.einsum("nqk,jk->nqj", a.conj(), s).real - .5 * (weights.double() * c.square())[:, None, :] @ s.abs().square().T


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU unavailable"))])
def test_shared_fp16_astigmatic_low_snr_overflow_and_top_b(device, monkeypatch):
    import triton_cryoem.ab_initio as ab
    v, y, k, p, r, shifts, w = _gemm_problem(device)
    exact64 = _gemm_reference(v, y, k, p, r, shifts, w)
    calls = []
    original = ab.project_fourier
    def counted(*args, **kwargs):
        calls.append(len(args[1]))
        return original(*args, **kwargs)
    monkeypatch.setattr(ab, "project_fourier", counted)
    scores, info = score_shared_rotations_fp16_gemm(v, y, k, p, rotations=r,
        shifts=shifts, weights=w, top_b=4, return_diagnostics=True)
    assert calls == [len(r)]
    assert info["energy_gemm_count"] == 1
    assert info["max_unscaled_template_energy"] > 1e5
    assert scores.dtype == torch.float32 and torch.isfinite(scores).all()
    assert (scores.double() - exact64).norm() / exact64.norm() < 1e-3
    assert torch.equal(scores.flatten(1).topk(4).indices, exact64.flatten(1).topk(4).indices)
    assert info["rescored_count"] >= len(y) * 4


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU unavailable"))])
def test_scaled_matrix_certificate_broadcast_and_underflow(device):
    torch.manual_seed(782)
    a = torch.randn(2, 3, 129, device=device) * 8000
    b = torch.randn(1, 129, 7, device=device) * .003
    a[:, :, 0] = 1e-20
    b[:, 1, :] = 1e-22
    actual, error = _scaled_mm(a, b, return_error_bounds=True)
    truth = a.double() @ b.double()
    assert actual.shape == (2, 3, 7) and actual.dtype == torch.float32
    assert torch.all((actual.double() - truth).abs() <= error.double())
    zeros = _scaled_mm(torch.zeros_like(a), b)
    assert torch.count_nonzero(zeros) == 0


def test_shared_fp16_particle_specific_shifts_and_validation():
    v, y, k, p, r, shifts, w = _gemm_problem()
    ss = shifts[None].repeat(len(y), 1, 1)
    ss[1] += .21
    scores, info = score_shared_rotations_fp16_gemm(v, y, k, p, rotations=r,
        shifts=ss, weights=w, top_b=3, return_diagnostics=True)
    for n in range(len(y)):
        # Compare per-particle and shared shifts at identical GEMM shapes.
        # A one-image GEMM can change the FP32 accumulation order.
        shared = score_shared_rotations_fp16_gemm(v, y, k, p, rotations=r,
            shifts=ss[n], weights=w, top_b=3)
        torch.testing.assert_close(scores[n], shared[n], rtol=0, atol=0)

        single, other = score_shared_rotations_fp16_gemm(v, y[n:n+1], k, p[n:n+1],
            rotations=r, shifts=ss[n], weights=w, top_b=3, return_diagnostics=True)
        # Both products approximate the same prepared bank. Check all scores
        # against their combined error bounds and the rescored top three directly.
        delta = (scores[n].double() - single[0].double()).abs()
        limit = info["error_bounds"][n].double() + other["error_bounds"][0].double()
        assert torch.all(delta <= limit)
        batch_best = scores[n].flatten().topk(3)
        single_best = single.flatten().topk(3)
        reference = _gemm_reference(v, y[n:n+1], k, p[n:n+1], r, ss[n], w)
        assert (single.double() - reference).norm() < 1e-3 * reference.norm()
        assert torch.equal(batch_best.indices, reference.flatten().topk(3).indices)
        assert torch.equal(batch_best.indices, single_best.indices)
        torch.testing.assert_close(batch_best.values, single_best.values, rtol=1e-5, atol=4.)
    with pytest.raises(ValueError, match="nonnegative"):
        score_shared_rotations_fp16_gemm(v, y, k, p, rotations=r, weights=-w)
    with pytest.raises(ValueError, match="top_b"):
        score_shared_rotations_fp16_gemm(v, y, k, p, rotations=r, top_b=0)



from triton_cryoem.polar_ring_fft import (
    PolarTranslationFTK,
    anytime_confidence_sequence_prune,
    subspace_gaussian_prune,
)


def test_ftk_spectral_and_particle_score_certificates():
    torch.manual_seed(21)
    phi = torch.arange(32, dtype=torch.float64)*(2*math.pi/32)
    radii = torch.linspace(0.2, 7.0, 8, dtype=torch.float64)
    coords = torch.stack((radii[:, None]*phi.cos(), radii[:, None]*phi.sin()), -1).reshape(-1, 2)
    shifts = 0.3*torch.rand((35, 2), dtype=torch.float64)-0.15
    weights = radii[:, None].expand(-1, 32).reshape(-1)/32
    ftk = PolarTranslationFTK(coords, shifts, box_size=32, weights=weights, tolerance=1e-5)
    assert ftk.use_low_rank and ftk.rank < len(shifts)
    assert not ftk.coefficients.is_complex()
    exact = torch.exp((2j*math.pi/32)*(coords[:, 0:1]*shifts[:, 1]+coords[:, 1:2]*shifts[:, 0]))
    error = exact-ftk.reconstruct()
    measured = torch.linalg.matrix_norm(weights.sqrt()[:, None]*error, ord=2)
    assert measured <= ftk.certified_residual <= ftk.tolerance
    a = torch.randn((5, len(coords)), dtype=torch.complex128)
    g = torch.randn((7, len(coords)), dtype=torch.complex128)
    products = a[:, None].conj()*g[None]
    score_error = torch.einsum('njk,kq,k->njq', products, error, weights.to(torch.complex128)).real.abs()
    assert bool((score_error <= ftk.score_error_bound(a, g)).all())
    assert bool((error.abs().square()*weights[:, None]).sum(0).sqrt().le(ftk.column_error_bounds).all())


def test_ftk_crossover_direct_and_invalid_inputs():
    torch.manual_seed(22)
    coords = torch.randn((40, 2), dtype=torch.float64)*6
    shifts = torch.tensor([[0., 0.], [8., 3.], [-7., 6.]], dtype=torch.float64)
    ftk = PolarTranslationFTK(coords, shifts, box_size=24, tolerance=1e-14)
    assert not ftk.use_low_rank and ftk.rank == len(shifts)
    assert ftk.certified_residual == 0
    assert torch.equal(ftk.reconstruct(), ftk.basis.T)
    assert torch.equal(ftk.coefficients, torch.eye(3, dtype=torch.float64))
    with pytest.raises(ValueError, match='weights'):
        PolarTranslationFTK(coords, shifts, box_size=24, weights=torch.zeros(len(coords)))
    with pytest.raises(ValueError, match='tolerance'):
        PolarTranslationFTK(coords, shifts, box_size=24, tolerance=-1)


def test_subspace_deterministic_retains_top_b_and_interval_covers():
    torch.manual_seed(23)
    y = torch.randn(12, 29, dtype=torch.float64)
    h = torch.randn(17, 29, dtype=torch.float64)
    result = subspace_gaussian_prune(y, h, rank=5, top_b=3)
    exact = y@h.T - h.square().sum(-1)/2
    assert bool((result['lower'] <= exact).all())
    assert bool((exact <= result['upper']).all())
    assert bool(result['retained'].gather(1, exact.topk(3, dim=1).indices).all())
    full = subspace_gaussian_prune(y, h, rank=17, top_b=3)
    assert bool(full['retained'].gather(1, exact.topk(3, dim=1).indices).all())
    assert int(full['retained'].sum()) == 12*3


def test_subspace_gaussian_union_empirical_false_pruning():
    torch.manual_seed(24)
    d, m, trials, delta = 16, 19, 120, 0.05
    h = torch.randn(m, d, dtype=torch.float64)
    basis = torch.eye(d, dtype=torch.float64)[:, :4]
    true_signal = h[3]
    tau_star = true_signal[4:].norm()
    failures = 0
    for _ in range(trials):
        y = true_signal + torch.randn(d, dtype=torch.float64)
        result = subspace_gaussian_prune(y, h, basis=basis, tau_star=tau_star,
            noise_is_whitened_independent=True, delta=delta, top_b=2)
        exact = y@h.T-h.square().sum(-1)/2
        failures += not bool(result['retained'][exact.topk(2).indices].all())
        gaussian = tau_star*result['residual_norms'] + 0.5*result['residual_norms'].square() + result['residual_norms']*math.sqrt(2*math.log(2*m/delta))
        torch.testing.assert_close(result['gaussian_bound'], gaussian)
    assert failures/trials <= delta
    with pytest.raises(ValueError, match='hypothesis'):
        subspace_gaussian_prune(true_signal, h, basis=basis, tau_star=tau_star)


def test_anytime_randomized_frequencies_lazy_prunes_and_near_ties_finish():
    torch.manual_seed(25)
    x = torch.rand((1, 9, 128), dtype=torch.float64)*0.1
    x[:, :2] += 3
    loaded = []
    def loader(p, c, f):
        loaded.append(len(p)*len(f))
        return x[p[:, None], c[:, None], f[None]]
    result = anytime_confidence_sequence_prune(loader, n_particles=1,
        n_candidates=9, n_frequencies=128, bounds=(0., 3.1), top_b=2,
        delta=0.05, batch_size=8, seed=7)
    assert bool(result['retained'][0, :2].all())
    assert int(result['retained'].sum()) == 2
    assert result['evaluated_terms'] == sum(loaded) < result['exhaustive_terms']
    assert not torch.equal(result['frequency_order'], torch.arange(128))
    tied = torch.linspace(-1, 1, 97, dtype=torch.float64).expand(6, -1).clone()
    near = anytime_confidence_sequence_prune(tied, top_b=2, batch_size=7, seed=1)
    assert bool(near['retained'].all())
    assert bool(near['fully_evaluated'].all())
    torch.testing.assert_close(near['score_estimates'], tied.sum(-1), atol=1e-12, rtol=0)


def test_anytime_empirical_false_pruning_rate_and_bad_bounds():
    torch.manual_seed(26)
    x = torch.randn((15, 96), dtype=torch.float64)*0.5
    x[:3] += 0.8
    exact_top = x.sum(-1).topk(3).indices
    failures, trials, delta = 0, 120, 0.05
    for seed in range(trials):
        result = anytime_confidence_sequence_prune(x, top_b=3, delta=delta,
            bounds=(-3., 3.), batch_size=8, seed=seed)
        failures += not bool(result['retained'][exact_top].all())
    assert failures/trials <= delta
    with pytest.raises(ValueError, match='contain'):
        anytime_confidence_sequence_prune(x, bounds=(0., 0.))



# Integration contracts: coarse operators preserve reconstruction score units.
from triton_cryoem import ab_initio as _integration_a


def test_polar_operator_package_exports():
    import triton_cryoem as package
    from triton_cryoem import polar_ring_fft as operators
    for name in ("PolarRingGrid", "PolarRingScorer", "PolarTranslationFTK",
                 "score_so3_polar_ring_fft", "score_shared_rotations_fp16_gemm",
                 "subspace_gaussian_prune", "anytime_confidence_sequence_prune"):
        assert name in package.__all__
        assert getattr(package,name) is getattr(operators,name)


@pytest.mark.parametrize("method", ["fp16_gemm", "polar_fft"])
def test_new_coarse_methods_end_to_end(method):
    generator = torch.Generator().manual_seed(614)
    d = 8
    coords = _integration_a.fourier_coordinates(d,2)
    images = torch.complex(torch.randn((3,len(coords)),generator=generator),
                           torch.randn((3,len(coords)),generator=generator))
    ctf = torch.tensor([[11000.,19000.,.31,.0197,2.7e7,.1,1.4,4.,.2],
                        [18000.,9000.,-.62,.0197,2.7e7,.1,1.4,4.,.2],
                        [13000.,17000.,.83,.0197,2.7e7,.1,1.4,4.,.2]])
    config = _integration_a.AbInitioConfig(d,iterations=1,batch_size=3,
        n_global_rotations=8,top_b=2,coarse_search_method=method,device="cpu",
        backend="torch",initial_radius=2,final_radius=2,noise_std=.02,
        local_cone_radius_deg=0,local_step_deg=15,shift_half_width=0,
        global_shift_half_width=1,rotation_chunk_size=4,posterior_top_k=2)
    result = _integration_a.run_ab_initio_reconstruction(images,coords,ctf,config=config)
    assert torch.isfinite(result.volume_real).all()
    assert torch.isfinite(result.volume_fourier).all()
    assert result.rotations.shape == (3,3,3)
    assert result.shifts.shape == (3,2)
    assert result.diagnostics["bank_backends"] == [method]
    assert len(result.trajectory) == 1
    import json
    json.dumps(result.diagnostics)
    assert result.diagnostics["final_global_assignment"]
    assert not result.diagnostics["continuous_optimum_certified"]


def test_fp16_pose_search_preserves_distinct_rotation_top_b_and_shift_units():
    generator = torch.Generator().manual_seed(818)
    d = 12
    volume = torch.fft.rfftn(torch.randn((d,d,d),generator=generator))
    coords = _integration_a.fourier_coordinates(d,3)
    images = torch.complex(torch.randn((2,len(coords)),generator=generator),
                           torch.randn((2,len(coords)),generator=generator))
    rotations = _integration_a.super_fibonacci_so3(9)
    shifts = torch.tensor([[[0.,0.],[.25,-.75],[-.5,.4]],
                            [[.6,.2],[-.8,-.1],[0.,0.]]])
    ctf = torch.tensor([[11000.,19000.,.31,.0197,2.7e7,.1,1.4,4.,.2],
                        [18000.,9000.,-.62,.0197,2.7e7,.1,1.4,4.,.2]])
    kwargs = dict(rotations=rotations,shifts=shifts,top_b=3,
                  rotation_chunk_size=4,backend="torch",d0=16)
    expected = _integration_a.search_pose_bank(volume,images,coords,ctf,**kwargs)
    actual = _integration_a.search_pose_bank(volume,images,coords,ctf,
                                            method="fp16_gemm",**kwargs)
    torch.testing.assert_close(actual["indices"],expected["indices"])
    torch.testing.assert_close(actual["shifts"],expected["shifts"])
    torch.testing.assert_close(actual["scores"],expected["scores"],rtol=3e-5,atol=2e-3)
    import json
    json.dumps(actual["diagnostics"])
    assert actual["diagnostics"]["unique_rotation_gathers"] == 3
    assert actual["diagnostics"]["energy_gemm_count"] == 3
    assert actual["diagnostics"]["projected_rotations"] == len(rotations)


def test_polar_pose_search_returns_cartesian_rescored_expanded_poses():
    generator = torch.Generator().manual_seed(284)
    d = 8
    volume = torch.fft.rfftn(torch.randn((d,d,d),generator=generator))
    coords = _integration_a.fourier_coordinates(d,2)
    images = torch.complex(torch.randn((2,len(coords)),generator=generator),
                           torch.randn((2,len(coords)),generator=generator))
    shifts = torch.tensor([[0.,0.],[.4,-.7]])
    result = _integration_a.search_pose_bank(volume,images,coords,
        rotations=torch.eye(3)[None],shifts=shifts,top_b=2,method="polar_fft",backend="torch",d0=12)
    for n in range(2):
        slices = _integration_a.project_fourier(volume,result["rotations"][n],coords)
        phase = _integration_a._phase(coords,result["shifts"][n],12)
        expected = ((images[n,None]*phase-slices).abs().square()*_integration_a._beta(coords)).sum(-1)
        torch.testing.assert_close(result["scores"][n],expected,rtol=3e-5,atol=2e-3)
    import json
    json.dumps(result["diagnostics"])
    assert result["diagnostics"]["viewing_frame_count"] == 1
    assert result["diagnostics"]["rotation_count"] > 1
    assert not result["diagnostics"]["polar_cartesian_screening_certified"]


def test_polar_sparse_coordinates_fall_back_to_original_cartesian_bank():
    generator = torch.Generator().manual_seed(49)
    d = 12
    volume = torch.fft.rfftn(torch.randn((d,d,d),generator=generator))
    coords = _integration_a.fourier_coordinates(d,3)[1:]
    images = torch.complex(torch.randn((2,len(coords)),generator=generator),
                           torch.randn((2,len(coords)),generator=generator))
    rotations = _integration_a.super_fibonacci_so3(5)
    expected = _integration_a.search_pose_bank(volume,images,coords,
        rotations=rotations,top_b=2,backend="torch")
    actual = _integration_a.search_pose_bank(volume,images,coords,
        rotations=rotations,top_b=2,backend="torch",method="polar_fft")
    torch.testing.assert_close(actual["scores"],expected["scores"])
    torch.testing.assert_close(actual["indices"],expected["indices"])
    assert "complete Cartesian disk" in actual["diagnostics"]["fallback_reason"]
@pytest.mark.parametrize("method", ["fp16_gemm", "polar_fft"])
def test_new_coarse_methods_device_pool_preserves_ties_and_json_diagnostics(method):
    import json
    d = 8
    coords = _integration_a.fourier_coordinates(d,2)
    volume = torch.zeros((d,d,d//2+1),dtype=torch.complex64)
    images = torch.ones((2,len(coords)),dtype=torch.complex64)
    rotations = _integration_a.super_fibonacci_so3(5)
    options = dict(rotations=rotations,shifts=torch.tensor([[0.,0.],[.3,-.6]]),
                   top_b=2,backend="torch",rotation_chunk_size=3,method=method)
    single = _integration_a.search_pose_bank(volume,images,coords,**options)
    with _integration_a.DevicePool(("cpu","cpu")) as pool:
        multiple = _integration_a.search_pose_bank(volume,images,coords,pool=pool,**options)
    for key in ("indices","scores","shifts","rotations"):
        torch.testing.assert_close(multiple[key],single[key])
    json.dumps(multiple["diagnostics"])
    if method == "fp16_gemm":
        assert multiple["diagnostics"]["gathered_rotation_count"] == len(rotations)
        assert multiple["diagnostics"]["rescored_count"] == 2*2*len(rotations)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_fused_half_gather_matches_torch_friedel_stencil(ndim, interpolation):
    from triton_cryoem.polar_ring_fft import _gather_half, _gather_half_triton
    torch.manual_seed(183+ndim)
    d = 18
    shape = (3, d, d//2+1) if ndim == 2 else (d, d, d//2+1)
    spectrum = torch.randn(shape, dtype=torch.complex64)
    points = (torch.rand((107, ndim))*4-2)*d
    # Deliberately asymmetric stored boundary values test the stencil contract
    # itself rather than relying on input Hermitian symmetry to hide mistakes.
    points[:9, 0] = torch.tensor([-0.01, 0., 0.01, 8.99, 9., 9.01, -9.01, -9., -8.99])
    expected = _gather_half(spectrum, points, ndim, interpolation)
    actual = _gather_half_triton(spectrum.cuda(), points.cuda(), ndim, interpolation)
    assert actual is not None
    torch.testing.assert_close(actual.cpu(), expected, atol=8e-7, rtol=4e-6)
    assert _gather_half_triton(spectrum, points, ndim, interpolation) is None

