"""Direct planar banks, polar pose recovery, and Fourier adjoint contracts."""
import math

import pytest
import torch

from triton_cryoem.class2d import (PolarClass2D, PolarClass2DNormal, box_outer_window, class_center_shift,
    certified_shift_moments, class2d_backproject, posterior_shift_moments,
    adaptive_shift_grid, scorer_from_2d_templates)
from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer, _gather_half


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU unavailable"))]


def _templates(d=20, count=3, *, device="cpu", dtype=torch.float64):
    gen = torch.Generator().manual_seed(731)
    real = torch.randn((count, d, d), generator=gen, dtype=dtype).to(device)
    real *= box_outer_window(d, device=device, dtype=dtype)
    return torch.fft.rfft2(torch.fft.ifftshift(real, dim=(-2, -1))) / d


@pytest.mark.parametrize("device", DEVICES)
def test_2d_semicircle_bank_matches_3d_planar_slice(device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    t = _templates(count=1, device=device, dtype=dtype)
    d = t.shape[-2]
    grid = PolarRingGrid(d, bandlimit=5, n_phi=32, n_rings=7, radius=5,
                         device=device, dtype=dtype)
    planar = scorer_from_2d_templates(t, grid=grid, matrix_dtype=dtype)
    real = torch.zeros((d, d, d), device=device, dtype=dtype)
    real[0] = torch.fft.irfft2(t[0], s=(d, d))
    volume = torch.fft.rfftn(real)
    spatial = PolarRingScorer(volume, base_rotations=torch.eye(3, device=device,
        dtype=dtype)[None], grid=grid, matrix_dtype=dtype)
    tol = 2e-12 if device == "cpu" else 2e-5
    torch.testing.assert_close(planar._g, spatial._g, atol=tol, rtol=tol)
    torch.testing.assert_close(planar._h_even, spatial._h_even, atol=tol, rtol=tol)
    assert planar.template_kind == "2d_classes"


@pytest.mark.parametrize("device", DEVICES)
def test_2d_scores_match_rotated_shifted_ring_quadrature(device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    t = _templates(device=device, dtype=dtype)
    grid = PolarRingGrid(20, bandlimit=5, n_phi=32, n_rings=8, radius=5,
                         device=device, dtype=dtype)
    scorer = scorer_from_2d_templates(t, grid=grid, matrix_dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(51)
    y = torch.randn((2, 8, 32), device=device, dtype=torch.complex128 if dtype == torch.float64 else torch.complex64, generator=gen)
    c = torch.randn((2, 8, 32), device=device, dtype=dtype, generator=gen)
    w = torch.rand((2, 8, 32), device=device, dtype=dtype, generator=gen)
    shifts = torch.tensor([[0., 0.], [-1.5, 3.]], device=device, dtype=dtype)
    expected = torch.empty((2, 2, 3, 32), device=device, dtype=dtype)
    for q, shift in enumerate(shifts):
        phase = (2*math.pi/20)*(shift[0]*grid.coords[..., 1]+shift[1]*grid.coords[..., 0])
        shifted = y*torch.polar(torch.ones_like(phase), phase)
        for a in range(32):
            template = torch.roll(scorer.template_rings, -a, -1)
            cross = (shifted[:, None]*(c[:, None]*template[None]).conj()).real
            energy = (c[:, None]*template[None]).abs().square()
            expected[:, q, :, a] = ((cross-.5*energy)*w[:, None]*grid.quadrature_weights).sum((-1, -2))
    actual = scorer.score(None, particle_rings=y, ctf=c, weights=w, shifts=shifts)
    tol = 5e-12 if device == "cpu" else 2e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
def test_polar_normal_forward_and_real_adjoint(device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    t = _templates(device=device, dtype=dtype)
    grid = PolarRingGrid(20, radius=5, n_rings=8, bandlimit=5, n_phi=32,
                         device=device, dtype=dtype)
    op = PolarClass2DNormal(grid, len(t))
    rings = op.forward(t)
    scorer = scorer_from_2d_templates(t, grid=grid, matrix_dtype=dtype)
    tol = 2e-12 if device == "cpu" else 3e-5
    torch.testing.assert_close(rings, scorer.template_rings, atol=tol, rtol=tol)
    # Independent values on opposite semicircles exercise both adjoint branches.
    gen = torch.Generator(device=device).manual_seed(91)
    z = torch.randn(rings.shape, generator=gen, device=device, dtype=t.dtype)
    mult = t.real.new_full((t.shape[-1],), 2.)
    mult[0] = mult[-1] = 1.
    lhs = (rings.conj()*z).real.sum((-2, -1))
    rhs = ((t.conj()*op.adjoint(z)).real*mult).sum((-2, -1))
    torch.testing.assert_close(lhs, rhs, atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
def test_polar_statistics_reproduce_selected_estep_scores(device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    t = _templates(count=2, device=device, dtype=dtype)
    grid = PolarRingGrid(20, radius=5, n_rings=8, bandlimit=5, n_phi=32,
                         device=device, dtype=dtype)
    op = PolarClass2DNormal(grid, len(t))
    gen = torch.Generator(device=device).manual_seed(92)
    y, c = torch.randn((2, 2, 8, 32), generator=gen, device=device, dtype=t.dtype)
    w = torch.rand(y.shape, generator=gen, device=device, dtype=dtype)
    shifts = torch.randn((2, 3, 2), generator=gen, device=device, dtype=dtype)
    cls = torch.tensor([[1, 0, 1], [0, 0, 1]], device=device)
    angles = torch.tensor([[3, 16, 31], [25, 0, 7]], device=device)
    ht = t.real.new_tensor([[.2, .5, .1], [.4, .2, .6]])
    op.accumulate(y, c, w, cls, angles, shifts, ht, pose_chunk_size=3)
    scorer = scorer_from_2d_templates(t, grid=grid, matrix_dtype=dtype)
    scores = scorer.score(None, particle_rings=y, ctf=c, weights=w, shifts=shifts)
    selected = scores[torch.arange(2, device=device)[:, None], torch.arange(3, device=device), cls, angles]
    expected = torch.stack([(selected*ht)[cls == i].sum() for i in range(len(t))])
    rings = op.forward(t)
    terms = (op.cross*rings.conj()).real - .5*op.energy*rings.abs().square()
    tol = 2e-12 if device == "cpu" else 3e-5
    torch.testing.assert_close((terms*grid.quadrature_weights).sum((-2, -1)),
                               expected, atol=tol, rtol=tol)


def test_polar_pcg_rotated_fixed_point_and_regularized_residual():
    grid = PolarRingGrid(20, radius=5, n_rings=10, bandlimit=7, n_phi=32, dtype=torch.float64)
    op = PolarClass2DNormal(grid, 1)
    r2 = (torch.fft.fftfreq(20)*20)[:, None].square() + torch.arange(11).square()
    band = (r2 > 0) & (r2 <= grid.radius**2)
    truth = _templates(count=1)*band
    # A 33.75 degree rotation falls off the Cartesian sampling lattice.
    scorer = scorer_from_2d_templates(truth, grid=grid, matrix_dtype=torch.float64)
    y = torch.roll(scorer.template_rings, -3, -1)
    op.accumulate(y, 1., 1., torch.tensor([[0]]), torch.tensor([[3]]),
                  truth.real.new_zeros((1, 1, 2)), truth.real.new_ones((1, 1)))
    fixed, _ = op.solve(truth, 0.)
    torch.testing.assert_close(fixed, truth, atol=2e-12, rtol=2e-12)
    fit, rel = op.solve(torch.zeros_like(truth), 1.5, iterations=10, rtol=1e-8)
    q = grid.quadrature_weights
    rhs = op.adjoint(q*op.cross)*band
    residual = rhs - op.adjoint(q*op.energy*op.forward(fit))*band - 1.5*fit
    assert residual.norm() < 1e-4*rhs.norm()
    assert rel.max() < 1e-4
    assert torch.count_nonzero(fit[:, ~band]) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_noisy_planar_class_angle_and_shift_recovery(device, monkeypatch):
    dtype = torch.float64 if device == "cpu" else torch.float32
    t = _templates(device=device, dtype=dtype)
    # GPU dimensions select the same fused WMMA summary as the 3D operator.
    grid = PolarRingGrid(20, bandlimit=15, n_phi=64, n_rings=12, radius=6,
                         device=device, dtype=dtype)
    model = PolarClass2D(t, grid=grid, matrix_dtype=dtype)
    shifts = torch.tensor([[0., 0.], [-1.5, 3.], [3., -1.5]], device=device, dtype=dtype)
    class_id = torch.tensor([0, 1, 2], device=device)
    alpha_id = torch.tensor([7, 16, 41], device=device)
    y = torch.stack([torch.roll(model.scorer.template_rings[c], -int(a), -1)
                     for c, a in zip(class_id, alpha_id)])
    phase = (2*math.pi/20)*(shifts[:, 0, None, None]*grid.coords[..., 1]
                           +shifts[:, 1, None, None]*grid.coords[..., 0])
    gen = torch.Generator(device=device).manual_seed(887)
    y = y*torch.polar(torch.ones_like(phase), -phase)+.01*torch.randn(y.shape,
        device=device, dtype=y.dtype, generator=gen)
    prepared = model.prepare_observations(None, particle_rings=y, shifts=shifts)
    monkeypatch.setattr(model.scorer, "score", lambda *a, **kw: pytest.fail("dense scorer called"))
    summary, diagnostics = model.score_online_lse(None, prepared_observations=prepared,
        topk=1, shift_log_prior=torch.zeros(3, device=device, dtype=dtype), return_diagnostics=True)
    ci, ai, ss = model.decode_poses(summary, shifts)
    assert torch.equal(ci[:, 0], class_id)
    assert torch.equal(ai[:, 0], alpha_id)
    torch.testing.assert_close(ss[:, 0], shifts)
    if device == "cuda":
        assert diagnostics["fused_dft_online"]
        assert diagnostics["peak_score_elements"] == 0


def test_adaptive_grid_area_prior_and_edge():
    centers = torch.tensor([[0.,0.], [24.,-24.]], dtype=torch.float64)
    wide = torch.tensor([False,True])
    coarse, _, edge = adaptive_shift_grid(centers,wide,refine=False)
    assert coarse.shape == (2,289,2) and edge.sum(1).tolist() == [64,64]
    assert coarse.abs().amax((1,2)).tolist() == [24.,32.]
    fine, lp, boundary = adaptive_shift_grid(centers,wide,refine=True)
    assert fine.shape == (2,361,2)
    for row in fine:
        assert row.unique(dim=0).shape == row.shape
    torch.testing.assert_close(lp.exp().sum(1), torch.ones_like(lp[:,0]))
    # Undo Gaussian density to inspect the represented quadrature area.
    area = (lp + fine.square().sum(-1)/200.).exp()
    area = area/area[:,:1]
    torch.testing.assert_close(area.sum(1), torch.full_like(area[:,0],289.))
    torch.testing.assert_close((area*boundary).sum(1), torch.full_like(area[:,0],64.))


@pytest.mark.parametrize("device", DEVICES)
def test_unperturbed_angle_marginals_match_dense_chunks(device):
    dt = torch.float64 if device == "cpu" else torch.float32
    t = _templates(count=4,device=device,dtype=dt)
    grid = PolarRingGrid(20,bandlimit=15,n_phi=64,n_rings=12,radius=6,device=device,dtype=dt)
    model = PolarClass2D(t,grid=grid,matrix_dtype=dt)
    shifts = torch.tensor([[[0.,0.],[2.,-3.],[1.,0.]],[[1.,-1.],[0.,0.],[3.,1.]]],
                          device=device,dtype=dt)
    lp = (-shifts.square().sum(-1)/10).log_softmax(1)
    data = t[:2]*.01
    ref = model.scorer.score(data,shifts=shifts).double().logsumexp(-1)+lp[:,:,None]
    (summary, rows), info = model.score_online_lse(data,shifts=shifts,
        shift_log_prior=lp,gumbel_seed=12,topk=5,shift_chunk_size=2,view_chunk_size=2,
        return_pose_marginals=True,return_diagnostics=True)
    tol = 5.e-5 if device == "cuda" else 1.e-10
    torch.testing.assert_close(rows.double(), ref, atol=tol, rtol=tol)
    torch.testing.assert_close(rows.double().logsumexp((1,2)), summary.lse, atol=tol, rtol=tol)
    assert info["score_chunks"] == 4


@pytest.mark.parametrize("device", DEVICES)
def test_quarter_turn_wiener_recovers_self_conjugate_column(device):
    d = 20
    data = _templates(d=d,count=1,device=device)
    ids = torch.zeros((1,1),device=device,dtype=torch.long)
    num,den = class2d_backproject(data,1.,1.,ids,ids+1,data.real.new_zeros((1,1,2)),
        data.real.new_ones((1,1)),n_classes=1,n_angles=4)
    torch.testing.assert_close(den,torch.ones_like(den))
    # Under a positive quarter turn, (kx,0) maps to (0,ky).
    result = num/(den+1)
    torch.testing.assert_close(result[0,1:d//2,0],data[0,0,1:d//2]/2)
    torch.testing.assert_close(result[0,1:,0],result[0,1:,0].flip(0).conj())


def test_adaptive_product_rejects_non_grid_and_duplicate_coarse_slots():
    pytest.importorskip("triton")
    from triton_cryoem._polar_shift_wmma import _adaptive_product
    shifts, _, _ = adaptive_shift_grid(torch.tensor([[5., -9.], [-37., 29.]]),
                                       torch.tensor([False, True]), refine=True)
    coarse, local = _adaptive_product(shifts)
    sy, sx, _, dest, count = coarse
    assert count == 280
    for i in range(len(shifts)):
        slots = dest[:, i].flatten().long()
        keep = slots >= 0
        assert keep.sum() == count
        torch.testing.assert_close(torch.cartesian_prod(sy[i], sx[i])[keep],
                                   shifts[i, slots[keep]])
        torch.testing.assert_close(torch.cartesian_prod(local[0][i], local[1][i]),
                                   shifts[i, count:])
    for index in (0, 280):
        bad = shifts.clone()
        bad[1, index, 0] += .125
        assert _adaptive_product(bad) is None
    shifts[0, 0] = shifts[0, 1]
    assert _adaptive_product(shifts) is None


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(),
                    reason="requires ROCm WMMA")
def test_adaptive_wmma_packed_tiles_match_cartesian():
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    from triton_cryoem._polar_shift_wmma import prepare_shifted_cross
    from triton_cryoem.polar_ring_fft import _resample_shifted_particles
    gen = torch.Generator(device="cuda").manual_seed(10335)
    raw = torch.fft.rfft2(torch.randn(3, 128, 128, device="cuda", generator=gen))
    grid = PolarRingGrid(128, radius=12, n_rings=24, n_phi=256, bandlimit=63, device="cuda")
    model = PolarClass2D(raw, grid=grid, matrix_dtype=torch.float16)
    shifts, _, _ = adaptive_shift_grid(raw.real.new_tensor([[4., -8.], [-34., 31.], [0., 0.]]),
                                       torch.tensor([False, True, False], device="cuda"), refine=True)
    weights = torch.randn(3, 24, 256, device="cuda", generator=gen)
    tiles = prepare_shifted_cross(raw, weights, grid, shifts, 64)
    assert [(lo, hi) for lo, hi, _ in tiles] == [(i, min(361, i+64)) for i in range(0, 361, 64)]

    def unpack(bank):
        return bank["packed"].float() * bank["scale"][..., None]

    for lo, hi, actual in tiles:
        rings = _resample_shifted_particles(raw, shifts[:, lo:hi], grid)
        expected = model.scorer._prepare_cross_harmonics(weights[:, None] * rings)
        a, b = unpack(actual), unpack(expected)
        assert ((a-b).norm(dim=(0, 2)) / b.norm(dim=(0, 2))).max() < .002


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires fused GPU scorer")
def test_fp16_global_search_recovers_large_blind_shifts():
    d = 128
    freq = torch.fft.fftfreq(d, device="cuda")*d
    y,x = torch.meshgrid(freq, freq, indexing="ij")
    def blob(cx, cy, radius):
        return torch.exp(-((x-cx).square()+(y-cy).square())/(2*radius**2))
    target = blob(-9,4,3)+.7*blob(12,-5,2)+.8*blob(4,12,3)
    refs = torch.fft.rfft2(torch.stack([target, blob(-9,4,3)+blob(-4,-8,3)]))
    truth = [(0,0), (18,-15), (-24,9), (28,-4)]
    images = torch.fft.rfft2(torch.stack([torch.roll(target,s,(0,1)) for s in truth]))
    grid = PolarRingGrid(d,radius=16,n_rings=32,n_phi=256,bandlimit=63,device="cuda")
    model = PolarClass2D(refs,grid=grid,matrix_dtype=torch.float16)
    shifts, lp, edge = adaptive_shift_grid(target.new_zeros((4,2)),
        torch.tensor([False,False,False,True],device="cuda"),refine=True)
    precision = torch.full_like(grid.coords[...,0],200./(target.square().sum()*d*d))
    (summary,rows),info = model.score_online_lse(images,shifts=shifts,weights=precision,
        shift_chunk_size=64,topk=15,gumbel_seed=10335060,shift_log_prior=lp,
        return_pose_marginals=True,return_diagnostics=True)
    assert info["fused_dft_online"]
    p = rows.logsumexp(2).softmax(1)
    torch.testing.assert_close(shifts[torch.arange(4,device="cuda"),p.argmax(1)],
                               target.new_tensor(truth))
    assert (rows.logsumexp(1).argmax(1)==0).all()
    assert (p*edge).sum(1).gt(.05).tolist() == [False,False,True,False]
    torch.testing.assert_close(rows.double().logsumexp((1,2)),summary.lse,atol=2e-5,rtol=0)


def test_outer_window_preserves_entire_negative_interior():
    for ndim in (2, 3):
        d = 32
        window = box_outer_window(d, ndim)
        x = torch.arange(d)-d//2
        radius = sum(k.square() for k in torch.meshgrid(*([x]*ndim), indexing="ij")).sqrt()
        assert torch.equal(window[radius <= .85*d/2], torch.ones_like(window[radius <= .85*d/2]))
        assert torch.count_nonzero(window[radius >= .98*d/2]) == 0
        density = -torch.ones((d,)*ndim)
        assert bool(((density*window)[radius <= .85*d/2] == -1).all())


def test_local_centroid_rejects_outer_peak_before_threshold_and_keeps_shift_limit():
    from triton_cryoem.protein_size import protein_diameter_angstrom, size_support_fractions

    template, core = size_support_fractions(diameter_angstrom=protein_diameter_angstrom(50),
                                             box_angstrom=128 * 1.072)
    def window(bounds):
        return box_outer_window(128, inner_fraction=bounds[0], outer_fraction=bounds[1])

    support, centroid = window(template), window(core)
    assert support[64, 84] == 1 and 0 < support[64, 90] < .25
    assert support[64, 93] == 0 and centroid[64, 90] == 0
    maps = torch.zeros(3, 128, 128)
    maps[0, 61, 60] = 1.
    maps[0, 69, 90] = 50.  # Outside centroid support, inside the template taper.
    maps[0, 64, 65] = -10.
    maps[1, 53, 31] = 1.  # No central mass.
    maps[2, 66, 65] = 1.
    shift = class_center_shift(maps, centroid, positive_centroid=True, max_shift_px=4.)
    torch.testing.assert_close(shift, torch.tensor([[2.4, 3.2], [0., 0.], [-2., -1.]]))


def test_local_centroid_corrects_cancelling_side_lobe():
    from triton_cryoem.protein_size import protein_diameter_angstrom, size_support_fractions

    _, (inner, outer) = size_support_fractions(diameter_angstrom=protein_diameter_angstrom(50),
                                               box_angstrom=128 * 1.072)
    local = box_outer_window(128, inner_fraction=inner, outer_fraction=outer)
    y, x = torch.meshgrid(torch.arange(-64., 64.), torch.arange(-64., 64.), indexing="ij")
    core = torch.exp(-((x+5.42)**2 + (y+1.67)**2) / 18.)
    side = .658 * torch.exp(-((x-26)**2 + (y-5)**2) / 18.)
    def shift(window):
        return class_center_shift((core + side)[None], window,
                                  positive_centroid=True, max_shift_px=4.)[0]

    assert shift(box_outer_window(128)).norm() < .5
    torch.testing.assert_close(shift(local), torch.tensor([1.18, 3.82]), atol=.05, rtol=0.)


def test_shift_moments_and_empty_mass_validation():
    shifts = torch.tensor([[[1., 2.], [3., 4.]]], dtype=torch.float64)
    mean, sigma = posterior_shift_moments(shifts, torch.tensor([[1., 3.]], dtype=torch.float64))
    torch.testing.assert_close(mean, torch.tensor([[2.5, 3.5]], dtype=torch.float64))
    torch.testing.assert_close(sigma, torch.full((1, 2), math.sqrt(.75), dtype=torch.float64))
    with pytest.raises(ValueError, match="positive mass"):
        posterior_shift_moments(shifts, torch.zeros((1, 2)))


def test_sharp_shift_certificate_accepts_exhaustive_low_ess_and_bounds_tail():
    support = torch.tensor([[-24.,-24.],[-24.,24.],[24.,-24.],[24.,24.]],dtype=torch.float64)
    selected = torch.tensor([[[1.5,-2.]]],dtype=torch.float32)
    result = certified_shift_moments(selected,torch.tensor([[.999]],dtype=torch.float64).log(),support)
    # One selected pose has ESS=1 but captures99.9% of exact posterior mass.
    assert bool(result['certified'][0])
    farthest2 = (support-selected[0,0].double()).square().sum(-1).max()
    torch.testing.assert_close(result['sigma_upper'].square(),(.001*farthest2/2).reshape(1))
    torch.testing.assert_close(result['mean'],selected[:,0].double())
    assert result['sigma_upper'].dtype == torch.float64


def test_five_percent_unseen_edge_mass_cannot_certify_tight_center():
    support = torch.tensor([[-24.,-24.],[24.,24.]],dtype=torch.float64)
    result = certified_shift_moments(torch.zeros(1,1,2),
        torch.tensor([[.95]],dtype=torch.float64).log(),support,min_captured_mass=.94)
    # The observed shift spread is zero, yet the unseen5% can produce sigma>5px.
    assert not bool(result['certified'][0])
    torch.testing.assert_close(result['sigma_upper'],torch.tensor([math.sqrt(.05*576)],dtype=torch.float64))
    actual_mean = .05*support[1]
    actual_variance = (.95*actual_mean.square().sum()+.05*(support[1]-actual_mean).square().sum())/2
    assert actual_variance <= result['sigma_upper'][0].square()
    assert actual_mean.norm() <= result['tail_mean_error_bound'][0]


def test_shift_certificate_exact_full_moments_and_per_particle_translation():
    base = torch.tensor([[[-1.,2.],[3.,-2.],[0.,1.]]],dtype=torch.float64)
    p = torch.tensor([[.2,.3,.5]],dtype=torch.float64)
    offset = torch.tensor([[0.,0.],[11.,-7.]],dtype=torch.float64)
    selected = base+offset[:,None]
    result = certified_shift_moments(selected,p.log().expand(2,-1),selected,min_captured_mass=.99)
    expected_mean = (p[...,None]*base).sum(1)
    expected_variance = (p[...,None]*(base-expected_mean[:,None]).square()).sum((1,2))/2
    torch.testing.assert_close(result['mean'],expected_mean+offset)
    torch.testing.assert_close(result['sigma_upper'].square(),expected_variance.expand(2))
    torch.testing.assert_close(result['tail_mean_error_bound'],torch.zeros(2,dtype=torch.float64),atol=1e-14,rtol=0)
    assert bool(result['certified'].all())


def test_shift_certificate_handles_zero_mass_and_rejects_invalid_probabilities():
    selected = torch.zeros(1,2,2)
    support = torch.tensor([[-1.,-1.],[1.,1.]])
    empty = certified_shift_moments(selected,torch.full((1,2),-torch.inf),support)
    assert not bool(empty['certified'][0])
    assert bool(torch.isfinite(empty['mean']).all())
    with pytest.raises(ValueError,match='exceed total mass'):
        certified_shift_moments(selected,torch.zeros(1,2),support)
    with pytest.raises(ValueError,match='finite'):
        certified_shift_moments(selected,torch.tensor([[float('nan'),-1.]]),support)


@pytest.mark.parametrize("device", DEVICES)
def test_class2d_cartesian_backproject_is_real_adjoint(device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    d = 12
    template = _templates(d=d, count=1, device=device, dtype=dtype)[0]
    data = _templates(d=d, count=2, device=device, dtype=dtype)[1:]
    gridk = torch.fft.fftfreq(d, device=device, dtype=dtype)*d
    yy, xx = torch.meshgrid(gridk, torch.arange(d//2+1, device=device, dtype=dtype), indexing="ij")
    ai, na = 3, 19
    angle = 2*math.pi*ai/na
    coords = torch.stack((math.cos(angle)*xx-math.sin(angle)*yy,
                          math.sin(angle)*xx+math.cos(angle)*yy), -1)
    shift = data.real.new_tensor([[[1.2, -2.3]]])
    phase = (2*math.pi/d)*(shift[0, 0, 0]*yy+shift[0, 0, 1]*xx)
    ctf = data.real.new_tensor(.7)
    pred = _gather_half(template, coords, 2, "linear")*ctf*torch.polar(torch.ones_like(phase), -phase)
    weight = data.real.new_tensor(.31)
    num, den = class2d_backproject(data, ctf, 1., torch.zeros((1, 1), device=device, dtype=torch.long),
        torch.full((1, 1), ai, device=device, dtype=torch.long), shift, weight.reshape(1, 1), n_classes=1, n_angles=na)
    multiplicity = torch.full_like(data.real[0], 2)
    multiplicity[:, 0] = multiplicity[:, -1] = 1
    lhs = ((pred.conj()*data[0]).real*multiplicity*weight).sum()
    rhs = ((template.conj()*num[0]).real*multiplicity).sum()
    tol = 5e-13 if device == "cpu" else 3e-6
    torch.testing.assert_close(lhs, rhs, rtol=tol, atol=tol)
    assert bool((den >= 0).all())


def test_class2d_backproject_identity_and_wiener_keep_negative_density():
    data = _templates(d=12, count=1)
    zeros = torch.zeros((1, 1), dtype=torch.long)
    num, den = class2d_backproject(data, 1., 1., zeros, zeros, torch.zeros((1, 1, 2)),
        torch.ones((1, 1)), n_classes=1, n_angles=16)
    torch.testing.assert_close(num, data)
    torch.testing.assert_close(den, torch.ones_like(den))
    real = torch.fft.irfft2(num/(den+.1))
    assert float(real.min()) < 0


@pytest.mark.parametrize("device", DEVICES)
def test_class2d_masked_precision_matches_full_coordinate_adjoint(device, monkeypatch):
    dtype = torch.float64 if device == "cpu" else torch.float32
    data = _templates(d=18,count=3,device=device,dtype=dtype)
    n,d,dh = data.shape
    yy,xx = torch.meshgrid(torch.fft.fftfreq(d,device=device,dtype=dtype)*d,
        torch.arange(dh,device=device,dtype=dtype),indexing="ij")
    precision = (xx.square()+yy.square() <= 4).to(dtype)[None].repeat(n,1,1)
    # Active-bin support can differ across particles and need not be radial.
    precision[0,5,4],precision[1,9,9],precision[2,13,0] = .3,.7,1.2
    precision[1,:2,:2] = 0
    ctf = (1+xx/20-yy/31)[None].expand_as(precision)
    classes = torch.tensor([[0,1,0],[1,0,1],[1,1,0]],device=device)
    angles = torch.tensor([[2,3,7],[5,11,4],[12,8,1]],device=device)
    shifts = torch.arange(18,device=device,dtype=dtype).reshape(3,3,2)/7-1
    probability = torch.tensor([[.1,.3,.6],[.4,.2,.4],[.3,.3,.4]],device=device,dtype=dtype)
    observed_widths = []
    original_polar = torch.polar
    def observe_phase(magnitude,phase):
        observed_widths.append(phase.shape[-1])
        return original_polar(magnitude,phase)
    monkeypatch.setattr(torch,"polar",observe_phase)
    options = dict(n_classes=2,n_angles=19,pose_chunk_size=4)
    compact = class2d_backproject(data,ctf,precision,classes,angles,shifts,probability,**options)
    active_count = int((precision != 0).any(0).sum())
    assert observed_widths and set(observed_widths) == {active_count}
    assert active_count < d*dh//4
    observed_widths.clear()
    # Force every detector coordinate through the full computation. Zero CTF
    # instead of zero precision suppresses exactly the same numerator/normal
    # terms, so this is an independent equivalent way to express the mask.
    full = class2d_backproject(data,torch.where(precision != 0,ctf,0),
        torch.where(precision != 0,precision,1),classes,angles,shifts,probability,**options)
    assert set(observed_widths) == {d*dh}
    tolerance = 2e-12 if device == "cpu" else 2e-5
    for actual,expected in zip(compact,full):
        torch.testing.assert_close(actual,expected,atol=tolerance,rtol=tolerance)
    zero = class2d_backproject(data,ctf,torch.zeros_like(precision),classes,angles,
        shifts,probability,**options)
    assert all(torch.count_nonzero(x) == 0 for x in zero)


@pytest.mark.parametrize("device", DEVICES)
def test_fp16_planar_bank_never_builds_a_3d_volume(device, monkeypatch):
    from triton_cryoem import polar_template_builder as builder
    from triton_cryoem import polar_ring_fft as polar
    t = _templates(d=24, count=4, device=device, dtype=torch.float32)
    grid = PolarRingGrid(24, bandlimit=15, n_phi=64, n_rings=14, radius=7,
                         device=device, dtype=torch.float32)
    def forbidden(*args, **kwargs):
        pytest.fail("planar constructor entered a 3D template builder")
    monkeypatch.setattr(builder, "prepare_oversampled_volume", forbidden)
    monkeypatch.setattr(builder, "build_polar_template_bank", forbidden)
    monkeypatch.setattr(polar, "_resample_volume", forbidden)
    fp16 = scorer_from_2d_templates(t, grid=grid, matrix_dtype=torch.float16)
    fp32 = scorer_from_2d_templates(t, grid=grid, matrix_dtype=torch.float32)
    y = fp32.resample_particles(t[:2])
    half_scores = fp16.score(None, particle_rings=y)
    ref_scores = fp32.score(None, particle_rings=y)
    assert (half_scores-ref_scores).norm()/ref_scores.norm() < .002
    if device == "cuda":
        assert fp16.use_fused_builder
        assert fp16._cross_bank["packed"].shape == (16, 14, 8)
        assert fp16._cross_bank["packed"].dtype == torch.float16
