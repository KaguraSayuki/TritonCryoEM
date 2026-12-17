"""Numerical contracts for zero-reference reconstruction.

Fixed-map assignment tests below measure the search operator, not unknown-map
recovery.  The unknown-map smoke test checks reproducibility and finite updates;
it does not establish a global optimum or an orientation-accuracy guarantee.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from triton_cryoem import ab_initio as a
from triton_cryoem.symmetry import build_point_group, fold_poses_to_asymmetric_unit


@pytest.mark.parametrize("bad", [-1,True,1.5])
def test_recenter_interval_validation(bad):
    with pytest.raises(ValueError,match="recenter_interval"):
        a.AbInitioConfig(box_size=16,recenter_interval=bad)


def test_periodic_recenter_preserves_support_and_crossing_boundary():
    d = 32
    axis = torch.arange(d,dtype=torch.float64)
    distance = torch.remainder(axis-30.5+d/2,d)-d/2
    rho = torch.exp(-(distance[:,None,None]**2+distance[None,:,None]**2+distance[None,None,:]**2)/8)
    volume = torch.fft.rfftn(torch.fft.ifftshift(rho))
    k = torch.fft.fftfreq(d)*d
    z,y,x = torch.meshgrid(k,k,torch.arange(d//2+1,dtype=k.dtype),indexing="ij")
    support = x*x+y*y+z*z < 100
    volume *= support
    centered,shift = a.recenter_fourier_volume(volume)
    torch.testing.assert_close(shift,torch.full((3,),-14.5,dtype=shift.dtype),atol=.02,rtol=0)
    torch.testing.assert_close(centered.abs(),volume.abs(),atol=1e-12,rtol=1e-12)
    assert torch.count_nonzero(centered[~support]) == 0
    again,residual = a.recenter_fourier_volume(centered)
    assert residual.abs().max() < .02
    torch.testing.assert_close(again.abs(),volume.abs(),atol=1e-12,rtol=1e-12)


def test_recenter_ignores_untrained_high_frequency_noise():
    d = 32
    axis = torch.arange(d,dtype=torch.float64)-23
    rho = torch.exp(-(axis[:,None,None]**2+axis[None,:,None]**2+axis[None,None,:]**2)/12)
    volume = torch.fft.rfftn(torch.fft.ifftshift(rho))
    k = torch.fft.fftfreq(d)*d
    z,y,x = torch.meshgrid(k,k,torch.arange(d//2+1,dtype=k.dtype),indexing="ij")
    low = x*x+y*y+z*z <= 36
    noise = torch.fft.rfftn(torch.randn((d,)*3,generator=torch.Generator().manual_seed(23),dtype=torch.float64))
    noisy = volume*low+noise*(~low)*100
    _,expected = a.recenter_fourier_volume(volume*low,radius=6)
    _,actual = a.recenter_fourier_volume(noisy,radius=6)
    torch.testing.assert_close(actual,expected,atol=1e-10,rtol=0)
    assert actual.abs().min() > 6


def test_solvent_baseline_support_is_invariant_to_zero_dc_convention():
    rho = torch.zeros((16,)*3,dtype=torch.float64)
    rho[8,8,8],rho[8,8,9] = 2.,-1.
    expected = rho.clone();expected[8,8,9] = -.1
    physical = _fourier(rho)
    zero_dc = physical.clone();zero_dc[0,0,0] = 0
    offset = physical.clone();offset[0,0,0] += 100*16**3
    for volume in (physical,zero_dc,offset):
        result = a.apply_spherical_support(volume,4,2,.1,zero_dc=False)
        actual = torch.fft.fftshift(torch.fft.irfftn(result,s=(16,)*3))
        torch.testing.assert_close(actual,expected,atol=2e-13,rtol=1e-12)
    truncated = a.apply_spherical_support(zero_dc,4,2,.1,frequency_radius=3)
    k = torch.fft.fftfreq(16)*16
    z,y,x = torch.meshgrid(k,k,torch.arange(9,dtype=k.dtype),indexing="ij")
    assert torch.count_nonzero(truncated[x*x+y*y+z*z>9]) == 0
    assert truncated[0,0,0] == 0


def test_support_centroid_ignores_large_outer_solvent_peak():
    d=32;axis=torch.arange(d,dtype=torch.float64)-d//2
    z,y,x=torch.meshgrid(axis,axis,axis,indexing="ij")
    rho=torch.exp(-((x-2)**2+(y+1)**2+(z-1)**2)/3)
    outside=rho.clone();outside[2,2,2]=10000
    _,expected=a.recenter_fourier_volume(_fourier(rho),support_radius=8)
    _,actual=a.recenter_fourier_volume(_fourier(outside),support_radius=8)
    torch.testing.assert_close(actual,expected,atol=1e-9,rtol=0)


@pytest.mark.parametrize("kwargs",[{'support_radius':0},{'support_radius':7,'support_soft_edge':2},
                                  {'support_soft_edge':-1},{'solvent_clamp_negative':-0.1},
                                  {'solvent_clamp_negative':1.1}])
def test_support_configuration_validation(kwargs):
    with pytest.raises(ValueError):a.AbInitioConfig(box_size=16,**kwargs)


def test_alignment_whitening_keeps_mstep_observations_raw_and_shift_bases(monkeypatch):
    coords=a.fourier_coordinates(16,3)
    data=torch.randn((2,len(coords)),generator=torch.Generator().manual_seed(51),dtype=torch.complex64)
    bases=torch.tensor([[4.,-3.],[-2.,5.]])
    cfg=a.AbInitioConfig(box_size=16,iterations=1,batch_size=2,n_global_rotations=8,top_b=1,
        initial_radius=3,final_radius=3,device='cpu',backend='torch',coarse_search_method='polar_fft',
        local_step_deg=0,local_cone_radius_deg=0,shift_half_width=0,global_shift_half_width=0,
        posterior_top_k=1,final_global_assignment=False)
    observed=[];gradient=a._gradient
    def capture(volume,y,*args,**kwargs):
        observed.append(y.clone());return gradient(volume,y,*args,**kwargs)
    monkeypatch.setattr(a,'_gradient',capture)
    for precision in (None,torch.tensor([0.,0.,.5,2.,1.,1.,1.,1.,1.])):
        result=a.run_ab_initio_reconstruction(data,coords,config=cfg,base_shifts=bases,alignment_precision=precision)
        torch.testing.assert_close(result.shifts,bases,atol=0,rtol=0)
    torch.testing.assert_close(observed[0],observed[1],atol=0,rtol=0)


def test_checkpoint_resume_preserves_rng_momentum_and_particle_assignments():
    import copy
    coords=a.fourier_coordinates(16,3)
    images=torch.randn((5,len(coords)),generator=torch.Generator().manual_seed(19),dtype=torch.complex64)
    cfg=a.AbInitioConfig(box_size=16,iterations=4,batch_size=3,n_global_rotations=8,top_b=1,
        initial_radius=3,final_radius=3,device='cpu',backend='torch',local_step_deg=0,
        local_cone_radius_deg=0,shift_half_width=0,global_shift_half_width=0,posterior_top_k=1,
        recenter_interval=1,support_radius=4,support_soft_edge=2,solvent_clamp_negative=.1,
        final_global_assignment=False)
    saved=[]
    def checkpoint(state):
        if state['next_iteration']==2:saved.append(copy.deepcopy(state))
    full=a.run_ab_initio_reconstruction(images,coords,config=cfg,state_callback=checkpoint)
    resumed=a.run_ab_initio_reconstruction(images,coords,config=cfg,resume_state=saved[0])
    for key in ('volume_fourier','rotations','shifts'):
        torch.testing.assert_close(getattr(resumed,key),getattr(full,key),atol=0,rtol=0)
    assert len(resumed.trajectory)==len(full.trajectory)==4


def test_skip_final_assignment_avoids_full_dataset_reads(monkeypatch):
    coords = a.fourier_coordinates(16,3)
    data = torch.randn((7,len(coords)),generator=torch.Generator().manual_seed(9),dtype=torch.complex64)
    calls = []
    def loader(ids,active):
        calls.append(len(ids))
        lookup = {tuple(c):i for i,c in enumerate(coords.tolist())}
        return data[ids][:,[lookup[tuple(c)] for c in active.tolist()]]
    cfg = a.AbInitioConfig(box_size=16,iterations=2,batch_size=3,n_global_rotations=8,
        top_b=1,initial_radius=3,final_radius=3,device="cpu",backend="torch",
        local_step_deg=0,local_cone_radius_deg=0,shift_half_width=0,
        global_shift_half_width=0,posterior_top_k=1,final_global_assignment=False,recenter_interval=1)
    update = a._symmetry_aware_update
    def checked_update(volume,*args,**kwargs):
        assert torch.count_nonzero(volume[8]) == 0
        assert torch.count_nonzero(volume[:,8]) == 0
        assert torch.count_nonzero(volume[:,:,-1]) == 0
        return update(volume,*args,**kwargs)
    monkeypatch.setattr(a,"_symmetry_aware_update",checked_update)
    result = a.run_ab_initio_reconstruction(None,coords,config=cfg,particle_loader=loader,n_particles=7)
    assert calls == [3,3,3]  # Calibration and exactly two SGD minibatches.
    assert not result.diagnostics["final_global_assignment"]
    assert result.diagnostics["final_mean_assignment_score"] is None
    assert result.diagnostics["assigned_particle_count"] == 6


def test_polar_radius_schedule_has_bounded_geometry_count():
    assert {a._polar_radius_bucket(r,36) for r in range(4,37)} == {4.,8.,16.,24.,32.,36.}


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA/ROCm")
def test_gpu_polar_abinitio_uses_fp16_online_builder(monkeypatch):
    from triton_cryoem.polar_ring_fft import PolarRingGrid,PolarRingScorer
    grid = PolarRingGrid(16,radius=4,device="cuda")
    frames = grid.fibonacci_frames(5)
    volume = _fourier(_phantom()).cfloat().cuda()
    coords = a.fourier_coordinates(16,4,device="cuda")
    images = a.project_fourier(volume,frames[[1,3]],coords)
    def forbidden(*args,**kwargs):
        raise AssertionError("GPU proposals must not materialize the dense score bank")
    monkeypatch.setattr(PolarRingScorer,"score",forbidden)
    result = a.search_pose_bank(volume,images,coords,rotations=frames,top_b=1,
                                method="polar_fft",backend="triton")
    assert result["diagnostics"]["scoring"] == "online_lse_fp16"
    assert result["diagnostics"]["fused_template_builder"]
    assert torch.isfinite(result["scores"]).all()


def test_package_exports_distributed_api():
    import triton_cryoem as package
    from triton_cryoem import distributed
    names = (
        "DevicePool", "DistributedContext", "PoseShardSummary", "merge_pose_shard_topk_lse",
        "distributed_pose_sharded_score_fn", "distributed_pose_sharded_estep",
        "distributed_mstep_backproject", "distributed_gold_standard_mstep",
        "distributed_estep_local_cone", "distributed_refine_defocus_1d",
        "distributed_2d_shared_pose_em_step",
    )
    for name in names:
        assert name in package.__all__
        assert getattr(package,name) is getattr(distributed,name)


def _haar(n: int, seed: int = 31, dtype=torch.float64) -> torch.Tensor:
    """Independent Gaussian QR Haar sampler, not the grid implementation."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=-2, axis2=-1))[:, None, :]
    q[:, :, 2] *= np.linalg.det(q)[:, None]
    return torch.as_tensor(q.copy(), dtype=dtype)


def _angle_deg(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    cosine = ((left * right).sum(dim=(-1, -2)) - 1.0) / 2.0
    return torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0)))


def _phantom(d: int = 16, *, dtype=torch.float64) -> torch.Tensor:
    """Unequal non-coplanar Gaussian masses with no imposed point symmetry."""
    axis = (torch.arange(d, dtype=dtype) - d // 2) / d
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    volume = torch.zeros_like(x)
    for cx, cy, cz, amplitude, sigma in (
        (-0.19, -0.13, -0.09, 1.0, 0.065),
        (+0.16, -0.11, +0.08, 0.75, 0.055),
        (-0.07, +0.17, +0.12, 0.55, 0.075),
        (+0.09, +0.08, -0.19, 0.40, 0.045),
    ):
        volume += amplitude * torch.exp(
            -((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * sigma**2)
        )
    return volume


def _fourier(volume: torch.Tensor) -> torch.Tensor:
    return torch.fft.rfftn(torch.fft.ifftshift(volume), dim=(0, 1, 2))


def _full_fft_project_reference(
    real_volume: torch.Tensor, rotations: torch.Tensor, coords: torch.Tensor
) -> torch.Tensor:
    """Full complex FFT + explicit periodic trilinear gather, independent of rFFT folding."""
    full = np.fft.fftn(np.fft.ifftshift(real_volume.cpu().numpy()))
    d = full.shape[0]
    k = np.column_stack((coords.cpu().numpy(), np.zeros(len(coords))))
    points = np.einsum("nij,kj->nki", rotations.cpu().numpy(), k)
    base = np.floor(points).astype(np.int64)
    frac = points - base
    result = np.zeros(points.shape[:2], dtype=np.complex128)
    for iz in (0, 1):
        for iy in (0, 1):
            for ix in (0, 1):
                corner = np.array([ix, iy, iz])
                p = (base + corner) % d
                weight = np.where(corner, frac, 1.0 - frac).prod(axis=-1)
                result += weight * full[p[..., 2], p[..., 1], p[..., 0]]
    return torch.from_numpy(result)


def test_super_fibonacci_is_deterministic_proper_and_empirically_haar():
    rotations = a.super_fibonacci_so3(4096, dtype=torch.float64)
    torch.testing.assert_close(rotations, a.super_fibonacci_so3(4096, dtype=torch.float64))
    torch.testing.assert_close(rotations @ rotations.transpose(-1, -2),
                               torch.eye(3, dtype=torch.float64).expand_as(rotations),
                               atol=2e-12, rtol=0)
    torch.testing.assert_close(torch.linalg.det(rotations), torch.ones(4096, dtype=torch.float64),
                               atol=2e-12, rtol=0)
    # Haar first/second moments and a spherical cap probability. These are
    # distribution checks, not a proof of finite-grid uniformity.
    assert rotations.mean(dim=0).abs().max() < 0.025
    torch.testing.assert_close(rotations.square().mean(dim=0),
                               torch.full((3, 3), 1.0 / 3, dtype=torch.float64),
                               atol=0.025, rtol=0)
    assert abs(float((rotations[:, 2, 2] > 0.5).double().mean()) - 0.25) < 0.025


def test_super_fibonacci_empirical_covering_radius_improves_with_resolution():
    probes = _haar(384)
    radii = []
    for count in (256, 2048):
        grid = a.super_fibonacci_so3(count, dtype=torch.float64)
        trace = torch.einsum("aij,bij->ab", probes, grid)
        angles = torch.rad2deg(torch.acos(((trace.max(dim=1).values - 1) / 2).clamp(-1, 1)))
        radii.append(float(angles.max()))
    assert radii[1] < radii[0]
    assert radii[1] < 24.0, f"empirical covering radius {radii[1]:.3f} degrees"


@pytest.mark.parametrize("symmetry", ["C2", "C4", "O"])
def test_symmetry_grid_is_in_fundamental_domain_with_proper_rotations(symmetry):
    grid = a.super_fibonacci_so3(384, symmetry=symmetry, dtype=torch.float64)
    group = build_point_group(symmetry, dtype=torch.float64)
    folded = fold_poses_to_asymmetric_unit(grid, group)
    torch.testing.assert_close(grid, folded, atol=2e-12, rtol=0)
    torch.testing.assert_close(torch.linalg.det(grid), torch.ones(len(grid), dtype=grid.dtype),
                               atol=2e-12, rtol=0)
    # Folding a generic grid does not itself deduplicate an entire group orbit.
    # A valid budget must not be advertised as an automatic |G|-fold speedup.
    assert len(grid) == 384


def test_projector_matches_full_complex_fft_reference_and_friedel_symmetry():
    real = _phantom()
    rotations = _haar(7)
    coords = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1.4, -2.3],
                           [-1.4, 2.3], [-2., -1.], [3., 2.]], dtype=torch.float64)
    actual = a.project_fourier(_fourier(real), rotations, coords)
    reference = _full_fft_project_reference(real, rotations, coords)
    torch.testing.assert_close(actual.to(torch.complex128), reference, atol=2e-5, rtol=3e-6)
    torch.testing.assert_close(actual[:, 3], actual[:, 4].conj(), atol=2e-5, rtol=3e-6)
    assert actual[:, 0].imag.abs().max() < 1e-10


def test_fourier_coordinates_have_one_friedel_representative_and_circular_support():
    coords = a.fourier_coordinates(16, radius=5)
    points = [tuple(row) for row in coords.cpu().tolist()]
    assert len(points) == len(set(points))
    assert all(x * x + y * y <= 25.0 + 1e-7 for x, y in points)
    assert all(x > 0 or (x == 0 and y >= 0) for x, y in points)
    assert (0.0, 0.0) in points
    assert all((-x, -y) not in points for x, y in points if x or y)


def test_ctf_matches_independent_astigmatic_formula_in_physical_pixel_units():
    coords = torch.tensor([[0., 0.], [1., -2.], [4., 3.], [7., -6.]], dtype=torch.float64)
    params = torch.tensor([
        [13000., 17000., 0.37, 0.0197, 2.7e7, 0.10, 1.4, 12., 0.23],
        [9000., 12000., -0.62, 0.0251, 2.0e7, 0.07, 1.1, 25., -0.11],
    ], dtype=torch.float64)
    d0 = 40
    expected = []
    for du, dv, alpha, wavelength, cs, amplitude, pixel_size, bfactor, phase_shift in params.numpy():
        sx, sy = coords.numpy().T / (d0 * pixel_size)
        s2 = sx * sx + sy * sy
        defocus = (du + dv + (du - dv) * np.cos(2 * (np.arctan2(sy, sx) - alpha))) / 2
        chi = np.pi * wavelength * s2 * defocus - np.pi / 2 * cs * wavelength**3 * s2**2 + phase_shift
        expected.append(-np.exp(-bfactor * s2 / 4) * (
            np.sqrt(1 - amplitude**2) * np.sin(chi) + amplitude * np.cos(chi)))
    actual = a.evaluate_ctf(params, coords, d0)
    torch.testing.assert_close(actual.double(), torch.tensor(np.array(expected)), atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("reflected", [False, True])
def test_o3_alignment_recovers_projection_gauge_without_changing_handedness(reflected):
    reference = _haar(37)
    transform = _haar(1, seed=97)[0]
    normal_flip = torch.diag(torch.tensor([1., 1., -1.], dtype=torch.float64))
    if reflected:
        transform = transform @ normal_flip
        estimated = transform @ reference @ normal_flip
    else:
        estimated = transform @ reference
    result = a.align_rotations_o3(estimated, reference)
    assert bool(result["reflected"]) == reflected
    assert result["angular_errors_deg"].max() < 0.05
    torch.testing.assert_close(result["aligned_rotations"].to(torch.float64), reference,
                               atol=2e-6, rtol=0)
    assert torch.linalg.det(result["aligned_rotations"]).min() > 0.99999
    # The two observed frame columns transform with Q; the unobserved normal
    # gets the extra right reflection so all pose matrices remain in SO(3).
    torch.testing.assert_close(estimated[:, :, :2], transform @ reference[:, :, :2],
                               atol=1e-12, rtol=0)


def test_o3_alignment_cannot_turn_independent_rotations_into_good_poses():
    result = a.align_rotations_o3(_haar(64, seed=10), _haar(64, seed=11))
    assert torch.median(result["angular_errors_deg"]) > 70.0


def test_o3_alignment_respects_per_particle_point_group_equivalence():
    reference = _haar(36)
    group = build_point_group("C4", dtype=torch.float64)
    estimated = group[torch.arange(len(reference)) % len(group)] @ reference
    result = a.align_rotations_o3(estimated, reference, symmetry="C4")
    assert result["angular_errors_deg"].max() < 0.05


def test_reflection_gauge_preserves_actual_projection_samples():
    d = 16
    real = _phantom(d)
    # Q=diag(-1,1,1) is an exact lattice reflection about the origin. Fourier
    # coordinates use [x,y,z], while tensors are indexed [z,y,x].
    mirror_index = (-torch.arange(d)) % d
    reflected_real = torch.fft.fftshift(torch.fft.ifftshift(real)[:, :, mirror_index])
    q = torch.diag(torch.tensor([-1., 1., 1.], dtype=torch.float64))
    j = torch.diag(torch.tensor([1., 1., -1.], dtype=torch.float64))
    rotations = _haar(11)
    coords = a.fourier_coordinates(d, radius=5).to(torch.float64)
    original = a.project_fourier(_fourier(real), rotations, coords)
    mirrored = a.project_fourier(_fourier(reflected_real), q @ rotations @ j, coords)
    torch.testing.assert_close(mirrored, original, atol=2e-5, rtol=3e-6)


def test_preconditioner_is_a_step_metric_not_a_volume_prior():
    generator = torch.Generator().manual_seed(33)
    volume = _fourier(torch.randn((6, 6, 6), generator=generator))
    zeros = torch.zeros_like(volume)
    diagonal = torch.rand(volume.shape, generator=generator)
    diagonal[0, 0, 0] = 0
    for floor in (0.001, 0.5, 4.0):
        updated, velocity = a.preconditioned_sgd_update(
            volume, zeros, diagonal, zeros, learning_rate=0.2, momentum=0.0, floor=floor)
        torch.testing.assert_close(updated, volume, atol=0, rtol=0)
        torch.testing.assert_close(velocity, zeros, atol=0, rtol=0)


def test_preconditioned_update_solves_unregularized_diagonal_quadratic():
    # Its minimizer must remain b/A for any positive preconditioner floor. A
    # Wiener denominator A+lambda would fail this exact stationary-point test.
    diagonal = torch.tensor([0.25, 1.0, 3.0])
    truth = torch.tensor([2.0 + 1j, -3.0 + 2j, 0.25 - 1j])
    volume = truth.clone()
    velocity = torch.zeros_like(volume)
    gradient = diagonal * volume - diagonal * truth
    for floor in (0.01, 1.0, 100.0):
        actual, _ = a.preconditioned_sgd_update(
            volume, gradient, diagonal, velocity, learning_rate=0.9, momentum=0.0, floor=floor)
        torch.testing.assert_close(actual, truth, rtol=0, atol=0)


def test_relative_preconditioner_is_invariant_to_likelihood_scale():
    volume = torch.tensor([1.0 + 0.5j, -0.5 + 2j, 3.0 - 1j])
    gradient = torch.tensor([2.0 - 1j, 1.0 + 2j, -3.0 + 0.5j])
    diagonal = torch.tensor([0.1, 1.0, 4.0])
    zero_velocity = torch.zeros_like(volume)
    base, _ = a.preconditioned_sgd_update(volume, gradient, diagonal, zero_velocity,
                                         learning_rate=0.1, momentum=0., floor=0.2)
    for scale in (0.01, 100.0):
        actual, _ = a.preconditioned_sgd_update(volume, gradient * scale, diagonal * scale,
                                               zero_velocity, learning_rate=0.1, momentum=0., floor=0.2)
        torch.testing.assert_close(actual, base, atol=1e-6, rtol=1e-6)


def test_c2_constrained_stationary_point_survives_nonsymmetric_preconditioner():
    """Symmetry projection must precede division by the diagonal metric."""
    generator = torch.Generator().manual_seed(3)
    d = 8
    group = build_point_group("C2")
    flip = (-torch.arange(d)) % d
    real = torch.randn((d, d, d), generator=generator)
    real = (real + real[:, flip[:, None], flip[None, :]]) / 2
    volume = _fourier(real)
    coords = a.fourier_coordinates(d, radius=2)
    rotation = _haar(1, seed=3).float()[0]
    rotations = torch.stack((rotation, group[1] @ rotation))
    ctf = torch.stack((torch.full((len(coords),), .5), torch.ones(len(coords))))
    delta = torch.randn(len(coords), generator=generator, dtype=torch.complex64)
    delta[coords.square().sum(-1) == 0] = 0
    predicted = a.project_fourier(volume, rotations, coords)
    images = ctf * predicted + torch.stack((delta, -.5 * delta))
    gradient, normal = a._backproject_torch(ctf * predicted - images, ctf, rotations, coords, d)
    # For Hermitian half spectra, C2 about z maps g(z,y,x) to conj(g(-z,y,x)).
    # This exact index permutation is independent of the production symmetrizer.
    expected_gradient = (gradient + gradient[flip].conj()) / 2
    expected_normal = (normal + normal[flip]) / 2
    assert expected_gradient.norm() < 1e-5
    assert (normal - expected_normal).norm() > 1e-3
    collapsed_gradient, collapsed_normal = a._symmetrize_statistics(gradient, normal, group, 2)
    torch.testing.assert_close(collapsed_gradient, expected_gradient, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(collapsed_normal, expected_normal, atol=2e-6, rtol=2e-6)
    updated, _ = a._symmetry_aware_update(
        volume, collapsed_gradient, collapsed_normal, torch.zeros_like(volume), group, 2,
        learning_rate=.1, momentum=0., floor=.01)
    torch.testing.assert_close(updated, volume, atol=3e-6, rtol=1e-6)
    beta = torch.where(coords.square().sum(-1) == 0, 0., 2.).double()

    def independent_objective(v):
        spatial = torch.fft.fftshift(torch.fft.irfftn(v, s=(d, d, d))).double()
        residual = ctf.double() * _full_fft_project_reference(
            spatial, rotations.double(), coords.double()) - images.to(torch.complex128)
        return (beta * residual.abs().square()).sum()

    torch.testing.assert_close(independent_objective(updated), independent_objective(volume),
                               atol=1e-5, rtol=1e-6)
    # The old ordering (divide, then symmetrize) moves this stationary point;
    # establish that the fixture actually distinguishes the regression.
    divided_first, _ = a.preconditioned_sgd_update(
        volume, gradient, normal, torch.zeros_like(volume), learning_rate=.1, momentum=0., floor=.01)
    projected_after_division = (divided_first + divided_first[flip].conj()) / 2
    assert (projected_after_division - volume).norm() > 1e-3


def test_c1_statistics_collapse_is_an_exact_identity():
    gradient = torch.tensor([[[2 + 3j, -1 + 4j]]], dtype=torch.complex64)
    normal = torch.tensor([[[.2, 4.]]])
    actual_gradient, actual_normal = a._symmetrize_statistics(
        gradient, normal, build_point_group("C1"), 2)
    assert actual_gradient is gradient
    assert actual_normal is normal


@pytest.mark.parametrize("momentum", [0., .6])
def test_off_lattice_c3_zero_gradient_does_not_reinterpolate_existing_map_or_momentum(momentum):
    """Interpolated group averaging is not an idempotent symmetry projection."""
    generator = torch.Generator().manual_seed(51)
    group = build_point_group("C3")
    volume = a._symmetrize(_fourier(torch.randn((8, 8, 8), generator=generator)), group, 2)
    velocity = a._symmetrize(_fourier(torch.randn((8, 8, 8), generator=generator)), group, 2)
    if momentum == 0:
        velocity.zero_()
    gradient, normal = torch.zeros_like(volume), torch.ones_like(volume.real)
    updated, actual_velocity = a._symmetry_aware_update(
        volume, gradient, normal, velocity, group, 2,
        learning_rate=.1, momentum=momentum, floor=.01)
    expected_velocity = momentum * velocity
    expected_volume = volume - .1 * expected_velocity
    torch.testing.assert_close(actual_velocity, expected_velocity, atol=0, rtol=0)
    torch.testing.assert_close(updated, expected_volume, atol=0, rtol=0)


def test_residual_adjoint_matches_independent_directional_derivative_and_majorizer():
    generator = torch.Generator().manual_seed(64)
    real = torch.randn((8, 8, 8), generator=generator, dtype=torch.float64)
    direction = torch.randn((8, 8, 8), generator=generator, dtype=torch.float64)
    volume, delta = _fourier(real), _fourier(direction)
    rotations = _haar(5)
    coords = a.fourier_coordinates(8, radius=2)
    shifts = torch.randn((5, 2), generator=generator, dtype=torch.float64) * 0.4
    ctf = torch.randn((5, len(coords)), generator=generator, dtype=torch.float64)
    images = torch.randn((5, len(coords)), generator=generator, dtype=torch.complex128)
    gradient, majorizer, _ = a._gradient(volume, images, coords, ctf, None, rotations,
                                         shifts, 12, False)
    phase = torch.exp(2j * math.pi / 12 * (
        shifts[:, 0:1] * coords[None, :, 1] + shifts[:, 1:2] * coords[None, :, 0]))
    beta = torch.where(coords.square().sum(-1) == 0, 0., 2.).double()

    def objective(v):
        residual = ctf * _full_fft_project_reference(v, rotations, coords.double()) - images * phase
        return (beta * residual.abs().square()).sum() / len(images)

    epsilon = 1e-5
    finite_difference = (objective(real + epsilon * direction) - objective(real - epsilon * direction)) / (2 * epsilon)
    multiplicity = torch.ones_like(volume.real)
    multiplicity[:, :, 1:-1] = 2
    directional_derivative = 2 * (multiplicity * (gradient.conj() * delta).real).sum()
    torch.testing.assert_close(directional_derivative, finite_difference, atol=2e-5, rtol=2e-6)
    projected_delta = _full_fft_project_reference(direction, rotations, coords.double())
    normal_energy = (beta * (ctf * projected_delta).abs().square()).sum() / len(images)
    upper_bound = (multiplicity * majorizer * delta.abs().square()).sum()
    assert upper_bound >= normal_energy - 1e-9


@pytest.mark.parametrize("method", ["exhaustive", "bounded"])
@pytest.mark.parametrize("rotation_chunk_size", [1, 7])
def test_fixed_map_search_matches_exhaustive_shifted_residual_reference(rotation_chunk_size, method):
    """Known-volume assignment, deliberately not an ab-initio recovery test."""
    real = _phantom()
    volume = _fourier(real).to(torch.complex64)
    rotations = _haar(13).to(torch.float32)
    coords = a.fourier_coordinates(16, radius=5)
    shifts = torch.tensor([[0., 0.], [0.5, -1.25], [-0.75, 0.25]])
    d0 = 20  # Deliberately differ from reconstruction box to check shift units.
    projections = _full_fft_project_reference(real, rotations.double(), coords.double())
    phase = -2j * math.pi / d0 * (
        shifts.double()[:, 0:1] * coords.double()[None, :, 1]
        + shifts.double()[:, 1:2] * coords.double()[None, :, 0])
    predictions = projections[:, None, :] * torch.exp(phase)[None, :, :]
    images = torch.stack((predictions[10, 1], predictions[2, 2])).to(torch.complex64)
    actual = a.search_pose_bank(
        volume, images, coords, rotations=rotations, shifts=shifts, top_b=3,
        backend="torch", rotation_chunk_size=rotation_chunk_size, d0=d0,
        **({"method": "bounded", "frequency_chunk_size": 7} if method == "bounded" else {}))
    residual = (images.to(torch.complex128)[:, None, None, :] - predictions[None]).abs().square()
    # A beam contains distinct rotations, each with its best translation.
    # Compare the exact min over shifts before selecting the rotation beam.
    best_residual, best_shift = residual.sum(dim=-1).min(dim=-1)
    order = best_residual.argsort(dim=1)[:, :3]
    expected_rotations = rotations[order]
    expected_shifts = shifts[torch.gather(best_shift, 1, order)]
    torch.testing.assert_close(actual["rotations"], expected_rotations)
    torch.testing.assert_close(actual["shifts"], expected_shifts)
    assert actual["scores"].shape == (2, 3)
    expected_scores = 2 * torch.gather(best_residual, 1, order)
    torch.testing.assert_close(actual["scores"].double(), expected_scores, atol=0.02, rtol=1e-5)
    if method == "exhaustive":
        assert actual["diagnostics"]["finite_bank_exhaustive"]
    else:
        assert actual["diagnostics"]["finite_bank_top_b_certified"]
    assert not actual["diagnostics"]["continuous_optimum_certified"]
    assert _angle_deg(actual["rotations"][:, 0].double(), rotations[[10, 2]].double()).max() < 0.05


def test_local_beam_matches_exhaustive_right_composed_cone_and_shift_search():
    real = _phantom()
    volume = _fourier(real).cfloat()
    coords = a.fourier_coordinates(16, radius=5)
    base = _haar(4).float().reshape(2, 2, 3, 3)
    cone = torch.cat((torch.eye(3)[None], _haar(2, seed=51).float()))
    base_shifts = torch.tensor([[[0., 0.], [.1, -.2]], [[.2, .3], [-.1, .2]]])
    offsets = torch.tensor([[0., 0.], [.4, -.3], [-.2, .6]])
    candidates = base[:, :, None] @ cone[None, None]
    projections = _full_fft_project_reference(real, candidates.flatten(0, 2).double(),
                                              coords.double()).reshape(2, 2, 3, -1)
    all_shifts = base_shifts[:, :, None] + offsets[None, None]
    phase = torch.exp(-2j * math.pi / 20 * (
        all_shifts.double()[..., 0, None] * coords.double()[None, None, None, :, 1]
        + all_shifts.double()[..., 1, None] * coords.double()[None, None, None, :, 0]))
    predictions = projections[:, :, :, None, :] * phase[:, :, None, :, :]
    images = torch.stack((predictions[0, 1, 2, 1], predictions[1, 0, 1, 2])).cfloat()
    rotations, shifts, scores = a._local_search(volume, images, coords, None, base,
                                               base_shifts, cone, offsets, 20, "torch")
    expected_rotations = torch.stack((candidates[0, 1, 2], candidates[1, 0, 1]))
    expected_shifts = torch.stack((all_shifts[0, 1, 1], all_shifts[1, 0, 2]))
    torch.testing.assert_close(rotations, expected_rotations)
    torch.testing.assert_close(shifts, expected_shifts)
    assert scores.max() < 1e-7


@pytest.mark.parametrize("method", ["exhaustive", "bounded"])
def test_unknown_map_seeded_reconstruction_smoke_is_finite_and_reproducible(method):
    """Actual unknown-map call; no true poses/map passed, no recovery claim."""
    coords = a.fourier_coordinates(8, radius=2)
    images = _full_fft_project_reference(_phantom(8), _haar(6), coords.double()).cfloat()
    config = a.AbInitioConfig(
        box_size=8, iterations=3, batch_size=3, n_global_rotations=16, top_b=2,
        seed=81, device="cpu", backend="torch", initial_radius=2, final_radius=2,
        shift_half_width=0, global_shift_half_width=0, local_cone_radius_deg=0,
        noise_std=0.03, rotation_chunk_size=8, coarse_search_method=method)
    first = a.run_ab_initio_reconstruction(images, coords, config=config)
    second = a.run_ab_initio_reconstruction(images, coords, config=config)
    assert len(first.trajectory) == config.iterations
    assert first.volume_real.shape == (8, 8, 8)
    assert first.rotations.shape == (6, 3, 3)
    assert first.shifts.shape == (6, 2)
    assert torch.isfinite(first.volume_fourier).all()
    assert torch.isfinite(first.volume_real).all()
    assert first.volume_real.square().sum() > 0
    assert first.diagnostics["bank_backends"] == ["torch_bounded" if method == "bounded" else "torch"]
    torch.testing.assert_close(first.volume_fourier, second.volume_fourier, atol=0, rtol=0)
    torch.testing.assert_close(first.rotations, second.rotations, atol=0, rtol=0)
    torch.testing.assert_close(first.shifts, second.shifts, atol=0, rtol=0)
    scaled = a.run_ab_initio_reconstruction(images * 7, coords, config=config)
    torch.testing.assert_close(scaled.volume_fourier / 7, first.volume_fourier, atol=2e-6, rtol=3e-5)
    torch.testing.assert_close(scaled.rotations, first.rotations, atol=2e-6, rtol=0)
    torch.testing.assert_close(scaled.shifts, first.shifts, atol=2e-6, rtol=0)


@pytest.mark.parametrize("method", ["exhaustive", "bounded"])
@pytest.mark.parametrize("tied", [False, True])
def test_pose_bank_device_pool_matches_single_device_including_chunk_ties(method, tied):
    coords = a.fourier_coordinates(8,radius=2)
    volume = _fourier(_phantom(8)).cfloat()
    rotations = _haar(11).float()
    shifts = torch.tensor([[0.,0.],[.5,-.25],[-.5,.75]])
    params = torch.tensor([13000.,17000.,.37,.0197,2.7e7,.1,1.4,12.,.23]).repeat(3,1)
    images = _full_fft_project_reference(_phantom(8),rotations[[8,1,6]].double(),coords.double()).cfloat()
    images *= a.evaluate_ctf(params,coords,12)
    if tied:
        volume.zero_()
    options = dict(rotations=rotations,shifts=shifts,top_b=5,backend="torch",
                   rotation_chunk_size=5,d0=12,method=method,frequency_chunk_size=3)
    single = a.search_pose_bank(volume,images,coords,params,**options)
    with a.DevicePool(("cpu","cpu")) as pool:
        multiple = a.search_pose_bank(volume,images,coords,params,pool=pool,**options)
        assert pool.map(lambda rank,device: rank) == [0,1]
    for name in ("indices","rotations","shifts","scores"):
        torch.testing.assert_close(multiple[name],single[name],atol=2e-5,rtol=2e-5)
    assert multiple["diagnostics"]["rotation_count"] == len(rotations)
    assert multiple["diagnostics"]["devices"] == ["cpu","cpu"]
    if method == "bounded":
        assert multiple["diagnostics"]["finite_bank_top_b_certified"]


@pytest.mark.parametrize("method", ["exhaustive", "bounded"])
def test_reconstruction_devices_and_explicit_pool_match_single_cpu(method):
    coords = a.fourier_coordinates(8,radius=2)
    images = _full_fft_project_reference(_phantom(8),_haar(5),coords.double()).cfloat()
    config = a.AbInitioConfig(
        box_size=8,iterations=2,batch_size=3,n_global_rotations=11,top_b=3,
        seed=81,device="cpu",backend="torch",initial_radius=2,final_radius=2,
        shift_half_width=0,global_shift_half_width=0,local_cone_radius_deg=0,
        rotation_chunk_size=5,coarse_search_method=method)
    single = a.run_ab_initio_reconstruction(images,coords,config=config)
    configured = a.run_ab_initio_reconstruction(
        images,coords,config=replace(config,device="auto",devices=("cpu","cpu")))
    with a.DevicePool(("cpu","cpu")) as pool:
        explicit = a.run_ab_initio_reconstruction(images,coords,config=config,pool=pool)
        assert pool.map(lambda rank,device: rank) == [0,1]
    for multiple in (configured,explicit):
        for name in ("volume_fourier","volume_real","rotations","shifts"):
            torch.testing.assert_close(getattr(multiple,name),getattr(single,name),atol=2e-6,rtol=3e-5)
        for actual,expected in zip(multiple.trajectory,single.trajectory):
            for key,value in expected.items():
                if key != "elapsed_seconds":
                    assert actual[key] == pytest.approx(value,rel=3e-5,abs=2e-6)
        assert multiple.diagnostics["bank_backends"] == single.diagnostics["bank_backends"]


def test_single_device_configuration_does_not_create_a_pool(monkeypatch):
    from triton_cryoem.distributed import DevicePool
    def unexpected_pool(*args,**kwargs):
        raise AssertionError("single-device execution must not create worker threads")
    monkeypatch.setattr(a,"DevicePool",unexpected_pool)
    coords = a.fourier_coordinates(8,radius=2)
    images = _full_fft_project_reference(_phantom(8),_haar(2),coords.double()).cfloat()
    config = a.AbInitioConfig(box_size=8,iterations=1,batch_size=2,n_global_rotations=3,
        top_b=1,device="cpu",backend="torch",initial_radius=2,final_radius=2,
        shift_half_width=0,global_shift_half_width=0,local_cone_radius_deg=0)
    single = a.run_ab_initio_reconstruction(images,coords,config=config)
    singleton = a.run_ab_initio_reconstruction(
        images,coords,config=replace(config,device="auto",devices=("cpu",)))
    torch.testing.assert_close(singleton.volume_fourier,single.volume_fourier,atol=0,rtol=0)
    with DevicePool(("cpu",)) as pool:
        monkeypatch.setattr(pool,"map",unexpected_pool)
        explicit = a.run_ab_initio_reconstruction(images,coords,config=config,pool=pool)
        torch.testing.assert_close(explicit.volume_fourier,single.volume_fourier,atol=0,rtol=0)


def test_unknown_map_c2_smoke_enforces_constraint_and_reduces_search_bank(monkeypatch):
    """Symmetry integration check only; this does not claim pose recovery."""
    d = 8
    real = _phantom(d)
    flip = (-torch.arange(d)) % d
    real = (real + real[:, flip[:, None], flip[None, :]]) / 2
    coords = a.fourier_coordinates(d, radius=2)
    images = _full_fft_project_reference(real, _haar(6), coords.double()).cfloat()
    config = a.AbInitioConfig(
        box_size=d, iterations=3, batch_size=3, n_global_rotations=64, top_b=2,
        symmetry="C2", seed=81, device="cpu", backend="torch", initial_radius=2,
        final_radius=2, shift_half_width=0, global_shift_half_width=0,
        local_cone_radius_deg=0, rotation_chunk_size=16)
    original_update = a.preconditioned_sgd_update
    checked_steps = []

    def check_statistics_before_update(volume, gradient, diagonal, velocity, **kwargs):
        # Inspect the actual engine call: symmetrizing only after division
        # would pass map-invariance checks but violate constrained stationarity.
        torch.testing.assert_close(gradient, gradient[flip].conj(), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(diagonal, diagonal[flip], atol=2e-6, rtol=2e-6)
        checked_steps.append(True)
        return original_update(volume, gradient, diagonal, velocity, **kwargs)

    monkeypatch.setattr(a, "preconditioned_sgd_update", check_statistics_before_update)
    result = a.run_ab_initio_reconstruction(images, coords, config=config)
    assert len(checked_steps) == config.iterations
    assert 0 < result.diagnostics["bank_nodes"] < config.n_global_rotations
    torch.testing.assert_close(result.volume_real,
                               result.volume_real[:, flip[:, None], flip[None, :]],
                               atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("device,backend", [
    pytest.param("cuda","triton",marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or HIP")),
    pytest.param("mps","metal",marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")),
])
def test_unknown_map_chiral_phantom_reaches_five_degree_and_high_correlation_targets(device,backend):
    """One fixed-seed noiseless recovery case, not a universal convergence claim."""
    d = 16
    truth = _phantom(d)
    true_rotations = _haar(64, seed=20261212)
    coords = a.fourier_coordinates(d, radius=5)
    images = _full_fft_project_reference(truth, true_rotations, coords.double()).cfloat()
    config = a.AbInitioConfig(
        box_size=d, iterations=100, batch_size=16, n_global_rotations=2048, top_b=4,
        seed=20261213, device=device, backend=backend, initial_radius=2, final_radius=5,
        learning_rate=.2, momentum=.9, noise_std=.01, preconditioner_floor=.01,
        # Retain the predeclared experiment's nearly constant finite-run step;
        # asymptotic decay alone does not certify recovery of the correct basin.
        lr_decay_power=.6, lr_decay_steps=1e9,
        local_cone_radius_deg=15, local_step_deg=5, shift_half_width=0,
        global_shift_half_width=0, global_search_interval=1, rotation_chunk_size=256)
    # Neither truth nor true_rotations enters this reconstruction call.
    result = a.run_ab_initio_reconstruction(images, coords, config=config)
    alignment = a.align_rotations_o3(result.rotations.cpu().double(), true_rotations)
    median = float(np.median(alignment["angular_errors_deg"].cpu().numpy()))
    transform = alignment["transform"].cpu().double()
    axis = torch.arange(d, dtype=torch.float64) - d // 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    xyz = torch.stack((x, y, z), dim=-1)
    sample_xyz = torch.einsum("ij,zyxj->zyxi", transform.T, xyz) + d // 2
    grid = (2 * sample_xyz / (d - 1) - 1).float()[None]
    aligned = torch.nn.functional.grid_sample(
        result.volume_real.cpu().float()[None, None], grid, mode="bilinear",
        padding_mode="zeros", align_corners=True)[0, 0].double()
    correlation = float(torch.corrcoef(torch.stack((aligned.flatten(), truth.flatten())))[0, 1])
    assert not result.diagnostics["reference_used"]
    assert not result.diagnostics["input_poses_used"]
    print(f"{backend} blind recovery: median {median:.4f} degrees, correlation {correlation:.5f}")
    assert median < 5.0, f"unknown-map O(3)-aligned median error {median:.4f} degrees"
    assert correlation > .90, f"unknown-map aligned full-cube Pearson correlation {correlation:.5f}"


def test_real_data_reconstruction_audit_guard_rejects_oracles_in_isolated_process(tmp_path):
    """The guard is an accidental-read check; it is not a security sandbox."""
    runner = Path(__file__).resolve().parents[1] / "benchmarks/cryoem/run_abinitio_empiar10028_bridge.py"
    for name in ("poses.pkl", "half0_meta.pt", "half1_meta.pt", "emd_2660.mrc", "EMD_2660_half2.mrc"):
        (tmp_path / name).write_bytes(b"oracle")
    (tmp_path / "particles.mrcs").write_bytes(b"ordinary-input")
    # Python audit hooks cannot be removed, so never install one in pytest's
    # own process or allow it to leak into unrelated tests.
    code = """
from pathlib import Path
import runpy
import sys
namespace = runpy.run_path(sys.argv[1])
root = Path(sys.argv[2])
namespace['install_oracle_read_guard']()
for name in ('poses.pkl', 'half0_meta.pt', 'half1_meta.pt', 'emd_2660.mrc', 'EMD_2660_half2.mrc'):
    try:
        (root / name).read_bytes()
    except PermissionError as exc:
        assert 'Oracle access forbidden' in str(exc)
    else:
        raise AssertionError('Oracle read unexpectedly allowed: ' + name)
assert (root / 'particles.mrcs').read_bytes() == b'ordinary-input'
print('oracle guards verified')
"""
    result = subprocess.run([sys.executable, "-c", code, str(runner), str(tmp_path)],
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "oracle guards verified"


def _fixed_pose_refit_fixture(with_ctf):
    """Independent synthetic observations for a numerical fixed-pose M-step."""
    generator = torch.Generator().manual_seed(77)
    d, d0, n, radius = 8, 12, 9, 2
    coords = a.fourier_coordinates(d0, radius=3)
    coords = coords[torch.randperm(len(coords), generator=generator)]
    rotations = _haar(n, seed=74).float()
    shifts = torch.randn((n, 2), generator=generator) * .5
    k = torch.fft.fftfreq(d) * d
    z, y, x = torch.meshgrid(k, k, torch.arange(d // 2 + 1, dtype=k.dtype), indexing="ij")
    support = x.square() + y.square() + z.square() <= radius**2
    support[0, 0, 0] = False
    truth_fourier = _fourier(_phantom(d)) * support
    truth = torch.fft.fftshift(torch.fft.irfftn(truth_fourier, s=(d, d, d)))
    params = None
    ctf = torch.ones((n, len(coords)), dtype=torch.float64)
    if with_ctf:
        rows = torch.arange(n, dtype=torch.float32)
        params = torch.tensor([13000., 17000., .37, .0197, 2.7e7, .10, 1.4, 12., .23]).repeat(n, 1)
        params[:, 0] += 500 * rows
        params[:, 1] -= 250 * rows
        params[:, 2] += .1 * rows
        ctf = a.evaluate_ctf(params.double(), coords, d0)
    projected = _full_fft_project_reference(truth, rotations.double(), coords.double())
    phase = torch.exp(-2j * math.pi / d0 * (
        shifts.double()[:, 0:1] * coords[None, :, 1]
        + shifts.double()[:, 1:2] * coords[None, :, 0]))
    images = (ctf * projected * phase).cfloat()
    initial = (_fourier(torch.randn((d, d, d), generator=generator)) * .03).cfloat()
    return initial, images, coords, rotations, shifts, params, ctf, support


def _fixed_pose_objective_reference(volume, images, coords, rotations, shifts, ctf, *, d0=12, radius=2):
    """Original-unit independent full-FFT objective, including phase and weights."""
    selected = coords.square().sum(-1) <= radius**2
    active = coords[selected].double()
    d = volume.shape[0]
    real = torch.fft.fftshift(torch.fft.irfftn(volume.to(torch.complex128), s=(d, d, d)))
    projected = _full_fft_project_reference(real, rotations.double(), active)
    phase = torch.exp(-2j * math.pi / d0 * (
        shifts.double()[:, 0:1] * active[None, :, 1]
        + shifts.double()[:, 1:2] * active[None, :, 0]))
    residual = images[:, selected].to(torch.complex128) - ctf[:, selected] * projected * phase
    weights = torch.where(active.square().sum(-1) == 0, 0., 2.)
    return float((residual.abs().square() * weights).sum() / len(images))


@pytest.mark.parametrize("with_ctf", [False, True])
def test_fixed_pose_refit_decreases_independent_residual_without_reassigning_poses(with_ctf):
    initial, images, coords, rotations, shifts, params, ctf, support = _fixed_pose_refit_fixture(with_ctf)
    initial_copy, rotations_copy, shifts_copy = initial.clone(), rotations.clone(), shifts.clone()
    records = []
    result = a.refit_ab_initio_volume(
        initial, images, coords, rotations, shifts, params, box_size=12, radius=2,
        steps=3, batch_size=4, backend="torch", callback=records.append)
    before = _fixed_pose_objective_reference(initial * support, images, coords, rotations, shifts, ctf)
    after = _fixed_pose_objective_reference(result.volume_fourier, images, coords, rotations, shifts, ctf)
    assert len(result.trajectory) == len(records) == 3
    assert records == result.trajectory
    np.testing.assert_allclose(result.trajectory[0]["objective_before_update"], before, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(result.trajectory[-1]["objective_after_update"], after, rtol=2e-5, atol=1e-6)
    for index, record in enumerate(result.trajectory):
        assert record["objective_after_update"] <= record["objective_before_update"] + 1e-6
        if index:
            assert record["objective_before_update"] == result.trajectory[index - 1]["objective_after_update"]
    assert after < before * .999
    torch.testing.assert_close(result.rotations, rotations_copy, atol=0, rtol=0)
    torch.testing.assert_close(result.shifts, shifts_copy, atol=0, rtol=0)
    torch.testing.assert_close(initial, initial_copy, atol=0, rtol=0)
    torch.testing.assert_close(rotations, rotations_copy, atol=0, rtol=0)
    torch.testing.assert_close(shifts, shifts_copy, atol=0, rtol=0)
    assert torch.count_nonzero(result.volume_fourier[~support]) == 0
    assert not result.diagnostics["pose_reassignment"]
    assert result.diagnostics["gradient_passes"] == 3
    assert result.diagnostics["final_residual_only_passes"] == 1


def test_fixed_pose_refit_batch_partition_and_streaming_preserve_result():
    initial, images, coords, rotations, shifts, params, _, _ = _fixed_pose_refit_fixture(True)
    options = dict(box_size=12, radius=2, steps=3, backend="torch")
    full = a.refit_ab_initio_volume(initial, images, coords, rotations, shifts, params,
                                   batch_size=len(images), **options)
    for batch_size in (1, 4):
        chunked = a.refit_ab_initio_volume(initial, images, coords, rotations, shifts, params,
                                          batch_size=batch_size, **options)
        torch.testing.assert_close(chunked.volume_fourier, full.volume_fourier, atol=3e-6, rtol=3e-5)
        np.testing.assert_allclose(chunked.diagnostics["final_data_objective"],
                                   full.diagnostics["final_data_objective"], atol=1e-6, rtol=3e-5)
    lookup = {tuple(coord): index for index, coord in enumerate(coords.tolist())}
    read_indices = []

    def loader(indices, active_coords):
        assert indices.device.type == active_coords.device.type == "cpu"
        assert (active_coords.square().sum(-1) <= 4).all()
        columns = torch.tensor([lookup[tuple(coord)] for coord in active_coords.tolist()])
        read_indices.extend(indices.tolist())
        return images[indices][:, columns]

    streamed = a.refit_ab_initio_volume(
        initial, None, coords, rotations, shifts, params, batch_size=4,
        particle_loader=loader, n_particles=len(images), **options)
    torch.testing.assert_close(streamed.volume_fourier, chunked.volume_fourier, atol=0, rtol=0)
    torch.testing.assert_close(streamed.rotations, rotations, atol=0, rtol=0)
    torch.testing.assert_close(streamed.shifts, shifts, atol=0, rtol=0)
    # One calibration batch followed by three gradient passes and one complete
    # residual-only pass. No particle is dropped in the final partial batch.
    assert read_indices[:4] == list(range(4))
    assert read_indices[4:] == list(range(len(images))) * 4


@pytest.mark.parametrize("device", [
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP required")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")),
])
def test_gpu_projector_matches_independent_cpu_reference(device):
    real = _phantom()
    rotations = _haar(9).float()
    coords = a.fourier_coordinates(16, radius=5)
    expected = _full_fft_project_reference(real, rotations.double(), coords.double())
    actual = a.project_fourier(_fourier(real).cfloat().to(device), rotations.to(device), coords.to(device))
    torch.testing.assert_close(actual.cpu().to(torch.complex128), expected, atol=3e-5, rtol=5e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or HIP")
def test_triton_global_score_and_residual_adjoint_match_torch_with_ctf_and_native_shifts():
    volume = _fourier(_phantom()).cfloat().cuda()
    coords = a.fourier_coordinates(16, radius=4, device="cuda")
    rotations = _haar(11).float().cuda()
    params = torch.tensor([
        [13000., 17000., .37, .0197, 2.7e7, .10, 1.4, 12., .23],
        [9000., 12000., -.62, .0251, 2.0e7, .07, 1.1, 25., -.11],
    ], device="cuda")
    shifts = torch.tensor([[0., 0.], [.5, -1.25], [-.75, .25]], device="cuda")
    ctf = a.evaluate_ctf(params, coords, 20)
    images = ctf * a.project_fourier(volume, rotations[[3, 9]], coords)
    true_shifts = shifts[[1, 2]]
    phase = torch.exp(-2j * math.pi / 20 * (
        true_shifts[:, 0:1] * coords[None, :, 1]
        + true_shifts[:, 1:2] * coords[None, :, 0]))
    images = images * phase
    images[:, coords.square().sum(-1) == 0] += 3 + 2j  # DC is consistently excluded.
    inputs = dict(rotations=rotations, shifts=shifts, top_b=3, rotation_chunk_size=5, d0=20)
    reference = a.search_pose_bank(volume, images, coords, params, backend="torch", **inputs)
    actual = a.search_pose_bank(volume, images, coords, params, backend="triton", **inputs)
    torch.testing.assert_close(actual["indices"], reference["indices"])
    torch.testing.assert_close(actual["shifts"], reference["shifts"])
    torch.testing.assert_close(actual["scores"], reference["scores"], atol=.02, rtol=3e-5)
    with a.DevicePool((str(volume.device),str(volume.device))) as pool:
        parallel = a.search_pose_bank(volume,images,coords,params,backend="triton",pool=pool,**inputs)
    torch.testing.assert_close(parallel["indices"],actual["indices"])
    torch.testing.assert_close(parallel["shifts"],actual["shifts"])
    torch.testing.assert_close(parallel["scores"],actual["scores"],atol=.02,rtol=3e-5)
    # Deliberately use wrong poses to ensure a nonzero residual-gradient test.
    args = (volume, images, coords, ctf, params, rotations[[2, 7]], true_shifts, 20)
    grad_ref, normal_ref, _ = a._gradient(*args, False)
    grad, normal, _ = a._gradient(*args, True)
    torch.testing.assert_close(grad, grad_ref, atol=5e-4, rtol=2e-4)
    torch.testing.assert_close(normal, normal_ref, atol=2e-5, rtol=2e-4)
