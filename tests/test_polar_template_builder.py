"""Independent semicircle/FP64 checks for fused 3D template construction."""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import shlex

import numpy as np
import pytest
import torch

from triton_cryoem.ab_initio import evaluate_ctf
from triton_cryoem.polar_ring_fft import (
    PolarRingGrid, PolarRingScorer, _gather_half, _oversampled_half,
)
from triton_cryoem.polar_template_builder import (
    build_polar_template_bank, prepare_oversampled_volume,
)


GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")


@GPU
@pytest.mark.parametrize("rings", [4,15,23,33,35,50])
def test_full_view_bank_radial_boundaries(rings):
    """Exercise odd CSR tails, the 32-ring boundary and production FP16 banks."""
    import time
    volume = _phantom(128)
    grid = PolarRingGrid(128,bandlimit=63,n_phi=256,n_rings=rings,
                         radius=rings,device="cuda")
    frames = grid.fibonacci_frames(4096)
    v = volume.to(device="cuda",dtype=torch.complex64)
    bank = build_polar_template_bank(v,frames,grid,matrix_dtype=torch.float16)
    torch.cuda.synchronize()
    elapsed = []
    for _ in range(3):
        start = time.perf_counter()
        bank = build_polar_template_bank(v,frames,grid,matrix_dtype=torch.float16)
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter()-start)
    # Check separated CSR locations, not just the first view or a small bank.
    ids = torch.tensor([0,31,1023,2048,4095],device="cuda")
    expected_g,expected_h,_,_ = _oracle(volume,frames[ids].cpu().double(),_copy_grid(grid))
    assert _relative(bank.g[:,:,ids],expected_g) < 1e-3
    assert _relative(bank.h_even[:,:,ids],expected_h) < 1e-3
    assert torch.isfinite(bank.template_truncation_norm).all()
    if rings == 33:
        assert sorted(elapsed)[1] < .1, elapsed


def _phantom(d=24):
    axis = torch.arange(d, dtype=torch.float64) - d // 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    rho = torch.zeros_like(x)
    for cx, cy, cz, amp, width in ((-2.1, -1.4, .8, 1., 1.1),
                                  (1.7, .8, 2.4, .7, .9),
                                  (.3, 2.8, -1.9, .5, 1.3)):
        rho += amp * torch.exp(-((x-cx)**2+(y-cy)**2+(z-cz)**2)/(2*width**2))
    return torch.fft.rfftn(torch.fft.ifftshift(rho)).contiguous()


def _copy_grid(grid, device="cpu", dtype=torch.float64):
    result = copy.copy(grid)
    for key, value in vars(grid).items():
        if isinstance(value, torch.Tensor):
            setattr(result, key, value.to(device=device, dtype=dtype))
    return result


def _truncate_grid(grid, radius, bandlimit=None):
    """Keep the original quadrature nodes and weights, never re-run leggauss."""
    result = copy.copy(grid)
    result.n_rings = int((grid.radii <= radius).sum())
    result.radius = radius
    for name in ("radii", "radial_weights", "coords", "quadrature_weights"):
        setattr(result, name, getattr(grid, name)[:result.n_rings])
    if bandlimit is not None:
        result.bandlimit = bandlimit
    return result


def _oracle(volume, frames, grid, oversample=2, interpolation="cubic", full_circle=False):
    """CPU FP64 interpolation and FFT, independent of the new Triton kernel."""
    assert volume.device.type == frames.device.type == grid.coords.device.type == "cpu"
    assert volume.dtype == torch.complex128
    m, length = grid.n_phi // 2, grid.bandlimit
    coords = grid.coords if full_circle else grid.coords[:, :m]
    k = coords.reshape(-1, 2)
    points = frames[:, None, :, 0]*k[None, :, 0, None] + frames[:, None, :, 1]*k[None, :, 1, None]
    fine = _oversampled_half(volume, 3, oversample)
    raw = _gather_half(fine, points*oversample, 3, interpolation).reshape(
        len(frames), grid.n_rings, coords.shape[1])
    half = .5*(raw[..., :m]+raw[..., m:].conj()) if full_circle else raw
    symmetric = torch.cat((half, half.conj()), -1)
    spectrum = torch.fft.fft(symmetric, dim=-1)
    harmonic = torch.fft.fftfreq(grid.n_phi, dtype=torch.float64)*grid.n_phi
    spectrum[..., harmonic.abs() > length] = 0
    rings = torch.fft.ifft(spectrum, dim=-1)
    h = torch.arange(length+1)
    cross = torch.where(h.remainder(2).bool(),
                        torch.fft.rfft(rings.imag)[..., :length+1],
                        torch.fft.rfft(rings.real)[..., :length+1]).permute(2, 1, 0).contiguous()
    energy = torch.fft.rfft(rings.abs().square())[..., :2*length+1:2].permute(2, 1, 0).contiguous()
    norm = (2*((half-rings[..., :m]).abs().square()*grid.quadrature_weights[:, :m]).sum((-1, -2))).sqrt()
    return cross, energy, norm, rings


def _relative(actual, expected):
    actual = actual.detach().cpu().to(expected.dtype)
    return float(torch.linalg.vector_norm(actual-expected) / torch.linalg.vector_norm(expected).clamp_min(1e-30))


@pytest.mark.parametrize("oversample", [1, 2, 3])
@pytest.mark.parametrize("d", [15, 16])
def test_prepare_volume_preserves_centered_padding_and_fourier_nodes(d, oversample):
    spectrum = _phantom(d)
    actual = prepare_oversampled_volume(spectrum, oversample=oversample)
    expected = _oversampled_half(spectrum, 3, oversample)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    assert actual.shape == (d*oversample, d*oversample, d*oversample//2+1)
    original_nodes = actual[::oversample, ::oversample, ::oversample]
    torch.testing.assert_close(original_nodes, spectrum, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_cpu_fallback_matches_independent_semicircle_reference(interpolation):
    volume = _phantom()
    grid = PolarRingGrid(24, bandlimit=7, n_phi=32, n_rings=9, radius=8, dtype=torch.float64)
    frames = grid.fibonacci_frames(5)
    actual = build_polar_template_bank(volume, frames, grid, interpolation=interpolation,
                                      matrix_dtype=torch.float64)
    cross, energy, norm, _ = _oracle(volume, frames, grid, interpolation=interpolation)
    torch.testing.assert_close(actual.g, cross, rtol=2e-12, atol=2e-11)
    torch.testing.assert_close(actual.h_even, energy, rtol=3e-12, atol=2e-9)
    torch.testing.assert_close(actual.template_truncation_norm, norm, rtol=2e-11, atol=2e-11)
    assert actual.nr_active == grid.n_rings


def test_cpu_fp16_diagnostics_decode_the_represented_static_bank():
    grid = PolarRingGrid(24, bandlimit=7, n_phi=32, n_rings=9, radius=8, dtype=torch.float64)
    result = build_polar_template_bank(_phantom(), grid.fibonacci_frames(5), grid,
                                      matrix_dtype=torch.float16)
    for value, bank in ((result.g, result.cross_bank), (result.h_even, result.energy_bank)):
        assert not bank["compact"] and bank["packed"].dtype == torch.float16
        # The first radial block is interleaved [Re, Im]; the second block
        # supplies [-Im, Re] for the scorer's realification.
        components = bank["packed"][:, :grid.n_rings].float().reshape(-1, grid.n_rings, 5, 2)
        represented = torch.view_as_complex(components*bank["scale"][:, None, :, None])
        torch.testing.assert_close(value.to(represented.dtype), represented, rtol=0, atol=0)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_prepare_volume_rejects_invalid_oversampling(bad):
    with pytest.raises(ValueError):
        prepare_oversampled_volume(_phantom(12), oversample=bad)


@pytest.mark.parametrize("kwargs", [
    {"interpolation": "nearest"}, {"active_radius": -1.},
    {"active_radius": float("nan")}, {"active_radius": float("inf")},
    {"active_bandlimit": -1}, {"active_bandlimit": 8},
    {"active_bandlimit": 1.5}, {"matrix_dtype": torch.int32},
])
def test_builder_rejects_invalid_parameters(kwargs):
    grid = PolarRingGrid(24, bandlimit=7, n_phi=32, n_rings=9, radius=8, dtype=torch.float64)
    with pytest.raises(ValueError):
        build_polar_template_bank(_phantom(), grid.fibonacci_frames(3), grid, **kwargs)


@pytest.mark.parametrize("length", [0, 1, 6, 7])
def test_active_radius_and_bandlimit_equal_explicit_quadrature_prefix(length):
    grid = PolarRingGrid(24, bandlimit=7, n_phi=32, n_rings=9, radius=8, dtype=torch.float64)
    radius = float((grid.radii[4]+grid.radii[5])/2)
    truncated = _truncate_grid(grid, radius, length)
    volume, frames = _phantom(), grid.fibonacci_frames(5)
    actual = build_polar_template_bank(volume, frames, grid, active_radius=radius,
                                      active_bandlimit=length, matrix_dtype=torch.float64)
    expected = build_polar_template_bank(volume, frames, truncated, matrix_dtype=torch.float64)
    assert actual.nr_active == 5 and actual.grid.bandlimit == length
    assert grid.n_rings == 9 and grid.bandlimit == 7
    torch.testing.assert_close(actual.grid.radial_weights, grid.radial_weights[:5], rtol=0, atol=0)
    torch.testing.assert_close(actual.g, expected.g, rtol=0, atol=0)
    torch.testing.assert_close(actual.h_even, expected.h_even, rtol=0, atol=0)
    torch.testing.assert_close(actual.template_truncation_norm, expected.template_truncation_norm, rtol=0, atol=0)


@GPU
@pytest.mark.parametrize("d,oversample", [(15, 2), (15, 3), (16, 2), (16, 3)])
def test_gpu_padding_preserves_odd_and_even_origin_alignment(d, oversample):
    source = _phantom(d).to(torch.complex64)
    actual = prepare_oversampled_volume(source.cuda(), oversample=oversample)
    expected = _oversampled_half(source.to(torch.complex128), 3, oversample)
    assert _relative(actual, expected) < 8e-7
    # Sampling old Fourier lattice nodes catches one-voxel padding offsets.
    assert _relative(actual[::oversample, ::oversample, ::oversample], source.to(torch.complex128)) < 8e-7


@GPU
@pytest.mark.parametrize("nphi,length", [(30, 7), (50, 12)])
@pytest.mark.parametrize("matrix_dtype,tolerance", [(torch.float32, 5e-6), (torch.float16, 5e-4)])
def test_gpu_angular_and_radial_tile_tails_match_fp64(nphi, length, matrix_dtype, tolerance):
    # Odd semicircle lengths and 17 rings exercise masks in both dot and gather
    # tiles; the public grid permits even Nphi without requiring powers of two.
    grid = PolarRingGrid(24, bandlimit=length, n_phi=nphi, n_rings=17, radius=8, device="cuda")
    volume = _phantom().to(device="cuda", dtype=torch.complex64)
    frames = grid.fibonacci_frames(3)
    result = build_polar_template_bank(volume, frames, grid, oversample=1,
                                      interpolation="linear", matrix_dtype=matrix_dtype)
    cross, energy, norm, _ = _oracle(volume.cpu().to(torch.complex128), frames.cpu().double(),
                                    _copy_grid(grid), oversample=1, interpolation="linear")
    assert _relative(result.g, cross) < tolerance
    assert _relative(result.h_even, energy) < tolerance
    assert _relative(result.template_truncation_norm, norm) < 2e-4


@GPU
@pytest.mark.parametrize("amplitude", [2.**-30, 2.**20])
@pytest.mark.parametrize("matrix_dtype,tolerance", [(torch.float32, 5e-6), (torch.float16, 5e-4)])
def test_gpu_column_scaling_preserves_small_and_large_amplitudes(amplitude, matrix_dtype, tolerance):
    grid = PolarRingGrid(24, bandlimit=7, n_phi=32, n_rings=9, radius=8, device="cuda")
    base = _phantom().to(torch.complex64)
    volume = (base*amplitude).cuda()
    frames = grid.fibonacci_frames(5)
    result = build_polar_template_bank(volume, frames, grid, matrix_dtype=matrix_dtype)
    cross, energy, norm, _ = _oracle(base.to(torch.complex128), frames.cpu().double(), _copy_grid(grid))
    # Normalize back before measuring errors, so small amplitudes cannot pass
    # through absolute tolerances or a tiny denominator floor.
    assert _relative(result.g/amplitude, cross) < tolerance
    assert _relative(result.h_even/(amplitude*amplitude), energy) < tolerance
    assert _relative(result.template_truncation_norm/amplitude, norm) < 2e-4
    for bank in (result.cross_bank, result.energy_bank):
        assert bool(torch.isfinite(bank["packed"]).all())
        assert bool(torch.isfinite(bank["scale"]).all()) and bool((bank["scale"] > 0).all())


@GPU
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("matrix_dtype,tolerance", [(torch.float32, 5e-6), (torch.float16, 5e-4)])
def test_gpu_banks_match_fp64_semicircle_and_legacy_full_circle(interpolation, matrix_dtype, tolerance):
    grid = PolarRingGrid(24, bandlimit=7, n_phi=32, n_rings=9, radius=8, device="cuda")
    volume = _phantom().to(device="cuda", dtype=torch.complex64)
    frames = grid.fibonacci_frames(5)
    fine = prepare_oversampled_volume(volume)
    actual = build_polar_template_bank(volume, frames, grid, interpolation=interpolation,
                                      matrix_dtype=matrix_dtype, oversampled_volume=fine)
    reference_grid = _copy_grid(grid)
    reference_volume = volume.cpu().to(torch.complex128)
    reference_frames = frames.cpu().double()
    for full_circle in (False, True):
        cross, energy, norm, _ = _oracle(reference_volume, reference_frames, reference_grid,
                                        interpolation=interpolation, full_circle=full_circle)
        assert _relative(actual.g, cross) < tolerance
        assert _relative(actual.h_even, energy) < tolerance
        assert _relative(actual.template_truncation_norm, norm) < 2e-4
    assert actual.cross_bank["packed"].dtype == matrix_dtype
    assert actual.energy_bank["packed"].dtype == matrix_dtype
    assert actual.cross_bank["compact"] and actual.energy_bank["compact"]
    for bank in (actual.cross_bank, actual.energy_bank):
        assert torch.isfinite(bank["packed"]).all()
        scale = bank["scale"]
        assert bool((scale > 0).all()) and bool(torch.isfinite(scale).all())
        mantissa, _ = torch.frexp(scale)
        torch.testing.assert_close(mantissa, torch.full_like(mantissa, .5), rtol=0, atol=0)


@GPU
def test_gpu_zero_bank_and_nyquist_free_small_bandlimits():
    volume = torch.zeros((16, 16, 9), device="cuda", dtype=torch.complex64)
    for length in (0, 1, 6):
        grid = PolarRingGrid(16, bandlimit=length, n_phi=32, n_rings=5, radius=5, device="cuda")
        result = build_polar_template_bank(volume, grid.fibonacci_frames(3), grid,
                                          matrix_dtype=torch.float16, oversample=1)
        assert result.g.shape == (length+1, 5, 3)
        assert result.h_even.shape == (length+1, 5, 3)
        assert torch.count_nonzero(result.g) == torch.count_nonzero(result.h_even) == 0
        assert torch.count_nonzero(result.template_truncation_norm) == 0


@GPU
@pytest.mark.parametrize("use_fused_builder", [False, True])
def test_scorer_active_prefix_slices_full_observations_for_dense_and_online(use_fused_builder):
    grid = PolarRingGrid(24, bandlimit=7, n_phi=32, n_rings=9, radius=8, device="cuda")
    radius = float((grid.radii[4]+grid.radii[5])/2)
    truncated = _truncate_grid(grid, radius, 4)
    volume = _phantom().to(device="cuda", dtype=torch.complex64)
    frames = grid.fibonacci_frames(5)
    active = PolarRingScorer(volume, frames, grid, active_radius=radius, active_bandlimit=4,
                             use_fused_builder=use_fused_builder)
    explicit = PolarRingScorer(volume, frames, truncated, use_fused_builder=use_fused_builder)
    gen = torch.Generator(device="cuda").manual_seed(1129)
    rings = torch.randn((3, 9, 32), generator=gen, device="cuda", dtype=torch.complex64)
    params = torch.tensor([[9000., 28000., .37, .0197, 2.7e7, .1, 1.06, 0., .2]], device="cuda").repeat(3, 1)
    ctf = evaluate_ctf(params, grid.coords.reshape(-1, 2), 24).reshape(3, 9, 32)
    weights = torch.rand((1, 9, 32), generator=gen, device="cuda")+.1
    shifts = torch.tensor([[0., 0.], [.3, -.7]], device="cuda")
    full_args = dict(particle_rings=rings, ctf=ctf, weights=weights, shifts=shifts)
    cut_args = dict(particle_rings=rings[:, :5], ctf=ctf[:, :5], weights=weights[:, :5], shifts=shifts)
    dense = active.score(None, **full_args)
    expected = explicit.score(None, **cut_args)
    torch.testing.assert_close(dense, expected, rtol=1e-6, atol=1e-5)
    summary = active.score_online_lse(None, **full_args)
    expected_summary = explicit.score_online_lse(None, **cut_args)
    torch.testing.assert_close(summary.lse, expected_summary.lse, rtol=1e-6, atol=1e-5)
    torch.testing.assert_close(summary.top_scores, expected_summary.top_scores, rtol=1e-6, atol=1e-5)
    assert torch.equal(summary.top_indices, expected_summary.top_indices)
    prepared = active.prepare_observations(None, **full_args)
    cached = active.score_online_lse(None, prepared_observations=prepared)
    torch.testing.assert_close(cached.lse, summary.lse, rtol=0, atol=0)
    assert torch.equal(cached.top_indices, summary.top_indices)


def _pdb_volume(path, d=96):
    """Read actual 1ATP catalytic-chain atoms without benchmark import side effects."""
    fields, rows = [], []
    for line in path.read_text().splitlines():
        if line.startswith("_atom_site."):
            fields.append(line.split()[0].split(".", 1)[1])
        elif fields:
            if line.startswith(("#", "_")):
                break
            if line.strip():
                rows.append(dict(zip(fields, shlex.split(line))))
    counts = {}
    for row in rows:
        if row["group_PDB"] == "ATOM" and row.get("pdbx_PDB_model_num", "1") == "1":
            chain = row["label_asym_id"]
            counts[chain] = counts.get(chain, 0)+1
    chain = max(counts, key=counts.get)
    rows = [r for r in rows if r["label_asym_id"] == chain
            and r.get("pdbx_PDB_model_num", "1") == "1"
            and r.get("label_alt_id", ".") in (".", "?", "A")]
    xyz = np.array([[float(r[f"Cartn_{axis}"]) for axis in "xyz"] for r in rows])
    electrons = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15, "S": 16}
    mass = np.array([electrons[r["type_symbol"].upper()]*float(r["occupancy"]) for r in rows])
    points = (xyz-np.average(xyz, axis=0, weights=mass))/1.06+d//2
    sigma = 2.2/(math.sqrt(8*math.log(2))*1.06)
    extent = math.ceil(5*sigma)
    rho = np.zeros((d, d, d), dtype=np.float64)
    for p, weight in zip(points, mass):
        indices = [np.arange(max(0, math.floor(v)-extent), min(d, math.floor(v)+extent+2)) for v in p]
        assert all(len(a) for a in indices), "1ATP catalytic chain must fit test box"
        gx, gy, gz = [np.exp(-.5*((idx-v)/sigma)**2) for idx, v in zip(indices, p)]
        rho[np.ix_(indices[2], indices[1], indices[0])] += weight*gz[:, None, None]*gy[None, :, None]*gx[None, None, :]
    rho /= rho.sum()
    return torch.fft.rfftn(torch.fft.ifftshift(torch.from_numpy(rho))).contiguous()


@pytest.fixture(scope="module")
def pdb_1atp_case():
    candidates = [Path(os.environ.get("CRYOEM_1ATP_CIF", "/mnt/f/triton_cryoem_data/results_abinitio_v021/1ATP.cif")),
                  Path("F:/triton_cryoem_data/results_abinitio_v021/1ATP.cif")]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        pytest.skip("set CRYOEM_1ATP_CIF to a local 1ATP mmCIF for the structural test")
    grid = PolarRingGrid(96, bandlimit=15, n_phi=64, n_rings=18, radius=32,
                         device="cuda", dtype=torch.float32)
    volume = _pdb_volume(path).to(device="cuda", dtype=torch.complex64)
    frames = grid.fibonacci_frames(17)
    reference_grid = _copy_grid(grid)
    reference = _oracle(volume.cpu().to(torch.complex128), frames.cpu().double(), reference_grid)
    return volume, frames, grid, reference_grid, reference


@GPU
@pytest.mark.parametrize("matrix_dtype,tolerance", [(torch.float32, 5e-6), (torch.float16, 5e-4)])
def test_1atp_bank_accuracy_and_top16_agreement_under_strong_astigmatism(pdb_1atp_case, matrix_dtype, tolerance):
    volume, frames, grid, reference_grid, (cross, energy, norm, rings) = pdb_1atp_case
    actual = build_polar_template_bank(volume, frames, grid, matrix_dtype=matrix_dtype)
    assert _relative(actual.g, cross) < tolerance
    assert _relative(actual.h_even, energy) < tolerance
    assert _relative(actual.template_truncation_norm, norm) < 2e-4
    # Evaluate both represented banks with identical FP64 arithmetic so the test
    # isolates builder/packing error from the separate mixed-precision scorer.
    reference = object.__new__(PolarRingScorer)
    reference.grid, reference.matrix_dtype = reference_grid, torch.float64
    reference.oversample, reference.interpolation = 2, "cubic"
    reference.template_truncation_norm = norm
    reference.base_rotations = frames.cpu().double()
    reference._g, reference._h_even = cross, energy
    reference._prepare_harmonic_caches()
    represented = copy.copy(reference)
    represented._g = actual.g.detach().cpu().to(torch.complex128)
    represented._h_even = actual.h_even.detach().cpu().to(torch.complex128)
    represented._prepare_harmonic_caches()
    params = torch.tensor([[12000., 26000., .43, .0197, 2.7e7, .1, 1.06, 0., .2],
                           [9000., 28000., -.71, .0197, 2.7e7, .1, 1.06, 0., .2],
                           [28000., 10000., 1.17, .0197, 2.7e7, .1, 1.06, 0., .2]], dtype=torch.float64)
    assert bool(((params[:, 0]-params[:, 1]).abs() >= 14000).all())
    ctf = evaluate_ctf(params, reference_grid.coords.reshape(-1, 2), 96).reshape(3, 18, 64)
    # Fixed poses with separated Top-16 boundaries; FP16 does not guarantee
    # identical ranking for arbitrary observations with nearly tied scores.
    observations = ctf*torch.stack([torch.roll(rings[v], -a, -1) for v, a in ((1, 7), (8, 23), (6, 42))])
    exact_scores = reference.score(None, particle_rings=observations, ctf=ctf).flatten(1)
    actual_scores = represented.score(None, particle_rings=observations, ctf=ctf).flatten(1)
    assert _relative(actual_scores, exact_scores) < 2*tolerance
    exact_top = exact_scores.topk(16, dim=1).indices.sort(dim=1).values
    actual_top = actual_scores.topk(16, dim=1).indices.sort(dim=1).values
    assert torch.equal(actual_top, exact_top), "every particle must retain exactly the FP64 Top-16 set"


@GPU
@pytest.mark.parametrize("interpolation", ["cubic", "linear"])
@pytest.mark.parametrize("oversample", [1, 2])
@pytest.mark.parametrize("length", [6, 7])
def test_strict_legacy_banks_and_norm_with_custom_frames(interpolation, oversample, length):
    grid = PolarRingGrid(24, bandlimit=length, n_phi=32, n_rings=17, radius=9, device="cuda")
    # A real, broad spectrum gives a resolved truncation residual and exercises
    # all stencil corners, unlike a nearly bandlimited smooth Gaussian.
    gen = torch.Generator(device="cuda").manual_seed(762)
    volume = torch.fft.rfftn(torch.randn((24, 24, 24), generator=gen, device="cuda"))
    frames = grid.fibonacci_frames(9)
    frames[0] = torch.eye(3, device="cuda")  # both sides of kx=0
    frames[1] = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]], device="cuda")
    active = float(grid.radii[12])
    opts = dict(oversample=oversample, interpolation=interpolation, active_radius=active)
    legacy = PolarRingScorer(volume, frames, grid, use_fused_builder=False, **opts)
    actual = PolarRingScorer(volume, frames, grid, **opts)
    assert actual.use_fused_builder
    for x, y in ((actual._g, legacy._g), (actual._h_even, legacy._h_even),
                 (actual.template_truncation_norm, legacy.template_truncation_norm)):
        assert _relative(x, y.cpu()) < 5e-6
    half = PolarRingScorer(volume, frames, grid, matrix_dtype=torch.float16, **opts)
    assert _relative(half._g, legacy._g.cpu()) < 5e-4
    assert _relative(half._h_even, legacy._h_even.cpu()) < 5e-4


@GPU
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_csr_exact_coverage_and_per_corner_friedel(interpolation):
    from triton_cryoem.polar_template_builder import build_brick_csr, interpolate_brick_csr
    grid = PolarRingGrid(24, bandlimit=7, n_phi=30, n_rings=17, radius=9, device="cuda")
    frames = grid.fibonacci_frames(9)
    frames[0] = torch.eye(3, device="cuda")
    frames[1] = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]], device="cuda")
    k = grid.coords[:, :15].contiguous()
    gen = torch.Generator(device="cuda").manual_seed(991)
    fine = torch.fft.rfftn(torch.randn((24, 24, 24), generator=gen, device="cuda"))
    index = build_brick_csr(frames, k, 24, 1)
    ids, ends = index["ids"], index["ends"]
    assert torch.equal(ids.sort().values, torch.arange(ids.numel(), device="cuda", dtype=torch.int32))
    assert int(ends[-1]) == ids.numel() and bool((ends[1:]>=ends[:-1]).all())
    raw = interpolate_brick_csr(fine, frames, k, index, 1, interpolation)
    xy = k.reshape(-1, 2)
    points = frames[:, None, :, 0]*xy[None, :, :1]+frames[:, None, :, 1]*xy[None, :, 1:]
    expected = _gather_half(fine, points, 3, interpolation).reshape_as(raw)
    assert _relative(raw, expected.cpu()) < 5e-6


@GPU
@pytest.mark.parametrize("matrix_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("layer", ["A", "B"])
def test_1atp_layer_a_b_legacy_top16_and_posterior(pdb_1atp_case, matrix_dtype, layer):
    volume, frames, grid, _, _ = pdb_1atp_case
    old = PolarRingScorer(volume, frames, grid, matrix_dtype=matrix_dtype, use_fused_builder=False)
    new = PolarRingScorer(volume, frames, grid, matrix_dtype=matrix_dtype)
    params = torch.tensor([[12000., 26000., .43, .0197, 2.7e7, .1, 1.06, 0., .2]], device="cuda").repeat(3, 1)
    ctf = evaluate_ctf(params, grid.coords.flatten(0, 1), 96).reshape(3, 18, 64)
    gen = torch.Generator(device="cuda").manual_seed(119)
    if layer == "A":
        rings = old.template_rings
        y = ctf*torch.stack([torch.roll(rings[v], -a, -1) for v, a in ((1, 7), (8, 23), (6, 42))])
    else:
        # Cartesian projections followed by the public image resampling path.
        from triton_cryoem.ab_initio import fourier_coordinates, project_fourier
        coords = fourier_coordinates(96, grid.radius, device="cuda")
        values = project_fourier(prepare_oversampled_volume(volume), frames[[1, 8, 6]], coords*2)
        images = torch.zeros((3, 96, 49), device="cuda", dtype=torch.complex64)
        images[:, coords[:, 1]%96, coords[:, 0]] = values
        y = ctf*old.resample_particles(images)
    y = y+torch.randn(y.shape, generator=gen, device="cuda", dtype=y.dtype)*.003
    opts = dict(particle_rings=y, ctf=ctf, weights=torch.full_like(y.real, 100.))
    a, b = old.score(None, **opts).flatten(1), new.score(None, **opts).flatten(1)
    ta, tb = a.topk(16, dim=-1).indices, b.topk(16, dim=-1).indices
    assert torch.equal(ta.sort(-1).values, tb.sort(-1).values)
    pa, pb = a.double().log_softmax(-1), b.double().log_softmax(-1)
    kl = (pa.exp()*(pa-pb)).sum(-1)
    assert float(kl.max()) < (1e-7 if matrix_dtype == torch.float32 else 1e-5)
    online = new.score_online_lse(None, **opts)
    assert torch.equal(online.top_indices.sort(-1).values, tb.sort(-1).values)


@GPU
def test_view_superchunk_boundary_preserves_bank_offsets():
    grid = PolarRingGrid(16, bandlimit=3, n_phi=16, n_rings=3, radius=5, device="cuda")
    volume = _phantom(16).to(device="cuda", dtype=torch.complex64)
    frames = grid.fibonacci_frames(4101)
    actual = build_polar_template_bank(volume, frames, grid, oversample=1)
    indices = [0, 4095, 4096, 4100]
    expected = build_polar_template_bank(volume, frames[indices], grid, oversample=1)
    torch.testing.assert_close(actual.g[..., indices], expected.g, atol=0, rtol=0)
    torch.testing.assert_close(actual.h_even[..., indices], expected.h_even, atol=0, rtol=0)
    torch.testing.assert_close(actual.template_truncation_norm[indices], expected.template_truncation_norm, atol=0, rtol=0)


@GPU
@pytest.mark.parametrize("matrix_dtype", [torch.float32, torch.float16])
def test_1atp_physical_layer_b_noisy_off_bank_ctf_shifts(pdb_1atp_case, matrix_dtype):
    from benchmarks.cryoem.benchmark_polar_pka_synthetic import observations
    volume, frames, grid, _, _ = pdb_1atp_case
    data = observations(volume, grid, frames, n=4, q=3, snr=.01, seed=119)
    old = PolarRingScorer(volume, frames, grid, matrix_dtype=matrix_dtype, use_fused_builder=False)
    new = PolarRingScorer(volume, frames, grid, matrix_dtype=matrix_dtype)
    options = dict(ctf_params=data["params"], shifts=data["shifts"],
                   weights=data["sigma2_fourier"].reciprocal()[:, None, None])
    a = old.score(data["images"], **options).flatten(1)
    b = new.score(data["images"], **options).flatten(1)
    assert torch.equal(a.topk(16).indices.sort(-1).values, b.topk(16).indices.sort(-1).values)
    pa, pb = a.double().log_softmax(-1), b.double().log_softmax(-1)
    kl = (pa.exp()*(pa-pb)).sum(-1)
    assert float(kl.max()) < (1e-7 if matrix_dtype == torch.float32 else 1e-5)
