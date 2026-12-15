"""Streaming posterior and reduced-precision vendor contraction contracts."""
import math

import pytest
import torch

import triton_cryoem.polar_ring_fft as polar
from triton_cryoem.distributed import PoseShardSummary


def problem(dtype=torch.float64, device="cpu"):
    gen = torch.Generator().manual_seed(212)
    volume = torch.fft.rfftn(torch.randn((12,12,12),generator=gen,dtype=dtype)).to(device)
    grid = polar.PolarRingGrid(12,bandlimit=3,n_phi=16,n_rings=5,radius=3,
                               device=device,dtype=dtype)
    scorer = polar.PolarRingScorer(volume,grid=grid,n_views=5)
    y = torch.complex(torch.randn((3,5,16),generator=gen,dtype=dtype),
                      torch.randn((3,5,16),generator=gen,dtype=dtype)).to(device)
    shifts = torch.randn((3,7,2),generator=gen,dtype=dtype).to(device)*.4
    ctf = torch.randn((3,5,16),generator=gen,dtype=dtype).to(device)
    weights = torch.rand((3,5,16),generator=gen,dtype=dtype).to(device)
    return scorer,y,shifts,ctf,weights


@pytest.mark.parametrize("device,dtype", [("cpu", torch.float64),
    pytest.param("cuda", torch.float32, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU unavailable"))])
def test_shift_prior_is_in_global_lse_and_is_not_tempered(device,dtype):
    scorer,y,shifts,ctf,weights = problem(dtype,device)
    prior = -shifts.square().sum(-1)*13.
    dense = scorer.score(None,particle_rings=y,shifts=shifts,ctf=ctf,weights=weights)/.7
    dense += prior[:,:,None,None]
    expected = PoseShardSummary.from_scores(dense.flatten(1),16)
    actual = scorer.score_online_lse(None,particle_rings=y,shifts=shifts,ctf=ctf,
        weights=weights,shift_log_prior=prior,temperature=.7,topk=16,
        shift_chunk_size=3,view_chunk_size=2)
    tol = 1e-11 if dtype==torch.float64 else .003
    torch.testing.assert_close(actual.top_scores,expected.top_scores,atol=tol,rtol=tol)
    torch.testing.assert_close(actual.lse,expected.lse,atol=tol,rtol=tol)
    assert torch.equal(actual.top_indices,expected.top_indices)


@pytest.mark.parametrize("shared",[False,True])
def test_online_summary_chunks_ids_and_lse_match_dense(shared,monkeypatch):
    scorer,y,shifts,ctf,weights = problem()
    if shared:
        shifts=shifts[0]
    dense=scorer.score(None,particle_rings=y,shifts=shifts,ctf=ctf,weights=weights)
    expected=PoseShardSummary.from_scores(dense.flatten(1),19,temperature=.7)
    # The streaming path must never call the dense scorer, including per chunk.
    monkeypatch.setattr(scorer,"score",lambda *a,**k: pytest.fail("dense score called"))
    summary,info=scorer.score_online_lse(None,particle_rings=y,shifts=shifts,
        ctf=ctf,weights=weights,topk=19,temperature=.7,shift_chunk_size=3,
        view_chunk_size=2,return_diagnostics=True)
    torch.testing.assert_close(summary.top_scores,expected.top_scores,rtol=1e-12,atol=2e-12)
    torch.testing.assert_close(summary.lse,expected.lse,rtol=1e-12,atol=2e-12)
    assert torch.equal(summary.top_indices,expected.top_indices)
    assert info["peak_score_elements"] == len(y)*3*2*16
    assert info["score_chunks"] == 9
    assert info["output_elements"] == len(y)*(19*2+1)
    assert not info["full_pose_scores_materialized"]


def test_online_ties_empty_particles_no_shifts_and_wrapper():
    scorer,y,shifts,_,_ = problem()
    zero=torch.zeros_like(y,requires_grad=True)
    summary=polar.score_so3_polar_online_lse(None,None,scorer=scorer,
        particle_rings=zero,shifts=shifts,weights=0.,topk=100,
        view_chunk_size=2,shift_chunk_size=2)
    assert torch.equal(summary.top_indices,torch.arange(100)[None].expand(3,-1))
    torch.testing.assert_close(summary.lse,torch.full((3,),float(7*5*16),dtype=torch.float64).log())
    assert not summary.top_scores.requires_grad
    no_shift=scorer.score_online_lse(None,particle_rings=y,topk=100)
    expected=PoseShardSummary.from_scores(scorer.score(None,particle_rings=y).flatten(1),100)
    torch.testing.assert_close(no_shift.top_indices,expected.top_indices)
    torch.testing.assert_close(no_shift.lse,expected.lse)
    empty=scorer.score_online_lse(None,particle_rings=y[:0],topk=7)
    assert empty.top_scores.shape==(0,7) and empty.lse.shape==(0,)


@pytest.mark.parametrize("bad",[{"shift_chunk_size":0},{"view_chunk_size":True},
    {"topk":0},{"temperature":0.},{"shifts":torch.empty(0,2)},
    {"shifts":torch.zeros(2,3,2)},{"weights":-1.}])
def test_online_validation(bad):
    scorer,y,*_=problem()
    with pytest.raises(ValueError):
        scorer.score_online_lse(None,particle_rings=y,**bad)


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="GPU unavailable"))])
@pytest.mark.parametrize("dtype,rtol",[(torch.float16,1e-3),(torch.bfloat16,8e-3)])
def test_reduced_complex_batched_mm_accuracy_and_certificate(device,dtype,rtol):
    gen=torch.Generator().manual_seed(134)
    a=(torch.randn((9,5,37),generator=gen,dtype=torch.complex64)*4000).to(device)
    b=(torch.randn((9,37,11),generator=gen,dtype=torch.complex64)*.002).to(device)
    actual=polar._complex_harmonic_mm(a,b,dtype)
    expected=a.to(torch.complex128)@b.to(torch.complex128)
    assert actual.dtype==torch.complex64
    assert (actual-expected).norm()/expected.norm()<rtol
    real,bound=polar._scaled_mm(a.real,b.real,matrix_dtype=dtype,return_error_bounds=True)
    assert bool(((real.double()-a.real.double()@b.real.double()).abs()<=bound).all())


@pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")
def test_half_mm_vendor_unsupported_falls_back_without_half_output(monkeypatch):
    a=torch.full((2,3,17),200.,device="cuda",dtype=torch.float16)
    b=torch.full((2,17,4),200.,device="cuda",dtype=torch.float16)
    monkeypatch.setattr(polar,"_VENDOR_HALF_MM_SUPPORT",{})
    monkeypatch.setattr(polar,"triton",None)
    monkeypatch.setattr(torch,"bmm",lambda *a,**k: (_ for _ in ()).throw(TypeError("out_dtype")))
    actual=polar._half_mm(a,b)
    assert actual.dtype==torch.float32 and bool(torch.isfinite(actual).all())
    torch.testing.assert_close(actual,a.float()@b.float())


@pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")
def test_half_mm_legacy_amd_uses_fp32_fallback(monkeypatch):
    from types import SimpleNamespace
    a=torch.full((2,3,17),200.,device="cuda",dtype=torch.float16)
    b=torch.full((2,17,4),200.,device="cuda",dtype=torch.float16)
    monkeypatch.setattr(torch.cuda,"get_device_properties",lambda *a: SimpleNamespace(gcnArchName="gfx906"))
    monkeypatch.setattr(torch,"bmm",lambda *a,**k: pytest.fail("legacy GPU used half vendor kernel"))
    actual=polar._half_mm(a,b)
    torch.testing.assert_close(actual,a.float()@b.float())


@pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")
@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
def test_fused_complex_pack_resolves_conjugate_views_and_extreme_scales(dtype):
    torch.manual_seed(183)
    a=torch.randn((3,5,37),device="cuda",dtype=torch.complex64)*1e20
    b=torch.randn((3,11,37),device="cuda",dtype=torch.complex64).transpose(-1,-2)*1e-20
    a[0]=0
    actual=polar._complex_harmonic_mm(a.conj(),b.conj(),dtype)
    expected=a.conj().to(torch.complex128)@b.conj().to(torch.complex128)
    assert bool(torch.isfinite(actual).all())
    assert torch.count_nonzero(actual[0])==0
    assert (actual-expected).norm()/expected.norm()<(1e-3 if dtype==torch.float16 else 8e-3)


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="GPU unavailable"))])
def test_fp16_scaling_preserves_products_with_nonoverlapping_radial_peaks(device):
    # CTF-energy and template-energy radial peaks need not coincide. Unit-peak
    # normalization plus FP16 denormal flushing erased both products here.
    a=torch.tensor([[[1.,1e-5]]],device=device,dtype=torch.complex64)
    b=torch.tensor([[[1e-5],[1.]]],device=device,dtype=torch.complex64)
    expected=a.to(torch.complex128)@b.to(torch.complex128)
    actual=polar._complex_harmonic_mm(a,b,torch.float16)
    torch.testing.assert_close(actual.to(torch.complex128),expected,rtol=1e-3,atol=0)
    actual_real,bound=polar._scaled_mm(a.real,b.real,return_error_bounds=True)
    torch.testing.assert_close(actual_real.double(),expected.real,rtol=1e-3,atol=0)
    assert bool(((actual_real.double()-expected.real).abs()<=bound).all())


def test_active_harmonics_and_prepacked_static_bank(monkeypatch):
    scorer,y,shifts,ctf,weights = problem()
    assert scorer._g.shape[0] == scorer.grid.bandlimit+1
    assert scorer._h.shape[0] == 2*scorer.grid.bandlimit+1
    expected = scorer.score(None,particle_rings=y,shifts=shifts,ctf=ctf,weights=weights)
    pointers = [scorer._cross_bank["packed"].data_ptr(),scorer._energy_bank["packed"].data_ptr()]
    monkeypatch.setattr(polar,"_prepare_static_harmonics",lambda *a: pytest.fail("static bank repacked"))
    actual = scorer.score(None,particle_rings=y,shifts=shifts,ctf=ctf,weights=weights,shift_chunk_size=1)
    torch.testing.assert_close(actual,expected,rtol=1e-13,atol=2e-12)
    assert pointers == [scorer._cross_bank["packed"].data_ptr(),scorer._energy_bank["packed"].data_ptr()]


@pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")
@pytest.mark.parametrize("matrix_dtype",[torch.float16,torch.float32])
def test_fused_dft_fp64_summary_without_angle_tensor(matrix_dtype,monkeypatch):
    scorer,y,shifts,ctf,weights = problem(torch.float32,"cuda")
    scorer.matrix_dtype = matrix_dtype
    scorer._prepare_harmonic_caches()
    dense = scorer.score(None,particle_rings=y,shifts=shifts,ctf=ctf,weights=weights)
    expected = PoseShardSummary.from_scores(dense.flatten(1),16,temperature=.7)
    monkeypatch.setattr(PoseShardSummary,"from_scores",lambda *a,**kw: pytest.fail("angle scores materialized"))
    actual,info = scorer.score_online_lse(None,particle_rings=y,shifts=shifts,
        ctf=ctf,weights=weights,topk=16,temperature=.7,shift_chunk_size=3,
        view_chunk_size=2,return_diagnostics=True)
    assert info["fused_dft_online"] and info["peak_score_elements"] == 0
    assert actual.lse.dtype == torch.float64
    # The FP16 path now uses one WMMA product; its arithmetic contract is
    # 5e-4, while split-WMMA FP32 retains the tighter synthesis tolerance.
    tolerance = 5e-4 if matrix_dtype == torch.float16 else 3e-6
    torch.testing.assert_close(actual.top_scores,expected.top_scores,rtol=tolerance,atol=.002)
    torch.testing.assert_close(actual.lse,expected.lse,rtol=tolerance,atol=.002)
    assert torch.equal(actual.top_indices,expected.top_indices)
    # Non-divisible row tiles and ties must prefer global (q,v,alpha) IDs.
    tied = scorer.score_online_lse(None,particle_rings=y,shifts=shifts,
        weights=0.,topk=16,shift_chunk_size=3,view_chunk_size=2)
    assert torch.equal(tied.top_indices,torch.arange(16,device=y.device)[None].expand(len(y),-1))
    torch.testing.assert_close(tied.lse,torch.full((len(y),),float(7*5*16),device=y.device,dtype=torch.float64).log())


@pytest.mark.parametrize("device,matrix_dtype", [("cpu",torch.float64),
    pytest.param("cuda",torch.float16,marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")),
    pytest.param("cuda",torch.float32,marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable"))])
def test_lse_only_and_stage_profile_preserve_streamed_posterior(device,matrix_dtype):
    scorer,y,shifts,ctf,weights = problem(torch.float64 if device=="cpu" else torch.float32,device)
    scorer.matrix_dtype = matrix_dtype
    scorer._prepare_harmonic_caches()
    # Q*V=70 exercises multiple split blocks and a partially occupied tail.
    shifts = torch.cat((shifts,shifts+.13),dim=1)
    options = dict(particle_rings=y,shifts=shifts,ctf=ctf,weights=weights,shift_chunk_size=14)
    reduction = dict(topk=16,temperature=.7,view_chunk_size=5)
    full = scorer.score_online_lse(None,**options,**reduction)
    dense = scorer.score(None,particle_rings=y,shifts=shifts,ctf=ctf,weights=weights)
    expected_lse = torch.logsumexp(dense.flatten(1).double()/.7,dim=1)
    tolerance = 5e-4 if matrix_dtype==torch.float16 else (3e-6 if device=="cuda" else 1e-12)
    torch.testing.assert_close(full.lse,expected_lse,rtol=tolerance,atol=.002 if device=="cuda" else 2e-12)
    prepared = scorer.prepare_observations(None,**options)
    timing_keys = {"particle_harmonic_prep_ms","energy_and_radial_gemm_ms",
                   "dft_stage1_ms","flash_reduce_stage2_ms"}
    for observations in (options,{"prepared_observations":prepared}):
        only,info = scorer.score_online_lse(None,**observations,**reduction,
            lse_only=True,profile_stages=device=="cuda",return_diagnostics=True)
        assert only.top_scores.shape == only.top_indices.shape == (len(y),0)
        assert only.top_scores.dtype == only.lse.dtype == torch.float64
        assert only.top_indices.dtype == torch.int64
        torch.testing.assert_close(only.lse,full.lse,rtol=3e-6 if device=="cuda" else 1e-12,
                                   atol=2e-6 if device=="cuda" else 2e-12)
        assert info["lse_only"] and info["output_elements"] == len(y)
        assert not info["topk_exact_refinement"]
        if device=="cuda":
            assert info["fused_dft_online"] and info["peak_score_elements"] == 0
            assert set(info["stage_timings_ms"]) == timing_keys
            assert all(math.isfinite(value) and value>=0 for value in info["stage_timings_ms"].values())
        else:
            assert not info["fused_dft_online"] and info["stage_timings_ms"] is None
    if device=="cuda":
        profiled,info = scorer.score_online_lse(None,prepared_observations=prepared,
            **reduction,profile_stages=True)
        torch.testing.assert_close(profiled.top_scores,full.top_scores,rtol=0,atol=0)
        assert torch.equal(profiled.top_indices,full.top_indices)
        torch.testing.assert_close(profiled.lse,full.lse,rtol=0,atol=0)
        assert set(info["stage_timings_ms"]) == timing_keys
        assert all(math.isfinite(value) and value>=0 for value in info["stage_timings_ms"].values())


def test_cpu_stage_profile_rejects_cuda_event_timing():
    scorer,y,*_ = problem()
    with pytest.raises(ValueError,match="CUDA|ROCm"):
        scorer.score_online_lse(None,particle_rings=y,profile_stages=True)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")
@pytest.mark.parametrize("field",["particle_rings","ctf","weights","shifts"])
def test_fused_online_validation_checks_nonfinite_and_broadcast_inputs(field):
    scorer,y,shifts,ctf,weights = problem(torch.float32,"cuda")
    options = dict(particle_rings=y,shifts=shifts,ctf=ctf,weights=weights)
    options[field] = options[field].clone()
    options[field].flatten()[0] = -1 if field == "weights" else float("nan")
    with pytest.raises(ValueError,match="finite"):
        scorer.score_online_lse(None,**options)
    # Complex CTF, scalar weight, strided particles and shared shifts exercise
    # the validator's broadcast strides independently of the scoring kernels.
    options = dict(particle_rings=y.flip(-1),
        ctf=ctf.to(torch.complex64)*(.9+.2j),weights=.7,shifts=shifts[0])
    clean = scorer.score_online_lse(None,**options,topk=16)
    assert torch.isfinite(clean.lse).all()
    expected = PoseShardSummary.from_scores(scorer.score(None,**options).flatten(1),16)
    torch.testing.assert_close(clean.top_scores,expected.top_scores,rtol=3e-6,atol=.002)
    torch.testing.assert_close(clean.lse,expected.lse,rtol=3e-6,atol=.002)
    assert torch.equal(clean.top_indices,expected.top_indices)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")
@pytest.mark.parametrize("angles,bandlimit",[(2,0),(4,0),(8,1)])
def test_online_small_angle_grids_use_portable_synthesis(angles,bandlimit):
    torch.manual_seed(719)
    grid = polar.PolarRingGrid(8,bandlimit=bandlimit,n_phi=angles,n_rings=3,
                               radius=2,device="cuda")
    volume = torch.fft.rfftn(torch.randn((8,8,8),device="cuda"))
    scorer = polar.PolarRingScorer(volume,grid=grid,n_views=3,oversample=1)
    rings = torch.randn((2,3,angles),device="cuda",dtype=torch.complex64)
    shifts = torch.tensor([[0.,0.],[.2,-.3]],device="cuda")
    dense = scorer.score(None,particle_rings=rings,shifts=shifts)
    expected = PoseShardSummary.from_scores(dense.flatten(1),5)
    actual,info = scorer.score_online_lse(None,particle_rings=rings,shifts=shifts,
        topk=5,return_diagnostics=True)
    assert not info["fused_dft_online"]
    torch.testing.assert_close(actual.top_scores,expected.top_scores)
    torch.testing.assert_close(actual.lse,expected.lse)
    assert torch.equal(actual.top_indices,expected.top_indices)


@pytest.mark.parametrize("device,dtype",[("cpu",torch.float64),
    pytest.param("cuda",torch.float16,marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")),
    pytest.param("cuda",torch.float32,marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable"))])
def test_prepared_observations_are_input_snapshots_reusable_across_references(device,dtype,monkeypatch):
    scorer,y,shifts,ctf,weights = problem(torch.float64 if device=="cpu" else torch.float32,device)
    scorer.matrix_dtype = dtype
    scorer._prepare_harmonic_caches()
    prepared = scorer.prepare_observations(None,particle_rings=y,shifts=shifts,
        ctf=ctf,weights=weights,shift_chunk_size=3)
    assert prepared.retained_bytes > 0
    assert len(prepared.cross_harmonics) == 3
    volume = torch.fft.rfftn(torch.randn((12,12,12),device=device,dtype=y.real.dtype))
    updated = polar.PolarRingScorer(volume,grid=scorer.grid,n_views=4,matrix_dtype=dtype)
    expected = updated.score_online_lse(None,particle_rings=y,shifts=shifts,
        ctf=ctf,weights=weights,shift_chunk_size=3,topk=16)
    monkeypatch.setattr(updated,"prepare_observations",lambda *a,**k: pytest.fail("observations prepared twice"))
    # A snapshot owns its coefficients, rather than referencing mutable inputs.
    y.zero_(); ctf.zero_(); weights.zero_(); shifts.add_(5.)
    actual,info = updated.score_online_lse(None,prepared_observations=prepared,
        topk=16,view_chunk_size=2,return_diagnostics=True)
    torch.testing.assert_close(actual.top_scores,expected.top_scores)
    torch.testing.assert_close(actual.lse,expected.lse)
    assert torch.equal(actual.top_indices,expected.top_indices)
    assert info["observations_prepared"] and info["prepared_observation_bytes"]==prepared.retained_bytes


def test_prepared_observations_reject_grid_dtype_and_argument_mismatches():
    scorer,y,shifts,ctf,weights = problem()
    prepared = scorer.prepare_observations(None,particle_rings=y,shifts=shifts,
        ctf=ctf,weights=weights,shift_chunk_size=3)
    for extra in ({"particle_rings":y},{"ctf":ctf},{"weights":weights},{"shifts":shifts},
                  {"shift_chunk_size":1}):
        with pytest.raises(ValueError,match="prepared_observations"):
            scorer.score_online_lse(None,prepared_observations=prepared,**extra)
    scorer.matrix_dtype = torch.float32
    with pytest.raises(ValueError,match="matrix_dtype"):
        scorer.score_online_lse(None,prepared_observations=prepared)
    scorer.matrix_dtype = torch.float64
    scorer.grid.coords.add_(.01)
    with pytest.raises(ValueError,match="grid"):
        scorer.score_online_lse(None,prepared_observations=prepared)


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="GPU unavailable"))])
def test_prepared_observations_empty_particle_batch(device):
    scorer,y,*_ = problem(torch.float64 if device=="cpu" else torch.float32,device)
    prepared = scorer.prepare_observations(None,particle_rings=y[:0])
    result = scorer.score_online_lse(None,prepared_observations=prepared,topk=7)
    assert prepared.retained_bytes == 0
    assert result.top_scores.shape == (0,7) and result.lse.shape == (0,)
    only,info = scorer.score_online_lse(None,prepared_observations=prepared,topk=7,
        lse_only=True,profile_stages=device=="cuda",return_diagnostics=True)
    assert only.top_scores.shape == only.top_indices.shape == (0,0)
    assert only.lse.shape == (0,) and info["output_elements"] == 0
    assert info["score_chunks"] == 0
    if device=="cuda":
        assert all(math.isfinite(value) and value>=0 for value in info["stage_timings_ms"].values())
        assert info["stage_timings_ms"]["energy_and_radial_gemm_ms"] == 0


def test_prepared_observations_with_inference_mode_grid():
    with torch.inference_mode():
        scorer,y,shifts,ctf,weights = problem()
        prepared = scorer.prepare_observations(None,particle_rings=y,shifts=shifts,
            ctf=ctf,weights=weights)
        expected = scorer.score_online_lse(None,particle_rings=y,shifts=shifts,
            ctf=ctf,weights=weights)
        actual = scorer.score_online_lse(None,prepared_observations=prepared)
        torch.testing.assert_close(actual.top_indices,expected.top_indices)
        torch.testing.assert_close(actual.lse,expected.lse)


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="GPU unavailable"))])
@pytest.mark.parametrize("shared_prior",[False,True])
@pytest.mark.parametrize("q_count",[3,17])
@pytest.mark.parametrize("sample_count",[15,16])
def test_gumbel_global_topk_keeps_more_than_two_angles_and_exact_lse(device,shared_prior,q_count,sample_count):
    # All 15 winners come from one (q,v). Keeping only its local Top-2
    # cannot possibly reproduce this exact global sample or its threshold.
    dtype = torch.float64 if device == "cpu" else torch.float32
    grid = polar.PolarRingGrid(12,bandlimit=3,n_phi=16,n_rings=5,radius=3,
                              device=device,dtype=dtype)
    scorer = polar.PolarRingScorer(torch.zeros((12,12,7),device=device,
        dtype=torch.complex128 if device=="cpu" else torch.complex64),
        grid=grid,n_views=1,matrix_dtype=torch.float64 if device=="cpu" else torch.float16)
    rings = torch.zeros((7,5,16),device=device,dtype=scorer._g.dtype)
    shifts = torch.zeros((q_count,2),device=device,dtype=dtype)
    prior = -100.*torch.arange(q_count,device=device,dtype=dtype)
    if not shared_prior:
        prior = prior.expand(len(rings),-1).clone()
        prior[:,0] += torch.arange(len(rings),device=device,dtype=dtype)*.2
    result,info = scorer.score_online_lse(None,particle_rings=rings,shifts=shifts,
        shift_log_prior=prior,topk=sample_count,gumbel_seed=823,
        shift_chunk_size=2 if q_count==3 else q_count,
        return_diagnostics=True)
    raw = prior.expand(len(rings),-1).repeat_interleave(16,dim=1).double()
    offsets = torch.arange(raw.numel(),device=device,dtype=torch.int64).reshape_as(raw)
    perturbed = raw+polar._philox_gumbel(823,offsets)
    top = perturbed.topk(sample_count+1,dim=1)
    torch.testing.assert_close(result.top_indices,top.indices[:,:sample_count])
    assert bool((result.top_indices < 16).all())
    torch.testing.assert_close(result.top_scores,raw.gather(1,result.top_indices),
                               rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(result.lse,raw.logsumexp(1),rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(result.perturbed_scores,top.values[:,:sample_count],rtol=2e-6,atol=2e-6)
    torch.testing.assert_close(result.threshold,top.values[:,sample_count]-raw.logsumexp(1),
                               rtol=2e-6,atol=2e-6)
    assert result.ht_weights.dtype == result.normalized_weights.dtype == torch.float64
    torch.testing.assert_close(result.normalized_weights.sum(1),torch.ones_like(result.lse))
    if device == "cuda":
        assert info["fused_dft_online"] and info["peak_score_elements"] == 0


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="GPU unavailable"))])
def test_gumbel_seed_chunk_invariance_and_additive_score_gauge(device):
    scorer,y,shifts,ctf,weights = problem(torch.float64 if device=="cpu" else torch.float32,device)
    weights = weights*.001
    prior = -shifts.square().sum(-1)
    options = dict(particle_rings=y,shifts=shifts,ctf=ctf,weights=weights,
                   shift_log_prior=prior,topk=15,temperature=.7,gumbel_seed=1047)
    one = scorer.score_online_lse(None,**options)
    chunked = scorer.score_online_lse(None,**options,shift_chunk_size=2,view_chunk_size=2)
    torch.testing.assert_close(one.top_indices,chunked.top_indices)
    tol = 2e-5 if device=="cuda" else 2e-12
    for key in ("top_scores","lse","perturbed_scores","threshold","ht_weights"):
        torch.testing.assert_close(getattr(one,key),getattr(chunked,key),rtol=tol,atol=tol)
    repeated = scorer.score_online_lse(None,**options)
    torch.testing.assert_close(repeated.top_indices,one.top_indices)
    torch.testing.assert_close(repeated.ht_weights,one.ht_weights,rtol=0,atol=0)
    other = scorer.score_online_lse(None,**(options | {"gumbel_seed":1048}))
    assert not torch.equal(one.top_indices,other.top_indices)
    torch.testing.assert_close(one.lse,other.lse,rtol=0,atol=0)
    deterministic = scorer.score_online_lse(None,**(options | {"gumbel_seed":None}))
    torch.testing.assert_close(one.lse,deterministic.lse,rtol=tol,atol=tol)
    # The threshold supplied to HT is a normalized log-probability threshold.
    # Mixing raw ell+G kappa with log p makes this gauge invariance fail badly.
    shifted = scorer.score_online_lse(None,**(options | {"shift_log_prior":prior+100.}))
    torch.testing.assert_close(shifted.top_indices,one.top_indices)
    gauge_tol = 3e-4 if device=="cuda" else 2e-12
    torch.testing.assert_close(shifted.lse,one.lse+100.,rtol=gauge_tol,atol=gauge_tol)
    torch.testing.assert_close(shifted.ht_weights,one.ht_weights,rtol=gauge_tol,atol=gauge_tol)
    torch.testing.assert_close(shifted.threshold,one.threshold,rtol=gauge_tol,atol=gauge_tol)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")
def test_gumbel_fused_path_avoids_portable_score_fft_cdf_and_dense_pose_scores(monkeypatch):
    scorer,y,shifts,ctf,weights = problem(torch.float32,"cuda")
    scorer.matrix_dtype = torch.float16
    scorer._prepare_harmonic_caches()
    prepared = scorer.prepare_observations(None,particle_rings=y,shifts=shifts,
        ctf=ctf,weights=weights*.001,shift_chunk_size=3)
    def forbidden(*args,**kwargs):
        pytest.fail("fused Gumbel sampling called portable FFT/CDF or dense scoring")
    original_irfft = torch.fft.irfft
    def energy_only_irfft(coeff,*args,**kwargs):
        # The shift-invariant [N,V,A/2] energy transform is shared by all
        # shifts. A [N,Q,V,A] likelihood transform would be the old sampler.
        assert coeff.ndim == 3 and kwargs.get("n") == scorer.grid.n_phi//2
        return original_irfft(coeff,*args,**kwargs)
    monkeypatch.setattr(torch.fft,"irfft",energy_only_irfft)
    monkeypatch.setattr(torch,"cumsum",forbidden)
    monkeypatch.setattr(torch.Tensor,"cumsum",forbidden)
    monkeypatch.setattr(scorer,"score",forbidden)
    monkeypatch.setattr(PoseShardSummary,"from_scores",forbidden)
    sample,info = scorer.score_online_lse(None,prepared_observations=prepared,
        shift_log_prior=-shifts.square().sum(-1),gumbel_seed=298,topk=15,
        profile_stages=True,return_diagnostics=True)
    assert info["fused_dft_online"] and info["peak_score_elements"] == 0
    assert not info["full_pose_scores_materialized"]
    assert info["full_grid_synthesis_passes"] == 1 and info["posterior_cdf_passes"] == 0
    assert sample.top_indices.shape == (3,15)
    # Record actual component timings without a hardware-dependent speed gate.
    assert all(math.isfinite(x) and x>=0 for x in info["stage_timings_ms"].values())


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="GPU unavailable"))])
@pytest.mark.parametrize("snr",[.02,1.])
def test_gumbel_ht_expectation_matches_bruteforce_flat_and_peaked(device,snr):
    # Independent particle-row counters provide 4096 replicates of the same
    # finite-grid posterior. Calibrate likelihood contrast to two information
    # regimes, then compare against its exact discrete expectation, including
    # angular, view, shift, and constant observables.
    dtype = torch.float64 if device=="cpu" else torch.float32
    scorer,y,shifts,ctf,weights = problem(dtype,device)
    if device=="cuda":
        scorer.matrix_dtype = torch.float16
        scorer._prepare_harmonic_caches()
    y,shifts,ctf,weights = y[:1],shifts[0,:3],ctf[:1],weights[:1]
    unscaled = scorer.score(None,particle_rings=y,shifts=shifts,ctf=ctf,weights=weights)
    weights = weights*(10.*snr/unscaled.double().std())
    prior = shifts.new_tensor([0.,-.15,-.35])*snr
    raw = scorer.score(None,particle_rings=y,shifts=shifts,ctf=ctf,weights=weights).double()
    raw = (raw+prior[None,:,None,None]).flatten()
    probability = raw.softmax(0)
    trials = 4096
    result = scorer.score_online_lse(None,
        particle_rings=y.expand(trials,-1,-1),shifts=shifts,
        ctf=ctf.expand(trials,-1,-1),weights=weights.expand(trials,-1,-1),
        shift_log_prior=prior,gumbel_seed=9211,topk=15)
    ids = torch.arange(len(raw),device=device)
    observables = torch.stack((torch.ones_like(raw),ids.double()/(len(raw)-1),
        (ids%16*2*math.pi/16).cos().double(),(ids//80==1).double(),
        ((ids//16)%5==2).double()),dim=1)
    exact = probability@observables
    estimates = (result.ht_weights[:,:,None]*observables[result.top_indices]).sum(1)
    standard_error = estimates.std(0,unbiased=True)/math.sqrt(trials)
    # Fixed seed and a six-standard-error bound avoid flaky claims from a few
    # draws; a small FP16 synthesis allowance is separate from MC uncertainty.
    tolerance = 6*standard_error+(2e-3 if device=="cuda" else 1e-10)
    assert bool(((estimates.mean(0)-exact).abs() <= tolerance).all()), (
        estimates.mean(0),exact,standard_error)
    assert bool(torch.isfinite(result.ht_weights).all())
    assert bool((result.top_indices.sort(1).values.diff(dim=1)>0).all())
    torch.testing.assert_close(result.normalized_weights.sum(1),torch.ones_like(result.lse))
    if snr == .02:
        assert float(result.captured_mass.mean()) < .15
        # HT estimates are unbiased, not individually normalized to one.
        assert float(result.ht_weights.sum(1).std()) > .05
    else:
        assert float(result.captured_mass.mean()) > .65


def test_gumbel_exhaustive_domain_has_exact_posterior_weights():
    scorer,y,shifts,ctf,weights = problem()
    options = dict(particle_rings=y[:1],shifts=shifts[:1,:1],ctf=ctf[:1],weights=weights[:1]*.001)
    raw = scorer.score(None,**options).flatten(1)
    result = scorer.score_online_lse(None,**options,topk=raw.shape[1]+10,gumbel_seed=3)
    assert result.top_indices.shape == raw.shape
    assert bool(torch.isneginf(result.threshold).all())
    expected = raw.softmax(1).gather(1,result.top_indices)
    torch.testing.assert_close(result.ht_weights,expected,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(result.normalized_weights,expected,rtol=1e-12,atol=1e-12)


def test_philox_counter_uses_high_bits_and_open_uniform_tail():
    offsets = torch.arange(2048,dtype=torch.int64)
    first = polar._philox_gumbel(389,offsets)
    high = polar._philox_gumbel(389,offsets+2**32)
    assert bool(torch.isfinite(first).all()) and bool(torch.isfinite(high).all())
    assert not torch.equal(first,high)
    torch.testing.assert_close(first,polar._philox_gumbel(389,offsets),rtol=0,atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU unavailable")
def test_gpu_philox_replay_preserves_64bit_particle_row_counters():
    total,seed = 2**31-1,2**40+389
    indices = torch.arange(32,device="cuda",dtype=torch.int64).reshape(8,4)
    output = torch.empty_like(indices,dtype=torch.float32)
    polar._polar_gumbel_replay_kernel[(1,)](indices,output,seed,total,4,32,256)
    counters = torch.arange(8,dtype=torch.int64)[:,None]*total+indices.cpu()
    expected = polar._philox_gumbel(seed,counters)
    torch.testing.assert_close(output.cpu(),expected,rtol=2e-6,atol=2e-6)
