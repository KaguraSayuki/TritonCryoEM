"""Synthetic WMMA posterior benchmark, with blind-data guard enabled.

Measures already-prepared observations. It never opens experimental spectra,
pose metadata, maps, references, or the standalone Phase 1 backup.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from benchmarks.cryoem.run_empiar10335_fused_blind import guard

guard()
import torch
import triton

from triton_cryoem.bayesian import gaussian_shift_log_prior, sample_polar_posterior
from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer


CASES = [(8,25,256,16), (32,25,256,16), (8,169,256,16),
         (32,169,256,16), (8,25,1024,32), (32,25,1024,32),
         (8,169,1024,32), (32,169,1024,32)]


def measure(fn, repeats):
    """Exclude compilation and a full warm-up, include GPU launch gaps."""
    value = fn()
    torch.cuda.synchronize()
    del value
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events, wall = [], []
    for _ in range(repeats):
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin = time.perf_counter()
        start.record()
        value = fn()
        end.record()
        end.synchronize()
        events.append(start.elapsed_time(end))
        wall.append(1000*(time.perf_counter()-begin))
    return value, dict(cuda_event_ms=events, median_cuda_event_ms=statistics.median(events),
        wall_ms=wall, median_wall_ms=statistics.median(wall),
        baseline_allocated_bytes=base, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_increment_bytes=torch.cuda.max_memory_allocated()-base,
        peak_reserved_bytes=torch.cuda.max_memory_reserved())


def run_case(case, args):
    n,q,v,nr = case
    torch.manual_seed(20261213)
    grid = PolarRingGrid(128,bandlimit=63,n_phi=256,n_rings=nr,radius=20.,device="cuda")
    volume = torch.fft.rfftn(torch.randn((128,128,128),device="cuda"))*.001
    started = time.perf_counter()
    scorer = PolarRingScorer(volume,grid=grid,n_views=v,matrix_dtype=torch.float16,oversample=1)
    side = int(q**.5)
    axis = (torch.arange(side,device="cuda")-(side-1)/2)*1.5
    shifts = torch.stack(torch.meshgrid(axis,axis,indexing="ij"),-1).reshape(q,2)
    prior = gaussian_shift_log_prior(shifts,10.)
    particles = torch.randn((n,nr,256),device="cuda",dtype=torch.complex64)*.1
    ctf = torch.randn((n,nr,256),device="cuda")
    prepared = scorer.prepare_observations(None,particle_rings=particles,ctf=ctf,
        shifts=shifts,weights=.05,shift_chunk_size=min(q,25))
    torch.cuda.synchronize()
    setup_ms = 1000*(time.perf_counter()-started)
    del volume
    view_chunk = min(v,256)
    options = dict(prepared_observations=prepared,shift_log_prior=prior,
                   topk=15,gumbel_seed=39287,view_chunk_size=view_chunk)
    sample,fused = measure(lambda:scorer.score_online_lse(None,**options),args.repeats)
    _,diagnostics = scorer.score_online_lse(None,**options,profile_stages=True,return_diagnostics=True)
    poses = n*q*v*256
    output = dict(batch=n,shifts=q,views=v,angles=256,cross_harmonics=64,rings=nr,
        total_scores_per_batch=poses,shift_chunk_size=prepared.shift_chunk_size,
        fused_view_chunk_size=view_chunk,legacy_view_chunk_size=32,
        matrix_dtype="float16",setup_and_observation_prepare_ms=setup_ms,
        prepared_observation_bytes=prepared.retained_bytes,
        scorer_resident_bytes=scorer.scorer_resident_bytes,
        fused=fused,fused_diagnostics=diagnostics,
        sampled_metrics=dict(lse_mean=sample.lse.mean().item(),
            raw_log_score_mean=sample.top_scores.mean().item(),
            ht_sum_mean=sample.ht_weights.sum(-1).mean().item(),
            normalized_sum_max_error=(sample.normalized_weights.sum(-1)-1).abs().max().item(),
            captured_posterior_mass_mean=sample.captured_mass.mean().item(),
            all_sample_ids_distinct=bool((sample.top_indices.sort(-1).values.diff(dim=-1)>0).all())))
    if poses <= args.max_legacy_scores:
        legacy_result,legacy = measure(lambda:sample_polar_posterior(scorer,prepared,
            samples=15,shift_log_prior=prior,view_chunk_size=32,
            diagnostic_topk=False,return_scores=True),args.repeats)
        _,reference,mass,_ = legacy_result
        output.update(legacy=legacy,
            speed_ratio_legacy_over_fused=legacy["median_cuda_event_ms"]/fused["median_cuda_event_ms"],
            lse_max_absolute_difference=(sample.lse-reference.lse).abs().max().item(),
            legacy_cdf_total_max_error=(mass-1).abs().max().item())
    else:
        output["legacy_skipped"] = "Exceeds configured score budget; no extrapolated speed ratio."
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("operator_benchmark.json"))
    parser.add_argument("--cases",default="0,1,2,3,4,5,6,7")
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--max-legacy-scores",type=int,default=120_000_000)
    args = parser.parse_args()
    if args.repeats < 1 or not torch.cuda.is_available():
        raise ValueError("A GPU and positive repeats are required")
    props = torch.cuda.get_device_properties(0)
    report = dict(kind="synthetic_prepared_observation_posterior_benchmark",
        guard_active=bool(getattr(sys,"_fused_blind_guard",False)),
        uses_experimental_data=False,torch_version=torch.__version__,triton_version=triton.__version__,
        gpu=props.name,total_vram_bytes=props.total_memory,
        source_sha256={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),REPO/"triton_cryoem/polar_ring_fft.py",
                      REPO/"triton_cryoem/bayesian.py")},
        notes=["Prepared observations reused by both methods; setup excluded from inference timing.",
               "Legacy sampler uses with-replacement inverse CDF, no diagnostic Top32 sorting.",
               "Fused sampler uses exact without-replacement K15 plus threshold; estimators differ.",
               "One full WMMA synthesis pass plus bounded collision-row refinement.",
               "Philox FP64 uniforms are register temporaries; no full-grid noise tensor is allocated.",
               "Fused and portable Fourier synthesis use different FP arithmetic; LSE error is reported.",
               "No measured operator speed implies a complete Class2D epoch or reconstruction time."],cases=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for index in (int(x) for x in args.cases.split(",")):
        result = run_case(CASES[index],args)
        report["cases"].append(result)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
        print(json.dumps({key:result[key] for key in
            ("batch","shifts","views","rings","fused","speed_ratio_legacy_over_fused",
             "lse_max_absolute_difference") if key in result}),flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
