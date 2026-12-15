"""Compile Q=1 Phase 1 during data loading and one bucket ahead thereafter.

The CPU workers receive only grid dimensions and the actual HIP target. They
never construct a scorer, launch a kernel or access the reconstruction.
The parent entry point must be guarded for multiprocessing spawn.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing
import os
from pathlib import Path
import time


@dataclass(frozen=True)
class Bucket:
    index: int
    views: int
    rings: int


def plan(cfg):
    from triton_cryoem.polar_ring_fft import PolarRingGrid
    from triton_cryoem.polar_template_builder import active_polar_grid

    if (cfg["D"], cfg["angles"], cfg["samples"], cfg["batch"]) != (128, 256, 15, 128):
        raise ValueError("Expected the 128 px Gumbel HT A experiment")
    result = []
    for i, (radius, v) in enumerate(zip(cfg["buckets"], cfg["views"], strict=True)):
        if v <= 256 or v % 256 or v > 4096:
            raise ValueError("Expected 2 to 16 complete 256-view tiles")
        grid = PolarRingGrid(128, radius=radius, n_rings=2*radius, n_phi=256,
                             bandlimit=63, device="cpu")
        active = active_polar_grid(grid, min(radius, cfg["final_radius"]))
        result.append(Bucket(i+1, v, active.n_rings))
    return result


def _startup_calls(bucket):
    """Shared kernels used from the first bucket, including the unpadded HT tail."""
    import torch
    from triton_cryoem import _mstep as m, polar_ring_fft as p, polar_template_builder as b
    from triton_cryoem.ab_initio import fourier_coordinates

    if (bucket.index, bucket.rings, bucket.views) != (1, 16, 512):
        raise ValueError("Expected the radius-8 first bucket")
    f, d, i, l = torch.float32, torch.float64, torch.int32, torch.int64
    warp = dict(num_warps=4)
    yield b._pad_origin_kernel, (f, f, 128, 256, 256), {}
    r = bucket.rings
    yield p._cartesian_fold_energy_kernel, (
        f, f, f, d, r, 128, 128*r*128, r*256, 256, 1, 0, 256, 1, 256), warp
    # 256-view tile, two scores per row, reduce to 16, then refine 16 rows.
    partial = (f, i, f, f, i, f)
    yield p._polar_split_reduce_kernel, (*partial, 256, 2, 16, 8, 32, 128, 16), warp
    yield p._polar_summary_reduce_kernel, (*partial, 128, 8, 16, 128, 8), warp
    yield p._polar_summary_reduce_kernel, (*partial, 272, 1, 16, 512, 1), warp
    # ht_gradient(method="fused") sees the real particle count after scoring.
    k = len(fourier_coordinates(128, 8., device="cpu"))
    for n in (128, 10):
        yield m._ht_kernel, (f, f, l, f, f, f, d, f, d, d, d, d,
                             k, n, 0, 128, 15, 128, 0, 0, False, False), dict(
                                 num_warps=4, enable_fp_fusion=False)
    yield m._symmetrize_backproject_kernel, (d, d, 128, 256), warp


def _calls(bucket, batch):
    """Specializations for the FP16, folded-energy, single-shift path only.

    Each tuple is (kernel, positional arguments, compile options). Pointer
    arguments are represented by dtypes for aligned, <2 GiB MockTensors.
    Batch 0 denotes the template bank. "shared" is the first-bucket prologue.
    """
    import torch
    from triton import next_power_of_2 as ceil2
    from triton_cryoem import polar_ring_fft as p, polar_template_builder as b

    if batch == "shared":
        yield from _startup_calls(bucket)
        return
    f, d, h, i, l = torch.float32, torch.float64, torch.float16, torch.int32, torch.int64
    v, r = bucket.views, bucket.rings
    tiny = torch.finfo(h).tiny
    exact = dict(num_warps=4, enable_fp_fusion=False)
    tile = dict(num_warps=4, num_stages=1)
    if batch == 0:
        # build_polar_template_bank uses one slab for up to 4096 views.
        for fill in (False, True):
            yield b._patch_index_kernel, (f,f,i,i,i,v,r,128,256,2,32,2,16,16,256,fill), exact
        yield b._interpolate_csr_kernel, (f,f,f,i,f,256,v,r,128,2,True,2,16,128), exact
        analyze = dict(num_warps=8, enable_fp_fusion=False)
        args = (f,f,f,h,h,h,h,f,f,v,r,128,64,0,16,128)
        yield b._cross_synthesize_kernel, (*args,32), analyze
        yield b._energy_analyze_kernel, (*args,64), analyze
        yield b._transpose_bank_kernel, (f,f,v,v,r,64,0,32,16,True), dict(num_warps=4)
        yield b._finish_kernel, (f,f,f,h,h,f,f,f,v,r,64,64,False,16384.,tiny,ceil2(r),16,True), dict(num_warps=4)
        return

    n = batch
    if n not in (128, 32):
        raise ValueError("Expected batch 128 or padded tail 32")
    # _fused_dft_summary: 15 HT samples and the 16th perturbed threshold.
    # A contiguous complex [N,1,256,64] has strides (16384,16384,64,1).
    # The seed is a runtime argument, not part of the sample stream here.
    pose_count = v*256
    shared = (1,256,64,256,v,0,0,1.)
    tail = (128,16384,64,1,True,1,1,True,20670122,pose_count)
    yield p._polar_dft_topk_kernel, (f,f,f,f,f,i,f,n,*shared,2,False,32,*tail), tile
    if n == 128:
        # These two kernels do not specialize on the batch dimension.
        yield p._polar_refine_rows_kernel, (f,f,f,f,f,i,f,i,*shared,16,False,16,*tail), tile
        nz = v//256
        yield p._polar_summary_reduce_kernel, (f,i,f,d,l,d,16*nz,nz,16,ceil2(16*nz),ceil2(nz)), dict(num_warps=4)
        yield p._polar_half_gather_kernel, (f,f,f,256,129,r*256,2,True,128), exact
    yield p._polar_gumbel_replay_kernel, (l,f,20670122,pose_count,15,n*15,256), {}
    bm, bn = (64,128) if n == 128 else (16,64)
    yield p._polar_static_mm_kernel, (h,h,f,f,f,n,256,v,0,2*r,True,False,bm,bn,32), tile
    yield p._polar_energy_pack_kernel, (d,f,h,f,n,r,65,tiny,16384.,ceil2(r),1), {}
    yield p._polar_fold_pack_kernel, (f,f,h,f,n,r,256,tiny,16384.,ceil2(r)), {}
    yield p._polar_validate_kernel, (f,f,f,f,i,r,256,n*r*256,2*n,512*r,512,2,
                                     256*r,256,1,0,256,1,False,1024), dict(num_warps=4)


def _sources(bucket, batch, target):
    """Use the installed JIT binder, including its target-specific alignment rules."""
    from triton import knobs
    from triton.compiler import ASTSource, make_backend
    from triton.runtime.jit import MockTensor, create_function_from_signature

    backend = make_backend(target)
    for fn, args, options in _calls(bucket, batch):
        bind = create_function_from_signature(fn.signature, fn.params, backend)
        options = dict(options, debug=fn.debug or knobs.runtime.debug,
                       instrumentation_mode=knobs.compilation.instrumentation_mode,
                       fpsan_homomorphic_casts=knobs.compilation.fpsan_homomorphic_casts)
        bound, spec, opts = bind(*map(MockTensor.wrap_dtype, args), **options)
        opts, signature, constants, attrs = fn._pack_args(backend, options, bound, spec, opts)
        yield ASTSource(fn, signature, constants, attrs), vars(opts)


def _compile(bucket, batch, target):
    import triton
    from triton import knobs

    start = time.perf_counter()
    records = []
    previous = knobs.compilation.listener

    def record(*, src, cache_hit, times, metadata, **_):
        records.append(dict(name=src.name, key=metadata["hash"], hit=cache_hit,
                            seconds=times.total/1e6))

    knobs.compilation.listener = record
    try:
        for src, options in _sources(bucket, batch, target):
            # Explicit target avoids initializing HIP inside the worker. Do not
            # access CompiledKernel.run, which would load the device module.
            triton.compile(src, target=target, options=options)
    finally:
        knobs.compilation.listener = previous
    return dict(stage=bucket.index, batch=batch, rings=bucket.rings, views=bucket.views,
                seconds=time.perf_counter()-start, pid=os.getpid(), kernels=records)


class Phase1Lookahead:
    """One bucket ahead, with explicit fences and measured disk hits on the main path."""

    def __init__(self, cfg, output):
        from triton import knobs
        from triton.runtime.driver import driver

        self.buckets = plan(cfg)
        self.target = driver.active.get_current_target()
        if self.target.backend != "hip":
            raise ValueError("Expected a HIP target")
        self.path = Path(output) / "precompile.json"
        self.pending = {}
        self.step = self.stage = 0
        self.events = []
        self.jobs = []
        self.waits = []
        self.start = time.perf_counter()
        self.loading_seconds = None
        self.pool = ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"))
        self.previous = knobs.compilation.listener
        knobs.compilation.listener = self._record

    def start_loading(self):
        """Submit the first bank before reading the spectra, keeping the GPU idle."""
        if self.stage or self.pending or self.jobs:
            raise RuntimeError("Preload must run once before step 1")
        self.start = time.perf_counter()
        for batch in (128, 0, 32, "shared"):
            self._queue(1, batch)
        self._save()

    def _record(self, **kw):
        self.events.append(dict(step=self.step, name=kw["src"].name, key=kw["metadata"]["hash"],
                                hit=kw["cache_hit"], seconds=kw["times"].total/1e6))
        if self.previous is not None:
            self.previous(**kw)

    def _save(self):
        payload = dict(step=self.step, elapsed=time.perf_counter()-self.start,
                       loading_seconds=self.loading_seconds,
                       pending=[list(key) for key in self.pending],
                       jobs=self.jobs, waits=self.waits, foreground=self.events)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf8")
        tmp.replace(self.path)

    def _queue(self, stage, batch):
        job = self.pool.submit(_compile, self.buckets[stage-1], batch, self.target)
        self.pending[stage, batch] = (job, self.step)

    def _collect(self, stage=None):
        for key, (future, submitted) in list(self.pending.items()):
            if key[0] != stage and not future.done():
                continue
            result = future.result()
            self.jobs.append(dict(result, submitted_at=submitted, collected_at=self.step))
            del self.pending[key]

    def before_step(self, step, stage):
        """Both indices are 1-based. Call before entering the new bucket."""
        if step == 1 and (1, "shared") in self.pending:
            self.loading_seconds = time.perf_counter() - self.start
        self.step = step
        if step == 1 or stage != self.stage:
            start = time.perf_counter()
            self._collect(stage)
            self.waits.append(dict(stage=stage, seconds=time.perf_counter()-start))
            self.stage = stage
            if stage < len(self.buckets):
                for batch in (128, 32, 0):
                    self._queue(stage+1, batch)
            self._save()

    def after_step(self):
        # Older callers without start_loading still need their first tail.
        if self.step == 1 and self.loading_seconds is None:
            self._queue(1, 32)
        n = len(self.pending)
        self._collect()
        if len(self.pending) != n or self.step == 1 or self.step % 24 == 0:
            self._save()

    def close(self):
        from triton import knobs
        knobs.compilation.listener = self.previous
        self.pool.shutdown(wait=True, cancel_futures=True)
        self._save()
