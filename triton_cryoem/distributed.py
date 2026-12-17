"""Particle/pose sharding without changes to the single-device operators.

``with DevicePool(['cuda:0', 'cuda:1']) as pool:`` enables workstation
execution; pass ``pool=pool`` to the functions below. Logical repeated CPU or
CUDA devices are supported. Under ``torchrun --nproc-per-node=4``, use
``with DistributedContext(dp_size=2, mp_size=2) as context:`` and pass
``context=context``. All ranks supply the SAME globally ordered input arrays;
the hybrid step broadcasts the volume from global rank zero. Results, including
particle-indexed summaries, are returned in full input order on every rank.

The generic scorer contract is ``score_fn(start, stop, device) -> [N, stop-start]``.
It owns its input transfers and runs on the worker's current device/stream.
Only a pose chunk and O(N*B) summary need reside on each worker. Keep a huge
pose bank on CPU and transfer ``poses[start:stop]``, not the full bank.

Top scores are *scaled log weights*, in float64, regardless of input convention.
The merge is exactly associative over the reals (floating-point reductions have
ordinary roundoff). Deterministic ties prefer the smaller global pose index.
Native kernels are used on CUDA/ROCm; portable CPU references support linear
interpolation. No process group is initialized merely by importing this module.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
import math
import os
import threading

import torch
import torch.distributed as dist



from ._distributed_cpu import (
    _cpu_backproject,
    _cpu_coordinates,
    _cpu_ctf,
    _cpu_estep,
    _cpu_local_cone,
    _cpu_phase,
    _cpu_project,
    _cpu_refine_defocus,
)
from ._distributed_runtime import (
    DevicePool,
    DistributedContext,
    _move,
    _native_call,
    _native_events,
    _native_lock,
    _positive,
    _split,
    _synchronize_inputs,
)
from ._distributed_sphere import (
    ActiveFourierSphere,
    PeriodicSphereMStepReducer,
    _project_hermitian,
    _receive_wire,
    _reduce_scope,
    _validate_transport,
    _wire_pack,
    _wire_unpack,
    _write_active,
    pack_active_fourier_sphere,
    unpack_active_fourier_sphere,
)


def _select_top(scores, indices, topk):
    # Stable lexicographic ordering: primary -score, secondary global index.
    order = torch.argsort(indices, dim=1, stable=True)
    scores, indices = scores.gather(1, order), indices.gather(1, order)
    order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :topk]
    return scores.gather(1, order), indices.gather(1, order)


@dataclass(frozen=True)
class PoseShardSummary:
    """Sufficient statistic: scaled top log weights, global indices and full LSE.

    Shards merged together must represent disjoint pose sets and use the same
    score scaling and top-k capacity. Empty sets have width zero and LSE=-inf.
    An all-impossible row (-inf everywhere) has zero posterior weights/mass.
    """

    top_scores: torch.Tensor
    top_indices: torch.Tensor
    lse: torch.Tensor

    def __post_init__(self):
        if self.top_scores.ndim != 2 or self.top_indices.shape != self.top_scores.shape:
            raise ValueError("top scores and indices must share shape [N,B]")
        if self.lse.shape != self.top_scores.shape[:1]:
            raise ValueError("lse must have shape [N]")
        if self.top_indices.dtype != torch.int64:
            raise ValueError("top indices must be int64")
        if self.top_scores.device != self.top_indices.device or self.lse.device != self.top_scores.device:
            raise ValueError("summary tensors must share a device")

    @classmethod
    def from_scores(cls, scores, topk, global_indices=None, *, offset=0,
                    score_mode="log", temperature=1.0, sigma2=1.0):
        if not isinstance(topk, int) or topk < 1:
            raise ValueError("topk must be a positive integer")
        if scores.ndim != 2 or not scores.is_floating_point():
            raise ValueError("scores must be a real floating [N,M] tensor")
        temperature, sigma2 = _positive(temperature, "temperature"), _positive(sigma2, "sigma2")
        if score_mode not in ("log", "energy"):
            raise ValueError("score_mode must be 'log' or 'energy'")
        if torch.isnan(scores).any() or torch.isposinf(scores).any():
            raise ValueError("scores cannot contain NaN or positive infinity")
        if score_mode == "energy" and (scores < 0).any():
            # Residual kernels can produce tiny negative roundoff; callers may
            # clamp it explicitly when adapting a residual approximation.
            raise ValueError("energy scores must be nonnegative")
        scaled = scores.to(torch.float64) / temperature
        if score_mode == "energy":
            scaled = -scaled / (2.0 * sigma2)
        if (torch.isfinite(scores) & ~torch.isfinite(scaled)).any():
            raise ValueError("score scaling overflowed; rescale finite scores or temperature")
        n, m = scores.shape
        if global_indices is None:
            indices = torch.arange(offset, offset + m, device=scores.device, dtype=torch.int64)
        else:
            indices = torch.as_tensor(global_indices, device=scores.device, dtype=torch.int64)
        if indices.ndim == 1 and indices.shape[0] == m:
            indices = indices.expand(n, m)
        if indices.shape != scores.shape or (indices < 0).any():
            raise ValueError("global_indices must be nonnegative [M] or [N,M]")
        top_scores, top_indices = _select_top(scaled, indices, min(topk, m))
        return cls(top_scores, top_indices, torch.logsumexp(scaled, dim=1))

    @property
    def global_lse(self):
        return self.lse

    @property
    def topk_weights(self):
        z = torch.logsumexp(self.top_scores, dim=1, keepdim=True)
        return torch.where(torch.isfinite(z), torch.exp(self.top_scores - z), 0.0)

    @property
    def captured_mass(self):
        z = torch.logsumexp(self.top_scores, dim=1)
        return torch.where(torch.isfinite(self.lse), torch.exp(z - self.lse), 0.0).clamp(0, 1)

    def to(self, device):
        return PoseShardSummary(self.top_scores.to(device), self.top_indices.to(device), self.lse.to(device))


def merge_pose_shard_topk_lse(a, b, topk):
    """Merge two disjoint banks using TopB(union) and logaddexp(full LSEs).

    A candidate omitted by local TopB already has B better candidates, so it
    cannot enter global TopB. The ordering includes the index tie breaker.
    These facts and associativity of addition prove the summary monoid.
    """
    if not isinstance(topk, int) or topk < 1:
        raise ValueError("topk must be a positive integer")
    if a.top_scores.shape[0] != b.top_scores.shape[0]:
        raise ValueError("summaries must have the same particle count")
    b = b.to(a.top_scores.device)
    scores, indices = _select_top(torch.cat((a.top_scores, b.top_scores), dim=1),
                                  torch.cat((a.top_indices, b.top_indices), dim=1), topk)
    return PoseShardSummary(scores, indices, torch.logaddexp(a.lse, b.lse))


def _empty_summary(n, device):
    return PoseShardSummary(torch.empty((n, 0), device=device, dtype=torch.float64),
                            torch.empty((n, 0), device=device, dtype=torch.int64),
                            torch.full((n,), -torch.inf, device=device, dtype=torch.float64))


def _comm_device(context):
    return context.device if context.backend == "nccl" else torch.device("cpu")


def _gather_rows(value, context, total):
    """Uneven all_gather along the particle axis, including zero-row ranks."""
    group, count = context.particle_group, context.dp_size
    max_rows = (total + count - 1) // count
    if max_rows == 0:
        return value
    original = value.device
    value = value.to(_comm_device(context))
    padded = value.new_zeros((max_rows,) + value.shape[1:])
    padded[:len(value)] = value
    buffers = [torch.empty_like(padded) for _ in range(count)]
    dist.all_gather(buffers, padded, group=group)
    return torch.cat([v[:_split(total, count, i)[1] - _split(total, count, i)[0]]
                      for i, v in enumerate(buffers)], dim=0).to(original)


def _gather_pose_summary(summary, context, topk):
    """Leader gather/merge/broadcast with aggregate O(G*N*B) payload bytes."""
    if context.mp_size == 1:
        return summary
    original = summary.top_scores.device
    summary = summary.to(_comm_device(context))
    leader = context.pose_ranks[0]
    is_leader = context.rank == leader
    group = context.pose_group
    count = torch.tensor([summary.top_scores.shape[1]], dtype=torch.int64, device=summary.lse.device)
    counts = [torch.empty_like(count) for _ in range(context.mp_size)] if is_leader else None
    dist.gather(count, gather_list=counts, dst=leader, group=group)
    sizes = [int(c.item()) for c in counts] if is_leader else None
    final_count = torch.tensor([min(topk, sum(sizes)) if is_leader else 0],
                               dtype=torch.int64, device=summary.lse.device)
    dist.broadcast(final_count, src=leader, group=group)
    final_width = int(final_count.item())
    n = len(summary.lse)
    if final_width == 0:
        return _empty_summary(n, original)
    if n == 0:
        # Counts suffice to determine the shape; avoid zero-size collectives.
        return PoseShardSummary(torch.empty((0, final_width), device=original, dtype=torch.float64),
                                torch.empty((0, final_width), device=original, dtype=torch.int64),
                                torch.empty((0,), device=original, dtype=torch.float64))
    scores = torch.full((n, topk), -torch.inf, device=summary.lse.device, dtype=torch.float64)
    indices = torch.full((n, topk), torch.iinfo(torch.int64).max, device=summary.lse.device, dtype=torch.int64)
    scores[:, :int(count.item())], indices[:, :int(count.item())] = summary.top_scores, summary.top_indices
    ss = [torch.empty_like(scores) for _ in sizes] if is_leader else None
    ii = [torch.empty_like(indices) for _ in sizes] if is_leader else None
    ll = [torch.empty_like(summary.lse) for _ in sizes] if is_leader else None
    dist.gather(scores, gather_list=ss, dst=leader, group=group)
    dist.gather(indices, gather_list=ii, dst=leader, group=group)
    dist.gather(summary.lse, gather_list=ll, dst=leader, group=group)
    if is_leader:
        result = _empty_summary(n, summary.lse.device)
        for s, i, l, size in zip(ss, ii, ll, sizes):
            result = merge_pose_shard_topk_lse(result, PoseShardSummary(s[:, :size], i[:, :size], l), topk)
    else:
        result = PoseShardSummary(torch.empty((n, final_width), device=summary.lse.device, dtype=torch.float64),
                                  torch.empty((n, final_width), device=summary.lse.device, dtype=torch.int64),
                                  torch.empty_like(summary.lse))
    dist.broadcast(result.top_scores, src=leader, group=group)
    dist.broadcast(result.top_indices, src=leader, group=group)
    dist.broadcast(result.lse, src=leader, group=group)
    return result.to(original)


@torch.no_grad()
def _stream_summary(score_fn, n, start, stop, device, topk, chunk_size, score_mode, temperature, sigma2):
    result = _empty_summary(n, device)
    if n == 0:
        # Preserve candidate width even though no scores need to be evaluated.
        return PoseShardSummary.from_scores(torch.empty((0, min(topk, stop-start)), device=device),
                                             topk, offset=start)
    for lo in range(start, stop, chunk_size):
        hi = min(lo + chunk_size, stop)
        scores = score_fn(lo, hi, device)
        if scores.shape != (n, hi-lo):
            raise ValueError(f"score_fn returned {tuple(scores.shape)}, expected {(n, hi-lo)}")
        local = PoseShardSummary.from_scores(scores, topk, offset=lo, score_mode=score_mode,
                                              temperature=temperature, sigma2=sigma2)
        result = merge_pose_shard_topk_lse(result, local, topk)
    return result


def distributed_pose_sharded_score_fn(score_fn, num_particles, num_poses, *, topk=8,
                                     pool=None, context=None, pose_chunk_size=1024,
                                     score_mode="log", temperature=1.0, sigma2=1.0, device=None):
    """Stream a generic scorer over disjoint pose ranges; communicate O(G*N*B)."""
    if pool is not None and context is not None:
        raise ValueError("pass pool or context, not both")
    if num_particles < 0 or num_poses < 0 or pose_chunk_size < 1 or topk < 1:
        raise ValueError("invalid particle/pose/chunk/topk dimensions")
    _positive(temperature, "temperature")
    _positive(sigma2, "sigma2")
    if score_mode not in ("log", "energy"):
        raise ValueError("score_mode must be 'log' or 'energy'")
    if context is not None:
        start, stop = _split(num_poses, context.mp_size, context.pose_rank)
        summary = _stream_summary(score_fn, num_particles, start, stop, context.device, topk,
                                  pose_chunk_size, score_mode, temperature, sigma2)
        return _gather_pose_summary(summary, context, topk)
    owns = pool is None
    pool = pool or DevicePool([device] if device is not None else None)
    try:
        def work(rank, dev):
            start, stop = _split(num_poses, len(pool), rank)
            return _stream_summary(score_fn, num_particles, start, stop, dev, topk,
                                    pose_chunk_size, score_mode, temperature, sigma2)
        parts = pool.map(work)
        result = _empty_summary(num_particles, pool.leader)
        for part in parts:
            result = merge_pose_shard_topk_lse(result, part, topk)
        return result
    finally:
        if owns:
            pool.close()


# Triton Autotuner objects/cache dictionaries in the existing kernels are shared
# mutable host state. Protect launch preparation, but release before synchronizing
# worker streams. CUDA events also order cached coordinate tensors between streams.
# _native_lock and _native_events are imported from ._distributed_runtime




def distributed_pose_sharded_estep(volume, particles, rotations, ctf_params=None, *,
                                  topk=8, pool=None, context=None, pose_chunk_size=1024,
                                  score_mode="energy", temperature=1.0, sigma2=1.0,
                                  fourier_radius_cutoff=None, shifts=None, interpolation="linear",
                                  kernel_version="v2"):
    """Pose-sharded native residual E-step; log weight = -E/(2*sigma2*T)."""
    if score_mode != "energy":
        raise ValueError("native residual E-step requires score_mode='energy'")
    if kernel_version not in ("v1", "v2"):
        raise ValueError("kernel_version must be v1 or v2")
    if kernel_version == "v1" and (shifts is not None or interpolation != "linear"):
        raise ValueError("v1 does not support shifts or cubic interpolation")
    _validate_estep_inputs(volume, particles, rotations, ctf_params, shifts=shifts)
    _synchronize_inputs(volume, particles, rotations, ctf_params, shifts)
    local = threading.local()
    def scorer(start, stop, device):
        if getattr(local, "device", None) != device:
            local.inputs = tuple(_move(x, device) for x in (volume, particles, ctf_params, shifts))
            local.device = device
        v, y, c, shift = local.inputs
        r = _move(rotations[start:stop], device)
        kwargs = dict(fourier_radius_cutoff=fourier_radius_cutoff, shifts=shift, interpolation=interpolation)
        if device.type == "cpu":
            return _cpu_estep(v, y, r, c, **kwargs).clamp_min(0)
        from .kernels import triton_estep_pose_search_v1, triton_estep_pose_search_v2
        if kernel_version not in ("v1", "v2"):
            raise ValueError("kernel_version must be v1 or v2")
        if kernel_version == "v1":
            if shift is not None or interpolation != "linear":
                raise ValueError("v1 does not support shifts or cubic interpolation")
            kwargs = dict(fourier_radius_cutoff=fourier_radius_cutoff)
        fn = triton_estep_pose_search_v1 if kernel_version == "v1" else triton_estep_pose_search_v2
        return _native_call(fn, v, y, r, c, **kwargs).clamp_min(0)
    return distributed_pose_sharded_score_fn(scorer, len(particles), len(rotations), topk=topk,
        pool=pool, context=context, pose_chunk_size=pose_chunk_size, score_mode="energy",
        temperature=temperature, sigma2=sigma2, device=particles.device)




def _backproject_local(particles, rotations, ctf_params=None, *, particle_weights=None,
                       fourier_radius_cutoff=None, shifts=None, interpolation="linear"):
    d = particles.shape[1]
    if len(particles) == 0:
        return (torch.zeros((d, d, d//2+1), dtype=torch.complex64, device=particles.device),
                torch.zeros((d, d, d//2+1), dtype=torch.float32, device=particles.device))
    kwargs = dict(particle_weights=particle_weights, fourier_radius_cutoff=fourier_radius_cutoff,
                  shifts=shifts, interpolation=interpolation)
    if particles.device.type == "cpu":
        return _cpu_backproject(particles, rotations, ctf_params, **kwargs)
    from .kernels import triton_mstep_backproject
    return _native_call(triton_mstep_backproject, particles, rotations, ctf_params, **kwargs)


def _sum_accumulators(parts, device, accumulation_dtype):
    if accumulation_dtype not in (torch.float32, torch.float64):
        raise ValueError("accumulation_dtype must be torch.float32 or torch.float64")
    cdtype = torch.complex128 if accumulation_dtype == torch.float64 else torch.complex64
    num = torch.zeros_like(parts[0][0], device=device, dtype=cdtype)
    den = torch.zeros_like(parts[0][1], device=device, dtype=accumulation_dtype)
    if accumulation_dtype == torch.float64:
        for t, w in parts:
            num.add_(t.to(device=device, dtype=cdtype))
            den.add_(w.to(device=device, dtype=accumulation_dtype))
    else:
        tn, wn = torch.zeros_like(num), torch.zeros_like(den)
        for t, w in parts:
            t, w = t.to(device), w.to(device)
            if device.type == "cuda":
                from .refinement_v2 import twosum_add_inplace
                _native_call(twosum_add_inplace, num, tn, t)
                _native_call(twosum_add_inplace, den, wn, w)
            else:
                for hi, lo, batch in ((num, tn, t), (den, wn, w)):
                    s = hi + batch
                    b = s - hi
                    lo.add_((hi - (s - b)) + (batch - b))
                    hi.copy_(s)
        num.add_(tn)
        den.add_(wn)
    return num, den


def _reduce_accumulators(num, den, context, accumulation_dtype, *, transport_dtype=None,
                         sphere=None, reduce_group="particle"):
    group, _, count = _reduce_scope(context, reduce_group)
    if transport_dtype is not None or sphere is not None:
        wire = _wire_pack(num, den, sphere, transport_dtype or accumulation_dtype).to(_comm_device(context))
        if count > 1:
            dist.all_reduce(wire, op=dist.ReduceOp.SUM, group=group)
        return _wire_unpack(wire.to(num.device), num.shape, sphere, accumulation_dtype)
    cdtype = torch.complex128 if accumulation_dtype == torch.float64 else torch.complex64
    original = num.device
    num = num.to(device=_comm_device(context), dtype=cdtype)
    den = den.to(device=_comm_device(context), dtype=accumulation_dtype)
    # Explicit real view works on both Gloo and NCCL versions that reject complex.
    if count > 1:
        dist.all_reduce(torch.view_as_real(num), op=dist.ReduceOp.SUM, group=group)
        dist.all_reduce(den, op=dist.ReduceOp.SUM, group=group)
    return num.to(original), den.to(original)


def _finish(num, den, regularization, return_real, enforce_hermitian=True):
    from .kernels import wiener_reconstruct_3d
    if enforce_hermitian:
        num, den = _project_hermitian(num, den)
    if isinstance(regularization, torch.Tensor):
        regularization = regularization.to(den.device)
    volume = wiener_reconstruct_3d(num, den, regularization, return_real)
    return volume, num, den


def _validate_particles(particles, rotations, ctf_params=None, particle_weights=None, shifts=None):
    if particles.ndim != 3 or not particles.is_complex():
        raise ValueError("particles must be complex [N,D,D//2+1]")
    n, d, h = particles.shape
    if d < 4 or d % 2 or h != d // 2 + 1 or rotations.shape != (n, 3, 3):
        raise ValueError("invalid particle/rotation shapes or box size")
    for value, shape, name in ((ctf_params, (n, 9), "ctf_params"),
                               (particle_weights, (n,), "particle_weights"), (shifts, (n, 2), "shifts")):
        if value is not None and value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if particle_weights is not None and (not torch.isfinite(particle_weights).all() or (particle_weights < 0).any()):
        raise ValueError("particle_weights must be finite and nonnegative")


def _validate_estep_inputs(volume, particles, rotations, ctf_params=None,
                           particle_weights=None, shifts=None):
    if volume.ndim != 3 or not volume.is_complex():
        raise ValueError("volume must be a complex rFFT half-volume")
    if particles.ndim != 3 or not particles.is_complex():
        raise ValueError("particles must be complex [N,D,D//2+1]")
    n, d, h = particles.shape
    if d < 4 or d % 2 or h != d // 2 + 1 or volume.shape != (d, d, h):
        raise ValueError("volume and particle Fourier grids must have matching even box sizes")
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or not rotations.is_floating_point():
        raise ValueError("shared rotations must be floating [M,3,3]")
    for value, shape, name in ((ctf_params, (n, 9), "ctf_params"),
                               (particle_weights, (n,), "particle_weights"), (shifts, (n, 2), "shifts")):
        if value is not None and value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if particle_weights is not None and (not torch.isfinite(particle_weights).all() or (particle_weights < 0).any()):
        raise ValueError("particle_weights must be finite and nonnegative")


@torch.no_grad()
def distributed_mstep_backproject(particles, rotations, ctf_params=None, *, particle_weights=None,
                                 pool=None, context=None, regularization=1.0, return_real=True,
                                 return_accumulators=False, accumulation_dtype=torch.float64,
                                 fourier_radius_cutoff=None, shifts=None, interpolation="linear",
                                 enforce_hermitian=True, transport_dtype=None,
                                 compact_active_sphere=False, reduce_group="particle"):
    """Sum linear Fourier sufficient statistics, then reconstruct once.

    The existing kernels already return (T,W) and project the rFFT boundary by
    averaging conjugate pairs. That projection is linear and idempotent; adding
    these projected statistics and averaging globally cannot double-count kx=0.
    FP32 workstation reduction uses compensated TwoSum, FP64 uses direct sums.
    ``reduce_group`` chooses particle/pose/world sharding of the globally
    ordered paired particle/rotation inputs; each selected group reconstructs
    them once. Compact transport projects to the exact active sphere: the
    interpolation halo outside the cutoff is deliberately omitted. Dense
    defaults preserve that halo. Active coefficients agree at wire precision.
    """
    _validate_particles(particles, rotations, ctf_params, particle_weights, shifts)
    _validate_transport(accumulation_dtype, transport_dtype)
    _, scope_rank, scope_size = _reduce_scope(context, reduce_group)
    if pool is not None and context is not None:
        raise ValueError("pass pool or context, not both")
    if compact_active_sphere and fourier_radius_cutoff is None:
        raise ValueError("compact_active_sphere requires fourier_radius_cutoff")
    _synchronize_inputs(particles, rotations, ctf_params, particle_weights, shifts)
    sphere = (ActiveFourierSphere(particles.shape[1], fourier_radius_cutoff)
              if compact_active_sphere and fourier_radius_cutoff is not None else None)
    def work(rank, device, count):
        a, b = _split(len(particles), count, rank)
        y, r, c, w, s = (_move(None if x is None else x[a:b], device)
                         for x in (particles, rotations, ctf_params, particle_weights, shifts))
        return _backproject_local(y, r, c, particle_weights=w, shifts=s,
            fourier_radius_cutoff=fourier_radius_cutoff, interpolation=interpolation)
    if context is not None:
        num, den = work(scope_rank, context.device, scope_size)
        num, den = _reduce_accumulators(num, den, context, accumulation_dtype,
            transport_dtype=transport_dtype, sphere=sphere, reduce_group=reduce_group)
    else:
        owns = pool is None
        pool = pool or DevicePool([particles.device])
        try:
            parts = pool.map(lambda rank, dev: work(rank, dev, len(pool)))
            if transport_dtype is not None or sphere is not None:
                # Quantize/pack on each producer before the PCIe transfer.
                # Sum the compact buffers before allocating one dense output.
                total = error = None
                for t, w in parts:
                    wire = _wire_pack(t, w, sphere, transport_dtype or accumulation_dtype)
                    value = _receive_wire(wire, pool.leader, accumulation_dtype)
                    if total is None:
                        total, error = torch.zeros_like(value), torch.zeros_like(value)
                    if accumulation_dtype == torch.float64:
                        total.add_(value)
                    else:
                        updated = total + value
                        virtual = updated - total
                        error.add_((total - (updated - virtual)) + (value - virtual))
                        total.copy_(updated)
                if accumulation_dtype == torch.float32:
                    total.add_(error)
                num, den = _wire_unpack(total, parts[0][0].shape, sphere, accumulation_dtype)
            else:
                num, den = _sum_accumulators(parts, pool.leader, accumulation_dtype)
        finally:
            if owns:
                pool.close()
    result = _finish(num, den, regularization, return_real, enforce_hermitian)
    return result if return_accumulators else result[0]


def distributed_gold_standard_mstep(particles, rotations, ctf_params=None, *, half_set,
                                   particle_weights=None, shifts=None,
                                   compact_active_sphere=False, transport_dtype=None, **kwargs):
    """Return (vol_A,vol_B,T_A,W_A,T_B,W_B) with separate reduction buffers.

    A/B selection occurs before any kernel or collective. Changing B cannot
    affect an A sufficient statistic; no shared normalization couples the halves.
    """
    if half_set.shape != (len(particles),) or not ((half_set == 0) | (half_set == 1)).all():
        raise ValueError("half_set must contain exactly one 0/1 label per particle")
    kwargs = dict(kwargs)
    kwargs.pop("return_accumulators", None)
    halves = []
    for half in (0, 1):
        mask = half_set == half
        selected = [None if x is None else x[mask.to(x.device)] for x in
                    (particles, rotations, ctf_params, particle_weights, shifts)]
        y, r, c, w, s = selected
        halves.append(distributed_mstep_backproject(y, r, c, particle_weights=w, shifts=s,
            compact_active_sphere=compact_active_sphere, transport_dtype=transport_dtype,
            return_accumulators=True, **kwargs))
    (va, ta, wa), (vb, tb, wb) = halves
    return va, vb, ta, wa, tb, wb


def _distributed_particle_function(fn, volume, particle_inputs, shared_inputs, *, pool, context,
                                   output_shape, w_k=None, kwargs=None):
    if pool is not None and context is not None:
        raise ValueError("pass pool or context, not both")
    n = len(particle_inputs[0])
    if any(len(x) != n for x in particle_inputs):
        raise ValueError("particle input lengths must agree")
    _synchronize_inputs(volume, *particle_inputs, *shared_inputs, w_k)
    def work(rank, device, count):
        a, b = _split(n, count, rank)
        if a == b:
            return torch.empty((0,) + output_shape, dtype=torch.float32, device=device)
        args = [_move(volume, device)] + [_move(x[a:b], device) for x in particle_inputs]
        args += [_move(x, device) for x in shared_inputs]
        args += [_move(w_k[a:b] if w_k.ndim == 2 else w_k, device)]
        return fn(device, *args, **(kwargs or {}))
    if context is not None:
        result = work(context.particle_rank, context.device, context.dp_size)
        return _gather_rows(result, context, n)
    owns = pool is None
    pool = pool or DevicePool([volume.device])
    try:
        outputs = pool.map(lambda rank, dev: work(rank, dev, len(pool)))
        return torch.cat([v.to(pool.leader) for v in outputs], dim=0)
    finally:
        if owns:
            pool.close()


def distributed_estep_local_cone(volume, y_compact, r_base, shifts_base, ctf_params_d0,
                                 q_cone, shift_Offsets_d0, kx, ky, w_k, d0=360, *, pool=None,
                                 context=None):
    """Particle-sharded local-cone residuals [N,M_rot,M_shift] in input order."""
    if w_k.ndim != 1:
        raise ValueError("local-cone w_k must be shared [K], as in the native operator")
    def call(device, *args, **kwargs):
        if device.type == "cpu":
            return _cpu_local_cone(*args, **kwargs)
        from .refinement_v2 import triton_estep_local_cone
        return _native_call(triton_estep_local_cone, *args, **kwargs)
    return _distributed_particle_function(call, volume,
        (y_compact, r_base, shifts_base, ctf_params_d0), (q_cone, shift_Offsets_d0, kx, ky),
        w_k=w_k, pool=pool, context=context, output_shape=(len(q_cone), len(shift_Offsets_d0)), kwargs={"d0": d0})


def distributed_refine_defocus_1d(volume, y_compact, r_curr, shifts_curr, ctf_params_d0,
                                  delta_df_A, kx, ky, w_k, d0=360, chunk_size=64, *,
                                  pool=None, context=None):
    """Particle-sharded defocus residuals [N,M_df], preserving input order."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    def call(device, *args, **kwargs):
        if device.type == "cpu":
            kwargs.pop("chunk_size", None)
            return _cpu_refine_defocus(*args, **kwargs)
        from .refinement_v2 import triton_refine_defocus_1d
        return _native_call(triton_refine_defocus_1d, *args, **kwargs)
    return _distributed_particle_function(call, volume,
        (y_compact, r_curr, shifts_curr, ctf_params_d0), (delta_df_A, kx, ky),
        w_k=w_k, pool=pool, context=context, output_shape=(len(delta_df_A),),
        kwargs={"d0": d0, "chunk_size": chunk_size})


def _soft_backproject(particles, rotations, ctf_params, summary, *, particle_weights=None,
                      shifts=None, fourier_radius_cutoff=None, interpolation="linear"):
    n, b = summary.top_indices.shape
    weights = summary.topk_weights.to(dtype=torch.float32).reshape(-1)
    if particle_weights is not None:
        weights = weights * particle_weights.repeat_interleave(b).to(weights.device)
    indices = summary.top_indices.reshape(-1)
    chosen = rotations[indices.to(rotations.device)].to(particles.device).contiguous()
    return _backproject_local(particles.repeat_interleave(b, dim=0), chosen,
        None if ctf_params is None else ctf_params.repeat_interleave(b, dim=0),
        particle_weights=weights.to(particles.device),
        shifts=None if shifts is None else shifts.repeat_interleave(b, dim=0),
        fourier_radius_cutoff=fourier_radius_cutoff, interpolation=interpolation)


def _cat_summaries(parts, device):
    return PoseShardSummary(torch.cat([s.top_scores.to(device) for s in parts]),
                            torch.cat([s.top_indices.to(device) for s in parts]),
                            torch.cat([s.lse.to(device) for s in parts]))


@torch.no_grad()
def distributed_2d_shared_pose_em_step(volume, particles, rotations, ctf_params=None, *,
                                      topk=8, pool=None, context=None, dp_size=None, mp_size=None,
                                      pose_chunk_size=1024, temperature=1.0, sigma2=1.0,
                                      particle_weights=None, shifts=None, regularization=1.0,
                                      return_real=True, accumulation_dtype=torch.float64,
                                      fourier_radius_cutoff=None, interpolation="linear"):
    """One shared-pose E/M step; return (volume,T,W,full_particle_summary).

    Posterior weights normalize over retained TopB; captured_mass separately
    reports discarded full-bank probability. Pose replicas NEVER sum each
    other's M-step: process columns independently reduce over particle_group.
    For pure pose sharding (dp_size=1), only the pose leader backprojects;
    its sufficient statistics are broadcast to preserve the all-ranks return
    contract. That path performs no M-step all_reduce.
    """
    if pool is not None and context is not None:
        raise ValueError("pass pool or context, not both")
    if not isinstance(topk, int) or topk < 1 or not isinstance(pose_chunk_size, int) or pose_chunk_size < 1:
        raise ValueError("topk and pose_chunk_size must be positive integers")
    _positive(temperature, "temperature")
    _positive(sigma2, "sigma2")
    if accumulation_dtype not in (torch.float32, torch.float64):
        raise ValueError("accumulation_dtype must be float32 or float64")
    _validate_estep_inputs(volume, particles, rotations, ctf_params, particle_weights, shifts)
    _synchronize_inputs(volume, particles, rotations, ctf_params, particle_weights, shifts)
    n, m = len(particles), len(rotations)
    def inputs(a, b, device):
        return [_move(None if x is None else x[a:b], device)
                for x in (particles, ctf_params, particle_weights, shifts)]
    def tile(v, y, c, s, a, b, device):
        def scorer(lo, hi, dev):
            rs = _move(rotations[lo:hi], dev)
            kw = dict(fourier_radius_cutoff=fourier_radius_cutoff, shifts=s, interpolation=interpolation)
            if dev.type == "cpu":
                return _cpu_estep(v, y, rs, c, **kw).clamp_min(0)
            from .kernels import triton_estep_pose_search_v2
            return _native_call(triton_estep_pose_search_v2, v, y, rs, c, **kw).clamp_min(0)
        return _stream_summary(scorer, len(y), a, b, device, topk, pose_chunk_size,
                                "energy", temperature, sigma2)
    if context is not None:
        if dp_size is not None and dp_size != context.dp_size or mp_size is not None and mp_size != context.mp_size:
            raise ValueError("grid dimensions disagree with context")
        device = context.device
        # Use a real view for complex tensor portability across backends.
        v = volume.to(_comm_device(context)).clone()
        dist.broadcast(torch.view_as_real(v) if v.is_complex() else v, src=0)
        v = v.to(device)
        pa, pb = _split(n, context.dp_size, context.particle_rank)
        ma, mb = _split(m, context.mp_size, context.pose_rank)
        y, c, w, s = inputs(pa, pb, device)
        summary = _gather_pose_summary(tile(v, y, c, s, ma, mb, device), context, topk)
        if context.dp_size == 1 and context.mp_size > 1:
            comm = _comm_device(context)
            cdtype = torch.complex128 if accumulation_dtype == torch.float64 else torch.complex64
            if context.pose_rank == 0:
                num, den = _soft_backproject(y, rotations, c, summary, particle_weights=w, shifts=s,
                    fourier_radius_cutoff=fourier_radius_cutoff, interpolation=interpolation)
                num, den = num.to(device=comm, dtype=cdtype), den.to(device=comm, dtype=accumulation_dtype)
            else:
                shape = tuple(volume.shape)
                num = torch.empty(shape, device=comm, dtype=cdtype)
                den = torch.empty(shape, device=comm, dtype=accumulation_dtype)
            dist.broadcast(torch.view_as_real(num), src=context.pose_ranks[0], group=context.pose_group)
            dist.broadcast(den, src=context.pose_ranks[0], group=context.pose_group)
            num, den = num.to(device), den.to(device)
        else:
            num, den = _soft_backproject(y, rotations, c, summary, particle_weights=w, shifts=s,
                fourier_radius_cutoff=fourier_radius_cutoff, interpolation=interpolation)
            num, den = _reduce_accumulators(num, den, context, accumulation_dtype)
        summary = PoseShardSummary(_gather_rows(summary.top_scores, context, n),
                                    _gather_rows(summary.top_indices, context, n),
                                    _gather_rows(summary.lse, context, n))
    else:
        owns = pool is None
        pool = pool or DevicePool([particles.device])
        if dp_size is None and mp_size is None:
            dp_size, mp_size = 1, len(pool)
        elif dp_size is None:
            dp_size = len(pool) // mp_size
        elif mp_size is None:
            mp_size = len(pool) // dp_size
        if dp_size < 1 or mp_size < 1 or dp_size * mp_size != len(pool):
            if owns:
                pool.close()
            raise ValueError("pool size must equal dp_size * mp_size")
        try:
            def work(rank, device):
                p, q = divmod(rank, mp_size)
                pa, pb = _split(n, dp_size, p)
                ma, mb = _split(m, mp_size, q)
                y, c, w, s = inputs(pa, pb, device)
                return tile(_move(volume, device), y, c, s, ma, mb, device)
            parts = pool.map(work)
            summaries = []
            for p in range(dp_size):
                a, b = _split(n, dp_size, p)
                merged = _empty_summary(b-a, pool.devices[p * mp_size])
                for q in range(mp_size):
                    merged = merge_pose_shard_topk_lse(merged, parts[p * mp_size + q], topk)
                summaries.append(merged)
            # Run M-step only in the first pose column. Other columns duplicate
            # the posterior, so reducing their accumulators would count it twice.
            def backproject(rank, device):
                p, q = divmod(rank, mp_size)
                if q:
                    return None
                a, b = _split(n, dp_size, p)
                y, c, w, s = inputs(a, b, device)
                return _soft_backproject(y, rotations, c, summaries[p].to(device),
                    particle_weights=w, shifts=s, fourier_radius_cutoff=fourier_radius_cutoff,
                    interpolation=interpolation)
            accumulators = [a for a in pool.map(backproject) if a is not None]
            num, den = _sum_accumulators(accumulators, pool.leader, accumulation_dtype)
            summary = _cat_summaries(summaries, pool.leader)
        finally:
            if owns:
                pool.close()
    reconstructed, num, den = _finish(num, den, regularization, return_real)
    return reconstructed, num, den, summary


__all__ = ["DevicePool", "DistributedContext", "PoseShardSummary", "merge_pose_shard_topk_lse",
           "ActiveFourierSphere", "pack_active_fourier_sphere", "unpack_active_fourier_sphere",
           "PeriodicSphereMStepReducer",
           "distributed_pose_sharded_score_fn", "distributed_pose_sharded_estep",
           "distributed_mstep_backproject", "distributed_gold_standard_mstep",
           "distributed_estep_local_cone", "distributed_refine_defocus_1d",
           "distributed_2d_shared_pose_em_step"]

# Portable references use the native half-spectrum, CTF and phase conventions.


