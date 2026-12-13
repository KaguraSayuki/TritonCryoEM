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


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _split(length, count, rank):
    if length < 0 or count < 1 or not 0 <= rank < count:
        raise ValueError("invalid shard dimensions")
    q, r = divmod(length, count)
    start = rank * q + min(rank, r)
    return start, start + q + (rank < r)


def _move(value, device):
    return value.to(device).contiguous() if isinstance(value, torch.Tensor) else value


def _synchronize_inputs(*values):
    # A worker uses a distinct stream: a completed host future alone is not an
    # inter-stream dependency. Complete producer work before dispatching reads.
    devices = {v.device for v in values if isinstance(v, torch.Tensor) and v.is_cuda}
    for device in devices:
        torch.cuda.synchronize(device)


class DevicePool:
    """Ordered, concurrent shard execution; device zero is the reduction leader.

    ``map(fn)`` calls ``fn(shard_index, device)`` on every device. With items,
    ``map(fn, items)`` calls ``fn(item, device)`` (one item per device).
    """

    def __init__(self, devices=None, max_workers=None):
        if devices is None:
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
        self.devices = tuple(torch.device(d) for d in devices)
        if not self.devices:
            raise ValueError("DevicePool requires at least one device")
        if max_workers is not None and max_workers < 1:
            raise ValueError("max_workers must be positive")
        if any(d.type not in ("cpu", "cuda") for d in self.devices):
            raise ValueError("DevicePool supports CPU and CUDA/ROCm devices")
        self.devices = tuple(torch.device("cuda", torch.cuda.current_device())
                             if d.type == "cuda" and d.index is None else d for d in self.devices)
        self._executor = ThreadPoolExecutor(max_workers=max_workers or len(self.devices),
                                            thread_name_prefix="cryoem-shard")
        self._closed = False

    @property
    def leader(self):
        return self.devices[0]

    def __len__(self):
        return len(self.devices)

    def map(self, fn, items=None):
        if self._closed:
            raise RuntimeError("DevicePool is closed")
        items = list(range(len(self))) if items is None else list(items)
        if len(items) != len(self):
            raise ValueError("one item per device is required")
        grad_enabled = torch.is_grad_enabled()
        ready = {}
        for device in set(self.devices):
            if device.type == "cuda":
                with torch.cuda.device(device):
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(device))
                    ready[device] = event

        def run(item, device):
            with torch.set_grad_enabled(grad_enabled):
                if device.type == "cpu":
                    return fn(item, device)
                with torch.cuda.device(device):
                    stream = torch.cuda.Stream(device=device)
                    with torch.cuda.stream(stream):
                        stream.wait_event(ready[device])
                        try:
                            return fn(item, device)
                        finally:
                            stream.synchronize()
        futures = [self._executor.submit(run, item, device)
                   for item, device in zip(items, self.devices)]
        # Wait for all submitted work even when one worker raises.
        values, error = [], None
        for future in futures:
            try:
                values.append(future.result())
            except BaseException as exc:
                error = error or exc
        if error is not None:
            raise error
        def handoff(value):
            # Completion establishes readiness; record_stream additionally keeps
            # worker allocations alive until asynchronous caller reads finish.
            if isinstance(value, torch.Tensor):
                if value.is_cuda:
                    value.record_stream(torch.cuda.current_stream(value.device))
            elif isinstance(value, PoseShardSummary):
                handoff(value.top_scores)
                handoff(value.top_indices)
                handoff(value.lse)
            elif isinstance(value, dict):
                for item in value.values():
                    handoff(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    handoff(item)
        handoff(values)
        return values

    run = map

    def close(self):
        if not self._closed:
            self._executor.shutdown(wait=True)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class DistributedContext:
    """A torch.distributed process grid, rank = particle_rank*mp_size+pose_rank.

    ``particle_group`` varies particle_rank; ``pose_group`` varies pose_rank.
    Groups are created in identical order on every rank. Default topology is
    pure particle sharding. ``backend='rccl'`` aliases PyTorch's ``'nccl'``.
    Gloo defaults to CPU, including on GPU-equipped machines. Closing destroys
    only groups created here, and the default group only if this object owns it.
    """

    def __init__(self, dp_size=None, mp_size=None, *, backend=None, init_method=None,
                 rank=None, world_size=None, local_rank=None, device=None, timeout=180):
        if not dist.is_available():
            raise RuntimeError("torch.distributed is unavailable")
        backend = "nccl" if backend == "rccl" else backend
        self._owns_default = not dist.is_initialized()
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0) if local_rank is None else local_rank)
        if self._owns_default:
            backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
            if backend == "nccl":
                torch.cuda.set_device(self.local_rank if device is None else device)
            kwargs = {"backend": backend, "timeout": timedelta(seconds=timeout)}
            if init_method is not None:
                kwargs["init_method"] = init_method
            if rank is not None:
                kwargs["rank"] = int(rank)
            if world_size is not None:
                kwargs["world_size"] = int(world_size)
            dist.init_process_group(**kwargs)
        self._groups = []
        self._closed = False
        try:
            self._configure(dp_size, mp_size, backend, rank, world_size, device)
        except BaseException:
            self.close()
            raise

    def _configure(self, dp_size, mp_size, backend, rank, world_size, device):
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        if rank is not None and rank != self.rank or world_size is not None and world_size != self.world_size:
            raise ValueError("rank/world_size disagree with the initialized process group")
        self.backend = str(dist.get_backend())
        if backend is not None and backend != self.backend:
            raise ValueError("backend disagrees with the initialized process group")
        if dp_size is None and mp_size is None:
            dp_size, mp_size = self.world_size, 1
        elif dp_size is None:
            dp_size = self.world_size // int(mp_size) if int(mp_size) > 0 else 0
        elif mp_size is None:
            mp_size = self.world_size // int(dp_size) if int(dp_size) > 0 else 0
        self.dp_size, self.mp_size = int(dp_size), int(mp_size)
        if self.dp_size < 1 or self.mp_size < 1 or self.dp_size * self.mp_size != self.world_size:
            raise ValueError("world_size must equal dp_size * mp_size")
        self.particle_rank, self.pose_rank = divmod(self.rank, self.mp_size)
        self.device = torch.device(device or (f"cuda:{self.local_rank}" if self.backend == "nccl" else "cpu"))
        if self.backend == "nccl" and self.device.type != "cuda":
            raise ValueError("NCCL/RCCL requires a CUDA/ROCm device")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        for p in range(self.dp_size):
            ranks = [p * self.mp_size + q for q in range(self.mp_size)]
            group = dist.new_group(ranks=ranks)
            if self.rank in ranks:
                self.pose_group, self.pose_ranks = group, tuple(ranks)
                self._groups.append(group)
        for q in range(self.mp_size):
            ranks = [p * self.mp_size + q for p in range(self.dp_size)]
            group = dist.new_group(ranks=ranks)
            if self.rank in ranks:
                self.particle_group, self.particle_ranks = group, tuple(ranks)
                self._groups.append(group)

    def close(self):
        if not self._closed and dist.is_initialized():
            for group in reversed(self._groups):
                dist.destroy_process_group(group)
            if self._owns_default:
                dist.destroy_process_group()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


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
_native_lock = threading.RLock()
_native_events = {}


def _native_call(fn, *args, **kwargs):
    device = next(x.device for x in args if isinstance(x, torch.Tensor) and x.is_cuda)
    with _native_lock, torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        previous = _native_events.get(device)
        if previous is not None:
            stream.wait_event(previous)
        try:
            return fn(*args, **kwargs)
        finally:
            event = torch.cuda.Event()
            event.record(stream)
            _native_events[device] = event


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


def _project_hermitian(num, den):
    """Idempotent real-linear *average* on BOTH rFFT boundary planes."""
    d = num.shape[0]
    neg = (-torch.arange(d, device=num.device)) % d
    for k in (0, d // 2):
        p = num[:, :, k].clone()
        w = den[:, :, k].clone()
        num[:, :, k] = 0.5 * (p + p[neg][:, neg].conj())
        den[:, :, k] = 0.5 * (w + w[neg][:, neg])
    return num, den


class ActiveFourierSphere:
    """Exact closed ball in an unshifted rFFT half-cube.

    Indices use signed FFT frequencies on z/y and nonnegative frequencies on
    x. The ball is closed under conjugation on both rFFT boundary planes, so
    masking commutes with ``_project_hermitian``. ``pack`` projects away values
    outside the ball; in particular it omits an interpolation stencil's halo.
    """

    def __init__(self, box_size, fourier_radius_cutoff, *, device=None):
        if isinstance(box_size, bool) or int(box_size) != box_size or box_size < 2 or box_size % 2:
            raise ValueError("box_size must be a positive even integer >= 2")
        self.box_size = int(box_size)
        self.radius = _positive(fourier_radius_cutoff, "fourier_radius_cutoff")
        if self.radius > self.box_size // 2:
            raise ValueError("fourier_radius_cutoff must be <= box_size // 2")
        self.shape = (self.box_size, self.box_size, self.box_size // 2 + 1)
        device = torch.device("cpu" if device is None else device)
        k = torch.arange(self.box_size, dtype=torch.int64, device=device)
        k = torch.where(k <= self.box_size // 2, k, k - self.box_size)
        x = torch.arange(self.shape[-1], dtype=torch.int64, device=device)
        squared = k[:, None, None].square() + k[None, :, None].square() + x[None, None, :].square()
        # Compare integers: int64-vs-Python-float promotion otherwise rounds a
        # cutoff just below a lattice shell to FP32 on some torch versions.
        radius_squared = math.floor(self.radius ** 2)
        self.indices = (squared.reshape(-1) <= radius_squared).nonzero().flatten().contiguous()
        self._indices_by_device = {device: self.indices}

    def __len__(self):
        return self.indices.numel()

    @property
    def flat_indices(self):
        return self.indices

    @property
    def K_active(self):
        return len(self)

    @property
    def fourier_radius_cutoff(self):
        return self.radius

    def _on(self, device):
        device = torch.device(device)
        if device not in self._indices_by_device:
            self._indices_by_device[device] = self.indices.to(device)
        return self._indices_by_device[device]

    def _validate(self, num, den):
        if num.shape != self.shape or den.shape != self.shape or not num.is_complex() or not den.is_floating_point():
            raise ValueError(f"num/den must be complex/real tensors of shape {self.shape}")
        if num.device != den.device:
            raise ValueError("num and den must share a device")

    def pack(self, num, den, *, dtype=None):
        """Return contiguous [Re(T), Im(T), W] of shape [3, K_active]."""
        self._validate(num, den)
        dtype = den.dtype if dtype is None else dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("transport dtype must be float32 or float64")
        ids = self._on(num.device)
        return torch.stack((num.real.reshape(-1)[ids], num.imag.reshape(-1)[ids],
                            den.reshape(-1)[ids])).to(dtype=dtype).contiguous()

    def unpack(self, packed, *, accumulation_dtype=None):
        """Scatter a packed buffer into zero-filled dense sufficient statistics."""
        if packed.shape != (3, len(self)) or packed.dtype not in (torch.float32, torch.float64):
            raise ValueError("packed buffer must be float32/float64 [3, K_active]")
        dtype = packed.dtype if accumulation_dtype is None else accumulation_dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("accumulation_dtype must be float32 or float64")
        values = packed.to(dtype)
        num = torch.zeros(self.shape, dtype=torch.complex128 if dtype == torch.float64 else torch.complex64,
                          device=packed.device)
        den = torch.zeros(self.shape, dtype=dtype, device=packed.device)
        ids = self._on(packed.device)
        num.reshape(-1)[ids] = torch.complex(values[0], values[1])
        den.reshape(-1)[ids] = values[2]
        return num, den


def pack_active_fourier_sphere(num, den, sphere=None, *, fourier_radius_cutoff=None,
                              dtype=None, transport_dtype=None):
    """Pack a complex numerator and real denominator into one [3,K] buffer.

    Pass a reusable ``ActiveFourierSphere`` or a ``fourier_radius_cutoff``;
    the latter infers the box size from ``num``. No Hermitian projection or
    normalization is performed: packing is an exact selection before casting.
    """
    if dtype is not None and transport_dtype is not None and dtype != transport_dtype:
        raise ValueError("dtype and transport_dtype disagree")
    if sphere is None:
        if fourier_radius_cutoff is None:
            raise ValueError("sphere or fourier_radius_cutoff is required")
        sphere = ActiveFourierSphere(num.shape[0], fourier_radius_cutoff, device=num.device)
    elif not isinstance(sphere, ActiveFourierSphere):
        raise TypeError("sphere must be an ActiveFourierSphere")
    elif fourier_radius_cutoff is not None and float(fourier_radius_cutoff) != sphere.radius:
        raise ValueError("sphere and fourier_radius_cutoff disagree")
    return sphere.pack(num, den, dtype=transport_dtype or dtype)


def unpack_active_fourier_sphere(packed, sphere=None, *, box_size=None,
                                fourier_radius_cutoff=None, accumulation_dtype=None):
    """Unpack [3,K] into zero-filled complex/real rFFT half-cubes."""
    if sphere is None:
        if box_size is None or fourier_radius_cutoff is None:
            raise ValueError("sphere or both box_size and fourier_radius_cutoff are required")
        sphere = ActiveFourierSphere(box_size, fourier_radius_cutoff, device=packed.device)
    elif not isinstance(sphere, ActiveFourierSphere):
        raise TypeError("sphere must be an ActiveFourierSphere")
    elif ((box_size is not None and box_size != sphere.box_size) or
          (fourier_radius_cutoff is not None and float(fourier_radius_cutoff) != sphere.radius)):
        raise ValueError("sphere and requested geometry disagree")
    return sphere.unpack(packed, accumulation_dtype=accumulation_dtype)


def _wire_pack(num, den, sphere, dtype):
    if sphere is not None:
        return sphere.pack(num, den, dtype=dtype)
    return torch.stack((num.real.reshape(-1), num.imag.reshape(-1), den.reshape(-1))).to(dtype).contiguous()


def _wire_unpack(wire, shape, sphere, dtype):
    if sphere is not None:
        return sphere.unpack(wire, accumulation_dtype=dtype)
    wire = wire.to(dtype)
    return torch.complex(wire[0], wire[1]).reshape(shape), wire[2].reshape(shape)


def _receive_wire(wire, device, accumulation_dtype):
    """Copy at wire precision, then promote on the receiver.

    Combining device and dtype in one ``to`` permits a source-side cast and
    therefore a larger PCIe payload. Keep these as distinct eager operations.
    """
    received = wire.to(device=device)
    return received.to(dtype=accumulation_dtype)


def _write_active(num, den, packed, sphere):
    """Replace active coefficients without losing inactive pending/residual state."""
    if sphere is None:
        num.copy_(torch.complex(packed[0], packed[1]).reshape(num.shape))
        den.copy_(packed[2].reshape(den.shape))
    else:
        ids = sphere._on(num.device)
        num.reshape(-1)[ids] = torch.complex(packed[0], packed[1])
        den.reshape(-1)[ids] = packed[2]


def _reduce_scope(context, scope):
    if scope not in ("particle", "pose", "world"):
        raise ValueError("reduce scope must be 'particle', 'pose', or 'world'")
    if context is None:
        return None, 0, 1
    if scope == "particle":
        return context.particle_group, context.particle_rank, context.dp_size
    if scope == "pose":
        return context.pose_group, context.pose_rank, context.mp_size
    return None, context.rank, context.world_size


def _validate_transport(accumulation_dtype, transport_dtype):
    if accumulation_dtype not in (torch.float32, torch.float64):
        raise ValueError("accumulation_dtype must be float32 or float64")
    if transport_dtype not in (None, torch.float32, torch.float64):
        raise ValueError("transport_dtype must be None, float32, or float64")


class PeriodicSphereMStepReducer:
    """Periodic additive sufficient-statistic reduction with local error feedback.

    ``step`` accepts (num, den), or one (num, den) pair per DevicePool member.
    Inputs are *deltas*, not cumulative snapshots. It returns the synchronized
    running (T, W); pending local steps are visible only after synchronization.
    Local pending sums and quantization residuals are always FP64. Coefficients
    outside the current sphere remain pending; shrinking never loses them,
    and expansion communicates them on its next synchronization. The global
    sum retains all previously synchronized coefficients. ``None`` selects
    the full inscribed sphere (radius D/2), not the corners of the half-cube.
    Call every instance in the same order on every rank of its reduce_scope;
    radius and force_sync decisions must agree across that process group.
    Use separate instances and identically ordered collectives for Half-A/B.

    FP64 residuals compensate local wire quantization. They do not compensate
    FP32 collective summation roundoff. DevicePool transfers each FP32 buffer
    to the leader and sums in accumulation_dtype (compensated for FP32).
    Statistics count logical remote payload bytes (the leader's local copy
    is excluded), not a backend's physical ring/tree traffic. A context reports
    per-rank payload, while a pool reports aggregate worker-to-leader payload.
    """

    def __init__(self, box_size, *, sync_every=4, fourier_radius_cutoff=None,
                 transport_dtype=torch.float32, accumulation_dtype=torch.float64,
                 error_feedback=True, reduce_scope="particle", pool=None, context=None):
        if isinstance(box_size, bool) or int(box_size) != box_size or box_size < 2 or box_size % 2:
            raise ValueError("box_size must be a positive even integer >= 2")
        if isinstance(sync_every, bool) or not isinstance(sync_every, int) or sync_every < 1:
            raise ValueError("sync_every must be a positive integer")
        if pool is not None and context is not None:
            raise ValueError("pass pool or context, not both")
        _validate_transport(accumulation_dtype, transport_dtype)
        _reduce_scope(context, reduce_scope)
        self.box_size, self.sync_every = int(box_size), sync_every
        self.shape = (self.box_size, self.box_size, self.box_size // 2 + 1)
        self.accumulation_dtype = accumulation_dtype
        self.transport_dtype = accumulation_dtype if transport_dtype is None else transport_dtype
        self.error_feedback, self.reduce_scope = bool(error_feedback), reduce_scope
        self.pool, self.context = pool, context
        self.fourier_radius_cutoff = box_size // 2 if fourier_radius_cutoff is None else fourier_radius_cutoff
        self.sphere = ActiveFourierSphere(box_size, self.fourier_radius_cutoff)
        self.step_count = self.sync_count = self._wire_bytes = self._dense_bytes = 0
        self._pending_steps = 0
        self._pending = False
        self._locals = None
        self.global_num = self.global_den = None

    def _initialize(self, parts):
        devices = (self.pool.devices if self.pool is not None else
                   (self.context.device if self.context is not None else parts[0][0].device,))
        self._locals = []
        for device in devices:
            num = torch.zeros(self.shape, dtype=torch.complex128, device=device)
            den = torch.zeros(self.shape, dtype=torch.float64, device=device)
            self._locals.append([num, den, torch.zeros(self.shape, dtype=torch.complex128, device=device),
                                 torch.zeros(self.shape, dtype=torch.float64, device=device)])
        cdtype = torch.complex128 if self.accumulation_dtype == torch.float64 else torch.complex64
        self.global_num = torch.zeros_like(self._locals[0][0], dtype=cdtype)
        self.global_den = torch.zeros_like(self._locals[0][1], dtype=self.accumulation_dtype)
        self._global_num_error = torch.zeros_like(self.global_num)
        self._global_den_error = torch.zeros_like(self.global_den)
        self._global_num_high = torch.zeros_like(self.global_num)
        self._global_den_high = torch.zeros_like(self.global_den)

    def _parts(self, num, den):
        if self.pool is not None:
            if den is not None or not isinstance(num, (list, tuple)) or len(num) != len(self.pool):
                raise ValueError("pass one (num, den) pair per DevicePool member")
            parts = list(num)
        else:
            parts = [(num, den)]
        for pair in parts:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("each part must be a (num, den) pair")
            n, d = pair
            if not isinstance(n, torch.Tensor) or not isinstance(d, torch.Tensor):
                raise ValueError("num and den must be tensors")
            if n.shape != self.shape or d.shape != self.shape or not n.is_complex() or not d.is_floating_point():
                raise ValueError(f"num/den must be complex/real tensors of shape {self.shape}")
            if n.device != d.device:
                raise ValueError("each num/den pair must share a device")
        return parts

    @torch.no_grad()
    def step(self, local_num_or_parts, local_den=None, *, fourier_radius_cutoff=None, force_sync=False):
        parts = self._parts(local_num_or_parts, local_den)
        # Validate a new radius before flushing or otherwise mutating state.
        next_sphere = self.sphere
        if fourier_radius_cutoff is not None and fourier_radius_cutoff != self.fourier_radius_cutoff:
            next_sphere = ActiveFourierSphere(self.box_size, fourier_radius_cutoff)
        if self._locals is None:
            self._initialize(parts)
        radius_changed = next_sphere is not self.sphere
        if radius_changed:
            # Send pending old-support deltas before changing the index map.
            # Dense FP64 residuals and inactive deltas survive either direction.
            self.flush()
            self.sphere = next_sphere
            self.fourier_radius_cutoff = fourier_radius_cutoff
        _synchronize_inputs(*(value for pair in parts for value in pair))
        for (num, den), state in zip(parts, self._locals):
            state[0].add_(num.to(device=state[0].device, dtype=torch.complex128))
            state[1].add_(den.to(device=state[1].device, dtype=torch.float64))
        self.step_count += 1
        self._pending_steps += 1
        self._dense_bytes += math.prod(self.shape) * 3 * 8 * self._remote_payloads
        self._pending = True
        if force_sync or radius_changed or self._pending_steps >= self.sync_every:
            self._sync()
        return self.global_num, self.global_den

    @torch.no_grad()
    def _sync(self, *, residual_only=False):
        if self._locals is None or (not self._pending and not residual_only):
            return self.global_num, self.global_den
        wire_dtype = torch.float64 if residual_only else self.transport_dtype
        wires = []
        for num, den, en, ed in self._locals:
            if residual_only:
                corrected = _wire_pack(en, ed, self.sphere, torch.float64)
            else:
                corrected = _wire_pack(num, den, self.sphere, torch.float64)
                if self.error_feedback:
                    corrected.add_(_wire_pack(en, ed, self.sphere, torch.float64))
            wire = corrected.to(wire_dtype)
            residual = corrected - wire.to(torch.float64) if self.error_feedback and not residual_only else torch.zeros_like(corrected)
            _write_active(en, ed, residual, self.sphere)
            if not residual_only:
                _write_active(num, den, torch.zeros_like(corrected), self.sphere)
            wires.append(wire)
        self._wire_bytes += wires[0].numel() * wires[0].element_size() * self._remote_payloads
        reduction_error = None
        if self.context is not None:
            wire = wires[0].to(_comm_device(self.context))
            group, _, count = _reduce_scope(self.context, self.reduce_scope)
            if count > 1:
                dist.all_reduce(wire, op=dist.ReduceOp.SUM, group=group)
            reduced = _receive_wire(wire, self.global_den.device, self.accumulation_dtype)
        else:
            reduced = torch.zeros_like(wires[0], device=self.global_den.device, dtype=self.accumulation_dtype)
            if self.accumulation_dtype == torch.float32:
                reduction_error = torch.zeros_like(reduced)
            for wire in wires:
                value = _receive_wire(wire, reduced.device, self.accumulation_dtype)
                if self.accumulation_dtype == torch.float64:
                    reduced.add_(value)
                else:
                    updated = reduced + value
                    virtual = updated - reduced
                    reduction_error.add_((reduced - (updated - virtual)) + (value - virtual))
                    reduced.copy_(updated)
        num, den = _wire_unpack(reduced, self.shape, self.sphere, self.accumulation_dtype)
        if self.accumulation_dtype == torch.float64:
            self.global_num.add_(num)
            self.global_den.add_(den)
        else:
            increments = [(num, den)]
            if reduction_error is not None:
                # Keep the worker-reduction low part separate until it enters
                # persistent state; folding it into FP32 high here would lose
                # it before a later step cancels that high component.
                increments.append(_wire_unpack(reduction_error, self.shape, self.sphere,
                                               self.accumulation_dtype))
            for increment_num, increment_den in increments:
                for total, high, low, increment in (
                        (self.global_num, self._global_num_high, self._global_num_error, increment_num),
                        (self.global_den, self._global_den_high, self._global_den_error, increment_den)):
                    updated = high + increment
                    virtual = updated - high
                    low.add_((high - (updated - virtual)) + (increment - virtual))
                    high.copy_(updated)
                    # Renormalize the two-component sum without losing its low
                    # part when an upcoming delta cancels the high component.
                    updated = high + low
                    virtual = updated - high
                    low.copy_((high - (updated - virtual)) + (low - virtual))
                    high.copy_(updated)
                    total.copy_(high)
        self.sync_count += 1
        if not residual_only:
            self._pending = False
            self._pending_steps = 0
        return self.global_num, self.global_den

    def flush(self, *, flush_residuals=False):
        """Synchronize active pending steps; optionally drain active residuals in FP64.

        A residual drain is collective even when one rank's residual is zero.
        The extra FP64 boundary payload is included in communication_stats.
        Inactive pending coefficients and residuals remain local until expansion.
        """
        self._sync()
        if flush_residuals and self.error_feedback and self._locals is not None:
            self._sync(residual_only=True)
        return self.global_num, self.global_den

    def reconstruct(self, regularization=1.0, return_real=True, enforce_hermitian=True):
        """Flush pending deltas and reconstruct without mutating the stored sum."""
        self.flush()
        if self.global_num is None:
            raise RuntimeError("step must be called before reconstruct")
        return _finish(self.global_num.clone(), self.global_den.clone(), regularization,
                       return_real, enforce_hermitian)[0]

    @property
    def _remote_payloads(self):
        if self.pool is not None:
            return max(0, len(self.pool) - 1)
        if self.context is not None:
            return int(_reduce_scope(self.context, self.reduce_scope)[2] > 1)
        return 0

    @property
    def e_num(self):
        """Local FP64 numerator error(s), one per worker for a DevicePool."""
        if self._locals is None:
            return None
        return tuple(s[2] for s in self._locals) if self.pool is not None else self._locals[0][2]

    @property
    def e_den(self):
        if self._locals is None:
            return None
        return tuple(s[3] for s in self._locals) if self.pool is not None else self._locals[0][3]

    @property
    def T_global(self):
        return self.global_num

    @property
    def W_global(self):
        return self.global_den

    @property
    def communication_stats(self):
        return {"steps": self.step_count, "sync_count": self.sync_count,
                "wire_bytes_sent": self._wire_bytes, "dense_fp64_equivalent_bytes": self._dense_bytes,
                "compression_ratio": self._dense_bytes / self._wire_bytes if self._wire_bytes else 0.0}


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


def _cpu_coordinates(D, radius, interpolation="linear"):
    if interpolation != "linear":
        raise NotImplementedError("CPU reference currently supports linear interpolation")
    radius = D // 2 - 1 if radius is None else radius
    if D < 4 or D % 2 or not math.isfinite(float(radius)) or int(radius) != radius or not 0 <= radius <= D // 2 - 1:
        raise ValueError("CPU Fourier grids require even D >= 4 and integer radius in [0,D/2-1]")
    r = int(radius)
    entries = [(x, y if y < D // 2 else y - D) for y in range(D) for x in range(r + 1)
               if x * x + (y if y < D // 2 else y - D) ** 2 <= r * r
               and (x > 0 or (y if y < D // 2 else y - D) >= 0)]
    return torch.tensor(entries, dtype=torch.long)


def _cpu_ctf(params, coords, D):
    """Match the core FP32 CTF coefficient preprocessing and evaluation order."""
    p = params.float()
    du, dv, alpha, lam, cs, wa, px, bfac, phi = (p[:, j:j + 1] for j in range(9))
    dm, da = 0.5 * (du + dv), 0.5 * (du - dv)
    scale2 = (1.0 / (D * px)).square()
    ca, sa = torch.cos(2.0 * alpha), torch.sin(2.0 * alpha)
    axx = ((math.pi * lam) * scale2) * (dm + da * ca)
    axy = (((2.0 * math.pi) * lam) * scale2) * da * sa
    ayy = ((math.pi * lam) * scale2) * (dm - da * ca)
    a4 = ((0.5 * math.pi) * cs) * ((lam * lam) * lam) * (scale2 * scale2)
    b2 = (0.25 * bfac) * scale2
    x, y = coords[:, 0].float()[None], coords[:, 1].float()[None]
    u = x * x + y * y
    chi = axx * (x * x) + axy * (x * y) + ayy * (y * y) - a4 * (u * u) + phi
    return -torch.exp(-b2 * u) * ((1.0 - wa * wa).clamp_min(0).sqrt() * chi.sin() + wa * chi.cos())


def _cpu_phase(coords, shifts, D):
    sr, sc = torch.fmod(shifts[:, 0:1], float(D)).double(), torch.fmod(shifts[:, 1:2], float(D)).double()
    dot = coords[:, 1].double()[None] * sr + coords[:, 0].double()[None] * sc
    phi = (torch.fmod(dot, float(D)) * (2.0 * math.pi / D)).float()
    return torch.complex(phi.cos(), phi.sin())


def _cpu_project(volume, rotations, coords):
    D, H = volume.shape[0], volume.shape[-1]
    k = coords.to(dtype=rotations.dtype)
    q = rotations[:, None, :, 0] * k[None, :, 0, None] + rotations[:, None, :, 1] * k[None, :, 1, None]
    negative = q[..., 0] < 0
    q = torch.where(negative[..., None], -q, q)
    base = q.floor().long()
    frac = q - base
    out = torch.zeros(q.shape[:-1], dtype=volume.dtype, device=volume.device)
    for ez in (0, 1):
        for ey in (0, 1):
            for ex in (0, 1):
                x, y, z = base[..., 0] + ex, (base[..., 1] + ey) % D, (base[..., 2] + ez) % D
                w = (frac[..., 2] if ez else 1 - frac[..., 2]) * (frac[..., 1] if ey else 1 - frac[..., 1])
                w = w * (frac[..., 0] if ex else 1 - frac[..., 0])
                out = out + volume[z, y, x.clamp(0, H - 1)] * (w * ((x >= 0) & (x < H)))
    out = torch.where(negative, out.conj(), out)
    return torch.where((coords.square().sum(-1) == 0)[None], out.real.to(out.dtype), out)


def _cpu_estep(volume, particles, rotations, ctf_params=None, *, fourier_radius_cutoff=None,
               shifts=None, interpolation="linear"):
    D = int(volume.shape[0])
    coords = _cpu_coordinates(D, fourier_radius_cutoff, interpolation)
    obs = particles[:, coords[:, 1] % D, coords[:, 0]]
    if shifts is not None:
        obs = obs * _cpu_phase(coords, shifts, D)
    ctf = torch.ones_like(obs.real) if ctf_params is None else _cpu_ctf(ctf_params, coords, D)
    projected = _cpu_project(volume, rotations, coords)
    beta = torch.where(coords.square().sum(-1) == 0, 1.0, 2.0)
    # Bound reference temporary memory independently of M, as the native adapter does.
    out = torch.empty((particles.shape[0], rotations.shape[0]), dtype=obs.real.dtype)
    for j in range(rotations.shape[0]):
        residual = ctf * projected[j][None] - obs
        out[:, j] = ((residual.real.square() + residual.imag.square()) * beta).sum(-1)
    return out


def _cpu_backproject(particles, rotations, ctf_params=None, *, particle_weights=None,
                     fourier_radius_cutoff=None, shifts=None, interpolation="linear"):
    D, H = int(particles.shape[1]), int(particles.shape[2])
    coords = _cpu_coordinates(D, fourier_radius_cutoff, interpolation)
    y = particles[:, coords[:, 1] % D, coords[:, 0]]
    if shifts is not None:
        y = y * _cpu_phase(coords, shifts, D)
    C = torch.ones_like(y.real) if ctf_params is None else _cpu_ctf(ctf_params, coords, D)
    eta = torch.ones((len(particles), 1), dtype=y.real.dtype) if particle_weights is None else particle_weights[:, None]
    k = coords.to(dtype=rotations.dtype)
    q = rotations[:, None, :, 0] * k[None, :, 0, None] + rotations[:, None, :, 1] * k[None, :, 1, None]
    flip = q[..., 0] < 0
    q = torch.where(flip[..., None], -q, q)
    b, t = q.floor().long(), q - q.floor()
    source = (y * C) * eta
    source = torch.where(flip, source.conj(), source)
    coverage = (C * C) * eta
    beta = torch.where(coords.square().sum(-1) == 0, 1.0, 2.0)[None]
    num = torch.zeros(D * D * H, dtype=particles.dtype)
    den = torch.zeros(D * D * H, dtype=particles.real.dtype)
    for ez in (0, 1):
        for ey in (0, 1):
            for ex in (0, 1):
                x, y, z = b[..., 0] + ex, (b[..., 1] + ey) % D, (b[..., 2] + ez) % D
                a = (t[..., 2] if ez else 1 - t[..., 2]) * (t[..., 1] if ey else 1 - t[..., 1])
                a = a * (t[..., 0] if ex else 1 - t[..., 0])
                boundary = (x == 0) | (x == D // 2)
                self_conjugate = boundary & (y == (-y) % D) & (z == (-z) % D)
                valid = (x >= 0) & (x < H)
                w = beta * a * torch.where(self_conjugate, 1.0, 0.5) * valid
                index = ((z * D + y) * H + x.clamp(0, H - 1)).flatten()
                value = w * source
                value = torch.where(self_conjugate, value.real.to(value.dtype), value)
                num.scatter_add_(0, index, value.flatten())
                den.scatter_add_(0, index, (w * coverage).flatten())
                paired = boundary & ~self_conjugate
                partner = (((-z) % D * D + (-y) % D) * H + x.clamp(0, H - 1)).flatten()
                num.scatter_add_(0, partner, (value.conj() * paired).flatten())
                den.scatter_add_(0, partner, (w * coverage * paired).flatten())
    num, den = num.reshape(D, D, H), den.reshape(D, D, H)
    j = (-torch.arange(D)) % D
    for col in (0, D // 2):
        a, b = num[:, :, col].clone(), den[:, :, col].clone()
        num[:, :, col] = 0.5 * (a + a[j[:, None], j[None]].conj())
        den[:, :, col] = 0.5 * (b + b[j[:, None], j[None]])
    return num, den


def _cpu_local_cone(volume, y_compact, r_base, shifts_base, ctf_params_d0, q_cone,
                    shift_Offsets_d0, kx, ky, w_k, d0=360):
    coords = torch.stack((kx, ky), dim=-1).long()
    ctf = _cpu_ctf(ctf_params_d0, coords, d0)
    y = y_compact if y_compact.is_complex() else torch.view_as_complex(y_compact.contiguous())
    out = torch.empty((len(y), len(q_cone), len(shift_Offsets_d0)), dtype=torch.float32)
    for n in range(len(y)):
        rotations = (r_base[n][None, :, :, None] * q_cone[:, None, :, :]).sum(2)
        pred = _cpu_project(volume, rotations, coords) * ctf[n][None]
        for j, delta in enumerate(shift_Offsets_d0):
            obs = y[n][None] * _cpu_phase(coords, shifts_base[n:n + 1] + delta[None], d0)
            out[n, :, j] = ((pred - obs).abs().square() * w_k).sum(-1)
    return out


def _cpu_refine_defocus(volume, y_compact, r_curr, shifts_curr, ctf_params_d0,
                        delta_df_A, kx, ky, w_k, d0=360, chunk_size=64):
    coords = torch.stack((kx, ky), dim=-1).long()
    y = y_compact if y_compact.is_complex() else torch.view_as_complex(y_compact.contiguous())
    obs = y * _cpu_phase(coords, shifts_curr, d0)
    projected = _cpu_project(volume, r_curr, coords)
    out = torch.empty((len(y), len(delta_df_A)), dtype=torch.float32)
    for j, delta in enumerate(delta_df_A):
        cp = ctf_params_d0.clone()
        cp[:, :2] += delta
        pred = projected * _cpu_ctf(cp, coords, d0)
        out[:, j] = ((pred - obs).abs().square() * w_k).sum(-1)
    return out

