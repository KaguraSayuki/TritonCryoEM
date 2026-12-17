"""Workstation `DevicePool` and `torchrun` `DistributedContext` multi-GPU execution runtimes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
        from .distributed import PoseShardSummary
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


