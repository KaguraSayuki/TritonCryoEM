"""Hermitian-closed `ActiveFourierSphere` packing and `PeriodicSphereMStepReducer`."""
from __future__ import annotations

import math

import torch
import torch.distributed as dist

from ._distributed_runtime import DevicePool, DistributedContext, _move, _positive, _split, _synchronize_inputs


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
            wire = wires[0].to(__import__('triton_cryoem.distributed', fromlist=['_comm_device'])._comm_device(self.context))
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
        from . import distributed as _dist_mod
        return _dist_mod._finish(self.global_num.clone(), self.global_den.clone(), regularization,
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


