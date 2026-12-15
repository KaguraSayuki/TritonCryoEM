"""Batch-local features and bounded, reusable V2 Fourier projections."""

from __future__ import annotations

import torch


def _checked_coefficients(v2, params, n, d, device):
    """Compute once and validate the same physical/FP32 envelope as V2."""
    if params is None:
        return None
    v2._tensor(params, "ctf_params", torch.float32, device)
    if params.shape != (n, 9):
        raise ValueError("ctf_params must have shape [N,9]")
    if n > 1024 or torch.cuda.is_current_stream_capturing():
        v2._parameters(params, None, n, d, device)
        return v2._prepare_ctf(params, d)
    from ._pose_wmma import _valid_ctf
    coeff = v2._prepare_ctf(params, d)
    ok = params.new_empty((1,), dtype=torch.int32)
    _valid_ctf[(1,)](params, coeff, ok, n, d, v2.triton.next_power_of_2(n),
                     enable_fp_fusion=False)
    if not ok.item():
        raise ValueError("Invalid or overflowing CTF parameters")
    return coeff


class PoseCacheV2:
    """Keep a fixed subset of rotation blocks across repeated bank sweeps.

    Use one instance per search worker. Bind the full volume and rotation
    bank before each batch, then treat returned projections as read-only.
    The byte budget covers retained projections only. A block that does
    not fit is still computed once for the caller's current shift sweep.
    Keeping early blocks avoids LRU thrashing on a sequential bank scan.
    """

    def __init__(self, max_bytes: int = 256 << 20):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        self.max_bytes = max_bytes
        self._blocks = {}
        self._stamp = None
        self.cached_bytes = 0
        self.hits = self.misses = 0

    def bind(self, volume, rotations, radius, interpolation="linear"):
        """Select the exact V2 independent disk and its Morton ordering."""
        from . import _kernels_impl as v2

        d = v2._box(volume, "volume", True)
        v2._rotations(rotations, volume.device)
        r = v2._radius_v2(d, radius, interpolation)
        with torch.cuda.device(volume.device):
            self.flat, self.kx, self.ky = v2._coords_v2(volume.device, d, r)
            self.target = v2._target_key(volume.device)
            self.D, self.K = d, self.flat.numel()
            self.KP = ((self.K + 127) // 128) * 128
            self._v2 = v2
            self.volume, self.rotations = volume, rotations
            self.radius, self.interpolation = r, interpolation
            self._validate_cache()
        return self

    def _validate_cache(self):
        """Invalidate on replacement, ordinary in-place edits, or a stream change."""
        vol, rot = self.volume, self.rotations
        stamp = None
        if (self.max_bytes and not vol.is_inference() and not rot.is_inference()
                and not torch.cuda.is_current_stream_capturing()):
            stamp = (id(vol), vol.data_ptr(), vol._version,
                     id(rot), rot.data_ptr(), rot._version,
                     self.D, self.radius, self.interpolation,
                     vol.device, torch.cuda.current_stream(vol.device).cuda_stream)
        if stamp != self._stamp:
            self._blocks.clear()
            self.cached_bytes = 0
            self._stamp = stamp
        return stamp is not None

    def _buffer(self, rows, channels):
        result = torch.empty((rows, channels, self.KP), device=self.volume.device,
                             dtype=torch.float32)
        # The original compact kernels write only active lanes.
        if self.KP != self.K:
            result[..., self.K:].zero_()
        return result

    def project(self, lo, hi):
        """Return FP32 [hi-lo, 2, KP] real and imaginary projections."""
        v2 = self._v2
        # Recheck layout before launching with bound strides after in-place edits.
        if v2._box(self.volume, "volume", True) != self.D or self.volume.device != self.flat.device:
            raise ValueError("bind the projection cache again after changing the volume grid")
        v2._rotations(self.rotations, self.volume.device)
        if not 0 <= lo < hi <= len(self.rotations):
            raise ValueError("expected 0 <= lo < hi <= number of rotations")
        with torch.cuda.device(self.volume.device):
            cacheable = self._validate_cache()
            key = (lo, hi)
            if key in self._blocks:
                self.hits += 1
                return self._blocks[key]
            self.misses += 1
            count = hi - lo
            slices = self._buffer(count, 2)
            v2._project_kernel_v2[lambda meta: (v2.triton.cdiv(self.K, meta["BLOCK_K"]), count)](
                v2._real_view(self.volume), self.rotations[lo:hi],
                self.flat, self.kx, self.ky, slices, self.flat,
                self.D, count, self.K, self.KP, True, False,
                self.interpolation == "cubic", self.target, enable_fp_fusion=False)
            size = slices.numel() * slices.element_size()
            if cacheable and self.cached_bytes + size <= self.max_bytes:
                self._blocks[key] = slices
                self.cached_bytes += size
            return slices

    def pack(self, particles, ctf_params=None, shifts=None):
        """Pack one particle batch as [N, 3, KP] shifted real, imaginary, CTF.

        Supply detector pixel sizes and (row, column) shifts in the current
        volume's pixel units. No particle-dependent data survive a batch.
        """
        v2 = self._v2
        device = self.volume.device
        if v2._box(particles, "particles", False) != self.D or particles.device != device:
            raise ValueError("particles and volume must have the same box size and device")
        n = len(particles)
        with torch.cuda.device(device):
            v2._shifts_v2(shifts, n, self.D, device)
            coeff = _checked_coefficients(v2, ctf_params, n, self.D, device)
            features = self._buffer(n, 3)
            v2._estep_pack_v2[(v2.triton.cdiv(self.K, 256), n)](
                v2._real_view(particles), coeff if coeff is not None else self.flat,
                self.flat, self.kx, self.ky, features, shifts if shifts is not None else self.flat,
                self.D, self.K, self.KP, coeff is not None, shifts is not None,
                BLOCK=256, num_warps=4, enable_fp_fusion=False)
            return features
