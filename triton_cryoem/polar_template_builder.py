"""Spatial Brick-CSR semicircle interpolation followed by WMMA angular analysis.

CSR entries are polar micro-patches, assigned by their folded centre to Morton
bricks. A patch can cross a brick boundary: this is a cache scheduling index,
not an approximation to interpolation support. Every corner folds independently.
No coordinate tensor, per-point index, or angular FFT is needed on the GPU.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from functools import lru_cache

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def active_polar_grid(grid, active_radius=None, active_bandlimit=None):
    """Select a prefix of existing quadrature nodes, preserving their weights."""
    radius = grid.radius if active_radius is None else float(active_radius)
    if not math.isfinite(radius) or not 0 < radius <= grid.radius:
        raise ValueError("active_radius must be finite in (0, grid.radius]")
    limit = grid.bandlimit if active_bandlimit is None else active_bandlimit
    if isinstance(limit, bool) or int(limit) != limit or not 0 <= limit <= grid.bandlimit:
        raise ValueError("active_bandlimit must be an integer in [0, grid.bandlimit]")
    nr = grid.n_rings if active_radius is None else int((grid.radii <= radius).sum())
    if nr == 0:
        raise ValueError("active_radius must retain at least one radial ring")
    if nr == grid.n_rings and limit == grid.bandlimit and radius == grid.radius:
        return grid
    result = copy.copy(grid)
    result.n_rings, result.radius, result.bandlimit = nr, radius, int(limit)
    for name in ("radii", "radial_weights", "coords", "quadrature_weights"):
        setattr(result, name, getattr(grid, name)[:nr])
    return result


@torch.no_grad()
def prepare_oversampled_volume(volume, oversample=2):
    """Origin-preserving real-space padding between one inverse and forward FFT.

Return the complex rFFT half-volume, reusable by builders of the same volume.
GPU FP32 padding uses one kernel instead of two shifts and a padding operation.
"""
    from .polar_ring_fft import _oversampled_half
    if isinstance(oversample, bool) or int(oversample) != oversample or oversample < 1:
        raise ValueError("oversample must be a positive integer")
    d = volume.shape[0] if volume.ndim == 3 else 0
    if not volume.is_complex() or volume.shape != (d, d, d//2+1):
        raise ValueError("expected a cubic complex rFFT half-volume")
    if not bool(torch.isfinite(volume).all()):
        raise ValueError("volume must be finite")
    if oversample == 1:
        return volume.contiguous()
    if not (triton is not None and volume.is_cuda and volume.dtype == torch.complex64):
        return _oversampled_half(volume, 3, oversample)
    real = torch.fft.irfftn(volume, s=(d,)*3)
    nd = d*int(oversample)
    padded = torch.empty((nd,)*3, device=volume.device, dtype=torch.float32)
    _pad_origin_kernel[(triton.cdiv(nd**3, 256),)](real, padded, d, nd, 256)
    return torch.fft.rfftn(padded).contiguous()


@dataclass
class PolarTemplateBank:
    cross_bank: dict
    energy_bank: dict
    template_truncation_norm: torch.Tensor
    grid: object
    nr_active: int
    fused: bool
    _source_g: torch.Tensor | None = None
    _source_h: torch.Tensor | None = None

    @staticmethod
    def _decode(bank, source):
        if not bank.get("compact", False):
            p = bank["packed"]
            if p.dtype not in (torch.float16, torch.bfloat16):
                return source
            values = p[:, :bank["rings"]].float().reshape(p.shape[0], bank["rings"], bank["views"], 2)
            return torch.view_as_complex(values * bank["scale"][:, None, :, None])
        p = bank["packed"]
        values = p.float().reshape(p.shape[0], bank["rings"], bank["views"], 2)
        if p.dtype != torch.float32:
            values = values * bank["scale"][:, None, :, None]
        return torch.view_as_complex(values)

    @property
    def g(self):
        return self._decode(self.cross_bank, self._source_g)

    @property
    def h_even(self):
        return self._decode(self.energy_bank, self._source_h)


@lru_cache(maxsize=16)
def _analysis_matrices(nphi, limit, device):
    # Pack cosine and negative sine for each parity, avoiding half-zero GEMMs.
    m = nphi//2
    phi = torch.arange(m, device=device, dtype=torch.float64)*(2*math.pi/nphi)
    bp = max(8, 1 << ((limit+2)//2-1).bit_length())
    modes = 2*torch.arange(bp, device=device, dtype=torch.float64)
    cross = []
    for parity in (0, 1):
        h = modes+parity
        phase = phi[:, None]*h[None, :]
        valid = h[None, :] <= limit
        cross.append(torch.cat((torch.where(valid, phase.cos(), 0.),
                                torch.where(valid, -phase.sin(), 0.)), -1))
    he = torch.arange(min(2*limit, m)//2+1, device=device, dtype=torch.float64)*2
    energy = phi[:, None]*he[None, :]
    split = []
    for x in (*cross, energy.cos(), -energy.sin()):
        value = x.float()
        high = value.half()
        split.extend((high.contiguous(), (value-high.float()).half().contiguous()))
    return tuple(split)


@torch.no_grad()
def build_brick_csr(frames, coords, dimension, oversample=2, *,
                    brick_size=32, radial_patch=2, angular_patch=16, shards=16):
    """Count/prefix/fill compact patch IDs in half-space Morton brick order.

    Geometry-only index; storage is four bytes per patch plus two small row
    arrays. Shards relieve central-brick atomic contention, preserving spatial
    order. The caller may reuse the index for unchanged frames and polar nodes.
    """
    frames, coords = frames.contiguous(), coords.contiguous()
    r, m = coords.shape[:2]
    nr, na = triton.cdiv(r, radial_patch), triton.cdiv(m, angular_patch)
    side = triton.next_power_of_2(triton.cdiv(dimension, brick_size))
    if side > 1024 or min(brick_size, radial_patch, angular_patch, shards) < 1:
        raise ValueError("invalid brick geometry")
    rows = side**3*shards
    counts = torch.zeros(rows, device=frames.device, dtype=torch.int32)
    ids = torch.empty(len(frames)*nr*na, device=frames.device, dtype=torch.int32)
    args = (frames, coords, counts)
    constants = (len(frames), r, m, dimension, oversample, brick_size,
                 radial_patch, angular_patch, shards, 256)
    launch = (triton.cdiv(ids.numel(), 256),)
    _patch_index_kernel[launch](*args, counts, ids, *constants, False,
                              num_warps=4, enable_fp_fusion=False)
    ends = torch.cumsum(counts, 0, dtype=torch.int32)
    counts.zero_()
    _patch_index_kernel[launch](*args, ends, ids, *constants, True,
                              num_warps=4, enable_fp_fusion=False)
    return dict(ids=ids, ends=ends, radial_patch=radial_patch,
                angular_patch=angular_patch, brick_size=brick_size, shards=shards)


@torch.no_grad()
def interpolate_brick_csr(fine, frames, coords, index, oversample=2,
                          interpolation="cubic"):
    """Evaluate each patch once in CSR order, restoring contiguous ring order."""
    fine, frames, coords = fine.contiguous(), frames.contiguous(), coords.contiguous()
    r, m = coords.shape[:2]
    samples = torch.empty((len(frames), r, m), device=fine.device, dtype=fine.dtype)
    rp, ap = index["radial_patch"], index["angular_patch"]
    block = max(128, triton.next_power_of_2(rp*ap))
    _interpolate_csr_kernel[(triton.cdiv(index["ids"].numel()*rp*ap, block),)](
        torch.view_as_real(fine), frames, coords, index["ids"],
        torch.view_as_real(samples), fine.shape[0], len(frames), r, m,
        oversample, interpolation == "cubic", rp, ap, block,
        num_warps=4, enable_fp_fusion=False)
    return samples


@torch.no_grad()
def analyze_semicircle(samples, grid, cross, energy, errors, base=0):
    """WMMA analysis/synthesis and even energy analysis, without 3D reads."""
    count, r, m = samples.shape
    v, hc, he = cross.shape[-1], cross.shape[0], energy.shape[0]
    c, cl, s, sl, ec, ecl, es, esl = _analysis_matrices(grid.n_phi, grid.bandlimit, str(samples.device))
    band = torch.empty_like(samples)
    # WMMA tiles vary over harmonics/rings, not views. Writing [H,R,V]
    # directly has pathological page/transaction locality at full V. Emit
    # view-major coefficients, then transpose with a coalesced view tile.
    cross_local = torch.empty((count, r, hc), device=samples.device, dtype=torch.complex64)
    energy_local = torch.empty((count, r, he), device=samples.device, dtype=torch.complex64)
    residual = torch.empty((count, r, 2), device=samples.device, dtype=torch.float32)
    am = max(16, triton.next_power_of_2(m))
    bp = max(8, triton.next_power_of_2((hc+1)//2))
    _cross_synthesize_kernel[(triton.cdiv(r, 16), count, 2)](
        torch.view_as_real(samples), torch.view_as_real(band), grid.radial_weights,
        c, cl, s, sl, torch.view_as_real(cross_local), residual,
        v, r, m, hc, base, 16, am, bp, num_warps=8, enable_fp_fusion=False)
    _energy_analyze_kernel[(triton.cdiv(r, 16), count, 2)](
        torch.view_as_real(band), residual, grid.radial_weights, ec, ecl, es, esl,
        torch.view_as_real(energy_local), errors, v, r, m, he, base,
        16, am, max(16, triton.next_power_of_2(he)), num_warps=8, enable_fp_fusion=False)
    for local, output, harmonics in ((cross_local, cross, hc), (energy_local, energy, he)):
        _transpose_bank_kernel[(triton.cdiv(count, 16), triton.cdiv(r*harmonics, 32))](
            torch.view_as_real(local), torch.view_as_real(output), count, v, r,
            harmonics, base, 32, 16, True, num_warps=4)


@torch.no_grad()
def build_polar_template_bank(volume, frames, grid, *, oversample=2,
                              interpolation="cubic", matrix_dtype=None,
                              active_radius=None, active_bandlimit=None,
                              oversampled_volume=None):
    """Build parity-folded cross and even-energy banks for all views.

    CPU/FP64 uses a portable semicircle Torch oracle. GPU complex64 uses
    split-FP16 matrix instructions with FP32 accumulation. ``oversampled_volume``
    must have been prepared from this reference with the same oversampling.
    Active radii select existing radial nodes, not a new Gauss--Legendre rule.
    """
    from .polar_ring_fft import _gather_half, _prepare_static_harmonics
    if interpolation not in ("cubic", "linear"):
        raise ValueError("interpolation must be cubic or linear")
    if isinstance(oversample, bool) or int(oversample) != oversample or oversample < 1:
        raise ValueError("oversample must be a positive integer")
    d = volume.shape[0] if volume.ndim == 3 else 0
    if not volume.is_complex() or volume.shape != (d, d, d//2+1):
        raise ValueError("expected a cubic complex rFFT half-volume")
    if grid.coords.device != volume.device or grid.coords.dtype != volume.real.dtype:
        raise ValueError("grid must share the volume device and real dtype")
    grid = active_polar_grid(grid, active_radius, active_bandlimit)
    if grid.radius >= d/2:
        raise ValueError("grid radius must be below volume Nyquist")
    matrix_dtype = volume.real.dtype if matrix_dtype is None else matrix_dtype
    if matrix_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("unsupported matrix_dtype")
    frames = torch.as_tensor(frames, device=volume.device, dtype=volume.real.dtype).contiguous()
    if frames.ndim != 3 or frames.shape[1:] != (3, 3) or not len(frames) or not bool(torch.isfinite(frames).all()):
        raise ValueError("frames must be finite nonempty [V,3,3]")
    eye = torch.eye(3, device=frames.device, dtype=frames.dtype)
    if not torch.allclose(frames@frames.transpose(-1, -2), eye.expand_as(frames), atol=2e-5, rtol=2e-5) or not bool((torch.linalg.det(frames.detach().cpu())>0).all()):
        raise ValueError("frames must be proper orthogonal rotations")
    if oversampled_volume is None:
        fine = prepare_oversampled_volume(volume, oversample)
    else:
        fine = oversampled_volume
        nd = d*int(oversample)
        if fine.shape != (nd, nd, nd//2+1) or fine.dtype != volume.dtype or fine.device != volume.device:
            raise ValueError("oversampled_volume shape, dtype and device must match")
        if not bool(torch.isfinite(fine).all()):
            raise ValueError("oversampled_volume must be finite")
        fine = fine.contiguous()
    v, r, m, hc = len(frames), grid.n_rings, grid.n_phi//2, grid.bandlimit+1
    he = min(2*grid.bandlimit, m)//2+1
    use_gpu = (triton is not None and volume.is_cuda and volume.dtype == torch.complex64
               and matrix_dtype in (torch.float16, torch.bfloat16, torch.float32))
    if use_gpu:
        coords = grid.coords[:, :m].contiguous()
        g = torch.empty((hc, r, v), device=volume.device, dtype=torch.complex64)
        h = torch.empty((he, r, v), device=volume.device, dtype=torch.complex64)
        errors = torch.empty((v, r), device=volume.device, dtype=torch.float32)
        # Bound samples and incidence memory even on GPUs exposing only 8 GiB.
        for lo in range(0, v, 4096):
            count = min(4096, v-lo)
            f = frames[lo:lo+count]
            index = build_brick_csr(f, coords, fine.shape[0], int(oversample))
            samples = interpolate_brick_csr(fine, f, coords, index,
                                             int(oversample), interpolation)
            analyze_semicircle(samples, grid, g, h, errors, lo)
            del samples, index
        gp = torch.view_as_real(g).reshape(hc, r, 2*v) if matrix_dtype == torch.float32 else torch.empty((hc, r, 2*v), device=volume.device, dtype=matrix_dtype)
        hp = torch.view_as_real(h).reshape(he, r, 2*v) if matrix_dtype == torch.float32 else torch.empty((he, r, 2*v), device=volume.device, dtype=matrix_dtype)
        gs = torch.empty((hc, v), device=volume.device, dtype=torch.float32)
        hs = torch.empty((he, v), device=volume.device, dtype=torch.float32)
        norms = torch.empty(v, device=volume.device, dtype=torch.float32)
        _finish_kernel[(triton.cdiv(v, 16), max(hc, he))](
            torch.view_as_real(g), torch.view_as_real(h), errors, gp, hp, gs, hs, norms,
            v, r, hc, he, matrix_dtype == torch.float32,
            1. if matrix_dtype == torch.bfloat16 else 16384., torch.finfo(matrix_dtype).tiny,
            triton.next_power_of_2(r), 16, True, num_warps=4)
        banks = [dict(packed=p, scale=sc, views=v, rings=r, compact=True)
                 for p, sc in ((gp, gs), (hp, hs))]
        return PolarTemplateBank(*banks, norms, grid, r, True)
    gs, hs, errors = [], [], []
    k = grid.coords[:, :m].reshape(-1, 2)
    modes = torch.fft.fftfreq(grid.n_phi, device=volume.device)*grid.n_phi
    parity = torch.arange(hc, device=volume.device).remainder(2).bool()
    for lo in range(0, v, 64):
        f = frames[lo:lo+64]
        points = f[:, None, :, 0]*k[None, :, 0, None]+f[:, None, :, 1]*k[None, :, 1, None]
        raw = _gather_half(fine, points*oversample, 3, interpolation).reshape(len(f), r, m)
        symmetric = torch.cat((raw, raw.conj()), -1)
        spectrum = torch.fft.fft(symmetric, dim=-1)
        spectrum[..., modes.abs()>grid.bandlimit] = 0
        band = torch.fft.ifft(spectrum, dim=-1)
        gr = torch.fft.rfft(band.real, dim=-1)[..., :hc]
        gi = torch.fft.rfft(band.imag, dim=-1)[..., :hc]
        gs.append(torch.where(parity, gi, gr).permute(2, 1, 0).contiguous())
        hs.append(torch.fft.rfft(band.abs().square(), dim=-1)[..., :2*he:2].permute(2, 1, 0).contiguous())
        errors.append((2*(raw-band[..., :m]).abs().square()*grid.quadrature_weights[:, :m]).sum((-1, -2)).sqrt())
    g, h = torch.cat(gs, -1), torch.cat(hs, -1)
    return PolarTemplateBank(_prepare_static_harmonics(g, matrix_dtype),
        _prepare_static_harmonics(h, matrix_dtype), torch.cat(errors), grid, r, False, g, h)


if triton is not None:
    from .polar_ring_fft import _polar_interp_weight, _polar_modulo

    @triton.jit
    def _morton_bits(x):
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        return (x | (x << 2)) & 0x09249249

    # Counts are runtime strides/bounds. Only power-of-two tensor tile sizes
    # specialize: crossing 32 rings must not compile the whole CSR pipeline.
    @triton.jit(do_not_specialize=['R'])
    def _patch_index_kernel(FR, K, COUNTS, ENDS, IDS, V: tl.constexpr,
                            R, M: tl.constexpr, D: tl.constexpr,
                            OVER: tl.constexpr, BRICK: tl.constexpr,
                            RP: tl.constexpr, AP: tl.constexpr, SHARDS: tl.constexpr,
                            B: tl.constexpr, FILL: tl.constexpr):
        NA: tl.constexpr = triton.cdiv(M, AP)
        NP = tl.cdiv(R, RP)*NA
        p = tl.program_id(0)*B+tl.arange(0, B)
        v = p//NP
        r = tl.minimum((p%NP//NA)*RP+RP//2, R-1)
        a = tl.minimum((p%NA)*AP+AP//2, M-1)
        mask = v<V
        kx = tl.load(K+2*(r*M+a), mask, 0.)
        ky = tl.load(K+2*(r*M+a)+1, mask, 0.)
        x = (tl.load(FR+9*v, mask, 0.)*kx+tl.load(FR+9*v+1, mask, 0.)*ky)*OVER
        y = (tl.load(FR+9*v+3, mask, 0.)*kx+tl.load(FR+9*v+4, mask, 0.)*ky)*OVER
        z = (tl.load(FR+9*v+6, mask, 0.)*kx+tl.load(FR+9*v+7, mask, 0.)*ky)*OVER
        flip = x<0
        ix = (tl.abs(x)/BRICK).to(tl.int32)
        iy = ((tl.where(flip, -y, y)+D/2)/BRICK).to(tl.int32)
        iz = ((tl.where(flip, -z, z)+D/2)/BRICK).to(tl.int32)
        key = (_morton_bits(ix) | (_morton_bits(iy)<<1) | (_morton_bits(iz)<<2))*SHARDS+v%SHARDS
        slot = tl.atomic_add(COUNTS+key, 1, mask, sem="relaxed")
        if FILL:
            start = tl.load(ENDS+key-1, mask&(key>0), 0)
            tl.store(IDS+start+slot, p, mask)

    @triton.jit(do_not_specialize=['R'])
    def _interpolate_csr_kernel(F, FR, K, IDS, OUT, D: tl.constexpr,
                                V: tl.constexpr, R, M: tl.constexpr,
                                OVER: tl.constexpr, CUBIC: tl.constexpr,
                                RP: tl.constexpr, AP: tl.constexpr, B: tl.constexpr):
        NA: tl.constexpr = triton.cdiv(M, AP)
        NP = tl.cdiv(R, RP)*NA
        i = tl.program_id(0)*B+tl.arange(0, B)
        p = tl.load(IDS+i//(RP*AP), i<V*NP*RP*AP, 0)
        v = p//NP
        r = p%NP//NA*RP+i%(RP*AP)//AP
        a = p%NA*AP+i%AP
        mask = (i<V*NP*RP*AP)&(r<R)&(a<M)
        kx = tl.load(K+2*(r*M+a), mask, 0.)
        ky = tl.load(K+2*(r*M+a)+1, mask, 0.)
        x = (tl.load(FR+9*v, mask, 0.)*kx+tl.load(FR+9*v+1, mask, 0.)*ky)*OVER
        y = (tl.load(FR+9*v+3, mask, 0.)*kx+tl.load(FR+9*v+4, mask, 0.)*ky)*OVER
        z = (tl.load(FR+9*v+6, mask, 0.)*kx+tl.load(FR+9*v+7, mask, 0.)*ky)*OVER
        ix, iy, iz = tl.floor(x).to(tl.int32), tl.floor(y).to(tl.int32), tl.floor(z).to(tl.int32)
        tx, ty, tz = x-ix, y-iy, z-iz
        WIDTH: tl.constexpr = 4 if CUBIC else 2
        OFFSET: tl.constexpr = -1 if CUBIC else 0
        re, im = tl.full((B,), 0., tl.float32), tl.full((B,), 0., tl.float32)
        for ex in tl.static_range(WIDTH):
            xx = ix+ex+OFFSET
            flip = _polar_modulo(xx, D)>D//2
            xx = _polar_modulo(tl.where(flip, -xx, xx), D)
            wx = _polar_interp_weight(tx, ex, CUBIC)
            for ey in tl.static_range(WIDTH):
                yy = _polar_modulo(tl.where(flip, -(iy+ey+OFFSET), iy+ey+OFFSET), D)
                wy = _polar_interp_weight(ty, ey, CUBIC)
                for ez in tl.static_range(WIDTH):
                    zz = _polar_modulo(tl.where(flip, -(iz+ez+OFFSET), iz+ez+OFFSET), D)
                    wz = _polar_interp_weight(tz, ez, CUBIC)
                    offset = xx+(D//2+1)*yy+D*(D//2+1)*zz
                    vr = tl.load(F+2*offset, mask, 0.)
                    vi = tl.load(F+2*offset+1, mask, 0.)
                    w = wx*wy*wz
                    re = re+vr*w
                    im = im+tl.where(flip, -vi, vi)*w
        dst = 2*((v*R+r)*M+a)
        tl.store(OUT+dst, re, mask)
        tl.store(OUT+dst+1, im, mask)

    @triton.jit
    def _pad_origin_kernel(X, O, D: tl.constexpr, ND: tl.constexpr, B: tl.constexpr):
        i = tl.program_id(0)*B+tl.arange(0, B)
        x, y, z = i%ND, i//ND%ND, i//(ND*ND)
        x = tl.where(x<(D+1)//2, x, x-ND)
        y = tl.where(y<(D+1)//2, y, y-ND)
        z = tl.where(z<(D+1)//2, z, z-ND)
        valid = (i<ND**3)&(x>=-(D//2))&(y>=-(D//2))&(z>=-(D//2))
        src = ((z+D)%D*D+(y+D)%D)*D+(x+D)%D
        value = tl.load(X+src, valid, other=0)
        tl.store(O+i, value, i<ND**3)

    @triton.jit
    def _dot32(a, BHI, BLO, ROWS: tl.constexpr, COLS: tl.constexpr,
               TRANSPOSE: tl.constexpr, BN: tl.constexpr):
        # Loading 32-column reduction tiles avoids retaining full Fourier
        # matrices and their layout conversions across the fused gather.
        BM: tl.constexpr = a.shape[0]
        AK: tl.constexpr = a.shape[1]
        BK: tl.constexpr = min(32, AK)
        K: tl.constexpr = COLS if TRANSPOSE else ROWS
        N: tl.constexpr = ROWS if TRANSPOSE else COLS
        peak = tl.max(tl.abs(a), 1)
        scale = (peak.to(tl.int32, bitcast=True)&0x7f800000).to(tl.float32, bitcast=True)
        scale = tl.where(peak>0, tl.maximum(scale/16384., 1.1754943508222875e-38), 1.)
        jj = tl.arange(0, BN)
        kk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), tl.float32)
        for block in range(tl.cdiv(K, BK)):
            k = block*BK+kk
            av = tl.gather(a, tl.broadcast_to(k[None, :], (BM, BK)), 1)/scale[:, None]
            av = tl.where(k[None, :]<K, av, 0.)
            if TRANSPOSE:
                offset = jj[None, :]*COLS+k[:, None]
            else:
                offset = k[:, None]*COLS+jj[None, :]
            mask = (k[:, None]<K)&(jj[None, :]<N)
            bh, bl = tl.load(BHI+offset, mask, other=0), tl.load(BLO+offset, mask, other=0)
            ah = av.to(tl.float16)
            al = (av-ah.to(tl.float32)).to(tl.float16)
            acc = tl.dot(ah, bh, acc)
            acc = tl.dot(al, bh, acc)
            acc = tl.dot(ah, bl, acc)
        return acc*scale[:, None]

    @triton.jit
    def _build_kernel(F, FR, K, W, C, CL, S, SL, EC, ECL, ES, ESL, G, E, ERR,
                      D: tl.constexpr, V: tl.constexpr, R: tl.constexpr,
                      M: tl.constexpr, HC: tl.constexpr, HE: tl.constexpr,
                      OVER: tl.constexpr, CUBIC: tl.constexpr,
                      BM: tl.constexpr, AM: tl.constexpr, BP: tl.constexpr, BE: tl.constexpr):
        v = tl.program_id(1)
        rr = tl.program_id(0)*BM+tl.arange(0, BM)
        a = tl.arange(0, AM)
        mask = (rr[:, None]<R)&(a[None, :]<M)
        kx = tl.load(K+2*(rr[:, None]*M+a[None, :]), mask, other=0)
        ky = tl.load(K+2*(rr[:, None]*M+a[None, :])+1, mask, other=0)
        x = (tl.load(FR+9*v)*kx+tl.load(FR+9*v+1)*ky)*OVER
        y = (tl.load(FR+9*v+3)*kx+tl.load(FR+9*v+4)*ky)*OVER
        z = (tl.load(FR+9*v+6)*kx+tl.load(FR+9*v+7)*ky)*OVER
        ix, iy, iz = tl.floor(x).to(tl.int32), tl.floor(y).to(tl.int32), tl.floor(z).to(tl.int32)
        tx, ty, tz = x-ix, y-iy, z-iz
        WIDTH: tl.constexpr = 4 if CUBIC else 2
        OFFSET: tl.constexpr = -1 if CUBIC else 0
        re, im = tl.zeros((BM, AM), tl.float32), tl.zeros((BM, AM), tl.float32)
        for ex in tl.static_range(WIDTH):
            xx = ix+ex+OFFSET
            flip = _polar_modulo(xx, D)>D//2
            xx = _polar_modulo(tl.where(flip, -xx, xx), D)
            wx = _polar_interp_weight(tx, ex, CUBIC)
            for ey in tl.static_range(WIDTH):
                yy = iy+ey+OFFSET
                yy = _polar_modulo(tl.where(flip, -yy, yy), D)
                wy = _polar_interp_weight(ty, ey, CUBIC)
                for ez in tl.static_range(WIDTH):
                    zz = iz+ez+OFFSET
                    zz = _polar_modulo(tl.where(flip, -zz, zz), D)
                    wz = _polar_interp_weight(tz, ez, CUBIC)
                    offset = xx+(D//2+1)*yy+D*(D//2+1)*zz
                    vr, vi = tl.load(F+2*offset, mask, other=0), tl.load(F+2*offset+1, mask, other=0)
                    w = wx*wy*wz
                    re = re+vr*w
                    im = im+tl.where(flip, -vi, vi)*w
        cp = tl.arange(0, 2*BP)
        even_mode, odd_mode = 2*(cp%BP), 2*(cp%BP)+1
        component = cp//BP
        even = 2*_dot32(re, C, CL, M, 2*BP, False, 2*BP)
        dst = 2*((even_mode[None, :]*R+rr[:, None])*V+v)+component[None, :]
        tl.store(G+dst, even, (rr[:, None]<R)&(even_mode[None, :]<HC))
        # Keep the synthesis basis near unit magnitude for the residual split.
        br = _dot32(even*tl.where(cp[None, :]==0, .5, 1.), C, CL, M, 2*BP, True, AM)/M
        odd = 2*_dot32(im, S, SL, M, 2*BP, False, 2*BP)
        dst = 2*((odd_mode[None, :]*R+rr[:, None])*V+v)+component[None, :]
        tl.store(G+dst, odd, (rr[:, None]<R)&(odd_mode[None, :]<HC))
        bi = _dot32(odd, S, SL, M, 2*BP, True, AM)/M
        radial = tl.load(W+rr, rr<R, other=0)
        error = tl.sum(tl.where(a[None, :]<M, (re-br)*(re-br)+(im-bi)*(im-bi), 0.), 1)
        tl.store(ERR+v*R+rr, error*radial*(6.283185307179586/M), rr<R)
        energy = br*br+bi*bi
        eh = tl.arange(0, BE)
        er = 2*_dot32(energy, EC, ECL, M, HE, False, BE)
        ei = 2*_dot32(energy, ES, ESL, M, HE, False, BE)
        edst = 2*((eh[None, :]*R+rr[:, None])*V+v)
        tl.store(E+edst, er, (rr[:, None]<R)&(eh[None, :]<HE))
        tl.store(E+edst+1, ei, (rr[:, None]<R)&(eh[None, :]<HE))

    @triton.jit
    def _dot_full(a, BHI, BLO, ROWS, COLS,
                  TRANSPOSE: tl.constexpr, BN: tl.constexpr):
        K: tl.constexpr = a.shape[1]
        peak = tl.max(tl.abs(a), 1)
        scale = (peak.to(tl.int32, bitcast=True)&0x7f800000).to(tl.float32, bitcast=True)
        scale = tl.where(peak>0, tl.maximum(scale/16384., 1.1754943508222875e-38), 1.)
        value = a/scale[:, None]
        hi = value.to(tl.float16)
        lo = (value-hi.to(tl.float32)).to(tl.float16)
        k, n = tl.arange(0, K), tl.arange(0, BN)
        if TRANSPOSE:
            offset = n[None, :]*COLS+k[:, None]
            mask = (k[:, None]<COLS)&(n[None, :]<ROWS)
        else:
            offset = k[:, None]*COLS+n[None, :]
            mask = (k[:, None]<ROWS)&(n[None, :]<COLS)
        bh = tl.load(BHI+offset, mask, 0.)
        bl = tl.load(BLO+offset, mask, 0.)
        result = tl.dot(hi, bh)
        result = tl.dot(lo, bh, result)
        result = tl.dot(hi, bl, result)
        return result*scale[:, None]

    @triton.jit(do_not_specialize=['R', 'HC'])
    def _cross_synthesize_kernel(RAW, BAND, W, C, CL, S, SL, G, ERR,
                                 V: tl.constexpr, R, M: tl.constexpr,
                                 HC, BASE: tl.constexpr,
                                 BM: tl.constexpr, AM: tl.constexpr, BP: tl.constexpr):
        local_v, parity = tl.program_id(1), tl.program_id(2)
        v = BASE+local_v
        rr = tl.program_id(0)*BM+tl.arange(0, BM)
        a = tl.arange(0, AM)
        mask = (rr[:, None]<R)&(a[None, :]<M)
        src = 2*((local_v*R+rr[:, None])*M+a[None, :])+parity
        raw = tl.load(RAW+src, mask, 0.)
        basis = tl.where(parity == 0, C, S)
        basis_lo = tl.where(parity == 0, CL, SL)
        harmonics = 2*_dot_full(raw, basis, basis_lo, M, 2*BP, False, 2*BP)
        cp = tl.arange(0, 2*BP)
        mode = 2*(cp%BP)+parity
        dst = 2*((local_v*R+rr[:, None])*HC+mode[None, :])+cp[None, :]//BP
        tl.store(G+dst, harmonics, (rr[:, None]<R)&(mode[None, :]<HC))
        factors = tl.where((cp[None, :]==0)&(parity==0), .5, 1.)
        band = _dot_full(harmonics*factors, basis, basis_lo, M, 2*BP, True, AM)/M
        tl.store(BAND+src, band, mask)
        err = tl.sum(tl.where(a[None, :]<M, (raw-band)*(raw-band), 0.), 1)
        tl.store(ERR+2*(local_v*R+rr)+parity, err, rr<R)

    @triton.jit(do_not_specialize=['R', 'HE'])
    def _energy_analyze_kernel(BAND, RESIDUAL, W, EC, ECL, ES, ESL, E, ERR,
                               V: tl.constexpr, R, M: tl.constexpr,
                               HE, BASE: tl.constexpr, BM: tl.constexpr,
                               AM: tl.constexpr, BE: tl.constexpr):
        local_v, component = tl.program_id(1), tl.program_id(2)
        v = BASE+local_v
        rr = tl.program_id(0)*BM+tl.arange(0, BM)
        a = tl.arange(0, AM)
        mask = (rr[:, None]<R)&(a[None, :]<M)
        src = 2*((local_v*R+rr[:, None])*M+a[None, :])
        br = tl.load(BAND+src, mask, 0.)
        bi = tl.load(BAND+src+1, mask, 0.)
        energy = br*br+bi*bi
        eh = tl.arange(0, BE)
        basis = tl.where(component==0, EC, ES)
        basis_lo = tl.where(component==0, ECL, ESL)
        value = 2*_dot_full(energy, basis, basis_lo, M, HE, False, BE)
        dst = 2*((local_v*R+rr[:, None])*HE+eh[None, :])
        tl.store(E+dst+component, value, (rr[:, None]<R)&(eh[None, :]<HE))
        if component == 0:
            error = tl.load(RESIDUAL+2*(local_v*R+rr), rr<R, 0.)
            error += tl.load(RESIDUAL+2*(local_v*R+rr)+1, rr<R, 0.)
            radial = tl.load(W+rr, rr<R, 0.)
            tl.store(ERR+v*R+rr, error*radial*(6.283185307179586/M), rr<R)
    
    @triton.jit(do_not_specialize=['R', 'H'])
    def _transpose_bank_kernel(LOCAL, OUT, COUNT: tl.constexpr, V: tl.constexpr,
                               R, H, BASE: tl.constexpr,
                               BQ: tl.constexpr, BV: tl.constexpr,
                               VIEW_FAST: tl.constexpr = False):
        q = tl.program_id(1 if VIEW_FAST else 0)*BQ+tl.arange(0, BQ)
        v = tl.program_id(0 if VIEW_FAST else 1)*BV+tl.arange(0, BV)
        src = 2*(v[:, None]*(R*H)+q[None, :])
        mask = (v[:, None]<COUNT)&(q[None, :]<R*H)
        re = tl.load(LOCAL+src, mask, 0.)
        im = tl.load(LOCAL+src+1, mask, 0.)
        dst = 2*((q[None, :]%H*R+q[None, :]//H)*V+BASE+v[:, None])
        tl.store(OUT+dst, re, mask)
        tl.store(OUT+dst+1, im, mask)

    @triton.jit(do_not_specialize=['R', 'HC', 'HE'])
    def _finish_kernel(G, E, ERR, GP, EP, GS, ES, NORM,
                       V: tl.constexpr, R, HC, HE,
                       FP32: tl.constexpr, GAIN: tl.constexpr, TINY: tl.constexpr,
                       BR: tl.constexpr, BV: tl.constexpr,
                       VIEW_FAST: tl.constexpr = False):
        h = tl.program_id(1 if VIEW_FAST else 0)
        v = tl.program_id(0 if VIEW_FAST else 1)*BV+tl.arange(0, BV)
        r = tl.arange(0, BR)
        idx = 2*((h*R+r[:, None])*V+v[None, :])
        mask = (r[:, None]<R)&(v[None, :]<V)
        gr, gi = tl.load(G+idx, mask&(h<HC), other=0), tl.load(G+idx+1, mask&(h<HC), other=0)
        er, ei = tl.load(E+idx, mask&(h<HE), other=0), tl.load(E+idx+1, mask&(h<HE), other=0)
        pg, pe = tl.max(tl.maximum(tl.abs(gr), tl.abs(gi)), 0), tl.max(tl.maximum(tl.abs(er), tl.abs(ei)), 0)
        sg = (pg.to(tl.int32, bitcast=True)&0x7f800000).to(tl.float32, bitcast=True)
        se = (pe.to(tl.int32, bitcast=True)&0x7f800000).to(tl.float32, bitcast=True)
        sg = tl.where(pg==0, 1., tl.maximum(sg/GAIN, 1.1754943508222875e-38))
        se = tl.where(pe==0, 1., tl.maximum(se/GAIN, 1.1754943508222875e-38))
        # A zero column has no magnitude to contribute to max_h(scale).
        tl.store(GS+h*V+v, tl.where(pg==0, 1.1754943508222875e-38, sg), (h<HC)&(v<V))
        tl.store(ES+h*V+v, se, (h<HE)&(v<V))
        if not FP32:
            gr, gi, er, ei = gr/sg[None, :], gi/sg[None, :], er/se[None, :], ei/se[None, :]
            tl.store(GP+idx, tl.where(tl.abs(gr)<TINY, 0., gr), mask&(h<HC))
            tl.store(GP+idx+1, tl.where(tl.abs(gi)<TINY, 0., gi), mask&(h<HC))
            tl.store(EP+idx, tl.where(tl.abs(er)<TINY, 0., er), mask&(h<HE))
            tl.store(EP+idx+1, tl.where(tl.abs(ei)<TINY, 0., ei), mask&(h<HE))
        if h == 0:
            err = tl.load(ERR+v[None, :]*R+r[:, None], mask, other=0)
            tl.store(NORM+v, tl.sqrt(tl.sum(err, 0)), v<V)
