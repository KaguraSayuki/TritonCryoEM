"""Compensated half-precision translation for 128-point polar observations.

Equivalent (up to rounding) to a raw shift, real projection, centred 2x pad
and cubic sampling. Only the needed stencil rectangle is synthesized.
"""

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .polar_ring_fft import _polar_interp_weight


# X-axis contraction. Columns index (shift, odd positive fine frequency, real/imag).
# The last +64 endpoint at kx=+D/2 is applied separately in float32.
@triton.jit
def _odd_product(A, SCALE, BH, BL, C, O, M: tl.constexpr, N: tl.constexpr,
                 H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    rem = tl.zeros((BM, BN), tl.float32)
    aa = A + (b * M + m) * 272
    bi = b * 256 * N
    for i in range(256 // BK):
        ki = k + i * BK
        av = tl.load(aa[:, None] + ki[None, :], m[:, None] < M, 0.)
        addr = bi + ki[:, None] * N + n[None, :]
        bh = tl.load(BH + addr, n[None, :] < N, 0.)
        ah = av.to(tl.float16)
        acc = tl.dot(ah, bh, acc)
        # Split off a scaled half-precision residual.
        al = ((av - ah.to(tl.float32)) * 4096.).to(tl.float16)
        bl = tl.load(BL + addr, n[None, :] < N, 0.)
        rem = tl.dot(al, bh, rem)
        rem = tl.dot(ah, bl, rem)
    acc += rem * (1. / 4096.)
    u = tl.load(aa + 256, m < M, 0.)
    v = tl.load(aa + 257, m < M, 0.)
    c = C + b * 4 * N + n
    br = tl.load(c, n < N, 0.)
    bj = tl.load(c + N, n < N, 0.)
    odd = acc + u[:, None] * br[None, :] + v[:, None] * bj[None, :]
    er = tl.load(c + 2 * N, n < N, 0.)
    ej = tl.load(c + 3 * N, n < N, 0.)
    ko = 128 + (n % H) // 2 * 2
    ar = tl.load(aa[:, None] + ko[None, :], m[:, None] < M, 0.)
    aj = tl.load(aa[:, None] + ko[None, :] + 1, m[:, None] < M, 0.)
    even = ar * er[None, :] + aj * ej[None, :]
    sc = tl.load(SCALE + b * M + m, m < M, 1.)
    even *= sc[:, None]
    odd *= sc[:, None]
    # One contiguous vectorized store per (even,odd) complex pair.
    pair = tl.reshape(tl.join(even, odd), (BM, BN // 2, 2, 2))
    both = tl.reshape(tl.permute(pair, (0, 1, 3, 2)), (BM, 2 * BN))
    nv = tl.program_id(1) * (2 * BN) + tl.arange(0, 2 * BN)
    tl.store(O + (b * M + m[:, None]) * (2 * N) + nv[None, :], both,
             (m[:, None] < M) & (nv[None, :] < 2 * N))


@triton.jit
def _assemble(Z, A, S, L: tl.constexpr, R: tl.constexpr):
    # From Z[n,row,y,kx] to row-major A[row,n,y,kx]. No full candidate stack.
    rn = tl.program_id(1)
    r = rn % R
    n = rn // R
    y = tl.program_id(0)
    src = Z + rn * L * 130
    dst = (r * tl.num_programs(1) // R + n) * L + y
    i = tl.arange(0, 256)
    k = i // 2 - 64
    comp = i % 2
    ym = (L - y) % L
    x = tl.load(src + tl.where(k < 0, ym, y) * 130 + tl.abs(k) * 2 + comp)
    x = tl.where((k < 0) & (comp == 1), -x, x)
    zr = tl.load(src + ym * 130)
    zi = tl.load(src + ym * 130 + 1)
    # Hermitian projection averages the zero-frequency column with its conjugate.
    x = tl.where(k == 0, .5 * (x + tl.where(comp == 0, zr, -zi)), x)
    u = tl.load(src + y * 130 + 128)
    v = tl.load(src + y * 130 + 129)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), tl.maximum(tl.abs(u), tl.abs(v)))
    e = tl.minimum(126., 12. - tl.floor(tl.log2(tl.maximum(amax, 1.17549435e-38))))
    mult = tl.exp2(e)
    tl.store(S + dst, tl.exp2(-e))
    x *= mult
    u *= mult
    v *= mult
    tl.store(A + dst * 272 + i, x)
    tl.store(A + dst * 272 + 256, u)
    tl.store(A + dst * 272 + 257, v)


@triton.jit
def _pack_odd(E, K, BH, BL, C, N: tl.constexpr, H: tl.constexpr, BS: tl.constexpr):
    # B rows pack (Re w, Im w) and (-Im w, Re w).
    b = tl.program_id(2)
    n = tl.program_id(0) * BS + tl.arange(0, BS)
    k = tl.program_id(1)
    j = n // H
    col = (n % H) // 2
    base = E + ((b * (N // H) + j) * 129 + k) * 2
    re = tl.load(base, n < N, 0.)
    im = tl.load(base + 1, n < N, 0.)
    pos = K + k * H + 2 * col
    kr = tl.load(pos)
    ki = tl.load(pos + 1)
    u = re * kr - im * ki
    v = re * ki + im * kr
    t = tl.where(n % 2 == 0, u, v).to(tl.float32)
    s = tl.where(n % 2 == 0, -v, u).to(tl.float32)
    if k == 128:
        cp = C + b * N * 4 + n
        tl.store(cp, t, n < N)
        tl.store(cp + N, s, n < N)
        p = E + ((b * (N // H) + j) * 129 + 64 + col) * 2
        er = tl.load(p, n < N, 0.).to(tl.float32)
        ei = tl.load(p + 1, n < N, 0.).to(tl.float32)
        tl.store(cp + 2 * N, tl.where(n % 2 == 0, er, ei), n < N)
        tl.store(cp + 3 * N, tl.where(n % 2 == 0, -ei, er), n < N)
    else:
        off = (b * 256 + 2 * k) * N + n
        ht = t.to(tl.float16)
        hs = s.to(tl.float16)
        tl.store(BL + off, (t - ht.to(tl.float32)) * 4096., n < N)
        tl.store(BL + off + N, (s - hs.to(tl.float32)) * 4096., n < N)
        tl.store(BH + off, t, n < N)
        tl.store(BH + off + N, s, n < N)


@triton.jit
def _polar_ctf(Z, P, W, O, ORDER, row, Q: tl.constexpr, L: tl.constexpr,
               H: tl.constexpr, J: tl.constexpr, M: tl.constexpr, B: tl.constexpr,
               REAL_ANGLES: tl.constexpr = 0):
    # Z[N,L,J,H] contains just the required frequency rectangle for a shift row.
    ids = tl.program_id(0) * B + tl.arange(0, B)
    nq = tl.program_id(1)
    n = nq // J
    j = nq % J
    mask = ids < M
    if REAL_ANGLES:
        # Place opposite samples in adjacent lanes without assuming equal
        # weights, Hermitian samples, or exactly antipodal FP32 coordinates.
        half = REAL_ANGLES // 2
        ids = (ids // REAL_ANGLES) * REAL_ANGLES + (ids // 2) % half + (ids % 2) * half
    x = tl.load(P + ids * 2, mask, 0.)
    y = tl.load(P + ids * 2 + 1, mask, 0.)
    ix = tl.floor(x).to(tl.int32)
    iy = tl.floor(y).to(tl.int32)
    tx = x - ix
    ty = y - iy
    re = tl.full((B,), 0., tl.float32)
    im = tl.full((B,), 0., tl.float32)
    for ex in tl.static_range(4):
        dx = ix + ex - 1
        flip = dx < 0
        xx = tl.abs(dx)
        wx = _polar_interp_weight(tx, ex, True)
        for ey in tl.static_range(4):
            dy = iy + ey - 1
            yy = tl.where(flip, -dy, dy) + H
            wt = wx * _polar_interp_weight(ty, ey, True)
            loc = (((n * L + yy) * J + j) * H + xx) * 2
            valid = mask & (xx < H) & (yy >= 0) & (yy < L)
            vr = tl.load(Z + loc, valid, 0.)
            vi = tl.load(Z + loc + 1, valid, 0.)
            re += wt * vr
            im += wt * tl.where(flip, -vi, vi)
    a = tl.load(W + n * M + ids, mask, 0.)
    dest = nq
    if Q != J:
        dest = n * Q + tl.load(ORDER + row * J + j)
    if REAL_ANGLES:
        # DFT([u+v, u-v]) picks 2*u at even frequencies and 2*v at odd
        # frequencies, with the same twiddles as the full complex transform.
        r0, r1 = tl.split(tl.reshape(a * re, (B // 2, 2)))
        i0, i1 = tl.split(tl.reshape(a * im, (B // 2, 2)))
        u, v = .5 * (r0 + r1), .5 * (i0 - i1)
        packed = tl.reshape(tl.join(u + v, u - v), (B,))
        tl.store(O + dest * M + ids, packed, mask)
    else:
        tl.store(O + 2 * (dest * M + ids), a * re, mask)
        tl.store(O + 2 * (dest * M + ids) + 1, a * im, mask)


@lru_cache(maxsize=6)
def _geometry(h, dev):
    # Cache geometry only. K has no observations or shift-dependent terms.
    fy = torch.fft.fftfreq(128, device=dev, dtype=torch.float64) * 128
    fx = torch.arange(-64, 65, device=dev, dtype=torch.float64)

    def K(nodes, k):
        r = torch.arange(-64, 64, device=dev, dtype=torch.float64)
        a = torch.exp(-1j * (math.pi / 128) * nodes.double()[:, None] * r)
        b = torch.exp(2j * (math.pi / 128) * r[:, None] * k) / 128
        return a @ b

    # Use all vertical nodes and odd horizontal nodes, with half-weight endpoints.
    uy = K(torch.arange(-h, h, device=dev), fy)
    vx = K(torch.arange(1, h, 2, device=dev), fx).T.contiguous()
    vx[[0, -1]] *= .5
    return fy, fx, uy, vx


def _plan_axes(g, sy, sx, h):
    fy, fx, uy, vx = _geometry(h, sx.device)
    ey = torch.exp(2j * (math.pi / 128) * sy.double()[..., None] * fy)
    u = (ey[..., None, :] * uy).to(torch.complex64)
    ex = torch.exp(2j * (math.pi / 128) * sx.double()[..., None] * fx).contiguous()
    width = sx.size(-1) * h
    batch = sx.shape[:-1]
    bh = sx.new_empty((*batch, 256, width), dtype=torch.float16)
    bl = torch.empty_like(bh)
    c = sx.new_empty((*batch, 4, width), dtype=torch.float32)
    _pack_odd[(triton.cdiv(width, 128), 129, math.prod(batch))](
        torch.view_as_real(ex), torch.view_as_real(vx), bh, bl, c,
        width, h, 128, num_warps=2,
    )
    return u, (bh, bl, c, h), (g.coords * 2).contiguous()


def _product(ss):
    """Exact row-major product or one common permutation of a small stencil."""
    q = ss.size(-2)
    side = math.isqrt(q)
    if side * side != q:
        return None
    if ss.ndim == 3 and torch.equal(ss, ss[:1].expand_as(ss)):
        ss = ss[0]

    def axes(shifts):
        grid = shifts.unflatten(-2, (side, side))
        sy, sx = grid[..., :, 0, 0], grid[..., 0, :, 1]
        if torch.equal(
            grid[..., 0], sy[..., None].expand_as(grid[..., 0])
        ) and torch.equal(
            grid[..., 1], sx[..., None, :].expand_as(grid[..., 1])
        ):
            return sy, sx

    direct = axes(ss)
    if direct is not None:
        return (*direct, None)
    if q > 81:
        return None
    first = ss if ss.ndim == 2 else ss[0]
    ix = first[:, 1].argsort()
    order = ix[torch.argsort(first[ix, 0], stable=True)]
    pair = axes(ss.index_select(-2, order))
    if pair is not None:
        return (*pair, order.int().contiguous())
    return None


def _adaptive_product(ss):
    """Recover the two products of class2d.adaptive_shift_grid, or decline.

    The coarse topk order and omitted slots can differ for every particle.
    Validate a lossless, injective mapping before scatter-packing any output.
    """
    if ss.ndim != 3 or ss.shape[1:] != (280 + 81, 2):
        return None
    coarse, fine = ss.split((280, 81), dim=1)
    local = _product(fine)
    if local is None or local[2] is not None:
        return None
    # Removing a 3x3 block cannot remove both ends of the global extent.
    step = coarse.abs().amax((1, 2), keepdim=True) / 8
    offsets = (coarse / step).round().clamp(-8, 8)
    if not torch.equal(offsets * step, coarse):
        return None
    iy, ix = (offsets.long() + 8).unbind(-1)
    src = iy * 17 + ix
    dst = torch.arange(280, device=ss.device, dtype=torch.int32).expand_as(src)
    inverse = dst.new_full((len(ss), 289), -1).scatter_(1, src, dst)
    if not torch.equal(inverse.gather(1, src), dst):
        return None
    # One destination vector per streamed y row, indexed by (particle, x).
    rows = inverse.view(-1, 17, 17).transpose(0, 1).contiguous()
    axis = step[:, 0] * torch.arange(-8, 9, device=ss.device, dtype=ss.dtype)
    return [(axis, axis, None, rows, 280), (*local, None, 81)]


def _stream(raw, a, g, h, sy, sx, order, *, real_fft=False):
    u, (bh, bl, c, _), coords = _plan_axes(g, sy, sx, h)
    n = len(raw)
    nr, l, _ = u.shape[-3:]
    z = (u.flatten(-3, -2) @ raw).contiguous()
    rows = raw.real.new_empty((nr, n, l, 272))
    scales = raw.real.new_empty((nr, n, l))
    _assemble[(l, n * nr)](
        torch.view_as_real(z), rows, scales, l, nr, num_warps=2,
    )
    del z, u
    j, m = sx.size(-1), coords.numel() // 2
    q = j if order is None else nr * j
    prototype = raw.real if real_fft else raw
    if order is not None:
        rings = prototype.new_empty((n, q, *coords.shape[:-1]))
    for i, row in enumerate(rows.unbind(0)):
        if sx.ndim == 1:
            row = row.flatten(0, 1)
        batch = n if sx.ndim == 2 else 1
        size, width = row.size(-2), bh.size(-1)
        z = row.new_empty((*row.shape[:-1], 2 * width))
        _odd_product[(triton.cdiv(size, 64), triton.cdiv(width, 64), batch)](
            row, scales[i], bh, bl, c, z, size, width, h, 64, 64, 32,
            num_warps=4, num_stages=2,
        )
        if order is None:
            rings = prototype.new_empty((n, j, *coords.shape[:-1]))
        _polar_ctf[(triton.cdiv(m, 128), n * j)](
            z, coords, a, rings if real_fft else torch.view_as_real(rings),
            order, i, q, l, h, j, m, 128,
            REAL_ANGLES=g.n_phi if real_fft else 0,
            num_warps=4, enable_fp_fusion=False,
        )
        del z
        if order is None:
            yield rings
            del rings
    if order is not None:
        del row, rows, scales, bh, bl
        yield rings


def _stencil_products(ss, count):
    """Check the shared Cartesian ordering once across all translated stencils."""
    width = ss.size(-2) // count
    product = _product(ss.reshape(-1, width, 2))
    if product is None or product[0].ndim == 1:
        # Mixed permutations need independent validation in prepare_shifted_cross.
        return [product] * count
    sy, sx, order = product
    return list(zip(sy.unflatten(0, (*ss.shape[:-2], count)).unbind(-2),
                    sx.unflatten(0, (*ss.shape[:-2], count)).unbind(-2), [order] * count))


def prepare_shifted_cross(raw, a, g, ss, chunk, *, tiled=True, real_fft=False, _axes=None):
    """Return the same Q tiles as prepare_observations, or [] to use Cartesian.

    real_fft requests parity projection during interpolation on the tiled
    path. The non-tiled packer still consumes the full complex transform.
    """
    from .polar_ring_fft import _polar_fold_pack_kernel
    from ._polar_shift_wmma_v2 import _fold_tiles

    if g.box_size != 128 or raw.shape[1:] != (128, 65):
        return []
    n, q = len(raw), ss.size(-2)
    r, angles, nh = g.n_rings, g.n_phi, g.bandlimit + 1
    chunk = min(chunk, q)
    use_tiles = tiled and 16 <= nh <= 128 and r <= 128
    real_fft = real_fft and use_tiles
    product = _product(ss) if _axes is None else _axes
    if product is not None:
        plans = [(*product, None, q)]
    else:
        plans = _adaptive_product(ss) if use_tiles else None
        if plans is None:
            return []
    side = max(plan[1].size(-1) for plan in plans)
    width = q if product is not None and product[2] is not None else side
    h = 8 * ((math.floor(2 * g.radius) + 3 + 7) // 8)
    # Bound scratch space, packed indexing and the entire cubic footprint.
    if (
        n * side * 2 * h > 512 * 1024
        or n * width * r * angles > 32 * 1024**2
        or nh * n * q * 2 * r >= 2**31
        or width > 2 * chunk
        or not bool((g.coords.abs().amax() * 2 < h - 2))
    ):
        return []
    packed = raw.real.new_empty((nh * n * q, 2 * r), dtype=torch.float16)
    scale = raw.real.new_empty((nh * n * q,))
    start = 0
    for sy, sx, order, destinations, count in plans:
        width = sx.size(-1) if order is None else count
        stream = _stream(raw, a, g, h, sy, sx, order, real_fft=real_fft)
        for i, rings in enumerate(stream):
            fft = torch.fft.rfft(rings, dim=-1) if real_fft else torch.fft.fft(rings, dim=-1)
            args = (torch.view_as_real(fft.contiguous()), g.radial_weights,
                    packed, scale, n * width, r, angles)
            offset = start + i * width
            if use_tiles:
                _fold_tiles[(triton.cdiv(nh, 16), n * width)](
                    *args, offset, width, q, chunk, nh,
                    triton.next_power_of_2(r), 16,
                    None if destinations is None else destinations[i],
                    REAL_FFT=real_fft, num_warps=4,
                )
            else:
                _polar_fold_pack_kernel[(nh * n * width,)](
                    *args, torch.finfo(torch.float16).tiny, 16384., triton.next_power_of_2(r),
                    offset, width, q, chunk, nh,
                )
            del args, rings, fft
        start += count
    assert start == q
    tiles = []
    for lo in range(0, q, chunk):
        hi = min(lo + chunk, q)
        sl = slice(nh * n * lo, nh * n * hi)
        size = n * (hi - lo)
        tiles.append((
            lo, hi,
            dict(
                packed=packed[sl].view(nh, size, 2 * r),
                scale=scale[sl].view(nh, size),
                shape=(nh, size, r),
            ),
        ))
    return tiles
