"""Deterministic top-16 for the gfx1201 FP16 polar scorer, H=64, A=256.

Rank rows by their best score, using (shift, view) order for ties. Every
excluded row has 16 distinct predecessors, so only 16 rows need a second
synthesis. All 256 angles still enter each log-partition in the first pass.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _mirror_dot(val, scale, F):
    # For a normal power of two 2**e, reciprocal exponent bits are
    # 254 - (127+e). The scale floor keeps its reciprocal finite.
    inv = (0x7f000000 - scale.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    bm: tl.constexpr = val.shape[0]
    pair = tl.reshape(val * inv[:, None], (bm, 2, 64))
    re, im = tl.split(tl.permute(pair, (0, 2, 1)))
    re, im = re.to(tl.float16), im.to(tl.float16)
    j = tl.arange(0, 64)
    a = tl.arange(0, 128)
    p = tl.arange(0, 16)
    cosine = tl.load(F + j[:, None]*256 + a[None, :])
    endpoint = tl.load(F + j[:, None]*256 + (128 + p[None, :]))
    sine0 = tl.load(F + (64 + j[:, None])*256 + a[None, :])
    sine1 = tl.load(F + (64 + j[:, None])*256 + (128 + a[None, :]))
    # Angles a and 256-a have identical FP16 cosine columns. For pi,
    # use its own first column of a 16-wide WMMA tile, never the DC angle.
    prefix = tl.dot(re, cosine)
    at_pi = tl.max(tl.where(p[None, :] == 0, tl.dot(re, endpoint), -float('inf')), 1)
    reflected = tl.gather(prefix, tl.broadcast_to(((128-a) % 128)[None, :], (bm, 128)), axis=1)
    other = tl.where(a[None, :] == 0, at_pi[:, None], reflected)
    # Continue each FP32 accumulator in the original harmonic order.
    left = tl.dot(im, sine0, prefix)
    right = tl.dot(im, sine1, other)
    return tl.reshape(tl.permute(tl.join(left, right), (0, 2, 1)), (bm, 256))


@triton.jit
def _join_columns(left, right):
    return tl.reshape(tl.permute(tl.join(left, right), (0, 2, 1)),
                      (left.shape[0], 2 * left.shape[1]))


@triton.jit
def _quadrant_dot(val, scale, F):
    # Split Re[0..63] and Im[1..63, pad] by harmonic parity. Keep the
    # original single power-of-two scale and FP16 basis for all four dots.
    bm: tl.constexpr = val.shape[0]
    if scale is None:
        pair = tl.reshape(val, (bm, 2, 64))
    else:
        pair = tl.reshape((val / scale[:, None]).to(tl.float16), (bm, 2, 64))
    re, im = tl.split(tl.permute(pair, (0, 2, 1)))
    re0, re1 = tl.split(tl.reshape(re, (bm, 32, 2)))
    im1, im0 = tl.split(tl.reshape(im, (bm, 32, 2)))
    h = tl.arange(0, 32)
    a = tl.arange(0, 64)
    even = (2 * h[:, None]) * 256
    c0 = tl.load(F + even + a[None, :])
    c1 = tl.load(F + even + 256 + a[None, :])
    s0 = tl.load(F + even + 65 * 256 + a[None, :])
    # Odd sines vanish at zero, so slot zero can hold the pi/2 column.
    s1 = tl.load(F + even + 64 * 256 + tl.where(a == 0, 64, a)[None, :])
    A = tl.dot(re0, c0)
    B = tl.dot(re1, c1)
    C = tl.dot(im0, s0)
    D = tl.dot(im1, s1)
    axis = tl.load(F + (2*h)*256 + 64)
    at90 = tl.sum(re0.to(tl.float32) * axis[None, :].to(tl.float32), 1)
    # For 1..63 reflect j to 64-j in quadrants II and IV. At j=0,
    # angles 0/pi use A +/- B and pi/2,3pi/2 use at90 +/- D.
    forward = A + C
    odd = B + tl.where(a[None, :] == 0, 0., D)
    back = tl.where(a[None, :] == 0, at90[:, None], A - C)
    rev_odd = tl.where(a[None, :] == 0, -D, B - D)
    index = tl.broadcast_to(((64 - a) % 64)[None, :], (bm, 64))
    q1 = tl.gather(back - rev_odd, index, axis=1)
    q3 = tl.gather(back + rev_odd, index, axis=1)
    return _join_columns(_join_columns(forward + odd, q1),
                         _join_columns(forward - odd, q3))


@triton.jit
def _synthesize(C, E, F, P, n, rows, QLO, Q: tl.constexpr, V: tl.constexpr,
                SN: tl.constexpr, SH: tl.constexpr, TEMP: tl.constexpr,
                PRIOR: tl.constexpr, PN: tl.constexpr, PQ: tl.constexpr,
                MIRROR: tl.constexpr = False, QUADRANT: tl.constexpr = False,
                RA=None, RB=None, SHIFT_CONTIGUOUS: tl.constexpr = False):
    # Read the radial GEMM's [H, N*Q, V] output without materializing a
    # transpose. Preserve the old K order Re[0:64], Im[1:64], zero.
    a = tl.arange(0, 256)
    i = tl.arange(0, 128)
    h = tl.where(i < 64, i, i - 63)
    if SHIFT_CONTIGUOUS:
        # A Phase 1 workgroup consumes adjacent shifts at one fixed view.
        m: tl.constexpr = SH // V
        cols = 2*(rows[:, None]%V + h[None, :]*V) + (i[None, :] >= 64).to(tl.int32)
        k = cols*m + n*Q + rows[:, None]//V
    else:
        k = 2 * (n*SN + rows[:, None] + h[None, :]*SH) + (i[None, :] >= 64).to(tl.int32)
    val = tl.load(C+k, i[None, :] < 127, other=0.)
    if C.dtype.element_ty != tl.float32:
        tl.static_assert(QUADRANT)
        scaled = _quadrant_dot(val, None, F)
        if RA is not None:
            factor = tl.load(RA + n*Q + rows//V) * tl.load(RB + rows%V)
            scaled *= factor[:, None]
    else:
        peak = tl.max(tl.abs(val), 1)
        scale = (peak.to(tl.int32, bitcast=True) & 0x7f800000).to(tl.float32, bitcast=True)
        scale = tl.where(peak == 0, 1., tl.maximum(scale/16384., 1.1754943508222875e-38))
        if QUADRANT:
            scaled = _quadrant_dot(val, scale, F) * scale[:, None]
        elif MIRROR:
            scaled = _mirror_dot(val, scale, F) * scale[:, None]
        else:
            hi = (val / scale[:, None]).to(tl.float16)
            basis = tl.load(F + i[:, None]*256 + a[None, :])
            cross = tl.dot(hi, basis) * scale[:, None] * (6.283185307179586 / (256*256))
    if QUADRANT:
        half = tl.load(E + (n*V + rows[:, None] % V)*128 + tl.arange(0, 128)[None, :])
        energy = _join_columns(half, half)
    else:
        energy = tl.load(E + (n*V + rows[:, None] % V)*256 + a[None, :])
    if MIRROR or QUADRANT:
        # Match the fused baseline's rounding, including at near ties.
        score = tl.fma(scaled, 6.283185307179586 / (256*256), -.5*energy) / TEMP
    else:
        score = (cross - .5*energy) / TEMP
    if PRIOR:
        score += tl.load(P + n*PN + (QLO + rows//V)*PQ)[:, None]
    return score


@triton.jit
def _row_stats(C, E, F, P, S, I, Z, QLO, Q: tl.constexpr, V: tl.constexpr,
               W: tl.constexpr, SN: tl.constexpr, SH: tl.constexpr,
               TEMP: tl.constexpr, PRIOR: tl.constexpr, PN: tl.constexpr,
                PQ: tl.constexpr, BM: tl.constexpr, MIRROR: tl.constexpr = False,
                QUADRANT: tl.constexpr = False, RA=None, RB=None):
    n = tl.program_id(1)
    rows = tl.program_id(0)*BM + tl.arange(0, BM)
    score = _synthesize(C, E, F, P, n, rows, QLO, Q, V, SN, SH, TEMP, PRIOR, PN, PQ,
                        MIRROR, QUADRANT, RA, RB)
    maximum = tl.max(score, 1)
    mass = tl.sum(tl.exp(score - maximum[:, None]), 1)
    # Physical views V are grouped into V/W logical chunks. Keep exactly
    # the original reduction tree for each W-view chunk.
    local = (rows//V)*W + rows%W
    offset = n*Q*V + (rows%V//W)*Q*W + local
    tl.store(Z + offset, maximum + tl.log(mass))
    tl.store(S + offset, maximum)
    if not QUADRANT:
        tl.store(I + offset, local)


@triton.jit
def _replay(C, E, F, P, R, S, I, QLO, VLO, FULLV: tl.constexpr, Q: tl.constexpr,
            V: tl.constexpr, W: tl.constexpr, SN: tl.constexpr, SH: tl.constexpr,
            TEMP: tl.constexpr, PRIOR: tl.constexpr, PN: tl.constexpr, PQ: tl.constexpr,
            QUADRANT: tl.constexpr = False, RA=None, RB=None):
    ng = tl.program_id(0)
    n, group = ng//(V//W), ng%(V//W)
    j = tl.arange(0, 16)
    local = tl.load(R + ng*16 + j)
    q, v = local//W, group*W + local%W
    score = _synthesize(C, E, F, P, n, q*V+v, QLO, Q, V, SN, SH, TEMP, PRIOR, PN, PQ,
                        False, QUADRANT, RA, RB)
    tl.store(S + (ng*16+j[:, None])*256 + tl.arange(0, 256)[None, :], score)
    tl.store(I + ng*16 + j, ((QLO+q)*FULLV+VLO+v)*256)


@triton.jit
def _physical_rows(S, I, R, V: tl.constexpr, W: tl.constexpr):
    # The LSE tree still has V/W leaves. Merge just the winning row sets,
    # with ties ordered by (shift, physical view), not logical chunk.
    n = tl.program_id(0)
    j = tl.arange(0, (V // W) * 16)
    offset = n * ((V // W) * 16) + j
    scores = tl.load(S + offset)
    local = tl.load(I + offset)
    ids = (local // W) * V + (j // 16) * W + local % W
    for k in range(16):
        best = tl.max(scores, 0)
        index = tl.min(tl.where(scores == best, ids, 0x7fffffff), 0)
        tl.store(R + n*16 + k, index)
        scores = tl.where(ids == index, -float('inf'), scores)
    # Only the first leaf will receive the selected angles. The others
    # contribute their original LSE and no duplicate Top-16 candidates.
    tl.store(S + offset, -float('inf'), j >= 16)
    tl.store(I + offset, 0x7fffffff, j >= 16)


@triton.jit
def _angle_top16(S, I, OS, OI, STRIDE: tl.constexpr = 1):
    ng = tl.program_id(0)
    j = tl.arange(0, 4096)
    score = tl.load(S + ng*4096 + j)
    ids = tl.load(I + ng*16 + j//256) + j%256
    for k in range(16):
        best = tl.max(score, 0)
        index = tl.min(tl.where(score == best, ids, 0x7fffffff), 0)
        tl.store(OS + ng*STRIDE*16 + k, best)
        tl.store(OI + ng*STRIDE*16 + k, index)
        score = tl.where(ids == index, -float('inf'), score)


def row_summary(coeff, energy, basis, temperature, qlo, vlo, fullv, logical_views,
                prior, row_lse, events, mirror=False, quadrant=False, ra=None, rb=None):
    from .polar_ring_fft import _polar_split_reduce_kernel, _polar_summary_reduce_kernel

    n, q, v, _ = coeff.shape[:4]
    w = logical_views
    groups = v // w
    ng = n * groups
    rows = q * w
    device = coeff.device
    c = torch.view_as_real(coeff) if coeff.is_complex() else coeff
    assert c.shape[-1] == 2 and c.stride(2) == 2 and c.stride(1) == 2*v
    p = energy if prior is None else prior
    pn, pq = (0, 0) if prior is None else prior.stride()
    config = (q, v, w, c.stride(0)//2, c.stride(3)//2, float(temperature),
              prior is not None, pn, pq)
    s = torch.empty((ng, rows), device=device, dtype=torch.float32)
    ids = None if quadrant else torch.empty_like(s, dtype=torch.int32)
    z = torch.empty_like(s)
    if events is not None:
        start, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start.record()
    bm = 64 if mirror or quadrant else 32
    _row_stats[(q*v//bm, n)](c, energy, basis, p, s, ids, z, qlo, *config, bm, mirror, quadrant,
                             ra, rb, num_warps=8, num_stages=1)
    if events is not None:
        mid.record()
    if row_lse is not None:
        # The destination can be a strided slice of the full [N,Q,V] buffer.
        row_lse.unflatten(2, (groups, w)).copy_(z.view(n, groups, q, w).transpose(1, 2))
    splits = min(32, max(8, triton.next_power_of_2(triton.cdiv(rows, 128))))
    chunk = min(64, triton.next_power_of_2(triton.cdiv(rows, splits)))
    ps = torch.empty((ng, splits, 16), device=device, dtype=torch.float32)
    pi = torch.empty_like(ps, dtype=torch.int32)
    pz = torch.empty((ng, splits), device=device, dtype=torch.float32)
    _polar_split_reduce_kernel[(ng, splits)](
        s, ids, z, ps, pi, pz, rows, 1, 16, splits, chunk,
        triton.next_power_of_2(chunk+16), 16, num_warps=4)
    top = torch.empty((n, groups, 16), device=device, dtype=torch.float32)
    indices = torch.empty_like(top, dtype=torch.int32)
    lse = torch.empty((n, groups), device=device, dtype=torch.float32)
    _polar_summary_reduce_kernel[(ng,)](
        ps, pi, pz, top, indices, lse, splits*16, splits, 16, splits*16, splits, num_warps=4)
    stride = groups if quadrant else 1
    winners = indices
    if stride > 1:
        winners = torch.empty((n, 16), device=device, dtype=torch.int32)
        _physical_rows[(n,)](top, indices, winners, v, w, num_warps=4)
        config = (q, v, v, *config[3:])
    count = ng // stride
    samples = torch.empty((count, 16, 256), device=device, dtype=torch.float32)
    bases = torch.empty_like(winners)
    _replay[(count,)](c, energy, basis, p, winners, samples, bases, qlo, vlo, fullv,
                      *config, quadrant, ra, rb, num_warps=4, num_stages=1)
    _angle_top16[(count,)](samples, bases, top, indices, stride, num_warps=4)
    if events is not None:
        end.record()
        events.extend([("dft_stage1_ms", start, mid), ("flash_reduce_stage2_ms", mid, end)])
    return top, indices, lse
