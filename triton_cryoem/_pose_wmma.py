"""WMMA screens V2 poses. Retained scores are direct FP32 residuals."""
import torch
import triton
import triton.language as tl

from ._kernels_impl import _estep_scores_v2, _shift_phase_v2, libdevice


@triton.jit
def _valid_ctf(T, Coeff, Out, N: tl.constexpr, D: tl.constexpr, BN: tl.constexpr):
    # Same guard as _check_values_once, including the computed phase envelope.
    n = tl.arange(0, BN)
    a = T + n * 9
    c = Coeff + n * 8
    valid = tl.full((BN,), 1, tl.int1)
    for j in tl.static_range(9):
        x = tl.load(a + j, n < N, 1.)
        valid = valid & (tl.abs(x) < float("inf"))
        if j == 3 or j == 6:
            valid = valid & (x > 0.)
        if j == 4 or j == 5 or j == 7:
            valid = valid & (x >= 0.)
        if j == 5:
            valid = valid & (x <= 1.)
    for j in tl.static_range(8):
        valid = valid & (tl.abs(tl.load(c + j, n < N, 0.)) < float("inf"))
    u: tl.constexpr = float((D // 2 - 1) * (D // 2 - 1))
    astig = (tl.abs(tl.load(c, n < N, 0.)) + tl.abs(tl.load(c + 1, n < N, 0.))
             + tl.abs(tl.load(c + 2, n < N, 0.)))
    bound = astig * u + tl.abs(tl.load(c + 3, n < N, 0.)) * (u * u)
    bound += tl.abs(tl.load(c + 5, n < N, 0.))
    tl.store(Out, tl.min((valid & (bound < float("inf"))).to(tl.int32), 0))


@triton.jit
def _align(F, S, Flat, KX, KY, Out, D: tl.constexpr, Q: tl.constexpr,
           K: tl.constexpr, KP: tl.constexpr, BK: tl.constexpr):
    i = tl.program_id(1)
    k = tl.program_id(0) * BK + tl.arange(0, BK)
    x = tl.load(KX + k, k < K, 0)
    y = tl.load(KY + k, k < K, 0)
    active = tl.load(Flat + k, k < K, 0) != 0
    a = F + i // Q * 3 * KP + k
    pr = tl.load(a, active, 0.)
    pi = tl.load(a + KP, active, 0.)
    c = tl.load(a + 2 * KP, active, 0.)
    phase = _shift_phase_v2(x, y, tl.load(S + i * 2), tl.load(S + i * 2 + 1), D)
    cos, sin = libdevice.cos(phase), libdevice.sin(phase)
    dst = Out + i * 3 * KP + k
    tl.store(dst, pr * cos - pi * sin, k < KP)
    tl.store(dst + KP, pi * cos + pr * sin, k < KP)
    tl.store(dst + 2 * KP, c, k < KP)


@triton.jit
def _compact(Lower, Upper, Ids, Count, Q: tl.constexpr, M: tl.constexpr,
             B: tl.constexpr, BQ: tl.constexpr, BM: tl.constexpr):
    # Every shift tile uses the same global threshold over distinct rotations.
    n = tl.program_id(0)
    m = tl.arange(0, BM)
    q = tl.program_id(1) * BQ + tl.arange(0, BQ)
    idx = (n * Q + q[:, None]) * M + m[None, :]
    live = (m[None, :] < M) & (q[:, None] < Q)
    v = tl.load(Upper + n * M + m, m < M, float("inf"))
    for _ in tl.static_range(B - 1):
        j = tl.argmin(v, 0)
        v = tl.where(m == j, float("inf"), v)
    keep = live & (tl.load(Lower + idx, live, float("inf")) <= tl.min(v, 0))
    mask = tl.reshape(keep.to(tl.int32), (BQ * BM,))
    offset = tl.atomic_add(Count, tl.sum(mask, 0))
    dst = offset + tl.cumsum(mask, 0) - 1
    tl.store(Ids + dst, tl.reshape(idx, (BQ * BM,)), mask != 0)


@triton.jit
def _residual(F, P, Ids, Out, M: tl.constexpr, KP: tl.constexpr, BK: tl.constexpr):
    h = tl.load(Ids + tl.program_id(0))
    i, m = h // M, h % M
    total = tl.zeros((BK,), tl.float32)
    for j in range(tl.cdiv(KP, BK)):
        k = j * BK + tl.arange(0, BK)
        a = F + i * 3 * KP + k
        b = P + m * 2 * KP + k
        c = tl.load(a + 2 * KP, k < KP, 0.)
        dr = c * tl.load(b, k < KP, 0.) - tl.load(a, k < KP, 0.)
        di = c * tl.load(b + KP, k < KP, 0.) - tl.load(a + KP, k < KP, 0.)
        total += (dr * dr + di * di) * 2.
    tl.store(Out + h, tl.sum(total, 0))


@triton.jit
def _row_scale(peak):
    power = (peak.to(tl.int32, bitcast=True) & 0x7f800000).to(tl.float32, bitcast=True)
    return tl.where(peak == 0., 1., tl.maximum(power / 16384., 1.17549435e-38))


@triton.jit
def _quantize(x, scale):
    half = (x / scale).to(tl.float16)
    return tl.where(tl.abs(half) < 6.103515625e-5, 0., half)


@triton.jit
def _features(F, Flat, A, B, Stats, Q: tl.constexpr, K: tl.constexpr,
              KP: tl.constexpr, BK: tl.constexpr, PARTICLES: tl.constexpr):
    # Cross rows have two real planes. Energy needs only one row per particle.
    i = tl.program_id(0)
    k = tl.arange(0, BK)
    live = tl.load(Flat + k, k < K, 0) != 0
    width: tl.constexpr = 3 if PARTICLES else 2
    src = F + i * width * KP + k
    x = tl.load(src, live, 0.)
    y = tl.load(src + KP, live, 0.)
    square = x * x + y * y
    if PARTICLES:
        c = tl.load(src + 2 * KP, live, 0.)
        u, v, b = c * x, c * y, c * c
        tl.store(Stats + i * 5 + 4, tl.sum(square, 0))
    else:
        u, v, b = x, y, square
    peak = tl.max(tl.maximum(tl.abs(u), tl.abs(v)), 0)
    sa = _row_scale(peak)
    tl.store(A + i * 2 * KP + k, _quantize(u, sa), k < KP)
    tl.store(A + i * 2 * KP + KP + k, _quantize(v, sa), k < KP)
    tl.store(Stats + i * 5, sa)
    an = tl.sqrt(tl.sum(u * u + v * v, 0))
    tl.store(Stats + i * 5 + 1, an)
    if i % Q == 0:
        sb = _row_scale(tl.max(b, 0))
        tl.store(B + (i // Q) * KP + k, _quantize(b, sb), k < KP)
        tl.store(Stats + i * 5 + 2, sb)
        tl.store(Stats + i * 5 + 3, tl.sqrt(tl.sum(b * b, 0)))


@triton.jit
def _wmma_abt(A, B, Out, N: tl.constexpr, M: tl.constexpr, K: tl.constexpr,
              BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    acc = tl.zeros((BN, BM), tl.float32)
    for i in range(K // BK):
        k = i * BK + tl.arange(0, BK)
        a = tl.load(A + n[:, None] * K + k[None, :], n[:, None] < N, 0.)
        b = tl.load(B + m[:, None] * K + k[None, :], m[:, None] < M, 0.)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(Out + n[:, None] * M + m[None, :], acc,
             (n[:, None] < N) & (m[None, :] < M))


def _pack(grid, data, q=1, particles=False):
    rows = len(data)
    a = data.new_empty((rows, 2 * grid.KP), dtype=torch.float16)
    b = data.new_empty((rows // q, grid.KP), dtype=torch.float16)
    stats = data.new_empty((rows, 5))
    _features[(rows,)](data, grid.flat, a, b, stats, q, grid.K, grid.KP,
                       triton.next_power_of_2(grid.KP), particles, num_warps=8)
    return a, b, stats


def _product(a, b):
    n, m = len(a), len(b)
    out = a.new_empty((n, m), dtype=torch.float32)
    _wmma_abt[(triton.cdiv(n, 32), triton.cdiv(m, 64))](
        a, b, out, n, m, a.size(1), 32, 64, 32, num_warps=4, num_stages=2)
    return out


@triton.jit
def _interval(Cross, Power, Y, P, Lower, Upper, Scores, Q: tl.constexpr,
              M: tl.constexpr, EPS: tl.constexpr, BM: tl.constexpr, BQ: tl.constexpr):
    groups: tl.constexpr = tl.cdiv(Q, BQ)
    n = tl.program_id(1) // groups
    q = (tl.program_id(1) % groups * BQ + tl.arange(0, BQ))[:, None]
    i = n * Q + q
    cols = tl.program_id(0) * BM + tl.arange(0, BM)
    m = cols[None, :]
    a = Y + i * 5
    b = Y + n * Q * 5
    t = P + m * 5
    live = (q < Q) & (m < M)
    energy = tl.load(a + 4, q < Q, 0.)
    x = tl.load(Cross + i * M + m, live, 0.) * tl.load(a, q < Q, 0.) * tl.load(t, m < M, 0.)
    f = tl.load(Power + n * M + m, m < M, 0.) * tl.load(b + 2) * tl.load(t + 2, m < M, 0.)
    xn = (tl.load(a + 1, q < Q, 0.) + 1.e-15) * (tl.load(t + 1, m < M, 0.) + 1.e-15)
    fn = (tl.load(b + 3) + 1.e-15) * (tl.load(t + 3, m < M, 0.) + 1.e-15)
    center = energy + f - 2. * x
    # E never enters a half product. Bound its FP32 reduction separately.
    radius = EPS * (fn + 2. * xn) + 4.e-5 * (energy + fn) + 1.e-25
    good = (tl.abs(center) < 1.e30) & (radius < 1.e30)
    tl.store(Lower + i * M + m, tl.where(good, center - radius, -float("inf")), live)
    # Only min_q upper(n,q,m) participates in the top-B threshold.
    upper = tl.min(tl.where(good & live, center + radius, float("inf")), 0)
    tl.store(Upper + tl.program_id(1) * M + cols, upper, cols < M)
    tl.store(Scores + i * M + m, float("inf"), live)


def _screen(grid, obs, aligned, projections, q, top_b):
    a, b, y = obs
    p, u, t = _pack(grid, projections)
    nq, m = len(a), len(p)
    cross, power = _product(a, p), _product(b, u)
    lower = cross.new_empty((nq // q, q, m))
    bq, bm = min(128, triton.next_power_of_2(q)), triton.next_power_of_2(m)
    groups = triton.cdiv(q, bq)
    upper = cross.new_empty((nq // q, groups, m))
    scores = torch.empty_like(lower)
    # 2^-11 per half operand plus FTZ <= sqrt(2*KP)*2^-28, KP <= 16384.
    # Bound WMMA accumulation by gamma_(2*KP+64). The residual has at most
    # 64 serial partials per lane and a tree of 256 lanes, not a 2*KP dot.
    ku = (2 * grid.KP + 64) * 2.**-24
    eps = 0.0011 + 1.01 * ku / (1. - ku)
    tile = min(128, 4096 // bq)
    _interval[(triton.cdiv(m, tile), (nq // q) * groups)](
        cross, power, y, t, lower, upper, scores, q, m, eps, tile, bq)
    upper = upper.view(-1, m) if groups == 1 else upper.amin(1)
    if top_b <= 8 and bm <= 4096:
        group = min(bq, 4096 // bm)
        ids = lower.new_empty(nq * m, dtype=torch.int32)
        count = lower.new_zeros(1, dtype=torch.int32)
        _compact[(nq // q, triton.cdiv(q, group))](
            lower, upper, ids, count, q, m, min(m, top_b), group, bm, num_warps=8)
        ids = ids[:int(count.item())]
    else:
        threshold = upper.topk(min(m, top_b), largest=False).values[:, -1]
        ids = (lower <= threshold[:, None, None]).flatten().nonzero().flatten()
    if len(ids):
        _residual[(len(ids),)](aligned, projections, ids, scores, m, grid.KP, 256,
                              num_warps=4, enable_fp_fusion=False)
    return scores, len(ids)


def _direct(grid, aligned, projections, q):
    nq, m = len(aligned), len(projections)
    scores = aligned.new_empty((nq // q, q, m))
    _estep_scores_v2[lambda meta: (triton.cdiv(nq, meta["BLOCK_N"]),
                                   triton.cdiv(m, meta["BLOCK_M"]))](
        aligned, projections, grid.flat, scores, nq, m, grid.K, grid.KP,
        grid.target, enable_fp_fusion=False)
    return scores, nq * m


@torch.no_grad()
def search_bank(volume, dense, params, rotations, shifts, d0, radius,
                chunk, top_b, method, cache):
    """Score a complete independent Fourier disk, in the incoming shift order."""
    from ._pose_cache import PoseCacheV2

    n, q = shifts.shape[:2]
    dev = volume.device
    cache = PoseCacheV2(max_bytes=0) if cache is None else cache
    grid = cache.bind(volume, rotations, radius)
    initial_hits = grid.hits
    features = grid.pack(dense, params)
    shift_pixels = (shifts.reshape(-1, 2) * (grid.D / d0)).contiguous()
    aligned = features.new_empty((n * q, 3, grid.KP))
    _align[(triton.cdiv(grid.KP, 256), n * q)](
        features, shift_pixels, grid.flat, grid.kx, grid.ky, aligned, grid.D, q,
        grid.K, grid.KP, 256, enable_fp_fusion=False)
    screen = method == "wmma_v2" and grid.KP <= 16384 and q > 1
    packed = _pack(grid, aligned, q, True) if screen else None
    count = 0
    for lo in range(0, len(rotations), chunk):
        hi = min(lo + chunk, len(rotations))
        projections = grid.project(lo, hi)
        if screen:
            block, rescored = _screen(grid, packed, aligned, projections, q, top_b)
        else:
            block, rescored = _direct(grid, aligned, projections, q)
        count += rescored
        values, ids = block.min(1)
        if lo == 0:
            scores, indices = values.topk(min(top_b, hi), dim=1, largest=False)
            best = ids.gather(1, indices)
            continue
        merged = torch.cat((scores, values), dim=1)
        bank = torch.cat((indices, torch.arange(lo, hi, device=dev).expand(n, -1)), dim=1)
        choices = torch.cat((best, ids), dim=1)
        scores, order = merged.topk(min(top_b, hi), dim=1, largest=False)
        indices = bank.gather(1, order)
        best = choices.gather(1, order)
    diagnostics = dict(method=method, backend="wmma_v2" if screen else "cached_v2",
                       finite_bank_exhaustive=not screen, continuous_optimum_certified=False,
                       rotation_count=len(rotations), shift_count=q, rescored_count=count,
                       cache_hits=grid.hits - initial_hits, cached_bytes=grid.cached_bytes)
    return dict(scores=scores, indices=indices, rotations=rotations[indices],
                shifts=shifts[torch.arange(n, device=dev)[:, None], best],
                diagnostics=diagnostics)
