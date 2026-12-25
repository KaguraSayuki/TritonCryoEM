"""Full FP32 E + grouped hard M for a shared rotation bank.

One non-shifted, linear batch with optional CTF, default support and unit weights.
Keep all E scores. M consumes the predicted *indices* in this same bank.
There is no nearest-pose grouping and no use of ground-truth assignments.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl

from . import _kernels_impl as op
from ._kernels_v1 import _scatter_corner


@dataclass
class Batch:
    d: int
    flat: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    rotations: torch.Tensor
    f: torch.Tensor
    s: torch.Tensor

    @property
    def shape(self):
        return len(self.f), len(self.s), self.flat.numel(), self.f.size(-1)


def _allocate(vol, particles, rotations, ctf):
    d = op._box(vol, "volume", True)
    if op._box(particles, "particles", False) != d or particles.device != vol.device:
        raise ValueError("inconsistent particle and volume boxes")
    op._rotations(rotations, vol.device)
    n, m = len(particles), len(rotations)
    op._parameters(ctf, None, n, d, vol.device)
    flat, x, y = op._coords_v2(vol.device, d, d // 2 - 1)
    k = flat.numel()
    kp = triton.cdiv(k, 128) * 128
    coeff = op._prepare_ctf(ctf, d)
    f = particles.real.new_empty((n, 3, kp))
    s = f.new_empty((m, 2, kp))
    return Batch(d, flat, x, y, rotations, f, s), coeff


def _pack(b, particles, coeff, lo, count):
    op._estep_pack_v2[(triton.cdiv(count, 256), len(b.f))](
        op._real_view(particles),
        coeff if coeff is not None else b.flat,
        b.flat[lo:],
        b.x[lo:],
        b.y[lo:],
        b.f[:, :, lo:],
        b.flat,
        b.d,
        count,
        b.f.size(-1),
        coeff is not None,
        False,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )


def _project(b, vol):
    _, m, k, kp = b.shape
    op._project_kernel_v2[lambda t: (triton.cdiv(k, t["BLOCK_K"]), m)](
        op._real_view(vol),
        b.rotations,
        b.flat,
        b.x,
        b.y,
        b.s,
        b.flat,
        b.d,
        m,
        k,
        kp,
        True,
        False,
        False,
        op._target_key(vol.device),
        enable_fp_fusion=False,
    )


def prepare(vol, particles, rotations, ctf):
    """Use exactly the V2 packing and projector, retaining the packed observations."""
    b, coeff = _allocate(vol, particles, rotations, ctf)
    _pack(b, particles, coeff, 0, b.flat.numel())
    _project(b, vol)
    return b


@triton.jit
def _direct_tiled(
    F,
    S,
    Flat,
    Partial,
    N: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    PARTS: tl.constexpr,
    ADJACENT: tl.constexpr,
):
    tile = tl.program_id(0)
    part = tl.program_id(1)
    if ADJACENT:
        i, j = tile // tl.cdiv(M, BM), tile % tl.cdiv(M, BM)
    else:
        i, j = tile % tl.cdiv(N, BN), tile // tl.cdiv(N, BN)
    n = i * BN + tl.arange(0, BN)
    m = j * BM + tl.arange(0, BM)
    total = tl.zeros((BN, BM, BK), tl.float32)
    steps: tl.constexpr = tl.cdiv(K, BK * PARTS)
    for t in range(steps):
        k = (part * steps + t) * BK + tl.arange(0, BK)
        live = k < K
        a = F + n[:, None] * (3 * KP) + k[None, :]
        b = S + m[:, None] * (2 * KP) + k[None, :]
        amask = (n[:, None] < N) & live[None, :]
        bmask = (m[:, None] < M) & live[None, :]
        pr = tl.load(a, amask, 0.0)
        pi = tl.load(a + KP, amask, 0.0)
        c = tl.load(a + 2 * KP, amask, 0.0)
        sr = tl.load(b, bmask, 0.0)
        si = tl.load(b + KP, bmask, 0.0)
        beta = tl.where(tl.load(Flat + k, live, 0) == 0, 1.0, 2.0)
        dr = c[:, None, :] * sr[None, :, :] - pr[:, None, :]
        di = c[:, None, :] * si[None, :, :] - pi[:, None, :]
        total += (dr * dr + di * di) * beta[None, None, :]
    tl.store(
        Partial + (part * N + n[:, None]) * M + m[None, :],
        tl.sum(total, 2),
        (n[:, None] < N) & (m[None, :] < M),
    )


def scores(b, *, tile=None, match_dispatch=False, fusion=False):
    n, m, k, kp = b.shape
    if tile is None:
        split = match_dispatch and op._estep_use_split_v2(n, m, k, b.f.device)
        return op._score_packed_v2(b.f, b.s, b.flat, split)
    bn, bm, bk, parts, warps, stages, adjacent = tile
    out = b.f.new_empty((parts, n, m))
    grid = (triton.cdiv(n, bn) * triton.cdiv(m, bm), parts)
    _direct_tiled[grid](
        b.f,
        b.s,
        b.flat,
        out,
        n,
        m,
        k,
        kp,
        bn,
        bm,
        bk,
        parts,
        adjacent,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=fusion,
    )
    return out[0] if parts == 1 else out.sum(0)


@triton.jit
def _mark_near(Table, Flags, M: tl.constexpr, BLOCK: tl.constexpr, GAP: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(Table + row * M + col, col < M, float("inf"))
    best = tl.min(values, 0)
    near = (values - best) <= GAP * best
    bad = ~((values >= 0) & (values < float("inf")))
    retry = (tl.sum(near.to(tl.int32), 0) > 1) | (tl.sum(((col < M) & bad).to(tl.int32), 0) > 0)
    tl.store(Flags + row, retry.to(tl.int32))


def _retry_flags(table, gap):
    n, m = table.shape
    if m <= 4096:
        flags = table.new_empty(n, dtype=torch.int32)
        _mark_near[(n,)](table, flags, m, triton.next_power_of_2(m), gap, num_warps=4)
        return flags
    a, z = table.topk(2, dim=1, largest=False).values.unbind(1)
    return ((z - a <= gap * a) | ~torch.isfinite(table).all(1) | (a < 0)).int()


def repair_near(b, table, gap, *, split=False):
    """Retry ambiguous rows with the public reduction for this device and shape.

    This relative test is heuristic. The default policy preserves the public
    reduction for every row, even when the two minima look well separated.
    """
    flags = _retry_flags(table, gap)
    return op._score_packed_v2(b.f, b.s, b.flat, split, table=table, flags=flags)


@lru_cache(maxsize=64)
def _tile_order(device, d, bk):
    _, x, y = op._coords_v2(device, d, d // 2 - 1)
    r2 = (x * x + y * y).float()
    # Sort *programs*, retaining all adjacent vector accesses and E reduction order.
    padded = r2
    if len(r2) % bk:
        padded = torch.cat((r2, r2[-1:].expand((-len(r2)) % bk)))
    return torch.argsort(padded.view(-1, bk).mean(1), stable=True).int()


@triton.jit
def _grouped(
    F,
    Ids,
    Bounds,
    R,
    X,
    Y,
    Num,
    Den,
    Order,
    D: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    REORDER: tl.constexpr,
):
    if TRANSPOSE:
        j, tile = tl.program_id(0), tl.program_id(1)
    else:
        j, tile = tl.program_id(1), tl.program_id(0)
    if REORDER:
        tile = tl.load(Order + tile)
    lo = tl.load(Bounds + j)
    hi = tl.load(Bounds + j + 1)
    k = tile * BK + tl.arange(0, BK)
    if hi > lo:
        # All members have exactly the same spatial stencil. Contract particle
        # terms first. Do not separately average particles and CTFs.
        re = tl.zeros((BN, BK), tl.float32)
        im = tl.zeros((BN, BK), tl.float32)
        den = tl.zeros((BN, BK), tl.float32)
        for start in tl.range(lo, hi, BN, num_stages=STAGES):
            row = start + tl.arange(0, BN)
            idx = tl.load(Ids + row, row < hi, 0).to(tl.int32)
            a = F + idx[:, None] * (3 * KP) + k[None, :]
            mask = (row[:, None] < hi) & (k[None, :] < K)
            pr = tl.load(a, mask, 0.0)
            pi = tl.load(a + KP, mask, 0.0)
            c = tl.load(a + 2 * KP, mask, 0.0)
            re += pr * c
            im += pi * c
            den += c * c
        vr = tl.sum(re, 0)
        vi = tl.sum(im, 0)
        vd = tl.sum(den, 0)
        valid = k < K
        x = tl.load(X + k, valid, 0).to(tl.float32)
        y = tl.load(Y + k, valid, 0).to(tl.float32)
        a0 = R + 9 * j
        u = tl.load(a0) * x + tl.load(a0 + 1) * y
        v = tl.load(a0 + 3) * x + tl.load(a0 + 4) * y
        w = tl.load(a0 + 6) * x + tl.load(a0 + 7) * y
        neg = u < 0.0
        u, v, w = tl.abs(u), tl.where(neg, -v, v), tl.where(neg, -w, w)
        bx = tl.floor(u).to(tl.int32)
        by = tl.floor(v).to(tl.int32)
        bz = tl.floor(w).to(tl.int32)
        tx, ty, tz = u - bx, v - by, w - bz
        vi = tl.where(neg, -vi, vi)
        beta = tl.where((x == 0) & (y == 0), 1.0, 2.0)
        for ez in tl.static_range(2):
            wz = tz if ez else 1.0 - tz
            for ey in tl.static_range(2):
                wyz = wz * (ty if ey else 1.0 - ty)
                for ex in tl.static_range(2):
                    weight = wyz * (tx if ex else 1.0 - tx)
                    _scatter_corner(
                        Num, Den, bx + ex, by + ey, bz + ez, weight, vr, vi, vd, beta, valid, D
                    )


def grouped(b, labels, *, config=(8, 128, 4, 1, False), radial=False):
    """Exact assignment groups with arbitrary counts, including empty rows."""
    n, m, _, _ = b.shape
    if (
        labels.shape != (n,)
        or labels.device != b.f.device
        or labels.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected one integer assignment per particle on the input device")
    # Check before narrowing: an invalid int64 index could wrap to a valid bin.
    if bool(((labels < 0) | (labels >= m)).any()):
        raise ValueError("pose indices must be in [0, M)")
    return _grouped_from_argmin(b, labels, config=config, radial=radial)


def _grouped_from_argmin(b, labels, *, config, radial=False):
    """Trusted argmin results need no host synchronization during graph replay."""
    _, m, k, kp = b.shape
    d = b.d
    bn, bk, warps, stages, transpose = config
    keys, ids = torch.sort(labels.to(torch.int32), stable=True)
    bounds = torch.searchsorted(
        keys, torch.arange(m + 1, dtype=keys.dtype, device=keys.device), out_int32=True
    )
    num = b.f.new_zeros((d, d, d // 2 + 1), dtype=torch.complex64)
    den = b.f.new_zeros(num.shape)
    grid = (m, triton.cdiv(k, bk)) if transpose else (triton.cdiv(k, bk), m)
    order = _tile_order(b.f.device, d, bk) if radial else b.flat
    _grouped[grid](
        b.f,
        ids,
        bounds,
        b.rotations,
        b.x,
        b.y,
        op._real_view(num),
        den,
        order,
        d,
        k,
        kp,
        bn,
        bk,
        stages,
        transpose,
        radial,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    op._symmetrize_backproject_kernel[(triton.cdiv(d * d, 256), 2)](
        op._real_view(num), den, d, 256, num_warps=4
    )
    return num, den


def streamed(vol, particles, rotations, ctf, width, *, block, fusion=False):
    """Score each compact frequency interval as soon as its features are ready."""
    if width < 1:
        raise ValueError("width must be positive")
    b, coeff = _allocate(vol, particles, rotations, ctf)
    _project(b, vol)
    n, m, k, kp = b.shape
    partial = b.f.new_empty((triton.cdiv(k, width), n, m))
    bn, bm, warps = block
    grid = (triton.cdiv(n, bn) * triton.cdiv(m, bm), 1)
    for part, lo in enumerate(range(0, k, width)):
        kw = min(width, k - lo)
        _pack(b, particles, coeff, lo, kw)
        _direct_tiled[grid](
            b.f[:, :, lo:],
            b.s[:, :, lo:],
            b.flat[lo:],
            partial[part],
            n,
            m,
            kw,
            kp,
            bn,
            bm,
            32,
            1,
            True,
            num_warps=warps,
            num_stages=1,
            enable_fp_fusion=fusion,
        )
    return b, partial.sum(0)
