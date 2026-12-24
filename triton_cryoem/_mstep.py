"""Accurate source-space whitening and trilinear gridding for the soft M steps."""
import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._kernels_impl import _coords_v2, _symmetrize_backproject_kernel


@triton.jit
def _ctf64(Params, n, x, y, D: tl.constexpr):
    p = Params + 9*n
    du, dv = tl.load(p).to(tl.float64), tl.load(p+1).to(tl.float64)
    angle, lam = tl.load(p+2).to(tl.float64), tl.load(p+3).to(tl.float64)
    cs, amp = tl.load(p+4).to(tl.float64), tl.load(p+5).to(tl.float64)
    px, bf = tl.load(p+6).to(tl.float64), tl.load(p+7).to(tl.float64)
    pi = tl.full((), math.pi, tl.float64)
    inv = 1.0/(D*px)
    dm, da = .5*(du+dv), .5*(du-dv)
    r2 = (x*x+y*y)*inv*inv
    ast = ((x*x-y*y)*libdevice.cos(2*angle)+2*x*y*libdevice.sin(2*angle))*inv*inv
    chi = pi*lam*(dm*r2 + da*ast - .5*cs*lam*lam*r2*r2) + tl.load(p+8).to(tl.float64)
    c = -libdevice.exp(-.25*bf*r2)*(tl.sqrt(1.-amp*amp)*libdevice.sin(chi)
                                      +amp*libdevice.cos(chi))
    return c


@triton.jit
def _cell(R, t, x, y, COLS: tl.constexpr = 3):
    # Work in the rotated continuous half-space, then distribute to 8 nodes.
    xx, yy = x.to(tl.float64), y.to(tl.float64)
    mat = R + 3*COLS*t
    u = tl.load(mat)*xx + tl.load(mat+1)*yy
    v = tl.load(mat+COLS)*xx + tl.load(mat+COLS+1)*yy
    w = tl.load(mat+2*COLS)*xx + tl.load(mat+2*COLS+1)*yy
    flip = u < 0.
    u, v, w = tl.abs(u), tl.where(flip, -v, v), tl.where(flip, -w, w)
    bx, by, bz = tl.floor(u).to(tl.int32), tl.floor(v).to(tl.int32), tl.floor(w).to(tl.int32)
    tx, ty, tz = u-bx, v-by, w-bz
    return bx, by, bz, tx, ty, tz, flip


@triton.jit
def _scatter(Num, Den, bx, by, bz, tx, ty, tz, vr, vi, vd, beta, valid, D: tl.constexpr,
             Hot=None, t=0, L: tl.constexpr = 0, PARTS: tl.constexpr = 0):
    # Route the *whole* eight-corner stencil once. Crossing cells use the
    # ordinary grid, so arbitrary rotations and sparse disk layouts are safe.
    if PARTS:
        inner = (bx >= 0) & (bx < L) & (by >= -L) & (by < L) & (bz >= -L) & (bz < L)
        row = (t % PARTS)*(2*L+1) + bz+L
        small = (row*(2*L+1) + by+L)*(L+1) + bx
    for ez in tl.static_range(2):
        wz = tz if ez == 1 else 1.0-tz
        for ey in tl.static_range(2):
            wyz = wz * (ty if ey == 1 else 1.0-ty)
            for ex in tl.static_range(2):
                weight = wyz * (tx if ex == 1 else 1.0-tx)
                # Fold boundary writes into the final Hermitian projection.
                # A paired boundary receives beta/2 on each side after averaging.
                # Self-conjugate points keep the full real beta contribution.
                col = bx + ex
                addr = (((bz+ez+D) % D)*D + (by+ey+D) % D)*(D//2+1) + col
                boundary = (col == 0) | (col == D//2)
                scale = weight * beta * tl.where(boundary, 1., .5)
                ok = valid & (weight > 0.) & (col <= D//2)
                if PARTS:
                    tmp = Hot + 3*(small + (ez*(2*L+1)+ey)*(L+1) + ex)
                    num_ptr = tl.where(inner, tmp, Num+2*addr)
                    den_ptr = tl.where(inner, tmp+2, Den+addr)
                else:
                    num_ptr, den_ptr = Num+2*addr, Den+addr
                tl.atomic_add(num_ptr, scale*vr, ok, sem="relaxed")
                tl.atomic_add(num_ptr+1, scale*vi, ok, sem="relaxed")
                tl.atomic_add(den_ptr, scale*vd, ok, sem="relaxed")


@triton.jit
def _add_partitions(Hot, Num, Den, D: tl.constexpr, L: tl.constexpr, PARTS: tl.constexpr):
    # Add raw increments to the existing accumulator, including contributions
    # from stencils crossing the compact box. Project both faces only in _finish.
    size: tl.constexpr = (2*L+1)*(2*L+1)*(L+1)
    i = tl.program_id(0)*128 + tl.arange(0, 128)
    ok = i < size
    x = i % (L+1)
    y = i // (L+1) % (2*L+1) - L
    z = i // ((L+1)*(2*L+1)) - L
    out = (((z+D) % D)*D + (y+D) % D)*(D//2+1)+x
    for channel in tl.static_range(3):
        total = tl.full((128,), 0., tl.float64)
        for p in tl.static_range(PARTS):
            total += tl.load(Hot+3*(p*size+i)+channel, ok, 0.)
        if channel == 2:
            ptr = Den+out
        else:
            ptr = Num+2*out+channel
        tl.store(ptr, tl.load(ptr, ok, 0.)+total, ok)


@triton.jit
def _phase_axes(S, H, D: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # Store only nonnegative frequencies 0..r, for each (row, column) shift.
    t = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    # FP64 % can lose the remainder on NVPTX for very large quotients.
    # Integer k permits reduction both before and after multiplication.
    d64 = tl.full((), D, tl.float64)
    shift = libdevice.fmod(tl.load(S+t).to(tl.float64), d64)
    cycles = libdevice.fmod(shift*k, d64)
    angle = cycles*(2*tl.full((), math.pi, tl.float64)/d64)
    tl.store(H+2*(t*WIDTH+k), libdevice.cos(angle), k < WIDTH)
    tl.store(H+2*(t*WIDTH+k)+1, libdevice.sin(angle), k < WIDTH)


@triton.jit
def _axis_product(H, t, x, y, WIDTH: tl.constexpr):
    row = 2*(2*t*WIDTH + tl.abs(y).to(tl.int32))
    col = 2*((2*t+1)*WIDTH + tl.abs(x).to(tl.int32))
    cy, sy = tl.load(H+row), tl.load(H+row+1)*tl.where(y < 0, -1., 1.)
    cx, sx = tl.load(H+col), tl.load(H+col+1)*tl.where(x < 0, -1., 1.)
    return cy*cx-sy*sx, sy*cx+cy*sx


@triton.jit
def _offset_products(Axes, X, Y, H, K, WIDTH: tl.constexpr):
    j = tl.program_id(1)
    k = tl.program_id(0)*128 + tl.arange(0, 128)
    x, y = tl.load(X+k, k < K, 0), tl.load(Y+k, k < K, 0)
    co, si = _axis_product(Axes, j, x, y, WIDTH)
    tl.store(H+2*(j*K+k), co, k < K)
    tl.store(H+2*(j*K+k)+1, si, k < K)


@triton.jit
def _accurate_terms(Y, Params, Shifts, X, Yfreq, W, A, B, K, D: tl.constexpr, WIDTH: tl.constexpr):
    # A = w C², B = w C conj(Y exp(i phi_base)). Compute once per particle.
    n = tl.program_id(1)
    k = tl.program_id(0)*256 + tl.arange(0, 256)
    i = n*K + k
    x = tl.load(X+k, k < K, 0).to(tl.float64)
    y = tl.load(Yfreq+k, k < K, 0).to(tl.float64)
    c = _ctf64(Params, n, x, y, D)
    if WIDTH > 0:
        co, si = _axis_product(Shifts, n, x, y, WIDTH)
    elif WIDTH == 0:
        d64 = tl.full((), D, tl.float64)
        sr = tl.load(Shifts+2*n).to(tl.float64)
        sc = tl.load(Shifts+2*n+1).to(tl.float64)
        # Only integer frequencies admit reducing the shift itself.
        sr = tl.where(y == tl.floor(y), libdevice.fmod(sr, d64), sr)
        sc = tl.where(x == tl.floor(x), libdevice.fmod(sc, d64), sc)
        dot = libdevice.fmod(sr*y + sc*x, d64)
        phase = dot*(2*tl.full((), math.pi, tl.float64)/d64)
        co, si = libdevice.cos(phase), libdevice.sin(phase)
    else:
        # Global shifts are applied after the per-particle CTF factor.
        co, si = 1., 0.
    yr, yi = tl.load(Y+2*i, k < K, 0.), tl.load(Y+2*i+1, k < K, 0.)
    wc = tl.load(W+k, k < K, 0.)*c
    tl.store(A+i, wc*c, k < K)
    tl.store(B+2*i, wc*(yr*co-yi*si), k < K)
    tl.store(B+2*i+1, -wc*(yr*si+yi*co), k < K)


@triton.jit
def _local_pose_terms(P, Pairs, Base, Cone, Mass, Frame, T):
    # Gathered rows only. The shifted posterior and R_base @ Q[:, :2] depend
    # on an active pose, never on the frequency tile or the volume size.
    t = tl.program_id(0)*64 + tl.arange(0, 64)
    valid = t < T
    for j in tl.static_range(4):
        a = tl.load(P+9*t+tl.load(Pairs+j), valid, 0.).to(tl.float64)
        b = tl.load(P+9*t+tl.load(Pairs+4+j), valid, 0.).to(tl.float64)
        tl.store(Mass+9*t+j, a+b, valid)
        tl.store(Mass+9*t+4+j, a-b, valid)
    tl.store(Mass+9*t+8, tl.load(P+9*t+tl.load(Pairs+8), valid, 0.), valid)
    for i in tl.static_range(3):
        for j in tl.static_range(2):
            z = tl.full((64,), 0., tl.float64)
            for a_idx in tl.static_range(3):
                left = tl.load(Base+9*t+3*i+a_idx, valid, 0.).to(tl.float64)
                right = tl.load(Cone+9*t+3*a_idx+j, valid, 0.).to(tl.float64)
                z += left*right
            tl.store(Frame+6*t+2*i+j, z, valid)


@triton.jit
def _deposit(A, B, P, H, Rho, Ids, X, Y, R, Out, Num, Den, K,
             D: tl.constexpr, KEEP: tl.constexpr, SCATTER: tl.constexpr,
             WIDTH: tl.constexpr, L: tl.constexpr, PARTS: tl.constexpr):
    t = tl.program_id(1)
    k = tl.program_id(0)*128 + tl.arange(0, 128)
    valid = k < K
    x = tl.load(X+k, valid, 0).to(tl.int32)
    y = tl.load(Y+k, valid, 0).to(tl.int32)
    if KEEP:
        # Global posterior. H[t, frequency, (row, column)] in complex layout.
        n = t // KEEP
        if WIDTH:
            co, si = _axis_product(H, t, x, y, WIDTH)
        else:
            row = 4*(t*D + tl.where(y < 0, y+D, y))
            col = 4*(t*D + x)+2
            yr, yi = tl.load(H+row), tl.load(H+row+1)
            xr, xi = tl.load(H+col), tl.load(H+col+1)
            co, si = yr*xr-yi*xi, yr*xi+yi*xr
        rho = tl.load(P+t).to(tl.float64)
        re, im = rho*co, rho*si
    else:
        # Local posterior. rho_hat cancels only in the numerator.
        n = tl.load(Ids+t)
        rho = tl.load(Rho+t).to(tl.float64)
        re = tl.load(P+9*t+8).to(tl.float64) + tl.full((128,), 0., tl.float64)
        im = tl.full((128,), 0., tl.float64)
        for j in tl.static_range(4):
            pos = tl.load(P+9*t+j).to(tl.float64)
            neg = tl.load(P+9*t+4+j).to(tl.float64)
            if WIDTH:
                even, odd = pos, neg  # Precontracted once per active pose.
            else:
                even, odd = pos+neg, pos-neg
            re += even*tl.load(H+2*(j*K+k), valid, 0.)
            im += odd*tl.load(H+2*(j*K+k)+1, valid, 0.)
    i = n*K + k
    br, bi = tl.load(B+2*i, valid, 0.), -tl.load(B+2*i+1, valid, 0.)
    vr, vi = br*re-bi*im, br*im+bi*re
    vd = tl.load(A+i, valid, 0.)*rho
    if SCATTER:
        if WIDTH and not KEEP:
            bx, by, bz, tx, ty, tz, flip = _cell(R, t, x, y, 2)
        else:
            bx, by, bz, tx, ty, tz, flip = _cell(R, t, x, y)
        vi = tl.where(flip, -vi, vi)
        beta = tl.where((x == 0) & (y == 0), 1., 2.)
        _scatter(Num, Den, bx, by, bz, tx, ty, tz, vr, vi, vd, beta, valid, D,
                 Out, t, L, PARTS)
    else:
        loc = 3*((t*D + tl.where(y < 0, y+D, y))*(D//2+1)+x)
        tl.store(Out+loc, vr, valid)
        tl.store(Out+loc+1, vi, valid)
        tl.store(Out+loc+2, vd, valid)


def _axes(shifts, d, width):
    s = shifts.reshape(-1, 2).contiguous()
    out = torch.empty((len(s), 2, width, 2), device=s.device, dtype=torch.float64)
    _phase_axes[(2*len(s),)](s, out, d, width, max(32, triton.next_power_of_2(width)),
                            enable_fp_fusion=False)
    return out


def _partitions(acc, radius, method):
    if method != "factorized":
        return None, 0
    # Bound scratch independently of the reconstruction size. No pose is
    # discarded: _scatter checks its actual cell, including the upper corner.
    limit = min(15, acc.D//2-1, radius+1)
    size = (2*limit+1)**2*(limit+1)
    return acc.den.new_zeros((8, size, 3)), limit


def _terms(compact, ct, base, x, y, precision, d, width=0):
    n, k = compact.shape
    expected_base = (n, 2, width, 2) if width > 0 else (n, 2)
    if (ct.shape != (n, 9) or (width >= 0 and base.shape != expected_base) or x.shape != (k,)
            or y.shape != (k,) or precision.shape != (k,)):
        raise ValueError("Inconsistent compact M-step source dimensions")
    a = torch.empty((n, k), device=compact.device, dtype=torch.float64)
    b = a.new_empty((n, k, 2))
    _accurate_terms[(triton.cdiv(k, 256), n)](
        torch.view_as_real(compact.contiguous()), ct.contiguous(), None if base is None else base.contiguous(),
        x, y, precision.contiguous(), a, b, k, d, width, enable_fp_fusion=False)
    return a, b


def _grid(acc, terms, p, phase, rho, ids, x, y, rotations, radius, method, workspace, keep=0, group=None):
    scatter = method in ("scatter64", "factorized")
    hot, limit = workspace
    width = radius+1 if hot is not None else 0
    if scatter and (group is not None or acc.mode != "fp64"
                    or not acc.num.is_contiguous() or not acc.den.is_contiguous()):
        raise ValueError("Direct scatter requires contiguous FP64 C1 accumulators")
    d, k, t = acc.D, x.numel(), len(rotations)
    # A compact local spectrum may have holes. Never read an unwritten cell.
    buf = hot if scatter else acc.den.new_zeros((t, d*acc.H, 3), dtype=torch.float32)
    _deposit[(triton.cdiv(k, 128), t)](
        *terms, p.contiguous(), phase, rho, ids, x, y, rotations.contiguous(), buf,
        torch.view_as_real(acc.num), acc.den, k, d, keep, scatter, width, limit,
        len(hot) if hot is not None else 0, enable_fp_fusion=False)
    if not scatter:
        from .refinement_v2 import _gather_packed
        acc.add_batch(*_gather_packed(buf, rotations, d, radius, group, centered=True))


def _finish(acc, method, workspace):
    hot, limit = workspace
    if hot is not None:
        _add_partitions[(triton.cdiv(hot.shape[1], 128),)](
            hot, torch.view_as_real(acc.num), acc.den, acc.D, limit, len(hot))
    if method in ("scatter64", "factorized"):
        _symmetrize_backproject_kernel[(triton.cdiv(acc.D**2, 256), 2)](
            torch.view_as_real(acc.num), acc.den, acc.D, 256, num_warps=4)


def _direct_phase(dot, d):
    angle = dot.fmod(d)*(2*math.pi/d)
    return torch.view_as_real(torch.exp(1j*angle).contiguous())


def global_mstep(acc, images, ct, rotations, shifts, posterior, precision, radius, method="auto"):
    """Grid a compact global batch after the driver's layout and FP64 checks."""
    if method == "auto":
        method = "factorized"
    if method not in ("centered", "scatter64", "factorized"):
        raise ValueError(f"Unknown global M-step method {method!r}")
    n, keep = posterior.shape
    d, r = acc.D, math.ceil(radius)
    if (images.shape != (n, d, d//2+1) or ct.shape != (n, 9)
            or rotations.shape != (n, keep, 3, 3) or shifts.shape != (n, keep, 2)
            or precision.shape != (d*(d//2+1),) or not 0 < keep <= 512):
        raise ValueError("Inconsistent global M-step dimensions")
    flat, x, y = _coords_v2(images.device, d, r)
    workspace = _partitions(acc, r, method)
    if method != "factorized":
        freq = (torch.fft.fftfreq(d, device=images.device, dtype=torch.float64)*d).round()
    source_weights = precision[flat]
    # Keep particle boundaries intact even when keep does not divide 512.
    chunk = 512 // keep
    for lo in range(0, n, chunk):
        sl = slice(lo, lo+chunk)
        compact = images[sl].flatten(1)[:, flat]
        # Both global paths apply all shifts in the table, never in the CTF terms.
        terms = _terms(compact, ct[sl], None, x, y, source_weights, d, width=-1)
        if method == "factorized":
            phase = _axes(shifts[sl], d, r+1)
        else:
            s = shifts[sl].reshape(-1, 1, 2).double().fmod(d)
            phase = _direct_phase(s*freq[None, :, None], d)
        _grid(acc, terms, posterior[sl], phase, None, None,
              x, y, rotations[sl].reshape(-1, 3, 3), r, method, workspace, keep)
    _finish(acc, method, workspace)


def local_mstep(acc, compact, rb, base, ct, cone, offsets, post, x, y, precision, d0,
                radius, method, pairs, ids, slots, group):
    x, y = x.contiguous(), y.contiguous()
    workspace = _partitions(acc, radius, method)
    delta = offsets[pairs[:4]].double()
    if method == "factorized":
        if (rb.shape != (len(compact), 3, 3) or cone.ndim != 3 or cone.shape[1:] != (3, 3)
                or base.shape != (len(compact), 2) or pairs.numel() != 9):
            raise ValueError("Inconsistent local M-step pose dimensions")
        width = radius+1
        axes = _axes(torch.cat((base.double(), delta)), d0, width)
        terms = _terms(compact, ct, axes[:-4], x, y, precision, d0, width)
        phase = axes.new_empty((4, x.numel(), 2))
        _offset_products[(triton.cdiv(x.numel(), 128), 4)](
            axes[-4:], x, y, phase, x.numel(), width, enable_fp_fusion=False)
    else:
        terms = _terms(compact, ct, base, x, y, precision, d0)
        dr, dc = delta.fmod(d0).split(1, dim=1)
        if y.is_floating_point():
            dr = torch.where(y == y.trunc(), dr, delta[:, :1])
        if x.is_floating_point():
            dc = torch.where(x == x.trunc(), dc, delta[:, 1:])
        phase = _direct_phase(dr*y + dc*x, d0)
    # Direct deposit has no dense (T,D,H,3) workspace or per-plane CSR list.
    # Limit the work per launch on large disks as well as the number of slices.
    chunk = min(4096, max(1, (1 << 26)//x.numel())) if method in ("scatter64", "factorized") else 512
    for start in range(0, len(ids), chunk):
        ix = ids[start:start+chunk].contiguous()
        slot = slots[start:start+chunk]
        j = post["j_top"][ix, slot]
        weights = post["p_top_q"][ix, slot]
        rho = post["rho_top"][ix, slot].clamp_min(1e-8)
        if method == "factorized":
            p = phase.new_empty((len(ix), 9))
            rotations = phase.new_empty((len(ix), 3, 2))
            _local_pose_terms[(triton.cdiv(len(ix), 64),)](
                weights.contiguous(), pairs.contiguous(), rb[ix].contiguous(),
                cone[j].contiguous(), p, rotations, len(ix), enable_fp_fusion=False)
        else:
            p = weights[:, pairs]
            left, right = rb[ix, :, :, None], cone[j, None, :, :]
            if method == "scatter64":
                left, right = left.double(), right.double()
            rotations = (left * right).sum(2).contiguous()
        _grid(acc, terms, p, phase, rho, ix, x, y, rotations, radius, method, workspace, group=group)
    _finish(acc, method, workspace)


@triton.jit
def _ht_tables(C, XY, Noise, R, Table, Bounds, K, D: tl.constexpr, KEEP: tl.constexpr,
               BLOCK: tl.constexpr):
    # The CTF carries no pose index. Reuse the input validation sync to certify
    # the support of *all* rotated points, even for non-orthogonal matrices.
    tile, n = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, BLOCK)
    k = tile*BLOCK + i
    valid = k < K
    x = tl.load(XY+2*k, valid, 0).to(tl.float64)
    y = tl.load(XY+2*k+1, valid, 0).to(tl.float64)
    tl.store(Table+n*K+k, _ctf64(C, n, x, y, D), valid)
    noise = tl.load(Noise+k, valid, 1.).to(tl.float64)
    bad = tl.max(((noise <= 0.) | ~(noise < float("inf"))).to(tl.int32), 0)
    row = R + 9*n*KEEP + 3*i
    a = tl.load(row, i < 3*KEEP, 0.).to(tl.float64)
    b = tl.load(row+1, i < 3*KEEP, 0.).to(tl.float64)
    # For every row of R[:, :2], |(Rk)_j|^2 <= ||row||^2 ||k||^2.
    bound = tl.max(x*x+y*y, 0)*tl.maximum(1., tl.max(a*a+b*b, 0))
    tl.store(Bounds+n*tl.num_programs(0)+tile, tl.where(bad != 0, float("inf"), bound))


@triton.jit
def _ht_deposit(Buf, bx, by, bz, tx, ty, tz, vr, vi, vd, valid, L, t,
                PARTS: tl.constexpr):
    side = 2*L+1
    sx = L+1
    row = (t % PARTS)*side + bz+L
    base = (row*side + by+L)*sx + bx
    for ez in tl.static_range(2):
        wz = tz if ez else 1.-tz
        for ey in tl.static_range(2):
            wyz = wz * (ty if ey else 1.-ty)
            for ex in tl.static_range(2):
                weight = wyz * (tx if ex else 1.-tx)
                addr = 3*(base + (ez*side+ey)*sx + ex)
                # beta=2. Only x=0 intersects this strictly interior disk.
                scale = weight * tl.where(bx+ex == 0, 2., 1.)
                ok = valid & (weight > 0.)
                tl.atomic_add(Buf+addr, scale*vr, ok, sem="relaxed")
                tl.atomic_add(Buf+addr+1, scale*vi, ok, sem="relaxed")
                tl.atomic_add(Buf+addr+2, scale*vd, ok, sem="relaxed")


@triton.jit
def _ht_combine(Buf, Num, Den, L, SIZE, D: tl.constexpr, PARTS: tl.constexpr,
                BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    ok = i < SIZE
    u = i % (L+1)
    row = i // (L+1)
    v = row % (2*L+1) - L
    w = row // (2*L+1) - L
    partner = SIZE - (L+1) - i  # Only used for x = 0.
    re = tl.full((BLOCK,), 0., tl.float64)
    im = tl.full((BLOCK,), 0., tl.float64)
    den = tl.full((BLOCK,), 0., tl.float64)
    for p in tl.static_range(PARTS):
        a = 3*(p*SIZE+i)
        b = 3*(p*SIZE+partner)
        paired = ok & (u == 0)
        re += tl.load(Buf+a, ok, 0.) + tl.load(Buf+b, paired, 0.)
        im += tl.load(Buf+a+1, ok, 0.) - tl.load(Buf+b+1, paired, 0.)
        den += tl.load(Buf+a+2, ok, 0.) + tl.load(Buf+b+2, paired, 0.)
    out = (((w+D) % D)*D + (v+D) % D)*(D//2+1)+u
    scale = tl.where(u == 0, .5, 1.)
    tl.store(Num+2*out, re*scale, ok)
    tl.store(Num+2*out+1, im*scale, ok)
    tl.store(Den+out, den*scale, ok)


@triton.jit
def _ht_statistics(Power, Score, E, S, K, T, TILES, ROWS: tl.constexpr):
    # Two different marginalizations. Neither changes the HT weighting.
    pid = tl.program_id(0)
    if pid < K:
        i = tl.arange(0, ROWS)
        v = tl.load(Power+i*K+pid, i < T, 0.)
        tl.store(E+pid, tl.sum(v, 0))
    else:
        t = (pid-K)*16 + tl.arange(0, 16)
        j = tl.arange(0, 8)
        a = tl.load(Score+t[:, None]*TILES+j[None, :],
                    (t[:, None] < T) & (j[None, :] < TILES), 0.)
        tl.store(S+t, tl.sum(a, 1), t < T)


@triton.jit
def _ht_axes(S, Table, D: tl.constexpr):
    # e^(i (x*sx + y*sy)) factors into two characters of the integer grid.
    t = tl.program_id(0)
    i = tl.arange(0, 64)
    a = tl.load(S+2*t+i//32).to(tl.float64)
    angle = (i % 32)*a * (2*tl.full((), math.pi, tl.float64)/D)
    tl.store(Table+t*128+2*i, libdevice.cos(angle))
    tl.store(Table+t*128+2*i+1, libdevice.sin(angle))


@triton.jit
def _ht_kernel(V, Y, XY, C, R, S, HT, Noise, Num, Den, Power, Score,
               K, N, START, D: tl.constexpr, KEEP: tl.constexpr, BLOCK: tl.constexpr,
               PARTS: tl.constexpr, L, TABLE: tl.constexpr, AXES: tl.constexpr):
    tile, t = tl.program_id(0), START + tl.program_id(1)
    n = t // KEEP
    k = tile*BLOCK + tl.arange(0, BLOCK)
    valid = k < K
    x = tl.load(XY+2*k, valid, 0).to(tl.float64)
    y = tl.load(XY+2*k+1, valid, 0).to(tl.float64)
    bx, by, bz, tx, ty, tz, flip = _cell(R, t, x, y)
    pr = tl.full((BLOCK,), 0., tl.float64)
    pi = tl.full((BLOCK,), 0., tl.float64)
    for ez in tl.static_range(2):
        wz = tz if ez == 1 else 1.0-tz
        for ey in tl.static_range(2):
            wyz = wz * (ty if ey == 1 else 1.0-ty)
            for ex in tl.static_range(2):
                a = wyz * (tx if ex == 1 else 1.0-tx)
                col = bx + ex
                addr = (((bz+ez+D) % D)*D + (by+ey+D) % D)*(D//2+1) + col
                ok = valid & (col <= D//2)
                pr += a*tl.load(V+2*addr, ok, 0.)
                pi += a*tl.load(V+2*addr+1, ok, 0.)
    dc = (x == 0.) & (y == 0.)
    if TABLE:
        c = tl.load(C+n*K+k, valid, 0.)
    else:
        c = _ctf64(C, n, x, y, D)
    pr *= c
    pi = tl.where(dc, 0., tl.where(flip, -pi, pi))*c
    if AXES:
        a = t*128 + 2*tl.abs(y).to(tl.int32)
        b = t*128 + 64 + 2*tl.abs(x).to(tl.int32)
        cy, sy = tl.load(S+a), tl.load(S+a+1)*tl.where(y < 0, -1., 1.)
        cx, sx = tl.load(S+b), tl.load(S+b+1)*tl.where(x < 0, -1., 1.)
        co, si = cx*cy-sx*sy, sx*cy+cx*sy
    else:
        phase = (tl.load(S+2*t)*y + tl.load(S+2*t+1)*x)*(2*tl.full((), math.pi, tl.float64)/D)
        co, si = libdevice.cos(phase), libdevice.sin(phase)
    i = 2*(n*K+k)
    yr, yi = tl.load(Y+i, valid, 0.), tl.load(Y+i+1, valid, 0.)
    ar, ai = yr*co-yi*si, yr*si+yi*co
    dr, di = pr-ar, pi-ai
    # The HT sum is averaged over particles. Only residual power retains DC.
    mass = tl.load(HT+t).to(tl.float64) / N
    inv = 1. / tl.load(Noise+k, valid, 1.).to(tl.float64)
    tl.store(Power+tl.program_id(1)*K+k, (dr*dr+di*di)*mass, valid)
    score = (2*(ar*pr+ai*pi)-pr*pr-pi*pi)*inv
    tl.store(Score+t*tl.num_programs(0)+tile, tl.sum(tl.where(valid & ~dc, score, 0.), 0))
    wc = mass*inv*c
    if PARTS > 0:
        _ht_deposit(Num, bx, by, bz, tx, ty, tz, wc*dr, wc*tl.where(flip, -di, di),
                    wc*c, valid & ~dc, L, t, PARTS)
    else:
        _scatter(Num, Den, bx, by, bz, tx, ty, tz, wc*dr, wc*tl.where(flip, -di, di),
                 wc*c, 2., valid & ~dc, D)


def ht_gradient(volume, compact, coords, ct, rotations, translations, ht_weights, noise_k,
                *, method="auto", parts=8):
    """Compute the gradient, row-sum normal, raw power and per-sample score.

    Auto optimizes the ROCm 128-box Top-15 schedule and otherwise uses fused.
    Fused is the original dense FP64 scatter. Shared hoists only the CTF
    and support/variance checks. Factorized adds partitioned compact scatter;
    axes also tabulates integer-grid shifts as separable phases.
    """
    n, k = compact.shape
    d, keep = len(volume), ht_weights.shape[1]
    if (volume.shape != (d, d, d//2+1) or d % 2 or coords.shape != (k, 2)
            or ct.shape != (n, 9) or rotations.shape != (n, keep, 3, 3)
            or translations.shape != (n, keep, 2) or ht_weights.shape != (n, keep)
            or noise_k.shape != (k,) or min(n, k, keep) == 0):
        raise ValueError("Incompatible HT input shapes")
    if method == "auto":
        method = "fused"
        if d == 128 and keep == 15 and torch.version.hip:
            # For small disks a single direct sin/cos pair per point is cheaper.
            method = "factorized" if k <= 3*128 else "axes"
    if method not in ("fused", "shared", "factorized", "axes") or parts not in (1, 2, 4, 8, 16):
        raise ValueError("Invalid HT method or partition count")
    tiles = triton.cdiv(k, 128)
    rr = rotations.reshape(-1, 3, 3).contiguous()
    ss = translations.reshape(-1, 2).contiguous()
    ht = ht_weights.flatten().contiguous()
    coords, noise_k, ct = coords.contiguous(), noise_k.contiguous(), ct.contiguous()
    dev = volume.device
    split = 0
    limit = 0
    table = ct
    # One 128-lane tile checks all rotation rows for a particle. The statistics
    # kernel accepts at most 8 frequency tiles in one unchunked batch.
    precompute = method != "fused" and 3*keep <= 128 and tiles <= 8 and n*keep <= 4096
    if precompute:
        ctf = torch.empty((n, k), device=dev, dtype=torch.float64)
        bounds = ctf.new_empty((n, tiles))
        _ht_tables[(tiles, n)](ct, coords, noise_k, rr, ctf, bounds, k, d, keep, 128,
                              num_warps=4, enable_fp_fusion=False)
        bound = bounds.max().item()
        if not math.isfinite(bound):
            raise ValueError("Noise variances must be finite and positive")
        # An extra lattice node guards integer boundaries and roundoff.
        extent = math.floor(math.sqrt(bound)) + 2
        table = ctf
        if method in ("axes", "factorized") and extent < d//2 and extent <= 25:
            limit, split = extent, parts
    elif not bool((torch.isfinite(noise_k) & (noise_k > 0)).all()):
        raise ValueError("Noise variances must be finite and positive")
    if split > 0:
        size = (2*limit+1)**2*(limit+1)
        buf = table.new_zeros((split, size, 3))
        num = torch.zeros_like(volume, memory_format=torch.contiguous_format)
        den = torch.zeros_like(volume.real, memory_format=torch.contiguous_format)
    else:
        num = torch.zeros(volume.shape, device=dev, dtype=torch.complex128)
        den = torch.zeros_like(num.real, memory_format=torch.contiguous_format)
        buf = torch.view_as_real(num)
    axes = method == "axes" and split > 0 and coords.dtype in (torch.int32, torch.int64)
    if axes:
        phase = table.new_empty((n*keep, 128))
        _ht_axes[(n*keep,)](ss, phase, d, num_warps=2, enable_fp_fusion=False)
        ss = phase
    score = torch.empty((n*keep, tiles), device=dev, dtype=torch.float64)
    chunk = n*keep if split else min(4096, max(1, (1 << 23)//k))
    power = None if split > 0 else score.new_zeros(k)
    for lo in range(0, n*keep, chunk):
        hi = min(n*keep, lo+chunk)
        block = score.new_empty((hi-lo, k))
        _ht_kernel[(tiles, hi-lo)](
            torch.view_as_real(volume.contiguous()), torch.view_as_real(compact.contiguous()),
            coords, table, rr, ss, ht, noise_k, buf, den, block, score, k, n, lo, d, keep, 128,
            split, limit, precompute, axes, num_warps=4, enable_fp_fusion=False)
        if not split:
            power.add_(block.sum(0))
    if split > 0:
        power = torch.empty(k, device=dev, dtype=torch.float32)
        cart = power.new_empty(n*keep)
        _ht_statistics[(k+triton.cdiv(n*keep, 16),)](
            block, score, power, cart, k, n*keep, tiles, max(128, triton.next_power_of_2(n*keep)),
            num_warps=4)
        _ht_combine[(triton.cdiv(size, 128),)](
            buf, torch.view_as_real(num), den, limit, size, d, split, 128, num_warps=4)
        return num, den, power, cart
    _symmetrize_backproject_kernel[(triton.cdiv(d*d, 256), 2)](
        torch.view_as_real(num), den, d, 256, num_warps=4)
    return (num.to(volume.dtype), den.to(volume.real.dtype), power.float(),
            score.sum(1).float())
