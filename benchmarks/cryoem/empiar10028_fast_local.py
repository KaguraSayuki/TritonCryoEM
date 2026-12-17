"""C1 EMPIAR-10028 local updates on full centered 5x5 and 7x7 stencils.

The compact disk can be in Morton order. Its integer frequencies are in the
original 360-pixel field of view, even when the destination grid is smaller.
Check the first 8 particles of each stage/half against the original gather.
"""
import math
import time

import torch
import triton
import triton.language as tl

from triton_cryoem import refinement_v2 as v2
from triton_cryoem import _mstep as m
from triton_cryoem._mstep import _cell, _scatter

D0 = 360
# FP32 source packing and coordinate arithmetic in the original CSR path.
MAX_REL_L2 = 1.e-4


@triton.jit
def _wide_deposit(A, B, P, H, Rho, Ids, X, Y, Frames, Hot, Num, Den, K,
                  D: tl.constexpr, PAIRS: tl.constexpr, L: tl.constexpr,
                  PARTS: tl.constexpr):
    # Contract the entire conditional shift distribution before a *single*
    # eight-corner deposit. Every opposite pair contributes to both moments.
    t = tl.program_id(1)
    k = tl.program_id(0)*128 + tl.arange(0, 128)
    valid = k < K
    x = tl.load(X+k, valid, 0).to(tl.int32)
    y = tl.load(Y+k, valid, 0).to(tl.int32)
    off = (2*PAIRS+1)*t
    re = tl.load(P+off+2*PAIRS) + tl.full((128,), 0., tl.float64)
    im = tl.full((128,), 0., tl.float64)
    for j in tl.static_range(PAIRS):
        re += tl.load(P+off+j)*tl.load(H+2*(j*K+k), valid, 0.)
        im += tl.load(P+off+PAIRS+j)*tl.load(H+2*(j*K+k)+1, valid, 0.)
    i = tl.load(Ids+t)*K + k
    br = tl.load(B+2*i, valid, 0.)
    bi = -tl.load(B+2*i+1, valid, 0.)
    vr, vi = br*re-bi*im, br*im+bi*re
    vd = tl.load(A+i, valid, 0.)*tl.load(Rho+t).to(tl.float64)
    bx, by, bz, tx, ty, tz, flip = _cell(Frames, t, x, y, 2)
    beta = tl.where((x == 0) & (y == 0), 1., 2.)
    _scatter(Num, Den, bx, by, bz, tx, ty, tz, vr, tl.where(flip, -vi, vi),
             vd, beta, valid, D, Hot, t, L, PARTS)


def _split_pairs(offsets):
    pairs = v2._cone_shift_pairs(offsets)
    if pairs is None:
        raise ValueError('Offsets must be distinct and symmetric about zero')
    n = len(offsets)//2
    padded = (len(pairs)-1)//2
    # Pair indices from the E step include power-of-two padding.
    return (pairs[:n].long(), pairs[padded:padded+n].long(), pairs[-1:].long())


def _moments(weights, indices):
    pos, neg, dc = indices
    a, b = weights[:, pos].double(), weights[:, neg].double()
    return torch.cat((a+b, a-b, weights[:, dc].double()), dim=1).contiguous()


class _Wide:
    def __init__(self, d, radius, offsets, x, y, *, d0=D0):
        if not 0 < radius < d//2 or d % 2:
            raise ValueError('Invalid reconstruction disk')
        # Morton order is valid if frequencies are independent and unique.
        # Verify once per stage before indexing the axis tables.
        kx, ky = x.cpu().long(), y.cpu().long()
        if (x.numel() == 0 or x.ndim != 1 or x.shape != y.shape or
                not ((kx > 0) | ((kx == 0) & (ky >= 0))).all() or
                not (kx*kx+ky*ky <= radius*radius).all() or
                torch.unique(kx*d+ky).numel() != x.numel()):
            raise ValueError('Expected canonical compact half-disk coordinates')
        self.d0 = int(d0)
        self.x, self.y = x.contiguous(), y.contiguous()
        self.radius = radius
        self.indices = _split_pairs(offsets)
        n = len(self.indices[0])
        delta = offsets[self.indices[0]].double()
        axes = m._axes(delta, self.d0, radius+1)
        self.phase = axes.new_empty((n, len(x), 2))
        m._offset_products[(triton.cdiv(len(x), 128), n)](
            axes, self.x, self.y, self.phase, len(x), radius+1, enable_fp_fusion=False)

    def __call__(self, acc, raw, rb, base, ct, cone, post, precision):
        ids, slots = torch.nonzero(post["active_rot"], as_tuple=True)
        ids = ids.contiguous()
        if not len(ids):
            return 0
        if (acc.mode != 'fp64' or not acc.num.is_contiguous() or
                not acc.den.is_contiguous() or post["p_top_q"].size(-1) != 2*len(self.phase)+1):
            raise ValueError("Unsupported accumulator or shift grid")
        width = self.radius+1
        axes = m._axes(base, self.d0, width)
        terms = m._terms(raw, ct, axes, self.x, self.y, precision, self.d0, width)
        p = _moments(post["p_top_q"][ids, slots], self.indices)
        rho = post["rho_top"][ids, slots].clamp_min(1.e-8).contiguous()
        selected = cone[post["j_top"][ids, slots], :, :2]
        frames = (rb[ids].double()[:, :, :, None]*selected.double()[:, None]).sum(2).contiguous()
        hot, limit = m._partitions(acc, self.radius, "factorized")
        k = len(self.x)
        # Keep launch sizes bounded on large disks.
        chunk = min(4096, max(1, (1 << 26)//k))
        for start in range(0, len(ids), chunk):
            s = slice(start, start+chunk)
            _wide_deposit[(triton.cdiv(k, 128), len(ids[s]))](
                *terms, p[s], self.phase, rho[s], ids[s], self.x, self.y, frames[s],
                hot, torch.view_as_real(acc.num), acc.den, k, acc.D, len(self.phase),
                limit, len(hot), enable_fp_fusion=False)
        m._finish(acc, "factorized", (hot, limit))
        return len(ids)


def _relative(a, b):
    norm = torch.linalg.vector_norm
    # Keep the temporary magnitude bounded even for 360^3.
    err = sum(norm(x-y).square() for x, y in zip(a.split(24), b.split(24)))
    return float(err.sqrt()/norm(b).clamp_min(1e-30))


def _check(d, radius, offsets, x, y, batch, *, d0=D0):
    raw, rb, base, ct, cone, post, precision = batch
    n = min(8, len(raw))
    subset = {k: v[:n] for k, v in post.items()}
    report = dict(particles=n, D=d, d0=int(d0), shell=radius, shifts=len(offsets), max_relative_l2=MAX_REL_L2,
                  method="legacy", num_relative_l2=None, den_relative_l2=None)
    try:
        baseline = v2.InVRAMAccumulator(d, raw.device)
        v2.accumulate_whitened_soft_mstep_batch(
            baseline, raw[:n], rb[:n], base[:n], ct[:n], cone, offsets, subset, x, y, precision,
            d0=d0, fourier_radius_cutoff=radius, method="legacy")
        fast = _Wide(d, radius, offsets, x, y, d0=d0)
        test = v2.InVRAMAccumulator(d, raw.device)
        fast(test, raw[:n], rb[:n], base[:n], ct[:n], cone, subset, precision)
        num = _relative(test.num, baseline.num)
        den = _relative(test.den, baseline.den)
        if not (math.isfinite(num) and math.isfinite(den)):
            raise FloatingPointError('Non-finite M-step comparison')
        report.update(num_relative_l2=num, den_relative_l2=den)
        if max(num, den) <= MAX_REL_L2:
            report["method"] = "factorized_wide"
            return fast, report
        report["fallback"] = "comparison error exceeds tolerance"
    except Exception as e:
        report["fallback"] = f"{type(e).__name__} {e}"[:500]
    return None, report


def probe_mstep(device="cuda", d=128, radius=40, half_width=3):
    """Optional single-batch check with synthetic, shuffled, independent spectra."""
    from triton_cryoem.ab_initio import fourier_coordinates, super_fibonacci_so3
    rng = torch.Generator().manual_seed(10028)
    xy = fourier_coordinates(d, radius)
    x, y = xy[torch.randperm(len(xy), generator=rng)].T.int().to(device)
    x, y = x.contiguous(), y.contiguous()
    raw = torch.randn(8, len(xy), dtype=torch.complex64, generator=rng).to(device)
    base = torch.randn(8, 2, generator=rng).to(device)
    ct = torch.tensor([[14200., 14900., .8, .0197, 2.7e7, .1, 1.34, 0., 0.]],
                      device=device).repeat(8, 1)
    rb = super_fibonacci_so3(8).to(device)
    cone, prior = v2.build_bcc_so3_cone_grid(1., 1.25, device=device)
    offsets = v2.build_shift_stencil(half_width, .35, device=device)
    scores = torch.randn(8, len(cone), len(offsets), generator=rng).to(device)
    post = v2.select_posterior_topk(scores, prior, enforce_mass_target=False)
    precision = torch.rand(len(xy), generator=rng).to(device)
    return _check(d, radius, offsets, x, y, (raw, rb, base, ct, cone, post, precision))[1]


def _finalize(acc, radius, reg):
    d = acc.D
    num, den = acc.finalize_fp64()
    pos = den[den > 0]
    lam = max(1.e-30, reg * (float(pos.median()) if pos.numel() else 1.))
    del pos
    k = torch.arange(d, device=den.device, dtype=torch.float64)
    f2 = torch.where(k < d//2, k, k-d).square()
    # Finalize in slabs so the denominator, radial window and complex ratio
    # do not each need a full-size FP64 scratch array.
    result = torch.empty(num.shape, device=num.device, dtype=torch.complex64)
    yz = f2[:, None] + f2[None, :d//2+1]
    for lo in range(0, d, 24):
        s = slice(lo, lo+24)
        rad = (f2[s, None, None] + yz).sqrt()
        u = ((radius+2-rad)/3.).clamp(0., 1.)
        taper = .5 - .5*torch.cos(math.pi*u)
        result[s] = (num[s]/(den[s]+lam)) * taper * (den[s]>0)
    from scipy import fft
    real = fft.fftshift(fft.irfftn(result.cpu().numpy(), workers=2))
    return result, torch.from_numpy(real)


def run_local_cone_em_stage_half(
    streamer, V_ref, R_curr, S_curr, CTF_curr, inv_nu_shells,
    D_next, r_align, r_recon, step_deg, cone_deg, sh_hw, sh_step_px, device,
    r_align_min=1, sigma_rot_deg=None, sigma_shift_px=None, batch_size=128,
    tau_reg_scale=.02, p_start=0, p_end=None, init_acc_state=None, finalize=True,
    d0=D0,
):
    """Drop-in half-stage using the original 80S pose and posterior rules."""
    t0 = time.perf_counter()
    ka = streamer.count_for_radius(r_align)
    kr = streamer.count_for_radius(r_recon)
    if not 0 < r_align <= r_recon or r_align >= len(V_ref)//2:
        raise ValueError("Invalid 80S alignment band")
    x, y = [streamer.tbl[key][:kr].to(device=device, dtype=torch.int32).contiguous()
            for key in ('kx', 'ky')]
    shell = streamer.tbl['shell_r'][:kr].to(device=device, dtype=torch.long)
    precision = inv_nu_shells[shell.clamp(0, len(inv_nu_shells)-1)].contiguous()
    # The Morton prefix may extend past the requested cutoff (e.g. 28 -> 40).
    rad = (x[:ka].float().square()+y[:ka].float().square()).sqrt()
    beta = streamer.tbl['beta'][:ka].to(device=device, dtype=torch.float32)
    w = beta*precision[:ka]*((rad>0) & (rad<=r_align))
    if r_align_min > 1:
        w *= .5 - .5*torch.cos(math.pi*((rad-r_align_min+2.)/4.).clamp(0., 1.))
    cone, prior = v2.build_bcc_so3_cone_grid(step_deg, cone_deg, device=device)
    if sigma_rot_deg is not None and sigma_rot_deg > 0:
        trace = cone.diagonal(dim1=1, dim2=2).sum(1)
        angle = torch.acos(((trace-1)*.5).clamp(-1., 1.))*(180./math.pi)
        prior = prior - .5*(angle/sigma_rot_deg).square()
    offsets = v2.build_shift_stencil(sh_hw, sh_step_px, device=device)
    shift_prior = None
    if sigma_shift_px is not None and sigma_shift_px > 0:
        shift_prior = -.5 * (offsets.square().sum(1)/sigma_shift_px**2)

    R_next, S_next = R_curr.clone(), S_curr.clone()
    end = streamer.N if p_end is None else min(p_end, streamer.N)
    if end <= p_start:
        raise ValueError("Empty 80S half-set partition")
    report = {}
    first = True
    while True:
        io_sec = t_e = t_m = previous = 0.
        active, least = 0, 1.
        acc = v2.InVRAMAccumulator(D_next, device=device)
        if init_acc_state is not None:
            a = init_acc_state
            acc.num.copy_(a['num'])
            acc.den.copy_(a['den'])
            R_next, S_next = a['R_next'].clone(), a['S_next'].clone()
            active, least = int(a['total_active_rot']), float(a['min_retained_mass_raw'])
            io_sec, previous = a['io_sec'], a['wall_sec']
            t_e, t_m = a['gpu_estep_ms']*.001, a['gpu_mstep_ms']*.001
        fast = None
        retry = False
        for start in range(p_start, end, batch_size):
            i = slice(start, min(end, start+batch_size))
            tic = time.perf_counter()
            raw = streamer.read_compact_batch(start, i.stop, kr, device)
            io_sec += time.perf_counter()-tic
            rb, ss, ct = (z[i].to(device).contiguous() for z in (R_curr, S_curr, CTF_curr))
            torch.cuda.synchronize(device)
            tic = time.perf_counter()
            scores = v2.triton_estep_local_cone(V_ref, raw[:, :ka].contiguous(), rb, ss, ct,
                         cone, offsets, x[:ka], y[:ka], w, d0=d0, paired_shifts=True)
            post = v2.select_posterior_topk(scores, prior, mass_target=.995, max_rot_keep=8,
                        log_prior_shift=shift_prior, enforce_mass_target=False)
            del scores
            torch.cuda.synchronize(device)
            t_e += time.perf_counter()-tic
            if first:
                tick = time.perf_counter()
                fast, report = _check(D_next, r_recon, offsets, x, y,
                                      (raw, rb, ss, ct, cone, post, precision), d0=d0)
                report['check_seconds'] = round(time.perf_counter()-tick, 4)
                first = False
            tick = time.perf_counter()
            if fast is None:
                count = v2.accumulate_whitened_soft_mstep_batch(
                    acc, raw, rb, ss, ct, cone, offsets, post, x, y, precision,
                    d0=d0, fourier_radius_cutoff=float(r_recon), method="legacy")
            else:
                try:
                    count = fast(acc, raw, rb, ss, ct, cone, post, precision)
                    torch.cuda.synchronize(device)
                except Exception as e:
                    # Never deposit a batch twice after a partial scatter.
                    # Replay this partition from its pristine accumulator.
                    report.update(method='legacy', fallback=f"{type(e).__name__} {e}"[:500],
                                  replay_from=p_start, failed_at=start)
                    retry = True
                    break
            torch.cuda.synchronize(device)
            t_m += time.perf_counter()-tick
            active += count
            least = min(least, float(post['retained_mass'].min()))
            R_next[i] = (rb[:, :, :, None] * cone[post['best_j']][:, None]).sum(2).cpu()
            S_next[i] = (ss + offsets[post['best_q']]).cpu()
            del raw, post
        if not retry:
            break
        del acc, fast, raw, post
        torch.cuda.empty_cache()

    wall = previous + time.perf_counter()-t0
    if not finalize:
        return dict(num=acc.num.cpu(), den=acc.den.cpu(), R_next=R_next, S_next=S_next,
                    total_active_rot=active, min_retained_mass_raw=least, min_mass=least,
                    io_sec=io_sec, gpu_estep_ms=t_e*1000, gpu_mstep_ms=t_m*1000, wall_sec=wall,
                    mstep_check=report)
    vf, vr = _finalize(acc, r_recon, tau_reg_scale)
    info = dict(M_rot=len(cone), M_shift=len(offsets), mean_retained_rotations=round(active/end, 3),
                min_retained_mass=round(least, 6), wall_sec=round(wall, 3), io_sec=round(io_sec, 3),
                gpu_estep_sec=round(t_e, 3), gpu_mstep_sec=round(t_m, 3),
                estep="paired", mstep_check=report)
    return R_next, S_next, vf, vr, info
