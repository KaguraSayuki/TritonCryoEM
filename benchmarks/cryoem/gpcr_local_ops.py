"""D0-parameterized local refinement, defocus polish, noise estimation, and Phase 1 trainer for GPCR (D0=320)."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import triton

from benchmarks.cryoem.empiar10028_fast_local import _finalize, _moments, _relative, _split_pairs, _wide_deposit
from benchmarks.cryoem.jitter4 import conditional as cond
from triton_cryoem import _mstep as m
from triton_cryoem import refinement_v2 as v2
from triton_cryoem.ab_initio import fourier_coordinates, project_fourier
from triton_cryoem.bayesian import regularized_gradient_step, strict_lowpass
from triton_cryoem.class2d import box_outer_window
from triton_cryoem.micelle import (
    AnnularMicelleDeflator,
    _orthonormalize_small as _orthonormalize_small_gpu,
    diagnose_micelle_spectrum,
)
from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer
from triton_cryoem.postprocess import (
    _cosine_taper,
    apply_mask_and_wiener as apply_mask_and_wiener_gpu,
    build_half_solvent_mask,
    compute_gold_standard_wiener_filter,
)
from triton_cryoem_kernels import _prepare_ctf, triton_project_v2

MAX_REL_L2 = 1.0e-4


class WideDeposit:
    """Factorized FP64 wide-stencil M-step depositor parameterized by native box size d0."""

    def __init__(self, d: int, radius: int, offsets: torch.Tensor, x: torch.Tensor, y: torch.Tensor, *, d0: int):
        if not 0 < radius < d // 2 or d % 2:
            raise ValueError("Invalid reconstruction disk")
        kx, ky = x.cpu().long(), y.cpu().long()
        if (
            x.numel() == 0
            or x.ndim != 1
            or x.shape != y.shape
            or not ((kx > 0) | ((kx == 0) & (ky >= 0))).all()
            or not (kx * kx + ky * ky <= radius * radius).all()
            or torch.unique(kx * d + ky).numel() != x.numel()
        ):
            raise ValueError("Expected canonical compact half-disk coordinates")
        self.d0 = int(d0)
        self.x, self.y = x.contiguous(), y.contiguous()
        self.radius = int(radius)
        self.indices = _split_pairs(offsets)
        n = len(self.indices[0])
        delta = offsets[self.indices[0]].double()
        axes = m._axes(delta, self.d0, self.radius + 1)
        self.phase = axes.new_empty((n, len(x), 2))
        m._offset_products[(triton.cdiv(len(x), 128), n)](
            axes, self.x, self.y, self.phase, len(x), self.radius + 1, enable_fp_fusion=False
        )

    def __call__(self, acc, raw, rb, base, ct, cone, post, precision):
        ids, slots = torch.nonzero(post["active_rot"], as_tuple=True)
        ids = ids.contiguous()
        if not len(ids):
            return 0
        if (
            acc.mode != "fp64"
            or not acc.num.is_contiguous()
            or not acc.den.is_contiguous()
            or post["p_top_q"].size(-1) != 2 * len(self.phase) + 1
        ):
            raise ValueError("Unsupported accumulator or shift grid")
        width = self.radius + 1
        axes = m._axes(base, self.d0, width)
        terms = m._terms(raw, ct, axes, self.x, self.y, precision, self.d0, width)
        p = _moments(post["p_top_q"][ids, slots], self.indices)
        rho = post["rho_top"][ids, slots].clamp_min(1.0e-8).contiguous()
        selected = cone[post["j_top"][ids, slots], :, :2]
        frames = (rb[ids].double()[:, :, :, None] * selected.double()[:, None]).sum(2).contiguous()
        hot, limit = m._partitions(acc, self.radius, "factorized")
        k = len(self.x)
        chunk = min(4096, max(1, (1 << 26) // k))
        for start in range(0, len(ids), chunk):
            s = slice(start, start + chunk)
            _wide_deposit[(triton.cdiv(k, 128), len(ids[s]))](
                *terms,
                p[s],
                self.phase,
                rho[s],
                ids[s],
                self.x,
                self.y,
                frames[s],
                hot,
                torch.view_as_real(acc.num),
                acc.den,
                k,
                acc.D,
                len(self.phase),
                limit,
                len(hot),
                enable_fp_fusion=False,
            )
        m._finish(acc, "factorized", (hot, limit))
        return len(ids)


def _check_wide(d: int, radius: int, offsets: torch.Tensor, x: torch.Tensor, y: torch.Tensor, batch, *, d0: int):
    raw, rb, base, ct, cone, post, precision = batch
    n = min(8, len(raw))
    subset = {k: v[:n] for k, v in post.items()}
    report = dict(
        particles=n,
        D=d,
        d0=d0,
        shell=radius,
        shifts=len(offsets),
        max_relative_l2=MAX_REL_L2,
        method="legacy",
        num_relative_l2=None,
        den_relative_l2=None,
    )
    try:
        baseline = v2.InVRAMAccumulator(d, raw.device)
        v2.accumulate_whitened_soft_mstep_batch(
            baseline,
            raw[:n],
            rb[:n],
            base[:n],
            ct[:n],
            cone,
            offsets,
            subset,
            x,
            y,
            precision,
            d0=d0,
            fourier_radius_cutoff=radius,
            method="legacy",
        )
        fast = WideDeposit(d, radius, offsets, x, y, d0=d0)
        test = v2.InVRAMAccumulator(d, raw.device)
        fast(test, raw[:n], rb[:n], base[:n], ct[:n], cone, subset, precision)
        num = _relative(test.num, baseline.num)
        den = _relative(test.den, baseline.den)
        if not (math.isfinite(num) and math.isfinite(den)):
            raise FloatingPointError("Non-finite M-step comparison")
        report.update(num_relative_l2=num, den_relative_l2=den)
        if max(num, den) <= MAX_REL_L2:
            report["method"] = "factorized_wide"
            return fast, report
        report["fallback"] = "comparison error exceeds tolerance"
    except Exception as exc:
        report["fallback"] = f"{type(exc).__name__} {exc}"[:500]
    return None, report


def estimate_half_shell_noise_variance_d0(
    streamer,
    V_ref: torch.Tensor,
    R_curr: torch.Tensor,
    S_curr: torch.Tensor,
    CTF_curr: torch.Tensor,
    r_est: int,
    device: torch.device,
    *,
    d0: int,
    sample_particles: int = 4096,
    batch_size: int = 128,
) -> torch.Tensor:
    """Signal-subtracted residual shell power nu_h(r) for arbitrary native box size d0."""
    k_cnt = streamer.count_for_radius(r_est)
    kx = streamer.tbl["kx"][:k_cnt].to(device=device, dtype=torch.int32)
    ky = streamer.tbl["ky"][:k_cnt].to(device=device, dtype=torch.int32)
    beta = streamer.tbl["beta"][:k_cnt].to(device=device, dtype=torch.float32)
    sh_k = streamer.tbl["shell_r"][:k_cnt].to(device=device, dtype=torch.long).clamp(0, d0 // 2)

    d_vol = int(V_ref.shape[0])
    h_vol = d_vol // 2 + 1
    half_dv = d_vol // 2
    valid_m = (
        (kx < h_vol)
        & (ky >= -half_dv)
        & (ky < half_dv)
        & ((kx.to(torch.float32) ** 2 + ky.to(torch.float32) ** 2) <= float(r_est * r_est))
    )
    valid_idx = torch.nonzero(valid_m, as_tuple=False).squeeze(1)
    kx = kx[valid_idx].contiguous()
    ky = ky[valid_idx].contiguous()
    beta = beta[valid_idx].contiguous()
    sh_k = sh_k[valid_idx].contiguous()

    r_vol = torch.remainder(ky, d_vol).to(torch.long)
    c_vol = kx.to(torch.long)
    flat_vol = r_vol * h_vol + c_vol

    num_sh = torch.zeros((d0 // 2 + 1,), dtype=torch.float64, device=device)
    den_sh = torch.zeros((d0 // 2 + 1,), dtype=torch.float64, device=device)

    step_stride = max(1, streamer.N // max(sample_particles, batch_size))
    sampled = 0
    for i0 in range(0, streamer.N, batch_size * step_stride):
        i1 = min(i0 + batch_size, streamer.N)
        if i1 <= i0:
            continue
        Y_b = streamer.read_compact_batch(i0, i1, k_cnt, device)[:, valid_idx].contiguous()
        R_b = R_curr[i0:i1].to(device)
        S_b = S_curr[i0:i1].to(device) * (float(d_vol) / float(d0))
        C_b = CTF_curr[i0:i1].to(device)

        S_grid = triton_project_v2(
            V_ref, R_b, fourier_radius_cutoff=float(min(r_est, d_vol // 2 - 1)), shifts=S_b, interpolation="linear"
        )
        S_comp = S_grid.reshape(i1 - i0, -1)[:, flat_vol]

        coeff = _prepare_ctf(C_b.contiguous(), d0)
        kxf = kx.to(torch.float32)[None, :]
        kyf = ky.to(torch.float32)[None, :]
        u = kxf * kxf + kyf * kyf
        chi = (
            coeff[:, 0:1] * (kxf * kxf)
            + coeff[:, 1:2] * (kxf * kyf)
            + coeff[:, 2:3] * (kyf * kyf)
            - coeff[:, 3:4] * (u * u)
            + coeff[:, 5:6]
        )
        ctf_v = -torch.exp(-coeff[:, 4:5] * u) * (coeff[:, 6:7] * torch.sin(chi) + coeff[:, 7:8] * torch.cos(chi))

        res2 = ((Y_b - S_comp * ctf_v).abs() ** 2).to(torch.float64)
        b64 = beta.to(torch.float64)
        b64[0] = 0.0
        weighted = (res2 * b64[None, :]).sum(dim=0)
        num_sh.scatter_add_(0, sh_k, weighted)
        den_sh.scatter_add_(0, sh_k, b64 * float(i1 - i0))
        sampled += i1 - i0
        if sampled >= sample_particles:
            break

    raw_nu = num_sh / den_sh.clamp(min=1.0)
    pos = raw_nu[raw_nu > 0]
    med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
    raw_nu = torch.where(den_sh > 0, raw_nu, torch.full_like(raw_nu, med))
    nu_np = raw_nu.cpu().numpy()
    nu_pad = np.pad(nu_np, (1, 1), mode="edge")
    nu_smooth = (nu_pad[:-2] + nu_pad[1:-1] + nu_pad[2:]) / 3.0
    nu_smooth = np.maximum(nu_smooth, 1e-4 * med)
    return torch.from_numpy(nu_smooth.astype(np.float32)).to(device)


def reconstruct_half_compact_d0(
    streamer,
    R_curr: torch.Tensor,
    S_curr: torch.Tensor,
    CTF_curr: torch.Tensor,
    inv_nu_shells: torch.Tensor,
    D_vol: int,
    r_recon: int,
    device: torch.device,
    *,
    d0: int,
    batch_size: int = 128,
    max_shell_r: int | None = None,
    tau_reg_scale: float = 0.02,
):
    t_w0 = time.perf_counter()
    gpu_ms = 0.0
    io_sec = 0.0
    k_rec = streamer.count_for_radius(r_recon)
    kx = streamer.tbl["kx"][:k_rec].to(device=device, dtype=torch.int32)
    ky = streamer.tbl["ky"][:k_rec].to(device=device, dtype=torch.int32)
    sh_k = streamer.tbl["shell_r"][:k_rec].to(device=device, dtype=torch.long).clamp(0, inv_nu_shells.numel() - 1)
    inv_nu_k = inv_nu_shells[sh_k].contiguous()

    acc = v2.InVRAMAccumulator(D=D_vol, device=device, mode="fp64")
    q_id = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
    sh_zero = torch.zeros((1, 2), device=device, dtype=torch.float32)

    for i0 in range(0, streamer.N, batch_size):
        i1 = min(i0 + batch_size, streamer.N)
        B = i1 - i0
        t_io0 = time.perf_counter()
        Y_b = streamer.read_compact_batch(i0, i1, k_rec, device)
        io_sec += time.perf_counter() - t_io0

        R_b = R_curr[i0:i1].to(device)
        S_b = S_curr[i0:i1].to(device)
        C_b = CTF_curr[i0:i1].to(device)
        post_id = {
            "j_top": torch.zeros((B, 1), device=device, dtype=torch.long),
            "active_rot": torch.ones((B, 1), device=device, dtype=torch.bool),
            "p_top_q": torch.ones((B, 1, 1), device=device, dtype=torch.float32),
            "rho_top": torch.ones((B, 1), device=device, dtype=torch.float32),
        }
        torch.cuda.synchronize(device)
        tg0 = time.perf_counter()
        v2.accumulate_whitened_soft_mstep_batch(
            acc,
            Y_b,
            R_b,
            S_b,
            C_b,
            q_id,
            sh_zero,
            post_id,
            kx,
            ky,
            inv_nu_k,
            d0=d0,
            fourier_radius_cutoff=float(r_recon),
        )
        torch.cuda.synchronize(device)
        gpu_ms += (time.perf_counter() - tg0) * 1000.0

    v_c64, v_real = _finalize(acc, max_shell_r if max_shell_r is not None else r_recon, tau_reg_scale)
    del acc
    return v_c64, v_real, {
        "wall_sec": round(time.perf_counter() - t_w0, 3),
        "io_sec": round(io_sec, 3),
        "gpu_mstep_sec": round(gpu_ms / 1000.0, 3),
    }


def run_defocus_polish_half_d0(
    streamer,
    V_ref: torch.Tensor,
    R_curr: torch.Tensor,
    S_curr: torch.Tensor,
    CTF_curr: torch.Tensor,
    inv_nu_shells: torch.Tensor,
    device: torch.device,
    *,
    d0: int,
    r_min: int | None = None,
    r_max: int | None = None,
    sigma_df_A: float = 200.0,
    batch_size: int = 96,
):
    t0 = time.perf_counter()
    gpu_ms = 0.0
    apix = float(CTF_curr[0, 6].item())
    fov = float(d0) * apix
    if r_min is None:
        r_min = max(8, int(round(fov / 8.0)))
    if r_max is None:
        r_max = min(d0 // 2 - 2, max(r_min + 8, int(round(fov / 2.2))))
    k_cnt = streamer.count_for_radius(r_max)
    kx = streamer.tbl["kx"][:k_cnt].to(device=device, dtype=torch.int32)
    ky = streamer.tbl["ky"][:k_cnt].to(device=device, dtype=torch.int32)
    beta = streamer.tbl["beta"][:k_cnt].to(device=device, dtype=torch.float32)
    sh_k = streamer.tbl["shell_r"][:k_cnt].to(device=device, dtype=torch.long).clamp(0, inv_nu_shells.numel() - 1)

    rad_k = torch.sqrt(kx.to(torch.float32) ** 2 + ky.to(torch.float32) ** 2)
    t_on = torch.clamp((rad_k - float(r_min - 2)) / 4.0, 0.0, 1.0)
    t_off = torch.clamp((float(r_max + 2) - rad_k) / 4.0, 0.0, 1.0)
    gate = (0.5 - 0.5 * torch.cos(math.pi * t_on)) * (0.5 - 0.5 * torch.cos(math.pi * t_off))
    gate[0] = 0.0
    w_k = (beta * gate * inv_nu_shells[sh_k]).contiguous()

    ddf_grid = torch.linspace(-500.0, 500.0, 41, device=device, dtype=torch.float32)
    prior_pen = (ddf_grid / sigma_df_A) ** 2

    CTF_new = CTF_curr.clone()
    deltas_all = []
    for i0 in range(0, streamer.N, batch_size):
        i1 = min(i0 + batch_size, streamer.N)
        Y_b = streamer.read_compact_batch(i0, i1, k_cnt, device)
        R_b = R_curr[i0:i1].to(device)
        S_b = S_curr[i0:i1].to(device)
        C_b = CTF_curr[i0:i1].to(device)

        torch.cuda.synchronize(device)
        tg0 = time.perf_counter()
        scores = v2.triton_refine_defocus_1d(V_ref, Y_b, R_b, S_b, C_b, ddf_grid, kx, ky, w_k, d0=d0)
        q_obj = scores + prior_pen[None, :]
        best_ddf = ddf_grid[torch.argmin(q_obj, dim=-1)]
        torch.cuda.synchronize(device)
        gpu_ms += (time.perf_counter() - tg0) * 1000.0

        ddf_cpu = best_ddf.cpu()
        CTF_new[i0:i1, 0] += ddf_cpu
        CTF_new[i0:i1, 1] += ddf_cpu
        deltas_all.append(ddf_cpu)

    d_cat = torch.cat(deltas_all)
    return CTF_new, {
        "wall_sec": round(time.perf_counter() - t0, 3),
        "gpu_defocus_sec": round(gpu_ms / 1000.0, 3),
        "median_abs_ddf_A": round(float(d_cat.abs().median().item()), 2),
        "rms_ddf_A": round(float(torch.sqrt((d_cat ** 2).mean()).item()), 2),
    }


def run_local_cone_em_stage_half_d0(
    streamer,
    V_ref: torch.Tensor,
    R_curr: torch.Tensor,
    S_curr: torch.Tensor,
    CTF_curr: torch.Tensor,
    inv_nu_shells: torch.Tensor,
    D_next: int,
    r_align: int,
    r_recon: int,
    step_deg: float,
    cone_deg: float,
    sh_hw: int,
    sh_step_px: float,
    device: torch.device,
    *,
    d0: int,
    r_align_min: int = 1,
    sigma_rot_deg: float | None = None,
    sigma_shift_px: float | None = None,
    batch_size: int = 128,
    tau_reg_scale: float = 0.02,
    micelle_fov: float | None = None,
    max_rot_keep: int = 8,
):
    t0 = time.perf_counter()
    ka = streamer.count_for_radius(r_align)
    kr = streamer.count_for_radius(r_recon)
    if not 0 < r_align <= r_recon or r_align >= len(V_ref) // 2:
        raise ValueError("Invalid alignment band")
    x_raw, y_raw = [streamer.tbl[key][:kr].to(device=device, dtype=torch.int32).contiguous() for key in ("kx", "ky")]
    shell_raw = streamer.tbl["shell_r"][:kr].to(device=device, dtype=torch.long)
    precision_raw = inv_nu_shells[shell_raw.clamp(0, len(inv_nu_shells) - 1)].contiguous()
    # Filter to exact r_recon disk when r_recon falls between compact tier boundaries so WideDeposit stays active.
    rec_mask = (x_raw.long().square() + y_raw.long().square()) <= int(r_recon) * int(r_recon)
    rec_idx = None if bool(rec_mask.all()) else torch.nonzero(rec_mask, as_tuple=False).squeeze(1).contiguous()
    x = x_raw if rec_idx is None else x_raw.index_select(0, rec_idx).contiguous()
    y = y_raw if rec_idx is None else y_raw.index_select(0, rec_idx).contiguous()
    precision = precision_raw if rec_idx is None else precision_raw.index_select(0, rec_idx).contiguous()
    rad = (x_raw[:ka].float().square() + y_raw[:ka].float().square()).sqrt()
    beta = streamer.tbl["beta"][:ka].to(device=device, dtype=torch.float32)
    w = beta * precision_raw[:ka] * ((rad > 0) & (rad <= r_align))
    if r_align_min > 1:
        w *= 0.5 - 0.5 * torch.cos(math.pi * ((rad - r_align_min + 2.0) / 4.0).clamp(0.0, 1.0))

    deflator = None
    if micelle_fov is not None:
        r_lo_mic = max(2, int(round(micelle_fov / 50.0)))
        r_hi_mic = int(round(micelle_fov / 16.0))
        if r_align >= r_lo_mic and r_align_min < r_hi_mic:
            # Zero ultra-low frequencies (> 50 A) and deflate Rank-5 multipole micelle modes across 16-50 A.
            w = torch.where(rad.round().long() < r_lo_mic, torch.zeros_like(w), w)
            cand = AnnularMicelleDeflator(V_ref, x_raw[:ka], y_raw[:ka], w, d0=d0, fov=micelle_fov)
            if cand.active:
                deflator = cand

    cone, prior = v2.build_bcc_so3_cone_grid(step_deg, cone_deg, device=device)
    if sigma_rot_deg is not None and sigma_rot_deg > 0:
        trace = cone.diagonal(dim1=1, dim2=2).sum(1)
        angle = torch.acos(((trace - 1) * 0.5).clamp(-1.0, 1.0)) * (180.0 / math.pi)
        prior = prior - 0.5 * (angle / sigma_rot_deg).square()
    offsets = v2.build_shift_stencil(sh_hw, sh_step_px, device=device)
    shift_prior = None
    if sigma_shift_px is not None and sigma_shift_px > 0:
        shift_prior = -0.5 * (offsets.square().sum(1) / sigma_shift_px ** 2)

    R_next, S_next = R_curr.clone(), S_curr.clone()
    end = streamer.N
    report = {}
    first = True
    while True:
        io_sec = t_e = t_m = 0.0
        active, least = 0, 1.0
        acc = v2.InVRAMAccumulator(D_next, device=device)
        fast = None
        retry = False
        for start in range(0, end, batch_size):
            i = slice(start, min(end, start + batch_size))
            tic = time.perf_counter()
            raw_full = streamer.read_compact_batch(start, i.stop, kr, device)
            io_sec += time.perf_counter() - tic
            raw_al = raw_full[:, :ka].contiguous()
            raw = raw_full if rec_idx is None else raw_full.index_select(1, rec_idx).contiguous()
            del raw_full
            rb, ss, ct = (z[i].to(device).contiguous() for z in (R_curr, S_curr, CTF_curr))
            torch.cuda.synchronize(device)
            tic = time.perf_counter()
            scores = v2.triton_estep_local_cone(
                V_ref, raw_al, rb, ss, ct, cone, offsets, x_raw[:ka], y_raw[:ka], w, d0=d0, paired_shifts=True
            )
            if deflator is not None:
                scores = deflator.deflate_scores(scores, raw_al, rb, ss, ct, cone, offsets)
            del raw_al
            post = v2.select_posterior_topk(
                scores,
                prior,
                mass_target=0.995,
                max_rot_keep=max_rot_keep,
                log_prior_shift=shift_prior,
                enforce_mass_target=False,
            )
            del scores
            torch.cuda.synchronize(device)
            t_e += time.perf_counter() - tic
            if first:
                tick = time.perf_counter()
                fast, report = _check_wide(
                    D_next, r_recon, offsets, x, y, (raw, rb, ss, ct, cone, post, precision), d0=d0
                )
                report["check_seconds"] = round(time.perf_counter() - tick, 4)
                first = False
            tick = time.perf_counter()
            if fast is None:
                count = v2.accumulate_whitened_soft_mstep_batch(
                    acc, raw, rb, ss, ct, cone, offsets, post, x, y, precision,
                    d0=d0, fourier_radius_cutoff=float(r_recon), method="legacy",
                )
            else:
                try:
                    count = fast(acc, raw, rb, ss, ct, cone, post, precision)
                    torch.cuda.synchronize(device)
                except Exception as exc:
                    report.update(method="legacy", fallback=f"{type(exc).__name__} {exc}"[:500], failed_at=start)
                    retry = True
                    break
            torch.cuda.synchronize(device)
            t_m += time.perf_counter() - tick
            active += count
            least = min(least, float(post["retained_mass"].min()))
            R_next[i] = (rb[:, :, :, None] * cone[post["best_j"]][:, None]).sum(2).cpu()
            S_next[i] = (ss + offsets[post["best_q"]]).cpu()
            del raw, post
        if not retry:
            break
        del acc, fast
        torch.cuda.empty_cache()

    wall = time.perf_counter() - t0
    vf, vr = _finalize(acc, r_recon, tau_reg_scale)
    info = dict(
        M_rot=len(cone),
        M_shift=len(offsets),
        mean_retained_rotations=round(active / end, 3),
        min_retained_mass=round(least, 6),
        wall_sec=round(wall, 3),
        io_sec=round(io_sec, 3),
        gpu_estep_sec=round(t_e, 3),
        gpu_mstep_sec=round(t_m, 3),
        estep="paired+annular_pi_n" if deflator is not None else "paired",
        micelle_deflation=dict(
            active=deflator is not None,
            r_band=[deflator.r_lo, deflator.r_hi] if deflator is not None else None,
            k_mic=deflator.k_mic if deflator is not None else 0,
        ),
        mstep_check=report,
    )
    return R_next, S_next, vf, vr, info


def phase1_settings(n_total: int, *, fov: float, q: int = 9, limit: int = 20, batch: int = 128, seed: int = 10786):
    if q not in (9, 49):
        raise ValueError("Expected Q=9 or Q=49")
    if not (12 <= int(limit) <= 32):
        raise ValueError("Expected Phase 1 cutoff shell in [12, 32]")
    batches = math.ceil(n_total / batch)
    # Partition pass 1 across 4 progressively wider shells up to min(16, limit).
    s_top = min(16, int(limit))
    b0 = max(1, round(batches * 0.20))
    b1 = max(1, round(batches * 0.23))
    b2 = max(1, round(batches * 0.26))
    b3 = max(1, batches - b0 - b1 - b2)
    pass1 = ((min(6, s_top), 512, b0), (min(9, s_top), 1024, b1), (min(12, s_top), 2048, b2), (s_top, 3072, b3))
    if int(limit) <= 16:
        schedule = pass1
        passes = 1
    else:
        schedule = pass1 + ((int(limit), 4096, batches),)
        passes = 2
    return dict(
        steps=sum(c for _, _, c in schedule),
        batch=batch,
        volume_size=128,
        buckets=schedule,
        angle_nodes=256,
        quadrature=q,
        samples=15,
        mask_E_px=(36, 48),
        prior_sigma=3.6,
        extent=12.0,
        local_step=1.0,
        ctf_apix=fov / 128.0,
        fov=fov,
        initialization="C1 white noise",
        seed=seed,
        pass_count=passes,
        shared_seed_shell=limit,
        shared_limit_A=fov / limit,
    )


def train_phase1_gpcr(streams, states, out, prog, save, load, atomic, save_mrc, ct128, plan, *, probe: bool = False):
    D, K, Q_MAX = 128, 15, 49
    q = int(plan["quadrature"])
    limit = int(plan["shared_seed_shell"])
    batch_size = int(plan["batch"])
    fov = float(plan["fov"])
    sigma = float(plan["prior_sigma"])
    extent = float(plan["extent"])
    local_step = float(plan["local_step"])
    mask_px = tuple(plan["mask_E_px"])
    seed = int(plan["seed"])
    passes = int(plan["pass_count"])

    path = out / "phase1_seed.pt"
    if not probe and path.exists():
        return
    if (D, K, Q_MAX) != (cond.D, cond.K, cond.Q):
        raise ValueError("Different conditional estimator layout")

    start = time.perf_counter()
    n = sum(st.N for st in streams)
    batches = math.ceil(n / batch_size)
    if not probe and plan["steps"] != passes * batches:
        raise ValueError("Phase 1 schedule does not match pass count")
    if not probe:
        atomic(out / "phase1_config.json", plan)

    def pooled(key):
        v = sum(s[key].double() * st.N for s, st in zip(states, streams)) / n
        v[limit + 1 :] = v[limit]
        return v

    noise_p, tau_p = pooled("noise"), pooled("tau")
    scale2 = noise_p[1 : limit + 1].mean()
    if not all(bool((torch.isfinite(z) & (z > 0)).all()) for z in (noise_p, tau_p, scale2)):
        raise ValueError("Invalid spectral scale in Stage 0")
    scale = float(scale2.sqrt())
    noise = (noise_p / scale2).float().cuda()
    tau = (tau_p / scale2).float().cuda()

    coords = fourier_coordinates(D, limit)

    def disk_inputs(st):
        k = st.count_for_radius(limit)
        lookup = {
            tuple(row): i for i, row in enumerate(torch.stack([st.tbl[t][:k] for t in ("kx", "ky")], 1).tolist())
        }
        take = torch.tensor([lookup[tuple(c)] for c in coords.tolist()], device="cuda")
        y = torch.empty(st.N, len(coords), device="cuda", dtype=torch.complex64)
        for lo in range(0, st.N, 512):
            end = min(lo + 512, st.N)
            block = st.read_compact_batch(lo, end, k, torch.device("cuda"))
            y[lo:end] = block.index_select(1, take)
            prog.send("Phase 1", f"半集 {st.half_id + 1} · 整理低频观测", end, st.N)
        return y

    all_y = torch.cat([disk_inputs(st) for st in streams])
    all_y.div_(scale)
    x_c, y_c = coords.T
    pos = ((x_c == 0) & (y_c > 0)).nonzero().flatten()
    ix = (((y_c % D) * 65 + x_c).cuda(), pos.cuda(), (((-y_c[pos]) % D) * 65).cuda())

    def dense_batch(y_sub):
        flat = y_sub.new_zeros((len(y_sub), D * 65))
        flat.index_copy_(1, ix[0], y_sub)
        flat.index_copy_(1, ix[2], y_sub.index_select(1, ix[1]).conj_physical())
        flat[:, 0] = 0
        return flat.view(-1, D, 65)

    ct = torch.cat([ct128(st) for st in streams]).cuda()
    if q == 9:
        mean = torch.cat([s["raw_mean"] for s in states]).float().cuda()
        axis_o = torch.arange(-1, 2, dtype=mean.dtype, device=mean.device) * local_step
        offsets = torch.cartesian_prod(axis_o, axis_o)
        mass = mean.new_empty(0)
    else:
        axis = torch.arange(-extent + 0.25, extent, 0.5, device="cuda")
        parts = []
        for s in states:
            good = s["reliable"]
            center = torch.where(good[:, None], s["S"], s["raw_mean"]).clamp(-extent, extent)
            width = torch.where(good, s["sigma"].clamp(0.65, 1.5), s["sigma"].clamp(1.8, 3.6))
            z = (axis - center.to(axis.device)[:, :, None]) / width.to(axis.device)[:, None, None]
            parts.append((-0.5 * z.square()).exp())
        mass = torch.cat(parts)
        mean = torch.zeros(n, 2, device="cuda")

    k_g = torch.fft.fftfreq(D, device="cuda") * D
    shell = (
        k_g[:, None, None] ** 2 + k_g[None, :, None] ** 2 + torch.arange(65, device="cuda") ** 2
    ).sqrt().round().long().clamp_max(64)
    prior = (n * tau[shell]).reciprocal()
    support = box_outer_window(D, ndim=3, device="cuda")
    mask = box_outer_window(D, ndim=3, inner_fraction=mask_px[0] / 64, outer_fraction=mask_px[1] / 64, device="cuda")
    gen = torch.Generator().manual_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(2 * seed)
    v = torch.fft.rfftn(torch.randn((D,) * 3, generator=gen).cuda() * (0.05 / math.sqrt(D ** 3))).contiguous()
    velocity, metric = torch.zeros_like(v), torch.zeros_like(v.real)
    spread = torch.zeros(n, device="cuda")
    seen = torch.zeros(n, dtype=torch.long, device="cuda")
    orders = [torch.randperm(n, generator=gen).cuda() for _ in range(passes)]

    cp = out / "phase1_partial.pt"
    first, elapsed, history = 0, 0.0, []
    if not probe and cp.exists():
        old = load(cp)
        if old.get("quadrature") != q or old.get("shared_seed_shell") != limit:
            raise ValueError("Incompatible Phase 1 checkpoint")
        first, elapsed, history = old["step"], old["elapsed"], old["history"]
        v, velocity, metric, mass, mean, spread, seen, noise = [
            old[key].cuda() for key in ("V", "velocity", "metric", "mass", "mean", "spread", "seen", "noise")
        ]
        rng.set_state(old["rng"])
        del old

    schedule = [(limit, 512, 1)] if probe else plan["buckets"]
    steps = sum(it for _, _, it in schedule)
    fft3 = lambda x: torch.fft.rfftn(torch.fft.ifftshift(x))
    real3 = lambda x: torch.fft.fftshift(torch.fft.irfftn(x, s=(D,) * 3))
    base = 0

    for radius, views, num in schedule:
        if base + num <= first:
            base += num
            continue
        prog.send("Phase 1", f"C1 · Q{q} · K15 · {views} 视角 · {fov / radius:.1f} Å", max(base, first), steps, now=True)
        grid = PolarRingGrid(D, radius=radius, n_rings=2 * radius, bandlimit=63, n_phi=256, device="cuda")
        c = fourier_coordinates(D, radius, device="cuda")
        sh = c.float().norm(dim=-1).round().long()
        count = torch.bincount(sh, minlength=65).float()
        act = count > 0
        act[0] = False
        for step in range(max(base, first), base + num):
            t = step + 1
            turn, b_idx = divmod(step, batches)
            ids = orders[turn][b_idx * batch_size : (b_idx + 1) * batch_size]
            raw = dense_batch(all_y.index_select(0, ids))
            pars = ct[ids]
            if q == 9:
                shifts = (mean[ids][:, None, :] + offsets[None, :, :]).contiguous()
                lp = (-shifts.square().sum(-1) / (2 * sigma ** 2)).log_softmax(1)
            else:
                y_n, dy_n = cond.axis_nodes(mass[ids, 0], axis)
                x_n, dx_n = cond.axis_nodes(mass[ids, 1], axis)
                shifts = torch.stack(torch.broadcast_tensors(y_n[:, :, None], x_n[:, None, :]), -1).flatten(1, 2)
                factor = extent / 10.0
                shifts = (shifts * factor).contiguous()
                area = (dy_n[:, :, None] * dx_n[:, None, :] * factor ** 2).flatten(1)
                lp = (area.log() - shifts.square().sum(2) / (2 * sigma ** 2)).log_softmax(1)

            scorer = PolarRingScorer(
                fft3(real3(v) * mask), grid=grid, n_views=views, oversample=2, matrix_dtype=torch.float16, active_radius=radius
            )
            stats = {}
            rot, post, ht = cond.marginal_draw(
                scorer, raw, pars, shifts, lp, noise, rng,
                check=probe and q == 9, stats=stats, factorized=True, coeff_storage="fp32",
            )
            del scorer
            weights = ht / ht.sum(1, keepdim=True)
            prob = (weights[:, :, None] * post).sum(1)
            mu = (prob[:, :, None] * shifts).sum(1)
            mean[ids] = mu
            width = (0.5 * (prob * (shifts - mu[:, None]).square().sum(2)).sum(1)).sqrt()
            spread[ids] = width
            seen[ids] += 1
            if q == Q_MAX:
                smooth = 0.85 if radius <= 12 else 0.65
                kernel = (-0.5 * ((shifts[:, :, :, None] - axis) / smooth).square()).exp()
                mass[ids] = (prob[:, :, None, None] * kernel).sum(1)

            g, h, power = cond.accumulate(v, raw, pars, c, sh, noise, rot, post, ht, shifts)
            if probe:
                ref = cond.accumulate(v, raw, pars, c, sh, noise, rot, post, ht, shifts, legacy_ht=True)
                err = [float((a - b).norm() / b.norm().clamp_min(1e-15)) for a, b in zip((g, h, power), ref)]
                if not all(math.isfinite(x) and x < 0.005 for x in err):
                    raise ArithmeticError(f"Q{q} HT validation {err}")
                atomic(out / "ht_check.json", dict(relative_l2=err, n=len(ids), radius=radius, quadrature=q))

            velocity.lerp_(g, 0.1)
            metric.lerp_(h, 0.1)
            bias = 1.0 - 0.9 ** t
            v = regularized_gradient_step(v, velocity / bias, metric / bias, prior, rate=0.35 * (1 + step / 240) ** (-0.6))
            v = strict_lowpass(fft3(real3(strict_lowpass(v, radius)) * support), radius).contiguous()
            sums = torch.zeros_like(count).scatter_add_(0, sh, power)
            rate = len(ids) / n
            noise[act] = ((1 - rate) * noise[act] + rate * sums[act] / count[act]).clamp_min(1.0e-5)
            norm = float(v.norm())
            if not math.isfinite(norm) or norm == 0 or not torch.isfinite(mu).all() or not torch.isfinite(noise).all():
                raise ArithmeticError(f"Nonfinite Phase 1 estimate at step {t}")
            history.append(
                dict(
                    step=t,
                    seconds=elapsed + time.perf_counter() - start,
                    radius=radius,
                    views=views,
                    batch=len(ids),
                    norm=norm,
                    ht=float(ht.sum(1).mean()),
                    ess=float(weights.square().sum(1).reciprocal().median()),
                    captured=float(stats["captured_mass"].median()),
                    median_sigma=float(width.median()),
                    shift_median=float(mu.norm(dim=-1).median()),
                )
            )
            if probe:
                return v * scale, mean
            prog.send("Phase 1", f"Q{q} · K15 · {views} 视角 · {fov / radius:.1f} Å · 第 {turn + 1}/{passes} 遍", t, steps)
            if t % 20 == 0 or t == 1 or t == base + num:
                prog.showmap(real3(v).cpu().numpy())
                atomic(out / "phase1_trajectory.json", history)
            if t == base + num:
                save_mrc(out / f"phase1_{t:04d}.mrc", real3(v * scale).cpu().numpy(), fov / D)
            if t % 100 == 0 or t == base + num:
                save(
                    cp,
                    dict(
                        V=v.cpu(),
                        velocity=velocity.cpu(),
                        metric=metric.cpu(),
                        quadrature=q,
                        shared_seed_shell=limit,
                        mass=mass.cpu(),
                        mean=mean.cpu(),
                        spread=spread.cpu(),
                        seen=seen.cpu(),
                        noise=noise.cpu(),
                        rng=rng.get_state(),
                        step=t,
                        history=history,
                        elapsed=elapsed + time.perf_counter() - start,
                    ),
                )
        base += num

    if not bool((seen == passes).all()):
        raise ValueError("Incomplete Phase 1 particle coverage")
    seed_vol = strict_lowpass(v * scale, limit).contiguous()
    save_mrc(out / "phase1_seed.mrc", real3(seed_vol).cpu().numpy(), fov / D)
    save(
        path,
        dict(
            V=seed_vol.cpu(),
            radius=limit,
            S_mean=mean.cpu(),
            sigma=spread.cpu(),
            visits=seen.cpu(),
            row_ids=torch.cat([s.row_ids for s in streams]),
            scale=scale,
            shift_units="px@128",
            symmetry="C1",
        ),
    )
    atomic(
        out / "phase1.json",
        dict(scale=scale, settings=plan, elapsed=elapsed + time.perf_counter() - start),
    )
