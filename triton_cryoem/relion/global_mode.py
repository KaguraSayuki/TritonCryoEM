"""Phase 2 `--mode global`: independent Gold-Standard Polar-Ring SO(3)/SO(2) global search (Op-6 + Op-8)."""

from __future__ import annotations

from contextlib import nullcontext
import math
from pathlib import Path
import time

import numpy as np
import torch

from .._refinement_common import fp64_device

from ..ab_initio import evaluate_ctf
from ..bayesian import strict_lowpass
from ..class2d import box_outer_window
from ..micelle import diagnose_micelle_spectrum
from ..polar_ring_fft import PolarRingScorer
from ..polar_symmetry import view_chunk as polar_view_chunk
from ..postprocess import (
    apply_mask_and_wiener,
    build_half_solvent_mask,
    compute_gold_standard_wiener_filter,
)
from ..refinement_v2 import InVRAMAccumulator, build_shift_stencil
from ..symmetry import is_exact_cubic_lattice_group, symmetrize_halfspace_cubic_exact
from .class2d_mode import _polar_grid_for_box, _shell_grid_2d, _shell_grid_3d, _shift_prior
from .particles import (
    Particles,
    estimate_ctf_noise_signal_prior,
    load_cropped_spectra,
    parse_float_list,
    parse_int_list,
)
from .refine_job import _finalize_halfmap_job
from .refine_ops import _scatter_whitened_slices, compact_disk, refinement_reference
from .star_io import _evict_page_cache, build_point_group_symmetry, read_mrc


def _decode_polar_3d(summary, scorer: PolarRingScorer, shifts: torch.Tensor):
    device = shifts.device
    v = len(scorer.base_rotations)
    a = scorer.grid.n_phi
    ids = summary.top_indices.to(device)
    qi = ids // (v * a)
    vi = (ids // a) % v
    ai = ids % a
    frame = scorer.base_rotations[vi]
    angle = scorer.grid.angles[ai]
    co = angle.cos()[..., None]
    si = angle.sin()[..., None]
    rotations = torch.stack(
        (frame[..., 0] * co + frame[..., 1] * si, -frame[..., 0] * si + frame[..., 1] * co, frame[..., 2]),
        dim=-1,
    )
    batch_idx = torch.arange(len(shifts), device=device)[:, None]
    translations = shifts[batch_idx, qi]
    return rotations, translations, qi


@torch.no_grad()
def _global_mstep_general(
    num: torch.Tensor,
    den: torch.Tensor,
    images: torch.Tensor,
    ct: torch.Tensor,
    rotations: torch.Tensor,
    shifts: torch.Tensor,
    posterior: torch.Tensor,
    precision_flat: torch.Tensor,
    radius: float,
    active_group: torch.Tensor,
    group_order: int,
    cubic_collapse: bool,
) -> None:
    """Device-agnostic FP64 global soft-posterior trilinear scatter (CPU & general symmetry)."""
    d = int(images.shape[1])
    device = num.device
    if images.device != device:
        images, ct, rotations, shifts, posterior, precision_flat = (
            x.to(device) for x in (images, ct, rotations, shifts, posterior, precision_flat)
        )
    r_int = min(int(math.ceil(float(radius))), d // 2 - 1)
    flat, kx, ky = compact_disk(d, r_int, device)
    coords = torch.stack((kx, ky), dim=-1).long()
    inv_nu_k = precision_flat[flat].to(torch.float64)
    y_comp = images.flatten(1)[:, flat]
    ctf_vals = evaluate_ctf(ct, coords, d).to(torch.float64)
    n, keep = posterior.shape
    alpha = 1.0 if cubic_collapse else (1.0 / float(group_order))

    for slot in range(keep):
        w_s = posterior[:, slot].to(torch.float64)
        active = w_s > 1e-12
        if not bool(active.any()):
            continue
        idx = torch.nonzero(active, as_tuple=False).squeeze(1)
        s_sel = shifts[idx, slot]
        r_sel = rotations[idx, slot]
        phi = (2.0 * math.pi / d) * (
            s_sel[:, 0:1].double() * ky[None, :].double() + s_sel[:, 1:2].double() * kx[None, :].double()
        )
        z_sel = y_comp[idx].to(torch.complex128) * torch.polar(torch.ones_like(phi), phi)
        _scatter_whitened_slices(
            num,
            den,
            z_sel,
            kx,
            ky,
            r_sel,
            ctf_vals[idx],
            inv_nu_k,
            w_s[idx],
            d,
            active_group,
            alpha,
        )


def _window_and_lowpass_3d(volume: torch.Tensor, radius: float) -> torch.Tensor:
    d = int(volume.shape[0])
    v_lp = strict_lowpass(volume, float(radius))
    rho = torch.fft.fftshift(torch.fft.irfftn(v_lp, s=(d, d, d)), dim=(0, 1, 2))
    win = box_outer_window(d, ndim=3, device=volume.device, dtype=volume.real.dtype)
    return strict_lowpass(torch.fft.rfftn(torch.fft.ifftshift(rho * win, dim=(0, 1, 2))), float(radius))


def _wiener_from_tau(
    num: torch.Tensor, den: torch.Tensor, tau: torch.Tensor, n_particles: int, r_recon: int
) -> torch.Tensor:
    d = int(num.shape[0])
    sh3 = _shell_grid_3d(d, num.device)
    prior = (1.0 / (max(1, int(n_particles)) * tau[sh3].double().clamp_min(1e-20))).clamp_max(1e30)
    out = torch.where(den > 0, num / (den + prior), torch.zeros_like(num))
    return strict_lowpass(out.to(torch.complex64), float(r_recon)).resolve_conj().resolve_neg().contiguous()


@torch.no_grad()
def _resample_real_seed_to_fourier(data: np.ndarray, src_pixel: float, dst_size: int, dst_pixel: float, device: torch.device) -> torch.Tensor:
    src_n = int(data.shape[0])
    coord = (torch.arange(dst_size, device=device, dtype=torch.float32) - dst_size // 2) * (dst_pixel / src_pixel) + src_n // 2
    norm = 2.0 * (coord + 0.5) / src_n - 1.0
    zz, yy, xx = torch.meshgrid(norm, norm, norm, indexing="ij")
    grid = torch.stack((xx, yy, zz), dim=-1)[None]
    src = torch.as_tensor(data, device=device, dtype=torch.float32)[None, None]
    sampled = torch.nn.functional.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    return torch.fft.rfftn(torch.fft.ifftshift(sampled)).to(torch.complex64).contiguous()


@torch.no_grad()
def run_global_half_rounds(
    obs_halves: list[torch.Tensor],
    ct_halves: list[torch.Tensor],
    noise_halves: list[torch.Tensor],
    tau_halves: list[torch.Tensor],
    seed_volumes: list[torch.Tensor],
    centers_halves: list[torch.Tensor],
    pixel_size: float,
    rounds_spec: list[tuple[int, int, int, int, float]],
    *,
    symmetry: np.ndarray,
    batch_size: int,
    micelle_active: list[bool],
    use_solvent_mask: bool,
    use_wiener_filter: bool,
    topk: int = 16,
    abort: Path | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[dict]]:
    """Run Phase 2 independent Gold-Standard Polar-Ring global search (Op-6 + Op-8) on both halves."""
    device = obs_halves[0].device
    d = int(obs_halves[0].shape[1])
    fov = float(d) * float(pixel_size)
    wide = fp64_device(device)
    group_f64 = torch.as_tensor(symmetry, dtype=torch.float64, device=wide)
    cubic_collapse = len(group_f64) > 1 and is_exact_cubic_lattice_group(group_f64)
    active_group = group_f64[:1].to(torch.float32) if cubic_collapse else group_f64.to(torch.float32)
    mat_dtype = torch.float16 if device.type == "cuda" else torch.float32

    vols = [v.to(device=device, dtype=torch.complex64).contiguous() for v in seed_volumes]
    centers = [c.to(device=device, dtype=torch.float32).clone() for c in centers_halves]
    rotations = [torch.eye(3, device=device, dtype=torch.float32).repeat(len(o), 1, 1) for o in obs_halves]
    shifts_out = [c.clone() for c in centers]
    round_logs = []
    wiener_shells = None

    for r_idx, (r_align, r_recon, n_views, sh_hw, sh_step) in enumerate(rounds_spec):
        if abort is not None and abort.exists():
            raise KeyboardInterrupt("RELION requested abort")
        r_a = max(3, min(int(r_align), d // 2 - 2))
        r_c = max(r_a, min(int(r_recon), d // 2 - 1))
        grid = _polar_grid_for_box(d, float(r_a), device)
        ring_sh = grid.coords.norm(dim=-1).round().long().clamp_max(d // 2)
        offsets = build_shift_stencil(int(sh_hw), float(sh_step), device=device)
        sh2 = _shell_grid_2d(d, device)[1].flatten()

        # When wiener_filter is enabled, advance both halves per round so only the 1D FSC_true(r)
        # radial curve is computed across halves (zero 3D phase sharing!).
        round_info = {
            "round": r_idx + 1,
            "r_align": r_a,
            "r_recon": r_c,
            "align_res_A": round(fov / r_a, 2),
            "recon_res_A": round(fov / r_c, 2),
            "views": int(n_views),
            "halves": {},
        }
        next_vols = []
        for h_idx in (0, 1):
            t0 = time.perf_counter()
            obs = obs_halves[h_idx]
            ct = ct_halves[h_idx]
            noise = noise_halves[h_idx]
            tau = tau_halves[h_idx]
            n_h = len(obs)

            v_ref = _window_and_lowpass_3d(vols[h_idx], float(r_a))
            mask_info = None
            if use_solvent_mask and r_idx >= 1:
                v_real_np = torch.fft.fftshift(torch.fft.irfftn(v_ref, s=(d, d, d))).cpu().numpy().astype(np.float32)
                mask_h, mask_info = build_half_solvent_mask(v_real_np, pixel_size)
                v_ref = strict_lowpass(apply_mask_and_wiener(v_ref, mask_h, wiener_shells), float(r_a)).contiguous()

            view_grp = group_f64 if len(group_f64) > 1 else None
            scorer = PolarRingScorer(
                v_ref,
                grid=grid,
                n_views=int(n_views),
                oversample=2,
                matrix_dtype=mat_dtype,
                view_group=view_grp,
            )
            ring_w = 1.0 / noise[ring_sh]
            if micelle_active[h_idx] and r_idx >= 1:
                r_lo_mic = max(2, int(round(fov / 50.0)))
                ring_w = torch.where(ring_sh < r_lo_mic, torch.zeros_like(ring_w), ring_w)

            precision_flat = torch.where(sh2 <= r_c, 1.0 / noise[sh2], torch.zeros_like(noise[sh2]))
            use_fast_global_mstep = (
                device.type == "cuda"
                and (len(group_f64) == 1 or cubic_collapse)
                and r_c < d // 2 - 1
            )
            if use_fast_global_mstep:
                from .._mstep import global_mstep

                acc = InVRAMAccumulator(d, device=device, mode="fp64")
            else:
                num = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex128, device=wide)
                den = torch.zeros((d, d, d // 2 + 1), dtype=torch.float64, device=wide)

            n_views_eff = len(scorer.base_rotations)
            v_chunk = min(n_views_eff, polar_view_chunk(n_views_eff))
            n_cand = len(offsets) * n_views_eff * grid.n_phi
            k_use = max(1, min(int(topk), n_cand))
            use_row = (
                device.type == "cuda"
                and k_use == 16
                and grid.bandlimit == 63
                and grid.n_phi == 256
                and n_views_eff % v_chunk == 0
                and v_chunk % 64 == 0
            )
            capture = torch.empty(n_h, device=device, dtype=torch.float32)
            r_h = torch.empty((n_h, 3, 3), device=device, dtype=torch.float32)
            s_h = torch.empty((n_h, 2), device=device, dtype=torch.float32)

            b_step = max(1, min(int(batch_size), 64))
            for lo in range(0, n_h, b_step):
                if abort is not None and abort.exists():
                    raise KeyboardInterrupt("RELION requested abort")
                sl = slice(lo, min(n_h, lo + b_step))
                raw = obs[sl]
                cp = ct[sl]
                choices = (centers[h_idx][sl, None] + offsets[None]).contiguous()
                lp = _shift_prior(
                    choices,
                    torch.zeros_like(centers[h_idx][sl]),
                    torch.full((len(raw),), 4.0, device=device, dtype=torch.float32),
                )
                prep = scorer.prepare_observations(
                    raw,
                    cp,
                    shifts=choices,
                    weights=ring_w,
                    shift_chunk_size=min(25, len(offsets)),
                    fold_energy=True,
                    real_fft=True,
                )
                summary = scorer.score_online_lse(
                    None,
                    prepared_observations=prep,
                    topk=k_use,
                    shift_log_prior=lp.contiguous(),
                    temperature=1.0,
                    view_chunk_size=v_chunk,
                    row_topk_group=8 if use_row else 0,
                    quadrant_synthesis=bool(use_row),
                )
                rr, ss, _ = _decode_polar_3d(summary, scorer, choices)
                del prep
                if use_fast_global_mstep:
                    global_mstep(acc, raw, cp, rr, ss, summary.topk_weights, precision_flat, r_c, method="auto")
                else:
                    _global_mstep_general(
                        num,
                        den,
                        raw,
                        cp,
                        rr,
                        ss,
                        summary.topk_weights,
                        precision_flat,
                        r_c,
                        active_group,
                        len(group_f64),
                        cubic_collapse,
                    )
                capture[sl] = summary.captured_mass.float().to(device)
                r_h[sl] = rr[:, 0]
                s_h[sl] = ss[:, 0]

            if use_fast_global_mstep:
                num_f64, den_f64 = acc.finalize_fp64()
            else:
                num_f64, den_f64 = num, den
            if cubic_collapse:
                num_f64, den_f64 = symmetrize_halfspace_cubic_exact(num_f64, den_f64, group_f64, average=True)
            v_new = _wiener_from_tau(num_f64, den_f64, tau.to(wide), n_h, r_c).to(device)
            if not all(bool(torch.isfinite(x).all()) for x in (v_new, r_h, s_h)):
                raise ValueError("Nonfinite global Polar-Ring assignment")
            next_vols.append(v_new)
            rotations[h_idx] = r_h
            shifts_out[h_idx] = s_h
            centers[h_idx] = s_h.clone()
            round_info["halves"][f"half{h_idx + 1}"] = {
                "effective_views": n_views_eff,
                "view_reduction": scorer.view_search,
                "captured_mass_mean": round(float(capture.mean().item()), 4),
                "micelle_highpass": bool(micelle_active[h_idx] and r_idx >= 1),
                "half_mask": mask_info,
                "seconds": round(time.perf_counter() - t0, 3),
            }
            print(
                f"Global round {r_idx + 1}/{len(rounds_spec)} half {h_idx + 1}: "
                f"ra={r_a} rc={r_c} V={n_views_eff} cap={capture.mean().item():.3f}",
                flush=True,
            )

        vols = next_vols
        if use_wiener_filter and r_idx + 1 < len(rounds_spec):
            v1_r = torch.fft.fftshift(torch.fft.irfftn(vols[0], s=(d, d, d))).cpu().numpy().astype(np.float32)
            v2_r = torch.fft.fftshift(torch.fft.irfftn(vols[1], s=(d, d, d))).cpu().numpy().astype(np.float32)
            m1, _ = build_half_solvent_mask(v1_r, pixel_size)
            m2, _ = build_half_solvent_mask(v2_r, pixel_size)
            wiener_shells, w_stats = compute_gold_standard_wiener_filter(v1_r, v2_r, m1, m2, pixel_size)
            round_info["gold_standard_wiener"] = w_stats
        round_logs.append(round_info)

    return vols, rotations, shifts_out, round_logs


def _build_global_schedule(args, box_size: int, pixel_size: float) -> list[tuple[int, int, int, int, float]]:
    fov = float(box_size) * float(pixel_size)
    views_list = parse_int_list(args.global_views)
    if args.global_resolutions:
        res_list = parse_float_list(args.global_resolutions)
        if len(res_list) == 1 and len(views_list) > 1:
            res_list = res_list * len(views_list)
        elif len(views_list) == 1 and len(res_list) > 1:
            views_list = views_list * len(res_list)
        elif len(res_list) != len(views_list):
            raise ValueError("--global_views and --global_resolutions must have matching lengths")
        r_aligns = [
            max(3, min(box_size // 2 - 2, int(round(fov / res)) if res > 0 else box_size // 2 - 2))
            for res in res_list
        ]
    else:
        r_hi = max(4, min(44, box_size // 2 - 2))
        r_lo = max(3, min(16, r_hi))
        if len(views_list) == 1:
            r_aligns = [r_hi]
        else:
            r_aligns = [int(round(v)) for v in np.linspace(r_lo, r_hi, len(views_list))]

    specs = []
    for idx, (ra, nv) in enumerate(zip(r_aligns, views_list)):
        rc = min(box_size // 2 - 1, max(ra + 2, int(round(ra * 1.4))))
        hw = int(args.global_shift_range) if idx == 0 else max(1, min(int(args.global_shift_range), 2))
        step = float(args.global_shift_step) / (2.0 ** min(idx, 2))
        specs.append((ra, rc, int(nv), hw, step))
    return specs


def run_global_job(args, unknown, device, output, abort, devices=None):
    """Mode `global`: Phase 2 independent Gold-Standard Polar-Ring global search (Op-6 + Op-8)."""
    ignore_priors = bool(args.in_3dref)
    particles = Particles(args.in_parts, ignore_pose_priors=ignore_priors, require_halfsets=True)
    symmetry = build_point_group_symmetry(args.sym)
    row_halves = [np.flatnonzero(particles.half == h) for h in (1, 2)]

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext(), torch.no_grad():
        obs_halves, ct_halves, noise_halves, tau_halves, mic_diags = [], [], [], [], []
        work_box = None
        work_pixel = None
        for rids in row_halves:
            obs, ct, box, px = load_cropped_spectra(
                particles,
                args.global_box_size,
                device,
                bool(args.invert_contrast),
                row_ids=rids,
                abort=abort,
                evict_fn=_evict_page_cache,
            )
            noise, tau = estimate_ctf_noise_signal_prior(obs, ct)
            obs_halves.append(obs)
            ct_halves.append(ct)
            noise_halves.append(noise)
            tau_halves.append(tau)
            mic_diags.append(diagnose_micelle_spectrum(obs, box * px))
            work_box, work_pixel = box, px

        fov = float(work_box) * float(work_pixel)
        if args.in_3dref:
            ref_data, ref_px = read_mrc(args.in_3dref)
            if ref_data.ndim != 3 or len(set(ref_data.shape)) != 1 or not np.allclose(ref_px, ref_px[0], atol=1e-6):
                raise ValueError("Initial reference must be cubic with isotropic pixels")
            seed_v = _resample_real_seed_to_fourier(ref_data, float(ref_px[0]), work_box, work_pixel, device)
            if args.init_lowpass > 0:
                lp_r = max(2.0, min(float(work_box // 2 - 2), fov / float(args.init_lowpass)))
                seed_v = strict_lowpass(seed_v, lp_r).contiguous()
            seed_vols = [seed_v, seed_v.clone()]
            centers_halves = [torch.zeros((len(rids), 2), device=device, dtype=torch.float32) for rids in row_halves]
        else:
            # Build each half's independent initial volume from input poses on the working box.
            wide = fp64_device(device)
            group_f64 = torch.as_tensor(symmetry, dtype=torch.float64, device=wide)
            cubic = len(group_f64) > 1 and is_exact_cubic_lattice_group(group_f64)
            act_grp = group_f64[:1].to(torch.float32) if cubic else group_f64.to(torch.float32)
            seed_vols = []
            centers_halves = []
            for h_idx, rids in enumerate(row_halves):
                s_work = torch.from_numpy(particles.S[rids] * (particles.pixels[rids, None] / work_pixel)).to(
                    device=device, dtype=torch.float32
                )
                r_work = torch.from_numpy(particles.R[rids]).to(device=device, dtype=torch.float32)
                centers_halves.append(s_work)
                num = torch.zeros((work_box, work_box, work_box // 2 + 1), dtype=torch.complex128, device=wide)
                den = torch.zeros((work_box, work_box, work_box // 2 + 1), dtype=torch.float64, device=wide)
                prec_flat = torch.ones(work_box * (work_box // 2 + 1), device=device, dtype=torch.float32)
                _global_mstep_general(
                    num,
                    den,
                    obs_halves[h_idx],
                    ct_halves[h_idx],
                    r_work[:, None],
                    s_work[:, None],
                    torch.ones((len(rids), 1), device=device, dtype=torch.float32),
                    prec_flat,
                    work_box // 2 - 1,
                    act_grp,
                    len(group_f64),
                    cubic,
                )
                if cubic:
                    num, den = symmetrize_halfspace_cubic_exact(num, den, group_f64, average=True)
                seed_vols.append(refinement_reference(num, den))

        mic_active = [
            args.micelle == "on" or (args.micelle == "auto" and bool(d_info["micelle_detected"]))
            for d_info in mic_diags
        ]
        rounds_spec = _build_global_schedule(args, work_box, work_pixel)
        use_mask = bool(args.solvent_mask == "auto" or args.in_mask)
        use_wiener = bool(args.wiener_filter) if args.wiener_filter is not None else use_mask

        _, rot_halves, shift_halves, round_logs = run_global_half_rounds(
            obs_halves,
            ct_halves,
            noise_halves,
            tau_halves,
            seed_vols,
            centers_halves,
            work_pixel,
            rounds_spec,
            symmetry=symmetry,
            batch_size=args.batch_size,
            micelle_active=mic_active,
            use_solvent_mask=use_mask,
            use_wiener_filter=use_wiener,
            topk=args.global_topk,
            abort=abort,
        )
        for rids, rh, sh in zip(row_halves, rot_halves, shift_halves):
            particles.R[rids] = rh.cpu().numpy()
            particles.S[rids] = sh.cpu().numpy() * (work_pixel / particles.pixels[rids, None])

    # Reconstruct full-resolution native half-maps and postprocess cleanly.
    _finalize_halfmap_job(
        args,
        unknown,
        particles,
        symmetry,
        devices if devices is not None else (device,),
        output,
        abort,
        extra_summary={
            "global_box_size": work_box,
            "global_pixel_size_A": work_pixel,
            "global_rounds": round_logs,
            "micelle_mode": args.micelle,
            "micelle_active_halves": mic_active,
            "micelle_diag_halves": mic_diags,
            "gold_standard_wiener_active": use_wiener,
        },
    )

