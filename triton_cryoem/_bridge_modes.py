"""v0.2.3 RELION bridge workflow modes: Stage 0 (`class2d`), Phase 2 (`global`), and full `blind`.

Uses only first-class modules inside `triton_cryoem` so standalone installations
(`pip install triton-cryoem`) run seamlessly across AMD ROCm, NVIDIA CUDA, and CPU
without importing anything from `benchmarks/`.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import mrcfile
import numpy as np
import torch

from .ab_initio import (
    AbInitioConfig,
    evaluate_ctf,
    fourier_coordinates,
    run_ab_initio_reconstruction,
)
from .bayesian import strict_lowpass
from .class2d import (
    PolarClass2D,
    PolarClass2DNormal,
    adaptive_shift_grid,
    box_outer_window,
    transport_class_centers,
)
from .cnn_center import ShiftProposalCNN
from .coarse_center import translation_proposals
from .harmonic_reuse import reuse_statistics, tapered_model
from .micelle import diagnose_micelle_spectrum
from .polar_ring_fft import PolarRingGrid, PolarRingScorer
from .polar_symmetry import view_chunk as polar_view_chunk
from .pose_consistency import pose_moments
from .pose_gauge import gauge_center_shift
from .postprocess import (
    apply_mask_and_wiener,
    build_half_solvent_mask,
    compute_gold_standard_wiener_filter,
)
from .protein_size import protein_diameter_angstrom, size_search_weight
from .refinement_v2 import InVRAMAccumulator, build_shift_stencil
from .symmetry import (
    detect_point_group_cross_half,
    is_exact_cubic_lattice_group,
    symmetrize_halfspace_cubic_exact,
)


def parse_band_pair(text: str) -> tuple[float, float]:
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected two comma-separated Angstrom bounds, got {text!r}")
    lo, hi = float(parts[0]), float(parts[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo < hi):
        raise ValueError(f"Resolution band must satisfy 0 < low < high, got {text!r}")
    return (lo, hi)


def parse_int_list(text: str) -> list[int]:
    items = [int(p.strip()) for p in str(text).split(",") if p.strip()]
    if not items or any(v < 1 for v in items):
        raise ValueError(f"Expected positive comma-separated integers, got {text!r}")
    return items


def parse_float_list(text: str) -> list[float]:
    items = [float(p.strip()) for p in str(text).split(",") if p.strip()]
    if not items or any(not math.isfinite(v) or v < 0 for v in items):
        raise ValueError(f"Expected nonnegative comma-separated numbers, got {text!r}")
    return items


def _detector_axis(d: int, device: torch.device) -> torch.Tensor:
    return torch.fft.ifftshift(torch.arange(-(d // 2), (d + 1) // 2, device=device, dtype=torch.float32))


def _shell_grid_2d(d: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ky = _detector_axis(d, device)
    kx = torch.arange(d // 2 + 1, device=device, dtype=ky.dtype)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    radial = torch.sqrt(xx * xx + yy * yy)
    return radial, radial.round().long().clamp_max(d // 2)


def _shell_grid_3d(d: int, device: torch.device) -> torch.Tensor:
    k = _detector_axis(d, device)
    kx = torch.arange(d // 2 + 1, device=device, dtype=k.dtype)
    zz, yy, xx = torch.meshgrid(k, k, kx, indexing="ij")
    return torch.sqrt(xx * xx + yy * yy + zz * zz).round().long().clamp_max(d // 2)


def _polar_grid_for_box(d: int, radius: float, device: torch.device) -> PolarRingGrid:
    """Select valid polar quadrature satisfying ``0 < 4 * bandlimit < n_phi``."""
    r_eff = max(2.0, min(float(radius), float(d // 2 - 1.5)))
    if d >= 64:
        n_phi, bandlimit = 256, 63
    elif d >= 32:
        n_phi, bandlimit = 128, 31
    else:
        n_phi, bandlimit = 64, 15
    n_rings = max(4, math.ceil(2.0 * r_eff))
    return PolarRingGrid(d, radius=r_eff, n_rings=n_rings, bandlimit=bandlimit, n_phi=n_phi, device=device)


def _shifts_grid(step: float, extent: float, device: torch.device) -> torch.Tensor:
    n = max(1, math.ceil(float(extent) / max(float(step), 1e-6)))
    axis = torch.arange(-n, n + 1, device=device, dtype=torch.float32) * float(step)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((yy.flatten(), xx.flatten()), dim=-1)


def _shift_prior(shifts: torch.Tensor, means: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    lp = -(shifts - means[:, None]).square().sum(-1) / (2.0 * sigma[:, None].square().clamp_min(1e-6))
    return lp - lp.logsumexp(-1, keepdim=True)


def _stage0_contrast(rho: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    outside = window < 0.05
    if bool(outside.any()):
        bg = rho[:, outside].mean(dim=-1, keepdim=True).unsqueeze(-1)
        return rho - bg
    return rho - rho.mean(dim=(-2, -1), keepdim=True)


def _mask_stage0_templates(
    templates: torch.Tensor, window: torch.Tensor, radial: torch.Tensor, radius: float
) -> torch.Tensor:
    d = templates.shape[-2]
    band = radial <= float(radius)
    rho = torch.fft.fftshift(torch.fft.irfft2(templates * band, s=(d, d)), dim=(-2, -1))
    rho = _stage0_contrast(rho, window) * window
    out = torch.fft.rfft2(torch.fft.ifftshift(rho, dim=(-2, -1))) * band
    out[:, 0, 0] = 0.0
    return out


def _translate_classes(templates: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    d = templates.shape[-2]
    ky = _detector_axis(d, templates.device)
    kx = torch.arange(d // 2 + 1, device=templates.device, dtype=ky.dtype)
    phase = (-2.0 * math.pi / d) * (
        delta[:, 0, None, None] * ky[None, :, None] + delta[:, 1, None, None] * kx[None, None, :]
    )
    return templates * torch.polar(torch.ones_like(phase), phase)


def _template_cc(previous: np.ndarray, current: np.ndarray) -> dict:
    a = np.array(previous, dtype=np.float64, copy=True).reshape(len(previous), -1)
    b = np.array(current, dtype=np.float64, copy=True).reshape(len(current), -1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cc = np.divide(np.einsum("ij,ij->i", a, b), denom, out=np.zeros_like(denom), where=denom > 0).clip(-1.0, 1.0)
    return {
        "median": float(np.median(cc)),
        "p10": float(np.quantile(cc, 0.1)),
        "minimum": float(cc.min()),
    }


@torch.no_grad()
def estimate_ctf_noise_signal_prior(
    obs: torch.Tensor, ct: torch.Tensor, *, max_shell: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit ``E|Y|^2 = sigma^2 + CTF^2 * tau^2`` per Fourier shell."""
    d = int(obs.shape[-2])
    device = obs.device
    lim = min(d // 2 - 1, 56) if max_shell is None else min(int(max_shell), d // 2 - 1)
    lim = max(2, lim)
    k = fourier_coordinates(d, float(lim), device=device)
    k = k[k.square().sum(1) > 0]
    sh = k.float().norm(dim=1).round().long().clamp(1, lim)
    n_sub = min(4096, len(obs))
    ids = torch.linspace(0, len(obs) - 1, n_sub, device=device).round().long()
    x = evaluate_ctf(ct[ids], k, d).square().double()
    y = obs[ids[:, None], k[:, 1] % d, k[:, 0]].abs().square().double()

    count = torch.bincount(sh, minlength=lim + 1).double().clamp_min(1.0)

    def avg(a):
        return torch.zeros(lim + 1, dtype=torch.float64, device=device).scatter_add_(0, sh, a.mean(0)) / count

    mx, my = avg(x), avg(y)
    var_x = (avg(x * x) - mx.square()).clamp_min(1.0e-12)
    slope = (avg(x * y) - mx * my) / var_x
    noise = (my - mx * slope).clamp(0.12 * my, my).clamp_min(1.0e-20)
    signal = ((my - noise) / mx.clamp_min(0.001)).clamp(0.01 * my, 200.0 * my).clamp_min(1.0e-20)
    idx = torch.arange(d // 2 + 1, device=device).clamp(1, lim)
    return noise[idx].float().contiguous(), signal[idx].float().contiguous()


@torch.no_grad()
def load_cropped_spectra(
    particles,
    box_size: int,
    device: torch.device,
    invert_contrast: bool,
    *,
    row_ids: np.ndarray | None = None,
    abort: Path | None = None,
    evict_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """Load selected particles onto an even cropped Fourier box preserving physical FOV."""
    native_sizes = np.asarray(particles.sizes, dtype=np.int64)
    fov = native_sizes * particles.pixels
    if not np.allclose(fov, fov[0], rtol=1e-5, atol=1e-4):
        raise ValueError("Particles must share a common physical box width (image size times pixel size)")
    min_native = int(native_sizes.min())
    if box_size == 0:
        box_size = min(128, min_native)
    if box_size < 8 or box_size % 2 or box_size > min_native:
        raise ValueError("Working box size must be even, at least 8, and no larger than any native particle box")
    pixel_size = float(fov[0] / box_size)

    if row_ids is None:
        selected = np.arange(len(particles.rows), dtype=np.int64)
    else:
        selected = np.asarray(row_ids, dtype=np.int64)

    obs = torch.empty((len(selected), box_size, box_size // 2 + 1), dtype=torch.complex64, device=device)
    ct = torch.from_numpy(particles.C[selected].copy()).to(device=device, dtype=torch.float32)
    ct[:, 6] = pixel_size

    grouped: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    for pos, rid in enumerate(selected.tolist()):
        stack, img_id = particles.identities[rid]
        grouped.setdefault((stack, int(native_sizes[rid])), []).append((pos, rid, img_id))

    ky_dst = torch.arange(box_size, device=device, dtype=torch.long)
    ky_signed = torch.where(ky_dst < box_size // 2, ky_dst, ky_dst - box_size)
    kx_dst = torch.arange(box_size // 2 + 1, device=device, dtype=torch.long)

    for (stack, native_size), entries in grouped.items():
        if abort is not None and abort.exists():
            raise KeyboardInterrupt("RELION requested abort")
        try:
            with mrcfile.mmap(stack, permissive=False) as handle:
                images = handle.data if handle.data.ndim == 3 else handle.data[None]
                ky_src = torch.remainder(ky_signed, native_size)
                scale = (box_size / float(native_size)) ** 2
                for lo in range(0, len(entries), 256):
                    if abort is not None and abort.exists():
                        raise KeyboardInterrupt("RELION requested abort")
                    chunk = entries[lo : lo + 256]
                    positions = [x[0] for x in chunk]
                    rids = [x[1] for x in chunk]
                    img_ids = [x[2] for x in chunk]
                    raw = np.array(images[img_ids], dtype=np.float32, copy=True)
                    if not np.isfinite(raw).all():
                        raise ValueError(f"{stack}: nonfinite particle")
                    raw /= particles.norms[rids, None, None]
                    if invert_contrast:
                        raw *= -1.0
                    img_t = torch.as_tensor(raw, device=device)
                    spec = torch.fft.rfft2(torch.fft.ifftshift(img_t, dim=(-2, -1)))
                    cropped = (spec[:, ky_src][:, :, kx_dst] * scale).to(torch.complex64)
                    obs[torch.as_tensor(positions, device=device, dtype=torch.long)] = cropped
        finally:
            if evict_fn is not None:
                evict_fn(Path(stack))
    return obs.contiguous(), ct.contiguous(), box_size, pixel_size


@torch.no_grad()
def _initialize_stage0_templates(
    obs: torch.Tensor,
    ct: torch.Tensor,
    noise: torch.Tensor,
    tau: torch.Tensor,
    cart_coords: torch.Tensor,
    radial: torch.Tensor,
    shell: torch.Tensor,
    window: torch.Tensor,
    n_classes: int,
    initial_radius: float,
    gen: torch.Generator,
) -> torch.Tensor:
    d = int(obs.shape[-2])
    count = min(int(n_classes), len(obs))
    subset_size = max(1, min(32, len(obs) // max(1, count)))
    ids = torch.randperm(len(obs), generator=gen)[: count * subset_size].reshape(count, subset_size)
    seeds = []
    for subset in ids:
        gid = subset.to(obs.device)
        ctf = evaluate_ctf(ct[gid], cart_coords, d).reshape(-1, d, d // 2 + 1)
        num = (ctf.conj() * obs[gid]).sum(0)
        den = ctf.abs().square().sum(0) + noise[shell] / tau[shell]
        seeds.append(num / den.clamp_min(1e-20))
    templates = _mask_stage0_templates(torch.stack(seeds), window, radial, initial_radius)
    band = (radial > 0) & (radial <= initial_radius)
    if bool(band.any()):
        rms = templates[:, band].abs().square().mean(-1).sqrt().clamp_min(1e-12)
        target_rms = tau[shell][band].mean().sqrt().clamp_min(1e-12)
        templates = templates * (target_rms / rms)[:, None, None]
    idx = torch.arange(n_classes, device=obs.device) % count
    return templates[idx].contiguous()


@torch.no_grad()
def run_class2d_subset(
    obs: torch.Tensor,
    ct: torch.Tensor,
    pixel_size: float,
    *,
    n_classes: int = 32,
    epochs: int = 10,
    batch_size: int = 64,
    mass_kda: float = 500.0,
    shift_sigma: float = 3.6,
    max_res_A: float = 0.0,
    auto_freeze: int | None = None,
    seed: int = 0,
    abort: Path | None = None,
) -> dict:
    """Run v0.2.3 Stage 0 reference-free 2D classification & centering (Op-1 + Op-2)."""
    device = obs.device
    n, d = int(obs.shape[0]), int(obs.shape[1])
    if n < 2:
        raise ValueError("At least two particles are required for 2D classification")
    k_classes = max(1, min(int(n_classes), n))
    fov = float(d) * float(pixel_size)

    noise, tau = estimate_ctf_noise_signal_prior(obs, ct)
    mic_diag = diagnose_micelle_spectrum(obs, fov)
    radial, shell = _shell_grid_2d(d, device)
    ky = _detector_axis(d, device)
    yy, xx = torch.meshgrid(ky, torch.arange(d // 2 + 1, device=device, dtype=ky.dtype), indexing="ij")
    cart_coords = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
    window = box_outer_window(d, ndim=2, inner_fraction=0.56, outer_fraction=0.75, device=device)
    diam = min(protein_diameter_angstrom(float(mass_kda)), 0.85 * fov)

    # Op-2: analytic ShiftProposalCNN coarse centering (when box permits valid interior band).
    centers = torch.zeros((n, 2), device=device, dtype=torch.float32)
    coarse_diag = {"used": False, "proposed": 0}
    coarse_fit_r = min(9.0, float(d // 2 - 2))
    coarse_step = 2 if d >= 32 and d % 2 == 0 else 1
    if d >= 24 and coarse_fit_r >= 3.0 and (d // coarse_step) >= 12:
        band = (radial > 0) & (radial <= min(coarse_fit_r, (d // coarse_step) / 2.0 - 1.0))
        if bool(band.any()):
            coord = cart_coords[band.flatten()]
            coarse_extent = min(12.0, float(d // 4))
            cnn = ShiftProposalCNN().to(device=device, dtype=obs.real.dtype).eval()
            c_info, c_meta = translation_proposals(
                obs[:, band],
                evaluate_ctf(ct, coord, d).to(obs.real.dtype),
                coord,
                noise,
                box_size=d,
                pixel_size=float(pixel_size),
                diameter_angstrom=diam,
                sigma_px=float(shift_sigma),
                grid=_shifts_grid(coarse_step, coarse_extent, device),
                score_shell=min(5, int(coarse_fit_r)),
                cnn=cnn,
            )
            centers = c_info["anchor"].to(device=device, dtype=torch.float32)
            coarse_diag = {
                "used": True,
                "proposed": int(c_info["proposed"].sum().item()),
                "sigma_median": float(c_info["sigma"].median().item()),
                **{k: v for k, v in c_meta.items() if isinstance(v, (int, float, bool, str))},
            }

    # Progressive Fourier radius schedule capped cleanly inside the box.
    r_cap = float(max(2, d // 2 - 2))
    if max_res_A > 0:
        r_cap = min(r_cap, max(2.0, fov / float(max_res_A)))
    r_cap = max(2.0, min(r_cap, 24.0))
    r_init = min(9.0, r_cap)
    n_epochs = max(1, int(epochs))
    n_update_default = max(1, n_epochs - 2) if n_epochs >= 4 else n_epochs
    if n_update_default <= 1:
        radii = [r_cap] * n_epochs
    else:
        ramp = np.linspace(r_init, r_cap, n_update_default).tolist()
        radii = [float(round(r, 2)) for r in ramp] + [r_cap] * (n_epochs - n_update_default)
    gauge_epochs = max(0, min(n_update_default - 1, radii.index(max(radii))))

    gen = torch.Generator().manual_seed(int(seed))
    templates = _initialize_stage0_templates(
        obs, ct, noise, tau, cart_coords, radial, shell, window, k_classes, r_init, gen
    )

    mu = torch.zeros((n, 2), device=device, dtype=torch.float32)
    sigma = torch.zeros(n, device=device, dtype=torch.float32)
    edge = torch.zeros(n, device=device, dtype=torch.float32)
    wide = torch.zeros(n, device=device, dtype=torch.bool)
    pcls = torch.zeros((n, k_classes), device=device, dtype=torch.float32)
    psi_deg = torch.zeros(n, device=device, dtype=torch.float32)
    class_ids = torch.ones(n, device=device, dtype=torch.long)

    mat_dtype = torch.float16 if device.type == "cuda" else torch.float32
    extent_lo = min(8.0, max(2.0, d / 4.0))
    extent_hi = min(12.0, max(extent_lo, d / 3.0))
    history = []
    previous_imgs = None
    freeze_after = n_update_default
    stable_streak = 0
    total_epochs = n_epochs

    e = 0
    while e < total_epochs:
        if abort is not None and abort.exists():
            raise KeyboardInterrupt("RELION requested abort")
        t0 = time.perf_counter()
        frozen = e >= freeze_after
        radius = radii[min(e, len(radii) - 1)]
        grid = _polar_grid_for_box(d, radius, device)
        model = PolarClass2D(templates, grid=grid, matrix_dtype=mat_dtype)
        taper = size_search_weight(grid.radii, diameter_angstrom=diam, box_angstrom=fov)
        model = tapered_model(model, taper)
        update = (
            PolarClass2DNormal(
                grid,
                k_classes,
                oversample=model.scorer.oversample,
                interpolation=model.scorer.interpolation,
                half_angle=True,
            )
            if not frozen
            else None
        )
        precision = 1.0 / noise[grid.coords.norm(dim=-1).round().long().clamp_max(d // 2)]
        order = torch.randperm(n, generator=gen).to(device)
        prev_mu = mu.clone()
        moments_list, poses_list = [], []

        for lo in range(0, n, max(1, int(batch_size))):
            if abort is not None and abort.exists():
                raise KeyboardInterrupt("RELION requested abort")
            ix = order[lo : lo + max(1, int(batch_size))]
            shifts, lp, edge_b = adaptive_shift_grid(
                centers[ix],
                wide[ix],
                refine=True,
                sigma=float(shift_sigma),
                extent=extent_lo,
                expanded_extent=extent_hi,
            )
            ctf_b = evaluate_ctf(ct[ix], grid.coords.reshape(-1, 2), d).view(len(ix), grid.n_rings, grid.n_phi)
            prep = model.prepare_observations(
                obs[ix],
                ctf=ctf_b,
                shifts=shifts,
                weights=precision,
                shift_chunk_size=min(64, int(shifts.shape[1])),
                fold_energy=True,
                real_fft=True,
            )
            n_cand = int(shifts.shape[1]) * k_classes * grid.n_phi
            topk_use = max(1, min(15, n_cand - 1)) if n_cand > 1 else 1
            summary, rows = model.score_online_lse(
                None,
                prepared_observations=prep,
                topk=topk_use,
                return_pose_marginals=True,
                shift_log_prior=lp,
                gumbel_seed=int(seed) + e * 10000 + lo // max(1, int(batch_size)),
                view_chunk_size=min(32, k_classes),
            )
            if update is not None:
                reuse_statistics(prep, summary, update)
            cls_s, alpha_s, _ = model.decode_poses(summary, shifts)
            if update is not None and e < gauge_epochs:
                moments_list.append(pose_moments(model.scorer, prep, rows, shifts))
                poses_list.append(torch.stack((cls_s, alpha_s, summary.normalized_weights.float()), dim=-1))
            del prep

            w_shift = rows.logsumexp(2).softmax(1)
            p_cls = rows.logsumexp(1).softmax(1)
            c_mean = (shifts * w_shift[..., None]).sum(1)
            c_sig = (0.5 * (w_shift * (shifts - c_mean[:, None]).square().sum(-1)).sum(1)).sqrt()
            mu[ix] = c_mean
            sigma[ix] = c_sig
            edge[ix] = (edge_b * w_shift).sum(1)
            pcls[ix] = p_cls
            wide[ix] |= edge[ix] >= 0.05
            class_ids[ix] = cls_s[:, 0] + 1
            psi_deg[ix] = torch.rad2deg(grid.angles[alpha_s[:, 0]])

        centers = mu.clone()
        centered_classes = 0
        if update is not None:
            new_t, _ = update.solve(templates, 1.0 / tau[shell], iterations=20, rtol=1e-4)
            blended = templates.lerp(new_t, 0.6)
            delta = blended.real.new_zeros((k_classes, 2))
            if moments_list and n >= 32:
                delta, diag = gauge_center_shift(
                    torch.cat(moments_list),
                    pcls[order],
                    edge[order],
                    sigma=float(shift_sigma),
                    max_shift_px=1.0,
                    deadband_px=0.4,
                )
                delta = delta.to(blended.real)
                blended = _translate_classes(blended, delta)
                centered_classes = int(diag["applied"].sum().item())
                centers[order] = transport_class_centers(mu[order], delta, torch.cat(poses_list), grid.n_phi)
            templates = _mask_stage0_templates(blended, window, radial, radius)

        if not all(bool(torch.isfinite(x).all()) for x in (templates, mu, sigma, pcls, edge)):
            raise ValueError("Nonfinite 2D classification state")

        rho_np = torch.fft.fftshift(torch.fft.irfft2(templates, s=(d, d)), dim=(-2, -1)).cpu().numpy().astype(np.float32)
        cc_stat = _template_cc(previous_imgs, rho_np) if previous_imgs is not None and not frozen else None
        previous_imgs = rho_np
        rel = (sigma < 2.0) & (edge < 0.05) & ((mu - prev_mu).norm(dim=1) < 1.5)
        cls_counts = torch.bincount(pcls.argmax(dim=1), minlength=k_classes)
        active_cls = int((cls_counts >= max(1, int(0.005 * n))).sum().item())
        row = {
            "epoch": e + 1,
            "radius": round(float(radius), 2),
            "resolution_A": round(fov / max(float(radius), 1e-6), 2),
            "frozen": bool(frozen),
            "template_cc": cc_stat,
            "median_shift_px": round(float(mu.norm(dim=1).median().item()), 4),
            "median_sigma_px": round(float(sigma.median().item()), 4),
            "reliable_fraction": round(float(rel.float().mean().item()), 4),
            "active_classes": active_cls,
            "centered_classes": centered_classes,
            "seconds": round(time.perf_counter() - t0, 3),
        }
        history.append(row)
        print(
            f"Class2D epoch {e + 1}/{total_epochs} R={radius:.1f} ({fov / radius:.1f} A) "
            f"{'FROZEN' if frozen else 'UPDATE'} | rel={row['reliable_fraction']:.3f} "
            f"active={active_cls}/{k_classes}",
            flush=True,
        )

        if auto_freeze is not None and not frozen and cc_stat is not None:
            stable = (
                cc_stat["median"] >= 0.995
                and cc_stat["p10"] >= 0.985
                and cc_stat["minimum"] >= 0.970
            )
            stable_streak = stable_streak + 1 if stable else 0
            if (e + 1) >= min(5, n_update_default) and stable_streak >= 2:
                freeze_after = e + 1
                total_epochs = min(total_epochs, freeze_after + int(auto_freeze))
        e += 1

    final_rel = (sigma < 2.0) & (edge < 0.05)
    return {
        "templates_real": previous_imgs,
        "S": torch.where(final_rel[:, None], mu, torch.zeros_like(mu)).cpu(),
        "raw_mean": mu.cpu(),
        "sigma": sigma.cpu(),
        "reliable": final_rel.cpu(),
        "class_ids": class_ids.cpu(),
        "psi_deg": ((psi_deg.cpu() + 180.0) % 360.0) - 180.0,
        "noise": noise.cpu(),
        "tau": tau.cpu(),
        "micelle_diag": mic_diag,
        "coarse_centering": coarse_diag,
        "history": history,
        "box_size": d,
        "pixel_size": float(pixel_size),
    }


def run_class2d_job(args, unknown, device, output, abort, devices=None):
    """Mode `class2d`: Stage 0 reference-free 2D classification & centering (Op-1 + Op-2)."""
    from . import relion_bridge as rb

    if args.in_3dref:
        raise ValueError("--mode class2d does not accept --in_3dref")
    if args.defocus_polish:
        raise ValueError("--defocus_polish is only supported by --mode refine or --mode blind")
    per_half = bool(getattr(args, "class2d_per_half", 0))
    particles = rb.Particles(args.in_parts, ignore_pose_priors=True, require_halfsets=per_half)

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext(), torch.no_grad():
        if per_half:
            half_summaries = {}
            all_stacks = []
            out_pixel = None
            out_box = None
            for h in (1, 2):
                row_ids = np.flatnonzero(particles.half == h)
                obs, ct, box, px = load_cropped_spectra(
                    particles,
                    args.class2d_box_size,
                    device,
                    bool(args.invert_contrast),
                    row_ids=row_ids,
                    abort=abort,
                    evict_fn=rb._evict_page_cache,
                )
                out_pixel, out_box = px, box
                res = run_class2d_subset(
                    obs,
                    ct,
                    px,
                    n_classes=args.class2d_classes,
                    epochs=args.iterations,
                    batch_size=args.batch_size,
                    mass_kda=args.mass_kda,
                    shift_sigma=args.class2d_shift_sigma,
                    max_res_A=args.class2d_max_res,
                    auto_freeze=args.class2d_auto_freeze,
                    seed=args.abinitio_seed + h * 101,
                    abort=abort,
                )
                # Convert coarse-box shifts back to each particle's native pixels.
                particles.S[row_ids] = res["raw_mean"].numpy() * (px / particles.pixels[row_ids, None])
                if particles.class_numbers is None:
                    particles.class_numbers = np.ones(len(particles.rows), dtype=np.int64)
                particles.class_numbers[row_ids] = res["class_ids"].numpy()
                psi = res["psi_deg"].numpy()
                particles.R[row_ids] = rb.euler_zyz_to_triton_R(
                    np.zeros_like(psi), np.zeros_like(psi), psi
                ).astype(np.float32)
                rb.write_mrc_stack(output / f"run_classes_half{h}.mrcs", res["templates_real"], px)
                all_stacks.append(res["templates_real"])
                half_summaries[f"half{h}"] = {
                    "particle_count": int(len(row_ids)),
                    "reliable_fraction": round(float(res["reliable"].float().mean().item()), 4),
                    "micelle_diag": res["micelle_diag"],
                    "coarse_centering": res["coarse_centering"],
                    "history": res["history"],
                }
            combined_stack = np.concatenate(all_stacks, axis=0)
            rb.write_mrc_stack(output / "run_classes.mrcs", combined_stack, out_pixel)
            summary = {
                "mode": "class2d",
                "per_half": True,
                "devices": [str(d) for d in devices] if devices is not None else [str(device)],
                "box_size": out_box,
                "pixel_size_A": out_pixel,
                "classes_per_half": int(all_stacks[0].shape[0]),
                "particle_count": len(particles.rows),
                "input_pose_priors_ignored": True,
                "independent_half_processing": True,
                "halves": half_summaries,
                "unhandled_external_arguments": unknown,
            }
        else:
            obs, ct, box, px = load_cropped_spectra(
                particles,
                args.class2d_box_size,
                device,
                bool(args.invert_contrast),
                abort=abort,
                evict_fn=rb._evict_page_cache,
            )
            res = run_class2d_subset(
                obs,
                ct,
                px,
                n_classes=args.class2d_classes,
                epochs=args.iterations,
                batch_size=args.batch_size,
                mass_kda=args.mass_kda,
                shift_sigma=args.class2d_shift_sigma,
                max_res_A=args.class2d_max_res,
                auto_freeze=args.class2d_auto_freeze,
                seed=args.abinitio_seed,
                abort=abort,
            )
            particles.S[:] = res["raw_mean"].numpy() * (px / particles.pixels[:, None])
            particles.class_numbers = res["class_ids"].numpy().astype(np.int64)
            psi = res["psi_deg"].numpy()
            particles.R[:] = rb.euler_zyz_to_triton_R(
                np.zeros_like(psi), np.zeros_like(psi), psi
            ).astype(np.float32)
            rb.write_mrc_stack(output / "run_classes.mrcs", res["templates_real"], px)
            summary = {
                "mode": "class2d",
                "per_half": False,
                "devices": [str(d) for d in devices] if devices is not None else [str(device)],
                "box_size": box,
                "pixel_size_A": px,
                "classes": int(res["templates_real"].shape[0]),
                "particle_count": len(particles.rows),
                "reliable_fraction": round(float(res["reliable"].float().mean().item()), 4),
                "micelle_diag": res["micelle_diag"],
                "coarse_centering": res["coarse_centering"],
                "history": res["history"],
                "input_pose_priors_ignored": True,
                "independent_half_processing": False,
                "unhandled_external_arguments": unknown,
            }

    blocks = particles.updated_blocks(write_rotations=False, write_defocus=False, write_classes=True)
    rb.write_star(output / "run_data.star", blocks)
    rb.atomic_text(output / "class2d_summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    rb.write_output_nodes(output, include_halfmaps=False, include_volume=False, include_classes=True)


# ---------------------------------------------------------------------------
# Phase 2: Global SO(3)/SO(2) Polar-Ring Refinement (Op-6 + Op-8)
# ---------------------------------------------------------------------------
def _decode_polar_3d(summary, scorer: PolarRingScorer, shifts: torch.Tensor):
    device = shifts.device
    v = len(scorer.base_rotations)
    a = scorer.grid.n_phi
    ids = summary.top_indices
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
    from . import relion_bridge as rb

    d = int(images.shape[1])
    device = images.device
    r_int = min(int(math.ceil(float(radius))), d // 2 - 1)
    flat, kx, ky = rb.compact_disk(d, r_int, device)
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
        rb._scatter_whitened_slices(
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
    from . import relion_bridge as rb

    device = obs_halves[0].device
    d = int(obs_halves[0].shape[1])
    fov = float(d) * float(pixel_size)
    group_f64 = torch.as_tensor(symmetry, dtype=torch.float64, device=device)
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
                from ._mstep import global_mstep

                acc = InVRAMAccumulator(d, device=device, mode="fp64")
            else:
                num = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex128, device=device)
                den = torch.zeros((d, d, d // 2 + 1), dtype=torch.float64, device=device)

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
                capture[sl] = summary.captured_mass
                r_h[sl] = rr[:, 0]
                s_h[sl] = ss[:, 0]

            if use_fast_global_mstep:
                num_f64, den_f64 = acc.finalize_fp64()
            else:
                num_f64, den_f64 = num, den
            if cubic_collapse:
                num_f64, den_f64 = symmetrize_halfspace_cubic_exact(num_f64, den_f64, group_f64, average=True)
            v_new = _wiener_from_tau(num_f64, den_f64, tau, n_h, r_c)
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
    from . import relion_bridge as rb

    ignore_priors = bool(args.in_3dref)
    particles = rb.Particles(args.in_parts, ignore_pose_priors=ignore_priors, require_halfsets=True)
    symmetry = rb.build_point_group_symmetry(args.sym)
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
                evict_fn=rb._evict_page_cache,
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
            ref_data, ref_px = rb.read_mrc(args.in_3dref)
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
            group_f64 = torch.as_tensor(symmetry, dtype=torch.float64, device=device)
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
                num = torch.zeros((work_box, work_box, work_box // 2 + 1), dtype=torch.complex128, device=device)
                den = torch.zeros((work_box, work_box, work_box // 2 + 1), dtype=torch.float64, device=device)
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
                seed_vols.append(rb.refinement_reference(num, den))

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
    rb._finalize_halfmap_job(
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


def run_blind_job(args, unknown, device, output, abort, devices=None):
    """Mode `blind`: Full v0.2.3 zero-prior blind pipeline (Stage 0 -> Phase 1 -> Phase 2 -> Phase 3 -> PostProcess)."""
    from . import relion_bridge as rb

    if args.in_3dref:
        raise ValueError("--mode blind forbids --in_3dref; blind reconstruction uses zero external reference")
    particles = rb.Particles(args.in_parts, ignore_pose_priors=True, require_halfsets=True)
    symmetry = rb.build_point_group_symmetry(args.sym)
    row_halves = [np.flatnonzero(particles.half == h) for h in (1, 2)]
    t_start = time.perf_counter()
    timings = {}

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext(), torch.no_grad():
        work_box_req = args.global_box_size if args.global_box_size > 0 else args.class2d_box_size
        obs_halves, ct_halves, noise_halves, tau_halves, mic_diags = [], [], [], [], []
        work_box = None
        work_pixel = None
        for rids in row_halves:
            obs, ct, box, px = load_cropped_spectra(
                particles,
                work_box_req,
                device,
                bool(args.invert_contrast),
                row_ids=rids,
                abort=abort,
                evict_fn=rb._evict_page_cache,
            )
            noise, tau = estimate_ctf_noise_signal_prior(obs, ct)
            obs_halves.append(obs)
            ct_halves.append(ct)
            noise_halves.append(noise)
            tau_halves.append(tau)
            mic_diags.append(diagnose_micelle_spectrum(obs, box * px))
            work_box, work_pixel = box, px

        # Stage 0: Independent per-half 2D classification & centering.
        centers_halves = [torch.zeros((len(rids), 2), device=device, dtype=torch.float32) for rids in row_halves]
        stage0_info = {"skipped": bool(args.skip_stage0)}
        if not args.skip_stage0:
            t0 = time.perf_counter()
            s0_halves = {}
            for h_idx in (0, 1):
                res = run_class2d_subset(
                    obs_halves[h_idx],
                    ct_halves[h_idx],
                    work_pixel,
                    n_classes=args.class2d_classes,
                    epochs=args.blind_class2d_epochs,
                    batch_size=args.batch_size,
                    mass_kda=args.mass_kda,
                    shift_sigma=args.class2d_shift_sigma,
                    max_res_A=args.class2d_max_res,
                    auto_freeze=args.class2d_auto_freeze,
                    seed=args.abinitio_seed + (h_idx + 1) * 101,
                    abort=abort,
                )
                centers_halves[h_idx] = res["S"].to(device=device, dtype=torch.float32)
                s0_halves[f"half{h_idx + 1}"] = {
                    "reliable_fraction": round(float(res["reliable"].float().mean().item()), 4),
                    "micelle_diag": res["micelle_diag"],
                    "coarse_centering": res["coarse_centering"],
                }
            stage0_info["halves"] = s0_halves
            timings["stage0_sec"] = round(time.perf_counter() - t0, 3)

        # Phase 1: Zero-prior shared low-pass Ab-Initio initial model from white noise.
        t1 = time.perf_counter()
        ab_box = args.abinitio_box_size if args.abinitio_box_size > 0 else min(32, work_box)
        loader, ab_ctfs, ab_size, ab_pixel = rb.abinitio_particle_loader(
            particles, ab_box, device, bool(args.invert_contrast), abort
        )
        base_shifts_ab = torch.zeros((len(particles.rows), 2), device=device, dtype=torch.float32)
        for rids, c_h in zip(row_halves, centers_halves):
            base_shifts_ab[torch.as_tensor(rids, device=device)] = c_h * (work_pixel / ab_pixel)
        ab_cfg = AbInitioConfig(
            box_size=ab_size,
            iterations=args.blind_abinitio_iterations,
            batch_size=min(args.batch_size, len(particles.rows)),
            n_global_rotations=args.abinitio_global_rotations,
            top_b=min(args.abinitio_top_b, args.abinitio_global_rotations),
            symmetry=args.sym,
            seed=args.abinitio_seed,
            device=str(device),
            devices=None if devices is None else tuple(str(d) for d in devices),
            backend="auto",
            coarse_search_method=args.abinitio_coarse_method,
            rotation_chunk_size=args.abinitio_rotation_chunk_size,
            global_shift_half_width=args.abinitio_shift_range,
            global_shift_step_px=args.abinitio_shift_step,
            recenter_interval=args.abinitio_recenter_interval,
            support_radius=args.abinitio_support_radius,
            solvent_clamp_negative=args.abinitio_solvent_clamp,
            final_global_assignment=False,
        )
        ab_res = run_ab_initio_reconstruction(
            None,
            fourier_coordinates(ab_size),
            ab_ctfs,
            config=ab_cfg,
            particle_loader=loader,
            n_particles=len(particles.rows),
            base_shifts=base_shifts_ab,
        )
        fov = float(work_box) * float(work_pixel)
        seed_vol = _resample_real_seed_to_fourier(
            ab_res.volume_real.detach().cpu().numpy(), ab_pixel, work_box, work_pixel, device
        )
        lp_ang = float(args.init_lowpass) if args.init_lowpass > 0 else 30.0
        seed_lp_r = max(2.0, min(float(max(2, ab_size // 2 - 1)), float(max(2, work_box // 2 - 2)), fov / lp_ang))
        seed_vol = strict_lowpass(seed_vol, seed_lp_r).contiguous()
        timings["phase1_sec"] = round(time.perf_counter() - t1, 3)

        # Phase 2: Independent half-set Polar-Ring global search.
        t2 = time.perf_counter()
        mic_active = [
            args.micelle == "on" or (args.micelle == "auto" and bool(d_info["micelle_detected"]))
            for d_info in mic_diags
        ]
        rounds_spec = _build_global_schedule(args, work_box, work_pixel)
        _, rot_halves, shift_halves, round_logs = run_global_half_rounds(
            obs_halves,
            ct_halves,
            noise_halves,
            tau_halves,
            [seed_vol, seed_vol.clone()],
            centers_halves,
            work_pixel,
            rounds_spec,
            symmetry=symmetry,
            batch_size=args.batch_size,
            micelle_active=mic_active,
            use_solvent_mask=(args.solvent_mask != "off"),
            use_wiener_filter=bool(args.wiener_filter) if args.wiener_filter is not None else True,
            topk=args.global_topk,
            abort=abort,
        )
        for rids, rh, sh in zip(row_halves, rot_halves, shift_halves):
            particles.R[rids] = rh.cpu().numpy()
            particles.S[rids] = sh.cpu().numpy() * (work_pixel / particles.pixels[rids, None])
        timings["phase2_sec"] = round(time.perf_counter() - t2, 3)

        # Release Stage 0 / Phase 2 cropped spectra before Phase 3 full-box local refinement.
        del obs_halves, ct_halves, noise_halves, tau_halves, seed_vol

    # Phase 3: Full-box multi-scale local refinement + 1D CtfRefine + Chen (2013) PostProcess.
    t3 = time.perf_counter()
    blind_args = rb._clone_args_for_blind_phase3(args)
    summary = rb._run_reconstruct_or_refine_core(
        blind_args,
        unknown,
        particles,
        symmetry,
        devices if devices is not None else (device,),
        output,
        abort,
        mode_override="refine",
        extra_summary={
            "mode": "blind",
            "input_pose_priors_ignored": True,
            "reference_map_used": False,
            "stage0": stage0_info,
            "phase1": {
                "box_size": ab_size,
                "pixel_size_A": ab_pixel,
                "shared_seed_radius": seed_lp_r,
                "shared_seed_lowpass_A": round(fov / seed_lp_r, 2),
                "coarse_search_method": args.abinitio_coarse_method,
            },
            "phase2": {
                "box_size": work_box,
                "pixel_size_A": work_pixel,
                "rounds": round_logs,
            },
            "micelle_mode": args.micelle,
            "micelle_active_halves": mic_active,
            "micelle_diag_halves": mic_diags,
        },
    )
    timings["phase3_and_post_sec"] = round(time.perf_counter() - t3, 3)
    timings["total_sec"] = round(time.perf_counter() - t_start, 3)
    blind_summary = {
        "mode": "blind",
        "timings": timings,
        "fsc_0143_resolution_A": summary.get("fsc_0143_resolution_A"),
        "chen2013_fsc_true_0143_A": summary.get("chen2013_fsc_true_0143_A"),
        "micelle_active_halves": mic_active,
        "input_pose_priors_ignored": True,
        "reference_map_used": False,
    }
    rb.atomic_text(output / "blind_summary.json", json.dumps(blind_summary, indent=2, allow_nan=False) + "\n")


__all__ = [
    "estimate_ctf_noise_signal_prior",
    "load_cropped_spectra",
    "parse_band_pair",
    "parse_float_list",
    "parse_int_list",
    "run_blind_job",
    "run_class2d_job",
    "run_class2d_subset",
    "run_global_half_rounds",
    "run_global_job",
]
