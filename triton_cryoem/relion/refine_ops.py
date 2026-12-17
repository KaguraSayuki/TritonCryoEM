"""Core 3D Fourier reconstruction, noise whitening, paired local-cone E-step, and soft M-step operators."""

from __future__ import annotations

from functools import partial
import math

import numpy as np
import torch

from .._refinement_common import fp64_device
import torch.nn.functional as F

from ..ab_initio import evaluate_ctf, project_fourier
from ..micelle import AnnularMicelleDeflator
from ..postprocess import postprocess_half_maps as _postprocess_half_maps
from ..symmetry import (
    deduplicate_local_cone_under_symmetry,
    is_exact_cubic_lattice_group,
    symmetrize_halfspace_cubic_exact,
)
from .particles import Particles
from .star_io import read_mrc


def even_ceil(value: float) -> int:
    return 2 * int(math.ceil(float(value) / 2.0))


def compact_disk(size: int, radius: int, device: torch.device):
    ky = torch.arange(size, device=device, dtype=torch.int32)
    ky = torch.where(ky < size // 2, ky, ky - size)
    kx = torch.arange(size // 2 + 1, device=device, dtype=torch.int32)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    keep = (xx.square() + yy.square() <= radius * radius) & ((xx > 0) | (yy >= 0))
    flat = torch.nonzero(keep.flatten(), as_tuple=False).flatten()
    return flat, xx.flatten()[flat].contiguous(), yy.flatten()[flat].contiguous()


def _worker_rotation_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    # These matrices are only 3x3. An explicit contraction avoids retaining a
    # large cuBLAS/hipBLAS workspace for every transient DevicePool stream.
    return (left[..., :, :, None] * right[..., None, :, :]).sum(dim=-2)


def accumulate_half(batches, padded_size: int, output_pixel: float, symmetry: np.ndarray, device: torch.device,
                    *, concurrent: bool = False):
    if device.type == "cpu":
        from ..distributed import _cpu_backproject
        backproject_v1 = backproject_v2 = _cpu_backproject
    else:
        from .._kernels_impl import triton_mstep_backproject_v1, triton_mstep_backproject_v2
        backproject_v1, backproject_v2 = triton_mstep_backproject_v1, triton_mstep_backproject_v2
        if concurrent:
            from ..distributed import _native_call
            backproject_v1 = partial(_native_call, backproject_v1)
            backproject_v2 = partial(_native_call, backproject_v2)

    p = padded_size
    shape = (p, p, p // 2 + 1)
    wide = fp64_device(device)
    numerator = torch.zeros(shape, dtype=torch.complex128, device=wide)
    denominator = torch.zeros(shape, dtype=torch.float64, device=wide)

    group_f64 = torch.as_tensor(symmetry, dtype=torch.float64, device=wide)
    cubic_collapse = len(group_f64) > 1 and is_exact_cubic_lattice_group(group_f64)
    active_group = (group_f64[:1] if cubic_collapse else group_f64).float().to(device)

    for batch in batches():
        Y, R, S, C = (batch[k] for k in ("Y", "R", "S", "C"))
        d, a = batch["D"], batch["a"]
        if d > p or a < output_pixel - 1e-8:
            raise ValueError("Native sampling does not fit output grid")

        coordinate_scale = p * output_pixel / (d * a)
        unit_grid = (d == p) and math.isclose(coordinate_scale, 1.0, rel_tol=0.0, abs_tol=1e-7)

        if unit_grid:
            # Fast V2 lock-free CSR Brick-Gather path!
            for G in active_group:
                R_g = (_worker_rotation_product(G, R) if concurrent and device.type == "cuda"
                       else G[None] @ R).contiguous()
                gn, gd = backproject_v2(
                    Y,
                    R_g,
                    C.contiguous(),
                    shifts=S.contiguous(),
                    fourier_radius_cutoff=float(d // 2 - 1),
                    interpolation="linear",
                )
                alpha = 1.0 if cubic_collapse else (1.0 / len(group_f64))
                numerator.add_(gn.to(wide).to(torch.complex128), alpha=alpha)
                denominator.add_(gd.to(wide).to(torch.float64), alpha=alpha)
        else:
            ky = torch.arange(d, dtype=torch.float64, device=wide)
            ky = torch.where(ky < d // 2, ky, ky - d)
            kx = torch.arange(d // 2 + 1, dtype=torch.float64, device=wide)
            sr = torch.remainder(S[:, 0].to(wide).double(), d)
            sc = torch.remainder(S[:, 1].to(wide).double(), d)
            phase = (2.0 * math.pi / d) * (
                sr[:, None, None] * ky[None, :, None] + sc[:, None, None] * kx[None, None, :]
            )
            phase = torch.remainder(phase, 2.0 * math.pi).float().to(device)
            aligned = Y * torch.polar(torch.ones_like(phase), phase)
            aligned = aligned * ((a / output_pixel) ** 2)

            grid = torch.zeros((len(Y), p, p // 2 + 1), dtype=torch.complex64, device=device)
            rows = torch.remainder(ky.long(), p).to(device)
            grid[:, rows, : d // 2 + 1] = aligned

            effective_ctf = C.clone()
            effective_ctf[:, 6] = d * a / p

            for G in active_group:
                R_g = (_worker_rotation_product(G, R) if concurrent and device.type == "cuda"
                       else G[None] @ R)
                scaled_R = (coordinate_scale * R_g).contiguous()
                gn, gd = backproject_v1(
                    grid,
                    scaled_R,
                    effective_ctf.contiguous(),
                    fourier_radius_cutoff=float(d // 2 - 1),
                )
                alpha = 1.0 if cubic_collapse else (1.0 / len(group_f64))
                numerator.add_(gn.to(wide).to(torch.complex128), alpha=alpha)
                denominator.add_(gd.to(wide).to(torch.float64), alpha=alpha)

    if cubic_collapse:
        numerator, denominator = symmetrize_halfspace_cubic_exact(
            numerator, denominator, group_f64, average=True
        )
    return numerator, denominator


def divide_accumulators(numerator: torch.Tensor, denominator: torch.Tensor, regularization: float = 0.0):
    d = denominator + regularization
    valid = d > 0
    safe = torch.where(valid, d, torch.ones_like(d))
    result = torch.where(valid, numerator / safe, torch.zeros_like(numerator))
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Nonfinite reconstructed spectrum")
    return result.to(torch.complex64).contiguous()


def refinement_reference(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    positive = denominator[denominator > 0]
    if not positive.numel():
        raise ValueError("Empty Fourier coverage")
    regularization = 0.02 * float(positive.median())
    return divide_accumulators(numerator, denominator, regularization)



def _physical_shell_index(kx: torch.Tensor, ky: torch.Tensor, d: int, a: float, size: int, output_pixel: float) -> torch.Tensor:
    scale = (float(size) * float(output_pixel)) / (float(d) * float(a))
    rad = torch.sqrt(kx.float().square() + ky.float().square()) * scale
    return rad.round().long().clamp(0, size // 2)


def _scatter_whitened_slices(
    num: torch.Tensor,
    den: torch.Tensor,
    z_compact: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    rotations: torch.Tensor,
    ctf_vals: torch.Tensor,
    inv_nu_k: torch.Tensor,
    rho: torch.Tensor,
    p: int,
    active_group: torch.Tensor,
    alpha: float,
) -> None:
    """Device-agnostic FP64 trilinear half-space scatter matching Triton's exact Hermitian adjoint."""
    h = p // 2 + 1
    k_vec = torch.stack((kx.to(torch.float64), ky.to(torch.float64)), dim=-1)
    beta = torch.where((kx == 0) & (ky == 0), 1.0, 2.0).to(torch.float64)[None, :]
    w_src = inv_nu_k.to(torch.float64)[None, :] * rho.to(torch.float64)[:, None] * float(alpha)
    source_base = (z_compact.to(torch.complex128) * ctf_vals.to(torch.float64)) * w_src
    coverage_base = (ctf_vals.to(torch.float64).square()) * w_src

    num_flat = num.reshape(-1)
    den_flat = den.reshape(-1)
    r64 = rotations.to(torch.float64)

    for g in active_group:
        g64 = g.to(device=r64.device, dtype=torch.float64)
        rg = (g64[None, :, :, None] * r64[:, None, :, :]).sum(dim=-2)
        q = rg[:, None, :, 0] * k_vec[None, :, 0, None] + rg[:, None, :, 1] * k_vec[None, :, 1, None]
        flip = q[..., 0] < 0
        q = torch.where(flip[..., None], -q, q)
        b = q.floor().long()
        t = q - b.to(torch.float64)
        source = torch.where(flip, source_base.conj(), source_base)
        for ez in (0, 1):
            wz = t[..., 2] if ez else (1.0 - t[..., 2])
            z = (b[..., 2] + ez) % p
            for ey in (0, 1):
                wyz = wz * (t[..., 1] if ey else (1.0 - t[..., 1]))
                y = (b[..., 1] + ey) % p
                for ex in (0, 1):
                    w_tri = wyz * (t[..., 0] if ex else (1.0 - t[..., 0]))
                    x = b[..., 0] + ex
                    valid = (x >= 0) & (x < h)
                    boundary = (x == 0) | (x == p // 2)
                    self_conj = boundary & (y == (-y) % p) & (z == (-z) % p)
                    w = beta * w_tri * torch.where(self_conj, 1.0, 0.5) * valid
                    idx = ((z * p + y) * h + x.clamp(0, h - 1)).reshape(-1)
                    val = w * source
                    val = torch.where(self_conj, torch.complex(val.real, torch.zeros_like(val.real)), val)
                    num_flat.scatter_add_(0, idx, val.reshape(-1))
                    den_flat.scatter_add_(0, idx, (w * coverage_base).reshape(-1))
                    paired = boundary & ~self_conj & valid
                    if bool(paired.any()):
                        partner = (((-z) % p * p + (-y) % p) * h + x.clamp(0, h - 1)).reshape(-1)
                        p_mask = paired.reshape(-1)
                        num_flat.scatter_add_(0, partner[p_mask], val.conj().reshape(-1)[p_mask])
                        den_flat.scatter_add_(0, partner[p_mask], (w * coverage_base).reshape(-1)[p_mask])

    j = (-torch.arange(p, device=num.device)) % p
    for col in (0, p // 2):
        a_slice = num[:, :, col].clone()
        b_slice = den[:, :, col].clone()
        num[:, :, col] = 0.5 * (a_slice + a_slice[j[:, None], j[None]].conj())
        den[:, :, col] = 0.5 * (b_slice + b_slice[j[:, None], j[None]])


def estimate_half_shell_noise_variance_parts(
    batches,
    reference: torch.Tensor,
    output_pixel: float,
    size: int,
    resolution: float,
    device: torch.device,
    *,
    concurrent: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate per-half residual shell power `(num_sh, den_sh)` in FP64 (strictly single-half)."""
    p = int(reference.shape[0])
    n_shells = size // 2 + 1
    wide = fp64_device(device)
    num_sh = torch.zeros((n_shells,), dtype=torch.float64, device=wide)
    den_sh = torch.zeros_like(num_sh)

    for batch in batches():
        Y, R, S, C = (batch[k] for k in ("Y", "R", "S", "C"))
        d, a = batch["D"], batch["a"]
        radius = d // 2 - 1
        if resolution > 0:
            radius = min(radius, int(math.floor(d * a / resolution)))
        if radius < 1:
            continue
        flat, kx, ky = compact_disk(d, radius, device)
        coords = torch.stack((kx, ky), dim=-1).long()
        compact = Y.flatten(1)[:, flat] * ((a / output_pixel) ** 2)
        shifts = S.to(wide).double()
        phi = (2.0 * math.pi / d) * (
            shifts[:, 0:1] * ky[None, :].to(wide) + shifts[:, 1:2] * kx[None, :].to(wide)
        )
        y_aligned = compact * torch.polar(torch.ones_like(phi), phi).to(torch.complex64).to(device)
        scale = p * output_pixel / (d * a)
        r_scaled = (scale * R).contiguous()
        s_proj = project_fourier(reference, r_scaled, coords)
        ctf_v = evaluate_ctf(C, coords, d).to(torch.float32)
        res2 = (y_aligned - s_proj * ctf_v).abs().square().to(wide).double()
        beta = torch.where((kx == 0) & (ky == 0), 0.0, 2.0).to(wide).double()
        sh_k = _physical_shell_index(kx, ky, d, a, size, output_pixel).to(wide)
        num_sh.scatter_add_(0, sh_k, (res2 * beta[None, :]).sum(dim=0))
        den_sh.scatter_add_(0, sh_k, beta * float(len(Y)))
    return num_sh, den_sh


def finalize_shell_noise_variance(num_sh: torch.Tensor, den_sh: torch.Tensor) -> torch.Tensor:
    """Convert FP64 residual shell sums into smoothed positive inverse variance `inv_nu[0..size//2]`."""
    raw = num_sh / den_sh.clamp_min(1.0)
    pos = raw[den_sh > 0]
    pos = pos[pos > 0]
    if pos.numel() == 0:
        return torch.ones_like(num_sh, dtype=torch.float32)
    med = float(torch.median(pos).item())
    if not math.isfinite(med) or med <= 0.0:
        return torch.ones_like(num_sh, dtype=torch.float32)
    filled = torch.where((den_sh > 0) & (raw > 0), raw, torch.full_like(raw, med))
    nu_np = filled.detach().cpu().numpy()
    nu_pad = np.pad(nu_np, (1, 1), mode="edge")
    nu_smooth = (nu_pad[:-2] + nu_pad[1:-1] + nu_pad[2:]) / 3.0
    nu_smooth = np.maximum(nu_smooth, 1e-4 * med)
    inv_nu = (1.0 / nu_smooth).astype(np.float32)
    return torch.from_numpy(inv_nu).to(device=num_sh.device, dtype=torch.float32).contiguous()


def _defocus_grid_from_args(defocus_range: float, defocus_step: float, device: torch.device) -> torch.Tensor:
    if not math.isfinite(defocus_range) or defocus_range <= 0 or not math.isfinite(defocus_step) or defocus_step <= 0:
        raise ValueError("--defocus_range and --defocus_step must be finite and positive")
    n_half = max(1, int(round(float(defocus_range) / float(defocus_step))))
    grid = torch.arange(-n_half, n_half + 1, device=device, dtype=torch.float32) * float(defocus_step)
    return grid.contiguous()


def _accumulate_soft_batch_general(
    num: torch.Tensor,
    den: torch.Tensor,
    y_compact: torch.Tensor,
    r_base: torch.Tensor,
    s_base: torch.Tensor,
    ctf_batch: torch.Tensor,
    cone: torch.Tensor,
    shifts: torch.Tensor,
    post: dict[str, torch.Tensor],
    kx: torch.Tensor,
    ky: torch.Tensor,
    inv_nu_k: torch.Tensor,
    d: int,
    scale: float,
    p: int,
    active_group: torch.Tensor,
    group_order: int,
    cubic_collapse: bool,
) -> None:
    """Exact shift-mixture-weighted whitened soft M-step for CPU, multi-optics, or oversampled batches."""
    if y_compact.device.type == "mps":
        # Non-native sampling uses the upstream FP64 reference scatter.
        y_compact, r_base, s_base, ctf_batch, cone, shifts, kx, ky, inv_nu_k = (
            x.cpu() for x in (y_compact, r_base, s_base, ctf_batch, cone, shifts, kx, ky, inv_nu_k)
        )
        post = {k: v.cpu() if torch.is_tensor(v) else v for k, v in post.items()}
    n_idx_all, r_slot_all = torch.nonzero(post["active_rot"], as_tuple=True)
    if n_idx_all.numel() == 0:
        return
    coords = torch.stack((kx, ky), dim=-1).long()
    ctf_all = evaluate_ctf(ctf_batch, coords, d).to(torch.float64)
    ky_d = ky.to(torch.float64)
    kx_d = kx.to(torch.float64)
    phi_off = (2.0 * math.pi / d) * (
        shifts[:, 0:1].double() * ky_d[None, :] + shifts[:, 1:2].double() * kx_d[None, :]
    )
    e_off = torch.polar(torch.ones_like(phi_off), phi_off)  # [M_shift, K]
    alpha = 1.0 if cubic_collapse else (1.0 / float(group_order))

    chunk = 128
    for t0 in range(0, int(n_idx_all.numel()), chunk):
        t1 = min(t0 + chunk, int(n_idx_all.numel()))
        n_idx = n_idx_all[t0:t1]
        r_slot = r_slot_all[t0:t1]
        j_sel = post["j_top"][n_idx, r_slot]
        rho_sel = post["rho_top"][n_idx, r_slot].clamp_min(1e-8)
        p_q_sel = post["p_top_q"][n_idx, r_slot] / rho_sel[:, None]  # conditional shift weights sum to 1

        phi_base = (2.0 * math.pi / d) * (
            s_base[n_idx, 0:1].double() * ky_d[None, :] + s_base[n_idx, 1:2].double() * kx_d[None, :]
        )
        e_base = torch.polar(torch.ones_like(phi_base), phi_base)
        # Accumulate shift mixture sum_q w_q * exp(i * phi_off[q]) without BLAS
        # calls so transient DevicePool worker streams retain zero BLAS workspace.
        p_q_d = p_q_sel.double()
        mix_re = torch.zeros((t1 - t0, e_off.shape[1]), dtype=torch.float64, device=e_off.device)
        mix_im = torch.zeros_like(mix_re)
        for q_i in range(e_off.shape[0]):
            wq = p_q_d[:, q_i : q_i + 1]
            mix_re.add_(wq * e_off.real[q_i : q_i + 1])
            mix_im.add_(wq * e_off.imag[q_i : q_i + 1])
        z_mix = y_compact[n_idx].to(torch.complex128) * e_base * torch.complex(mix_re, mix_im)

        r_sel = _worker_rotation_product(r_base[n_idx], cone[j_sel])
        if scale != 1.0:
            r_sel = r_sel * scale
        _scatter_whitened_slices(
            num,
            den,
            z_mix,
            kx,
            ky,
            r_sel,
            ctf_all[n_idx],
            inv_nu_k,
            rho_sel,
            p,
            active_group,
            alpha,
        )


def refine_stage(
    batches,
    particles: Particles,
    reference: torch.Tensor,
    output_pixel: float,
    resolution: float,
    angle_step: float,
    shift_step_A: float,
    defocus_polish: bool,
    *,
    concurrent: bool = False,
    inv_nu_shells: torch.Tensor | None = None,
    posterior_mode: str = "soft",
    posterior_mass: float = 0.999,
    max_rot_keep: int = 8,
    shift_half_width: int = 1,
    defocus_range: float = 200.0,
    defocus_step: float = 100.0,
    defocus_method: str = "paired",
    cone_rescore: bool = True,
    micelle_band: tuple[float, float] | None = None,
    symmetry: np.ndarray | None = None,
    size: int | None = None,
    mstep_method: str = "auto",
    accumulate_soft: bool = False,
):
    from ..refinement_v2 import (
        InVRAMAccumulator,
        accumulate_whitened_soft_mstep_batch,
        build_bcc_so3_cone_grid,
        build_shift_stencil,
        select_posterior_topk,
        triton_estep_local_cone,
        triton_estep_local_cone_rescorable,
        triton_refine_defocus_1d,
    )

    device, p = reference.device, reference.shape[0]
    native_size = p if size is None else int(size)
    if device.type == "cpu":
        from ..distributed import _cpu_local_cone, _cpu_refine_defocus

        score_cone, score_defocus = _cpu_local_cone, _cpu_refine_defocus
        score_cone_rescorable = None
        soft_mstep_gpu = None
    else:
        score_cone = triton_estep_local_cone
        score_cone_rescorable = triton_estep_local_cone_rescorable
        score_defocus = triton_refine_defocus_1d
        soft_mstep_gpu = accumulate_whitened_soft_mstep_batch
        if concurrent:
            from ..distributed import _native_call

            score_cone = partial(_native_call, score_cone)
            score_cone_rescorable = partial(_native_call, score_cone_rescorable)
            score_defocus = partial(_native_call, score_defocus)
            soft_mstep_gpu = partial(_native_call, soft_mstep_gpu)

    cone, log_w = build_bcc_so3_cone_grid(angle_step, 2.0 * angle_step, device=device)
    wide = fp64_device(device)
    group_f64 = (
        torch.as_tensor(symmetry, dtype=torch.float64, device=wide)
        if symmetry is not None
        else torch.eye(3, dtype=torch.float64, device=wide)[None]
    )
    if len(group_f64) > 1 and len(cone) > 1:
        cone, log_w, _ = deduplicate_local_cone_under_symmetry(
            torch.eye(3, device=device, dtype=cone.dtype), cone, log_w, group_f64
        )
    cubic_collapse = len(group_f64) > 1 and is_exact_cubic_lattice_group(group_f64)
    active_group = group_f64[:1].to(torch.float32) if cubic_collapse else group_f64.to(torch.float32)

    use_soft_mstep = bool(accumulate_soft and posterior_mode == "soft")
    numerator = torch.zeros((p, p, p // 2 + 1), dtype=torch.complex128, device=wide) if use_soft_mstep else None
    denominator = torch.zeros((p, p, p // 2 + 1), dtype=torch.float64, device=wide) if use_soft_mstep else None
    delta_grid = _defocus_grid_from_args(defocus_range, defocus_step, device) if defocus_polish else None
    deflator_cache: dict[tuple[int, float, int], AnnularMicelleDeflator] = {}

    for batch in batches():
        Y, R, S, C = (batch[k] for k in ("Y", "R", "S", "C"))
        d, a = batch["D"], batch["a"]
        radius = d // 2 - 1
        if resolution > 0:
            radius = min(radius, int(math.floor(d * a / resolution)))
        if radius < 1:
            raise ValueError("Alignment resolution leaves no usable frequencies")
        flat, kx, ky = compact_disk(d, radius, device)
        amp_scale = (a / output_pixel) ** 2
        compact = (Y.flatten(1)[:, flat] * amp_scale).contiguous()
        shifts = build_shift_stencil(int(shift_half_width), shift_step_A / a, device=device)

        if inv_nu_shells is not None:
            sh_al = _physical_shell_index(kx, ky, d, a, native_size, output_pixel)
            inv_nu_al = inv_nu_shells[sh_al].contiguous()
            weights = (2.0 * inv_nu_al).contiguous()
        else:
            inv_nu_al = torch.ones((len(flat),), dtype=torch.float32, device=device)
            weights = torch.full((len(flat),), 2.0, device=device)
        weights[(kx == 0) & (ky == 0)] = 0.0
        scale = p * output_pixel / (d * a)
        r_scaled = (scale * R).contiguous()

        deflator = None
        if micelle_band is not None:
            cache_key = (d, float(a), radius)
            deflator = deflator_cache.get(cache_key)
            if deflator is None:
                deflator = AnnularMicelleDeflator(
                    reference,
                    kx,
                    ky,
                    weights,
                    d0=d,
                    fov=float(d) * float(a),
                    band_A=micelle_band,
                    coordinate_scale=scale,
                )
                deflator_cache[cache_key] = deflator

        rescore_fn = None
        if defocus_polish and cone_rescore and score_cone_rescorable is not None:
            scores, rescore_fn = score_cone_rescorable(
                reference,
                compact,
                r_scaled,
                S.contiguous(),
                C.contiguous(),
                cone,
                shifts,
                kx,
                ky,
                weights,
                d0=d,
            )
            if concurrent and device.type == "cuda":
                from ..distributed import _native_call

                rescore_fn = partial(_native_call, rescore_fn)
        else:
            scores = score_cone(
                reference,
                compact,
                r_scaled,
                S.contiguous(),
                C.contiguous(),
                cone,
                shifts,
                kx,
                ky,
                weights,
                d0=d,
            )
        if deflator is not None and deflator.active:
            scores = deflator.deflate_scores(
                scores, compact, R, S, C, cone, shifts, concurrent=(concurrent and device.type == "cuda")
            )
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("Nonfinite local alignment scores")

        if defocus_polish:
            # Find MAP pose for 1D defocus polish, then optionally rescore the cached cone with updated CTF!
            ell_init = -0.5 * scores + log_w[None, :, None]
            best_init = ell_init.flatten(1).argmax(dim=1)
            rot_init = torch.div(best_init, len(shifts), rounding_mode="floor")
            sh_init = best_init.remainder(len(shifts))
            r_map = (
                _worker_rotation_product(R, cone[rot_init])
                if concurrent and device.type == "cuda"
                else torch.bmm(R, cone[rot_init])
            ).contiguous()
            s_map = (S + shifts[sh_init]).contiguous()
            df_kwargs = {"d0": d}
            if device.type == "cuda":
                df_kwargs["method"] = defocus_method
            scores_df = score_defocus(
                reference,
                compact,
                (scale * r_map).contiguous(),
                s_map,
                C.contiguous(),
                delta_grid,
                kx,
                ky,
                weights,
                **df_kwargs,
            )
            valid_df = (C[:, :2].min(dim=1).values[:, None] + delta_grid[None, :]) > 0
            scores_df = scores_df.masked_fill(~valid_df, float("inf"))
            if not bool(torch.isfinite(scores_df).any(dim=1).all()):
                raise ValueError("No valid defocus candidate")
            delta = delta_grid[scores_df.argmin(dim=1)]
            if bool((delta != 0).any()):
                C = C.clone()
                C[:, :2] += delta[:, None]
                if cone_rescore:
                    if rescore_fn is not None:
                        scores = rescore_fn(C.contiguous())
                    else:
                        scores = score_cone(
                            reference,
                            compact,
                            r_scaled,
                            S.contiguous(),
                            C.contiguous(),
                            cone,
                            shifts,
                            kx,
                            ky,
                            weights,
                            d0=d,
                        )
                    if deflator is not None and deflator.active:
                        scores = deflator.deflate_scores(
                            scores,
                            compact,
                            R,
                            S,
                            C,
                            cone,
                            shifts,
                            concurrent=(concurrent and device.type == "cuda"),
                        )
                    if not bool(torch.isfinite(scores).all()):
                        raise ValueError("Nonfinite rescored local alignment scores")

        if posterior_mode == "soft":
            post = select_posterior_topk(
                scores,
                log_w,
                mass_target=float(posterior_mass),
                max_rot_keep=int(max_rot_keep),
            )
            r_new = (
                _worker_rotation_product(R, cone[post["best_j"]])
                if concurrent and device.type == "cuda"
                else torch.bmm(R, cone[post["best_j"]])
            ).contiguous()
            s_new = (S + shifts[post["best_q"]]).contiguous()
            if use_soft_mstep:
                r_recon = d // 2 - 1
                flat_rec, kx_rec, ky_rec = compact_disk(d, r_recon, device)
                compact_rec = (Y.flatten(1)[:, flat_rec] * amp_scale).contiguous()
                if inv_nu_shells is not None:
                    sh_rec = _physical_shell_index(kx_rec, ky_rec, d, a, native_size, output_pixel)
                    inv_nu_rec = inv_nu_shells[sh_rec].contiguous()
                else:
                    inv_nu_rec = torch.ones((len(flat_rec),), dtype=torch.float32, device=device)

                unit_grid = (d == p) and math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-7)
                if unit_grid and soft_mstep_gpu is not None and len(active_group) == 1:
                    acc_b = InVRAMAccumulator(p, device=device, mode="fp64")
                    soft_mstep_gpu(
                        acc_b,
                        compact_rec,
                        R.contiguous(),
                        S.contiguous(),
                        C.contiguous(),
                        cone,
                        shifts,
                        post,
                        kx_rec,
                        ky_rec,
                        inv_nu_rec,
                        d0=d,
                        fourier_radius_cutoff=float(r_recon),
                        symmetry_group=None,
                        method=mstep_method,
                    )
                    gn64, gd64 = acc_b.finalize_fp64()
                    numerator.add_(gn64)
                    denominator.add_(gd64)
                else:
                    _accumulate_soft_batch_general(
                        numerator,
                        denominator,
                        compact_rec,
                        R,
                        S,
                        C,
                        cone,
                        shifts,
                        post,
                        kx_rec,
                        ky_rec,
                        inv_nu_rec,
                        d,
                        scale,
                        p,
                        active_group,
                        len(group_f64),
                        cubic_collapse,
                    )
        else:
            best = scores.flatten(1).argmin(dim=1)
            rotation_id = torch.div(best, len(shifts), rounding_mode="floor")
            shift_id = best.remainder(len(shifts))
            selected_cone = cone[rotation_id]
            r_new = (
                _worker_rotation_product(R, selected_cone)
                if concurrent and device.type == "cuda"
                else torch.bmm(R, selected_cone)
            ).contiguous()
            s_new = (S + shifts[shift_id]).contiguous()

        particles.commit(batch["ids"], r_new, s_new, C)

    if use_soft_mstep:
        return numerator, denominator
    return None, None


def add_initial_reference(
    reference: torch.Tensor, filename, output_pixel: float, size: int, *, lowpass_A: float = 40.0
) -> torch.Tensor:
    """Inject <= 1/lowpass_A low-pass shared seed scaled within this half."""
    data, pixels = read_mrc(filename)
    if (
        data.ndim != 3
        or len(set(data.shape)) != 1
        or min(pixels) <= 0
        or not np.allclose(pixels, pixels[0], atol=1e-6)
    ):
        raise ValueError("Initial reference must be cubic with isotropic pixels")
    device, p = reference.device, reference.shape[0]
    source_size = data.shape[0]
    coordinate = (torch.arange(size, device=device) - size // 2) * output_pixel / pixels[0] + source_size // 2
    normalized = 2.0 * (coordinate + 0.5) / source_size - 1.0
    zz, yy, xx = torch.meshgrid(normalized, normalized, normalized, indexing="ij")
    grid = torch.stack((xx, yy, zz), dim=-1)[None]
    source = torch.as_tensor(data, device=device)[None, None]
    sampled = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    margin = (p - size) // 2
    sampled = F.pad(sampled, (margin, margin) * 3)
    seed = torch.fft.rfftn(torch.fft.ifftshift(sampled)).contiguous()
    q = torch.fft.fftfreq(p, d=output_pixel, device=device)
    x = torch.fft.rfftfreq(p, d=output_pixel, device=device)
    radius2 = q[:, None, None].square() + q[None, :, None].square() + x[None, None, :].square()
    cutoff = 40.0 if not math.isfinite(float(lowpass_A)) or float(lowpass_A) <= 0 else float(lowpass_A)
    low = radius2 <= (1.0 / cutoff) ** 2
    energy = seed[low].abs().square().sum()
    if float(energy) <= 0:
        raise ValueError("Initial reference has no low-frequency signal")
    gain = (seed[low].conj() * reference[low]).real.sum() / energy
    result = reference.clone()
    result[low] = gain * seed[low]
    return result


def unfiltered_real_map(spectrum: torch.Tensor, size: int) -> np.ndarray:
    """Crop to native box and apply exact 3D Cartesian trilinear `sinc^2` deapodization."""
    p = spectrum.shape[0]
    volume = torch.fft.fftshift(torch.fft.irfftn(spectrum, s=(p, p, p)), dim=(-3, -2, -1))
    start = (p - size) // 2
    volume = volume[start : start + size, start : start + size, start : start + size]
    coordinate = (torch.arange(size, device=volume.device, dtype=torch.float32) - size // 2) / p
    response = torch.sinc(coordinate).square()
    correction = response[:, None, None] * response[None, :, None] * response[None, None, :]
    volume = volume / correction
    if not bool(torch.isfinite(volume).all()):
        raise ValueError("Nonfinite half-map")
    return volume.cpu().numpy().astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Unmasked & Chen (2013) Phase-Randomized Masked FSC Post-Processing
# ---------------------------------------------------------------------------
def postprocess_half_maps(
    half1: np.ndarray,
    half2: np.ndarray,
    pixel: float,
    *,
    mask: np.ndarray | None = None,
    auto_mask: bool = False,
    randomize_repeats: int = 4,
    seed: int = 1002804,
    radius_limit_A: float | None = None,
    return_mask: bool = False,
):
    return _postprocess_half_maps(
        half1,
        half2,
        pixel,
        mask=mask,
        auto_mask=auto_mask,
        randomize_repeats=randomize_repeats,
        seed=seed,
        radius_limit_A=radius_limit_A,
        return_mask=return_mask,
    )

