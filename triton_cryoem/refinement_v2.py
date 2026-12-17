"""TritonCryoEM v0.2.0 — Closed-Loop Local-Cone Refinement, Colored-Noise Whitening,
Bayesian Soft Marginalization, In-VRAM Compensated Accumulation, Per-Particle Defocus
Refinement, and Point-Group Symmetry (Octahedral O / Cn / Dn).

Implements Astra SPEC_v0.2.0:
1. `triton_estep_local_cone`: Particle-major fused in-register `(SO(3) x R^2)` local-cone
   likelihood kernel using the exact `T_{nj}` / `Z_{nj} H_q` rotation-translation
   factorization (zero 4D intermediate slice materialization, zero atomics, zero VGPR spills).
2. `triton_refine_defocus_1d`: Per-particle 1D defocus offset refinement in registers
   (`chi + pi * lambda * s^2 * delta_df`) without re-interpolating the 3D volume.
3. `soft_mstep_microbatch_v2`: Shell-whitened (`1 / nu_h(r)`), shift-mixture-aggregated
   Top-K (`>= 99.9%` retained posterior mass) lock-free CSR Brick-Gather M-step accumulating
   directly in GPU VRAM (`complex128/float64` or Knuth 6-FLOP `TwoSum` `float32 x 2`).
4. `build_bcc_so3_cone_grid` & `build_octahedral_group`: Body-centered cubic tangent-space
   `SO(3)` local grids with Haar measure weights, plus exact 24-element Octahedral `O`
   symmetry group for general point-symmetric reconstruction.
"""

from __future__ import annotations

import itertools
import math
from typing import Callable, Literal

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._kernels_impl import (
    IS_HIP,
    _brick_gather_v2,
    _ctf_at,
    _gather_geometry_v2,
    _gather_sources_v2,
    _plane_bricks_v2,
    _prepare_ctf,
    _real_view,
    _shift_phase_v2,
    _symmetrize_backproject_kernel,
    _target_key,
    triton_mstep_backproject_v2,
)



from ._refinement_accum import (
    InVRAMAccumulator,
    _twosum_accum_kernel,
    build_bcc_so3_cone_grid,
    build_octahedral_group,
    build_shift_stencil,
    rodrigues_exp_so3,
    twosum_add_inplace,
)
from ._refinement_kernels import (
    _cone_autotune_configs,
    _defocus_pair_basis,
    _defocus_pair_sums,
    _local_cone_score_kernel,
    _paired_cone_phases,
    _prep_defocus_trig_features_kernel,
    _prep_local_cone_features_kernel,
    _shift_mixture_sources_kernel,
)


def _cone_shift_pairs(offsets: torch.Tensor):
    """Match exact opposites in any order, preserving input indices for scatter."""
    if len(offsets) < 3 or len(offsets) % 2 == 0:
        return None
    rows = offsets.detach().tolist()
    index = {tuple(row): i for i, row in enumerate(rows)}
    if len(index) != len(rows) or (0, 0) not in index:
        return None
    pos, neg = [], []
    for (r, c), i in index.items():
        opposite = index.get((-r, -c))
        if opposite is None or not (math.isfinite(r) and math.isfinite(c)):
            return None
        if i < opposite:
            pos.append(i)
            neg.append(opposite)
    pad = [-1] * (_next_pow2(len(pos)) - len(pos))
    return torch.tensor(pos + pad + neg + pad + [index[0, 0]],
                        dtype=torch.int32, device=offsets.device)




def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def triton_estep_local_cone(
    volume: torch.Tensor,
    y_compact: torch.Tensor,
    r_base: torch.Tensor,
    shifts_base: torch.Tensor,
    ctf_params_d0: torch.Tensor,
    q_cone: torch.Tensor,
    shift_Offsets_d0: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    w_k: torch.Tensor,
    d0: int = 360,
    *,
    paired_shifts: bool = True,
) -> torch.Tensor:
    """Evaluate whitened squared residuals `d_{njq}` `[N_b, M_rot, M_shift]` in-register.

    Note: `ctf_params_d0[:, 6]` must hold `apix_0` (`1.34` for EMPIAR-10028) so `D0 * apix_0 = L`
    matches the exact physical wave-numbers `(kx, ky)` at every pyramid box size `D_vol <= D0`!

    The default shares cosine and sine contractions between opposite
    offsets. Only symmetric stencils with unique offsets and a single center
    qualify. Pair detection reads the small stencil on the host. Other stencils
    and graph capture use the original path, as does `paired_shifts=False`.
    FP32 summation order may differ.
    """
    return _evaluate_local_cone(
        volume, y_compact, r_base, shifts_base, ctf_params_d0, q_cone,
        shift_Offsets_d0, kx, ky, w_k, d0, paired_shifts,
    )[0]


def triton_estep_local_cone_rescorable(
    volume: torch.Tensor,
    y_compact: torch.Tensor,
    r_base: torch.Tensor,
    shifts_base: torch.Tensor,
    ctf_params_d0: torch.Tensor,
    q_cone: torch.Tensor,
    shift_Offsets_d0: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    w_k: torch.Tensor,
    d0: int = 360,
    *,
    paired_shifts: bool = True,
    max_cache_bytes: int = 256 * 1024**2,
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """Score a fixed cone, returning a one-use scorer for the updated CTF.

    Only the interpolation S[n,j,k] and offset phases are shared. Use on the
    same stream without modifying the input tensors between calls. Exceeding
    the storage budget, untracked inputs, or a tracked in-place change forces
    full recomputation. No projection survives a rescore or enters a global cache.
    """
    before = (volume, y_compact, r_base, shifts_base)
    after = (q_cone, shift_Offsets_d0, kx, ky, w_k)
    fixed = before + after
    versions = None
    if (volume.dtype == torch.complex64
            and r_base.dtype == q_cone.dtype == torch.float32
            and not any(t.is_inference() for t in fixed)
            and not (volume.is_cuda and torch.cuda.is_current_stream_capturing())):
        versions = tuple(t._version for t in fixed)
    first, saved = _evaluate_local_cone(
        *before, ctf_params_d0, *after, d0, paired_shifts,
        max_cache_bytes=max_cache_bytes if versions is not None else 0,
    )
    ctf_spec = (ctf_params_d0.shape, ctf_params_d0.dtype, ctf_params_d0.device)
    consumed = False

    def rescore(updated_ctf: torch.Tensor) -> torch.Tensor:
        nonlocal saved, consumed
        if consumed:
            raise RuntimeError("The local cone can only be rescored once")
        if (updated_ctf.shape, updated_ctf.dtype, updated_ctf.device) != ctf_spec:
            raise ValueError("The updated CTF must keep its shape, dtype and device")
        consumed = True
        if saved is not None and versions != tuple(t._version for t in fixed):
            saved = None
        try:
            return _evaluate_local_cone(
                *before, updated_ctf, *after, d0, paired_shifts, saved=saved,
            )[0]
        finally:
            saved = None

    return first, rescore


def _evaluate_local_cone(
    volume, y_compact, r_base, shifts_base, ctf_params_d0, q_cone, shift_Offsets_d0,
    kx, ky, w_k, d0, paired_shifts, *, max_cache_bytes=0, saved=None,
):
    device = volume.device
    D_vol = int(volume.shape[0])
    N_b, K_act = int(y_compact.shape[0]), int(y_compact.shape[1])
    M_rot = int(q_cone.shape[0])
    M_shift = int(shift_Offsets_d0.shape[0])
    pairs = None
    projection = None
    mode = 0
    if saved is not None:
        projection, H_shift, pairs = saved
        mode = 2
    elif paired_shifts and not (volume.is_cuda and torch.cuda.is_current_stream_capturing()):
        pairs = _cone_shift_pairs(shift_Offsets_d0)
    M_shift_pad = _next_pow2(M_shift) if pairs is None else M_shift

    y_ri = torch.view_as_real(y_compact.contiguous()) if y_compact.is_complex() else y_compact.contiguous()
    coeff = _prepare_ctf(ctf_params_d0.contiguous(), d0)

    A_feat = torch.empty((N_b, K_act), dtype=torch.float32, device=device)
    B_feat = torch.empty((N_b, K_act, 2), dtype=torch.float32, device=device)
    n_k_tiles = triton.cdiv(K_act, 256)
    E_part = torch.empty((N_b, n_k_tiles), dtype=torch.float32, device=device)

    _prep_local_cone_features_kernel[(n_k_tiles, N_b)](
        y_ri,
        coeff,
        shifts_base.contiguous(),
        kx.contiguous(),
        ky.contiguous(),
        w_k.contiguous(),
        A_feat,
        B_feat,
        E_part,
        D0=d0,
        K_ACT=K_act,
        BLOCK=256,
        enable_fp_fusion=False,
    )
    E_vec = E_part.sum(dim=1)

    if saved is not None:
        phase_rows = H_shift.shape[0]
    elif pairs is not None:
        phase_rows = (pairs.numel() - 1) // 2
        H_shift = torch.empty((phase_rows, K_act, 2), dtype=torch.float32, device=device)
        _paired_cone_phases[(n_k_tiles, phase_rows)](
            shift_Offsets_d0.contiguous(), pairs, kx.contiguous(), ky.contiguous(), H_shift,
            K_act, d0, 256, enable_fp_fusion=False,
        )
    else:
        phase_rows = M_shift_pad
        H_shift = torch.zeros((M_shift_pad, K_act, 2), dtype=torch.float32, device=device)
        dr = shift_Offsets_d0[:, 0:1].to(torch.float64)
        dc = shift_Offsets_d0[:, 1:2].to(torch.float64)
        dphi = ((ky[None, :].to(torch.float64) * dr + kx[None, :].to(torch.float64) * dc) * (2.0 * math.pi / d0)).to(torch.float32)
        H_shift[:M_shift, :, 0] = torch.cos(dphi)
        H_shift[:M_shift, :, 1] = torch.sin(dphi)

    if max_cache_bytes > 0:
        size = 2 * N_b * M_rot * K_act
        plan_bytes = H_shift.numel() * H_shift.element_size()
        if pairs is not None:
            plan_bytes += pairs.numel() * pairs.element_size()
        if size < 2**31 and 4 * size + plan_bytes <= max_cache_bytes:
            try:
                projection = torch.empty(
                    (N_b, M_rot, K_act, 2), dtype=torch.float32, device=device,
                )
            except torch.OutOfMemoryError:
                pass
            else:
                saved = (projection, H_shift, pairs)
                mode = 1

    scores_pad = torch.empty((N_b, M_rot, M_shift_pad), dtype=torch.float32, device=device)
    _local_cone_score_kernel[(N_b, M_rot)](
        _real_view(volume.contiguous()),
        r_base.contiguous().reshape(N_b, 9),
        q_cone.contiguous().reshape(M_rot, 9),
        kx.contiguous(),
        ky.contiguous(),
        A_feat,
        B_feat,
        H_shift,
        E_vec,
        scores_pad,
        pairs,
        # A dummy FP32 pointer keeps all three modes on the same autotune key
        # and BLOCK_K reduction order. Mode 0 never dereferences this argument.
        projection if projection is not None else H_shift,
        PROJECTION_MODE=mode,
        K_ACT=K_act,
        M_ROT=M_rot,
        D_VOL=D_vol,
        M_SHIFT=phase_rows,
        OUT_WIDTH=M_shift_pad,
        PAIRED=pairs is not None,
        TARGET_ARCH=_target_key(device),
        enable_fp_fusion=False,
    )
    return scores_pad[:, :, :M_shift], saved



def _paired_defocus_reduce(features, basis, order, shell):
    n, _, k = features.shape
    if shell is not None:
        # Equal squared radii share x, but the four coefficients retain astigmatism.
        merged = features.new_zeros((n, 4, basis.shape[-1]))
        features = merged.scatter_add_(2, shell.expand(n, 4, k), features)
        k = features.shape[-1]
    m = order.numel()
    tiles = triton.cdiv(k, 256)
    partial = features.new_empty((n, m, tiles))
    _defocus_pair_sums[(tiles, (m + 1) // 2, n)](
        features, basis, order, partial, k, m, 256, enable_fp_fusion=False,
    )
    return partial.sum(-1)


def triton_refine_defocus_1d(
    volume: torch.Tensor,
    y_compact: torch.Tensor,
    r_curr: torch.Tensor,
    shifts_curr: torch.Tensor,
    ctf_params_d0: torch.Tensor,
    delta_df_A: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    w_k: torch.Tensor,
    d0: int = 360,
    chunk_size: int = 64,
    *,
    method: Literal["baseline", "paired", "paired_shell"] = "paired",
) -> torch.Tensor:
    """Evaluate [N_b, M_df] whitened residuals with one projection per particle.

    The baseline uses the original chunked FP32 reduction. The default reuses
    sine/cosine terms for symmetric offset sets in arbitrary order. Asymmetric
    grids fall back to the baseline. The optional shell sum uses FP32 scatter
    additions whose order may vary. Close ties can change under rounding.
    """
    if method not in ("baseline", "paired", "paired_shell"):
        raise ValueError("method must be baseline, paired or paired_shell")
    device = volume.device
    D_vol = int(volume.shape[0])
    N_b, K_act = int(y_compact.shape[0]), int(y_compact.shape[1])
    M_df = int(delta_df_A.numel())

    y_ri = torch.view_as_real(y_compact.contiguous()) if y_compact.is_complex() else y_compact.contiguous()
    v_ri = _real_view(volume.contiguous())
    r_flat = r_curr.contiguous().reshape(N_b, 9)
    shifts_c = shifts_curr.contiguous()
    ctf_c = ctf_params_d0.contiguous()
    kx_c = kx.contiguous()
    ky_c = ky.contiguous()
    w_c = w_k.contiguous()
    w_is_2d = w_c.ndim == 2

    order = shell = None
    if method != "baseline" and M_df > 1 and N_b:
        # Small metadata arrays only. Avoid a device-wide sync per scalar check.
        delta = delta_df_A.detach().to(device="cpu", dtype=torch.float64).numpy()
        perm = np.argsort(delta)
        offsets = delta[perm]
        if np.array_equal(offsets, -offsets[::-1]):
            groups = {}
            for i, row in enumerate(ctf_c.tolist()):
                groups.setdefault((row[3], row[6]), []).append(i)
            if len(groups) > 1:
                # Process one optics group at a time to bound phase-table memory.
                result = torch.empty((N_b, M_df), device=device, dtype=torch.float32)
                for indices in groups.values():
                    idx = torch.tensor(indices, device=device)
                    result[idx] = triton_refine_defocus_1d(
                        volume, y_compact[idx], r_curr[idx], shifts_curr[idx],
                        ctf_c[idx], delta_df_A, kx_c, ky_c,
                        w_c[idx] if w_is_2d else w_c, d0, chunk_size, method=method,
                    )
                return result
            lam, px = next(iter(groups))
            rates = -offsets[:M_df // 2] * (math.pi * lam / (d0 * px)**2)
            rates = torch.as_tensor(rates, device=device)
            order = torch.as_tensor(perm, dtype=torch.int32, device=device)
            x_grid = kx_c
            if method == "paired_shell":
                r2 = kx_c.double().square() + ky_c.double().square()
                x_grid, shell = torch.unique(r2, return_inverse=True)
            width = x_grid.numel()
            B_mat = torch.empty((M_df // 2, 4, width), device=device, dtype=torch.float32)
            _defocus_pair_basis[(triton.cdiv(width, 256), M_df // 2)](
                x_grid, ky_c, rates, B_mat, width, shell is not None, 256, enable_fp_fusion=False,
            )

    coeff_all = _prepare_ctf(ctf_c, d0)
    if order is None:
        u_f64 = kx_c.to(torch.float64) ** 2 + ky_c.to(torch.float64) ** 2
        ddf_f64 = delta_df_A.to(device=device, dtype=torch.float64)
        same_optics = bool(
            torch.allclose(ctf_c[:, 3], ctf_c[0:1, 3], rtol=0.0, atol=1e-9)
            and torch.allclose(ctf_c[:, 6], ctf_c[0:1, 6], rtol=0.0, atol=1e-9)
        )
        if same_optics:
            lam0 = float(ctf_c[0, 3].item())
            px0 = float(ctf_c[0, 6].item())
            alpha_k = (math.pi * lam0 / ((float(d0) * px0) ** 2)) * u_f64  # [K_act]
            x = alpha_k[:, None] * ddf_f64[None, :]  # [K_act, M_df]
            B_mat = torch.cat(
                [torch.cos(x), torch.sin(x), torch.cos(2.0 * x), torch.sin(2.0 * x)],
                dim=0,
            ).to(torch.float32).contiguous()  # [4 * K_act, M_df]
        else:
            B_mat = None

    n_k_tiles = triton.cdiv(K_act, 256)
    out = torch.empty((N_b, M_df), dtype=torch.float32, device=device)

    for start in range(0, N_b, chunk_size):
        end = min(start + chunk_size, N_b)
        nc = end - start
        T_feat = torch.empty((nc, 4, K_act), dtype=torch.float32, device=device)
        E_part = torch.empty((nc, n_k_tiles), dtype=torch.float32, device=device)
        w_slice = w_c[start:end] if w_is_2d else w_c

        _prep_defocus_trig_features_kernel[(n_k_tiles, nc)](
            v_ri,
            y_ri[start:end],
            r_flat[start:end],
            shifts_c[start:end],
            coeff_all[start:end],
            kx_c,
            ky_c,
            w_slice,
            T_feat,
            E_part,
            D_VOL=D_vol,
            D0=d0,
            K_ACT=K_act,
            W_IS_2D=w_is_2d,
            BLOCK=256,
            enable_fp_fusion=False,
        )
        e_const = E_part.sum(dim=1, keepdim=True)  # [nc, 1]
        if order is not None:
            out[start:end] = e_const + _paired_defocus_reduce(T_feat, B_mat, order, shell)
            continue
        t_flat = T_feat.reshape(nc, 4 * K_act)
        if B_mat is not None:
            # Pure chunked elementwise contraction (`k_step=4096`, fits 64 MB Infinity Cache, zero rocBLAS Split-K!)
            acc_m = torch.zeros((nc, M_df), dtype=torch.float32, device=device)
            for k0 in range(0, 4 * K_act, 4096):
                k1 = min(k0 + 4096, 4 * K_act)
                acc_m = acc_m + (t_flat[:, k0:k1, None] * B_mat[None, k0:k1, :]).sum(dim=1)
            out[start:end] = e_const + acc_m
        else:
            for i in range(nc):
                lam_i = float(ctf_c[start + i, 3].item())
                px_i = float(ctf_c[start + i, 6].item())
                xi = ((math.pi * lam_i / ((float(d0) * px_i) ** 2)) * u_f64)[:, None] * ddf_f64[None, :]
                bi = torch.cat(
                    [torch.cos(xi), torch.sin(xi), torch.cos(2.0 * xi), torch.sin(2.0 * xi)],
                    dim=0,
                ).to(torch.float32)
                acc_i = torch.zeros((M_df,), dtype=torch.float32, device=device)
                for k0 in range(0, 4 * K_act, 4096):
                    k1 = min(k0 + 4096, 4 * K_act)
                    acc_i = acc_i + (t_flat[i, k0:k1, None] * bi[k0:k1, :]).sum(dim=0)
                out[start + i] = e_const[i] + acc_i

    return out


# =============================================================================
# 5. Posterior Integration (99.9% Mass Retention) & Whitened Soft CSR M-Step
# =============================================================================
def select_posterior_topk(
    d_scores: torch.Tensor,
    log_prior_rot: torch.Tensor,
    mass_target: float = 0.999,
    max_rot_keep: int = 8,
    log_prior_shift: torch.Tensor | None = None,
    enforce_mass_target: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute exact discrete posterior `p_{njq}` (`SPEC §2.1 & §2.7`), aggregate shift mixtures
    per rotation (`SPEC §2.8`), and dynamically expand `k_rot` up to `M_rot` when needed so
    pre-renormalization retained posterior mass genuinely satisfies `>= mass_target`."""
    N_b, M_rot, M_shift = d_scores.shape
    ell = -0.5 * d_scores + log_prior_rot[None, :, None]  # [N_b, M_rot, M_shift]
    if log_prior_shift is not None:
        ell = ell + log_prior_shift[None, None, :]
    ell_flat = ell.reshape(N_b, M_rot * M_shift)
    lse = torch.logsumexp(ell_flat, dim=-1, keepdim=True)
    p_flat = torch.exp(ell_flat - lse)
    p_njq = p_flat.reshape(N_b, M_rot, M_shift)

    # Best MAP state (for next-iteration cone center proposal!)
    best_flat = torch.argmax(ell_flat, dim=-1)
    best_j = best_flat // M_shift
    best_q = best_flat % M_shift

    # Marginal rotation probability rho_{nj} = sum_q p_{njq}
    rho_nj = p_njq.sum(dim=-1)  # [N_b, M_rot]
    k_rot = min(max(1, max_rot_keep), M_rot)
    while True:
        rho_top, j_top = torch.topk(rho_nj, k=k_rot, dim=-1, largest=True, sorted=True)
        cum_mass = torch.cumsum(rho_top, dim=-1)
        prev_mass = torch.cat(
            [torch.zeros((N_b, 1), device=d_scores.device, dtype=rho_top.dtype), cum_mass[:, :-1]],
            dim=-1,
        )
        active_rot = (prev_mass < mass_target) & (rho_top > 0.0)
        active_rot[:, 0] = True
        raw_retained_mass = (rho_top * active_rot.to(rho_top.dtype)).sum(dim=-1)
        if (not enforce_mass_target) or k_rot >= M_rot or bool((raw_retained_mass >= mass_target - 1e-7).all()):
            break
        k_rot = min(k_rot * 2, M_rot)

    # Gather shift probabilities for the retained rotations: [N_b, k_rot, M_shift]
    j_exp = j_top.unsqueeze(-1).expand(-1, -1, M_shift)
    p_top_q = torch.gather(p_njq, dim=1, index=j_exp) * active_rot.unsqueeze(-1).to(p_njq.dtype)
    denom_mass = p_top_q.sum(dim=(1, 2)).clamp(min=1e-12)
    p_top_q = p_top_q / denom_mass[:, None, None]  # Consistent renormalization (SPEC §2.7 Eq. 896)

    return {
        "best_j": best_j,
        "best_q": best_q,
        "j_top": j_top,
        "active_rot": active_rot,
        "p_top_q": p_top_q,                  # [N_b, k_rot, M_shift] normalized to sum to 1 per particle
        "rho_top": p_top_q.sum(dim=-1),      # [N_b, k_rot]
        "retained_mass": raw_retained_mass,  # Exact pre-renormalization retained posterior mass!
    }


def _backproject_source_whitened_v2(
    p_grid: torch.Tensor,
    w_src_flat: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor,
    particle_weights: torch.Tensor,
    r_cut: int,
    symmetry_group: torch.Tensor | None = None,
    brick: int = 4,
    warps: int = 2,
    max_slices: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CSR Brick-Gather M-step applying exact 2D source-frequency weights `w_src_flat` (`1 / nu(k)`)
    to BOTH numerator and denominator BEFORE trilinear interpolation, with packed-source reuse across
    off-lattice symmetry mates when `symmetry_group` is supplied. Automatically chunks `N > max_slices`
    so 32-bit offsets and WDDM kernel durations stay strictly bounded."""
    N, D, H = p_grid.shape
    if max_slices <= 0:
        max_slices = 512
    device = p_grid.device
    if N > max_slices:
        num_acc = torch.zeros((D, D, H), dtype=torch.complex64, device=device)
        den_acc = torch.zeros((D, D, H), dtype=torch.float32, device=device)
        for s0 in range(0, N, max_slices):
            s1 = min(s0 + max_slices, N)
            w_sub = w_src_flat if w_src_flat.ndim == 1 else w_src_flat[s0:s1]
            gn_s, gd_s = _backproject_source_whitened_v2(
                p_grid[s0:s1], w_sub, rotations[s0:s1], ctf_params[s0:s1], particle_weights[s0:s1],
                r_cut=r_cut, symmetry_group=symmetry_group, brick=brick, warps=warps, max_slices=max_slices,
            )
            num_acc.add_(gn_s)
            den_acc.add_(gd_s)
        return num_acc, den_acc

    r_eff = max(0, min(int(r_cut), D // 2 - 1))
    coeff = _prepare_ctf(ctf_params.contiguous(), D)

    x = torch.empty((N, D * H, 3), dtype=torch.float32, device=device)
    # Pack `[Re(rho * C * z), Im(rho * C * z), rho * C^2]` ONCE, then apply exact 2D source `1 / nu(k)`!
    _gather_sources_v2[(triton.cdiv(D * H, 256), N)](
        _real_view(p_grid.contiguous()),
        coeff,
        particle_weights.contiguous(),
        x,
        rotations,
        D,
        r_eff,
        True,
        True,
        False,
        256,
        enable_fp_fusion=False,
    )
    if w_src_flat.ndim == 1:
        x.mul_(w_src_flat[None, :, None])
    else:
        x.mul_(w_src_flat[:, :, None])

    return _gather_packed(x, rotations, D, r_eff, symmetry_group, brick, warps)


def _gather_packed(x, rotations, D, r_eff, symmetry_group=None, brick=4, warps=2, *,
                   centered=False):
    """Grid a packed source triple. All independent entries through r_eff must be defined."""
    N, H, device = len(rotations), D // 2 + 1, x.device
    bx, by = triton.cdiv(D // 2, brick), triton.cdiv(D, brick)
    count = bx * by * by
    counts = torch.zeros((count,), dtype=torch.int32, device=device)
    ids = torch.empty((N * by * by * 6,), dtype=torch.int32, device=device)
    geometry = torch.empty((N, 16), dtype=torch.float32, device=device)
    if symmetry_group is None:
        mates = [rotations.contiguous()]
        scale = 1.0
    else:
        mates = [torch.matmul(g.unsqueeze(0), rotations).contiguous() for g in symmetry_group.to(device=device, dtype=torch.float32)]
        scale = 1.0 / float(len(mates))

    if not centered or len(mates) > 1:
        num_tot = torch.zeros((D, D, H), dtype=torch.complex64, device=device)
        den_tot = torch.zeros((D, D, H), dtype=torch.float32, device=device)

    for r_mate in mates:
        num = torch.zeros((D, D, H), dtype=torch.complex64, device=device)
        den = torch.zeros((D, D, H), dtype=torch.float32, device=device)
        counts.zero_()
        _gather_geometry_v2[(triton.cdiv(N, 128),)](
            r_mate, geometry, N, 128, num_warps=4, enable_fp_fusion=False
        )
        _plane_bricks_v2[(triton.cdiv(by * by, 128), N)](
            geometry, counts, counts, ids, D, N, r_eff, brick, False, 128, num_warps=4, enable_fp_fusion=False
        )
        ends = torch.cumsum(counts, 0, dtype=torch.int32)
        counts.zero_()
        _plane_bricks_v2[(triton.cdiv(by * by, 128), N)](
            geometry, counts, ends, ids, D, N, r_eff, brick, True, 128, num_warps=4, enable_fp_fusion=False
        )
        options = dict(WIDE_ACC=True, LOCAL_TENT=True) if centered else {}
        _brick_gather_v2[(count,)](
            x, geometry, ends, ids, _real_view(num), den, D, r_eff, brick,
            num_warps=warps, enable_fp_fusion=False, **options
        )
        _symmetrize_backproject_kernel[(triton.cdiv(D * D, 256), 2)](
            _real_view(num), den, D, 256, num_warps=4
        )
        if centered and len(mates) == 1:
            return num, den
        if scale == 1.0:
            num_tot.add_(num)
            den_tot.add_(den)
        else:
            num_tot.add_(num, alpha=scale)
            den_tot.add_(den, alpha=scale)

    return num_tot, den_tot




def _shift_mixture_sources(
    y_compact: torch.Tensor,
    n_idx: torch.Tensor,
    shifts_base: torch.Tensor,
    p_q: torch.Tensor,
    rho: torch.Tensor,
    cos_off: torch.Tensor,
    sin_off: torch.Tensor,
    kx_f: torch.Tensor,
    ky_f: torch.Tensor,
    d0: int,
) -> torch.Tensor:
    """Fuse shift reduction, observation gather, and base-phase application.

    The posterior slice chunk remains bounded by the caller. Each program holds
    only ``next_power_of_2(M_shift) * 64`` mixture elements, independent of K.
    This avoids six launches per 2048-frequency block and its large temporary.
    """
    T_act, K_act = n_idx.numel(), y_compact.shape[1]
    z = torch.empty((T_act, K_act), dtype=torch.complex64, device=y_compact.device)
    if T_act == 0 or K_act == 0:
        return z
    _shift_mixture_sources_kernel[(T_act, triton.cdiv(K_act, 64))](
        torch.view_as_real(y_compact), n_idx, shifts_base, p_q, rho,
        cos_off, sin_off, kx_f, ky_f, torch.view_as_real(z),
        K_act, p_q.shape[1], d0,
        y_compact.stride(0), y_compact.stride(1), n_idx.stride(0),
        shifts_base.stride(0), shifts_base.stride(1),
        p_q.stride(0), p_q.stride(1), rho.stride(0),
        BLOCK_K=64, BLOCK_Q=triton.next_power_of_2(p_q.shape[1]),
        num_warps=4, enable_fp_fusion=False,
    )
    return z


def accumulate_whitened_soft_mstep_batch(
    acc: InVRAMAccumulator,
    y_compact: torch.Tensor,        # [N_b, K_act] complex64
    r_base: torch.Tensor,           # [N_b, 3, 3]
    shifts_base_d0: torch.Tensor,   # [N_b, 2]
    ctf_params_d0: torch.Tensor,    # [N_b, 9] (col 6 = apix_0 at grid size d0)
    q_cone: torch.Tensor,           # [M_rot, 3, 3]
    shift_offsets_d0: torch.Tensor, # [M_shift, 2]
    post: dict[str, torch.Tensor],  # Output of select_posterior_topk
    kx: torch.Tensor,               # [K_act] int32
    ky: torch.Tensor,               # [K_act] int32
    inv_nu_k: torch.Tensor,         # [K_act] or [N_b, K_act] float32 = 1.0 / nu_h(k)
    d0: int = 360,
    fourier_radius_cutoff: float | None = None,
    symmetry_group: torch.Tensor | None = None,
    *,
    method: Literal["legacy", "auto", "centered", "scatter64", "factorized"] = "auto",
) -> int:
    """Apply source-frequency whitening before adjoint interpolation.

    On contiguous FP64 C1 accumulators and ordered compact disks with four
    opposite shift pairs plus zero, `auto` selects direct FP64 scatter.
    For integer coordinates it uses `factorized` to share axis phases,
    precontract shift weights and partition the central scatter.
    `centered` keeps the CSR gather and uses voxel-relative tent coordinates.
    Unsupported layouts, crops, weights and shift sets retain the legacy path.

    Note on `d0` and `ctf_params_d0[:, 6]`:
    - `d0` is the grid size on which `(kx, ky)` and `shifts_base_d0` are defined (`L_phys = d0 * apix_d0`).
    - For Fourier cropping (`D_vol < d0` at fixed physical box `L_phys = 482.4 A`), pass `d0 = 360` and
      `apix_d0 = 1.34`; `ctf_sel[:, 6]` is scaled to `1.34 * (360 / D_vol)` so `D_vol * apix_vol == 482.4 A`.
    - For real-space zero-padding (`540x540` padded FFT at `apix = 1.34`), pass `d0 = 540`, `acc.D = 540`,
      and `apix_d0 = 1.34` (`L_pad = 540 * 1.34 = 723.6 A`); pixel shifts remain unscaled!
    """
    if method not in ("legacy", "auto", "centered", "scatter64", "factorized"):
        raise ValueError(f"Unknown M-step method {method!r}")
    device = acc.device
    D_vol = acc.D
    H_vol = acc.H
    if kx.numel() == 0:
        return 0
    j_top = post["j_top"]            # [N_b, k_rot]
    active_rot = post["active_rot"]  # [N_b, k_rot]
    p_top_q = post["p_top_q"]        # [N_b, k_rot, M_shift]
    rho_top = post["rho_top"]        # [N_b, k_rot]

    # Strictly filter source frequencies that fit inside target `D_vol` half-space `[D_vol, H_vol]`
    # (`0 <= kx < H_vol` and `-D_vol//2 <= ky < D_vol//2`) so `flat_vol` can NEVER exceed `D_vol * H_vol - 1`!
    half_d = D_vol // 2
    in_box = (kx >= 0) & (kx < H_vol) & (ky >= -half_d) & (ky < half_d)
    if fourier_radius_cutoff is not None:
        r_lim2 = float(fourier_radius_cutoff) * float(fourier_radius_cutoff)
        in_box = in_box & ((kx.to(torch.float32) ** 2 + ky.to(torch.float32) ** 2) <= r_lim2 + 1e-4)
    if not bool(in_box.all()):
        y_compact = y_compact[:, in_box].contiguous()
        kx = kx[in_box].contiguous()
        ky = ky[in_box].contiguous()
        inv_nu_k = (inv_nu_k[in_box] if inv_nu_k.ndim == 1 else inv_nu_k[:, in_box]).contiguous()
    if kx.numel() == 0:
        return 0

    n_idx_all, r_slot_all = torch.nonzero(active_rot, as_tuple=True)
    T_total = int(n_idx_all.numel())
    if T_total == 0:
        return 0

    r_vol = torch.remainder(ky, D_vol).to(torch.long)
    c_vol = kx.to(torch.long)
    flat_vol = r_vol * H_vol + c_vol
    # The compact path consumes the same row-major independent disk as compact_disk.
    # Holes are allowed. Duplicates and redundant conjugates require legacy index_copy_.
    indexable = kx.dtype in (torch.int32, torch.int64) and ky.dtype in (torch.int32, torch.int64)
    if (method != "legacy" and acc.mode == "fp64" and D_vol == d0 and D_vol % 2 == 0
            and fourier_radius_cutoff is not None and 0 <= fourier_radius_cutoff < half_d - 1
            and float(fourier_radius_cutoff).is_integer() and inv_nu_k.ndim == 1
            and shift_offsets_d0.shape == (9, 2) and p_top_q.shape[-1] == 9
            and (method == "centered" or symmetry_group is None)
            and (method != "auto" or (acc.num.is_contiguous() and acc.den.is_contiguous()))
            and (method != "factorized" or indexable)
            and bool(((kx > 0) | (ky >= 0)).all() & (flat_vol[1:] > flat_vol[:-1]).all())):
        pairs = _cone_shift_pairs(shift_offsets_d0)
        if pairs is not None:
            from ._mstep import local_mstep
            if method == "auto":
                method = "factorized" if indexable else "scatter64"
            local_mstep(acc, y_compact, r_base, shifts_base_d0, ctf_params_d0, q_cone,
                        shift_offsets_d0, post, kx, ky, inv_nu_k, d0, int(fourier_radius_cutoff),
                        method, pairs, n_idx_all, r_slot_all, symmetry_group)
            return T_total
    ky_f = ky.to(torch.float32)
    kx_f = kx.to(torch.float32)
    phi_off = (2.0 * math.pi / float(d0)) * (
        shift_offsets_d0[:, 0:1] * ky_f[None, :] + shift_offsets_d0[:, 1:2] * kx_f[None, :]
    )  # [M_shift, K_act]
    cos_off = torch.cos(phi_off)
    sin_off = torch.sin(phi_off)
    K_act = int(ky.numel())
    r_cut_int = (D_vol // 2 - 1) if fourier_radius_cutoff is None else int(math.floor(fourier_radius_cutoff))

    if inv_nu_k.ndim == 1:
        w_src_1d = torch.zeros((D_vol * H_vol,), dtype=torch.float32, device=device)
        w_src_1d.index_copy_(0, flat_vol, inv_nu_k.to(torch.float32))
    else:
        w_src_1d = None

    # Bound active posterior source slices and CSR indices independently of the
    # particle worker size. Shift mixtures are fused without a [T, Q, K] tensor.
    slice_chunk = 512
    for t0 in range(0, T_total, slice_chunk):
        t1 = min(t0 + slice_chunk, T_total)
        T_act = t1 - t0
        n_idx = n_idx_all[t0:t1]
        r_slot = r_slot_all[t0:t1]

        j_sel = j_top[n_idx, r_slot]
        rho_sel = rho_top[n_idx, r_slot].clamp(min=1e-8)
        p_q_sel = p_top_q[n_idx, r_slot, :]
        # Pure elementwise 3x3 matmul (`0` rocBLAS calls)
        R_sel = (r_base[n_idx][:, :, :, None] * q_cone[j_sel][:, None, :, :]).sum(dim=2).contiguous()

        ctf_sel = ctf_params_d0[n_idx].clone()
        ctf_sel[:, 6] = ctf_sel[:, 6] * (float(d0) / float(D_vol))

        z_unwhitened = _shift_mixture_sources(
            y_compact, n_idx, shifts_base_d0, p_q_sel, rho_sel,
            cos_off, sin_off, kx_f, ky_f, d0,
        )

        T_pad = ((T_act + 127) // 128) * 128
        P_grid = torch.zeros((T_pad, D_vol * H_vol), dtype=torch.complex64, device=device)
        P_grid[:T_act].index_copy_(1, flat_vol, z_unwhitened)
        P_grid = P_grid.view(T_pad, D_vol, H_vol)

        if T_pad > T_act:
            tail = T_pad - T_act
            R_pad = torch.cat([R_sel, R_sel[:1].expand(tail, 3, 3)], dim=0).contiguous()
            ctf_pad = torch.cat([ctf_sel, ctf_sel[:1].expand(tail, 9)], dim=0).contiguous()
            rho_pad = torch.zeros((T_pad,), dtype=torch.float32, device=device)
            rho_pad[:T_act] = rho_sel
        else:
            R_pad, ctf_pad, rho_pad = R_sel, ctf_sel, rho_sel

        if w_src_1d is not None:
            w_src_flat = w_src_1d
        else:
            w_src_flat = torch.zeros((T_pad, D_vol * H_vol), dtype=torch.float32, device=device)
            w_src_flat[:T_act].index_copy_(1, flat_vol, inv_nu_k[n_idx].to(torch.float32))

        gn, gd = _backproject_source_whitened_v2(
            P_grid,
            w_src_flat,
            R_pad,
            ctf_pad,
            rho_pad,
            r_cut=r_cut_int,
            symmetry_group=symmetry_group,
        )
        acc.add_batch(gn, gd)

    return T_total


def reconstruct_whitened_wiener(
    acc: InVRAMAccumulator,
    inv_nu_shells: torch.Tensor | None = None,
    ssnr_shells: torch.Tensor | None = None,
    tau_floor: float = 1e-30,
    max_shell_r: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finalize persistent GPU accumulator -> `(V_fourier_c64[D,D,H], V_real_centered_f32[D,D,D])`.
    Both `num64` and `den64` are already exact source-frequency whitened prior to trilinear gridding."""
    D = acc.D
    H = acc.H
    device = acc.device
    num64, den64 = acc.finalize_fp64()

    iz = torch.arange(D, device=device, dtype=torch.float64)
    kz = torch.where(iz < D // 2, iz, iz - D)
    ky = kz
    kx = torch.arange(H, device=device, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(kz, ky, kx, indexing="ij")
    rad = torch.sqrt(xx * xx + yy * yy + zz * zz)
    n_shells = int(ssnr_shells.numel()) if ssnr_shells is not None else (D // 2 + 2)
    sh = torch.round(rad).to(torch.long).clamp(0, n_shells - 1)

    if ssnr_shells is not None:
        ssnr_3d = ssnr_shells.to(device=device, dtype=torch.float64)[sh].clamp(min=1e-6)
        mult = torch.full((H,), 2.0, dtype=torch.float64, device=device)
        mult[0] = 1.0
        if D % 2 == 0:
            mult[-1] = 1.0
        m3d = mult[None, None, :].expand(D, D, H)
        supported = den64 > 0
        shell_den_mean = torch.zeros((n_shells,), dtype=torch.float64, device=device)
        shell_counts = torch.zeros((n_shells,), dtype=torch.float64, device=device)
        shell_den_mean.scatter_add_(0, sh[supported], (den64 * m3d)[supported])
        shell_counts.scatter_add_(0, sh[supported], m3d[supported])
        d_bar = (shell_den_mean / shell_counts.clamp(min=1.0)).clamp(min=tau_floor)
        lam_3d = (d_bar[sh] / ssnr_3d).clamp(min=1e-6 * d_bar[sh])
    else:
        med_den = float(torch.median(den64[den64 > 0]).item()) if bool((den64 > 0).any()) else 1.0
        lam_3d = torch.full_like(den64, max(tau_floor, 0.02 * med_den))

    v_f64 = torch.where(den64 > 0, num64 / (den64 + lam_3d), torch.zeros_like(num64))
    if max_shell_r is not None:
        taper = torch.clamp((float(max_shell_r + 2) - rad) / 3.0, 0.0, 1.0)
        taper = 0.5 - 0.5 * torch.cos(math.pi * taper)
        v_f64 = v_f64 * taper

    v_c64 = v_f64.to(torch.complex64).contiguous()
    v_real = torch.fft.fftshift(torch.fft.irfftn(v_c64, s=(D, D, D), dim=(0, 1, 2)), dim=(0, 1, 2)).contiguous()
    return v_c64, v_real
