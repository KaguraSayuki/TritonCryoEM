"""Apple backend. Wide reductions are explicitly on the host, never FP64 on MPS."""

import math
import torch
from .metal.ops import _lib, _prefer_bricks, _gather_cells, _brick_capacity
from .metal.refine import (
    compact_grid,
    _prepare_cone,
    features,
    phase_table,
    grid_sources,
    _cone_shift_pairs as _cone_shift_pairs,
    local_cone as triton_estep_local_cone,
    refine_defocus as triton_refine_defocus_1d,
)
from ._refinement_common import (
    rodrigues_exp_so3,
    build_bcc_so3_cone_grid,
    build_shift_stencil,
    build_octahedral_group,
    select_posterior_topk,
    reconstruct_whitened_wiener,
)


__all__ = [
    "triton_estep_local_cone",
    "triton_estep_local_cone_rescorable",
    "triton_refine_defocus_1d",
    "rodrigues_exp_so3",
    "build_bcc_so3_cone_grid",
    "build_shift_stencil",
    "build_octahedral_group",
    "select_posterior_topk",
    "reconstruct_whitened_wiener",
    "twosum_add_inplace",
    "InVRAMAccumulator",
    "accumulate_whitened_soft_mstep_batch",
]


def triton_estep_local_cone_rescorable(
    volume,
    y_compact,
    r_base,
    shifts_base,
    ctf_params_d0,
    q_cone,
    shift_Offsets_d0,
    kx,
    ky,
    w_k,
    d0=360,
    *,
    paired_shifts=True,
    max_cache_bytes=256 * 1024**2,
):
    """Score the original CTF and allow exactly one update to the same cone.

    The projection and phase plan are reused if they fit the budget and the
    fixed inputs have version counters that did not change between calls.
    """
    fixed = (volume, y_compact, r_base, shifts_base, q_cone, shift_Offsets_d0, kx, ky, w_k)
    slots = len(y_compact) * len(q_cone)
    k, q = len(kx), len(shift_Offsets_d0)
    size = 8 * k * (slots + q) + 4 * (4 * k + 9 * slots + q)
    cache = (
        size <= max_cache_bytes
        and slots * k <= 0x7FFFFFFF
        and not torch.is_inference_mode_enabled()
        and not any(t.is_inference() for t in fixed)
    )
    versions = tuple(t._version for t in fixed) if cache else None
    plan = _prepare_cone(*fixed, d0, paired_shifts=paired_shifts, cache=cache)
    first = plan(ctf_params_d0)
    if not cache:
        plan = None
    consumed = False

    def rescore(ct):
        nonlocal consumed, plan
        if consumed:
            raise RuntimeError("The local cone can only be rescored once")
        if any(getattr(ct, a) != getattr(ctf_params_d0, a) for a in ("shape", "device", "dtype")):
            raise ValueError("The updated CTF must keep its shape, dtype and device")
        consumed = True
        replay, plan = plan, None
        if replay is None or versions != tuple(t._version for t in fixed):
            replay = _prepare_cone(*fixed, d0, paired_shifts=paired_shifts)
        return replay(ct)

    return first, rescore


def twosum_add_inplace(hi, lo, batch):
    if hi.shape != lo.shape or hi.shape != batch.shape or not hi.dtype == lo.dtype == batch.dtype:
        raise ValueError("incompatible TwoSum operands")
    if hi.is_complex():
        return twosum_add_inplace(*(torch.view_as_real(x) for x in (hi, lo, batch)))
    if (
        hi.device.type == "mps"
        and hi.dtype == torch.float32
        and all(
            t.device == hi.device and t.is_contiguous() and not t.is_neg() for t in (hi, lo, batch)
        )
    ):
        if hi.numel():
            _lib().compensated_add(hi, lo, batch, threads=hi.numel())
        return
    # Host and strided operands use the same operation order.
    s = hi + batch
    b = s - hi
    low = lo + ((hi - (s - b)) + (batch - b))
    hi.copy_(s + low)
    lo.copy_(low - (hi - s))


class InVRAMAccumulator:
    """MPS compensated FP32, or a true FP64 accumulator on the Apple CPU."""

    def __init__(self, D, device="mps", mode="fp64"):
        if mode not in ("fp64", "twosum_fp32") or D < 4 or D % 2:
            raise ValueError("invalid mode or box")
        self.D, self.H, self.device, self.mode = D, D // 2 + 1, torch.device(device), mode
        shape = (D, D, self.H)
        wide = mode == "fp64"
        target = "cpu" if wide else device
        self.num = torch.zeros(
            shape, device=target, dtype=torch.complex128 if wide else torch.complex64
        )
        self.den = torch.zeros(shape, device=target, dtype=torch.float64 if wide else torch.float32)
        self.num_lo = None if wide else torch.zeros_like(self.num)
        self.den_lo = None if wide else torch.zeros_like(self.den)

    def zero_(self):
        for t in (self.num, self.den, self.num_lo, self.den_lo):
            if t is not None:
                t.zero_()

    def add_batch(self, gn_fp32, gd_fp32):
        if self.mode == "fp64":
            self.num.add_(gn_fp32.cpu())
            self.den.add_(gd_fp32.cpu())
        else:
            twosum_add_inplace(self.num, self.num_lo, gn_fp32)
            twosum_add_inplace(self.den, self.den_lo, gd_fp32)

    def finalize_fp64(self):
        if self.mode == "fp64":
            return self.num, self.den
        return (
            self.num.cpu().to(torch.complex128) + self.num_lo.cpu(),
            self.den.cpu().double() + self.den_lo.cpu(),
        )


def _wide(acc, y, base, shifts, ct, cone, offsets, post, coords, precision, d0, group, ids, slots):
    """Compute phase, astigmatic CTF, stencil coordinates and both sums in FP64."""
    from .ab_initio import evaluate_ctf, _backproject_torch

    c = coords.cpu().long()
    y = y.cpu().to(torch.complex128)
    base, shifts, ct, cone, offsets, precision, group = (
        t.cpu().double() for t in (base, shifts, ct, cone, offsets, precision, group)
    )
    ids, slots = ids.cpu(), slots.cpu()
    cp = evaluate_ctf(ct, c, d0)
    freq = c.double().flip(1).T * (2 * math.pi / d0)
    phase = torch.exp(1j * (offsets @ freq))
    aligned = y * torch.exp(1j * (shifts @ freq))
    selected = post["j_top"].cpu()[ids, slots]
    p = post["p_top_q"].cpu()[ids, slots].double()
    rho = post["rho_top"].cpu()[ids, slots, None].double().clamp_min(1e-8)
    step = max(1, 500000 // len(c))
    dc = (c == 0).all(1)
    for start in range(0, len(ids), step):
        sl = slice(start, start + step)
        i = ids[sl]
        z = aligned[i] * (p[sl].to(torch.complex128) @ phase) / rho[sl]
        scale = (rho[sl] * (precision if precision.ndim == 1 else precision[i]) / len(group)).sqrt()
        a, b = z * scale, cp[i] * scale
        rot = base[i] @ cone[selected[sl]]
        for g in group:
            num, den = _backproject_torch(a, b, g @ rot, c, acc.D, out=(acc.num, acc.den))
            # The ab-initio gradient suppresses DC; the soft adjoint retains it.
            if dc.any():
                num[0, 0, 0] += (a[:, dc].real * b[:, dc]).sum()
                den[0, 0, 0] += b[:, dc].square().sum()


def _posterior_block_size(d, count, k, q, method):
    # Balance large posteriors across dispatches. A small trailing block
    # would pay for another whole-volume reduction or switch to scatter.
    limit = max(1, min(1024, 0x7FFFFFFF // max(k, q)))
    if method == "auto" and count >= 128:
        capacity = _brick_capacity(d, k)
        if capacity >= 128 and capacity * k >= (d * d * (d // 2 + 1)) // 2:
            limit = min(limit, capacity)
    return math.ceil(count / math.ceil(count / limit))


@torch.no_grad()
def accumulate_whitened_soft_mstep_batch(
    acc,
    y_compact,
    r_base,
    shifts_base_d0,
    ctf_params_d0,
    q_cone,
    shift_offsets_d0,
    post,
    kx,
    ky,
    inv_nu_k,
    d0=360,
    fourier_radius_cutoff=None,
    symmetry_group=None,
    *,
    method="auto",
):
    if method not in ("auto", "legacy", "centered", "scatter64", "factorized", "scatter", "bricks"):
        raise ValueError("invalid method")
    if method in ("scatter", "bricks") and acc.mode != "twosum_fp32":
        raise ValueError("Metal FP32 methods require a twosum_fp32 accumulator")
    if method == "scatter64" and acc.mode != "fp64":
        raise ValueError("scatter64 requires an FP64 accumulator")
    if not y_compact.is_complex():
        y_compact = torch.view_as_complex(y_compact.contiguous())
    n, k = y_compact.shape
    q = len(shift_offsets_d0)
    if k == 0:
        return 0
    if n < 1 or q < 1 or not isinstance(d0, int) or d0 < 1:
        raise ValueError("empty inputs or invalid detector size")
    if (
        r_base.shape != (n, 3, 3)
        or shifts_base_d0.shape != (n, 2)
        or ctf_params_d0.shape != (n, 9)
        or q_cone.ndim != 3
        or q_cone.shape[1:] != (3, 3)
        or shift_offsets_d0.shape != (q, 2)
    ):
        raise ValueError("inconsistent pose or CTF shapes")
    shape = post["active_rot"].shape
    if (
        len(shape) != 2
        or shape[0] != n
        or post["active_rot"].dtype != torch.bool
        or post["rho_top"].shape != shape
        or post["j_top"].shape != shape
        or post["p_top_q"].shape != (*shape, q)
    ):
        raise ValueError("posterior shape mismatch")
    if symmetry_group is not None and (
        not len(symmetry_group) or symmetry_group.shape[1:] != (3, 3)
    ):
        raise ValueError("expected a nonempty symmetry group")
    if (
        inv_nu_k.shape not in ((k,), (n, k))
        or not torch.isfinite(inv_nu_k).all()
        or (inv_nu_k < 0).any()
    ):
        raise ValueError("expected finite nonnegative [K] or [N,K] source precision")
    if len(kx) != k or len(ky) != k:
        raise ValueError("inconsistent compact frequencies")
    radius = acc.D // 2 - 1 if fourier_radius_cutoff is None else float(fourier_radius_cutoff)
    if not 0 <= radius <= acc.D // 2 - 1:
        raise ValueError("invalid cutoff")
    keep = (kx >= 0) & (kx.float().square() + ky.float().square() <= radius**2 + 1e-4)
    ids, slots = post["active_rot"].nonzero(as_tuple=True)
    if not len(ids) or not keep.any():
        return 0
    if keep.all():
        y, precision = y_compact.contiguous(), inv_nu_k.contiguous()
        coords = torch.stack((kx, ky), 1)
    else:
        y = y_compact[:, keep].contiguous()
        precision = inv_nu_k[..., keep].contiguous()
        coords = torch.stack((kx[keep], ky[keep]), 1)
    group = torch.eye(3, device=y.device)[None] if symmetry_group is None else symmetry_group
    if acc.mode == "fp64":
        _wide(
            acc,
            y,
            r_base,
            shifts_base_d0,
            ctf_params_d0,
            q_cone,
            shift_offsets_d0,
            post,
            coords,
            precision,
            d0,
            group,
            ids,
            slots,
        )
        return len(ids)
    k = len(coords)
    grid = compact_grid(*coords.T)
    f = features(y, ctf_params_d0, shifts_base_d0, grid, torch.ones(k, device=y.device), d0)
    phase = phase_table(grid, shift_offsets_d0, d0)
    if (
        any(
            t.dtype != torch.float32 or t.device.type != "mps"
            for t in (precision, r_base, q_cone, group)
        )
        or acc.num.device.type != "mps"
    ):
        raise TypeError("Metal source precision and rotations must be FP32 on MPS")
    if any(
        t.device.type != "mps"
        for t in (ids, slots, post["p_top_q"], post["j_top"], post["rho_top"])
    ):
        raise TypeError("Metal posterior tensors must reside on MPS")
    lib = _lib()
    step = _posterior_block_size(acc.D, len(ids), k, q, method)
    for start in range(0, len(ids), step):
        i, j = ids[start : start + step], slots[start : start + step]
        rows = i.int().contiguous()
        p = post["p_top_q"][i, j].float().contiguous()
        mass = post["rho_top"][i, j].float().contiguous()
        rot = (r_base[i] @ q_cone[post["j_top"][i, j]]).contiguous()
        indexed = method == "bricks" or (method == "auto" and _prefer_bricks(acc.D, len(i), k))
        if not indexed:
            gn = torch.zeros_like(acc.num)
            gd = torch.zeros_like(acc.den)
        for g in group:
            r = rot if symmetry_group is None else (g @ rot).contiguous()
            if indexed:
                heads = torch.zeros(acc.den.numel(), device=y.device, dtype=torch.int32)
                records = torch.empty((len(i) * k, 8), device=y.device, dtype=torch.int32)
            lib.posterior_scatter(
                f,
                phase,
                rows,
                p,
                mass,
                precision,
                r,
                grid,
                grid if indexed else torch.view_as_real(gn),
                grid if indexed else gd,
                k,
                q,
                int(precision.ndim == 2),
                acc.D,
                1.0 / len(group),
                heads if indexed else grid,
                records if indexed else grid,
                int(indexed),
                threads=len(i) * k,
                group_size=128,
            )
            if indexed:
                acc.add_batch(*_gather_cells(heads, records, acc.D))
                del heads, records
        if not indexed:
            lib.fold_boundary(torch.view_as_real(gn), gd, acc.D, threads=acc.D * acc.D)
            acc.add_batch(gn, gd)
    return len(ids)


@torch.no_grad()
def _backproject_source_whitened_v2(
    p_grid,
    w_src_flat,
    rotations,
    ctf_params,
    particle_weights,
    r_cut,
    symmetry_group=None,
    brick=4,
    warps=2,
    max_slices=0,
):
    """Source-space precision before interpolation, also for padded RELION grids."""
    from .ab_initio import evaluate_ctf, fourier_coordinates

    n, d, h = p_grid.shape
    if d % 2 or h != d // 2 + 1 or w_src_flat.shape not in ((d * h,), (n, d * h)):
        raise ValueError("invalid Fourier grid or source precision")
    c = fourier_coordinates(d, max(0, min(int(r_cut), d // 2 - 1))).to(p_grid.device)
    grid = compact_grid(*c.T)
    flat = (c[:, 1] % d) * h + c[:, 0]
    group = (
        torch.eye(3, device=p_grid.device)[None]
        if symmetry_group is None
        else symmetry_group.float().to(p_grid.device)
    )
    batch = max_slices if max_slices > 0 else 512
    acc = InVRAMAccumulator(d, p_grid.device, mode="twosum_fp32")
    for i in range(0, n, batch):
        sl = slice(i, i + batch)
        y = p_grid[sl].flatten(1)[:, flat]
        ctf = evaluate_ctf(ctf_params[sl], c, d)
        w = w_src_flat[flat] if w_src_flat.ndim == 1 else w_src_flat[sl][:, flat]
        w = w * particle_weights[sl, None] / len(group)
        source, coverage = (y * ctf * w).contiguous(), (ctf.square() * w).contiguous()
        for g in group:
            acc.add_batch(
                *grid_sources(source, coverage, (g @ rotations[sl]).contiguous(), grid, d)
            )
    return acc.num + acc.num_lo, acc.den + acc.den_lo
