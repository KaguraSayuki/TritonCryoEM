"""Planar class banks and EM statistics sharing the polar WMMA E-step.

The class index takes the place of the 3D viewing-frame index. Templates are
sampled directly from their 2D rFFT, without constructing a volume or slices.
Fourier arrays use the package's origin-centered convention; real-space
windows returned here are centered and require ``ifftshift`` before FFT.
"""
from __future__ import annotations

import math

import torch

from ._refinement_common import fp64_device

from .polar_ring_fft import triton

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _class_stencil(VALUES, NODES, PTR, INDEX, COEFF, OUT,
                       M: tl.constexpr, SIZE: tl.constexpr, WIDTH: tl.constexpr,
                       BM: tl.constexpr, BK: tl.constexpr):
        # Each destination has a single owner. Near the origin the list can
        # span many tiles, so the total is accumulated in double precision.
        row = tl.program_id(0)
        m = tl.program_id(1)*BM + tl.arange(0, BM)
        if WIDTH:
            start = row*BK
            end = start+BK
            dest = row
        else:
            start = tl.load(PTR+row)
            end = tl.load(PTR+row+1)
            dest = tl.load(NODES+row)
        re = tl.full([BM, BK], 0., tl.float64)
        im = tl.full([BM, BK], 0., tl.float64)
        for first in range(start, end, BK):
            edge = first + tl.arange(0, BK)
            code = tl.load(INDEX+edge, edge < end, other=0)
            src = tl.where(code < 0, -1-code, code)
            if WIDTH:
                pos = 2*(m[:, None]*WIDTH + src[None, :])
            else:
                pos = 2*(m[:, None] + src[None, :]*M)
            valid = (m[:, None] < M) & (edge[None, :] < end)
            weight = tl.load(COEFF+edge, edge < end, other=0).to(tl.float64)
            re += tl.load(VALUES+pos, valid, other=0.) * weight[None, :]
            signed = tl.where(code < 0, -weight, weight)
            im += tl.load(VALUES+pos+1, valid, other=0.) * signed[None, :]
        dst = 2*(m*SIZE + dest)
        tl.store(OUT+dst, tl.sum(re, 1), m < M)
        tl.store(OUT+dst+1, tl.sum(im, 1), m < M)


def box_outer_window(d, ndim=2, *, inner_fraction=.85, outer_fraction=.98,
                     device=None, dtype=torch.float32):
    """Box-relative cosine corner window, with an exactly unit interior.

    The radii are fractions of D/2. This operation makes no assumption about
    protein size and does not clamp negative density anywhere in the box.
    """
    if isinstance(d, bool) or int(d) != d or d < 4 or ndim not in (2, 3):
        raise ValueError("expected integer D>=4 and ndim=2 or 3")
    if not 0 < inner_fraction < outer_fraction <= 1:
        raise ValueError("window fractions must satisfy 0<inner<outer<=1")
    x = torch.arange(int(d), device=device, dtype=dtype)-int(d)//2
    radius = sum(k.square() for k in torch.meshgrid(*([x]*ndim), indexing="ij")).sqrt()
    inner, outer = inner_fraction*d/2, outer_fraction*d/2
    phase = ((radius-inner)/(outer-inner)).clamp(0, 1)
    window = .5*(1+torch.cos(math.pi*phase))
    return torch.where(radius <= inner, 1., torch.where(radius >= outer, 0., window))


def class_center_shift(rho, window, *, positive_centroid=False, max_shift_px=None):
    """Legacy circular-moment correction for existing Stage0 configurations."""
    d = rho.shape[-1]
    contrast = rho.clamp_min(0) if positive_centroid else rho
    # Window before thresholding so an exterior peak cannot suppress the core.
    power = contrast.square() * window
    power = (power - .1 * power.amax((-2, -1), keepdim=True)).clamp_min(0)
    axis = torch.arange(d, device=rho.device, dtype=rho.dtype) - d // 2
    phase = torch.exp(2j * math.pi * axis / d)
    total = power.sum((-2, -1)).clamp_min(1e-30)
    cy = (power * phase[None, :, None]).sum((-2, -1)) / total
    cx = (power * phase[None, None, :]).sum((-2, -1)) / total
    moment = torch.stack((cy, cx), -1)
    delta = torch.where(moment.abs() > .2, -torch.angle(moment) * d / (2*math.pi), 0.)
    if max_shift_px is not None:
        delta *= (max_shift_px / delta.norm(dim=-1, keepdim=True).clamp_min(1e-30)).clamp_max(1.)
    return delta


def centroid_probe_kernels(window):
    """Mass and first moments at 0, +y, -y, +x, -x, in centered image pixels."""
    if window.ndim != 2 or window.shape[0] != window.shape[1] or not window.is_floating_point():
        raise ValueError("expected a square floating-point centroid window")
    d = len(window)
    axis = torch.arange(d, device=window.device, dtype=window.dtype) - d // 2
    basis = torch.stack((window, window * axis[:, None], window * axis[None, :]))
    # Moving the density by +e is equivalent to moving each kernel by -e.
    probes = [basis] + [basis.roll(step, axis) for axis in (1, 2) for step in (-1, 1)]
    return torch.cat(probes).flatten(1).contiguous()


def stable_class_center_shift(contrast, kernels, *, max_shift_px=4., deadband_px=.5):
    """Wide-window linear centroid with a finite-difference feedback check.

    Each class is measured before masking. Test the *unclipped* response to
    both signs of a one-pixel perturbation. A bound >= 1 rejects both axes.
    """
    if (contrast.ndim != 3 or contrast.shape[-2] != contrast.shape[-1]
            or kernels.shape != (15, contrast.shape[-1] ** 2)
            or not 0 <= deadband_px < max_shift_px):
        raise ValueError("invalid centroid maps, probes or shift bounds")
    moments = (contrast.clamp_min(0).flatten(1) @ kernels.T).reshape(-1, 5, 3)
    mass = moments[..., :1]
    offsets = -moments[..., 1:] / mass.clamp_min(torch.finfo(mass.dtype).tiny)
    raw = offsets[:, 0]
    perturb = raw.new_tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    response = perturb + offsets[:, 1:] - raw[:, None]
    # Frobenius upper bound for every choice of one-sided Jacobian columns.
    column2 = response.square().sum(-1).reshape(-1, 2, 2).amax(-1)
    gain = column2.sum(-1).sqrt()
    valid = (mass[..., 0] > 0).all(1) & (gain < 1.)
    distance = raw.norm(dim=-1)
    use = valid & (distance > deadband_px)
    delta = raw * (max_shift_px / distance.clamp_min(max_shift_px))[:, None]
    return torch.where(use[:, None], delta, 0.), dict(
        raw_px=raw, gain_bound=gain, trusted=valid, applied=use)


def transport_class_centers(means, translations, samples, n_angles):
    """Move only the next fine-grid centers into the translated template frame.

    samples holds (class, angle index, normalized weight) from the same HT
    draws as the M-step. T[j+alpha] requires s' = s - R(alpha)^T delta.
    The returned expectation uses sampled angles, not an angular MAP pose.
    """
    if (means.ndim != 2 or means.shape[1] != 2 or samples.ndim != 3
            or samples.shape[0] != len(means) or samples.shape[2] != 3
            or translations.ndim != 2 or translations.shape[1] != 2 or n_angles <= 0):
        raise ValueError("invalid sampled class poses or translation shapes")
    cls, alpha, weight = samples.unbind(-1)
    angle = torch.arange(n_angles, device=means.device, dtype=means.dtype) * (2 * math.pi / n_angles)
    c, s = torch.stack((angle.cos(), angle.sin()), 1)[alpha.long()].unbind(-1)
    dy, dx = translations[cls.long()].unbind(-1)
    detector = torch.stack((c*dy - s*dx, s*dy + c*dx), -1)
    return means - (weight[..., None] * detector).sum(1)


@torch.no_grad()
def scorer_from_2d_templates(templates_2d_rfft, *, grid=None,
                            matrix_dtype=torch.float16, oversample=2,
                            interpolation="cubic", active_radius=None,
                            active_bandlimit=None, scorer_type=None):
    """Build an ordinary PolarRingScorer from direct 2D semicircle samples."""
    from .polar_ring_fft import (PolarRingGrid, PolarRingScorer,
                                 _resample_particles, _prepare_static_harmonics)
    from . import polar_template_builder as builder

    templates = templates_2d_rfft
    d = templates.shape[-2] if templates.ndim == 3 else 0
    if (templates.ndim != 3 or templates.shape != (len(templates), d, d//2+1)
            or not len(templates) or not templates.is_complex()
            or not bool(torch.isfinite(templates).all())):
        raise ValueError("templates must be finite nonempty complex [K,D,D//2+1]")
    if matrix_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("unsupported matrix_dtype")
    if grid is None:
        grid = PolarRingGrid(d, device=templates.device, dtype=templates.real.dtype)
    if (grid.box_size != d or grid.coords.device != templates.device
            or grid.coords.dtype != templates.real.dtype):
        raise ValueError("grid must match template box size, device and real dtype")
    original_nr = grid.n_rings
    grid = builder.active_polar_grid(grid, active_radius, active_bandlimit)
    count, r, m = len(templates), grid.n_rings, grid.n_phi//2
    hc, he = grid.bandlimit+1, min(2*grid.bandlimit, m)//2+1
    # This is the same 2D interpolation used to prepare particle observations.
    # Keeping only a semicircle enforces exact Friedel parity in the bank.
    samples = _resample_particles(templates, grid, oversample, interpolation)[..., :m].contiguous()
    use_gpu = (builder.triton is not None and templates.is_cuda
               and templates.dtype == torch.complex64
               and matrix_dtype in (torch.float16, torch.bfloat16, torch.float32))
    if use_gpu:
        triton = builder.triton
        cross = torch.empty((hc, r, count), device=templates.device, dtype=torch.complex64)
        energy = torch.empty((he, r, count), device=templates.device, dtype=torch.complex64)
        errors = torch.empty((count, r), device=templates.device, dtype=torch.float32)
        builder.analyze_semicircle(samples, grid, cross, energy, errors)
        gp = (torch.view_as_real(cross).reshape(hc, r, 2*count)
              if matrix_dtype == torch.float32 else
              torch.empty((hc, r, 2*count), device=templates.device, dtype=matrix_dtype))
        hp = (torch.view_as_real(energy).reshape(he, r, 2*count)
              if matrix_dtype == torch.float32 else
              torch.empty((he, r, 2*count), device=templates.device, dtype=matrix_dtype))
        gs = torch.empty((hc, count), device=templates.device, dtype=torch.float32)
        hs = torch.empty((he, count), device=templates.device, dtype=torch.float32)
        norms = torch.empty(count, device=templates.device, dtype=torch.float32)
        builder._finish_kernel[(triton.cdiv(count, 16), max(hc, he))](
            torch.view_as_real(cross), torch.view_as_real(energy), errors,
            gp, hp, gs, hs, norms, count, r, hc, he, matrix_dtype == torch.float32,
            1. if matrix_dtype == torch.bfloat16 else 16384., torch.finfo(matrix_dtype).tiny,
            triton.next_power_of_2(r), 16, True, num_warps=4)
        cross_bank = dict(packed=gp, scale=gs, views=count, rings=r, compact=True)
        energy_bank = dict(packed=hp, scale=hs, views=count, rings=r, compact=True)
    else:
        raw = torch.cat((samples, samples.conj()), -1)
        modes = torch.fft.fftfreq(grid.n_phi, device=templates.device)*grid.n_phi
        spectrum = torch.fft.fft(raw, dim=-1)
        spectrum[..., modes.abs() > grid.bandlimit] = 0
        band = torch.fft.ifft(spectrum, dim=-1)
        parity = torch.arange(hc, device=templates.device).remainder(2).bool()
        gr = torch.fft.rfft(band.real, dim=-1)[..., :hc]
        gi = torch.fft.rfft(band.imag, dim=-1)[..., :hc]
        cross = torch.where(parity, gi, gr).permute(2, 1, 0).contiguous()
        energy = torch.fft.rfft(band.abs().square(), dim=-1)[..., :2*he:2].permute(2, 1, 0).contiguous()
        norms = ((raw-band).abs().square()*grid.quadrature_weights).sum((-1, -2)).sqrt()
        cross_bank = _prepare_static_harmonics(cross, matrix_dtype)
        energy_bank = _prepare_static_harmonics(energy, matrix_dtype)

    cls = PolarRingScorer if scorer_type is None else scorer_type
    scorer = cls.__new__(cls)
    scorer.grid, scorer.oversample = grid, oversample
    scorer.interpolation, scorer.matrix_dtype = interpolation, matrix_dtype
    scorer._source_n_rings, scorer.nr_active = original_nr, r
    scorer.base_rotations = torch.eye(3, device=templates.device, dtype=templates.real.dtype)[None].expand(count, -1, -1)
    scorer.use_fused_builder = use_gpu
    scorer._cross_bank, scorer._energy_bank = cross_bank, energy_bank
    scorer.template_truncation_norm = norms
    scorer.template_kind = "2d_classes"
    if matrix_dtype != torch.float16 or not cross_bank.get("compact", False):
        scorer._g, scorer._h_even = cross, energy
    scorer._prepare_synthesis_basis()
    return scorer


class PolarClass2D:
    """Reusable 2D class model with the same fused E-step as 3D inference."""

    def __init__(self, templates_2d_rfft, **kwargs):
        self.scorer = scorer_from_2d_templates(templates_2d_rfft, **kwargs)

    def prepare_observations(self, particles, ctf_params=None, **kwargs):
        return self.scorer.prepare_observations(particles, ctf_params, **kwargs)

    def score_online_lse(self, particles, ctf_params=None, **kwargs):
        return self.scorer.score_online_lse(particles, ctf_params, **kwargs)

    def resample_particles(self, particles):
        return self.scorer.resample_particles(particles)

    def decode_poses(self, summary, shifts):
        """Decode shared or per-particle shifts; return class, angle, shifts."""
        ids = summary.top_indices.to(self.scorer.grid.coords.device)
        classes, angles = len(self.scorer.base_rotations), self.scorer.grid.n_phi
        q = ids//(classes*angles)
        ss = torch.as_tensor(shifts, device=ids.device, dtype=self.scorer.grid.coords.dtype)
        selected = ss[q] if ss.ndim == 2 else ss.gather(1, q[..., None].expand(-1, -1, 2))
        return ids//angles % classes, ids % angles, selected


class PolarClass2DNormal:
    """Sufficient statistics and normal equations for the polar 2D scorer.

    A = centered padding, semicircle interpolation, Friedel extension and
    angular projection. Cartesian rFFT inner products count the full spectrum.
    Quadrature is applied once in solve(), not in the stored statistics.
    half_angle=True folds opposite directions in the normal operator and
    accumulates GPU stencil sums in FP64. The default selects this for the
    measured Stage 0 geometry only. False keeps the full angular projector.
    """

    def __init__(self, grid, n_classes, *, oversample=2, interpolation="cubic",
                 half_angle=None):
        from .polar_ring_fft import _interpolation_weights

        if n_classes < 1 or int(oversample) != oversample or oversample < 1:
            raise ValueError("class count and oversampling must be positive integers")
        if interpolation not in ("cubic", "linear"):
            raise ValueError("expected cubic or linear interpolation")
        self.grid, self.oversample, self.interpolation = grid, int(oversample), interpolation
        if half_angle is None:
            half_angle = bool(
                triton is not None and grid.coords.is_cuda and torch.version.hip
                and grid.coords.dtype == torch.float32 and n_classes == 32
                and grid.box_size == 128 and grid.n_phi == 256 and grid.bandlimit == 63
                and grid.n_rings in (18, 24, 32, 40, 50) and oversample == 2
                and interpolation == "cubic"
                and getattr(torch.cuda.get_device_properties(grid.coords.device),
                            "gcnArchName", "").split(":")[0] == "gfx1201")
        self.energy = grid.coords.new_zeros((n_classes, grid.n_rings, grid.n_phi))
        self.cross = torch.complex(self.energy, self.energy)
        j = torch.arange(grid.n_phi, device=grid.coords.device)
        self.keep = torch.minimum(j, grid.n_phi-j) <= grid.bandlimit

        # Signed full-plane stencil. Taking the real part after inverse FFT
        # handles the Hermitian projection even at kx=0 and Nyquist.
        fine = grid.box_size*self.oversample
        points = (grid.coords[:, :grid.n_phi//2]*self.oversample).reshape(-1, 2)
        if half_angle and points.is_cuda and triton is not None:
            points = points.double()
        base = points.floor().long()
        cubic = interpolation == "cubic"
        offsets = torch.arange(-1, 3, device=j.device) if cubic else torch.arange(2, device=j.device)
        x, y = ((base[..., None]+offsets) % fine).unbind(1)
        wx, wy = (torch.stack(_interpolation_weights(t, cubic), -1)
                  for t in (points-base).unbind(1))
        self.indices = (y[:, :, None]*fine+x[:, None, :]).flatten()
        self.coeffs = (wy[:, :, None]*wx[:, None, :]).flatten(1).to(self.energy.dtype)
        self.half_angle = half_angle
        if half_angle:
            self._prepare_half(fine)

    def _prepare_half(self, fine):
        # For z=[u,conj(u)] and full projection kernel k, Re(u) sees the
        # sum of opposite columns, Im(u) the difference. The two small real
        # matrices implement the even and odd bands, including the DC mode.
        h = self.grid.n_phi//2
        self._half_basis = None
        if h <= 256:
            k = torch.fft.ifft(self.keep.to(fp64_device(self.keep.device)).double()).real
            i = torch.arange(h, device=k.device)
            delta = i[:, None]-i[None, :]
            a, b = k[delta], k[delta+h]
            self._half_basis = torch.stack((a+b, a-b)).to(self.energy.dtype).to(self.energy.device)
        self._csr = None
        if self.energy.is_cuda and triton is not None:
            # Fold signed Cartesian indices to rFFT. Interior columns occur
            # twice in irfft2, unlike the two self-conjugate columns.
            x, y = self.indices % fine, self.indices // fine
            flip = x > fine//2
            x = torch.where(flip, fine-x, x)
            y = torch.where(flip, (-y) % fine, y)
            node = (y*(fine//2+1)+x).int()
            self._gather = torch.where(flip, -1-node, node)
            order = node.argsort(stable=True)
            nodes, counts = torch.unique_consecutive(node[order], return_counts=True)
            ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0))).int()
            pixel = order // self.coeffs.shape[1]
            index = torch.where(flip[order], -1-pixel, pixel).int()
            weights = self.coeffs.flatten()
            weight = torch.where((x == 0) | (2*x == fine), weights, 0.5*weights)
            self._csr = nodes, ptr, index, weight[order]

    def _project_half(self, values):
        if self._half_basis is None:
            return self._project(torch.cat((values, values.conj()), -1))[..., :values.size(-1)]
        z = torch.view_as_real(values.resolve_conj()).reshape(-1, values.size(-1), 2)
        pair = torch.bmm(z.permute(2, 0, 1), self._half_basis)
        return torch.view_as_complex(pair.permute(1, 2, 0).contiguous()).view_as(values)

    def _forward_half(self, templates):
        from .polar_ring_fft import _gather_half, _oversampled_half

        d = self.grid.box_size
        if (templates.ndim != 3 or templates.shape[-2:] != (d, d//2+1)
                or templates.device != self.cross.device or templates.dtype != self.cross.dtype):
            raise ValueError("templates must match the grid, device and precision")
        fine = _oversampled_half(templates, 2, self.oversample)
        if self._csr is not None and not fine.requires_grad:
            g = self.grid
            output = fine.new_empty((len(fine), g.n_rings, g.n_phi//2))
            points, width = self.coeffs.shape
            _class_stencil[(points, triton.cdiv(len(fine), 16))](
                torch.view_as_real(fine.resolve_conj().resolve_neg().contiguous()),
                None, None, self._gather, self.coeffs, torch.view_as_real(output),
                len(fine), points, fine.size(-2)*fine.size(-1), 16, width, num_warps=4)
            return self._project_half(output)
        coords = self.grid.coords[:, :self.grid.n_phi//2]*self.oversample
        return self._project_half(_gather_half(fine, coords, 2, self.interpolation))

    def _weighted_normal(self, templates, weights):
        if not self.half_angle:
            return self.adjoint(weights*self.forward(templates))
        # E* diag(W) E = W0+W1. W need not be constant on a ring.
        w0, w1 = weights.chunk(2, -1)
        return self._scatter(self._project_half((w0+w1)*self._forward_half(templates)))

    def _project(self, rings):
        return torch.fft.ifft(torch.fft.fft(rings, dim=-1)*self.keep, dim=-1)

    def forward(self, templates):
        from .polar_ring_fft import _resample_particles

        if self.half_angle:
            half = self._forward_half(templates)
            return torch.cat((half, half.conj()), -1)
        rings = _resample_particles(templates, self.grid, self.oversample, self.interpolation)
        half = rings[..., :self.grid.n_phi//2]
        return self._project(torch.cat((half, half.conj()), -1))

    def adjoint(self, rings):
        """Real adjoint of forward(), without quadrature or noise weights."""
        if self.half_angle:
            a, b = rings.chunk(2, -1)
            return self._scatter(self._project_half(a+b.conj()))
        a, b = self._project(rings).chunk(2, -1)
        return self._scatter(a+b.conj())

    def _scatter(self, half):
        d = self.grid.box_size
        fine = d*self.oversample
        if self.half_angle and self._csr is not None and not half.requires_grad:
            if (half.ndim != 3 or half.shape[1:] != (self.grid.n_rings, self.grid.n_phi//2)
                    or half.device != self.cross.device or half.dtype != self.cross.dtype):
                raise ValueError("rings must match the grid, device and precision")
            plane = half.new_zeros((len(half), fine, fine//2+1))
            values = half.flatten(1).T.contiguous()
            _class_stencil[(len(self._csr[0]), triton.cdiv(len(half), 16))](
                torch.view_as_real(values), *self._csr, torch.view_as_real(plane),
                len(half), fine*(fine//2+1), 0, 16, 16, num_warps=4)
            real = torch.fft.irfft2(plane, s=(fine, fine), norm="forward")
        else:
            values = half.flatten(1)[..., None]*self.coeffs
            full = half.new_zeros((len(half), fine*fine))
            full.scatter_add_(1, self.indices.expand(len(half), -1), values.flatten(1))
            real = torch.fft.ifft2(full.view(-1, fine, fine), norm="forward").real
        # Unnormalized inverse on the fine grid and normalized forward on
        # the cropped grid give the required (fine/d)^2 scaling.
        left = fine//2-d//2
        crop = torch.fft.fftshift(real, dim=(-2, -1))[:, left:left+d, left:left+d]
        return torch.fft.rfft2(torch.fft.ifftshift(crop, dim=(-2, -1)), norm="forward")

    @torch.no_grad()
    def accumulate(self, particle_rings, ctf, precision, class_indices, angle_indices,
                   selected_shifts, posterior_weights, *, pose_chunk_size=128,
                   raw_particles=None):
        """Accumulate corrected poses, shifting raw spectra before polar resampling.

        Pass particle_rings=None with raw_particles; existing rings use polar phases.
        Both paths undo rotations and retain all energy modes.
        """
        from .polar_ring_fft import _phase_polar_inputs_gpu, _resample_shifted_particles, triton

        g = self.grid
        y = particle_rings if raw_particles is None else raw_particles
        n, k = class_indices.shape
        shape = (n, g.n_rings, g.n_phi)
        expected = shape if raw_particles is None else (n, g.box_size, g.box_size//2+1)
        if (y is None or y.shape != expected or y.dtype != self.cross.dtype
                or (raw_particles is not None and particle_rings is not None)
                or angle_indices.shape != (n, k) or posterior_weights.shape != (n, k)
                or selected_shifts.shape != (n, k, 2) or not k or pose_chunk_size < 1):
            raise ValueError("incompatible polar rings, poses or chunk size")
        if not bool(((class_indices >= 0) & (class_indices < len(self.cross))
                     & (angle_indices >= 0) & (angle_indices < g.n_phi)
                     & (posterior_weights >= 0) & torch.isfinite(posterior_weights)).all()):
            raise ValueError("invalid class, angle or posterior weights")
        c = torch.broadcast_to(torch.as_tensor(ctf, device=y.device), shape)
        w = torch.broadcast_to(
            torch.as_tensor(precision, device=y.device, dtype=y.real.dtype), shape)
        v = w*c.abs().square()
        if raw_particles is None:
            u = w*c.conj()*y
        shifts = selected_shifts.to(y.real.dtype)
        j = torch.arange(g.n_phi, device=y.device)
        batch = max(1, pose_chunk_size//k)
        for start in range(0, n, batch):
            rows = slice(start, start+batch)
            s = shifts[rows]
            if raw_particles is not None:
                shifted = _resample_shifted_particles(
                    y[rows], s, g, oversample=self.oversample,
                    interpolation=self.interpolation)
                shifted = w[rows, None]*c[rows, None].conj()*shifted
            elif y.is_cuda and triton is not None and u.dtype == torch.complex64:
                shifted = _phase_polar_inputs_gpu(u[rows], s, g)
            else:
                phase = (2*math.pi/g.box_size)*(s[..., 0, None, None]*g.coords[..., 1]
                                                +s[..., 1, None, None]*g.coords[..., 0])
                shifted = u[rows, None]*torch.polar(torch.ones_like(phase), phase)
            # Scoring uses T[j+angle]. Its adjoint reads detector bin j-angle.
            src = (j-angle_indices[rows, ..., None, None].long()) % g.n_phi
            src = src.expand_as(shifted)
            dst = class_indices[rows].long().reshape(-1, 1, 1)
            prob = posterior_weights[rows].to(y.real.dtype)[..., None, None]
            for out, data in ((self.cross, shifted), (self.energy, v[rows, None].expand_as(shifted))):
                values = (data.gather(-1, src)*prob).flatten(0, 1)
                out.scatter_add_(0, dst.expand_as(values), values)

    @torch.no_grad()
    def solve(self, initial, prior_precision, *, iterations=8, rtol=1e-4):
        """Solve (A* Q W A + prior) x = A* Q b per class on 0 < r <= radius.

        The shell average of W is only a preconditioner. Every residual uses
        the coupled angular projection and interpolation normal operator.
        Returns the undamped solution and measured relative residual per class.
        """
        g, q = self.grid, self.grid.quadrature_weights
        d, dev, dtype = g.box_size, q.device, q.dtype
        prior = torch.as_tensor(prior_precision, device=dev, dtype=dtype)
        if (initial.shape != (len(self.cross), d, d//2+1) or iterations < 1 or rtol < 0
                or not bool((torch.isfinite(prior) & (prior >= 0)).all())):
            raise ValueError("invalid initial classes, solver controls or prior")
        ky = torch.fft.fftfreq(d, device=dev, dtype=dtype)*d
        kx = torch.arange(d//2+1, device=dev, dtype=dtype)
        radius = (ky[:, None].square()+kx.square()).sqrt()
        band = (radius > 0) & (radius <= g.radius)
        mult = torch.where((kx == 0) | (kx == d/2), 1., 2.).to(dtype)
        tiny = torch.finfo(dtype).tiny

        def inner(x, y):
            return ((x.conj()*y).real*mult).sum((-2, -1), keepdim=True)

        def normal(x):
            return (self._weighted_normal(x, q*self.energy)+prior*x)*band

        shell = g.radii.round().long()
        power = q.new_zeros(len(initial), len(kx))
        area = q.new_zeros(len(kx))
        power.scatter_add_(1, shell.expand(len(initial), -1), (q*self.energy).sum(-1))
        area.scatter_add_(0, shell, q.sum(-1))
        avg = power/area.clamp_min(tiny)
        approx = avg[:, radius.round().long().clamp_max(d//2)]+prior
        precond = torch.where((approx > 0) & band, approx.reciprocal(), 1.)

        rhs = self.adjoint(q*self.cross)*band
        x = initial*band
        residual = rhs-normal(x)
        rhs2 = inner(rhs, rhs).clamp_min(tiny)
        direction = precond*residual
        rz = inner(residual, direction)
        for _ in range(iterations):
            active = inner(residual, residual) > rtol**2*rhs2
            if not bool(active.any()):
                break
            hd = normal(direction)
            curvature = inner(direction, hd)
            alpha = torch.where(active & (curvature > 0), rz/curvature.clamp_min(tiny), 0.)
            x += alpha*direction
            residual -= alpha*hd
            z = precond*residual
            rz_new = inner(residual, z)
            direction = z+torch.where(active, rz_new/rz.clamp_min(tiny), 0.)*direction
            rz = rz_new
        residual = rhs-normal(x)
        relative = (inner(residual, residual)/rhs2).sqrt().flatten()
        if not bool(torch.isfinite(relative).all()):
            raise FloatingPointError("nonfinite polar normal-equation residual")
        return x, relative


def posterior_shift_moments(selected_shifts, weights):
    """Self-normalized mean and per-axis standard deviations for [N,K,2].

    These are finite selected-pose estimates, not a certificate that a broad
    full posterior is concentrated. In particular, deterministic Top-K needs
    a captured-mass check before narrowing the next shift stencil.
    """
    if selected_shifts.shape != (*weights.shape, 2):
        raise ValueError("selected shifts and weights must have shapes [N,K,2], [N,K]")
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("weights must be finite and nonnegative")
    mass = weights.sum(-1, keepdim=True)
    if not bool((mass > 0).all()):
        raise ValueError("each row must have positive mass")
    p = weights/mass
    mean = (p[..., None]*selected_shifts).sum(-2)
    variance = (p[..., None]*(selected_shifts-mean[:, None]).square()).sum(-2)
    return mean, variance.sqrt()


def certified_shift_moments(selected_shifts, log_probabilities, shift_support, *,
                            min_captured_mass=.95, max_sigma_px=4.):
    """Bound full shift variance using exact selected masses and missing mass.

    ``log_probabilities`` are unperturbed scores minus the full LSE, not HT
    weights. ``shift_support`` contains all allowed shifts, shared [Q,2] or
    per-particle [N,Q,2]. The returned mean is conditional on selected poses.
    Placing all missing probability at the farthest allowed shift gives an
    upper bound on E[||S-mean||**2]/2, hence on the full posterior's isotropic
    per-axis variance. A nearly exhaustive posterior can thus certify narrow
    shifts even when its effective sample size is one.

    This is a finite-grid moment certificate only. It does not establish that
    the image model is correct, that the class origin is stable, or that the
    full posterior has no tails outside the supplied shift grid.
    """
    if (not math.isfinite(min_captured_mass) or not 0 < min_captured_mass <= 1
            or not math.isfinite(max_sigma_px) or max_sigma_px <= 0):
        raise ValueError("mass threshold must be in (0,1] and sigma positive")
    shifts = torch.as_tensor(selected_shifts).double()
    lp = torch.as_tensor(log_probabilities, device=shifts.device, dtype=torch.float64)
    support = torch.as_tensor(shift_support, device=shifts.device, dtype=torch.float64)
    if (shifts.ndim != 3 or shifts.shape[-1] != 2 or shifts.shape[1] == 0
            or lp.shape != shifts.shape[:-1]):
        raise ValueError("selected shifts and log probabilities must be [N,K,2] and [N,K]")
    if support.ndim == 2:
        support = support[None].expand(shifts.shape[0], -1, -1)
    if (support.ndim != 3 or support.shape[0] != shifts.shape[0]
            or support.shape[-1] != 2 or support.shape[1] == 0):
        raise ValueError("shift support must be nonempty [Q,2] or [N,Q,2]")
    if (not bool(torch.isfinite(shifts).all()) or not bool(torch.isfinite(support).all())
            or bool(torch.isnan(lp).any()) or bool(torch.isposinf(lp).any())):
        raise ValueError("shift coordinates and log probabilities must be finite or log p=-inf")
    probability = lp.exp()
    mass = probability.sum(-1)
    # FP32 score synthesis can yield a tiny positive normalization error.
    # Larger over-mass indicates non-normalized inputs or duplicated poses.
    if bool((mass > 1+1e-4).any()):
        raise ValueError("selected posterior probabilities exceed total mass one")
    bounded_mass = mass.clamp(max=1.)
    mean = (probability[..., None]*shifts).sum(1)/mass.clamp_min(torch.finfo(torch.float64).tiny)[:, None]
    distance2 = (shifts-mean[:, None]).square().sum(-1)
    farthest2 = (support-mean[:, None]).square().sum(-1).amax(-1)
    # Renormalize only a small overshoot so an exhaustive posterior has its
    # actual variance. For mass<=1 these are the original exact probabilities.
    bounded_probability = probability/mass.clamp_min(1.)[:, None]
    missing = 1-bounded_mass
    variance_upper = .5*((bounded_probability*distance2).sum(-1)+missing*farthest2)
    sigma_upper = variance_upper.clamp_min(0).sqrt()
    certified = (bounded_mass >= min_captured_mass) & (sigma_upper <= max_sigma_px) & (mass > 0)
    return dict(mean=mean, sigma_upper=sigma_upper, certified=certified,
                captured_mass=bounded_mass, tail_mean_error_bound=missing*farthest2.sqrt())


@torch.no_grad()
def adaptive_shift_grid(centers, expanded, *, refine, sigma=10., extent=24.,
                        expanded_extent=32.):
    """Global 17x17 quadrature in (y,x), with optional 3x3 local subdivision.

    Replacing the nearest 3x3 block with 81 subcells keeps both full coverage
    and uniform integrated density. Centers affect resolution, never the prior.
    """
    if centers.ndim != 2 or centers.shape[1] != 2 or expanded.shape != centers.shape[:1]:
        raise ValueError("expected centers [N,2] and expanded [N]")
    if sigma <= 0 or not 0 < extent <= expanded_extent:
        raise ValueError("invalid shift prior or extent")
    limit = torch.where(expanded, centers.new_tensor(expanded_extent), centers.new_tensor(extent))
    step = limit[:, None, None]/8
    axis = torch.arange(-8, 9, device=centers.device, dtype=centers.dtype)
    base = torch.cartesian_prod(axis, axis)
    shifts = step*base[None]
    edge = (base.abs().amax(-1) == 8).expand(len(centers), -1)
    if refine:
        anchor = (centers[:, None]/step).round().clamp(-7, 7)
        inside = (base[None]-anchor).abs().amax(-1) <= 1
        # A fixed number of slots avoids a host sync on boolean indexing.
        idx = (~inside).int().topk(len(base)-9, dim=1, sorted=False).indices
        fine_axis = axis[4:13]/3
        fine = step*(anchor + torch.cartesian_prod(fine_axis, fine_axis)[None])
        shifts = torch.cat((step*base[idx], fine), 1)
        edge = torch.cat((edge.gather(1, idx),
                          (fine.abs().amax(-1) >= limit[:, None]-step[:, 0]/2)), 1)
    lp = -shifts.square().sum(-1)/(2*sigma*sigma)
    if refine:
        lp[:, -fine.shape[1]:] -= math.log(9.)
    return shifts, lp.log_softmax(1), edge


def class2d_backproject(particles, ctf, precision, class_indices, angle_indices,
                        selected_shifts, posterior_weights, *, n_classes,
                        n_angles, pose_chunk_size=128):
    """Bilinear Cartesian Fourier adjoint and nonnegative row-sum majorizer.

    Inputs are particle rFFTs [N,D,D//2+1], selected class/angle IDs [N,K],
    shifts [N,K,2] in (row,column) pixels and posterior weights [N,K]. CTF and
    inverse complex-noise variance broadcast to the particle shape. No FFT
    or dense class x angle x shift scores are computed here. The interpolation
    is a Cartesian gridding M-step, separate from the polar likelihood's
    quadrature and explicit angular projection; it is not its exact inverse.
    Return numerator and row-sum normal [classes,D,D//2+1] for a Wiener update.
    """
    n, d, dh = particles.shape
    if dh != d//2+1 or not particles.is_complex():
        raise ValueError("particles must be complex [N,D,D//2+1]")
    shape = class_indices.shape
    if (len(shape) != 2 or shape[0] != n or angle_indices.shape != shape
            or posterior_weights.shape != shape or selected_shifts.shape != (*shape, 2)):
        raise ValueError("pose IDs, weights and shifts must share [N,K] leading dimensions")
    if n_classes < 1 or n_angles < 1 or pose_chunk_size < 1:
        raise ValueError("class, angle and chunk counts must be positive")
    if bool(((class_indices < 0) | (class_indices >= n_classes)).any()):
        raise ValueError("class indices outside bank")
    if bool(((angle_indices < 0) | (angle_indices >= n_angles)).any()):
        raise ValueError("angle indices outside grid")
    device, dtype = particles.device, particles.real.dtype
    c = torch.broadcast_to(torch.as_tensor(ctf, device=device), particles.shape)
    w = torch.broadcast_to(torch.as_tensor(precision, device=device, dtype=dtype), particles.shape)
    if (not bool(torch.isfinite(particles).all()) or not bool(torch.isfinite(c).all())
            or not bool(torch.isfinite(w).all()) or bool((w < 0).any())
            or not bool(torch.isfinite(selected_shifts).all())
            or not bool(torch.isfinite(posterior_weights).all()) or bool((posterior_weights < 0).any())):
        raise ValueError("inputs must be finite and precision/weights nonnegative")
    ky = torch.fft.fftfreq(d, device=device, dtype=dtype)*d
    yy, xx = torch.meshgrid(ky, torch.arange(dh, device=device, dtype=dtype), indexing="ij")
    xx, yy = xx.flatten(), yy.flatten()
    multiplicity = torch.full((d, dh), 2., device=device, dtype=dtype)
    multiplicity[:, 0] = 1
    if d % 2 == 0:
        multiplicity[:, -1] = 1
    mult = multiplicity.flatten()
    numerator = particles.new_zeros(n_classes*d*dh)
    normal = particles.real.new_zeros(n_classes*d*dh)
    # A detector frequency with zero precision for every particle contributes
    # exactly zero to both sufficient statistics, at every pose. Compact the
    # union of active detector bins once, before rotations/phases/scatters.
    # In particular, do not restrict the rotated target coordinates: their
    # interpolation stencil still deposits into the full output half-plane.
    data = particles.flatten(1)
    c, w = c.flatten(1), w.flatten(1)
    active = torch.nonzero((w != 0).any(0), as_tuple=True)[0]
    if active.numel() == 0:
        return numerator.reshape(n_classes,d,dh), normal.reshape(n_classes,d,dh)
    if active.numel() != d*dh:
        xx, yy, mult = xx[active], yy[active], mult[active]
        data, c, w = (x.index_select(1,active) for x in (data,c,w))
    k = shape[1]
    for start in range(0, n*k, pose_chunk_size):
        pose = torch.arange(start, min(n*k, start+pose_chunk_size), device=device)
        particle = pose//k
        cls = class_indices.flatten()[pose]
        angle = angle_indices.flatten()[pose].to(dtype)*(2*math.pi/n_angles)
        ss = selected_shifts.reshape(-1, 2)[pose]
        probability = posterior_weights.flatten()[pose].to(dtype)
        co, si = angle.cos()[:, None], angle.sin()[:, None]
        tx, ty = co*xx-si*yy, si*xx+co*yy
        ix, iy = tx.floor().long(), ty.floor().long()
        fx, fy = tx-ix, ty-iy
        phase = (2*math.pi/d)*(ss[:, 0, None]*yy+ss[:, 1, None]*xx)
        cpart, wpart = c[particle], w[particle]
        signal = data[particle]*torch.polar(torch.ones_like(phase), phase)
        value = signal*cpart.conj()*wpart*probability[:, None]*mult
        norm = cpart.abs().square()*wpart*probability[:, None]*mult
        for ey, ex in ((0, 0), (0, 1), (1, 0), (1, 1)):
            x, y = (ix+ex) % d, (iy+ey) % d
            flip = x > d//2
            x, y = torch.where(flip, -x, x) % d, torch.where(flip, -y, y) % d
            index = cls[:, None]*(d*dh)+y*dh+x
            weight = (fx if ex else 1-fx)*(fy if ey else 1-fy)
            folded = torch.where(flip, value.conj(), value)*weight
            numerator.scatter_add_(0, index.flatten(), folded.flatten())
            normal.scatter_add_(0, index.flatten(), (norm*weight).flatten())
    numerator = numerator.reshape(n_classes, d, dh)/multiplicity
    normal = normal.reshape(n_classes, d, dh)/multiplicity
    # At self-conjugate columns both ky signs are stored. Pool the two
    # statistics BEFORE nonlinear Wiener division, preserving total precision.
    opposite = (-torch.arange(d, device=device)) % d
    for col in ((0, d//2) if d % 2 == 0 else (0,)):
        num, den = numerator[:, :, col], normal[:, :, col]
        num.copy_(.5*(num + num[:, opposite].conj()))
        den.copy_(.5*(den + den[:, opposite]))
    return numerator, normal
