"""Friedel-real Rank-5 Annular Micelle Deflation & Blind 2D Spectral Diagnostics.

Promoted from the v0.2.3 EMPIAR-10786 Class A GPCR blind pipeline into the core
`triton_cryoem` package so `triton-cryoem-relion` and Python callers can suppress
disordered 16–50 A detergent micelle / nanodisc halos on AMD ROCm, NVIDIA CUDA,
and CPU without external benchmark imports.
"""

from __future__ import annotations

import math
import weakref

import numpy as np
import torch

from ._refinement_common import fp64_device

from .ab_initio import evaluate_ctf, project_fourier


@torch.no_grad()
def diagnose_micelle_spectrum(
    obs: torch.Tensor,
    fov: float,
    *,
    max_samples: int = 4096,
) -> dict:
    """Compute read-only 2D radial power ratios at 35 A, 8 A, and 4.5 A.

    Detergent micelle presence is known experimental sample-buffer metadata and
    should be enabled explicitly via ``--micelle on`` rather than inferred by a
    fixed spectral threshold.

    Parameters
    ----------
    obs:
        Complex rFFT particle spectra of shape ``[N, D, D // 2 + 1]``.
    fov:
        Physical field of view ``D * pixel_size`` in Angstroms.
    max_samples:
        Maximum uniformly subsampled particles used for the radial power estimate.
    """
    if obs.ndim != 3 or not obs.is_complex():
        raise ValueError("obs must be a complex [N, D, D//2+1] rFFT tensor")
    d = int(obs.shape[-2])
    h = int(obs.shape[-1])
    if d < 8 or d % 2 or h != d // 2 + 1 or len(obs) == 0:
        raise ValueError("obs must have nonempty even cubic rFFT layout [N, D, D//2+1]")
    if not math.isfinite(float(fov)) or float(fov) <= 0:
        raise ValueError("fov must be finite and positive")

    # MPS has no FP64. Only the selected power samples need a host reduction.
    device = fp64_device(obs.device)
    ky = torch.fft.fftfreq(d, device=device) * d
    kx = torch.arange(h, device=device, dtype=ky.dtype)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    sh = torch.sqrt(xx * xx + yy * yy).round().long().clamp(0, d // 2)

    mult = torch.full((d, h), 2.0, device=device, dtype=torch.float64)
    mult[:, 0] = 1.0
    mult[:, -1] = 1.0

    n_sub = min(int(max_samples), len(obs))
    ids = torch.linspace(0, len(obs) - 1, n_sub, device=device).round().long()
    p_mean = obs[ids.to(obs.device)].abs().square().to(device).double().mean(dim=0)
    flat_sh = sh.reshape(-1)
    num = torch.zeros(d // 2 + 1, dtype=torch.float64, device=device).scatter_add_(
        0, flat_sh, (p_mean * mult).reshape(-1)
    )
    den = torch.zeros(d // 2 + 1, dtype=torch.float64, device=device).scatter_add_(
        0, flat_sh, mult.reshape(-1)
    )
    prof = (num / den.clamp_min(1.0)).cpu().numpy()

    lo_shell = 1
    hi_shell = max(1, d // 2 - 1)
    r35 = int(np.clip(round(float(fov) / 35.0), lo_shell, hi_shell))
    r8 = int(np.clip(round(float(fov) / 8.0), lo_shell, hi_shell))
    r4p5 = int(np.clip(round(float(fov) / 4.5), lo_shell, hi_shell))
    p35_over_8 = float(prof[r35] / max(float(prof[r8]), 1e-30))
    p4p5_over_8 = float(prof[r4p5] / max(float(prof[r8]), 1e-30))
    return {
        "r_35A": r35,
        "r_8A": r8,
        "r_4p5A": r4p5,
        "power_35A_over_8A": round(p35_over_8, 3),
        "power_4p5A_over_8A": round(p4p5_over_8, 3),
    }


def _orthonormalize_small(
    a: torch.Tensor,
    rtol: float = 1e-6,
    *,
    ref_norm: torch.Tensor | None = None,
    atol: float = 1e-12,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Two-pass Modified Gram-Schmidt for ``[B, M, C]`` (C <= 3) in FP64 without SVD.

    Columns whose unnormalized norm falls below ``max(1e-30, rtol * ref_norm)`` (or
    ``max(atol, rtol * block_max)`` when ``ref_norm`` is omitted) are dropped *before*
    normalization using a strict ``>`` check so near-zero CTF crossings cannot amplify
    roundoff noise into spurious unit-norm basis vectors. Scale invariance holds above
    the ``1e-30`` underflow floor; note that two-pass MGS rank truncation can differ
    from SVD truncation near the ``rtol`` boundary.
    """
    b, _, c = a.shape
    a64 = a.to(torch.float64)
    col_norms = torch.linalg.vector_norm(a64, dim=1, keepdim=True)
    if ref_norm is not None:
        ref64 = ref_norm.to(device=a.device, dtype=torch.float64).reshape(b, 1, 1)
        zero_thresh = (ref64 * float(rtol)).clamp_min(1e-30)
    else:
        block_max = col_norms.amax(dim=-1, keepdim=True)
        zero_thresh = (block_max * float(rtol)).clamp_min(float(atol))
    valid_col = col_norms > zero_thresh
    v = torch.where(valid_col, a64 / col_norms.clamp_min(1e-30), torch.zeros_like(a64))
    q_cols = []
    max_norm = torch.ones((b, 1), dtype=torch.float64, device=a.device)
    for j in range(c):
        col = v[:, :, j]
        for _ in range(2):
            for prev in q_cols:
                proj = (col * prev).sum(dim=1, keepdim=True)
                col = col - proj * prev
        nrm = torch.linalg.vector_norm(col, dim=1, keepdim=True)
        keep = valid_col[:, 0, j : j + 1] & (nrm > (float(rtol) * max_norm))
        q_cols.append(torch.where(keep, col / nrm.clamp_min(1e-30), torch.zeros_like(col)))
    return torch.stack(q_cols, dim=-1).to(out_dtype)


class AnnularMicelleDeflator:
    """Exact Friedel-real Rank-5 Annular Micelle-Deflation Operator ``Pi_n`` on low-res shells.

    Exploits Friedel parity block separation (3 purely real even modes ``{1, u^2-v^2, 2uv}``
    and 2 purely imaginary odd modes ``{i*u, i*v}``) for zero-SVD GPU/CPU basis construction
    and cropped-volume batched deflation:
        ``chi^2_Pi(n, j, q) = d_base(n, j, q) - ||Q_n^T L_n (y_{n,q} - C_n s_{n,j})||^2``.

    Note: ``w_al`` must already include half-spectrum multiplicity (typically ``2 / nu(r)``
    away from DC, ``0`` at DC), matching the weighting of ``base_scores``.
    """

    def __init__(
        self,
        V_ref: torch.Tensor,
        kx_al: torch.Tensor,
        ky_al: torch.Tensor,
        w_al: torch.Tensor,
        *,
        d0: int,
        fov: float,
        band_A: tuple[float, float] = (16.0, 50.0),
        coordinate_scale: float = 1.0,
    ) -> None:
        lo_A, hi_A = float(band_A[0]), float(band_A[1])
        if not (math.isfinite(lo_A) and math.isfinite(hi_A) and 0 < lo_A < hi_A):
            raise ValueError("band_A must satisfy 0 < low_A < high_A")
        if not (math.isfinite(float(fov)) and float(fov) > 0):
            raise ValueError("fov must be finite and positive")
        if not (math.isfinite(float(coordinate_scale)) and float(coordinate_scale) > 0):
            raise ValueError("coordinate_scale must be finite and positive")

        self.d0 = int(d0)
        self.fov = float(fov)
        self.band_A = (lo_A, hi_A)
        self.coordinate_scale = float(coordinate_scale)
        self.r_lo = max(2, int(round(self.fov / hi_A)))
        self.r_hi = int(round(self.fov / lo_A))
        self._validated_basis_cache: list[tuple] = []

        self.k_al = int(w_al.numel())
        sh_al = torch.sqrt(kx_al.float().square() + ky_al.float().square()).round().long()
        mic_mask = (sh_al >= self.r_lo) & (sh_al <= self.r_hi) & (w_al > 0)
        self.mic_idx = torch.nonzero(mic_mask, as_tuple=False).squeeze(1).contiguous()
        self.k_mic = int(self.mic_idx.numel())
        self.active = self.k_mic > 0
        if not self.active:
            self.n_shells = 0
            return

        self.kx_mic = kx_al.index_select(0, self.mic_idx).contiguous()
        self.ky_mic = ky_al.index_select(0, self.mic_idx).contiguous()
        self.coords_mic = torch.stack((self.kx_mic, self.ky_mic), dim=-1).to(torch.long).contiguous()
        self.scale_mic = torch.sqrt(w_al.index_select(0, self.mic_idx).clamp_min(0.0)).contiguous()

        # The small shell bases require FP64 orthogonalization. The large
        # projection and score contractions stay on the particle device.
        wide = fp64_device(kx_al.device)
        x = self.kx_mic.to(wide).double()
        y = self.ky_mic.to(wide).double()
        rmax = torch.hypot(x, y).clamp_min(1.0)
        u, v = x / rmax, y / rmax
        self.even_modes = torch.stack((torch.ones_like(u), u * u - v * v, 2.0 * u * v), dim=-1)
        self.odd_modes = torch.stack((u, v), dim=-1)
        if self.d0 % 2 == 0:
            half = self.d0 // 2
            nyq_x = self.kx_mic == half
            nyq_y = self.ky_mic.abs() == half
            self.self_conjugate_mic = (
                ((self.kx_mic == 0) | nyq_x) & ((self.ky_mic == 0) | nyq_y)
            ).contiguous()
            # Discrete 2D rFFT Nyquist parity: sin(pi*x) == 0 on kx = D/2 and sin(pi*y) == 0 on |ky| = D/2.
            nyq_x_w = nyq_x.to(wide)
            nyq_y_w = nyq_y.to(wide)
            if bool(nyq_x_w.any()) or bool(nyq_y_w.any()):
                zeros_1d = torch.zeros_like(u)
                even2 = torch.where(nyq_x_w | nyq_y_w, zeros_1d, self.even_modes[:, 2])
                odd0 = torch.where(nyq_x_w, zeros_1d, self.odd_modes[:, 0])
                odd1 = torch.where(nyq_y_w, zeros_1d, self.odd_modes[:, 1])
                self.even_modes = torch.stack((self.even_modes[:, 0], self.even_modes[:, 1], even2), dim=-1)
                self.odd_modes = torch.stack((odd0, odd1), dim=-1)
        else:
            self.self_conjugate_mic = ((self.kx_mic == 0) & (self.ky_mic == 0)).contiguous()
        if bool(self.self_conjugate_mic.any()):
            sc_wide = self.self_conjugate_mic.to(wide)
            self.odd_modes = torch.where(sc_wide[:, None], torch.zeros_like(self.odd_modes), self.odd_modes)

        sh_mic = sh_al.index_select(0, self.mic_idx).to(wide)
        self.shell_slices: list[torch.Tensor] = []
        for r_val in range(self.r_lo, self.r_hi + 1):
            ids = torch.nonzero(sh_mic == r_val, as_tuple=False).squeeze(1).contiguous()
            if ids.numel() > 0:
                self.shell_slices.append(ids)
        self.n_shells = len(self.shell_slices)

        # Crop V_ref once to a tiny cubic grid covering the scaled micelle annulus for L1-resident sampling.
        d_full = int(V_ref.shape[0])
        r_max_mic = int(math.ceil(float(sh_mic.max().item()) * self.coordinate_scale))
        d_mic = min(d_full, max(16, 2 * (r_max_mic + 4)))
        if d_mic % 2:
            d_mic += 1
        d_mic = min(d_mic, d_full)
        h_mic = d_mic // 2 + 1
        v_shift = torch.fft.fftshift(V_ref, dim=(0, 1))
        lo = (d_full - d_mic) // 2
        hi = lo + d_mic
        self.v_mic = torch.fft.ifftshift(v_shift[lo:hi, lo:hi, :h_mic], dim=(0, 1)).contiguous()

    def _resolve_scale_mic(
        self,
        batch_size: int,
        sqrt_weights: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return ``[B, K_mic]`` positive whitening scale ``sqrt(w)`` on ``device``/``dtype``."""
        if sqrt_weights is None:
            return self.scale_mic.to(device).to(dtype)[None, :].expand(batch_size, self.k_mic)
        sw = sqrt_weights.detach()
        if sw.ndim == 1:
            if sw.shape[0] == self.k_al:
                sw_mic = sw.index_select(0, self.mic_idx.to(sw.device))[None, :]
            elif sw.shape[0] == self.k_mic:
                sw_mic = sw[None, :]
            else:
                raise ValueError(
                    f"sqrt_weights length {sw.shape[0]} does not match deflator k_al={self.k_al} or k_mic={self.k_mic}"
                )
            sw_mic = sw_mic.expand(batch_size, self.k_mic)
        elif sw.ndim == 2:
            if sw.shape[0] != batch_size:
                raise ValueError(f"sqrt_weights batch size {sw.shape[0]} != ctf_batch size {batch_size}")
            if sw.shape[1] == self.k_al:
                sw_mic = sw.index_select(1, self.mic_idx.to(sw.device))
            elif sw.shape[1] == self.k_mic:
                sw_mic = sw
            else:
                raise ValueError(
                    f"sqrt_weights width {sw.shape[1]} does not match deflator k_al={self.k_al} or k_mic={self.k_mic}"
                )
        else:
            raise ValueError(f"sqrt_weights must be 1D [K] or 2D [B, K], got shape {tuple(sw.shape)}")
        sw_out = sw_mic.to(device).to(dtype)
        if not bool(torch.isfinite(sw_out).all()) or bool((sw_out < 0).any()):
            raise ValueError("sqrt_weights must be finite and nonnegative")
        return sw_out

    @torch.no_grad()
    def build_batch_basis(
        self,
        ctf_batch: torch.Tensor,
        *,
        sqrt_weights: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(Q_re [B, K_mic, 3*S], Q_im [B, K_mic, 2*S], ctf_mic [B, K_mic])``.

        Accepts optional ``sqrt_weights`` of shape ``[K]``, ``[K_mic]``, ``[B, K]``, or
        ``[B, K_mic]``. Uses ``rtol=1e-12`` for ``torch.float64`` and ``rtol=1e-6`` for
        ``torch.float32`` in FP64 two-pass MGS. On even boxes when shells include
        ``kx = D/2``, bare modes obey discrete Nyquist parity (self-conjugate corners
        always stay real); full conjugate pairing across ``(D/2, +-ky)`` holds iff
        ``ctf * sqrt_w`` is also conjugate-symmetric on ``kx = D/2``.
        """
        b = len(ctf_batch)
        out_dev = ctf_batch.device
        if not self.active:
            empty = torch.zeros((b, 0, 0), dtype=dtype, device=out_dev)
            return empty, empty, torch.zeros((b, 0), dtype=dtype, device=out_dev)
        # MPS cannot materialize a double, even during a fused copy/cast.
        # Move to the FP64 device before widening and narrow there on return.
        wide = self.even_modes.device
        ctf_mic64 = evaluate_ctf(
            ctf_batch.detach().to(wide).double().contiguous(),
            self.coords_mic.to(wide),
            self.d0,
        )
        scale_b = self._resolve_scale_mic(b, sqrt_weights, device=wide, dtype=torch.float64)
        sc = ctf_mic64 * scale_b
        rtol = 1e-12 if dtype == torch.float64 else 1e-6
        q_re = torch.zeros((b, self.k_mic, self.n_shells * 3), dtype=dtype, device=wide)
        q_im = torch.zeros((b, self.k_mic, self.n_shells * 2), dtype=dtype, device=wide)
        for s_idx, ids in enumerate(self.shell_slices):
            sc_s = sc[:, ids, None]
            ref_s = torch.linalg.vector_norm(scale_b[:, ids], dim=1)
            a_re = sc_s * self.even_modes[ids][None, :, :]
            a_im = sc_s * self.odd_modes[ids][None, :, :]
            q_re[:, ids, 3 * s_idx : 3 * s_idx + 3] = _orthonormalize_small(
                a_re, rtol=rtol, ref_norm=ref_s, out_dtype=dtype
            )
            q_im[:, ids, 2 * s_idx : 2 * s_idx + 2] = _orthonormalize_small(
                a_im, rtol=rtol, ref_norm=ref_s, out_dtype=dtype
            )
        return q_re.to(out_dev), q_im.to(out_dev), ctf_mic64.to(dtype).to(out_dev)

    @torch.no_grad()
    def validate_precomputed_basis(
        self,
        q_re: torch.Tensor,
        q_im: torch.Tensor,
        ctf_batch: torch.Tensor,
        *,
        sqrt_weights: torch.Tensor | None = None,
        ref_dtype: torch.dtype,
    ) -> None:
        """Verify precomputed ``(Q_re, Q_im)`` matches the target-precision reference projector.

        Validates shape, finiteness, self-conjugate Nyquist realness, unit/zero column norms,
        Gram off-diagonal orthogonality, exact per-particle rank, and cancellation-free
        subspace residual ``||(I - Q Q^T) Q_ref||_F``. Verified immutable tensor tuples are
        weakref+version cached so repeated optimization iterations incur zero overhead while
        any in-place mutation invalidates the cache immediately.
        """
        b = len(ctf_batch)
        exp_re = (b, self.k_mic, self.n_shells * 3)
        exp_im = (b, self.k_mic, self.n_shells * 2)
        if tuple(q_re.shape) != exp_re or tuple(q_im.shape) != exp_im:
            raise ValueError(
                f"Precomputed micelle basis shape mismatch: got {(tuple(q_re.shape), tuple(q_im.shape))}, "
                f"expected {(exp_re, exp_im)}"
            )
        sw_obj = self.scale_mic if sqrt_weights is None else sqrt_weights
        v_re, v_im, v_ctf, v_sw = q_re._version, q_im._version, ctf_batch._version, sw_obj._version
        for r_re, c_re, r_im, c_im, r_ctf, c_ctf, r_sw, c_sw, c_dt in self._validated_basis_cache:
            if (
                c_dt == ref_dtype
                and r_re() is q_re and c_re == v_re
                and r_im() is q_im and c_im == v_im
                and r_ctf() is ctf_batch and c_ctf == v_ctf
                and r_sw() is sw_obj and c_sw == v_sw
            ):
                return

        if not (bool(torch.isfinite(q_re).all()) and bool(torch.isfinite(q_im).all())):
            raise ValueError("Precomputed micelle basis must be finite")

        wide = self.even_modes.device
        q_re_ref, q_im_ref, _ = self.build_batch_basis(
            ctf_batch.detach(), sqrt_weights=sqrt_weights, dtype=ref_dtype
        )
        is_f64 = ref_dtype == torch.float64
        tol_ortho = 1e-9 if is_f64 else 1e-4
        tol_zero_col = 1e-12 if is_f64 else 1e-6
        tol_subspace = 1e-8 if is_f64 else 1e-3

        q_im64 = q_im.detach().to(wide).double()
        if bool(self.self_conjugate_mic.any()):
            sc_wide = self.self_conjugate_mic.to(wide)
            if float(q_im64[:, sc_wide, :].abs().max().item()) > tol_zero_col:
                raise ValueError("Precomputed micelle Q_im must vanish on self-conjugate frequency bins")

        q_re64 = q_re.detach().to(wide).double()
        for q64, q_ref64, name in (
            (q_re64, q_re_ref.to(wide).double(), "Q_re"),
            (q_im64, q_im_ref.to(wide).double(), "Q_im"),
        ):
            if q64.shape[-1] == 0:
                continue
            col_norms = torch.linalg.vector_norm(q64, dim=1)
            active = col_norms > 0.5
            bad_active = active & ((col_norms - 1.0).abs() > tol_ortho)
            bad_zero = (~active) & (col_norms > tol_zero_col)
            if bool(bad_active.any()) or bool(bad_zero.any()):
                raise ValueError(f"Precomputed micelle {name} columns must be unit-norm or zero-padded")
            gram = torch.bmm(q64.transpose(1, 2), q64)
            off_diag = gram - torch.diag_embed(torch.diagonal(gram, dim1=-2, dim2=-1))
            if float(off_diag.abs().max().item()) > tol_ortho:
                raise ValueError(f"Precomputed micelle {name} columns must be mutually orthogonal")
            rank_q = active.sum(dim=-1)
            rank_ref = (torch.linalg.vector_norm(q_ref64, dim=1) > 0.5).sum(dim=-1)
            if not bool((rank_q == rank_ref).all()):
                raise ValueError(
                    f"Precomputed micelle {name} rank does not match sqrt_weights precision; "
                    "rebuild via build_micelle_basis(deflator, ctf_batch, sqrt_weights=sqrt_weights) "
                    "or pass basis=None."
                )
            # Cancellation-free Frobenius subspace residual ||(I - Q Q^T) Q_ref||_F >= ||...||_2.
            resid = q_ref64 - torch.bmm(q64, torch.bmm(q64.transpose(1, 2), q_ref64))
            subspace_err = torch.linalg.vector_norm(resid, dim=(1, 2))
            if float(subspace_err.max().item()) > tol_subspace:
                raise ValueError(
                    f"Precomputed micelle {name} subspace does not match sqrt_weights precision; "
                    "rebuild via build_micelle_basis(deflator, ctf_batch, sqrt_weights=sqrt_weights) "
                    "or pass basis=None."
                )

        try:
            entry = (
                weakref.ref(q_re), v_re,
                weakref.ref(q_im), v_im,
                weakref.ref(ctf_batch), v_ctf,
                weakref.ref(sw_obj), v_sw,
                ref_dtype,
            )
            self._validated_basis_cache.append(entry)
            if len(self._validated_basis_cache) > 4:
                self._validated_basis_cache.pop(0)
        except TypeError:
            pass

    @torch.no_grad()
    def deflate_scores(
        self,
        base_scores: torch.Tensor,
        raw_al: torch.Tensor,
        r_base: torch.Tensor,
        shifts_base: torch.Tensor,
        ctf_batch: torch.Tensor,
        cone: torch.Tensor,
        offsets: torch.Tensor,
        *,
        concurrent: bool = False,
    ) -> torch.Tensor:
        """Subtract exact nuisance energy ``||Q_n^T L_n (y_{n,q} - C_n s_{n,j})||^2`` from ``base_scores``."""
        if not self.active:
            return base_scores
        nb, m_r, _ = base_scores.shape
        q_re, q_im, ctf_mic = self.build_batch_basis(ctf_batch)
        w_ctf = (ctf_mic * self.scale_mic[None, :])[:, None, :]

        def _mm3(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
            if concurrent and left.is_cuda:
                # Zero-BLAS contraction avoids per-stream cuBLAS/hipBLAS workspaces.
                out = left.new_zeros((left.shape[0], left.shape[1], right.shape[2]))
                for col in range(right.shape[2]):
                    out[:, :, col] = (left * right[:, None, :, col]).sum(dim=-1)
                return out
            return torch.bmm(left, right)

        r_cand = (r_base[:, None, :, :, None] * cone[None, :, None, :, :]).sum(dim=3).reshape(nb * m_r, 3, 3)
        if self.coordinate_scale != 1.0:
            r_cand = r_cand * self.coordinate_scale
        s_chunks = []
        chunk_rot = 4096
        for c0 in range(0, nb * m_r, chunk_rot):
            s_chunks.append(project_fourier(self.v_mic, r_cand[c0 : c0 + chunk_rot], self.coords_mic))
        s_mic = torch.cat(s_chunks, dim=0).reshape(nb, m_r, self.k_mic)
        cs_mic = s_mic * w_ctf
        qa = torch.cat((_mm3(cs_mic.real, q_re), _mm3(cs_mic.imag, q_im)), dim=-1)
        del s_chunks, s_mic, cs_mic

        s_tot = shifts_base[:, None, :] + offsets[None, :, :]
        phi_q = (2.0 * math.pi / float(self.d0)) * (
            s_tot[:, :, 0:1] * self.ky_mic.float()[None, None, :]
            + s_tot[:, :, 1:2] * self.kx_mic.float()[None, None, :]
        )
        y_mic = raw_al.index_select(1, self.mic_idx)
        z_mic = (y_mic[:, None, :] * torch.polar(torch.ones_like(phi_q), phi_q)) * self.scale_mic[None, None, :]
        qz = torch.cat((_mm3(z_mic.real, q_re), _mm3(z_mic.imag, q_im)), dim=-1)

        if concurrent and qa.is_cuda:
            cross = (qa[:, :, None, :] * qz[:, None, :, :]).sum(dim=-1)
        else:
            cross = torch.bmm(qa, qz.transpose(1, 2))
        rem = (
            qz.square().sum(dim=-1)[:, None, :]
            + qa.square().sum(dim=-1)[:, :, None]
            - 2.0 * cross
        ).clamp_min(0.0)
        return (base_scores - rem).clamp_min(0.0)


__all__ = [
    "AnnularMicelleDeflator",
    "diagnose_micelle_spectrum",
]
