"""General-purpose operator-algebraic tools for non-uniform Fourier inverse problems
(`TritonCryoEM v0.2.0`):

1. `AnnularProjector` & `build_annular_nuisance_projector`:
   Real-Hermitian orthogonal nuisance-subspace deflation `Pi = I - Q Q^T` on discrete
   2D Fourier annuli (preserving Friedel parity via even real modes `{1, kx^2-ky^2, 2 kx ky}`
   and odd imaginary dipole tangent modes `{i kx, i ky}` for centered/slightly-offset
   disordered detergent micelles, nanodiscs, or solvent halos).
2. `FiberTables`, `build_fiber_tables`, & `score_defocus_fiber_rank23`:
   Exact pointwise Rank-(2, 3) trigonometric separation of 2D astigmatic CTF + defocus
   offset `delta_df` combined with translation characters `exp(-2pi i k . delta_s)`,
   requiring zero trigonometric evaluations inside candidate scoring loops.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class AnnularProjector:
    scale: np.ndarray
    blocks: tuple
    ranks: tuple
    fixed: np.ndarray

    def _scaled(self, residual: np.ndarray) -> np.ndarray:
        residual = np.asarray(residual)
        if residual.shape[-1] != self.scale.size:
            raise ValueError("Residual frequency axis mismatch")
        if np.any(residual[..., self.fixed].imag != 0):
            raise ValueError("Self-conjugate coefficients must be real")
        return residual * self.scale

    def removed_energy(self, residual: np.ndarray) -> np.ndarray:
        """Squared norm `||Q^T L r||^2` of the whitened nuisance component."""
        z = self._scaled(residual)
        out = np.zeros(z.shape[:-1], dtype=np.float64)
        for ids, q in self.blocks:
            if q.shape[1] == 0:
                continue
            local = z[..., ids]
            real = np.concatenate((local.real, local.imag), axis=-1)
            coeff = real @ q
            out += np.sum(coeff * coeff, axis=-1)
        return out

    def whiten(self, residual: np.ndarray) -> np.ndarray:
        """Apply `Pi W^(1/2) r` in real-Hermitian coordinates."""
        z = np.array(self._scaled(residual), dtype=np.complex128, copy=True)
        for ids, q in self.blocks:
            if q.shape[1] == 0:
                continue
            local = z[..., ids]
            real = np.concatenate((local.real, local.imag), axis=-1)
            real -= (real @ q) @ q.T
            size = ids.size
            z[..., ids] = real[..., :size] + 1j * real[..., size:]
        return z

    def deflate_observations(self, y_obs: np.ndarray) -> np.ndarray:
        """Return `W^(-1/2) Pi W^(1/2) y_obs` (nuisance-removed unwhitened spectrum)."""
        z = self.whiten(y_obs)
        return z / np.maximum(self.scale, 1e-30)


def build_annular_nuisance_projector(
    kxy: np.ndarray,
    annulus: np.ndarray,
    precision: np.ndarray,
    *,
    basis: np.ndarray | None = None,
    ctf: np.ndarray | None = None,
    radial: np.ndarray | None = None,
    active_annuli: set[int] | None = None,
    self_conjugate: np.ndarray | None = None,
    rtol: float = 1e-12,
) -> AnnularProjector:
    """Build Friedel-preserving real-linear orthogonal projector `Pi = I - Q Q^T` per annulus.

    For `basis=None`, columns are pre-screened against `max(1e-30, rtol * ||sqrt(precision) *
    max_r |radial| ||_2)` (scale-invariant above `1e-30`) prior to SVD truncation. For a custom
    `basis`, columns are pre-screened against `max(1e-30, rtol * max(norms), 1e-15 *
    ||sqrt(precision)||_2)` (precision-scale-invariant for unit-scale basis noise).

    Note: Pass `active_annuli` to restrict deflation strictly to low-frequency micelle shells
    (e.g. `d in [16 A, 45 A]`, where `2*pi*|Delta s|/d < 1` so the first-order tangent model holds
    without removing high-resolution transmembrane helix degrees of freedom!).
    """
    k = np.asarray(kxy, dtype=np.float64)
    labels = np.asarray(annulus)
    d = np.asarray(precision, dtype=np.float64)
    if k.ndim != 2 or k.shape[1] != 2 or len(k) == 0:
        raise ValueError("kxy must have shape [K, 2], K > 0")
    size = len(k)
    if labels.shape != (size,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("annulus must be integer labels [K]")
    if d.shape != (size,) or np.any(d <= 0) or not np.isfinite(d).all():
        raise ValueError("precision must be finite positive [K]")
    if not np.isfinite(k).all() or not 0 <= rtol < 1:
        raise ValueError("Invalid coordinates or rank tolerance")

    fixed = np.all(k == 0, axis=1) if self_conjugate is None else np.asarray(self_conjugate, dtype=bool)
    if fixed.shape != (size,):
        raise ValueError("self_conjugate must have shape [K]")

    radial_ref = None
    if basis is None:
        c = np.ones(size, dtype=np.float64) if ctf is None else np.asarray(ctf, dtype=np.float64)
        radial_arr = np.ones((size, 1), dtype=np.float64) if radial is None else np.asarray(radial, dtype=np.float64)
        if c.shape != (size,) or radial_arr.ndim != 2 or radial_arr.shape[0] != size:
            raise ValueError("ctf [K] and radial [K, R] required")
        x, y = k.T
        rmax = np.maximum(np.hypot(x, y), 1.0)
        xn, yn = x / rmax, y / rmax
        # Friedel-respecting modes: even modes purely real, odd dipole tangent modes purely imaginary!
        modes = np.stack((np.ones(size), 1j * xn, 1j * yn, xn * xn - yn * yn, 2.0 * xn * yn), axis=1)
        if np.any(fixed):
            modes[fixed, 1:3] = 0.0
        basis = (c[:, None, None] * modes[:, :, None] * radial_arr[:, None, :]).reshape(size, -1)
        radial_ref = np.max(np.abs(radial_arr), axis=1)

    u = np.asarray(basis, dtype=np.complex128)
    if u.ndim != 2 or u.shape[0] != size or not np.isfinite(u).all():
        raise ValueError("basis must be finite [K, p]")
    if np.any(u[fixed].imag != 0):
        raise ValueError("Self-conjugate bins require real basis values")

    scale = np.sqrt(d)
    blocks, ranks = [], []
    for label in np.unique(labels):
        lbl_int = int(label)
        ids = np.flatnonzero(labels == label)
        if active_annuli is not None and lbl_int not in active_annuli:
            continue
        a = scale[ids, None] * u[ids]
        a = np.concatenate((a.real, a.imag), axis=0)
        norms = np.linalg.norm(a, axis=0)
        if radial_ref is not None:
            ref_scale = float(np.linalg.norm(scale[ids] * radial_ref[ids]))
            col_thresh = max(1e-30, rtol * ref_scale)
        else:
            max_norm = float(np.max(norms)) if norms.size else 0.0
            scale_norm = float(np.linalg.norm(scale[ids]))
            col_thresh = max(1e-30, rtol * max_norm, 1e-15 * scale_norm)
        keep_cols = norms > col_thresh
        a = a[:, keep_cols] / norms[keep_cols]
        if a.shape[1] == 0:
            q = np.empty((2 * len(ids), 0), dtype=np.float64)
        else:
            left, values, _ = np.linalg.svd(a, full_matrices=False)
            rank = int(np.sum(values > rtol * values[0]))
            q = left[:, :rank]
        blocks.append((ids, q))
        ranks.append((lbl_int, q.shape[1]))
    return AnnularProjector(scale, tuple(blocks), tuple(ranks), fixed)


@dataclass
class FiberTables:
    c: np.ndarray
    s: np.ndarray
    c2: np.ndarray
    s2: np.ndarray
    shift: np.ndarray


def build_fiber_tables(kxy: np.ndarray, shifts: np.ndarray, gamma: np.ndarray, delta: np.ndarray) -> FiberTables:
    """Precompute particle- and rotation-independent Rank-(2, 3) defocus & shift character tables."""
    k = np.asarray(kxy, dtype=np.float64)
    q = np.asarray(shifts, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    df = np.asarray(delta, dtype=np.float64)
    if k.ndim != 2 or k.shape[1] != 2 or q.ndim != 2 or q.shape[1] != 2 or g.shape != (len(k),) or df.ndim != 1:
        raise ValueError("Expected kxy[K,2], shifts[Q,2], gamma[K], delta[M]")
    if not (len(k) and len(q) and len(df)):
        raise ValueError("Empty frequency or candidate grid")
    if not all(np.isfinite(x).all() for x in (k, q, g, df)):
        raise ValueError("Finite tables required")
    phase = df[:, None] * g[None, :]
    c, s = np.cos(phase), np.sin(phase)
    return FiberTables(c, s, c * c - s * s, 2.0 * c * s, np.exp(-2j * np.pi * (q @ k.T)))


def score_defocus_fiber_rank23(
    y: np.ndarray,
    slices: np.ndarray,
    ctf_c: np.ndarray,
    ctf_s: np.ndarray,
    precision: np.ndarray,
    tables: FiberTables,
    *,
    projectors: list[AnnularProjector] | None = None,
    log_prior_df: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate exact `[N, J, Q, M]` joint `(rotation, shift, defocus)` residuals via Rank-(2,3) contractions."""
    y = np.asarray(y, dtype=np.complex128)
    slices = np.asarray(slices, dtype=np.complex128)
    a = np.asarray(ctf_c, dtype=np.float64)
    b = np.asarray(ctf_s, dtype=np.float64)
    if y.ndim != 2 or slices.ndim != 3:
        raise ValueError("Expected y[N,K] and slices[N,J,K]")
    n, size = y.shape
    if slices.shape[0] != n or slices.shape[2] != size:
        raise ValueError("Slice shape mismatch")
    if a.shape != y.shape or b.shape != y.shape:
        raise ValueError("CTF coefficient shape mismatch")
    d = np.broadcast_to(np.asarray(precision, dtype=np.float64), y.shape)
    if np.any(d <= 0) or not all(np.isfinite(x).all() for x in (y, slices, a, b, d)):
        raise ValueError("Finite data and positive precision required")
    c, s, c2, s2, shift = tables.c, tables.s, tables.c2, tables.s2, tables.shift
    if (
        c.ndim != 2
        or c.shape[1] != size
        or s.shape != c.shape
        or c2.shape != c.shape
        or s2.shape != c.shape
        or shift.ndim != 2
        or shift.shape[1] != size
    ):
        raise ValueError("Fiber table shape mismatch")
    if projectors is not None:
        if len(projectors) != n:
            raise ValueError("One projector per particle required")
        for i, p in enumerate(projectors):
            if not np.allclose(p.scale, np.sqrt(d[i]), rtol=1e-13, atol=0):
                raise ValueError("Projector/scorer precision mismatch")

    out = np.empty((n, slices.shape[1], len(shift), len(c)), dtype=np.float64)
    for i in range(n):
        d0 = (a[i] * a[i] + b[i] * b[i]) / 2.0
        dc = (a[i] * a[i] - b[i] * b[i]) / 2.0
        ds = a[i] * b[i]
        obs = np.sum(d[i] * (np.abs(y[i]) ** 2))
        ctf = a[i][None, :] * c + b[i][None, :] * s
        for j, sl in enumerate(slices[i]):
            power = d[i] * (np.abs(sl) ** 2)
            quadratic = np.sum(power * d0) + c2 @ (power * dc) + s2 @ (power * ds)
            cross = np.real(shift * (np.conj(y[i]) * sl)[None, :])
            linear = ((cross * (d[i] * a[i])) @ c.T) + ((cross * (d[i] * b[i])) @ s.T)
            score = obs + quadratic[None, :] - 2.0 * linear
            if projectors is not None:
                for q_idx in range(len(shift)):
                    residual = y[i][None, :] - ctf * (shift[q_idx] * sl)[None, :]
                    score[q_idx] -= projectors[i].removed_energy(residual)
            out[i, j] = score

    if log_prior_df is None:
        return out, None
    prior = np.asarray(log_prior_df, dtype=np.float64)
    if prior.shape != (len(c),) or not np.isfinite(prior).all():
        raise ValueError("Use finite log defocus weights [M]")
    ell = -0.5 * out + prior
    top = np.max(ell, axis=-1, keepdims=True)
    marginal = top[..., 0] + np.log(np.exp(ell - top).sum(axis=-1))
    return out, marginal
