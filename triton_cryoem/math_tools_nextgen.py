"""Next-generation mathematical operators for cryo-EM single-particle reconstruction:

1. Operator I (`SupportNormal`, `compressed_score`):
   Support-aware minimal linear sufficient-statistic extraction (`D_L^2 -> D_s^2`, e.g.
   `1024^2 -> 320^2`, `10.24x` zero-additional-Fisher-loss array compression), exact
   `2 D_s x 2 D_s` (`640^2`) circulant-embedded normal operator `H = E_S^T C^T Sigma^-1 C E_S`,
   and Frobenius-optimal small-box Fourier diagonal + certified low-rank residual decomposition
   with an exact operator-norm error bound `||H - H_tilde||_op <= eps_F`.

2. Operator II (`EwaldOperator`, `ewald_points`, `half_project`, `half_multiplicity`, `pcg`):
   Single-volume Friedel-coupled curved Ewald-sphere forward operator `P_Ewald`, exact discrete
   real-inner-product adjoint `P_Ewald^dagger` operating strictly in rFFT half-space
   `C^{D x D x (D/2 + 1)}` (respecting `kx in {0, D/2}` multiplicities and Hermitian boundary
   involutions), Cauchy-Schwarz/Jensen Loewner diagonal majorizer `D_maj`, and zero-FFT-per-step
   half-space Preconditioned Conjugate Gradient (PCG) solver.

3. Operator III (`transport_modes`, `rigid_tangents`, `rigid_transport_tangents`, `gauge_project`,
   `spd2_inverse_logdet`, `spd3_inverse_logdet`, `marginal_gaussian`):
   Zero-mass conserved-density conformational transport `-div(rho_0 u)`, pseudoinverse `se(3)`
   Lie-algebra gauge projection (in both `L^2` object metric and whitened observation Fisher metric,
   handling degenerate symmetric molecules with `rank(T) < 6`), branchless `2x2` / `3x3` SPD `LDL^T`
   inverses & log-determinants, and cancellation-free Cholesky Gaussian conformational marginalization.

Requires only NumPy for portable CPU/reference execution and unit testing.
"""

from __future__ import annotations

from itertools import product
import numpy as np


# ---------------------------------------------------------------------------
# Operator I: Support-Aware Sufficient Statistics & Circulant Normal Operator
# ---------------------------------------------------------------------------

class SupportNormal:
    """Exact small-box normal operator `H = E_S^T C^T Sigma^-1 C E_S` for a real stationary
    delocalized CTF + colored Gaussian noise model (`y = C E_S x + n`, support `[0:n, 0:n]`).
    """

    def __init__(self, transfer: np.ndarray, noise_psd: np.ndarray, n: int) -> None:
        c = np.asarray(transfer, dtype=np.complex128)
        s = np.asarray(noise_psd, dtype=np.float64)
        L = c.shape[0]
        if c.shape != (L, L) or s.shape != (L, L) or not (1 <= n <= L):
            raise ValueError(f"Invalid shapes transfer={c.shape}, noise_psd={s.shape}, n={n}")
        if not np.isfinite(c).all() or not np.isfinite(s).all() or not np.all(s > 0):
            raise ValueError("transfer must be finite and noise_psd must be strictly positive finite")
        neg = (-np.arange(L)) % L
        if not np.allclose(c, c[np.ix_(neg, neg)].conj(), rtol=1e-12, atol=1e-12):
            raise ValueError("transfer must satisfy real-signal Hermitian symmetry c(-q) = conj(c(q))")
        if not np.allclose(s, s[np.ix_(neg, neg)], rtol=1e-12, atol=1e-12):
            raise ValueError("noise_psd must satisfy real-signal even symmetry s(-q) = s(q)")

        self.c = c
        self.s = s
        self.n = int(n)
        self.L = int(L)
        self.w = np.abs(c) ** 2 / s
        k = np.fft.ifft2(self.w).real

        d = np.arange(1 - n, n)
        a, b = np.meshgrid(d, d, indexing="ij")
        kd = k[a % L, b % L]

        emb = np.zeros((2 * n, 2 * n), dtype=np.float64)
        emb[a % (2 * n), b % (2 * n)] = kd
        self.emb_fft = np.fft.fft2(emb)

        count = (n - np.abs(a)) * (n - np.abs(b))
        circ = np.zeros((n, n), dtype=np.float64)
        np.add.at(circ, (a % n, b % n), count * kd / (n**2))
        self.diag = np.fft.fft2(circ).real
        self.residual_frob2 = float(np.sum(count * (kd - circ[a % n, b % n]) ** 2))

    def statistic(self, y: np.ndarray) -> np.ndarray:
        """Extract the minimal linear sufficient statistic `b = E_S^T C^T Sigma^-1 y` (`[n, n]`)."""
        if np.shape(y) != (self.L, self.L):
            raise ValueError(f"Expected image shape {(self.L, self.L)}, got {np.shape(y)}")
        z = np.fft.ifft2((self.c.conj() / self.s) * np.fft.fft2(y)).real
        return z[: self.n, : self.n].copy()

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Exact action `H x` via `(2n) x (2n)` circulant embedding (`O(n^2 log n)` independent of `L`)."""
        n = self.n
        if np.shape(x) != (n, n):
            raise ValueError(f"Expected small-box shape {(n, n)}, got {np.shape(x)}")
        p = np.zeros((2 * n, 2 * n), dtype=np.float64)
        p[:n, :n] = x
        return np.fft.ifft2(self.emb_fft * np.fft.fft2(p)).real[:n, :n].copy()

    def circulant(self, x: np.ndarray) -> np.ndarray:
        """Apply Frobenius-optimal `n x n` small-box circulant approximation `C_n x`."""
        return np.fft.ifft2(self.diag * np.fft.fft2(x)).real

    def low_rank(
        self,
        rank: int,
        seed: int = 0,
        power: int = 1,
        tol: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return `(diag, Uhat, lam, bound)` where `H_tilde = F_n^* (diag + Uhat diag(lam) Uhat^*) F_n`
        satisfies the exact-arithmetic operator-norm certificate `||H - H_tilde||_op <= bound`.
        """
        n = self.n
        N = n * n
        if not (0 <= rank <= N) or power < 0:
            raise ValueError(f"Invalid rank={rank} or power={power} for N={N}")

        def residual_apply(X: np.ndarray) -> np.ndarray:
            return np.column_stack(
                [
                    (self.apply(col.reshape(n, n)) - self.circulant(col.reshape(n, n))).ravel()
                    for col in X.T
                ]
            )

        if rank > 0:
            omega = np.random.default_rng(seed).normal(size=(N, rank))
            Q = np.linalg.qr(residual_apply(omega))[0]
            for _ in range(power):
                Q = np.linalg.qr(residual_apply(Q))[0]
            T = Q.T @ residual_apply(Q)
            T = 0.5 * (T + T.T)
            lam, V = np.linalg.eigh(T)
            Uhat = np.fft.fft2((Q @ V).reshape(n, n, rank), axes=(0, 1), norm="ortho")
            bound = float(np.sqrt(max(0.0, self.residual_frob2 - float(lam @ lam))))
        else:
            Uhat = np.empty((n, n, 0), dtype=np.complex128)
            lam = np.empty(0, dtype=np.float64)
            bound = float(np.sqrt(self.residual_frob2))

        if tol is not None and bound > tol:
            raise ValueError(f"Rank-{rank} bound {bound:.6e} exceeds requested tol={tol:.6e}")
        return self.diag, Uhat, lam, bound


def compressed_score(
    xhat: np.ndarray,
    bhat: np.ndarray,
    diag: np.ndarray,
    Uhat: np.ndarray,
    lam: np.ndarray,
) -> float:
    """Evaluate small-box Fourier quadratic likelihood `x^T H_tilde x - 2 x^T b` without `2n` FFTs."""
    coeff = np.einsum("ijr,ij->r", Uhat.conj(), xhat)
    return float(
        np.sum(diag * (np.abs(xhat) ** 2))
        + np.dot(lam, np.abs(coeff) ** 2)
        - 2.0 * np.vdot(xhat, bhat).real
    )


# ---------------------------------------------------------------------------
# Operator II: Single-Volume Friedel-Coupled Ewald Adjoint & Half-Space PCG
# ---------------------------------------------------------------------------

def half_project(h: np.ndarray) -> np.ndarray:
    """Orthogonally project an even cubic rFFT half-array onto real-volume boundary symmetries."""
    n = h.shape[0]
    out = np.array(h, copy=True)
    neg = (-np.arange(n)) % n
    for kx in (0, n // 2):
        plane = out[:, :, kx].copy()
        out[:, :, kx] = 0.5 * (plane + plane[np.ix_(neg, neg)].conj())
    return out


def half_multiplicity(n: int) -> np.ndarray:
    """Return rFFT Parseval multiplicity tensor `[1, 1, n//2 + 1]` (`1` on `kx=0, n//2`; `2` inside)."""
    m = np.full((1, 1, n // 2 + 1), 2.0, dtype=np.float64)
    m[..., 0] = 1.0
    m[..., -1] = 1.0
    return m


def half_stencil(n: int, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic trilinear Friedel-folded rFFT stencil; `points` are `(z, y, x)` in Fourier bins."""
    q = np.asarray(points, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise ValueError("Expected finite points array of shape (m, 3)")
    corners = np.array(list(product((0, 1), repeat=3)), dtype=np.int64)
    base = np.floor(q).astype(np.int64)
    frac = q - base
    ids = (base[:, None, :] + corners) % n
    weights = np.prod(np.where(corners, frac[:, None, :], 1.0 - frac[:, None, :]), axis=-1)
    flip = ids[..., 2] > (n // 2)
    ids = np.where(flip[..., None], (-ids) % n, ids)
    flat = np.ravel_multi_index(tuple(ids.transpose(2, 0, 1)), (n, n, n // 2 + 1))
    return flat, weights, flip


def half_gather(h: np.ndarray, stencil: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Gather complex trilinearly interpolated samples from a Friedel rFFT half-volume."""
    ids, t, flip = stencil
    z = h.ravel()[ids]
    return np.sum(t * np.where(flip, z.conj(), z), axis=1)


def half_scatter(
    z: np.ndarray,
    stencil: tuple[np.ndarray, np.ndarray, np.ndarray],
    n: int,
) -> np.ndarray:
    """Unweighted real-inner-product transpose of `half_gather` into rFFT half-space."""
    ids, t, flip = stencil
    values = np.where(flip, z[:, None].conj(), z[:, None])
    out = np.zeros((n, n, n // 2 + 1), dtype=np.complex128)
    np.add.at(out.ravel(), ids.ravel(), (t * values).ravel())
    return out


def ewald_points(kxy: np.ndarray, rotation: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute curved `+/-` Ewald-sphere 3D Fourier coordinates `(z, y, x)` in Fourier-bin units."""
    kxy = np.asarray(kxy, dtype=np.float64)
    r2 = np.sum(kxy * kxy, axis=1)
    if radius <= 0 or np.any(r2 >= radius * radius):
        raise ValueError("Require |kxy| < Ewald sphere radius")
    # Cancellation-free form of `radius - sqrt(radius^2 - r^2)`
    z = r2 / (radius + np.sqrt(radius * radius - r2))
    plus = np.column_stack((kxy, z)) @ rotation
    minus = np.column_stack((kxy, -z)) @ rotation
    return plus[:, ::-1], minus[:, ::-1]


class EwaldOperator:
    """Single-volume Friedel-coupled curved Ewald-sphere operator operating in rFFT half-space."""

    def __init__(
        self,
        n: int,
        qplus: np.ndarray,
        qminus: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
    ) -> None:
        if n < 2 or (n % 2) != 0:
            raise ValueError("EwaldOperator requires an even cubic grid size n")
        self.n = int(n)
        self.sp = half_stencil(n, qplus)
        self.sm = half_stencil(n, qminus)
        self.a = np.asarray(a, dtype=np.complex128)
        self.b = np.asarray(b, dtype=np.complex128)
        m = len(qplus)
        if len(qminus) != m or self.a.shape != (m,) or self.b.shape != (m,):
            raise ValueError("Sideband weights and Ewald sample coordinates must share length m")
        self.mult = half_multiplicity(n)

    def forward_half(self, h: np.ndarray) -> np.ndarray:
        """Evaluate `a * S_+ h + b * S_- h` directly from a valid rFFT half-volume `h`."""
        return self.a * half_gather(h, self.sp) + self.b * half_gather(h, self.sm)

    def forward(self, v: np.ndarray) -> np.ndarray:
        return self.forward_half(np.fft.rfftn(v, norm="ortho"))

    def adjoint_half(self, y: np.ndarray) -> np.ndarray:
        """Exact half-space metric adjoint `B[ m^-1 (S_+^*(conj(a)*y) + S_-^*(conj(b)*y)) ]`."""
        raw = half_scatter(self.a.conj() * y, self.sp, self.n) + half_scatter(
            self.b.conj() * y, self.sm, self.n
        )
        return half_project(raw / self.mult)

    def adjoint(self, y: np.ndarray) -> np.ndarray:
        return np.fft.irfftn(
            self.adjoint_half(y),
            s=(self.n, self.n, self.n),
            axes=(0, 1, 2),
            norm="ortho",
        )

    def data_majorizer(self, w: np.ndarray) -> np.ndarray:
        """Exact diagonal Loewner majorizer `D_0` satisfying `P^dagger diag(w) P <= T^-1 diag(D_0) T`."""
        w = np.asarray(w, dtype=np.float64)
        if w.shape != self.a.shape or np.any(w < 0) or not np.isfinite(w).all():
            raise ValueError("Precision vector w must be finite and nonnegative")
        d = np.zeros((self.n, self.n, self.n // 2 + 1), dtype=np.float64)
        for stencil, c in ((self.sp, self.a), (self.sm, self.b)):
            ids, t, _ = stencil
            np.add.at(d.ravel(), ids.ravel(), (2.0 * w[:, None] * (np.abs(c[:, None]) ** 2) * t).ravel())
        return half_project(d / self.mult).real


def fourier_diagonal(v: np.ndarray, d: np.ndarray | float) -> np.ndarray:
    """Apply real boundary-even rFFT diagonal multiplier `T^-1 diag(d) T v`."""
    return np.fft.irfftn(
        d * np.fft.rfftn(v, norm="ortho"),
        s=v.shape,
        axes=(0, 1, 2),
        norm="ortho",
    )


def pcg(
    matvec,
    b: np.ndarray,
    precondition,
    tol: float = 1e-10,
    maxiter: int = 500,
    inner=None,
) -> tuple[np.ndarray, int]:
    """Matrix-free Preconditioned Conjugate Gradient in a real Hilbert space (supports rFFT half-space)."""
    if inner is None:
        inner = lambda u, v: np.vdot(u, v).real
    norm = lambda u: np.sqrt(max(0.0, float(inner(u, u))))
    x = np.zeros_like(b)
    r = b.copy()
    scale = norm(b)
    if scale == 0.0:
        return x, 0
    z = precondition(r)
    p = z.copy()
    rz = float(inner(r, z))
    for iteration in range(1, maxiter + 1):
        ap = matvec(p)
        pap = float(inner(p, ap))
        if pap <= 0.0:
            raise ValueError("PCG encountered non-positive curvature (operator must be SPD)")
        alpha = rz / pap
        x = x + alpha * p
        r = r - alpha * ap
        if norm(r) <= tol * scale:
            return x, iteration
        z = precondition(r)
        new_rz = float(inner(r, z))
        p = z + (new_rz / rz) * p
        rz = new_rz
    raise RuntimeError(f"PCG did not reach tol={tol} within maxiter={maxiter}")


# ---------------------------------------------------------------------------
# Operator III: se(3)-Gauge-Orthogonal Conserved Transport & Marginalization
# ---------------------------------------------------------------------------

def transport_modes(
    rho: np.ndarray,
    velocity: np.ndarray,
    spacing: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Periodic spectral conserved-density deformation `-div(rho * u)`; `velocity` is `(r, 3, nx, ny, nz)`."""
    rho = np.asarray(rho, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    if rho.ndim != 3 or velocity.shape[1:] != (3,) + rho.shape:
        raise ValueError("Incompatible rho and velocity shapes")
    spacing_vec = np.broadcast_to(spacing, (3,))
    flux = np.fft.fftn(rho[None, None] * velocity, axes=(-3, -2, -1))
    div = np.zeros_like(flux[:, 0])
    for axis, n in enumerate(rho.shape):
        k = np.fft.fftfreq(n, d=float(spacing_vec[axis]))
        if n % 2 == 0:
            k[n // 2] = 0.0
        shape = [1, 1, 1]
        shape[axis] = n
        div = div + (2j * np.pi * k.reshape(shape)) * flux[:, axis]
    return -np.fft.ifftn(div, axes=(-3, -2, -1)).real


def rigid_tangents(coords: np.ndarray, grad: np.ndarray) -> np.ndarray:
    """Analytic `se(3)` rigid-body density tangents (`N x 6`: 3 translations followed by 3 rotations)."""
    rot = -np.cross(coords, grad, axisa=0, axisb=0, axisc=0)
    return np.concatenate((-grad, rot), axis=0).reshape(6, -1).T


def rigid_transport_tangents(
    rho: np.ndarray,
    spacing: float | np.ndarray = 1.0,
    *,
    method: str = "rfft",
) -> tuple[np.ndarray, np.ndarray]:
    """Discrete conserved-transport `se(3)` tangents and velocity fields.

    ``method="rfft"`` shares the four independent scalar flux transforms.
    Both paths evaluate the periodic derivative in float64, zeroing each
    even axis's own Nyquist bin (including the two uncompressed axes).
    """
    rho = np.asarray(rho, dtype=np.float64)
    if rho.ndim != 3:
        raise ValueError("rho must be three-dimensional")
    spacing_vec = np.broadcast_to(spacing, (3,))
    x, y, z = np.meshgrid(
        *[(np.arange(n) - 0.5 * (n - 1)) * float(h) for n, h in zip(rho.shape, spacing_vec)],
        indexing="ij", sparse=(method == "rfft"),
    )
    velocity = np.zeros((6, 3) + rho.shape, dtype=np.float64)
    for i in range(3):
        velocity[i, i] = 1.0
    velocity[3, 1], velocity[3, 2] = -z, y
    velocity[4, 0], velocity[4, 2] = z, -x
    velocity[5, 0], velocity[5, 1] = -y, x
    if method == "full":
        tau = transport_modes(rho, velocity, spacing_vec).reshape(6, -1).T
    elif method == "rfft":
        axes = (1, 2, 3)
        flux = np.stack((rho, rho*x, rho*y, rho*z))
        r, rx, ry, rz = np.fft.rfftn(flux, axes=axes)
        del flux
        deriv = []
        for axis, (n, h) in enumerate(zip(rho.shape, spacing_vec)):
            freq = np.fft.rfftfreq if axis == 2 else np.fft.fftfreq
            k = freq(n, d=float(h))
            if n % 2 == 0:
                k[n // 2] = 0.
            shape = [1, 1, 1]
            shape[axis] = -1
            deriv.append((2j*np.pi*k).reshape(shape))
        dx, dy, dz = deriv
        modes = np.stack((-dx*r, -dy*r, -dz*r,
                          dy*rz - dz*ry, dz*rx - dx*rz, dx*ry - dy*rx))
        tau = np.fft.irfftn(modes, s=rho.shape, axes=axes).reshape(6, -1).T
    else:
        raise ValueError("method must be 'full' or 'rfft'")
    return tau, velocity


def gauge_project(
    psi: np.ndarray,
    tau: np.ndarray,
    design: np.ndarray | None = None,
    rcond: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Pseudoinverse `se(3)` gauge projection `(I - Pi_se3) psi` (in `L^2` or whitened `design` metric)."""
    t, p = (tau, psi) if design is None else (design @ tau, design @ psi)
    coeff = np.linalg.pinv(t, rcond=rcond) @ p
    return psi - tau @ coeff, coeff


def spd2_inverse_logdet(g: np.ndarray) -> tuple[np.ndarray, float]:
    """Branchless scalar `2x2` SPD `LDL^T` inverse and `log det(g)`."""
    a, b, d = float(g[0, 0]), float(g[0, 1]), float(g[1, 1])
    ell = b / a
    p = d - b * ell
    inv = np.array(
        [
            [1.0 / a + (ell * ell) / p, -ell / p],
            [-ell / p, 1.0 / p],
        ],
        dtype=np.float64,
    )
    return inv, float(np.log(a) + np.log(p))


def spd3_inverse_logdet(g: np.ndarray) -> tuple[np.ndarray, float]:
    """Branchless scalar `3x3` SPD `LDL^T` inverse and `log det(g)`."""
    a, b, c = float(g[0, 0]), float(g[0, 1]), float(g[0, 2])
    d, e, f = float(g[1, 1]), float(g[1, 2]), float(g[2, 2])
    l10, l20 = b / a, c / a
    p1 = d - b * l10
    l21 = (e - c * l10) / p1
    p2 = f - c * l20 - p1 * l21 * l21
    u = l10 * l21 - l20
    inv = np.array(
        [
            [1.0 / a + (l10 * l10) / p1 + (u * u) / p2, -l10 / p1 - (u * l21) / p2, u / p2],
            [-l10 / p1 - (u * l21) / p2, 1.0 / p1 + (l21 * l21) / p2, -l21 / p2],
            [u / p2, -l21 / p2, 1.0 / p2],
        ],
        dtype=np.float64,
    )
    return inv, float(np.log(a) + np.log(p1) + np.log(p2))


def marginal_gaussian(
    e: np.ndarray,
    B: np.ndarray,
    Sigma: np.ndarray,
    Lambda: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact normalized `-2 log p(e)`, posterior conformational mean, and posterior covariance."""
    ls = np.linalg.cholesky(Sigma)
    la = np.linalg.cholesky(Lambda)
    ew = np.linalg.solve(ls, e)
    C = np.linalg.solve(ls, B) @ la
    Q = np.eye(B.shape[1], dtype=np.float64) + C.T @ C
    lq = np.linalg.cholesky(Q)

    def solve_q(z: np.ndarray) -> np.ndarray:
        return np.linalg.solve(lq.T, np.linalg.solve(lq, z))

    z = solve_q(C.T @ ew)
    residual = ew - C @ z
    score = float(residual @ residual + z @ z)
    score += float(2.0 * np.log(np.diag(ls)).sum())
    score += float(2.0 * np.log(np.diag(lq)).sum())
    score += float(e.size * np.log(2.0 * np.pi))
    return score, la @ z, la @ solve_q(la.T)


__all__ = [
    "SupportNormal",
    "compressed_score",
    "half_project",
    "half_multiplicity",
    "half_stencil",
    "half_gather",
    "half_scatter",
    "ewald_points",
    "EwaldOperator",
    "fourier_diagonal",
    "pcg",
    "transport_modes",
    "rigid_tangents",
    "rigid_transport_tangents",
    "gauge_project",
    "spd2_inverse_logdet",
    "spd3_inverse_logdet",
    "marginal_gaussian",
]
