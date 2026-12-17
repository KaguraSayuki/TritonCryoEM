"""Point-group symmetry generators, exact cubic-lattice adjoint collapse, quotient
fundamental-domain folding, and cross-half symmetry proposal for TritonCryoEM v0.2.0.

Supports all 133 canonical RELION point-group settings (`C1..C64`, `D1..D64`, `T`,
`T_cubic`, `O`, `I`/`I1`/`I2`) verified against RELION `src/symmetries.cpp`, plus
orthogonal frame-change matrices (`U_T`, `U_C3`) mapping `T`, `C3`, and `D3` into
exact integer cubic signed-permutation subgroups of `O = SO(3, Z)`.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations, product
import math
import re

import numpy as np
import torch


# Orthogonal frame change mapping cubic body-diagonal (1,1,1)/sqrt(3) -> Cartesian Z (0,0,1),
# conjugating `T_cubic` -> canonical RELION `T` (`T_RELION = U_T @ T_cubic @ U_T.T`),
# and `C3_cubic` / `D3_cubic` -> canonical RELION `C3` / `D3`!
U_T = np.array(
    [
        [0.0, -1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)],
        [np.sqrt(2.0 / 3.0), -1.0 / np.sqrt(6.0), -1.0 / np.sqrt(6.0)],
        [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
    ],
    dtype=np.float64,
)

# Frame change mapping `D3` secondary 2-fold `(0, -1/sqrt(2), 1/sqrt(2))` -> Cartesian X `(1, 0, 0)`
# so `U_D3 @ D3_cubic @ U_D3.T == D3_RELION` (`diag(1, -1, -1)` secondary 2-fold along X)!
U_D3 = np.array(
    [
        [0.0, -1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)],
        [-np.sqrt(2.0 / 3.0), 1.0 / np.sqrt(6.0), 1.0 / np.sqrt(6.0)],
        [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
    ],
    dtype=np.float64,
)
# Fix sign of row 1 so det(U_D3) == +1 (`row0 x row1 == row2`)
U_D3[1] *= -1.0


def _snap(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=np.float64, copy=True)
    for v in (-1.0, 0.0, 1.0):
        a[np.abs(a - v) < 2e-14] = v
    return a


def _closure(gens: list[np.ndarray], order: int) -> np.ndarray:
    out = [np.eye(3, dtype=np.float64)]
    i = 0
    while i < len(out):
        for h in gens:
            a = _snap(h @ out[i])
            if all(np.max(np.abs(a - b)) > 2e-12 for b in out):
                out.append(a)
                if len(out) > order:
                    raise ValueError("Non-closing point-group generators")
        i += 1
    if len(out) != order:
        raise ValueError(f"Expected group order {order}, got {len(out)}")
    return np.stack(out)


def _cubic(tetra: bool = False) -> np.ndarray:
    out = []
    for p in permutations(range(3)):
        P = np.eye(3, dtype=np.float64)[list(p)]
        if tetra and np.linalg.det(P) < 0:
            continue
        for s in product((-1.0, 1.0), repeat=3):
            g = np.diag(s) @ P
            if np.linalg.det(g) > 0:
                out.append(g)
    out.sort(key=lambda g: (not np.array_equal(g, np.eye(3)), tuple(g.ravel())))
    return np.stack(out)


def validate_group64(G: np.ndarray, order: int | None = None, atol: float = 1e-12) -> None:
    G = np.asarray(G, dtype=np.float64)
    if G.ndim != 3 or G.shape[1:] != (3, 3) or not len(G):
        raise ValueError("Expected nonempty [order, 3, 3]")
    if order is not None and len(G) != order:
        raise ValueError(f"Wrong group order: expected {order}, got {len(G)}")
    if not np.allclose(G @ G.transpose(0, 2, 1), np.eye(3), atol=atol, rtol=0):
        raise ValueError("Group matrices are not orthogonal")
    if not np.allclose(np.linalg.det(G), 1.0, atol=atol, rtol=0):
        raise ValueError("Group matrices are not proper rotations (det != +1)")

    d = np.max(np.abs(G[:, None] - G[None]), axis=(-1, -2))
    np.fill_diagonal(d, np.inf)
    if d.min() <= atol:
        raise ValueError("Duplicate group operators")
    if np.min(np.max(np.abs(G - np.eye(3)), axis=(-1, -2))) > atol:
        raise ValueError("Missing identity operator")
    for a in G:
        d = np.max(np.abs((a @ G)[:, None] - G[None]), axis=(-1, -2))
        if d.min(axis=1).max() > atol:
            raise ValueError("Group is not closed under multiplication")


@lru_cache(None)
def point_group64(sym_name: str) -> np.ndarray:
    """Return canonical float64 `[|G|, 3, 3]` proper rotation matrices matching RELION."""
    name = sym_name.strip().upper()
    match = re.fullmatch(r"([CD])([1-9][0-9]*)", name)
    if match:
        family, n = match[1], int(match[2])
        if not 1 <= n <= 64:
            raise ValueError("Cyclic/Dihedral order must be in 1..64")
        t = 2.0 * np.pi * np.arange(n) / n
        G = np.zeros((n, 3, 3), dtype=np.float64)
        G[:, 0, 0] = G[:, 1, 1] = np.cos(t)
        G[:, 0, 1], G[:, 1, 0], G[:, 2, 2] = -np.sin(t), np.sin(t), 1.0
        G = _snap(G)
        if family == "D":
            G = np.concatenate((G, G @ np.diag([1.0, -1.0, -1.0])))
    elif name in ("O", "T_CUBIC", "T"):
        G = _cubic(tetra=name != "O")
        if name == "T":
            G = _snap(U_T @ G @ U_T.T)
    elif name in ("I", "I1", "I2"):
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        a, b, c = phi / 2.0, 0.5, (phi - 1.0) / 2.0
        if name == "I1":
            gens = [
                np.diag([1.0, -1.0, -1.0]),
                np.array([[a, b, -c], [-b, c, -a], [-c, a, b]]),
                np.array([[a, b, c], [b, -c, -a], [-c, a, -b]]),
            ]
        else:  # RELION `I` aliases `I2` (222 setting)
            gens = [
                np.diag([-1.0, -1.0, 1.0]),
                np.array([[b, -a, c], [a, c, -b], [c, b, a]]),
                np.array([[-b, -a, c], [a, -c, b], [-c, b, a]]),
            ]
        G = _closure(gens, 60)
    else:
        raise ValueError(f"Unsupported symmetry group {sym_name!r}")

    validate_group64(G)
    G.setflags(write=False)
    return G


def build_point_group(
    sym_name: str,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Use torch.float32 or torch.float64")
    return torch.tensor(point_group64(sym_name), device=device, dtype=dtype).contiguous()


def is_exact_cubic_lattice_group(G: torch.Tensor) -> bool:
    """True iff `G subset SO(3, Z) = O` (`{C1, C2, C4, D1, D2, D4, T_cubic, O}`)."""
    a = G.detach().cpu().double().numpy()
    if not np.isfinite(a).all() or not np.array_equal(a, np.rint(a)):
        return False
    try:
        validate_group64(a, atol=0.0)
    except ValueError:
        return False
    return True


def cubic_conjugacy_frame(sym_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """If `sym_name` is orthogonally conjugate to a cubic signed-permutation subgroup `H <= O`,
    return `(U_64, H_64)` satisfying `G_RELION = U @ H @ U.T` (`R_cubic = U.T @ R_RELION`)."""
    name = sym_name.strip().upper()
    G_raw = point_group64(name)
    if np.array_equal(G_raw, np.rint(G_raw)):
        return np.eye(3, dtype=np.float64), G_raw
    if name == "T":
        return U_T.copy(), point_group64("T_CUBIC")
    if name in ("C3", "D3"):
        H = _snap(U_D3.T @ G_raw @ U_D3)
        if np.array_equal(H, np.rint(H)):
            validate_group64(H, atol=0.0)
            return U_D3.copy(), H
    return None


def _box(V: torch.Tensor) -> int:
    if V.ndim != 3:
        raise ValueError("Expected [D, D, D//2 + 1]")
    D = V.shape[0]
    if D < 4 or D % 2 or V.shape != (D, D, D // 2 + 1):
        raise ValueError("An even cubic rfft grid is required")
    if not (V.is_floating_point() or V.is_complex()):
        raise ValueError("Expected floating or complex tensor")
    return D


def _grid_chunks(D: int, device: torch.device, chunk: int):
    H = D // 2 + 1
    for start in range(0, D * D * H, chunk):
        i = torch.arange(start, min(start + chunk, D * D * H), device=device)
        x, y, z = i % H, (i // H) % D, i // (D * H)
        y = torch.where(y < D // 2, y, y - D)
        z = torch.where(z < D // 2, z, z - D)
        yield start, torch.stack((x, y, z), dim=-1)


def _read_integer(V: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Full periodic Hermitian extension read, including Nyquist aliases."""
    D = V.shape[0]
    p = p.long().remainder(D)
    x, y, z = p.unbind(-1)
    flip = x > D // 2
    x = torch.where(flip, D - x, x)
    y = torch.where(flip, -y, y).remainder(D)
    z = torch.where(flip, -z, z).remainder(D)
    v = V[z, y, x]
    return torch.where(flip, v.conj(), v) if v.is_complex() else v


def _sample(V: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    b = torch.floor(q).long()
    t = q - b
    out = torch.zeros(q.shape[0], dtype=V.dtype, device=V.device)
    for e in product((0, 1), repeat=3):
        step = torch.tensor(e, device=q.device)
        w = torch.where(step.bool(), t, 1.0 - t).prod(dim=-1)
        out = out + w * _read_integer(V, b + step)
    return out


def _hermitian_boundary(V: torch.Tensor) -> torch.Tensor:
    D = V.shape[0]
    j = (-torch.arange(D, device=V.device)).remainder(D)
    for c in (0, D // 2):
        plane = V[:, :, c]
        partner = plane[j[:, None], j[None, :]]
        if V.is_complex():
            partner = partner.conj()
        V[:, :, c] = (plane + partner) * 0.5
    return V


@torch.no_grad()
def symmetrize_halfspace_cubic_exact(
    num64: torch.Tensor,
    den64: torch.Tensor,
    G: torch.Tensor,
    *,
    average: bool = False,
    chunk: int = 262144,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interpolation-free exact cubic signed-permutation group sum/average on Hermitian half-space."""
    D = _box(num64)
    if den64.shape != num64.shape or den64.device != num64.device:
        raise ValueError("Mismatched sufficient statistics")
    if num64.dtype != torch.complex128 or den64.dtype != torch.float64:
        raise ValueError("Requires complex128 numerator and float64 denominator")
    if not is_exact_cubic_lattice_group(G):
        raise ValueError("Group is not an exact integer cubic lattice group")

    actions = []
    for s in G.detach().cpu().numpy().astype(np.int64):
        perm = np.abs(s).argmax(axis=0)
        sign = torch.tensor(s[perm, np.arange(3)], device=num64.device)
        actions.append((perm.tolist(), sign))

    # rfftn can return a strided spectrum. Chunk indices use contiguous z,y,x.
    N = torch.empty_like(num64, memory_format=torch.contiguous_format)
    W = torch.empty_like(den64, memory_format=torch.contiguous_format)
    for start, q in _grid_chunks(D, num64.device, chunk):
        n = torch.zeros(len(q), device=q.device, dtype=num64.dtype)
        w = torch.zeros(len(q), device=q.device, dtype=den64.dtype)
        for perm, sign in actions:
            p = q[:, perm] * sign  # row q @ s = (s.T @ q).T
            n += _read_integer(num64, p)
            w += _read_integer(den64, p)
        if average:
            n, w = n / len(G), w / len(G)
        N.view(-1)[start : start + len(q)] = n
        W.view(-1)[start : start + len(q)] = w
    return N, W


symmetrize_cubic_halfspace_exact = symmetrize_halfspace_cubic_exact


@torch.no_grad()
def symmetrize_volume_fourier(
    V_half: torch.Tensor,
    G: torch.Tensor,
    *,
    average: bool = True,
    r_cut: float | None = None,
    chunk: int = 65536,
) -> torch.Tensor:
    """Off-lattice trilinear group sum/average on `|q| <= r_cut <= D/2 - 2`."""
    D = _box(V_half)
    r = D / 2 - 2 if r_cut is None else float(r_cut)
    if not 0 <= r <= D / 2 - 2:
        raise ValueError("Require 0 <= r_cut <= D/2 - 2")
    dt = torch.float64 if V_half.dtype in (torch.float64, torch.complex128) else torch.float32
    group = G.to(device=V_half.device, dtype=dt)
    out = torch.zeros_like(V_half, memory_format=torch.contiguous_format)
    for start, q in _grid_chunks(D, V_half.device, chunk):
        q = q.to(dt)
        keep = q.square().sum(-1) <= r * r
        values = torch.zeros(len(q), device=q.device, dtype=V_half.dtype)
        for s in group:
            values[keep] += _sample(V_half, q[keep] @ s)
        if average:
            values /= len(group)
        out.view(-1)[start : start + len(q)] = values
    return _hermitian_boundary(out)


@torch.no_grad()
def fold_poses_to_asymmetric_unit(
    R: torch.Tensor,
    G: torch.Tensor,
    R_anchor: torch.Tensor | None = None,
    *,
    tie_tol: float | None = None,
) -> torch.Tensor:
    """Canonical left-coset representative `g @ R` closest to `R_anchor` (coset-invariant tie break)."""
    shape = R.shape
    if shape[-2:] != (3, 3):
        raise ValueError("Expected [..., 3, 3]")
    dtype, device = R.dtype, R.device
    if device.type == "mps":
        # Keep a reproducible FP64 tie break for equivalent orientations.
        anchor_cpu = None if R_anchor is None else R_anchor.cpu()
        return fold_poses_to_asymmetric_unit(R.cpu(), G.cpu(), anchor_cpu, tie_tol=tie_tol).to(device)
    tol = (2e-12 if dtype == torch.float64 else 2e-6) if tie_tol is None else tie_tol
    if tol <= 0:
        raise ValueError("tie_tol must be positive")
    anchor = (
        torch.eye(3, device=device, dtype=torch.float64)
        if R_anchor is None
        else R_anchor.to(device=device, dtype=torch.float64)
    )
    rr = R.reshape(-1, 3, 3).double()
    gg = G.to(device=device, dtype=torch.float64)
    result = []
    for rows in rr.split(4096):
        c = gg[None] @ rows[:, None]
        score = (c * anchor).sum((-1, -2))
        live = score >= score.max(1, keepdim=True).values - tol
        key = torch.round(c.flatten(-2) / tol)
        for j in range(9):
            v = key[:, :, j]
            best = torch.where(live, v, torch.inf).min(1, keepdim=True).values
            live = live & (v == best)
        ix = live.long().argmax(1)
        result.append(c[torch.arange(len(rows), device=device), ix])
    if not result:
        return R.clone()
    return torch.cat(result).to(dtype).reshape(shape)


def filter_so3_fundamental_domain(
    R_candidates: torch.Tensor,
    G: torch.Tensor,
    R_anchor: torch.Tensor | None = None,
    atol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    folded = fold_poses_to_asymmetric_unit(R_candidates, G, R_anchor)
    keep = (folded - R_candidates).square().sum((-1, -2)) <= atol * atol
    return R_candidates[keep], keep


def local_quotient_voronoi_mask(
    R_n: torch.Tensor, Q_cone: torch.Tensor, G: torch.Tensor, atol: float = 1e-6
) -> torch.Tensor:
    P = R_n @ Q_cone
    folded = fold_poses_to_asymmetric_unit(P, G, R_n)
    return (P - folded).square().sum((-1, -2)) <= atol * atol


@torch.no_grad()
def deduplicate_local_cone_under_symmetry(
    R_n: torch.Tensor,
    Q_cone: torch.Tensor,
    log_w: torch.Tensor,
    G: torch.Tensor,
    *,
    angle_tol: float = 1e-6,
    weight_mode: str = "sum",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge coincident left cosets `g @ R_n @ Q_j` in a local search cone."""
    if len(Q_cone) != len(log_w) or log_w.ndim != 1:
        raise ValueError("One log weight per cone pose is required")
    if angle_tol < 0 or weight_mode not in ("sum", "mean"):
        raise ValueError("Invalid tolerance or weight_mode")
    if Q_cone.device.type == "mps":
        result = deduplicate_local_cone_under_symmetry(
            R_n.cpu(), Q_cone.cpu(), log_w.cpu(), G.cpu(),
            angle_tol=angle_tol, weight_mode=weight_mode,
        )
        return tuple(value.to(Q_cone.device) for value in result)
    P = R_n.double() @ Q_cone.double()
    group = G.to(device=P.device, dtype=torch.float64)
    limit = 8.0 * (math.sin(angle_tol / 2.0) ** 2)
    members: list[list[int]] = []
    representatives: list[int] = []
    for j in range(len(P)):
        match = None
        for k, i in enumerate(representatives):
            d2 = ((group @ P[j]) - P[i]).square().sum((-1, -2)).min()
            if d2.item() <= limit:
                match = k
                break
        if match is None:
            representatives.append(j)
            members.append([j])
        else:
            members[match].append(j)
    ids = torch.tensor(representatives, device=Q_cone.device, dtype=torch.long)
    weights = []
    for js in members:
        value = torch.logsumexp(log_w[js], dim=0)
        if weight_mode == "mean":
            value = value - math.log(len(js))
        weights.append(value)
    lw = torch.stack(weights) if weights else log_w[:0]
    return Q_cone[ids], lw, ids


def _rotvec_np(w: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(w)
    if theta == 0:
        return np.eye(3, dtype=np.float64)
    x, y, z = w / theta
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _random_frames(rng: np.random.Generator, n: int) -> list[np.ndarray]:
    frames = [np.eye(3, dtype=np.float64)]
    for _ in range(n - 1):
        Q, R = np.linalg.qr(rng.normal(size=(3, 3)))
        Q = Q @ np.diag(np.where(np.diag(R) < 0, -1.0, 1.0))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        frames.append(Q)
    return frames


def _fit_symmetry_center(cross, delta, bound):
    """Maximize Re sum(cross exp(-i delta.t)) within a pixel radius.

    The absolute cross-power bounds the phase Hessian. Its pseudoinverse
    leaves unidentifiable components (e.g. along a cyclic axis) at zero.
    """
    weights = cross.reshape(-1)
    k = delta.reshape(-1, 3)
    h = k.T @ (weights.abs()[:, None] * k)
    step = torch.linalg.pinv(h, hermitian=True, rtol=1e-8)
    t = k.new_zeros(3)
    for _ in range(20):
        phase = weights * torch.exp(-1j * (k @ t))
        trial = t + step @ (k.T @ phase.imag)
        trial = trial * (bound / trial.norm().clamp_min(bound))
        if (trial - t).norm() < 1e-5:
            break
        t = trial
    return t


_AXIS_TOL = 1.e-12


def _axis_trial(options, stable_axis_ties):
    best = max(options, key=lambda v: v[0])
    if not stable_axis_ties:
        return best
    # A rotation about the limiting twofold axis can leave its correlation
    # unchanged. Resolve the resulting plateau in the fixed trial order,
    # using the same tolerance as the convergence test.
    return next((trial for trial in options if trial[0] >= best[0] - _AXIS_TOL), best)


@torch.no_grad()
def detect_point_group_cross_half(
    V_halfA: torch.Tensor,
    V_halfB: torch.Tensor | None,
    candidate_groups: tuple[str, ...] = ("C2", "C3", "C4", "D2", "D3", "D4", "D7", "T", "O", "I1"),
    *,
    n_frames: int = 64,
    n_points: int = 512,
    n_null: int = 999,
    alpha: float = 0.01,
    min_cross: float = 0.1,
    max_relative_loss: float = 0.15,
    seed: int = 0,
    verified_phase_null: bool = False,
    manual_symmetry: str | None = None,
    max_center_px: float = 4.0,
    seed_radius: float | None = None,
    stable_axis_ties: bool = False,
) -> dict:
    """Fit axes and center on low frequencies, score on held-out frequencies.

    manual_symmetry adds a hypothesis, never bypassing the validation.
    For a single seed pass V_halfB=None and its strict Fourier seed_radius.
    This only screens self-consistency and provides no half-map p-value.
    With stable_axis_ties, trial scores within the axis convergence
    tolerance of the optimum are resolved in generation order.
    """
    D = _box(V_halfA)
    single = V_halfB is None
    if single:
        if seed_radius is None or not 6 < seed_radius <= D / 2 - 2:
            raise ValueError("A single seed needs a finite Fourier seed_radius in (6,D/2-2]")
        V_halfB = V_halfA
    elif seed_radius is not None:
        raise ValueError("seed_radius applies only to a single seed")
    if not math.isfinite(max_center_px) or max_center_px < 0:
        raise ValueError("max_center_px must be finite and nonnegative")
    if manual_symmetry is not None:
        manual_symmetry = manual_symmetry.strip().upper()
        point_group64(manual_symmetry)
        candidate_groups = (*candidate_groups, manual_symmetry)
    if V_halfB.shape != V_halfA.shape or V_halfB.device != V_halfA.device:
        raise ValueError("Half maps must share shape and device")
    if not V_halfA.is_complex() or not V_halfB.is_complex():
        raise ValueError("Pass Fourier half maps")
    if min(n_frames, n_points, n_null) < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid search/calibration parameters")

    rng = np.random.default_rng(seed)
    dev = torch.device("cpu") if V_halfA.device.type == "mps" else V_halfA.device
    A = V_halfA.to(device=dev, dtype=torch.complex128)
    B = V_halfB.to(device=dev, dtype=torch.complex128)

    z, y, x = np.meshgrid(
        np.arange(-D // 2, D // 2),
        np.arange(-D // 2, D // 2),
        np.arange(1, D // 2),
        indexing="ij",
    )
    q = np.stack((x.ravel(), y.ravel(), z.ravel()), axis=1)
    rad = np.linalg.norm(q, axis=1)
    train_max = math.floor(seed_radius * 0.65) if single else D / 6
    valid_max = math.floor(seed_radius) if single else min(D / 3, D / 2 - 2)
    train = np.flatnonzero((rad >= 2) & (rad <= train_max))
    valid = np.flatnonzero((rad >= train_max + 2) & (rad <= valid_max))
    if min(len(train), len(valid)) < n_points:
        raise ValueError("Not enough modes; lower n_points or enlarge D")

    qt = torch.tensor(q[rng.choice(train, n_points, False)], device=dev, dtype=torch.float64)
    qv = torch.tensor(q[rng.choice(valid, n_points, False)], device=dev, dtype=torch.float64)
    bt, bv = _read_integer(B, qt), _read_integer(B, qv)
    seeds = _random_frames(rng, n_frames)
    records, rows_all = [], []

    def samples(U, G, points):
        u = torch.tensor(U, device=dev, dtype=torch.float64)
        rotated = points @ (u.T @ G @ u)
        values = _sample(A, rotated.reshape(-1, 3)).reshape(len(G), -1)
        delta = (points - rotated) * (2 * math.pi / D)
        return values, delta

    def rows(U, G, points, center):
        values, delta = samples(U, G, points)
        return values if center is None else values * torch.exp(-1j * (delta @ center))

    def cc(a, b):
        den = a.abs().square().sum(-1).sqrt() * b.abs().square().sum().sqrt()
        return (a * b.conj()).sum(-1).real / den.clamp_min(1e-300)

    for name in dict.fromkeys(g.strip().upper() for g in candidate_groups):
        if name == "C1":
            continue
        G = build_point_group(name, device=dev, dtype=torch.float64)

        def score(U, center=None):
            return cc(rows(U, G, qt, center), bt).min().item()

        def fit_center(U):
            values, delta = samples(U, G[1:], qt)
            return _fit_symmetry_center(values * bt.conj(), delta, max_center_px)

        ranked = sorted(((score(u), i, u) for i, u in enumerate(seeds)), key=lambda v: -v[0])
        fitted = []
        for value, _, initial in ranked[: min(4, len(ranked))]:
            U = initial.copy()
            center = None
            for degrees in (15.0, 7.5, 3.0, 1.0, 0.3, 0.1):
                if max_center_px and degrees <= 3:
                    center = fit_center(U)
                    value = score(U, center)
                for _ in range(4):
                    options = [(value, U)]
                    for axis in np.eye(3):
                        for sign in (-1.0, 1.0):
                            trial = _rotvec_np(sign * math.radians(degrees) * axis) @ U
                            options.append((score(trial, center), trial))
                    new_value, new_U = _axis_trial(options, stable_axis_ties)
                    if new_value <= value + _AXIS_TOL:
                        break
                    value, U = new_value, new_U
            if max_center_px:
                center = fit_center(U)
                value = score(U, center)
            fitted.append((value, U, center))

        train_score, U, center = max(fitted, key=lambda v: v[0])
        a = rows(U, G, qv, center)
        c = cc(a, bv)
        cross = (a * bv.conj()).sum(-1).real
        ratio = cross[1:].min() / cross[0].clamp_min(1e-300)
        rows_all.append(a / a.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-300))
        records.append(
            dict(
                name=name,
                U_align=U,
                center_xyz_px=np.zeros(3) if center is None else center.cpu().numpy(),
                train_score=train_score,
                order=len(G),
                score=c.min().item(),
                identity_fsc=c[0].item(),
                min_cross_ratio=ratio.item(),
            )
        )

    if not records and manual_symmetry != "C1":
        raise ValueError("Supply at least one nontrivial candidate group")

    bunit = bv / bv.abs().square().sum().sqrt().clamp_min(1e-300)
    exceed = np.zeros(len(records), dtype=np.int64)
    observed = np.array([r["score"] for r in records])
    for _ in range(0 if single or not records else n_null):
        phase = torch.tensor(rng.uniform(0.0, 2.0 * np.pi, n_points), device=dev)
        bnull = bunit * torch.polar(torch.ones_like(phase), phase)
        maximum = max((a * bnull.conj()).sum(-1).real.min().item() for a in rows_all)
        exceed += maximum >= observed

    eligible = []
    for i, r in enumerate(records):
        r["pure_noise_p_fwer"] = None if single else float((1 + exceed[i]) / (n_null + 1))
        r["effect_size_pass"] = (
            r["score"] >= min_cross and r["min_cross_ratio"] >= 1.0 - max_relative_loss
        )
        if (single or r["pure_noise_p_fwer"] <= alpha) and r["effect_size_pass"]:
            eligible.append(r)
    eligible.sort(key=lambda r: (-r["order"], -r["score"]))

    proposed = [r["name"] for r in eligible]
    validation = None
    selected = proposed[0] if proposed else None
    if manual_symmetry is not None:
        passed = manual_symmetry == "C1" or manual_symmetry in proposed
        validation = dict(name=manual_symmetry, passed=passed,
                          status="unconstrained" if manual_symmetry == "C1" else
                          ("accepted" if passed else "rejected"))
        selected = manual_symmetry if passed else None
    return dict(
        proposed_groups=proposed, selected_group=selected, manual_validation=validation,
        evidence="single_seed_screen" if single else "cross_half",
        train_max_shell=train_max, validation_max_shell=valid_max,
        candidates=records,
        phase_null_calibrated=bool(verified_phase_null) and not single,
        collapse_authorized=False,
        reason=(
            "Pure-noise rejection is not a confidence bound on symmetry defect; "
            "confirm equivalence and resolve incompatible maximal groups on independent data."
        ),
    )


def detect_symmetry_from_c1(V_A: torch.Tensor, V_B: torch.Tensor | None = None, **kwargs) -> dict:
    """Check centered real or Fourier halves, or screen a band-limited C1 seed."""
    if V_B is not None and V_A.is_complex() != V_B.is_complex():
        raise ValueError("Both inputs must use the same representation")
    if not V_A.is_complex():
        if V_A.ndim != 3 or (V_B is not None and V_A.shape != V_B.shape) or len(set(V_A.shape)) != 1:
            raise ValueError("Expected two equally sized cubic real maps")
        dims = (0, 1, 2)
        V_A = torch.fft.rfftn(torch.fft.ifftshift(V_A, dim=dims), dim=dims)
        if V_B is not None:
            V_B = torch.fft.rfftn(torch.fft.ifftshift(V_B, dim=dims), dim=dims)
    return detect_point_group_cross_half(V_A, V_B, **kwargs)
