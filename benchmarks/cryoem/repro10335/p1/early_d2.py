"""Screen a C1 volume for D2, verify new shells, and transport paired poses."""

import itertools
import time

import numpy as np
import torch

from triton_cryoem.symmetry import _sample, _read_integer, build_point_group

POLICY = dict(
    screen=360, verify=[420, 480], verify_band=[17, 20],
    cross=.5, ratio=.5, max_angle_deg=3., max_center_px=.5, seed=10335092,
    group="D2", min_cache_step=271, candidate_groups="automatic",
    optimizer="restart both EMA and bias age, retain global learning rate",
    motion="transport paired conditional axis marginals", view_check=1.e-5,
)


def d2(report):
    return next(item for item in report["candidates"] if item["name"] == "D2")


def axes(report):
    return np.array(d2(report)["U_align"])


def center(report):
    return np.array(d2(report)["center_xyz_px"]) - np.asarray(report["translation"])


def angle(p, q):
    """Match D2 axes up to sign and permutation, minimizing the worst discrepancy."""
    scores = np.abs(axes(p) @ axes(q).T)
    return min(
        np.rad2deg(np.arccos(np.clip(scores[np.arange(3), idx], 0., 1.))).max()
        for idx in itertools.permutations(range(3))
    )


def prep(v, radius):
    from benchmarks.cryoem import empiar10335_fused_refine as ref

    v, shift = ref.recenter_fourier_volume(ref.window_and_lowpass(v, radius), radius=radius)
    return ref.strict_lowpass(v, radius), shift


def detect(v, shift, t, radius, verify_only, *, stable_axis_ties=False):
    from triton_cryoem.symmetry import detect_symmetry_from_c1

    extra = dict(candidate_groups=("D2",)) if verify_only else {}
    if stable_axis_ties:
        extra["stable_axis_ties"] = True
    q = detect_symmetry_from_c1(
        v, seed_radius=radius, min_cross=POLICY["cross"],
        max_relative_loss=1-POLICY["ratio"], seed=POLICY["seed"], **extra,
    )
    q.update(t=t, r=radius, translation=shift.tolist(), seed=POLICY["seed"])
    return q


@torch.no_grad()
def screen(v):
    start = time.perf_counter()
    q = detect(*prep(v, 16), POLICY["screen"], 16, False)
    q.update(cpu_seconds=time.perf_counter()-start)
    return q


def evidence(v, shift, q):
    """Test the original axes and center on frequencies excluded from the screen."""
    lo, hi = POLICY["verify_band"]
    v = v.to(torch.complex128)
    c = torch.as_tensor(center(q) + shift.numpy(), dtype=torch.float64)
    u = torch.as_tensor(axes(q), dtype=torch.float64)
    g = build_point_group("D2", dtype=torch.float64, device="cpu")
    z, y, x = torch.meshgrid(
        torch.arange(-hi, hi+1), torch.arange(-hi, hi+1), torch.arange(1, hi+1), indexing="ij",
    )
    k = x*x + y*y + z*z
    p = torch.stack([x, y, z], -1)[(k >= lo**2) & (k <= hi**2)].double()
    b = _read_integer(v, p)
    a = p @ (u.T @ g[1:] @ u)
    val = _sample(v, a.reshape(-1, 3)).reshape(3, -1) * torch.exp(
        (-2j*np.pi/len(v)) * ((p-a) @ c)
    )
    cross = (val * b.conj()).sum(1).real
    score = cross / (torch.linalg.norm(val, dim=1) * torch.linalg.norm(b)).clamp_min(1.e-20)
    ratio = cross / b.abs().square().sum().clamp_min(1.e-20)
    passed = bool(score.min() >= POLICY["cross"] and ratio.min() >= POLICY["ratio"])
    return dict(n=len(p), scores=score.tolist(), ratios=ratio.tolist(), passed=passed)


def accepted(q):
    return (q["selected_group"] == "D2" and d2(q)["score"] >= POLICY["cross"]
            and d2(q)["min_cross_ratio"] >= POLICY["ratio"])


@torch.no_grad()
def verify(raw, q, t, radius):
    from benchmarks.cryoem import empiar10335_fused_refine as ref

    assert q["t"] == POLICY["screen"] and t in POLICY["verify"] and radius == 20
    seed, shift = prep(raw, radius)
    held = evidence(seed, shift, q)
    v = detect(seed, shift, t, radius, True)
    da = float(angle(v, q))
    dc = float(np.linalg.norm(center(q) - center(v)))
    ok = bool(accepted(q) and accepted(v) and held["passed"]
              and da <= POLICY["max_angle_deg"] and dc <= POLICY["max_center_px"])
    v.update(fixed_axes_band=held, axis_delta_deg=da, center_delta_px=dc, passed=ok)
    if not ok:
        return v, None
    change, matrices = ref.map_symmetry_frame("D2")
    u = change @ axes(v)
    g = torch.tensor(matrices, dtype=raw.real.dtype)
    assert torch.equal(g, torch.diag_embed(g.diagonal(dim1=1, dim2=2))) and len(g) == 4
    v.update(U_map=u.tolist(), center_old_xyz=center(v).tolist(), map_group=matrices.tolist())
    oriented = ref._orient_symmetry_seed(seed, g, radius, dict(d2(v), U_align=u))
    return v, (oriented, g, torch.as_tensor(u, dtype=raw.real.dtype),
               torch.as_tensor(center(v), dtype=raw.real.dtype))


class CachedPoses:
    """Exact conditional y and x marginals per HT rotation for the next proposal."""

    def __init__(self, n, k, device):
        self.r = torch.empty((n, k, 3, 3), device=device)
        self.w = torch.empty((n, k, 2, 7), device=device)
        self.nodes = torch.empty((n, 2, 7), device=device)
        self.valid = torch.zeros(n, dtype=torch.bool, device=device)

    def put(self, i, r, shifts, normal, post):
        w = (normal[:, :, None] * post).reshape(len(r), r.shape[1], 7, 7)
        self.r[i] = r
        self.w[i] = torch.stack((w.sum(3), w.sum(2)), 2)
        self.nodes[i] = torch.stack((shifts[:, ::7, 0], shifts[:, :7, 1]), 1)
        self.valid[i] = True

    def transport(self, frame, center_xyz, old_r, old_s, est, mass, axis):
        if not self.valid.all():
            raise ValueError("Some particles have no cached rotation/shift posterior")
        # R takes camera columns to map coordinates. Shift each paired pose in the old frame.
        c = center_xyz.to(self.r)
        offsets = (self.r.transpose(-2, -1) @ c)[..., [1, 0]]
        s = self.nodes[:, None] + offsets[..., None]
        before = (self.w * self.nodes[:, None]).sum((1, 3))
        delta = float((before-est).abs().amax())
        if not delta < 3.e-5:
            raise ArithmeticError(f"Incorrect cached shift marginal, maximum error {delta}")
        est.copy_((self.w * s).sum((1, 3)))
        for i in range(0, len(s), 256):
            sl = slice(i, i+256)
            smoothed = torch.exp(-.5 * ((s[sl, ..., None]-axis)/1.35)**2)
            mass[sl] = (self.w[sl, ..., None] * smoothed).sum((1, 3))
        if not (mass.sum(-1) > 0).all():
            raise ArithmeticError("Empty transported shift posterior")
        old_s.add_((old_r.transpose(-1, -2) @ center_xyz)[:, [1, 0]])
        old_r.copy_(frame @ old_r)
        return dict(particles=len(est), old_max_abs_err=delta,
                    mean_correction_px=float((est-before).norm(dim=1).mean()))


def project_d2(a, j):
    # Canonical D2 in [z, y, x>=0] rFFT. X sign reversal uses Hermitian conjugation.
    v = a + a.index_select(1, j).conj()
    return (v + v.index_select(0, j).conj()) * .25
