import numpy as np
import pytest
import torch

from triton_cryoem.polar_symmetry import (
    domain_size, lattice_subgroup, map_symmetry_frame, polar_view_bank, view_chunk,
)
from triton_cryoem.symmetry import build_point_group, point_group64


@pytest.mark.parametrize("name,order", [
    ("C1", 1), ("C2", 2), ("C3", 3), ("C4", 4), ("C5", 1), ("C6", 2),
    ("D1", 2), ("D2", 4), ("D3", 6), ("D4", 8), ("D7", 2),
    ("T", 12), ("O", 24), ("I1", 12), ("I2", 12),
])
def test_automatic_map_frame_and_budget(name, order):
    u, g = map_symmetry_frame(name)
    np.testing.assert_allclose(u @ point_group64(name) @ u.T, g, atol=1e-12)
    h = lattice_subgroup(torch.tensor(g, dtype=torch.float32))
    assert len(h) == order
    for full in (4096, 8192):
        n = domain_size(full, order)
        assert full <= n * order < full + 64 * order
        assert n % view_chunk(n) == 0 and n > view_chunk(n)


@pytest.mark.parametrize("name", ["D2", "D3", "O", "I1"])
def test_domain_coverage_and_orientation(name):
    from scipy.spatial import cKDTree
    group = torch.tensor(map_symmetry_frame(name)[1])
    v = torch.ones((16, 16, 9), dtype=torch.complex128)
    frames, meta = polar_view_bank(v, group, 4096)
    torch.testing.assert_close(torch.linalg.det(frames), torch.ones(len(frames), dtype=frames.dtype))
    torch.testing.assert_close(frames.mT @ frames, torch.eye(3, dtype=frames.dtype).expand_as(frames))
    g = lattice_subgroup(group).numpy()
    assert meta["orbit_size"] == len(g)
    normals = frames[:, :, 2].numpy()
    expanded = (normals @ g.transpose(0, 2, 1)).reshape(-1, 3)
    tree = cKDTree(expanded)
    assert tree.query(normals, k=2)[0][:, 1].min() > .01
    p = np.random.default_rng(523).normal(size=(16384, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    assert tree.query(p)[0].max() < np.deg2rad(3.5)


def test_asymmetric_or_absent_signal_preserves_full_search():
    v = torch.zeros((16, 16, 9), dtype=torch.complex64)
    for signal in (0., 1.):
        v[2, 3, 4] = signal
        frames, meta = polar_view_bank(v, build_point_group("D2"), 4096)
        assert frames is None and meta["views"] == 4096 and meta["orbit_size"] == 1


def test_shift_prior_normalizes_across_unique_choices():
    from benchmarks.cryoem.empiar10335_fused_refine import inherited_prior
    s = torch.tensor([[[2., 3.], [0., 0.], [2., 3.]]])
    mu = torch.tensor([[2., 3.]])
    lp = inherited_prior(s, torch.tensor([[0., -1., -1e20]]), mu)
    ref = .95/4*torch.exp(-(s[:, :2]-mu[:, None]).square().sum(-1)/8)
    ref += .05/100*torch.exp(-s[:, :2].square().sum(-1)/200)
    torch.testing.assert_close(lp.exp()[:, :2], ref/ref.sum(1, keepdim=True))
    assert lp.exp()[0, 2] == 0.
