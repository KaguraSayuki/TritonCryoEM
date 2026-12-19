"""Translation allocation and enumeration on independent half sets."""
from itertools import product

import pytest
import torch

from triton_cryoem import ab_initio as ab
from triton_cryoem.coarse_center import decode_proposals
from triton_cryoem.shift_budget import budget_shifts


def small(p, **overrides):
    opts = dict(minimum=1, mean=2, maximum=3)
    opts.update(overrides)
    grid = torch.tensor([[0., 0.], [.25, .5], [-1., 2.], [2., 0.]])
    return budget_shifts(p, grid, [1] * len(p), **opts)


def test_global_optimum_against_exhaustive_integer_allocations():
    p = torch.rand(4, 5, generator=torch.Generator().manual_seed(87), dtype=torch.float64)
    p /= p.sum(-1, keepdim=True)
    grid = torch.arange(10).view(-1, 2)
    for lo, mean, hi in [(1, 1, 1), (1, 2, 4), (2, 3, 5), (2, 4, 4)]:
        b = budget_shifts(p, grid, [1] * 4, minimum=lo, mean=mean, maximum=hi)
        assert b.counts.sum() == 4 * mean
        assert b.counts.min() >= lo and b.counts.max() <= hi
        assert torch.equal(b.indices, p.argsort(1, descending=True)[:, :hi])
        assert torch.equal(b.positions, grid[b.indices])
        mass = p.sort(1, descending=True).values.cumsum(1)
        optimum = max(sum(mass[i, q - 1] for i, q in enumerate(counts))
                      for counts in product(range(lo, hi + 1), repeat=4) if sum(counts) == mean * 4)
        torch.testing.assert_close(b.mass.sum(), optimum)


def test_independent_interleaved_halves_and_stable_ties():
    p = torch.tensor([[.25, .25, .25, .25], [.4, .3, .2, .1],
                      [.97, .01, .01, .01], [.3, .4, .2, .1]])
    grid = torch.arange(8).view(-1, 2)
    halves = torch.tensor([1, 2, 1, 2])
    first = budget_shifts(p, grid, halves, minimum=1, mean=2, maximum=3)
    assert first.counts.tolist() == [3, 2, 1, 2]
    assert torch.equal(first.positions[0], grid[:3])
    p[1] = torch.tensor([.97, .01, .01, .01])
    second = budget_shifts(p, grid, halves, minimum=1, mean=2, maximum=3)
    assert second.counts.tolist() == [3, 1, 1, 3]
    assert torch.equal(first.mass[::2], second.mass[::2])
    tied = small(torch.full((2, 4), .25))
    assert tied.counts.tolist() == [3, 1]


def test_coarse_posterior_is_opt_in_and_leaves_centering_unchanged():
    grid = torch.cartesian_prod(*[torch.arange(-2., 3.)] * 2)
    score = torch.randn(3, len(grid), generator=torch.Generator().manual_seed(33))
    old = decode_proposals(score, grid, 1.3, 1., 2., sigma_limit=2.)
    new = decode_proposals(score, grid, 1.3, 1., 2., sigma_limit=2., return_posterior=True)
    posterior = new.pop("posterior")
    torch.testing.assert_close(posterior, (score - grid.square().sum(1)/(2*1.3**2)).softmax(1))
    torch.testing.assert_close(old, new)
    plan = budget_shifts(posterior, grid, [0, 0, 0], minimum=3, mean=9, maximum=15)
    assert plan.counts.sum() == 27


def test_per_image_grid():
    p = torch.tensor([[.9, .1], [.3, .7]])
    grid = torch.tensor([[[1., 2.], [-1., -2.]], [[0., 0.], [.5, -1.]]])
    a = budget_shifts(p, grid, [0, 1], minimum=1, mean=1, maximum=2)
    assert a.indices.tolist() == [[0, 1], [1, 0]]
    torch.testing.assert_close(a.positions[:, 0], torch.tensor([[1., 2.], [.5, -1.]]))


@pytest.mark.parametrize("device", ["cpu"] + [
    name for name in ("cuda", "xpu") if getattr(torch, name, None) and getattr(torch, name).is_available()
])
def test_grouped_results_match_per_image_search_and_restore_order(device):
    p = torch.tensor([[.25, .25, .25, .25], [.97, .01, .01, .01], [.4, .3, .2, .1]])
    plan = small(p)
    assert plan.counts.tolist() == [3, 1, 2]
    g = torch.Generator().manual_seed(12)
    v = torch.fft.rfftn(torch.randn(16, 16, 16, generator=g), norm="ortho")
    coords = ab.fourier_coordinates(16, 4)
    y = torch.randn(3, len(coords), dtype=torch.complex64, generator=g)
    ctf = torch.tensor([11000., 13000., .16, .0197, 2.7e7, .1, 1.1, 0., .2]).repeat(3, 1)
    ctf[:, 0] += torch.arange(3) * 500
    options = dict(rotations=ab.build_uniform_so3_grid(12), backend="torch", top_b=3)
    v, y, ctf = (x.to(device) for x in (v, y, ctf))
    result = plan.search(v, y, coords, ctf, **options)
    assert result["diagnostics"]["retained_shifts"] == 6
    for i, size in enumerate(plan.counts.tolist()):
        direct = ab.search_pose_bank(v, y[i:i+1], coords, ctf[i:i+1],
                                     shifts=plan.positions[i, :size], **options)
        for key in ("scores", "rotations", "indices", "shifts"):
            torch.testing.assert_close(result[key][i], direct[key][0])


@pytest.mark.parametrize("kw", [dict(mean=True), dict(minimum=0), dict(maximum=5),
                                dict(mean=1.5), dict(minimum=3), dict(maximum=1)])
def test_reject_invalid_bounds(kw):
    with pytest.raises(ValueError):
        small(torch.full((2, 4), .25), **kw)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -.1, 0., .4])
def test_reject_invalid_probability(bad):
    with pytest.raises(ValueError):
        small(torch.tensor([[bad, .25, .25, .25]]))


def test_reject_invalid_halves_or_positions():
    p = torch.full((3, 4), .25)
    grid = torch.zeros(4, 2)
    for labels in ([1, 2], [1, 2, 3], [1., 2., 1.]):
        with pytest.raises(ValueError, match="half"):
            budget_shifts(p, grid, labels, minimum=1, mean=2, maximum=3)
    grid[1, 0] = float("nan")
    with pytest.raises(ValueError, match="grid"):
        budget_shifts(p, grid, [1, 2, 1], minimum=1, mean=2, maximum=3)
