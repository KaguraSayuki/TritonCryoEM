"""Check the peak schedule, unique stencil evidence and K=16 balance."""
import pytest
import torch
from triton_cryoem.distributed import PoseShardSummary
from triton_cryoem.phase2_peaks import (
    combine_peaks, peak_pass_options, peak_stencils, separated_peaks, shift_log_mass,
)
from triton_cryoem.refinement_v2 import build_shift_stencil


def test_four_spaced_marginal_centers():
    a = torch.arange(-16, 17)*1.5
    grid = torch.cartesian_prod(a, a)[None].expand(2, -1, -1)
    z = -grid.square().sum(-1)
    peaks = separated_peaks(grid, z)
    assert peaks.shape == (2, 4, 3)
    assert torch.equal(peaks[:, 0, :2], torch.zeros(2, 2))
    assert torch.all(peaks[:, 1:, :2].norm(dim=2) >= 4.5)
    assert torch.isfinite(peaks).all()


def test_collapse_only_after_fourth_search():
    bank = torch.zeros(2, 4, 3)
    plan = [peak_pass_options(bank, p) for p in range(1, 7)]
    assert [o["peak_round"] for o in plan] == [1, 2, 3, 4, 0, 0]
    assert all(o["shift_peaks"] is bank for o in plan[:4])
    assert all(o["shift_peaks"] is None for o in plan[4:])
    assert peak_pass_options(None, 4) == plan[4]
    with pytest.raises(ValueError, match="one-based"):
        peak_pass_options(bank, 0)


@pytest.mark.parametrize("step", [1., .75])
def test_union_prior_and_posterior_mass_with_overlapping_stencils(step):
    centers = torch.tensor([[[0., 0.], [3., 0.], [6., 0.], [9., 0.]],
                            [[0., 0.], [2.5, 0.], [0., 4.5], [0., -5.]]])
    shifts, prior = peak_stencils(centers, build_shift_stencil(2, step))
    for s, p in zip(shifts, prior):
        valid = p > -1e10
        assert len(s.unique(dim=0)) == valid.sum()
        assert len(s[valid].unique(dim=0)) == valid.sum()
        torch.testing.assert_close(p[valid], (-s[valid].square().sum(-1)/200).log_softmax(0))
    parts, logs = [], []
    torch.manual_seed(13)
    for j, p in enumerate(prior.chunk(4, 1)):
        scores = torch.randn(2, 25, 2, 16).double()+p[:, :, None, None]+j*3
        vals, ids = scores.flatten(1).topk(16)
        parts.append(PoseShardSummary(vals, ids, scores.flatten(1).logsumexp(1)))
        logs.append(shift_log_mass(parts[-1], scores.logsumexp(-1)))
    summary, next_bank = combine_peaks(parts, logs, shifts, 32)
    assert next_bank.shape == (2, 4, 3)
    assert summary.topk_weights.shape == (2, 16)
    assert (summary.top_indices[:, 0]//800 == 3).all()
    assert (summary.captured_mass <= 1.).all()
    assert (prior.gather(1, summary.top_indices//32) > -1e10).all()
    mass = torch.zeros(2, 4, dtype=torch.double)
    mass.scatter_add_(1, summary.top_indices//800, summary.topk_weights)
    torch.testing.assert_close(mass, torch.stack([p.lse for p in parts], 1).softmax(1))


def test_round_four_prefers_total_basin_mass_over_isolated_pose():
    centers = torch.tensor([[[0., 0.], [5., 0.], [10., 0.], [15., 0.]]])
    shifts, _ = peak_stencils(centers, build_shift_stencil(2, .75))
    scores = torch.full((4, 25, 16), -50., dtype=torch.float64)
    scores[0, 12, 0] = 3.        # Best single pose
    scores[1, 10, 0] = 2.5       # Joint winner in the most probable basin
    scores[1, 11, :10] = 1.      # Marginal shift winner in that basin
    parts, logs = [], []
    for s in scores:
        values, ids = s.reshape(1, -1).topk(16)
        parts.append(PoseShardSummary(values, ids, s.logsumexp((0, 1))[None]))
        logs.append(s.logsumexp(-1)[None])
    summary, updated = combine_peaks(parts, logs, shifts, 16)
    assert updated[0, :, 2].argmax() == 1
    assert summary.top_indices[0, 0] // 16 == 25 + 10
    torch.testing.assert_close(updated[0, 1, :2], shifts[0, 25 + 11])
