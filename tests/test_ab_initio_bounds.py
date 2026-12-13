import math

import pytest
import torch

from triton_cryoem.ab_initio_bounds import finite_bank_branch_and_bound


def exhaustive_reference(images, projections, coords, shifts, ctf, weights, size, top_b):
    rotation_ids, shift_ids, scores = [], [], []
    for image, transfer in zip(images, ctf):
        candidates = []
        for rotation, projection in enumerate(projections):
            shifted_scores = []
            for shift in shifts:
                angle = -2 * math.pi * (coords[:, 0] * shift[1] + coords[:, 1] * shift[0]) / size
                predicted = projection * torch.exp(1j * angle) * transfer
                error = image - predicted
                shifted_scores.append(float(((error.real.square() + error.imag.square()).double() * weights).sum()))
            best_shift = min(range(len(shifts)), key=lambda s: (shifted_scores[s], s))
            candidates.append((shifted_scores[best_shift], rotation, best_shift))
        chosen = sorted(candidates)[:top_b]
        scores.append([entry[0] for entry in chosen])
        rotation_ids.append([entry[1] for entry in chosen])
        shift_ids.append([entry[2] for entry in chosen])
    return torch.tensor(rotation_ids), torch.tensor(shift_ids), torch.tensor(scores, dtype=torch.float64)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required"))])
def test_finite_bank_matches_independent_exhaustive_ctf_shift_search(device):
    generator = torch.Generator().manual_seed(8)
    projections = torch.randn((13, 17), generator=generator, dtype=torch.complex64).to(device)
    images = torch.randn((3, 17), generator=generator, dtype=torch.complex64).to(device)
    coords = torch.stack((torch.arange(17) % 4, torch.arange(17) // 4 - 2), -1).float().to(device)
    shifts = torch.tensor([[0., 0.], [1., -0.5], [-0.5, 0.], [0., 1.]], device=device)
    ctf = torch.randn((3, 17), generator=generator).to(device)
    weights = torch.rand(17, generator=generator).double().to(device)
    weights[0] = 0
    expected = exhaustive_reference(images, projections, coords, shifts, ctf, weights, 12, 3)
    actual = finite_bank_branch_and_bound(
        images, projections, coords, shifts, box_size=12, ctf=ctf, weights=weights,
        top_b=3, rotation_chunk_size=4, frequency_chunk_size=3,
    )
    torch.testing.assert_close(actual.rotation_indices.cpu(), expected[0])
    torch.testing.assert_close(actual.shift_indices.cpu(), expected[1])
    torch.testing.assert_close(actual.scores.cpu(), expected[2], atol=2e-6, rtol=2e-6)
    assert all(len(set(row)) == 3 for row in actual.rotation_indices.tolist())
    assert actual.diagnostics["finite_bank_top_b_certified"]
    assert not actual.diagnostics["continuous_so3_certified"]
    assert not actual.diagnostics["posterior_mass_certified"]
    for bound, incumbent in zip(actual.diagnostics["excluded_score_lower_bounds"], actual.diagnostics["kth_incumbent_scores"]):
        assert bound >= incumbent - 1e-9


def test_prefix_bound_prunes_and_shared_projection_loader_runs_once_per_chunk():
    images = torch.zeros((2, 20), dtype=torch.complex64)
    bank = torch.full((9, 20), 100 + 0j, dtype=torch.complex64)
    bank[0] = 0
    calls = []

    def load(indices):
        calls.extend(indices.tolist())
        return bank[indices]

    result = finite_bank_branch_and_bound(
        images, load, torch.zeros((20, 2)), torch.zeros((1, 2)), box_size=8,
        top_b=1, n_rotations=9, rotation_chunk_size=1, frequency_chunk_size=2,
    )
    assert calls == list(range(9))
    assert result.rotation_indices.tolist() == [[0], [0]]
    assert result.diagnostics["fully_scored_rotations_per_particle"] == [1, 1]
    assert result.diagnostics["pruned_rotations_per_particle"] == [8, 8]
    assert result.diagnostics["evaluated_residual_terms"] < result.diagnostics["exhaustive_residual_terms"]
    assert result.diagnostics["finite_bank_top_b_certified"]
    assert result.diagnostics["excluded_score_lower_bounds"] == [20000., 20000.]


def test_equal_scores_keep_distinct_lowest_bank_entries_and_first_shift():
    result = finite_bank_branch_and_bound(
        torch.zeros((1, 5), dtype=torch.complex64), torch.zeros((6, 5), dtype=torch.complex64),
        torch.zeros((5, 2)), torch.zeros((3, 2)), box_size=8, top_b=4,
        rotation_chunk_size=2, frequency_chunk_size=1,
    )
    assert result.rotation_indices.tolist() == [[0, 1, 2, 3]]
    assert result.shift_indices.tolist() == [[0, 0, 0, 0]]
    assert result.diagnostics["finite_bank_top_b_certified"]


@pytest.mark.parametrize("invalid", [{"weights": torch.tensor([-1., 1.])}, {"top_b": 3}, {"frequency_chunk_size": 0}])
def test_invalid_bounds_inputs_are_rejected(invalid):
    kwargs = dict(box_size=8, top_b=1)
    kwargs.update(invalid)
    with pytest.raises(ValueError):
        finite_bank_branch_and_bound(
            torch.zeros((1, 2), dtype=torch.complex64), torch.zeros((2, 2), dtype=torch.complex64),
            torch.zeros((2, 2)), torch.zeros((1, 2)), **kwargs,
        )


def test_finite_input_overflow_cannot_produce_a_certificate():
    with pytest.raises(ValueError, match="Nonfinite residual"):
        finite_bank_branch_and_bound(
            torch.full((1, 2), 1e30 + 0j, dtype=torch.complex64),
            torch.zeros((1, 2), dtype=torch.complex64), torch.zeros((2, 2)), torch.zeros((1, 2)),
            box_size=8, top_b=1,
        )
