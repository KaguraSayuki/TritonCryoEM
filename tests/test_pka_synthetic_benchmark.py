"""Independent numerical contracts for the synthetic PKA reviewer benchmark."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest
import torch

from benchmarks.cryoem import benchmark_polar_pka_synthetic as bench


@pytest.fixture
def tiny_problem():
    xyz = np.array([[-2.5, -1., 0.], [1.5, 1., -.7], [0., 2.5, 1.5],
                    [2.7, -2., 2.]], dtype=float)
    electrons = np.array([6., 7., 8., 16.])
    volume = bench.density(xyz, electrons, 16, "cpu", torch.float64)
    grid = bench.PolarRingGrid(16, bandlimit=3, n_phi=16, n_rings=8,
                              radius=4, dtype=torch.float64)
    frames = grid.fibonacci_frames(3)
    return volume, grid, frames


def _clean_spectrum(volume, data):
    """Reconstruct the planted physical image independently of its noisy FFT."""
    d, coords = volume.shape[0], data["coords"]
    fine = bench._oversampled_half(volume, 3, 2)
    slices = bench.project_fourier(fine, data["truth"], coords*2)
    ctf = bench.evaluate_ctf(data["params"], coords, d)
    shift = data["true_shifts"]
    theta = -2*math.pi/d*(shift[:, :1]*coords[:, 1]+shift[:, 1:]*coords[:, 0])
    values = slices*ctf*torch.exp(1j*theta)
    return bench.dense_spectrum(values, coords, d)


def test_observation_noise_uses_unnormalized_fft_physical_variance(tiny_problem):
    volume, grid, frames = tiny_problem
    data = bench.observations(volume, grid, frames, n=128, q=3, snr=.05, seed=729)
    d = grid.box_size
    clean_fft = _clean_spectrum(volume, data)
    clean = torch.fft.irfft2(clean_fft, s=(d, d))
    pixel_variance = clean.square().mean((-1, -2))/.05
    torch.testing.assert_close(data["sigma2_fourier"], pixel_variance*d*d,
                               rtol=2e-12, atol=0)
    torch.testing.assert_close(data["ctf_signal_norm"].square(), clean.square().sum((-1, -2))*d*d,
                               rtol=2e-12, atol=1e-15)

    # The stored DC was removed. Parseval and D^2-1 degrees of freedom account
    # for that projection explicitly; interior rFFT columns represent pairs.
    noise_fft = data["images"]-clean_fft
    noise = torch.fft.irfft2(noise_fft, s=(d, d))
    multiplicity = torch.full((d//2+1,), 2., dtype=torch.float64)
    multiplicity[[0, -1]] = 1
    fourier_energy = (noise_fft.abs().square()*multiplicity).sum((-1, -2))
    torch.testing.assert_close(fourier_energy/d**2, noise.square().sum((-1, -2)),
                               rtol=2e-12, atol=1e-15)
    normalized_energy = fourier_energy/data["sigma2_fourier"]/(d*d-1)
    assert abs(float(normalized_energy.mean())-1) < .035
    assert float(noise.mean((-1, -2)).abs().max()) < 1e-16
    assert bool((data["shifts"].abs() < 1.5).all())
    assert bool((data["shifts"] != data["shifts"].round()).any())
    assert bool((data["shifts"] == data["true_shifts"][:, None]).all(-1).any(-1).all())


def _pointwise_cartesian_scores(slices, data):
    """Residual subtraction reference, with no GEMM or shared scorer phases."""
    coords, d = data["coords"], data["images"].shape[-2]
    y = data["images"][:, coords[:, 1] % d, coords[:, 0]].to(torch.complex128)
    ctf = bench.evaluate_ctf(data["params"].double(), coords, d)
    beta = torch.where(coords.square().sum(-1) == 0, 0., 2.).double()
    result = torch.empty((len(y), data["shifts"].shape[1], len(slices)), dtype=torch.float64)
    for particle in range(len(y)):
        for shift in range(result.shape[1]):
            dy, dx = data["shifts"][particle, shift].double()
            phase = torch.exp(-2j*math.pi/d*(dy*coords[:, 1]+dx*coords[:, 0]))
            for pose, section in enumerate(slices.to(torch.complex128)):
                predicted = ctf[particle]*section*phase
                centered_residual = (y[particle]-predicted).abs().square()-y[particle].abs().square()
                result[particle, shift, pose] = -.5*(centered_residual*beta).sum()/data["sigma2_fourier"][particle]
    return result


@pytest.mark.parametrize("dtype,rtol,atol", [
    (torch.float32, 2e-6, 2e-5),
    (torch.float16, 2e-3, 2e-3),
    (torch.bfloat16, 2e-2, 2e-2),
])
def test_cartesian_double_gemm_online_matches_pointwise_residual(tiny_problem, dtype, rtol, atol):
    volume, grid, frames = tiny_problem
    data = bench.observations(volume, grid, frames, n=3, q=3, snr=.05, seed=816)
    rotations = grid.rotations(frames)[:, ::2].flatten(0, 1)
    slices = bench.gather_bank(volume, rotations, data["coords"], chunk=5)
    reference = _pointwise_cartesian_scores(slices, data).flatten(1)
    model = bench.CartesianGemm(slices, data, dtype, chunk=5)
    summary = model.score()
    assert summary.top_scores.shape == (3, 16)
    torch.testing.assert_close(summary.top_scores.double(), reference.gather(1, summary.top_indices),
                               rtol=rtol, atol=atol)
    torch.testing.assert_close(summary.lse, torch.logsumexp(reference, -1), rtol=rtol, atol=atol)
    if dtype == torch.float32:
        assert torch.equal(summary.top_indices, reference.topk(16).indices)
    else:
        assert "CPU FP32 fallback" in model.backend


def _write_cif(path, entry="1ATP"):
    fields = ("group_PDB", "type_symbol", "label_asym_id", "auth_asym_id",
              "pdbx_PDB_model_num", "label_alt_id", "Cartn_x", "Cartn_y", "Cartn_z",
              "occupancy", "auth_seq_id")
    rows = [
        "ATOM C A I 1 . -10 0 0 1.0 1",  # short inhibitor polymer
        "ATOM N A I 1 . -9 0 0 1.0 1",
        "ATOM C B K 1 . 1 2 3 1.0 10",   # catalytic chain
        "ATOM N B K 1 A 4 5 6 0.5 10",
        "ATOM O B K 1 B 40 50 60 0.5 10",  # rejected alternate
        "ATOM S B K 1 . 7 8 9 0.25 11",
        "ATOM C B K 2 . 70 80 90 1.0 99",  # rejected second model
        "HETATM P C L 1 . 100 100 100 1.0 1",  # ligand
        "HETATM MG D M 1 . 110 110 110 1.0 1",  # ion
        "HETATM O E W 1 . 120 120 120 1.0 1",  # water
    ]
    path.write_text(f"data_{entry}\n_entry.id {entry}\n#\nloop_\n"+
                    "\n".join("_atom_site."+field for field in fields)+"\n"+
                    "\n".join(rows)+"\n#\n", encoding="utf-8")


def test_cif_selects_catalytic_chain_first_model_and_primary_alternates(tmp_path):
    path = tmp_path / "kinase.cif"
    _write_cif(path)
    xyz, weights, metadata = bench.atomic_model(path)
    np.testing.assert_array_equal(xyz, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    np.testing.assert_array_equal(weights, [6, 3.5, 4])
    assert metadata["label_asym_id"] == "B"
    assert metadata["auth_asym_id"] == "K"
    assert metadata["residues_observed"] == 2
    assert metadata["atoms"] == 3
    assert metadata["pdb"] == "1ATP"
    assert metadata["is_pka_structure"] is True
    assert metadata["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_arbitrary_cif_is_not_mislabeled_as_pka(tmp_path):
    path = tmp_path / "unrelated.cif"
    _write_cif(path, entry="9XYZ")
    _, _, metadata = bench.atomic_model(path)
    assert metadata["pdb"] == "9XYZ"
    assert metadata["is_pka_structure"] is False


def test_posterior_metrics_distinguish_shift_ids_rotation_and_exact_kl():
    rotations = bench.rz(torch.tensor([0., math.pi/2, math.pi], dtype=torch.float64))
    # N=2, Q=2, M=3. Particle 0 chooses the same R at different shifts;
    # particle 1 chooses rotations 90 degrees apart.
    cart = torch.tensor([[1., 2., 3., 5., 0., 4.],
                         [0., 5., 1., 2., 3., 4.]], dtype=torch.float64)
    polar = torch.tensor([[5., 2., 3., 1., 0., 4.],
                          [0., 4., 5., 2., 3., 1.]], dtype=torch.float64)
    truth = rotations[torch.tensor([0, 1])]
    metrics = bench.posterior_metrics(cart.reshape(2, 2, 3), polar.reshape(2, 2, 3),
                                      rotations, truth, topk=2)
    assert metrics["top1_pose_agreement_percent"] == 0.
    assert metrics["top1_rotation_agreement_percent"] == 50.
    assert metrics["winner_angular_discrepancy"]["per_particle_deg"] == pytest.approx([0., 90.])
    assert metrics["cartesian_planted_error"]["median_deg"] == pytest.approx(0.)
    assert metrics["polar_planted_error"]["median_deg"] == pytest.approx(45.)
    assert metrics["polar_planted_error"]["p90_deg"] == pytest.approx(81.)
    assert metrics["top16_overlap_percent_mean"] == 50.
    p, q = cart.softmax(-1).numpy(), polar.softmax(-1).numpy()
    expected_kl = (p*np.log(p/q)).sum(-1)
    np.testing.assert_allclose(metrics["posterior_kl_per_particle"], expected_kl, rtol=1e-14)
    # Pose-independent likelihood constants must cancel from a posterior.
    shifted = bench.posterior_metrics(cart+torch.tensor([[15.], [-30.]]), polar+83.,
                                      rotations, truth, topk=2)
    np.testing.assert_allclose(shifted["posterior_kl_per_particle"], expected_kl, rtol=1e-14)
    identical = bench.posterior_metrics(cart, cart, rotations, truth, topk=2)
    assert identical["posterior_kl_cart_to_polar_nats_max"] == 0.
    assert identical["top1_pose_agreement_percent"] == 100.


def test_atomic_fallback_is_reproducible_and_discloses_non_pka_provenance():
    first, weights, metadata = bench.atomic_model(None, seed=28)
    same, same_weights, _ = bench.atomic_model(None, seed=28)
    other, _, _ = bench.atomic_model(None, seed=29)
    np.testing.assert_array_equal(first, same)
    np.testing.assert_array_equal(weights, same_weights)
    assert not np.array_equal(first, other)
    assert first.shape == (len(weights), 3)
    assert bool(np.isfinite(first).all()) and bool((weights > 0).all())
    assert metadata["is_pka_structure"] is False
    assert "fallback" in metadata["source"]
    assert "not a PKA" in metadata["warning"]


def test_required_scale_grid_and_safe_default_dtypes():
    from types import SimpleNamespace
    assert set(bench.SCALE_POINTS) == {(n, v, 3) for n in (256, 1000)
                                     for v in (256, 1024, 4096, 16384)}
    assert len(bench.SCALE_POINTS) == 8
    assert [dtype for _, dtype in bench.matrix_dtypes(SimpleNamespace())] == [torch.float32, torch.float16]
    assert bench.matrix_dtypes(SimpleNamespace(include_bf16=True))[-1] == ("bf16", torch.bfloat16)
    assert len(bench.SCALE_METHODS) == 3


def test_refresh_polar_preserves_cartesian_and_unselected_measurements():
    from types import SimpleNamespace
    existing = {"rows": [{"method": name, "measured_marker": index}
                          for index, name in enumerate(bench.SCALE_METHODS)]}
    original = list(existing["rows"])
    all_polar = bench._retained_scale_rows(existing, SimpleNamespace(refresh_polar=True, scale_method=None))
    assert all_polar == original[:1]
    one_polar = bench._retained_scale_rows(existing,
        SimpleNamespace(refresh_polar=True, scale_method="polar_a256_fp16"))
    assert one_polar == original[:1]+[original[-1]]
    assert existing["rows"] == original
    assert bench._retained_scale_rows(existing, SimpleNamespace(refresh_polar=False)) == original
    base = ["--section", "scale", "--scale-point", "256,256,3", "--resume", "--refresh-polar"]
    assert bench.parse_args(base).refresh_polar
    with pytest.raises(SystemExit):
        bench.parse_args(["--refresh-polar"])
    with pytest.raises(SystemExit):
        bench.parse_args(base+["--scale-method", "cartesian_a128_fp16"])


def test_prepared_polar_benchmark_measures_preparation_separately_and_checks_equivalence():
    from types import SimpleNamespace
    reference = bench.PoseShardSummary.from_scores(torch.arange(40, dtype=torch.float64).reshape(2, 20), 16)
    calls = {"prepare": 0, "score": 0}
    class PreparedScorer:
        def prepare_observations(self, particles, **options):
            assert particles is None and "topk" not in options
            calls["prepare"] += 1
            value = torch.ones(7, 9)
            return SimpleNamespace(energy=value, cross={"packed": value[:, :3]})
        def score_online_lse(self, particles, *, prepared_observations, topk, return_diagnostics=False):
            assert particles is None and topk == 16
            assert prepared_observations.energy.shape == (7, 9)
            calls["score"] += 1
            return (reference, {"prepared_observations": True}) if return_diagnostics else reference
    options = {"particle_rings": torch.zeros(2, 3, 8, dtype=torch.complex64),
               "ctf": torch.ones(2, 3, 8), "weights": 1., "shifts": torch.zeros(3, 2), "topk": 16}
    measured = bench.prepared_polar_measurement(PreparedScorer(), options, 2, reference)
    assert calls == {"prepare": 4, "score": 4}
    assert len(measured["pure_scoring_prepared"]["samples_ms"]) == 2
    assert len(measured["particle_harmonic_preparation_warmed"]["samples_ms"]) == 2
    assert measured["prepared_observation_storage_bytes"] == 7*9*4
    assert measured["prepared_scoring_workspace_increment_bytes"] is None
    assert measured["prepared_vs_strict_summary"] == {"top16_indices_equal": True,
        "top16_scores_max_absolute_difference": 0., "lse_max_absolute_difference": 0.}
    assert "not subtracted" in measured["particle_harmonic_preparation_warmed"]["measurement"]
    assert "preparation excluded" in measured["pure_scoring_prepared"]["measurement"].lower()


def test_prepared_polar_benchmark_integrates_with_real_scorer_on_cpu(tiny_problem):
    volume, grid, frames = tiny_problem
    data = bench.observations(volume, grid, frames, n=2, q=2, snr=.05, seed=918)
    scorer = bench.PolarRingScorer(volume, frames, grid, oversample=2)
    rings = scorer.resample_particles(data["images"])
    ctf = bench.evaluate_ctf(data["params"], grid.coords.flatten(0, 1), grid.box_size).reshape_as(rings.real)
    options = {"particle_rings": rings, "ctf": ctf, "shifts": data["shifts"],
               "weights": data["sigma2_fourier"].reciprocal()[:, None, None], "topk": 16}
    strict = scorer.score_online_lse(None, **options)
    measured = bench.prepared_polar_measurement(scorer, options, 1, strict)
    assert measured["prepared_observation_storage_bytes"] > 0
    assert measured["prepared_vs_strict_summary"]["top16_indices_equal"]
    assert measured["prepared_vs_strict_summary"]["top16_scores_max_absolute_difference"] == 0
    assert measured["prepared_vs_strict_summary"]["lse_max_absolute_difference"] == 0


def test_benchmark_cli_rejects_repository_outputs_and_unknown_sweep_points():
    with pytest.raises(SystemExit):
        bench.parse_args(["--output", str(bench.ROOT/"benchmark.json")])
    with pytest.raises(SystemExit):
        bench.parse_args(["--report", str(bench.ROOT/"report.md")])
    with pytest.raises(SystemExit):
        bench.parse_args(["--scale-point", "2,3,1"])
    with pytest.raises(SystemExit):
        bench.parse_args(["--scale-method", "polar_a256_fp16"])


def test_structural_residency_counts_half_plane_and_parity_compressed_cross_bank():
    table = bench.structural_residency()
    rows = {row["views"]: row for row in table["rows"]}
    assert set(rows) == {256, 1024, 4096, 16384}
    modes = len(bench.fourier_coordinates(256, 108))
    row = rows[4096]
    assert row["cartesian_a128_complex64_bytes"] == 4096*128*modes*8
    assert row["cartesian_a256_complex64_bytes"] == 2*row["cartesian_a128_complex64_bytes"]
    assert row["cartesian_a128_complex_fp16_bytes"] == row["cartesian_a128_complex64_bytes"]//2
    assert row["cartesian_a256_complex_fp16_bytes"] == row["cartesian_a128_complex64_bytes"]
    assert row["cartesian_a128_packed_cross_energy_fp16_bytes"] == 4096*128*modes*6
    assert row["cartesian_a128_packed_cross_energy_fp32_bytes"] == 4096*128*modes*12
    assert row["polar_active_cross_complex_fp16_bytes"] == 4096*108*64*4
    assert row["polar_active_cross_complex_fp32_bytes"] == 4096*108*64*8
    assert row["polar_active_energy_complex_fp32_bytes"] == 4096*108*127*8
    assert "must not be presented as total" in table["definitions"]


def test_tensor_storage_counts_aliases_only_once():
    data = torch.randn(7, 9)
    other = data.clone()
    assert bench.tensor_storage_bytes({"whole": data, "slice": data[:, :1],
        "nested": (other, [data])}) == 2*data.untyped_storage().nbytes()


def test_scorer_storage_does_not_materialize_diagnostic_energy_spectrum():
    from types import SimpleNamespace
    class CompactScorer:
        def __init__(self):
            self._g = torch.zeros((4, 8, 3), dtype=torch.complex64)
            self._h_even = torch.zeros_like(self._g)
            self._cross_bank = {"packed": torch.view_as_real(self._g)}
            self._energy_bank = {"packed": torch.view_as_real(self._h_even)}
            self.grid = SimpleNamespace(coords=torch.zeros(8, 16, 2))
        @property
        def _h(self):
            pytest.fail("residency must not allocate the lazy diagnostic spectrum")
    scorer = CompactScorer()
    measured = bench.scorer_storage(scorer)
    assert measured["harmonic_bank_bytes"] == 2*scorer._g.untyped_storage().nbytes()
    assert measured["energy_harmonic_source_bytes"] == scorer._h_even.untyped_storage().nbytes()
    assert measured["scorer_tensor_storage_bytes"] == measured["harmonic_bank_bytes"]+scorer.grid.coords.untyped_storage().nbytes()


def test_scorer_storage_does_not_decode_lazy_compact_cross_source():
    from types import SimpleNamespace
    class CompactScorer:
        def __init__(self):
            self._cross_bank = {"packed": torch.zeros(4, 8, 6, dtype=torch.float16)}
            self._energy_bank = {"packed": torch.zeros(4, 8, 6, dtype=torch.float16)}
            self.grid = SimpleNamespace(coords=torch.zeros(8, 16, 2))
        def __getattr__(self, name):
            if name in ("_g", "_h_even"):
                pytest.fail("residency must not decode a discarded harmonic source")
            raise AttributeError(name)
    scorer = CompactScorer()
    measured = bench.scorer_storage(scorer)
    assert measured["cross_harmonic_source_bytes"] == 0
    assert measured["energy_harmonic_source_bytes"] == 0
    assert measured["harmonic_bank_bytes"] == 2*4*8*6*2


def test_layer_a_metrics_separates_dense_error_returned_values_and_top16_set():
    oracle = torch.arange(40, dtype=torch.float64).reshape(2, 2, 2, 5)
    exact = bench.PoseShardSummary.from_scores(oracle.flatten(1), 16)
    same = bench.layer_a_metrics(oracle, exact, oracle, 1e-13)
    assert same["all_required_checks_pass"]
    assert same["relative_score_l2_error"] == 0
    assert same["online_selected_score_relative_l2_error"] == 0
    assert same["top16_set_overlap_percent"] == 100
    changed_dense = bench.layer_a_metrics(oracle+1, exact, oracle, 1e-5)
    assert not changed_dense["dense_relative_l2_pass"]
    assert changed_dense["online_selected_relative_l2_pass"]
    corrupted = bench.PoseShardSummary(exact.top_scores+1, exact.top_indices, exact.lse)
    changed_online = bench.layer_a_metrics(oracle, corrupted, oracle, 1e-5)
    assert changed_online["dense_relative_l2_pass"]
    assert not changed_online["online_selected_relative_l2_pass"]
    shifted_ids = exact.top_indices.clone()
    shifted_ids[:, -1] = 0
    shifted = bench.PoseShardSummary(oracle.flatten(1).gather(1, shifted_ids), shifted_ids, exact.lse)
    changed_set = bench.layer_a_metrics(oracle, shifted, oracle, 1e-13)
    assert changed_set["online_selected_relative_l2_pass"]
    assert not changed_set["top16_set_pass"]


def test_canonical_layer_a_dimensions_and_thresholds_without_large_allocation(monkeypatch):
    from types import SimpleNamespace
    observed = {}
    class StopAfterConfiguration(Exception):
        pass
    def fake_density(xyz, electrons, d, device, dtype):
        pytest.fail("canonical algebra gate must not build an unrelated 3D volume")
    def fake_grid(d, **kwargs):
        observed["grid"] = (d, kwargs)
        raise StopAfterConfiguration
    monkeypatch.setattr(bench, "density", fake_density)
    monkeypatch.setattr(bench, "PolarRingGrid", fake_grid)
    with pytest.raises(StopAfterConfiguration):
        bench.canonical_layer_a(None, None, SimpleNamespace(device="cpu"))
    assert observed["grid"] == (256, {"bandlimit": 63, "n_phi": 256, "n_rings": 108,
        "radius": 108, "device": "cpu", "dtype": torch.float64})
    assert bench.parse_args(["--section", "layer-a-scale"]).section == "layer-a-scale"


def test_view_tile_id_remapping_and_global_lse_are_exact():
    scores = torch.arange(2*3*5*4, dtype=torch.float64).reshape(2, 3, 5, 4).sin()
    full = bench.PoseShardSummary.from_scores(scores.flatten(1), 16)
    result = None
    for lo, hi in ((0, 2), (2, 5)):
        part = bench.PoseShardSummary.from_scores(scores[:, :, lo:hi].flatten(1), 16)
        part = bench.remap_tile_summary(part, views_offset=lo*4, tile_poses=(hi-lo)*4, full_poses=5*4)
        result = part if result is None else bench.merge_pose_shard_topk_lse(result, part, 16)
    torch.testing.assert_close(result.top_scores, full.top_scores, rtol=0, atol=0)
    torch.testing.assert_close(result.lse, full.lse, rtol=1e-15, atol=0)
    assert torch.equal(result.top_indices, full.top_indices)


def test_tiled_cartesian_measurement_scores_all_actual_tiles_and_reslices(tiny_problem, monkeypatch):
    from types import SimpleNamespace
    volume, grid, frames = tiny_problem
    data = bench.observations(volume, grid, frames, n=2, q=2, snr=.05, seed=56)
    rotations = grid.rotations(frames)[:, ::4]
    calls = []
    gather = bench.gather_bank
    def recorded_gather(volume, rotations, coords, chunk):
        calls.append(len(rotations))
        return gather(volume, rotations, coords, chunk)
    monkeypatch.setattr(bench, "gather_bank", recorded_gather)
    args = SimpleNamespace(cartesian_view_tile=2, repeats=1, rotation_chunk=3)
    measurement, actual = bench.cartesian_tiled_measurement(volume, data, rotations, torch.float32, args)
    reference = bench.CartesianGemm(gather(volume, rotations.flatten(0, 1), data["coords"], 3), data, torch.float32).score()
    assert calls == [8, 4, 8, 4]
    assert measurement["all_views_measured"] is True
    assert measurement["end_to_end_includes_mandatory_reslicing"] is True
    assert measurement["tile_count"] == 2
    torch.testing.assert_close(actual.top_scores, reference.top_scores, rtol=3e-6, atol=3e-5)
    torch.testing.assert_close(actual.lse, reference.lse, rtol=3e-6, atol=3e-5)
    assert torch.equal(actual.top_indices, reference.top_indices)


def test_single_pass_cartesian_measures_every_tile_in_each_complete_pass(tiny_problem, monkeypatch):
    from types import SimpleNamespace
    volume, grid, frames = tiny_problem
    data = bench.observations(volume, grid, frames, n=2, q=2, snr=.05, seed=182)
    rotations = grid.rotations(frames)[:, ::4]
    calls = []
    gather = bench.gather_bank
    def recorded_gather(volume, rotations, coords, chunk):
        calls.append(rotations.clone())
        return gather(volume, rotations, coords, chunk)
    monkeypatch.setattr(bench, "gather_bank", recorded_gather)
    args = SimpleNamespace(cartesian_view_tile=2, repeats=2, rotation_chunk=3,
                           single_pass_cartesian=True)
    measurement, actual = bench.cartesian_tiled_measurement(volume, data, rotations, torch.float32, args)
    # Two distinct shapes are warmed, then each actual tile is re-sliced once
    # per complete pass. The partial final tile cannot silently disappear.
    expected_tiles = [rotations[:2].flatten(0, 1), rotations[2:].flatten(0, 1)]
    assert [len(tile) for tile in calls] == [8, 4, 8, 4, 8, 4]
    for actual_tile, expected_tile in zip(calls, expected_tiles*3):
        torch.testing.assert_close(actual_tile, expected_tile, rtol=0, atol=0)
    assert measurement["single_pass_cartesian"] is True
    assert measurement["warmup_in_timed_pass"] is False
    assert measurement["warmup_tile_count"] == 2
    assert measurement["measured_gather_calls"] == measurement["measured_scoring_calls"] == 4
    assert measurement["all_views_measured"]
    assert measurement["end_to_end_includes_mandatory_reslicing"]
    assert "same-pass segmented" in measurement["timing_phases"]["scoring_online"]
    assert "overhead" in measurement["end_to_end"]["measurement"]
    for pure, total, gather_ms, pack_ms in zip(measurement["scoring_online"]["samples_ms"],
            measurement["end_to_end"]["samples_ms"], measurement["reference_gather_samples_ms"],
            measurement["operand_preparation_samples_ms"]):
        assert pure > 0 and gather_ms > 0 and pack_ms > 0
        assert total >= pure+gather_ms+pack_ms
    reference = bench.CartesianGemm(gather(volume, rotations.flatten(0, 1), data["coords"], 3), data, torch.float32).score()
    torch.testing.assert_close(actual.top_scores, reference.top_scores, rtol=3e-6, atol=3e-5)
    torch.testing.assert_close(actual.lse, reference.lse, rtol=3e-6, atol=3e-5)
    assert torch.equal(actual.top_indices, reference.top_indices)
    assert bench.parse_args(["--single-pass-cartesian"]).single_pass_cartesian
    assert not bench.parse_args([]).single_pass_cartesian


def test_kl_diagnostic_quantiles_and_signal_norm_correlation():
    cart = torch.tensor([[0., 1.], [2., -1.], [3., 0.], [0., 0.]], dtype=torch.float64)
    polar = cart*torch.tensor([[.5], [1.5], [.7], [1.]])
    norm = torch.tensor([1., 4., 2., 3.], dtype=torch.float64)
    diagnostic = bench.kl_diagnostic(cart, polar, norm, norm/5)
    p, q = cart.softmax(-1), polar.softmax(-1)
    expected = (p*(p.log()-q.log())).sum(-1)
    assert diagnostic["kl_nats"] == pytest.approx(bench.scalar_summary(expected), abs=1e-14)
    assert diagnostic["pearson_kl_vs_ctf_signal_norm"] == pytest.approx(float(torch.corrcoef(torch.stack((expected, norm)))[0, 1]))
    assert diagnostic["per_particle_kl_nats"] == pytest.approx(expected.tolist(), abs=1e-14)
    assert bench.correlation(torch.ones(3), torch.arange(3)) is None


def test_cubic_rolloff_probe_converges_with_oversampling():
    rows = bench.cubic_transfer_diagnostic()["rows"]
    for frequency in (.25, .5, .75, 1.):
        selected = [row for row in rows if row["original_grid_omega_over_pi"] == frequency]
        assert [row["oversample"] for row in selected] == [1, 2, 3, 4]
        errors = [row["mean_squared_error_from_unity"] for row in selected]
        assert errors == sorted(errors, reverse=True)
        assert selected[-1]["minimum_amplitude"] > selected[0]["minimum_amplitude"]


def test_bounded_resume_preserves_completed_method_rows(tmp_path, monkeypatch):
    output, report = tmp_path/"resume.json", tmp_path/"resume_report.md"
    monkeypatch.setattr(bench, "EXTERNAL", tmp_path)
    monkeypatch.setattr(bench, "atomic_model", lambda *a: (None, None, {"sha256": "test", "source": "test", "is_pka_structure": True}))
    monkeypatch.setattr(bench, "report_md", lambda result: "external test report")
    monkeypatch.setattr(bench, "residency_table", lambda result: {})
    def fake_point(xyz, electrons, args, n, v, q, *, existing, checkpoint):
        rows = list((existing or {}).get("rows", []))+[{"method": args.scale_method}]
        point = {"N": n, "V": v, "Q": q, "rows": rows, "complete": False}
        checkpoint(point)
        return point
    monkeypatch.setattr(bench, "scale_point", fake_point)
    base = ["--device", "cpu", "--section", "scale", "--scale-point", "256,256,3",
            "--output", str(output), "--report", str(report)]
    bench.main(base+["--scale-method", "cartesian_a128_fp16"])
    bench.main(base+["--scale-method", "polar_a256_fp16", "--resume"])
    import json
    result = json.loads(output.read_text())
    assert [row["method"] for row in result["scale_sweep"]["points"][0]["rows"]] == ["cartesian_a128_fp16", "polar_a256_fp16"]
    assert len(result["execution_history"]) == 2
    assert result["completion"]["completed_scale_points"] == 0
    assert len(result["completion"]["missing_scale_points"]) == 8


def test_kl_report_interpretation_follows_measured_direction_and_diagnostics():
    section = {"particles": 32, "snr_results": []}
    for snr, means in ((.05, (1., 2., 2.02)), (.01, (2., 3., 3.03))):
        rows = []
        for oversample, mean in zip((1, 2, 4), means):
            rows.append({"oversample": oversample, "kl_nats": {"mean": mean},
                "area_normalized_diagnostic": {"kl_nats": {"mean": mean+.0001}},
                "pearson_kl_vs_ctf_signal_norm": .2,
                "low_signal_quartile_mean_kl": .9*mean,
                "other_particles_mean_kl": 1.03*mean,
                "top_kl_quartile_in_low_signal_quartile_fraction": .25,
                "particle_norm_relative_to_4x": {1: .83, 2: .98, 4: 1.}[oversample],
                "template_norm_relative_to_4x": {1: .994, 2: .9996, 4: 1.}[oversample]})
        section["snr_results"].append({"snr": snr, "rows": rows,
            "area_normalization": {"cartesian_over_polar": 1.0011},
            "cubic_kernel_rolloff": {"rows": [{"oversample": os,
                "original_grid_omega_over_pi": 1., "mean_amplitude": amplitude}
                for os, amplitude in ((1, .626), (2, .940), (4, .996))]}})
    interpretation = "\n".join(bench.posterior_kl_interpretation(section))
    assert "did not lower mean KL" in interpretation
    assert "(+102.00%)" in interpretation
    assert "1.001100000 area multiplier" in interpretation
    assert "Each mean changes by less than 1%" in interpretation
    assert "does not support a simple low-signal-tail explanation" in interpretation
    assert "mean amplitude 0.626000, 0.940000, and 0.996000" in interpretation
    assert "do not isolate" in interpretation
    assert "seeded N=32 cohort" in interpretation
    for sample in section["snr_results"]:
        sample["rows"][-1]["kl_nats"]["mean"] = .5
        sample["rows"][1]["top_kl_quartile_in_low_signal_quartile_fraction"] = .5
    improved = "\n".join(bench.posterior_kl_interpretation(section))
    assert "lowered mean KL in each measured SNR condition" in improved
    assert "did not lower mean KL" not in improved
    assert "does not support a simple low-signal-tail explanation" not in improved


def test_sampled_cartesian_never_walks_all_large_view_tiles(monkeypatch):
    from types import SimpleNamespace
    calls = []
    def gather(volume, rotations, coords, chunk):
        calls.append(len(rotations))
        return torch.zeros((len(rotations), 1), dtype=torch.complex64)
    class Model:
        backend = "fake vendor path"
        def __init__(self, slices, data, dtype, chunk):
            self.poses = len(slices)
        def score(self):
            return bench.PoseShardSummary.from_scores(torch.arange(self.poses).float()[None], 16)
    monkeypatch.setattr(bench, "gather_bank", gather)
    monkeypatch.setattr(bench, "CartesianGemm", Model)
    rotations = torch.zeros((16384, 128, 3, 3))
    volume = torch.zeros((4, 4, 3), dtype=torch.complex64)
    data = {"coords": torch.zeros((18000, 2))}
    args = SimpleNamespace(cartesian_view_tile=8, rotation_chunk=256)
    measured, _ = bench.sampled_cartesian_measurement(volume, data, rotations, torch.float16, args)
    assert calls == [8*128]*8  # two warmups plus six actual complete tiles
    assert measured["measurement_mode"] == "sampled (6/2048 tiles)"
    assert measured["unchunked_status"] == "VRAM_OVERFLOW"
    assert measured["required_full_bank_gb"] == pytest.approx(16384*128*18000*6/1e9)
    assert not measured["all_views_measured"]
    for key in ("scoring_online", "end_to_end"):
        metric = measured[key]
        assert metric["estimated_total_ms"] == pytest.approx(metric["tile_median_ms"]*2048)


def test_scaling_fit_reports_intercept_slope_and_both_throughputs():
    points = []
    for n, v, q in bench.SCALE_POINTS:
        rows = []
        for method in bench.SCALE_METHODS:
            measurement = {"median_ms": 2.+5e-6*n*v}
            rows.append({"method": method, "pure_scoring_prepared": measurement,
                         "end_to_end": measurement, "measurement_mode": "sampled (6/32 tiles)"})
        points.append({"N": n, "V": v, "Q": q, "rows": rows})
    fits = bench.scaling_fits(points)
    assert len(fits) == 6
    for fit in fits:
        assert fit["points"] == 8
        assert fit["fixed_overhead_ms"] == pytest.approx(2.)
        assert fit["slope_ns_per_particle_view"] == pytest.approx(5.)
        assert fit["asymptotic_mview_particles_per_second"] == pytest.approx(200.)
        expected = 3*(256 if fit["method"].startswith("polar_") else 128)*200.
        assert fit["asymptotic_mpose_particles_per_second"] == pytest.approx(expected)
        assert fit["r_squared"] == pytest.approx(1.)
        assert fit["contains_sampled_estimates"]


def test_fast_fp64_oracles_match_independent_pointwise_residuals(tiny_problem):
    volume, grid, frames = tiny_problem
    data = bench.observations(volume, grid, frames, n=2, q=2, snr=.05, seed=625)
    rotations = grid.rotations(frames).flatten(0, 1)
    slices = bench.gather_bank(volume, rotations, data["coords"], 8)
    expected = _pointwise_cartesian_scores(slices, data)
    actual = bench.cartesian_oracle(volume, data, rotations, 1, chunk=8)
    torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-13)

    scorer = bench.PolarRingScorer(volume, frames, grid, oversample=2)
    y = scorer.resample_particles(data["images"])
    c = bench.evaluate_ctf(data["params"], grid.coords.flatten(0, 1), grid.box_size).reshape_as(y.real)
    actual = bench.polar_roll_oracle(scorer, y, c, data["shifts"], data["sigma2_fourier"])
    phase = bench.phases(grid.coords.flatten(0, 1), data["shifts"], grid.box_size).reshape(2, 2, grid.n_rings, grid.n_phi)
    aligned = y[:, None]*phase
    expected = torch.empty_like(actual)
    for angle in range(grid.n_phi):
        for view, template in enumerate(scorer.template_rings):
            predicted = c*torch.roll(template, -angle, -1)
            residual = (aligned-predicted[:, None]).abs().square()-aligned.abs().square()
            expected[:, :, view, angle] = -.5*(residual*grid.quadrature_weights).sum((-1, -2))/data["sigma2_fourier"][:, None]
    torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-13)

def test_scaling_inputs_reuse_current_particle_cohort_across_views(monkeypatch):
    from types import SimpleNamespace
    calls = {"density": 0, "grid": 0, "observations": []}
    volume = object()
    source_frames = object()
    class Grid:
        def __init__(self, *args, **kwargs):
            calls["grid"] += 1
        def fibonacci_frames(self, count):
            assert count == 256
            return source_frames
    def make_density(*args):
        calls["density"] += 1
        return volume
    def make_observations(vol, grid, frames, n, q, snr, seed):
        assert vol is volume and frames is source_frames
        calls["observations"].append((n, q, snr, seed))
        return {"particles": n, "marker": object()}
    monkeypatch.setattr(bench, "density", make_density)
    monkeypatch.setattr(bench, "PolarRingGrid", Grid)
    monkeypatch.setattr(bench, "observations", make_observations)
    args = SimpleNamespace(device="cpu", seed=416)
    first = bench._scaling_inputs(None, None, args, 256, 3)
    for _ in range(3):
        same = bench._scaling_inputs(None, None, args, 256, 3)
        assert all(a is b for a, b in zip(first, same))
    second = bench._scaling_inputs(None, None, args, 1000, 3)
    assert second[0] is first[0] and second[1] is first[1]
    assert second[2] is not first[2]
    assert args._scale_input_cache["data"] is second[2]
    assert calls == {"density": 1, "grid": 1,
                     "observations": [(256, 3, .01, 417), (1000, 3, .01, 417)]}


def test_analytic_canonical_model_retains_energy_band_and_friedel_parity(tiny_problem):
    _, grid, _ = tiny_problem
    model = bench._canonical_prepared_model(grid, 729)
    rings = model.template_rings
    torch.testing.assert_close(rings[..., grid.n_phi//2:], rings[..., :grid.n_phi//2].conj(),
                               rtol=1e-13, atol=1e-13)
    energy = torch.fft.rfft(rings.abs().square(), dim=-1)
    actual = model._h_even.permute(2, 1, 0)
    torch.testing.assert_close(actual, energy[..., :2*grid.bandlimit+1:2], rtol=0, atol=0)
    assert actual.shape[-1] == grid.bandlimit+1
    y, ctf, shifts, variance = bench._canonical_ring_observations(model, .05, 729)
    assert y.shape == (4, grid.n_rings, grid.n_phi)
    assert shifts.shape == (4, 3, 2)
    assert bool((variance > 0).all())
    torch.testing.assert_close(y[..., grid.n_phi//2:], y[..., :grid.n_phi//2].conj(),
                               rtol=1e-12, atol=1e-12)
