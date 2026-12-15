"""Synthetic-only ROCm queue regression and opt-in production-shape stress."""
import os

import pytest
import torch

from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires ROCm")


def test_queue_fences_preserve_exact_summary(monkeypatch):
    from test_polar_online import problem

    scorer, y, shifts, ctf, weights = problem(torch.float32, "cuda")
    scorer.matrix_dtype = torch.float16
    scorer._prepare_harmonic_caches()
    prepared = scorer.prepare_observations(None, particle_rings=y, shifts=shifts,
        ctf=ctf, weights=weights, shift_chunk_size=1)
    kwargs = dict(prepared_observations=prepared, view_chunk_size=1,
                  topk=15, gumbel_seed=923, return_diagnostics=True)
    fenced, diag = scorer.score_online_lse(None, **kwargs)
    assert diag["score_chunks"] == 35 and diag["queue_flushes"] == 3
    # This tiny baseline is safe without fences; all arithmetic stays identical.
    with monkeypatch.context() as patch:
        patch.setattr(torch.version, "hip", None)
        baseline, info = scorer.score_online_lse(None, **kwargs)
    assert info["queue_flushes"] == 0
    for name in ("top_indices", "top_scores", "lse", "ht_weights"):
        torch.testing.assert_close(getattr(fenced, name), getattr(baseline, name),
                                   rtol=0, atol=0)


@pytest.mark.skipif(os.environ.get("CRYOEM_ROCM_STRESS") != "1",
                    reason="opt in to 12 production-shape scoring calls")
def test_production_shape_twelve_consecutive_scores():
    # No particle files, reconstruction, or external template is used.
    gen = torch.Generator(device="cuda").manual_seed(731)
    volume = torch.fft.rfftn(torch.randn((128, 128, 128), device="cuda",
                                        generator=gen)) / 128**1.5
    grid = PolarRingGrid(128, radius=16, n_rings=32, bandlimit=63,
                         n_phi=256, device="cuda")
    scorer = PolarRingScorer(volume, grid=grid, n_views=2048,
                             matrix_dtype=torch.float16)
    particles = torch.randn((96, 32, 256), device="cuda",
                            dtype=torch.complex64, generator=gen)
    axis = torch.arange(-16, 17, device="cuda") * 1.5
    shifts = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    prior = -shifts.square().sum(-1)/200
    prior -= prior.logsumexp(0)
    prepared = scorer.prepare_observations(None, particle_rings=particles,
                                           shifts=shifts, shift_chunk_size=25)
    for step in range(12):
        summary, info = scorer.score_online_lse(None, prepared_observations=prepared,
            shift_log_prior=prior, view_chunk_size=256, topk=15,
            gumbel_seed=step, return_diagnostics=True)
        torch.cuda.synchronize()
        assert info["score_chunks"] == 352
        assert info["queue_flushes"] == 22
        assert info["fused_dft_online"] and info["peak_score_elements"] == 0
        assert torch.isfinite(summary.lse).all()
        assert torch.isfinite(summary.ht_weights).all()
        assert ((summary.top_indices >= 0) &
                (summary.top_indices < 1089*2048*256)).all()
