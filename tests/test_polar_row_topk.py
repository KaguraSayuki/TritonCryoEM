"""Exact deterministic row selection and logical view grouping."""
import pytest
import torch

from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer, triton


if triton is not None:
    import triton.language as tl
    from triton_cryoem._polar_row_topk import _synthesize
    from triton_cryoem.polar_ring_fft import _polar_synthesize_rows

    @triton.jit
    def _sample_scores(C, E, F, P, OUT, BM: tl.constexpr, MIRROR: tl.constexpr):
        rows = tl.program_id(0)*BM + tl.arange(0, BM)
        if MIRROR:
            score = _synthesize(C, E, F, P, 0, rows, 0, 4, 64, 256, 256, .7, True, 4, 1, True)
        else:
            score = _polar_synthesize_rows(C, E, F, P, 0, rows, rows < 256, 4, 64, 64, 256,
                                            .7, False, BM, 128, 256*64, 64, 1, 0, True, 4, 1)
        tl.store(OUT + rows[:, None]*256 + tl.arange(0, 256)[None, :], score)


def _gfx1201():
    return bool(triton is not None and torch.version.hip and torch.cuda.is_available() and
                torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1201")


@pytest.mark.skipif(not _gfx1201(), reason="optimized for gfx1201")
def test_mirror_each_score_against_original_synthesis():
    if not getattr(getattr(getattr(triton, "knobs", None), "language", None),
                   "default_fp_fusion", False):
        pytest.skip("the mirror path requires FP fusion")
    scorer, _, _ = _problem("cuda", 64)
    f = torch.nn.functional.pad(scorer._synthesis_basis.half(), (0, 0, 0, 1))
    assert torch.equal(f[:64, 1:128], f[:64, 129:].flip(1))
    gen = torch.Generator().manual_seed(7)
    c = torch.randn(64, 256, 2, generator=gen)
    c *= torch.exp2(torch.linspace(-30., 30., 256))[None, :, None]
    c[:, :5] = 0.
    c[1, 1, 0], c[1, 2, 0] = 1.e5, -1.e5
    c[63, 3, 1], c[0, 4, 1] = 1.e5, 1.e30
    c = c.cuda()
    energy = torch.randn(64, 128, generator=gen).repeat(1, 2).cuda()
    energy[:5] = 0.
    prior = torch.tensor([0., 1., -2., 3.], device="cuda")
    old = torch.empty((256, 256), device="cuda")
    new = torch.empty_like(old)
    for dest, bm, mirror in ((old, 32, False), (new, 64, True)):
        coeff = c if mirror else c.transpose(0, 1).contiguous()
        basis = f if mirror else scorer._synthesis_basis
        _sample_scores[(256//bm,)](coeff, energy, basis, prior, dest, bm, mirror,
                                   num_warps=8 if mirror else 4, num_stages=1)
    assert torch.isfinite(old).all()
    assert torch.equal(old, new)
    assert torch.equal(new[0], new[4])
    assert new[1, 0] > new[1, 128] and new[2, 0] < new[2, 128]


def _problem(device, views):
    gen = torch.Generator().manual_seed(1234)
    vol = torch.fft.rfftn(torch.randn(16, 16, 16, generator=gen)).to(device)
    grid = PolarRingGrid(16, bandlimit=63, n_phi=256, n_rings=6, radius=5., device=device)
    scorer = PolarRingScorer(vol, grid=grid, n_views=views, matrix_dtype=torch.float16)
    y = torch.randn(3, 6, 256, dtype=torch.complex64, generator=gen).to(device)
    shifts = torch.randn(3, 7, 2, generator=gen).to(device)
    return scorer, y, shifts


def test_cpu_fallback_and_invalid_group():
    scorer, y, shifts = _problem("cpu", 2)
    with pytest.raises(ValueError, match="row_topk_group"):
        scorer.score_online_lse(None, particle_rings=y, row_topk_group=3)
    with pytest.raises(ValueError, match="mirror_cosine"):
        scorer.score_online_lse(None, particle_rings=y, mirror_cosine=1)
    _, info = scorer.score_online_lse(None, particle_rings=y, shifts=shifts,
                                      row_topk_group=4, mirror_cosine=True, return_diagnostics=True)
    assert info["row_topk_group"] == 0
    assert not info["mirror_cosine"]


@pytest.mark.skipif(not _gfx1201(), reason="optimized for gfx1201")
@pytest.mark.parametrize("case", ["prior", "ties", "shared"])
def test_row_selection_preserves_full_lse_and_exact_ranking(case):
    scorer, y, shifts = _problem("cuda", 256)
    prior = None
    if case == "prior":
        prior = torch.arange(21, device="cuda").view(7, 3).T.float() / 10
    if case == "shared":
        prior = torch.linspace(-2, 0, 7, device="cuda")
    prepared = scorer.prepare_observations(None, particle_rings=y, shifts=shifts,
                    shift_chunk_size=3, weights=0. if case == "ties" else .01)
    kwargs = dict(prepared_observations=prepared, view_chunk_size=64, temperature=.7,
                  shift_log_prior=prior, return_pose_marginals=True, return_diagnostics=True)
    (ref, z), base = scorer.score_online_lse(None, row_topk_group=0, **kwargs)
    (automatic, auto_z), info = scorer.score_online_lse(None, **kwargs)
    assert info["quadrant_synthesis"] and info["row_topk_group"] == 4
    (explicit, explicit_z), _ = scorer.score_online_lse(
        None, row_topk_group=8, quadrant_synthesis=True, **kwargs)
    for a, b in ((automatic.top_indices, explicit.top_indices), (automatic.lse, explicit.lse),
                 (automatic.top_scores, explicit.top_scores), (auto_z, explicit_z)):
        assert torch.equal(a, b)
    fusion = getattr(getattr(getattr(triton, "knobs", None), "language", None),
                     "default_fp_fusion", False)
    for g, mirror in ((1, False), (4, False), (4, True)):
        (summary, actual_z), info = scorer.score_online_lse(
            None, row_topk_group=g, mirror_cosine=mirror, **kwargs)
        assert info["mirror_cosine"] == bool(mirror and fusion)
        assert info["row_topk_group"] == g
        assert info["peak_score_elements"] == 3*g*16*256
        assert info["score_chunks"] * g == base["score_chunks"] == 12
        assert torch.equal(summary.top_indices, ref.top_indices)
        assert torch.equal(summary.top_scores, ref.top_scores)
        assert torch.equal(summary.lse, ref.lse)
        assert torch.equal(actual_z, z)
        if case == "ties":
            # All 16 winners must come from the same row, with ascending IDs.
            assert torch.equal(summary.top_indices, torch.arange(16, device="cuda").expand(3, 16))
            torch.testing.assert_close(summary.lse, torch.full_like(summary.lse, 7*256*256).log(),
                                       rtol=0, atol=2e-6)
