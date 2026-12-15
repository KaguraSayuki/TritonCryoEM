"""Small CPU checks for the Phase 2 raw, alignment and merged map branches."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.cryoem import empiar10335_fused_refine as refine
from triton_cryoem.phase2_noise import local_band_wiener, split_noise_numerator


def maps(d=32):
    gen = torch.Generator().manual_seed(53)
    return torch.fft.rfftn(torch.randn(3, d, d, d, generator=gen), dim=(-3, -2, -1))


def test_difference_cancels_common_signal_even_at_unequal_coverage():
    s, x, y = maps().to(torch.complex128)
    a, b = torch.ones_like(s.real), torch.full_like(s.real, 11.)
    assert split_noise_numerator(s, a, b*s, b).abs().max() < 1e-10
    n = split_noise_numerator(s+x, a, b*s+b.sqrt()*y, b)
    assert (n.norm()/(x+b.sqrt()*y).norm()).item() == pytest.approx(1., abs=.03)
    b[:, 1] = 0
    assert not split_noise_numerator(s, a, s, b)[:, 1].count_nonzero()


@pytest.mark.parametrize("group_name", ["C1", "D2"])
def test_split_solve_matches_original_raw_update(group_name):
    s, x, y = maps().to(torch.complex128)
    d = len(s)
    a, b = torch.ones_like(s.real), torch.full_like(s.real, 3.)
    def stats(num, den):
        return SimpleNamespace(D=d, device=s.device, finalize_fp64=lambda: (num, den))
    group = refine.build_point_group(group_name, device="cpu")
    args = dict(tau=torch.ones(d//2+1), radius=13., native_size=d, group=group)
    raw = refine._wiener(stats(4*s+x+y, a+b), **args)
    estimate, proxy = refine._wiener(stats(s+x, a), second=stats(3*s+y, b), **args)
    torch.testing.assert_close(estimate, raw)
    assert proxy.isfinite().all() and proxy.norm() > 0
    filtered, _ = local_band_wiener(estimate, proxy, radius=13., protected_radius=5.)
    if group_name == "D2":
        projected = refine._symmetrize(filtered, group, 13.)
        assert (filtered-projected).norm() < 1e-5*filtered.norm()


def test_noiseless_partition_and_exact_band_limits():
    v, n, _ = maps(48)
    before = v.clone()
    r = refine.radial_grid(48)
    out, stats = local_band_wiener(v, n*1e-8, radius=20.25, protected_radius=5.)
    assert len(stats) > 1
    assert (out-v*(r <= 20.25)).norm() < 1e-6*v.norm()
    assert torch.equal(out[r <= 5.], v[r <= 5.])
    assert not out[r > 20.25].count_nonzero()
    assert torch.equal(before, v)
    assert torch.equal(local_band_wiener(v, n, radius=5., protected_radius=5.)[0], v*(r <= 5.))


def test_independent_noise_is_attenuated_and_signed_signal_preserved():
    x, y, z = maps(48)
    r = refine.radial_grid(48)
    high = (r > 8.) & (r <= 21.)
    kwargs = dict(radius=21., protected_radius=5.)
    out, _ = local_band_wiener(x, y, **kwargs)
    assert out[high].norm() < .25*x[high].norm()
    signal = 3*z
    better, _ = local_band_wiener(signal+x, y, **kwargs)
    reverse, _ = local_band_wiener(-signal-x, -y, **kwargs)
    torch.testing.assert_close(better, -reverse)
    assert (better-signal)[high].norm() < x[high].norm()
    assert better[high].norm() > .85*signal[high].norm()


def test_split_is_replayable_and_confined_to_its_half():
    ids = torch.arange(1, 234, 2)
    a = refine._split_order(ids, 32)
    assert torch.equal(a, refine._split_order(ids, 32))
    assert torch.equal(a.sort().values, ids)
    with pytest.raises(ValueError, match="two batches"):
        refine._split_order(ids[:20], 32)


def test_reject_noise_control_resume_mismatch(tmp_path):
    path = tmp_path/"step.pt"
    torch.save(dict(centering_version=refine._CENTERING_VERSION, done=True), path)
    with pytest.raises(ValueError, match="noise-control"):
        refine.global_pass(*([None]*8), radius=40, views=16, shift_step=1., wide=False,
                           anchor={}, timer=None, path=path, batch=16, alignment_out=maps()[0])


@pytest.mark.parametrize("split", [True, False])
def test_resume_separates_raw_and_alignment_maps(tmp_path, split):
    path = tmp_path/"resume.pt"
    raw, reference, dst = maps()
    radius = 40 if split else refine.D*refine.PIXEL/6
    spec = dict(version=1, batch=16, radius=radius) if split else None
    r, s = torch.eye(3)[None], torch.tensor([[1., 3.]])
    torch.save(dict(centering_version=refine._CENTERING_VERSION, done=True, R=r, S=s,
                    split_noise=spec, V=raw, V_alignment=reference if split else None,
                    info={}), path)
    recovered = torch.zeros_like(s)
    out, _ = refine.global_pass(raw, torch.tensor([0]), None, None, torch.zeros_like(r),
                                recovered, None, None, radius=radius, views=16, shift_step=1.,
                                wide=False, anchor={}, timer=None, path=path, batch=16,
                                alignment_out=dst)
    assert torch.equal(recovered, s)
    assert torch.equal(out, raw)
    assert torch.equal(dst, reference if split else raw)


def test_fourth_pass_resume_restores_bank_and_rejects_old_single_peak(tmp_path):
    path = tmp_path/"fourth.pt"
    raw, reference, dst = maps()
    ids = torch.tensor([2, 0])
    group = refine.build_point_group("D2", device="cpu")
    bank = torch.zeros(3, 4, 3)
    saved = dict(centering_version=refine._CENTERING_VERSION, done=True, V=raw,
                 V_alignment=reference, split_noise=dict(version=1, batch=32, radius=36.),
                 R=torch.eye(3).repeat(2, 1, 1), S=torch.tensor([[3., 1.], [0., -2.]]),
                 symmetry_group=group, peak_round=4, shift_peaks=torch.randn(2, 4, 3), info={})
    shifts = torch.zeros(3, 2)
    def resume():
        return refine.global_pass(raw, ids, None, None, torch.zeros(3, 3, 3), shifts,
                                  None, None, radius=36., views=8192, shift_step=.75, wide=False,
                                  anchor={}, group=group, timer=None, path=path, batch=32,
                                  alignment_out=dst, **refine.peak_pass_options(bank, 4))
    torch.save(saved, path)
    resume()
    torch.testing.assert_close(bank[ids], saved["shift_peaks"])
    torch.testing.assert_close(shifts[ids], saved["S"])
    assert not bank[1].any() and torch.equal(dst, reference)
    torch.save(dict(saved, peak_round=0, shift_peaks=None), path)
    with pytest.raises(ValueError, match="translation peak checkpoint"):
        resume()
