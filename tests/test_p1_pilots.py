"""The pilot policy compares two C1 maps and commits before resuming."""
import json
import math

import pytest
import torch

from benchmarks.cryoem.repro10335.p1 import pilots
from benchmarks.cryoem.repro10335.p1.__main__ import main


def test_pilot_resolves_axis_plateau_without_changing_default():
    from triton_cryoem.symmetry import _axis_trial

    # Observed when two rotations preserved the same limiting axis.
    a = .19637149085975653
    b = .19637149085975658
    options = [(.17, "current"), (a, "first"), (b, "second")]
    assert _axis_trial(options, False)[1] == "second"
    assert _axis_trial(options, True)[1] == "first"
    assert _axis_trial([(.17, "current"), (b, "first"), (a, "second")], True)[1] == "first"
    assert _axis_trial(options + [(b + 2.e-12, "better")], True)[1] == "better"


def snapshot(path, step, value, switch=0):
    path.mkdir(exist_ok=True)
    volume = torch.tensor(complex(value), dtype=torch.complex64).expand(128, 128, 65)
    torch.save(dict(V=volume, step=step, switched_after=switch,
                    symmetry="D2" if switch else "C1"), path / f"phase1_{step}.pt")


@pytest.mark.parametrize("early", [None, 0, 1])
def test_compare_only_common_c1_maps(tmp_path, monkeypatch, early):
    a, b = tmp_path / "a", tmp_path / "b"
    snapshot(a, 480, .25, 420 if early == 0 else 0)
    snapshot(b, 480, .75, 420 if early == 1 else 0)
    snapshot(a, 360, .5)
    snapshot(b, 360, .25)
    looked = []

    def prep(volume, radius):
        assert volume.device.type == "cpu" and volume.dtype == torch.complex128
        return volume, None

    monkeypatch.setattr(pilots.ed, "prep", prep)

    def detect(volume, shift, step, radius, d2_only, *, stable_axis_ties):
        assert stable_axis_ties is True
        looked.append((step, radius, d2_only))
        return dict(candidates=[dict(name="D2", score=float(volume[0, 0, 0].real))])

    monkeypatch.setattr(pilots.ed, "detect", detect)
    if early is None:
        assert pilots.select(a, b) == (1, 480, [.25, .75])
        assert looked == [(480, 18, True)] * 2
    else:
        assert pilots.select(a, b) == (0, 360, [.5, .25])
        assert looked == [(360, 16, True)] * 2


@pytest.mark.parametrize("scores, winner", [([.2, .2], 11), ([.1, .7], 111)])
def test_commit_then_finish_one_live_iterator(tmp_path, monkeypatch, scores, winner):
    events = []
    path = tmp_path / "selection.json"
    monkeypatch.setattr(pilots, "_score", lambda v, _: float(v[0, 0, 0].real))

    def start(directory, seed):
        try:
            events.append(("start", seed))
            rng = torch.Generator().manual_seed(seed)
            torch.rand(5, generator=rng)
            snapshot(directory, 480, scores[seed // 100])
            assert not path.exists()
            yield 480
            decision = json.loads(path.read_text())
            assert decision["winner"] == seed
            assert decision["score_prep_dtype"] == "complex128"
            events.append(("resume", seed))
            # The resumed generator has consumed exactly its first five draws.
            expected = torch.rand(7, generator=torch.Generator().manual_seed(seed))
            assert torch.equal(torch.rand(2, generator=rng), expected[5:])
        finally:
            events.append(("close", seed))

    selected = pilots.fit_pair(tmp_path, 11, start)
    assert selected == tmp_path / f"seed_{winner}"
    assert events == [("start", 11), ("start", 111), ("close", 122-winner),
                      ("resume", winner), ("close", winner)]
    with pytest.raises(FileExistsError):
        pilots.fit_pair(tmp_path, 11, start)


def test_fail_closed_on_bad_scores_or_inconsistent_history(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    snapshot(a, 480, .25)
    snapshot(b, 480, .25)
    monkeypatch.setattr(pilots.ed, "prep", lambda volume, radius: (volume, None))
    monkeypatch.setattr(pilots.ed, "detect",
                        lambda *args, **kwargs: dict(candidates=[dict(name="D2", score=math.nan)]))
    with pytest.raises(ValueError, match="correlation"):
        pilots.select(a, b)
    snapshot(b, 480, .9, switch=360)
    with pytest.raises(ValueError, match="symmetry"):
        pilots.select(a, b)
    snapshot(b, 480, math.nan)
    with pytest.raises(ValueError, match="Fourier"):
        pilots.select(a, b)
    with pytest.raises(ValueError, match="distinct"):
        pilots.select(a, a)


def test_aborted_second_pilot_does_not_resume_first(tmp_path):
    closed = []

    def start(directory, seed):
        try:
            if seed == 105:
                raise ArithmeticError("Bad gradient")
            yield 480
            pytest.fail("Cannot select without both pilots")
        finally:
            closed.append(seed)

    with pytest.raises(ArithmeticError):
        pilots.fit_pair(tmp_path, 5, start)
    assert set(closed) == {5, 105}
    assert not (tmp_path / "selection.json").exists()


def test_cli_keeps_pair_away_from_single_start_outputs(tmp_path, monkeypatch):
    import sys
    active = getattr(sys, "_fused_blind_guard", False)
    from benchmarks.cryoem.repro10335.p1 import runner
    assert getattr(sys, "_fused_blind_guard", False) == active
    calls = []
    monkeypatch.setattr("sys.addaudithook", lambda hook: None)
    monkeypatch.setattr("benchmarks.cryoem.repro10335.p1.__main__.load_inputs", lambda _: ())
    monkeypatch.setattr(runner, "run", lambda s, o, a, **kw: calls.append((o, kw["pilot_seed"])))
    for name in ("TRITON_CRYOEM_DATA", "TRITON_DEFAULT_FP_FUSION", "HIP_LAUNCH_BLOCKING",
                 "AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY"):
        # Track initially absent variables as well as pre-existing values.
        monkeypatch.setenv(name, "temporary")
        monkeypatch.delenv(name)
    args = ["--data", str(tmp_path)]
    main(args)
    main(args + ["--pilot-seed", "10"])
    assert calls == [(tmp_path / "phase1", None), (tmp_path / "phase1_pilots" / "10", 10)]
    with pytest.raises(SystemExit, match="2"):
        main(args + ["--pilot-seed", "-1"])


@pytest.mark.parametrize("seed", [None, 17])
def test_runner_keeps_original_single_start_and_opt_in_pair_separate(tmp_path, monkeypatch, seed):
    from contextlib import nullcontext
    from benchmarks.cryoem.repro10335.p1 import runner

    monkeypatch.setattr(torch.version, "hip", "simulated")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(runner, "_count_dispatch", lambda: nullcontext({}))
    monkeypatch.setattr(pilots, "_score", lambda v, _: float(v[0, 0, 0].real))
    events = []

    def fake_fit(source, out, arrays, ops, dispatch, pool, *, seed=runner.SEED, pause=None):
        events.append((out.name, seed, pause))
        if pause is not None:
            snapshot(out, pause, .7 if seed == 17 else .8)
            yield pause
        events.append(("finish", seed))

    monkeypatch.setattr(runner, "_fit", fake_fit)
    root = tmp_path / "output"
    winner = runner.run(tmp_path, root, (), pilot_seed=seed)
    if seed is None:
        assert winner is None and not (root / "selection.json").exists()
        assert events == [("output", runner.SEED, None), ("finish", runner.SEED)]
    else:
        assert winner == root / "seed_117"
        assert events == [("seed_17", 17, 480), ("seed_117", 117, 480), ("finish", 117)]
