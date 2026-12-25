"""Hardware-independent search, correctness gates, cache isolation and live operators."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import triton_cryoem as tc
from triton_cryoem import autotune as at
from triton_cryoem._schedule import Hardware, Shape, candidates, faster


def plans(hw, shape=None, limit=64 << 20, preserve=False):
    shape = shape or Shape(320, 1024, 64, True)
    return candidates(hw, shape, partial_limit=limit, preserve_scores=preserve)


@pytest.mark.parametrize(
    "d,k", [(4, 3), (64, 1501), (128, 6227), (192, 14173), (256, 25309), (320, 39691)]
)
def test_compact_counts(d, k):
    assert Shape(d, 17, 3, False).k == k


@pytest.mark.parametrize(
    "backend,cache,lanes,center",
    [
        ("cuda", 32, 32, 2048),
        ("xpu", 18, 16, 1024),
        ("cuda", 96, 32, 6144),
        ("hip", 64, 64, 4096),
        ("cuda", 0, 0, 1024),
    ],
)
def test_unknown_devices(backend, cache, lanes, center):
    hw = Hardware(backend, units=120, cache=cache << 20, lanes=lanes)
    e, m = plans(hw)
    assert next(v["width"] for v in e.values() if "width" in v) == center
    assert {"public", "scatter", "gather"} <= set(m)
    assert any("config" in v for v in m.values())
    assert any(v["tile"][3] == 1 for v in e.values() if "tile" in v)
    if backend == "hip":
        assert all(v["tile"][5] == 1 for v in e.values() if "tile" in v)
    if lanes == 16:
        assert not any("16x16-w2" in name for name in e)


@pytest.mark.parametrize("backend", ["cuda", "xpu", "mps", "hip"])
def test_partial_limits_and_reduction_policy(backend):
    hw = Hardware(backend, units=96, lanes=32, max_threads=128)
    e, _ = plans(hw, limit=0)
    for cfg in e.values():
        assert "width" not in cfg
        if backend == "mps":
            assert cfg.get("splits", 1) == 1
        elif "tile" in cfg:
            assert cfg["tile"][3] == 1 and cfg["tile"][4] <= 4
    strict, m = plans(hw, preserve=True)
    assert strict == {"public": {}}
    assert len(m) > 1


def test_sparse_small_grid_and_index_limits():
    e, m = plans(Hardware("cuda", units=168, lanes=32), Shape(192, 5, 97, False))
    assert any(v["tile"][3] > 1 for v in e.values() if "tile" in v)
    assert not any("width" in v for v in e.values())
    assert not any("config" in v for v in m.values())
    assert plans(Hardware("cuda"), Shape(320, 100_000, 64, False)) == (
        {"public": {}},
        {"public": {}},
    )
    with pytest.raises(ValueError):
        Shape(17, 1, 1, True)


def test_acceptance_requires_real_consistent_gain():
    base = [10] * 8
    assert faster(base, [8, 11, 9, 9, 9, 8, 11, 8])
    for trial in ([9.9] * 8, [2] * 5 + [11] * 3, [3] * 7, [3] * 7 + [0], [1] * 7 + [float("inf")]):
        assert not faster(base, trial)
    assert not faster([float("inf")] * 8, base)


def fixture_output():
    table = torch.tensor([[0.0, 1.0], [2.0, 1.0]])
    return table, table.argmin(1), torch.ones(2, dtype=torch.complex64), torch.ones(2)


def test_numerical_gates():
    ref = fixture_output()
    assert max(at._check(ref, ref).values()) == 0
    for i in (0, 2, 3):
        for v in (float("nan"), float("inf"), -1.0):
            copy = list(ref)
            copy[i] = torch.full_like(copy[i], v)
            with pytest.raises(ArithmeticError):
                at._check(copy, ref)
    # One flipped assignment can have arbitrarily small global score error.
    near = torch.tensor([[1.0, 1.0 + 1e-7], [2.0, 1.0]])
    with pytest.raises(ArithmeticError, match="top-1"):
        at._check_e(near.flip(1)[0:1], (near[:1], near[:1].argmin(1)))
    assert at._error(torch.tensor([1e25, 1.0]), torch.tensor([1e25, 0.0])) < 1e-10


@pytest.mark.parametrize("winner", ["fast", "public"])
def test_end_to_end_can_overrule_stage_ranking(monkeypatch, winner):
    ref = fixture_output()
    monkeypatch.setattr(at, "_estep", lambda *a: (None, ref[0]))
    monkeypatch.setattr(at, "_mstep", lambda *a: ref[2:])

    def timing(fns, device, rounds):
        times = {
            "fast": 1,
            "public": 10,
            ("fast", "public"): 2,
            "trial": 2 if winner == "fast" else 10,
        }
        return {key: [times[key]] * rounds for key in fns}

    monkeypatch.setattr(at, "_measure", timing)
    chosen = at._select(
        (torch.zeros(1),), {"public": {}, "fast": {}}, {"public": {}}, {"skipped": {}}
    )
    assert chosen == (winner, "public")


def test_screen_rejects_bad_candidates_and_propagates_failures(monkeypatch):
    skipped = {}

    def oom():
        raise torch.OutOfMemoryError("insufficient memory")

    def fail():
        raise RuntimeError("illegal memory access")

    monkeypatch.setattr(at, "_measure", lambda f, d, r: {k: [1.0] * r for k in f})
    ref = fixture_output()
    fns = {"ok": lambda: ref[0], "unfit": oom, "wrong": lambda: ref[0].flip(1)}
    assert at._screen(fns, lambda t: at._check_e(t, ref), None, skipped) == {"ok": 1.0}
    assert set(skipped) == {"unfit", "wrong"}
    with pytest.raises(RuntimeError, match="illegal"):
        at._screen({"fail": fail}, lambda t: None, None, skipped)


class FakeVolume:
    device = torch.device("cuda:0")

    def __len__(self):
        return 64


@pytest.fixture
def simulated(monkeypatch):
    identity = {"device": "Unlisted accelerator", "driver": "alpha", "build": "one"}
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(at, "op", SimpleNamespace(_estep_use_split_v2=lambda *a: False))
    monkeypatch.setattr(
        at, "_hardware", lambda device: (Hardware("cuda", lanes=32), identity.copy())
    )
    monkeypatch.setattr(at, "_enough_memory", lambda *_: True)
    monkeypatch.setattr(at, "_run", lambda *a, **k: fixture_output())
    monkeypatch.setattr(at, "_select", lambda *a: ("public", "scatter"))
    return identity, (FakeVolume(), range(100), range(9))


def test_cache_key_separation_and_hit(tmp_path, simulated, monkeypatch):
    identity, args = simulated
    t = at.AutoHardEM(tmp_path)
    t(*args)
    assert t.last_report["source"] == "calibrated"
    t(*args)
    assert t.last_report["source"] == "memory"

    def read(*a, **kw):
        u = at.AutoHardEM(tmp_path, cache_only=True, **kw)
        u(*a)
        return u.last_report["source"]

    assert read(*args) == "disk"
    assert read(*args, workload="changed") == "fallback"
    assert read(*args, preserve_scores=True) == "disk"
    assert read(*args, preserve_scores=False) == "fallback"
    assert read(*args, preserve_scores=False, guard_scores=False) == "fallback"
    assert read(*args, max_partial_bytes=0) == "fallback"
    assert read(*args, object()) == "fallback"
    assert read(*args[:2], range(8)) == "fallback"
    assert read(args[0], range(50), args[2]) == "fallback"
    for key in ("device", "driver", "build"):
        with monkeypatch.context() as patch:
            patch.setitem(identity, key, "other")
            assert read(*args) == "fallback"
    (path,) = tmp_path.iterdir()
    assert set(json.loads(path.read_bytes())) == {"e", "m", "key"}
    assert "Unlisted" not in path.read_text()


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_large_split_grid_keeps_guarded_search(tmp_path, simulated, monkeypatch, backend):
    identity, args = simulated
    hw = Hardware(backend, units=170, cache=96 << 20, lanes=32)
    monkeypatch.setattr(at, "_hardware", lambda device: (hw, identity))
    monkeypatch.setattr(at.op, "_estep_use_split_v2", lambda *a: True)
    shape = Shape(192, 1024, 64, True)
    keys = set()
    for policy, opts in [
        ("preserve", {}),
        ("guarded", {"preserve_scores": False}),
        ("fast", {"preserve_scores": False, "guard_scores": False}),
    ]:
        t = at.AutoHardEM(tmp_path, cache_only=True, **opts)
        _, es, ms, report = t._choose(args, shape, False)
        assert report["score_policy"] == policy
        assert report["public_reduction"] == "split-atomic"
        assert report["e_candidates"] == list(es)
        assert len(ms) > 1
        if policy == "preserve":
            assert es == {"public": {}}
        else:
            assert any("tile" in cfg for cfg in es.values())
            assert any("width" in cfg for cfg in es.values())
            for cfg in es.values():
                if cfg:
                    assert cfg.get("guard", False) == (policy == "guarded")
                    assert cfg.get("split", False) == (policy == "guarded")
        keys.add(report["key"])
    assert len(keys) == 3


def test_windows_driver_versions(monkeypatch):
    # Simulate the Windows display class with mixed vendors and a stale subkey.
    adapters = {
        "0000": (r"PCI\VEN_10DE", "32.0.1"),
        "0001": (r"pci\ven_1002", "32.0.3"),
        "0002": (r"PCI\VEN_1002", "32.0.2"),
        "0003": None,
        "Properties": None,
    }

    def query(key, name):
        if not adapters[key]:
            raise FileNotFoundError
        return adapters[key][name == "DriverVersion"], 1

    registry = SimpleNamespace(
        HKEY_LOCAL_MACHINE=None,
        OpenKey=lambda _, key: nullcontext(key),
        QueryInfoKey=lambda root: (len(adapters), 0, 0),
        EnumKey=lambda root, i: list(adapters)[i],
        QueryValueEx=query,
    )
    monkeypatch.setitem(sys.modules, "winreg", registry)
    monkeypatch.setattr(at.platform, "system", lambda: "Windows")
    monkeypatch.setattr(at.platform, "release", lambda: "11")
    assert at._driver_version(SimpleNamespace(driver_version="native"), "hip") == "native"
    assert at._driver_version(object(), "cuda") == "32.0.1"
    assert at._driver_version(object(), "hip") == "32.0.2,32.0.3"
    assert at._driver_version(object(), "xpu") is None
    adapters["0001"] = (r"PCI\VEN_1002", "32.0.4")
    assert at._driver_version(object(), "hip") == "32.0.2,32.0.4"


def test_unknown_driver_is_memory_only(tmp_path, simulated):
    identity, args = simulated
    identity.update(driver=None, os="Windows")
    t = at.AutoHardEM(tmp_path)
    t(*args)
    assert t.last_report["source"] == "calibrated" and "cache_disabled" in t.last_report
    assert not list(tmp_path.iterdir())
    t(*args)
    assert t.last_report["source"] == "memory"
    fresh = at.AutoHardEM(tmp_path, cache_only=True)
    fresh(*args)
    assert fresh.last_report["source"] == "fallback"


@pytest.mark.parametrize("data", [b"{", b"[]", b'{"e":"unknown","m":[]}', b"x" * 4097])
def test_invalid_cache_never_executes(tmp_path, simulated, data):
    _, args = simulated
    t = at.AutoHardEM(tmp_path)
    t(*args)
    (path,) = tmp_path.iterdir()
    path.write_bytes(data)
    t = at.AutoHardEM(tmp_path, cache_only=True)
    t(*args)
    assert t.last_report["source"] == "fallback"
    t(*args, retune=True)
    assert t.last_report["source"] == "calibrated"
    bad = json.loads(path.read_bytes())
    bad["e"] = "untrusted-name"
    path.write_text(json.dumps(bad))
    assert at._read(path, bad["key"], {"public": {}}, {"scatter": {}}) is None


def test_failed_verification_retires_winner(tmp_path, simulated, monkeypatch):
    _, args = simulated
    t = at.AutoHardEM(tmp_path)
    t(*args)

    def changed(args, plan, *_):
        ref = fixture_output()
        return ref if plan == at._PUBLIC else (ref[0], 1 - ref[1], *ref[2:])

    monkeypatch.setattr(at, "_run", changed)
    assert torch.equal(t(*args, verify=True)[1], fixture_output()[1])
    assert t.last_report["source"] == "fallback"
    fresh = at.AutoHardEM(tmp_path, cache_only=True)
    fresh(*args)
    assert fresh.last_report["source"] == "disk" and fresh.last_report["plan"] == at._PUBLIC


def test_unwritable_cache_and_small_memory(tmp_path, simulated, monkeypatch):
    _, args = simulated
    f = tmp_path / "file"
    f.write_text("keep")
    t = at.AutoHardEM(f)
    t(*args)
    assert "cache_error" in t.last_report and f.read_text() == "keep"
    monkeypatch.setattr(at, "_enough_memory", lambda *_: False)
    t = at.AutoHardEM(tmp_path)
    t(*args)
    assert t.last_report["source"] == "fallback" and list(tmp_path.iterdir()) == [f]


def _devices():
    return [
        dev
        for dev in ("cuda", "xpu", "mps")
        if hasattr(torch, dev) and getattr(torch, dev).is_available()
    ]


@pytest.mark.parametrize("device", _devices())
def test_live_calibrate_and_reload(device, tmp_path):
    """Compare the selected path against the independent CPU referee."""
    import cryo_bench_harness as h

    ds = h.build_closed_loop_dataset(32, 37, 11, device="cpu")
    cpu = tuple(ds[k] for k in ("V_gt", "particles", "R_cand_f32", "ctf_params"))
    expected = h.pytorch_ref_estep_pose_search(*cpu)
    labels = expected.argmin(1)
    num, den = h.pytorch_ref_mstep_backproject(cpu[1], cpu[2][labels], cpu[3])
    args = tuple(t.to(device) for t in cpu)
    t = tc.AutoHardEM(tmp_path)
    result = t(*args)
    assert t.last_report["score_policy"] == "preserve"
    assert t.last_report["plan"][0] == "public"
    assert t.last_report["source"] == "calibrated"
    assert not t.last_report.get("cache_error")

    def check(output):
        table, ids, a, b = output
        assert torch.equal(ids.cpu(), labels)
        assert h.rel_l2_error_real(table.cpu(), expected) < 1e-5
        assert h.rel_l2_error(a.cpu(), num) < 1e-5
        assert h.rel_l2_error_real(b.cpu(), den) < 1e-5

    check(result)
    check(t(*args, verify=True))
    assert t.last_report["source"] == "memory"
    other = tc.AutoHardEM(tmp_path, cache_only=True)
    check(other(*args))
    assert other.last_report["source"] == "disk"
    # Reuse the plan with entirely new assignments and many empty groups.
    zero, ids, a, b = other(args[0] * 0, args[1] * 0, *args[2:])
    assert (
        not bool(zero.any())
        and not bool(ids.any())
        and not bool(a.real.any())
        and not bool(a.imag.any())
    )
    assert bool((b >= 0).all())
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = other(*args)
        for _ in range(2):
            graph.replay()
            check(graph_output)


@pytest.mark.parametrize("device", _devices())
def test_live_preserve_scores_without_ctf(device, tmp_path):
    import cryo_bench_harness as h

    ds = h.build_closed_loop_dataset(32, 37, 11, device="cpu")
    args = tuple(ds[k].to(device) for k in ("V_gt", "particles", "R_cand_f32"))
    t = tc.AutoHardEM(tmp_path, preserve_scores=True)
    table, labels, num, den = t(*args)
    assert t.last_report["plan"][0] == "public"
    expected = tc.triton_estep_pose_search(*args)
    assert torch.equal(labels, expected.argmin(1))
    assert h.rel_l2_error_real(table.cpu(), expected.cpu()) < 1e-5
    ref = tc.triton_mstep_backproject(args[1], args[2][labels].contiguous())
    assert h.rel_l2_error(num.cpu(), ref[0].cpu()) < 1e-5
    assert h.rel_l2_error_real(den.cpu(), ref[1].cpu()) < 1e-5


@pytest.mark.parametrize("device", [d for d in _devices() if d != "mps"])
def test_live_selective_retry(device):
    import cryo_bench_harness as h
    from triton_cryoem import _hard_em as em

    ds = h.build_closed_loop_dataset(32, 37, 11, device="cpu")
    args = tuple(ds[k].to(device) for k in ("V_gt", "particles", "R_cand_f32", "ctf_params"))
    batch = em.prepare(*args)
    reference = em.scores(batch)
    # Include adjacent rows with different decisions, and a masked last tile.
    trial = torch.arange(11, device=device, dtype=torch.float32).expand(37, -1).contiguous()
    trial[0, :2] = torch.tensor([1.0, 1.000001], device=device)
    trial[4, 0] = float("nan")
    trial[36, 1] = 0.0
    trial[9, 1] = 1e-6  # small magnitude alone must not trigger a retry
    expected = trial.clone()
    expected[[0, 4, 36]] = reference[[0, 4, 36]]
    output = em.repair_near(batch, trial, 2e-5)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("device", [d for d in _devices() if d != "mps"])
def test_live_packed_slab_and_exact_groups(device):
    """Exercise both kernels even if the public pair wins the timing race."""
    import cryo_bench_harness as h
    from triton_cryoem import _hard_em as em

    ds = h.build_closed_loop_dataset(32, 37, 11, device="cpu")
    cpu = tuple(ds[k] for k in ("V_gt", "particles", "R_cand_f32", "ctf_params"))
    args = tuple(t.to(device) for t in cpu)
    batch, scores = em.streamed(*args, 256, block=(8, 16, 4))
    expected = h.pytorch_ref_estep_pose_search(*cpu)
    assert h.rel_l2_error_real(scores.cpu(), expected) < 1e-5
    # A short last slab, empty poses, a singleton and two unequal groups.
    labels = torch.tensor([10, 3, 3, 0] + [3, 0, 3] * 11)
    num, den = h.pytorch_ref_mstep_backproject(cpu[1], cpu[2][labels], cpu[3])
    for radial in (False, True):
        a, b = em.grouped(batch, labels.to(device), config=(8, 64, 2, 1, True), radial=radial)
        assert h.rel_l2_error(a.cpu(), num) < 1e-5
        assert h.rel_l2_error_real(b.cpu(), den) < 1e-5


@pytest.mark.parametrize("device", [d for d in _devices() if d != "mps"])
def test_live_non_dc_cancellation(device, monkeypatch):
    """The RX 9070 XT counterexample from the review of PR 28."""
    from triton_cryoem import _hard_em as em

    flat = torch.ones(1, device=device, dtype=torch.int32)
    features = torch.zeros((1, 3, 128), device=device, dtype=torch.float32)
    slices = features.new_zeros((3, 2, 128))
    features[0, :, 0] = features.new_tensor([147456.03125, 0, 0.75])
    slices[:, 0, 0] = features.new_tensor([196608.03125, 196608.046875, 196616])
    slices[1, 1, 0] = 1 / 256
    batch = em.Batch(4, flat, flat, flat, features.new_empty(0), features, slices)
    # Inject already packed values so neither projection nor CTF evaluation
    # rounds the counterexample away. Exercise both candidate launch sites.
    monkeypatch.setattr(em, "prepare", lambda *args: batch)
    monkeypatch.setattr(em, "_allocate", lambda *args: (batch, None))
    monkeypatch.setattr(em, "_project", lambda *args: None)
    monkeypatch.setattr(em, "_pack", lambda *args: None)
    args = features, None, None, None
    expected = features.new_tensor([[0, 1.71661376953125e-5, 71.251953125]])
    fused = features.new_tensor([[0.0001220703125, 4.76837158203125e-5, 71.251953125]])
    assert at._error(fused, expected) < 1e-5
    assert int(fused.argmin()) == 1
    assert float(fused[0, 0] - fused[0, 1]) > 2e-5
    public = at._estep(args, {}, True)[1]
    assert torch.equal(public, expected)
    for cfg in ({"tile": (8, 16, 32, 1, 4, 1, True)}, {"width": 256, "block": (8, 16, 4)}):
        opts = dict(cfg, guard=True, split=False)
        for scale in (1, 0.125, 8):
            features[:, :2] *= scale
            slices *= scale
            guarded = at._estep(args, opts, True)[1]
            assert torch.equal(guarded, expected * (scale * scale))
            features[:, :2] /= scale
            slices /= scale


@pytest.mark.parametrize("device", [d for d in _devices() if d != "mps"])
def test_live_grouped_label_bounds(device):
    from triton_cryoem import _hard_em as em

    flat = torch.ones(1, device=device, dtype=torch.int32)
    f = torch.zeros((3, 3, 128), device=device)
    batch = em.Batch(4, flat, flat, flat, f.new_empty(0), f, f.new_empty((3, 2, 128)))
    for bad in (-1, 3, 2**32):
        labels = torch.tensor([1, bad, 0], device=device, dtype=torch.int64)
        with pytest.raises(ValueError, match="pose indices"):
            em.grouped(batch, labels)


@pytest.mark.parametrize("device", [d for d in _devices() if d != "mps"])
def test_live_split_retry_cold_and_replay(device, monkeypatch):
    """Force a split reduction even on GPUs where this shape normally uses direct E."""
    import cryo_bench_harness as h
    from triton_cryoem import _hard_em as em

    ds = h.build_closed_loop_dataset(32, 37, 11, device="cpu")
    args = tuple(ds[k].to(device) for k in ("V_gt", "particles", "R_cand_f32", "ctf_params"))
    b = em.prepare(*args)
    monkeypatch.setattr(at.op, "_estep_use_split_v2", lambda *a: True)
    ref = tc.triton_estep_pose_search(*args)
    monkeypatch.setattr(at.op, "_warm_score_shapes", set())
    # A first call must return the entire public result, including far rows.
    rows = torch.arange(11, device=device, dtype=torch.float32).expand(37, -1).contiguous()
    cold = em.repair_near(b, rows, 2e-5, split=True)
    torch.testing.assert_close(cold, ref, rtol=1e-5, atol=0)
    assert cold.data_ptr() != rows.data_ptr()

    def check(output):
        expected = rows.clone()
        retry = rows[:, 1] == 0
        expected[retry] = ref[retry]
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=0)
        assert torch.equal(output[~retry], rows[~retry])

    rows[::3, 1] = 0
    check(em.repair_near(b, rows, 2e-5, split=True))
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = em.repair_near(b, rows, 2e-5, split=True)
        for offset in (0, 1, 2):
            rows[:, 1] = 1
            rows[offset::3, 1] = 0
            graph.replay()
            check(out)


@pytest.mark.parametrize("device", [d for d in _devices() if d != "mps"])
@pytest.mark.parametrize("width", [8, 4097])
def test_live_relative_retry_mask(device, width):
    from triton_cryoem import _hard_em as em

    pairs = torch.tensor(
        [[1, 2], [1, 1.000001], [0, 1e-6], [0, 0], [1, float("nan")], [-1, 1]],
        dtype=torch.float32,
        device=device,
    )
    table = pairs.new_full((len(pairs), width), 3)
    table[:, :2] = pairs
    for scale in (2**-20, 1, 2**20):
        assert em._retry_flags(table * scale, 2e-5).tolist() == [0, 1, 0, 1, 1, 1]
