"""Check the A-group compile plan without initializing a GPU or building code."""
import pytest

pytest.importorskip("triton")
from triton.backends.compiler import GPUTarget

from benchmarks.cryoem.phase1_precompile import Phase1Lookahead, _calls, _sources, plan


def _plan():
    return plan(dict(D=128, angles=256, samples=15, batch=128, final_radius=137.216/6,
                     buckets=[8, 12, 16, 20, 24], views=[512, 1024, 2048, 3072, 4096]))


def test_active_rings_follow_quadrature():
    assert [b.rings for b in _plan()] == [16, 24, 32, 40, 41]


@pytest.mark.parametrize("batch", [128, 32])
def test_gumbel_specializations(batch):
    target = GPUTarget("hip", "gfx1201", 32)
    for bucket in _plan():
        sources = {s.name: s for s, _ in _sources(bucket, batch, target)}
        dft = sources["_polar_dft_topk_kernel"]
        constants = {dft.fn.arg_names[i]: v for (i,), v in dft.constants.items()}
        assert constants["N"] == batch and constants["FULLV"] == bucket.views
        assert constants["TOTAL"] == bucket.views * 256 and "SEED" not in constants
        assert constants["GUMBEL"] and constants["HAS_PRIOR"]
        replay = sources["_polar_gumbel_replay_kernel"]
        assert replay.constants[(replay.fn.arg_names.index("COUNT"),)] == batch * 15
        assert ("_polar_refine_rows_kernel" in sources) == (batch == 128)


def test_template_bank_signatures():
    for bucket in _plan():
        specs = list(_sources(bucket, 0, GPUTarget("hip", "gfx1201", 32)))
        assert len(specs) == 7
        assert all(s.constants[(s.fn.arg_names.index("V"),)] == bucket.views for s, _ in specs)


def test_real_tail_and_full_ht_are_distinct():
    b = _plan()[0]
    counts = [args[fn.arg_names.index("N")] for fn, args, _ in _calls(b, "shared")
              if fn.__name__ == "_ht_kernel"]
    assert counts == [128, 11402 % 128]
    target = GPUTarget("hip", "gfx1201", 32)
    ht = [s for s, _ in _sources(b, "shared", target) if s.name == "_ht_kernel"]
    assert len(ht) == 2 and ht[0].hash() != ht[1].hash()
    assert all(not s.constants[(s.fn.arg_names.index("TABLE"),)] for s in ht)


def test_loading_enqueues_first_bucket_once():
    pc = object.__new__(Phase1Lookahead)
    pc.step = pc.stage = 0
    pc.buckets = _plan()
    pc.jobs, pc.waits, pc.pending = [], [], {}
    pc._save = lambda: None
    pc._queue = lambda s, n: pc.pending.update({(s, n): pc.step})
    pc._collect = lambda stage=None: pc.jobs.extend(
        pc.pending.pop(key) for key in list(pc.pending) if key[0] == stage)
    pc.start_loading()
    assert pc.pending == {(1, n): 0 for n in (128, 32, 0, "shared")}
    with pytest.raises(RuntimeError):
        pc.start_loading()
    pc.before_step(1, 1)
    pc.after_step()
    assert pc.loading_seconds >= 0 and len(pc.jobs) == 4
    assert pc.pending == {(2, n): 1 for n in (128, 32, 0)}
