"""Native workstation and torchrun reduction verification with compact fixtures.

GPU tests use D=32 and assert less than 128 MiB peak PyTorch tensor allocation.
The real Gloo jobs run CPU-only, including genuinely empty particle ranks.
"""

from __future__ import annotations

import math
import socket
import threading
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from triton_cryoem.distributed import (
    ActiveFourierSphere,
    DevicePool,
    DistributedContext,
    PeriodicSphereMStepReducer,
    PoseShardSummary,
    distributed_2d_shared_pose_em_step,
    distributed_estep_local_cone,
    distributed_gold_standard_mstep,
    distributed_mstep_backproject,
    distributed_pose_sharded_estep,
    distributed_pose_sharded_score_fn,
    distributed_refine_defocus_1d,
    merge_pose_shard_topk_lse,
    pack_active_fourier_sphere,
    unpack_active_fourier_sphere,
)
from triton_cryoem.kernels import (
    triton_estep_pose_search_v2,
    triton_mstep_backproject,
    wiener_reconstruct_3d,
)
from triton_cryoem.refinement_v2 import (
    triton_estep_local_cone,
    triton_refine_defocus_1d,
)


def _expected(scores, topk, indices=None):
    """Independent dense lexicographic ranking and full-bank partition."""
    if indices is None:
        indices = torch.arange(scores.shape[1], device=scores.device)
    if indices.ndim == 1:
        indices = indices.expand(scores.shape[0], -1)
    by_index = torch.argsort(indices, dim=1, stable=True)
    sorted_scores = scores.gather(1, by_index)
    order = torch.argsort(sorted_scores, dim=1, descending=True, stable=True)
    order = by_index.gather(1, order[:, : min(topk, scores.shape[1])])
    values = scores.gather(1, order)
    ids = indices.gather(1, order)
    lse = torch.logsumexp(scores, dim=1)
    weights = torch.nan_to_num(torch.softmax(values, dim=1), nan=0.0)
    mass = torch.nan_to_num(torch.exp(values - lse[:, None]), nan=0.0).sum(1)
    return values, ids, lse, weights, mass


def _assert_summary(summary, expected, *, atol=1e-10, rtol=1e-10):
    values, indices, lse, weights, mass = expected
    torch.testing.assert_close(summary.top_scores, values, atol=atol, rtol=rtol)
    torch.testing.assert_close(summary.top_indices, indices, atol=0, rtol=0)
    torch.testing.assert_close(summary.lse, lse, atol=atol, rtol=rtol)
    torch.testing.assert_close(summary.global_lse, lse, atol=atol, rtol=rtol)
    torch.testing.assert_close(summary.topk_weights, weights, atol=atol, rtol=rtol)
    torch.testing.assert_close(summary.captured_mass, mass, atol=atol, rtol=rtol)


@pytest.mark.parametrize("temperature", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("score_mode", ["log", "energy"])
def test_pose_monoid_prime_uneven_and_associative(temperature, score_mode):
    generator = torch.Generator().manual_seed(20261213)
    raw = torch.randn((7, 137), dtype=torch.float64, generator=generator)
    if score_mode == "energy":
        raw = raw.square()
    # All four shards contribute a tied best candidate; smaller global IDs win.
    raw[:, [2, 34, 35, 68, 69, 103]] = 0.0 if score_mode == "energy" else 7.0
    sigma2, topk = 1.7, 9
    scale = 1.0 / temperature if score_mode == "log" else -1.0 / (2 * sigma2 * temperature)
    pieces = []
    for start, stop in [(0, 35), (35, 69), (69, 103), (103, 137)]:
        pieces.append(PoseShardSummary.from_scores(
            raw[:, start:stop], topk, offset=start, score_mode=score_mode,
            temperature=temperature, sigma2=sigma2,
        ))
    left = merge_pose_shard_topk_lse(
        merge_pose_shard_topk_lse(merge_pose_shard_topk_lse(pieces[0], pieces[1], topk), pieces[2], topk),
        pieces[3], topk,
    )
    balanced = merge_pose_shard_topk_lse(
        merge_pose_shard_topk_lse(pieces[0], pieces[1], topk),
        merge_pose_shard_topk_lse(pieces[2], pieces[3], topk), topk,
    )
    reversed_order = pieces[-1]
    for piece in reversed(pieces[:-1]):
        reversed_order = merge_pose_shard_topk_lse(reversed_order, piece, topk)
    expected = _expected(raw * scale, topk)
    for actual in [left, balanced, reversed_order]:
        _assert_summary(actual, expected)


@pytest.mark.parametrize("topk", [1, 4, 30])
def test_pose_monoid_small_empty_shards_and_global_ties(topk):
    raw = torch.tensor([[2.0, 2.0, 0.0, 2.0, -1.0],
                        [-3.0, -3.0, -3.0, -3.0, -3.0]], dtype=torch.float64)
    indices = torch.tensor([81, 3, 10, 7, 4])
    empty = PoseShardSummary.from_scores(raw[:, :0], topk)
    one = PoseShardSummary.from_scores(raw[:, :1], topk, global_indices=indices[:1])
    other = PoseShardSummary.from_scores(raw[:, 1:], topk, global_indices=indices[1:])
    merged = merge_pose_shard_topk_lse(empty, one, topk)
    merged = merge_pose_shard_topk_lse(merged, other, topk)
    merged = merge_pose_shard_topk_lse(merged, empty, topk)
    _assert_summary(merged, _expected(raw, topk, indices))
    assert merged.top_scores.shape == (2, min(topk, 5))


def test_pose_monoid_empty_bank_and_impossible_rows():
    raw = torch.full((3, 5), -torch.inf, dtype=torch.float64)
    actual = PoseShardSummary.from_scores(raw, 3)
    _assert_summary(actual, _expected(raw, 3))
    assert torch.equal(actual.top_indices, torch.tensor([[0, 1, 2]]).expand(3, -1))
    empty = PoseShardSummary.from_scores(raw[:, :0], 3)
    _assert_summary(empty, _expected(raw[:, :0], 3))
    assert torch.equal(empty.captured_mass, torch.zeros(3, dtype=torch.float64))
    assert not torch.isnan(empty.topk_weights).any()


@pytest.mark.parametrize("temperature", [0.0, -1.0, math.nan, math.inf])
def test_pose_summary_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError):
        PoseShardSummary.from_scores(torch.ones((2, 3)), 2, temperature=temperature)


@pytest.mark.parametrize("sigma2", [0.0, -1.0, math.nan, math.inf])
def test_pose_summary_rejects_invalid_energy_variance(sigma2):
    with pytest.raises(ValueError):
        PoseShardSummary.from_scores(torch.ones((2, 3)), 2, score_mode="energy", sigma2=sigma2)


@pytest.mark.parametrize("score_mode,value", [("log", math.nan), ("log", math.inf), ("energy", -1.0)])
def test_pose_summary_rejects_invalid_score_values(score_mode, value):
    with pytest.raises(ValueError):
        PoseShardSummary.from_scores(torch.tensor([[value]]), 1, score_mode=score_mode)


def test_device_pool_cpu_dispatch_is_concurrent_and_ordered():
    raw = torch.arange(36, dtype=torch.float64).reshape(3, 12)
    barrier = threading.Barrier(4, timeout=10)
    identities = set()
    lock = threading.Lock()

    def score(start, stop, device):
        with lock:
            identities.add(threading.get_ident())
        barrier.wait()
        return raw[:, start:stop].to(device)

    with DevicePool(["cpu"] * 4) as pool:
        actual = distributed_pose_sharded_score_fn(
            score, 3, 12, topk=5, pool=pool, pose_chunk_size=12,
        )
    assert len(identities) == 4
    _assert_summary(actual, _expected(raw, 5))


@pytest.mark.parametrize("shards,poses,chunk", [(4, 137, 13), (8, 3, 1), (4, 0, 3)])
def test_device_pool_streamed_scores_match_dense(shards, poses, chunk):
    raw = torch.randn((5, poses), dtype=torch.float64, generator=torch.Generator().manual_seed(71))
    calls = []
    lock = threading.Lock()

    def score(start, stop, device):
        with lock:
            calls.append((start, stop))
        return raw[:, start:stop].to(device)

    with DevicePool(["cpu"] * shards) as pool:
        actual = distributed_pose_sharded_score_fn(
            score, 5, poses, topk=7, pool=pool, pose_chunk_size=chunk,
        )
    if poses:
        _assert_summary(actual, _expected(raw, 7))
    else:
        _assert_summary(actual, _expected(raw.to(actual.top_scores.dtype), 7))
    assert all(0 < stop - start <= chunk for start, stop in calls)
    assert sorted(i for start, stop in calls for i in range(start, stop)) == list(range(poses))


def test_half_million_pose_bank_streams_without_dense_allocation():
    total, chunk, topk = 500_000, 4096, 7
    lengths = []

    def score(start, stop, device):
        lengths.append(stop - start)
        return -torch.arange(start, stop, dtype=torch.float64, device=device)[None, :] / 1000.0

    with DevicePool(["cpu"] * 4) as pool:
        actual = distributed_pose_sharded_score_fn(
            score, 1, total, topk=topk, pool=pool, pose_chunk_size=chunk,
        )
    assert max(lengths) <= chunk
    assert sum(lengths) == total
    assert torch.equal(actual.top_indices, torch.arange(topk)[None, :])
    analytic_lse = math.log(-math.expm1(-total / 1000)) - math.log(-math.expm1(-1 / 1000))
    torch.testing.assert_close(actual.lse, torch.tensor([analytic_lse], dtype=torch.float64), atol=1e-12, rtol=1e-12)
    assert actual.top_scores.numel() == topk


def test_streaming_does_not_retain_full_bank_autograd_graph():
    scores = torch.randn((3, 65), requires_grad=True)
    with DevicePool(["cpu"] * 4) as pool:
        result = distributed_pose_sharded_score_fn(
            lambda a, b, device: scores[:, a:b].to(device),
            3, 65, topk=4, pool=pool, pose_chunk_size=3,
        )
    assert not result.top_scores.requires_grad
    assert not result.lse.requires_grad
    assert result.top_scores.grad_fn is None
    assert result.lse.grad_fn is None


def _rotations(count, device="cpu"):
    angles = torch.linspace(0.0, 1.13, count, device=device)
    zero, one = torch.zeros_like(angles), torch.ones_like(angles)
    c, s = angles.cos(), angles.sin()
    rz = torch.stack([c, -s, zero, s, c, zero, zero, zero, one], 1).reshape(count, 3, 3)
    cy, sy = (angles * 0.71).cos(), (angles * 0.71).sin()
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], 1).reshape(count, 3, 3)
    return (rz @ ry).contiguous()


def _inputs(device="cpu", d=8, n=5, m=11):
    generator = torch.Generator().manual_seed(317)
    v = torch.randn((d, d, d), generator=generator)
    v = (torch.fft.rfftn(v) / d ** 1.5).to(device).contiguous()
    y = torch.randn((n, d, d // 2 + 1), generator=generator, dtype=torch.complex64).to(device)
    ctf = torch.tensor([[14000., 15200., .4, .019687, 2.0e7, .10, 1.34, 15., 0.]], device=device).repeat(n, 1)
    ctf[:, 0] += torch.arange(n, device=device) * 123.0
    weights = torch.linspace(.2, 1., n, device=device)
    shifts = torch.zeros((n, 2), device=device)
    if n:
        shifts[:, 0] = torch.linspace(-.3, .4, n, device=device)
    return v, y, _rotations(m, device), ctf, weights, shifts


def _assert_reconstruction(actual, expected, *, atol=2e-5, rtol=2e-5):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol, check_dtype=False)


def _assert_hermitian(num, den):
    d = num.shape[0]
    neg = (-torch.arange(d, device=num.device)) % d
    for x in (0, d // 2):
        reflected_num = num[:, :, x][neg[:, None], neg[None, :]].conj()
        reflected_den = den[:, :, x][neg[:, None], neg[None, :]]
        torch.testing.assert_close(num[:, :, x], reflected_num, atol=0, rtol=0)
        torch.testing.assert_close(den[:, :, x], reflected_den, atol=0, rtol=0)


def _identity_backprojection_reference(particles, weights, radius):
    """Analytic identity slice: z=0, no CTF, no interpolation or shifts."""
    d = particles.shape[1]
    num = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex128)
    den = torch.zeros((d, d, d // 2 + 1), dtype=torch.float64)
    for ky in range(-radius, radius + 1):
        for kx in range(radius + 1):
            if kx * kx + ky * ky > radius * radius or (kx == 0 and ky < 0):
                continue
            value = (particles[:, ky % d, kx].to(torch.complex128) * weights.double()).sum()
            if kx == 0 and ky == 0:
                value = value.real
            num[0, ky % d, kx] = value
            den[0, ky % d, kx] = weights.double().sum()
            if kx == 0 and ky > 0:
                num[0, -ky % d, kx] = value.conj()
                den[0, -ky % d, kx] = weights.double().sum()
    return wiener_reconstruct_3d(num, den), num, den


@pytest.mark.parametrize("box_size,radius", [(4, .5), (8, 2), (8, 3.5), (8, 4), (16, 8),
                                            (16, math.sqrt(13)-1e-8)])
def test_active_sphere_exact_lattice_and_hermitian_commutation(box_size, radius):
    from triton_cryoem.distributed import _project_hermitian

    sphere = ActiveFourierSphere(box_size, radius)
    h = box_size // 2 + 1
    expected = []
    for z in range(box_size):
        kz = min(z, box_size-z)
        for y in range(box_size):
            ky = min(y, box_size-y)
            for x in range(h):
                if kz*kz + ky*ky + x*x <= radius*radius:
                    expected.append((z*box_size+y)*h+x)
    assert sphere.indices.tolist() == expected
    assert sphere.K_active == len(expected)
    selected = set(expected)
    for flat in expected:
        zy, x = divmod(flat, h)
        z, y = divmod(zy, box_size)
        if x in (0, box_size // 2):
            assert (((-z) % box_size)*box_size+(-y) % box_size)*h+x in selected
    gen = torch.Generator().manual_seed(71)
    num = torch.randn(sphere.shape, dtype=torch.complex128, generator=gen)
    den = torch.randn(sphere.shape, dtype=torch.float64, generator=gen)
    packed = pack_active_fourier_sphere(num, den, sphere)
    assert packed.shape == (3, len(expected)) and packed.is_contiguous()
    restored = unpack_active_fourier_sphere(packed, sphere)
    projected_then_masked = sphere.unpack(sphere.pack(*_project_hermitian(num.clone(), den.clone())))
    masked_then_projected = _project_hermitian(*(x.clone() for x in restored))
    for a, b in zip(projected_then_masked, masked_then_projected):
        assert torch.equal(a, b)
    torch.testing.assert_close(sphere.pack(*restored), packed, atol=0, rtol=0)
    via_geometry = pack_active_fourier_sphere(num, den, fourier_radius_cutoff=radius, transport_dtype=torch.float32)
    again = unpack_active_fourier_sphere(via_geometry, box_size=box_size,
        fourier_radius_cutoff=radius, accumulation_dtype=torch.float64)
    torch.testing.assert_close(sphere.pack(*again), packed.float().double(), atol=0, rtol=0)


@pytest.mark.parametrize("box_size,radius", [(3, 1), (8, 0), (8, -1), (8, 5), (8, float('nan'))])
def test_active_sphere_rejects_invalid_geometry(box_size, radius):
    with pytest.raises(ValueError):
        ActiveFourierSphere(box_size, radius)


def test_active_sphere_public_exports_and_validation():
    import triton_cryoem as package

    for symbol in (ActiveFourierSphere, pack_active_fourier_sphere,
                   unpack_active_fourier_sphere, PeriodicSphereMStepReducer):
        assert getattr(package, symbol.__name__) is symbol
    sphere = ActiveFourierSphere(8, 3)
    num = torch.zeros(sphere.shape, dtype=torch.complex128)
    den = torch.zeros(sphere.shape, dtype=torch.float64)
    with pytest.raises(ValueError):
        sphere.pack(num, den, dtype=torch.float16)
    with pytest.raises(ValueError):
        sphere.unpack(torch.zeros(3, len(sphere)+1))
    with pytest.raises(ValueError):
        pack_active_fourier_sphere(num, den)
    with pytest.raises(ValueError):
        unpack_active_fourier_sphere(sphere.pack(num, den))
    with pytest.raises(ValueError):
        pack_active_fourier_sphere(num, den, sphere, fourier_radius_cutoff=2)


@pytest.mark.parametrize("accumulation_dtype", [torch.float32, torch.float64])
def test_cpu_compact_mstep_matches_active_dense_and_half_isolation(accumulation_dtype):
    _, y, _, ctf, weights, shifts = _inputs(n=3)
    rotations = _rotations(3)
    sphere = ActiveFourierSphere(8, 2)
    kwargs = dict(particle_weights=weights, shifts=shifts, fourier_radius_cutoff=2.,
                  accumulation_dtype=accumulation_dtype, return_accumulators=True)
    with DevicePool(["cpu"] * 4) as pool:
        dense = distributed_mstep_backproject(y, rotations, ctf, pool=pool, **kwargs)
        compact = distributed_mstep_backproject(y, rotations, ctf, pool=pool,
            compact_active_sphere=True, transport_dtype=torch.float32, **kwargs)
        expected = sphere.unpack(sphere.pack(dense[1], dense[2]))
        _assert_reconstruction(compact, (wiener_reconstruct_3d(*expected), *expected), atol=2e-6, rtol=2e-6)
        half = torch.tensor([0, 1, 1])
        options = {k: v for k, v in kwargs.items() if k != "return_accumulators"}
        a = distributed_gold_standard_mstep(y, rotations, ctf, half_set=half, pool=pool,
            compact_active_sphere=True, transport_dtype=torch.float32, **options)
        changed = y.clone()
        changed[half == 1] *= 17
        b = distributed_gold_standard_mstep(changed, rotations, ctf, half_set=half, pool=pool,
            compact_active_sphere=True, transport_dtype=torch.float32, **options)
        for i in (0, 2, 3):
            assert torch.equal(a[i], b[i])
        with pytest.raises(ValueError, match="requires fourier_radius_cutoff"):
            distributed_mstep_backproject(y, rotations, pool=pool, compact_active_sphere=True)


def test_compact_transport_copies_wire_dtype_before_receiver_promotion(monkeypatch):
    # Logical CPU workers exercise the real transport call sites. Inspect the
    # Tensor.to boundary because combined device+dtype permits source casting
    # even though a same-device CPU run has no physical PCIe bus to measure.
    shape = (8, 8, 5)
    sphere = ActiveFourierSphere(8, 2)
    conversions = []
    original_to = torch.Tensor.to

    def checked_to(tensor, *args, **kwargs):
        if tensor.shape == (3, len(sphere)):
            assert not (kwargs.get("device") is not None and kwargs.get("dtype") is not None), \
                "compact transport must copy before receiver-side promotion"
            if kwargs.get("device") is not None:
                conversions.append(("receive", tensor.dtype))
            elif kwargs.get("dtype") is not None:
                conversions.append(("cast", tensor.dtype, kwargs["dtype"]))
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", checked_to)
    _, particles, _, ctf, weights, shifts = _inputs(n=3)
    with DevicePool(["cpu"] * 2) as pool:
        distributed_mstep_backproject(particles, _rotations(3), ctf, pool=pool,
            particle_weights=weights, shifts=shifts, fourier_radius_cutoff=2,
            compact_active_sphere=True, transport_dtype=torch.float32)
        num = torch.ones(shape, dtype=torch.complex128)
        den = torch.ones(shape, dtype=torch.float64)
        reducer = PeriodicSphereMStepReducer(8, pool=pool, sync_every=1, fourier_radius_cutoff=2)
        reducer.step([(num, den), (num, den)])
    receives = [i for i, event in enumerate(conversions) if event[0] == "receive"]
    assert len(receives) == 4  # two stateless and two periodic worker payloads
    for i in receives:
        assert conversions[i] == ("receive", torch.float32)
        assert conversions[i+1] == ("cast", torch.float32, torch.float64)


def _reducer_conserved_sum(reducer):
    num, den = reducer.global_num.clone(), reducer.global_den.clone()
    for pending_num, pending_den, error_num, error_den in reducer._locals:
        num.add_(pending_num.to(num.device) + error_num.to(num.device))
        den.add_(pending_den.to(den.device) + error_den.to(den.device))
    return num, den


def test_periodic_pool_fp64_conservation_radius_changes_and_reconstruction():
    gen = torch.Generator().manual_seed(144)
    shape = (8, 8, 5)
    expected_num = torch.zeros(shape, dtype=torch.complex128)
    expected_den = torch.zeros(shape, dtype=torch.float64)
    with DevicePool(["cpu"] * 3) as pool:
        reducer = PeriodicSphereMStepReducer(8, pool=pool, sync_every=3, fourier_radius_cutoff=3)
        for step in range(17):
            parts = [(torch.randn(shape, dtype=torch.complex128, generator=gen),
                      torch.rand(shape, dtype=torch.float64, generator=gen)) for _ in pool.devices]
            for num, den in parts:
                expected_num.add_(num)
                expected_den.add_(den)
            radius = 1 if step == 4 else 4 if step == 10 else None
            reducer.step(parts, fourier_radius_cutoff=radius, force_sync=step == 8)
            for actual, expected in zip(_reducer_conserved_sum(reducer), (expected_num, expected_den)):
                torch.testing.assert_close(actual, expected, atol=3e-14, rtol=3e-14)
            assert all(s[0].dtype == torch.complex128 and s[1].dtype == torch.float64 for s in reducer._locals)
        reducer.flush(flush_residuals=True)
        active_expected = reducer.sphere.unpack(reducer.sphere.pack(expected_num, expected_den))
        for actual, expected in zip((reducer.T_global, reducer.W_global), active_expected):
            torch.testing.assert_close(actual, expected, atol=3e-14, rtol=3e-14)
        before = (reducer.T_global.clone(), reducer.W_global.clone())
        volume = reducer.reconstruct(return_real=False)
        from triton_cryoem.distributed import _project_hermitian
        projected = _project_hermitian(*(x.clone() for x in before))
        torch.testing.assert_close(volume, wiener_reconstruct_3d(*projected, return_real=False))
        assert all(torch.equal(a, b) for a, b in zip(before, (reducer.T_global, reducer.W_global)))
        assert isinstance(reducer.e_num, tuple) and all(x.dtype == torch.complex128 for x in reducer.e_num)
        assert all(x.dtype == torch.float64 for x in reducer.e_den)


def test_periodic_error_feedback_long_horizon_and_force_sync_cadence():
    shape = (8, 8, 5)
    num = torch.full(shape, complex(1.0000001, -.123456789), dtype=torch.complex128)
    den = torch.full(shape, 1.0000001, dtype=torch.float64)
    compensated = PeriodicSphereMStepReducer(8, sync_every=1, fourier_radius_cutoff=2)
    naive = PeriodicSphereMStepReducer(8, sync_every=1, fourier_radius_cutoff=2, error_feedback=False)
    for _ in range(128):
        compensated.step(num, den)
        naive.step(num, den)
    exact = compensated.sphere.pack(num*128, den*128)
    good = compensated.sphere.pack(compensated.global_num, compensated.global_den)
    bad = naive.sphere.pack(naive.global_num, naive.global_den)
    assert (good-exact).abs().max() < (bad-exact).abs().max() / 20
    for actual, expected in zip(_reducer_conserved_sum(compensated), (num*128, den*128)):
        torch.testing.assert_close(actual, expected, atol=3e-12, rtol=3e-14)
    assert compensated.communication_stats["wire_bytes_sent"] == 0
    with DevicePool(["cpu"] * 3) as pool:
        reducer = PeriodicSphereMStepReducer(8, pool=pool, sync_every=3, fourier_radius_cutoff=2)
        for step in range(6):
            reducer.step([(num, den)] * 3, force_sync=step == 0)
        assert reducer.sync_count == 2
        reducer.flush()
        stats = reducer.communication_stats
        assert stats["steps"] == 6 and stats["sync_count"] == 3
        assert stats["wire_bytes_sent"] == 3 * 2 * 3 * len(reducer.sphere) * 4
        assert stats["dense_fp64_equivalent_bytes"] == 6 * 2 * 3 * math.prod(shape) * 8
        assert stats["compression_ratio"] == stats["dense_fp64_equivalent_bytes"] / stats["wire_bytes_sent"]


def test_periodic_invalid_step_does_not_mutate_state():
    reducer = PeriodicSphereMStepReducer(8, sync_every=2, fourier_radius_cutoff=2)
    num = torch.ones((8, 8, 5), dtype=torch.complex128)
    den = torch.ones((8, 8, 5), dtype=torch.float64)
    reducer.step(num, den)
    before = tuple(x.clone() for x in reducer._locals[0])
    with pytest.raises(ValueError):
        reducer.step(num, den, fourier_radius_cutoff=9)
    assert reducer.step_count == 1 and reducer.sync_count == 0
    assert all(torch.equal(a, b) for a, b in zip(before, reducer._locals[0]))
    reducer.step(num, den, fourier_radius_cutoff=3)
    assert reducer.sync_count == 2  # old-support pending flush, then new support


def test_periodic_fp32_twosum_preserves_worker_and_temporal_cancellation():
    shape = (8, 8, 5)
    den = torch.zeros(shape, dtype=torch.float64)
    parts = [(torch.full(shape, complex(x, x), dtype=torch.complex128), den)
             for x in (1e8, 1., -1e8)]
    with DevicePool(["cpu"] * 3) as pool:
        reducer = PeriodicSphereMStepReducer(8, pool=pool, sync_every=1, fourier_radius_cutoff=2,
            accumulation_dtype=torch.float32)
        reducer.step(parts)
        wire = reducer.sphere.pack(reducer.global_num, reducer.global_den)
        assert torch.equal(wire[:2], torch.ones_like(wire[:2]))
    reducer = PeriodicSphereMStepReducer(8, sync_every=1, fourier_radius_cutoff=2,
        accumulation_dtype=torch.float32)
    for num, den in parts:
        reducer.step(num, den)
    wire = reducer.sphere.pack(reducer.global_num, reducer.global_den)
    assert torch.equal(wire[:2], torch.ones_like(wire[:2]))


def test_periodic_fp32_twosum_carries_worker_low_across_sync_boundaries():
    shape = (8, 8, 5)
    def part(value):
        return (torch.full(shape, complex(value, -value), dtype=torch.complex128),
                torch.full(shape, value, dtype=torch.float64))

    with DevicePool(["cpu"] * 2) as pool:
        reducer = PeriodicSphereMStepReducer(8, pool=pool, sync_every=1,
            fourier_radius_cutoff=2, accumulation_dtype=torch.float32)
        reducer.step([part(1e8), part(1.)])
        reducer.step([part(-1e8), part(0.)])
        wire = reducer.sphere.pack(reducer.global_num, reducer.global_den)
        expected = torch.ones_like(wire)
        expected[1].neg_()
        assert torch.equal(wire, expected)


def test_cpu_mstep_matches_independent_identity_slice_and_dc():
    _, y, _, _, _, _ = _inputs(n=3)
    weights = torch.tensor([.25, .5, .75])
    expected = _identity_backprojection_reference(y, weights, 2)
    with DevicePool(["cpu"] * 4) as pool:
        actual = distributed_mstep_backproject(
            y, torch.eye(3).repeat(3, 1, 1), particle_weights=weights,
            fourier_radius_cutoff=2., return_accumulators=True, pool=pool,
        )
    _assert_reconstruction(actual, expected, atol=1e-6, rtol=1e-6)
    assert actual[2][0, 0, 0].item() == 1.5
    assert actual[1][0, 0, 0].imag.item() == 0.0


@pytest.mark.parametrize("shards", [1, 4, 8])
def test_cpu_particle_mstep_empty_shards_and_half_isolation(shards):
    _, y, _, ctf, weights, shifts = _inputs(n=3)
    rotations = _rotations(3)
    kwargs = dict(particle_weights=weights, shifts=shifts, fourier_radius_cutoff=2., return_accumulators=True)
    with DevicePool(["cpu"]) as single, DevicePool(["cpu"] * shards) as pool:
        expected = distributed_mstep_backproject(y, rotations, ctf, pool=single, **kwargs)
        actual = distributed_mstep_backproject(y, rotations, ctf, pool=pool, **kwargs)
        _assert_reconstruction(actual, expected)
        _assert_hermitian(actual[1], actual[2])
        half = torch.tensor([0, 1, 1])
        half_kwargs = {k: value for k, value in kwargs.items() if k != "return_accumulators"}
        halves = distributed_gold_standard_mstep(y, rotations, ctf, half_set=half, pool=pool, **half_kwargs)
        changed = y.clone()
        changed[half == 1] = changed[half == 1] * 11 + 7j
        mutated = distributed_gold_standard_mstep(changed, rotations, ctf, half_set=half, pool=pool, **half_kwargs)
        for i in (0, 2, 3):
            assert torch.equal(halves[i], mutated[i]), f"Half-B leaked into Half-A output {i}"
        assert not torch.equal(halves[1], mutated[1])


def test_cpu_device_pool_hybrid_grid_matches_soft_expansion():
    v, y, poses, ctf, _, _ = _inputs(n=3, m=7)
    with DevicePool(["cpu"]) as single, DevicePool(["cpu"] * 4) as pool:
        dense = distributed_pose_sharded_estep(
            v, y, poses, ctf, topk=3, pool=single, pose_chunk_size=7,
            fourier_radius_cutoff=2.,
        )
        expected = distributed_mstep_backproject(
            y[:, None].expand(-1, 3, -1, -1).reshape(-1, 8, 5).contiguous(),
            poses[dense.top_indices].reshape(-1, 3, 3).contiguous(),
            ctf[:, None].expand(-1, 3, -1).reshape(-1, 9).contiguous(),
            particle_weights=dense.topk_weights.float().reshape(-1),
            fourier_radius_cutoff=2., return_accumulators=True, pool=single,
        )
        actual = distributed_2d_shared_pose_em_step(
            v, y, poses, ctf, topk=3, pool=pool, dp_size=2, mp_size=2,
            pose_chunk_size=2, fourier_radius_cutoff=2.,
        )
    _assert_reconstruction(actual[:3], expected, atol=3e-6, rtol=3e-6)
    _assert_summary(actual[3], (dense.top_scores, dense.top_indices, dense.lse, dense.topk_weights, dense.captured_mass), atol=2e-6, rtol=2e-6)


def test_cpu_globally_empty_particles_and_half_sets():
    _, y, _, ctf, weights, shifts = _inputs(n=3)
    rotations = _rotations(3)
    with DevicePool(["cpu"] * 4) as pool:
        empty = distributed_mstep_backproject(
            y[:0], rotations[:0], ctf[:0], particle_weights=weights[:0],
            shifts=shifts[:0], pool=pool, return_accumulators=True,
        )
        for tensor in empty:
            assert torch.count_nonzero(tensor) == 0
        halves = distributed_gold_standard_mstep(
            y, rotations, ctf, half_set=torch.ones(3, dtype=torch.long),
            pool=pool, fourier_radius_cutoff=2.,
        )
    for i in (0, 2, 3):
        assert torch.count_nonzero(halves[i]) == 0
    assert torch.count_nonzero(halves[1]) > 0


@pytest.fixture
def gpu_inputs(monkeypatch, request):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from triton.runtime import driver

    # Triton's standard autotuner flush buffer is 256 MiB by itself. These
    # correctness tests share the GPU with a real reconstruction; reduce that
    # temporary allocation only inside this fixture and restore it afterwards.
    # The resulting autotune timings are deliberately not performance evidence.
    monkeypatch.setattr(
        driver.active, "get_empty_cache_for_benchmark",
        lambda: torch.empty(1024 * 1024, dtype=torch.int8, device="cuda:0"),
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    data = _inputs("cuda:0", d=32, n=5, m=11)
    yield data
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    request.node.user_properties.append(("peak_gpu_tensor_bytes", peak))
    assert peak < 128 * 1024 ** 2


def test_gpu_pose_streaming_matches_native_energy_baseline(gpu_inputs):
    v, y, rotations, ctf, _, shifts = gpu_inputs
    energy = triton_estep_pose_search_v2(v, y, rotations, ctf, shifts=shifts, fourier_radius_cutoff=5.)
    expected = _expected(-energy.double() / (2 * 1.3 * .7), 4)
    with DevicePool(["cuda:0"] * 4) as pool:
        result = distributed_pose_sharded_estep(
            v, y, rotations, ctf, pool=pool, topk=4, pose_chunk_size=2,
            shifts=shifts, fourier_radius_cutoff=5., sigma2=1.3, temperature=.7,
        )
    _assert_summary(result, tuple(x.to(result.top_scores.dtype) if x.is_floating_point() else x for x in expected), atol=2e-4, rtol=2e-5)
    with DevicePool(["cpu"] * 4) as cpu_pool:
        cpu_result = distributed_pose_sharded_estep(
            v.cpu(), y.cpu(), rotations.cpu(), ctf.cpu(), pool=cpu_pool,
            topk=4, pose_chunk_size=2, shifts=shifts.cpu(),
            fourier_radius_cutoff=5., sigma2=1.3, temperature=.7,
        )
    _assert_summary(cpu_result, tuple(x.cpu().to(cpu_result.top_scores.dtype) if x.is_floating_point() else x.cpu() for x in expected), atol=2e-4, rtol=2e-5)


def test_gpu_mstep_and_kx_zero_plane_match_native_baseline(gpu_inputs):
    _, y, _, ctf, weights, shifts = gpu_inputs
    rotations = _rotations(y.shape[0], "cuda:0")
    kwargs = dict(particle_weights=weights, shifts=shifts, fourier_radius_cutoff=5.)
    num, den = triton_mstep_backproject(y, rotations, ctf, **kwargs)
    expected = (wiener_reconstruct_3d(num, den), num, den)
    with DevicePool(["cuda:0"] * 4) as pool:
        actual = distributed_mstep_backproject(y, rotations, ctf, pool=pool, return_accumulators=True, **kwargs)
    _assert_reconstruction(actual, expected)
    with DevicePool(["cpu"] * 4) as cpu_pool:
        cpu_actual = distributed_mstep_backproject(
            y.cpu(), rotations.cpu(), ctf.cpu(), pool=cpu_pool,
            particle_weights=weights.cpu(), shifts=shifts.cpu(),
            fourier_radius_cutoff=5., return_accumulators=True,
        )
    _assert_reconstruction(cpu_actual, tuple(x.cpu() for x in expected), atol=3e-5, rtol=3e-5)
    _assert_hermitian(actual[1], actual[2])
    # This would fail by a factor of two if boundary-plane reduction added a
    # Friedel partner instead of applying the kernel's averaging projection.
    torch.testing.assert_close(actual[2][:, :, 0], den[:, :, 0].to(actual[2].dtype), atol=2e-5, rtol=2e-5)


def test_gpu_compact_transport_and_periodic_fp64_conservation(gpu_inputs):
    _, y, _, ctf, weights, shifts = gpu_inputs
    rotations = _rotations(y.shape[0], y.device)
    sphere = ActiveFourierSphere(32, 5)
    kwargs = dict(particle_weights=weights, shifts=shifts, fourier_radius_cutoff=5.,
                  return_accumulators=True)
    with DevicePool(["cuda:0"] * 3) as pool:
        dense = distributed_mstep_backproject(y, rotations, ctf, pool=pool, **kwargs)
        compact = distributed_mstep_backproject(y, rotations, ctf, pool=pool,
            compact_active_sphere=True, transport_dtype=torch.float32, **kwargs)
        expected = sphere.unpack(sphere.pack(dense[1], dense[2]))
        _assert_reconstruction(compact, (wiener_reconstruct_3d(*expected), *expected), atol=3e-5, rtol=3e-5)
        reducer = PeriodicSphereMStepReducer(32, pool=pool, sync_every=2, fourier_radius_cutoff=3)
        n, d = dense[1] * .123456789, dense[2] * .987654321
        reducer.step([(n, d)] * 3)
        reducer.step([(n, d)] * 3, fourier_radius_cutoff=5)
        for actual, target in zip(_reducer_conserved_sum(reducer), (n*6, d*6)):
            torch.testing.assert_close(actual, target, atol=1e-12, rtol=1e-13)
        reducer.flush(flush_residuals=True)
        expected = sphere.unpack(sphere.pack(n*6, d*6))
        _assert_reconstruction((reducer.global_num, reducer.global_den), expected, atol=1e-12, rtol=1e-13)


def test_gpu_gold_standard_matches_independent_half_calls(gpu_inputs):
    _, y, _, ctf, weights, shifts = gpu_inputs
    rotations = _rotations(y.shape[0], "cuda:0")
    half = torch.tensor([0, 1, 0, 1, 1], device=y.device)
    kwargs = dict(particle_weights=weights, shifts=shifts, fourier_radius_cutoff=5.)
    with DevicePool(["cuda:0"] * 4) as pool:
        actual = distributed_gold_standard_mstep(y, rotations, ctf, half_set=half, pool=pool, **kwargs)
        changed = y.clone()
        changed[half == 1] = 9 * changed[half == 1] + 1j
        mutated = distributed_gold_standard_mstep(changed, rotations, ctf, half_set=half, pool=pool, **kwargs)
    for mask, vi, ni, wi in ((half == 0, 0, 2, 3), (half == 1, 1, 4, 5)):
        num, den = triton_mstep_backproject(
            y[mask], rotations[mask], ctf[mask], particle_weights=weights[mask],
            shifts=shifts[mask], fourier_radius_cutoff=5.,
        )
        _assert_reconstruction((actual[vi], actual[ni], actual[wi]), (wiener_reconstruct_3d(num, den), num, den))
    for i in (0, 2, 3):
        assert torch.equal(actual[i], mutated[i]), f"Half-B leaked into Half-A output {i}"
    assert not torch.equal(actual[1], mutated[1])


def test_gpu_hybrid_grid_on_nondefault_caller_stream(gpu_inputs):
    v, y, poses, ctf, _, _ = gpu_inputs
    energy = triton_estep_pose_search_v2(v, y, poses, ctf, fourier_radius_cutoff=5.)
    dense = _expected(-energy.double() / 2.0, 3)
    selected = poses[dense[1]].reshape(-1, 3, 3).contiguous()
    expanded_y = y[:, None].expand(-1, 3, -1, -1).reshape(-1, 32, 17).contiguous()
    expanded_ctf = ctf[:, None].expand(-1, 3, -1).reshape(-1, 9).contiguous()
    num, den = triton_mstep_backproject(
        expanded_y, selected, expanded_ctf,
        particle_weights=dense[3].float().reshape(-1), fourier_radius_cutoff=5.,
    )
    expected = (wiener_reconstruct_3d(num, den), num, den)
    caller = torch.cuda.Stream(device="cuda:0")
    with DevicePool(["cuda:0"] * 4) as pool, torch.cuda.stream(caller):
        actual = distributed_2d_shared_pose_em_step(
            v, y, poses, ctf, topk=3, pool=pool, dp_size=2, mp_size=2,
            pose_chunk_size=2, fourier_radius_cutoff=5.,
        )
    torch.cuda.current_stream().wait_stream(caller)
    _assert_reconstruction(actual[:3], expected, atol=3e-5, rtol=3e-5)
    _assert_summary(actual[3], dense, atol=2e-4, rtol=2e-5)


def _compact_inputs(data):
    v, y, _, ctf, _, shifts = data
    radius = min(4, y.shape[1] // 2 - 1)
    entries = [(kx, ky) for ky in range(-radius, radius + 1) for kx in range(radius + 1)
               if kx * kx + ky * ky <= radius * radius and (kx > 0 or ky >= 0)]
    kx = torch.tensor([x for x, _ in entries], device=y.device, dtype=torch.int32)
    ky = torch.tensor([z for _, z in entries], device=y.device, dtype=torch.int32)
    compact = y[:, ky.long() % y.shape[1], kx.long()].contiguous()
    w = torch.linspace(.3, 1.2, len(entries), device=y.device)
    return v, compact, _rotations(y.shape[0], y.device), shifts, ctf, kx, ky, w


def test_gpu_local_cone_particle_order_and_empty_shards(gpu_inputs):
    v, y, rotations, shifts, ctf, kx, ky, w = _compact_inputs(gpu_inputs)
    cone = _rotations(3, y.device)
    offsets = torch.tensor([[0., 0.], [.25, -.5]], device=y.device)
    args = (v, y, rotations, shifts, ctf, cone, offsets, kx, ky, w)
    expected = triton_estep_local_cone(*args, d0=32)
    with DevicePool(["cuda:0"] * 8) as pool:
        actual = distributed_estep_local_cone(*args, pool=pool, d0=32)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)


@pytest.mark.parametrize("per_particle_weights", [False, True])
def test_gpu_ctf_refine_particle_order_and_empty_shards(gpu_inputs, per_particle_weights):
    v, y, rotations, shifts, ctf, kx, ky, w = _compact_inputs(gpu_inputs)
    if per_particle_weights:
        w = (torch.arange(1, y.shape[0] + 1, device=y.device)[:, None] * w).contiguous()
    offsets = torch.tensor([-200., 0., 100., 250.], device=y.device)
    args = (v, y, rotations, shifts, ctf, offsets, kx, ky, w)
    expected = triton_refine_defocus_1d(*args, d0=32, chunk_size=2)
    with DevicePool(["cuda:0"] * 8) as pool:
        actual = distributed_refine_defocus_1d(*args, pool=pool, d0=32, chunk_size=2)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)


def _free_tcp_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _gloo_worker(rank, world_size, dp_size, mp_size, port):
    """Top-level spawn target; failures propagate through ProcessContext.join."""
    torch.set_num_threads(1)
    with DistributedContext(
        backend="gloo", init_method=f"tcp://127.0.0.1:{port}",
        world_size=world_size, rank=rank, local_rank=rank,
        dp_size=dp_size, mp_size=mp_size,
    ) as context:
        assert context.world_size == world_size
        assert context.rank == rank
        assert context.local_rank == rank
        assert dist.get_world_size(context.particle_group) == dp_size
        assert dist.get_world_size(context.pose_group) == mp_size
        # Different pose columns deliberately carry different deltas: a world
        # reduction would mix those independent replicas and fail this check.
        reducer = PeriodicSphereMStepReducer(8, context=context, sync_every=2, fourier_radius_cutoff=2)
        value = 1 + context.particle_rank + 10 * context.pose_rank
        local_num = torch.full((8, 8, 5), complex(value, -value), dtype=torch.complex128)
        local_den = torch.full((8, 8, 5), value, dtype=torch.float64)
        calls = []
        original_reduce = dist.all_reduce

        def recording_reduce(tensor, *args, **kwargs):
            calls.append((tuple(tensor.shape), tensor.dtype, kwargs.get("group")))
            return original_reduce(tensor, *args, **kwargs)

        dist.all_reduce = recording_reduce
        try:
            reducer.step(local_num, local_den)
            assert reducer.sync_count == 0
            reducer.step(local_num * .25, local_den * .25)
        finally:
            dist.all_reduce = original_reduce
        total = 1.25 * (dp_size * (1 + 10 * context.pose_rank) + dp_size * (dp_size - 1) / 2)
        expected_wire = torch.empty((3, len(reducer.sphere)), dtype=torch.float64)
        expected_wire[0].fill_(total)
        expected_wire[1].fill_(-total)
        expected_wire[2].fill_(total)
        torch.testing.assert_close(reducer.sphere.pack(reducer.global_num, reducer.global_den), expected_wire,
                                   atol=0, rtol=0)
        assert len(calls) == int(dp_size > 1)
        if calls:
            assert calls[0] == ((3, len(reducer.sphere)), torch.float32, context.particle_group)
        # Radius shrink retains the unsent high-frequency deltas on each rank;
        # expansion recovers them in that same particle group.
        reducer.step(local_num * .125, local_den * .125, fourier_radius_cutoff=1)
        reducer.step(local_num * 0, local_den * 0, fourier_radius_cutoff=4)
        expected_wire = torch.empty((3, len(reducer.sphere)), dtype=torch.float64)
        expected_wire[0].fill_(total * 1.1)
        expected_wire[1].fill_(-total * 1.1)
        expected_wire[2].fill_(total * 1.1)
        torch.testing.assert_close(reducer.sphere.pack(reducer.global_num, reducer.global_den), expected_wire,
                                   atol=1e-13, rtol=1e-15)
        raw = torch.randn((3, 137), dtype=torch.float64, generator=torch.Generator().manual_seed(95))
        raw[:, 17:20] = 12.

        def score(start, stop, device):
            return raw[:, start:stop].to(device)

        summary = distributed_pose_sharded_score_fn(
            score, 3, 137, topk=7, context=context, pose_chunk_size=11,
        )
        _assert_summary(summary, _expected(raw, 7))
        # Some pose shards are empty and others have fewer than B elements.
        tiny = distributed_pose_sharded_score_fn(
            lambda a, b, device: raw[:, a:b].to(device), 3, 2,
            topk=7, context=context, pose_chunk_size=1,
        )
        _assert_summary(tiny, _expected(raw[:, :2], 7))
        empty_bank = distributed_pose_sharded_score_fn(
            lambda a, b, device: raw[:, a:b].to(device), 3, 0,
            topk=7, context=context, pose_chunk_size=1,
        )
        _assert_summary(empty_bank, _expected(raw[:, :0].to(empty_bank.top_scores.dtype), 7))
        v, y, poses, ctf, weights, shifts = _inputs(n=3, m=11)
        rotations = _rotations(3)
        kwargs = dict(particle_weights=weights, shifts=shifts, fourier_radius_cutoff=2., return_accumulators=True)
        with DevicePool(["cpu"]) as single:
            exact_weights = torch.tensor([.25, .5, .75])
            identity = distributed_mstep_backproject(
                y, torch.eye(3).repeat(3, 1, 1), context=context,
                particle_weights=exact_weights, fourier_radius_cutoff=2.,
                return_accumulators=True,
            )
            _assert_reconstruction(identity, _identity_backprojection_reference(y, exact_weights, 2), atol=1e-6, rtol=1e-6)
            expected_m = distributed_mstep_backproject(y, rotations, ctf, pool=single, **kwargs)
            actual_m = distributed_mstep_backproject(y, rotations, ctf, context=context, **kwargs)
            _assert_reconstruction(actual_m, expected_m, atol=2e-6, rtol=2e-6)
            compact_m = distributed_mstep_backproject(y, rotations, ctf, context=context,
                compact_active_sphere=True, transport_dtype=torch.float32, **kwargs)
            compact_expected = ActiveFourierSphere(8, 2).unpack(
                ActiveFourierSphere(8, 2).pack(expected_m[1], expected_m[2]))
            _assert_reconstruction(compact_m, (wiener_reconstruct_3d(*compact_expected), *compact_expected),
                                   atol=2e-6, rtol=2e-6)
            empty_m = distributed_mstep_backproject(
                y[:0], rotations[:0], ctf[:0], context=context,
                particle_weights=weights[:0], shifts=shifts[:0],
                fourier_radius_cutoff=2., return_accumulators=True,
            )
            for tensor in empty_m:
                assert torch.count_nonzero(tensor) == 0
            half = torch.tensor([0, 1, 1])
            half_kwargs = {key: value for key, value in kwargs.items() if key != "return_accumulators"}
            actual_halves = distributed_gold_standard_mstep(y, rotations, ctf, half_set=half, context=context, **half_kwargs)
            expected_halves = distributed_gold_standard_mstep(y, rotations, ctf, half_set=half, pool=single, **half_kwargs)
            _assert_reconstruction(actual_halves, expected_halves, atol=2e-6, rtol=2e-6)
            mutated_y = y.clone()
            mutated_y[half == 1] *= 5
            mutated = distributed_gold_standard_mstep(mutated_y, rotations, ctf, half_set=half, context=context, **half_kwargs)
            for i in (0, 2, 3):
                assert torch.equal(actual_halves[i], mutated[i])
            compact = _compact_inputs((v, y, poses, ctf, weights, shifts))
            cv, cy, cr, cs, cc, kx, ky, wk = compact
            cone = _rotations(2)
            offsets = torch.tensor([[0., 0.], [.25, -.5]])
            cone_args = (cv, cy, cr, cs, cc, cone, offsets, kx, ky, wk)
            local_reference = distributed_estep_local_cone(*cone_args, pool=single, d0=8)
            local_actual = distributed_estep_local_cone(*cone_args, context=context, d0=8)
            torch.testing.assert_close(local_actual, local_reference, atol=2e-6, rtol=2e-6)
            df_offsets = torch.tensor([-100., 0., 150.])
            per_particle_w = (torch.arange(1, 4)[:, None] * wk).contiguous()
            df_args = (cv, cy, cr, cs, cc, df_offsets, kx, ky, per_particle_w)
            df_reference = distributed_refine_defocus_1d(*df_args, pool=single, d0=8)
            df_actual = distributed_refine_defocus_1d(*df_args, context=context, d0=8)
            torch.testing.assert_close(df_actual, df_reference, atol=2e-6, rtol=2e-6)
            # The dense posterior reference is an independent N*B expansion.
            dense = distributed_pose_sharded_estep(
                v, y, poses, ctf, topk=3, pool=single, pose_chunk_size=11,
                fourier_radius_cutoff=2.,
            )
            selected = poses[dense.top_indices].reshape(-1, 3, 3).contiguous()
            expanded_y = y[:, None].expand(-1, 3, -1, -1).reshape(-1, 8, 5).contiguous()
            expanded_ctf = ctf[:, None].expand(-1, 3, -1).reshape(-1, 9).contiguous()
            expected_em = distributed_mstep_backproject(
                expanded_y, selected, expanded_ctf, pool=single,
                particle_weights=dense.topk_weights.float().reshape(-1),
                fourier_radius_cutoff=2., return_accumulators=True,
            )
            import triton_cryoem.distributed as distributed_module
            native_backproject = distributed_module._soft_backproject
            backproject_calls = []

            def recording_backproject(*args, **kw):
                backproject_calls.append(True)
                return native_backproject(*args, **kw)

            calls.clear()
            distributed_module._soft_backproject = recording_backproject
            dist.all_reduce = recording_reduce
            try:
                actual_em = distributed_2d_shared_pose_em_step(
                    v.clone() if rank == 0 else torch.zeros_like(v),
                    y, poses, ctf, topk=3, context=context,
                    pose_chunk_size=2, fourier_radius_cutoff=2.,
                )
            finally:
                distributed_module._soft_backproject = native_backproject
                dist.all_reduce = original_reduce
            assert len(backproject_calls) == int(dp_size > 1 or context.pose_rank == 0)
            if dp_size == 1:
                assert not calls
            _assert_reconstruction(actual_em[:3], expected_em, atol=3e-6, rtol=3e-6)
            _assert_summary(actual_em[3], (dense.top_scores, dense.top_indices, dense.lse, dense.topk_weights, dense.captured_mass), atol=2e-6, rtol=2e-6)
        dist.barrier()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("dp_size,mp_size", [(2, 1), (4, 1), (1, 4), (2, 2)])
def test_real_gloo_particle_pose_and_hybrid_grids(dp_size, mp_size):
    world_size = dp_size * mp_size
    process_context = mp.spawn(
        _gloo_worker, args=(world_size, dp_size, mp_size, _free_tcp_port()),
        nprocs=world_size, join=False,
    )
    deadline = time.monotonic() + 150
    try:
        while time.monotonic() < deadline:
            if process_context.join(timeout=1):
                return
        pytest.fail(f"Gloo {dp_size}x{mp_size} grid timed out (possible collective deadlock)")
    finally:
        for process in process_context.processes:
            if process.is_alive():
                process.terminate()
        for process in process_context.processes:
            process.join(timeout=5)
