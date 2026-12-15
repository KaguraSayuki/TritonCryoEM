import pytest
import torch

from triton_cryoem import polar_ring_fft as p


pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    .split(":")[0] != "gfx1201",
    reason="Requires AMD gfx1201 with ROCm",
)


@pytest.mark.parametrize("local,chunk", [(True, 16), (False, 9)])
@torch.no_grad()
def test_shifted_rings_and_prepared_banks(monkeypatch, local, chunk):
    from triton_cryoem import _polar_shift_wmma as wm

    rng = torch.Generator(device="cpu").manual_seed(701)
    images = torch.randn(3, 128, 128, generator=rng)
    images[1].zero_()
    images[1, 64, 127] = 1.0
    images *= torch.tensor([1e4, 1.0, 1e-4])[:, None, None]
    raw = torch.fft.rfft2(images.cuda())
    g = p.PolarRingGrid(
        128, radius=55., n_rings=11, n_phi=64, bandlimit=12, device="cuda"
    )
    from triton_cryoem.class2d import scorer_from_2d_templates
    sc = scorer_from_2d_templates(raw[:1], grid=g, matrix_dtype=torch.float16)
    weights = (
        torch.randn(3, 11, 64, generator=rng).abs().add_(0.2).cuda().contiguous()
    )
    if local:
        axis = torch.arange(-2, 3, dtype=torch.float32)
        offsets = torch.cartesian_prod(axis, axis)
        offsets = offsets[offsets.square().sum(-1).argsort(stable=True)]
        centers = torch.tensor([[0.25, -0.375], [-1.125, 0.625], [2.375, -3.25]])
        ss = (offsets[None] + centers[:, None]).cuda()
    else:
        axis = torch.linspace(-24, 24, 7)
        ss = torch.cartesian_prod(axis, axis).cuda()

    plan = wm._product(ss)
    assert plan is not None
    expected = weights[:, None] * p._resample_shifted_particles(raw, ss, g)
    actual = torch.cat(list(wm._stream(raw, weights, g, 120, *plan)), dim=1)
    error = torch.linalg.vector_norm((actual - expected).flatten(2), dim=-1)
    norm = torch.linalg.vector_norm(expected.flatten(2), dim=-1)
    assert torch.all(error / norm.clamp_min(1e-30) < 4e-6)

    original = wm.prepare_shifted_cross
    hits = []

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        hits.append(result is not None and len(result) > 0)
        return result

    monkeypatch.setattr(wm, "prepare_shifted_cross", spy)
    prepared = sc.prepare_observations(
        raw, shifts=ss, weights=weights, shift_chunk_size=chunk
    )
    assert hits and all(hits)
    width, count = chunk, (25 if local else 49)
    slices = [(lo, min(lo + width, count)) for lo in range(0, count, width)]
    assert [(lo, hi) for lo, hi, _ in prepared.cross_harmonics] == slices
    for lo, hi, bank in prepared.cross_harmonics:
        ref = sc._prepare_cross_harmonics(expected[:, lo:hi])
        actual_bank = bank["packed"].float() * bank["scale"][..., None]
        reference = ref["packed"].float() * ref["scale"][..., None]
        assert actual_bank.shape == reference.shape
        relative = (actual_bank - reference).norm() / reference.norm().clamp_min(1e-30)
        assert relative < 3e-4


@torch.no_grad()
def test_product_validates_every_particle():
    from triton_cryoem import _polar_shift_wmma as wm

    axis = torch.arange(-2, 3, dtype=torch.float32)
    grid = torch.cartesian_prod(axis, axis)
    centers = torch.tensor([[0.25, -0.375], [1.125, 2.625], [-3.25, 0.125]])
    ss = (grid[None] + centers[:, None]).cuda()
    assert wm._product(ss) is not None
    assert wm._product(ss[:, :-1].contiguous()) is None
    altered = ss.clone()
    altered[1, 7, 0] += 0.125
    assert wm._product(altered[:1]) is not None
    assert wm._product(altered) is None
