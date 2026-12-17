"""Unit tests for TritonCryoEM v0.1.0 operators (adjointness, chirality, shifts, cubic, CUDA configs)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import pytest

import triton_cryoem as tce
import triton_cryoem_kernels as tck

triton_dispatch = pytest.mark.skipif(not hasattr(tck, "triton"), reason="Triton dispatch tables")


def _random_so3(count: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    q = torch.randn((count, 4), generator=g, dtype=torch.float64)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    r = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(count, 3, 3)
    return r.to(device=device, dtype=torch.float32).contiguous()


def _hermitian_inner_2d(a: torch.Tensor, b: torch.Tensor) -> float:
    """Weighted real inner product on 2D rfft2 half-plane matching SPEC.md."""
    # a, b: [N, D, H]
    D = a.shape[1]
    H = D // 2 + 1
    a64 = a.detach().cpu().to(torch.complex128)
    b64 = b.detach().cpu().to(torch.complex128)
    prod = (a64.real * b64.real + a64.imag * b64.imag)
    # Interior kx in [1, D//2 - 1] has weight 2; kx == D//2 has weight 0 (outside disk) or 1;
    # On kx == 0, independent half-axis ky in [0, D//2 - 1]: ky == 0 has weight 1, ky in [1, D//2 - 1] has weight 2 (since stored symmetrically at D-ky, each stored entry carries weight 1 when summing all D rows except ky=D//2).
    # Using full-plane reconstruction via irfft2->fft2 gives exact Parseval-equivalent inner product!
    af = torch.fft.fft2(torch.fft.irfft2(a64, s=(D, D)), norm=None)
    bf = torch.fft.fft2(torch.fft.irfft2(b64, s=(D, D)), norm=None)
    return float((af.real * bf.real + af.imag * bf.imag).sum().item())


def _hermitian_inner_3d(a: torch.Tensor, b: torch.Tensor) -> float:
    """Exact real inner product on 3D rfftn Hermitian half-volume via full-spectrum lift."""
    D = a.shape[0]
    a64 = a.detach().cpu().to(torch.complex128)
    b64 = b.detach().cpu().to(torch.complex128)
    af = torch.fft.fftn(torch.fft.irfftn(a64, s=(D, D, D)), dim=(0, 1, 2))
    bf = torch.fft.fftn(torch.fft.irfftn(b64, s=(D, D, D)), dim=(0, 1, 2))
    return float((af.real * bf.real + af.imag * bf.imag).sum().item())


def _make_hermitian_3d(D: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    real_vol = torch.randn((D, D, D), generator=g, dtype=torch.float32)
    return torch.fft.rfftn(torch.fft.fftshift(real_vol)).to(device=device, dtype=torch.complex64).contiguous()


def _make_hermitian_2d(N: int, D: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    real_img = torch.randn((N, D, D), generator=g, dtype=torch.float32)
    return torch.fft.rfft2(torch.fft.fftshift(real_img, dim=(-2, -1))).to(device=device, dtype=torch.complex64).contiguous()


def _make_ctf_params(N: int, seed: int, apix: float, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    du = 12000.0 + 8000.0 * torch.rand((N,), generator=g)
    dv = du + 1000.0 * (torch.rand((N,), generator=g) - 0.5)
    alpha = math.pi * torch.rand((N,), generator=g)
    lam = torch.full((N,), 0.01968748)
    cs = torch.full((N,), 2.7e7)
    wa = torch.full((N,), 0.10)
    px = torch.full((N,), apix)
    bfac = torch.zeros((N,))
    phi = torch.zeros((N,))
    return torch.stack([du, dv, alpha, lam, cs, wa, px, bfac, phi], dim=-1).to(device=device, dtype=torch.float32).contiguous()


@triton_dispatch
def test_cuda_and_hip_autotune_contract(monkeypatch):
    """Red Line #1: IS_HIP=False must NEVER emit waves_per_eu and must include num_stages in {1, 2}."""
    monkeypatch.setattr(tck, "IS_HIP", False)
    for kname in ("project", "estep", "backproject"):
        cfgs = tck.make_autotune_configs(kname)
        assert len(cfgs) > 0
        stages = set()
        for c in cfgs:
            assert "waves_per_eu" not in c.kwargs, f"CUDA config leaked waves_per_eu in {kname}"
            stages.add(c.num_stages)
        assert {1, 2}.issubset(stages), f"CUDA num_stages must cover [1, 2], got {stages}"

    for helper in (tck._estep_configs_v2, tck._estep_split_configs_v2):
        cfgs = helper()
        stages = set()
        for c in cfgs:
            assert "waves_per_eu" not in c.kwargs
            stages.add(c.num_stages)
        assert {1, 2}.issubset(stages)

    monkeypatch.setattr(tck, "IS_HIP", True)
    hip_cfgs = tck.make_autotune_configs("estep")
    waves = {c.kwargs.get("waves_per_eu") for c in hip_cfgs}
    assert {1, 2, 4}.issubset(waves)


@pytest.mark.parametrize("arch, processors, n, m, k, expected_split", [
    ("cuda:sm_89", 76, 1024, 64, 31000, False),  # RTX 4080, 128 tiles
    ("hip:gfx1201", 32, 1024, 64, 31000, False),  # RX 9070 XT
    ("cuda:sm_89", 76, 16 * 75, 32, 257, True),
    ("cuda:sm_89", 76, 16 * 75 + 1, 32, 257, False),  # Partial final tile
    ("cuda:sm_89", 76, 16, 32, 256, False),
    ("hip:gfx1201", 32, 16 * 63, 32, 257, True),
    ("hip:gfx1201", 32, 16 * 64, 32, 257, False),
    ("cuda:sm_120", 170, 16 * 170, 32, 257, True),
])
@triton_dispatch
def test_estep_split_dispatch(monkeypatch, arch, processors, n, m, k, expected_split):
    device = torch.device("cuda:0")  # PyTorch also uses 'cuda' for HIP devices
    monkeypatch.setitem(tck._target_cache, ("cuda", 0), arch)
    monkeypatch.setitem(tck._estep_sms_v2, ("cuda", 0), processors)
    monkeypatch.setattr(tck, "IS_HIP", arch.startswith("hip:"))
    assert tck._estep_use_split_v2(n, m, k, device) is expected_split


@pytest.mark.parametrize("name, n, d, use_v1", [
    ("NVIDIA GeForce RTX 4060 Ti", 1024, 256, True),
    ("NVIDIA GeForce RTX 4060 Ti", 1024, 320, False),
    ("NVIDIA GeForce RTX 4060 Ti", 512, 192, True),
    ("NVIDIA GeForce RTX 4060 Ti", 511, 192, False),
    ("NVIDIA GeForce RTX 4080", 1024, 320, True),
    ("NVIDIA GeForce RTX 4080", 1024, 318, False),
    ("NVIDIA GeForce RTX 4080 Laptop GPU", 1024, 192, False),
    ("NVIDIA GeForce RTX 4090", 1024, 64, True),
    ("NVIDIA GeForce RTX 4090", 1024, 128, False),
    ("NVIDIA GeForce RTX 4090", 1024, 320, False),
    ("NVIDIA GeForce RTX 5090", 1024, 128, True),
    ("Tesla T4", 1024, 128, True),
    ("Tesla T4", 1024, 192, False),
])
@triton_dispatch
def test_mstep_device_table(monkeypatch, name, n, d, use_v1):
    props = SimpleNamespace(name=name)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    assert tck._prefer_mstep_scatter.__wrapped__(torch.device("cuda:0"), n, d) is use_v1


@triton_dispatch
def test_5090_calibration(monkeypatch, tmp_path):
    from benchmarks.scripts.benchmark_dispatch import save_calibration

    device = torch.device("cuda:0")
    props = SimpleNamespace(name="NVIDIA GeForce RTX 5090")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(tck, "_target_key", lambda _: "cuda:sm_120")
    monkeypatch.setattr(tck, "IS_HIP", False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    prefer = tck._prefer_mstep_scatter.__wrapped__
    path = tck._mstep_calibration_path(device, 1024, 192)
    assert not prefer(device, 1024, 192)
    timings = {"mstep_v1": {"median_ms": 2.0}, "mstep_v2": {"median_ms": 3.0}}
    assert save_calibration(path, timings) == "v1"
    assert prefer(device, 1024, 192)
    assert not prefer(device, 1024, 256)
    assert not prefer(device, 512, 192)
    monkeypatch.setattr(tck.triton, "__version__", "different-build")
    assert not prefer(device, 1024, 192)
    timings["mstep_v1"]["median_ms"] = 4.0
    assert save_calibration(path, timings) == "v2"
    assert path.read_bytes() == b"v2\n"
    timings["mstep_v1"]["median_ms"] = float("nan")
    with pytest.raises(ValueError):
        save_calibration(path, timings)
    assert path.read_bytes() == b"v2\n"


@pytest.mark.parametrize("hip, shifted, interpolation, weighted, ctf_on, radius, use_v1", [
    (False, False, "linear", False, True, None, True),
    (False, False, "linear", False, True, 31.0, True),
    (False, True, "linear", False, True, None, False),
    (False, False, "cubic", False, True, None, False),
    (False, False, "linear", True, True, None, False),
    (False, False, "linear", False, False, None, False),
    (False, False, "linear", False, True, 30, False),
    (True, False, "linear", False, True, None, False),
])
@triton_dispatch
def test_public_mstep_dispatch(monkeypatch, hip, shifted, interpolation, weighted, ctf_on, radius, use_v1):
    n, d = 1024, 64
    particles = torch.empty(n, d, d // 2 + 1, device="meta", dtype=torch.complex64)
    rotations = torch.empty(n, 3, 3, device="meta")
    ctf = torch.empty(n, 9, device="meta") if ctf_on else None
    weights = torch.empty(n, device="meta") if weighted else None
    shifts = torch.empty(n, 2, device="meta") if shifted else None
    monkeypatch.setattr(tck, "IS_HIP", hip)
    monkeypatch.setattr(tck, "_box", lambda tensor, name, volume: tensor.shape[1])
    monkeypatch.setattr(tck, "_prefer_mstep_scatter", lambda device, n, d: True)
    v1, v2 = Mock(), Mock()
    monkeypatch.setattr(tck, "triton_mstep_backproject_v1", v1)
    monkeypatch.setattr(tck, "triton_mstep_backproject_v2", v2)
    common = dict(particle_weights=weights, fourier_radius_cutoff=radius)
    options = dict(shifts=shifts, interpolation=interpolation)
    result = tce.triton_mstep_backproject(particles, rotations, ctf, **common, **options)
    if use_v1:
        v1.assert_called_once_with(particles, rotations, ctf, **common)
        v2.assert_not_called()
        assert result is v1.return_value
    else:
        v2.assert_called_once_with(particles, rotations, ctf, **common, **options)
        v1.assert_not_called()
        assert result is v2.return_value


@pytest.fixture
def gpu_device():
    for name in ("cuda", "xpu"):
        module = getattr(torch, name, None)
        if module is not None and module.is_available():
            return torch.device(name)
    if hasattr(tce, "metal") and torch.backends.mps.is_available():
        return torch.device("mps")
    pytest.skip("GPU required for operator execution tests")


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("use_shifts", [False, True])
@pytest.mark.parametrize("use_ctf", [False, True])
def test_strict_adjointness_and_kx0_hermitian(gpu_device, interpolation: str, use_shifts: bool, use_ctf: bool):
    """Red Lines #2, #3, #5: Verify <P V, Y>_R == <V, P* Y>_R (< 1e-5) and kx=0 Hermitian symmetry."""
    device = gpu_device
    D, N = 32, 24
    radius = D // 2 - 2 if interpolation == "cubic" else D // 2 - 1

    V = _make_hermitian_3d(D, 101, device)
    Y = _make_hermitian_2d(N, D, 202, device)
    R = _random_so3(N, 303, device)
    shifts = None
    if use_shifts:
        g = torch.Generator(device="cpu").manual_seed(404)
        shifts = (3.5 * (torch.rand((N, 2), generator=g) - 0.5)).to(device=device, dtype=torch.float32).contiguous()
    ctf = _make_ctf_params(N, 505, 1.5, device) if use_ctf else None

    # Mask Y outside disk so inner product compares exact active disk operator
    H = D // 2 + 1
    ymask = torch.zeros((D, H), dtype=torch.bool, device=device)
    for iy in range(D):
        ky = iy if iy < D // 2 else iy - D
        for kx in range(H):
            if kx * kx + ky * ky <= radius * radius and not (kx == 0 and ky == -D // 2):
                ymask[iy, kx] = True
    Y_masked = torch.where(ymask[None, :, :], Y, torch.zeros_like(Y))

    PV = tce.triton_project(V, R, fourier_radius_cutoff=radius, shifts=shifts, interpolation=interpolation)
    if ctf is not None:
        # Modulate PV by exact CTF via zero-pose single-particle check or backproject CTF=1 vs CTF
        # Verify full CTF-modulated adjointness: <CTF * P(V), Y> == <V, M_step(Y, ctf)>
        coeff = tck._prepare_ctf(ctf, D)
        # Reconstruct CTF grid on CPU/GPU identically to SPEC.md
        axx, axy, ayy, a4, b2, phi, amp, wa = coeff.unbind(-1)
        ky_v = torch.where(torch.arange(D, device=device) < D // 2, torch.arange(D, device=device), torch.arange(D, device=device) - D).float()[None, :, None]
        kx_v = torch.arange(H, device=device).float()[None, None, :]
        u = kx_v * kx_v + ky_v * ky_v
        chi = axx[:, None, None] * (kx_v ** 2) + axy[:, None, None] * (kx_v * ky_v) + ayy[:, None, None] * (ky_v ** 2) - a4[:, None, None] * (u ** 2) + phi[:, None, None]
        ctf_grid = -torch.exp(-b2[:, None, None] * u) * (amp[:, None, None] * torch.sin(chi) + wa[:, None, None] * torch.cos(chi))
        PV_eff = torch.where(ymask[None, :, :], PV * ctf_grid, torch.zeros_like(PV))
    else:
        PV_eff = torch.where(ymask[None, :, :], PV, torch.zeros_like(PV))

    G_num, G_den = tce.triton_mstep_backproject(
        Y_masked, R, ctf, fourier_radius_cutoff=radius, shifts=shifts, interpolation=interpolation
    )
    getattr(torch, device.type).synchronize()

    lhs = _hermitian_inner_2d(PV_eff, Y_masked)
    rhs = _hermitian_inner_3d(V, G_num)
    rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12)
    assert rel_err < 1e-5, f"Adjointness failed ({interpolation}, shifts={use_shifts}, ctf={use_ctf}): rel_err={rel_err:.3e}"
    assert float(G_den.min().item()) >= 0.0

    # Check kx=0 and Nyquist plane Hermitian conjugate symmetry on G_num
    idx = (-torch.arange(D, device=device)) % D
    for c_plane in (0, D // 2):
        plane = G_num[:, :, c_plane]
        partner = torch.conj(plane[idx][:, idx])
        herr = float((torch.linalg.norm(plane - partner) / torch.linalg.norm(G_num).clamp_min(1e-12)).item())
        assert herr < 1e-6, f"Hermitian symmetry violated on plane c={c_plane}: {herr:.3e}"


def test_estep_zero_residual_and_pose_recovery(gpu_device):
    """Verify exact pose recovery and zero residual when P == CTF * Project(V, shifts)."""
    device = gpu_device
    D, N, M = 32, 16, 12
    V = _make_hermitian_3d(D, 777, device)
    R_cand = _random_so3(M, 888, device)
    gt_idx = torch.arange(N, device=device) % M
    R_gt = R_cand[gt_idx].contiguous()
    g = torch.Generator(device="cpu").manual_seed(999)
    shifts = (2.0 * (torch.rand((N, 2), generator=g) - 0.5)).to(device=device, dtype=torch.float32).contiguous()
    ctf = _make_ctf_params(N, 1111, 1.34, device)

    # Generate clean shifted + CTF-modulated particles
    P_clean = tce.triton_project(V, R_gt, shifts=shifts, interpolation="linear")
    coeff = tck._prepare_ctf(ctf, D)
    axx, axy, ayy, a4, b2, phi, amp, wa = coeff.unbind(-1)
    H = D // 2 + 1
    ky_v = torch.where(torch.arange(D, device=device) < D // 2, torch.arange(D, device=device), torch.arange(D, device=device) - D).float()[None, :, None]
    kx_v = torch.arange(H, device=device).float()[None, None, :]
    u = kx_v * kx_v + ky_v * ky_v
    chi = axx[:, None, None] * (kx_v ** 2) + axy[:, None, None] * (kx_v * ky_v) + ayy[:, None, None] * (ky_v ** 2) - a4[:, None, None] * (u ** 2) + phi[:, None, None]
    ctf_grid = -torch.exp(-b2[:, None, None] * u) * (amp[:, None, None] * torch.sin(chi) + wa[:, None, None] * torch.cos(chi))
    P_obs = (P_clean * ctf_grid).contiguous()

    scores = tce.triton_estep_pose_search(V, P_obs, R_cand, ctf, shifts=shifts, interpolation="linear")
    getattr(torch, device.type).synchronize()
    pred_idx = torch.argmin(scores, dim=1)
    assert torch.equal(pred_idx, gt_idx), "Failed to recover exact ground-truth poses with shifts + CTF"
    gt_scores = scores[torch.arange(N, device=device), gt_idx]
    assert float(gt_scores.max().item()) < 1e-3 * float(scores.mean().item())

    # Verify Wiener 3D reconstruction helper runs cleanly
    g_num, g_den = tce.triton_mstep_backproject(P_obs, R_gt, ctf, shifts=shifts)
    vol_rec = tce.wiener_reconstruct_3d(g_num, g_den, regularization=1.0)
    assert vol_rec.shape == (D, D, D) and vol_rec.dtype == torch.float32
