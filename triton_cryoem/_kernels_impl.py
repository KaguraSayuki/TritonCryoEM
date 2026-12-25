"""FP32 Triton V1/V2 operators, validation caches, and adaptive dispatch for SPEC.md."""

import hashlib
import json
import math
import os
import platform
import types as _types_v2
import weakref
from itertools import product
from functools import lru_cache, wraps
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice

from ._kernels_v1 import (
    _backproject,
    _backproject_kernel,
    _coords,
    _ctf_at,
    _ctf_coeff_kernel,
    _estep_finish,
    _estep_from_slices,
    _estep_kernel,
    _frequency_cache,
    _prepare_ctf,
    _project_kernel,
    _real_view,
    _scatter_corner,
    _symmetrize_backproject_kernel,
)
from ._kernels_v2 import (
    _backproject_cubic_kernel_v2,
    _backproject_cubic_v2,
    _backproject_gather_v2,
    _brick_gather_v2,
    _coords_v2,
    _cubic_weight_v2,
    _estep_configs_v2,
    _estep_fused_configs_v2,
    _estep_pack_v2,
    _estep_sample_v2,
    _estep_scores_fused_v2,
    _estep_scores_split_v2,
    _estep_scores_v2,
    _estep_sms_v2,
    _estep_split_configs_v2,
    _frequency_cache_v2,
    _gather_geometry_v2,
    _gather_sources_v2,
    _local_tent_v2,
    _nyquist_scatter_v2,
    _plane_bricks_v2,
    _project_kernel_v2,
    _radius_v2,
    _scatter_cubic_corner_v2,
    _shift_phase_v2,
    _shifts_v2,
)


IS_HIP = (torch.version.hip is not None)


def make_autotune_configs(kernel: str) -> list[triton.Config]:
    """Return fresh configs; read IS_HIP at call time for contract auditing."""
    if kernel not in ("project", "estep", "backproject"):
        raise ValueError(f"Unknown kernel: {kernel!r}")
    configs = []
    for bk, bm, warps in product((128, 256), (1, 2, 4) if kernel == "estep" else (None,), (4, 8)):
        for backend_value in ((1, 2, 4) if IS_HIP else (1, 2)):
            kwargs = {"BLOCK_K": bk}
            if bm is not None:
                kwargs["BLOCK_M"] = bm
            if IS_HIP:
                kwargs["waves_per_eu"] = backend_value
            configs.append(triton.Config(kwargs, num_warps=warps,
                                         num_stages=1 if IS_HIP else backend_value))
    return configs



_validation_cache = {}
_target_cache = {}

def _target_key(device):
    key = (device.type, device.index)
    if key not in _target_cache:
        if device.type == "xpu":
            arch = "xpu:" + torch.xpu.get_device_name(device)
        else:
            props = torch.cuda.get_device_properties(device)
            if torch.version.hip is not None:
                arch = "hip:" + str(props.gcnArchName)
            else:
                arch = f"cuda:sm_{props.major}{props.minor}"
        _target_cache[key] = arch
    return _target_cache[key]


def _on_input_device(fn):
    first_name = fn.__code__.co_varnames[0]
    @wraps(fn)
    def invoke(*args, **kwargs):
        first = args[0] if args else kwargs.get(first_name)
        if isinstance(first, torch.Tensor) and first.device.type in ("cuda", "xpu"):
            runtime = torch.xpu if first.device.type == "xpu" else torch.cuda
            with runtime.device(first.device):
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)
    return invoke


def _radius(D, value):
    if value is None:
        return D // 2 - 1
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("fourier_radius_cutoff must be a Python int, float or None")
    if value < 0 or value > D // 2 - 1:
        raise ValueError(f"fourier_radius_cutoff must be in [0, {D // 2 - 1}]")
    if not math.isfinite(value) or value != math.floor(value):
        raise ValueError("fourier_radius_cutoff must be a finite integer")
    r = int(value)
    if not 0 <= r <= D // 2 - 1:
        raise ValueError(f"fourier_radius_cutoff must be in [0, {D // 2 - 1}]")
    return r


def _tensor(t, name, dtype, device=None):
    if not isinstance(t, torch.Tensor) or t.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if t.device.type not in ("cuda", "xpu") or (device is not None and t.device != device):
        raise ValueError(f"{name} must be on the same CUDA/HIP/XPU device")
    if not t.is_contiguous() or t.is_conj() or t.is_neg():
        raise ValueError(f"{name} must be contiguous with resolved view bits")


def _box(t, name, is_volume):
    _tensor(t, name, torch.complex64)
    if t.ndim != 3:
        raise ValueError(f"{name} must have three dimensions")
    D, H = t.shape[-2:]
    if D < 4 or D % 2 or H != D // 2 + 1 or (is_volume and t.shape[0] != D) or t.shape[0] < 1:
        raise ValueError(f"Invalid {name} half-spectrum shape {tuple(t.shape)}")
    return D


def _rotations(rotations, device, N=None):
    _tensor(rotations, "rotations", torch.float32, device)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or rotations.shape[0] < 1:
        raise ValueError("rotations must have shape [count,3,3] with count >= 1")
    if N is not None and rotations.shape[0] != N:
        raise ValueError("M-step needs one rotation per particle")


def _check_values_once(t, kind, D):
    # Hold no strong reference to user tensors.  The callback prevents stale
    # id reuse and unbounded accumulation when short-lived inputs are used.
    try:
        version = t._version
    except RuntimeError:  # Inference tensors have no mutation version counter.
        version = None
    key = (id(t), kind, D)
    cached = _validation_cache.get(key)
    if cached is not None and cached[0]() is t and cached[1] == version:
        return
    if t.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise ValueError("Warm up each parameter tensor/version before graph capture")
    valid = torch.isfinite(t).all()
    if kind == "weights":
        valid = valid & (t >= 0).all()
    else:
        valid = valid & (t[:, 3] > 0).all() & (t[:, 4] >= 0).all()
        valid = valid & ((t[:, 5] >= 0) & (t[:, 5] <= 1)).all()
        valid = valid & (t[:, 6] > 0).all() & (t[:, 7] >= 0).all()
        # Check the actual FP32 preprocessing and supported phase envelope,
        # including overflow from tiny pixel sizes or extreme physical inputs.
        coeff = _prepare_ctf(t, D)
        u = float((D // 2 - 1) ** 2)
        phase_bound = (coeff[:, :3].abs().sum(dim=1) * u
                       + coeff[:, 3].abs() * (u * u) + coeff[:, 5].abs())
        valid = valid & torch.isfinite(coeff).all() & torch.isfinite(phase_bound).all()
    if not bool(valid.item()):
        raise ValueError(f"Invalid or overflowing {kind} parameters")
    ref = weakref.ref(t, lambda dead, k=key: _validation_cache.pop(k, None))
    _validation_cache[key] = (ref, version)


def _parameters(ctf_params, particle_weights, N, D, device):
    if ctf_params is not None:
        _tensor(ctf_params, "ctf_params", torch.float32, device)
        if ctf_params.shape != (N, 9):
            raise ValueError("ctf_params must have shape [N,9]")
        _check_values_once(ctf_params, "CTF", D)
    if particle_weights is not None:
        _tensor(particle_weights, "particle_weights", torch.float32, device)
        if particle_weights.shape != (N,):
            raise ValueError("particle_weights must have shape [N]")
        _check_values_once(particle_weights, "weights", D)




@_on_input_device
def triton_project(volume: torch.Tensor, rotations: torch.Tensor, *,
                   fourier_radius_cutoff: float | None = None) -> torch.Tensor:
    D = _box(volume, "volume", True)
    _rotations(rotations, volume.device)
    r = _radius(D, fourier_radius_cutoff)
    flat, kx, ky = _coords(volume.device, D, r)
    M, K = rotations.shape[0], flat.numel()
    output = torch.zeros((M, D, D // 2 + 1), dtype=torch.complex64, device=volume.device)
    _project_kernel[lambda meta: (triton.cdiv(K, meta["BLOCK_K"]), M)](
        _real_view(volume), rotations, flat, kx, ky, _real_view(output),
        D, M, K, _target_key(volume.device), enable_fp_fusion=False)
    return output




@_on_input_device
def triton_estep_pose_search(
    volume: torch.Tensor,
    particles: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor | None = None,
    *,
    fourier_radius_cutoff: float | None = None,
) -> torch.Tensor:
    """Full nonnegative, multiplicity-weighted squared residuals [N,M]."""
    D = _box(volume, "volume", True)
    if _box(particles, "particles", False) != D or particles.device != volume.device:
        raise ValueError("particles and volume must have the same box size and device")
    _rotations(rotations, volume.device)
    r = _radius(D, fourier_radius_cutoff)
    _parameters(ctf_params, None, particles.shape[0], D, volume.device)
    flat, kx, ky = _coords(volume.device, D, r)
    slices = triton_project(volume, rotations, fourier_radius_cutoff=r)
    coeff = _prepare_ctf(ctf_params, D)
    return _estep_from_slices(slices, particles, coeff, flat, kx, ky)


@_on_input_device
def triton_mstep_backproject(
    particles: torch.Tensor,
    rotations: torch.Tensor,
    ctf_params: torch.Tensor | None = None,
    *,
    particle_weights: torch.Tensor | None = None,
    fourier_radius_cutoff: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strict real adjoint numerator and linear-weight coverage denominator."""
    D = _box(particles, "particles", False)
    N = particles.shape[0]
    _rotations(rotations, particles.device, N)
    r = _radius(D, fourier_radius_cutoff)
    _parameters(ctf_params, particle_weights, N, D, particles.device)
    flat, kx, ky = _coords(particles.device, D, r)
    coeff = _prepare_ctf(ctf_params, D)
    return _backproject(particles, rotations, coeff, particle_weights, flat, kx, ky)


triton_project_v1 = triton_project
triton_estep_pose_search_v1 = triton_estep_pose_search
triton_mstep_backproject_v1 = triton_mstep_backproject


# ---------------------------------------------------------------------------
# V2 additions. The entire V1 source above remains byte-for-byte unchanged.
# Freeze the V1 E-step's global projector lookup before rebinding the defaults.
# Without this, the V1 alias would silently benchmark the V2 projector.
import types as _types_v2

_v1_estep_impl = triton_estep_pose_search_v1.__wrapped__
_v1_estep_globals = dict(_v1_estep_impl.__globals__)
_v1_estep_globals["triton_project"] = triton_project_v1
_v1_estep_frozen = _types_v2.FunctionType(
    _v1_estep_impl.__code__, _v1_estep_globals, _v1_estep_impl.__name__,
    _v1_estep_impl.__defaults__, _v1_estep_impl.__closure__)
_v1_estep_frozen.__kwdefaults__ = _v1_estep_impl.__kwdefaults__
_v1_estep_frozen.__annotations__ = _v1_estep_impl.__annotations__
triton_estep_pose_search_v1 = _on_input_device(_v1_estep_frozen)



@_on_input_device
def triton_project_v2(volume: torch.Tensor, rotations: torch.Tensor, *,
                      fourier_radius_cutoff: float | None = None,
                      shifts: torch.Tensor | None = None,
                      interpolation: str = "linear") -> torch.Tensor:
    """Project with optional pixel shifts (row, column) and cubic interpolation."""
    D = _box(volume, "volume", True)
    _rotations(rotations, volume.device)
    r = _radius_v2(D, fourier_radius_cutoff, interpolation)
    _shifts_v2(shifts, rotations.shape[0], D, volume.device)
    flat, kx, ky = _coords_v2(volume.device, D, r)
    M, K = rotations.shape[0], flat.numel()
    output = torch.zeros((M, D, D // 2 + 1), dtype=torch.complex64, device=volume.device)
    _project_kernel_v2[lambda meta: (triton.cdiv(K, meta["BLOCK_K"]), M)](
        _real_view(volume), rotations, flat, kx, ky, _real_view(output),
        shifts if shifts is not None else flat,
        D, M, K, K, False, shifts is not None, interpolation == "cubic",
        _target_key(volume.device), enable_fp_fusion=False)
    return output




def _estep_use_split_v2(N, M, K, device):
    """Give small score grids parallelism along K, using no partial buffer."""
    key = (device.type, device.index)
    # The CUDA occupancy heuristic does not apply to XPU. Direct reduction
    # won on all five measured B580 sizes at N=1024 and M=64.
    if device.type == "xpu":
        return False
    if key not in _estep_sms_v2:
        _estep_sms_v2[key] = torch.cuda.get_device_properties(device).multi_processor_count
    score_tiles = triton.cdiv(N, 16) * triton.cdiv(M, 32)
    # On Ada the 1024 x 64 score grid already has 128 direct CTAs at
    # the largest tile size. Prefer register accumulation from one wave
    # onward there; retain the two-wave crossover on other targets.
    waves = 1 if _target_key(device) == "cuda:sm_89" else 2
    return K > 256 and score_tiles < waves * _estep_sms_v2[key]


# Only used to keep a sparse retry from becoming the first tuning sample.
# Triton owns each (N, M, K, target) configuration, including its launch options.
_warm_score_shapes = set()


def _score_packed_v2(features, slices, flat, split, *, table=None, flags=None):
    """Run the public FP32 reduction, optionally for selected rows only."""
    N, M, K, KP = len(features), len(slices), flat.numel(), features.size(-1)
    key = (features.device, N, M, K, split)
    repair = flags is not None and key in _warm_score_shapes
    # Use the same int32 argument type and the same autotune key for both
    # specializations. Never read a global last-selected launch configuration.
    near = flags if repair else flat
    if split:
        # Both autotune trials and graph replays must begin with fresh zeros.
        # Keep untouched candidate rows separate from the atomic destination.
        out = features.new_zeros((N, M))
        kernel = _estep_scores_split_v2
    else:
        out = table if repair else features.new_empty((N, M))
        kernel = _estep_scores_v2

    def grid(meta):
        tiles = (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(M, meta["BLOCK_M"]))
        return (*tiles, triton.cdiv(K, meta["BLOCK_K"])) if split else tiles

    kernel[grid](features, slices, flat, out, near, repair, N, M, K, KP,
                 _target_key(features.device), enable_fp_fusion=False)
    if not repair:
        # A cold disk hit already computed all rows. Return them directly.
        _warm_score_shapes.add(key)
        return out
    return torch.where(flags[:, None].bool(), out, table) if split else out


@_on_input_device
def _estep_fused_experiment_v2(volume, particles, rotations, ctf_params=None, *,
                               fourier_radius_cutoff=None):
    """Ablation: sample once per particle tile with no global slice buffer."""
    D = _box(volume, "volume", True)
    if _box(particles, "particles", False) != D or particles.device != volume.device:
        raise ValueError("particles and volume must have the same box size and device")
    _rotations(rotations, volume.device)
    r = _radius(D, fourier_radius_cutoff)
    N, M = particles.shape[0], rotations.shape[0]
    _parameters(ctf_params, None, N, D, volume.device)
    flat, kx, ky = _coords_v2(volume.device, D, r)
    K = flat.numel()
    KP = triton.cdiv(K, 128) * 128
    coeff = _prepare_ctf(ctf_params, D)
    features = torch.empty((N, 3, KP), dtype=torch.float32, device=volume.device)
    scores = torch.empty((N, M), dtype=torch.float32, device=volume.device)
    _estep_pack_v2[(triton.cdiv(K, 256), N)](
        _real_view(particles), coeff if coeff is not None else flat,
        flat, kx, ky, features, flat, D, K, KP, coeff is not None, False,
        BLOCK=256, num_warps=4, enable_fp_fusion=False)
    _estep_scores_fused_v2[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),
                                           triton.cdiv(M, meta["BLOCK_M"]))](
        features, _real_view(volume), rotations, flat, kx, ky, scores,
        D, N, M, K, KP, _target_key(volume.device), enable_fp_fusion=False)
    return scores


@_on_input_device
def triton_estep_pose_search_v2(volume: torch.Tensor, particles: torch.Tensor,
                                rotations: torch.Tensor,
                                ctf_params: torch.Tensor | None = None, *,
                                fourier_radius_cutoff: float | None = None,
                                shifts: torch.Tensor | None = None,
                                interpolation: str = "linear") -> torch.Tensor:
    """Direct FP32 squared residuals with particle/pose reuse and no partials."""
    D = _box(volume, "volume", True)
    if _box(particles, "particles", False) != D or particles.device != volume.device:
        raise ValueError("particles and volume must have the same box size and device")
    _rotations(rotations, volume.device)
    r = _radius_v2(D, fourier_radius_cutoff, interpolation)
    N, M = particles.shape[0], rotations.shape[0]
    _shifts_v2(shifts, N, D, volume.device)
    _parameters(ctf_params, None, N, D, volume.device)
    flat, kx, ky = _coords_v2(volume.device, D, r)
    K = flat.numel()
    KP = triton.cdiv(K, 128) * 128
    coeff = _prepare_ctf(ctf_params, D)
    features = torch.empty((N, 3, KP), dtype=torch.float32, device=volume.device)
    slices = torch.empty((M, 2, KP), dtype=torch.float32, device=volume.device)
    split = _estep_use_split_v2(N, M, K, volume.device)
    _estep_pack_v2[(triton.cdiv(K, 256), N)](
        _real_view(particles), coeff if coeff is not None else flat,
        flat, kx, ky, features, shifts if shifts is not None else flat,
        D, K, KP, coeff is not None, shifts is not None,
        BLOCK=256, num_warps=4, enable_fp_fusion=False)
    target = _target_key(volume.device)
    _project_kernel_v2[lambda meta: (triton.cdiv(K, meta["BLOCK_K"]), M)](
        _real_view(volume), rotations, flat, kx, ky, slices, flat,
        D, M, K, KP, True, False, interpolation == "cubic", target,
        enable_fp_fusion=False)
    return _score_packed_v2(features, slices, flat, split)


@_on_input_device
def triton_mstep_backproject_v2(particles: torch.Tensor, rotations: torch.Tensor,
                                ctf_params: torch.Tensor | None = None, *,
                                particle_weights: torch.Tensor | None = None,
                                fourier_radius_cutoff: float | None = None,
                                shifts: torch.Tensor | None = None,
                                interpolation: str = "linear"):
    """Strict adjoint with sparse plane/brick target gather and periodic edges."""
    D = _box(particles, "particles", False)
    N = particles.shape[0]
    _rotations(rotations, particles.device, N)
    r = _radius_v2(D, fourier_radius_cutoff, interpolation)
    _shifts_v2(shifts, N, D, particles.device)
    _parameters(ctf_params, particle_weights, N, D, particles.device)
    coeff = _prepare_ctf(ctf_params, D)
    if interpolation == "cubic":
        return _backproject_cubic_v2(particles, rotations, coeff, particle_weights, r, shifts)
    return _backproject_gather_v2(particles, rotations, coeff, particle_weights, r,
                                shifts=shifts)


# Exact target gather with a plane-to-brick
# sparse incidence list. Each plane enumerates a 2D brick grid along its two
# non-dominant normal axes; it never tests every volume brick against all N.


triton_project = triton_project_v2
triton_estep_pose_search = triton_estep_pose_search_v2


# Exact desktop device names and sampled box sizes from the upstream timing matrix.
# The workload has CTF, unit weights, full linear support and no shifts.
_SCATTER_BOXES = {
    ("Tesla T4", 1024): (64, 128),
    ("NVIDIA GeForce RTX 4060 Ti", 1024): (64, 128, 192, 256),
    ("NVIDIA GeForce RTX 4060 Ti", 512): (192,),
    ("NVIDIA GeForce RTX 4080", 1024): (64, 128, 192, 256, 320),
    ("NVIDIA GeForce RTX 4090", 1024): (64,),
    ("NVIDIA GeForce RTX 5090", 1024): (64, 128),
}


def _mstep_calibration_path(device, N, D):
    if device.type != "cuda":
        return None
    props = torch.cuda.get_device_properties(device)
    if (props.name != "NVIDIA GeForce RTX 5090" or IS_HIP
            or N != 1024 or D not in (192, 256, 320)):
        return None
    # Bump the cache schema when the timed algorithms or workload change.
    key = (props.name, str(getattr(props, "uuid", "")), _target_key(device),
           platform.system(), platform.release(), torch.__version__,
           torch.version.cuda, triton.__version__, N, D)
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "triton-cryoem" / "mstep-v1" / (digest + ".txt")


@lru_cache(maxsize=128)
def _prefer_mstep_scatter(device, N, D):
    if device.type == "xpu":
        # Full-radius, linear, unweighted with CTF only (guards below).
        return (N == 1024 and D in (64, 128, 192)
                and _target_key(device) == "xpu:Intel(R) Arc(TM) B580 Graphics")
    name = torch.cuda.get_device_properties(device).name
    if D in _SCATTER_BOXES.get((name, N), ()):
        return True
    path = _mstep_calibration_path(device, N, D)
    if path is not None:
        try:
            return path.read_bytes() == b"v1\n"
        except OSError:
            pass
    return False


def triton_mstep_backproject(particles: torch.Tensor, rotations: torch.Tensor,
                             ctf_params: torch.Tensor | None = None, *,
                             particle_weights: torch.Tensor | None = None,
                             fourier_radius_cutoff: float | None = None,
                             shifts: torch.Tensor | None = None,
                             interpolation: str = "linear") -> tuple[torch.Tensor, torch.Tensor]:
    """Choose scatter or gather for the input device and supported options."""
    if (not IS_HIP and shifts is None and ctf_params is not None and particle_weights is None
            and isinstance(interpolation, str) and interpolation == "linear"):
        D = _box(particles, "particles", False)
        if (_radius(D, fourier_radius_cutoff) == D // 2 - 1
                and _prefer_mstep_scatter(particles.device, particles.shape[0], D)):
            return triton_mstep_backproject_v1(
                particles, rotations, ctf_params, particle_weights=particle_weights,
                fourier_radius_cutoff=fourier_radius_cutoff)
    return triton_mstep_backproject_v2(
        particles, rotations, ctf_params, particle_weights=particle_weights,
        fourier_radius_cutoff=fourier_radius_cutoff, shifts=shifts,
        interpolation=interpolation)
