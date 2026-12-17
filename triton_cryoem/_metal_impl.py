"""Darwin implementation of the public Fourier operators without a Triton runtime."""

import torch

from .metal.ops import _coefficients
from .metal import (
    estep_pose_search as triton_estep_pose_search,
    mstep_backproject as triton_mstep_backproject,
    project as triton_project,
)

IS_HIP = False
triton_project_v1 = triton_project_v2 = triton_project
triton_estep_pose_search_v1 = triton_estep_pose_search_v2 = triton_estep_pose_search
triton_mstep_backproject_v2 = triton_mstep_backproject


def triton_mstep_backproject_v1(*args, **kwargs):
    return triton_mstep_backproject(*args, mode="scatter", **kwargs)


def make_autotune_configs(*args, **kwargs):
    raise NotImplementedError(
        "Triton autotuning requires CUDA/HIP."
    )


def _prepare_ctf(ctf_params, D):
    return (
        None if ctf_params is None else _coefficients(ctf_params.contiguous(), len(ctf_params), D)
    )


def _ctf_at(Coeff, n, kx, ky, HAS_CTF):
    """Torch counterpart of the legacy quadratic CTF helper for diagnostic scripts."""
    x, y = kx.float(), ky.float()
    if not HAS_CTF:
        return torch.ones_like(x)
    axx, axy, ayy, a4, b2, phase, amp, wa = Coeff[n].unbind(-1)
    u = x * x + y * y
    chi = axx * x.square() + axy * x * y + ayy * y.square() - a4 * u.square() + phase
    return -torch.exp(-b2 * u) * (amp * chi.sin() + wa * chi.cos())
