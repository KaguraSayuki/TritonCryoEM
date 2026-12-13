"""Public Python package wrapper re-exporting V1/V2 Triton Cryo-EM operators."""

from __future__ import annotations

import torch

import triton_cryoem_kernels as _impl
from triton_cryoem_kernels import (
    IS_HIP,
    make_autotune_configs,
    triton_estep_pose_search,
    triton_estep_pose_search_v1,
    triton_estep_pose_search_v2,
    triton_mstep_backproject,
    triton_mstep_backproject_v1,
    triton_mstep_backproject_v2,
    triton_project,
    triton_project_v1,
    triton_project_v2,
)

__version__ = "0.2.0"


def wiener_reconstruct_3d(
    g_num: torch.Tensor,
    g_den: torch.Tensor,
    regularization: float | torch.Tensor = 1.0,
    return_real: bool = True,
) -> torch.Tensor:
    """Apply regularized Wiener filtering to M-step accumulator half-volumes.

    Follows the torch-projectors real-space centering contract:
    centered real-space volume = fftshift(irfftn(G_num / (G_den + tau), s=(D,D,D))).
    """
    if g_num.ndim != 3 or g_den.shape != g_num.shape:
        raise ValueError(f"Mismatched G_num {tuple(g_num.shape)} and G_den {tuple(g_den.shape)}")
    D = g_num.shape[0]
    denom = torch.clamp(g_den, min=0.0) + regularization
    f_est = g_num / denom
    if not return_real:
        return f_est
    vol = torch.fft.irfftn(f_est, s=(D, D, D), dim=(0, 1, 2))
    return torch.fft.fftshift(vol, dim=(0, 1, 2))
