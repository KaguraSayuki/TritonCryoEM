"""In-VRAM compensated FP64/TwoSum M-step accumulators, BCC SO(3) local cones, and shift stencils."""
from __future__ import annotations

import math
from typing import Literal

import torch
import triton
import triton.language as tl

from ._kernels_impl import _real_view
from ._refinement_common import (
    rodrigues_exp_so3, build_bcc_so3_cone_grid, build_shift_stencil, build_octahedral_group,
)


@triton.jit
def _twosum_accum_kernel(
    Hi,
    Lo,
    Batch,
    N_ELEM,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N_ELEM
    a = tl.load(Hi + idx, mask, 0.0)
    lo = tl.load(Lo + idx, mask, 0.0)
    b = tl.load(Batch + idx, mask, 0.0)

    # Error-free Knuth TwoSum (valid regardless of |a| vs |b|; fusion disabled at launch)
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    lo_new = lo + e

    # Renormalize once so `Hi` always holds the leading rounded sum
    s_final = s + lo_new
    lo_final = lo_new - (s_final - s)

    tl.store(Hi + idx, s_final, mask)
    tl.store(Lo + idx, lo_final, mask)


def twosum_add_inplace(hi: torch.Tensor, lo: torch.Tensor, batch: torch.Tensor) -> None:
    """In-VRAM error-free Knuth TwoSum update `hi + lo += batch` (FP32 tensors or real views)."""
    if hi.shape != lo.shape or hi.shape != batch.shape:
        raise ValueError(f"Mismatched TwoSum shapes: {hi.shape}, {lo.shape}, {batch.shape}")
    if hi.is_complex():
        twosum_add_inplace(torch.view_as_real(hi), torch.view_as_real(lo), torch.view_as_real(batch))
        return
    n_elem = hi.numel()
    _twosum_accum_kernel[(triton.cdiv(n_elem, 256),)](
        hi.reshape(-1),
        lo.reshape(-1),
        batch.reshape(-1),
        n_elem,
        BLOCK=256,
        enable_fp_fusion=False,
    )


class InVRAMAccumulator:
    """Persistent GPU-resident M-step accumulator (eliminates 96 GiB PCIe round-trips)."""

    def __init__(
        self,
        D: int,
        device: torch.device | str = "cuda",
        mode: Literal["fp64", "twosum_fp32"] = "fp64",
    ) -> None:
        self.D = int(D)
        self.H = self.D // 2 + 1
        self.device = torch.device(device)
        self.mode = mode
        if mode == "fp64":
            self.num = torch.zeros((self.D, self.D, self.H), dtype=torch.complex128, device=self.device)
            self.den = torch.zeros((self.D, self.D, self.H), dtype=torch.float64, device=self.device)
            self.num_lo = None
            self.den_lo = None
        elif mode == "twosum_fp32":
            self.num = torch.zeros((self.D, self.D, self.H), dtype=torch.complex64, device=self.device)
            self.num_lo = torch.zeros((self.D, self.D, self.H), dtype=torch.complex64, device=self.device)
            self.den = torch.zeros((self.D, self.D, self.H), dtype=torch.float32, device=self.device)
            self.den_lo = torch.zeros((self.D, self.D, self.H), dtype=torch.float32, device=self.device)
        else:
            raise ValueError(f"Unsupported accumulator mode: {mode}")

    def zero_(self) -> None:
        self.num.zero_()
        self.den.zero_()
        if self.num_lo is not None:
            self.num_lo.zero_()
            self.den_lo.zero_()

    def add_batch(self, gn_fp32: torch.Tensor, gd_fp32: torch.Tensor) -> None:
        if self.mode == "fp64":
            self.num.add_(gn_fp32.to(torch.complex128))
            self.den.add_(gd_fp32.to(torch.float64))
        else:
            twosum_add_inplace(self.num, self.num_lo, gn_fp32)
            twosum_add_inplace(self.den, self.den_lo, gd_fp32)

    def finalize_fp64(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "fp64":
            return self.num, self.den
        num64 = self.num.to(torch.complex128) + self.num_lo.to(torch.complex128)
        den64 = self.den.to(torch.float64) + self.den_lo.to(torch.float64)
        return num64, den64


# =============================================================================
# 2. BCC Tangent-Space SO(3) Cone Grid & 24-Fold Octahedral O Symmetry Group
# =============================================================================
