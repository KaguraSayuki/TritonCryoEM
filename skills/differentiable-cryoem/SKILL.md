---
name: differentiable-cryoem
description: Build differentiable cryo-EM pipelines (L-BFGS/TV missing-cone reconstruction, differentiable 3DVA, neural implicit decoders, CTF/shift optimization, and micelle-deflated heterogeneity) using `triton_cryoem.autograd`. Use when differentiating through 3D->2D projection, 2D->3D backprojection, micelle deflation, or cubic symmetry.
---

# Differentiable Cryo-EM (`triton_cryoem.autograd`)

Never re-implement Fourier central slicing or backprojection in raw PyTorch for autograd—ad-hoc code routinely breaks $k_x=0$ Hermitian boundary weights and stalls L-BFGS / CG solvers.

## Verified Differentiable Surface
Import from `triton_cryoem.autograd` (or top-level `triton_cryoem`):
- `project_3d_to_2d(volume, rotations, *, shifts=None, ctf_params=None, fourier_radius_cutoff=None, interpolation="linear"|"cubic", acc_dtype=None)`
- `backproject_2d_to_3d(particles, rotations, *, ctf_params=None, particle_weights=None, shifts=None, fourier_radius_cutoff=None, interpolation="linear"|"cubic", acc_dtype=None, return_weights=False)`
- `parseval_multiplicity(D)`, `hermitian_project_2d`, `hermitian_project_3d`, `parseval_real_inner_2d`, `parseval_real_inner_3d`
- `build_micelle_basis`, `micelle_deflate_residual`, `micelle_deflated_loss` (Rank-5 annular detergent micelle projection $\Pi_n = I - Q_n Q_n^\top$)
- `symmetrize_cubic(volume, group)` (exact self-adjoint `C1, C2, C4, D1, D2, D4, T_cubic, O`)
- `evaluate_ctf`, `ShiftProposalCNN` (16-parameter steerable shift network)

## Critical Rules
1. **Use Parseval multiplicity $m_2$ in 2D Fourier losses**:
   ```python
   m2 = parseval_multiplicity(D, device=pred.device, dtype=pred.real.dtype)
   loss = 0.5 * (m2 * (pred - obs).abs().square()).sum()
   ```
   Omitting `m2` under-weights interior $0 < k_x < D/2$ modes by 2x relative to $k_x=0$.
2. **Volume centering convention**: `V = torch.fft.rfftn(torch.fft.fftshift(v_real, dim=(-3,-2,-1)), dim=(-3,-2,-1))`.
3. **Choose `acc_dtype` deliberately**:
   - Default (`None` / `torch.float32`): fast Triton CSR gather (`triton_mstep_backproject_v2`) for Adam/SGD minibatches.
   - `acc_dtype=torch.float64` (with `interpolation="linear"`): routes GPU backward/backprojection to **Op-8 FP64 `global_mstep`**—recommended for L-BFGS `strong_wolfe` line search or large batches to eliminate FP32 reduction drift.
   - `interpolation="cubic"`: $C^1$-smooth Catmull–Rom $4^3$ kernel (`fourier_radius_cutoff <= D//2 - 2`).
4. **Signed weights & boundaries**:
   - `backproject_2d_to_3d(..., return_weights=False)` supports signed `particle_weights` (e.g. 3DVA latent $z_n$). `return_weights=True` enforces nonnegative weights.
   - `rotations.requires_grad=True` raises `NotImplementedError` in v0.2.3 (detach rotations; optimize volume, shifts, `ctf_params`, latent coords, or neural decoder weights).
5. **Fast verification**: Test new loss terms on CPU in `complex128` with `torch.autograd.gradcheck` before scaling to GPU. Reference suites: `benchmarks/scripts/verify_autograd_cpu.py` and `benchmarks/scripts/verify_autograd_gpu.py`.
6. **Trust verified signatures; do not dump library source**: The signatures above and in `list_verified_primitives` are authoritative—write and run your PyTorch script directly instead of spending turns printing `triton_cryoem/autograd.py` source lines.
