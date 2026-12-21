---
name: triton-kernel-contract
description: Hard mathematical, ABI, autotune, and repository hygiene invariants for modifying Triton/Metal/PyTorch cryo-EM operators in `triton_cryoem/`. Use before editing kernels, adding operators, or reviewing PRs.
---

# TritonCryoEM Kernel & PR Contract (`SPEC.md` Distilled)

Read the relevant section of `SPEC.md` only when modifying low-level math; follow every invariant below strictly.

## 1. Mathematical & Adjointness Invariants
- **Exact real inner product**: Adjointness is $\langle \mathcal{P}V, Y \rangle_{\mathbb{R},2} = \langle V, \mathcal{P}^*Y \rangle_{\mathbb{R},3}$ with Parseval multiplicity $m_c \in \{1, 2\}$ (never complex inner product without `.real`).
- **Hermitian boundaries & self-conjugate points**:
  - Source half-disk $\mathcal{C}$ includes $k_x>0$ and $(k_x=0, k_y \ge 0)$ with $\beta=1$ at DC, $\beta=2$ elsewhere.
  - Backprojection targets: interior receives $(\beta/2)ay$; paired boundary ($c \in \{0, D/2\}, \bar j \ne j$) writes both $j$ and $\bar j$ (conjugate); **self-conjugate** ($\bar j = j$) writes $\beta a \operatorname{Re}(y)$ **once** (imag $= 0$).
- **Required numerical gates**:
  - FP64 reference: $\epsilon_{\mathrm{pair}} < 10^{-10}$ (hard $< 10^{-6}$).
  - FP32 Triton vs FP64 reference: relative $L_2 < 10^{-5}$, paired $\epsilon_{\mathrm{pair}} < 10^{-6}$, independent $\epsilon_{\mathrm{norm}} < 10^{-5}$.
- **Chiral geometry oracle**: Adjointness alone cannot detect paired axis-swap or reflection bugs. Verify against the 4-point non-coplanar chiral phantom ($\det = +26$, `SPEC.md` §9.2) under all 24 proper cubic rotations ($\det = +1$).

## 2. Complex ABI & Triton Portability
- **Complex layout**: Interleaved contiguous `float32` via `torch.view_as_real(t)` (`stride(-1)==1`, `stride(-2)==2`). Always resolve `is_conj()` / `is_neg()` before passing tensors to Triton (`resolve_conj().resolve_neg().contiguous()`).
- **HIP vs CUDA autotune isolation (`SPEC.md` §8.3)**:
  - **HIP (ROCm)**: `waves_per_eu` in `triton.Config` kwargs `{1,2,4}`, `num_stages=1`. Do not hardcode Wave64 (RDNA 3/4 uses Wave32).
  - **CUDA**: `num_stages` in `{1,2}`, **NEVER emit `waves_per_eu`** in Config or launch kwargs.
  - **Atomic scatter kernels**: MUST reset `G_num`/`G_den` before every autotune trial (`reset_to_zero`).
- **Multi-backend neutrality**: Never add NVIDIA-only dependencies. Respect `docs/INTEL_XPU.md` and `docs/APPLE_SILICON.md` paths.

## 3. Repository Hygiene & Known Low-ROI Traps
- **File size cap**: Every Python module under `triton_cryoem/` MUST be `<= 1,000` lines (`test_repo_hygiene.py`).
- **No silent half-set coupling**: Never share masks, recentering statistics, or symmetry fits across half 1 and half 2.
- **Evaluated low-ROI directions to avoid (`docs/ROADMAP.md`)**:
  1. Adding wide Kaiser–Bessel kernels on top of $1.5\times$ zero-padding (aliasing already $\sim 1.1\times 10^{-3}$; theoretical gain $\sim 10^{-4}\text{ \AA}$).
  2. Pure Fourier PCG without real-space support/regularization priors to fill missing cones.
  3. Refining local angular grids finer than $0.30^\circ$ before higher-order aberrations / beam-tilt / per-particle motion correction.

## 4. Benchmarking & Release Audit Gates
- **Cold-start vs steady-state timing**: Always use `triton_cryoem.benchmark_operator_steady_state(fn, device=..., warmup=3, iters=12, rounds=2)` to separate Triton JIT/autotune compile time from steady-state device-event medians and cross-round drift; re-run with warm disk cache when reporting final numbers.
- **Mandatory release version audit**: Before tagging any release or editing version strings, run `python benchmarks/scripts/audit_release_versions.py` (enforces exact parity with `pyproject.toml` across all 13 mandatory files plus the `<= 1,000`-line gate) and check `docs/RELEASE_CHECKLIST.md`.
