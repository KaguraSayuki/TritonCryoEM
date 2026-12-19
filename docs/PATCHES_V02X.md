# TritonCryoEM `v0.2.x` Patch Notes & Summary (`PR #1` – `PR #11`)

**[中文补丁说明 (PATCHES_V02X_ZH.md)](PATCHES_V02X_ZH.md) | [Version Roadmap (ROADMAP.md)](ROADMAP.md) | [Back to Main README](../README.md)**

This document summarizes the post-`v0.2.3` community and maintenance patch series merged into `main` (`PR #1` through `PR #11`, all contributed by `KaguraSayuki`). Unless noted otherwise, the patches preserve the canonical AMD ROCm `v0.2.3` reconstruction defaults, WMMA kernels, and locked benchmark harness.

---

## Patch Overview

| PR | Merged (UTC) | Area | Key Files / Entry Points | Default Pipeline Impact |
|---|---|---|---|---|
| [#1](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/1) | 2026-12-11 | GPU Dispatch | Ada E-step direct reduction; per-device M-step `V1/V2` dispatch & RTX 5090 opt-in calibration (`benchmark_dispatch.py --calibrate-mstep`) | Updates NVIDIA default dispatch; HIP/ROCm keeps `V2` fallback |
| [#2](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/2) | 2026-12-17 | Test Fix | `tests/test_remaining_v020_pipeline.py` (`atomic_torch_save` lookup path) | Tests only; runtime unchanged |
| [#3](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/3) | 2026-12-17 | Intel XPU | XPU guards for Fourier & polar operators; Arc B580 dispatch rules; [`INTEL_XPU.md`](INTEL_XPU.md) | New Intel XPU backend; CUDA/ROCm unchanged |
| [#4](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/4) | 2026-12-17 | Apple Metal | Native Metal shaders, MPS RELION bridge & `repro10335.p1.run_metal`; [`APPLE_SILICON.md`](APPLE_SILICON.md) | New macOS arm64 backend (no Triton required) |
| [#5](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/5) | 2026-12-18 | CPU GEMM / Tests | Removes Darwin 16-row CPU `_half_mm` padding; matches batch shapes in `tests/test_polar_ring_fft.py` | Faster small CPU GEMMs; GPU dispatch unchanged |
| [#6](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/6) | 2026-12-18 | Numerical Fix | Restores Hermitian symmetry on `rFFT` columns `0` and `D/2` before zero-padding fractional shifts | Fixes Nyquist symmetry defect on oversampled shifted polar path |
| [#7](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/7) | 2026-12-18 | Phase 1 Diagnostic | Opt-in two-start `C1` pilot selector (`--pilot-seed S`) for `EMPIAR-10335` D2 Phase 1 | Opt-in only; default single-start flow unchanged |
| [#8](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/8) | 2026-12-19 | Adaptive Shifts (Open) | `triton_cryoem/shift_budget.py` (`budget_shifts`, `ShiftBudget`); opt-in `return_posterior` in `coarse_center.py` | Opt-in module; `Q49` remains default (see open-problem note) |
| [#9](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/9) | 2026-12-19 | Radial Precentering | `triton_cryoem/radial_center.py` (`refine_radial_centers`) & unit tests | Opt-in helper; pipeline defaults unchanged |
| [#10](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/10) | 2026-12-19 | Test Runner | `benchmarks/scripts/run_tests.py` (2-process blind-guard isolation & `--interpreter-only`); CPU fixture paths | Restores full-suite & Triton CPU interpreter testing |
| [#11](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/11) | 2026-12-19 | Portable Phase 1 | `benchmarks/cryoem/repro10335/p1/run_portable.py` (`xpu` / `cuda` / `mps`), CUDA `split_synthesis`, XPU `--deterministic` | Standalone portable Phase 1 runner; ROCm pipeline unchanged |

---

## 1. Cross-Platform Backends & Portable Phase 1 (`#3`, `#4`, `#11`)

### PR #3 — Intel XPU Fourier Operators & Arc B580 Dispatch
- **What changed:** Added Intel XPU device guards across Fourier projection, E-step pose search, M-step backprojection, and fused 2D/3D periodic polar gathers, and added `--device xpu` to `benchmarks/scripts/benchmark_dispatch.py`. Setup and sweep details live in [`INTEL_XPU.md`](INTEL_XPU.md).
- **Dispatch & verification:** Validated on Intel Arc B580 (12 GB, PyTorch `2.16.0+xpu`, Triton XPU `3.9.1`; 49/49 tests in `tests/test_cryoem_operators.py` and `tests/test_xpu_operators.py`). Direct E-step reduction won across `D = 64..320`; automatic `V1` scatter M-step is enabled only for Arc B580 at `N = 1024, D ∈ {64, 128, 192}` (full-radius linear interpolation with CTF, unshifted, unit weights), falling back to `V2` CSR gather elsewhere. All `1,024` poses were recovered per box size with max relative L2 discrepancy `< 5.8e-7` between GPU paths.

### PR #4 — Native Apple Silicon Metal Operators, MPS Bridge & Phase 1 Runner
- **What changed:** Added an arm64 macOS Metal backend (`triton_cryoem/metal`) bundling Metal shaders directly in the wheel so Darwin installations do not require Triton. Covers linear and cubic projection/backprojection, tiled E-step, grouped/brick/scatter M-step, single-MPS `triton-cryoem-relion` jobs (`--device mps` with explicit CPU FP64 reductions), and `benchmarks.cryoem.repro10335.p1.run_metal`. See [`APPLE_SILICON.md`](APPLE_SILICON.md).
- **Verification:** Validated on Apple M2 Pro (19 GPU cores, macOS 27.4, PyTorch `2.15.0`, `PYTORCH_ENABLE_MPS_FALLBACK=0`). Full discrete pose recovery (`1,024/1,024`) across `D = 64..320` with max relative L2 error `< 1.1e-6` (linear) and `< 2.2e-6` (cubic) against PyTorch MPS, plus a paused-at-480 / resumed-to-600 `EMPIAR-10335` 4 px-jitter Phase 1 run (`709.35 s`, median shift error `0.957 px`, RMS `1.942 px`).

### PR #11 — Unified Portable Q49 Phase 1 Runner Across XPU, CUDA & Metal
- **What changed:** Extracted the single-GPU Phase 1 host loop into `benchmarks/cryoem/repro10335/p1/run_portable.py` supporting `--device xpu`, `--device cuda`, and `--device mps` while keeping `run_metal.py` CLI and checkpoint compatibility.
  - On XPU and CUDA, uses FP32 polar matrix operands. For dense CUDA angular synthesis (`benchmarks/cryoem/jitter4/conditional.py`), adds opt-in `split_synthesis=True` (high–low cross terms alongside high–high product; defaults to `False` for existing callers).
  - Adds XPU-only `--deterministic` to enable PyTorch deterministic algorithms scoped to the fit (restoring caller state on exit) and records device/seed/deterministic mode in XPU/CUDA checkpoints to reject mismatched resumes.
  - Updates [`EMPIAR_10335.md`](EMPIAR_10335.md), [`EMPIAR_10335_ZH.md`](EMPIAR_10335_ZH.md), [`INTEL_XPU.md`](INTEL_XPU.md), and `tests/test_portable_p1.py`. Leaves the ROCm reproduction driver, WMMA kernels, and Phase 2 handoff unchanged.
- **Verification:**
  - Single-step CUDA vs CPU max relative L2 error dropped from `3.80e-4` to `2.52e-6` (conditional shift posterior) and `5.51e-4` to `5.39e-6` (adjoint gradient).
  - On the published 4 px-jitter `EMPIAR-10335` input (seed `10335061`, paused at 480 and resumed to 600): M2 Pro `695.0 s` (`0.950 px` median), RTX 4060 Ti `316.2 s` (`0.697 px` median, D2 switch at 420), Arc B580 deterministic `1002.7 s` (`0.855 px` median, byte-identical tensors at 360/480/600 vs continuous run).
  - On 20 uncentered starts, single-step precision / determinism added runtime (`+5.8%` on 4060 Ti, `+23.1%` on B580) without improving pass count alone (`12 → 9/20` on 4060 Ti, `12 → 12/20` on B580; `p > 0.05`). Combined with `#9` radial precentering and one original-image retry on 20 fresh seeds (`10335501`–`10335520`), both RTX 4060 Ti and Arc B580 reached `19/20` accepted fits.

---

## 2. Small-Protein Precentering, Adaptive Shift Budgeting & Multi-Start Diagnostics (`#7`, `#8`, `#9`)

### PR #9 — Optional Radial Translation Refinement (`triton_cryoem/radial_center.py`)
- **What changed:** Added standalone optional helper `refine_radial_centers`, initialized from `fit_coarse_filter`, which iteratively refines a single low-pass radial profile over a wide 2 px-spaced translation grid. Updates average Fourier phases over the full shift posterior (`E[phase(s)]`) rather than collapsing to `phase(E[s])`, preserving broad or multi-modal peaks. Designed to be called independently per half-set; pipeline defaults and `translation_proposals` stay unchanged.
- **Verification & impact:** On the `11,402` uncentered `EMPIAR-10335` particles, `5,456` deposited shifts initially fall outside the `±10 px` local search window. Sixty iterations (`0.73 s` on RTX 4060 Ti, `1.55 s` on M2 Pro GPU, `1.82 s` on Arc B580, `3.48 s` on M2 Pro CPU) lower the out-of-window count to `1,850` (cross-device center agreement `< 6e-5 px`). Across 20 matched uncentered Phase 1 seeds per backend, median translation error fell on `20/20` seeds (`~7.5–7.7 px` → `~2.1–2.2 px`) and first-pass acceptance rose from `12–13/20` to `15–17/20` (with retrospective single retry on original images reaching `19/20` on all three devices). Currently validated on one polished stack; multi-protein blind Stage 0 integration remains future work.

### PR #8 — Half-Set-Independent Adaptive Shift Budgeting (`triton_cryoem/shift_budget.py`)
- **What changed:** Added opt-in `return_posterior=True` to `coarse_center.translation_proposals` and `decode_proposals`, and introduced `budget_shifts` / `ShiftBudget` to allocate a fixed total number of translation candidates independently within each half-set under per-particle bounds (default `minimum=9`, `mean=25`, `maximum=49`). Using stable descending sorting and greedy prefix increments, `budget_shifts` achieves the global integer optimum for retained coarse proposal mass, and `ShiftBudget.search()` executes grouped `search_pose_bank` calls restoring exact particle order (`82/82` top rotations and `328/328` ranks matched direct `complex128` enumeration across CPU, Metal, CUDA, and XPU; max relative score error `≤ 2.09e-7`).

> [!IMPORTANT]
> **Status on Adaptive Shift–Orientation Search (Progress Made, Important Open Problem):**
> PR `#8` contributes a clean, leak-free (half-set-isolated) formulation and verified exact solver for budgeted coarse shift retention, raising mean retained proposal mass on `11,402` uncentered `EMPIAR-10335` particles from `80.37% → 81.84%` and `78.61% → 79.93%` at `142,525` positions per half. **However, adaptive shift–orientation joint search remains an important open problem:**
> - Across `60` matched seeds at equal total budget, unequal variable allocation did not outperform fixed top-25 (`40/60` vs `42/60`, exact two-sided McNemar `p = 0.8238`).
> - Pruning the moving 49-cell polar grid per minibatch reduced accepted reconstructions across all three tested devices (M2 Pro `13 → 4/20`, RTX 4060 Ti `12 → 3/20`, Arc B580 `12 → 6/20`).
> - Maximizing probability mass under a coarse low-frequency translation posterior does not guarantee retaining the true fine-resolution orientation–shift basin. Therefore `Q49` remains the default, and `shift_budget.py` is shipped as an opt-in research building block rather than an automatic default.

### PR #7 — Opt-In Two-Start `C1` Pilot Selection for `EMPIAR-10335` Phase 1
- **What changed:** Added `--pilot-seed S` for declared-`D2` `EMPIAR-10335` Phase 1 runs. Launches seeds `S` and `S+100` to step `480`, scores their unconstrained `C1` maps (falling back to step `360` snapshots if either switched to `D2` at `420`) in `complex128` with deterministic tie-breaking on weakest twofold-axis correlation, saves the selection atomically, and finishes only the winner (`1,080` total updates).
- **Trade-off:** Kept off by default. On 20 uncentered pairs per device, pilot selection achieved `13 → 16/20` (M2 Pro), `12 → 13/20` (4060 Ti), and `12 → 12/20` (B580), but cost 480 extra upfront updates and took more wall-clock seconds per accepted fit than a sequential policy that retries only when the first fit fails its observed `D2` check.

---

## 3. GPU Dispatch Tuning (`#1`)

### PR #1 — Ada E-Step Dispatch & Per-Device M-Step Selection
- **What changed:** Updated Ada (`sm_89`) V2 E-step dispatch to choose direct score reduction whenever the score grid covers at least one block per SM (keeping Split-K for smaller grids with `> 256` active frequencies). Added per-device static `V1` scatter defaults for full-radius, unshifted linear CTF unit-weight M-step calls on NVIDIA GPUs (RTX 4060 Ti, 4080, 4090, 5090, Tesla T4), keeping `V2` CSR gather for HIP/ROCm and all other modes. Added an explicit opt-in calibration cache (`python benchmarks/scripts/benchmark_dispatch.py --box 320 --calibrate-mstep`) keyed by device, OS, PyTorch/CUDA build, Triton version, and shape for RTX 5090 large boxes (`D = 192, 256, 320`, pending end-to-end verification on RTX 5090 hardware).

---

## 4. Numerical Correctness, Performance Cleanup & Test Isolation (`#2`, `#5`, `#6`, `#10`)

- **PR #6 — Restore Hermitian `rFFT` Boundaries Before Zero-Padding Fractional Shifts:** Fractional translations can break conjugate symmetry on self-paired columns `0` and `D/2` of even-box real FFTs before calling `irfft2`. Averaging each self-paired entry with its opposite-row conjugate prior to padding preserves the real part of the full complex inverse without altering odd boxes, unpadded paths, or ROCm WMMA kernels. On RTX 4060 Ti (`D = 128`), relative L2 error vs full `complex128` inverse dropped from `4.247e-1` to `4.321e-7` (`75.1 → 75.8 ms` for `128 × 49` shifts).
- **PR #5 — Remove Small CPU GEMM Padding & Match Batch Shapes in Shift Tests:** Removed the Darwin-only 16-row CPU `_half_mm` padding added in `#4` (speeding up small M2 Pro CPU matmuls by `~2–3×`, e.g. `7.87 → 2.84 µs` at `1 × 46 × 13`) and updated `tests/test_polar_ring_fft.py` to test shared vs per-image shift equivalence at matched batch shapes while verifying single-particle scores against FP64 references.
- **PR #2 — Fix Atomic Checkpoint Test After Module Split:** Pointed the AST/source lookup for `atomic_torch_save` in `tests/test_remaining_v020_pipeline.py` to `_empiar10028_v2_ops.py` after the `EMPIAR-10028` refactor (test-only fix).
- **PR #10 — Isolate Blind Refinement Tests & Restore Triton CPU Interpreter Fixtures:** Added `benchmarks/scripts/run_tests.py` to split the four test modules that install the process-wide `run_data.star` blind-evaluation audit hook (`test_fused_refine.py`, `test_phase2_noise.py`, `test_polar_symmetry.py`, `test_repro10335.py`) into their own pytest subprocess so unrelated RELION/input tests can create temporary STAR files without disabling the guard. Also added `--interpreter-only` (hiding GPUs and setting `TRITON_INTERPRET=1` before importing Triton), updated `libdevice` monkeypatch targets in `tests/test_estep_cone_cpu.py` and `tests/test_mstep_factorized_cpu.py` after the kernel split, and refreshed the test instructions in [`README.md`](../README.md) and [`README_ZH.md`](../README_ZH.md).
