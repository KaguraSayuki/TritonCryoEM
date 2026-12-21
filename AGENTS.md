# TritonCryoEM Agent Rules (Minimal-Token Reference)

## 1. Golden Rule: Never Reinvent Cryo-EM Kernels
- **DO NOT** write ad-hoc PyTorch/NumPy 3D Fourier slicing, 2D->3D backprojection, 2D astigmatic CTF grids, Friedel-real micelle deflation, cubic point-group symmetrization, or Chen (2013) FSC from scratch. (Simple 1D scalar optics/geometry formulas or targeted RELION metadata lookups via `triton_cryoem.relion.star_io` are fine directly in Python/NumPy.)
- Compose verified primitives via `triton-cryoem-agent` (JSON CLI), `triton_cryoem.agent_api`, `triton_cryoem.autograd`, `triton_cryoem.relion.star_io`, or `triton_cryoem`. Run `list_verified_primitives` / `triton-cryoem-agent primitives` once for exact signatures and **trust those signatures** instead of dumping library source code.

## 2. Cross-Vendor Hardware Policy
- **Supported GPUs**: AMD ROCm (Triton), NVIDIA CUDA (Triton), Intel XPU (Triton XPU; see `docs/INTEL_XPU.md`), Apple Silicon (Metal/MPS without Triton; see `docs/APPLE_SILICON.md`), plus CPU fallback.
- **Strict rule**: Never assume or suggest NVIDIA-only tools (`cryoSPARC`, CUDA-only wheels). Run `triton-cryoem-agent probe` before launching GPU training/refinement jobs (you may skip `probe` for pure STAR/MRC inspection, audit, half-map evaluation, or small CPU/GPU autograd scripts).

## 3. Anti-Bloat & Cryo-EM Data Safety (CRITICAL)
- **NEVER dump bulk data or logs into context**: Do not `cat`, `head`, or read binary `.mrc`/`.mrcs` stacks, verbose `.log` files, or bulk `data_particles` tables (often 10k-1M rows). Always use `inspect_dataset` / `audit_star_integrity` (`triton-cryoem-agent inspect` / `audit`) for dataset-wide summaries, micelle checks, and integrity audits, and trust their returned JSON. For small RELION config/model/postprocess `.star` files (`job.star`, `run_model.star`, `postprocess.star`), `data_optics` headers (first ~30 lines), or targeted row/optics lookups not exposed by `inspect`, parse cleanly via `triton_cryoem.relion.star_io.read_star()` (or bounded header reads).
- **Suppress progress bars**: Always set `TQDM_DISABLE=1` and redirect long stdout/stderr to a file, inspecting only the last 20 lines.
- **Dry-run first**: Never launch multi-epoch/multi-iteration GPU jobs without first validating parameters (`triton-cryoem-agent run ...` defaults to dry-run; pass `--execute` only when ready).
- **Targeted file reads only**: Never scan the entire repository (`ls -R`, full-file reads of `SPEC.md`). Load only the single skill below matching your task.

## 4. Progressive-Disclosure Skill Routing (Load Only What You Need)
| Task | Load This Skill |
|---|---|
| Run/orchestrate cryo-EM reconstruction, refinement, micelle handling, symmetry, or FSC | `skills/cryoem-autonomous-ops/SKILL.md` |
| Build differentiable cryo-EM models (L-BFGS/TV, 3DVA, neural decoders, custom losses) | `skills/differentiable-cryoem/SKILL.md` |
| Modify Triton/Metal/PyTorch kernels, submit PRs, or verify numerical contracts | `skills/triton-kernel-contract/SKILL.md` |
| Machine-readable OpenAI/MCP tool schemas | `agent_kit/tools_schema.json` |

## 5. Hard Scientific & Repository Invariants
- **Gold-standard isolation**: Never mix half-sets (`_rlnRandomSubset` 1 and 2) in masking, centering, or symmetry fitting. Run `audit_star_integrity` before refinement.
- **Coordinate conventions**: Volumes use `rfftn(fftshift(v))` (`[D,D,D//2+1]`); particles use `rfft2(ifftshift(img))`; shifts are `(row, col)` px; parse/convert RELION metadata via `triton_cryoem.relion.star_io` (`read_star`, `wavelength_A`, `euler_zyz_to_triton_R`, `relion_origins_to_shifts`; exact signatures in `list_verified_primitives`).
- **Repo hygiene**: Every Python module under `triton_cryoem/` must remain `<= 1,000` lines. Do not promote unvalidated code from `triton_cryoem/legacy/` into active paths.
- **Cold-start multi-round benchmarking**: Never report single cold Triton/Metal runs as throughput; use `triton_cryoem.benchmark_operator_steady_state` (separate cold call + `>=3` warmups + `>=2` steady-state rounds of `>=12` device-event calls).
- **Release audit gate**: On any version bump, run `python benchmarks/scripts/audit_release_versions.py` (SSOT = `pyproject.toml`) and follow `docs/RELEASE_CHECKLIST.md`.
