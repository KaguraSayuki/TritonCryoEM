---
name: cryoem-autonomous-ops
description: Autonomous single-particle cryo-EM orchestration using TritonCryoEM's verified JSON CLI (`triton-cryoem-agent`) and `triton-cryoem-relion` across AMD ROCm, NVIDIA CUDA, Intel XPU, and Apple Silicon. Use when inspecting .star/.mrcs datasets, running ab-initio/class2d/global/refine/blind reconstruction, diagnosing detergent micelles, checking symmetry, or measuring gold-standard FSC.
---

# Cryo-EM Autonomous Operations (`triton-cryoem-agent`)

Use this 5-step JSON loop. Never write raw `torch.fft` projection/backprojection/FSC loops, and never dump binary `.mrc`/`.mrcs` stacks or bulk `data_particles` `.star` tables into context (use `inspect`/`audit` for dataset summaries, or `triton_cryoem.relion.star_io.read_star()` for small config/optics `.star` lookups).

## Step 1: Probe Hardware (Once)
```bash
triton-cryoem-agent probe
```
Use `recommended_device` (`cuda:0`, `xpu:0`, `mps`, or `cpu`) and `recommended_batch_size`. On Intel XPU or Apple Silicon MPS, note `warnings` (see `docs/INTEL_XPU.md` / `docs/APPLE_SILICON.md`).

## Step 2: Inspect Dataset & Audit Half-Set Integrity
```bash
triton-cryoem-agent inspect --star-path particles.star
triton-cryoem-agent audit --star-path particles.star
```
- **Stop immediately** if `audit` returns `"passed": false` (e.g., cross-half duplicate particle leakage or invalid CTF parameters).
- Detergent micelle presence is known experimental sample-buffer metadata: pass `--micelle on` explicitly for detergent-solubilized membrane proteins or nanodiscs, and `--micelle off` (default) for soluble complexes (`metrics.micelle_diagnostic` reports read-only `P(35 A)/P(8 A)` spectral ratios for reference).

## Step 3: Route to the Right Mode
| Dataset State (`inspect` output) | Mode | Key Flags |
|---|---|---|
| No poses (`has_pose_priors=false`), well-centered or `>= 100 kDa` | `blind` (or `class2d` -> `abinitio` -> `global` -> `refine`) | `--sym C1 --micelle off --solvent-mask auto --detect-sym` (`--micelle on` if detergent-solubilized) |
| No poses (`has_pose_priors=false`), raw uncentered small complex (`< 80 kDa`) | `class2d` first; inspect centering before `abinitio` | Stage 0 on raw `<80 kDa` low-SNR stacks can drift; verify centering (see `triton_cryoem/radial_center.py`) before trusting blind Phase 1 |
| Coarse poses/initial map available | `global` then `refine` | `--in-3dref init.mrc --solvent-mask auto` |
| Refined consensus poses available | `refine` (or `reconstruct` for single-pass M-step) | `--in-3dref ref.mrc --defocus-polish --oversample 1.5` |

## Step 4: Dry-Run, Then Execute
```bash
# Dry-run first (default): prints validated command JSON without launching GPU work
triton-cryoem-agent run --mode refine --in-parts particles.star --in-3dref ref.mrc --out-dir out_ref

# Execute with TQDM_DISABLE=1 and file logging (returns compact JSON + 20-line log tail)
triton-cryoem-agent run --mode refine --in-parts particles.star --in-3dref ref.mrc --out-dir out_ref --execute
```
Or pass structured tool arguments directly via `--args-json '{"mode": ...}'` (schema: `agent_kit/tools_schema.json`).

## Step 5: Quantitative Gatekeeper (FSC + Symmetry)
```bash
triton-cryoem-agent evaluate --half1 out_ref/half1.mrc --half2 out_ref/half2.mrc --out-mrc out_ref/sharpened.mrc
```
- Rely on `chen2013_fsc_true_0143_A` (phase-randomization-corrected) and `unmasked_fsc0143_A`—never raw masked FSC alone.
- Only switch from `C1` to a higher point group (`--sym D2`, `O`, etc.) when `symmetry.proposed_groups` confirms cross-half statistical significance AND biochemical stoichiometry matches (`collapse_authorized` is deliberately `false` until validated).
- Remember handedness ambiguity in blind `C1` runs: verify map hand against an atomic model before final reporting.
