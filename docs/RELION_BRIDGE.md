# RELION 3.0 / 3.1 / 4 / 5 Integration Guide (`triton-cryoem-relion`)

**English | [中文版 (RELION_BRIDGE_ZH.md)](RELION_BRIDGE_ZH.md) | [Active Operators](V023_ACTIVE_OPERATORS.md) | [Operator Selection Guide](OPERATOR_SELECTION_GUIDE.md) | [Back to English README](../README.md) | [Docs Index](README.md)**

`triton-cryoem-relion` is a zero-C++-compilation bridge between standard RELION projects (`data_images` or `data_optics` + `data_particles` `.star` files and `.mrcs` stacks) and the `v0.2.3` TritonCryoEM operator suite across AMD ROCm, NVIDIA CUDA, and CPU.

---

## 1. Supported Workflows at a Glance

| Mode / Entry Point | v0.2.3 Stage & Active Operators | Key Outputs |
|---|---|---|
| `--mode class2d` | **Stage 0** (Op-2 analytic `ShiftProposalCNN` + Op-1 half-angle `PolarClass2DNormal`, harmonic reuse, posterior gauge centering, micelle diagnostic) | `run_classes.mrcs`, `run_data.star` (`_rlnClassNumber`, `_rlnAnglePsi`, updated origins), `class2d_summary.json` |
| `--mode abinitio` | **Phase 1** (zero-prior white-noise 3D initial model, Op-3 `coarse_search_method`, optional frequency marching `--abinitio_stage_boxes`) | `run_class001.mrc`, `run_data.star`, `abinitio_summary.json` |
| `--mode global` | **Phase 2** (independent Gold-Standard `SO(3)/SO(2)` Polar-Ring search, Op-6 Dual Brick-CSR, `polar_symmetry` fundamental domain, Op-8 factorized FP64 `global_mstep`) | `run_half1/2_class001_unfil.mrc`, `run_class001.mrc`, `mask.mrc` (if masked), `run_data.star`, `fsc_summary.json` |
| `--mode refine` | **Phase 3** (Op-7 paired local cone + cross-CTF cached rescoring + symmetric paired 1D `CtfRefine`, colored-noise whitening `1/nu_h(r)`, Bayesian Top-K soft-posterior M-step Op-8, Rank-5 annular micelle deflation `--micelle`, per-half independent soft mask + 1D gold-standard Wiener filter, Chen 2013 PostProcess) | `run_half1/2_class001_unfil.mrc`, `run_class001.mrc`, `mask.mrc` (if masked), `run_data.star`, `fsc_summary.json` |
| `--mode reconstruct` | Direct Gold-Standard 3D Fourier backprojection (cubic-lattice symmetry collapse `O/D4/D2/C4/C2`, `1.5×`/`2.0×` oversampling + `sinc²` deapodization, optional `--in_mask` / `--solvent_mask auto` & `--detect_sym`) | `run_half1/2_class001_unfil.mrc`, `run_class001.mrc`, `mask.mrc` (if masked), `run_data.star`, `fsc_summary.json` |
| `--mode blind` | Full `v0.2.3` zero-prior blind pipeline (`Stage 0 → Phase 1 → Phase 2 → Phase 3 → 1D CtfRefine → Chen 2013 PostProcess`) directly from `particles.star` (forbids `--in_3dref`, strips input pose priors) | `run_half1/2_class001_unfil.mrc`, `run_class001.mrc`, `mask.mrc`, `run_data.star`, `fsc_summary.json`, `blind_summary.json` |
| `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` | Official RELION `Refine3D` / `Class3D` `--external_reconstruct` hook (Bayesian Wiener Fourier inversion + radial `sinc²` gridding correction) | Map path specified by `_rlnExtReconsResult` |

Every External job writes `RELION_OUTPUT_NODES.star` and standard job exit markers (`RELION_JOB_EXIT_SUCCESS`, `RELION_JOB_EXIT_FAILURE`, or `RELION_JOB_EXIT_ABORTED` on `RELION_JOB_ABORT_NOW`). Half-maps (`run_half1_class001_unfil.mrc`, `run_half2_class001_unfil.mrc`) are always written **unfiltered**.

---

## 2. Quickstart Command Recipes

Check installation and version:

```bash
pip install -e .
triton-cryoem-relion --version
```

### A. Stage 0 — Reference-Free 2D Classification & Centering (`--mode class2d`)

```bash
triton-cryoem-relion \
  --in_parts Extract/job005/particles.star \
  --o External/job006_class2d/ \
  --mode class2d --class2d_box_size 128 --class2d_classes 32 \
  --iterations 10 --mass_kda 500 --class2d_auto_freeze 2 --devices auto
```

Add `--class2d_per_half 1` to run Stage 0 strictly independently on each Gold-Standard half-set.

### B. Phase 1 — Zero-Prior 3D Initial Model (`--mode abinitio`)

```bash
triton-cryoem-relion \
  --in_parts External/job006_class2d/run_data.star \
  --o External/job007_abinitio/ \
  --mode abinitio --sym C1 --abinitio_box_size 64 \
  --abinitio_coarse_method auto --abinitio_recenter_interval 10 \
  --iterations 30 --devices auto
```

### C. Phase 2 — Independent Gold-Standard Global Polar-Ring Search (`--mode global`)

```bash
triton-cryoem-relion \
  --in_parts External/job006_class2d/run_data.star \
  --in_3dref External/job007_abinitio/run_class001.mrc \
  --o External/job008_global/ \
  --mode global --sym C1 --init_lowpass 40 \
  --global_box_size 128 --global_views 1024,2048,4096 \
  --solvent_mask auto --wiener_filter 1 --devices auto
```

### D. Phase 3 — Multi-Scale Local `Refine3D` + 1D `CtfRefine` (`--mode refine`)

```bash
triton-cryoem-relion \
  --in_parts External/job008_global/run_data.star \
  --in_3dref External/job008_global/run_class001.mrc \
  --o External/job009_refine/ \
  --mode refine --sym C1 --resolutions 12,6,3.5,0 \
  --angle_step 3.0 --shift_step 1.5 --iterations 1 \
  --posterior_mode soft --whitening 1 \
  --defocus_polish 1 --defocus_method paired --cone_rescore 1 \
  --solvent_mask auto --wiener_filter 1 --oversample 1.5 --devices auto
```

- **Membrane proteins (detergent micelle / nanodisc):** add `--micelle on` explicitly based on known sample-buffer composition, and optional `--micelle_band 16,50`.
- **User mask from RELION MaskCreate:** pass `--in_mask MaskCreate/job004/mask.mrc`.
- **Automatic point-group symmetry detection from C1 half-maps:** add `--detect_sym 1` to write the cross-half detection report into `fsc_summary.json`.
- **Strict bitwise half-set isolation:** keep `--wiener_filter 0` (the default for `refine` and `reconstruct`) so half 1 and half 2 share zero scalars during reconstruction/refinement.

### E. Full Zero-Prior Blind Pipeline (`--mode blind`)

Runs Stage 0 → Phase 1 → Phase 2 → Phase 3 → 1D `CtfRefine` → Chen (2013) PostProcess directly from `particles.star`:

```bash
triton-cryoem-relion \
  --in_parts Select/job001/particles.star \
  --o External/job010_blind/ \
  --mode blind --sym C1 --micelle off --mass_kda 200 \
  --defocus_polish 1 --oversample 1.5 --devices auto
```

Pass `--skip_stage0 1` if your stack is already pre-centered.

### F. Direct 3D Reconstruction (`--mode reconstruct`)

```bash
triton-cryoem-relion \
  --in_parts Refine3D/job012/run_data.star \
  --o External/job013_rec/ \
  --mode reconstruct --sym O --oversample 1.5 \
  --solvent_mask auto --devices auto
```

### G. Official `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` Hook

Replace only the 3D Fourier inversion inside RELION's own `Refine3D` or `Class3D`:

```bash
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
```

Then add `--external_reconstruct` under *Running → Additional arguments* in RELION's GUI (or on the `relion_refine` command line). Relative MRC paths inside `*_external_reconstruct.star` are resolved against both the working directory and the `.star` file's parent directory.

---

## 3. Running from the RELION 4 / 5 GUI (`External` Tab)

1. Open the **External** job type in the RELION GUI.
2. Under **Input**:
   - **External executable:** `triton-cryoem-relion`
   - **Input particles:** select your `particles.star` (passed automatically as `--in_parts`)
   - **Input 3D reference:** optional initial `.mrc` (passed as `--in_3dref`; omit for `class2d`, `abinitio`, or `blind`)
   - **Input 3D mask:** optional soft `.mrc` mask (passed as `--in_mask`)
3. Under **Params**, add key–value pairs such as:
   - `mode` = `refine` (or `blind`, `global`, `class2d`, `abinitio`, `reconstruct`)
   - `sym` = `C1` (or `D2`, `O`, etc.)
   - `devices` = `auto`
   - `micelle` = `off` (set `on` explicitly for detergent-solubilized membrane proteins)
   - `solvent_mask` = `auto`
   - `defocus_polish` = `1`
4. Under **Running**, set **Number of threads** (`--j`) as desired and click **Run!**. You can abort cleanly at any time from the RELION GUI (`RELION_JOB_ABORT_NOW`).

---

## 4. STAR Metadata & Compatibility Notes

- **Supported STAR formats:** legacy RELION 3.0 (`data_images`, `_rlnOriginX`/`_rlnOriginY`, `_rlnDetectorPixelSize`/`_rlnMagnification`) and modern RELION 3.1 / 4 / 5 (`data_optics` + `data_particles`, `_rlnOriginXAngst`/`_rlnOriginYAngst`, `_rlnImagePixelSize`). Unknown columns and comments are preserved verbatim.
- **RELION 4 / 5 Zernike metadata:** all-zero Zernike arrays written by RELION 4/5 (e.g. `_rlnOddZernike [0,0,0,0,0,0]`) are accepted automatically; genuinely nonzero higher-order aberrations, beam tilt (`_rlnBeamTiltX/Y != 0`), anisotropic magnification matrices, MTF files, and pre-multiplied/phase-flipped stacks are rejected explicitly to prevent silent physical mismatches.
- **Coordinate conventions:** RELION ZYZ Euler angles (`_rlnAngleRot`, `_rlnAngleTilt`, `_rlnAnglePsi`), pixel/Ångström origins, and dark-protein contrast inversion (`--invert_contrast 1`, default) are converted bijectively on load and write.

See [`triton_cryoem/relion/cli.py`](../triton_cryoem/relion/cli.py) (re-exported via compatibility facade [`triton_cryoem/relion_bridge.py`](../triton_cryoem/relion_bridge.py)) and `triton-cryoem-relion --help` for the complete list of flags.
