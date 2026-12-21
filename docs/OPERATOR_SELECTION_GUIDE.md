# TritonCryoEM Workflow & Operator Selection Guide

**[中文版算子选型指南 (OPERATOR_SELECTION_GUIDE_ZH.md)](OPERATOR_SELECTION_GUIDE_ZH.md) | [Active Operators (v0.2.3)](V023_ACTIVE_OPERATORS.md) | [RELION Bridge](RELION_BRIDGE.md) | [Main README](../README.md) | [Version Roadmap](ROADMAP.md)**

This guide helps structural biologists and cryo-EM developers choose the right `TritonCryoEM` (`v0.2.3`) GPU operators, precision settings, and `triton-cryoem-relion` CLI modes (`class2d`, `abinitio`, `global`, `refine`, `reconstruct`, `blind`, and `--external_reconstruct`) for real macromolecular workloads—across both **AMD ROCm** and **NVIDIA CUDA** with identical Python code.

> [!NOTE]
> **Score-Sign Convention Check (Residuals vs. Log-Likelihood):**
> - **Cartesian E-step operators** (`triton_estep_pose_search_v2`, `triton_estep_local_cone`, `triton_refine_defocus_1d`) return **nonnegative squared residuals** (smaller is better → select with `argmin` or convert via `-0.5 * score`).
> - **Polar-Ring & FP16-GEMM operators** (`PolarRingScorer.score`, `PolarRingScorer.score_online_lse`, `score_shared_rotations_fp16_gemm`) return **centered cross-energy / log-weight terms** (`cross - 0.5 * energy`; larger is better → select with `argmax` or consume `PoseShardSummary.topk_weights`).

---

## 1. Quick Decision Table (At a Glance)

| Sample Class | Ab-Initio (Zero Prior) | Global / Semi-Global Pose Search | Local `Refine3D` + `CtfRefine` | Final 3D Reconstruction | Multi-GPU Axis (`distributed.py`) |
|---|---|---|---|---|---|
| **Large / Medium Soluble & Symmetric Complexes**<br>*(> 250 kDa – Multi-MDa: 80S Ribosome, Apoferritin, GroEL)* | `triton-cryoem-relion --mode blind` (or `--mode class2d` → `--mode abinitio`)<br>or `run_ab_initio_reconstruction` (`64³ → 128³` Fourier SGD, `super_fibonacci_so3`) + `detect_symmetry_from_c1` | `triton-cryoem-relion --mode global` (`PolarRingScorer`), `triton_estep_pose_search_v2` (shared `M ≤ 256–512`), or `search_pose_bank(..., method="auto")` (`cached_v2` / `wmma_v2`) with `build_uniform_so3_grid(..., symmetry=...)` | `refinement_v2`: `triton_estep_local_cone_rescorable(paired_shifts=True)` (`0.32°` BCC) + `select_posterior_topk` + `triton_refine_defocus_1d(method="paired")` (`--defocus_polish 1`) | `InVRAMAccumulator` (`FP64`) + `local_mstep` / `accumulate_whitened_soft_mstep_batch` / `triton_mstep_backproject_v2` + `1.5×` oversampling (`unfiltered_real_map`) + `postprocess_half_maps` (`--postprocess`) or `symmetrize_halfspace_cubic_exact` (`O`/`T_cubic`) | **Particle-sharded Batch-EM**: `distributed_estep_local_cone` + `distributed_gold_standard_mstep(compact_active_sphere=True)` once per pass |
| **Small `C1` Soluble Proteins**<br>*(< 100 kDa: 35–80 kDa Kinases, Monomers)* | `triton-cryoem-relion --mode class2d` (`PolarClass2DNormal`) + `run_ab_initio_reconstruction` (`coarse_search_method="polar_fft"`, dense $S^2$ frames) | `triton-cryoem-relion --mode global` or `PolarRingScorer` + `score_online_lse` (`V = 4,096–16,384`, `A = 256`, `FP16` WMMA; pair with `PolarTranslationFTK` via `.score()` if shifts are wide) | Once inside `< 3°` basin: switch to `triton_estep_local_cone_rescorable(paired_shifts=True)` (`0.32°`) + `triton_refine_defocus_1d(method="paired")` | Feed `score_online_lse` `Top-16` weights into `global_mstep` (`_mstep.py`) / `triton_mstep_backproject_v2` + `wiener_reconstruct_3d` (or `reconstruct_whitened_wiener`) + `postprocess_half_maps` | **Pose-sharded Online-LSE**: `distributed_pose_sharded_score_fn` wrapping `PolarRingScorer.score_online_lse` (`O(G·N·B)` KB) + centralized M-step |
| **Membrane Proteins in Micelles / Nanodiscs**<br>*(~100–180 kDa: GPCRs, Channels, Transporters)* | `triton-cryoem-relion --mode blind --micelle on` or `run_ab_initio_reconstruction` with radially whitened spectra | **E-step only**: `triton_cryoem.micelle.AnnularMicelleDeflator` (`16–50 Å`, GPU/CPU) + radial whitening (`~4.5 Å`) (`--micelle on`), then `PolarRingScorer` or `triton_estep_pose_search_v2` | **E-step only**: `AnnularMicelleDeflator.deflate_scores(...)` + per-half `build_half_solvent_mask` & `compute_gold_standard_wiener_filter` (`--solvent_mask auto`) + `triton_estep_local_cone_rescorable` + `triton_refine_defocus_1d(method="paired")` | **M-step on unmodified spectra**: `triton_mstep_backproject_v2` / `accumulate_whitened_soft_mstep_batch` on raw `y` + `postprocess_half_maps` (Chen 2013) | **Particle-sharded Batch-EM**: `distributed_gold_standard_mstep(compact_active_sphere=True)` on unmodified raw spectra |
| **Viral Capsids & High-Defocus Wide Boxes**<br>*(D = 512³ – 1024³)* | `run_ab_initio_reconstruction` (`stage_box_sizes=(64, 128)`, `symmetry="I"` / `"O"`) | `triton_estep_pose_search_v2` (`0` 4D buffer) + `fold_poses_to_asymmetric_unit` / `filter_so3_fundamental_domain` (`12×/24×/60×` fewer views) | `triton_estep_local_cone` + `deduplicate_local_cone_under_symmetry` + `triton_refine_defocus_1d` | `triton_mstep_backproject_v2` (`7.54 GiB` at `1024³`) + `1.5×` oversampling (`unfiltered_real_map`) + `symmetrize_volume_fourier` / `symmetrize_halfspace_cubic_exact` | **Particle-sharded with `ActiveFourierSphere`**: `distributed_gold_standard_mstep(compact_active_sphere=True)` (or `DevicePool` across GPUs for `1024³`) |

---

## 2. Workflow Recipe 1 — Large & Medium Soluble Complexes / Symmetric Assemblies (`> 250 kDa – Multi-MDa`)

**Representative targets:** 80S ribosomes (`3.2 MDa`), apoferritin (`O`, 24-fold), GroEL (`D7`, 14-fold), proteasomes.  
**Why this path works:** Large complexes produce strong contrast at `20–40 Å`, so Fourier momentum SGD breaks symmetry reliably at `64³ → 128³` without requiring dense `1.6°` polar banks. Once inside `< 12°`, multi-scale local refinement (`128³ → 192³ → native D`) converges rapidly to `< 3.2 Å` on a single 16 GB GPU.

### Step 1 — Zero-Prior Initial Model (`Ab-Initio`) & Symmetry Detection
1. Start from white noise with `triton-cryoem-relion --mode abinitio` (or `run_ab_initio_reconstruction` with `AbInitioConfig`). On `EMPIAR-10028` (4,096 80S particles on one RX 9070 XT), `64³ → 128³` Fourier momentum SGD takes `19.26 min` at `0.44 GiB` peak VRAM and places `89.1%–92.0%` of particles inside `< 12°` (`3.05°` median error).
2. If the complex is symmetric, inspect a pair of centered `C1` half-maps (`V_A`, `V_B`) with `detect_symmetry_from_c1(V_A, V_B)` (`triton_cryoem.symmetry`). It returns `proposed_groups` and aligned frames `U_align` across all **133 canonical RELION point-group settings** (`C1..C64`, `D1..D64`, `T`, `T_cubic`, `O`, `I`/`I1`/`I2`).
3. Fold global pose banks into the asymmetric unit via `build_uniform_so3_grid(n, symmetry=sym)` (or `fold_poses_to_asymmetric_unit` / `filter_so3_fundamental_domain`), and deduplicate local cone poses near quotient boundaries with `deduplicate_local_cone_under_symmetry`.

### Step 2 — Multi-Scale Pose Convergence (`128³ → 192³ → native D`)
1. **32 GB Desktop Particle Caching:** Instead of keeping `45.5 GiB` of dense `complex64` particle spectra on disk or thrashing system RAM, index only the circular active disk (`relion_bridge.compact_disk(D, radius, device)`) into a scaled-FP16 host cache (`16.5 GiB` for all 93,396 `EMPIAR-10028` particles), unpacking `[N_b, K_act]` `complex64` microbatches on demand.
2. **In-Register Local Cone + Bayesian `Top-K`:** Score per-particle centers `r_base` against a shared BCC tangent-space cone `build_bcc_so3_cone_grid(step_deg, radius_deg)` and translation stencil `build_shift_stencil(half_width, step_px)` using `triton_estep_local_cone`. Convert residuals to normalized posterior weights retaining `>= 99.9%` mass via `select_posterior_topk(..., mass_target=0.999, max_rot_keep=8)`.
3. **In-VRAM `FP64` Accumulation:** Accumulate `G_num` and `G_den` directly inside GPU memory with `InVRAMAccumulator(D, mode="fp64")` (or `"twosum_fp32"`) via `accumulate_whitened_soft_mstep_batch`, eliminating `~96 GiB/iter` of host-device PCIe transfers. On `12.0° + 3.5 px` perturbed `EMPIAR-10028` poses, 6 pyramid stages recover `0.58°` median error and `3.260 Å` Gold-Standard $\mathrm{FSC}_{0.143}$.

### Step 3 — Near-Atomic Polish (`< 3.2 Å`) & Final Map Synthesis
1. Run `0.32°` local cone refinement (`build_bcc_so3_cone_grid(0.32, 0.64)`) paired with 1D per-particle defocus polish (`triton_refine_defocus_1d` or `--defocus_polish 1`), reaching `3.125 Å` on `EMPIAR-10028` (`111.157 s` E+M GPU, `147.285 s` wall).
2. For final reconstruction, use **`1.5×` Fourier oversampling** (`--oversample 1.5`, or `triton_mstep_backproject_v2` on `1.5×` padded particles followed by `wiener_reconstruct_3d(..., return_real=False)` + `relion_bridge.unfiltered_real_map(spectrum, native_D)` for exact `sinc²` gridding correction), or `reconstruct_whitened_wiener(acc, ssnr_shells=...)`.
3. If the assembly belongs to an exact cubic lattice group (`O`, `T_cubic`, `C1`, `C2`, `C4`, `D1`, `D2`, `D4`), apply zero-interpolation half-space folding via `symmetrize_halfspace_cubic_exact` (groups `T`, `C3`, `D3` can also be conjugated into cubic subgroups via `cubic_conjugacy_frame`). For general off-lattice groups (`C5..`, `D5..`, `I`), use `symmetrize_volume_fourier`.

### Copy-Pasteable CLI & Python Snippets

```bash
# Step 1: Zero-prior Ab-Initio (64^3 -> 128^3 Fourier SGD, multi-GPU auto-detected)
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job002_abinitio/ --mode abinitio --sym C1 \
  --abinitio_box_size 128 --abinitio_global_rotations 1024 \
  --iterations 60 --devices auto

# Step 2 + 3: Multi-scale Refine3D (paired cone/defocus, per-half solvent mask, Chen 2013 postprocess)
triton-cryoem-relion --in_parts External/job002_abinitio/run_data.star \
  --in_3dref External/job002_abinitio/run_class001.mrc \
  --o External/job003_refine/ --mode refine --sym auto \
  --resolutions 20,10,5,0 --angle_step 3.0 --shift_step 1.5 \
  --paired_cone 1 --defocus_polish 1 --defocus_method paired \
  --solvent_mask auto --oversample 1.5 --postprocess --devices auto
# Or run Stage 0 -> Ab-Initio -> Global -> Refine -> PostProcess end-to-end with `--mode blind` (see RELION_BRIDGE.md).
```

```python
import torch
from triton_cryoem import (
    AbInitioConfig, InVRAMAccumulator, accumulate_whitened_soft_mstep_batch,
    build_bcc_so3_cone_grid, build_shift_stencil, detect_symmetry_from_c1,
    fourier_coordinates, reconstruct_whitened_wiener, run_ab_initio_reconstruction,
    select_posterior_topk, triton_estep_local_cone, triton_refine_defocus_1d,
)
from triton_cryoem.relion_bridge import compact_disk

# --- Step 1: Zero-prior Ab-Initio (64^3 -> 128^3) + Symmetry check ---
cfg = AbInitioConfig(
    box_size=128, stage_box_sizes=(64, 128), iterations=60,
    batch_size=64, n_global_rotations=1024, symmetry="C1", device="cuda",
)
coords_128 = fourier_coordinates(128)
# Provide either `images=[N, K]` or streaming `particle_loader(indices, active_coords)`
ab_res = run_ab_initio_reconstruction(images_128, coords_128, ctf_128, config=cfg)

# Optional: inspect symmetry from two centered C1 half-maps (V_halfA, V_halfB)
sym_report = detect_symmetry_from_c1(V_halfA, V_halfB)
print("Proposed point groups:", sym_report["proposed_groups"])

# --- Step 2 & 3: Local Cone Refine3D + 1D CtfRefine + In-VRAM FP64 M-step ---
D, D0 = 360, 360
device = "cuda"
flat, kx, ky = compact_disk(D0, radius=D0 // 2 - 2, device=device)
w_k = torch.where((kx == 0) & (ky == 0), 0.0, 2.0).to(device=device, dtype=torch.float32)
inv_nu_k = torch.ones_like(w_k)

q_cone, log_prior_rot = build_bcc_so3_cone_grid(step_deg=0.32, cone_radius_deg=0.64, device=device)
shift_off = build_shift_stencil(half_width=1, step_px=0.5, device=device)
delta_df_A = torch.linspace(-400.0, 400.0, 17, device=device, dtype=torch.float32)

acc = InVRAMAccumulator(D, device=device, mode="fp64")
# Inside half-set batch loop: y_compact [N_b, K], r_base [N_b, 3, 3], s_base [N_b, 2], ctf [N_b, 9]
d_scores = triton_estep_local_cone(
    V_ref, y_compact, r_base, s_base, ctf, q_cone, shift_off, kx, ky, w_k, d0=D0,
)
post = select_posterior_topk(d_scores, log_prior_rot, mass_target=0.999, max_rot_keep=8)
r_map = torch.bmm(r_base, q_cone[post["best_j"]]).contiguous()
s_map = (s_base + shift_off[post["best_q"]]).contiguous()

df_scores = triton_refine_defocus_1d(
    V_ref, y_compact, r_map, s_map, ctf, delta_df_A, kx, ky, w_k, d0=D0,
)
ctf_polished = ctf.clone()
ctf_polished[:, :2] += delta_df_A[df_scores.argmin(dim=1), None]

accumulate_whitened_soft_mstep_batch(
    acc, y_compact, r_base, s_base, ctf_polished, q_cone, shift_off, post, kx, ky, inv_nu_k, d0=D0,
)
V_fourier, V_real = reconstruct_whitened_wiener(acc, max_shell_r=D // 2 - 2)
```

---

## 3. Workflow Recipe 2 — Small `C1` Proteins (`< 100 kDa`, e.g., `35–80 kDa` Kinases / Monomers)

**Representative targets:** `39.8 kDa` PKA (`PDB 1ATP`), `50–90 kDa` asymmetric GPCR-less monomers, flexible sub-complexes.

### Why Coarse Grids Fail on Small `C1` Proteins
Below `~100 kDa`, low-resolution (`> 15 Å`) projections look like nearly featureless ellipsoids, and low per-particle SNR leaves coarse `6°–15°` grids trapped in wrong minima. Breaking symmetry and locking onto secondary-structure features (`2.5–4 Å`) requires scoring **`V = 4,096–16,384` viewing directions × `A = 256` in-plane rotations** (`~1.05M–4.19M` poses per particle). Materializing Cartesian `[N, M, D, H]` slices at `D = 256` overflows to **`153.6–307.2 GB`** of VRAM.

### Step 1 — Dense Global / Semi-Global E-Step (`PolarRingScorer` + `score_online_lse`)
- **How it fits in VRAM:** `PolarRingScorer` (`polar_ring_fft.py`) factors in-plane rotation $\alpha \in SO(2)$ out of the $S^2$ viewing bank via 1D harmonic synthesis, while keeping `0..2L` astigmatic CTF energy harmonics separate from `0..L` Friedel-parity cross harmonics. On GPU, it automatically invokes the Dual Brick-CSR + WMMA template builder (`polar_template_builder.py`). At `V = 16,384, A = 256` (`D = 256, 2.51 Å` on `39.8 kDa` PKA), the entire resident harmonic bank occupies **`0.914 GB` (`FP16`)** instead of `153.6–307.2 GB` (`168×–336×` smaller).
- **Speed & Accuracy:** Across an 8-point scaling sweep up to `N = 1,000, V = 16,384` (`Q = 3`), pure prepared scoring reaches **`52.32 ns / (particle · view)`** (`14.68 GPose·ptcl/s`), **`26.3×` faster asymptotically** than equal-accuracy `hipBLASLt` Cartesian `A = 128 FP16` GEMM (`1,377.32 ns`, `1.437°` vs `1.390°` median pose error at `SNR = 0.05`).
- **Amortizing particle & template work:** Cache `prepared = scorer.prepare_observations(...)` (or `particle_rings = scorer.resample_particles(...)`) across reference updates (`score_online_lse(None, prepared_observations=prepared)`), so 2D resampling and particle FFT packing happen once.
- **Translation handling:**
  - *Wide initial shift prior (`Q` large):* construct `PolarTranslationFTK(grid.coords.reshape(-1, 2), shifts_cand, box_size=D, tolerance=1e-6, weights=grid.quadrature_weights.flatten())` (Bessel–SVD low-rank shift compression with spectral error certificate) and call `scorer.score(particles, ctf_params, translation_ftk=ftk)`.
  - *Moderate/tracked shifts once centered:* pass `shifts=shifts_cand` directly to `score_online_lse(..., topk=16)` to stream `(Q × V × A)` in Flash-Decoding WMMA chunks without materializing a 4D score tensor.

### Step 2 — Soft-Weighted M-Step (`triton_mstep_backproject_v2`)
Decode `summary.top_indices` (`flat_id = ((q * V) + v) * A + alpha`) into `R_top` (`scorer.rotations[v_idx, a_idx]`) and `S_top` (`shifts_cand[q_idx]`), then pass `summary.topk_weights` (`[N, 16]`) directly into `triton_mstep_backproject_v2` + `wiener_reconstruct_3d`.

### Step 3 — Switch to Local Cone + `CtfRefine` Once Inside `< 3°` Basin
Once `PolarRingScorer` collapses poses into `< 3°` (typically `1.4°–2.0°` at `V = 16,384`), global `S² × SO(2)` search is no longer cost-effective: switch to per-particle `triton_estep_local_cone` (`0.32°` BCC cone) + 1D `triton_refine_defocus_1d` (`CtfRefine`) + `InVRAMAccumulator` as in Recipe 1 (Step 3).

### Minimal Exact Python Example (`PolarRingGrid` + `PolarRingScorer` + `score_online_lse` + `triton_mstep_backproject_v2`)

```python
import torch
from triton_cryoem import (
    PolarRingGrid,
    PolarRingScorer,
    triton_mstep_backproject_v2,
    wiener_reconstruct_3d,
)

device = "cuda"
D, N, V, topk = 256, 256, 4096, 16
r_cut = 50  # e.g. ~2.5 A cutoff inside D=256 box (must be < D/2)

# 1. Polar quadrature grid (auto-sets bandlimit=ceil(pi*r_cut) & power-of-2 n_phi >= 4L+2;
#    or pass explicit bandlimit=63, n_phi=256 when targeting 256 in-plane angles)
grid = PolarRingGrid(box_size=D, bandlimit=63, n_phi=256, radius=r_cut, device=device)
base_rotations = grid.fibonacci_frames(V)  # [V, 3, 3] viewing frames

# 2. Build resident FP16 harmonic bank via Dual Brick-CSR + WMMA GPU builder
scorer = PolarRingScorer(
    V_ref,                 # [D, D, D//2+1] complex64
    base_rotations,
    grid=grid,
    oversample=2,
    interpolation="cubic",
    matrix_dtype=torch.float16,
)

# 3. Direct-shift streaming Flash-Decoding LSE + Top-16 (no [N, Q, V, A] allocation)
shifts_cand = torch.tensor([[0.0, 0.0], [-1.5, 0.0], [1.5, 0.0]], device=device)  # [Q, 2]
prepared = scorer.prepare_observations(particles, ctf_params, shifts=shifts_cand)
summary = scorer.score_online_lse(
    None,
    prepared_observations=prepared,
    topk=topk,
    temperature=1.0,
)

# 4. Decode flat PoseShardSummary IDs: ((q * V) + v) * A + alpha -> feed Top-16 into M-step
A = grid.n_phi
q_idx = torch.div(summary.top_indices, V * A, rounding_mode="floor")
rem = summary.top_indices % (V * A)
v_idx = torch.div(rem, A, rounding_mode="floor")
a_idx = rem % A

R_top = scorer.rotations[v_idx, a_idx].reshape(-1, 3, 3).contiguous()         # [N*topk, 3, 3]
S_top = shifts_cand[q_idx].reshape(-1, 2).contiguous()                        # [N*topk, 2]
w_top = summary.topk_weights.to(torch.float32).reshape(-1).contiguous()       # [N*topk]

G_num, G_den = triton_mstep_backproject_v2(
    particles.repeat_interleave(topk, dim=0).contiguous(),
    R_top,
    ctf_params.repeat_interleave(topk, dim=0).contiguous(),
    particle_weights=w_top,
    fourier_radius_cutoff=r_cut,
    shifts=S_top,
    interpolation="linear",
)
vol_real = wiener_reconstruct_3d(G_num, G_den, regularization=1.0)
```

---

## 4. Workflow Recipe 3 — Membrane Proteins in Detergent Micelles or Nanodiscs (`~100–180 kDa`)

**Representative targets:** Class A/B GPCR complexes (`NK1R–miniGs/q70`, `~135 kDa`, `EMPIAR-10786`), ion channels, ABC transporters in LMNG/GDN/CHS micelles or MSP nanodiscs.

### Why Unfiltered Alignment Collapses on Micelles
Disordered detergent micelles scatter several-fold more strongly than transmembrane helices across **`16–50 Å`** (`~0.02–0.0625 Å⁻¹`), and aliphatic lipid tails create a pronounced noise ring around **`~4.5 Å`**. Naive least-squares alignment aligns particles to the smooth, slightly off-center micelle blob rather than the asymmetric protein core.

### Step-by-Step Operator Pairing (E-Step Deflation vs. Raw M-Step)
1. **Production GPU/CPU Annular Micelle Deflation & Spectral Diagnostics (`triton_cryoem.micelle`, `triton-cryoem-relion --micelle on`):**
   - Enable `--micelle on` explicitly when experimental sample-buffer metadata specifies a detergent micelle or nanodisc; optionally call `diagnose_micelle_spectrum(obs, fov)` to inspect the read-only `P(35 Å) / P(8 Å)` and `~4.5 Å` radial spectral power ratios.
   - Instantiate `AnnularMicelleDeflator(V_ref, kx, ky, w_k, d0=D0, fov=D0 * apix, band_A=(16.0, 50.0))` (promoted to core `triton_cryoem.micelle` in `v0.2.3`; CPU FP64 reference remains in `triton_cryoem.math_tools.build_annular_nuisance_projector`). It constructs Friedel-real Rank-5 orthonormal shell bases (`{1, u²-v², 2uv}` even + `{i u, i v}` odd) without SVD and subtracts exact nuisance energy on `16–50 Å` shells while keeping `< 16 Å` transmembrane helix & side-chain signals untouched.
2. **Apply During E-Step Orientation Scoring + Per-Half Gold-Standard Masking Only:**
   - Pass base cone residuals into `deflator.deflate_scores(d_scores, y_compact, r_base, s_base, ctf, q_cone, shift_off)` (with `concurrent=True` inside multi-stream `DevicePool` workers to avoid per-stream BLAS workspaces), paired with per-half radial noise whitening `1.0 / nu_h(r)`.
   - Between passes, isolate each half's reference with `triton_cryoem.postprocess.build_half_solvent_mask`, `compute_gold_standard_wiener_filter`, and `apply_mask_and_wiener` (or CLI `--micelle on --solvent_mask auto --postprocess`).
3. **Reconstruct Final 3D Map on Unmodified Particle Spectra:**
   - Run M-step (`accumulate_whitened_soft_mstep_batch` / `triton_mstep_backproject_v2` + `wiener_reconstruct_3d`) using the **raw unmodified particle spectra `y_raw`** and the E-step-aligned poses/weights, then finish with Chen (2013) `postprocess_half_maps`. Never backproject micelle-deflated spectra, or low-to-medium frequency transmembrane helix density will be attenuated.
   - Measured result on `EMPIAR-10786` (`NK1R–miniGs/q70`, 24,000 particles): **`3.712 Å`** (`CC = 0.947` vs. `EMD-24572`, `+28.6%` 3D SSNR under perturbed-pose alignment).

```python
import torch
from triton_cryoem import (
    AnnularMicelleDeflator,
    diagnose_micelle_spectrum,
    triton_estep_local_cone_rescorable,
    triton_mstep_backproject_v2,
    wiener_reconstruct_3d,
)

# --- Step 1 & 2 (E-step only): Optional spectral diagnostic + Friedel-real Rank-5 micelle deflation ---
diag = diagnose_micelle_spectrum(particles_raw_gpu, fov=D0 * apix)  # read-only P(35A)/P(8A) summary
deflator = AnnularMicelleDeflator(
    V_ref, kx, ky, w_k, d0=D0, fov=D0 * apix, band_A=(16.0, 50.0)
)
d_scores, _ = triton_estep_local_cone_rescorable(
    V_ref, y_compact, r_base, s_base, ctf_params_gpu,
    q_cone, shift_off, kx, ky, w_k, d0=D0, paired_shifts=True,
)
# Enable explicitly when experimental sample buffer contains detergent micelles or nanodiscs:
d_scores = deflator.deflate_scores(
    d_scores, y_compact, r_base, s_base, ctf_params_gpu, q_cone, shift_off
)
# Select R_best, S_best (or Top-K soft posterior weights) from d_scores.

# --- Step 3 (M-step): Reconstruct strictly from UNMODIFIED raw particle spectra! ---
G_num, G_den = triton_mstep_backproject_v2(
    particles_raw_gpu,  # [N, D, D//2+1] unmodified complex64
    R_best,
    ctf_params_gpu,
    shifts=S_best,
    interpolation="linear",
)
membrane_map = wiener_reconstruct_3d(G_num, G_den, regularization=1.0)
```

---

## 5. Workflow Recipe 4 — Viral Capsids & High-Defocus Wide Extraction Boxes (`D = 512³–1024³`)

**Representative targets:** Icosahedral/octahedral viral capsids (`400–800 Å`), 200 kV high-defocus datasets where `2–3 Å` CTF fringes delocalize outward by `> 120–240 Å`.

### Why Standard Pipelines OOM & How TritonCryoEM Handles `1024³`
Unfused `[N, M, D, H]` 4D slice buffers hit `64.2 GiB` at `512³` (`N = 1024, M = 64`) and **`256.5 GiB` at `1024³` (`N = 128, M = 64`)** (`> 3×` an 80 GB H100). Without 4D buffers, a **16 GB consumer GPU** runs `512³–1024³` natively:

1. **E-Step (`triton_estep_pose_search_v2` / `triton_estep_local_cone`):** Peak VRAM stays at **`1.11 GiB` (`512³`, `N=1024`)** and **`5.31 GiB` (`1024³`, `N=128`)**.
2. **M-Step (`triton_mstep_backproject_v2`):** Peak VRAM stays at **`1.49 GiB` (`512³`)** and **`7.54 GiB` (`1024³`)**.
   - *VRAM rule of thumb for accumulation:* On a 16 GB card, `InVRAMAccumulator` (`FP64` or `twosum_fp32`, `24 bytes/voxel` across half-cube) fits comfortably up to `512³–720³` (`~1.5–4.2 GiB`), whereas at `1024³` (`12.03 GiB` accumulator alone + `7.54 GiB` M-step peak) you should either accumulate in host `FP64` / across GPUs via `DevicePool` or use `24–32 GB` GPUs.
3. **Symmetry Reduction (`triton_cryoem.symmetry`):**
   - For icosahedral capsids (`I`/`I1`/`I2`, `|G| = 60`), generate fundamental-domain candidate banks via `build_uniform_so3_grid(n, symmetry="I")` (60× fewer candidate views!) and symmetrize the final half-volume with `symmetrize_volume_fourier(..., r_cut=D // 2 - 2)`.
   - For octahedral (`O`, `|G| = 24`) or cubic tetrahedral (`T_cubic`, `|G| = 12`) complexes, use `symmetrize_halfspace_cubic_exact` for exact zero-interpolation half-space folding.
4. **Use `1.5×` Oversampling Instead of `2.0×` (`pad=2`):**
   On a 2,947-particle `EMPIAR-10028` benchmark (`360³ → 540³` vs. `720³`), **`1.5×` oversampling + `sinc²` gridding correction** (`triton-cryoem-relion --oversample 1.5`, or `unfiltered_real_map`) matches `2.0× pad=2` outer-shell fidelity (`OuterCC = 0.4131`, `4.481 Å` vs. `4.482 Å` against `EMD-2660`) using **`2.37×` less 3D voxel memory** (`602.9 MiB` vs. `1.39 GiB` half-volume; `1.71 GiB` vs. `3.55 GiB` M-step peak).

---

## 6. Low-Level Operator Crossover & Multi-GPU Cheat Sheet

### 6.1 E-Step Orientation Search Crossover

| Operator | Pose Structure & Centers | Memory Footprint | When to Choose |
|---|---|---|---|
| **`triton_estep_local_cone_rescorable` / `triton_estep_local_cone`** (`refinement_v2.py` + `_refinement_kernels.py`) | Per-particle centers `R_base [N, 3, 3]` × shared local cone `Q_cone [M_rot, 3, 3]` × paired symmetric `shift_Offsets_d0` | `0` 4D buffer; in-register `[M_shift, BLOCK_K]` (`paired_shifts=True` halves trig ops) | **Default for all `Refine3D` local searches** (`< 12°` cones down to `0.32°`), cross-CTF rescoring, and Stage-2 local refinement inside `run_ab_initio_reconstruction`. |
| **`triton_estep_pose_search_v2`** (`kernels.py` / `_kernels_impl.py` + `_kernels_v2.py`) | Shared pose bank `rotations [M, 3, 3]` (`[M, 2, K]` slices + `[N, 3, K]` particle features) | `O(NK + MK)` (`486 MiB` at `D=320, N=1024, M=64`) | **Shared moderate pose banks (`M ≤ 256–512`)** with arbitrary non-ring poses (e.g., coarse `Ab-Initio` chunks, wide boxes `512³–1024³`). |
| **`score_shared_rotations_fp16_gemm`** (`polar_ring_fft.py` + `_polar_extras.py`) | Large shared arbitrary rotation bank `rotations [J, 3, 3]` without full $SO(2)$ ring fibers | Scaled `FP16` `[N*Q, 2K] @ [2K, J]` + interval FP32 rescore | **Large arbitrary shared rotation banks** (`J ≫ 512`) over sparse/custom coordinate lists (`coords`) where an $S^2 \times SO(2)$ ring factorization is not used (`method="fp16_gemm"`, or `cached_v2` / `wmma_v2` via `search_pose_bank`). |
| **`PolarRingScorer.score_online_lse`** (`polar_ring_fft.py` + `_polar_kernels.py` + `_polar_row_topk.py`) | Global / semi-global $S^2 \times SO(2)$ rings (`V` views × `A` in-plane angles) | **`0.914 GB` (`FP16`)** at `V = 16,384, A = 256` | **Any global or dense $SO(3)$ search** (`V · A ≥ 10⁴`, e.g., `< 100 kDa` monomers, blind `Ab-Initio` / `--mode global`); exact 4Q+rFFT row-max Top-16 and `26.3×` faster pure scoring than Cartesian `FP16` GEMM. |

### 6.2 M-Step 3D Backprojection Crossover (`V2` CSR Gather vs. `V1` Atomic Scatter)

- **`triton_mstep_backproject_v2` (Lock-Free $4^3$ Brick-CSR Gather — Default):**
  - **Always fastest on AMD ROCm (`IS_HIP=True`)** (`10.1×–10.5×` faster than `V1` scatter on RX 9070 XT).
  - **Always fastest on ALL GPUs for `D ≥ 192`** on flagship Ada/Blackwell cards (`RTX 4090` `D = 320`: `12.90 ms` vs. `22.08 ms`; `RTX 5090 cu132` `D = 320`: `9.57 ms` vs. `15.12 ms`).
  - **Required** whenever `shifts` is passed, `particle_weights` is passed (`Top-K` soft EM), `interpolation="cubic"`, or `fourier_radius_cutoff < D // 2 - 1`.
- **`triton_mstep_backproject_v1` (Atomic Scatter):**
  - Competitive **only on NVIDIA GPUs with large L2 caches at small box sizes (`D ≤ 128`, or up to `192–256` on `32–64 MB` L2 Ada cards)** when the entire 3D half-volume stays resident in L2 (`shifts=None, particle_weights=None, interpolation="linear"`, full radius).
  - Calling `triton_mstep_backproject(...)` auto-dispatches `V1` vs. `V2` using the verified `_SCATTER_BOXES` table (`Tesla T4`, `RTX 4060 Ti`, `RTX 4080`, `RTX 4090`, `RTX 5090`) and falls back to `V2` everywhere else.

### 6.3 Multi-GPU Sharding (`triton_cryoem.distributed`)

Choose between single-node `DevicePool(["cuda:0", "cuda:1"])` (or `triton-cryoem-relion --devices auto`) and multi-rank `DistributedContext(dp_size=..., mp_size=...)` (`torchrun`) by matching the synchronization regime:

| Cryo-EM Regime | Operator Pattern | Communication & Memory Behavior | When to Use |
|---|---|---|---|
| **Axis 1: Pose-Sharded Online-LSE + Centralized M-Step** | `distributed_pose_sharded_score_fn` (wrapping `PolarRingScorer.score_online_lse`), `distributed_pose_sharded_estep`, or `distributed_2d_shared_pose_em_step(..., dp_size=1)` | Communicates only `PoseShardSummary` (`O(G · N · B)` KB `FP64 + int64`), merged associatively via `merge_pose_shard_topk_lse`; **zero M-step collectives**. | `Ab-Initio` SGD and massive global $SO(3)$ pose banks (`10⁴–5×10⁵+` poses) that exceed single-GPU bank budget or compute latency. |
| **Axis 2a: Particle-Sharded Full-Pass Batch-EM** | `distributed_estep_local_cone` + `distributed_refine_defocus_1d` + `distributed_gold_standard_mstep(..., compact_active_sphere=True)` | Workers accumulate all chunks locally in `InVRAMAccumulator` (`FP64`) and perform **one lossless `FP64` `ActiveFourierSphere` reduction per full pass** (`< 1%` pass time even on `1 GbE`); strict Half-A / Half-B isolation. | **Default for all standard `Refine3D`** workflows where reference $V^{(r)}$ stays fixed across each dataset pass. |
| **Axis 2b: Mid-Pass Online Subset-EM / `Class3D`** | `PeriodicSphereMStepReducer(box_size, sync_every=4, transport_dtype=torch.float32, error_feedback=True)` | Packs active sphere `ActiveFourierSphere` in `FP32` with local `FP64` telescoping error feedback every `k` minibatches (up to `213.3×` traffic reduction at `D=192, R_t=40`). | **Only** for mid-pass incremental Subset-EM or multi-class `Class3D` SGD where references update every few minibatches. |
