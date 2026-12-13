# TritonCryoEM (`v0.2.1`)

**English | [中文文档 (README_ZH.md)](README_ZH.md) | [Operator Selection Guide (docs/OPERATOR_SELECTION_GUIDE.md)](docs/OPERATOR_SELECTION_GUIDE.md) | [Version Roadmap (docs/ROADMAP.md)](docs/ROADMAP.md) | [Preprint PDF (bioRxiv Screening)](paper/TritonCryoEM_bioRxiv_Preprint.pdf)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1AtxKD1TFsxyppoJvQfzZQDQEpY5BNyFt)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093950.svg)](https://doi.org/10.5281/zenodo.25093950)
[![Maps & wwPDB Reports](https://img.shields.io/badge/Zenodo_Maps_%26_wwPDB-10.5281%2Fzenodo.25140511-1678C2.svg)](https://doi.org/10.5281/zenodo.25140511)
[![License: MIT](https://img.shields.io/badge/License-MIT-004B87.svg)](LICENSE)
[![Version 0.2.1](https://img.shields.io/badge/version-0.2.1-2E6A9B.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2E6A9B.svg)](pyproject.toml)
[![Backends: AMD ROCm & NVIDIA CUDA](https://img.shields.io/badge/Triton-AMD%20ROCm%20%7C%20NVIDIA%20CUDA-C78A49.svg)](triton_cryoem_kernels.py)
[![RELION 4/5 Plug-and-Play](https://img.shields.io/badge/RELION_4_%2F_5-GUI_%26_CLI_Plug--and--Play-2A7B76.svg)](triton_cryoem/relion_bridge.py)

**Pure-Python OpenAI Triton GPU operators for cryo-EM initial model generation (`Ab-Initio`), 3D Fourier orientation search (`Refine3D`), per-particle defocus refinement (`CtfRefine`), lock-free weighted 3D backprojection, and 2D multi-GPU sharding. Identical Python source runs on AMD (`ROCm`) and NVIDIA (`CUDA`) GPUs without compiling C++.**

![Figure 1 — System Architecture & D=192 80S Ribosome Validation](figures/fig1_overview_and_80S_ribosome.png)
<p align="center"><sub><em>Figure 1 — Cross-vendor Triton operator pipeline and D=192 EMPIAR-10028 80S ribosome half-map reconstruction.</em></sub></p>

![Figure 2 — Full 93,650-Particle EMPIAR-10028 80S Ribosome Map, Atomic Fit & Guinier Sharpening](figures/fig4_full94k_80S_atomic_fit_and_guinier.png)
<p align="center"><sub><em>Figure 2 — Full 93,650-particle single-pass 80S ribosome reconstruction (3.35 Å, 21.62 s combined E+M GPU compute), rRNA / side-chain density fit, and automatic Guinier sharpening.</em></sub></p>

---

## Recent Releases (`v0.2.1` & `v0.2.0`)

![Figure 3 — TritonCryoEM v0.2.1 Zero-Prior Ab-Initio 80S Reconstruction & Native 2D Multi-GPU Sharding](figures/v020/fig_v021_abinitio_and_multigpu.png)
<p align="center"><sub><em>Figure 3 — TritonCryoEM v0.2.1: zero-prior ab-initio 80S ribosome reconstruction from white noise on a single RX 9070 XT (4,096 particles, 3.05° median pose error, 0.44 GiB peak VRAM) and 2D (Particle × Pose) multi-GPU sharding.</em></sub></p>

![Figure 4 — SO(3)/SO(2) Polar-Ring 1D FFT & Flash-Decoding WMMA Scorer on 39.8 kDa PKA (PDB 1ATP)](figures/v020/fig_polar_ring_scaling_and_kl.png)
<p align="center"><sub><em>Figure 4 — SO(3)/SO(2) Polar-Ring 1D FFT & two-level Flash-Decoding WMMA scorer on 39.8 kDa PKA (PDB 1ATP, D=256, 2.51 Å): 26.3× faster asymptotic pure scoring than equal-accuracy hipBLASLt Cartesian GEMM and 0.914 GB resident template bank at V=16,384.</em></sub></p>

- **`v0.2.1` — Zero-prior `Ab-Initio`, Polar-Ring 1D FFT (`26.3×`) & 2D multi-GPU operators.**
  - **`--mode abinitio`:** Reconstructs an 80S initial volume from white noise (`64³ → 128³` Fourier SGD, `19.26 min`, `0.44 GiB` VRAM on RX 9070 XT) at **`3.05°` median pose error** on 4,096 `EMPIAR-10028` particles (**`89.1%–92.0% < 12°`**).
  - **`PolarRingScorer` & Dual Brick-CSR Builder (`polar_ring_fft.py`, `polar_template_builder.py`):** Factors out $\alpha \in SO(2)$ while preserving full `0..2L` astigmatic CTF energy harmonics. Across 8 `(N, V)` points (`N ∈ {256, 1000} × V ∈ {256, 1024, 4096, 16384}`, $Q=3$, `PDB 1ATP`), pure scoring reaches **`52.3 ns / (particle · view)`** (`14.68 GPose·ptcl/s`, $R^2 = 0.997$) — **`26.3×` faster asymptotically** than equal-accuracy `hipBLASLt` Cartesian `A=128 FP16` (`1,377.3 ns`). At $V = 16,384$, the resident bank takes **`0.914 GB` (`FP16`)** vs `153.6–307.2 GB` unchunked Cartesian, while the adjoint **Dual Brick-CSR 3D template builder** (`0` VGPR spills) cuts full `16,384`-view 3D template construction from `2.71 s` down to **`0.557 s` (`cubic`, `401 ms` core) / `0.329 s` (`linear`, `160 ms` core)**.
  - **`triton_cryoem.distributed`:** 2D `(Particle × Pose)` sharding plus `ActiveFourierSphere` and `PeriodicSphereMStepReducer` (*49 `Gloo` & GPU tests pass; multi-card speedups unmeasured on our 1-GPU host*; heterogeneous pool blueprint in [`docs/ASYNC_HETEROGENEOUS_ARCHITECTURE.md`](docs/ASYNC_HETEROGENEOUS_ARCHITECTURE.md)).

![Figure 5 — TritonCryoEM v0.2.0 Cryo-EM Refinement & Membrane Workflow](figures/v020/fig_v020_refinement_workflow.png)
<p align="center"><sub><em>Figure 5 — TritonCryoEM v0.2.0 workflow: multi-scale local Refine3D & per-particle CtfRefine, membrane detergent-micelle suppression, 32 GB desktop in-VRAM FP64 streaming, and drop-in RELION 4/5 integration.</em></sub></p>

- **`v0.2.0` — Local `Refine3D`, `CtfRefine`, micelle suppression & 32 GB streaming.** On a `16 GB RX 9070 XT + 32 GB DDR4` desktop, `0.32°` Bayesian `Top-K` local search + 1D defocus polish reaches **`3.125 Å`** Gold-Standard $\mathrm{FSC}_{0.143}$ on `EMPIAR-10028` (**`3.260 Å` / `0.58°`** from `12.0°` + `3.5 px` perturbed poses across `128³ → 192³ → 360³`). Annular micelle subtraction + `~4.5 Å` whitening reaches **`3.712 Å`** on **NK1R–miniGs/q70** (`EMPIAR-10786`). Circular FP16 caches (`45.5 → 16.5 GiB`) and in-VRAM FP64 accumulation (`-96 GiB/iter` PCIe) connect directly to `RELION 4 / 5` ([`docs/ROADMAP.md`](docs/ROADMAP.md)).

---

<!-- BEGIN_V020_TRIAD -->

## Experimental Cryo-EM Benchmarks (80S Ribosome & Class A GPCR)

![Figure 6 — EMPIAR-10028 80S Ribosome Consensus-Init Local Refine3D (3.125 Å) & 12° Perturbation Recovery (3.260 Å)](figures/v020/fig_v020_ribosome_10028_closed_loop.png)
<p align="center"><sub><em>Figure 6 — EMPIAR-10028 80S Ribosome: local Refine3D from deposited consensus poses (3.125 Å) and 6-stage recovery from 12.0° / 3.5 px perturbed consensus poses (3.260 Å).</em></sub></p>

![Figure 7 — EMPIAR-10786 Class A GPCR Membrane Complex Reconstruction (3.712 Å) & Micelle Suppression](figures/v020/fig_v020_gpcr_10786_membrane.png)
<p align="center"><sub><em>Figure 7 — EMPIAR-10786 Class A GPCR Membrane Complex Reconstruction (3.712 Å) & Micelle Suppression.</em></sub></p>

All resolutions below report Gold-Standard half-map $\mathrm{FSC}_{0.143}$ with high-resolution phase-randomization mask correction (Chen et al., 2013 / RELION `PostProcess` standard):

| Dataset | Macromolecular Target | Symmetry | Particles | Gold-Standard $\mathrm{FSC}_{0.143}$ | Starting Poses & Protocol |
|---|---|---|---:|---:|---|
| **EMPIAR-10028** | *P. falciparum* 80S ribosome (3.2 MDa) | `C1` | 93,396 | **3.125 Å** | Deposited consensus poses → local Refine3D (0.32° + CtfRefine) |
| **EMPIAR-10028** | *P. falciparum* 80S ribosome (3.2 MDa) | `C1` | 93,396 | **3.260 Å** | Consensus poses + 12.0° / 3.5 px perturbation → 6-stage Refine3D |
| **EMPIAR-10786** | Class A GPCR NK1R–miniGs/q70 (~135 kDa, LMNG/GDN/CHS micelle) | `C1` | 24,000 | **3.712 Å** | Deposited poses → native 320³ 3D reconstruction |

- **Starting conditions:** Part A refines locally from deposited `EMPIAR-10028` consensus poses (`3.125 Å`; `3.139 Å` at $1.5\times$ `540³`). Part B adds `12.00°` and `3.5 px` pose noise first, then recovers **`0.58°` median agreement (`3.260 Å`)** over 6 independent-half-set stages (`128³ → 192³ → 360³`), whereas white-noise *ab-initio* runs separately via `--mode abinitio` (`3.05°` median error, 4,096 particles).

### E + M GPU Runtime & End-to-End Wall-Clock

| Benchmark Workload | E-step GPU | M-step GPU | E + M GPU Total | End-to-End Wall-Clock | I/O Path |
|---|---:|---:|---:|---:|---|
| EMPIAR-10028 Part A: consensus-init local Refine3D + CtfRefine (1 iter) | 90.632 s | 20.525 s | **111.157 s** | **147.285 s** | Local SSD compact cache (both half-sets) |
| EMPIAR-10028 Part B: 6-stage 12°-perturbed Refine3D recovery | 1,391.621 s | 320.752 s | **1,712.373 s** | **2,267.312 s** | Local SSD compact cache (6 stages) |
| EMPIAR-10786 GPCR: streaming 3D reconstruction | 0.000 s | 8.839 s | **8.839 s** | **570.231 s** | Remote EBI HTTP Range stream (no local stack) |

| 80S 12°-Perturbed Refine3D Stage | E-step GPU | M-step GPU | E + M GPU | Disk + H2D I/O | Stage Loop Wall |
|---|---:|---:|---:|---:|---:|
| S1 (`D=128`) | 15.958 s | 7.500 s | 23.458 s | 3.119 s | 30.244 s |
| S2 (`D=192`) | 25.244 s | 13.723 s | 38.967 s | 4.368 s | 46.243 s |
| S3 (`D=192`) | 305.042 s | 68.384 s | 373.426 s | 15.048 s | 493.063 s |
| S4 (`D=360`) | 305.118 s | 87.994 s | 393.112 s | 25.976 s | 528.748 s |
| S5 (`D=360`) | 365.801 s | 73.756 s | 439.557 s | 32.651 s | 579.630 s |
| S6 (`D=360`) | 374.458 s | 69.395 s | 443.853 s | 37.599 s | 589.384 s |

*Timing notes: Including seed backprojection, the 6 ribosome stages total **1,715.321 s** GPU (**2,275.868 s** loop wall). GPCR streams byte ranges from EBI (`8.839 s` GPU inside `570.231 s` total).* *(A 2,048-particle 3-arm micelle ablation takes `20.267 s`.)*

<!-- END_V020_TRIAD -->

### Deposited 3D Density Maps & Official wwPDB OneDep Validation ([`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511))

Maps, half-maps, masks, `Coot 1.3.3` protein-relaxed coordinates (`0.000 Å` rRNA/ion shift, `0.19 Å` protein median shift), and **wwPDB OneDep** PDFs (`3J79` 60S + `3J7A` 40S) live at [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511) ([Release 1 `25140512`](https://zenodo.org/records/25140512)):

| Map / Coordinate Combination | Full-80S `Phenix 2.2.1 CC_mask` | 60S / 40S Ramachandran Outliers | `Cβ` Deviations (`60S+40S`) | Fixed-rRNA Clashscore Note |
|---|---:|---:|---:|---|
| Deposited `3J79 + 3J7A` vs. `EMD-2660` (`3.20 Å`) | `0.6602` | `2.42% / 4.16%` | `92` | Published baseline |
| Deposited `3J79 + 3J7A` vs. **RX 9070 XT Map** (`3.139 Å`, 0 atoms moved) | **`0.7051`** | `2.42% / 4.16%` | `92` | Map-only density lift |
| `Coot 1.3.3` Protein-Relaxed `3J79 + 3J7A` vs. **RX 9070 XT Map** | **`0.7127`** | **`1.96% / 3.39%`** | **`12`** | `+0.71 / +1.04` (~50th–68th PDB pct) |

---

## 🔌 Plug-and-Play `RELION 4 / 5` Integration (`triton-cryoem-relion`)

[![RELION External Job](https://img.shields.io/badge/RELION_GUI-External_Job_Tab-004B87?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![External Reconstruct Hook](https://img.shields.io/badge/Refine3D_%2F_Class3D-EXTERNAL__RECONSTRUCT_Hook-2A7B76?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![AMD & NVIDIA Ready](https://img.shields.io/badge/Hardware-NVIDIA_CUDA_%7C_AMD_ROCm-C78A49?style=for-the-badge)](triton_cryoem/relion_bridge.py)

> [!IMPORTANT]
> **Already working in RELION?** Keep your existing particle picking, CTF estimation, and `.star` folders as they are.
> Once installed (`pip install -e .`), `triton-cryoem-relion` reads RELION 3.1 / 4 / 5 Euler angles, pixel or Ångström origins, and optics groups directly, and writes `RELION_OUTPUT_NODES.star` plus job exit markers on either **AMD ROCm** or **NVIDIA CUDA**:

```bash
# Mode A — Zero-Prior Ab-Initio initial 3D model + pose assignment directly from particles.star
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job002_abinitio/ --mode abinitio --sym C1 --devices auto

# Mode B — Fast 3D reconstruction (single GPU or multi-GPU workstation via --devices)
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job003_rec/ --mode reconstruct --sym C1 --devices auto \
  --batch_size 64 --oversample 1.5

# Mode C — Local Refine3D (0.32° Bayesian orientation weights) + 1D Per-Particle CtfRefine
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --in_3dref External/job002_abinitio/run_class001.mrc --o External/job004_refine/ \
  --mode refine --sym C1 --iterations 1 --defocus_polish 1 --devices auto

# Mode D — Transparently hook into native RELION Refine3D / Class3D (--external_reconstruct)
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
```

---

## Core GPU Operator Architecture

![Figure 8 — Conventional 4D Slice Broadcast & Atomic Scatter vs. TritonCryoEM Compact Shared Slices & Lock-Free CSR Gather](figures/fig_workflow_comparison.png)
<p align="center"><sub><em>Figure 8 — Operator comparison: unfused [N, M, D, D//2+1] 4D slice broadcast and DC-core atomicAdd serialization vs. TritonCryoEM compact masked slice packing + tiled E-step and lock-free plane-to-brick CSR gather M-step.</em></sub></p>

Unfused PyTorch cryo-EM loops (`PyTorch` + `C++/CUDA` projectors) allocate a `[N, M, D, D//2+1]` 4D slice buffer during E-step (`25.16 GiB` at $D=320, N=1,024, M=64$) and collide on DC-origin (`k = 0`) `atomicAdd` writes during M-step scatter.

- **Compact-slice + tiled E-step (`triton_estep_pose_search_v2`).** `v2` skips `[N, M, D, H]` allocation altogether: it packs shifted, CTF-weighted particle features `[N, 3, K]` once per particle, extracts shared candidate slices `[M, 2, K]` once per pose ($O(NK + MK)$ storage), and contracts `[N, M]` residual tiles on chip (`_estep_scores_v2`; unbuffered `_estep_scores_fused_v2` is retained for ablation, and `triton_estep_local_cone` scores per-particle cones directly in registers). Working VRAM at $D=320$ drops from **`25.16 GiB` to `486 MiB` (`-98.1%`)**, running **`34.8×–40.1×` faster** than chunked PyTorch + `torch-projectors` on Tesla T4 *(head-to-head single-card timings against compiled `RELION 5` HIP/CUDA are planned next)*.
- **Lock-free CSR gather M-step (`triton_mstep_backproject_v2`) & discrete adjointness.** Using a plane-to-brick ($4^3$) CSR index table, each 64-thread workgroup accumulates its own brick in registers without interior atomics (**`10.1×–10.5×` faster** than atomic scatter on RX 9070 XT; **`2.43×–3.30×` faster** than CUDA C++ `torch-projectors` on Tesla T4 across $D=192\dots 320$), while holding real-inner-product FP32 adjointness below $10^{-7}$ on all 8 tested GPUs (`tl.constexpr` prunes disabled shifts and $4^3$ cubic stencils at compile time).

---

## Cross-Vendor 8-GPU Operator Matrix ($N = 1,024$ Particles, $M = 64$ Candidate Poses)

Measured from the same Python kernel source via [`cryo_bench_harness.py`](cryo_bench_harness.py) across 8 GPUs (9 systems, 2018–2026) spanning AMD `Vega 20`, `RDNA 3`, `RDNA 4` and NVIDIA `Turing`, `Ada`, `Blackwell`:

| Box $D$ (`3D Half-Vol`) | **Tesla T4 (`C++ Base`)** | **Tesla T4 (`Triton V2`)** | RX 9070 XT (`64MB` IC) | RTX 4090 (`72MB` L2) | RTX 5090 (`96MB` L2) `cu128` \| `cu132` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RTX 4060 Ti (`32MB` L2) | Instinct MI50 (`gfx906` HBM2) | Radeon 780M (`gfx1103` iGPU) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `34.13 / 4.16` | `0.89 / 8.01` | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` | `0.56 / 8.58` [`1.42`] | `0.44 / 3.98` | `0.67 / 4.47` | `1.69 / 14.82` |
| **128** (`8.12 MiB`) | `122.8 / 24.8` | `3.06 / 22.1` | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` | `1.73 / 21.40` [`4.55`] | `1.62 / 13.21` | `1.94 / 10.27` | `6.30 / 46.92` |
| **192** (`27.28 MiB`) | `292.2 / 89.5` | `8.00 / 36.8` | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** | `4.31 / 21.79` [`10.07`] | `3.69 / 30.56` | `4.28 / 21.92` | `14.87 / 105.97` |
| **256** (`64.50 MiB`) | `576.2 / 154.7` | `15.4 / 63.1` | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** | `7.48 / 30.81` [`19.93`] | `6.28 / 47.61` | `7.45 / 38.49` | `33.24 / 179.47` |
| **320** (`125.78 MiB`) | `897.5 / 327.8` | `25.8 / 99.5` | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** | `11.55 / 39.19` [`40.01`] | `9.87 / 69.91` | `11.84 / 57.27` | `42.30 / 295.05` |

*`E-step / M-step` in ms (`Tesla T4 C++ Base` = chunked PyTorch + `torch-projectors` CUDA C++ on the same T4; raw JSONs in [`benchmarks/results/`](benchmarks/results/)). V2 CSR gather beats V1 atomic scatter across $D \ge 192$ on both **RTX 4090** and **RTX 5090 (`cu132`)** (`13.01 ms` combined $320^3$ E+M under CUDA Graph on RTX 5090), while at $D=192$ a `$599` **RX 9070 XT** delivers `1.79×` higher throughput per `$1,000` than RTX 4090 and a **Radeon 780M laptop iGPU** (`< 2 GiB` shared RAM) outruns the T4 C++ baseline by `3.16×–3.63×`.*

![Figure 9 — Cross-Vendor Bridge & Roofline](figures/fig2_cross_vendor_bridge_and_roofline.png)
<p align="center"><sub><em>Figure 9 — Cross-vendor GPU throughput bridge, memory-bandwidth scaling, and throughput per \$1,000 hardware cost.</em></sub></p>

![Figure 10 — Infinity Cache Phase Transition & Working VRAM Compression](figures/fig3_infinity_cache_phase_transition.png)
<p align="center"><sub><em>Figure 10 — Last-level cache capacity scaling across 5 cache tiers and 98.1% E-step working VRAM compression.</em></sub></p>

---

## Large Extraction Boxes ($D \to 1024^3$) & Fourier Oversampling on 16 GB Consumer GPUs

High defocus pushes 2–3 Å CTF fringes radially outward by $> 120\text{–}240\text{ Å}$, requiring wide extraction boxes ($512^2\text{–}1024^2$) or $1.5\times / 2.0\times$ Fourier padding (`RELION pad=2`) so delocalized fringes are not clipped; without 4D slice buffers, a **16 GB RX 9070 XT runs up to $D = 1024^3$ directly**:

| Box Size $D$ | Cryo-EM Application (`M=64, HAS_SHIFTS=True`) | 3D Half-Volume | Unfused 4D Slice Buffer ($N=1024$) | Triton V2 E-Step Peak VRAM / Speed | Triton V2 M-Step Peak VRAM / Speed | Est. 93.7k-Ptcl Single-Pass E+M |
|---:|---|---:|---:|---:|---:|---:|
| **`360³`** | Native $1.0\times$ 80S Ribosome (`1.34 Å/px`) | `179.0 MiB` | `31.8 GiB` *(OOM 16G)* | **`0.48 GiB`** / `5.94 MPose-P/s` | **`0.63 GiB`** / `23.97 kSlices/s` | `~4.9 s` |
| **`512³`** | High-Defocus Anti-Delocalization Box | `514.0 MiB` | `64.2 GiB` *(OOM 48G)* | **`1.11 GiB`** / `2.64 MPose-P/s` | **`1.49 GiB`** / `13.15 kSlices/s` | `~9.4 s` |
| **`540³`** | **$1.5\times$ Fourier Oversampling** | `602.9 MiB` | `71.5 GiB` *(OOM 64G)* | **`1.26 GiB`** / `2.48 MPose-P/s` | **`1.71 GiB`** / `12.80 kSlices/s` | `~9.7 s` |
| **`720³`** | **$2.0\times$ Oversampling** (RELION `pad=2`) | `1.39 GiB` | `126.9 GiB` *(OOM 80G)* | **`2.58 GiB`** / `1.40 MPose-P/s` | **`3.55 GiB`** / `7.15 kSlices/s` | `~17.4 s` |
| **`1024³`** | **Viral Capsids / Wide CTF Delocalization Box** ($N=128$) | **`4.01 GiB`** | **`256.5 GiB`** *(>3× H100)* | **`5.31 GiB`** / `0.42 MPose-P/s` | **`7.54 GiB`** / `2.85 kSlices/s` | `~47.1 s` |

On a fixed-pose 2,947-particle `EMPIAR-10028` gridding comparison (`E = 0`), $1.5\times$ Fourier oversampling ($540^3$) + $\mathrm{sinc}^2$ real-space gridding correction matches the outer-shell density fidelity of $2.0\times$ `pad=2` ($720^3$) while using **`2.37×` less 3D voxel memory**:

| Gridding Mode (`2,947` Native `360×360` Particles) | 3D Grid | E + M GPU (`E=0`) | Unmasked Half-Map $\text{FSC}_{0.143}$ | External `vs EMD-2660` $\text{FSC}_{0.143}$ | High-Freq $\overline{\text{FSC}}_{8\to 3.6\text{ Å}}$ | Outer-Shell ($95\text{–}145\text{ Å}$) CC |
|---|---:|---:|---:|---:|---:|---:|
| **`1.0×` Trilinear** | $360^3$ | **`0.60 s`** | `21.28 Å` | `4.596 Å` | `0.1829` | `0.4105` |
| **`1.0×` Catmull–Rom Tricubic** | $360^3$ | `8.49 s` | **`14.81 Å`** | **`4.479 Å` (`+0.12 Å`)** | **`0.1876`** | `0.4102` |
| **`1.5×` Oversampled + $\mathrm{sinc}^2$** | $540^3$ | **`3.57 s`** | `20.33 Å` | **`4.481 Å` (`+0.12 Å`)** | `0.1839` | **`0.4131`** |
| **`2.0×` Oversampled + $\mathrm{sinc}^2$** (`pad=2`) | $720^3$ | **`2.71 s`** | `20.34 Å` | **`4.482 Å` (`+0.12 Å`)** | `0.1832` | **`0.4131`** |

---

## Installation & Python Quickstart

### Option A — NVIDIA CUDA (`sm_75` Turing through `sm_120` Blackwell)
```bash
pip install "torch>=2.4" "triton>=3.0" numpy
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
pip install -e ".[dev]"
```

### Option B — AMD ROCm (Linux / WSL2 DXG, RDNA 3 / RDNA 4 `gfx1201` / CDNA)
```bash
pip install --pre torch triton --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/
pip install numpy pytest scipy mrcfile
pip install --no-build-isolation --no-deps -e .
```

### Python API (`warpem/torch-projectors` Coordinate Convention)

```python
import torch
from triton_cryoem import (
    triton_estep_pose_search,
    triton_mstep_backproject,
    wiener_reconstruct_3d,
)

D, N, M = 192, 1024, 64
H = D // 2 + 1
device = "cuda"  # Identical on NVIDIA CUDA and AMD ROCm

# 1. Centered real-space reference map -> rfftn half-volume [D, D, D//2+1]
real_map = torch.randn((D, D, D), device=device, dtype=torch.float32)
V_ref = torch.fft.rfftn(torch.fft.fftshift(real_map)).to(torch.complex64).contiguous()

# 2. Particle 2D half-spectra [N, D, H], candidate rotations [M, 3, 3],
#    9-column CTF [du_A, dv_A, astig_rad, lambda_A, cs_A, amp_contrast, apix_A, bfac_A2, phase_rad],
#    and optional 2D pixel shifts [N, 2]
particles = torch.randn((N, D, H), device=device, dtype=torch.complex64)
R_candidates = torch.eye(3, device=device).unsqueeze(0).repeat(M, 1, 1).contiguous()
ctf_params = torch.tensor(
    [[15000.0, 15500.0, 0.35, 0.019687, 2.0e7, 0.10, 1.34, 0.0, 0.0]],
    device=device,
).repeat(N, 1).contiguous()
shifts_px = torch.zeros((N, 2), device=device, dtype=torch.float32)

# 3. Fused E-step orientation search -> [N, M] squared residual scores
scores = triton_estep_pose_search(
    V_ref, particles, R_candidates, ctf_params,
    shifts=shifts_px, interpolation="linear",
)
R_best = R_candidates[torch.argmin(scores, dim=1)].contiguous()

# 4. Lock-free M-step weighted 3D backprojection + Wiener filter
G_num, G_den = triton_mstep_backproject(
    particles, R_best, ctf_params,
    shifts=shifts_px, interpolation="linear",
)
reconstructed_map = wiener_reconstruct_3d(G_num, G_den, regularization=1.0)
```

---

## ⚡ "Can Your Gaming GPU Solve Cryo-EM?" — 3-Minute Community GPU Leaderboard

[![Open 1-Click Benchmark Kit](https://img.shields.io/badge/%E2%9A%A1_1--Click_Benchmark_Kit-friend__benchmark__kit%2F-004B87?style=for-the-badge)](friend_benchmark_kit/README.md)
[![Submit GPU Score to Leaderboard](https://img.shields.io/badge/%F0%9F%8F%86_Submit_Your_GPU_Score-GitHub_Issue-2A7B76?style=for-the-badge)](../../issues/new?template=gpu_benchmark_submission.yml)
[![View Current Multi-GPU Matrix](https://img.shields.io/badge/%F0%9F%93%8A_Current_Leaderboard-8_GPUs_%2F_9_Systems-C78A49?style=for-the-badge)](benchmarks/results/MULTI_GPU_MATRIX.md)

> [!TIP]
> **3-minute portable GPU benchmark (`friend_benchmark_kit/`).**
> Double-click **`Run_Benchmark_Windows.bat`** on Windows or run `bash friend_benchmark_kit/run_friend_benchmark.sh` on Linux / WSL2 ([standalone release zip](../../releases/latest); no Visual Studio or CUDA Toolkit needed) to time $D = 64 \dots 320$ with FP32 adjoint verification and attach the resulting ~40 KB `results_out/*.zip` to a [**GPU Benchmark Submission Issue**](../../issues/new?template=gpu_benchmark_submission.yml) — especially for **RTX 4070 / 4080 SUPER, RTX 5070 / 5070 Ti / 5080, RX 7900 XTX, and RX 9070**.

### Developer Test Commands

```bash
# Run full unit, Polar-Ring, Dual Brick-CSR, multi-GPU & repo hygiene suite
pytest tests/ -v

# Run 5-box operator benchmark from a cloned dev environment
bash benchmarks/scripts/run_portable_benchmark.sh

# Refresh README biological benchmark tables from saved JSON reports
python -B benchmarks/plotting/update_readme_v020.py --data-root /path/to/triton_cryoem_data
```

---

## Repository Structure

```text
triton-cryoem/
├── README.md / README_ZH.md             # Bilingual project overview & quickstart
├── pyproject.toml                       # Pure-Python package & CLI config (v0.2.1)
├── paper/
│   └── TritonCryoEM_bioRxiv_Preprint.pdf # Preprint manuscript (bioRxiv MS# 2026/773382, CC BY-NC-ND 4.0)
├── triton_cryoem/                       # Importable Python package (`import triton_cryoem`)
│   ├── kernels.py                       # Core Triton E-step, M-step, oversampled & 3D Wiener operators
│   ├── ab_initio.py & ab_initio_bounds.py # Zero-prior Fourier-SGD Ab-Initio & finite-bank bounds
│   ├── polar_ring_fft.py & polar_template_builder.py
│   │                                    # SO(3)/SO(2) Polar-Ring FFT, Dual Brick-CSR 3D builder & FTK shifts
│   ├── distributed.py                   # 2D multi-GPU sharding, ActiveFourierSphere & periodic-k M-step
│   ├── refinement_v2.py                 # Multi-scale Refine3D, Bayesian weighting, CtfRefine & In-VRAM FP64
│   ├── symmetry.py                      # 133 point-group settings, axis detection & cubic folding
│   ├── math_tools.py                    # Detergent micelle suppression, radial whitening & compact caches
│   ├── math_tools_nextgen.py            # CPU reference operators for v0.3.0 Ewald & conformational kernels
│   └── relion_bridge.py                 # Drop-in RELION 4/5 STAR parser, Ab-Initio & multi-GPU CLI
├── docs/                                # Workflow guides, roadmaps, pool blueprint & Roofline reports
│   ├── OPERATOR_SELECTION_GUIDE*.md     # Step-by-step operator recipes for large, small & membrane targets
│   ├── ROADMAP.md / ROADMAP_ZH.md       # Release-by-release milestones & v0.2.x / v0.3.0 plan
│   ├── ASYNC_HETEROGENEOUS_ARCHITECTURE*.md # Decoupled heterogeneous campus/lab GPU pool blueprint
│   └── BENCHMARK_REPORT.md / _ZH.md     # Full Roofline, ISA & operator technical reports
├── figures/                             # Unified 300-DPI figures (core baseline + v020/ subfolder)
│   ├── fig1..fig4 & fig_workflow_*      # Core operator schematics, Roofline & full-stack 80S overview
│   └── v020/                            # v0.2.x refinement, Ab-Initio, 80S & GPCR figures
├── benchmarks/                          # Categorized hardware & cryo-EM benchmark suite
│   ├── cryoem/                          # Real biological pipelines (EMPIAR-10028 80S & EMPIAR-10786 GPCR)
│   ├── plotting/                        # Figure renderers, multi-GPU aggregator & README JSON sync
│   ├── scripts/                         # Portable 5-box benchmark runners & GPU telemetry probes
│   └── results/ & hw_telemetry/         # Verified 8-GPU / 9-system JSON logs & ISA register telemetry
├── friend_benchmark_kit/                # 1-click Windows/Linux community GPU benchmark runner (zero duplication)
├── tests/                               # Pytest GPU, symmetry, numerical & repo hygiene suite
└── SPEC.md / cryo_bench_harness.py / triton_cryoem_kernels.py
                                         # Operator spec, 5-box benchmark script & flat-kernel entrypoint
```

---

## License, Citation & Data Acknowledgments

- **License & Archival DOIs:** Code is MIT-licensed (`v0.2.1`; Software Concept DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950), [`CITATION.cff`](CITATION.cff)). Reconstructed 3D maps, unfiltered half-maps, masks, locally relaxed coordinates, and official wwPDB OneDep PDFs are archived by Gongyu Liu (`0009-0003-3700-0290`) under Dataset Concept DOI [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511) ([Release 1](https://zenodo.org/records/25140512), **CC BY 4.0**). The `v0.1.2` baseline preprint ([`paper/TritonCryoEM_bioRxiv_Preprint.pdf`](paper/TritonCryoEM_bioRxiv_Preprint.pdf); bioRxiv `BIORXIV/2026/773382`, in initial screening and not yet peer-reviewed) is © 2026 Gongyu Liu & Ziyang Zhang (**CC BY-NC-ND 4.0**).
- **Public Cryo-EM Datasets:** **EMPIAR-10028** (*P. falciparum* 80S ribosome, Wong et al., *eLife* 2014; **EMD-2660** / **PDB 3J79, 3J7A**) and **EMPIAR-10786** (human NK1R–miniGs/q70 Class A GPCR, Harris et al., *Nat. Chem. Biol.* 2022; **EMD-24572** / **PDB 7RMI**).
- **Baseline Reference:** Cross-vendor C++/CUDA comparisons use [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors) (`v0.13.1`, Tegunov et al.).
