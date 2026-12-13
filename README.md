# TritonCryoEM (`v0.2.0`)

**English | [中文文档 (README_ZH.md)](README_ZH.md) | [Version Roadmap (docs/ROADMAP.md)](docs/ROADMAP.md) | [Preprint PDF (bioRxiv Screening)](paper/TritonCryoEM_bioRxiv_Preprint.pdf)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1AtxKD1TFsxyppoJvQfzZQDQEpY5BNyFt)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093950.svg)](https://doi.org/10.5281/zenodo.25093950)
[![License: MIT](https://img.shields.io/badge/License-MIT-004B87.svg)](LICENSE)
[![Version 0.2.0](https://img.shields.io/badge/version-0.2.0-2E6A9B.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2E6A9B.svg)](pyproject.toml)
[![Backends: AMD ROCm & NVIDIA CUDA](https://img.shields.io/badge/Triton-AMD%20ROCm%20%7C%20NVIDIA%20CUDA-C78A49.svg)](triton_cryoem_kernels.py)
[![RELION 4/5 Plug-and-Play](https://img.shields.io/badge/RELION_4_%2F_5-GUI_%26_CLI_Plug--and--Play-2A7B76.svg)](triton_cryoem/relion_bridge.py)

**Pure-Python OpenAI Triton GPU operators for cryo-EM 3D Fourier orientation search (`Refine3D`), per-particle defocus refinement (`CtfRefine`), and lock-free weighted 3D backprojection. Identical Python source runs on AMD (`ROCm`) and NVIDIA (`CUDA`) GPUs without compiling C++.**

![Figure 1 — System Architecture & D=192 80S Ribosome Validation](figures/fig1_overview_and_80S_ribosome.png)
<p align="center"><sub><em>Figure 1 — Referee-isolated cross-vendor Triton architecture and D=192 EMPIAR-10028 80S ribosome validation.</em></sub></p>

![Figure 2 — Full 93,650-Particle EMPIAR-10028 80S Ribosome Map, Atomic Fit & Guinier Sharpening](figures/fig4_full94k_80S_atomic_fit_and_guinier.png)
<p align="center"><sub><em>Figure 2 — Full 93,650-particle single-pass 80S ribosome reconstruction (3.35 Å, 21.62 s combined E+M GPU compute), rRNA / side-chain density fit, and automatic Guinier sharpening.</em></sub></p>

---

## What's New in `v0.2.0`

![Figure 3 — TritonCryoEM v0.2.0 Cryo-EM Refinement & Membrane Workflow](figures/v020/fig_v020_refinement_workflow.png)
<p align="center"><sub><em>Figure 3 — TritonCryoEM v0.2.0 workflow: multi-scale local Refine3D & per-particle CtfRefine, membrane detergent-micelle suppression, 32 GB desktop in-VRAM FP64 streaming, and drop-in RELION 4/5 integration.</em></sub></p>

- **Local `Refine3D`, Bayesian orientation weights & per-particle `CtfRefine`.** How far can a regular desktop (`16 GB RX 9070 XT + 32 GB DDR4`) push a 93,396-particle ribosome stack? Using a `0.32°` local angular cone, RELION-style `Top-K` probability-weighted backprojection, and 1D per-particle defocus refinement, `EMPIAR-10028` reaches **`3.125 Å`** Gold-Standard phase-randomized $\mathrm{FSC}_{0.143}$. Starting blind from `12.0°` perturbed orientations, 6 multi-scale stages (`128³ → 192³ → 360³`) bring both independent half-sets down to **`0.58°` median pose error (`3.260 Å`)**.
- **Detergent micelle filtering for small membrane proteins.** Around `16–50 Å`, an LMNG/GDN/CHS micelle belt easily outshines a ~135 kDa GPCR and pulls orientation search onto a featureless detergent ball. Subtracting low-order micelle modes during scoring — while whitening the `~4.5 Å` lipid/alkyl ring — yields **`3.712 Å`** on **NK1R–miniGs/q70** (`EMPIAR-10786`).
- **32 GB desktop streaming.** Circular-masked FP16 caches shrink the 93.4k ribosome Fourier stack from `45.5 GiB` to `16.5 GiB`. Meanwhile, `InVRAMAccumulator` holds FP64 `G_num` and `G_den` arrays on the GPU across all batches, cutting out ~96 GiB/iteration of PCIe round-trips.
- **133 point-group symmetry settings & drop-in `RELION 4 / 5` CLI.** Covers $C_n, D_n, T, O, I$ symmetry axis detection from `C1` half-maps, asymmetric-unit search wedges, exact zero-interpolation cubic 3D folding, and `triton-cryoem-relion` (`External` tab or `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE`).

For release-by-release milestones and planned `v0.2.x` / `v0.3.0` priorities (NVIDIA dispatch calibration, raw movie motion alignment + dose weighting, fast `Class2D`/`Class3D` particle cleaning, and `AFIS` optics-group beam-tilt `CtfRefine`), see [`docs/ROADMAP.md`](docs/ROADMAP.md).

---

<!-- BEGIN_V020_TRIAD -->

## Experimental Cryo-EM Benchmarks (80S Ribosome & Class A GPCR)

![Figure 4 — EMPIAR-10028 80S Ribosome Local Refine3D (3.125 Å) & 6-Stage Blind Convergence (3.260 Å)](figures/v020/fig_v020_ribosome_10028_closed_loop.png)
<p align="center"><sub><em>Figure 4 — EMPIAR-10028 80S Ribosome Local Refine3D (3.125 Å) & 6-Stage Blind Convergence (3.260 Å)</em></sub></p>

![Figure 5 — EMPIAR-10786 Class A GPCR Membrane Complex Reconstruction (3.712 Å) & Micelle Suppression](figures/v020/fig_v020_gpcr_10786_membrane.png)
<p align="center"><sub><em>Figure 5 — EMPIAR-10786 Class A GPCR Membrane Complex Reconstruction (3.712 Å) & Micelle Suppression</em></sub></p>

All resolutions below report Gold-Standard half-map $\mathrm{FSC}_{0.143}$ with high-resolution phase-randomization mask correction (Chen et al., 2013 / RELION `PostProcess` standard):

| Dataset | Macromolecular Target | Symmetry | Particles | Gold-Standard $\mathrm{FSC}_{0.143}$ | Reconstruction Protocol |
|---|---|---|---:|---:|---|
| **EMPIAR-10028** | *P. falciparum* 80S ribosome (3.2 MDa) | `C1` | 93,396 | **3.125 Å** | Local Refine3D (0.32° Bayesian weighting + CtfRefine) |
| **EMPIAR-10786** | Class A GPCR NK1R–miniGs/q70 (~135 kDa, LMNG/GDN/CHS micelle) | `C1` | 24,000 | **3.712 Å** | Native 320³ 3D reconstruction |

- **Two complementary 80S ribosome protocols:** Local `Refine3D` + per-particle `CtfRefine` from consensus poses (Part A) reaches **`3.125 Å`** (`3.139 Å` at 1.5× `540³` oversampling), while 6-stage blind multi-scale refinement from **`12.00°` initial angular perturbation** (Part B, `128³ → 192³ → 360³`, Top-8 Bayesian orientation weighting across independent half-sets) converges to **`0.58°` median angular error** and **`3.260 Å`**.

### E + M GPU Runtime & End-to-End Wall-Clock

| Benchmark Workload | E-step GPU | M-step GPU | E + M GPU Total | End-to-End Wall-Clock | I/O Path |
|---|---:|---:|---:|---:|---|
| EMPIAR-10028 Part A: local Refine3D + CtfRefine (1 iter) | 90.632 s | 20.525 s | **111.157 s** | **147.285 s** | Local SSD compact cache (both half-sets) |
| EMPIAR-10028 Part B: 6-stage blind closed-loop Refine3D | 1,391.621 s | 320.752 s | **1,712.373 s** | **2,267.312 s** | Local SSD compact cache (6 stages) |
| EMPIAR-10786 GPCR: streaming 3D reconstruction | 0.000 s | 8.839 s | **8.839 s** | **570.231 s** | Remote EBI HTTP Range stream (no local stack) |

| 80S Blind Refine3D Stage | E-step GPU | M-step GPU | E + M GPU | Disk + H2D I/O | Stage Loop Wall |
|---|---:|---:|---:|---:|---:|
| S1 (`D=128`) | 15.958 s | 7.500 s | 23.458 s | 3.119 s | 30.244 s |
| S2 (`D=192`) | 25.244 s | 13.723 s | 38.967 s | 4.368 s | 46.243 s |
| S3 (`D=192`) | 305.042 s | 68.384 s | 373.426 s | 15.048 s | 493.063 s |
| S4 (`D=360`) | 305.118 s | 87.994 s | 393.112 s | 25.976 s | 528.748 s |
| S5 (`D=360`) | 365.801 s | 73.756 s | 439.557 s | 32.651 s | 579.630 s |
| S6 (`D=360`) | 374.458 s | 69.395 s | 443.853 s | 37.599 s | 589.384 s |

*Timing notes: Including initial seed reconstruction, all 6 blind ribosome stages total **1,715.321 s** GPU compute (**2,275.868 s** inside worker loops; subprocess isolation overhead is logged in the report JSON). The GPCR map streams raw byte ranges directly from EBI over HTTP (`8.839 s` GPU backprojection inside `570.231 s` network + CPU 2D FFT wall-clock, plus `20.267 s` for a 2,048-particle 3-arm blind micelle-suppression ablation).*

<!-- END_V020_TRIAD -->

---

## 🔌 Plug-and-Play `RELION 4 / 5` Integration (`triton-cryoem-relion`)

[![RELION External Job](https://img.shields.io/badge/RELION_GUI-External_Job_Tab-004B87?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![External Reconstruct Hook](https://img.shields.io/badge/Refine3D_%2F_Class3D-EXTERNAL__RECONSTRUCT_Hook-2A7B76?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![AMD & NVIDIA Ready](https://img.shields.io/badge/Hardware-NVIDIA_CUDA_%7C_AMD_ROCm-C78A49?style=for-the-badge)](triton_cryoem/relion_bridge.py)

> [!IMPORTANT]
> **Already running your project in RELION? You do not need to change your upstream CTF, picking, or `.star` workflow.**
> After `pip install -e .`, `triton-cryoem-relion` speaks native RELION 3.1 / 4 / 5 Euler angles, pixel/Ångström origins, optics groups, and output node markers (`RELION_OUTPUT_NODES.star` + job exit markers) — letting you run **AMD ROCm or NVIDIA CUDA GPUs** directly inside a standard RELION project directory:

```bash
# Mode A — RELION GUI "External" Tab (or standalone CLI): fast 3D reconstruction from particles.star
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job002/ --mode reconstruct --sym C1 --device cuda \
  --batch_size 64 --oversample 1.5

# Mode B — Local Refine3D (0.32° Bayesian orientation weights) + 1D Per-Particle CtfRefine
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --in_3dref initial_reference.mrc --o External/job003/ \
  --mode refine --sym C1 --iterations 1 --defocus_polish 1 --device cuda

# Mode C — Transparently hook into native RELION Refine3D / Class3D (--external_reconstruct)
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
```

---

## Core GPU Operator Architecture

![Figure 6 — Conventional 4D Slice Materialization & Atomic Scatter vs. TritonCryoEM Fused E-Step & Lock-Free CSR Gather](figures/fig_workflow_comparison.png)
<p align="center"><sub><em>Figure 6 — Algorithm comparison: conventional unfused 4D slice materialization and DC-core atomicAdd serialization vs. TritonCryoEM register-fused E-step and lock-free plane-to-brick CSR gather M-step.</em></sub></p>

Why do modular PyTorch cryo-EM pipelines (`PyTorch` + precompiled `C++/CUDA` slice projectors) bog down during expectation-maximization? Two places hurt most. First, scoring $N$ particles against $M$ orientations writes a huge `[N, M, D, D//2+1]` 4D slice tensor to off-chip VRAM. Second, every 2D central slice crosses the DC origin (`k = 0`), so scatter-based 3D backprojection stalls on colliding `atomicAdd` writes.

- **Fused E-step (`triton_estep_pose_search`).** Walks 2D slices along a Morton Z-order curve so the 3D reference stays hot in L2 / Infinity Cache. Shift phases, astigmatic CTF modulation, and $L_2$ contraction all finish inside registers; only `[N, M]` scores touch DRAM. At $D=320$ ($N=1,024, M=64$), working VRAM falls from **`25.16 GiB` to `486 MiB` (`-98.1%`)** — **`34.8×–40.1×` faster** than chunked `torch-projectors` on Tesla T4.
- **Lock-free CSR gather M-step (`triton_mstep_backproject_v2`).** Splits the 3D half-volume into $4^3$ voxel bricks. A compact plane-to-brick CSR table lets each 64-thread workgroup sum its own brick in registers with zero interior atomics: **`10.1×–10.5×` faster** than atomic scatter on RX 9070 XT and **`2.43×–3.30×` faster** than CUDA C++ `torch-projectors` on Tesla T4 ($D=192\dots 320$).
- **Exact discrete adjointness.** Forward projection and backprojection match in real inner product to $\varepsilon_{\text{pair}} < 10^{-7}$ (FP32) on every tested AMD and NVIDIA card. Optional 2D shifts and $4^3$ Catmull–Rom cubic kernels compile away cleanly (`tl.constexpr`) when turned off.

---

## Cross-Vendor 8-GPU Benchmark Matrix ($N = 1,024$ Particles, $M = 64$ Candidate Poses)

Evaluated from the exact same Python kernel source under the SHA-256 locked referee ([`cryo_bench_harness.py`](cryo_bench_harness.py)) across 8 GPUs (9 systems, 2018–2026) spanning AMD `Vega 20`, `RDNA 3`, `RDNA 4` and NVIDIA `Turing`, `Ada`, `Blackwell`:

| Box $D$ (`3D Half-Vol`) | **Tesla T4 (`C++ Base`)** | **Tesla T4 (`Triton V2`)** | RX 9070 XT (`64MB` IC) | RTX 4090 (`72MB` L2) | RTX 5090 (`96MB` L2) `cu128` \| `cu132` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RTX 4060 Ti (`32MB` L2) | Instinct MI50 (`gfx906` HBM2) | Radeon 780M (`gfx1103` iGPU) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `34.13 / 4.16` | `0.89 / 8.01` | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` | `0.56 / 8.58` [`1.42`] | `0.44 / 3.98` | `0.67 / 4.47` | `1.69 / 14.82` |
| **128** (`8.12 MiB`) | `122.8 / 24.8` | `3.06 / 22.1` | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` | `1.73 / 21.40` [`4.55`] | `1.62 / 13.21` | `1.94 / 10.27` | `6.30 / 46.92` |
| **192** (`27.28 MiB`) | `292.2 / 89.5` | `8.00 / 36.8` | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** | `4.31 / 21.79` [`10.07`] | `3.69 / 30.56` | `4.28 / 21.92` | `14.87 / 105.97` |
| **256** (`64.50 MiB`) | `576.2 / 154.7` | `15.4 / 63.1` | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** | `7.48 / 30.81` [`19.93`] | `6.28 / 47.61` | `7.45 / 38.49` | `33.24 / 179.47` |
| **320** (`125.78 MiB`) | `897.5 / 327.8` | `25.8 / 99.5` | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** | `11.55 / 39.19` [`40.01`] | `9.87 / 69.91` | `11.84 / 57.27` | `42.30 / 295.05` |

*Cells report `E-step / M-step` latency in ms (`Tesla T4 C++ Base` = chunked PyTorch + `torch-projectors` CUDA C++ baseline on the same Tesla T4; raw logs in [`benchmarks/results/`](benchmarks/results/)). On **RTX 4090** and **RTX 5090 (`cu132`)**, V2 lock-free CSR gather outperforms V1 atomic scatter across all production box sizes $D \ge 192$ (`13.01 ms` combined $320^3$ E+M under CUDA Graph on RTX 5090). At $D=192$, the `$599` **RX 9070 XT** delivers `1.79×` higher throughput per `$1,000` GPU cost than RTX 4090, while even a **Radeon 780M laptop iGPU** (`< 2 GiB` shared RAM) outpaces the Tesla T4 C++ baseline by `3.16×–3.63×`.*

![Figure 7 — Cross-Vendor Bridge & Roofline](figures/fig2_cross_vendor_bridge_and_roofline.png)
<p align="center"><sub><em>Figure 7 — Cross-vendor GPU throughput bridge, memory-bandwidth scaling, and throughput per \$1,000 hardware cost.</em></sub></p>

![Figure 8 — Infinity Cache Phase Transition & Working VRAM Compression](figures/fig3_infinity_cache_phase_transition.png)
<p align="center"><sub><em>Figure 8 — Last-level cache capacity scaling across 5 cache tiers and 98.1% E-step working VRAM compression.</em></sub></p>

---

## Large Extraction Boxes ($D \to 1024^3$) & Fourier Oversampling on 16 GB Consumer GPUs

At high defocus, **CTF signal delocalization** shifts high-resolution interference fringes radially outward by $> 120\text{–}240\text{ Å}$, requiring wide particle extraction boxes ($512^2\text{–}1024^2$) or $1.5\times / 2.0\times$ Fourier padding (`RELION pad=2`) to avoid clipping high-resolution signal. Because `TritonCryoEM` never allocates 4D slice buffers, a **16 GB consumer RX 9070 XT runs boxes up to $D = 1024^3$ directly**:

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

[![Download 1-Click Benchmark Kit](https://img.shields.io/badge/%E2%AC%87%EF%B8%8F_Download_1--Click_Kit-Friend__Bench__v0.1.2.zip-004B87?style=for-the-badge)](friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.2.zip)
[![Submit GPU Score to Leaderboard](https://img.shields.io/badge/%F0%9F%8F%86_Submit_Your_GPU_Score-GitHub_Issue-2A7B76?style=for-the-badge)](../../issues/new?template=gpu_benchmark_submission.yml)
[![View Current Multi-GPU Matrix](https://img.shields.io/badge/%F0%9F%93%8A_Current_Leaderboard-8_GPUs_%2F_9_Systems-C78A49?style=for-the-badge)](benchmarks/MULTI_GPU_MATRIX.md)

> [!TIP]
> **From thin-and-light laptop iGPUs and retired compute cards to desktop gaming rigs — see how fast your GPU reconstructs cryo-EM maps!**
> We are building an open hardware leaderboard comparing how L2 / Infinity Cache size and memory bandwidth drive 3D Fourier cryo-EM operators across generations. **No Visual Studio, no CUDA Toolkit, and zero changes to your system Python:**
>
> 1. **Unzip & Click:** Extract [`TritonCryoEM_Friend_Bench_v0.1.2.zip`](friend_benchmark_kit/TritonCryoEM_Friend_Bench_v0.1.2.zip) and double-click **`一键测试显卡性能_Windows.bat`** on Windows (or run `bash run_friend_benchmark.sh` on Linux / WSL2).
> 2. **3-Minute Referee Run:** Benchmarks all five box sizes ($D = 64 \dots 320$) with strict FP32 adjoint verification and writes a ~40 KB result zip in `results_out/`.
> 3. **Join the Leaderboard:** Drag that `.zip` into a [**GPU Benchmark Submission Issue**](../../issues/new?template=gpu_benchmark_submission.yml) to add your card to the community matrix (especially keen on **RTX 4070 / 4080 SUPER, RTX 5070 / 5070 Ti / 5080, RX 7900 XTX, RX 9070**!).

### Developer Test Commands

```bash
# Run full unit & symmetry verification suite (228 tests + 3 subtests)
pytest tests/ -v

# Run 5-box operator benchmark from a cloned dev environment
bash benchmarks/run_portable_benchmark.sh

# Refresh README biological benchmark tables from saved JSON reports
python -B benchmarks/plotting/update_readme_v020.py --data-root /path/to/triton_cryoem_data
```

---

## Repository Structure

```text
triton-cryoem/
├── README.md / README_ZH.md             # Bilingual project overview & quickstart
├── pyproject.toml                       # Pure-Python package & CLI config (v0.2.0)
├── paper/
│   └── TritonCryoEM_bioRxiv_Preprint.pdf # Preprint manuscript (bioRxiv MS# 2026/773382, CC BY-NC-ND 4.0)
├── triton_cryoem/                       # Importable Python package (`import triton_cryoem`)
│   ├── kernels.py                       # Core Triton E-step, M-step, oversampled & 3D Wiener operators
│   ├── refinement_v2.py                 # Multi-scale Refine3D, Bayesian weighting, CtfRefine & In-VRAM FP64
│   ├── symmetry.py                      # 133 point-group settings, axis detection & cubic folding
│   ├── math_tools.py                    # Detergent micelle suppression, radial whitening & compact caches
│   ├── math_tools_nextgen.py            # CPU reference operators for v0.3.0 Ewald & conformational kernels
│   └── relion_bridge.py                 # Drop-in RELION 4/5 STAR parser & external reconstruct CLI
├── docs/                                # Roadmaps, technical reports & formal Lean 4 proofs
│   ├── ROADMAP.md / ROADMAP_ZH.md       # Release-by-release milestones & v0.2.x / v0.3.0 plan
│   ├── BENCHMARK_REPORT.md / _ZH.md     # Full Roofline, ISA & operator technical reports
│   └── formal_proofs/TritonCryoEM.lean  # Lean 4 proofs for lattice symmetry & annular projection
├── figures/                             # Unified 300-DPI figures (PNG + vector PDF)
│   ├── fig1..fig4 & fig_workflow_*      # Core operator schematics, Roofline & full-stack 80S overview
│   └── v020/                            # v0.2.0 refinement schematic, 80S closed-loop & GPCR figures
├── benchmarks/                          # Categorized hardware & cryo-EM benchmark suite
│   ├── cryoem/                          # Real biological pipelines (EMPIAR-10028 80S & EMPIAR-10786 GPCR)
│   ├── plotting/                        # Figure renderers & README JSON sync utilities
│   ├── results/ & hw_telemetry/         # Verified 8-GPU / 9-system JSON logs & ISA register telemetry
│   └── run_portable_benchmark.sh        # 1-command 5-box cross-vendor operator benchmark
├── friend_benchmark_kit/                # 1-click Windows/Linux community GPU benchmark kit
├── tests/                               # Pytest GPU, symmetry & numerical suite (228 tests + 3 subtests)
└── SPEC.md / cryo_bench_harness.py / triton_cryoem_kernels.py
                                         # Immutable SHA-256 locked referee & flat-kernel entrypoint
```

---

## License, Citation & Data Acknowledgments

- **License & Archival DOI:** Source code is released under the [MIT License](LICENSE) (`v0.2.0`; Zenodo Concept DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950), [`CITATION.cff`](CITATION.cff)). The accompanying preprint manuscript ([`paper/TritonCryoEM_bioRxiv_Preprint.pdf`](paper/TritonCryoEM_bioRxiv_Preprint.pdf), covering the `v0.1.2` cross-vendor operator baseline; submitted to bioRxiv under `BIORXIV/2026/773382`, currently undergoing initial screening and not yet peer-reviewed) is © 2026 Gongyu Liu & Ziyang Zhang under **CC BY-NC-ND 4.0**.
- **Public Cryo-EM Datasets:** **EMPIAR-10028** (*P. falciparum* 80S ribosome, Wong et al., *eLife* 2014; **EMD-2660** / **PDB 3J79, 3J7A**) and **EMPIAR-10786** (human NK1R–miniGs/q70 Class A GPCR, Harris et al., *Nat. Chem. Biol.* 2022; **EMD-24572** / **PDB 7RMI**).
- **Baseline Reference:** Cross-vendor C++/CUDA comparisons use [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors) (`v0.13.1`, Tegunov et al.).
