# TritonCryoEM (`v0.2.3`) — Full Benchmarks, Large-Box Scaling & Python API Reference

**[Back to README](../README.md) | [中文完整基准与 API 文档](V023_BENCHMARKS_AND_API_ZH.md) | [Roofline & Microarchitecture Report](BENCHMARK_REPORT.md)**

This reference preserves the detailed `v0.2.0`–`v0.2.3` biological benchmarks, wwPDB OneDep validation summary, 8-GPU operator matrix, $D \to 1024^3$ large-box & gridding scaling tables, platform-specific installation matrix, and full `triton_estep_pose_search` / `triton_mstep_backproject` Python API examples moved out of the root `README.md`.

---

## Pipeline Terminology

The driver uses its own stage names. The table maps them to the closest RELION jobs; the exact definitions are in [§1.1–1.2 of the operator document](V023_ACTIVE_OPERATORS.md).

| TritonCryoEM stage | What it does | Closest RELION job |
|---|---|---|
| Stage 0 | Reference-free 2D classification per half-set and per-particle centring | `Class2D` |
| Phase 1 | Low-resolution initial model from white noise, shared by both half-sets | `InitialModel` (3D initial model) |
| Phase 2 | Independent half-set global orientation search (Polar-Ring scorer) | `Refine3D`, early global iterations |
| Phase 3 | Local orientation refinement `128³ → 192³ → 320³/360³`, optional Rank-5 micelle deflation $\Pi_n$, and 1D per-particle defocus refinement | `Refine3D` local iterations + `CtfRefine` |
| PostProcess | Soft mask, phase-randomization-corrected FSC, B-factor sharpening | `PostProcess` |

---

## Limitations

- **All `v0.2.3` timings measure single-class ($K=1$) reconstruction from pre-curated stacks and exclude `Class3D` and multi-body refinement.** Figures 1–3 start from deposited pre-selected particle stacks and do not include raw-micrograph motion correction, particle picking, CTF estimation, multi-class `Class3D` / heterogeneous curation, or multi-body/focused domain refinement. In real-world structure determination—especially for flexible complexes such as Class A GPCRs with hinge motion between the transmembrane core and G-protein heterotrimer—`Class3D` curation and multi-body refinement represent a substantial fraction of total wall-clock time; our timings are therefore not directly comparable to full raw-to-map workflows that include those steps.
- **Without blind `Class3D` or per-particle outlier down-weighting, narrow fine cones re-admit outlier noise.** In the single-class ($K=1$) EMPIAR-10786 blind run, ~17% misaligned or conformationally heterogeneous particles have their high-frequency noise averaged down during intermediate wide-cone soft-marginalized stages (e.g., `192³` `local_2`), which can transiently yield a slightly higher nominal FSC than later fine cones (`0.8°`) where outlier noise re-enters coherently. For fair, lock-in-free reporting, we strictly lock and report only the final `polished` full-box half-maps (`3.584 Å`), never cherry-picking intermediate coarse stages.
- **Stage 0 on raw, uncentred small proteins is unsolved.** The 52 kDa result in Figure 2 starts from particles re-centred with the deposited origins, adds synthetic jitter, and skips Stage 0. On raw low-SNR ~50 kDa stacks, Stage 0 can lock onto wide offsets or lose classes in late epochs. The candidate preprocessing design is described under `v0.2.3` below and remains experimental (`triton_cryoem/legacy/`).
- **Multi-GPU speed-ups have not been measured.** The 2D sharding code passes 49 `Gloo` and GPU tests, but all timings were taken on single-GPU hosts.
- **No head-to-head comparison with RELION 5 yet.** Operator speed-ups below are against chunked PyTorch + `torch-projectors` and against our own `hipBLASLt` implementation, not against compiled RELION 5 HIP/CUDA.
- **Phase 2 of the Figure 2 pipeline is architecture-specific.** Its WMMA operators require `gfx1201` (RDNA 4); other GPUs cannot yet run that tutorial end to end.
- **Map-to-model validation is rigid-body only.** The deposited models are fitted after handedness correction (when needed) without moving atoms (map-to-model FSC<sub>0.5</sub>: 3.692 Å for 80S, 2.930 Å for streptavidin, 4.24 Å for NK1R–miniGs/q70).
- **Single runs.** Each wall-clock number comes from one run on one machine; run-to-run variance has not been characterized.

---

## Release Notes

Full release history is in [docs/ROADMAP.md](ROADMAP.md); post-`v0.2.3` merged patches (`PR #1`–`#11`) are summarized in [docs/PATCHES_V02X.md](PATCHES_V02X.md).

### `v0.2.3` — Factorized Stage 0–Phase 3 operator suite

- **Zero-prior blind 80S reconstruction (EMPIAR-10028, 93,396 particles, C1, Figure 1).** Starting from white noise and unaligned compact spectra (`prior_pose = False`, `prior_translation = False`, `external_reference = False`) on a single RX 9070 XT (16 GB, `PyTorch 2.9.1+rocm7.13.0`), the pipeline Stage 0 → Phase 1 → Phase 2 → Phase 3 (`128³ → 192³ → 360³`) → 1D `CtfRefine` → PostProcess finishes in 2,873.5 s (47 min 53 s) with 4.08 GiB peak allocated VRAM. It reaches 3.119 Å ($\mathrm{FSC}_{\mathrm{true},0.143}$; 3.649 Å unmasked; $B = -119.4\text{ Å}^2$). Rigidly fitted to deposited `3J79 + 3J7A` (193,380 heavy atoms, none moved), the map-to-model FSC<sub>0.5</sub> is 3.692 Å (CC<sub>mask</sub> = 0.6625) and the median local CC is 0.768 across 774 aromatic residues. Stage 0 (`2D Class`) takes 1,301.5 s (45.3% of wall-clock) and is the main runtime target for the next release.
- **Small protein with synthetic 4 px jitter (EMPIAR-10335, 52 kDa streptavidin, 11,402 particles, D2, Figure 2).** On the deposited stack, re-centred with the deposited origins and then shifted by 3.5–4.5 px in random directions (shifts not given to the fitting), Phase 1 (108.5 s) → Phase 2 (242.9 s) → Phase 3 (97.2 s) take 448.7 s (7 min 29 s). Resolution is 2.64 Å (128-replicate robust $\mathrm{FSC}_{\mathrm{true},0.143}$ at native `128³`; 2.59 Å single-mask, MC95 2.585–2.641 Å) and 2.65 Å at `1.5×` `192³ → 128³` (MC95 2.647–2.651 Å). Rigid fitting to PDB `6J6K` gives `CC_mask = 0.807` and a median local CC of 0.847 across all 56 aromatic residues (ring mean 9.95σ); map-to-model FSC<sub>0.5</sub> is 2.930 Å.
- **Zero-prior blind Class A GPCR membrane complex (EMPIAR-10786, NK1R–miniGs/q70–Gβγ–Nb35, 59,926 particles, C1, Figure 3).** On unaligned full-stack spectra inside an `LMNG/GDN/CHS` detergent micelle, the pipeline runs Stage 0 → Phase 1 (`C1` white noise) → Phase 2 (`r_recon > r_align` + per-half independent soft masks) → Phase 3 (`128³ → 192³ → 320³` with GPU Rank-5 annular micelle deflation $\Pi_n$, per-half independent soft masks, and 1D gold-standard `FSC_true(r)` Wiener filtering) → 1D `CtfRefine` → PostProcess in 2,072.9 s pure compute (34 min 33 s; 35 min 01 s including 28.1 s Stage 0 + Phase 1 hand-over) with 3.77 GiB peak allocated VRAM. The locked final `320³` half-maps reach **3.584 Å** ($\mathrm{FSC}_{\mathrm{true},0.143}$; 4.163 Å unmasked; $B = -67.6\text{ Å}^2$), within 0.18 Å of the 3.401 Å single-pass Oracle ceiling under the same mask. It matches `EMD-24572` with the same hand (`CC_mask = 0.848`, cross-FSC<sub>0.5</sub> = 3.56 Å); rigid fitting to `PDB 7RMI` (7,205 heavy atoms, 0 moved) yields `CC_mask = 0.624`, map-to-model FSC<sub>0.5</sub> = 4.24 Å (98.0% heavy atoms in positive density; Switch II / α2 `Trp234 / Phe238 / Phe246` local CC 0.76–0.80).
- **Exact-adjoint differentiable PyTorch operators (`triton_cryoem/autograd.py`, Figure 7 & Table 7 in preprint).** Exposes `project_3d_to_2d`, `backproject_2d_to_3d` (CSR FP32, Op-8 FP64, and $1\times$ Catmull–Rom tricubic), `symmetrize_cubic` ($D_2, O$), and Friedel-real rank-5 annular micelle deflation (`micelle_deflate_residual`, $\Pi_n$) with exact Euclidean $\leftrightarrow$ Parseval ($m_c \in \{1, 2\}$) gradient conversion and $k_x=0$ boundary symmetrization. Verified on NVIDIA RTX 4090 (CUDA 13.2): $\varepsilon_{\mathrm{pair}} = 1.28\text{--}8.25 \times 10^{-9}$, full `complex128` `gradcheck` PASS, multi-round steady-state forward+backward latency `4.27 / 5.69 / 14.61 ms` (`195–272 MiB` peak VRAM, round drift $\le 0.52\%$ at $D=128, N=512$; one-time cold JIT reported separately), missing-cone L-BFGS+Huber-TV restoration (`CC: 0.9087 → 0.9698` vs. `0.9484` with 24-eval stall under $k_x=0$ omission), and $\Pi_n$-deflated 3DVA (`|r|: 0.4065 → 1.0000`, mode `CC: 0.1972 → 0.9992` in `1.55 s`).
- **Standardized AI-agent interface (`triton-cryoem-agent`, `AGENTS.md`, `agent_kit/`, `skills/`, Figure 8 & Table 8 in preprint) & release audit gates.** Provides deterministic JSON-schema endpoints for STAR half-set leak auditing, micelle diagnostics, gold-standard FSC/symmetry screening, Guinier sharpening, hardware probing, and verified differentiable primitive discovery. Across four open-weight models over $K=3$ independent replicates on `CryoAgentBench-8` (DeepSeek V4.1 Flash, DeepSeek V4 Pro, GLM-5.3 Flash, GLM-5.3 Flagship; 96 paired runs/side, 0 truncations), the standardized interface raises `pass@1` `2.88×` (`25.0% → 71.9% ± 3.1%`, exact McNemar $p = 2.1 \times 10^{-10}$; `95.0%` on the 5 operational tasks; DeepSeek V4 Pro `87.5% ± 0.0%` with `T1–T7` `3/3`), cuts output/reasoning tokens `2.13×–2.18×` (`181.7k → 85.4k`), lowers estimated USD cost by `55.3%` (`$0.516 → $0.230` at `6.70 CNY/USD`, `12.8×` tighter SD), and speeds up total wall time `1.68×`. Added `benchmark_operator_steady_state` (separating cold JIT from multi-round steady-state timings) and automated release-sync auditing (`benchmarks/scripts/audit_release_versions.py`, [docs/RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md)).
- **Stage 0 for small proteins (open).** We have designed a three-stage cross-protein preprocessing scheme: blind 2D selection → `C1` noise-initialized preliminary 3D using a 25-local + 24-global hybrid quadrature → fixed-projection re-search of the full stack, with integer detector coordinates to remove `D=96` single-precision grid drift. Its modules are kept in `triton_cryoem/legacy/` until they are validated on more than one protein.
- **Documentation.** [Mathematical Implementation of the Active Operators](V023_ACTIVE_OPERATORS.md) covers eight operations, their equations, code entry points and benchmarks; see also the [notation index](V023_OPERATOR_NOTATION.md).

### `v0.2.1` — Zero-prior `Ab-Initio`, Polar-Ring 1D FFT and 2D multi-GPU operators

![Figure 4 — TritonCryoEM v0.2.1 Zero-Prior Ab-Initio 80S Reconstruction & Native 2D Multi-GPU Sharding](../figures/v020/fig_v021_abinitio_and_multigpu.png)
<p align="center"><sub><em>Figure 4 — TritonCryoEM v0.2.1: zero-prior ab-initio 80S ribosome reconstruction from white noise on a single RX 9070 XT (4,096 particles, 3.05° median pose error, 0.44 GiB peak VRAM) and 2D (Particle × Pose) multi-GPU sharding.</em></sub></p>

![Figure 5 — SO(3)/SO(2) Polar-Ring 1D FFT & Flash-Decoding WMMA Scorer on 39.8 kDa PKA (PDB 1ATP)](../figures/v020/fig_polar_ring_scaling_and_kl.png)
<p align="center"><sub><em>Figure 5 — SO(3)/SO(2) Polar-Ring 1D FFT and two-level Flash-Decoding WMMA scorer on 39.8 kDa PKA (PDB 1ATP, D=256, 2.51 Å): asymptotic pure-scoring time 26.3× lower than our equal-accuracy hipBLASLt Cartesian GEMM implementation, and a 0.914 GB resident template bank at V=16,384.</em></sub></p>

- **`--mode abinitio`:** builds an 80S initial volume from white noise (`64³ → 128³` Fourier SGD, 19.26 min, 0.44 GiB VRAM on RX 9070 XT) with a 3.05° median pose error on 4,096 EMPIAR-10028 particles (89.1%–92.0% below 12°).
- **`PolarRingScorer` and Dual Brick-CSR builder (`polar_ring_fft.py`, `polar_template_builder.py`):** factors out $\alpha \in SO(2)$ while keeping the full `0..2L` astigmatic CTF harmonics. Across 8 `(N, V)` points (`N ∈ {256, 1000} × V ∈ {256, 1024, 4096, 16384}`, $Q=3$, PDB 1ATP), pure scoring costs 52.3 ns per (particle · view) (14.68 GPose·ptcl/s, $R^2 = 0.997$). The baseline is our own equal-accuracy `hipBLASLt` Cartesian implementation (`A=128 FP16`, 1,377.3 ns), which is 26.3× slower asymptotically. At $V = 16,384$ the resident bank takes 0.914 GB (FP16), compared with 153.6–307.2 GB for an unchunked Cartesian bank. The adjoint Dual Brick-CSR builder (no VGPR spills) builds all 16,384 views in 0.557 s (`cubic`, 401 ms core) or 0.329 s (`linear`, 160 ms core), down from 2.71 s.
- **`triton_cryoem.distributed`:** 2D `(Particle × Pose)` sharding plus `ActiveFourierSphere` and `PeriodicSphereMStepReducer`. 49 `Gloo` and GPU tests pass; multi-card speed-ups are unmeasured on our single-GPU host. A heterogeneous-pool design is in [`docs/ASYNC_HETEROGENEOUS_ARCHITECTURE.md`](ASYNC_HETEROGENEOUS_ARCHITECTURE.md).

### `v0.2.0` — Local `Refine3D`, `CtfRefine`, micelle suppression and 32 GB streaming

![Figure 6 — TritonCryoEM v0.2.0 Cryo-EM Refinement & Membrane Workflow](../figures/v020/fig_v020_refinement_workflow.png)
<p align="center"><sub><em>Figure 6 — TritonCryoEM v0.2.0 workflow: multi-scale local Refine3D and per-particle CtfRefine, detergent-micelle suppression for membrane proteins, in-VRAM FP64 streaming on a 32 GB-RAM desktop, and RELION 4/5 integration.</em></sub></p>

- On a `16 GB RX 9070 XT + 32 GB DDR4` desktop, local search with `0.32°` Bayesian `Top-K` weights plus 1D defocus refinement reaches 3.125 Å half-map $\mathrm{FSC}_{0.143}$ on EMPIAR-10028 from deposited consensus poses, and 3.260 Å (0.58° median pose agreement) from poses perturbed by 12.0° and 3.5 px (`128³ → 192³ → 360³`).
- Annular micelle subtraction plus whitening to ~4.5 Å reaches 3.712 Å on NK1R–miniGs/q70 (EMPIAR-10786).
- Circular FP16 caches (45.5 → 16.5 GiB) and in-VRAM FP64 accumulation (saving ~96 GiB of PCIe traffic per iteration) feed directly into RELION 4/5.

---

<!-- BEGIN_V020_TRIAD -->

## Experimental Cryo-EM Benchmarks (80S Ribosome, 52 kDa Streptavidin & Class A GPCR)

![Figure 7 — EMPIAR-10028 80S Ribosome Consensus-Init Local Refine3D (3.125 Å) & 12° Perturbation Recovery (3.260 Å)](../figures/v020/fig_v020_ribosome_10028_closed_loop.png)
<p align="center"><sub><em>Figure 7 — EMPIAR-10028 80S Ribosome: local Refine3D from deposited consensus poses (3.125 Å) and 6-stage recovery from 12.0° / 3.5 px perturbed consensus poses (3.260 Å).</em></sub></p>

![Figure 8 — EMPIAR-10786 Class A GPCR Membrane Complex Reconstruction (3.712 Å) & Micelle Suppression](../figures/v020/fig_v020_gpcr_10786_membrane.png)
<p align="center"><sub><em>Figure 8 — EMPIAR-10786 Class A GPCR Membrane Complex Reconstruction (3.712 Å) & Micelle Suppression.</em></sub></p>

All resolutions below are gold-standard half-map $\mathrm{FSC}_{0.143}$ with high-resolution phase-randomization mask correction (Chen et al., 2013; RELION `PostProcess` convention):

| Dataset | Macromolecular Target | Symmetry | Particles | Half-map $\mathrm{FSC}_{0.143}$ | Starting Poses & Protocol |
|---|---|---|---:|---:|---|
| **EMPIAR-10028 (`v0.2.3`)** | *P. falciparum* 80S ribosome (3.2 MDa) | `C1` | 93,396 | **3.12 Å** (`3.119 Å`) | Zero-prior white noise + unaligned spectra → full pipeline (47 min 53 s, 1× RX 9070 XT); rigid `3J79+3J7A` fit, map-to-model FSC<sub>0.5</sub> 3.69 Å |
| **EMPIAR-10335 (`v0.2.3`)** | Streptavidin tetramer (52 kDa) | `D2` | 11,402 | **2.64 Å / 2.65 Å** | Deposited stack re-centred with deposited origins + synthetic 3.5–4.5 px jitter → P1 (`Q49` + auto `D2`) → P2 (`S²`) → P3 (`1.5×`); 7 min 29 s; rigid `6J6K` `CC_mask = 0.807`, map-to-model FSC<sub>0.5</sub> 2.93 Å |
| **EMPIAR-10786 (`v0.2.3`)** | Class A GPCR NK1R–miniGs/q70 (~135 kDa, LMNG/GDN/CHS micelle) | `C1` | 59,926 | **3.58 Å** (`3.584 Å`) | Zero-prior white noise + unaligned spectra → full blind pipeline (Rank-5 $\Pi_n$ + per-half masks + 1D Wiener; 34 min 33 s compute / 35 min 01 s w/ hand-over, 3.77 GiB); `EMD-24572` `CC_mask = 0.848`, rigid `7RMI` map-to-model FSC<sub>0.5</sub> 4.24 Å |
| **EMPIAR-10028 (`v0.2.0`)** | *P. falciparum* 80S ribosome (3.2 MDa) | `C1` | 93,396 | **3.125 Å** | Deposited consensus poses → local Refine3D (0.32° + CtfRefine) |
| **EMPIAR-10028 (`v0.2.0`)** | *P. falciparum* 80S ribosome (3.2 MDa) | `C1` | 93,396 | **3.260 Å** | Consensus poses + 12.0° / 3.5 px perturbation → 6-stage Refine3D |
| **EMPIAR-10786 (`v0.2.0`)** | Class A GPCR NK1R–miniGs/q70 (~135 kDa, LMNG/GDN/CHS micelle) | `C1` | 24,000 | **3.712 Å** | Deposited poses → native 320³ 3D reconstruction |

> [!NOTE]
> **Why the 80S numbers differ.** The rows above and Figure 9 below are different experiments on the same dataset. 3.12 Å is the zero-prior run (`v0.2.3`). 3.125 Å is local refinement from deposited poses at `1.0×` (`v0.2.0`), and 3.139 Å is the same refinement reconstructed at `1.5×` (`540³`); the deposited map and validation reports use the 3.139 Å map. 3.35 Å (Figure 9, half-map FSC<sub>0.143</sub> 3.351 Å after automatic masking and phase-randomization correction) is a single backprojection with the deposited consensus poses and shifts held fixed, without iterative pose or CTF refinement. Figure 9 uses 93,650 particles; later runs use a compact cache that keeps 93,396 (46,705 + 46,691). Both data-preparation scripts skip failed downloads, out-of-range slices and particles with non-finite values or |pixel| ≥ 10⁴, but no per-stack record of the two runs survives, so the source of the 254-particle difference cannot be determined.

- **Zero-prior `v0.2.3` 80S breakdown (47 min 53 s, 4.08 GiB peak VRAM, 1× RX 9070 XT):** Stage 0 (`2D Class`, half 1 + half 2) 1,301.5 s (45.3%) → Phase 1 (`C1` white noise, `D=128`) 277.6 s (9.7%) → Phase 2 (global Polar-Ring E+M) 448.8 s (15.6%) → Phase 3 (`local_1..6`, `128³ → 192³ → 360³`) 627.3 s (21.8%) → final polish + 1D `CtfRefine` + PostProcess 218.2 s (7.6%); total 2,873.5 s.
- **`v0.2.3` EMPIAR-10335 ablation (synthetic 4 px jitter, 7 min 29 s P1+P2+P3, 1× RX 9070 XT):** the factorized Q49 conditional E-step and automatic `D2` fundamental-domain switching cut Phase 1 from 330.9 s → 181.2 s → 108.5 s (1.96 GiB). The soft $S_{\mathrm{mean}}$ prior, `S²` fundamental domain, 4-quadrant/real-FFT scoring and 4-peak sharing cut Phase 2 from 565.9 s → 242.9 s (robust 2.70 Å). Phase 3 takes 97.2 s (1.13 GiB) and reaches 2.64 Å (native `128³`) and 2.65 Å (`1.5×`), the same as the zero-jitter control with known centres (P2 56.8 s, P3 102.4 s). The full diagnostic record is in [`docs/V023_ACTIVE_OPERATORS.md`](V023_ACTIVE_OPERATORS.md).
- **Zero-prior `v0.2.3` Class A GPCR breakdown (34 min 33 s pure compute / 35 min 01 s w/ hand-over, 3.77 GiB peak VRAM, 1× RX 9070 XT):** Stage 0 (`2D Class`, half 1 + half 2) 711.3 s (34.3%) → Phase 1 (`C1` white noise, `D=128`) 146.6 s (7.1%) → Phase 2 (global Polar-Ring `1024 → 8192`) 256.1 s (12.4%) → Phase 3 (`local_1..5`, `128³ → 192³ → 320³`, Rank-5 $\Pi_n$) 846.8 s (40.8%) → 1D `CtfRefine` + `polished` + PostProcess 112.1 s (5.4%); pure compute sum 2,072.9 s.
- **`v0.2.0` starting conditions:** Part A refines locally from deposited EMPIAR-10028 consensus poses (3.125 Å; 3.139 Å at $1.5\times$, `540³`). Part B first adds 12.00° and 3.5 px pose noise, then recovers 0.58° median agreement (3.260 Å) over 6 independent-half-set stages (`128³ → 192³ → 360³`).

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

### Deposited 3D Density Maps & wwPDB OneDep Validation ([`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511))

![Figure 9 — Full 93,650-Particle EMPIAR-10028 80S Ribosome Map, Atomic Fit & Guinier Sharpening](../figures/fig4_full94k_80S_atomic_fit_and_guinier.png)
<p align="center"><sub><em>Figure 9 — Full 93,650-particle single-pass 80S ribosome reconstruction with fixed deposited poses (3.35 Å; 21.62 s = separately timed E-step at M = 64, 0.85 s, plus M-step, 20.77 s; GPU time only, not wall-clock), rRNA / side-chain density fit, and automatic Guinier sharpening.</em></sub></p>

Maps, half-maps, masks, `Coot 1.3.3` protein-relaxed coordinates (rRNA and ions not moved; 0.19 Å median protein shift), and wwPDB OneDep validation PDFs (`3J79` 60S + `3J7A` 40S) are at [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511) ([Release 1 `25140512`](https://zenodo.org/records/25140512)):

| Map / Coordinate Combination | Full-80S `Phenix 2.2.1 CC_mask` | 60S / 40S Ramachandran Outliers | `Cβ` Deviations (`60S+40S`) | Note |
|---|---:|---:|---:|---|
| Deposited `3J79 + 3J7A` vs. `EMD-2660` (`3.20 Å`) | `0.6602` | `2.42% / 4.16%` | `92` | Published baseline |
| Deposited `3J79 + 3J7A` vs. **RX 9070 XT map** (`3.139 Å`, no atoms moved) | **`0.7051`** | `2.42% / 4.16%` | `92` | Same model, different map: the CC change comes from the map alone |
| `Coot 1.3.3` protein-relaxed `3J79 + 3J7A` vs. **RX 9070 XT map** | **`0.7127`** | **`1.96% / 3.39%`** | **`12`** | Clashscore with rRNA fixed: `+0.71 / +1.04` (~50th–68th PDB percentile) |

---

## RELION 3.1 / 4 / 5 Integration (`triton-cryoem-relion`)

[![RELION External Job](https://img.shields.io/badge/RELION_GUI-External_Job_Tab-004B87?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![External Reconstruct Hook](https://img.shields.io/badge/Refine3D_%2F_Class3D-EXTERNAL__RECONSTRUCT_Hook-2A7B76?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![AMD & NVIDIA Ready](https://img.shields.io/badge/Hardware-NVIDIA_CUDA_%7C_AMD_ROCm-C78A49?style=for-the-badge)](triton_cryoem/relion_bridge.py)

> [!IMPORTANT]
> **Already working in RELION?** Your existing particle picking, CTF estimation and `.star` folders stay as they are.
> After installation (`pip install -e .`), `triton-cryoem-relion` reads RELION 3.0 / 3.1 / 4 / 5 Euler angles, pixel or Ångström origins, optics groups, and zero-Zernike metadata, runs the full `v0.2.3` operator suite across AMD ROCm, NVIDIA CUDA, or CPU, and writes `RELION_OUTPUT_NODES.star` plus standard job exit markers. Full flag & GUI guide: [docs/RELION_BRIDGE.md](RELION_BRIDGE.md) ([中文指南](RELION_BRIDGE_ZH.md)).

All External job modes run from the RELION GUI (*External* tab, executable `triton-cryoem-relion`, supporting `--in_parts`, `--in_3dref`, `--in_mask`) or from the command line:

```bash
# Stage 0 — reference-free 2D classification & particle centering (Op-1 + Op-2)
triton-cryoem-relion --in_parts Extract/job001/particles.star \
  --o External/job002_class2d/ --mode class2d --class2d_box_size 128 \
  --class2d_classes 32 --iterations 10 --mass_kda 500 --devices auto

# Phase 1 — zero-prior initial 3D model from white noise (Op-3)
triton-cryoem-relion --in_parts External/job002_class2d/run_data.star \
  --o External/job003_abinitio/ --mode abinitio --sym C1 \
  --abinitio_coarse_method auto --devices auto

# Phase 2 — independent Gold-Standard global SO(3)/SO(2) Polar-Ring search (Op-6 + Op-8)
triton-cryoem-relion --in_parts External/job002_class2d/run_data.star \
  --in_3dref External/job003_abinitio/run_class001.mrc --o External/job004_global/ \
  --mode global --sym C1 --global_views 1024,2048,4096 --solvent_mask auto --devices auto

# Phase 3 — multi-scale local Refine3D (Bayesian Top-K soft M-step, whitening, paired cone & 1D CtfRefine,
#           optional Rank-5 annular micelle deflation --micelle on|auto, per-half mask + 1D Wiener & Chen 2013 FSC)
triton-cryoem-relion --in_parts External/job004_global/run_data.star \
  --in_3dref External/job004_global/run_class001.mrc --o External/job005_refine/ \
  --mode refine --sym C1 --iterations 1 --posterior_mode soft --whitening 1 \
  --defocus_polish 1 --micelle auto --solvent_mask auto --wiener_filter 1 --oversample 1.5 --devices auto

# End-to-end zero-prior blind pipeline (Stage 0 -> Phase 1 -> Phase 2 -> Phase 3 -> PostProcess)
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job006_blind/ --mode blind --sym C1 --micelle auto --defocus_polish 1 --devices auto

# Direct 3D reconstruction from existing poses (with cubic-lattice symmetry collapse & optional masked FSC)
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job007_rec/ --mode reconstruct --sym O --oversample 1.5 --solvent_mask auto --devices auto
```

Run `triton-cryoem-relion --help` (or `--version`) for all options, or see [docs/RELION_BRIDGE.md](RELION_BRIDGE.md) for RELION GUI parameter tables and membrane-protein recipes.

**Official `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` hook — replace the reconstruction step inside RELION `Refine3D` / `Class3D`.** RELION calls an external program for each half-map reconstruction when `--external_reconstruct` is set:

```bash
# 1. Point RELION at the bridge before launching the RELION GUI or relion_refine
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
# 2. In the Refine3D / Class3D job, add "--external_reconstruct" under
#    Running → "Additional arguments" (or append it to the relion_refine command line)
```

RELION then calls `triton-cryoem-relion <run_itXXX_halfY_classZZZ_external_reconstruct.star>` and reads back the reconstructed map; orientation search stays in RELION.

---

## Core GPU Operator Architecture

![Figure 10 — System Architecture & D=192 80S Ribosome Validation](../figures/fig1_overview_and_80S_ribosome.png)
<p align="center"><sub><em>Figure 10 — Cross-vendor Triton operator pipeline and D=192 EMPIAR-10028 80S ribosome half-map reconstruction.</em></sub></p>

![Figure 11 — Conventional 4D Slice Broadcast & Atomic Scatter vs. TritonCryoEM Compact Shared Slices & Lock-Free CSR Gather](../figures/fig_workflow_comparison.png)
<p align="center"><sub><em>Figure 11 — Operator comparison: unfused [N, M, D, D//2+1] 4D slice broadcast and DC-core atomicAdd serialization vs. TritonCryoEM compact masked slice packing + tiled E-step and lock-free plane-to-brick CSR gather M-step.</em></sub></p>

Unfused PyTorch cryo-EM loops (`PyTorch` + `C++/CUDA` projectors) allocate a `[N, M, D, D//2+1]` 4D slice buffer during the E-step (25.16 GiB at $D=320, N=1,024, M=64$) and serialize on `atomicAdd` writes at the DC origin (`k = 0`) during M-step scatter.

- **Compact-slice + tiled E-step (`triton_estep_pose_search_v2`).** `v2` never allocates `[N, M, D, H]`. It packs shifted, CTF-weighted particle features `[N, 3, K]` once per particle, extracts shared candidate slices `[M, 2, K]` once per pose ($O(NK + MK)$ storage), and contracts `[N, M]` residual tiles on chip (`_estep_scores_v2`; the unbuffered `_estep_scores_fused_v2` is kept for ablation, and `triton_estep_local_cone` scores per-particle cones in registers). Working VRAM at $D=320$ drops from 25.16 GiB to 486 MiB (−98.1%). On a Tesla T4 it is 34.8×–40.1× faster than chunked PyTorch + `torch-projectors` on the same card; a comparison with compiled RELION 5 HIP/CUDA has not been done yet.
- **Lock-free CSR gather M-step (`triton_mstep_backproject_v2`) and discrete adjointness.** With a plane-to-brick ($4^3$) CSR index table, each 64-thread workgroup accumulates its own brick in registers without interior atomics. This is 10.1×–10.5× faster than atomic scatter on RX 9070 XT and 2.43×–3.30× faster than CUDA C++ `torch-projectors` on Tesla T4 for $D=192\dots 320$. The real-inner-product FP32 adjointness error stays below $10^{-7}$ on all 8 tested GPUs (`tl.constexpr` removes disabled shifts and $4^3$ cubic stencils at compile time).

---

## Cross-Vendor 8-GPU Operator Matrix ($N = 1,024$ Particles, $M = 64$ Candidate Poses)

Measured from the same Python kernel source via [`cryo_bench_harness.py`](../cryo_bench_harness.py) on 8 GPUs (9 systems, 2018–2026) spanning AMD `Vega 20`, `RDNA 3`, `RDNA 4` and NVIDIA `Turing`, `Ada`, `Blackwell`:

| Box $D$ (`3D Half-Vol`) | **Tesla T4 (`C++ Base`)** | **Tesla T4 (`Triton V2`)** | RX 9070 XT (`64MB` IC) | RTX 4090 (`72MB` L2) | RTX 5090 (`96MB` L2) `cu128` \| `cu132` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RTX 4060 Ti (`32MB` L2) | Instinct MI50 (`gfx906` HBM2) | Radeon 780M (`gfx1103` iGPU) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `34.13 / 4.16` | `0.89 / 8.01` | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` | `0.56 / 8.58` [`1.42`] | `0.44 / 3.98` | `0.67 / 4.47` | `1.69 / 14.82` |
| **128** (`8.12 MiB`) | `122.8 / 24.8` | `3.06 / 22.1` | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` | `1.73 / 21.40` [`4.55`] | `1.62 / 13.21` | `1.94 / 10.27` | `6.30 / 46.92` |
| **192** (`27.28 MiB`) | `292.2 / 89.5` | `8.00 / 36.8` | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** | `4.31 / 21.79` [`10.07`] | `3.69 / 30.56` | `4.28 / 21.92` | `14.87 / 105.97` |
| **256** (`64.50 MiB`) | `576.2 / 154.7` | `15.4 / 63.1` | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** | `7.48 / 30.81` [`19.93`] | `6.28 / 47.61` | `7.45 / 38.49` | `33.24 / 179.47` |
| **320** (`125.78 MiB`) | `897.5 / 327.8` | `25.8 / 99.5` | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** | `11.55 / 39.19` [`40.01`] | `9.87 / 69.91` | `11.84 / 57.27` | `42.30 / 295.05` |

*How to read the table: each cell is `E-step / M-step` time in ms. `Tesla T4 C++ Base` is chunked PyTorch + `torch-projectors` CUDA C++ on the same T4. `cu128 | cu132` gives two RTX 5090 runs with PyTorch built for CUDA 12.8 and CUDA 13.2. For RTX 4080, `[V1]` in brackets is the M-step time of the older atomic-scatter kernel (`triton_mstep_backproject_v1`) next to the V2 CSR-gather time. Raw JSONs are in [`benchmarks/results/`](../benchmarks/results/).* V2 CSR gather beats V1 atomic scatter for $D \ge 192$ on RTX 4090 and RTX 5090 (`cu132`), with 13.01 ms combined $320^3$ E+M under CUDA Graph on RTX 5090. At $D=192$, an RX 9070 XT delivers 1.79× higher operator throughput per \$1,000 than an RTX 4090 (137.4 vs 76.9 iterations/s per \$1,000; normalized by US launch MSRP, \$599 on 2025-03-06 vs \$1,599 on 2022-10-12, excluding host-system costs), and a Radeon 780M laptop iGPU (< 2 GiB shared RAM) is 3.16×–3.63× faster than the T4 C++ baseline.

![Figure 12 — Cross-Vendor Bridge & Roofline](../figures/fig2_cross_vendor_bridge_and_roofline.png)
<p align="center"><sub><em>Figure 12 — Cross-vendor GPU throughput bridge, memory-bandwidth scaling, and throughput per \$1,000 hardware cost.</em></sub></p>

![Figure 13 — Infinity Cache Phase Transition & Working VRAM Compression](../figures/fig3_infinity_cache_phase_transition.png)
<p align="center"><sub><em>Figure 13 — Last-level cache capacity scaling across 5 cache tiers and 98.1% E-step working VRAM compression.</em></sub></p>

---

## Large Extraction Boxes ($D \to 1024^3$) & Fourier Oversampling on 16 GB Consumer GPUs

At high defocus, the CTF fringes that carry 2–3 Å information spread more than 120–240 Å outward from the particle. Keeping them requires wide extraction boxes ($512^2\text{–}1024^2$) or $1.5\times / 2.0\times$ Fourier padding (`RELION pad=2`). Because no 4D slice buffer is allocated, a 16 GB RX 9070 XT runs up to $D = 1024^3$:

| Box Size $D$ | Cryo-EM Application (`M=64, HAS_SHIFTS=True`) | 3D Half-Volume | Unfused 4D Slice Buffer ($N=1024$) | Triton V2 E-Step Peak VRAM / Speed | Triton V2 M-Step Peak VRAM / Speed | Est. 93.7k-Ptcl E+M, one pass over M=64 poses |
|---:|---|---:|---:|---:|---:|---:|
| **`360³`** | Native $1.0\times$ 80S Ribosome (`1.34 Å/px`) | `179.0 MiB` | `31.8 GiB` *(OOM 16G)* | **`0.48 GiB`** / `5.94 MPose-P/s` | **`0.63 GiB`** / `23.97 kSlices/s` | `~4.9 s` |
| **`512³`** | High-Defocus Anti-Delocalization Box | `514.0 MiB` | `64.2 GiB` *(OOM 48G)* | **`1.11 GiB`** / `2.64 MPose-P/s` | **`1.49 GiB`** / `13.15 kSlices/s` | `~9.4 s` |
| **`540³`** | **$1.5\times$ Fourier Oversampling** | `602.9 MiB` | `71.5 GiB` *(OOM 64G)* | **`1.26 GiB`** / `2.48 MPose-P/s` | **`1.71 GiB`** / `12.80 kSlices/s` | `~9.7 s` |
| **`720³`** | **$2.0\times$ Oversampling** (RELION `pad=2`) | `1.39 GiB` | `126.9 GiB` *(OOM 80G)* | **`2.58 GiB`** / `1.40 MPose-P/s` | **`3.55 GiB`** / `7.15 kSlices/s` | `~17.4 s` |
| **`1024³`** | **Viral Capsids / Wide CTF Delocalization Box** (**measured at $N=128$**) | **`4.01 GiB`** | **`256.5 GiB`** *(>3× H100)* | **`5.31 GiB`** / `0.42 MPose-P/s` | **`7.54 GiB`** / `2.85 kSlices/s` | `~47.1 s` |

*The last column extrapolates the measured throughput to 93.7k particles scored against M = 64 candidate poses each. A real refinement scores many more poses per particle and runs several iterations, so these values are lower bounds, not refinement times. The $1024^3$ row was measured with $N = 128$ particles per batch instead of 1,024.*

On a fixed-pose 2,947-particle EMPIAR-10028 gridding comparison (`E = 0`), $1.5\times$ Fourier oversampling ($540^3$) with $\mathrm{sinc}^2$ real-space gridding correction matches the outer-shell density fidelity of $2.0\times$ `pad=2` ($720^3$) while using 2.37× less 3D voxel memory:

| Gridding Mode (`2,947` Native `360×360` Particles) | 3D Grid | E + M GPU (`E=0`) | Unmasked Half-Map $\text{FSC}_{0.143}$ | External `vs EMD-2660` $\text{FSC}_{0.143}$ | High-Freq $\overline{\text{FSC}}_{8\to 3.6\text{ Å}}$ | Outer-Shell ($95\text{–}145\text{ Å}$) CC |
|---|---:|---:|---:|---:|---:|---:|
| **`1.0×` Trilinear** | $360^3$ | **`0.60 s`** | `21.28 Å` | `4.596 Å` | `0.1829` | `0.4105` |
| **`1.0×` Catmull–Rom Tricubic** | $360^3$ | `8.49 s` | **`14.81 Å`** | **`4.479 Å` (`+0.12 Å`)** | **`0.1876`** | `0.4102` |
| **`1.5×` Oversampled + $\mathrm{sinc}^2$** | $540^3$ | **`3.57 s`** | `20.33 Å` | **`4.481 Å` (`+0.12 Å`)** | `0.1839` | **`0.4131`** |
| **`2.0×` Oversampled + $\mathrm{sinc}^2$** (`pad=2`) | $720^3$ | **`2.71 s`** | `20.34 Å` | **`4.482 Å` (`+0.12 Å`)** | `0.1832` | **`0.4131`** |

*`+0.12 Å` is the improvement over the `1.0×` trilinear row in the external FSC against EMD-2660. With only 2,947 particles, the unmasked half-map FSC is noise-limited and is not used to rank the modes. Conclusion: tricubic interpolation and oversampling give the same external-FSC gain; `1.5×` + $\mathrm{sinc}^2$ matches `2.0×` in the outer shell with less memory and is 2.4× faster than tricubic.*

---

## Installation & Python Quickstart

**Tested configurations**

| OS | GPU | PyTorch | Notes |
|---|---|---|---|
| Windows 11 (native ROCm 7.13.0) | RX 9070 XT (`gfx1201`) | `2.9.1+rocm7.13.0`, `triton-windows 3.9.0.post30`, Python 3.12.16 | Full reconstructions in Figures 1–3 |
| WSL2 | RX 9070 XT (`gfx1201`) | `2.13.0a0+rocm7.13.0a20260416` | Operator matrix |
| Linux | Tesla T4 | `2.15.0+cu132` | Operator matrix |
| Linux | RTX 4060 Ti | `2.8.0+cu128` | Operator matrix |
| Linux | Intel Arc B580 | `2.16.0+xpu`, Triton XPU 3.9.1 | [Fourier operators and dispatch](INTEL_XPU.md) |
| Windows 11 | RTX 4080 | `2.8.0+cu128` | Operator matrix |
| Windows 11 | RTX 4090 | `2.11.0+cu128` | Operator matrix |
| Linux / Windows | RTX 5090 | `2.10.0+cu128` / `2.12.0+cu132` | Operator matrix (`cu128` / `cu132` columns) |
| Linux | Instinct MI50 (`gfx906`; driver reports Radeon Pro VII) | `2.9.1+rocm6.3` | Operator matrix |
| not recorded | Radeon 780M (`gfx1103`) | `2.14.0+rocm10.1.0`, Triton 3.8.0 | Operator matrix |
| macOS 27.4 | Apple M2 Pro | `2.15.0` | [Metal operators, RELION and Phase 1](APPLE_SILICON.md) |

The Linux end-to-end runtimes of the three tutorials have not been measured separately.

### Option A — NVIDIA CUDA (`sm_75` Turing through `sm_120` Blackwell)
```bash
pip install "torch>=2.4" "triton>=3.0" numpy
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
pip install -e ".[dev]"
```

### Option B — AMD ROCm (Linux / WSL2, RDNA 3 / RDNA 4 / CDNA)
```bash
# RDNA 4 (gfx1200 / gfx1201). For RDNA 3 use https://rocm.nightlies.amd.com/v2/gfx110X-all/;
# other architectures have their own index under https://rocm.nightlies.amd.com/v2/
pip install --pre torch triton --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/
pip install numpy pytest scipy mrcfile
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
pip install --no-build-isolation --no-deps -e .
```

Stable ROCm wheels can also be installed following [AMD's PyTorch-on-Radeon guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html).

### Option C — AMD ROCm on native Windows (PowerShell, RX 9070 XT)
```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install --index https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1201]==2.9.1+rocm7.13.0"
uv pip install --default-index https://pypi.org/simple/ "triton-windows==3.9.0.post30"
uv pip install numpy scipy mrcfile pillow pytest
uv pip install --no-deps -e .
$env:CC = "$env:VIRTUAL_ENV\Lib\site-packages\triton\runtime\tcc\tcc.exe"   # Triton's bundled TCC compiler
```
These commands were reconstructed from the installed packages and checked with `uv --dry-run`; a full install into an empty environment has not been repeated. Sources: [AMD PyTorch wheel index](https://repo.amd.com/rocm/whl-multi-arch/torch/), [triton-windows 3.9.0.post30](https://pypi.org/project/triton-windows/3.9.0.post30/). The [EMPIAR-10335 tutorial](EMPIAR_10335.md) gives PowerShell versions of all its commands.

### Smoke test
```bash
python -c "import torch, triton; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.version.hip or torch.version.cuda, triton.__version__)"
python -m pytest -q tests/test_empiar10028_example.py   # expect 2 passed (CPU only)
```
PyTorch on ROCm also exposes the GPU through `torch.cuda`.

### Python API (`warpem/torch-projectors` Coordinate Convention)

`triton_estep_pose_search` is the current default and is the same function as `triton_estep_pose_search_v2`. `triton_mstep_backproject` selects a kernel per call: the V2 CSR gather (`triton_mstep_backproject_v2`) on ROCm and in most cases on CUDA, and the V1 atomic scatter (`_v1`) for a few CUDA device/box combinations where it was measured to be faster. The explicit `_v1` / `_v2` names are kept for benchmarking. The example below uses random tensors; to read real data, use `read_star` and `read_mrc` in [`triton_cryoem/relion_bridge.py`](../triton_cryoem/relion_bridge.py), or follow the cache packer in [`benchmarks/cryoem/pack_empiar10028_example.py`](../benchmarks/cryoem/pack_empiar10028_example.py).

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

## Community GPU Benchmark (3-Minute Portable Kit)

[![Open 1-Click Benchmark Kit](https://img.shields.io/badge/%E2%9A%A1_1--Click_Benchmark_Kit-friend__benchmark__kit%2F-004B87?style=for-the-badge)](friend_benchmark_kit/README.md)
[![Submit GPU Score to Leaderboard](https://img.shields.io/badge/%F0%9F%8F%86_Submit_Your_GPU_Score-GitHub_Issue-2A7B76?style=for-the-badge)](../../issues/new?template=gpu_benchmark_submission.yml)
[![View Current Multi-GPU Matrix](https://img.shields.io/badge/%F0%9F%93%8A_Current_Leaderboard-8_GPUs_%2F_9_Systems-C78A49?style=for-the-badge)](benchmarks/results/MULTI_GPU_MATRIX.md)

> [!TIP]
> **Portable GPU benchmark (`friend_benchmark_kit/`, ~3 min).**
> Double-click `Run_Benchmark_Windows.bat` on Windows or run `bash friend_benchmark_kit/run_friend_benchmark.sh` on Linux / WSL2 ([standalone release zip](../../releases/latest); no Visual Studio or CUDA Toolkit needed). It times $D = 64 \dots 320$ with FP32 adjoint verification. Attach the resulting ~40 KB `results_out/*.zip` to a [GPU Benchmark Submission issue](../../issues/new?template=gpu_benchmark_submission.yml). Results for RTX 4070 / 4080 SUPER, RTX 5070 / 5070 Ti / 5080, RX 7900 XTX and RX 9070 are especially welcome.

### Developer Test Commands

Run the full suite in two Python processes. Importing the blind refinement benchmark installs a process-wide audit hook that blocks access to `run_data.star`, including temporary STAR files created by the RELION tests. The launcher runs every test with the guard intact. For a single file, use `python -m pytest tests/test_repro10335.py`.

On a host with Triton installed, `python benchmarks/scripts/run_tests.py --interpreter-only` runs the CPU kernel checks in a fresh process with accelerator devices hidden. The interpreter suite passed with Triton 3.4.0 and NumPy 2.2.5. With NumPy 2.4.6 that interpreter raised a scalar conversion error when indexing loops.

```bash
# Run full unit, Polar-Ring, Dual Brick-CSR, multi-GPU & repo hygiene suite
python benchmarks/scripts/run_tests.py -v

# Run 5-box operator benchmark from a cloned dev environment
bash benchmarks/scripts/run_portable_benchmark.sh

# Refresh README biological benchmark tables from saved JSON reports
python -B benchmarks/plotting/update_readme_v020.py --data-root /path/to/triton_cryoem_data
```

---
