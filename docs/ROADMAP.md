# TritonCryoEM Version Roadmap

**[中文版路线图 (ROADMAP_ZH.md)](ROADMAP_ZH.md) | [Back to Main README](../README.md)**

| Release | Core Scope | Status |
|---|---|---|
| `v0.1.0 – v0.1.2` | Cross-vendor Triton E/M Fourier kernels, zero 4D slice VRAM, lock-free CSR 3D backprojection | Completed |
| `v0.2.0` | Multi-scale `Refine3D`, Bayesian orientation weights, 1D `CtfRefine`, micelle suppression, `RELION 4/5` CLI | Completed |
| `v0.2.1` | Zero-prior `Ab-Initio`, $SO(3)/SO(2)$ Polar-Ring FFT (`26.3×`) & Dual Brick-CSR builder, 2D multi-GPU, Zenodo/wwPDB archive | Completed |
| `v0.2.x` | Rangan `radial-SVD` / `degree-SVD`, 3D Wigner `d` synthesis, cache-blocked `V` tiling, NVIDIA `V1 / V2` dispatch | Planned |
| `v0.3.0` | Raw movie alignment, multi-class `HR-Ab`, heterogeneous lab GPU pool leases, `AFIS` beam-tilt `CtfRefine` | Planned |

---

## `v0.1.0 – v0.1.2` — Cross-Vendor GPU Fourier Operators (Completed)

- **Orientation search (`E-step`) without 4D slice broadcast.** Broadcasting $N=1,024$ particles against $M=64$ orientations at $D=320$ allocates a `25.16 GiB` `[N, M, D, H]` tensor. Default `triton_estep_pose_search_v2` packs compact masked particle features `[N, 3, K]` and shared pose slices `[M, 2, K]` ($O(NK + MK)$) and scores `[N, M]` in tiles (`486 MiB` working VRAM, `-98.1%`; unbuffered `_estep_scores_fused_v2` is retained for ablation, while per-particle local cones score directly in registers). On Tesla T4, it runs `34.8×–40.1×` faster than a chunked PyTorch + `torch-projectors` loop.
- **Lock-free 3D backprojection (`M-step`).** Every 2D central slice crosses the DC origin (`k = 0`). Scatter kernels stall there on `atomicAdd` collisions. `triton_mstep_backproject_v2` switches to a plane-to-brick ($4^3$) CSR gather: `10.1×–10.5×` faster than atomic scatter on AMD RX 9070 XT, and `2.43×–3.30×` faster than CUDA C++ `torch-projectors` on Tesla T4 ($D=192\dots 320$).
- **Cross-vendor portability & large boxes ($D \to 1024^3$).** No C++ build matrix is needed. Across 8 GPU models (9 systems, from Radeon 780M iGPU and 2018 Instinct MI50 to RX 9070 XT, RTX 4090, and RTX 5090), discrete FP32 adjointness holds below $10^{-7}$. Freeing the 4D buffer also lets a single 16 GB card run $540^3$ ($1.5\times$), $720^3$ ($2.0\times$ `pad=2`), or $1024^3$ boxes (`5.31 / 7.54 GiB` E/M peak VRAM).

---

## `v0.2.0` — Closed-Loop `Refine3D`, Membrane Micelle Filtering & `RELION` Bridge (Completed)

- **32 GB desktop streaming.** Multi-round refinement on 32 GB machines previously hit two host-side walls: disk thrashing on `45.5 GiB` Fourier stacks and `~96 GiB/iter` of PCIe traffic from CPU-side FP64 accumulation. Circular-masked scaled-FP16 caches compress the 93,396-particle `EMPIAR-10028` stack to `16.5 GiB`. Meanwhile, `InVRAMAccumulator` keeps `G_num` and `G_den` in GPU memory as FP64 (or compensated TwoSum FP32) until the final 3D Wiener filter.
- **Local `Refine3D`, Bayesian orientation weights & 1D `CtfRefine` (`EMPIAR-10028`).** On a 16 GB RX 9070 XT + 32 GB DDR4 workstation, starting from deposited consensus orientations with `0.32°` local angular search, RELION-style `Top-K` probability-weighted backprojection, and per-particle defocus refinement reaches **`3.125 Å`** Gold-Standard phase-randomized $\mathrm{FSC}_{0.143}$ (`3.20 Å` in Wong et al., 2014). Adding `12.0°` angular and `3.5 px` shift perturbations to consensus orientations, 6 multi-scale stages (`128³ → 192³ → 360³`) recover both independent half-sets to **`0.58°` median pose error** (`3.260 Å`).
- **Detergent micelle suppression (`EMPIAR-10786`).** Between `16` and `50 Å`, detergent micelles outshine small transmembrane domains several-fold. Subtracting 5 low-order annular micelle modes during E-step scoring — paired with radial whitening across the `~4.5 Å` lipid/alkyl ring — yields **`3.712 Å`** on 24,000 particles of **NK1R–miniGs/q70** (`CC = 0.947` vs. `EMD-24572`, `+28.6%` 3D SSNR under perturbed-pose search).
- **Symmetry, `RELION 4 / 5` CLI & reference operators.** `triton_cryoem.symmetry` handles 133 symmetry settings ($C_n$, $D_n$, $T$, $O$, $I$), cross-half-map axis detection, and zero-interpolation cubic 3D folding (`O`, `T_cubic`). `triton-cryoem-relion` plugs directly into the RELION GUI (`External` tab) or `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE`. `math_tools_nextgen` adds FP64 CPU reference operators ($10^{-11}\text{–}10^{-16}$ residuals) for Ewald adjoints and conformational modes.

---

## `v0.2.1` (Current) — Zero-Prior `Ab-Initio`, Native 2D Multi-GPU Sharding & wwPDB Map Archive (Completed)

- **Zero-prior *ab-initio* 3D initial model reconstruction (`ab_initio.py`, `--mode abinitio`).** Preconditioned Fourier momentum SGD with frequency marching (`64³ → 128³`, `R = 5 → 40`) and two-level Super-Fibonacci / BCC local-cone orientation search recovers the 80S ribosome from pure Gaussian white noise on 4,096 real `EMPIAR-10028` particles (`19.26 min` wall-clock on one RX 9070 XT, `0.44 GiB` peak GPU VRAM). Post-hoc $O(3)$ alignment reaches **`3.05°` median geodesic pose error** (`3.79°` on 2,048 particles), placing **`89.1%–92.0%` of particles inside `< 12.0°`** for direct handoff into multi-scale `Refine3D`. Includes optional discrete prefix-residual certificates (`ab_initio_bounds.py`).
- **Astigmatic-CTF-exact $SO(3)/SO(2)$ polar-ring 1D FFT, Flash-Decoding WMMA scorer & Dual Brick-CSR 3D template builder (`polar_ring_fft.py`, `polar_template_builder.py`).** Factoring out in-plane rotation $\alpha \in SO(2)$ drops orientation search from $O(L^5)$ to $O(L^4)$ while preserving exact per-particle astigmatic CTF energy (`0..2L` energy harmonics kept separate from `0..L` Friedel-parity cross harmonics). The GPU path pairs 1-pass `FP16` WMMA Fourier synthesis with per-view `Top-2` horizontal reduction and a Stage-2 Flash-Decoding Split-`V` `FP32` LSE / `Top-16` merge (plus discrete `PolarTranslationFTK` Bessel–SVD shifts). Across an 8-point scan up to $N = 1,000, V = 16,384$ (`~1.6°` global $S^2$, `2.51 Å` on `39.8 kDa` PKA `PDB 1ATP`, $Q = 3$), pure prepared scoring reaches **`52.32 ns / (particle · view)`** (`14.68 GPose·ptcl/s`, $R^2 = 0.9974$) — **`26.3×` faster asymptotically** than equal-accuracy `hipBLASLt` Cartesian `A=128 FP16` (`1,377.32 ns`, `1.437°` vs `1.390°` median pose error at `SNR = 0.05`). At $V = 16,384$, the entire harmonic bank stays resident in **`0.914 GB` (`FP16`) / `1.820 GB` (`FP32`)** instead of `153.6–307.2 GB` of Cartesian slices, while the adjoint Morton micro-patch **Dual Brick-CSR 3D template builder** (`0` VGPR spills, `1.3–1.6 ms` CSR construction) accelerates `16,384`-view 3D template building by **`4.86×–5.36×`** (`542–557 ms` `cubic` [`391–401 ms` core] and `320–329 ms` `linear` [`133–160 ms` core] vs `2.70 s` / `1.76 s` legacy).
- **Native 2D `(Particle × Pose)` multi-GPU parallelism & active-sphere M-step compression (`distributed.py`, `--devices`).** Combines workstation `DevicePool` execution and `torchrun` `DistributedContext` collectives across two axes: linear half-space `(T, W)` particle-sharding (idempotent `kx = 0, D/2` Hermitian projection, zero cross-talk Gold-Standard Half-A / Half-B isolation, Hermitian-closed `ActiveFourierSphere` packing, and `PeriodicSphereMStepReducer` error-feedback periodic-`k` reduction) and associative Online Log-Sum-Exp + Global `Top-B` pose-bank sharding (`O(G·N·B)` KB traffic, `O(1)` VRAM over `500,000` poses). Verified across spawned 2- and 4-rank `Gloo` (`2×1`, `4×1`, `1×4`, `2×2`) collectives and multi-stream GPU checks.
- **Open cryo-EM density map & wwPDB OneDep validation archive ([`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)).** Archived full sharpened maps, unfiltered half-maps, masks, locally relaxed 80S coordinates (`Coot 1.3.3`), and official wwPDB OneDep validation reports (`3J79` 60S + `3J7A` 40S), documenting map-only `Phenix CC_mask` lift (`0.6602 → 0.7051`, `0.7127` post-relaxation) and fixed-rRNA stereochemical trade-offs.

---

## `v0.2.x` (Patch Series) — Rangan `radial-SVD` / `degree-SVD`, Cache-Blocked `V` Tiling & NVIDIA Dispatch (Planned)

- **3D Spherical-Harmonic Wigner `d` template rotation & cache-blocked `V` scoring loop.** Building on `v0.2.1`'s Dual Brick-CSR 3D template builder (`0.33–0.56 s` at $V = 16,384$), 3D Spherical-Harmonic $\times$ Spherical-Bessel expansion with Wigner `d` GEMM rotation and particle-resident cache blocking across large $V$ superchunks will further reduce per-step reference updates and raise Step-1 radial WMMA utilization at $V \ge 16,384$.
- **Radial-recombination compression (`radial-SVD` / `degree-SVD`, Rangan, *Inverse Problems* 2022) ahead of fused Polar-Ring synthesis.** Recombining the $N_r$ polar radial rings (`108`) into $H_{\text{rad}}$ ($\ll N_r$) angular-discriminability principal components (`radial-SVD` for 2D rings and `degree-SVD` across 3D spherical-harmonic degrees) narrows the inner contraction axis $K$ of `[L+1, N·Q, K] @ [L+1, K, V]` ahead of `_polar_dft_topk_kernel`, cutting radial GEMM FLOPs and resident template VRAM by another `3×–6×`.

- **Empirical `V1 / V2` auto-dispatch calibration.** Current M-step selection between in-L2 `V1` scatter and `V2` CSR gather relies on static shape tables from unshifted linear calls. Upcoming `v0.2.x` patches will measure crossover thresholds across Turing (`sm_75`), Ada (`sm_89`), and Blackwell (`sm_120`) L2 sizes, covering shifted, weighted, and cutoff-masked inputs.
- **Blackwell (`sm_120`) unsplit E-step reduction & fused CSR setup.** High-SM cards like the 170-SM RTX 5090 can run wider single-wave register reductions without `Split-K` tile duplication (`2.86×–4.00×` fewer score-tile operand requests and `20.38M` fewer score atomics at $D=320$). Fusing the 4-stage CSR brick prepass will also trim small-batch launch overhead (`≤ 1.44×` launch-only ceiling).

---

## `v0.3.0` (Next Major) — End-to-End Raw-Movie-to-Map Pipeline (Planned)

- **Raw movie drift alignment, dose weighting & CTF estimation (`.eer` / `.tiff` / `.mrc`).** Upstream preprocessing still requires external C++/CUDA binaries. `v0.3.0` will add patch-based frame motion alignment, radiation-damage dose weighting, and astigmatic CTF fitting inside the pure-Python package.
- **High-throughput `Class2D`, multi-class `Class3D`, `< 50 kDa` high-resolution *ab-initio*, and campus/lab heterogeneous GPU pools ([`ASYNC_HETEROGENEOUS_ARCHITECTURE.md`](ASYNC_HETEROGENEOUS_ARCHITECTURE.md)).** Builds multi-class heterogeneous classification (with amorphous-ice / empty-micelle decoy volumes) atop the `v0.2.1` Polar-Ring 1D FFT scorer, implements the decoupled two-axis scheduler for mixed CUDA + ROCm workstations over `1–2.5 GbE` lab Ethernet, and benchmarks two-level coarse-to-fine translation search (`Q_coarse` global pose screen + `Top-K` fine shift polish) on ground-truth synthetic cohorts (measuring `Top-K` orientation miss rate across `5 / 4 / 2.5 Å` cutoffs and `Q_coarse` step sizes, final pose/shift/NLL parity `< 1%` vs full-grid brute force, and end-to-end reference center-of-mass drift compensation).
- **Per-optics-group beam-tilt `CtfRefine` (`AFIS` / beam-image-shift).** Multi-hole `EPU` and `SerialEM` sessions introduce `0.3–1.0 mrad` of per-optics-group beam tilt (axial coma). Even at `2.6–3.2 Å`, unmodeled coma blurs side chains and ligand pockets. We will fit per-group beam-tilt and trefoil parameters from half-map complex residuals.
- **Wide extraction box ($L_p$) vs. compact 3D volume ($L_v$) & 200 kV / capsid Ewald correction.** High-defocus particles need wide 2D windows ($L_p = 720\text{–}1024$) to retain delocalized fringes, whereas the molecule fits in $L_v = 320\text{–}384$ (`6.6×–19.0×` less 3D voxel memory). Optional single-volume Ewald curvature correction will support 200 kV microscopes and `400–800 Å` viral capsids.

---

## Analytically Evaluated & Deferred Directions

- **Wide Kaiser–Bessel kernels beyond $1.5\times$ padding.** Zero-padding by $1.5\times$ with $\mathrm{sinc}^2$ gridding correction already lowers outer-shell aliasing power to $\sim 1.1 \times 10^{-3}$. Wider stencils offer roughly `10⁻⁴ Å` theoretical gain at best.
- **Unmasked Fourier PCG for preferred orientation.** Without real-space support or conformational priors, the continuum normal operator stays diagonal along sampled rays. Iteration alone cannot recover missing views.
- **Sub-`0.30°` continuous Newton pose steps before optical refinement.** At `0.30°–0.32°` spacing with Bayesian `Top-K` weighting, residual grid blur contributes `< 0.02 Å` — minor next to unmodeled beam tilt or intra-frame drift.
