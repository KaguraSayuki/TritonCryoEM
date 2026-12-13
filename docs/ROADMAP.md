# TritonCryoEM Version Roadmap

**[中文版路线图 (ROADMAP_ZH.md)](ROADMAP_ZH.md) | [Back to Main README](../README.md)**

| Release | Core Scope | Status |
|---|---|---|
| `v0.1.0 – v0.1.2` | Cross-vendor Triton E/M Fourier kernels, zero 4D slice VRAM, lock-free CSR 3D backprojection | Completed |
| `v0.2.0` | Multi-scale `Refine3D`, Bayesian orientation weights, 1D `CtfRefine`, micelle suppression, `RELION 4/5` CLI | Completed |
| `v0.2.x` | Empirical NVIDIA `V1 / V2` auto-dispatch calibration & 170-SM Blackwell (`sm_120`) scheduling | Planned |
| `v0.3.0` | Raw movie drift alignment & dose weighting, `Class2D`/`Class3D` sorting, `AFIS` beam-tilt `CtfRefine` | Planned |

---

## `v0.1.0 – v0.1.2` — Cross-Vendor GPU Fourier Operators (Completed)

- **Orientation search (`E-step`) without 4D slice buffers.** Scoring $N=1,024$ particles against $M=64$ orientations at $D=320$ normally writes a `25.16 GiB` 4D slice tensor to VRAM. `triton_estep_pose_search` fuses central-slice interpolation, 2D shift phases, astigmatic CTF modulation, and $L_2$ scoring in registers (`486 MiB` working VRAM, `-98.1%`). On the same Tesla T4, it runs `34.8×–40.1×` faster than a chunked PyTorch + `torch-projectors` loop.
- **Lock-free 3D backprojection (`M-step`).** Every 2D central slice crosses the DC origin (`k = 0`). Scatter kernels stall there on `atomicAdd` collisions. `triton_mstep_backproject_v2` switches to a plane-to-brick ($4^3$) CSR gather: `10.1×–10.5×` faster than atomic scatter on AMD RX 9070 XT, and `2.43×–3.30×` faster than CUDA C++ `torch-projectors` on Tesla T4 ($D=192\dots 320$).
- **Cross-vendor portability & large boxes ($D \to 1024^3$).** No C++ build matrix is needed. Across 8 GPU models (9 systems, from Radeon 780M iGPU and 2018 Instinct MI50 to RX 9070 XT, RTX 4090, and RTX 5090), discrete FP32 adjointness holds below $10^{-7}$. Freeing the 4D buffer also lets a single 16 GB card run $540^3$ ($1.5\times$), $720^3$ ($2.0\times$ `pad=2`), or $1024^3$ boxes (`5.31 / 7.54 GiB` E/M peak VRAM).

---

## `v0.2.0` (Current) — Closed-Loop `Refine3D`, Membrane Micelle Filtering & `RELION` Bridge (Completed)

- **32 GB desktop streaming.** Multi-round refinement on 32 GB machines previously hit two host-side walls: disk thrashing on `45.5 GiB` Fourier stacks and `~96 GiB/iter` of PCIe traffic from CPU-side FP64 accumulation. Circular-masked scaled-FP16 caches compress the 93,396-particle `EMPIAR-10028` stack to `16.5 GiB`. Meanwhile, `InVRAMAccumulator` keeps `G_num` and `G_den` in GPU memory as FP64 (or compensated TwoSum FP32) until the final 3D Wiener filter.
- **Local `Refine3D`, Bayesian orientation weights & 1D `CtfRefine` (`EMPIAR-10028`).** On a 16 GB RX 9070 XT + 32 GB DDR4 workstation, `0.32°` local angular search with RELION-style `Top-K` probability-weighted backprojection and per-particle defocus refinement reaches **`3.125 Å`** Gold-Standard phase-randomized $\mathrm{FSC}_{0.143}$ (`3.20 Å` in Wong et al., 2014). Starting blind from `12.0°` perturbed orientations, 6 multi-scale stages (`128³ → 192³ → 360³`) converge both independent half-sets to **`0.58°` median pose error** (`3.260 Å`).
- **Detergent micelle suppression (`EMPIAR-10786`).** Between `16` and `50 Å`, detergent micelles outshine small transmembrane domains several-fold. Subtracting 5 low-order annular micelle modes during E-step scoring — paired with radial whitening across the `~4.5 Å` lipid/alkyl ring — yields **`3.712 Å`** on 24,000 particles of **NK1R–miniGs/q70** (`CC = 0.947` vs. `EMD-24572`, `+28.6%` blind 3D SSNR).
- **Symmetry, `RELION 4 / 5` CLI & reference operators.** `triton_cryoem.symmetry` handles 133 symmetry settings ($C_n, D_n, T, O, I$), cross-half-map axis detection, and zero-interpolation cubic 3D folding (`O`, `T_cubic`). `triton-cryoem-relion` plugs directly into the RELION GUI (`External` tab) or `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE`. `math_tools_nextgen` adds FP64 CPU reference operators ($10^{-11}\text{–}10^{-16}$ residuals) for Ewald adjoints and conformational modes.

---

## `v0.2.x` (Patch Series) — NVIDIA CUDA Dispatch Calibration & High-SM Scheduling (Planned)

- **Empirical `V1 / V2` auto-dispatch calibration.** Current M-step selection between in-L2 `V1` scatter and `V2` CSR gather relies on static shape tables from unshifted linear calls. Upcoming `v0.2.x` patches will measure crossover thresholds across Turing (`sm_75`), Ada (`sm_89`), and Blackwell (`sm_120`) L2 sizes, covering shifted, weighted, and cutoff-masked inputs.
- **Blackwell (`sm_120`) unsplit E-step reduction & fused CSR setup.** High-SM cards like the 170-SM RTX 5090 can run wider single-wave register reductions without `Split-K` tile duplication (`2.86×–4.00×` fewer score-tile operand requests and `20.38M` fewer score atomics at $D=320$). Fusing the 4-stage CSR brick prepass will also trim small-batch launch overhead (`≤ 1.44×` launch-only ceiling).

---

## `v0.3.0` (Next Major) — End-to-End Raw-Movie-to-Map Pipeline (Planned)

- **Raw movie drift alignment, dose weighting & CTF estimation (`.eer` / `.tiff` / `.mrc`).** Upstream preprocessing still requires external C++/CUDA binaries. `v0.3.0` will add patch-based frame motion alignment, radiation-damage dose weighting, and astigmatic CTF fitting inside the pure-Python package.
- **High-throughput `Class2D` and multi-class `Class3D` classification.** Experimental picks contain large fractions of amorphous ice, empty micelles, dissociated subunits, and mixed conformations. Dozens of `Class3D` iterations dominate GPU hours in practice; extending our zero-4D-VRAM fused E-step (`35×+` scoring speedup) to multi-reference classification targets that queue on single desktop GPUs.
- **Per-optics-group beam-tilt `CtfRefine` (`AFIS` / beam-image-shift).** Multi-hole `EPU` and `SerialEM` sessions introduce `0.3–1.0 mrad` of per-optics-group beam tilt (axial coma). Even at `2.6–3.2 Å`, unmodeled coma blurs side chains and ligand pockets. We will fit per-group beam-tilt and trefoil parameters from half-map complex residuals.
- **Wide extraction box ($L_p$) vs. compact 3D volume ($L_v$) & 200 kV / capsid Ewald correction.** High-defocus particles need wide 2D windows ($L_p = 720\text{–}1024$) to retain delocalized fringes, whereas the molecule fits in $L_v = 320\text{–}384$ (`6.6×–19.0×` less 3D voxel memory). Optional single-volume Ewald curvature correction will support 200 kV microscopes and `400–800 Å` viral capsids.

---

## Analytically Evaluated & Deferred Directions

- **Wide Kaiser–Bessel kernels beyond $1.5\times$ padding.** Zero-padding by $1.5\times$ with $\mathrm{sinc}^2$ gridding correction already lowers outer-shell aliasing power to $\sim 1.1 \times 10^{-3}$. Wider stencils offer roughly `10⁻⁴ Å` theoretical gain at best.
- **Unmasked Fourier PCG for preferred orientation.** Without real-space support or conformational priors, the continuum normal operator stays diagonal along sampled rays. Iteration alone cannot recover missing views.
- **Sub-`0.30°` continuous Newton pose steps before optical refinement.** At `0.30°–0.32°` spacing with Bayesian `Top-K` weighting, residual grid blur contributes `< 0.02 Å` — minor next to unmodeled beam tilt or intra-frame drift.
