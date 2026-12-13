# TritonCryoEM v0.1.2 — Cross-Vendor Benchmark, Microarchitectural & Macromolecular Validation Report

> **Executive Summary**: `TritonCryoEM` (`v0.1.2`) delivers a single-source, compilation-free OpenAI Triton operator suite (`triton_project`, `triton_estep_pose_search`, `triton_mstep_backproject`) for cryo-EM 3D Fourier expectation-maximization (E-M) refinement that executes **without a single line of kernel source modification** across **eight GPU models (nine systems) spanning six microarchitectures (2018–2026)**: **AMD ROCm (`gfx906` Instinct MI50 Wave64 HBM2, `gfx1103` Radeon 780M, `gfx1201` Radeon RX 9070 XT)** and **NVIDIA CUDA (`sm_75` Tesla T4, `sm_89` RTX 4060 Ti / RTX 4080 / RTX 4090, `sm_120` dual RTX 5090)**.
>
> * **Same-Silicon Fusion Win (NVIDIA Tesla T4)**: On identical `sm_75` silicon against hand-written CUDA C++ (`warpem/torch-projectors v0.13.1`), `TritonCryoEM V2` accelerates fused E-step pose likelihood search ($N=1024, M=64$) by **34.8×–40.1×** across $D \in \{64\dots 320\}$ while eliminating `[N, M, D, H]` 4D intermediate slice buffers (**-98.1% working VRAM** at $D=320$), and accelerates M-step weighted 3D backprojection by **2.43×–3.30×** at production box sizes ($D=192\dots 320$).
> * **Consumer RDNA 4 + 64 MiB Infinity Cache Unlock (AMD Radeon RX 9070 XT)**: On a `$599` MSRP consumer Radeon RX 9070 XT (`gfx1201`), `TritonCryoEM V2` achieves **`1.207 ms` E-step / `4.358 ms` M-step** at $D=128$ and **`2.267 ms` E-step / `9.887 ms` M-step** at $D=192$ — delivering a **3.68×–4.80× full E+M iteration speedup over Tesla T4 (`Triton V2`)** (super-linear relative to the **2.25×** measured DRAM bandwidth ratio while resident inside the 64 MiB Infinity Cache) and a **31.4× full E+M iteration speedup (`128.9×` E-step, `9.05×` M-step)** over `torch-projectors` CUDA C++ on Tesla T4 at $D=192$.
> * **Formal Physical Adjointness & Real 80S Ribosome Validation**: Verified under an immutable SHA-256 hash-locked physics referee (`cryo_bench_harness.py`), `TritonCryoEM V2` achieves GPU FP32 adjointness $\varepsilon_{\text{pair}} = 9.25 \times 10^{-8}$ (`gfx1201`) and $9.15 \times 10^{-8}$ (`sm_75`) with `0.0` $k_x=0$ Hermitian boundary error. On **1,578 real experimental *Plasmodium falciparum* 80S ribosome particles (`EMPIAR-10028`)** with in-plane translations enabled (`HAS_SHIFTS=True`), independent Gold-Standard Half-Maps reach **$\text{FSC}_{0.143} = 7.23\text{ Å}$** (`7.31 Å` with $1\times$ Catmull-Rom tricubic interpolation) and **`Cross-FSC = 1.000000`** between lock-free CSR brick Gather (V2) and atomic Scatter (V1).

---

## 1. Architectural Positioning & Immutable Referee Governance

Recent cryo-EM projection libraries such as **`warpem/torch-projectors`** (which leveraged AI-assisted C++/CUDA/MPS authoring to provide fast standalone forward/backward Fourier projectors) still require C++/CUDA compilation matrices across PyTorch/CUDA ABI versions and expose unfused projection primitives that materialize $O(N \cdot M \cdot D \cdot H)$ 4D slice tensors when evaluating $M$ candidate poses across $N$ particles.

`TritonCryoEM` advances the state of the art along three orthogonal axes:
1. **Cross-Stage Register & Compact-Stream Fusion**: Fuses 3D Fourier slice interpolation, Friedel conjugate inversion ($k'_x < 0$), 2D in-plane translation phase modulation (`HAS_SHIFTS`), algebraic 2D astigmatic CTF evaluation, and Hermitian-weighted $L_2$ log-likelihood contraction without materializing 4D `[N, M, D, H]` DRAM tensors.
2. **Zero-C++-Build Cross-Vendor Portability & Microarchitectural Co-Design**: Single-source pure Python/Triton kernels dynamically isolate ROCm-specific occupancy controls (`waves_per_eu in {1, 2, 4}` when `IS_HIP=True`) from CUDA pipeline staging (`num_stages in {1, 2}` with zero `waves_per_eu` leakage when `IS_HIP=False`), paired with an $O(N \cdot D^2)$ plane-to-brick CSR Gather backprojector that eliminates DC spherical-core `tl.atomic_add` serialization.
3. **Physics-Invariant Referee Isolation**: Mathematical derivation and kernel synthesis (**Astra**, `SPEC.md`) were strictly isolated from physical acceptance testing (**Carbon**, `cryo_bench_harness.py`) via cryptographic SHA-256 locks established prior to kernel optimization:

| Locked Artifact | Role | SHA-256 Digest | Status |
|---|---|---|---|
| `SPEC.md` | Mathematical & coordinate specification | `5F6AE2E81EE062DF4F41460E4EBF95DD0517C899934F7938EC83C1A3A3CDBCEE` | Verified Intact |
| `cryo_bench_harness.py` | Independent adjoint, chiral $SO(3)$ & FSC referee | `746AA49B5557EF12256AE3F6024CCF1AA3E92BF278699DA1B50929B1B5872162` | Verified Intact |
| `01_probe_roofline.py` | Cross-platform cache/DRAM & GEMM Roofline probe | `A855E008844EA96BD3DC21196A32C1C058DB02540E150CB58712C096F52B0EEF` | Verified Intact |
| `HARDWARE_FACTS.md` | Local RX 9070 XT baseline hardware dossier | `210911BF5469FF9E9887B09A143E83C25C3EAC7C77313C44D53DF46FD7CADE94` | Verified Intact |
| `hardware_probe.json` | Local RX 9070 XT measured Roofline JSON | `DED5E1A39787498BA8C006D78D70E6BAB95D75C369B7D2F2BA656EFE34750DA5` | Verified Intact |

---

## 2. Cross-Platform Hardware Roofline & Power Telemetry

| Hardware Metric | AMD Radeon RX 9070 XT (`gfx1201`) | NVIDIA Tesla T4 (`sm_75`, Colab Free) | Ratio (`9070 XT / T4`) |
|---|---|---|---|
| Architecture & Compute Units | RDNA 4, 64 CUs (32 WGPs), Native Wave32 | Turing, 40 SMs, Warp32 | 1.60× SMs/CUs |
| VRAM & Bus Width | 16 GiB GDDR6 (256-bit, 2505 MHz) | 15 GiB GDDR6 (256-bit) | 2.00× Spec DRAM BW |
| Last-Level On-Chip Cache | **64 MiB Infinity Cache** | **4 MiB L2 Cache** | **16.0× On-Chip Cache** |
| **Measured 8 MiB Copy Peak (In-Cache)** | **`1,144.29 GB/s`** (Torch) / `1,109.73 GB/s` (Triton) | **`234.42 GB/s`** (Triton; already > 4 MiB L2) | **4.88× Effective 8 MiB BW** |
| **Measured 512 MiB Copy Peak (DRAM)** | **`546.35 GB/s`** (Triton) / `508.70 GB/s` (Torch) | **`243.27 GB/s`** (Torch) / `236.59 GB/s` (Triton) | **2.25× Measured DRAM BW** |
| **Measured $4096^3$ GEMM (FP32 / FP16)** | `14.27 TFLOPS` / `116.21 TFLOPS` | `4.09 TFLOPS` / `22.55 TFLOPS` | 3.49× FP32 / 5.15× FP16 |
| **Board Power & Boost Clock** | `292.3 W` mean loaded (`368 W` peak, `3311 MHz` GFX) | `70.0 W` TDP limit (Driver `580.82.07`) | 4.18× Mean Watts |
| **Reference Hardware Cost** | **`$599` MSRP** (`~$699` street) | `$2,299` launch MSRP (`~$750` secondary) | **0.26× MSRP** |
| **Software Stack** | PyTorch `2.13.0a0+rocm7.13`, Triton `3.7.0` | PyTorch `2.15.0+cu132`, Triton `3.9.0` | Zero kernel code edits |

### Extended 7-GPU (8-System) Bare-Metal + Cloud Matrix (`APU -> 4 -> 32 -> 64 -> 72 -> 96 MiB` L2/LLC Ladder)

Community one-click benchmark kits verified under the identical SHA-256 referee (`746AA49B...`) expand our Roofline matrix to **seven GPU models (8 independent systems) spanning five distinct GPU generations** (archived in [`benchmarks/results/`](../benchmarks/results/)):

| GPU Platform | Arch & SMs/CUs | On-Chip L2/LLC | Measured 8 MiB Cache BW | Measured 512 MiB DRAM BW | Sampled Avg / Peak Power | `D=192` V2 E / M (ms) | `D=192` Iter/s per `$1k` MSRP | GPU FP32 Adjoint $\varepsilon_{\text{pair}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **AMD Radeon 780M (Laptop iGPU)** | RDNA 3 `gfx1103` (12 CUs) | Shared APU | — | — | ~15–35 W APU | `14.872 / 105.969` | Laptop Integrated | Verified |
| **NVIDIA Tesla T4** | Turing `sm_75` (40 SMs) | `4 MiB` | `234.42 GB/s` | `243.27 GB/s` | `70 W` TDP | `7.996 / 36.775` | `9.7` (`$2,299`) | `9.15e-8` |
| **NVIDIA RTX 4060 Ti 8GB** | Ada `sm_89` (34 SMs) | `32 MiB` | `1,493.53 GB/s` | `248.92 GB/s` | `80.1 W` / `155.4 W` (`2805 MHz`) | `3.685 / 30.561` | `73.2` (`$399`) | `3.90e-8` |
| **NVIDIA RTX 4080 16GB (Win11)** | Ada `sm_89` (76 SMs) | `64 MiB` | `1,351.82 GB/s` | `585.52 GB/s` | `320 W` TDP | `4.306 / 21.794` (`15.12 ms` Graph; `10.07 ms` V1) | `55.1` V2G / `86.6` V1 (`$1,199`) | `9.34e-8` |
| **AMD Radeon RX 9070 XT** | RDNA 4 `gfx1201` (64 CUs) | `8+64 MiB` | `1,144.29 GB/s` | `546.35 GB/s` | `292.3 W` / `368.0 W` (`3311 MHz`) | **`2.267 / 9.887`** | **`137.4` (`$599`)** | `9.25e-8` |
| **NVIDIA RTX 4090 24GB (Win11)** | Ada `sm_89` (128 SMs) | `72 MiB` | `2,114.06 GB/s` | `894.29 GB/s` | `141.5 W` / `300.0 W` (`2775 MHz`) | **`3.046 / 5.087`** (`6.37 ms` Graph) | `76.9` (`$1,599`) | `9.17e-8` |
| **NVIDIA RTX 5090 32GB (Linux cu128)** | Blackwell `sm_120` (170 SMs) | `96 MiB` | **`4,037.02 GB/s`** | **`1,530.33 GB/s`** | `281.6 W` / `489.2 W` (`2940 MHz`) | **`1.457 / 5.357`** | `73.4` (`$1,999`) | `3.95e-8` |
| **NVIDIA RTX 5090 32GB (Win11 cu132)** | Blackwell `sm_120` (170 SMs) | `96 MiB` | `1,263.38 GB/s` | `1,382.60 GB/s` | `250.4 W` / `536.1 W` (`2902 MHz`) | **`1.679 / 3.989`** (`5.02 ms` Graph) | `88.3` (`$1,999`) | `9.25e-8` |

* **`Triton V2` CSR Gather Dominance on `RTX 4090` & `RTX 5090 (cu132)`**: At production box sizes ($D \ge 192$), lock-free CSR Brick Gather (`V2`) beats `V1` Atomic Scatter on **both** `RTX 4090` (`D=320` M-step: `12.90 ms` V2 vs `22.08 ms` V1, **`1.71×`**) and `RTX 5090 cu132` (`D=320` M-step: `9.57 ms` V2 vs `15.12 ms` V1, **`1.58×`**; CUDA Graph full $320^3$ E+M = **`13.01 ms`**). Furthermore, upgrading from `cu128` to **`CUDA 13.2` (`cu132`)** accelerates `RTX 5090` `V2` M-step by **33%–49%**! See [`ROADMAP.md`](ROADMAP.md) for upcoming `v0.2.0` NVIDIA Split-K & hybrid dispatch optimizations.

* **16 GiB Desktop Comparison (`RX 9070 XT` [`8 MiB L2 + 64 MiB IC`] vs `RTX 4080` [`64 MiB L2`])**: Both GPUs carry 16 GiB VRAM on a 256-bit bus (`546.35` vs `585.52 GB/s` measured DRAM). On fused E-step pose search, RX 9070 XT (`$599`) beats RTX 4080 (`$1,199`) by **1.43×–1.90×** across all 5 box sizes (aided by RDNA 4 Wave32 occupancy and unsplit `(16,32,32)` 2D tile reuse vs Split-K `(4,8,128)` selected at 76 SMs). On M-step, NVIDIA Ada's in-L2 hardware `atomicAdd` favors `triton_v1` Scatter at small/medium boxes (`5.76 ms` vs `9.89 ms` at $D=192$), converging to near-parity at $D=320$ (`27.88 ms` V1 vs `28.41 ms` V2) where **`RX 9070 XT V2` wins combined E+M (`35.19 ms` vs `40.01 ms` eager / `38.87 ms` CUDA Graph)** at half the MSRP!
* **Laptop Integrated APU Validation (`AMD Radeon 780M`, RDNA 3 `gfx1103`)**: Zero-modification execution on a thin-and-light laptop APU (`PyTorch 2.14+rocm10.1`, `Triton 3.8`) completes all 5 box sizes up to $D=320$ with 100% pose accuracy and only `1.99 GiB` peak shared RAM — outperforming datacenter **Tesla T4 CUDA C++ (`torch-projectors`)** by **17.3×–21.2× on E-step** and **3.16×–3.63× on full E+M iterations** ($D=192\dots 320$, including a **1.11× faster M-step** at $D=320$: `295.05 ms` vs `327.78 ms`)!
* **Pure Cache Isolation (`RTX 4060 Ti` vs `Tesla T4`)**: Although RTX 4060 Ti's 128-bit bus has virtually identical measured DRAM bandwidth to Tesla T4 (`248.92` vs `243.27 GB/s`, `1.02×`), its **32 MiB L2** accelerates direct 3D volume lookups (`triton_v1` E-step) by **`3.52×` ($D=128$)** and **`5.50×` ($D=192$)** while $V_{\text{ref}} \le 32\text{ MiB}$, before hitting its 128-bit DRAM ceiling at $D \ge 256$ (`64.5 MiB`). Furthermore, eliminating `[N, M, D, H]` 4D slice intermediates (`25.16 GiB -> 486 MiB`) enables an **8 GiB RTX 4060 Ti** to execute $D=320$ E-M refinement without OOM.
* **Consumer Hardware Democratization (`RX 9070 XT` vs `RTX 5090`)**: At $D=192$, the `$599` RX 9070 XT achieves **56.1% of the absolute E+M iteration throughput** of the `$1,999` flagship RTX 5090 (`82.3` vs `146.8 iter/s`) at **30% of the MSRP**, yielding **1.87× higher throughput per `$1,000` hardware budget** (`137.4` vs `73.4 iter/s/$1k`). Full 5-box metrics for all 5 GPUs (80 rows) are archived in [`benchmarks/MULTI_GPU_MATRIX.md`](../benchmarks/MULTI_GPU_MATRIX.md).

---

## 3. Table 1 — Main Cross-Vendor & Multi-Backend Experimental Matrix

All timings are measured via warmed-up `torch.cuda.Event` under the locked referee (`N = 1,024` noisy astigmatic-CTF particles at $\text{SNR}=0.2$, `M = 64` candidate $SO(3)$ poses, asymmetric chiral ground-truth volume). Every row below passed **100.00% exact $SO(3)$ pose recovery ($\theta_{\text{err}} = 0.0000^\circ$)** and identical 3D $\text{FSC}_{0.143}$ (`0.968–0.988` Nyquist).

| Box $D$ (3D Vol) | GPU Platform | Backend Suite | E-Step Avg (ms) | E-Step (`MPose/s`) | E-Step DRAM % | M-Step Avg (ms) | M-Step (`kSlices/s`) | Graph E+M (ms) | Working VRAM E / M (MiB) | E+M Iter/s per `$1k` MSRP | E+M Iter/s per `100 W` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | Tesla T4 | `pytorch_ref` | 48.827 | 1.34 | 0.2% | 61.844 | 16.56 | — | 44.4 / 31.0 | 3.9 | 12.9 |
| **64** (`1.03 MiB`) | Tesla T4 | `torch_projectors` (C++) | 34.134 | 1.92 | 0.3% | 4.157 | 246.30 | — | 44.4 / 73.4 | 11.4 | 37.3 |
| **64** (`1.03 MiB`) | Tesla T4 | `triton_v1` | 2.855 | 22.95 | 3.4% | 1.884 | 543.64 | 4.473 | 2.8 / 1.6 | 91.8 | 301.5 |
| **64** (`1.03 MiB`) | Tesla T4 | **`triton_v2`** | **0.894** | **73.31** | **11.0%** | 8.012 | 127.80 | 5.816 | 19.0 / 33.2 | 48.8 | 160.4 |
| **64** (`1.03 MiB`) | **RX 9070 XT** | `pytorch_ref` | 19.686 | 3.33 | 0.2% | 82.277 | 12.45 | — | 44.4 / 33.8 | 16.4 | 3.4 |
| **64** (`1.03 MiB`) | **RX 9070 XT** | `triton_v1` | 0.778 | 84.28 | 5.6% | 10.483 | 97.68 | 11.337 | 2.8 / 1.6 | 148.3 | 30.4 |
| **64** (`1.03 MiB`) | **RX 9070 XT** | **`triton_v2`** | **0.376** | **174.16** | **11.5%** | **1.479** | **692.45** | **1.343** | 19.0 / 32.6 | **899.9** | **184.4** |
| **128** (`8.12 MiB`) | Tesla T4 | `pytorch_ref` | 134.112 | 0.49 | 0.3% | 114.919 | 8.91 | — | 183.6 / 141.7 | 1.7 | 5.7 |
| **128** (`8.12 MiB`) | Tesla T4 | `torch_projectors` (C++) | 122.778 | 0.53 | 0.3% | 24.745 | 41.38 | — | 182.7 / 296.2 | 2.9 | 9.7 |
| **128** (`8.12 MiB`) | Tesla T4 | `triton_v1` | 14.250 | 4.60 | 2.7% | 11.808 | 86.72 | 25.926 | 10.6 / 12.8 | 16.7 | 54.8 |
| **128** (`8.12 MiB`) | Tesla T4 | **`triton_v2`** | **3.064** | **21.39** | **12.6%** | 22.090 | 46.36 | **17.135** | 78.0 / 134.4 | 17.3 | 56.8 |
| **128** (`8.12 MiB`) | **RX 9070 XT** | `pytorch_ref` | 49.279 | 1.33 | 0.3% | 167.915 | 6.10 | — | 183.8 / 149.4 | 7.7 | 1.6 |
| **128** (`8.12 MiB`) | **RX 9070 XT** | `triton_v1` | 2.232 | 29.36 | 7.7% | 45.029 | 22.74 | 47.637 | 10.6 / 12.2 | 35.3 | 7.2 |
| **128** (`8.12 MiB`) | **RX 9070 XT** | **`triton_v2`** | **1.207** | **54.30** | **14.2%** | **4.358** | **234.96** | **4.575** | 78.0 / 134.4 | **300.0** | **61.5** |
| **192** (`27.28 MiB`) | Tesla T4 | `pytorch_ref` | 304.364 | 0.22 | 0.3% | 424.195 | 2.41 | — | 412.3 / 345.6 | 0.6 | 2.0 |
| **192** (`27.28 MiB`) | Tesla T4 | `torch_projectors` (C++) | 292.174 | 0.22 | 0.3% | 89.469 | 11.45 | — | 412.3 / 667.2 | 1.1 | 3.7 |
| **192** (`27.28 MiB`) | Tesla T4 | `triton_v1` | 50.886 | 1.29 | 1.7% | 36.396 | 28.14 | 80.775 | 23.4 / 41.0 | 5.0 | 16.4 |
| **192** (`27.28 MiB`) | Tesla T4 | **`triton_v2`** | **7.996** | **8.20** | **10.9%** | **36.775** | **27.84** | **40.820** | 173.7 / 313.7 | 9.7 | 31.9 |
| **192** (`27.28 MiB`) | **RX 9070 XT** | `pytorch_ref` | 130.244 | 0.50 | 0.3% | 279.155 | 3.67 | — | 412.3 / 344.9 | 4.1 | 0.8 |
| **192** (`27.28 MiB`) | **RX 9070 XT** | `triton_v1` | 5.196 | 12.61 | 7.4% | 103.313 | 9.91 | 108.625 | 23.4 / 42.0 | 15.4 | 3.2 |
| **192** (`27.28 MiB`) | **RX 9070 XT** | **`triton_v2`** | **2.267** | **28.92** | **17.1%** | **9.887** | **103.57** | **12.477** | 173.7 / 313.7 | **137.4** | **28.1** |
| **256** (`64.50 MiB`) | Tesla T4 | `torch_projectors` (C++) | 576.198 | 0.11 | 0.3% | 154.684 | 6.62 | — | 734.7 / 1187.2 | 0.6 | 2.0 |
| **256** (`64.50 MiB`) | Tesla T4 | **`triton_v2`** | **15.350** | **4.27** | **10.0%** | **63.124** | **16.22** | **76.576** | 310.7 / 581.9 | 5.5 | 18.2 |
| **256** (`64.50 MiB`) | **RX 9070 XT** | `triton_v1` | 9.245 | 7.09 | 7.4% | 188.117 | 5.44 | 197.484 | 41.2 / 96.8 | 8.5 | 1.7 |
| **256** (`64.50 MiB`) | **RX 9070 XT** | **`triton_v2`** | **4.100** | **15.98** | **16.7%** | **16.220** | **63.13** | **18.321** | 310.7 / 581.8 | **82.2** | **16.8** |
| **320** (`125.78 MiB`) | Tesla T4 | `torch_projectors` (C++) | 897.486 | 0.07 | 0.3% | 327.784 | 3.12 | — | 1147.3 / 1918.0 | 0.4 | 1.2 |
| **320** (`125.78 MiB`) | Tesla T4 | **`triton_v2`** | **25.806** | **2.54** | **9.3%** | **99.478** | **10.29** | **125.200** | 486.2 / 944.7 | 3.5 | 11.4 |
| **320** (`125.78 MiB`) | **RX 9070 XT** | `triton_v1` | 15.029 | 4.36 | 7.1% | 286.111 | 3.58 | 300.471 | 64.4 / 188.9 | 5.5 | 1.1 |
| **320** (`125.78 MiB`) | **RX 9070 XT** | **`triton_v2`** | **6.779** | **9.67** | **15.8%** | **28.412** | **36.04** | **34.039** | 486.5 / 944.7 | **47.5** | **9.7** |

### Infinity Cache Box-Size Phase-Transition Analysis ($D = 64 \to 320$)
1. **Direct 3D Reference Half-Volume Cache Thermometer (`triton_v1` E-step)**: Because `triton_v1` performs $N \times M = 65,536$ random trilinear 3D lookups directly against `V_ref` (`[D, D, D/2+1]`), its `RX 9070 XT / Tesla T4` speedup directly traces last-level cache residency:
   * At $D=64$ (`1.03 MiB`, fits **both** T4's `4 MiB` L2 and RX 9070 XT's `64 MiB` Infinity Cache): speedup is **`3.67×`**.
   * At $D=128$ (`8.12 MiB`, spills T4's `4 MiB` L2, 100% resident in RX 9070 XT's `64 MiB` Infinity Cache): speedup jumps to **`6.38×`**.
   * At $D=192$ (`27.28 MiB`, 6.8× beyond T4 L2, still 100% resident in `64 MiB` Infinity Cache): speedup surges to **`9.79×`** (and peaks at **`10.76×`–`12.29×`** near the `64 MiB` boundary).
2. **Co-Designed `triton_v2` Phase Relaxation**: `triton_v2` deduplicates the $M=64$ candidate slice projections once per pose and contracts compact `[N, 3, KP]` particle features against `[M, 2, KP]` slices, while replacing M-step atomic Scatter with CSR brick Gather. On **M-step & full E+M iterations**, RX 9070 XT achieves a **super-linear `5.42×` ($D=64$) and `5.07×` ($D=128$) M-step speedup** (`2.26×–2.41×` bandwidth-normalized microarchitectural gain over the `2.25×` measured DRAM bandwidth ratio!), gradually relaxing to **`3.89×` ($D=256$, `64.5 MiB`)** and **`3.50×` ($D=320$, `125.8 MiB`)** once both cards spill last-level cache into GDDR6 DRAM.

---

## 4. Table 2 — Microarchitectural Co-Design Ablation, ISA Register Telemetry & Referee Bug Interceptions

### 4.1 Stepwise Operator & Microarchitectural Ablation (RX 9070 XT `gfx1201`, $N=1024, M=64$)

| Optimization Mechanism | Target Stage | Measured Effect ($D=128$ / $D=192$ / $D=320$) | Hardware & Mathematical Mechanism |
|---|---|---|---|
| **1. Cross-Stage Register Fusion + Algebraic Quadratic CTF (`V1` vs `pytorch_ref`)** | E-Step | `49.28 -> 2.23 ms` (**22.1×**) at $D=128$<br>`130.24 -> 5.20 ms` (**25.1×**) at $D=192$ | Eliminates `[N, M, D, H]` 4D tensor (`4.06–25.16 GiB` saved); hoists 8 per-particle quadratic CTF coefficients (`axx, axy, ayy, a4, b2, phi, amp, wa`) out of inner frequency loop, removing `atan2` & `cos(2(θ-α))`. |
| **2. 2D Morton Frequency Order + Pose-Deduplicated Feature Contraction (`V2` vs `V1`)** | E-Step | `2.232 -> 1.207 ms` (**1.85×**) at $D=128$<br>`5.196 -> 2.267 ms` (**2.29×**) at $D=192$<br>`15.029 -> 6.779 ms` (**2.22×**) at $D=320$ | Projects `V_ref` only $M=64$ times along a 2D Morton Z-order curve (clustering 3D trilinear corner accesses in Infinity Cache) instead of $N \times M = 65,536$ times, followed by 2D register-tiled `[BLOCK_N, BLOCK_M]` score contraction. |
| **3. $O(N \cdot D^2)$ Plane-to-Brick CSR Lock-Free Gather (`V2` vs `V1` Scatter)** | M-Step | `45.03 -> 4.36 ms` (**10.33×**) at $D=128$<br>`103.31 -> 9.89 ms` (**10.45×**) at $D=192$<br>`286.11 -> 28.41 ms` (**10.07×**) at $D=320$ | Enumerates $4^3$ target bricks along the two non-dominant plane normal axes (avoiding forbidden $O(N \cdot D^3)$ naive Gather); eliminates DC spherical-core `global_atomic_add` serialization (`0` core atomics). |
| **4. RDNA 4 `waves_per_eu` Occupancy Search (`{1, 2, 4}`)** | Autotune (`IS_HIP`) | Prevents `256`-VGPR clamp & `376–780 B` scratch spills | `.amdgcn` ELF audit (`gfx1201_triton_isa_registers.csv`, 265 compiled variants): forcing high occupancy (`waves_per_eu=4`) on 64-tap stencils induces `93–212` VGPR spills; winning autotuned V2 kernels use `waves_per_eu in {1, 2}` with **`0` VGPR spills and `0 B` scratch**. |
| **5. `24 MiB` Cache-Budgeted M-Step Batching Ablation (`round2_mstep_confirm.json`)** | M-Step Memory | Cuts $D=320$ working VRAM by **3.97×** (`944.9 -> 238.0 MiB`); latency `-3.4%` at $D=128$ (`3.87 -> 3.74 ms`), `+3.1%` at $D=320$ (`27.47 -> 28.32 ms`) | Evaluated across all 5 box sizes; retained as documented ablation rather than hardcoded default to strictly prevent box-size overfitting. |
| **6. Compile-Time `tl.constexpr` Hooks (`HAS_SHIFTS`, `CUBIC`)** | All V2 Kernels | **0 extra VGPRs / 0 instructions** when disabled | Static codegen audit (`round2_default_codegen_audit.json`) confirms `HAS_SHIFTS=False` prunes all FP64 modular phase instructions; 172/172 offline `sm_75` variants compile cleanly with max shared memory `4,096 B` (`<< 48 KiB`). |
| **7. CUDA / HIP Graph Multi-Step Capture** | E+M Loop | T4 $D=128$: `25.15 -> 17.14 ms` (**1.47×**)<br>9070 XT $D=64$: `1.86 -> 1.34 ms` (**1.38×**) | Eliminates Python/driver launch overhead at small box sizes ($D \le 128$); converges to `~1.0×` at $D \ge 192$ where GPU execution dominates. |

### 4.2 `.amdgcn` ISA Register & Scratch Telemetry (`benchmarks/hw_telemetry/gfx1201_triton_isa_registers.csv`)

| Compiled Kernel (`gfx1201`, Wave32) | Workgroup Size | VGPRs | SGPRs | VGPR Spills | Scratch (Bytes) | Shared / LDS (Bytes) | `global_atomic_add` Insts |
|---|---:|---:|---:|---:|---:|---:|---:|
| `_project_kernel_v2` (winning `linear`) | 128–256 | 68–96 | 38–46 | **0** | **0** | 0 | **0** |
| `_estep_pack_v2` (`HAS_SHIFTS=False/True`) | 256 | 42–64 | 36–44 | **0** | **0** | 0 | **0** |
| `_estep_scores_v2` (winning 2D tile) | 256 | 92–148 | 48–62 | **0** | **0** | 2,048–4,096 | **0** |
| `_brick_gather_v2` (`4×4×4` CSR Gather) | 64 (`num_warps=2`) | 128–164 | 64–86 | **0** | **0** | 0 | **0** |
| `_backproject_kernel` (V1 Atomic Scatter) | 128–256 | 72–94 | 42–54 | **0** | **0** | 0 | **24** (DC contention bottleneck) |

### 4.3 Boundary & Conjugate Defects Intercepted by Formal Adjointness Referee
1. **Upstream `warpem/torch-projectors v0.13.1` Self-Conjugate $c=0$ Factor-of-2 Defect (`SPEC.md §10.2`)**: Our CPU FP64 / GPU FP32 adjointness test ($\langle \mathcal{P}V, Y \rangle_{\mathbb{R},2} = \langle V, \mathcal{P}^*Y \rangle_{\mathbb{R},3}$) revealed that when interior 2D frequencies ($\beta=2$) scatter onto the four self-conjugate 3D points on the $k_x=0$ plane (`(0,0,0), (0,D/2,0), (D/2,0,0), (D/2,D/2,0)`), `torch_projectors.backproject_2d_to_3d_forw` skips the conjugate partner write (`r_eff2 == r_eff && d_eff2 == d_eff`), depositing $a y$ instead of $2 a \mathrm{Re}(y)$ and violating strict adjointness unless corrected by our exact $O(1)$ closed-form boundary fix (`eps_pair = 5.67e-7` after fix on T4).
2. **$1\times$ Catmull-Rom Tricubic Boundary Crossing ($q_x \ge 0$ with $i_x - 1 = -1$)**: During V2 Round 2 verification (`round2_validation_audit.json`), per-point Friedel folding before $4\times 4\times 4$ stencil expansion would mis-fold the $e_x = -1$ tap whenever $0 \le q_x < 1$; folding **each of the 64 stencil corners individually** and weighting `G_den` by $|a|$ (preventing negative Catmull-Rom lobes from violating `G_den >= 0`) achieved exact GPU FP32 adjointness ($\varepsilon_{\text{pair}} = 3.52 \times 10^{-8}$) across all 25 validation regimes.

---

## 5. Phase 3 — Real Macromolecular Validation on EMPIAR-10028 (*P. falciparum* 80S Ribosome)

To validate biological reconstruction fidelity beyond synthetic phantoms, we executed a strict Gold-Standard Half-Map local $SO(3)$ refinement and 3D reconstruction pipeline (`benchmarks/validate_empiar10028_ribosome.py`) on **1,578 real experimental cryo-EM particles** from **EMPIAR-10028** (`Particles/MRC_1901/001..017_particles_shiny_nb50_new.mrcs`, 300 kV, $C_s = 2.0\text{ mm}$, $1.34\text{ Å/px}$ downsampled via exact centered Fourier crop to $D=192$, `apix = 2.5125 Å/px`, Nyquist `5.025 Å`, `27.28 MiB` half-volume 100% resident in RX 9070 XT's 64 MiB Infinity Cache) with **`HAS_SHIFTS=True`** active.

| Structural Biology Validation Metric | Measured Value on RX 9070 XT (`gfx1201`) | Physical & Algorithmic Significance |
|---|---|---|
| **Independent Half-Set Partition** | `789` Half-Set A (even) + `789` Half-Set B (odd) | Zero shared micrographs/particles or reference cross-talk |
| **Local $SO(3)$ E-M Refinement (3 Rounds from Perturbed Poses)** | Pose median error: **`3.43° → 2.62° → 1.89° → 1.51°`**<br>Half-Map $\text{FSC}_{0.143}$: **`10.09 Å → 9.53 Å → 8.84 Å → 8.47 Å`** | Closed-loop `triton_estep_pose_search` + `triton_mstep_backproject` with `shifts` active |
| **Consensus Gold-Standard Half-Map $\text{FSC}_{0.143}$ (`linear`)** | **`7.23 Å`** ($\text{FSC}_{0.5} = 9.69\text{ Å}$) | Sub-nanometer secondary-structure regime from only 789 particles/half |
| **Consensus Gold-Standard Half-Map $\text{FSC}_{0.143}$ (`1x cubic`)** | **`7.31 Å`** (`Cross-FSC linear vs cubic = 0.9964`) | Validates $1\times$ Catmull-Rom tricubic without $2\times$ zero-padding cache blowup |
| **Cross-FSC (`Triton V2 Gather` vs `Triton V1 Scatter`)** | **`1.000000`** (min shell FSC `= 1.000000`) | Machine-precision equivalence between lock-free Gather and atomic Scatter on real data |
| **$k_x = 0$ Hermitian Plane Phase Discrepancy** | **`0.000°`** (`rel_l2 = 0.0`) | Zero central-section seam or Hermitian conjugate artifact |
| **Guinier Amplitude Decay B-Factor ($18\text{–}6\text{ Å}$)** | **`253.3 Å²`** ($\text{slope} = -63.33\text{ Å}^2$) | Clean physical high-frequency envelope without gridding collapse |
| **M-Step Reconstruction Wall Time (789 particles/half)** | **`18.2 ms` / half-set** (`linear`, `HAS_SHIFTS=True`) | >43,000 experimental $192^2$ shifted+CTF slices backprojected per second |
| **Compliant `.mrc` Output Contract** | `voxel_size = (2.5125, 2.5125, 2.5125) Å`, `origin = (0, 0, 0)` | Direct alignment in UCSF ChimeraX (`render_chimerax_80S.cxc`) & PyMOL (`.pse`) |

### 5B. Full 93,650-Particle Native `360×360` (`1.34 Å/px`) Reconstruction & Large-Box ($D \to 1024^3$) Scaling
* **Full-Dataset `EMPIAR-10028` (`93,650` curated particles across all 1,079 archived stacks, $D=360, 1.34\text{ Å/px}$) on RX 9070 XT**:
  * **Pure GPU Kernel Compute**: **`0.85 s`** (Fused E-step, $M=64$) + **`20.77 s`** (CSR Gather M-step) = **`21.62 s` combined E+M** (`26.45 s` including 2D `rfft2`).
  * **Resolution & Atomic Validation**: Chen et al. (2013) phase-randomized (`< 7.0 Å`, 2-shell transition guard) **`FSC_true = 3.35 Å`** (tight-masked `3.34 Å`, unmasked `3.72 Å`); automatic $C_{\text{ref}}$ weighted Guinier sharpening **`B_auto = -139.7 Å²`** ($R^2 = 0.975$); external map-to-map **`FSC_0.143 = 3.17 Å`** (`FSC_0.5 = 3.62 Å`) vs. published RELION **EMD-2660**; canonical Watson–Crick rRNA base pairs (**PDB 3J79** Chain A) and headless **Coot 1.3.3** RSR aromatic rings (`Phe50`/`Trp51`, `0.526 Å` RMS shift, `+2.62%` mean map density).
* **Trading Saved VRAM/Time for Ultra-Large Boxes ($D = 360 \to 1024^3$) & Fourier Oversampling** (`benchmarks/results/largebox_and_oversampling_gfx1201.json`):
  * Single 16 GiB RX 9070 XT executes $D=540$ ($1.5\times$, $\varepsilon_{\text{pair}} = 5.77\times 10^{-7}$, `1.26 / 1.71 GiB` peak VRAM), $D=720$ ($2.0\times$ RELION `pad=2`, $\varepsilon_{\text{pair}} = 3.61\times 10^{-8}$, `2.58 / 3.55 GiB` vs. `126.9 GiB` unfused 4D tensor), and **$D=1024$** (`5.31 / 7.54 GiB` at $N=128, M=64$ vs. `256.5 GiB` unfused 4D tensor).
  * On a 2,947-particle native $360 \times 360$ ablation, both $1\times$ Catmull–Rom tricubic (`4.479 Å`) and $1.5{\times}$ (`540³`, `4.481 Å`) / $2.0{\times}$ (`720³`, `4.482 Å`) trilinear oversampling + $\mathrm{sinc}^2$ gridding correction improve external `FSC_0.143` vs. **EMD-2660** from `4.596 Å` (`+0.12 Å`), with $1.5\times$ already saturating the peripheral anti-aliasing gain (`OuterCC: 0.4105 → 0.4131`) at $2.37\times$ lower 3D voxel memory.

---

## 6. Publication Figures Inventory

All figures are generated reproducibly via `python benchmarks/generate_paper_figures.py` and `python benchmarks/run_coot_refinement_and_atomic_figure.py` at 300 DPI (`.png` + vector `.pdf`) under the unified `dopely_retro_blues` color profile (`figures/article_style.triton_cryoem.v1.json`):

1. **`figures/fig1_overview_and_80S_ribosome.png`**: Verification-isolated dual-agent synthesis & cross-platform Triton compilation diagram, RX 9070 XT reconstructed **EMPIAR-10028 80S ribosome** ($D=192$ sub-stack, `50 Å` scale bar) & locked-camera Half-Maps A/B, and $\text{FSC}_{0.143} = 7.23\text{ Å}$ + local $SO(3)$ convergence curves.
2. **`figures/fig_workflow_comparison.png`**: Visual comparison of conventional modular 4D-materializing E-step / atomic-scatter M-step pipelines versus TritonCryoEM's zero-materialization Morton stream and lock-free $4^3$ CSR brick-gather backprojection.
3. **`figures/fig2_cross_vendor_bridge_and_roofline.png`**: Cross-vendor throughput bridge across discrete/datacenter GPUs on E-step and M-step, alongside measured 8 MiB Cache / 512 MiB DRAM bandwidth hierarchy and throughput per `$1,000` MSRP.
4. **`figures/fig3_infinity_cache_phase_transition.png`**: Multi-GPU cache-tier scaling across $D \in \{64, 128, 192, 256, 320\}$ (`4–96 MiB` L2 / Infinity Cache) and working VRAM compression eliminating 4D slice intermediates.
5. **`figures/fig4_full94k_80S_atomic_fit_and_guinier.png`**: Full 93,650-particle native $D=360$ (`1.34 Å/px`) 80S ribosome reconstruction (`FSC_true = 3.35 Å`, `B_auto = -139.7 Å²`, combined E+M `21.62 s`), canonical Watson–Crick rRNA base-pair H-bonds (**PDB 3J79**), headless **Coot 1.3.3** refined `Phe50`/`Trp51` aromatic rings, and external cross-FSC against **EMD-2660**.
