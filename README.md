# TritonCryoEM (`v0.2.3`)

**English | [中文文档 (README_ZH.md)](README_ZH.md) | [Preprint PDF (v0.2.3)](paper/TritonCryoEM_v023_Preprint.pdf) | [Full Benchmarks & API](docs/V023_BENCHMARKS_AND_API.md) | [RELION Bridge](docs/RELION_BRIDGE.md) | [AI Agents (AGENTS.md)](AGENTS.md) | [Roadmap](docs/ROADMAP.md)**

[![Preprint PDF](https://img.shields.io/badge/Preprint_PDF-v0.2.3-8B1E3F.svg)](paper/TritonCryoEM_v023_Preprint.pdf)
[![Version 0.2.3](https://img.shields.io/badge/version-0.2.3-2E6A9B.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-004B87.svg)](LICENSE)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093950.svg)](https://doi.org/10.5281/zenodo.25093950)
[![Maps & wwPDB](https://img.shields.io/badge/Zenodo_Maps_%26_wwPDB-10.5281%2Fzenodo.25140511-1678C2.svg)](https://doi.org/10.5281/zenodo.25140511)
[![GPU: ROCm | CUDA | XPU | Metal](https://img.shields.io/badge/GPU-ROCm_%7C_CUDA_%7C_XPU_%7C_Metal-C78A49.svg)](docs/APPLE_SILICON.md)
[![AI Agents & Autograd](https://img.shields.io/badge/PyTorch_Autograd_%7C_Agent_JSON_API-5E4B8B.svg)](AGENTS.md)

**Pure-Python, zero-C++ GPU operators and end-to-end single-particle cryo-EM reconstruction across AMD ROCm, NVIDIA CUDA, Intel XPU, and Apple Silicon Metal.**

Reconstructs de novo 80S ribosome (**3.12 Å**, 48 min on RX 9070 XT / 21 min on RTX 5090), Class A GPCR (**3.58 Å**, 34.5 min), and 52 kDa streptavidin (**2.64 Å**, 7.5 min P1–P3) in **~4 GiB VRAM**, with native RELION 3.0–5 integration, exact-adjoint PyTorch autograd, and a verified JSON AI-agent interface (**2.88× pass@1, −55.3% API cost**).

https://github.com/user-attachments/assets/9119e98e-e77c-4317-9235-103c42c84886

<sub><em>89-second explainer: tiled register E-step (25.16 GiB → 486 MiB) and lock-free 4³ brick-CSR M-step (10× faster on RX 9070 XT).</em></sub>

---

## Quick Start

```bash
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git && cd TritonCryoEM
pip install -e ".[dev]"

# 1. Verify environment with 4 synthetic particles (CPU, no data download)
python -m pytest -q tests/test_empiar10028_example.py

# 2. Probe available backends (ROCm / CUDA / XPU / MPS / CPU)
triton-cryoem-agent probe
```

Platform-specific setup: [Apple Silicon Metal](docs/APPLE_SILICON.md) (no Triton required) · [Intel Arc XPU](docs/INTEL_XPU.md) · [Windows / Linux ROCm & CUDA](#platform-specific-installation).

<details>
<summary><strong>For AI / Autonomous Agents</strong> — minimal-token JSON CLI (<code>triton-cryoem-agent</code>), schemas &amp; skills (see <code>AGENTS.md</code>)</summary>

1. **Do not reinvent kernels or dump bulk data:** Never hand-code 3D Fourier slicing, backprojection, 2D CTF, micelle deflation, or FSC, and never `cat` binary `.mrc`/`.mrcs` stacks or bulk `data_particles` `.star` rows into context.
2. **Use the verified JSON CLI (`triton-cryoem-agent`) or `triton_cryoem.autograd` directly** (exit codes: `0` success, `2` failed STAR audit, `1` invalid input/runtime error; `run` defaults to dry-run — add `--execute` to run):

```bash
triton-cryoem-agent primitives                                                           # exact verified API signatures (trust, don't dump source)
triton-cryoem-agent schema                                                               # machine-readable 6-tool JSON schema (works outside checkout)
triton-cryoem-agent probe                                                                # detect ROCm / CUDA / XPU / MPS / CPU
triton-cryoem-agent inspect  --star-path data.star                                       # safe metadata + micelle check
triton-cryoem-agent audit    --star-path data.star                                       # half-set leakage (incl. hard links) & CTF audit
triton-cryoem-agent run      --mode refine --in-parts data.star --in-3dref ref.mrc --out-dir out/
triton-cryoem-agent evaluate --half1 out/half1.mrc --half2 out/half2.mrc                 # grid check + Chen 2013 gold-standard FSC
```

3. **Load only one file matching your task:** [AGENTS.md](AGENTS.md) · [agent_kit/tools_schema.json](agent_kit/tools_schema.json) · Ops: [`cryoem-autonomous-ops`](skills/cryoem-autonomous-ops/SKILL.md) · Autograd: [`differentiable-cryoem`](skills/differentiable-cryoem/SKILL.md) · Kernels: [`triton-kernel-contract`](skills/triton-kernel-contract/SKILL.md).

</details>

---

## Headline Results (`v0.2.3`)

| Benchmark | Setup | Runtime & Peak VRAM | Key Result | Repro / Doc |
|---|---|---|---:|---|
| **80S Ribosome** (`EMPIAR-10028`) | 93k ptcls, `C1`, zero-prior white noise, 1× RX 9070 XT | `47m 53s` · `4.08 GiB` | **3.12 Å** (`CC_mask 0.663` rigid `3J79+3J7A`) | [docs/EMPIAR_10028.md](docs/EMPIAR_10028.md) |
| **Class A GPCR** (`EMPIAR-10786`) | 60k ptcls, `C1`, Rank-5 micelle `Π_n`, HTTP streamed | `34m 33s`* · `3.77 GiB` | **3.58 Å** (`CC_mask 0.848` vs `EMD-24572`) | [docs/EMPIAR_10786.md](docs/EMPIAR_10786.md) |
| **Streptavidin 52 kDa** (`EMPIAR-10335`) | 11k ptcls, `D2`, 4 px synthetic jitter (P1–P3) | `7m 29s` · `1.96 GiB` | **2.64 Å** (`4.00 → 0.29 px`, `6J6K CC 0.807`) | [docs/EMPIAR_10335.md](docs/EMPIAR_10335.md) |
| **3-Platform 80S Replication** | Same code, 0 kernel edits: `9070 XT` / `RTX 5090` / `780M+CPU` | `48m` / `21m` / `12.7h` | **0.010 Å spread** (`3.119–3.129 Å`) | [Preprint Fig. 6](paper/TritonCryoEM_v023_Preprint.pdf) |
| **Exact-Adjoint Autograd** (`autograd.py`) | RTX 4090 (`D=128, N=512`), 65° missing cone & micelle 3DVA | `4.27 ms` · `220 MiB` | **CC 0.909 → 0.970** · **3DVA \|r\| 0.407 → 1.000** | [Preprint Fig. 7](paper/TritonCryoEM_v023_Preprint.pdf) |
| **AI-Agent Interface** (`CryoAgentBench-8`) | 4 open-weight models × `K=3` (192 paired runs) | `1.68×` faster · `−55.3%` cost | **pass@1: 25% → 71.9%** (`95%` on ops) | [Preprint Fig. 8](paper/TritonCryoEM_v023_Preprint.pdf) |

<sub>*Pure compute (`35m 01s` including Stage 0 + Phase 1 hand-over). Autograd and agent benchmarks are controlled synthetic suites. Maps, half-maps, and official wwPDB OneDep PDFs are archived at Zenodo [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511). Full 8-GPU operator matrix, wwPDB validation table, and native 1024³ scaling: [docs/V023_BENCHMARKS_AND_API.md](docs/V023_BENCHMARKS_AND_API.md) · [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) · [MULTI_GPU_MATRIX.md](benchmarks/results/MULTI_GPU_MATRIX.md).</sub>

<table>
  <tr>
    <td width="50%"><img src="figures/v020/fig_v023_80S_blind_pdb_validation.png" alt="80S Ribosome 3.12 A"/><br/><sub><b>80S Ribosome (3.12 Å, 47m 53s, 4.08 GiB)</b> — Zero-prior blind C1 map & rigid 3J79+3J7A fit.</sub></td>
    <td width="50%"><img src="figures/v020/fig_v023_gpcr_10786_blind_pdb_validation.png" alt="Class A GPCR 3.58 A"/><br/><sub><b>Class A GPCR (3.58 Å, 34m 33s, 3.77 GiB)</b> — Blind Rank-5 micelle deflation & raw slices.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="paper/fig7_v023_differentiable_en.png" alt="Exact-adjoint differentiable operators"/><br/><sub><b>Exact-Adjoint Autograd</b> — 65° missing-cone L-BFGS (CC 0.970) & micelle-free 3DVA (|r|=1.000).</sub></td>
    <td width="50%"><img src="paper/fig8_v023_agent_interface_en.png" alt="CryoAgentBench-8 evaluation"/><br/><sub><b>CryoAgentBench-8 (192 runs)</b> — 2.88× pass@1 (95% ops), 2.13× fewer tokens, −55.3% cost.</sub></td>
  </tr>
</table>

---

## Core Capabilities

- **Core GPU Operators (`triton_cryoem/kernels.py`, `metal/`)**: Compact-slice tiled E-step eliminates `[N, M, D, H]` 4D buffers (**25.16 GiB → 486 MiB** at $D=320$, scaling natively to **$1024^3$ within 7.54 GiB**); lock-free $4^3$ brick-CSR gather M-step removes DC-origin `atomicAdd` serialization (**10× faster** on RX 9070 XT). [Active operator equations](docs/V023_ACTIVE_OPERATORS.md) · [Full Python API](docs/V023_BENCHMARKS_AND_API.md)
- **[Per-device tuning for hard assignments](docs/HARD_EM_AUTOTUNE.md)** — Use `AutoHardEM` to time and cache a complete E → argmin → M pass for a shared rotation bank. Preview candidates offline and calibrate on the target GPU.
- **RELION 3.0–5 Bridge (`triton-cryoem-relion`)**: Reads STAR optics groups and Euler angles directly; supports 6 GUI *External* modes (`class2d`, `abinitio`, `global`, `refine`, `blind`, `reconstruct`) plus the official `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` hook across ROCm, CUDA, MPS, and CPU. [Full RELION guide](docs/RELION_BRIDGE.md)
- **Exact-Adjoint PyTorch Autograd (`triton_cryoem/autograd.py`)**: Differentiable `project_3d_to_2d`, `backproject_2d_to_3d` (CSR FP32 / Op-8 FP64 / tricubic), cubic symmetry folding, and Friedel-real Rank-5 micelle deflation (`micelle_deflate_residual`) with exact Parseval half-spectrum weighting (`gradcheck` PASS, adjoint error $\le 8.25\times 10^{-9}$). [Autograd skill](skills/differentiable-cryoem/SKILL.md)
- **AI-Agent JSON Interface (`triton-cryoem-agent`)**: Deterministic JSON CLI with packaged 6-tool schema, physical stack-slice duplicate detection, half-map/mask grid validation, dry-run preflight auditing, and Chen 2013 gold-standard FSC. [AGENTS.md](AGENTS.md) · [tools_schema.json](agent_kit/tools_schema.json)

### Minimal Usage Examples

```bash
# RELION external reconstruct hook (keep orientation search in RELION)
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
# Then pass --external_reconstruct to relion_refine

# Or run any full/single stage via RELION External job CLI
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job006_blind/ --mode blind --sym C1 --micelle off --defocus_polish 1 --devices auto
```

```python
import torch
from triton_cryoem.autograd import project_3d_to_2d, parseval_real_inner_2d

# One synthetic view. Set device to "cuda" for CUDA or ROCm.
device = "cpu"
v = torch.randn(16, 16, 16, device=device)
volume_half_fft = torch.fft.rfftn(torch.fft.fftshift(v)).requires_grad_()
rotations = torch.eye(3, device=device)[None]
shifts_px = torch.tensor([[0.25, -0.5]], device=device)
ctf_params = torch.tensor([[12000., 12500., 0., 0.0197, 2.7e7, 0.1, 1.5, 0., 0.]], device=device)
particles = torch.fft.rfft2(torch.randn(1, 16, 16, device=device))

pred = project_3d_to_2d(volume_half_fft, rotations, ctf_params=ctf_params, shifts=shifts_px)
residual = pred - particles
loss = parseval_real_inner_2d(residual, residual)
loss.backward()  # exact Parseval-weighted gradient on volume_half_fft
```

---

## Benchmarks & Hardware Support

- **Four GPU vendors (zero C++):** AMD `ROCm` (`Vega 20` / `RDNA 3` / `RDNA 4` / `CDNA`), NVIDIA `CUDA` (`Turing`–`Blackwell`), Intel `XPU` ([Arc B580](docs/INTEL_XPU.md)), and Apple Silicon ([native Metal shaders on M2 Pro, `MPS_FALLBACK=0`](docs/APPLE_SILICON.md)).
- **Time your own GPU (~3 min):** Run the standalone [1-click community benchmark kit](friend_benchmark_kit/README.md) (`D = 64…320` + adjoint check) and submit via [GPU Benchmark Submission](../../issues/new?template=gpu_benchmark_submission.yml).

---

<details id="platform-specific-installation">
<summary><strong>Platform-specific installation (CUDA, ROCm Linux/Windows, Apple Silicon, Intel XPU)</strong></summary>

- **NVIDIA CUDA (`sm_75`–`sm_120`):** `pip install "torch>=2.4" "triton>=3.0" numpy && pip install -e ".[dev]"`
- **AMD ROCm (Linux / WSL2):** `pip install --pre torch triton --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/ && pip install --no-build-isolation --no-deps -e .` (use `gfx110X-all` for RDNA 3).
- **AMD ROCm (native Windows, RX 9070 XT):** Install `torch[device-gfx1201]==2.9.1+rocm7.13.0` from `https://repo.amd.com/rocm/whl-multi-arch/`, `triton-windows==3.9.0.post30`, set `$env:CC` to Triton's bundled `tcc.exe`, and `pip install --no-deps -e .`.
- **Apple Silicon (arm64 macOS):** Native Metal shaders ship inside the wheel (no Triton required); see [docs/APPLE_SILICON.md](docs/APPLE_SILICON.md).
- **Intel Arc XPU:** PyTorch XPU + Triton XPU setup and Arc B580 dispatch rules are in [docs/INTEL_XPU.md](docs/INTEL_XPU.md).
- Full tested hardware matrix & Python operator API walkthrough: [docs/V023_BENCHMARKS_AND_API.md](docs/V023_BENCHMARKS_AND_API.md).

</details>

<details>
<summary><strong>Agent CLI input integrity, exit codes & grid validation details</strong></summary>

- **Exit codes & preflight auditing:** `triton-cryoem-agent` exits with `0` on success, `2` on a failed STAR audit, and `1` on invalid input or a runtime error. A metadata-only audit can warn about missing stacks — check `summary.missing_stack_count` before relying on physical file identity. Reconstruction, refinement, global, and blind stages audit on dry-run and require stack files on `--execute`.
- **Stack resolution & half-set identity:** Relative stack paths resolve against the STAR directory, its parents, and the working directory (use absolute paths if ambiguous). Hard links to the same stack slice share particle identity. Without `_rlnRandomSubset`, automatic splitting uses STAR-relative paths and slice indices (retain `_rlnRandomSubset` to reproduce an earlier split).
- **Map evaluation & XPU fallback:** `evaluate` requires distinct half-map files and an optional mask on the exact same isotropic grid (axes, origins, grid starts); `--apix` supplies missing sampling, while conflicting headers must be fixed first. On XPU-only systems, RELION stages fall back to CPU with a warning and reject explicit unsupported XPU requests.

</details>

<details>
<summary><strong>Scope & Limitations (Research Prototype)</strong></summary>

- **Curated single-class ($K=1$) inputs:** Figures 1–3 start from pre-curated particle stacks; motion correction, particle picking, CTF estimation, `Class3D`, and multi-body refinement are currently outside scope (expected from RELION or similar tools).
- **Controlled synthetic suites:** The 65° missing-cone L-BFGS, micelle-suppressed 3DVA, and `CryoAgentBench-8` evaluations use controlled synthetic data with exact ground truth.
- **No head-to-head compiled RELION 5 / cryoSPARC wall-clock race yet:** Operator speedups are measured against chunked PyTorch + `warpem/torch-projectors`, atomic-scatter `V1`, and `hipBLASLt`.
- **Raw ~50 kDa Stage 0 remains open:** Streptavidin (Fig. 2) evaluates Phase 1–3 under 4 px synthetic jitter; community radial pre-centering (`PR #9`) lifts uncentered P1 pass rate from `12–13/20` to `15–17/20`, while full blind Stage 0 remains under development.
- **Pending full-stack benchmarks:** Full 80S end-to-end timings on Apple Metal / Intel XPU (operators, RELION synthetic jobs, and EMPIAR-10335 Phase 1 are verified), multi-GPU scaling timings (49 tests pass), and Radeon 780M driver MES timeout at L4.

</details>

<details>
<summary><strong>Recent <code>v0.2.x</code> patches (<code>PR #1</code>–<code>#12</code>), test runner & repository map</strong></summary>

- **Merged patches (`PR #1`–`#12`):** Native Apple Silicon Metal backend (`#4`), Intel Arc B580 XPU support (`#3`), unified portable Q49 Phase 1 runner across `mps`/`xpu`/`cuda` (`#11`), even-box fractional-shift rFFT Hermitian boundary fix (`#6`), optional half-set-independent radial pre-centering (`#9`), dual-process test isolation (`#10`), and half-set physical slice integrity, map-grid validation & standalone wheel agent schema packaging (`#12`). Full notes: [docs/PATCHES_V02X.md](docs/PATCHES_V02X.md) · [docs/ROADMAP.md](docs/ROADMAP.md).
- **Run test suite:** `python benchmarks/scripts/run_tests.py -v` (runs in two Python processes to isolate the blind-refinement STAR audit hook; add `--interpreter-only` for CPU Triton interpreter verification).
- **Key directories:** `triton_cryoem/` (core Triton/Metal kernels, autograd, RELION bridge, agent API) · `docs/` (tutorials, full benchmarks/API archive, operator math) · `paper/` (preprint PDF & LaTeX) · `benchmarks/` (EMPIAR pipelines & 8-GPU telemetry) · `agent_kit/` & `skills/` (JSON schemas & agent skills).

</details>

---

## License, Citation & Acknowledgments

- **License & Archival DOIs:** Code is **MIT-licensed** (`v0.2.3`; Software Concept DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950), [`CITATION.cff`](CITATION.cff)). Reconstructed maps, half-maps, masks, and official wwPDB OneDep validation PDFs are archived under Dataset Concept DOI [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511) (**CC BY 4.0**).
- **Data & Baselines:** Built and validated on public EMPIAR datasets **EMPIAR-10028** (*P. falciparum* 80S ribosome; Wong et al., *eLife* 2014), **EMPIAR-10335** (52 kDa streptavidin; Han et al., *PNAS* 2020), and **EMPIAR-10786** (NK1R–miniGs/q70 Class A GPCR; Harris et al., *Nat. Chem. Biol.* 2022). C++/CUDA baseline comparisons use [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors) (`v0.13.1`).
- **Contributing & Contact:** Open a [GitHub issue](../../issues) or PR (`python benchmarks/scripts/run_tests.py` before submitting). Contact: Gongyu Liu · [m1yahanya.yu@gmail.com](mailto:m1yahanya.yu@gmail.com) · ORCID [`0009-0003-3700-0290`](https://orcid.org/0009-0003-3700-0290).
