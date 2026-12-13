# TritonCryoEM Benchmarks & Cryo-EM Pipelines (`benchmarks/`)

**[Back to English README](../README.md) | [返回中文主页](../README_ZH.md)**

## Categorized Directory Layout

- **`cryoem/` — Experimental Cryo-EM Dataset Pipelines**
  - [`cryoem/build_empiar10028_compact_ext4.py`](cryoem/build_empiar10028_compact_ext4.py) — Builds circular-masked scaled-FP16 compact particle caches (`45.5 GiB → 16.5 GiB`) for `EMPIAR-10028`.
  - [`cryoem/run_empiar10028_closed_loop_v2.py`](cryoem/run_empiar10028_closed_loop_v2.py) — Full 93,396-particle 80S ribosome local `Refine3D` + 1D `CtfRefine` (`3.125 Å`) and 6-stage `12.0°`-perturbed multi-scale refinement (`3.260 Å`).
  - [`cryoem/run_gpcr_10786_membrane.py`](cryoem/run_gpcr_10786_membrane.py) — Streaming reconstruction and perturbed-pose detergent-micelle suppression ablation on the ~135 kDa Class A GPCR complex (`EMPIAR-10786`, `3.712 Å`).
  - [`cryoem/run_abinitio_empiar10028_bridge.py`](cryoem/run_abinitio_empiar10028_bridge.py) & [`cryoem/benchmark_polar_pka_synthetic.py`](cryoem/benchmark_polar_pka_synthetic.py) — Zero-prior white-noise 80S *ab-initio* reconstruction (`3.05°` median pose error) and 8-point `PDB 1ATP` Polar-Ring 1D FFT vs. `hipBLASLt` Cartesian scaling benchmark.
  - [`cryoem/run_remaining_v020_pipeline.py`](cryoem/run_remaining_v020_pipeline.py) — Subprocess-isolated checkpoint resume controller for multi-stage WSL2 ROCm runs.
  - [`cryoem/validate_empiar10028_ribosome.py`](cryoem/validate_empiar10028_ribosome.py) & [`cryoem/reconstruct_empiar10028_full_360.py`](cryoem/reconstruct_empiar10028_full_360.py) — `v0.1` `D=192` subset and single-pass `D=360` consensus 80S ribosome pipelines.
  - [`cryoem/run_coot_refinement_and_atomic_figure.py`](cryoem/run_coot_refinement_and_atomic_figure.py) — Local `Coot 1.3.3` real-space refinement and atomic density figure generator.
- **`plotting/` — Figure Generators & Summary Aggregators**
  - [`plotting/render_v020_workflow_schematic.py`](plotting/render_v020_workflow_schematic.py) — Generates the 4-panel `v0.2.0` cryo-EM workflow schematic (`figures/v020/fig_v020_refinement_workflow.png`).
  - [`plotting/render_v020_triad_figures.py`](plotting/render_v020_triad_figures.py) — Renders the 300-DPI multi-panel `EMPIAR-10028` and `EMPIAR-10786` validation figures (`figures/v020/`).
  - [`plotting/generate_paper_figures.py`](plotting/generate_paper_figures.py) — Renders the core operator & Roofline figures (`figures/fig1..fig3` & `fig_workflow_comparison.png`).
  - [`plotting/update_readme_v020.py`](plotting/update_readme_v020.py) — Synchronizes the biological benchmark & runtime tables in `README.md` / `README_ZH.md` from saved JSON reports.
  - [`plotting/summarize_4gpu_matrix.py`](plotting/summarize_4gpu_matrix.py) — Aggregates per-GPU benchmark JSONs into `results/MULTI_GPU_MATRIX.md`.
- **`scripts/` — Portable Operator Runners & Telemetry Probes**
  - [`scripts/run_portable_benchmark.sh`](scripts/run_portable_benchmark.sh) & [`scripts/run_colab_t4_bridge.sh`](scripts/run_colab_t4_bridge.sh) — 1-command 5-box (`D = 64..320`) cross-vendor operator benchmark runners.
  - [`scripts/benchmark_dispatch.py`](scripts/benchmark_dispatch.py) & [`scripts/probe_gpu_telemetry.py`](scripts/probe_gpu_telemetry.py) — Per-device `V1/V2` M-step calibration and GPU clock/power snapshot utilities.
- **`results/` — Verified Multi-GPU Benchmark JSONs & Logs**
  - Verified 5-box (`D = 64..320`) and large-box (`D = 360..1024`) logs across 8 GPU models (9 systems, 2018–2026), summarized in [`results/MULTI_GPU_MATRIX.md`](results/MULTI_GPU_MATRIX.md).
- **`hw_telemetry/` & `audits/` — Hardware ISA & Codegen Telemetry**
  - `.amdgcn` register/spill dumps, live GPU clock/power traces, and offline CUDA compilation audits.
