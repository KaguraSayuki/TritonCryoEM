# TritonCryoEM Benchmarks & Cryo-EM Pipelines (`benchmarks/`)

**[Back to English README](../README.md) | [返回中文主页](../README_ZH.md)**

## Categorized Directory Layout

- **`cryoem/` — Experimental Cryo-EM Dataset Pipelines (`v0.2.0`)**
  - [`cryoem/build_empiar10028_compact_ext4.py`](cryoem/build_empiar10028_compact_ext4.py) — Builds circular-masked scaled-FP16 compact particle caches (`45.5 GiB → 16.5 GiB`) for `EMPIAR-10028`.
  - [`cryoem/run_empiar10028_closed_loop_v2.py`](cryoem/run_empiar10028_closed_loop_v2.py) — Full 93,396-particle 80S ribosome local `Refine3D` + 1D `CtfRefine` (`3.125 Å`) and 6-stage blind multi-scale refinement (`3.260 Å`).
  - [`cryoem/run_gpcr_10786_membrane.py`](cryoem/run_gpcr_10786_membrane.py) — Streaming reconstruction and blind detergent-micelle suppression ablation on the ~135 kDa Class A GPCR complex (`EMPIAR-10786`, `3.712 Å`).
  - [`cryoem/run_remaining_v020_pipeline.py`](cryoem/run_remaining_v020_pipeline.py) — Subprocess-isolated checkpoint resume controller for multi-stage WSL2 ROCm runs.
- **`plotting/` — Figure Generators & README Table Sync (`v0.2.0`)**
  - [`plotting/render_v020_workflow_schematic.py`](plotting/render_v020_workflow_schematic.py) — Generates the 4-panel `v0.2.0` cryo-EM workflow schematic (`figures/v020/fig_v020_refinement_workflow.png`).
  - [`plotting/render_v020_triad_figures.py`](plotting/render_v020_triad_figures.py) — Renders the 300-DPI multi-panel `EMPIAR-10028` and `EMPIAR-10786` validation figures (`figures/v020/`).
  - [`plotting/update_readme_v020.py`](plotting/update_readme_v020.py) — Synchronizes the biological benchmark & runtime tables in `README.md` / `README_ZH.md` from saved JSON reports.
- **`results/` — Raw Multi-GPU Benchmark JSONs & Logs**
  - Verified 5-box (`D = 64..320`) and large-box (`D = 360..1024`) logs across 8 GPU models (9 systems, 2018–2026), summarized in [`MULTI_GPU_MATRIX.md`](MULTI_GPU_MATRIX.md).
- **`hw_telemetry/` & `audits/` — Hardware ISA & Codegen Telemetry**
  - `.amdgcn` register/spill dumps, live GPU clock/power traces, and offline CUDA compilation audits.
- **`friend_returns/` — Community GPU Benchmark Submissions**
  - Community `.zip` bundles ingested via [`summarize_4gpu_matrix.py`](summarize_4gpu_matrix.py).
- **Top-Level Hardware Operator Benchmarks (`v0.1.x` Referee Suite)**
  - [`run_portable_benchmark.sh`](run_portable_benchmark.sh) / [`benchmark_dispatch.py`](benchmark_dispatch.py) — Portable 5-box operator benchmark and per-device `V1/V2` M-step calibration.
  - [`validate_empiar10028_ribosome.py`](validate_empiar10028_ribosome.py) / [`reconstruct_empiar10028_full_360.py`](reconstruct_empiar10028_full_360.py) — `v0.1` `D=192` subset and single-pass `D=360` consensus 80S ribosome pipelines.
  - [`generate_paper_figures.py`](generate_paper_figures.py) — Generates the core operator & Roofline figures (`figures/fig1..fig3` & `fig_workflow_comparison`).
