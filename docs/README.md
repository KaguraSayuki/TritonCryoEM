# TritonCryoEM Documentation & Technical Reports (`docs/`)

**[Back to English README](../README.md) | [返回中文主页](../README_ZH.md)**

## Directory Contents

- **Version Roadmaps**
  - [`ROADMAP.md`](ROADMAP.md) — Release-by-release history (`v0.1.x` $\to$ `v0.2.0`) and planned `v0.2.x` / `v0.3.0` milestones (English).
  - [`ROADMAP_ZH.md`](ROADMAP_ZH.md) — 中文版本演进路线图与 `v0.2.x` / `v0.3.0` 开发计划。
- **Hardware Roofline & Kernel Architecture Reports**
  - [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) — Full cross-vendor Roofline analysis, `.amdgcn` ISA register/spill telemetry, and `v0.1` operator deep dive (English).
  - [`BENCHMARK_REPORT_ZH.md`](BENCHMARK_REPORT_ZH.md) — 跨显卡 Roofline、ISA 寄存器计数与核心算子中文详报。
  - [`V2_REPORT.md`](V2_REPORT.md) — Lock-free plane-to-brick CSR gather (`V2`) M-step design notes.
- **Formal Algebraic Proofs (`Lean 4`)**
  - [`formal_proofs/TritonCryoEM.lean`](formal_proofs/TritonCryoEM.lean) — Lean 4 verification of exact cubic-lattice point-group symmetry collapse and Friedel-real annular micelle projection identities.
