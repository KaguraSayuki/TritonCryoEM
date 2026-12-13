# TritonCryoEM Documentation & Technical Reports (`docs/`)

**[Back to English README](../README.md) | [返回中文主页](../README_ZH.md)**

## Directory Contents

- **Workflow & Operator Selection Guides**
  - [`OPERATOR_SELECTION_GUIDE.md`](OPERATOR_SELECTION_GUIDE.md) — Practical step-by-step workflow and operator recipes for large/symmetric complexes (`> 250 kDa`), small `C1` proteins (`< 100 kDa`), detergent-micelle membrane proteins, `512³–1024³` wide boxes, and multi-GPU sharding (English).
  - [`OPERATOR_SELECTION_GUIDE_ZH.md`](OPERATOR_SELECTION_GUIDE_ZH.md) — 冷冻电镜实验流程与算子选型指南（按大蛋白、小蛋白、膜蛋白、超大提取框与多卡切分轴分步推荐）。
- **Version Roadmaps**
  - [`ROADMAP.md`](ROADMAP.md) — Release-by-release history (`v0.1.x` $\to$ `v0.2.1`) and planned `v0.2.x` / `v0.3.0` milestones (English).
  - [`ROADMAP_ZH.md`](ROADMAP_ZH.md) — 中文版本演进路线图与 `v0.2.x` / `v0.3.0` 开发计划。
- **Distributed & Heterogeneous Systems Architecture**
  - [`ASYNC_HETEROGENEOUS_ARCHITECTURE.md`](ASYNC_HETEROGENEOUS_ARCHITECTURE.md) — Decoupled two-axis systems blueprint for mixed-vendor campus/lab GPU pools: centralized `Ab-Initio` M-step with local SSD particle pre-staging vs. active-sphere `FP32` error-feedback periodic-`k` `Refine3D` reduction (English).
  - [`ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md`](ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md) — 解耦式实验室异构 GPU 池双轴系统架构规范（中文版）。
- **Hardware Roofline & Kernel Architecture Reports**
  - [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) — Cross-vendor Roofline measurements, `.amdgcn` ISA register/spill telemetry, and `v0.1.2` operator analysis (English).
  - [`BENCHMARK_REPORT_ZH.md`](BENCHMARK_REPORT_ZH.md) — 跨显卡 Roofline、ISA 寄存器计数与核心算子中文详报。
  - [`V2_REPORT.md`](V2_REPORT.md) — Lock-free plane-to-brick CSR gather (`V2`) M-step design notes.
