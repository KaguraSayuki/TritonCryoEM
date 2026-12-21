# TritonCryoEM Documentation & Technical Reports (`docs/`)

**[Back to English README](../README.md) | [返回中文主页](../README_ZH.md)**

## Directory Contents

- **Hands-on example · 上手教程**
  - [Reconstruct the 80S ribosome from EMPIAR-10028](EMPIAR_10028.md) · [用 EMPIAR-10028 从头重构 80S 核糖体](EMPIAR_10028_ZH.md)
- **`v0.2.3` Active Operators & Experimental Ledger**
  - [Full Benchmarks, Large-Box Scaling & Python API Reference](V023_BENCHMARKS_AND_API.md) · [完整基准测试、大盒扩展与 Python API 参考](V023_BENCHMARKS_AND_API_ZH.md) — Detailed `v0.2.0`–`v0.2.3` biological benchmarks, wwPDB validation table, 8-GPU operator matrix, $D \to 1024^3$ scaling, and Python API examples.
  - [Mathematical Implementation of the Active Operators](V023_ACTIVE_OPERATORS.md) — Equations, implementation details and benchmarks for eight processing steps.
  - [当前活跃算子数学实现](V023_ACTIVE_OPERATORS_ZH.md) — 八组算子的公式、实现细节与实验结果。
  - [Derivations for the Active Operators](V023_DERIVATIONS.md) — Concise derivations for Op-2 centering, Op-5 gradient support, Op-3/Op-6 search, Op-8 back-projection, and quantization checks.
  - [数学符号对照表 / Mathematical notation](V023_OPERATOR_NOTATION.md)
- **RELION 3.0 / 3.1 / 4 / 5 Bridge · RELION 桥接指南**
  - [`RELION_BRIDGE.md`](RELION_BRIDGE.md) — Drop-in `triton-cryoem-relion` guide covering `class2d`, `abinitio`, `global`, `refine` (soft posterior, whitening, micelle deflation, paired CtfRefine, Chen 2013 PostProcess), `reconstruct`, `blind`, and the official `--external_reconstruct` hook (English).
  - [`RELION_BRIDGE_ZH.md`](RELION_BRIDGE_ZH.md) — `triton-cryoem-relion` 完整中文使用指南（RELION External 作业、`v0.2.3` 全套模式与官方重构钩子）。
- **Workflow & Operator Selection Guides**
  - [`OPERATOR_SELECTION_GUIDE.md`](OPERATOR_SELECTION_GUIDE.md) — Practical step-by-step workflow and operator recipes for large/symmetric complexes (`> 250 kDa`), small `C1` proteins (`< 100 kDa`), detergent-micelle membrane proteins, `512³–1024³` wide boxes, and multi-GPU sharding (English).
  - [`OPERATOR_SELECTION_GUIDE_ZH.md`](OPERATOR_SELECTION_GUIDE_ZH.md) — 冷冻电镜实验流程与算子选型指南（按大蛋白、小蛋白、膜蛋白、超大提取框与多卡切分轴分步推荐）。
- **Version Roadmaps & `v0.2.x` Patch Notes · 版本路线图与补丁说明**
  - [`ROADMAP.md`](ROADMAP.md) — Release-by-release history (`v0.1.x` $\to$ `v0.2.3`) and `v0.2.x` / `v0.3.0` milestones (English).
  - [`ROADMAP_ZH.md`](ROADMAP_ZH.md) — 中文版本演进路线图与 `v0.2.x` / `v0.3.0` 开发计划。
  - [`PATCHES_V02X.md`](PATCHES_V02X.md) — Summary of merged `v0.2.x` patches (`PR #1` – `PR #11`), verification numbers, and open-problem notes (English).
  - [`PATCHES_V02X_ZH.md`](PATCHES_V02X_ZH.md) — 已合入 `v0.2.x` 补丁汇总说明（`PR #1` – `PR #11`）、实测数据与开放问题说明。
- **Cross-Platform Backend Guides · 跨平台后端指南**
  - [`INTEL_XPU.md`](INTEL_XPU.md) — Intel Arc B580 (XPU) setup, Triton operator checks, and dispatch timings.
  - [`APPLE_SILICON.md`](APPLE_SILICON.md) — Native Apple Silicon Metal operators, single-MPS RELION bridge, and Phase 1 guide.
- **Distributed & Heterogeneous Systems Architecture**
  - [`ASYNC_HETEROGENEOUS_ARCHITECTURE.md`](ASYNC_HETEROGENEOUS_ARCHITECTURE.md) — Decoupled two-axis systems blueprint for mixed-vendor campus/lab GPU pools: centralized `Ab-Initio` M-step with local SSD particle pre-staging vs. active-sphere `FP32` error-feedback periodic-`k` `Refine3D` reduction (English).
  - [`ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md`](ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md) — 解耦式实验室异构 GPU 池双轴系统架构规范（中文版）。
- **Release Governance & Automated Interface · 发布审计与自动化接口**
  - [`RELEASE_CHECKLIST.md`](RELEASE_CHECKLIST.md) — Mandatory version-sync audit checklist (`benchmarks/scripts/audit_release_versions.py`) and cold-start / multi-round steady-state benchmarking policy.
  - [`../AGENTS.md`](../AGENTS.md) & [`../agent_kit/tools_schema.json`](../agent_kit/tools_schema.json) — Minimal-token rules, JSON-schema tool contracts (`triton-cryoem-agent`), and modular `skills/` for automated cryo-EM orchestration and exact-adjoint differentiable modeling (`triton_cryoem/autograd.py`).
- **Hardware Roofline & Kernel Architecture Reports**
  - [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) — Cross-vendor Roofline measurements, `.amdgcn` ISA register/spill telemetry, and `v0.1.2` operator analysis (English).
  - [`BENCHMARK_REPORT_ZH.md`](BENCHMARK_REPORT_ZH.md) — 跨显卡 Roofline、ISA 寄存器计数与核心算子中文详报。
