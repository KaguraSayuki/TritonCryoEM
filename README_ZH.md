# TritonCryoEM (`v0.2.1`) —— 中文说明文档

**[English README](README.md) | 中文文档 | [算子与流程选型指南 (docs/OPERATOR_SELECTION_GUIDE_ZH.md)](docs/OPERATOR_SELECTION_GUIDE_ZH.md) | [版本演进路线图 (docs/ROADMAP_ZH.md)](docs/ROADMAP_ZH.md) | [论文预印本 PDF（bioRxiv 形式审查中）](paper/TritonCryoEM_bioRxiv_Preprint.pdf)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1AtxKD1TFsxyppoJvQfzZQDQEpY5BNyFt)
[![代码 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093950.svg)](https://doi.org/10.5281/zenodo.25093950)
[![密度图与 wwPDB 质检报告](https://img.shields.io/badge/Zenodo_%E5%AF%86%E5%BA%A6%E5%9B%BE%E4%B8%8E_wwPDB-10.5281%2Fzenodo.25140511-1678C2.svg)](https://doi.org/10.5281/zenodo.25140511)
[![License: MIT](https://img.shields.io/badge/License-MIT-004B87.svg)](LICENSE)
[![Version 0.2.1](https://img.shields.io/badge/version-0.2.1-2E6A9B.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2E6A9B.svg)](pyproject.toml)
[![Backends: AMD ROCm & NVIDIA CUDA](https://img.shields.io/badge/Triton-AMD%20ROCm%20%7C%20NVIDIA%20CUDA-C78A49.svg)](triton_cryoem_kernels.py)
[![RELION 4/5 即插即用](https://img.shields.io/badge/RELION_4_%2F_5-%E5%8D%B3%E6%8F%92%E5%8D%B3%E7%94%A8%E6%A1%A5%E6%8E%A5-2A7B76.svg)](triton_cryoem/relion_bridge.py)

**纯 Python + OpenAI Triton 实现的冷冻电镜零先验三维从头建模（`Ab-Initio`）、三维傅里叶角度精修（`Refine3D`）、单颗粒欠焦精修（`CtfRefine`）、无锁加权三维反投影与二维（`颗粒 × 姿态`）多卡并行算子库。同一份 Python 源码无需编译 C++ 即可直接运行在 AMD（`ROCm`）与 NVIDIA（`CUDA`）显卡上。**

![图 1 — 架构总览与 EMPIAR-10028 80S 核糖体子集验证](figures/fig1_overview_and_80S_ribosome.png)
<p align="center"><sub><em>图 1 — 跨显卡 Triton 算子管线与 EMPIAR-10028 80S 核糖体（D=192）金标准双半图重构验证。</em></sub></p>

![图 2 — 全集 93,650 颗粒 EMPIAR-10028 80S 核糖体整体密度、原子模型嵌合与 Guinier 锐化](figures/fig4_full94k_80S_atomic_fit_and_guinier.png)
<p align="center"><sub><em>图 2 — 全集 93,650 颗粒 80S 核糖体单趟快速重构（3.35 Å，E+M 纯算子 GPU 合计 21.62 s）、rRNA 碱基对与芳香族侧链电子密度嵌合及自动 Guinier 锐化。</em></sub></p>

---

## 近期版本更新（`v0.2.1` 与 `v0.2.0`）

![图 3 — TritonCryoEM v0.2.1 零先验 80S 核糖体从头建模与原生二维多卡并行架构](figures/v020/fig_v021_abinitio_and_multigpu.png)
<p align="center"><sub><em>图 3 — TritonCryoEM v0.2.1：单张 RX 9070 XT 上从高斯白噪声出发的零先验 80S 核糖体从头建模（4,096 颗粒，中位姿态误差 3.05°，峰值显存仅 0.44 GiB）及原生二维（颗粒 × 姿态）多卡并行分片。</em></sub></p>

![图 4 — 39.8 kDa PKA（PDB 1ATP）上的 SO(3)/SO(2) 极坐标圆环 1D FFT 与两级 Flash-Decoding WMMA 打分基准](figures/v020/fig_polar_ring_scaling_and_kl.png)
<p align="center"><sub><em>图 4 — 39.8 kDa PKA（PDB 1ATP, D=256, 2.51 Å）上的 SO(3)/SO(2) 极坐标圆环 1D FFT 与两级 Flash-Decoding WMMA 打分：较同等精度 hipBLASLt 笛卡尔 GEMM 渐近纯打分提速 26.3×，V=16,384 全模板库常驻显存仅 0.914 GB。</em></sub></p>

- **`v0.2.1` —— 零先验 `Ab-Initio` 从头建模、极坐标圆环 1D FFT（`26.3×`）与二维多卡并行算子：**
  - **`--mode abinitio`：** 从高斯白噪声直接重构 80S 初始三维模型（`64³ → 128³` 频域动量 SGD，单张 RX 9070 XT 耗时 `19.26 min`，峰值显存 `0.44 GiB`），在 4,096 张 `EMPIAR-10028` 颗粒上中位姿态误差达 **`3.05°`**（**`89.1%–92.0% < 12°`**，直接落入多尺度 `Refine3D` 收敛盆地）。
  - **`PolarRingScorer` 与对偶 Brick-CSR 模板构建（`polar_ring_fft.py`、`polar_template_builder.py`）：** 从商空间消去面内角 $\alpha \in SO(2)$，同时完整保留 `0..2L` 像散 CTF 能量谐波。在 8 个 `(N, V)` 规模点（`N ∈ {256, 1000} × V ∈ {256, 1024, 4096, 16384}`，$Q=3$，`PDB 1ATP`）上，纯打分渐近斜率达 **`52.3 ns / (颗粒 · 方向)`**（`14.68 GPose·ptcl/s`，$R^2 = 0.997$），较同等精度的 `hipBLASLt` 笛卡尔 `A=128 FP16`（`1,377.3 ns`）**渐近提速 `26.3×`**。$V = 16,384$ 时常驻谐波模板库仅占 **`0.914 GB`（`FP16`）**（未分块笛卡尔切片库需 `153.6–307.2 GB`），且与 M-step 对偶的 **Morton 微块 Brick-CSR 三维模板构建算子**（全生产核 `0` VGPR 溢出，`1.3–1.6 ms` 建索引）将 $16,384$ 视角三维模板总构建耗时从 `2.71 s` 压至 **`0.557 s`（`cubic`，纯核 `401 ms`）/ `0.329 s`（`linear`，纯核 `160 ms`）**。
  - **`triton_cryoem.distributed`：** 原生二维（`颗粒 × 姿态`）多卡分片，并内置 `ActiveFourierSphere` 激活频率球紧凑传输与 `PeriodicSphereMStepReducer` 误差反馈周期规约器（*已通过 49 项多进程 `Gloo` 与单卡多流测试；多张物理显卡的加速比尚未在当前单卡主机上实测*；无 NVLink 混卡异构池架构蓝图见 [`docs/ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md`](docs/ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md)）。

![图 5 — TritonCryoEM v0.2.0 冷冻电镜精修与膜蛋白处理流程示意图](figures/v020/fig_v020_refinement_workflow.png)
<p align="center"><sub><em>图 5 — TritonCryoEM v0.2.0 核心流程：多尺度局部角度精修与单颗粒欠焦精修（CtfRefine）、膜蛋白去垢剂胶束背景抑制、32 GB 台式机常驻显存 FP64 流式重构及 RELION 4/5 即插即用桥接。</em></sub></p>

- **`v0.2.0` —— 局部 `Refine3D`、`CtfRefine`、胶束背景抑制与 32 GB 台式机流式重构：** 在一台 `16 GB RX 9070 XT + 32 GB DDR4` 台式机上，`0.32°` 贝叶斯 `Top-K` 局部角度搜索 + 一维单颗粒欠焦精修在 `EMPIAR-10028` 上达到 **`3.125 Å`** 金标准 $\mathrm{FSC}_{0.143}$ （从施加 `12.0°` + `3.5 px` 扰动的姿态起步，经 `128³ → 192³ → 360³` 恢复至 **`3.260 Å` / `0.58°`**）。环状胶束扣除 + `~4.5 Å` 径向白化在 **NK1R–miniGs/q70**（`EMPIAR-10786`）上达到 **`3.712 Å`**；圆形掩膜 FP16 缓存（`45.5 → 16.5 GiB`）与显存常驻 FP64 累加（每轮省去 `~96 GiB` PCIe 往返）可直接接入 `RELION 4 / 5`（详见 [`docs/ROADMAP_ZH.md`](docs/ROADMAP_ZH.md)）。

---

<!-- BEGIN_V020_TRIAD -->

## 真实电镜数据集验证（80S 核糖体与 GPCR 膜蛋白）

![图 6 — EMPIAR-10028 80S 核糖体共识姿态局部精修（3.125 Å）与 12° 扰动姿态恢复（3.260 Å）](figures/v020/fig_v020_ribosome_10028_closed_loop.png)
<p align="center"><sub><em>图 6 — EMPIAR-10028 80S 核糖体：从公开共识姿态出发的局部精修（3.125 Å）与施加 12.0° / 3.5 px 扰动后的 6 阶段多尺度姿态恢复（3.260 Å）。</em></sub></p>

![图 7 — EMPIAR-10786 A 类 GPCR 膜蛋白复合物三维重构（3.712 Å）与胶束背景抑制消融](figures/v020/fig_v020_gpcr_10786_membrane.png)
<p align="center"><sub><em>图 7 — EMPIAR-10786 A 类 GPCR 膜蛋白复合物三维重构（3.712 Å）与胶束背景抑制消融。</em></sub></p>

下表分辨率均按金标准双半图高分辨率相位随机化校正（Chen et al., 2013 / RELION `PostProcess` 标准，$\mathrm{FSC}_{\mathrm{true},0.143}$）测定：

| 数据集 | 生物样品 | 对称性 | 颗粒数 | 金标准 $\mathrm{FSC}_{0.143}$ | 初始姿态起点与精修协议 |
|---|---|---|---:|---:|---|
| **EMPIAR-10028** | 恶性疟原虫 80S 核糖体（3.2 MDa） | `C1` | 93,396 | **3.125 Å** | 公开共识姿态起步 → 局部精修（0.32° 贝叶斯加权 + 单颗粒欠焦精修） |
| **EMPIAR-10028** | 恶性疟原虫 80S 核糖体（3.2 MDa） | `C1` | 93,396 | **3.260 Å** | 共识姿态施加 12.0° / 3.5 px 扰动 → 6 阶段多尺度精修恢复 |
| **EMPIAR-10786** | A 类 GPCR NK1R–miniGs/q70（~135 kDa，LMNG/GDN/CHS 胶束） | `C1` | 24,000 | **3.712 Å** | 公开姿态 → 320³ 原生网格三维重构 |

- **起点条件明确区分：** Part A 从 `EMPIAR-10028` 公开共识姿态出发执行局部角度与单颗粒欠焦精修达 **`3.125 Å`**（1.5× `540³` 超采样重构为 `3.139 Å`）；Part B 在公开共识姿态上施加 **`12.00°` 角度扰动与 `3.5 px` 平移扰动**，两个独立半集经 6 阶段多尺度精修（`128³ → 192³ → 360³`，Top-8 贝叶斯姿态加权）恢复至 **`0.58°` 中位角度偏差**与 **`3.260 Å`** 分辨率；完全不依赖任何参考图或姿态先验的白噪声从头初模重构由 `v0.2.1` `--mode abinitio` 独立验证（4,096 颗粒中位姿态误差 `3.05°`）。

### E + M GPU 耗时与端到端总耗时（Wall-Clock）

| 实测任务 | E-step GPU | M-step GPU | E + M GPU 合计 | 端到端总耗时 | 数据读取路径 |
|---|---:|---:|---:|---:|---|
| EMPIAR-10028 Part A：共识姿态局部精修 + 单颗粒欠焦精修（单轮） | 90.632 s | 20.525 s | **111.157 s** | **147.285 s** | 本地 SSD 紧凑缓存（双半集合计） |
| EMPIAR-10028 Part B：共识姿态 12° 扰动后 6 阶段精修恢复 | 1,391.621 s | 320.752 s | **1,712.373 s** | **2,267.312 s** | 本地 SSD 紧凑缓存（6 阶段工作循环合计） |
| EMPIAR-10786 GPCR：流式三维重构 | 0.000 s | 8.839 s | **8.839 s** | **570.231 s** | EBI 远端 HTTP 流式拉取（零原始栈落盘） |

| 80S 12° 扰动恢复阶段 | E-step GPU | M-step GPU | E + M GPU | 读盘与 H2D | 阶段循环总耗时 |
|---|---:|---:|---:|---:|---:|
| S1 (`D=128`) | 15.958 s | 7.500 s | 23.458 s | 3.119 s | 30.244 s |
| S2 (`D=192`) | 25.244 s | 13.723 s | 38.967 s | 4.368 s | 46.243 s |
| S3 (`D=192`) | 305.042 s | 68.384 s | 373.426 s | 15.048 s | 493.063 s |
| S4 (`D=360`) | 305.118 s | 87.994 s | 393.112 s | 25.976 s | 528.748 s |
| S5 (`D=360`) | 365.801 s | 73.756 s | 439.557 s | 32.651 s | 579.630 s |
| S6 (`D=360`) | 374.458 s | 69.395 s | 443.853 s | 37.599 s | 589.384 s |

*计时说明：核糖体全集 6 阶段累计（含初始种子重构）E+M GPU 耗时 **1,715.321 s**，工作循环总耗时 **2,275.868 s**（外层子进程隔离与阶段间 FSC 另见实验 JSON）。GPCR 主图按公开姿态远端 HTTP 流式重构（GPU 反投影 `8.839 s`，含跨洋网络下载与 CPU 2D FFT 总耗时 `570.231 s`；另含 `2,048` 颗粒三组大角度扰动除胶束消融 `20.267 s`）。*

<!-- END_V020_TRIAD -->

### 三维密度图公开归档与官方 wwPDB OneDep 质检报告（[`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)）

锐化密度图、未滤波金标准双半图、掩膜、`Coot 1.3.3` 蛋白局部弛豫坐标（rRNA 与离子固定 `0.000 Å` 位移，蛋白链中位位移 `0.19 Å`）及 **wwPDB OneDep 官方质检 PDF 报告**（`3J79` 60S + `3J7A` 40S）已公开归档于 [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)（[首版快照 `25140512`](https://zenodo.org/records/25140512)）：

| 密度图与原子坐标组合 | 完整 80S `Phenix 2.2.1 CC_mask` | 60S / 40S 拉氏图异常率 | `Cβ` 几何偏差（60S+40S） | 固定 rRNA 接触面碰撞分说明 |
|---|---:|---:|---:|---|
| 官方沉积 `3J79 + 3J7A` 对 `EMD-2660`（`3.20 Å`） | `0.6602` | `2.42% / 4.16%` | `92` | 文献公开基线 |
| 官方沉积 `3J79 + 3J7A` 对 **RX 9070 XT 重构图**（`3.139 Å`，零原子移动） | **`0.7051`** | `2.42% / 4.16%` | `92` | 纯密度图质量提升 |
| `Coot 1.3.3` 蛋白局部弛豫 `3J79 + 3J7A` 对 **RX 9070 XT 重构图** | **`0.7127`** | **`1.96% / 3.39%`** | **`12`** | `+0.71 / +1.04`（约处 PDB 50%–68% 分位） |

---

## 🔌 免改流程接入 `RELION 4 / 5`（`triton-cryoem-relion` 即插即用）

[![RELION External 作业直连](https://img.shields.io/badge/RELION_GUI-External_%E6%A0%87%E7%AD%BE%E9%A1%B5%E7%9B%B4%E8%BF%9E-004B87?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![接管 Refine3D 外部重构](https://img.shields.io/badge/Refine3D_%2F_Class3D-EXTERNAL__RECONSTRUCT_%E9%92%A9%E5%AD%90-2A7B76?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![支持 N 卡与 A 卡](https://img.shields.io/badge/%E6%98%BE%E5%8D%A1%E6%94%AF%E6%8C%81-NVIDIA_CUDA_%7C_AMD_ROCm-C78A49?style=for-the-badge)](triton_cryoem/relion_bridge.py)

> [!IMPORTANT]
> **已在用 RELION 处理项目？** 上游挑颗粒、CTF 估计与 `.star` 工程目录均无需任何改动。
> 执行 `pip install -e .` 安装后，`triton-cryoem-relion` 可直接读写 RELION 3.1 / 4 / 5 欧拉角、像素或埃平移原点及多光学组，并在 **AMD ROCm** 或 **NVIDIA CUDA** 上输出标准 `RELION_OUTPUT_NODES.star` 与任务完成标记：

```bash
# 模式 A —— 零先验 Ab-Initio 从 particles.star 直接生成初始三维模型与姿态分配
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job002_abinitio/ --mode abinitio --sym C1 --devices auto

# 模式 B —— 快速三维重构（单卡或通过 --devices 启用单机多卡工作站）
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job003_rec/ --mode reconstruct --sym C1 --devices auto \
  --batch_size 64 --oversample 1.5

# 模式 C —— 局部 Refine3D（0.32° 贝叶斯姿态加权）+ 单颗粒一维欠焦精修 CtfRefine
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --in_3dref External/job002_abinitio/run_class001.mrc --o External/job004_refine/ \
  --mode refine --sym C1 --iterations 1 --defocus_polish 1 --devices auto

# 模式 D —— 透明接管原生 RELION Refine3D / Class3D 三维反投影（--external_reconstruct）
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
```

---

## 核心 GPU 算子架构

![图 8 — 传统四维切片广播与原子写排队 vs. TritonCryoEM 紧凑切片复用分块打分与无锁 CSR 反投影](figures/fig_workflow_comparison.png)
<p align="center"><sub><em>图 8 — 核心算子架构对比：传统未融合四维广播切片张量 [N, M, D, D//2+1] 与低频原点 atomicAdd 锁排队 vs. TritonCryoEM 紧凑切片复用 + 分块 E-step 打分与无锁平面到体素块 CSR Gather M-step。</em></sub></p>

未融合的 PyTorch 电镜脚本（`PyTorch` + `C++/CUDA` 投影器）在 E-step 中会分配 `[N, M, D, D//2+1]` 四维切片缓冲（$D=320, N=1,024, M=64$ 时占 `25.16 GiB`），并在 M-step Scatter 反投影时因所有中心切片穿过 DC 原点（`k = 0`）而在 `atomicAdd` 上排队阻塞。

- **紧凑切片复用 + 分块 E-step 打分（`triton_estep_pose_search_v2`）：** `v2` 完全跳过 `[N, M, D, H]` 四维张量分配，逐颗粒一次性打包预乘平移与像散 CTF 的特征 `[N, 3, K]`，逐候选姿态抽取一次共享切片 `[M, 2, K]`（存储量 $O(NK + MK)$），再在片上缓存按分块收缩 `[N, M]` 残差（`_estep_scores_v2`；无缓冲全寄存器核 `_estep_scores_fused_v2` 保留作消融对照，`triton_estep_local_cone` 则在寄存器内直接计算逐颗粒局部锥）。$D=320$ 时工作显存从 **`25.16 GiB` 降至 `486 MiB`（`-98.1%`）**，在同款 Tesla T4 上较分块 PyTorch + `torch-projectors` 提速 **`34.8×–40.1×`** *（与原生编译版 `RELION 5` HIP/CUDA 的同卡头对头计时计划在下一步补测）*。
- **无锁 CSR Gather M-step（`triton_mstep_backproject_v2`）与离散伴随检验：** 通过平面到 $4^3$ 体素块的 CSR 索引表，每个 64 线程工作组在寄存器内独占累加所属体素块而无需内部原子锁（在 RX 9070 XT 上较原子写提速 **`10.1×–10.5×`**；在 Tesla T4 的 $D=192\dots 320$ 上较 CUDA C++ `torch-projectors` 提速 **`2.43×–3.30×`**），且在全部 8 款测试显卡上实内积 FP32 伴随误差均小于 $10^{-7}$ （未启用的二维平移与 $4^3$ 三次插值分支由 `tl.constexpr` 在编译期自动剪枝）。

---

## 跨阵营 8 款显卡算子耗时矩阵（$N = 1,024$ 颗粒，$M = 64$ 候选姿态）

同一份 Python 算子源码通过 [`cryo_bench_harness.py`](cryo_bench_harness.py) 横跨 8 款显卡（9 套系统，2018–2026，覆盖 AMD `Vega 20`、`RDNA 3`、`RDNA 4` 与 NVIDIA `Turing`、`Ada`、`Blackwell`）实测：

| 盒尺寸 $D$ (`3D Half-Vol`) | **Tesla T4（`C++ 基线`）** | **Tesla T4（`Triton V2`）** | RX 9070 XT (`64MB` IC) | RTX 4090 (`72MB` L2) | RTX 5090 (`96MB` L2) `cu128` \| `cu132` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RTX 4060 Ti (`32MB` L2) | Instinct MI50 (`gfx906` HBM2) | Radeon 780M (`gfx1103` 核显) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `34.13 / 4.16` | `0.89 / 8.01` | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` | `0.56 / 8.58` [`1.42`] | `0.44 / 3.98` | `0.67 / 4.47` | `1.69 / 14.82` |
| **128** (`8.12 MiB`) | `122.8 / 24.8` | `3.06 / 22.1` | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` | `1.73 / 21.40` [`4.55`] | `1.62 / 13.21` | `1.94 / 10.27` | `6.30 / 46.92` |
| **192** (`27.28 MiB`) | `292.2 / 89.5` | `8.00 / 36.8` | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** | `4.31 / 21.79` [`10.07`] | `3.69 / 30.56` | `4.28 / 21.92` | `14.87 / 105.97` |
| **256** (`64.50 MiB`) | `576.2 / 154.7` | `15.4 / 63.1` | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** | `7.48 / 30.81` [`19.93`] | `6.28 / 47.61` | `7.45 / 38.49` | `33.24 / 179.47` |
| **320** (`125.78 MiB`) | `897.5 / 327.8` | `25.8 / 99.5` | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** | `11.55 / 39.19` [`40.01`] | `9.87 / 69.91` | `11.84 / 57.27` | `42.30 / 295.05` |

*单元格为 `E-step / M-step` 耗时（ms；`Tesla T4（C++ 基线）` 为同卡分块 PyTorch + `torch-projectors` CUDA C++ 基线，原始 JSON 位于 [`benchmarks/results/`](benchmarks/results/)）。在 **RTX 4090** 与 **RTX 5090 (`cu132`)** 上，V2 无锁 CSR Gather 在 $D \ge 192$ 全尺寸优于 V1 原子写（RTX 5090 开启 CUDA Graph 后 $320^3$ 合计 E+M 为 `13.01 ms`）；$D=192$ 下 `$599` 的 **RX 9070 XT** 每 `$1,000` 硬件成本吞吐为 RTX 4090 的 `1.79×`，而 **Radeon 780M 轻薄本核显**（`< 2 GiB` 共享内存）亦反超 T4 C++ 基线 `3.16×–3.63×`。*

![图 9 — 跨阵营吞吐桥接与 Roofline](figures/fig2_cross_vendor_bridge_and_roofline.png)
<p align="center"><sub><em>图 9 — 跨阵营 GPU 吞吐桥接、显存带宽扩展性与每 \$1,000 硬件成本吞吐率对比。</em></sub></p>

![图 10 — 片上缓存容量相变与工作显存压缩](figures/fig3_infinity_cache_phase_transition.png)
<p align="center"><sub><em>图 10 — 五档末级片上缓存容量扩展曲线与 98.1% E-step 工作显存压缩。</em></sub></p>

---

## 16 GB 消费级显卡直跑 $D \to 1024^3$ 大提取框与频域超采样

高欠焦会将 2–3 Å 的 CTF 高频干涉条纹向径向外围推移 $> 120\text{–}240\text{ Å}$，需要更宽的提取框（$512^2\text{–}1024^2$）或 $1.5\times / 2.0\times$ 频域填充（`RELION pad=2`）以免截断离域信号；省去四维切片缓冲后，**16 GB RX 9070 XT 可直接运行至 $D = 1024^3$**：

| 盒尺寸 $D$ | 电镜应用场景（`M=64, HAS_SHIFTS=True`） | 3D 复数半空间 | 传统未融合 4D 切片缓冲 ($N=1024$) | Triton V2 E-Step 峰值显存 / 吞吐 | Triton V2 M-Step 峰值显存 / 吞吐 | 折算 9.37 万颗粒单趟 E+M |
|---:|---|---:|---:|---:|---:|---:|
| **`360³`** | 80S 核糖体 $1.0\times$ 原生盒（`1.34 Å/px`） | `179.0 MiB` | `31.8 GiB` *(爆 16G)* | **`0.48 GiB`** / `5.94 MPose-P/s` | **`0.63 GiB`** / `23.97 kSlices/s` | `~4.9 s` |
| **`512³`** | 高欠焦防 CTF 信号离域大提取框 | `514.0 MiB` | `64.2 GiB` *(爆 48G)* | **`1.11 GiB`** / `2.64 MPose-P/s` | **`1.49 GiB`** / `13.15 kSlices/s` | `~9.4 s` |
| **`540³`** | **$1.5\times$ 频域超采样** | `602.9 MiB` | `71.5 GiB` *(爆 64G)* | **`1.26 GiB`** / `2.48 MPose-P/s` | **`1.71 GiB`** / `12.80 kSlices/s` | `~9.7 s` |
| **`720³`** | **$2.0\times$ 频域超采样**（RELION `pad=2`） | `1.39 GiB` | `126.9 GiB` *(爆 80G)* | **`2.58 GiB`** / `1.40 MPose-P/s` | **`3.55 GiB`** / `7.15 kSlices/s` | `~17.4 s` |
| **`1024³`** | **超大病毒衣壳 / 宽欠焦防离域提取框** ($N=128$) | **`4.01 GiB`** | **`256.5 GiB`** *(>3× H100)* | **`5.31 GiB`** / `0.42 MPose-P/s` | **`7.54 GiB`** / `2.85 kSlices/s` | `~47.1 s` |

在固定姿态的 2,947 张 `EMPIAR-10028` 颗粒网格化对比（`E = 0`）中，$1.5\times$ 频域超采样（$540^3$）配合 $\mathrm{sinc}^2$ 实空间网格校正即可达到与 $2.0\times$ `pad=2`（$720^3$）一致的外缘球壳密度保真度，同时节省 **`2.37×` 三维体素显存**：

| 网格模式（`2,947` 张原生 `360×360` 颗粒） | 三维频域网格 | E + M GPU（`E=0`） | 无掩膜半图 $\text{FSC}_{0.143}$ | 对齐官方 `EMD-2660` $\text{FSC}_{0.143}$ | 高频平均 $\overline{\text{FSC}}_{8\to 3.6\text{ Å}}$ | 外缘球壳 ($95\text{–}145\text{ Å}$) CC |
|---|---:|---:|---:|---:|---:|---:|
| **`1.0×` 三线性插值** | $360^3$ | **`0.60 s`** | `21.28 Å` | `4.596 Å` | `0.1829` | `0.4105` |
| **`1.0×` Catmull–Rom 三次插值** | $360^3$ | `8.49 s` | **`14.81 Å`** | **`4.479 Å` (`+0.12 Å`)** | **`0.1876`** | `0.4102` |
| **`1.5×` 超采样 + $\mathrm{sinc}^2$ 校正** | $540^3$ | **`3.57 s`** | `20.33 Å` | **`4.481 Å` (`+0.12 Å`)** | `0.1839` | **`0.4131`** |
| **`2.0×` 超采样 + $\mathrm{sinc}^2$ 校正** (`pad=2`) | $720^3$ | **`2.71 s`** | `20.34 Å` | **`4.482 Å` (`+0.12 Å`)** | `0.1832` | **`0.4131`** |

---

## 安装与 Python 快速上手

### 方案 A —— NVIDIA CUDA（`sm_75` Turing 至 `sm_120` Blackwell）
```bash
pip install "torch>=2.4" "triton>=3.0" numpy
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
pip install -e ".[dev]"
```

### 方案 B —— AMD ROCm（Linux / WSL2 DXG，RDNA 3 / RDNA 4 `gfx1201` / CDNA）
```bash
pip install --pre torch triton --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/
pip install numpy pytest scipy mrcfile
pip install --no-build-isolation --no-deps -e .
```

### Python API（兼容 `warpem/torch-projectors` 坐标约定）

```python
import torch
from triton_cryoem import (
    triton_estep_pose_search,
    triton_mstep_backproject,
    wiener_reconstruct_3d,
)

D, N, M = 192, 1024, 64
H = D // 2 + 1
device = "cuda"  # NVIDIA CUDA 与 AMD ROCm 调用完全一致

# 1. 中心对齐实空间参考体 -> rfftn 三维复数半空间 [D, D, D//2+1]
real_map = torch.randn((D, D, D), device=device, dtype=torch.float32)
V_ref = torch.fft.rfftn(torch.fft.fftshift(real_map)).to(torch.complex64).contiguous()

# 2. 颗粒二维半频谱 [N, D, H]、候选旋转矩阵 [M, 3, 3]、
#    9 列 CTF 参数 [du_A, dv_A, astig_rad, lambda_A, cs_A, amp_contrast, apix_A, bfac_A2, phase_rad]
#    以及可选二维像素平移 [N, 2]
particles = torch.randn((N, D, H), device=device, dtype=torch.complex64)
R_candidates = torch.eye(3, device=device).unsqueeze(0).repeat(M, 1, 1).contiguous()
ctf_params = torch.tensor(
    [[15000.0, 15500.0, 0.35, 0.019687, 2.0e7, 0.10, 1.34, 0.0, 0.0]],
    device=device,
).repeat(N, 1).contiguous()
shifts_px = torch.zeros((N, 2), device=device, dtype=torch.float32)

# 3. 融合 E-step 姿态搜索 -> [N, M] 平方残差分数矩阵
scores = triton_estep_pose_search(
    V_ref, particles, R_candidates, ctf_params,
    shifts=shifts_px, interpolation="linear",
)
R_best = R_candidates[torch.argmin(scores, dim=1)].contiguous()

# 4. 无锁 M-step 加权三维反投影 + Wiener 滤波重建
G_num, G_den = triton_mstep_backproject(
    particles, R_best, ctf_params,
    shifts=shifts_px, interpolation="linear",
)
reconstructed_map = wiener_reconstruct_3d(G_num, G_den, regularization=1.0)
```

---

## ⚡ “游戏卡也能解电镜？” —— 3 分钟社区显卡天梯榜

[![查看一键测速说明](https://img.shields.io/badge/%E2%9A%A1_%E4%B8%80%E9%94%AE%E6%B5%8B%E9%80%9F%E5%B7%A5%E5%85%B7-friend__benchmark__kit%2F-004B87?style=for-the-badge)](friend_benchmark_kit/README.md)
[![提交显卡战报登上天梯](https://img.shields.io/badge/%F0%9F%8F%86_%E4%B8%8A%E4%BC%A0%E6%88%98%E6%8A%A5%E7%99%BB%E4%B8%8A%E5%A4%A9%E6%A2%AF-GitHub_Issue-2A7B76?style=for-the-badge)](../../issues/new?template=gpu_benchmark_submission.yml)
[![查看当前多卡天梯总表](https://img.shields.io/badge/%F0%9F%93%8A_%E5%BD%93%E5%89%8D%E5%A4%A9%E6%A2%AF-8_%E5%8D%A1_9_%E7%B3%BB%E7%BB%9F-C78A49?style=for-the-badge)](benchmarks/results/MULTI_GPU_MATRIX.md)

> [!TIP]
> **3 分钟便携显卡基准测试（`friend_benchmark_kit/`）。**
> Windows 直接双击 **`Run_Benchmark_Windows.bat`**，Linux / WSL2 运行 `bash friend_benchmark_kit/run_friend_benchmark.sh`（亦可在 [Releases](../../releases/latest) 下载独立测速包；无需安装 Visual Studio 或 CUDA Toolkit），自动测完 $D = 64 \dots 320$ 五档盒尺寸与 FP32 伴随检验，并将生成的 ~40 KB `results_out/*.zip` 拖入 [**显卡跑分结果提交表单**](../../issues/new?template=gpu_benchmark_submission.yml) 即可合入总表（尤其欢迎 **RTX 4070 / 4080 SUPER、RTX 5070 / 5070 Ti / 5080、RX 7900 XTX 与 RX 9070**）。

### 开发者测试命令

```bash
# 运行完整单元、极坐标圆环、对偶 Brick-CSR、多卡归约与仓库卫生测试套件
pytest tests/ -v

# 在本地开发环境运行五档盒尺寸核心算子基准测试
bash benchmarks/scripts/run_portable_benchmark.sh

# 从实验 JSON 报告同步刷新 README 真实数据集表格
python -B benchmarks/plotting/update_readme_v020.py --data-root /path/to/triton_cryoem_data
```

---

## 仓库目录结构

```text
triton-cryoem/
├── README.md / README_ZH.md             # 中英双语项目总览与快速上手
├── pyproject.toml                       # 纯 Python 包与命令行入口配置 (v0.2.1)
├── paper/
│   └── TritonCryoEM_bioRxiv_Preprint.pdf # 预印本手稿 (bioRxiv MS# 2026/773382, CC BY-NC-ND 4.0)
├── triton_cryoem/                       # 可导入 Python 算子包 (`import triton_cryoem`)
│   ├── kernels.py                       # 核心 Triton E-step、M-step、超采样与三维 Wiener 算子
│   ├── ab_initio.py & ab_initio_bounds.py # 零先验频域 SGD 从头建模与有限姿态库前缀界
│   ├── polar_ring_fft.py & polar_template_builder.py
│   │                                    # SO(3)/SO(2) 极坐标圆环 FFT、对偶 Brick-CSR 模板构建与 FTK 平移
│   ├── distributed.py                   # 二维多卡分片、ActiveFourierSphere 与周期 k 步 M-step 规约
│   ├── refinement_v2.py                 # 多尺度 Refine3D、贝叶斯加权、CtfRefine 与显存常驻 FP64 累加
│   ├── symmetry.py                      # 133 种点群设置、对称轴检测与立方无插值折叠
│   ├── math_tools.py                    # 去垢剂胶束抑制、径向白化与紧凑颗粒缓存
│   ├── math_tools_nextgen.py            # v0.3.0 埃瓦尔德球与构象算子 CPU 参考实现
│   └── relion_bridge.py                 # 即插即用 RELION 4/5 STAR 解析、从头建模与多卡 CLI
├── docs/                                # 选型指南、演进路线图、异构 GPU 池蓝图与 Roofline 技术报告
│   ├── OPERATOR_SELECTION_GUIDE*.md     # 按大蛋白、小蛋白、膜蛋白与超大框分步推荐的算子选型指南
│   ├── ROADMAP.md / ROADMAP_ZH.md       # 各版本里程碑及 v0.2.x / v0.3.0 开发路线
│   ├── ASYNC_HETEROGENEOUS_ARCHITECTURE*.md # 解耦式高校/实验室异构 GPU 池系统架构蓝图
│   └── BENCHMARK_REPORT.md / _ZH.md     # 完整 Roofline、ISA 寄存器遥测与算子验证详报
├── figures/                             # 统一 300-DPI 高清图集（基线图 + v020/ 子目录）
│   ├── fig1..fig4 & fig_workflow_*      # 核心算子对照、Roofline 与全栈 80S 总览图
│   └── v020/                            # v0.2.x 精修、从头建模、极坐标缩放、异构池、80S 与 GPCR 图
├── benchmarks/                          # 分类硬件与真实电镜基准测试套件
│   ├── cryoem/                          # 真实生物数据集管线 (EMPIAR-10028 80S & EMPIAR-10786 GPCR)
│   ├── plotting/                        # 出图脚本、多卡汇总器与 README 表格同步工具
│   ├── scripts/                         # 便携五档盒尺寸基准脚本与硬件功耗/频率探针
│   └── results/ & hw_telemetry/         # 8 卡 9 系统实测 JSON 日志与 ISA 寄存器遥测
├── friend_benchmark_kit/                # 免重复拷贝的一键 Windows/Linux 社区显卡测速工具
├── tests/                               # Pytest GPU 算子、对称性、数值精度与仓库卫生门禁测试
└── SPEC.md / cryo_bench_harness.py / triton_cryoem_kernels.py
                                         # 算子数学规范、五档盒尺寸校验脚本与扁平内核兼容入口
```

---

## 开源许可、引用与数据致谢

- **代码、密度图归档与预印本许可声明：** 仓库代码遵循 [MIT License](LICENSE)（`v0.2.1`；软件概念 DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950)，[`CITATION.cff`](CITATION.cff)）。重构出的三维密度图、未滤波双半图、掩膜、局部弛豫坐标及 wwPDB OneDep 官方质检 PDF 报告由 Gongyu Liu（`0009-0003-3700-0290`）独立归档于数据集概念 DOI [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)（[首版快照](https://zenodo.org/records/25140512)，**CC BY 4.0**）。`v0.1.2` 基线论文预印本（[`paper/TritonCryoEM_bioRxiv_Preprint.pdf`](paper/TritonCryoEM_bioRxiv_Preprint.pdf)；bioRxiv `BIORXIV/2026/773382`，当前处于初始形式筛查阶段、尚未经同行评审）版权归 © 2026 Gongyu Liu & Ziyang Zhang 所有（**CC BY-NC-ND 4.0**）。
- **公开冷冻电镜数据集：** **EMPIAR-10028**（恶性疟原虫 80S 核糖体，Wong et al., *eLife* 2014；**EMD-2660** / **PDB 3J79, 3J7A**）与 **EMPIAR-10786**（人源 NK1R–miniGs/q70 A 类 GPCR 复合物，Harris et al., *Nat. Chem. Biol.* 2022；**EMD-24572** / **PDB 7RMI**）。
- **C++/CUDA 基线参考：** 跨阵营 C++/CUDA 对照使用 [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors)（`v0.13.1`, Tegunov et al.）。
