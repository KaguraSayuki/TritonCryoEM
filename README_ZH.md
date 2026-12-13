# TritonCryoEM (`v0.2.1`) —— 中文说明文档

**[English README](README.md) | 中文文档 | [版本演进路线图 (docs/ROADMAP_ZH.md)](docs/ROADMAP_ZH.md) | [论文预印本 PDF（bioRxiv 形式审查中）](paper/TritonCryoEM_bioRxiv_Preprint.pdf)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1AtxKD1TFsxyppoJvQfzZQDQEpY5BNyFt)
[![代码 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093950.svg)](https://doi.org/10.5281/zenodo.25093950)
[![密度图与 wwPDB 质检报告](https://img.shields.io/badge/Zenodo_%E5%AF%86%E5%BA%A6%E5%9B%BE%E4%B8%8E_wwPDB-10.5281%2Fzenodo.25140511-1678C2.svg)](https://doi.org/10.5281/zenodo.25140511)
[![License: MIT](https://img.shields.io/badge/License-MIT-004B87.svg)](LICENSE)
[![Version 0.2.1](https://img.shields.io/badge/version-0.2.1-2E6A9B.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2E6A9B.svg)](pyproject.toml)
[![Backends: AMD ROCm & NVIDIA CUDA](https://img.shields.io/badge/Triton-AMD%20ROCm%20%7C%20NVIDIA%20CUDA-C78A49.svg)](triton_cryoem_kernels.py)
[![RELION 4/5 即插即用](https://img.shields.io/badge/RELION_4_%2F_5-%E5%8D%B3%E6%8F%92%E5%8D%B3%E7%94%A8%E6%A1%A5%E6%8E%A5-2A7B76.svg)](triton_cryoem/relion_bridge.py)

**纯 Python + OpenAI Triton 实现的冷冻电镜零先验三维从头建模（`Ab-Initio`）、三维傅里叶角度精修（`Refine3D`）、单颗粒欠焦精修（`CtfRefine`）、无锁加权三维反投影与二维（`颗粒 × 姿态`）多卡并行算子库。同一套源码无需编译 C++ 即可直接运行在 AMD（`ROCm`）与 NVIDIA（`CUDA`）显卡上。**

![图 1 — 架构总览与 EMPIAR-10028 80S 核糖体子集验证](figures/fig1_overview_and_80S_ribosome.png)
<p align="center"><sub><em>图 1 — 跨显卡 Triton 算子管线与 EMPIAR-10028 80S 核糖体（D=192）金标准双半图重构验证。</em></sub></p>

![图 2 — 全集 93,650 颗粒 EMPIAR-10028 80S 核糖体整体密度、原子模型嵌合与 Guinier 锐化](figures/fig4_full94k_80S_atomic_fit_and_guinier.png)
<p align="center"><sub><em>图 2 — 全集 93,650 颗粒 80S 核糖体单趟快速重构（3.35 Å，E+M 纯算子 GPU 合计 21.62 s）、rRNA 碱基对与芳香族侧链电子密度嵌合及自动 Guinier 锐化。</em></sub></p>

---

## `v0.2.1` 与 `v0.2.0` 核心更新

![图 3 — TritonCryoEM v0.2.1 零先验 80S 核糖体从头建模与原生二维多卡并行架构](figures/v020/fig_v021_abinitio_and_multigpu.png)
<p align="center"><sub><em>图 3 — TritonCryoEM v0.2.1：单张 RX 9070 XT 上从高斯白噪声出发的零先验 80S 核糖体从头建模（4,096 颗粒，中位姿态误差 3.05°，峰值显存仅 0.44 GiB）及原生二维（颗粒 × 姿态）多卡并行分片。</em></sub></p>

![图 4 — 39.8 kDa PKA（PDB 1ATP）上的 SO(3)/SO(2) 极坐标圆环 1D FFT 与两级 Flash-Decoding WMMA 打分基准](figures/v020/fig_polar_ring_scaling_and_kl.png)
<p align="center"><sub><em>图 4 — 39.8 kDa PKA（PDB 1ATP, D=256, 2.51 Å）上的 SO(3)/SO(2) 极坐标圆环 1D FFT 与两级 Flash-Decoding WMMA 打分：较同等精度 hipBLASLt 笛卡尔 GEMM 渐近纯打分提速 26.3×，V=16,384 全模板库常驻显存仅 0.914 GB。</em></sub></p>

- **零先验三维从头建模（`v0.2.1`，`--mode abinitio`）：** 从纯高斯白噪声出发（无参考密度图、无初始姿态先验），结合预条件频域动量随机梯度下降、频域递进（`64³ → 128³`, `R = 5 → 40`）与 Super-Fibonacci 全局 $SO(3)$ 网格 + 局部 BCC 锥搜索，在单张消费级 RX 9070 XT 上仅占 **`0.44 GiB` 峰值显存**（`19.26 min` 端到端总耗时）即可在 4,096 张真实 `EMPIAR-10028` 颗粒上完成球对称破缺：事后全局 $O(3)$ 对齐共识姿态的中位测地线误差达 **`3.05°`**（2,048 颗粒集为 `3.79°`），**`89.1%–92.0%` 的颗粒直接落入 `< 12.0°` 收敛盆地**，无缝衔接多尺度 `Refine3D`（对官方 `EMD-2660` 全盒相关系数 `0.682`，球形掩膜 `FSC_0.5 = 13.60 Å` / `FSC_0.143 = 11.84 Å`）。
- **像散 CTF 精确的 $SO(3)/SO(2)$ 极坐标圆环 1D FFT 与两级 Flash-Decoding WMMA 打分（`v0.2.1`，`polar_ring_fft.py`）：** 从商空间消去面内角 $\alpha \in SO(2)$（复杂度 $O(L^5) \to O(L^4)$），严格分离 `0..L` 奇偶交叉谐波与 `0..2L` 全带宽能量偶次谐波，融合单趟 `FP16` WMMA 合成、每方向 `Top-2` 规约与第二级 Flash-Decoding Split-`V` 流式 `FP32` LSE / `Top-16` 归并。在 `39.8 kDa` PKA（`PDB 1ATP`, `2.51 Å`, $Q=3$）的 8 点规模扫描（`N ∈ {256, 1000} × V ∈ {256, 1024, 4096, 16384}`）中，纯打分渐近斜率达 **`52.32 ns / (颗粒 · 方向)`**（`14.68 GPose·ptcl/s`, $R^2 = 0.9974$），较同等精度的 `hipBLASLt` 笛卡尔 `A=128 FP16` 基线（`1,377.32 ns`）**渐近提速 `26.3×`**；$V = 16,384$ 全谐波库实测常驻显存仅 **`0.914 GB`（`FP16`）/ `1.820 GB`（`FP32`）**，而未分块笛卡尔切片库需 `153.6–307.2 GB`（缩小 `168×–336×`；当前 $V=16,384$ 下三维极坐标模板构建约 `2.39 s` 对纯打分 `0.86 s`，将在 `v0.2.2` 通过活动半径 $R_t$ 截断、球谐 Wigner-$d$ 与 `radial-SVD` 专项压缩）。
- **原生二维（`颗粒 × 姿态`）多卡并行与激活频率球 M-step 压缩（`v0.2.1`，`triton_cryoem.distributed` 与 `--devices`）：** 同时提供单机多卡免配置 `DevicePool`（`--devices auto` 或 `cuda:0,cuda:1`）与多进程 `torchrun` `DistributedContext`：沿颗粒轴提供半空间 `(T, W)` 线性归约、厄米封闭的激活频率球紧凑传输（`ActiveFourierSphere`）及本地 `FP64` 误差反馈守恒周期规约器（`PeriodicSphereMStepReducer`）；沿姿态轴将 `10⁴–5×10⁵` 个候选旋转拆到多卡并行打分，通过结合律 **Online Log-Sum-Exp + 全局 `Top-B` 归并**仅交换千字节级摘要。*已通过 49 项自动化测试验证（含 2 / 4 进程 `Gloo` 混合拓扑与单卡多流等价测试；多张物理显卡的 NCCL/RCCL 加速比尚未在当前单卡主机上实测；面向无 NVLink 混卡局域网的解耦异构架构蓝图详见 [`docs/ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md`](docs/ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md)）。*

![图 5 — TritonCryoEM v0.2.0 冷冻电镜精修与膜蛋白处理流程示意图](figures/v020/fig_v020_refinement_workflow.png)
<p align="center"><sub><em>图 5 — TritonCryoEM v0.2.0 核心流程：多尺度局部角度精修与单颗粒欠焦精修（CtfRefine）、膜蛋白去垢剂胶束背景抑制、32 GB 台式机常驻显存 FP64 流式重构及 RELION 4/5 即插即用桥接。</em></sub></p>

- **高分辨局部角度精修（`Refine3D`）、贝叶斯姿态概率加权与单颗粒欠焦精修（`CtfRefine`）：** 在一台普通家用台式机（`16 GB RX 9070 XT + 32 GB DDR4`）上，从公开共识姿态出发结合 `0.32°` 局部角度搜索、RELION 式多姿态似然概率加权反投影（`Top-K` 软边缘化）与单颗粒一维欠焦精修，将 `EMPIAR-10028`（93,396 张 80S 核糖体颗粒）推进至 **`3.125 Å`**（金标准双半图相位随机化校正 $\mathrm{FSC}_{0.143}$）；在公开共识姿态上施加 `12.0°` 角度扰动与 `3.5 px` 平移扰动后，经 6 阶段多尺度金字塔（`128³ → 192³ → 360³`）恢复至 **`0.58°` 中位角度偏差（`3.260 Å`）**。
- **膜蛋白去垢剂胶束背景抑制与径向噪声白化：** 针对小分子量膜蛋白外围在 `16–50 Å` 低频段散射极强的去垢剂胶束壳层，在姿态打分阶段扣除低阶胶束包络并白化 `~4.5 Å` 无序脂质/烷基链散射环，避免颗粒“对齐到空胶束球而对齐错跨膜螺旋”（在 ~135 kDa A 类 GPCR **NK1R–miniGs/q70** `EMPIAR-10786` 上重构达 **`3.712 Å`**）。
- **面向 32 GB 内存台式机的常驻显存流式重构：** 圆形频率掩膜 FP16 紧凑缓存将 9.34 万张核糖体颗粒频谱从 `45.5 GiB` 压缩至 `16.5 GiB`；三维傅里叶累加器（`InVRAMAccumulator`）全程以 FP64 留在显存内累加，省去每轮迭代约 `96 GiB` 的 GPU $\leftrightarrow$ CPU PCIe 往返传输。
- **133 种点群对称性（$C_n, D_n, T, O, I$）与 `RELION 4 / 5` 即插即用集成：** 支持从 `C1` 双半图自动检测对称轴、不对称单元角度折叠、立方晶格点群无二次插值精确折叠，以及可直接挂载到 RELION GUI `External` 作业或 `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` 的命令行工具 `triton-cryoem-relion`。

各版本解决的具体问题与 `v0.2.x` / `v0.3.0` 开发计划（N 卡分发器标定与多 SM 调度、原始电影帧漂移对齐与剂量加权、高吞吐 `Class2D`/`Class3D` 颗粒筛选与构象分类、`AFIS` 多孔偏转采集光学组束倾校正）详见 [`docs/ROADMAP_ZH.md`](docs/ROADMAP_ZH.md)。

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

全部锐化密度图、未滤波金标准双半图、掩膜、保守局部实空间弛豫的 80S 原子模型（`Coot 1.3.3`，rRNA 与金属离子固定 `0.000 Å` 位移，蛋白链中位位移 `0.19 Å`）以及 **wwPDB OneDep 官方验证服务器**出具的完整 PDF 质检报告（`3J79` 60S + `3J7A` 40S）已公开归档于永久概念 DOI [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)（[首版快照 `25140512`](https://zenodo.org/records/25140512)）：

| 密度图与原子坐标组合 | 完整 80S `Phenix 2.2.1 CC_mask` | 60S / 40S 拉氏图异常率 | `Cβ` 几何偏差（合计） | 固定 rRNA 接触面碰撞分说明 |
|---|---:|---:|---:|---|
| 官方沉积 `3J79 + 3J7A` 对 `EMD-2660`（`3.20 Å`） | `0.6602` | `2.42% / 4.16%` | `92` | 文献公开基线 |
| 官方沉积 `3J79 + 3J7A` 对 **RX 9070 XT 重构图**（`3.139 Å`，零原子移动） | **`0.7051`** | `2.42% / 4.16%` | `92` | 纯密度图质量提升 |
| `Coot 1.3.3` 蛋白局部弛豫 `3J79 + 3J7A` 对 **RX 9070 XT 重构图** | **`0.7127`** | **`1.96% / 3.39%`** | **`12`** | `+0.71 / +1.04`（仍处 PDB ~50%–68% 分位） |

---

## 🔌 免改流程接入 `RELION 4 / 5`（`triton-cryoem-relion` 即插即用）

[![RELION External 作业直连](https://img.shields.io/badge/RELION_GUI-External_%E6%A0%87%E7%AD%BE%E9%A1%B5%E7%9B%B4%E8%BF%9E-004B87?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![接管 Refine3D 外部重构](https://img.shields.io/badge/Refine3D_%2F_Class3D-EXTERNAL__RECONSTRUCT_%E9%92%A9%E5%AD%90-2A7B76?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![支持 N 卡与 A 卡](https://img.shields.io/badge/%E6%98%BE%E5%8D%A1%E6%94%AF%E6%8C%81-NVIDIA_CUDA_%7C_AMD_ROCm-C78A49?style=for-the-badge)](triton_cryoem/relion_bridge.py)

> [!IMPORTANT]
> **平时习惯用 RELION 处理数据的朋友，无需折腾新框架，也不用改动上游挑颗粒、CTF 估计与 `.star` 工程目录！**
> 安装本包（`pip install -e .`）后，`triton-cryoem-relion` 原生兼容 RELION 3.1 / 4 / 5 的欧拉角、像素/埃平移原点、多光学组（Optics Groups）以及任务节点树标记（`RELION_OUTPUT_NODES.star`），可直接把 **NVIDIA 显卡或 AMD 显卡** 接入现有 RELION 工程：

```bash
# 用法一（零先验 Ab-Initio 从头生成三维初模与初始姿态）：无需任何参考模型，直接从 particles.star 起步
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job002_abinitio/ --mode abinitio --sym C1 --devices auto

# 用法二（RELION External 标签页 / 命令行快速三维重构，支持单卡与 --devices 多卡并行）
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job003_rec/ --mode reconstruct --sym C1 --devices auto \
  --batch_size 64 --oversample 1.5

# 用法三（衔接初模做局部 Refine3D + 单颗粒欠焦精修 CtfRefine）：0.32° 贝叶斯姿态加权精修 + 一维欠焦微调
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --in_3dref External/job002_abinitio/run_class001.mrc --o External/job004_refine/ \
  --mode refine --sym C1 --iterations 1 --defocus_polish 1 --devices auto

# 用法四（无缝接管原生 RELION Refine3D / Class3D 三维反投影）：设置环境变量并在 RELION 中开启 --external_reconstruct
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
```

---

## 核心 GPU 算子架构

![图 8 — 传统四维切片广播与原子写排队 vs. TritonCryoEM 紧凑切片复用分块打分与无锁 CSR 反投影](figures/fig_workflow_comparison.png)
<p align="center"><sub><em>图 8 — 核心算子架构对比：传统未融合四维广播切片张量 [N, M, D, D//2+1] 与低频原点 atomicAdd 锁排队 vs. TritonCryoEM 紧凑切片复用 + 分块 E-step 打分与无锁平面到体素块 CSR Gather M-step。</em></sub></p>

模块化可微电镜脚本（`PyTorch` + `C++/CUDA` 投影扩展）在迭代精修中有两处常见开销：一是在多角度比对（E-step）时将形状为 `[N, M, D, D//2+1]` 的四维广播切片张量写入显存（$D=320, N=1,024, M=64$ 时达 `25.16 GiB`）；二是在三维反投影（M-step）时所有中心切片均穿过低频原点（`k = 0`），导致 `atomicAdd` 原子写严重排队。

- **紧凑切片复用 + 分块 E-step 打分（`triton_estep_pose_search_v2`）：** 默认的 `v2` 路径不分配 `[N, M, D, H]` 四维广播张量，而是先按圆形掩膜将颗粒特征（预乘平移相位与像散 CTF）紧凑打包为 `[N, 3, K]`，并将 $M$ 个共享候选姿态切片抽为 `[M, 2, K]`（存储量从 $O(NMD^2)$ 降为 $O(NK + MK)$），随后在片上缓存内按二维分块完成 `[N, M]` 残差打分（完全不落共享切片的全寄存器融合核 `_estep_scores_fused_v2` 保留用于消融对比；而逐颗粒不同候选姿态的局部锥搜索 `triton_estep_local_cone` 则直接在寄存器内融合插值与打分）。在 $D=320$（$N=1,024, M=64$）下工作显存从 **`25.16 GiB` 降至 `486 MiB`（`-98.1%`）**，在同款 Tesla T4 上较分块 PyTorch + `torch-projectors` 提速 **`34.8×–40.1×`** *（注：与原生编译版 `RELION 5` HIP / CUDA 后端的同卡直接对比正在补测中）*。
- **无锁平面到体素块 CSR Gather M-step（`triton_mstep_backproject_v2`）：** 将三维傅里叶半空间划分为 $4^3$ 体素小块，通过平面到体素块的稀疏索引表（CSR）让每个线程组独占目标体素并在寄存器内无锁累加——在 RX 9070 XT 上较原子写提速 **`10.1×–10.5×`**，在 Tesla T4（$D=192\dots 320$）上较 CUDA C++ `torch-projectors` 提速 **`2.43×–3.30×`**。
- **离散伴随检验与编译期特化：** 跨全部测试显卡的正向投影与反投影实内积伴随误差 $\varepsilon_{\text{pair}} < 10^{-7}$（FP32）；可选二维平移与 $4^3$ Catmull–Rom 三次插值通过 `tl.constexpr` 在未启用时自动剪枝。

---

## 跨阵营 8 款显卡算子耗时矩阵（$N = 1,024$ 颗粒，$M = 64$ 候选姿态）

同一份 Python 算子源码通过基准测试脚本（[`cryo_bench_harness.py`](cryo_bench_harness.py)）横跨 8 款显卡（9 套系统，覆盖 AMD `Vega 20`、`RDNA 3`、`RDNA 4` 与 NVIDIA `Turing`、`Ada`、`Blackwell`）实测：

| 盒尺寸 $D$（3D 半空间） | **Tesla T4（`C++ 基线`）** | **Tesla T4（`Triton V2`）** | RX 9070 XT (`64MB` IC) | RTX 4090 (`72MB` L2) | RTX 5090 (`96MB` L2) `cu128` \| `cu132` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RTX 4060 Ti (`32MB` L2) | Instinct MI50 (`gfx906` HBM2) | Radeon 780M (`gfx1103` 核显) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `34.13 / 4.16` | `0.89 / 8.01` | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` | `0.56 / 8.58` [`1.42`] | `0.44 / 3.98` | `0.67 / 4.47` | `1.69 / 14.82` |
| **128** (`8.12 MiB`) | `122.8 / 24.8` | `3.06 / 22.1` | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` | `1.73 / 21.40` [`4.55`] | `1.62 / 13.21` | `1.94 / 10.27` | `6.30 / 46.92` |
| **192** (`27.28 MiB`) | `292.2 / 89.5` | `8.00 / 36.8` | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** | `4.31 / 21.79` [`10.07`] | `3.69 / 30.56` | `4.28 / 21.92` | `14.87 / 105.97` |
| **256** (`64.50 MiB`) | `576.2 / 154.7` | `15.4 / 63.1` | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** | `7.48 / 30.81` [`19.93`] | `6.28 / 47.61` | `7.45 / 38.49` | `33.24 / 179.47` |
| **320** (`125.78 MiB`) | `897.5 / 327.8` | `25.8 / 99.5` | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** | `11.55 / 39.19` [`40.01`] | `9.87 / 69.91` | `11.84 / 57.27` | `42.30 / 295.05` |

*注：单元格为 `E-step / M-step` 耗时（ms；首列 **`Tesla T4（C++ 基线）`** 为同卡分块 PyTorch + `torch-projectors` CUDA C++ 基线，紧邻次列即为同卡 `Triton V2` 提速对比；原始日志归档于 [`benchmarks/results/`](benchmarks/results/)）。在 **RTX 4090** 与 **RTX 5090 (`cu132`)** 上，V2 无锁 CSR Gather 在所有常用生产尺寸 $D \ge 192$ 上均优于 V1 原子写（RTX 5090 开启 CUDA Graph 后 $320^3$ 单轮 E+M 仅需 `13.01 ms`）；`$599` 的 **RX 9070 XT** 在 $D=192$ 下每千元硬件预算吞吐达 RTX 4090 的 `1.79×`；同时向下兼容 2018 年老计算卡 **Instinct MI50** 与 **Radeon 780M 轻薄本核显**（仅占 `< 2 GiB` 共享内存，反超 Tesla T4 C++ 基线 `3.16×–3.63×`）。*

---

## 16 GB 消费级显卡直跑 $1024^3$ 防 CTF 离域大框与频域超采样

在高欠焦电镜成像中，**CTF 信号离域（Delocalization）** 会将 2–3 Å 的高频干涉条纹向颗粒外围推移 $> 120\text{–}240\text{ Å}$，需要更大的颗粒提取框（$512^2\text{–}1024^2$）或 $1.5\times / 2.0\times$ 频域零填充超采样（RELION `pad=2`）来避免高频信息在框边缘被截断。省去四维切片显存后，**单张 16 GB RX 9070 XT 可直接运行至 $D = 1024^3$**：

| 盒尺寸 $D$ | 电镜应用场景（`M=64, HAS_SHIFTS=True`） | 3D 复数半空间 | 传统未融合 4D 切片缓冲 ($N=1024$) | Triton V2 E-Step 峰值显存 / 吞吐 | Triton V2 M-Step 峰值显存 / 吞吐 | 折算 9.37 万颗粒单趟 E+M |
|---:|---|---:|---:|---:|---:|---:|
| **`360³`** | 80S 核糖体 $1.0\times$ 原生盒（`1.34 Å/px`） | `179.0 MiB` | `31.8 GiB` *(爆 16G)* | **`0.48 GiB`** / `5.94 MPose-P/s` | **`0.63 GiB`** / `23.97 kSlices/s` | `~4.9 s` |
| **`512³`** | 高欠焦防 CTF 信号离域大提取框 | `514.0 MiB` | `64.2 GiB` *(爆 48G)* | **`1.11 GiB`** / `2.64 MPose-P/s` | **`1.49 GiB`** / `13.15 kSlices/s` | `~9.4 s` |
| **`540³`** | **$1.5\times$ 频域超采样** | `602.9 MiB` | `71.5 GiB` *(爆 64G)* | **`1.26 GiB`** / `2.48 MPose-P/s` | **`1.71 GiB`** / `12.80 kSlices/s` | `~9.7 s` |
| **`720³`** | **$2.0\times$ 频域超采样**（RELION `pad=2`） | `1.39 GiB` | `126.9 GiB` *(爆 80G)* | **`2.58 GiB`** / `1.40 MPose-P/s` | **`3.55 GiB`** / `7.15 kSlices/s` | `~17.4 s` |
| **`1024³`** | **超大病毒衣壳 / 极高欠焦全捕获框** ($N=128$) | **`4.01 GiB`** | **`256.5 GiB`** *(>3× H100)* | **`5.31 GiB`** / `0.42 MPose-P/s` | **`7.54 GiB`** / `2.85 kSlices/s` | `~47.1 s` |

在 2,947 张原生 $360 \times 360$ `EMPIAR-10028` 颗粒的固定姿态对比（`E = 0`）中，$1.5\times$ 超采样（$540^3$）配合 $\mathrm{sinc}^2$ 实空间网格校正即可达到与 $2.0\times$ `pad=2`（$720^3$）一致的外缘球壳密度保真度，同时节省 **`2.37×` 三维体素显存**：

| 网格模式（`2,947` 张原生 `360×360` 颗粒） | 三维频域网格 | E + M GPU（`E=0`） | 无掩膜半图 $\text{FSC}_{0.143}$ | 对齐官方 `EMD-2660` $\text{FSC}_{0.143}$ | 高频平均 $\overline{\text{FSC}}_{8\to 3.6\text{ Å}}$ | 外缘球壳 ($95\text{–}145\text{ Å}$) CC |
|---|---:|---:|---:|---:|---:|---:|
| **`1.0×` 三线性插值** | $360^3$ | **`0.60 s`** | `21.28 Å` | `4.596 Å` | `0.1829` | `0.4105` |
| **`1.0×` Catmull–Rom 三次插值** | $360^3$ | `8.49 s` | **`14.81 Å`** | **`4.479 Å` (`+0.12 Å`)** | **`0.1876`** | `0.4102` |
| **`1.5×` 超采样 + $\mathrm{sinc}^2$ 校正** | $540^3$ | **`3.57 s`** | `20.33 Å` | **`4.481 Å` (`+0.12 Å`)** | `0.1839` | **`0.4131`** |
| **`2.0×` 超采样 + $\mathrm{sinc}^2$ 校正** (`pad=2`) | $720^3$ | **`2.71 s`** | `20.34 Å` | **`4.482 Å` (`+0.12 Å`)** | `0.1832` | **`0.4131`** |

---

## ⚡ “游戏卡也能解电镜” —— 3 分钟点亮冷冻电镜显卡天梯榜！

[![查看一键测速说明](https://img.shields.io/badge/%E2%9A%A1_%E4%B8%80%E9%94%AE%E6%B5%8B%E9%80%9F%E5%B7%A5%E5%85%B7-friend__benchmark__kit%2F-004B87?style=for-the-badge)](friend_benchmark_kit/README.md)
[![提交显卡战报登上天梯](https://img.shields.io/badge/%F0%9F%8F%86_%E4%B8%8A%E4%BC%A0%E6%88%98%E6%8A%A5%E7%99%BB%E4%B8%8A%E5%A4%A9%E6%A2%AF-GitHub_Issue-2A7B76?style=for-the-badge)](../../issues/new?template=gpu_benchmark_submission.yml)
[![查看当前多卡天梯总表](https://img.shields.io/badge/%F0%9F%93%8A_%E5%BD%93%E5%89%8D%E5%A4%A9%E6%A2%AF-8_%E5%8D%A1_9_%E7%B3%BB%E7%BB%9F-C78A49?style=for-the-badge)](benchmarks/results/MULTI_GPU_MATRIX.md)

> [!TIP]
> **从轻薄本核显、退役老计算卡到宿舍里的游戏卡，看看你手头的显卡解电镜能跑多快！**
> 我们正在持续绘制跨架构消费级与工作站显卡的冷冻电镜算力天梯（片上 L2 / Infinity Cache 容量与显存带宽实测对比）。**全程无需安装 Visual Studio 或 CUDA Toolkit，不污染系统环境，3 分钟即可生成专属中文显卡战报并把你的显卡刻进开源天梯榜：**
>
> 1. **开箱即跑**：进入 [`friend_benchmark_kit/`](friend_benchmark_kit/README.md)（或在 [Releases](../../releases/latest) 下载独立测速包）：
>    - **Windows 10 / 11**：直接双击 **`Run_Benchmark_Windows.bat`**
>    - **Linux / WSL2 / 云服务器**：运行 `bash friend_benchmark_kit/run_friend_benchmark.sh`
> 2. **生成专属战报**：自动跑完五档盒尺寸（$D = 64 \dots 320$）物理伴随校验与吞吐测试，在 `results_out/` 生成 `性能测试报告_<显卡名>.md` 与 ~40 KB 的 `回传结果包_*.zip`。
> 3. **点亮天梯 & 社区致谢**：打开 [**显卡跑分结果提交表单**](../../issues/new?template=gpu_benchmark_submission.yml)，把 `.zip` 拖进去即可合入官方多卡天梯总表（特别欢迎 **RTX 4070 / 4070 Ti / 4080 SUPER、RTX 5070 / 5070 Ti / 5080、RX 7900 GRE / XTX、RX 9070、Arc 独显** 等尚未上榜型号前来踢馆！）。

---

## 快速安装（开发环境）

### 方案 A —— NVIDIA CUDA（Windows / Linux / Colab，`sm_75` 至 Blackwell `sm_120`）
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

---

## 开源许可、引用与数据致谢

- **代码、密度图归档与预印本许可声明**：仓库源代码遵循 [MIT License](LICENSE)（`v0.2.1`；软件概念 DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950)，详见 [`CITATION.cff`](CITATION.cff)）。重构出的完整三维密度图、未滤波金标准双半图、掩膜、局部弛豫坐标以及 wwPDB OneDep 官方质检 PDF 报告由 Gongyu Liu（`0009-0003-3700-0290`）独立归档于数据集总概念 DOI [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)（[首版快照 `10.5281/zenodo.25140512`](https://zenodo.org/records/25140512)，遵循 **CC BY 4.0** 协议，后续新密度图将在此概念 DOI 下按版本追加）。`v0.1.2` 核心算子基线论文预印本（[`paper/TritonCryoEM_bioRxiv_Preprint.pdf`](paper/TritonCryoEM_bioRxiv_Preprint.pdf)，已提交 bioRxiv 编号 `BIORXIV/2026/773382`，当前处于形式筛查阶段、尚未经期刊同行评审）版权归 Gongyu Liu & Ziyang Zhang 所有，单独遵循 **CC BY-NC-ND 4.0** 协议。
- **公开冷冻电镜数据集**：**EMPIAR-10028**（恶性疟原虫 80S 核糖体，Wong et al., *eLife* 2014；**EMD-2660** / **PDB 3J79, 3J7A**）与 **EMPIAR-10786**（人源 NK1R–miniGs/q70 A 类 GPCR 复合物，Harris et al., *Nat. Chem. Biol.* 2022；**EMD-24572** / **PDB 7RMI**）。
- **C++/CUDA 基线致谢**：跨阵营算子基准对比使用 [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors)（`v0.13.1`, Tegunov et al.）。
