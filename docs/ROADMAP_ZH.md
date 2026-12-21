# TritonCryoEM 版本演进路线图

**[English Roadmap (ROADMAP.md)](ROADMAP.md) | [v0.2.x 补丁说明 (PATCHES_V02X_ZH.md)](PATCHES_V02X_ZH.md) | [返回项目主页 (../README_ZH.md)](../README_ZH.md)**

本文档按版本分点列出 `TritonCryoEM` 每一代实际解决的结构生物学与计算瓶颈，以及近期与下一阶段的开发计划。

| 版本 | 核心定位与范围 | 状态 |
|---|---|---|
| `v0.1.0 – v0.1.2` | 跨显卡阵营 Triton 三维傅里叶核心算子、零四维切片显存、无锁 CSR 三维反投影 | 已完成 |
| `v0.2.0` | 多尺度闭环 `Refine3D`、贝叶斯姿态加权、单颗粒欠焦精修、膜蛋白胶束抑制、`RELION 4/5` 集成 | 已完成 |
| `v0.2.1` | 零先验 `Ab-Initio`、$SO(3)/SO(2)$ 极坐标 FFT（`26.3×`）与对偶 Brick-CSR 模板构建、二维多卡、Zenodo/wwPDB 归档 | 已完成 |
| `v0.2.3` | Stage 0–Phase 3 规范化活跃算子体系、单卡 `47分53秒` 零先验 `3.12 Å` 80S、`4 px` 扰动 `10335` `< 2.7 Å` 与 PDB 核验 | 已完成 |
| `v0.2.x` | 已落地 Intel XPU / Apple Metal 后端、便携 Phase 1、测试隔离与径向预居中（`#1`–`#11`）；持续攻关 Stage 0 / 自适应位移取向搜索、`radial-SVD`、Wigner `d` 与 N 卡/Blackwell 分发 | 进行中 |
| `v0.3.0` | 原始电影帧漂移对齐、`Class2D`/`Class3D`、异构实验室 GPU 池动态租约调度、`AFIS` 光学组束倾校正 | 计划中 |

---

## `v0.1.0 – v0.1.2` —— 跨显卡阵营三维傅里叶核心算子（已完成）

**已解决的核心问题：**
- **消除姿态搜索（E-step）的四维广播切片显存占用：** 在盒尺寸 $D=320$ （$N=1,024$ 张颗粒 $\times$ $M=64$ 个候选角度）下，直接广播生成 `[N, M, D, H]` 四维切片张量需 `25.16 GiB` 显存。默认 `triton_estep_pose_search_v2` 先按圆形掩膜打包紧凑颗粒特征 `[N, 3, K]` 与共享候选切片 `[M, 2, K]`（存储复杂度 $O(NK+MK)$），再做片上分块打分（全寄存器不落共享切片的 `_estep_scores_fused_v2` 保留用于消融对比；局部锥 `triton_estep_local_cone` 则直接在寄存器内融合插值与打分），工作显存降至 `486 MiB`（节省 `98.1%`），在同一张 NVIDIA Tesla T4 上较分块 `torch-projectors` 管线提速 `34.8×–40.1×`。
- **消除三维反投影（M-step）低频球心的原子写排队瓶颈：** 所有中心切片均穿过傅里叶原点（DC），传统 `atomicAdd` Scatter 反投影在此处发生严重的线程锁冲突。`triton_mstep_backproject_v2` 改用平面到 $4^3$ 体素块的无锁 CSR Gather 累加，在 AMD RX 9070 XT 上较原子写提速 `10.1×–10.5×`，在 Tesla T4（$D=192\dots 320$）上较 CUDA C++ `torch-projectors` 提速 `2.43×–3.30×`。
- **纯 Python 单一源码横跨 AMD ROCm 与 NVIDIA CUDA：** 无需配置 C++/CUDA 编译链，在 8 款显卡（横跨 AMD `Vega 20`、`RDNA 3`、`RDNA 4` 与 NVIDIA `Turing`、`Ada`、`Blackwell` 共 9 套系统）上通过严格离散伴随检验（FP32 误差 $< 10^{-7}$）。
- **在 16 GB 消费级显卡上解锁 $1024^3$ 大框防 CTF 信号离域与 $1.5\times / 2.0\times$ 频域超采样：** 省去中间四维张量后，单张 16 GB 家用显卡即可直接运行 $D = 1024^3$ 超大提取框（E/M 峰值显存仅 `5.31 / 7.54 GiB`）。

---

## `v0.2.0` —— 闭环 `Refine3D`、膜蛋白胶束抑制与 `RELION` 即插即用（已完成）

**已解决的核心问题：**
- **面向 32 GB 内存普通台式机的流式重构架构：**
  - **常驻显存双精度累加（`InVRAMAccumulator`）：** 将三维傅里叶分子 `G_num` 与分母 `G_den` 以 FP64（或补偿双单精度 TwoSum）全程留在显存内累加，彻底省去每轮迭代近 `96 GiB`（$D=360$）的 GPU $\leftrightarrow$ CPU PCIe 往返传输。
  - **圆形频率掩膜 FP16 紧凑颗粒缓存：** 将 `EMPIAR-10028` 全部 93,396 张颗粒的有效二维频谱从 `45.5 GiB` 压缩至 `16.5 GiB`，避免 32 GB 内存系统在多轮 `Refine3D` 迭代中发生页缓存冲刷与重复磁盘读取。
- **高分辨局部角度精修（`Refine3D`）、贝叶斯姿态概率加权与单颗粒欠焦精修（`CtfRefine`）：**
  - 在 `EMPIAR-10028`（恶性疟原虫 80S 核糖体，93,396 颗粒）上，结合 `0.32°` 粗到细局部角度搜索、RELION 式贝叶斯多姿态似然概率加权反投影（`Top-K` 软边缘化）与单颗粒一维欠焦精修，金标准高分辨率相位随机化校正 $\mathrm{FSC}_{0.143}$ （Chen et al., 2013 / RELION `PostProcess` 标准）达到 **`3.125 Å`**（优于 Wong et al., 2014 原文报道的 `3.20 Å`）。
  - 在公开发布的共识姿态上施加 `12.0°` 角度扰动与 `3.5 px` 平移扰动后，经 6 阶段多尺度金字塔精修（`128³ → 192³ → 360³`），两个严格独立的金标准半集恢复至 **`0.58°` 中位角度偏差**与 **`3.260 Å`** 分辨率。
- **小分子量膜蛋白去垢剂胶束背景抑制与径向噪声白化：**
  - 针对膜蛋白外围在 `16–50 Å` 频段散射极强的去垢剂胶束壳层，在对齐打分阶段扣除低阶胶束包络并保留跨膜螺旋信号，同时对 `~4.5 Å` 无序脂质/烷基链散射环做径向噪声白化，防止小膜蛋白在姿态搜索中“对齐到空胶束球”。
  - 在 `EMPIAR-10786`（~135 kDa A 类 GPCR **NK1R–miniGs/q70**，LMNG/GDN/CHS 胶束，24,000 颗粒）上重构达 **`3.712 Å`** 金标准相位随机化 $\mathrm{FSC}_{0.143}$ （与官方 `EMD-24572` 蛋白区相关性 `CC = 0.947`），大角度扰动重搜下等效三维高频信噪比提升 `+28.6%`。
- **133 种点群对称性支持（$C_n$、$D_n$、$T$、$O$、$I$）与无插值晶格折叠：**
  - 支持从 `C1` 双半图自动检测对称轴（`detect_symmetry_from_c1`）、不对称单元（Asymmetric Unit）角度折叠（全局角度搜索空间缩小 $|G|$ 倍），以及正八面体群（`O`，24 重）与立方坐标系四面体群（`T_cubic`，12 重）的三维半空间零二次插值精确置换折叠。
- **即插即用的 `RELION 4 / 5` 命令行桥接（`triton-cryoem-relion`）：**
  - 既可在 RELION 图形界面的 `External` 标签页直接读取 `.star` 执行重构与局部精修，也可通过环境变量 `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` 无缝接管 RELION `Refine3D` / `Class3D` 的三维反投影步骤，支持 AMD 与 NVIDIA 显卡。
- **`v0.3.0` 光学与构象算子的 CPU 参考原型库（`math_tools_nextgen`）：**
  - 完成埃瓦尔德球双边带耦合正演/伴随、大框支撑域充分统计量压缩、半空间预条件共轭梯度（PCG）、质量守恒形变场与 2–3 模态解析高斯构象积分的 NumPy FP64 参考验证（伴随与恒等式残差 $10^{-11}\text{–}10^{-16}$）。

---

## `v0.2.1` —— 零先验 `Ab-Initio` 从头建模、原生二维多卡并行与 wwPDB 密度图归档（已完成）

**已解决的核心问题：**
- **零先验三维初模从头重构（`ab_initio.py`，`triton-cryoem-relion --mode abinitio`）：** 从纯高斯白噪声出发，采用预条件频域动量 SGD、频域递进（`64³ → 128³`, `R = 5 → 40`）与 Super-Fibonacci 全局 $SO(3)$ 网格 + 局部 BCC 锥两级姿态搜索，在单张消费级 RX 9070 XT 上（峰值显存 `0.44 GiB`，总耗时 `19.26 min`）对 4,096 张真实 `EMPIAR-10028` 80S 核糖体颗粒完成球对称破缺，事后全局 $O(3)$ 对齐共识姿态中位误差达 **`3.05°`**（2,048 颗粒集为 `3.79°`），**`89.1%–92.0%` 的颗粒落入 `< 12.0°` 多尺度 `Refine3D` 收敛盆地**，并附带离散旋转库非负前缀下界校验器（`ab_initio_bounds.py`）。
- **保留逐颗粒像散 CTF 能量项的 $SO(3)/SO(2)$ 极坐标圆环 1D FFT、两级 Flash-Decoding WMMA 打分与对偶 Brick-CSR 三维模板构建算子（`polar_ring_fft.py`、`polar_template_builder.py`）：** 直接从商空间消去面内旋转角 $\alpha \in SO(2)$ （复杂度由 $O(L^5)$ 降至 $O(L^4)$），严格分离交叉项奇偶谐波截断（`0..L`）与 $\pi$ 周期能量项偶次谐波全带宽保留（`0..2L`），结合单趟 `FP16` WMMA 傅里叶合成、每方向 `Top-2` 水平规约与第二级 Flash-Decoding Split-`V` 流式 `FP32` LSE / `Top-16` 精确归并（含离散平移核 `PolarTranslationFTK` Bessel–SVD）。在 `39.8 kDa` PKA（`PDB 1ATP`, `2.51 Å`, $Q=3$）的 8 点规模扫描（至 $N=1,000, V=16,384$，`~1.6°` 全局 $S^2$）中，纯打分渐近斜率达 **`52.32 ns / (颗粒 · 方向)`**（`14.68 GPose·ptcl/s`, $R^2 = 0.9974$），较同等角度精度的 `hipBLASLt` 笛卡尔 `A=128 FP16` 基线（`1,377.32 ns`，`SNR=0.05` 下中位姿态误差 `1.437°` 对 `1.390°`）**渐近提速 `26.3×`**；$V=16,384$ 全谐波模板库实测常驻显存仅 **`0.914 GB`（`FP16`）/ `1.820 GB`（`FP32`）**（未分块笛卡尔切片库需 `153.6–307.2 GB`），且与 M-step 伴随对偶的 Morton 微块 **Brick-CSR 三维极坐标模板构建算子**（全生产核 `0` VGPR 溢出，`1.3–1.6 ms` 建索引）将 $16,384$ 方向三维模板构建提速 **`4.86×–5.36×`**（`cubic` `542–557 ms`［纯核 `391–401 ms`］，`linear` `320–329 ms`［纯核 `133–160 ms`］，对比旧版 `2.70 s` / `1.76 s`）。
- **原生二维（`颗粒 × 姿态`）多卡并行与激活频率球 M-step 压缩（`distributed.py`，`--devices`）：** 同时支持单机多卡免配置 `DevicePool` 与集群 `torchrun` `DistributedContext`，沿颗粒轴提供半空间 `(T, W)` 线性归约、厄米边界封闭的激活频率球紧凑打包（`ActiveFourierSphere`）及带本地 `FP64` 误差反馈守恒的周期 `k` 步规约器（`PeriodicSphereMStepReducer`），沿姿态轴以结合律 **Online Log-Sum-Exp + 全局 `Top-B` 归并**支持 `500,000+` 候选姿态的 `O(1)` 显存分片打分（已通过 2 / 4 进程 `Gloo` 真实多进程拓扑与单卡多流等价检验）。
- **公开三维密度图与官方 wwPDB OneDep 质检归档（[`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)）：** 将全套锐化图、未滤波金标准双半图、掩膜、`Coot 1.3.3` 保守蛋白局部弛豫模型以及 wwPDB OneDep 官方质检 PDF 报告（`3J79` + `3J7A`）公开归档于永久概念 DOI，如实披露图模相关性提升（`Phenix CC_mask` 由 `0.6602` 仅靠新密度图即升至 `0.7051`，弛豫后 `0.7127`）及固定 rRNA 接触面的几何权衡。

---

## `v0.2.3`（当前版本）—— Stage 0–Phase 3 全链路因式化算子、单卡 `47分53秒` 零先验 `3.12 Å` 80S 与 `< 2.7 Å` `10335`（已完成）

**已解决的核心问题与实测成果：**
- **单张 RX 9070 XT 零先验端到端盲测 80S 核糖体（`EMPIAR-10028`，93,396 颗粒，`C1`）：** 从高斯白噪声与未对齐紧凑频谱起步（无姿态先验、无平移先验、无外部参考图），经 Stage 0 → Phase 1 → Phase 2 → Phase 3（`128³ → 192³ → 360³`）→ 单颗粒 1D `CtfRefine` → PostProcess，在单张 16 GB RX 9070 XT 上以 **`47 分 53 秒`**（`2,873.5 s` 端到端墙钟，峰值显存 **`4.08 GiB`**）达到 **`3.12 Å`**（`3.119 Å` Chen et al., 2013 金标准相位随机化校正 $\mathrm{FSC}_{\mathrm{true},0.143}$，无掩膜 `3.649 Å`）。其中 Stage 0（2D Class 双半集居中）占 `1,301.5 s`（`21 分 42 秒`，`45.3%`），下一步有望显著压低该段开销。
- **含 `4 px` 随机扰动的 52 kDa 链霉亲和素小蛋白（`EMPIAR-10335`，11,402 颗粒，`D2`）：** 在 `3.5–4.5 px` 随机径向平移扰动下，经 Phase 1（`108.5 s`，Q49 条件采样 + 自动 `D2` 切换）→ Phase 2（`242.9 s`，$S^2$ 基本域）→ Phase 3（`97.2 s`，配对局部锥/欠焦 + `1.5×` 因式化 FP64 M 步），达到 **`2.7 Å` 以下**分辨率（Phase 3 原生 `128³` 128 次稳健相位随机化 $\mathrm{FSC}_{\mathrm{true},0.143} = 2.64\text{ Å}$［单掩膜 `2.59 Å`，`MC95 2.585–2.641 Å`］，`1.5×` 超采样 `192³ → 128³` 达 `2.65 Å`［`MC95 2.647–2.651 Å`］）。需要如实说明的是，在原始盲测低信噪比小蛋白（如 52 kDa `EMPIAR-10335`）上，Stage 0（2D Class）的分类与居中质量仍是下一步工作的核心重点。
- **8 组规范化活跃算子体系（详见 [`V023_ACTIVE_OPERATORS_ZH.md`](V023_ACTIVE_OPERATORS_ZH.md)）：** 涵盖 `HalfCirclePolarNormalOp` & `PolarHarmonicStatsReuser`（半圈法算子 `1.28×–1.37×`）、`AnalyticSchurShiftProposalNet`（16 参数解析可转向频域 CNN）、`SharedFeaturePairedPoseSearch` / `FullDimWMMAIntervalPoseScreen`（粗搜索 `4.97×–6.49×`）、`QuadrantOnChipMarginalShiftSampler`（四象限片上边缘化条件抽样，视图优先 `1.91×` + 平移连续 FP32 `1.36×`）、`CompactShardedHTGradientOp`（HT 梯度较 PyTorch `66.6×`、较 `fused` `1.56×`，FP64 $e_2 \approx 2.5\times 10^{-8}$）、`QuadrantRealFFTRowTopKPolarScorer`（精确行极大 Top-16 镜像 `2.96×` 后四象限再提 `1.09×`，四峰共享 `1.11×–1.40×`）、`CrossCTFCachedPairedLocalConeScorer` / `SymmetricPairedDefocus1DRefiner`（配对局部锥 `1.27×–2.34×`、跨 CTF 复用 `1.41×`、配对欠焦 `3.62×–4.31×`）以及 `SourceWhitenedShardedFP64Backprojector`（全局 `3.55×–6.15×` / 局部 `1.73×–1.93×` + 因式化 `1.10×`，FP64 $e_2 \sim 10^{-15}$）；另在运行时层（非算子）默认启用 Windows 原生 ROCm 异步分段提交（较阻塞调试提速 `1.50×–2.22×`），并将未经跨蛋白 GPU 验证的探索试点模块隔离至 `triton_cryoem/legacy/`。
- **精确伴随可微 PyTorch 算子（`autograd.py`）、标准化 JSON 接口（`triton-cryoem-agent`）与发布审计（`RELEASE_CHECKLIST.md`）：** 在 NVIDIA RTX 4090（CUDA 13.2）上完成三线性 CSR FP32（`4.27 ms`）、Op-8 FP64（`5.69 ms`）、$1\times$ Catmull–Rom 三次插值（`14.61 ms`）、立方点群对称化（$D_2/O$）与 Friedel 实数秩 5 环形胶束抑制算子（$\Pi_n$）的离散伴随（$\varepsilon_{\mathrm{pair}} = 1.28\text{--}8.25 \times 10^{-9}$）及复双精度梯度检验，并完成 $D=128$ 缺失锥 L-BFGS+Huber-TV 重构（`CC: 0.909 → 0.970`）与 $\Pi_n$ 抑制 3DVA（`|r|: 0.407 → 1.000`，模式 `CC: 0.197 → 0.999`）验证；上线 `triton-cryoem-agent`、`AGENTS.md` 与模块化 `skills/`（在 `CryoAgentBench-8` 四模型 $K=3$ 重复受控测试中 `pass@1` 提升 `2.88×`［`25.0% → 71.9% ± 3.1%`，McNemar $p = 2.1 \times 10^{-10}$；DeepSeek V4 Pro `87.5% ± 0.0%`、`T1–T7` 三轮全过］、输出 token 省 `2.13×`、美元测算成本降 `55.3%`），并补齐冷热态多轮稳态计时器与 `audit_release_versions.py` 发布审计。
- **生产级 `micelle.py` / `postprocess.py`、全功能 `triton-cryoem-relion` 桥接（[`RELION_BRIDGE_ZH.md`](RELION_BRIDGE_ZH.md)）与全仓库模块化：** 将 `AnnularMicelleDeflator` / `diagnose_micelle_spectrum`（`triton_cryoem/micelle.py`）与半集独立软掩膜 / 一维 Wiener / Chen (2013) `postprocess_half_maps`（`triton_cryoem/postprocess.py`）正式收编核心包；`triton-cryoem-relion` 拆分为 `triton_cryoem/relion/` 子包并接通 `class2d`、`global`、`blind`、`--micelle auto|on`、`--solvent_mask auto`、`--postprocess`、`--sym auto`、配对锥/欠焦与 RELION 4/5 零值 Zernike 兼容；在 `tests/test_repo_hygiene.py` 中纳入全仓库受控 Python 模块 `<= 1,000` 行卫生门禁。

---

## `v0.2.x`（近期小版本补丁序列）—— 跨平台后端、Stage 0 与自适应位移取向搜索、`radial-SVD` / Wigner `d` 与 N 卡分发校准（进行中）

**已随 `v0.2.x` 补丁合并落地（`PR #1` – `PR #11`，详见 [`PATCHES_V02X_ZH.md`](PATCHES_V02X_ZH.md)）：**

- **Intel XPU 与 Apple Silicon Metal 后端及统一便携 Q49 Phase 1 运行器（`#3`、`#4`、`#11`）：** 将傅里叶与极坐标算子扩展至 Intel XPU（Arc B580，[`INTEL_XPU.md`](INTEL_XPU.md)）与 arm64 macOS 原生 Metal 着色器 + 单 MPS `RELION` 桥接（[`APPLE_SILICON.md`](APPLE_SILICON.md)，macOS 无需 Triton），并通过 `benchmarks/cryoem/repro10335/p1/run_portable.py` 统一 `xpu`、`cuda`（支持可选高低位交叉项 `split_synthesis`）与 `mps` 的单卡 Phase 1 执行（含 XPU `--deterministic` 断点逐字节一致模式）。
- **数值正确性、小矩阵 CPU 性能与多进程测试隔离（`#2`、`#5`、`#6`、`#10`）：** 修复偶数盒分数像素平移零填充前破坏 `rFFT` 第 `0` 与 `D/2` 列厄米对称性的缺陷（`#6`，RTX 4060 Ti `D=128` 相对 L2 误差 `4.25e-1 → 4.32e-7`）；移除 Darwin 专用小矩阵 CPU GEMM 填充（`#5`）；修复原子检查点测试路径（`#2`）；新增 `benchmarks/scripts/run_tests.py` 实现双进程盲测审计钩子隔离与 `--interpreter-only` Triton CPU 解释器测试（`#10`）。

**已有部分进展及后续待完成计划：**

- **小蛋白（`EMPIAR-10335`）Stage 0（`2D Class`）质量攻关、自适应位移—取向搜索与 80S Stage 0 降耗（部分进展，仍为开放重点）：**
  - *已落地进展：* `#9` 新增可选半集独立径向平移预居中（`triton_cryoem/radial_center.py`，`refine_radial_centers`），在未居中 `EMPIAR-10335` 上 0.73–1.82 s（GPU）即可将超出 `±10 px` 窗口的颗粒从 `5,456` 降至 `1,850`，下游单次 Phase 1 通过率由 `12–13/20` 提升至 `15–17/20`（配合失败后原图重试一次达 `19/20`）；`#7` 新增可选双起点 `C1` 预筛（`--pilot-seed`）；`#8`（`triton_cryoem/shift_budget.py`，`budget_shifts`）实现了无半集泄漏的固定总预算粗平移精确分配器。
  - *仍待解决：* **自适应位移—取向联合搜索虽已有进展，但仍然是重要的开放问题**——`#8` 虽提高了保留粗后验质量，但在 60 组配对种子同等预算下未优于固定 top-25（`40/60` vs `42/60`），用于极坐标动态剪枝时三平台通过率均下降，因此继续保持 `Q49` 默认。同时，多蛋白通用盲测 Stage 0 集成以及压缩 9.3 万颗粒 80S 重构中 Stage 0（`21 分 42 秒`，占 `45.3%`）耗时仍待攻关。
- **三维球谐 Wigner `d` 模板旋转与大 `V` 片上颗粒驻留分块调度（计划中）：** 在 `v0.2.1` 已落地的对偶 Brick-CSR 三维极坐标模板构建算子（$V=16,384$ 下 `0.33–0.56 s`）基础上，引入三维球谐 $\times$ 球 Bessel 展开 + Wigner `d` 旋转批量 GEMM，并重排大 `V` 分块打分循环使颗粒特征常驻片上缓存，进一步提升 $V \ge 16,384$ 下第一步径向 WMMA 的有效算力利用率。
- **极坐标融合核前置径向重组压缩（`radial-SVD` / `degree-SVD`，Rangan, *Inverse Problems* 2022）（计划中）：** 通过奇异值分解将极坐标 $N_r$ 个径向圆环（`108`）线性重组为保留最高角度区分度的 $H_{\text{rad}}$ （$\ll N_r$）个主分量（二维圆环 `radial-SVD` 及三维球谐阶数 `degree-SVD`），直接压窄现有融合 WMMA 合成核前端批量 GEMM `[L+1, N·Q, K] @ [L+1, K, V]` 的内积维度 $K$，无需改动后端傅里叶合成核即可将径向收缩算力与常驻模板显存再压缩 `3×–6×`。
- **跨型号 NVIDIA 显卡 `V1 / V2` 自动分发器实测校准（部分进展）：** `#1` 已合入面向 Turing/Ada/Blackwell 的无平移线性默认表，并为 RTX 5090 大盒尺寸（`D = 192, 256, 320`）增加按硬件与软件栈缓存的可选本地实测校准（`benchmark_dispatch.py --calibrate-mstep`）；`#3` 已完成 Intel Arc B580（XPU）五档盒尺寸阈值实测标定。后续仍需补齐 RTX 5090 实机端到端校准复核，以及带平移、颗粒权重与不同截断半径下的跨架构切换阈值标定。
- **Blackwell（`sm_120`）高 SM 规模下的无 `Split-K` E-step 归约与 CSR 预处理融合（部分进展 / 计划中）：** `#1` 已在 Ada（`sm_89`）满足每 SM ≥ 1 block 时切回直接归约（避开 `Split-K`）；在 170-SM Blackwell（`sm_120`，如 RTX 5090）上扩大单波寄存器直归约覆盖范围（$D=320$ 下可省去约 `2,038` 万次分数原子操作，分块操作数请求降低 `2.86×–4.00×`）及 M-step 4 阶段 CSR 砖块预处理内核融合仍待实现。

---

## `v0.3.0`（下一主版本）—— 原始电影帧到三维密度图全流程（计划中）

**下一阶段开发计划：**
- **原始电影帧漂移对齐、辐射损伤剂量加权与快速 CTF 估计（`.eer` / `.tiff` / `.mrc`）：** 在同一套免 C++ 编译的纯 Python 包内补齐分块帧间漂移校正（Motion Correction）、电子剂量加权（Dose Weighting）与像散 CTF 拟合，支持直接从原始电镜电影帧启动处理流程。
- **高吞吐 `Class2D`、多类 `Class3D`、`< 50 kDa` 小颗粒异质从头建模及解耦式实验室异构 GPU 池（[`ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md`](ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md)）：** 基于 `v0.2.1` 极坐标 1D FFT 融合打分器构建多类别异质分类管线（含非晶冰/空胶束竞争垃圾类）与高校无 NVLink 混卡局域网动态租约调度器，并在真值已知的合成数据集上完成两级粗到细平移策略的系统验证（量化 `5 / 4 / 2.5 Å` 截断与不同粗步长 / `Q_coarse` 下的 `Top-K` 真实方向漏检率 `< 1%`、对照全网格暴力搜索的最终角度/平移误差与真实姿态 NLL，以及端到端从头建模中参考体质心漂移轨迹对跨步保存平移的影响与补偿）。
- **多孔偏转采集（`AFIS` / Beam-Image Shift）光学组束倾校正（Beam-Tilt `CtfRefine`）：** 现代 `EPU` 与 `SerialEM` 高通量采集普遍采用电子束偏转多孔成像，各偏转光学组（`OpticsGroup`）携带的 `0.3–1.0 mrad` 束倾（轴向彗差）在 `2.6–3.2 Å` 分辨率区间即会引起侧链与配体密度衰减。实现按光学组独立估计并校正束倾与三叶像差。
- **高欠焦大提取框（$L_p$）与紧凑三维重构框（$L_v$）尺度解耦，以及 200 kV 电镜 / 大病毒衣壳埃瓦尔德球校正：** 采用二维大窗口（$L_p = 720\text{–}1024$）保留高欠焦下向外离域的高频信号，并通过频域坐标缩放反投影回紧凑三维分子盒（$L_v = 320\text{–}384$，节省 `6.6×–19.0×` 三维体显存）；同时为 200 kV 电镜（`Glacios` / `Arctica`）与大粒径病毒衣壳（`400–800 Å`）提供单复数体埃瓦尔德球曲率校正。

---

## 已评估并主动暂缓的低收益方向

在投入 GPU 内核开发前，我们对几项常见改进做了信噪比上限测算，主动暂缓了边际收益极低的方向：
- **在 $1.5\times$ 零填充超采样之上继续叠加宽支撑 Kaiser–Bessel 插值核：** $1.5\times$ 填充配合 $\mathrm{sinc}^2$ 实空间网格校正已将外圈混叠功率压至 $\sim 1.1\times 10^{-3}$，继续换用高访存开销宽核的理论分辨率增益仅约 `10⁻⁴ Å`。
- **无实空间紧支撑/构象先验的纯频域共轭梯度（PCG）迭代修优势取向：** 在无额外空间先验时，连续频域正规算子沿已采样射线近似对角，单纯迭代无法凭空补齐缺失取向视角。
- **在高阶像差与漂移校正前继续把离散角度网格细化到 `< 0.30°`：** 当局部网格达到 `0.30°–0.32°` 并开启贝叶斯多姿态概率加权后，角度离散化残余模糊仅占 `< 0.02 Å`，优先级远低于高阶 `CtfRefine` 与单颗粒漂移校正。
