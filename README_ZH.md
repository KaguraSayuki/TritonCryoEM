# TritonCryoEM (`v0.2.3`) —— 中文说明文档

**[English README](README.md) | 中文文档 | [论文预印本 PDF (v0.2.3)](paper/TritonCryoEM_v023_Preprint.pdf) | [复现图 1–3：80S](docs/EMPIAR_10028_ZH.md) · [链霉亲和素](docs/EMPIAR_10335_ZH.md) · [GPCR](docs/EMPIAR_10786_ZH.md) | [活跃算子](docs/V023_ACTIVE_OPERATORS_ZH.md) | [选型指南](docs/OPERATOR_SELECTION_GUIDE_ZH.md) | [AI Agent 指南 (AGENTS.md)](AGENTS.md) | [路线图](docs/ROADMAP_ZH.md)**

[![预印本 PDF](https://img.shields.io/badge/%E9%A2%84%E5%8D%B0%E6%9C%AC_PDF-v0.2.3-8B1E3F.svg)](paper/TritonCryoEM_v023_Preprint.pdf)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1AtxKD1TFsxyppoJvQfzZQDQEpY5BNyFt)
[![代码 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093950.svg)](https://doi.org/10.5281/zenodo.25093950)
[![密度图与 wwPDB 质检报告](https://img.shields.io/badge/Zenodo_%E5%AF%86%E5%BA%A6%E5%9B%BE%E4%B8%8E_wwPDB-10.5281%2Fzenodo.25140511-1678C2.svg)](https://doi.org/10.5281/zenodo.25140511)
[![License: MIT](https://img.shields.io/badge/License-MIT-004B87.svg)](LICENSE)
[![Version 0.2.3](https://img.shields.io/badge/version-0.2.3-2E6A9B.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2E6A9B.svg)](pyproject.toml)
[![Triton: AMD ROCm | NVIDIA CUDA | Intel XPU](https://img.shields.io/badge/Triton-AMD%20ROCm%20%7C%20NVIDIA%20CUDA%20%7C%20Intel%20XPU-C78A49.svg)](docs/INTEL_XPU.md)
[![Apple Silicon: Metal / MPS](https://img.shields.io/badge/Apple_Silicon-Metal_%2F_MPS-1D1D1F.svg)](docs/APPLE_SILICON.md)
[![RELION 3.1/4/5 External 作业与 external_reconstruct](https://img.shields.io/badge/RELION_3.1_%2F_4_%2F_5-External_job_%26_external__reconstruct-2A7B76.svg)](triton_cryoem/relion_bridge.py)
[![AI Agent-Ready: JSON API | Skills | Autograd](https://img.shields.io/badge/AI_Agent--Ready-JSON_API_%7C_Skills_%7C_Autograd-5E4B8B.svg)](AGENTS.md)

**TritonCryoEM 是一个研究原型：用 OpenAI Triton（及原生 Apple Metal 着色器）编写的冷冻电镜单颗粒纯 Python GPU 算子库，附带端到端重构驱动、RELION 桥接、PyTorch 可微接口与标准化 JSON AI Agent 接口。** 算子覆盖初始模型生成（`Ab-Initio`）、三维傅里叶角度搜索（`Refine3D`）、单颗粒欠焦精修（`CtfRefine`）、无锁加权三维反投影与二维多卡分片，无需编译 C++ 即可运行在 AMD（`ROCm`）、NVIDIA（`CUDA`）、Intel（`XPU`）与 Apple Silicon（`Metal / MPS`）平台上。

> [!NOTE]
> **状态。** `v0.2.3` 为研究版本。下文结果均为每次运行使用单张 GPU 的实测，尚未经同行评审。本软件目前还不能替代完整的数据处理软件包：挑颗粒、运动校正与 CTF 估计仍需由 RELION 或同类工具完成。见[局限性](#局限性)。

**从哪里开始**

| 目标 | 入口 | 成本 |
|---|---|---|
| 阅读方法论文预印本（`v0.2.3`） | [paper/TritonCryoEM_v023_Preprint.pdf](paper/TritonCryoEM_v023_Preprint.pdf)（[LaTeX 源码](paper/manuscript_v023_draft.tex)） | 17 页英文双栏正式预印本 |
| 检查 GPU 与 Python 环境是否可用 | [教程第 1 步](docs/EMPIAR_10028_ZH.md#1-先用四张合成颗粒检查环境)：四张合成颗粒、两项测试 | 数分钟，无需下载数据 |
| 复现图 1（80S，3.12 Å） | [docs/EMPIAR_10028_ZH.md](docs/EMPIAR_10028_ZH.md)（[English](docs/EMPIAR_10028.md)） | 下载约 51 GiB，RX 9070 XT 上约 48 分钟 |
| 复现图 2（链霉亲和素，2.64 Å） | [docs/EMPIAR_10335_ZH.md](docs/EMPIAR_10335_ZH.md)（[English](docs/EMPIAR_10335.md)） | 下载约 753 MB，RX 9070 XT 上 Phase 1–3 计算约 7.5 分钟 |
| 复现图 3（A 类 GPCR 膜蛋白，3.58 Å） | [docs/EMPIAR_10786_ZH.md](docs/EMPIAR_10786_ZH.md)（[English](docs/EMPIAR_10786.md)） | HTTP 流式打包约 9.1 GiB 紧凑缓存，RX 9070 XT 上纯计算约 34.5 分钟 |
| 从 Python 调用算子 | [Python API](#python-api兼容-warpemtorch-projectors-坐标约定) | — |
| 在已有 RELION 项目中使用 | [RELION 集成](#relion-31--4--5-集成triton-cryoem-relion) | — |
| 供 AI / 自主智能体标准化调用 | [AGENTS.md](AGENTS.md) · [agent_kit/tools_schema.json](agent_kit/tools_schema.json) · [skills/](skills/cryoem-autonomous-ops/SKILL.md) | 纯 JSON CLI（`triton-cryoem-agent`） |
| 构建可微冷冻电镜模型（PyTorch Autograd） | [triton_cryoem/autograd.py](triton_cryoem/autograd.py) · [skills/differentiable-cryoem/SKILL.md](skills/differentiable-cryoem/SKILL.md) | 严格伴随 + Op-8 FP64 |
| 在 Intel XPU 或 Apple Silicon 上运行 | [docs/INTEL_XPU.md](docs/INTEL_XPU.md) · [docs/APPLE_SILICON.md](docs/APPLE_SILICON.md) | Arc B580 / macOS Metal MPS |
| 测试自己 GPU 的耗时 | [社区 GPU 基准测试](#社区-gpu-基准测试3-分钟便携工具包) | 约 3 分钟 |

> [!TIP]
> **面向 AI / 自主智能体（零重复造轮子极速入口 / Minimal-Token Quickstart）：**
> 请勿在 PyTorch/NumPy 中从零手写三维傅里叶切片、反投影、二维 CTF 网格、胶束消去或 FSC，也**绝不要**将二进制 `.mrc`/`.mrcs` 颗粒栈或大颗粒表 `data_particles` 直接转储进上下文。请直接调用纯 JSON 接口 `triton-cryoem-agent`（或 `triton_cryoem.agent_api`，小型光学/配置 `.star` 字段查询请用 `triton_cryoem.relion.star_io.read_star`）：
> ```bash
> triton-cryoem-agent probe                                                              # 自动探测 ROCm/CUDA/XPU/MPS/CPU
> triton-cryoem-agent inspect --star-path data.star                                      # 安全读元数据 + 胶束谱诊断
> triton-cryoem-agent audit --star-path data.star                                        # 半集防泄漏与 CTF 合法性审计
> triton-cryoem-agent run --mode refine --in-parts data.star --in-3dref ref.mrc --out-dir out  # 默认 dry-run；加 --execute 执行
> triton-cryoem-agent evaluate --half1 out/half1.mrc --half2 out/half2.mrc               # Chen 2013 FSC + 跨半图对称性检测
> ```
> 按需仅加载所需文件：全局规则 [AGENTS.md](AGENTS.md)、机器可读 Schema [agent_kit/tools_schema.json](agent_kit/tools_schema.json)，以及按任务触发的 3 个轻量技能（`skills/cryoem-autonomous-ops/SKILL.md`、`skills/differentiable-cryoem/SKILL.md`、`skills/triton-kernel-contract/SKILL.md`）。

**输入检查。** Agent CLI 成功时退出码为 0，STAR 审计未通过为 2，输入或运行错误为 1。缺失的栈只能检查元数据，审计会返回警告。需要确认物理文件身份时，请检查 `summary.missing_stack_count` 是否为 0。重构、精修、全局搜索与盲重构在试运行时也会审计，正式执行前要求栈文件齐全。

相对栈路径会在 STAR 所在目录、各级父目录和工作目录中查找。如果匹配到不同文件，请改用绝对路径。同一个栈切片的硬链接视为同一颗粒。缺少 `_rlnRandomSubset` 时，新的分半方法按栈相对 STAR 的路径和切片编号分组。如需复现旧版分组，请保留已经分配好的半集列。

`evaluate` 要求两个不同的半图文件。两张半图及可选掩膜的采样应各向同性，轴顺序、原点和网格起点应一致。`--apix` 可补充缺失的采样间距，已有头信息冲突时应先修正。仅有 XPU 加速器时，Agent 会为 RELION 阶段选择 CPU 并报告原因。

![图 1 — TritonCryoEM v0.2.3 零先验 80S 核糖体盲重构（3.12 Å，47 分 53 秒）与沉积模型 3J79+3J7A 刚体嵌合](figures/v020/fig_v023_80S_blind_pdb_validation.png)
<p align="center"><sub><em>图 1 — 零先验 80S 核糖体盲重构（EMPIAR-10028，93,396 颗粒，C1，单张 AMD RX 9070 XT，端到端墙钟 47 分 53 秒，峰值已分配显存 4.08 GiB）：(A) 手性校正后的盲重构密度图（盲重构原始输出与 EMD-2660 手性相反）与沉积模型 3J79（60S）+ 3J7A（40S）的刚体嵌合，未移动任何原子（地图—模型 FSC₀.₅ = 3.69 Å，CC<sub>mask</sub> = 0.663；774 个芳香族残基的局部 CC 中位数 0.768）；(B–D) 4× 傅里叶插值等值网格特写（仅为显示上采样）：60S 链 U 芳香族螺旋（Phe50–Phe53）、链 K 堆叠酚环（Tyr166–Tyr167）与一段 rRNA 碱基对双链；(E) 经相位随机化校正的半图 FSC（Chen et al., 2013），0.143 阈值下 3.12 Å；(F) 端到端分阶段耗时拆解（Stage 0 占 45.3%）。</em></sub></p>

![图 2 — TritonCryoEM v0.2.3 含 4 px 随机平移的 52 kDa 链霉亲和素（EMPIAR-10335，2.64 Å / 2.65 Å）、PDB 6J6K 刚体核验与活跃算子加速比](figures/v020/fig_v023_10335_jitter4_pdb_validation.png)
<p align="center"><sub><em>图 2 — 52 kDa 链霉亲和素（EMPIAR-10335，11,402 颗粒，D2）。先用沉积 STAR 中的原点将颗粒重新居中，再给每张颗粒加一个方向随机、长度为 3.5–4.5 px 的合成位移；拟合过程既不使用沉积位姿，也不使用位移标签。Phase 1–3 在单张 RX 9070 XT 上耗时 7 分 29 秒；本次运行不含 Stage 0。(A) 手性校正后的原生 128³ 密度图与 PDB 6J6K 四聚体（A–D 链）刚体嵌合（CC<sub>mask</sub> = 0.807；地图—模型 FSC₀.₅ = 2.93 Å）；(B–C) 4× 傅里叶插值等值网格特写（仅为显示上采样）：Trp21/Tyr22/Phe29 芳香族侧链（4.0σ）与高阈值下的 Trp92 吲哚环（7.5σ，local CC = 0.909）；(D) 128 次重复的相位随机化 FSC（原生 128³ 2.64 Å / 1.5× 192³→128³ 2.65 Å）；(E) P1–P3 端到端消融瀑布图；(F) v0.2.3 各活跃 GPU/数学算子的单批成对加速比与 FP64 精度检验。</em></sub></p>

![图 3 — TritonCryoEM v0.2.3 零先验 A 类 GPCR 膜蛋白复合物盲重构（EMPIAR-10786，3.58 Å，34 分 33 秒纯计算）、原始去胶束正交切片与 PDB 7RMI 刚体核验](figures/v020/fig_v023_gpcr_10786_blind_pdb_validation.png)
<p align="center"><sub><em>图 3 — 零先验 A 类 GPCR 膜蛋白复合物盲重构（EMPIAR-10786，NK1R–miniGs/q70–Gβγ–Nb35，59,926 颗粒，C1，320³，0.835 Å/px，LMNG/GDN/CHS 去垢剂胶束；单张 AMD RX 9070 XT，纯计算墙钟 34 分 33 秒 / 含 Stage 0+Phase 1 交接共 35 分 01 秒，峰值已分配显存 3.77 GiB；不输入任何先验姿态、平移或外部参考，仅按缓冲液元信息开启 <code>--micelle on</code>）：(A) 经 Guinier 锐化后的纯不透明亚基着色盲重构密度图（未叠绘任何丝带，手性与 EMD-24572 一致）及半透明 12 Å 胶束包络（对官方 EMD-24572 的 CC<sub>mask</sub> = 0.848；对 PDB 7RMI 7,205 个重原子刚体嵌合的 CC<sub>mask</sub> = 0.624、地图—模型 FSC₀.₅ = 4.24 Å，未移动任何原子）；(B) 4× 傅里叶插值等值网格（仅为显示上采样）中的 SP6-11 偏向性六肽激动剂（Chain S，局部 CC 0.56–0.63）；(C) miniGs/q70 Switch II / α2 芳香族三联体（Chain A:233–247，Trp234 / Phe238 / Phe246 局部 CC 0.76–0.80；全部 119 个芳香族残基局部 CC 中位数 0.647）；(D) 未经掩膜、未经锐化的原生 320³ 中心正交切片（XY / XZ / YZ），直接展示模糊去垢剂胶束光晕内部清晰分辨的跨膜 α-螺旋；(E) Chen 2013 相位随机化校正半图 FSC<sub>true</sub>（0.143 阈值 3.58 Å，无掩膜 4.16 Å）与对官方 EMD-24572 的跨图 FSC（FSC₀.₅ = 3.56 Å）；(F) 34 分 33 秒（2,072.9 s）纯计算分阶段耗时拆解。</em></sub></p>

---

## 复现图 1、图 2 与图 3

**图 1（EMPIAR-10028，80S）。** 分步教程见 [docs/EMPIAR_10028_ZH.md](docs/EMPIAR_10028_ZH.md)（[English](docs/EMPIAR_10028.md)）。教程从已沉积的提取颗粒（360 × 360 px，1.34 Å/px）出发，沿用沉积数据中的颗粒筛选、半集划分与 CTF 参数。不输入任何角度、平移或三维参考；初始模型在 C1 下由白噪声构建。

| 项目 | 参考运行中的数值 |
|---|---|
| 硬件 / 软件 | RX 9070 XT 16 GB，Windows 原生 ROCm，Python 3.12，PyTorch `2.9.1+rocm7.13.0`，`triton-windows 3.9.0.post30`（教程命令按 Linux + Bash 编写） |
| 磁盘 | 颗粒栈约 51 GiB，紧凑缓存约 17.6 GiB，输出约 5 GiB；建议在本地 SSD 预留约 90 GiB |
| 颗粒 | 105,247 行 STAR 记录中的 93,396 个，列于 [`benchmarks/cryoem/empiar10028_example.tsv`](benchmarks/cryoem/empiar10028_example.tsv)（两个半集分别为 46,705 + 46,691） |
| 峰值已分配显存 | 4.08 GiB |
| 墙钟耗时 | 从启动到后处理结束共 2,873.5 s（47 分 53 秒），含运行中途约 139 s 的交接；不含下载、打包与 GPU 预检 |
| 结果 | 经相位随机化校正的半图 FSC（0.143 阈值）3.119 Å；无掩膜 3.649 Å；自动锐化 B = −119.4 Å² |

教程共六步：

1. 安装，并在四张合成颗粒上运行两项 CPU 测试（`tests/test_empiar10028_example.py`）。
2. 仅下载 EMPIAR-10028 的 `Particles/`。
3. 按记录的行顺序打包紧凑缓存（`benchmarks.cryoem.pack_empiar10028_example`）。
4. 隔离输入（`--prepare`），并做 32 张颗粒的 GPU 预检（`--probe`）。
5. 运行完整流程：`python -m benchmarks.cryoem.run_empiar10028_blind --cache "$CACHE" --out "$OUT" --phase1-q 9 --phase1-max-shell 16`。
6. 确认未使用任何先验姿态或参考，再从 `results.json` 读取分辨率与耗时。

耗时与 FSC 末位数字取决于硬件、编译缓存与浮点归约顺序；上表应视为一次测量结果。

**图 2（EMPIAR-10335，链霉亲和素）。** 教程见 [docs/EMPIAR_10335_ZH.md](docs/EMPIAR_10335_ZH.md)（[English](docs/EMPIAR_10335.md)）。教程从 11,402 张经 polishing 的颗粒（128 × 128 px，1.072 Å/px）出发，先用公开 STAR 中的原点把颗粒移回中心，随后添加合成位移。Phase 1–3 只拟合扰动后的图像；跳过 Stage 0，因此这项实验测量的是已校准颗粒受已知扰动后的恢复能力。

| 项目 | 参考运行中的数值 |
|---|---|
| 硬件 / 软件 | RX 9070 XT 16 GB（`gfx1201`，Phase 2 WMMA 算子要求该架构），Windows 原生 ROCm，PyTorch `2.9.1+rocm7.13.0`，`triton-windows 3.9.0.post30`；Linux 耗时未测 |
| 磁盘 | 下载约 753 MB；预留 8 GiB |
| 合成位移 | NumPy `default_rng(103350404)`；先生成全部半径 $r \sim U(3.5, 4.5)$ px，再生成全部方向 $\theta \sim U(-\pi, \pi)$；$(dy, dx) = (r\sin\theta, r\cos\theta)$；平均 3.999 px，RMS 4.009 px |
| 计算耗时 | Phase 1 108.5 s，Phase 2 242.9 s，Phase 3 97.2 s（≈ 7 分 29 秒）；不含下载、准备、后处理与模型核验 |
| 结果 | 校正半图 FSC₀.₁₄₃ 2.639 Å（原生 128³）、2.649 Å（192³ 裁剪至 128³）；对 6J6K 的地图—模型 FSC₀.₅ 2.930 Å |

一次跑完的命令为 `python -m benchmarks.cryoem.repro10335 --data "$WORK" --download`（prepare → p1 → p2 → p3 → post）；教程还说明了如何逐阶段运行与断点恢复。

**图 3（EMPIAR-10786，A 类 GPCR 膜蛋白复合物）。** 分步教程见 [docs/EMPIAR_10786_ZH.md](docs/EMPIAR_10786_ZH.md)（[English](docs/EMPIAR_10786.md)）。教程直接通过 HTTP `Range` 从 EBI 流式打包 59,926 张已筛选颗粒（320 × 320 px，0.835 Å/px，约 135 kDa 蛋白 + 约 50 kDa 去垢剂胶束），无需将 ~24.5 GB 原始 `.mrcs` 落盘，也不读取任何位姿或平移列。全程采用 `C1` 白噪声初模、逐半集独立软掩膜与金标准 1D `FSC_true(r)` Wiener 滤波，并在局部锥全程启用 GPU Rank-5 环状胶束扣除 $\Pi_n$（`--micelle on`，也可 `--micelle auto` 由盲 2D 频谱自动开启）。

| 项目 | 参考运行中的数值 |
|---|---|
| 硬件 / 软件 | RX 9070 XT 16 GB，Windows 原生 ROCm，Python 3.12，PyTorch `2.9.1+rocm7.13.0`，`triton-windows 3.9.0.post30` |
| 磁盘 | 流式紧凑缓存约 9.1 GiB，输出约 3 GiB（无需保存 24.5 GB 原始栈）；建议预留约 15 GiB 本地 SSD |
| 颗粒 | 59,926 张已筛选颗粒（偶/奇行确定性分半：29,963 + 29,963；含 38 张异常切片自动置零） |
| 峰值已分配显存 | 3.77 GiB |
| 墙钟耗时 | 纯计算 2,072.9 s（34 分 33 秒；含 Stage 0 + Phase 1 经 SHA-256 校验交接的 28.1 s 启动共 35 分 01 秒）；不含流式打包与预检 |
| 结果 | 终轮锁定半图校正 $\mathrm{FSC_{true,0.143}}$ = **3.584 Å**（无掩膜 4.163 Å；$B = -67.6\text{ Å}^2$；同掩膜 59k 单遍 Oracle 上限 3.401 Å）；对 `EMD-24572` 的 `CC_mask = 0.848`（跨图 $\mathrm{FSC_{0.5}} = 3.56\text{ Å}$），对 `7RMI` 刚体嵌合的地图—模型 $\mathrm{FSC_{0.5}} = 4.24\text{ Å}$ |

核心运行命令为 `python -m benchmarks.cryoem.run_empiar10786_blind --cache "$CACHE" --out "$OUT" --micelle on --phase1-q 9 --phase1-max-shell 20`（运行前通过 `tests/test_empiar10786_blind.py`、`--prepare` 与 `--probe` 检查盲测隔离与数值精度）。

---

## 流程术语

驱动程序使用自有的阶段名称。下表给出与之最接近的 RELION 作业；准确定义见[算子文档 §1.1–1.2](docs/V023_ACTIVE_OPERATORS_ZH.md)。

| TritonCryoEM 阶段 | 作用 | 最接近的 RELION 作业 |
|---|---|---|
| Stage 0 | 按半集进行无参考 2D 分类，并对单颗粒居中 | `Class2D` |
| Phase 1 | 由白噪声生成低分辨率初始模型，两个半集共用 | `InitialModel`（三维初始模型） |
| Phase 2 | 两个半集独立的全局角度搜索（Polar-Ring 打分器） | `Refine3D` 早期全局迭代 |
| Phase 3 | 局部角度精修 `128³ → 192³ → 320³/360³`、可选 Rank-5 胶束扣除 $\Pi_n$ 与单颗粒一维欠焦精修 | `Refine3D` 局部迭代 + `CtfRefine` |
| PostProcess | 软掩膜、相位随机化校正 FSC、B 因子锐化 | `PostProcess` |

---

## 局限性

- **所有 `v0.2.3` 计时均为基于已筛选颗粒栈的单类（$K=1$）重构，不含 `Class3D` 与多体局域精修。** 图 1–3 从公开沉积的已筛选颗粒栈出发，跳过原始显微照片运动校正、挑颗粒、CTF 估计、多类 `Class3D` / 异质性筛颗粒以及多体/分域局部精修。在实际结构解析中（尤其是像 A 类 GPCR 这类存在跨膜域与 G 蛋白刚性域间柔性铰链摆动的膜蛋白复合物），多类 `Class3D` 筛除构象异质颗粒与分域局部精修本身占据大量端到端耗时；因此本文端到端墙钟时间不能直接等同于包含全套原始照片前处理与 `Class3D` 的完整结构解析总耗时。
- **缺少盲 `Class3D` 与逐颗粒离群降权时，极窄局部锥会重新引入离群颗粒高频噪声。** 在 `EMPIAR-10786` 的单类（$K=1$）盲重构中，约 17% 存在构象/错配离群的颗粒在中期宽锥软边缘化阶段（如 `192³` 宽锥 `local_2`）会被多候选平均掉高频噪声，使中间阶段可能短暂出现略高于终轮的名义 FSC；而后期收窄至极细局部锥（`0.8°`）且未做盲 `Class3D` 剔除时，这些离群颗粒会重新产生相干高频噪声。为确保客观与真实可比，我们严格只锁定并报告最终 `polished` 全盒半图结果（`3.584 Å`），不挑选中间粗阶段指标。
- **未居中原始小蛋白数据上的 Stage 0 尚未解决。** 图 2 的 52 kDa 结果从用沉积原点重新居中的颗粒出发，叠加合成位移，且跳过了 Stage 0。在原始低信噪比 ~50 kDa 颗粒栈上，Stage 0 可能锁定到较大偏移，或在后期轮次丢失类别。候选预处理方案见下文 `v0.2.3` 部分，目前仍为实验性模块（`triton_cryoem/legacy/`）。
- **多卡加速比尚未实测。** 二维分片代码已通过 49 项 `Gloo` 与 GPU 测试，但所有计时均在单卡主机上完成。
- **尚未与 RELION 5 直接对比。** 下文算子加速比的对照对象是分块 PyTorch + `torch-projectors` 以及我们自行实现的 `hipBLASLt` 版本，而非编译版 RELION 5 HIP/CUDA。
- **图 2 流程的 Phase 2 依赖特定架构。** 其 WMMA 算子要求 `gfx1201`（RDNA 4）；其他显卡目前无法端到端运行该教程。
- **地图—模型验证仅为刚体嵌合。** 沉积模型在必要时校正手性后直接刚体嵌合，不移动任何原子（地图—模型 FSC₀.₅：80S 为 3.692 Å，链霉亲和素为 2.930 Å，NK1R–miniGs/q70 GPCR 为 4.24 Å）。
- **单次运行。** 每个墙钟数据均来自一台机器上的一次运行；运行间波动尚未评估。

---

## 版本说明

完整版本历史见 [docs/ROADMAP_ZH.md](docs/ROADMAP_ZH.md)，`v0.2.3` 后续已合入补丁（`PR #1`–`#11`）详见 [docs/PATCHES_V02X_ZH.md](docs/PATCHES_V02X_ZH.md)。

### `v0.2.3` —— 因式化 Stage 0–Phase 3 算子体系

- **零先验 80S 盲重构（EMPIAR-10028，93,396 颗粒，C1，图 1）。** 从白噪声与未对齐的紧凑频谱出发（`prior_pose = False`, `prior_translation = False`, `external_reference = False`），在单张 RX 9070 XT（16 GB，`PyTorch 2.9.1+rocm7.13.0`）上依次执行 Stage 0 → Phase 1 → Phase 2 → Phase 3（`128³ → 192³ → 360³`）→ 1D `CtfRefine` → PostProcess，共耗时 2,873.5 s（47 分 53 秒），峰值已分配显存 4.08 GiB，分辨率 3.119 Å（$\mathrm{FSC}_{\mathrm{true},0.143}$；无掩膜 3.649 Å；$B = -119.4\text{ Å}^2$）。与沉积模型 `3J79 + 3J7A`（193,380 个重原子，均未移动）刚体嵌合后，地图—模型 FSC₀.₅ 为 3.692 Å（CC<sub>mask</sub> = 0.6625），774 个芳香族残基的局部 CC 中位数为 0.768。Stage 0（`2D Class`）耗时 1,301.5 s（占墙钟 45.3%），是下一版本的主要提速对象。
- **叠加 4 px 合成平移的小蛋白（EMPIAR-10335，52 kDa 链霉亲和素，11,402 颗粒，D2，图 2）。** 在用沉积原点重新居中、再沿随机方向平移 3.5–4.5 px 的沉积颗粒栈上（拟合不使用平移值），Phase 1（108.5 s）→ Phase 2（242.9 s）→ Phase 3（97.2 s）共耗时 448.7 s（7 分 29 秒）。分辨率在原生 `128³` 下为 2.64 Å（128 次重复稳健 $\mathrm{FSC}_{\mathrm{true},0.143}$；单掩膜 2.59 Å，MC95 2.585–2.641 Å），在 `1.5×` `192³ → 128³` 下为 2.65 Å（MC95 2.647–2.651 Å）。与 PDB `6J6K` 刚体嵌合得 `CC_mask = 0.807`，全部 56 个芳香族残基的局部 CC 中位数为 0.847（环均 9.95σ）；地图—模型 FSC₀.₅ 为 2.930 Å。
- **零先验 A 类 GPCR 膜蛋白复合物盲重构（EMPIAR-10786，NK1R–miniGs/q70–Gβγ–Nb35，59,926 颗粒，C1，图 3）。** 在包裹于 `LMNG/GDN/CHS` 去垢剂胶束中的全栈未对齐频谱上，由白噪声出发执行 Stage 0 → Phase 1 → Phase 2（`r_recon > r_align` + 逐半集独立低通软掩膜）→ Phase 3（`128³ → 192³ → 320³`，全程启用 GPU Rank-5 环状胶束扣除 $\Pi_n$、逐半集独立软掩膜与金标准 1D `FSC_true(r)` Wiener 滤波）→ 1D `CtfRefine` → PostProcess，纯计算耗时 2,072.9 s（34 分 33 秒；含 Stage 0 + Phase 1 交接启动 28.1 s 共 35 分 01 秒），峰值已分配显存 3.77 GiB。终轮锁定 `320³` 半图达到 **3.584 Å**（$\mathrm{FSC_{true,0.143}}$；无掩膜 4.163 Å；$B = -67.6\text{ Å}^2$），距同掩膜 59k 单遍 Oracle 上限（3.401 Å）仅差 0.18 Å。手性与 `EMD-24572` 一致，对官方密度图的 `CC_mask = 0.848`（跨图 $\mathrm{FSC_{0.5}} = 3.56\text{ Å}$）；与 `PDB 7RMI`（7,205 个重原子，均未移动）刚体嵌合得 `CC_mask = 0.624`、地图—模型 FSC₀.₅ 为 4.24 Å（98.0% 重原子位于正密度内，Switch II / α2 `Trp234 / Phe238 / Phe246` 局部 CC 0.76–0.80）。
- **精确伴随可微 PyTorch 算子（`triton_cryoem/autograd.py`，论文图 7 与表 7）。** 封装前向切片投影（`project_3d_to_2d`）、精确伴随反投影（`backproject_2d_to_3d`，支持三线性 CSR FP32、Op-8 FP64 与 $1\times$ Catmull–Rom 三次插值）、无插值立方点群对称化（`symmetrize_cubic`，$D_2/O$）以及 Friedel 实数秩 5 环形胶束抑制算子（$\Pi_n$），严格完成欧氏 $\leftrightarrow$ Parseval（$m_c \in \{1, 2\}$）梯度度量换算与 $k_x=0$ 边界对称化。在 NVIDIA RTX 4090（CUDA 13.2）上实测：配对伴随误差 $\varepsilon_{\mathrm{pair}} = 1.28\text{--}8.25 \times 10^{-9}$，全算子通过复双精度有限差分梯度检验；$D=128, N=512$ 下多轮稳态前向+反向耗时 `4.27 / 5.69 / 14.61 ms`（峰值显存 `195–272 MiB`，轮间漂移 $\le 0.52\%$，冷启动首次编译单独报告）；缺失锥 L-BFGS+Huber-TV 重构将相关系数从 `0.9087` 提至 `0.9698`（对比 $k_x=0$ 因子 2 遗漏对照停滞 24 步、仅达 `0.9484`）；联合 $\Pi_n$ 抑制的三维变异性分析（3DVA）将构象坐标 $|r|$ 从 `0.4065` 提至 `1.0000`、三维模式 CC 从 `0.1972` 提至 `0.9992`（耗时 `1.55 s`）。
- **标准化自动化程序接口（`triton-cryoem-agent`、`AGENTS.md`、`agent_kit/`、`skills/`，论文图 8 与表 8）与发布审计门禁。** 以确定性 JSON 模式提供 STAR 半集泄漏审计、胶束径向频谱检测、金标准 FSC 与对称筛选、Guinier 锐化、硬件探针及已验证可微算子清单。在 `CryoAgentBench-8` 四模型 $K=3$ 重复受控对照（DeepSeek V4.1 Flash、DeepSeek V4 Pro、GLM-5.3 Flash、GLM-5.3 旗舰版；每侧 96 题次、0 截断）中，总体 `pass@1` 提升 `2.88×`（`25.0% → 71.9% ± 3.1%`，精确双侧 McNemar $p = 2.1 \times 10^{-10}$；5 项常规电镜任务达 `95.0%`，DeepSeek V4 Pro 在 `T1–T7` 连续三轮全过达 `87.5% ± 0.0%`）、输出与思维链 token 压缩 `2.13×–2.18×`（`181.7k → 85.4k`）、按 `6.70 CNY/USD` 官方单价折算的美元成本降低 `55.3%`（`$0.516 → $0.230`，费用方差收窄 `12.8×`）、总耗时提速 `1.68×`。同步新增冷热态分离多轮计时器 `benchmark_operator_steady_state` 与自动化版本同步审计脚本（`benchmarks/scripts/audit_release_versions.py`，[docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md)）。
- **小蛋白的 Stage 0（未解决）。** 我们设计了一套三段式跨蛋白预处理方案：盲 2D 筛选 → 采用 25 点局部 + 24 点全局混合求积的 `C1` 噪声初始化初步三维重构 → 对全栈做固定投影回搜，并使用整数探测器坐标以消除 `D=96` 单精度网格漂移。相关模块在多于一种蛋白上验证之前，保留在 `triton_cryoem/legacy/` 中。
- **文档。** [当前活跃算子数学实现](docs/V023_ACTIVE_OPERATORS_ZH.md)介绍八组运算的公式、代码入口与基准结果；另见[符号对照表](docs/V023_OPERATOR_NOTATION.md)。

### `v0.2.1` —— 零先验 `Ab-Initio`、Polar-Ring 1D FFT 与二维多卡算子

![图 4 — TritonCryoEM v0.2.1 零先验 80S 核糖体从头建模与原生二维多卡分片](figures/v020/fig_v021_abinitio_and_multigpu.png)
<p align="center"><sub><em>图 4 — TritonCryoEM v0.2.1：单张 RX 9070 XT 上从白噪声出发的零先验 80S 核糖体从头建模（4,096 颗粒，中位姿态误差 3.05°，峰值显存 0.44 GiB）及二维（颗粒 × 姿态）多卡分片。</em></sub></p>

![图 5 — 39.8 kDa PKA（PDB 1ATP）上的 SO(3)/SO(2) 极坐标圆环 1D FFT 与 Flash-Decoding WMMA 打分器](figures/v020/fig_polar_ring_scaling_and_kl.png)
<p align="center"><sub><em>图 5 — 39.8 kDa PKA（PDB 1ATP，D=256，2.51 Å）上的 SO(3)/SO(2) 极坐标圆环 1D FFT 与两级 Flash-Decoding WMMA 打分器：渐近纯打分耗时比我们自行实现的同等精度 hipBLASLt 笛卡尔 GEMM 低 26.3×；V=16,384 时常驻模板库 0.914 GB。</em></sub></p>

- **`--mode abinitio`：** 由白噪声构建 80S 初始三维模型（`64³ → 128³` 傅里叶 SGD，RX 9070 XT 上 19.26 min，显存 0.44 GiB），在 4,096 张 EMPIAR-10028 颗粒上中位姿态误差 3.05°（89.1%–92.0% 小于 12°）。
- **`PolarRingScorer` 与对偶 Brick-CSR 构建器（`polar_ring_fft.py`、`polar_template_builder.py`）：** 消去面内角 $\alpha \in SO(2)$，同时完整保留 `0..2L` 像散 CTF 谐波。在 8 个 `(N, V)` 规模点（`N ∈ {256, 1000} × V ∈ {256, 1024, 4096, 16384}`，$Q=3$，PDB 1ATP）上，纯打分耗时为 52.3 ns /（颗粒 · 方向）（14.68 GPose·ptcl/s，$R^2 = 0.997$）。基线为我们自行实现的同等精度 `hipBLASLt` 笛卡尔版本（`A=128 FP16`，1,377.3 ns），渐近慢 26.3×。$V = 16,384$ 时常驻模板库占 0.914 GB（FP16），未分块笛卡尔切片库则需 153.6–307.2 GB。伴随的对偶 Brick-CSR 构建器（无 VGPR 溢出）构建全部 16,384 个视角耗时 0.557 s（`cubic`，核心 401 ms）或 0.329 s（`linear`，核心 160 ms），此前为 2.71 s。
- **`triton_cryoem.distributed`：** 二维（`颗粒 × 姿态`）分片，以及 `ActiveFourierSphere` 与 `PeriodicSphereMStepReducer`。已通过 49 项 `Gloo` 与 GPU 测试；多卡加速比尚未在我们的单卡主机上实测。异构 GPU 池设计见 [`docs/ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md`](docs/ASYNC_HETEROGENEOUS_ARCHITECTURE_ZH.md)。

### `v0.2.0` —— 局部 `Refine3D`、`CtfRefine`、胶束抑制与 32 GB 流式处理

![图 6 — TritonCryoEM v0.2.0 冷冻电镜精修与膜蛋白处理流程](figures/v020/fig_v020_refinement_workflow.png)
<p align="center"><sub><em>图 6 — TritonCryoEM v0.2.0 流程：多尺度局部 Refine3D 与单颗粒 CtfRefine、膜蛋白去垢剂胶束抑制、32 GB 内存台式机上的显存常驻 FP64 流式处理，以及 RELION 4/5 集成。</em></sub></p>

- 在 `16 GB RX 9070 XT + 32 GB DDR4` 台式机上，`0.32°` 贝叶斯 `Top-K` 加权局部搜索加一维欠焦精修，从沉积共识姿态出发在 EMPIAR-10028 上达到 3.125 Å 半图 $\mathrm{FSC}_{0.143}$；从施加 12.0° 与 3.5 px 扰动的姿态出发达到 3.260 Å（中位姿态偏差 0.58°，`128³ → 192³ → 360³`）。
- 环状胶束扣除加 ~4.5 Å 白化在 NK1R–miniGs/q70（EMPIAR-10786）上达到 3.712 Å。
- 圆形 FP16 缓存（45.5 → 16.5 GiB）与显存常驻 FP64 累加（每轮省去约 96 GiB PCIe 传输）可直接接入 RELION 4/5。

---

<!-- BEGIN_V020_TRIAD -->

## 真实电镜数据集验证（80S 核糖体、52 kDa 链霉亲和素与 A 类 GPCR）

![图 7 — EMPIAR-10028 80S 核糖体共识姿态局部精修（3.125 Å）与 12° 扰动姿态恢复（3.260 Å）](figures/v020/fig_v020_ribosome_10028_closed_loop.png)
<p align="center"><sub><em>图 7 — EMPIAR-10028 80S 核糖体：从沉积共识姿态出发的局部 Refine3D（3.125 Å），以及从施加 12.0° / 3.5 px 扰动的共识姿态出发的 6 阶段恢复（3.260 Å）。</em></sub></p>

![图 8 — EMPIAR-10786 A 类 GPCR 膜蛋白复合物三维重构（3.712 Å）与胶束抑制](figures/v020/fig_v020_gpcr_10786_membrane.png)
<p align="center"><sub><em>图 8 — EMPIAR-10786 A 类 GPCR 膜蛋白复合物三维重构（3.712 Å）与胶束抑制。</em></sub></p>

下表分辨率均为金标准双半图 $\mathrm{FSC}_{0.143}$，并经高分辨率相位随机化掩膜校正（Chen et al., 2013；RELION `PostProcess` 约定）：

| 数据集 | 生物样品 | 对称性 | 颗粒数 | 半图 $\mathrm{FSC}_{0.143}$ | 初始姿态与流程 |
|---|---|---|---:|---:|---|
| **EMPIAR-10028（`v0.2.3`）** | 恶性疟原虫 80S 核糖体（3.2 MDa） | `C1` | 93,396 | **3.12 Å**（`3.119 Å`） | 零先验白噪声 + 未对齐频谱 → 完整流程（47 分 53 秒，1× RX 9070 XT）；`3J79+3J7A` 刚体嵌合，地图—模型 FSC₀.₅ 3.69 Å |
| **EMPIAR-10335（`v0.2.3`）** | 链霉亲和素四聚体（52 kDa） | `D2` | 11,402 | **2.64 Å / 2.65 Å** | 用沉积原点重新居中的沉积颗粒栈 + 3.5–4.5 px 合成位移 → P1（`Q49` + 自动 `D2`）→ P2（`S²`）→ P3（`1.5×`）；7 分 29 秒；`6J6K` 刚体嵌合 `CC_mask = 0.807`，地图—模型 FSC₀.₅ 2.93 Å |
| **EMPIAR-10786（`v0.2.3`）** | A 类 GPCR NK1R–miniGs/q70（~135 kDa，LMNG/GDN/CHS 胶束） | `C1` | 59,926 | **3.58 Å**（`3.584 Å`） | 零先验白噪声 + 未对齐频谱 → 完整盲流程（Rank-5 $\Pi_n$ + 独立半掩膜 + 1D Wiener，纯计算 34 分 33 秒 / 含交接 35 分 01 秒，3.77 GiB）；`EMD-24572` `CC_mask = 0.848`，`7RMI` 刚体地图—模型 FSC₀.₅ 4.24 Å |
| **EMPIAR-10028（`v0.2.0`）** | 恶性疟原虫 80S 核糖体（3.2 MDa） | `C1` | 93,396 | **3.125 Å** | 沉积共识姿态 → 局部 Refine3D（0.32° + CtfRefine） |
| **EMPIAR-10028（`v0.2.0`）** | 恶性疟原虫 80S 核糖体（3.2 MDa） | `C1` | 93,396 | **3.260 Å** | 共识姿态 + 12.0° / 3.5 px 扰动 → 6 阶段 Refine3D |
| **EMPIAR-10786（`v0.2.0`）** | A 类 GPCR NK1R–miniGs/q70（~135 kDa，LMNG/GDN/CHS 胶束） | `C1` | 24,000 | **3.712 Å** | 沉积姿态 → 原生 320³ 三维重构 |

> [!NOTE]
> **80S 数值为何不同。** 上表各行与下文图 9 是同一数据集上的不同实验。3.12 Å 为零先验运行（`v0.2.3`）。3.125 Å 为从沉积姿态出发、在 `1.0×` 下的局部精修（`v0.2.0`），3.139 Å 为同一精修在 `1.5×`（`540³`）下的重构；沉积的密度图与验证报告使用 3.139 Å 密度图。3.35 Å（图 9；自动掩膜和相位随机化校正后半图 FSC₀.₁₄₃ 为 3.351 Å）来自固定沉积共识姿态和位移的单遍反投影，未迭代精修姿态或 CTF。图 9 使用 93,650 个颗粒；后续运行使用的紧凑缓存保留 93,396 个（46,705 + 46,691）。两版数据准备程序都会跳过下载失败的栈、越界切片，以及含非有限值或像素绝对值达到 10⁴ 的颗粒，但缺少两次运行可逐栈对照的记录，无法确定这 254 个颗粒差异的来源。

- **`v0.2.3` 零先验 80S 耗时拆解（47 分 53 秒，峰值显存 4.08 GiB，1× RX 9070 XT）：** Stage 0（`2D Class`，半集 1 + 半集 2）1,301.5 s（45.3%）→ Phase 1（`C1` 白噪声，`D=128`）277.6 s（9.7%）→ Phase 2（全局 Polar-Ring E+M）448.8 s（15.6%）→ Phase 3（`local_1..6`，`128³ → 192³ → 360³`）627.3 s（21.8%）→ 终轮精修 + 1D `CtfRefine` + PostProcess 218.2 s（7.6%）；合计 2,873.5 s。
- **`v0.2.3` EMPIAR-10335 消融（4 px 合成平移，P1+P2+P3 共 7 分 29 秒，1× RX 9070 XT）：** 因式化 Q49 条件 E-step 与自动 `D2` 基本域切换使 Phase 1 由 330.9 s → 181.2 s → 108.5 s（1.96 GiB）。软 $S_{\mathrm{mean}}$ 先验、`S²` 基本域、四象限/实 FFT 打分与四峰共享使 Phase 2 由 565.9 s 降至 242.9 s（稳健 2.70 Å）。Phase 3 耗时 97.2 s（1.13 GiB），达到 2.64 Å（原生 `128³`）与 2.65 Å（`1.5×`），与已知中心、无平移的对照组相同（P2 56.8 s，P3 102.4 s）。完整诊断记录见 [`docs/V023_ACTIVE_OPERATORS_ZH.md`](docs/V023_ACTIVE_OPERATORS_ZH.md)。
- **`v0.2.3` 零先验 A 类 GPCR 耗时拆解（纯计算 34 分 33 秒 / 含交接 35 分 01 秒，峰值显存 3.77 GiB，1× RX 9070 XT）：** Stage 0（`2D Class`，半集 1 + 半集 2）711.3 s（34.3%）→ Phase 1（`C1` 白噪声，`D=128`）146.6 s（7.1%）→ Phase 2（全局 Polar-Ring `1024 → 8192`）256.1 s（12.4%）→ Phase 3（`local_1..5`，`128³ → 192³ → 320³`，全程 Rank-5 $\Pi_n$）846.8 s（40.8%）→ 1D `CtfRefine` + `polished` + PostProcess 112.1 s（5.4%）；纯计算合计 2,072.9 s。
- **`v0.2.0` 起始条件：** Part A 从沉积的 EMPIAR-10028 共识姿态出发做局部精修（3.125 Å；$1.5\times$ `540³` 下 3.139 Å）。Part B 先施加 12.00° 与 3.5 px 姿态噪声，再经 6 个独立半集阶段（`128³ → 192³ → 360³`）恢复到 0.58° 中位偏差（3.260 Å）。

### E + M GPU 耗时与端到端总耗时

| 实测任务 | E-step GPU | M-step GPU | E + M GPU 合计 | 端到端总耗时 | 数据读取路径 |
|---|---:|---:|---:|---:|---|
| EMPIAR-10028 Part A：共识姿态局部 Refine3D + CtfRefine（单轮） | 90.632 s | 20.525 s | **111.157 s** | **147.285 s** | 本地 SSD 紧凑缓存（双半集） |
| EMPIAR-10028 Part B：12° 扰动后 6 阶段 Refine3D 恢复 | 1,391.621 s | 320.752 s | **1,712.373 s** | **2,267.312 s** | 本地 SSD 紧凑缓存（6 阶段） |
| EMPIAR-10786 GPCR：流式三维重构 | 0.000 s | 8.839 s | **8.839 s** | **570.231 s** | EBI 远端 HTTP Range 流式读取（无本地颗粒栈） |

| 80S 12° 扰动 Refine3D 阶段 | E-step GPU | M-step GPU | E + M GPU | 读盘与 H2D | 阶段循环总耗时 |
|---|---:|---:|---:|---:|---:|
| S1 (`D=128`) | 15.958 s | 7.500 s | 23.458 s | 3.119 s | 30.244 s |
| S2 (`D=192`) | 25.244 s | 13.723 s | 38.967 s | 4.368 s | 46.243 s |
| S3 (`D=192`) | 305.042 s | 68.384 s | 373.426 s | 15.048 s | 493.063 s |
| S4 (`D=360`) | 305.118 s | 87.994 s | 393.112 s | 25.976 s | 528.748 s |
| S5 (`D=360`) | 365.801 s | 73.756 s | 439.557 s | 32.651 s | 579.630 s |
| S6 (`D=360`) | 374.458 s | 69.395 s | 443.853 s | 37.599 s | 589.384 s |

*计时说明：含初始种子反投影在内，核糖体 6 个阶段 GPU 合计 **1,715.321 s**（循环墙钟 **2,275.868 s**）。GPCR 从 EBI 按字节范围流式读取（总耗时 `570.231 s` 中 GPU 占 `8.839 s`）。* *（2,048 颗粒三组胶束消融耗时 `20.267 s`。）*

<!-- END_V020_TRIAD -->

### 三维密度图公开归档与 wwPDB OneDep 质检报告（[`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)）

![图 9 — 全集 93,650 颗粒 EMPIAR-10028 80S 核糖体密度图、原子模型嵌合与 Guinier 锐化](figures/fig4_full94k_80S_atomic_fit_and_guinier.png)
<p align="center"><sub><em>图 9 — 全集 93,650 颗粒、固定沉积姿态的 80S 核糖体单遍重构（3.35 Å；21.62 s = 单独测量的 M = 64 E 步 0.85 s 与 M 步 20.77 s 之和；仅为 GPU 计时，并非墙钟时间）、rRNA / 侧链密度嵌合与自动 Guinier 锐化。</em></sub></p>

密度图、半图、掩膜、`Coot 1.3.3` 蛋白局部弛豫坐标（rRNA 与离子未移动；蛋白中位位移 0.19 Å）及 wwPDB OneDep 验证 PDF（`3J79` 60S + `3J7A` 40S）归档于 [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)（[首版 `25140512`](https://zenodo.org/records/25140512)）：

| 密度图与原子坐标组合 | 完整 80S `Phenix 2.2.1 CC_mask` | 60S / 40S 拉氏图异常率 | `Cβ` 偏差（`60S+40S`） | 说明 |
|---|---:|---:|---:|---|
| 沉积 `3J79 + 3J7A` 对 `EMD-2660`（`3.20 Å`） | `0.6602` | `2.42% / 4.16%` | `92` | 已发表基线 |
| 沉积 `3J79 + 3J7A` 对 **RX 9070 XT 密度图**（`3.139 Å`，未移动原子） | **`0.7051`** | `2.42% / 4.16%` | `92` | 模型相同、密度图不同：CC 变化仅来自密度图 |
| `Coot 1.3.3` 蛋白局部弛豫 `3J79 + 3J7A` 对 **RX 9070 XT 密度图** | **`0.7127`** | **`1.96% / 3.39%`** | **`12`** | 固定 rRNA 时的 Clashscore：`+0.71 / +1.04`（约 PDB 第 50–68 百分位） |

---

## RELION 3.1 / 4 / 5 集成（`triton-cryoem-relion`）

[![RELION External 作业](https://img.shields.io/badge/RELION_GUI-External_Job_Tab-004B87?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![External Reconstruct 钩子](https://img.shields.io/badge/Refine3D_%2F_Class3D-EXTERNAL__RECONSTRUCT_Hook-2A7B76?style=for-the-badge)](triton_cryoem/relion_bridge.py)
[![支持 AMD 与 NVIDIA](https://img.shields.io/badge/Hardware-NVIDIA_CUDA_%7C_AMD_ROCm-C78A49?style=for-the-badge)](triton_cryoem/relion_bridge.py)

> [!IMPORTANT]
> **已在使用 RELION？** 现有的挑颗粒、CTF 估计结果与 `.star` 目录均保持不变。
> 安装（`pip install -e .`）后，`triton-cryoem-relion` 可读取 RELION 3.0 / 3.1 / 4 / 5 的欧拉角、像素或埃单位平移原点、光学组及全零 Zernike 元数据，在 AMD ROCm、NVIDIA CUDA 或 CPU 上直接运行完整 `v0.2.3` 算子管线，并写出 `RELION_OUTPUT_NODES.star` 与作业结束标记。完整参数与 GUI 填表说明见 [docs/RELION_BRIDGE_ZH.md](docs/RELION_BRIDGE_ZH.md)（[English Guide](docs/RELION_BRIDGE.md)）。

所有 External 作业模式均可在 RELION GUI（*External* 标签页，可执行程序填 `triton-cryoem-relion`，原生支持 `--in_parts`、`--in_3dref`、`--in_mask`）或命令行中运行：

```bash
# Stage 0 —— 无参考二维分类与颗粒定心（Op-1 + Op-2）
triton-cryoem-relion --in_parts Extract/job001/particles.star \
  --o External/job002_class2d/ --mode class2d --class2d_box_size 128 \
  --class2d_classes 32 --iterations 10 --mass_kda 500 --devices auto

# Phase 1 —— 从白噪声生成零先验三维初模（Op-3）
triton-cryoem-relion --in_parts External/job002_class2d/run_data.star \
  --o External/job003_abinitio/ --mode abinitio --sym C1 \
  --abinitio_coarse_method auto --devices auto

# Phase 2 —— 半集独立金标准 SO(3)/SO(2) 极坐标环全局搜索（Op-6 + Op-8）
triton-cryoem-relion --in_parts External/job002_class2d/run_data.star \
  --in_3dref External/job003_abinitio/run_class001.mrc --o External/job004_global/ \
  --mode global --sym C1 --global_views 1024,2048,4096 --solvent_mask auto --devices auto

# Phase 3 —— 多尺度局部 Refine3D（贝叶斯 Top-K 软后验 M-step、彩色噪声白化、配对局部锥与一维 CtfRefine、
#           可选 Rank-5 环形胶束抑制 --micelle on|auto、半集独立掩膜 + 一维 Wiener 与 Chen 2013 后处理）
triton-cryoem-relion --in_parts External/job004_global/run_data.star \
  --in_3dref External/job004_global/run_class001.mrc --o External/job005_refine/ \
  --mode refine --sym C1 --iterations 1 --posterior_mode soft --whitening 1 \
  --defocus_polish 1 --micelle auto --solvent_mask auto --wiener_filter 1 --oversample 1.5 --devices auto

# 全流程零先验盲重构（Stage 0 -> Phase 1 -> Phase 2 -> Phase 3 -> 后处理）
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job006_blind/ --mode blind --sym C1 --micelle auto --defocus_polish 1 --devices auto

# 基于已有姿态的直接三维重构（自动立方晶格对称折叠与可选掩膜 FSC）
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job007_rec/ --mode reconstruct --sym O --oversample 1.5 --solvent_mask auto --devices auto
```

全部选项见 `triton-cryoem-relion --help`（或 `--version`）；RELION GUI 填表与膜蛋白参数方案见 [docs/RELION_BRIDGE_ZH.md](docs/RELION_BRIDGE_ZH.md)。

**官方 `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` 钩子 —— 替换 RELION `Refine3D` / `Class3D` 内部的重构步骤。** 设置 `--external_reconstruct` 后，RELION 会在每次半图重构时调用外部程序：

```bash
# 1. 在启动 RELION GUI 或 relion_refine 之前，将 RELION 指向桥接程序
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
# 2. 在 Refine3D / Class3D 作业的 Running → "Additional arguments" 中加入 "--external_reconstruct"
#    （或将其追加到 relion_refine 命令行）
```

随后 RELION 调用 `triton-cryoem-relion <run_itXXX_halfY_classZZZ_external_reconstruct.star>` 并读回重构的密度图；角度搜索仍由 RELION 完成。

---

## 核心 GPU 算子架构

![图 10 — 系统架构与 D=192 80S 核糖体验证](figures/fig1_overview_and_80S_ribosome.png)
<p align="center"><sub><em>图 10 — 跨厂商 Triton 算子管线与 D=192 EMPIAR-10028 80S 核糖体半图重构。</em></sub></p>

![图 11 — 传统四维切片广播与原子写 vs. TritonCryoEM 紧凑共享切片与无锁 CSR Gather](figures/fig_workflow_comparison.png)
<p align="center"><sub><em>图 11 — 算子对比：未融合的 [N, M, D, D//2+1] 四维切片广播与 DC 中心 atomicAdd 串行化 vs. TritonCryoEM 紧凑掩膜切片打包 + 分块 E-step 与无锁平面到体素块 CSR Gather M-step。</em></sub></p>

未融合的 PyTorch 电镜循环（`PyTorch` + `C++/CUDA` 投影器）在 E-step 中分配 `[N, M, D, D//2+1]` 四维切片缓冲（$D=320, N=1,024, M=64$ 时为 25.16 GiB），并在 M-step Scatter 时于 DC 原点（`k = 0`）的 `atomicAdd` 写入上串行化。

- **紧凑切片 + 分块 E-step（`triton_estep_pose_search_v2`）。** `v2` 从不分配 `[N, M, D, H]`。它对每个颗粒一次性打包经平移与 CTF 加权的颗粒特征 `[N, 3, K]`，对每个姿态一次性抽取共享候选切片 `[M, 2, K]`（存储量 $O(NK + MK)$），并在片上收缩 `[N, M]` 残差分块（`_estep_scores_v2`；无缓冲的 `_estep_scores_fused_v2` 保留作消融对照，`triton_estep_local_cone` 在寄存器内为每个颗粒的局部锥打分）。$D=320$ 时工作显存由 25.16 GiB 降至 486 MiB（−98.1%）。在 Tesla T4 上比同卡分块 PyTorch + `torch-projectors` 快 34.8×–40.1×；与编译版 RELION 5 HIP/CUDA 的对比尚未进行。
- **无锁 CSR Gather M-step（`triton_mstep_backproject_v2`）与离散伴随性。** 借助平面到体素块（$4^3$）的 CSR 索引表，每个 64 线程工作组在寄存器内累加其所属体素块，内部无需原子操作。对 $D=192\dots 320$，在 RX 9070 XT 上比原子写 Scatter 快 10.1×–10.5×，在 Tesla T4 上比 CUDA C++ `torch-projectors` 快 2.43×–3.30×。在全部 8 款测试显卡上，实内积 FP32 伴随误差均低于 $10^{-7}$（`tl.constexpr` 在编译期剔除未启用的平移与 $4^3$ 三次插值模板）。

---

## 跨厂商 8 款显卡算子矩阵（$N = 1,024$ 颗粒，$M = 64$ 候选姿态）

同一份 Python 算子源码通过 [`cryo_bench_harness.py`](cryo_bench_harness.py) 在 8 款显卡（9 套系统，2018–2026）上实测，覆盖 AMD `Vega 20`、`RDNA 3`、`RDNA 4` 与 NVIDIA `Turing`、`Ada`、`Blackwell`：

| 盒尺寸 $D$ (`3D Half-Vol`) | **Tesla T4（`C++ 基线`）** | **Tesla T4（`Triton V2`）** | RX 9070 XT (`64MB` IC) | RTX 4090 (`72MB` L2) | RTX 5090 (`96MB` L2) `cu128` \| `cu132` | RTX 4080 (`64MB` L2) `V2` [`V1`] | RTX 4060 Ti (`32MB` L2) | Instinct MI50 (`gfx906` HBM2) | Radeon 780M (`gfx1103` 核显) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** (`1.03 MiB`) | `34.13 / 4.16` | `0.89 / 8.01` | **`0.38 / 1.48`** | `0.59 / 1.78` | **`0.23/2.01`** \| `0.46/1.50` | `0.56 / 8.58` [`1.42`] | `0.44 / 3.98` | `0.67 / 4.47` | `1.69 / 14.82` |
| **128** (`8.12 MiB`) | `122.8 / 24.8` | `3.06 / 22.1` | **`1.21 / 4.36`** | `1.19 / 2.68` | **`0.66/3.28`** \| `1.10/2.45` | `1.73 / 21.40` [`4.55`] | `1.62 / 13.21` | `1.94 / 10.27` | `6.30 / 46.92` |
| **192** (`27.28 MiB`) | `292.2 / 89.5` | `8.00 / 36.8` | **`2.27 / 9.89`** | **`3.05 / 5.09`** | **`1.46/5.36`** \| **`1.68/3.99`** | `4.31 / 21.79` [`10.07`] | `3.69 / 30.56` | `4.28 / 21.92` | `14.87 / 105.97` |
| **256** (`64.50 MiB`) | `576.2 / 154.7` | `15.4 / 63.1` | **`4.10 / 16.22`** | **`5.04 / 8.32`** | **`2.58/9.76`** \| **`3.61/6.13`** | `7.48 / 30.81` [`19.93`] | `6.28 / 47.61` | `7.45 / 38.49` | `33.24 / 179.47` |
| **320** (`125.78 MiB`) | `897.5 / 327.8` | `25.8 / 99.5` | **`6.78 / 28.41`** | **`7.50 / 12.90`** | **`4.08/14.20`** \| **`5.60/9.57`** | `11.55 / 39.19` [`40.01`] | `9.87 / 69.91` | `11.84 / 57.27` | `42.30 / 295.05` |

*读表方法：每个单元格为 `E-step / M-step` 耗时（ms）。`Tesla T4（C++ 基线）` 为同一张 T4 上的分块 PyTorch + `torch-projectors` CUDA C++。`cu128 | cu132` 为 RTX 5090 分别使用 CUDA 12.8 与 CUDA 13.2 构建的 PyTorch 的两次运行。RTX 4080 一列中方括号内的 `[V1]` 为旧版原子写 Scatter 核（`triton_mstep_backproject_v1`）的 M-step 耗时，与 V2 CSR Gather 耗时并列。原始 JSON 位于 [`benchmarks/results/`](benchmarks/results/)。* 在 RTX 4090 与 RTX 5090（`cu132`）上，$D \ge 192$ 时 V2 CSR Gather 快于 V1 原子写 Scatter；RTX 5090 启用 CUDA Graph 后 $320^3$ 合计 E+M 为 13.01 ms。$D=192$ 时，RX 9070 XT 每 \$1,000 的算子吞吐为 RTX 4090 的 1.79×（每 \$1,000 每秒迭代 137.4 对 76.9 次；按美国首发官方建议价归一化，2025-03-06 的 \$599 对 2022-10-12 的 \$1,599，不计主机其余硬件成本）；Radeon 780M 笔记本核显（共享内存 < 2 GiB）比 T4 C++ 基线快 3.16×–3.63×。

![图 12 — 跨厂商吞吐桥接与 Roofline](figures/fig2_cross_vendor_bridge_and_roofline.png)
<p align="center"><sub><em>图 12 — 跨厂商 GPU 吞吐桥接、显存带宽扩展性与每 \$1,000 硬件成本吞吐。</em></sub></p>

![图 13 — Infinity Cache 相变与工作显存压缩](figures/fig3_infinity_cache_phase_transition.png)
<p align="center"><sub><em>图 13 — 五档末级缓存容量的扩展曲线与 98.1% 的 E-step 工作显存压缩。</em></sub></p>

---

## 16 GB 消费级显卡上的大提取框（$D \to 1024^3$）与傅里叶超采样

高欠焦时，携带 2–3 Å 信息的 CTF 条纹会向颗粒外扩展超过 120–240 Å。保留这些信号需要更宽的提取框（$512^2\text{–}1024^2$）或 $1.5\times / 2.0\times$ 傅里叶填充（`RELION pad=2`）。由于不分配四维切片缓冲，16 GB RX 9070 XT 可运行至 $D = 1024^3$：

| 盒尺寸 $D$ | 电镜应用场景（`M=64, HAS_SHIFTS=True`） | 3D 复数半空间 | 未融合 4D 切片缓冲 ($N=1024$) | Triton V2 E-Step 峰值显存 / 吞吐 | Triton V2 M-Step 峰值显存 / 吞吐 | 折算 9.37 万颗粒、M=64 姿态单趟 E+M |
|---:|---|---:|---:|---:|---:|---:|
| **`360³`** | 80S 核糖体 $1.0\times$ 原生盒（`1.34 Å/px`） | `179.0 MiB` | `31.8 GiB` *(OOM 16G)* | **`0.48 GiB`** / `5.94 MPose-P/s` | **`0.63 GiB`** / `23.97 kSlices/s` | `~4.9 s` |
| **`512³`** | 高欠焦防离域提取框 | `514.0 MiB` | `64.2 GiB` *(OOM 48G)* | **`1.11 GiB`** / `2.64 MPose-P/s` | **`1.49 GiB`** / `13.15 kSlices/s` | `~9.4 s` |
| **`540³`** | **$1.5\times$ 傅里叶超采样** | `602.9 MiB` | `71.5 GiB` *(OOM 64G)* | **`1.26 GiB`** / `2.48 MPose-P/s` | **`1.71 GiB`** / `12.80 kSlices/s` | `~9.7 s` |
| **`720³`** | **$2.0\times$ 超采样**（RELION `pad=2`） | `1.39 GiB` | `126.9 GiB` *(OOM 80G)* | **`2.58 GiB`** / `1.40 MPose-P/s` | **`3.55 GiB`** / `7.15 kSlices/s` | `~17.4 s` |
| **`1024³`** | **病毒衣壳 / 宽 CTF 离域提取框**（**在 $N=128$ 下实测**） | **`4.01 GiB`** | **`256.5 GiB`** *(>3× H100)* | **`5.31 GiB`** / `0.42 MPose-P/s` | **`7.54 GiB`** / `2.85 kSlices/s` | `~47.1 s` |

*最后一列将实测吞吐外推到 9.37 万个颗粒、每个颗粒对 M = 64 个候选姿态打分的情形。实际精修中每个颗粒需评估的姿态多得多，且需迭代多轮，因此这些数值是下限，而非精修耗时。$1024^3$ 一行在每批 $N = 128$ 个颗粒（而非 1,024）下测得。*

在固定姿态的 2,947 张 EMPIAR-10028 颗粒网格化对比（`E = 0`）中，$1.5\times$ 傅里叶超采样（$540^3$）配合 $\mathrm{sinc}^2$ 实空间网格校正，外缘球壳的密度保真度与 $2.0\times$ `pad=2`（$720^3$）相当，同时三维体素内存减少 2.37×：

| 网格模式（`2,947` 张原生 `360×360` 颗粒） | 三维网格 | E + M GPU（`E=0`） | 无掩膜半图 $\text{FSC}_{0.143}$ | 对 `EMD-2660` 外部 $\text{FSC}_{0.143}$ | 高频平均 $\overline{\text{FSC}}_{8\to 3.6\text{ Å}}$ | 外缘球壳（$95\text{–}145\text{ Å}$）CC |
|---|---:|---:|---:|---:|---:|---:|
| **`1.0×` 三线性插值** | $360^3$ | **`0.60 s`** | `21.28 Å` | `4.596 Å` | `0.1829` | `0.4105` |
| **`1.0×` Catmull–Rom 三次插值** | $360^3$ | `8.49 s` | **`14.81 Å`** | **`4.479 Å` (`+0.12 Å`)** | **`0.1876`** | `0.4102` |
| **`1.5×` 超采样 + $\mathrm{sinc}^2$** | $540^3$ | **`3.57 s`** | `20.33 Å` | **`4.481 Å` (`+0.12 Å`)** | `0.1839` | **`0.4131`** |
| **`2.0×` 超采样 + $\mathrm{sinc}^2$** (`pad=2`) | $720^3$ | **`2.71 s`** | `20.34 Å` | **`4.482 Å` (`+0.12 Å`)** | `0.1832` | **`0.4131`** |

*`+0.12 Å` 为相对 `1.0×` 三线性插值一行在对 EMD-2660 外部 FSC 上的改善。仅有 2,947 个颗粒时，无掩膜半图 FSC 受噪声限制，不用于比较各模式。结论：三次插值与超采样带来相同的外部 FSC 提升；`1.5×` + $\mathrm{sinc}^2$ 在外缘球壳上与 `2.0×` 相当，内存更少，且比三次插值快 2.4×。*

---

## 安装与 Python 快速上手

**已测试的配置**

| 操作系统 | GPU | PyTorch | 说明 |
|---|---|---|---|
| Windows 11（原生 ROCm 7.13.0） | RX 9070 XT（`gfx1201`） | `2.9.1+rocm7.13.0`，`triton-windows 3.9.0.post30`，Python 3.12.16 | 图 1–3 的完整重构 |
| WSL2 | RX 9070 XT（`gfx1201`） | `2.13.0a0+rocm7.13.0a20260416` | 算子矩阵 |
| Linux | Tesla T4 | `2.15.0+cu132` | 算子矩阵 |
| Linux | RTX 4060 Ti | `2.8.0+cu128` | 算子矩阵 |
| Linux | Intel Arc B580 | `2.16.0+xpu`, Triton XPU 3.9.1 | [傅里叶算子与调度](docs/INTEL_XPU.md) |
| Windows 11 | RTX 4080 | `2.8.0+cu128` | 算子矩阵 |
| Windows 11 | RTX 4090 | `2.11.0+cu128` | 算子矩阵 |
| Linux / Windows | RTX 5090 | `2.10.0+cu128` / `2.12.0+cu132` | 算子矩阵（`cu128` / `cu132` 两列） |
| Linux | Instinct MI50（`gfx906`；驱动上报名称为 Radeon Pro VII） | `2.9.1+rocm6.3` | 算子矩阵 |
| 未单独记录 | Radeon 780M（`gfx1103`） | `2.14.0+rocm10.1.0`，Triton 3.8.0 | 算子矩阵 |
| macOS 27.4 | Apple M2 Pro | `2.15.0` | [Metal 算子、RELION 和第一阶段重构](docs/APPLE_SILICON.md) |

三份教程在 Linux 上的全程耗时尚未单独测量。

### 方案 A —— NVIDIA CUDA（`sm_75` Turing 至 `sm_120` Blackwell）
```bash
pip install "torch>=2.4" "triton>=3.0" numpy
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
pip install -e ".[dev]"
```

### 方案 B —— AMD ROCm（Linux / WSL2，RDNA 3 / RDNA 4 / CDNA）
```bash
# RDNA 4（gfx1200 / gfx1201）。RDNA 3 使用 https://rocm.nightlies.amd.com/v2/gfx110X-all/；
# 其他架构在 https://rocm.nightlies.amd.com/v2/ 下有各自的索引
pip install --pre torch triton --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/
pip install numpy pytest scipy mrcfile
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
pip install --no-build-isolation --no-deps -e .
```

也可按照 [AMD PyTorch-on-Radeon 指南](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html) 安装稳定版 ROCm wheel。

### 方案 C —— 原生 Windows 上的 AMD ROCm（PowerShell，RX 9070 XT）
```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install --index https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1201]==2.9.1+rocm7.13.0"
uv pip install --default-index https://pypi.org/simple/ "triton-windows==3.9.0.post30"
uv pip install numpy scipy mrcfile pillow pytest
uv pip install --no-deps -e .
$env:CC = "$env:VIRTUAL_ENV\Lib\site-packages\triton\runtime\tcc\tcc.exe"   # Triton 随附的 TCC 编译器
```
以上命令根据已安装的包整理，并用 `uv --dry-run` 检查过；尚未在空环境中重新完整安装。来源：[AMD PyTorch wheel 索引](https://repo.amd.com/rocm/whl-multi-arch/torch/)、[triton-windows 3.9.0.post30](https://pypi.org/project/triton-windows/3.9.0.post30/)。[EMPIAR-10335 教程](docs/EMPIAR_10335_ZH.md)给出了全部命令的 PowerShell 版本。

### 冒烟测试
```bash
python -c "import torch, triton; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.version.hip or torch.version.cuda, triton.__version__)"
python -m pytest -q tests/test_empiar10028_example.py   # 预期 2 passed（仅 CPU）
```
ROCm 版 PyTorch 同样通过 `torch.cuda` 访问 GPU。

### Python API（兼容 `warpem/torch-projectors` 坐标约定）

`triton_estep_pose_search` 为当前默认入口，与 `triton_estep_pose_search_v2` 是同一函数。`triton_mstep_backproject` 按每次调用选择内核：在 ROCm 上以及 CUDA 的大多数情况下使用 V2 CSR Gather（`triton_mstep_backproject_v2`），在少数实测更快的 CUDA 设备/盒尺寸组合上使用 V1 原子写 Scatter（`_v1`）。显式的 `_v1` / `_v2` 名称保留用于基准测试。下例使用随机张量；读取真实数据请使用 [`triton_cryoem/relion_bridge.py`](triton_cryoem/relion_bridge.py) 中的 `read_star` 与 `read_mrc`，或参考 [`benchmarks/cryoem/pack_empiar10028_example.py`](benchmarks/cryoem/pack_empiar10028_example.py) 中的缓存打包程序。

```python
import torch
from triton_cryoem import (
    triton_estep_pose_search,
    triton_mstep_backproject,
    wiener_reconstruct_3d,
)

D, N, M = 192, 1024, 64
H = D // 2 + 1
device = "cuda"  # NVIDIA CUDA 与 AMD ROCm 调用方式相同

# 1. 中心对齐的实空间参考体 -> rfftn 三维复数半空间 [D, D, D//2+1]
real_map = torch.randn((D, D, D), device=device, dtype=torch.float32)
V_ref = torch.fft.rfftn(torch.fft.fftshift(real_map)).to(torch.complex64).contiguous()

# 2. 颗粒二维半频谱 [N, D, H]、候选旋转矩阵 [M, 3, 3]、
#    9 列 CTF 参数 [du_A, dv_A, astig_rad, lambda_A, cs_A, amp_contrast, apix_A, bfac_A2, phase_rad]
#    以及可选的二维像素平移 [N, 2]
particles = torch.randn((N, D, H), device=device, dtype=torch.complex64)
R_candidates = torch.eye(3, device=device).unsqueeze(0).repeat(M, 1, 1).contiguous()
ctf_params = torch.tensor(
    [[15000.0, 15500.0, 0.35, 0.019687, 2.0e7, 0.10, 1.34, 0.0, 0.0]],
    device=device,
).repeat(N, 1).contiguous()
shifts_px = torch.zeros((N, 2), device=device, dtype=torch.float32)

# 3. 融合 E-step 姿态搜索 -> [N, M] 平方残差分数
scores = triton_estep_pose_search(
    V_ref, particles, R_candidates, ctf_params,
    shifts=shifts_px, interpolation="linear",
)
R_best = R_candidates[torch.argmin(scores, dim=1)].contiguous()

# 4. 无锁 M-step 加权三维反投影 + Wiener 滤波
G_num, G_den = triton_mstep_backproject(
    particles, R_best, ctf_params,
    shifts=shifts_px, interpolation="linear",
)
reconstructed_map = wiener_reconstruct_3d(G_num, G_den, regularization=1.0)
```

---

## 社区 GPU 基准测试（3 分钟便携工具包）

[![一键基准测试工具包](https://img.shields.io/badge/%E2%9A%A1_1--Click_Benchmark_Kit-friend__benchmark__kit%2F-004B87?style=for-the-badge)](friend_benchmark_kit/README.md)
[![提交 GPU 测试结果](https://img.shields.io/badge/%F0%9F%8F%86_Submit_Your_GPU_Score-GitHub_Issue-2A7B76?style=for-the-badge)](../../issues/new?template=gpu_benchmark_submission.yml)
[![当前多卡矩阵](https://img.shields.io/badge/%F0%9F%93%8A_Current_Leaderboard-8_GPUs_%2F_9_Systems-C78A49?style=for-the-badge)](benchmarks/results/MULTI_GPU_MATRIX.md)

> [!TIP]
> **便携 GPU 基准测试（`friend_benchmark_kit/`，约 3 分钟）。**
> Windows 上双击 `Run_Benchmark_Windows.bat`，Linux / WSL2 上运行 `bash friend_benchmark_kit/run_friend_benchmark.sh`（[独立发布压缩包](../../releases/latest)；无需 Visual Studio 或 CUDA Toolkit）。工具对 $D = 64 \dots 320$ 计时并做 FP32 伴随检验。请将生成的约 40 KB `results_out/*.zip` 附在 [GPU 基准测试提交 issue](../../issues/new?template=gpu_benchmark_submission.yml) 中。尤其欢迎 RTX 4070 / 4080 SUPER、RTX 5070 / 5070 Ti / 5080、RX 7900 XTX 与 RX 9070 的结果。

### 开发者测试命令

完整套件分两个 Python 进程运行。导入盲搜精修模块会在当前进程安装审计钩子，禁止访问 `run_data.star`，其中包括 RELION 测试创建的临时文件。下方命令保留盲搜保护并运行全部测试。单独运行一个文件可用 `python -m pytest tests/test_repro10335.py`。

安装了 Triton 的主机可另用 `python benchmarks/scripts/run_tests.py --interpreter-only`，在隐藏加速设备的新进程中运行 CPU 内核解释器测试。Triton 3.4.0 配合 NumPy 2.2.5 已实测通过。搭配 NumPy 2.4.6 时，该解释器在处理循环索引时出现标量转换错误。

```bash
# 运行完整的单元、极坐标圆环、对偶 Brick-CSR、多卡与仓库卫生测试套件
python benchmarks/scripts/run_tests.py -v

# 在克隆的开发环境中运行五档盒尺寸算子基准测试
bash benchmarks/scripts/run_portable_benchmark.sh

# 从保存的 JSON 报告刷新 README 中的生物学基准表格
python -B benchmarks/plotting/update_readme_v020.py --data-root /path/to/triton_cryoem_data
```

---

## 仓库目录结构

```text
triton-cryoem/
├── README.md / README_ZH.md             # 中英双语项目总览与快速上手
├── pyproject.toml                       # 纯 Python 包与命令行入口配置 (v0.2.3)
├── triton_cryoem/                       # 可导入的 Python 包 (`import triton_cryoem`)
│   ├── kernels.py                       # 核心 Triton E-step、M-step、超采样与三维 Wiener 算子
│   ├── class2d.py, cnn_center.py, harmonic_reuse.py & pose_gauge.py
│   │                                    # Stage 0 半角正规算子、解析傅里叶 CNN 与规范中心
│   ├── ab_initio.py, _pose_cache.py & _pose_wmma.py
│   │                                    # 零先验从头建模、cached_v2 与 WMMA 筛选粗搜索
│   ├── polar_ring_fft.py, _polar_row_topk.py, _polar_shift_wmma_v2.py & polar_template_builder.py
│   │                                    # 四象限极坐标 FFT、行极大 Top-16、实 FFT 与对偶 Brick-CSR
│   ├── _mstep.py & refinement_v2.py     # 源端白化因式化 FP64 M-step、HT 梯度、配对局部锥与 CtfRefine
│   ├── distributed.py                   # 二维多卡分片、ActiveFourierSphere 与周期 k 步 M-step 规约
│   ├── symmetry.py                      # 133 种点群设置、对称轴检测与立方折叠
│   ├── micelle.py & postprocess.py      # Rank-5 环形胶束抑制、半集独立软掩膜、一维 Wiener 与 Chen 2013 后处理
│   ├── math_tools.py & math_tools_nextgen.py
│   │                                    # 环形干扰参考算子、纤维表及下一代埃瓦尔德球/构象参考算子
│   ├── relion/ & relion_bridge.py
│   │                                    # 模块化 RELION 3.0–5.0 STAR 解析、Stage 0–Phase 3 / blind CLI 与外部重构钩子
│   └── legacy/                          # 隔离存放的历史与实验性试点模块（不在活跃主干内）
├── docs/                                # 教程、活跃算子报告、RELION 桥接指南、流程方案与路线图
│   ├── RELION_BRIDGE.md / _ZH.md        # 完整 triton-cryoem-relion GUI 与 CLI 指南（v0.2.3 全套模式）
│   ├── EMPIAR_10028.md / _ZH.md         # 图 1 的分步复现教程
│   ├── EMPIAR_10335.md / _ZH.md         # 图 2 的分步复现教程
│   ├── EMPIAR_10786.md / _ZH.md         # 图 3（A 类 GPCR）的分步复现教程
│   ├── V023_ACTIVE_OPERATORS.md / _ZH.md # 当前活跃算子数学实现
│   ├── OPERATOR_SELECTION_GUIDE*.md     # 针对大复合物、小蛋白与膜蛋白的分步算子方案
│   ├── ROADMAP.md / ROADMAP_ZH.md       # 各版本里程碑（`v0.1.x` -> `v0.2.x` -> `v0.3.0`）
│   ├── PATCHES_V02X.md / _ZH.md         # 已合入 `v0.2.x` 补丁说明汇总（`PR #1`–`#11`）与开放问题说明
│   ├── ASYNC_HETEROGENEOUS_ARCHITECTURE*.md # 解耦式高校/实验室异构 GPU 池架构蓝图
│   └── BENCHMARK_REPORT.md / _ZH.md     # 完整 Roofline、ISA 与算子技术报告
├── figures/                             # 统一 300-DPI 图集（基线图 + v020/ 子目录）
│   ├── fig1..fig4 & fig_workflow_*      # 核心算子示意、Roofline 与全栈 80S 总览
│   └── v020/                            # v0.2.x 精修、从头建模、80S、10335 与 GPCR 图
├── paper/                               # v0.2.3 方法论文预印本 PDF、LaTeX 源码与配图
│   ├── TritonCryoEM_v023_Preprint.pdf   # 17 页英文双栏正式预印本
│   ├── manuscript_v023_draft.tex        # 可直接编译的 LaTeX 源码
│   └── fig{1,2,6,7,8}_v023_*_en.png     # 流程总览、核心算子、跨厂商、可微算子与程序接口对比图
├── benchmarks/                          # 分类的硬件与冷冻电镜基准测试套件
│   ├── cryoem/                          # 真实生物数据管线 (EMPIAR-10028、EMPIAR-10335 与 EMPIAR-10786)
│   ├── plotting/                        # 出图脚本、多卡汇总器与 README JSON 同步
│   ├── scripts/                         # 便携五档盒尺寸基准脚本与 GPU 遥测探针
│   └── results/ & hw_telemetry/         # 8 卡 / 9 系统实测 JSON 日志与 ISA 寄存器遥测
├── friend_benchmark_kit/                # 一键 Windows/Linux 社区 GPU 基准测试工具（无重复拷贝）
├── tests/                               # Pytest GPU、对称性、数值精度与仓库卫生测试
└── SPEC.md / cryo_bench_harness.py / triton_cryoem_kernels.py
                                         # 算子规范、五档盒尺寸基准脚本与扁平内核入口
```

---

## 贡献与联系

- **问题与疑问：** 请提交 [GitHub issue](../../issues)。重构相关问题请附上运行日志末尾与 `progress.json`（不要附数据）。
- **GPU 测试结果：** 请使用 [GPU 基准测试提交模板](../../issues/new?template=gpu_benchmark_submission.yml)。
- **代码贡献：** 欢迎提交 pull request；请先运行 `python benchmarks/scripts/run_tests.py`。
- **联系人：** Gongyu Liu · [m1yahanya.yu@gmail.com](mailto:m1yahanya.yu@gmail.com) · ORCID [`0009-0003-3700-0290`](https://orcid.org/0009-0003-3700-0290)。

## 开源许可、引用与数据致谢

- **许可与归档 DOI：** 代码采用 MIT 许可（`v0.2.3`；软件概念 DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950)，[`CITATION.cff`](CITATION.cff)）。重构的三维密度图、未滤波半图、掩膜、局部弛豫坐标及 wwPDB OneDep 验证 PDF 由 Gongyu Liu（`0009-0003-3700-0290`）归档于数据集概念 DOI [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)（[首版](https://zenodo.org/records/25140512)，**CC BY 4.0**）。描述 `v0.2.3` 的方法论文预印本已发布于 [`paper/TritonCryoEM_v023_Preprint.pdf`](paper/TritonCryoEM_v023_Preprint.pdf)（[LaTeX 源码](paper/manuscript_v023_draft.tex)）。
- **公开冷冻电镜数据集：** **EMPIAR-10028**（恶性疟原虫 80S 核糖体，Wong et al., *eLife* 2014；**EMD-2660** / **PDB 3J79, 3J7A**）、**EMPIAR-10335**（单层石墨烯上的 52 kDa 链霉亲和素，Han et al., *PNAS* 2020；**EMD-20907** / **PDB 6J6K**）与 **EMPIAR-10786**（人源 NK1R–miniGs/q70 A 类 GPCR 复合物，Harris et al., *Nat. Chem. Biol.* 2022；**EMD-24572** / **PDB 7RMI**）。
- **基线参考：** 跨厂商 C++/CUDA 对照使用 [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors)（`v0.13.1`, Tegunov et al.）。
