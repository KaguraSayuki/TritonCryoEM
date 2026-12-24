# TritonCryoEM (`v0.2.3`) —— 中文说明文档

**[English README](README.md) | 中文文档 | [论文预印本 PDF (v0.2.3)](paper/TritonCryoEM_v023_Preprint.pdf) | [完整基准与 API](docs/V023_BENCHMARKS_AND_API_ZH.md) | [RELION 桥接指南](docs/RELION_BRIDGE_ZH.md) | [AI Agent 指南 (AGENTS.md)](AGENTS.md) | [路线图](docs/ROADMAP_ZH.md)**

[![预印本 PDF](https://img.shields.io/badge/%E9%A2%84%E5%8D%B0%E6%9C%AC_PDF-v0.2.3-8B1E3F.svg)](paper/TritonCryoEM_v023_Preprint.pdf)
[![Version 0.2.3](https://img.shields.io/badge/version-0.2.3-2E6A9B.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-004B87.svg)](LICENSE)
[![代码 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093950.svg)](https://doi.org/10.5281/zenodo.25093950)
[![密度图与 wwPDB](https://img.shields.io/badge/Zenodo_%E5%AF%86%E5%BA%A6%E5%9B%BE%E4%B8%8E_wwPDB-10.5281%2Fzenodo.25140511-1678C2.svg)](https://doi.org/10.5281/zenodo.25140511)
[![GPU: ROCm | CUDA | XPU | Metal](https://img.shields.io/badge/GPU-ROCm_%7C_CUDA_%7C_XPU_%7C_Metal-C78A49.svg)](docs/APPLE_SILICON.md)
[![PyTorch Autograd | AI Agent JSON API](https://img.shields.io/badge/PyTorch_Autograd_%7C_Agent_JSON_API-5E4B8B.svg)](AGENTS.md)

**纯 Python、免编译 C++ 的单颗粒冷冻电镜 GPU 算子库与端到端重构框架，原生支持 AMD ROCm、NVIDIA CUDA、Intel XPU 与 Apple Silicon Metal。**

在约 **4 GiB 显存**内完成 80S 核糖体全盲重构（**3.12 Å**，RX 9070 XT 48 分钟 / RTX 5090 21 分钟）、A 类 GPCR 膜蛋白（**3.58 Å**，34.5 分钟）与 52 kDa 链霉亲和素（**2.64 Å**，P1–P3 7.5 分钟）；提供 RELION 3.0–5 桥接、严格伴随 PyTorch 自动微分以及标准化 AI Agent JSON 接口（**`pass@1` 提升 2.88×，API 成本降低 55.3%**）。

https://github.com/user-attachments/assets/9119e98e-e77c-4317-9235-103c42c84886

<sub><em>89 秒原理动画：分块寄存器 E 步（25.16 GiB → 486 MiB）与无原子锁 4³ 砖块 CSR M 步（RX 9070 XT 上提速 10×）。</em></sub>

---

## 快速开始

```bash
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git && cd TritonCryoEM
pip install -e ".[dev]"

# 1. 用 4 张合成颗粒快速核验环境（纯 CPU，无需下载数据）
python -m pytest -q tests/test_empiar10028_example.py

# 2. 探测当前可用后端（ROCm / CUDA / XPU / MPS / CPU）
triton-cryoem-agent probe
```

各平台安装说明：[Apple Silicon 原生 Metal](docs/APPLE_SILICON.md)（无需安装 Triton） · [Intel Arc XPU](docs/INTEL_XPU.md) · [Windows / Linux ROCm 与 CUDA](#各平台安装方式)。

<details>
<summary><strong>供 AI / 自主智能体快速上手</strong> — 最小 Token 纯 JSON CLI（<code>triton-cryoem-agent</code>）、Schema 与技能路由（详见 <code>AGENTS.md</code>）</summary>

1. **禁止重复造轮子与倾倒大数据**：切勿手写三维傅里叶切片、反投影、二维 CTF、胶束扣除或 FSC，切勿直接 `cat` 二进制 `.mrc`/`.mrcs` 堆栈或大批量 `data_particles` `.star` 行进上下文。
2. **直接调用已验证的纯 JSON CLI（`triton-cryoem-agent`）或 `triton_cryoem.autograd`**（退出码：`0` 成功、`2` STAR 审计失败、`1` 输入或运行错误；`run` 默认 dry-run，加 `--execute` 实际执行）：

```bash
triton-cryoem-agent primitives                                                           # 获取全部已验证原语签名（勿通读源码）
triton-cryoem-agent schema                                                               # 导出完整 6 工具 JSON Schema（独立 wheel 可用）
triton-cryoem-agent probe                                                                # 探测 ROCm / CUDA / XPU / MPS / CPU
triton-cryoem-agent inspect  --star-path data.star                                       # 安全元数据与胶束诊断
triton-cryoem-agent audit    --star-path data.star                                       # 半集物理切片防泄漏（含硬链接）与 CTF 审计
triton-cryoem-agent run      --mode refine --in-parts data.star --in-3dref ref.mrc --out-dir out/
triton-cryoem-agent evaluate --half1 out/half1.mrc --half2 out/half2.mrc                 # 半图网格一致性校验 + Chen 2013 金标准 FSC
```

3. **按任务仅加载对应一份文档**：[AGENTS.md](AGENTS.md) · [agent_kit/tools_schema.json](agent_kit/tools_schema.json) · 流程编排：[`cryoem-autonomous-ops`](skills/cryoem-autonomous-ops/SKILL.md) · 可微建模：[`differentiable-cryoem`](skills/differentiable-cryoem/SKILL.md) · 内核开发：[`triton-kernel-contract`](skills/triton-kernel-contract/SKILL.md)。

</details>

---

## 核心实验结果（`v0.2.3`）

| 实验项 | 配置与设定 | 耗时与峰值显存 | 关键结果 | 复现 / 文档 |
|---|---|---|---:|---|
| **80S 核糖体**（`EMPIAR-10028`） | 9.3 万颗粒，`C1`，白噪声全盲，单卡 RX 9070 XT | `47m 53s` · `4.08 GiB` | **3.12 Å**（刚体 `3J79+3J7A` `CC_mask 0.663`） | [docs/EMPIAR_10028_ZH.md](docs/EMPIAR_10028_ZH.md) |
| **A 类 GPCR 膜蛋白**（`EMPIAR-10786`） | 6.0 万颗粒，`C1`，秩 5 胶束扣除 `Π_n`，HTTP 流式 | `34m 33s`* · `3.77 GiB` | **3.58 Å**（与 `EMD-24572` `CC_mask 0.848`） | [docs/EMPIAR_10786_ZH.md](docs/EMPIAR_10786_ZH.md) |
| **52 kDa 链霉亲和素**（`EMPIAR-10335`） | 1.1 万颗粒，`D2`，4 px 合成平移扰动（P1–P3） | `7m 29s` · `1.96 GiB` | **2.64 Å**（`4.00 → 0.29 px`，`6J6K CC 0.807`） | [docs/EMPIAR_10335_ZH.md](docs/EMPIAR_10335_ZH.md) |
| **三平台 80S 跨厂商复现** | 同一份代码、0 内核改动：`9070 XT` / `5090` / `780M+CPU` | `48m` / `21m` / `12.7h` | **极差 0.010 Å**（`3.119–3.129 Å`） | [预印本 Fig. 6](paper/TritonCryoEM_v023_Preprint.pdf) |
| **精确伴随可微算子**（`autograd.py`） | RTX 4090（`D=128, N=512`），65° 缺锥与去胶束 3DVA | `4.27 ms` · `220 MiB` | **CC 0.909 → 0.970** · **3DVA \|r\| 0.407 → 1.000** | [预印本 Fig. 7](paper/TritonCryoEM_v023_Preprint.pdf) |
| **AI Agent 接口评测**（`CryoAgentBench-8`） | 4 个开源模型 × `K=3`（192 次配对运行） | 提速 `1.68×` · 成本 `−55.3%` | **`pass@1`: 25% → 71.9%**（操作类 `95%`） | [预印本 Fig. 8](paper/TritonCryoEM_v023_Preprint.pdf) |

<sub>*纯计算耗时（含 Stage 0 + Phase 1 交接共 `35m 01s`）。可微算子与 Agent 评测均为受控合成基准。重构密度图、半图与官方 wwPDB OneDep 报告归档于 Zenodo [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)。完整 8 卡算子矩阵、wwPDB 质检表与原生 $1024^3$ 扩展测试见 [docs/V023_BENCHMARKS_AND_API_ZH.md](docs/V023_BENCHMARKS_AND_API_ZH.md) · [docs/BENCHMARK_REPORT_ZH.md](docs/BENCHMARK_REPORT_ZH.md) · [MULTI_GPU_MATRIX.md](benchmarks/results/MULTI_GPU_MATRIX.md)。</sub>

<table>
  <tr>
    <td width="50%"><img src="figures/v020/fig_v023_80S_blind_pdb_validation.png" alt="80S 核糖体 3.12 Å"/><br/><sub><b>80S 核糖体（3.12 Å，47m 53s，4.08 GiB）</b> — 白噪声全盲 C1 重构与 3J79+3J7A 刚体拟合。</sub></td>
    <td width="50%"><img src="figures/v020/fig_v023_gpcr_10786_blind_pdb_validation.png" alt="A 类 GPCR 3.58 Å"/><br/><sub><b>A 类 GPCR 膜蛋白（3.58 Å，34m 33s，3.77 GiB）</b> — 全盲秩 5 胶束扣除与未掩膜原图切片。</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="paper/fig7_v023_differentiable_en.png" alt="精确伴随可微算子"/><br/><sub><b>精确伴随可微算子</b> — 65° 缺锥 L-BFGS（CC 0.970）与去胶束 3DVA（|r|=1.000）。</sub></td>
    <td width="50%"><img src="paper/fig8_v023_agent_interface_en.png" alt="CryoAgentBench-8 评测"/><br/><sub><b>CryoAgentBench-8（192 次运行）</b> — pass@1 提升 2.88×（操作类 95%），成本下降 55.3%。</sub></td>
  </tr>
</table>

---

## 核心能力

- **底层 GPU 算子（`triton_cryoem/kernels.py`、`metal/`）**：紧凑切片分块 E 步彻底消除 `[N, M, D, H]` 4D 缓冲（$D=320$ 时 **25.16 GiB → 486 MiB**，单张 16 GB 显卡即可原生运行 **$1024^3$**）；无原子锁 $4^3$ 砖块 CSR 聚集 M 步消除原点写竞争（RX 9070 XT 提速 **10×**）。[活跃算子数学说明](docs/V023_ACTIVE_OPERATORS_ZH.md) · [完整 Python API](docs/V023_BENCHMARKS_AND_API_ZH.md)
- **[在目标 GPU 上自动调优硬分配 E/M](docs/HARD_EM_AUTOTUNE.md)** — 对共享姿态库，可用 `AutoHardEM` 在目标设备实测并缓存完整的 E → argmin → M 方案。没有目标显卡时，可先用[独立工具包](friend_benchmark_kit/README.md)离线预览候选。
- **RELION 3.0–5 桥接（`triton-cryoem-relion`）**：直接读写 RELION STAR 光学组与欧拉角，支持 6 种 GUI *External* 模式（`class2d`、`abinitio`、`global`、`refine`、`blind`、`reconstruct`）及官方 `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` 钩子，跨 ROCm / CUDA / MPS / CPU 运行。[RELION 桥接文档](docs/RELION_BRIDGE_ZH.md)
- **精确伴随 PyTorch 自动微分（`triton_cryoem/autograd.py`）**：提供可微投影、反投影（CSR FP32 / Op-8 FP64 / 三次插值）、立方对称折叠及 Friedel 实数秩 5 胶束扣除（`micelle_deflate_residual`），严格处理半谱 Parseval 度量权重（`gradcheck` 全过，伴随误差 $\le 8.25\times 10^{-9}$）。[可微开发技能](skills/differentiable-cryoem/SKILL.md)
- **AI Agent 标准化 JSON 接口（`triton-cryoem-agent`）**：确定性纯 JSON CLI，独立 wheel 内置完整 6 工具 Schema，覆盖半集物理切片防泄漏、半图/掩膜网格校验、干跑预检与 Chen 2013 金标准 FSC 评估。[AGENTS.md](AGENTS.md) · [tools_schema.json](agent_kit/tools_schema.json)

### 最小调用示例

```bash
# 挂接 RELION external_reconstruct 钩子（角度搜索留在 RELION）
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
# 随后在 relion_refine 或 GUI 附加参数中添加 --external_reconstruct

# 或通过 RELION External 作业 CLI 一键运行全盲流程
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job006_blind/ --mode blind --sym C1 --micelle off --defocus_polish 1 --devices auto
```

```python
import torch
from triton_cryoem.autograd import project_3d_to_2d, parseval_real_inner_2d

# 用一个合成视图演示。使用 CUDA 或 ROCm 时将 device 改成 "cuda"。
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
loss.backward()  # 自动反传严格 Parseval 加权梯度至 volume_half_fft
```

---

## 硬件支持与社区基准测试

- **四大 GPU 厂商免 C++ 支持**：AMD `ROCm`（`Vega 20` / `RDNA 3` / `RDNA 4` / `CDNA`）、NVIDIA `CUDA`（`Turing`–`Blackwell`）、Intel `XPU`（[Arc B580](docs/INTEL_XPU.md)）与 Apple Silicon（[M2 Pro 原生 Metal 着色器，`MPS_FALLBACK=0`](docs/APPLE_SILICON.md)）。
- **3 分钟测你的显卡**：运行独立便携工具包 [friend_benchmark_kit/](friend_benchmark_kit/README.md)（`D = 64…320` 与伴随核验），欢迎通过 [GPU 成绩提交模板](../../issues/new?template=gpu_benchmark_submission.yml) 贡献实测数据。

---

<details id="各平台安装方式">
<summary><strong>各平台安装方式（CUDA、Linux/Windows ROCm、Apple Silicon、Intel XPU）</strong></summary>

- **NVIDIA CUDA（`sm_75`–`sm_120`）：** `pip install "torch>=2.4" "triton>=3.0" numpy && pip install -e ".[dev]"`
- **AMD ROCm（Linux / WSL2）：** `pip install --pre torch triton --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/ && pip install --no-build-isolation --no-deps -e .`（RDNA 3 使用 `gfx110X-all`）。
- **AMD ROCm（原生 Windows，RX 9070 XT）：** 从 `https://repo.amd.com/rocm/whl-multi-arch/` 安装 `torch[device-gfx1201]==2.9.1+rocm7.13.0`，安装 `triton-windows==3.9.0.post30`，将 `$env:CC` 指向 Triton 自带 `tcc.exe` 后执行 `pip install --no-deps -e .`。
- **Apple Silicon（arm64 macOS）：** 原生 Metal 着色器随 wheel 打包，无需安装 Triton；详见 [docs/APPLE_SILICON.md](docs/APPLE_SILICON.md)。
- **Intel Arc XPU：** PyTorch XPU 与 Triton XPU 配置及 Arc B580 分发规则见 [docs/INTEL_XPU.md](docs/INTEL_XPU.md)。
- 完整实测平台矩阵与详细 Python 算子示例见 [docs/V023_BENCHMARKS_AND_API_ZH.md](docs/V023_BENCHMARKS_AND_API_ZH.md)。

</details>

<details>
<summary><strong>Agent CLI 输入完整性检查、退出码与网格校验说明</strong></summary>

- **退出码与试运行预检**：`triton-cryoem-agent` 成功返回 `0`，STAR 审计未通过返回 `2`，输入或运行错误返回 `1`。缺失颗粒栈时仅做元数据审计并返回警告，确认物理文件身份前请检查 `summary.missing_stack_count` 是否为 `0`。重构、精修、全局搜索与盲重构在 dry-run 时也会审计，正式执行（`--execute`）前要求栈文件齐全。
- **栈解析与半集身份**：相对栈路径依次在 STAR 所在目录、父目录和工作目录查找（匹配多文件时请改用绝对路径）。同一栈切片的硬链接视为同一颗粒。缺少 `_rlnRandomSubset` 时按相对路径与切片号稳定分半（如需复现旧分组，请保留已分配的半集列）。
- **半图评估与 XPU 回退**：`evaluate` 要求两个不同半图及可选掩膜处于一致的各向同性网格（轴顺序、原点、网格起点一致）；`--apix` 可补充缺失采样间距，头信息冲突时须先修正。仅有 XPU 加速器时，RELION 阶段会自动回退至 CPU 并报告原因，显式指定不支持的 XPU 请求将在启动前拒绝。

</details>

<details>
<summary><strong>当前边界与局限性（研究原型）</strong></summary>

- **单类（$K=1$）精选颗粒栈起步**：图 1–3 从已筛选颗粒栈开始，暂不包含运动校正、挑颗粒、CTF 估计、多类 `Class3D` 与多体精修（仍配合 RELION 或同类工具使用）。
- **受控合成基准**：65° 缺锥 L-BFGS、去胶束 3DVA 与 `CryoAgentBench-8` 为具备精确真值的受控合成测试集。
- **尚未与编译版 RELION 5 / cryoSPARC 直接比拼整流程耗时**：当前算子对照基线为分块 PyTorch + `warpem/torch-projectors`、原子散射 `V1` 及 `hipBLASLt`。
- **未居中 ~50 kDa 小蛋白 Stage 0 仍为开放问题**：链霉亲和素（图 2）评测 4 px 合成扰动下的 Phase 1–3；社区径向预居中补丁（`PR #9`）已将未居中单次 Phase 1 通过率从 `12–13/20` 提升至 `15–17/20`，全盲 Stage 0 仍在推进。
- **待补全流程基线**：Apple Metal 与 Intel XPU 已验证五档算子、RELION 合成任务及 EMPIAR-10335 Phase 1，完整 80S 端到端耗时、多卡实测加速比（49 项测试通过）及核显 780M 在 L4 的驱动重置边界有待后续补齐。

</details>

<details>
<summary><strong>近期 <code>v0.2.x</code> 补丁（<code>PR #1</code>–<code>#12</code>）、测试命令与仓库结构</strong></summary>

- **已合入补丁（`PR #1`–`#12`）**：Apple Silicon 原生 Metal 后端（`#4`）、Intel Arc B580 XPU 支持（`#3`）、跨 `mps`/`xpu`/`cuda` 统一便携 Phase 1 运行器（`#11`）、偶数盒分数平移 rFFT 厄米边界修复（`#6`）、半集独立径向预居中（`#9`）、双进程测试隔离（`#10`），以及半集物理切片防泄漏、半图网格校验与独立 wheel Agent Schema 打包（`#12`）。详见 [docs/PATCHES_V02X_ZH.md](docs/PATCHES_V02X_ZH.md) · [docs/ROADMAP_ZH.md](docs/ROADMAP_ZH.md)。
- **运行测试集**：`python benchmarks/scripts/run_tests.py -v`（双进程隔离盲测审计钩子；加 `--interpreter-only` 可运行 CPU Triton 解释器验证）。
- **核心目录**：`triton_cryoem/`（Triton/Metal 内核、自动微分、RELION 桥接、Agent API） · `docs/`（复现教程、完整基准/API 归档、算子推导） · `paper/`（预印本 PDF 与 LaTeX） · `benchmarks/`（EMPIAR 管线与 8 卡遥测） · `agent_kit/` 与 `skills/`（JSON Schema 与智能体技能）。

</details>

---

## 协议、引用与数据致谢

- **开源协议与归档 DOI**：代码采用 **MIT 协议**（`v0.2.3`；软件 DOI [`10.5281/zenodo.25093950`](https://doi.org/10.5281/zenodo.25093950)，[`CITATION.cff`](CITATION.cff)）。重构三维密度图、半图、掩膜与官方 wwPDB OneDep 报告归档于 [`10.5281/zenodo.25140511`](https://doi.org/10.5281/zenodo.25140511)（**CC BY 4.0**）。
- **公开数据集与基线**：基于公开数据集 **EMPIAR-10028**（80S 核糖体，Wong et al., *eLife* 2014）、**EMPIAR-10335**（52 kDa 链霉亲和素，Han et al., *PNAS* 2020）与 **EMPIAR-10786**（NK1R–miniGs/q70 A 类 GPCR，Harris et al., *Nat. Chem. Biol.* 2022）验证；C++/CUDA 算子对照使用 [`warpem/torch-projectors`](https://github.com/warpem/torch-projectors)（`v0.13.1`）。
- **参与贡献与联系**：欢迎提交 [GitHub Issue](../../issues) 或 PR（提交前请运行 `python benchmarks/scripts/run_tests.py`）。联系作者：Gongyu Liu · [m1yahanya.yu@gmail.com](mailto:m1yahanya.yu@gmail.com) · ORCID [`0009-0003-3700-0290`](https://orcid.org/0009-0003-3700-0290)。
