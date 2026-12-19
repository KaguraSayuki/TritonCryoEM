# TritonCryoEM `v0.2.x` 补丁说明与汇总（`PR #1` – `PR #11`）

**[English Patch Notes (PATCHES_V02X.md)](PATCHES_V02X.md) | [版本演进路线图 (ROADMAP_ZH.md)](ROADMAP_ZH.md) | [返回项目主页](../README_ZH.md)**

本文档汇总已合并至 `main` 的 `v0.2.3` 后续补丁与社区贡献（`PR #1` 至 `PR #11`，均由 `KaguraSayuki` 提交）。除明确注明外，以下补丁均保持原有 AMD ROCm `v0.2.3` 默认重构流程、WMMA 内核与锁定基准脚本不变。

---

## 补丁总览

| PR | 合并日期（UTC） | 分类 | 核心文件 / 入口 | 对默认流程的影响 |
|---|---|---|---|---|
| [#1](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/1) | 2026-12-11 | GPU 分发调优 | Ada E-step 直接归约；按显卡选择 M-step `V1/V2` 及 RTX 5090 可选校准缓存（`benchmark_dispatch.py --calibrate-mstep`） | 调整 NVIDIA 默认分发；HIP/ROCm 保持 `V2` 回退 |
| [#2](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/2) | 2026-12-17 | 测试修复 | `tests/test_remaining_v020_pipeline.py`（修复 `atomic_torch_save` 源码查找路径） | 仅改测试，运行时无变化 |
| [#3](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/3) | 2026-12-17 | Intel XPU | 傅里叶与极坐标算子 XPU 支持；Arc B580 分发规则；[`INTEL_XPU.md`](INTEL_XPU.md) | 新增 Intel XPU 后端；CUDA/ROCm 不变 |
| [#4](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/4) | 2026-12-17 | Apple Metal | 原生 Metal 着色器、MPS RELION 桥接与 `repro10335.p1.run_metal`；[`APPLE_SILICON.md`](APPLE_SILICON.md) | 新增 macOS arm64 后端（无需安装 Triton） |
| [#5](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/5) | 2026-12-18 | CPU 性能 / 测试 | 移除 Darwin 专用 16 行 CPU `_half_mm` 填充；匹配 `tests/test_polar_ring_fft.py` 批尺寸比较 | 提升小矩阵 CPU GEMM 速度；GPU 分发不变 |
| [#6](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/6) | 2026-12-18 | 数值修复 | 分数像素平移零填充前恢复偶数 `rFFT` 第 `0` 与 `D/2` 列厄米对称性 | 修复超采样平移极坐标路径的 Nyquist 对称缺陷 |
| [#7](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/7) | 2026-12-18 | Phase 1 诊断 | `EMPIAR-10335` D2 Phase 1 可选双起点 `C1` 预筛（`--pilot-seed S`） | 仅显式开启生效；默认单起点流程不变 |
| [#8](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/8) | 2026-12-19 | 自适应平移（开放问题） | `triton_cryoem/shift_budget.py`（`budget_shifts`、`ShiftBudget`）；`coarse_center.py` 可选返回后验 | 可选模块；`Q49` 保持默认（详见开放问题说明） |
| [#9](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/9) | 2026-12-19 | 径向预居中 | `triton_cryoem/radial_center.py`（`refine_radial_centers`）及单元测试 | 可选工具；主流程默认值不变 |
| [#10](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/10) | 2026-12-19 | 测试隔离与解释器 | `benchmarks/scripts/run_tests.py`（双进程隔离盲测钩子与 `--interpreter-only`）；修复 CPU fixture 路径 | 恢复全套测试与 Triton CPU 解释器核验 |
| [#11](https://github.com/M1yahanya-Yu/TritonCryoEM/pull/11) | 2026-12-19 | 跨平台 Phase 1 | `benchmarks/cryoem/repro10335/p1/run_portable.py`（`xpu`/`cuda`/`mps`）、CUDA `split_synthesis`、XPU `--deterministic` | 独立便携 Phase 1 入口；ROCm 生产流程不变 |

---

## 一、跨平台后端扩展与便携 Phase 1 运行器（`#3`、`#4`、`#11`）

### PR #3 —— Intel XPU 傅里叶算子支持与 Arc B580 分发调优
- **改动内容：** 为傅里叶投影、E-step 姿态搜索、M-step 反投影以及 2D/3D 周期极坐标融合采样增加 Intel XPU 设备支持，并在 `benchmarks/scripts/benchmark_dispatch.py` 加入 `--device xpu`；配置步骤与实测数据见 [`INTEL_XPU.md`](INTEL_XPU.md)。
- **分发策略与验证：** 在 Intel Arc B580（12 GB，PyTorch `2.16.0+xpu`，Triton XPU `3.9.1`）上 `tests/test_cryoem_operators.py` 与 `tests/test_xpu_operators.py` 共 49 项测试全部通过。五档盒尺寸（`D = 64..320`）中 E-step 直接归约均占优；自动 `V1` scatter M-step 仅限定在 Arc B580 的 `N = 1024, D ∈ {64, 128, 192}`（全半径线性插值、含 CTF、无平移、单位权重），其余情况回退至 `V2` CSR Gather。所有盒尺寸均 100% 恢复 `1,024` 个姿态，各 GPU 路径最大相对 L2 偏差 `< 5.8e-7`。

### PR #4 —— 原生 Apple Silicon Metal 算子、MPS 精修与 Phase 1 运行器
- **改动内容：** 新增 arm64 macOS 原生 Metal 后端（`triton_cryoem/metal`），随 wheel 打包 Metal 着色器源码，Darwin 环境安装不再依赖 Triton。覆盖线性与三次投影/反投影、分块 E-step、按旋转分组/砖块/直接 scatter M-step、单 MPS 设备 `triton-cryoem-relion` 桥接（`--device mps`，FP64 归约与后验决策显式留在 CPU）及 `benchmarks.cryoem.repro10335.p1.run_metal`；详见 [`APPLE_SILICON.md`](APPLE_SILICON.md)。
- **实测验证：** 在 Apple M2 Pro（19 GPU 核，macOS 27.4，PyTorch `2.15.0`，`PYTORCH_ENABLE_MPS_FALLBACK=0`）上验证，`D = 64..320` 全部恢复 `1,024/1,024` 姿态，相对 PyTorch MPS 最大相对 L2 误差 `< 1.1e-6`（线性）与 `< 2.2e-6`（三次）；在 4 px 扰动 `EMPIAR-10335` 上完成 480 步中断并续跑至 600 步的 Phase 1（耗时 `709.35 s`，中位平移误差 `0.957 px`，RMS `1.942 px`）。

### PR #11 —— 跨 Intel XPU、CUDA 与 Apple Metal 的统一 Q49 Phase 1 运行器
- **改动内容：** 将单卡 Phase 1 主循环抽取至共享入口 `benchmarks/cryoem/repro10335/p1/run_portable.py`，统一支持 `--device xpu`、`--device cuda` 与 `--device mps`，同时保持原 `run_metal.py` CLI 与检查点完全兼容。
  - XPU 与 CUDA 路径采用 FP32 极坐标矩阵；在 `benchmarks/cryoem/jitter4/conditional.py` 中为 CUDA 稠密角向合成新增可选参数 `split_synthesis=True`（加入高低位交叉乘积项，默认关闭不影响旧调用方）。
  - 为 XPU 新增 `--deterministic` 参数（仅在本次拟合作用域内启用 PyTorch 确定性算法，退出时恢复原状态），并在 XPU/CUDA 检查点中记录设备、随机种子与确定性模式，拒绝不匹配的断点续跑。
  - 同步更新 [`EMPIAR_10335.md`](EMPIAR_10335.md)、[`EMPIAR_10335_ZH.md`](EMPIAR_10335_ZH.md)、[`INTEL_XPU.md`](INTEL_XPU.md) 及 `tests/test_portable_p1.py`。不改动原有 ROCm 三阶段流程、WMMA 内核与 Phase 2 交接格式。
- **实测验证：**
  - 开启 `split_synthesis` 后，CUDA 单步相对 CPU 的最大相对 L2 误差从 `3.80e-4` 降至 `2.52e-6`（条件平移后验）及 `5.51e-4` 降至 `5.39e-6`（伴随梯度）。
  - 在公开 4 px 扰动 `EMPIAR-10335`（种子 `10335061`，480 步中断续跑至 600 步）上：M2 Pro `695.0 s`（中位误差 `0.950 px`）、RTX 4060 Ti `316.2 s`（`0.697 px`，420 步切换 D2）、Arc B580 确定性模式 `1002.7 s`（`0.855 px`，且连续跑与中断续跑在 360/480/600 步的张量逐字节一致）。
  - 在 20 组未居中种子上，仅提升单步精度或开启确定性会带来一定耗时增加（4060 Ti `+5.8%`，B580 `+23.1%`），未单独提升通过率（4060 Ti `12 → 9/20`，B580 `12 → 12/20`）；若与 `#9` 径向预居中及失败后原图重试一次组合（新种子 `10335501`–`10335520`），RTX 4060 Ti 与 Arc B580 均达到 `19/20` 通过率。

---

## 二、小蛋白预居中、自适应平移预算与双起点诊断（`#7`、`#8`、`#9`）

### PR #9 —— 局部姿态搜索前的可选径向平移预居中（`triton_cryoem/radial_center.py`）
- **改动内容：** 纯新增可选辅助函数 `refine_radial_centers`，从现有 `fit_coarse_filter` 出发，在 2 px 间距的宽平移网格上迭代更新单一低通径向剖面。更新阶段在完整平移后验上对傅里叶相位取期望（`E[phase(s)]`）而非直接代入均值平移（`phase(E[s])`），避免宽峰或多峰后验坍缩。要求在两个半集上分别独立调用以严格杜绝半集泄漏；现有默认管线与 `translation_proposals` 保持不变。
- **实测效果：** 在 `11,402` 张未居中 `EMPIAR-10335` 颗粒上，原本有 `5,456` 张颗粒的沉积位移落在 `±10 px` 局部窗口之外；执行 60 轮径向预居中（RTX 4060 Ti `0.73 s`、M2 Pro GPU `1.55 s`、Arc B580 `1.82 s`、M2 Pro CPU `3.48 s`，跨设备中心偏差 `< 6e-5 px`）即可将超界颗粒压至 `1,850` 张。下游 20 组未居中种子测试中，三平台均在 `20/20` 种子上一致降低了中位平移误差（由 `~7.5–7.7 px` 降至 `~2.1–2.2 px`），单次通过率从 `12–13/20` 升至 `15–17/20`（配合 D2 失败后回退原图重试一次可达 `19/20`）。目前仅在单个已筛选小蛋白栈上验证，尚未纳入多蛋白默认盲测流程。

### PR #8 —— 按半集独立分配固定总额平移候选（`triton_cryoem/shift_budget.py`）
- **改动内容：** 在 `coarse_center.translation_proposals` 与 `decode_proposals` 中新增按需参数 `return_posterior=True`，并新增 `budget_shifts` 与 `ShiftBudget`：在每个半集内部独立地按每粒子上下限（默认 `minimum=9`、`mean=25`、`maximum=49`）与固定总预算，通过稳定降序排序与贪心前缀增量求出保留粗后验概率质量的全局整数最优解；配套的 `ShiftBudget.search()` 按候选数分组调用 `search_pose_bank` 并恢复颗粒顺序（在 CPU、Metal、CUDA、XPU 上与直接 `complex128` 枚举对比，匹配 `82/82` 最优旋转与 `328/328` 排序，最大相对打分误差 `≤ 2.09e-7`）。

> [!IMPORTANT]
> **关于自适应位移—取向搜索的进展与开放问题说明：**
> PR `#8` 在**自适应位移—取向搜索**方向上给出了清晰、无半集泄漏的预算分配建模与可验证的精确求解器，在 `11,402` 张未居中 `EMPIAR-10335` 颗粒上以每半集 `142,525` 个候选的总预算将平均保留粗后验质量从 `80.37% → 81.84%`、`78.61% → 79.93%`。**但需要明确指出：自适应位移—取向联合搜索目前虽然有进展，但仍然是重要的开放问题：**
> - 在 `60` 组配对随机种子、相同总预算下，不等预算分配并未在重构成功率上超过固定 top-25（`40/60` 对比 `42/60`，双侧精确 McNemar `p = 0.8238`）。
> - 将该预算剪枝直接应用于每步 49 格极坐标动态平移搜索时，三个测试平台的重构通过率均明显下滑（M2 Pro `13 → 4/20`、RTX 4060 Ti `12 → 3/20`、Arc B580 `12 → 6/20`）。
> - 低频粗模型下的后验概率质量最优，并不等价于高分辨三维取向与精细平移真实收敛盆地的保留。因此本仓库继续以 `Q49` 为默认配置，将 `shift_budget.py` 作为可选研究模块保留，后续仍需围绕位移与取向耦合不确定性开展深入探索。

### PR #7 —— `EMPIAR-10335` Phase 1 可选双起点 `C1` 预筛
- **改动内容：** 为已声明 `D2` 目标的 `EMPIAR-10335` Phase 1 新增可选参数 `--pilot-seed S`。同时运行种子 `S` 与 `S+100` 至第 `480` 步，在 `complex128` 下比较两者无约束 `C1` 图的最弱二重轴相关性（若任一起点在第 `420` 步已切入 `D2`，则统一比较第 `360` 步 `C1` 快照，并固定平局次序），原子保存决策后仅完成胜出起点（总计 `1,080` 步）。
- **成本与定位：** 默认关闭。在三平台各 20 组未居中对比中，通过率变化为 `13 → 16/20`（M2 Pro）、`12 → 13/20`（4060 Ti）、`12 → 12/20`（B580），因前期额外付出 480 步开销，其单位成功重构耗时高于“仅在首次 D2 校验失败时顺序重跑”的策略。

---

## 三、GPU 算子分发调优（`#1`）

### PR #1 —— Ada E-step 分发调优与按设备选择反投影器
- **改动内容：** 当 Ada（`sm_89`）V2 E-step 打分网格覆盖至少每 SM 一个 block 时切回直接归约（小网格且活跃频率 `> 256` 仍保留 Split-K）；为 NVIDIA 显卡（RTX 4060 Ti、4080、4090、5090、Tesla T4）的全半径无平移线性 CTF 单位权重 M-step 配置了静态 `V1` scatter 默认表，AMD HIP/ROCm 与其余输入模式继续回退 `V2` CSR Gather；并为 RTX 5090 大盒尺寸（`D = 192, 256, 320`）提供按设备、系统、PyTorch/CUDA、Triton 与形状缓存的可选本地实测校准（`python benchmarks/scripts/benchmark_dispatch.py --box 320 --calibrate-mstep`，实机端到端校准复核待补）。

---

## 四、数值正确性、性能清理与测试工程加固（`#2`、`#5`、`#6`、`#10`）

- **PR #6 —— 分数平移零填充前恢复 `rFFT` 厄米边界对称性：** 偶数尺寸实数 FFT 施加分数像素平移后，第 `0` 列与第 `D/2` 列自共轭边界可能破坏厄米对称性，导致后续超采样 `irfft2` 产生显著误差。补丁在零填充前将两列与对侧行共轭取均值正交投影，保持完整复数逆变换实部不变，且不影响奇数尺寸、非填充路径与 ROCm WMMA 代码。在 RTX 4060 Ti（`D = 128`）上相对 `complex128` 全谱逆变换的相对 L2 误差由 `4.247e-1` 降至 `4.321e-7`（耗时仅 `75.1 → 75.8 ms`）。
- **PR #5 —— 移除小矩阵 CPU GEMM 填充并统一测试批尺寸：** 移除 `#4` 为 macOS 添加的 16 行 CPU `_half_mm` 填充（M2 Pro 小矩阵 CPU 计算提速约 `2–3×`，如 `1 × 46 × 13` 由 `7.87` 降至 `2.84 µs`），并在 `tests/test_polar_ring_fft.py` 中改为相同批尺寸下检验共享与逐图平移等价性，同时保留单颗粒与 FP64 参考值核验。
- **PR #2 —— 修复模块拆分后的原子检查点回归测试：** 将 `tests/test_remaining_v020_pipeline.py` 中解析 `atomic_torch_save` 源码的路径更新为 `_empiar10028_v2_ops.py`（仅修改测试，不影响运行时）。
- **PR #10 —— 隔离盲测精修测试并恢复 Triton CPU 解释器测试：** 新增 `benchmarks/scripts/run_tests.py`，将导入盲测进程级 `run_data.star` 审计钩子的 4 个测试文件（`test_fused_refine.py`、`test_phase2_noise.py`、`test_polar_symmetry.py`、`test_repro10335.py`）放入独立 pytest 子进程运行，避免干扰其他 RELION 测试的临时 STAR 文件；新增 `--interpreter-only` 模式（导入 Triton 前隐藏加速设备并开启 `TRITON_INTERPRET=1`），同步修正内核拆分后 `tests/test_estep_cone_cpu.py` 与 `tests/test_mstep_factorized_cpu.py` 的 `libdevice` 替换目标，并更新 [`README.md`](../README.md) 与 [`README_ZH.md`](../README_ZH.md) 的测试命令说明。
