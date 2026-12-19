# 用 EMPIAR-10335 复现链霉亲和素的 4 px 平移实验

[English](EMPIAR_10335.md) · [项目主页](../README_ZH.md) · [80S 教程](EMPIAR_10028_ZH.md) · [算子说明](V023_ACTIVE_OPERATORS_ZH.md)

这份教程复现项目图 2。你将从 11,402 张已提取的链霉亲和素颗粒出发，给每张颗粒加一个方向随机、长度为 3.5–4.5 px 的位移，再估计位姿、重构密度并检查分辨率。

**实验范围**　准备阶段用公开 STAR 中的原点把颗粒移回中心，随后添加合成扰动。Phase 1–3 只拟合扰动后的图像，不传入原始位姿、合成位移标签或原子模型。这项实验跳过 Stage 0，测量的是已校准颗粒受扰后的恢复能力。

| 运行前确认 | 参考配置 |
|---|---|
| 显卡 | AMD RX 9070 XT，16 GB，`gfx1201`。这套 Phase 2 WMMA 算子要求该架构 |
| 数据 | [EMPIAR-10335](https://www.ebi.ac.uk/empiar/EMPIAR-10335/) 的[第 2 组 Polished particle stacks](https://empiar.pdbj.org/en/entry/10335/)，原文见 [Han 等人](https://doi.org/10.1073/pnas.1919114117) |
| 磁盘 | 下载约 753 MB。建议为颗粒栈、校准副本、扰动副本、检查点和编译缓存预留 8 GiB |
| 主结果 | `phase3/postprocess/j3_native_masked.mrc`，128³，1.072 Å/px。实测校正半图 FSC₀.₁₄₃ 为 **2.639 Å** |

## 1. 选择一个环境

从仓库根目录运行。已有检出副本时跳过克隆和切换目录两行。选择新的工作目录，保留它的绝对路径，后续阶段会检查上游文件的来源。

### Windows 原生 ROCm · PowerShell

本次实测采用 Python 3.12.16、[AMD PyTorch 2.9.1 + ROCm 7.13.0](https://repo.amd.com/rocm/whl-multi-arch/torch/) 和 [triton-windows 3.9.0.post30](https://pypi.org/project/triton-windows/3.9.0.post30/)。先准备 AMD 驱动和 uv。启动器会在未设置 `CC` 时查找该环境内 Triton 随附的 TCC 编译器。

```powershell
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
$env:TQDM_DISABLE = "1"
$WORK = "D:\em10335"
uv venv --python 3.12 .venv-10335
$PY = ".\.venv-10335\Scripts\python.exe"
uv pip install --python $PY --index https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1201]==2.9.1+rocm7.13.0"
uv pip install --python $PY --default-index https://pypi.org/simple/ "triton-windows==3.9.0.post30"
uv pip install --python $PY -r benchmarks/cryoem/repro10335/requirements.txt
uv pip install --python $PY --no-deps -e .
& $PY -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_properties(0).gcnArchName)"
```

### Linux · Bash

先在 Python 3.12 环境中装好[相互匹配的 ROCm PyTorch 与 Triton](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html)。下列命令保留这两个包。Linux 的全程耗时尚未单独测量。

```bash
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
export TQDM_DISABLE=1
export WORK="$HOME/em10335"
python -m pip install -r benchmarks/cryoem/repro10335/requirements.txt
python -m pip install --no-deps -e .
python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_properties(0).gcnArchName)"
```

设备检查应显示 `gfx1201`。后文的分阶段示例使用 Bash，PowerShell 中把 `python` 换成 `& $PY`，变量赋值写成 `$SOURCE = "D:\10335\data"`。

## 2. 先做小测试

下面的 CPU 测试只使用合成颗粒和模拟文件。它会检查平移符号、随机数、D2 判定、阶段交接、FSC 校正及无阈值交点时的处理，无需下载颗粒。

```bash
python -m pytest -q tests/test_pf10335_inputs.py tests/test_repro10335.py tests/test_repro10335_p1.py tests/test_repro10335_p2.py
```

## 3. 一次跑完

Windows 和 Linux 两组选一组。第一条命令只打印计划，第二条会下载并校验数据，依次执行 `prepare → p1 → p2 → p3 → post`。如需使用已下载的颗粒或逐阶段运行，跳过这里，执行第 4 步。

**PowerShell**

```powershell
& $PY -m benchmarks.cryoem.repro10335 --data $WORK --download --plan
& $PY -m benchmarks.cryoem.repro10335 --data $WORK --download
```

**Bash**

```bash
python -m benchmarks.cryoem.repro10335 --data "$WORK" --download --plan
python -m benchmarks.cryoem.repro10335 --data "$WORK" --download
```

每个阶段都在独立进程中运行。工作目录里的 `prepare.txt`、`p1.txt`、`p2.txt`、`p3.txt` 和 `post.txt` 分别记录进度与异常。完成后直接查看第 5 步。

## 4. 使用本地颗粒并逐阶段运行

保留 EMPIAR 的原始目录结构，`--source` 指向包含 STAR 的 `data/`。自动下载的文件也可复用，下一次实验使用新工作目录，并把 `--source` 指向上一次的 `source/`。

```text
data/
├── run_data.star
└── Polish/job043/Micrographs/
    ├── stack_..._shiny.mrcs
    └── ...
```

[数据准备脚本](../benchmarks/cryoem/pf10335_inputs.py)会根据 [SHA-256 清单](../benchmarks/cryoem/pf10335_sha256.txt)校验 1 个 STAR 和 405 个栈，检查通过后应显示 `Verified 11,402 particles in 405 stacks`。只有在本地文件齐全时才执行下列命令。

```bash
SOURCE="/path/to/10335/data"
python -m benchmarks.cryoem.pf10335_inputs --data "$WORK" --source "$SOURCE" --check-only
python -m benchmarks.cryoem.repro10335 --data "$WORK" --source "$SOURCE" --through prepare
python -m benchmarks.cryoem.repro10335.p1 --data "$WORK" --check-only
```

准备完成后可直接用 `python -m benchmarks.cryoem.repro10335 --data "$WORK" --from-step p1` 跑完剩余流程，或依次执行下列命令。最后一条包含后处理。

```bash
python -m benchmarks.cryoem.repro10335 --data "$WORK" --from-step p1 --through p1
python -m benchmarks.cryoem.repro10335.p2 --data "$WORK" --check-only
python -m benchmarks.cryoem.repro10335 --data "$WORK" --from-step p2 --through p2
python -m benchmarks.cryoem.repro10335.p3 --data "$WORK" --check-only
python -m benchmarks.cryoem.repro10335 --data "$WORK" --from-step p3
```

| 阶段 | 本次设置 | 工作目录下的检查点 |
|---|---|---|
| prepare | 先校准再扰动，两个半集各 5,701 张 | `inputs/calibrated/`、`inputs/jittered/`、`inputs/evaluation/manifest.json` |
| Phase 1 | 48 Å 粗定位、Q49、K15、600 步。第 360 步从 C1 初模筛查 D2，第 420 步复核 | `phase1/screen360.json`、`phase1/verify420.json`、`phase1/phase1_600.mrc` |
| Phase 2 | 继承 6 Å 初模和每张颗粒的平移后验均值。D2 基本域搜索六轮，第四轮结束后从四个峰中选一个 | `phase2/seed_symmetry.json`、`phase2/pass6_average.mrc` |
| Phase 3 | 四轮局部 EM，末轮在 ±400 Å 内以 50 Å 步长搜索欠焦，更新 CTF 后重新计算后验 | `phase3/iter4_half1.mrc`、`phase3/iter4_half2.mrc` |
| post | 固定 Phase 2 得到的软掩膜，独立计算半图 FSC 和位移残差 | `phase3/postprocess/summary.json` |

Phase 1 和 Phase 2 都只在 E 步使用 32–42 px 软掩膜。Phase 2 对平移使用 95% 的窄先验（σ = 2 px，中心为 Phase 1 的估计）和 5% 的宽先验（σ = 10 px，中心为零），不继承 Phase 1 的旋转。

### 可选的单 GPU Phase 1 与 CPU 优化器

准备好数据后，使用包含四个输入数组的目录，另选一个新的输出目录。从源码目录运行，先配置对应的 [Intel XPU](INTEL_XPU.md)、CUDA 或 [Apple Metal](APPLE_SILICON.md) 环境，安装 `benchmarks/cryoem/repro10335/requirements.txt` 中的依赖。

```bash
python -m benchmarks.cryoem.repro10335.p1.run_portable \
    "$WORK/inputs/jittered" "$WORK/p1_xpu" --device xpu --seed 10335061 --deterministic --stop 480
python -m benchmarks.cryoem.repro10335.p1.run_portable \
    "$WORK/inputs/jittered" "$WORK/p1_xpu" --device xpu --seed 10335061 --deterministic --resume
```

若要连续跑完 600 步，去掉第一条命令的 `--stop 480`，仅运行该命令。换卡时另选输出目录，改用 `--device cuda` 或 `--device mps` 并去掉 `--deterministic`。MPS 路径兼容原有的 `p1.run_metal` 命令和检查点。

该入口保留 Q49 网格、15 个取向样本、条件伴随计算和 D2 判定。XPU 和 CUDA 使用 FP32 极坐标矩阵，CUDA 角向合成另外计入高低位交叉乘积。Metal 沿用专用算子。优化器、先验和对称性判定在 CPU 上运行。可以查看 `summary.json`、`trajectory.json`、各频带的验证记录和第 360、480、600 步的快照。此入口单独运行 Phase 1。完整的三阶段实验仍使用原有 ROCm 流程。

恢复时请保持输入路径和内容、设备、种子与算法设置一致。XPU 可选的 `--deterministic` 要求 PyTorch 使用确定性算法，遇到不支持的操作会报错，耗时也可能增加。默认归约方式下，即使恢复随机数状态也可能产生差异。各设备的随机数生成器、自定义算子和库版本都会影响跨环境的复现性。

### 可选的 D2 目标双起点实验

准备好数据后，可以单独调用 Phase 1 模块试验两个初始化。常规三阶段命令仍用单起点。

```bash
python -m benchmarks.cryoem.repro10335.p1 --data "$WORK" --pilot-seed 10335061
```

两个种子分别为 10335061 和 10335161。各运行 480 步后，比较两幅 C1 密度图在第 18 壳以内的三条二重轴中最低的相关系数。如果任一个起点已在第 420 步切换到 D2，就统一改用第 360 步的 C1 图，计算到第 16 壳。得分相同则选第一个种子。选择器在 CPU 上以双精度对快照加窗和重新居中，减小傅里叶变换的舍入误差对对称轴搜索的影响。只在起点排序时，将对称轴搜索收敛容差（1e-12）内的近似并列按试探顺序处理。是否施加 D2 仍由原有的对称性筛查和新增频带复核决定。

程序先将两个分数、比较步数和胜出目录写入 `phase1_pilots/10335061/selection.json`，再将胜出者续算至 600 步。合计 1,080 次更新，第二个起点运行时同时保留两份优化器状态。常规 `phase1/` 目录和 Phase 2 的输入路径保持不变。该指标只适合事先有 D2 假设的目标。最终质量仍需用独立半图与外部参考验证。

### 4 px 是怎样生成的

按原始 STAR 行序，以 `(-OriginY, -OriginX)` 为校准量，对频谱施加正相位斜坡。清除直流和两条 Nyquist 轴后，先校准，再以负相位斜坡施加合成位移。1.08 Å/px 的 STAR 参数按 CTF 相位不变的规则换算到 1.072 Å/px。

使用 NumPy `default_rng(103350404)`，先一次性抽取全部半径 `r ~ U(3.5, 4.5)`，再抽全部方向 `θ ~ U(−π, π)`，按 `(dy, dx) = (r sin θ, r cos θ)` 保存。平均半径约 3.999 px，RMS 约 4.009 px。半集划分用独立种子 `1033502`，Phase 1 用 `10335061`。

## 5. 验收密度和分辨率

```bash
python -m json.tool "$WORK/phase3/postprocess/summary.json"
```

| `corrected_fsc0143_A` 字段 | 参考实测 | 对应密度，均位于 `phase3/postprocess/` |
|---|---:|---|
| `phase2` | 2.699 Å | `j3_phase2_fixed_masked.mrc` |
| `native` | **2.639 Å** | `j3_native_masked.mrc`，图 2 使用的原生结果 |
| `padded` | 2.649 Å | `j3_phase3_fixed_masked.mrc`，192³ 重构后回裁至 128³ |

`phase3/final.mrc` 保存超采样分支的未滤波平均图。对比两个分支时，用上表中经过同一掩膜处理的文件。最终位移误差在 `shift_errors.local_4`，本次中位数约 0.29 px，P90 约 2.72 px，仍有 798 张颗粒超过 4 px。

`j3_fsc.json` 保存 8 次随机化的完整曲线。`j3_robust.json` 对第 43–58 壳做 128 次随机化，种子为 `355002`，先平均随机化曲线，再校正 FSC 并插值求交点。交点超出该区间时返回 `null`，`native_MC95_A` 只表示随机化带来的蒙特卡洛误差。

参考运行的 Phase 1、2、3 内部计时分别为 108.5、242.9、97.2 秒，合计约 **7 分 29 秒**。下载、输入准备、独立后处理和模型核验另计。冷缓存、软件版本和归约顺序会影响计时和结果。

## 6. 可选的 6J6K 刚体核验

重构和 FSC 计算结束后，才需要 [PDB 6J6K](https://www.rcsb.org/structure/6J6K) 的 A–D 链四聚体。另起进程检查两种手性及刚体变换，原始密度保持不变。

```bash
curl -fL https://files.rcsb.org/download/6J6K.pdb -o "$WORK/6J6K.pdb"
python -m benchmarks.cryoem.repro10335.model --data "$WORK" --pdb "$WORK/6J6K.pdb"
```

```powershell
Invoke-WebRequest -Uri "https://files.rcsb.org/download/6J6K.pdb" -OutFile "$WORK\6J6K.pdb"
& $PY -m benchmarks.cryoem.repro10335.model --data $WORK --pdb "$WORK\6J6K.pdb"
```

上述两组命令分别适用于 Bash 和 PowerShell，只需运行一组。在 `phase3/postprocess/model/fit.json` 中，本次地图—模型 FSC₀.₅ 为 **2.930 Å**，CC_mask 为 **0.807**。该核验将原子坐标光栅化并以 σ = 1 Å 的高斯核平滑，使用模拟密度峰值 5% 的二值掩膜，指标与半图 FSC 分开报告。

## 常见问题

- **校验失败**　检查栈和 STAR 是否来自同一次归档，保留原始字节。下载器会复用校验通过的文件，拒绝覆盖校验失败的文件。
- **D2 未通过**　第 420 步复核失败后可在第 480 步重试。仍未通过时 Phase 2 会停止，请查看 `phase1/verify480.json` 和 `phase1/live.png`。
- **任务中断**　支持从已完成阶段的下一步开始。保留上游目录，将未完成的阶段目录另行归档，再用 `--from-step` 重做该阶段。只加载自己生成的可信检查点。
