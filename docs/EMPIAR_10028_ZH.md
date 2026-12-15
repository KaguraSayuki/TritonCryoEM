# 用 EMPIAR-10028 从头重构 80S 核糖体

[English](EMPIAR_10028.md) · [项目主页](../README_ZH.md) · [算子原理](V023_ACTIVE_OPERATORS_ZH.md)

这份教程带你在一张 AMD 显卡上，从公开的疟原虫 80S 核糖体颗粒栈得到三维密度 `postprocess/final.mrc`，再用两张半图检查分辨率。想先试试环境，可以只做第 1 步，无需下载实验数据。

| 开始前 | 本例使用的条件 |
|---|---|
| 起点 | 已提取、经处理的 360 × 360 颗粒，1.34 Å/px。保留本次的颗粒筛选、分半和 CTF 参数 |
| 盲重构范围 | 不传入已有的角度、平移或三维参考。采用 C1 对称性，从白噪声建立初始三维模型 |
| 存储预算 | 颗粒栈约 51 GiB，紧凑缓存约 17.6 GiB，结果约 5 GiB。建议预留 90 GiB 本地 SSD 空间 |
| 一次实测 | RX 9070 XT 16 GB，PyTorch `2.9.1+rocm7.13.0`，峰值分配显存 4.08 GiB，校正后半图 FSC 0.143 为 **3.119 Å** |

## 1. 先用四张合成颗粒检查环境

以下命令使用 Linux 和 Bash。先在 Python 3.10 或更高版本的环境里安装[适配显卡的 ROCm PyTorch 和 Triton](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html)。PyTorch 在 ROCm 上也用 `torch.cuda` 访问设备。

已克隆仓库的读者可以直接进入仓库根目录，从 `export` 开始。后面的命令都在同一个终端里执行。把 `WORK` 改到空间足够的磁盘，路径中请避开 `emd_2660`、`emd-2660` 和 `empiar10028_meta` 等受盲测保护的名称。

```bash
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
export TQDM_DISABLE=1
export WORK="$HOME/pf80s-10028"
export DATA="$WORK/data" CACHE="$WORK/compact" OUT="$WORK/run-01"
export TRITON_CACHE_DIR="$WORK/triton-cache"
mkdir -p "$DATA" "$TRITON_CACHE_DIR"
git rev-parse HEAD > "$WORK/commit.txt"

python -m pip install "numpy>=1.24" "scipy>=1.10" "mrcfile>=1.5" pillow pytest > "$WORK/install.txt" 2>&1 &&
python -m pip install --no-deps -e . >> "$WORK/install.txt" 2>&1 &&
python - <<'PY'
import torch, triton
assert torch.version.hip and torch.cuda.is_available(), "ROCm device unavailable"
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.hip, triton.__version__)
PY
```

确认输出中有你的显卡型号和 HIP 版本。下面的两个测试分别检查筛选清单，以及四张合成图像经过打包、分半、读回后能否还原原始频谱。测试计算在 CPU 上完成。

```bash
python -m pytest -q tests/test_empiar10028_example.py > "$WORK/test.txt" 2>&1
tail -n 8 "$WORK/test.txt"
```

看到两项通过（`..` 或 `2 passed`）就可以继续。已经有本次同一行序、同一分半的三频段 int16 缓存时，把 `CACHE` 指向它，直接去第 4 步。

## 2. 只下载已提取的颗粒

打开 [EMPIAR-10028](https://www.ebi.ac.uk/empiar/EMPIAR-10028/) 的 [第 3 组 Processed shiny particles](https://empiar.pdbj.org/en/entry/10028/)，保留 [Particles 目录](https://ftp.empiar.pdbj.org/archive/10028/data/Particles/) 的原始结构。可用镜像站的文件选择器，也可用 rsync 同步该目录。无需下载 `Micrographs/`、参考密度或原子模型。

```bash
mkdir -p "$DATA/Particles"
rsync --recursive --times --partial \
  rsync://empiar.pdbj.org/empiar/archive/10028/data/Particles/ \
  "$DATA/Particles/" > "$WORK/download.txt" 2>&1
```

`--data` 指向包含 `Particles/` 的上一级目录。请使用原始 STAR，排序、筛选或重写它都会影响行号匹配。

```text
$DATA/
└── Particles/
    ├── shiny_2sets.star
    ├── MRC_0601/*.mrcs
    └── MRC_1901/*.mrcs
```

## 3. 按本次顺序建立缓存

原始 STAR 有 105,247 行。[筛选清单](../benchmarks/cryoem/empiar10028_example.tsv)从本次盲重构的输入中导出，记录了实际使用的 93,396 张颗粒。清单的每一行记录一组相同的 CTF 参数，最后两列为两个半集按写入顺序排列的 STAR 行号，从 0 开始。

STAR 中 `数字@文件名` 的切片编号从 1 开始。打包前可执行 `sha256sum "$DATA/Particles/shiny_2sets.star"` 核对本次使用的文件指纹 `ad8895567b94c9c117ca337b4239b180bade64cf65437547e69ff8a28a511a63`。若不一致，请先对照公开归档检查文件和行序。

[示例打包器](../benchmarks/cryoem/pack_empiar10028_example.py)先检查行号对应关系和所需栈的路径，再读取图像、反转对比度、做傅里叶变换并分三段量化。它不需要 `poses.pkl`，也不会把位移应用到图像上。请使用尚不存在的 `CACHE` 目录。

```bash
python -m benchmarks.cryoem.pack_empiar10028_example --data "$DATA" --check-only &&
python -m benchmarks.cryoem.pack_empiar10028_example --data "$DATA" --cache "$CACHE" \
  > "$WORK/pack.txt" 2>&1 &&
tail -n 2 "$WORK/pack.txt"
```

预期看到 `1076 groups, 46705 + 46691 particles` 和 `Packed 93,396 images`。首次检查只验证清单和路径，像素在打包时检查。打包结束后，`$CACHE/summary.json` 中的 `n_total` 应为 `93396`。缓存可供下次实验复用。

## 4. 隔离先验，再做 32 张颗粒的 GPU 预检

`--prepare` 在新的 `OUT` 目录中生成 `blind_80s_inputs.pt` 和 `blind_80s_provenance.json`。每个半集只保留颗粒数、CTF 和行号，频谱仍从缓存读取。随后 `--probe` 从第一个半集取 32 张，试跑 2D 分类、初模、全局搜索和第一级局部精修的单批计算。

```bash
python -m benchmarks.cryoem.run_empiar10028_blind --cache "$CACHE" --out "$OUT" --prepare &&
python -m benchmarks.cryoem.run_empiar10028_blind --cache "$CACHE" --out "$OUT" \
  --probe --phase1-q 9 --phase1-max-shell 16 > "$WORK/probe.txt" 2>&1 &&
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
def load(name):
    return json.loads((out / name).read_text(encoding="utf-8"))
p = load("blind_80s_provenance.json")
status = load("probe/progress.json")["status"]
print(p["counts"], p["metadata_whitelist"], status)
assert p["counts"] == [46705, 46691] and status == "complete"
PY
```

预期输出为 `[46705, 46691] ['N', 'CTF', 'row_ids'] complete`。首次运行可能需要编译 Triton 内核。预检通过后沿用同一个 `OUT`，不用再次执行 `--prepare`。

## 5. 跑完整流程

有图形桌面和 Tk 时，可以先打开中文实时小窗。无桌面环境可跳过这条命令，通过 `$OUT/progress.json` 和 `$OUT/preview.png` 看进度和切片。

```bash
python -m benchmarks.cryoem.monitor_empiar10028_blind "$OUT" > "$WORK/monitor.txt" 2>&1 &
```

正式运行时去掉 `--probe`，保留下面的两个参数。

```bash
python -m benchmarks.cryoem.run_empiar10028_blind --cache "$CACHE" --out "$OUT" \
  --phase1-q 9 --phase1-max-shell 16 > "$WORK/run-01.txt" 2>&1
```

**请显式指定 `--phase1-q 9`。** 新任务默认使用 Q49。这次的 Q9 以 Stage 0 给出的每张颗粒中心为起点，在 128 像素网格上沿两个方向各尝试 −1、0、+1 像素。

第 16 壳对应 360 × 1.34 / 16 = 30.15 Å，这个截断只约束初模。保持默认的固定 8+2 轮 2D 分类，省略 `--stage0-auto-freeze`。

| 进度 | 这一步做什么 | 查看 `$OUT` 下的文件 |
|---|---|---|
| Stage 0 | 两个半集分别进行 32 类 2D 分类，各更新模板 8 轮，再冻结模板估计位移 2 轮 | `stage0_half1/trajectory.json`、`stage0_half2/trajectory.json` |
| Phase 1 | 用 730 步遍历颗粒一次，建立两个半集共用的低频初模 | `phase1_0145.mrc`、`phase1_0315.mrc`、`phase1_0500.mrc`、`phase1_0730.mrc` |
| Phase 2 · 全局搜索 | 两半从同一个初模开始独立更新，首轮平移搜索范围最大 | `global_1.mrc` 至 `global_3.mrc` |
| Phase 2 · 局部搜索 | 前四级局部搜索从 128³ 过渡到 192³ 和 360³ | `local_1.mrc` 至 `local_4.mrc` |
| Phase 3 · 精修 | 在 360³ 上再跑两级，精修单颗粒欠焦并做最后一次局部更新 | `local_5.mrc`、`local_6.mrc`、`polished.mrc` |
| 后处理 | 冻结最终半图，估计软掩膜，校正 FSC 并锐化 | `postprocess/` 下的 `average.mrc`、`mask.mrc`、`final.mrc` 和 `fsc.json` |

## 6. 检查结果

下面的命令先确认运行结束、配置正确且没有输入位姿或参考图，再读出分辨率和耗时。新任务的配置保存在 `run.json`。本次实测在 Stage 0 后切换到 Q9，生效的配置保存在 `run_q9.json`。

```bash
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
def load(name):
    return json.loads((out / name).read_text(encoding="utf-8"))
progress = load("progress.json")
if progress["status"] != "complete":
    raise SystemExit((progress["status"], progress["detail"]))
cfg = load("run_q9.json" if (out / "run_q9.json").is_file() else "run.json")
result = load("results.json")
assert (cfg["n"], cfg["q9"]["quadrature"], cfg["shared_seed_shell"]) == (93396, 9, 16)
assert not any(cfg[k] for k in ("prior_pose", "prior_translation", "external_reference"))
for key in ("unmasked_fsc0143_A", "chen2013_fsc_true_0143_A", "sharpening_B_A2"):
    print(key, result["final"][key])
print("seconds", result["elapsed"]["postprocess"], "peak GiB", result["peak_gib"])
print(out / "postprocess" / "final.mrc")
PY
```

| 指标 | 本次实测 | 如何解读 |
|---|---:|---|
| 无掩膜半图 FSC 0.143 | 3.649 Å | 保留溶剂区噪声，适合和其他无掩膜结果比较 |
| 相位随机化校正后的半图 FSC 0.143 | **3.119 Å** | 主页所报的 3.12 Å。完整曲线见 `postprocess/fsc.json` 中的 `fsc_true` |
| 自动锐化 B 因子 | −119.4 Å² | 结合 `average.mrc` 和 `final.mrc` 观察锐化对细节和噪声的影响 |
| 墙钟时间 | 2,873.5 秒，约 47 分 53 秒 | 从正式运行启动到后处理结束，含本次约 139 秒的中途交接。下载、打包、外部预检和模型比对另计 |

先打开 `phase1_seed.mrc` 看核糖体两亚基的轮廓，再看 `local_4.mrc` 和 `postprocess/final.mrc` 中的 rRNA 螺旋。最终两张半图保存在 `polished_half1.mrc` 和 `polished_half2.mrc`。早期没有 FSC 阈值交点时可能显示 `null`，最终分辨率以校正后的半图曲线为准。

本次盲重构和 [Wong 等人的原文](https://doi.org/10.7554/eLife.03080) 所对应的 [EMD-2660](https://www.ebi.ac.uk/emdb/EMD-2660) 手性相反。重构完成后再比较两种手性并做刚体配准，保留原始输出。硬件、编译缓存和浮点归约顺序会影响时间和数值，请把表中结果当作一次实测。

## 暂停、恢复与排错

- **暂停**可在另一终端用实际输出路径创建空文件 `$OUT/STOP`。等 `progress.json` 的 `status` 变为 `paused` 且进程退出，再移走 `STOP`。回到原终端执行下方恢复命令。
- **准备或打包失败**先检查 `$WORK/pack.txt` 的末尾、STAR 行序和缺失的栈。中断的打包请换新的缓存目录。新一轮完整实验只需换 `OUT` 并从第 4 步开始。
- **GPU 预检或正式运行报错**先看 `$OUT/probe/failure.txt` 或 `$OUT/failure.txt`。若提示 ROCm 不可用，回到第 1 步检查当前 Python 环境。
- **恢复**会从已保存的检查点继续，使用原来的缓存路径、输入、驱动脚本和参数。恢复后的累计时间含暂停时长。

```bash
python -m benchmarks.cryoem.run_empiar10028_blind --cache "$CACHE" --out "$OUT" \
  --resume >> "$WORK/run-01.txt" 2>&1
```
