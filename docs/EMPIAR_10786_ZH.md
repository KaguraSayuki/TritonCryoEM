# 用 EMPIAR-10786 从头重构 A 类 GPCR 膜蛋白复合物（NK1R–miniGs/q70）

[English](EMPIAR_10786.md) · [项目主页](../README_ZH.md) · [算子原理](V023_ACTIVE_OPERATORS_ZH.md)

这份教程带你在一张 AMD 显卡上，从公开的 A 类 GPCR 膜蛋白复合物颗粒栈（`SP6-11–NK1R–miniGs/q70–Gβγ–Nb35`，包裹于 `LMNG/GDN/CHS` 去垢剂胶束中）出发，在不使用任何先验位姿、平移或外部三维参考的条件下重构 `postprocess/final.mrc`，并用两张独立半图做金标准 FSC 核验。想先检查环境，可以只跑第 1 步，无需下载实验数据。

| 开始前 | 本例使用的条件 |
|---|---|
| 起点 | 公开沉积的 59,926 张已筛选颗粒（320 × 320 px，0.835 Å/px，约 135 kDa 蛋白 + 约 50 kDa 胶束）。仅保留原始采集 CTF 参数，按偶/奇行确定性分半 |
| 盲重构范围 | 不传入任何角度、平移或三维参考。采用 `C1` 对称性从白噪声建初模；仅传入样品含去垢剂胶束的实验缓冲液元信息（`--micelle on`，也可用 `--micelle auto` 由盲频谱诊断自动触发） |
| 范围说明 | 本流程为基于已筛选颗粒栈的单类（$K=1$）重构，**不含**挑颗粒、运动校正、多类 `Class3D` 筛颗粒或跨膜域/G 蛋白多体局部精修 |
| 存储预算 | 远端 HTTP Range 流式打包，无需把 ~24.5 GB 原始 `.mrcs` 落盘；本地紧凑缓存约 9.1 GiB，输出约 3 GiB。建议预留 15 GiB 本地 SSD 空间 |
| 一次实测 | RX 9070 XT 16 GB，Windows 原生 ROCm（Python 3.12，PyTorch `2.9.1+rocm7.13.0`），峰值分配显存 **3.77 GiB**，纯计算墙钟 **2,072.9 s（34 分 33 秒）**（含 Phase 1→2 交接启动 28.1 s 共 35 分 01 秒），终轮锁定半图校正 $\mathrm{FSC}_{\mathrm{true},0.143}$ 为 **3.584 Å**（无掩膜 **4.163 Å**） |

## 1. 先用四张合成颗粒检查环境与盲测隔离

以下命令按 Linux + Bash 编写（Windows 原生 ROCm 下请设置 `PYTHONUTF8=0` 与 `TQDM_DISABLE=1`）。先在 Python 3.10+ 环境中安装适配显卡的 ROCm PyTorch 与 Triton：

```bash
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
export TQDM_DISABLE=1
export WORK="$HOME/gpcr-10786"
export CACHE="$WORK/compact" OUT="$WORK/run-01"
mkdir -p "$WORK"

python -m pip install "numpy>=1.24" "scipy>=1.10" "mrcfile>=1.5" pillow pytest
python -m pip install --no-deps -e .
python -m pytest -q tests/test_empiar10786_blind.py
```

`tests/test_empiar10786_blind.py` 在 CPU 上完成，验证 Morton 频段索引、4 颗粒打包/解包回环、元数据白名单严格拒绝位姿字段、盲 2D 胶束频谱诊断，以及逐半集独立软掩膜与金标准 1D Wiener 滤波。看到全部通过（`4 passed`）即可继续。

## 2. 流式打包紧凑缓存（不落盘 24.5 GB 原始栈，不读位姿列）

[流式打包脚本](../benchmarks/cryoem/pack_empiar10786_compact.py)先获取 STAR 文件（仅读取 `_rlnImageName` 切片号与 CTF 采集参数，从不读取 `_rlnAngle*` 或 `_rlnOrigin*`），再按字节范围（HTTP `Range`）分块从 EBI 流式拉取 `SP6-11-NK1R-miniGsq70_final_stack.mrcs`，剔除异常坏片（全集共 38 张非有限/极端幅值切片，安全置零），做 `rfft2(fftshift(-image))` 并写入 3 频段 `int16` 紧凑缓存（`~9.1 GiB`）。支持断点续传（`pack_checkpoint.json`）和 `--proxy`：

```bash
# 如网络需要 HTTP 代理可附加 --proxy http://127.0.0.1:7897
python -m benchmarks.cryoem.pack_empiar10786_compact \
  --cache "$CACHE" --workers 24 > "$WORK/pack.log" 2>&1
tail -n 5 "$WORK/pack.log"
```

完成后检查 `$CACHE/summary.json` 中 `n_total` 为 `59926`（`29963 + 29963`）。缓存只需生成一次，可跨多次实验复用。

## 3. 隔离先验，再做 32 颗粒全链路 GPU 预检

`--prepare` 在新目录 `$OUT` 下写出 `blind_gpcr_inputs.pt` 与 `blind_gpcr_provenance.json`，仅包含 `['N', 'CTF', 'row_ids']` 三个白名单字段。`--probe` 从半集 1 抽取 32 张颗粒，单批跑通 Stage 0 → Phase 1 → Phase 2 → Phase 3 `local_1`（含 GPU Rank-5 胶束扣除 $\Pi_n$ 与 `WideDeposit` FP64 数值核验）：

```bash
python -m benchmarks.cryoem.run_empiar10786_blind \
  --cache "$CACHE" --out "$OUT" --prepare &&
python -m benchmarks.cryoem.run_empiar10786_blind \
  --cache "$CACHE" --out "$OUT" --probe --micelle on > "$WORK/probe.log" 2>&1 &&
tail -n 5 "$WORK/probe.log"
```

预期看到 `[GPCR-Probe] PASS (Stage0 -> Phase1 -> Phase 2 -> Local1, 32 particles)`。运行时内置的 `sys.addaudithook`（`guard()`）会拒绝打开任何 `.star`、`emd_24572`、`7rmi` 或外部参考路径。

## 4. 运行完整零先验盲重构

正式运行去掉 `--probe`，显式开启 `--micelle on`（也可以用 `--micelle auto`，在 Stage 0 的盲 2D 径向功率比 $P(35\text{ Å})/P(8\text{ Å}) \ge 2.5$ 时自动开启；本数据集实测为 `5.08`）：

```bash
python -m benchmarks.cryoem.run_empiar10786_blind \
  --cache "$CACHE" --out "$OUT" \
  --micelle on --phase1-q 9 --phase1-max-shell 20 > "$WORK/run.log" 2>&1
```

| 阶段 | 做了什么 | 主要输出文件 |
|---|---|---|
| Stage 0 | 两半集各自做 32 类无参考 2D 分类与定心（`8 更新 + 2 冻结`，29.7 → 11.1 Å），同时做盲胶束频谱诊断 | `stage0_half1/centering.pt`、`stage0_half2/centering.pt` |
| Phase 1 | `C1` 白噪声初始化 128³ 共有低频初模（`Q9`，截断至 20 壳 = 13.4 Å） | `phase1_seed.pt`、`phase1_seed.mrc` |
| Phase 2 | 两半集独立全局 Polar-Ring 搜索（`1024 → 2048 → 4096 → 8192` 视角，`16.7 → 6.07 Å`，`r_recon > r_align` + 逐半集独立低通软掩膜 + 50 Å 温和去直流） | `global_1.mrc` 至 `global_4.mrc` |
| Phase 3 | 多尺度局部锥 EM（`128³ → 192³ → 320³`，`12.0° → 0.80°`），全程启用 GPU Rank-5 环状胶束扣除 $\Pi_n$（16–50 Å）、逐半集独立软掩膜、金标准 1D `FSC_true(r)` 径向 Wiener 滤波、动态 `r_align` 封顶及终轮 1D 逐颗粒欠焦精修 | `local_1.mrc` 至 `local_5.mrc`、`polished.mrc` |
| PostProcess | 锁定最终 `polished_half1/2` 半图，统一软掩膜 + Chen 2013 相位随机化校正 FSC + 自动 Guinier 锐化 | `postprocess/final.mrc`、`postprocess/fsc.json`、`results.json` |

## 5. 检查结果与单机参考耗时

运行结束后检查盲测标记、最终分辨率与耗时拆解：

```bash
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
run = json.loads((out / "run.json").read_text(encoding="utf-8"))
res = json.loads((out / "results.json").read_text(encoding="utf-8"))
assert not run["prior_pose"] and not run["prior_translation"] and not run["external_reference"]
print("FSC_true_0.143 (A):", round(res["final"]["chen2013_fsc_true_0143_A"], 3))
print("Unmasked_0.143 (A):", round(res["final"]["unmasked_fsc0143_A"], 3))
print("Guinier B (A^2):", round(res["final"]["sharpening_B_A2"], 2))
print("Peak VRAM (GiB):", res["peak_gib"])
PY
```

参考运行（1× RX 9070 XT 16 GB，Stage 0 + Phase 1 与升级后 Phase 2 → PostProcess 经 SHA-256 校验交接）的分阶段实测耗时：

- Stage 0（2D Class 半集 1 + 半集 2）：`711.3 s`（`34.3%`）
- Phase 1（`C1` 白噪声初模 `128³`）：`146.6 s`（`7.1%`）
- Phase 2（全局 Polar-Ring `1024 → 8192`）：`256.1 s`（`12.4%`）
- Phase 3（`local_1..5`，`128³ → 192³ → 320³`，全程 Rank-5 $\Pi_n$）：`846.8 s`（`40.8%`）
- 终轮 1D `CtfRefine` + `polished` + `PostProcess`：`112.1 s`（`5.4%`）
- **纯计算合计**：`2,072.9 s`（**34 分 33 秒**；含 28.1 s 交接启动共 `2,101.0 s` / 35 分 01 秒），峰值显存 **3.77 GiB**。

事后只读外部核验（零原子移动刚体嵌合至 `EMD-24572` 与 `PDB 7RMI`，7,205 个重原子）：手性与官方一致（无需翻转），对 `EMD-24572` 的掩膜内相关系数 `CC_mask = 0.848`、跨图 $\mathrm{FSC}_{0.5} = 3.56\text{ Å}$；对 `PDB 7RMI` 的 `CC_mask = 0.624`、地图–模型 $\mathrm{FSC}_{0.5} = 4.24\text{ Å}$，全部 119 个芳香族残基局部 CC 中位数为 `0.647`。同一掩膜口径下，使用沉积 STAR 真值姿态的单遍 Oracle 上限为 `3.401 Å`（无掩膜 `3.999 Å`）。
