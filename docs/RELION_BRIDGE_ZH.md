# RELION 3.0 / 3.1 / 4 / 5 集成指南（`triton-cryoem-relion`）

**[English (RELION_BRIDGE.md)](RELION_BRIDGE.md) | 中文版 | [活跃算子文档](V023_ACTIVE_OPERATORS_ZH.md) | [算子选型指南](OPERATOR_SELECTION_GUIDE_ZH.md) | [返回中文主页](../README_ZH.md) | [文档索引](README.md)**

`triton-cryoem-relion` 是面向标准 RELION 项目（支持 `data_images` 或 `data_optics` + `data_particles` 格式 `.star` 与 `.mrcs` 颗粒栈）的零 C++ 编译桥接程序，完整接入了 TritonCryoEM `v0.2.3` 活跃算子集，可在 AMD ROCm、NVIDIA CUDA 与 CPU 上无缝运行。

---

## 1. 支持的工作流总览

| 模式 / 入口 | 对应 `v0.2.3` 阶段与活跃算子 | 核心输出文件 |
|---|---|---|
| `--mode class2d` | **Stage 0**（Op-2 解析初始化 `ShiftProposalCNN` + Op-1 半角 `PolarClass2DNormal`、谐波复用、后验规范定心与胶束谱诊断） | `run_classes.mrcs`、`run_data.star`（含 `_rlnClassNumber`、`_rlnAnglePsi` 与更新后平移原点）、`class2d_summary.json` |
| `--mode abinitio` | **Phase 1**（白噪声零先验三维初模、Op-3 `coarse_search_method`、可选频域递进 `--abinitio_stage_boxes`） | `run_class001.mrc`、`run_data.star`、`abinitio_summary.json` |
| `--mode global` | **Phase 2**（独立金标准 `SO(3)/SO(2)` 极坐标环全局搜索、Op-6 对偶 Brick-CSR、`polar_symmetry` 球面基本域、Op-8 因式化 FP64 `global_mstep`） | `run_half1/2_class001_unfil.mrc`、`run_class001.mrc`、`mask.mrc`（启用掩膜时）、`run_data.star`、`fsc_summary.json` |
| `--mode refine` | **Phase 3**（Op-7 配对局部锥 + 跨 CTF 投影复用重打分 + 对称配对一维 `CtfRefine`、半集独立彩色噪声白化 `1/nu_h(r)`、贝叶斯 Top-K 软后验 M-step Op-8、Rank-5 环形胶束抑制 `--micelle`、半集独立软掩膜与一维金标准 Wiener 滤波、Chen 2013 后处理） | `run_half1/2_class001_unfil.mrc`、`run_class001.mrc`、`mask.mrc`（启用掩膜时）、`run_data.star`、`fsc_summary.json` |
| `--mode reconstruct` | 基于已有姿态的直接金标准三维傅里叶重构（立方晶格对称折叠 `O/D4/D2/C4/C2`、`1.5×`/`2.0×` 超采样 + `sinc²` 校正、可选 `--in_mask`/`--solvent_mask auto` 与 `--detect_sym`） | `run_half1/2_class001_unfil.mrc`、`run_class001.mrc`、`mask.mrc`（启用掩膜时）、`run_data.star`、`fsc_summary.json` |
| `--mode blind` | 完整 `v0.2.3` 零先验全盲管线（`Stage 0 → Phase 1 → Phase 2 → Phase 3 → 一维 CtfRefine → Chen 2013 后处理`），直接由 `particles.star` 启动（禁止 `--in_3dref`，自动剥离一切输入姿态先验） | `run_half1/2_class001_unfil.mrc`、`run_class001.mrc`、`mask.mrc`、`run_data.star`、`fsc_summary.json`、`blind_summary.json` |
| `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` | RELION 官方 `Refine3D` / `Class3D` `--external_reconstruct` 钩子（贝叶斯 Wiener 傅里叶反演 + 径向 `sinc²` 网格校正） | `_rlnExtReconsResult` 指定路径的三维密度图 |

所有 External 作业均自动写出 `RELION_OUTPUT_NODES.star` 及标准退出标记（`RELION_JOB_EXIT_SUCCESS`、`RELION_JOB_EXIT_FAILURE`，响应 `RELION_JOB_ABORT_NOW` 时写出 `RELION_JOB_EXIT_ABORTED`）。两张金标准半图（`run_half1_class001_unfil.mrc`、`run_half2_class001_unfil.mrc`）始终保持**未滤波**输出。

---

## 2. 常用命令示例

检查安装与版本：

```bash
pip install -e .
triton-cryoem-relion --version
```

### A. Stage 0 —— 无参考二维分类与颗粒定心（`--mode class2d`）

```bash
triton-cryoem-relion \
  --in_parts Extract/job005/particles.star \
  --o External/job006_class2d/ \
  --mode class2d --class2d_box_size 128 --class2d_classes 32 \
  --iterations 10 --mass_kda 500 --class2d_auto_freeze 2 --devices auto
```

加入 `--class2d_per_half 1` 可按金标准半集严格独立运行 Stage 0。

### B. Phase 1 —— 零先验三维初始模型（`--mode abinitio`）

```bash
triton-cryoem-relion \
  --in_parts External/job006_class2d/run_data.star \
  --o External/job007_abinitio/ \
  --mode abinitio --sym C1 --abinitio_box_size 64 \
  --abinitio_coarse_method auto --abinitio_recenter_interval 10 \
  --iterations 30 --devices auto
```

### C. Phase 2 —— 半集独立极坐标环全局搜索（`--mode global`）

```bash
triton-cryoem-relion \
  --in_parts External/job006_class2d/run_data.star \
  --in_3dref External/job007_abinitio/run_class001.mrc \
  --o External/job008_global/ \
  --mode global --sym C1 --init_lowpass 40 \
  --global_box_size 128 --global_views 1024,2048,4096 \
  --solvent_mask auto --wiener_filter 1 --devices auto
```

### D. Phase 3 —— 多尺度局部 `Refine3D` + 单颗粒一维 `CtfRefine`（`--mode refine`）

```bash
triton-cryoem-relion \
  --in_parts External/job008_global/run_data.star \
  --in_3dref External/job008_global/run_class001.mrc \
  --o External/job009_refine/ \
  --mode refine --sym C1 --resolutions 12,6,3.5,0 \
  --angle_step 3.0 --shift_step 1.5 --iterations 1 \
  --posterior_mode soft --whitening 1 \
  --defocus_polish 1 --defocus_method paired --cone_rescore 1 \
  --solvent_mask auto --wiener_filter 1 --oversample 1.5 --devices auto
```

- **膜蛋白（去污剂胶束 / 纳米盘）：** 附加 `--micelle on`（或 `--micelle auto`，按半集独立计算 `P(35 Å)/P(8 Å)` 盲诊断自动开启），并可用 `--micelle_band 16,50` 调节抑制频带。
- **使用 RELION `MaskCreate` 生成的掩膜：** 传入 `--in_mask MaskCreate/job004/mask.mrc`。
- **从 C1 半图自动检测点群对称性：** 附加 `--detect_sym 1`，跨半图对称性检验结果会写入 `fsc_summary.json`。
- **严格逐位半集隔离：** 保持 `--wiener_filter 0`（`refine` 与 `reconstruct` 的默认值）时，两个半集之间零标量共享，严格逐位隔离。

### E. 全流程零先验盲重构（`--mode blind`）

一条命令从 `particles.star` 走完 Stage 0 → Phase 1 → Phase 2 → Phase 3 → 一维 `CtfRefine` → Chen (2013) 后处理：

```bash
triton-cryoem-relion \
  --in_parts Select/job001/particles.star \
  --o External/job010_blind/ \
  --mode blind --sym C1 --micelle auto --mass_kda 200 \
  --defocus_polish 1 --oversample 1.5 --devices auto
```

若颗粒栈已预先定心，可附加 `--skip_stage0 1` 跳过 Stage 0。

### F. 直接三维重构（`--mode reconstruct`）

```bash
triton-cryoem-relion \
  --in_parts Refine3D/job012/run_data.star \
  --o External/job013_rec/ \
  --mode reconstruct --sym O --oversample 1.5 \
  --solvent_mask auto --devices auto
```

### G. 官方 `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` 钩子

仅替换 RELION 自带 `Refine3D` / `Class3D` 内部的三维反演步骤：

```bash
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="$(command -v triton-cryoem-relion)"
```

随后在 RELION GUI 的 *Running → Additional arguments*（或 `relion_refine` 命令行）中加入 `--external_reconstruct`。钩子 `.star` 中的相对路径会自动同时按当前工作目录与 `.star` 所在目录解析。

---

## 3. 在 RELION 4 / 5 GUI 的 `External` 标签页中使用

1. 在 RELION GUI 左侧新建 **External** 作业。
2. 在 **Input** 栏填写：
   - **External executable：** `triton-cryoem-relion`
   - **Input particles：** 选择你的 `particles.star`（RELION 自动传入 `--in_parts`）
   - **Input 3D reference：** 可选初始 `.mrc`（自动传入 `--in_3dref`；`class2d`/`abinitio`/`blind` 模式留空）
   - **Input 3D mask：** 可选软掩膜 `.mrc`（自动传入 `--in_mask`）
3. 在 **Params** 栏按需填入键值对，例如：
   - `mode` = `refine`（或 `blind`、`global`、`class2d`、`abinitio`、`reconstruct`）
   - `sym` = `C1`（或 `D2`、`O` 等）
   - `devices` = `auto`
   - `micelle` = `auto`
   - `solvent_mask` = `auto`
   - `defocus_polish` = `1`
4. 在 **Running** 栏设置线程数（`--j`），点击 **Run!** 即可运行；随时可在 GUI 中止（触发 `RELION_JOB_ABORT_NOW`）。

---

## 4. STAR 元数据与兼容性说明

- **支持的 STAR 格式：** 完整兼容 RELION 3.0（`data_images`、`_rlnOriginX`/`_rlnOriginY`、`_rlnDetectorPixelSize`/`_rlnMagnification`）及 RELION 3.1 / 4 / 5（`data_optics` + `data_particles`、`_rlnOriginXAngst`/`_rlnOriginYAngst`、`_rlnImagePixelSize`），未识别字段与注释原样保留。
- **RELION 4 / 5 Zernike 元数据：** 自动放行 RELION 4/5 写出的全零 Zernike 数组（如 `_rlnOddZernike [0,0,0,0,0,0]`）；对真实非零高阶像差、束倾斜（`_rlnBeamTiltX/Y != 0`）、各向异性放大矩阵、MTF 文件及预乘/相位翻转数据仍会显式报错拦截，防止静默物理失配。
- **坐标约定：** 读写双向严格遵循 RELION ZYZ 欧拉角、像素/埃单位平移原点及暗蛋白衬度翻转（默认 `--invert_contrast 1`）。

完整命令行参数请参考 [`triton_cryoem/relion/cli.py`](../triton_cryoem/relion/cli.py)（兼容门面 [`triton_cryoem/relion_bridge.py`](../triton_cryoem/relion_bridge.py)）或运行 `triton-cryoem-relion --help`。
