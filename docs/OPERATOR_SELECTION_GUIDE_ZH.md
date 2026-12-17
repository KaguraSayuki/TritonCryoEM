# TritonCryoEM 流程与算子选型指南

**[English Guide (OPERATOR_SELECTION_GUIDE.md)](OPERATOR_SELECTION_GUIDE.md) | [v0.2.3 活跃算子文档](V023_ACTIVE_OPERATORS_ZH.md) | [RELION 桥接指南](RELION_BRIDGE_ZH.md) | [项目主页 (../README_ZH.md)](../README_ZH.md) | [版本路线图 (ROADMAP_ZH.md)](ROADMAP_ZH.md)**

本指南面向结构生物学用户与冷冻电镜算子开发者，按**真实蛋白质样品类型与端到端处理流程**给出 `TritonCryoEM`（`v0.2.3`）各阶段的最优 GPU 算子、精度配置与 `triton-cryoem-relion` 命令行模式（`class2d`、`abinitio`、`global`、`refine`、`reconstruct`、`blind` 及 `--external_reconstruct`）——同一套纯 Python 源码无需任何修改即可运行于 **AMD ROCm** 与 **NVIDIA CUDA**。

> [!NOTE]
> **打分符号约定提醒（残差平方 vs. 对数似然）：**
> - **笛卡尔 E-step 算子**（`triton_estep_pose_search_v2`、`triton_estep_local_cone`、`triton_refine_defocus_1d`）返回**非负加权残差平方**（越小越好 → 使用 `argmin` 选取，或按 `-0.5 * score` 转为对数似然权重）。
> - **极坐标圆环与 FP16-GEMM 算子**（`PolarRingScorer.score`、`PolarRingScorer.score_online_lse`、`score_shared_rotations_fp16_gemm`）返回**中心化交叉能量项**（`cross - 0.5 * energy`，越大越好 → 使用 `argmax` 选取，或直接读取 `PoseShardSummary.topk_weights`）。

---

## 1. 速查决策表（At a Glance）

| 样品类型 | 零先验从头建模（`Ab-Initio`） | 全局 / 半全局姿态搜索 | 局部 `Refine3D` + `CtfRefine` | 最终三维重构 | 多卡并行轴（`distributed.py`） |
|---|---|---|---|---|---|
| **大中型可溶性复合物与对称组装体**<br>*（> 250 kDa 至数 MDa：80S 核糖体、铁蛋白、分子伴侣 GroEL）* | `triton-cryoem-relion --mode blind`（或 `--mode class2d` → `--mode abinitio`）<br>或 `run_ab_initio_reconstruction`（`64³ → 128³` 频域 SGD，`super_fibonacci_so3`）+ `detect_symmetry_from_c1` | `triton-cryoem-relion --mode global`（`PolarRingScorer`）、`triton_estep_pose_search_v2`（共享库 `M ≤ 256–512`）或 `search_pose_bank(..., method="auto")`（`cached_v2` / `wmma_v2`）配合 `build_uniform_so3_grid(..., symmetry=...)` | `refinement_v2`：`triton_estep_local_cone_rescorable(paired_shifts=True)`（`0.32°` BCC 锥）+ `select_posterior_topk` + `triton_refine_defocus_1d(method="paired")`（`--defocus_polish 1`） | `InVRAMAccumulator`（`FP64`）+ `local_mstep` / `accumulate_whitened_soft_mstep_batch` / `triton_mstep_backproject_v2` + `1.5×` 超采样（`unfiltered_real_map`）+ `postprocess_half_maps`（`--postprocess`）或 `symmetrize_halfspace_cubic_exact`（`O`/`T_cubic`） | **按颗粒分片 Batch-EM**：`distributed_estep_local_cone` + 每整轮执行一次 `distributed_gold_standard_mstep(compact_active_sphere=True)` |
| **小分子量 `C1` 可溶性蛋白**<br>*（< 100 kDa：35–80 kDa 激酶、单体蛋白）* | `triton-cryoem-relion --mode class2d`（`PolarClass2DNormal`）+ `run_ab_initio_reconstruction`（`coarse_search_method="polar_fft"`，高密度 $S^2$ 方向） | `triton-cryoem-relion --mode global` 或 `PolarRingScorer` + `score_online_lse`（`V = 4,096–16,384`，`A = 256`，`FP16` WMMA；宽平移时经 `.score()` 配 `PolarTranslationFTK`） | 进入 `< 3°` 收敛盆地后切换至 `triton_estep_local_cone_rescorable(paired_shifts=True)`（`0.32°`）+ `triton_refine_defocus_1d(method="paired")` | 将 `score_online_lse` 的 `Top-16` 权重送入 `global_mstep`（`_mstep.py`）/ `triton_mstep_backproject_v2` + `wiener_reconstruct_3d`（或 `reconstruct_whitened_wiener`）+ `postprocess_half_maps` | **按姿态分片 Online-LSE**：`distributed_pose_sharded_score_fn` 封装 `PolarRingScorer.score_online_lse`（`O(G·N·B)` KB 通信）+ 主卡集中 M-step |
| **去垢剂胶束 / 纳米盘膜蛋白**<br>*（~100–180 kDa：GPCR、离子通道、转运蛋白）* | `triton-cryoem-relion --mode blind --micelle auto` 或径向白化后的 `run_ab_initio_reconstruction`（`diagnose_micelle_spectrum`） | **仅在 E-step 启用**：`triton_cryoem.micelle.AnnularMicelleDeflator`（`16–50 Å`，GPU/CPU）+ 径向白化（`~4.5 Å`）（`--micelle on`），再调用 `PolarRingScorer` 或 `triton_estep_pose_search_v2` | **仅向 E-step 启用** `AnnularMicelleDeflator.deflate_scores(...)` + 半集独立 `build_half_solvent_mask` / `compute_gold_standard_wiener_filter`（`--solvent_mask auto`）+ `triton_estep_local_cone_rescorable` + `triton_refine_defocus_1d(method="paired")` | **M-step 必须使用未修改原始频谱**：对原始 `y` 执行 `triton_mstep_backproject_v2` / `accumulate_whitened_soft_mstep_batch` + `postprocess_half_maps`（Chen 2013） | **按颗粒分片 Batch-EM**：基于未修改原始频谱执行 `distributed_gold_standard_mstep(compact_active_sphere=True)` |
| **病毒衣壳与高欠焦宽提取框**<br>*（D = 512³ – 1024³）* | `run_ab_initio_reconstruction`（`stage_box_sizes=(64, 128)`，`symmetry="I"` / `"O"`） | `triton_estep_pose_search_v2`（零 4D 切片缓存）+ `fold_poses_to_asymmetric_unit` / `filter_so3_fundamental_domain`（减少 `12×/24×/60×` 视角） | `triton_estep_local_cone` + `deduplicate_local_cone_under_symmetry` + `triton_refine_defocus_1d` | `triton_mstep_backproject_v2`（`1024³` 仅需 `7.54 GiB`）+ `1.5×` 超采样（`unfiltered_real_map`）+ `symmetrize_volume_fourier` / `symmetrize_halfspace_cubic_exact` | **按颗粒分片 + `ActiveFourierSphere`**：`distributed_gold_standard_mstep(compact_active_sphere=True)`（`1024³` 可配合 `DevicePool` 多卡分担） |

---

## 2. 工作流配方 1 —— 大中型可溶性复合物与对称组装体（`> 250 kDa – 数 MDa`）

**典型样品：** 80S 核糖体（`3.2 MDa`）、铁蛋白（`O`，24 重对称）、GroEL（`D7`，14 重对称）、蛋白酶体。  
**选型原理：** 大分子在 `20–40 Å` 低频段具有极强衬度，使用 `64³ → 128³` 频域动量 SGD 即可稳健打破对称性，无需消耗极高密度的极坐标库；姿态落入 `< 12°` 盆地后，通过 `128³ → 192³ → 原生 D` 多尺度局部精修即可在单张 16 GB 显卡上稳定收敛至 `< 3.2 Å`。

### 第一步：零先验初模构建（`Ab-Initio`）与对称性识别
1. 使用 `triton-cryoem-relion --mode abinitio`（或调用 `run_ab_initio_reconstruction` 与 `AbInitioConfig`）从纯高斯白噪声起步。在 `EMPIAR-10028` 实测中（4,096 张 80S 颗粒，单张 RX 9070 XT），`64³ → 128³` 频域动量 SGD 耗时 `19.26 min`、峰值显存仅 `0.44 GiB`，即可使 `89.1%–92.0%` 的颗粒进入 `< 12°` 盆地（中位姿态误差 `3.05°`）。
2. 若样品具有对称性，可将一对中心对齐的 `C1` 双半图（`V_A`、`V_B`）传入 `detect_symmetry_from_c1(V_A, V_B)`（`triton_cryoem.symmetry`），自动输出候选群 `proposed_groups` 与对齐坐标系 `U_align`，覆盖全部 **133 种 RELION 标准点群设置**（`C1..C64`、`D1..D64`、`T`、`T_cubic`、`O`、`I`/`I1`/`I2`）。
3. 使用 `build_uniform_so3_grid(n, symmetry=sym)`（或 `fold_poses_to_asymmetric_unit` / `filter_so3_fundamental_domain`）将全局姿态库折叠至不对称单元（Asymmetric Unit），并在局部精修中使用 `deduplicate_local_cone_under_symmetry` 去重跨边界姿态。

### 第二步：多尺度局部收敛金字塔（`128³ → 192³ → 原生 D`）
1. **面向 32 GB 内存桌面的紧凑颗粒缓存：** 利用圆形有效频率掩膜（通过 `relion_bridge.compact_disk(D, radius, device)` 生成频点索引）构建缩放 FP16 宿主缓存（将 `EMPIAR-10028` 全部 93,396 张颗粒从 `45.5 GiB` 压缩至 `16.5 GiB`），避免多轮迭代换页冲刷，按批解包为 `[N_b, K_act]` `complex64` 张量 `y_compact`。
2. **寄存器级局部锥搜索 + 贝叶斯 `Top-K` 软加权：** 用 `build_bcc_so3_cone_grid(step_deg, radius_deg)` 与 `build_shift_stencil(half_width, step_px)` 构造 BCC 局部锥与平移模板，调用 `triton_estep_local_cone` 对每颗颗粒的独立中心姿态 `r_base` 直接在寄存器内打分；随后通过 `select_posterior_topk(..., mass_target=0.999, max_rot_keep=8)` 生成保留 `≥ 99.9%` 后验质量的归一化权重。
3. **显存常驻 `FP64` 累加：** 用 `InVRAMAccumulator(D, mode="fp64")`（或 `"twosum_fp32"`）搭配无锁 CSR Gather 算子 `accumulate_whitened_soft_mstep_batch` 将 `G_num` 与 `G_den` 全程保留在显存内累加，每轮省去约 `96 GiB` 的 GPU ↔ CPU PCIe 传输。在施加 `12.0° + 3.5 px` 扰动的 `EMPIAR-10028` 上，6 阶段精修恢复至 `0.58°` 中位角度偏差与 `3.260 Å` 金标准 $\mathrm{FSC}_{0.143}$ 。

### 第三步：近原子级抛光（`< 3.2 Å`）与最终重构
1. 切换至 `0.32°` BCC 局部锥（`build_bcc_so3_cone_grid(0.32, 0.64)`）+ `triton_estep_local_cone` + 一维单颗粒欠焦精修（`triton_refine_defocus_1d` 或 `--defocus_polish 1`），在 `EMPIAR-10028` 上推进至 `3.125 Å`（E+M GPU 合计 `111.157 s`，端到端 `147.285 s`）。
2. 最终出图推荐采用 **`1.5×` 频域超采样**（`--oversample 1.5`，或在 `1.5×` 零填充盒上运行 `triton_mstep_backproject_v2` + `wiener_reconstruct_3d(..., return_real=False)` 再经 `relion_bridge.unfiltered_real_map(spectrum, native_D)` 做精确 `sinc²` 网格校正），或使用 `reconstruct_whitened_wiener(acc, ssnr_shells=...)`。
3. 若复合物属于精确立方晶格群（`O`、`T_cubic`、`C1`、`C2`、`C4`、`D1`、`D2`、`D4`），优先调用 `symmetrize_halfspace_cubic_exact` 实现零二次插值半空间精确折叠（`T`、`C3`、`D3` 亦可通过 `cubic_conjugacy_frame` 映射至立方子群）；其余非晶格点群（如 `C5..`、`D5..`、`I`）调用 `symmetrize_volume_fourier`。

### 可直接复用的 CLI 与 Python 代码模板

```bash
# 第一步：零先验 Ab-Initio（64^3 -> 128^3 频域 SGD，自动启用多卡）
triton-cryoem-relion --in_parts Select/job001/particles.star \
  --o External/job002_abinitio/ --mode abinitio --sym C1 \
  --abinitio_box_size 128 --abinitio_global_rotations 1024 \
  --iterations 60 --devices auto

# 第二、三步：多尺度 Refine3D（配对局部锥/欠焦、半集独立软掩膜、Chen 2013 后处理）
triton-cryoem-relion --in_parts External/job002_abinitio/run_data.star \
  --in_3dref External/job002_abinitio/run_class001.mrc \
  --o External/job003_refine/ --mode refine --sym auto \
  --resolutions 20,10,5,0 --angle_step 3.0 --shift_step 1.5 \
  --paired_cone 1 --defocus_polish 1 --defocus_method paired \
  --solvent_mask auto --oversample 1.5 --postprocess --devices auto
# 或直接使用 `--mode blind` 一键串联 Stage 0 -> Ab-Initio -> Global -> Refine -> PostProcess（详见 RELION_BRIDGE_ZH.md）。
```

```python
import torch
from triton_cryoem import (
    AbInitioConfig, InVRAMAccumulator, accumulate_whitened_soft_mstep_batch,
    build_bcc_so3_cone_grid, build_shift_stencil, detect_symmetry_from_c1,
    fourier_coordinates, reconstruct_whitened_wiener, run_ab_initio_reconstruction,
    select_posterior_topk, triton_estep_local_cone, triton_refine_defocus_1d,
)
from triton_cryoem.relion_bridge import compact_disk

# --- 第一步：零先验 Ab-Initio（64^3 -> 128^3）与对称性检测 ---
cfg = AbInitioConfig(
    box_size=128, stage_box_sizes=(64, 128), iterations=60,
    batch_size=64, n_global_rotations=1024, symmetry="C1", device="cuda",
)
coords_128 = fourier_coordinates(128)
# 传入内存张量 `images=[N, K]` 或流式加载器 `particle_loader(indices, active_coords)`
ab_res = run_ab_initio_reconstruction(images_128, coords_128, ctf_128, config=cfg)

# 可选：由一对中心对齐的 C1 半图（V_halfA, V_halfB）自动探测候选点群
sym_report = detect_symmetry_from_c1(V_halfA, V_halfB)
print("候选点群:", sym_report["proposed_groups"])

# --- 第二、三步：局部锥 Refine3D + 一维 CtfRefine + 常驻显存 FP64 M-step ---
D, D0 = 360, 360
device = "cuda"
flat, kx, ky = compact_disk(D0, radius=D0 // 2 - 2, device=device)
w_k = torch.where((kx == 0) & (ky == 0), 0.0, 2.0).to(device=device, dtype=torch.float32)
inv_nu_k = torch.ones_like(w_k)

q_cone, log_prior_rot = build_bcc_so3_cone_grid(step_deg=0.32, cone_radius_deg=0.64, device=device)
shift_off = build_shift_stencil(half_width=1, step_px=0.5, device=device)
delta_df_A = torch.linspace(-400.0, 400.0, 17, device=device, dtype=torch.float32)

acc = InVRAMAccumulator(D, device=device, mode="fp64")
# 在半集批循环中传入 y_compact [N_b, K], r_base [N_b, 3, 3], s_base [N_b, 2], ctf [N_b, 9]
d_scores = triton_estep_local_cone(
    V_ref, y_compact, r_base, s_base, ctf, q_cone, shift_off, kx, ky, w_k, d0=D0,
)
post = select_posterior_topk(d_scores, log_prior_rot, mass_target=0.999, max_rot_keep=8)
r_map = torch.bmm(r_base, q_cone[post["best_j"]]).contiguous()
s_map = (s_base + shift_off[post["best_q"]]).contiguous()

df_scores = triton_refine_defocus_1d(
    V_ref, y_compact, r_map, s_map, ctf, delta_df_A, kx, ky, w_k, d0=D0,
)
ctf_polished = ctf.clone()
ctf_polished[:, :2] += delta_df_A[df_scores.argmin(dim=1), None]

accumulate_whitened_soft_mstep_batch(
    acc, y_compact, r_base, s_base, ctf_polished, q_cone, shift_off, post, kx, ky, inv_nu_k, d0=D0,
)
V_fourier, V_real = reconstruct_whitened_wiener(acc, max_shell_r=D // 2 - 2)
```

---

## 3. 工作流配方 2 —— 小分子量 `C1` 蛋白（`< 100 kDa`，如 `35–80 kDa` 激酶与单体）

**典型样品：** `39.8 kDa` PKA（`PDB 1ATP`）、`50–90 kDa` 无对称性单体蛋白、柔性亚复合物。

### 为何粗角度网格会在小蛋白上失效
低于 `~100 kDa` 时，低频（`> 15 Å`）投影仅呈现近似球/椭球包络，单颗粒低信噪比使得 `6°–15°` 粗网格极易陷在伪极小值中。要靠二级结构（`2.5–4 Å`）锁定正确方向，全局搜索需覆盖 **`V = 4,096–16,384` 个视角方向 × `A = 256` 个面内角**（约 `105 万–419 万` 个候选姿态）。若在 `D = 256` 上直接物化笛卡尔切片 `[N, M, D, H]`，显存将膨胀至 **`153.6–307.2 GB`** 而无法运行。

### 第一步：高密度全局 / 半全局 E-step（`PolarRingScorer` + `score_online_lse`）
- **显存压缩机理：** `PolarRingScorer`（`polar_ring_fft.py`）通过一维傅里叶谐波合成将面内角 $\alpha \in SO(2)$ 从 $S^2$ 视角库中因子分解出来，同时严格将 `0..2L` 像散 CTF 能量谐波与 `0..L` 奇偶交叉谐波分离存储；在 GPU 上自动启用对偶 Brick-CSR + WMMA 模板构建器（`polar_template_builder.py`）。在 `V = 16,384, A = 256`（`D = 256, 2.51 Å`，`39.8 kDa` PKA）下，常驻 `FP16` 谐波模板库仅占 **`0.914 GB`**（较 `153.6–307.2 GB` 笛卡尔切片缩小 **`168×–336×`**）。
- **实测速度与精度：** 在 8 点规模扫描（至 `N = 1,000, V = 16,384, Q = 3`）上，纯预处理打分达 **`52.32 ns / (颗粒 · 方向)`**（`14.68 GPose·ptcl/s`），较同等精度的 `hipBLASLt` 笛卡尔 `A = 128 FP16` GEMM（`1,377.32 ns`，`SNR = 0.05` 下中位姿态误差 `1.437°` vs `1.390°`）**渐近提速 `26.3×`**。
- **跨轮次摊销开销：** 跨参考体更新时先调用 `prepared = scorer.prepare_observations(...)`（或 `particle_rings = scorer.resample_particles(...)`）并传入 `score_online_lse(None, prepared_observations=prepared)`，即可避免重复做二维极坐标重采样与颗粒 FFT 打包。
- **平移搜索策略选择：**
  - *初始平移先验范围大（`Q` 较大）：* 构造 `PolarTranslationFTK(grid.coords.reshape(-1, 2), shifts_cand, box_size=D, tolerance=1e-6, weights=grid.quadrature_weights.flatten())`（带严格谱误差界的 Bessel–SVD 低秩平移压缩），并调用 `scorer.score(particles, ctf_params, translation_ftk=ftk)`。
  - *中心化后 / 中等平移栅格：* 直接将 `shifts=shifts_cand` 传入 `score_online_lse(..., topk=16)`，通过流式 Flash-Decoding WMMA 分块完成 `(Q × V × A)` 精确 LSE 与 `Top-16` 归并，全程零四维分数张量。

### 第二步：软加权 M-step 反投影（`triton_mstep_backproject_v2`）
将 `summary.top_indices`（编码规则 `flat_id = ((q * V) + v) * A + alpha`）解码为旋转矩阵 `R_top`（`scorer.rotations[v_idx, a_idx]`）和平移 `S_top`（`shifts_cand[q_idx]`），连同 `summary.topk_weights`（`[N, 16]` 归一化权重）直接送入 `triton_mstep_backproject_v2` + `wiener_reconstruct_3d`。

### 第三步：落入 `< 3°` 盆地后切换至局部锥 + `CtfRefine`
一旦 `PolarRingScorer` 将多数颗粒收敛到 `< 3°` 盆地内（`V = 16,384` 时典型中位精度约 `1.4°–2.0°`），继续做全局 $S^2 \times SO(2)$ 搜索不再划算：直接切换为配方 1 第三步的逐颗粒 `triton_estep_local_cone`（`0.32°` BCC 锥）+ `triton_refine_defocus_1d`（`CtfRefine`）+ `InVRAMAccumulator`。

### 最小可运行 Python 调用示例（`PolarRingGrid` + `PolarRingScorer` + `score_online_lse` + `triton_mstep_backproject_v2`）

```python
import torch
from triton_cryoem import (
    PolarRingGrid,
    PolarRingScorer,
    triton_mstep_backproject_v2,
    wiener_reconstruct_3d,
)

device = "cuda"
D, N, V, topk = 256, 256, 4096, 16
r_cut = 50  # 例如 D=256 盒内的 ~2.5 A 截断半径（须满足 < D/2）

# 1. 构造极坐标高斯-勒让德积分网格（若目标为 A=256 个面内角，显式指定 bandlimit=63, n_phi=256）
grid = PolarRingGrid(box_size=D, bandlimit=63, n_phi=256, radius=r_cut, device=device)
base_rotations = grid.fibonacci_frames(V)  # [V, 3, 3] 视角基底

# 2. 通过 GPU 对偶 Brick-CSR + WMMA 构建常驻 FP16 谐波模板库
scorer = PolarRingScorer(
    V_ref,                 # [D, D, D//2+1] complex64
    base_rotations,
    grid=grid,
    oversample=2,
    interpolation="cubic",
    matrix_dtype=torch.float16,
)

# 3. 直接平移流式 Flash-Decoding LSE 与 Top-16（不分配 [N, Q, V, A] 张量）
shifts_cand = torch.tensor([[0.0, 0.0], [-1.5, 0.0], [1.5, 0.0]], device=device)  # [Q, 2]
prepared = scorer.prepare_observations(particles, ctf_params, shifts=shifts_cand)
summary = scorer.score_online_lse(
    None,
    prepared_observations=prepared,
    topk=topk,
    temperature=1.0,
)

# 4. 解码 PoseShardSummary 扁平索引：((q * V) + v) * A + alpha -> 送入 Top-16 软加权 M-step
A = grid.n_phi
q_idx = torch.div(summary.top_indices, V * A, rounding_mode="floor")
rem = summary.top_indices % (V * A)
v_idx = torch.div(rem, A, rounding_mode="floor")
a_idx = rem % A

R_top = scorer.rotations[v_idx, a_idx].reshape(-1, 3, 3).contiguous()         # [N*topk, 3, 3]
S_top = shifts_cand[q_idx].reshape(-1, 2).contiguous()                        # [N*topk, 2]
w_top = summary.topk_weights.to(torch.float32).reshape(-1).contiguous()       # [N*topk]

G_num, G_den = triton_mstep_backproject_v2(
    particles.repeat_interleave(topk, dim=0).contiguous(),
    R_top,
    ctf_params.repeat_interleave(topk, dim=0).contiguous(),
    particle_weights=w_top,
    fourier_radius_cutoff=r_cut,
    shifts=S_top,
    interpolation="linear",
)
vol_real = wiener_reconstruct_3d(G_num, G_den, regularization=1.0)
```

---

## 4. 工作流配方 3 —— 去垢剂胶束 / 纳米盘中的膜蛋白（`~100–180 kDa`）

**典型样品：** A/B 类 GPCR 复合物（如 `NK1R–miniGs/q70`，`~135 kDa`，`EMPIAR-10786`）、嵌入 LMNG/GDN/CHS 胶束或 MSP 纳米盘的离子通道与 ABC 转运蛋白。

### 为何直接对齐会被胶束俘获
在 **`16–50 Å`** 频段内，无序去垢剂胶束或脂质双分子层的散射强度往往数倍于跨膜螺旋结构域；同时脂肪链 / 脂质头基在 **`~4.5 Å`** 处形成显著径向散射环。未经处理的最小二乘打分会把颗粒集体对齐到光滑但略偏心的“空胶束球壳”上，导致跨膜区模糊塌陷。

### 分步算子组合规范（E-step 扣除，M-step 保持原始频谱）
1. **生产级 GPU/CPU 环形胶束扣除与盲测诊断（`triton_cryoem.micelle`、`triton-cryoem-relion --micelle auto|on`）：**
   - 调用 `diagnose_micelle_spectrum(obs, fov)` 盲测 `16–50 Å` 胶束包络峰（`P(35 Å) / P(8 Å) >= 2.5`）及 `~4.5 Å` 脂质环功率。
   - 构造 `AnnularMicelleDeflator(V_ref, kx, ky, w_k, d0=D0, fov=D0 * apix, band_A=(16.0, 50.0))`（`v0.2.3` 已升级至核心包 `triton_cryoem.micelle`；FP64 CPU 参考实现保留在 `triton_cryoem.math_tools.build_annular_nuisance_projector`）。它在 `16–50 Å` 选定频环上免 SVD 构造 Friedel 实数 Rank-5 正交基（偶阶 `{1, u²-v², 2uv}` + 奇阶 `{i u, i v}`），精确扣除胶束干扰能量并完整保留 `< 16 Å` 跨膜螺旋与侧链自由度。
2. **仅在 E-step 姿态打分阶段启用扣除与半集独立掩膜：**
   - 将局部锥基础残差传入 `deflator.deflate_scores(d_scores, y_compact, r_base, s_base, ctf, q_cone, shift_off)`（在多流 `DevicePool` 中自动启用零 BLAS 的 `concurrent=True` 路径），配合每半集独立的径向噪声白化权重 `1.0 / nu_h(r)`。
   - 轮间使用 `triton_cryoem.postprocess.build_half_solvent_mask`、`compute_gold_standard_wiener_filter` 与 `apply_mask_and_wiener`（或 CLI `--micelle auto --solvent_mask auto --postprocess`）对两半图分别施加独立溶剂掩膜与一维 Wiener 滤波。
3. **最终 M-step 必须基于未修改的原始颗粒频谱重建：**
   - 将 E-step 对齐得到的最优姿态/权重与**未做胶束扣除的原始颗粒频谱 `y_raw`** 送入 `accumulate_whitened_soft_mstep_batch` / `triton_mstep_backproject_v2` + `wiener_reconstruct_3d`，最后执行 Chen (2013) `postprocess_half_maps`。切勿将扣除胶束后的频谱反投影回三维体，否则会损失 `16–50 Å` 区间的真实跨膜螺旋密度。
   - `EMPIAR-10786` 实测（`NK1R–miniGs/q70`，24,000 颗粒）：金标准 $\mathrm{FSC}_{0.143}$ 达 **`3.712 Å`**（蛋白区相关性 `CC = 0.947` 对 `EMD-24572`，大角度扰动搜索下三维 SSNR 提升 `+28.6%`）。

```python
import torch
from triton_cryoem import (
    AnnularMicelleDeflator,
    diagnose_micelle_spectrum,
    triton_estep_local_cone_rescorable,
    triton_mstep_backproject_v2,
    wiener_reconstruct_3d,
)

# --- 第一、二步（仅用于 E-step）：盲测诊断 + Friedel 实数 Rank-5 环形胶束扣除 ---
diag = diagnose_micelle_spectrum(particles_raw_gpu, fov=D0 * apix)
deflator = AnnularMicelleDeflator(
    V_ref, kx, ky, w_k, d0=D0, fov=D0 * apix, band_A=(16.0, 50.0)
)
d_scores, _ = triton_estep_local_cone_rescorable(
    V_ref, y_compact, r_base, s_base, ctf_params_gpu,
    q_cone, shift_off, kx, ky, w_k, d0=D0, paired_shifts=True,
)
if diag["micelle_detected"]:
    d_scores = deflator.deflate_scores(
        d_scores, y_compact, r_base, s_base, ctf_params_gpu, q_cone, shift_off
    )
# 基于 d_scores 选取 R_best、S_best（或 Top-K 软后验权重）。

# --- 第三步（M-step）：严格使用未修改的原始颗粒频谱进行三维反投影 ---
G_num, G_den = triton_mstep_backproject_v2(
    particles_raw_gpu,  # [N, D, D//2+1] 未经胶束扣除的原始 complex64 频谱
    R_best,
    ctf_params_gpu,
    shifts=S_best,
    interpolation="linear",
)
membrane_map = wiener_reconstruct_3d(G_num, G_den, regularization=1.0)
```

---

## 5. 工作流配方 4 —— 病毒衣壳与高欠焦宽提取框（`D = 512³–1024³`）

**典型样品：** 二十面体 / 正八面体病毒衣壳（`400–800 Å`）、高欠焦（`2–3 Å` CTF 干涉条纹径向外扩 `> 120–240 Å`）大框单颗粒重构。

### 为何常规方案爆显存以及 `TritonCryoEM` 的运行策略
未融合四维切片张量 `[N, M, D, H]` 在 `512³`（`N = 1024, M = 64`）即需 `64.2 GiB`，在 `1024³`（`N = 128, M = 64`）更需 **`256.5 GiB`** （超过 3 张 80 GB H100）。彻底消除四维切片缓冲后，**单张 16 GB 消费级显卡即可直跑 `512³–1024³`**：

1. **E-step（`triton_estep_pose_search_v2` / `triton_estep_local_cone`）：** 峰值显存仅 **`1.11 GiB`（`512³`, `N=1024`）** 与 **`5.31 GiB`（`1024³`, `N=128`）**。
2. **M-step（`triton_mstep_backproject_v2`）：** 峰值显存仅 **`1.49 GiB`（`512³`）** 与 **`7.54 GiB`（`1024³`）**。
   - *累加器显存注意事项：* `InVRAMAccumulator`（无论是 `fp64` 还是 `twosum_fp32`，每个半空间体素均占 `24 字节`）在 16 GB 卡上可轻松覆盖 `512³–720³`（约 `1.5–4.2 GiB`）；而在 `1024³` 下单累加器即占 `12.03 GiB`（与 `7.54 GiB` M-step 工作内存叠加会超过 16 GB），此时建议按批回传宿主内存累加 FP64、使用 `DevicePool` 多卡分担，或在 `24–32 GB` 显卡上常驻显存累加。
3. **点群对称性折叠（`triton_cryoem.symmetry`）：**
   - 病毒衣壳（`I`/`I1`/`I2`，`|G| = 60`）用 `build_uniform_so3_grid(n, symmetry="I")` 生成不对称单元视角库（**候选角度直接缩减 60 倍**），再用 `symmetrize_volume_fourier(..., r_cut=D // 2 - 2)` 对称化三维体。
   - 若为正八面体群（`O`，`|G| = 24`）或立方四面体群（`T_cubic`，`|G| = 12`），直接调用 `symmetrize_halfspace_cubic_exact` 完成无插值精确折叠。
4. **用 `1.5×` 超采样替代 `2.0×`（`pad=2`）：**
   在 2,947 张 `EMPIAR-10028` 实测对比（`360³ → 540³` vs. `720³`）中，**`1.5×` 超采样 + `sinc²` 实空间网格校正**（`triton-cryoem-relion --oversample 1.5` 或 `unfiltered_real_map`）已与 `2.0× pad=2` 达到完全一致的外缘球壳保真度（`OuterCC = 0.4131`，对齐 `EMD-2660` 为 `4.481 Å` vs. `4.482 Å`），同时节省 **`2.37×` 三维体素显存**（半体 `602.9 MiB` vs. `1.39 GiB`；M-step 峰值 `1.71 GiB` vs. `3.55 GiB`）。

---

## 6. 底层算子选型阈值与多卡并行速查表

### 6.1 E-step 姿态搜索算子切换阈值

| 算子 | 姿态结构与中心约定 | 显存开销特征 | 适用场景与选型条件 |
|---|---|---|---|
| **`triton_estep_local_cone_rescorable` / `triton_estep_local_cone`**（`refinement_v2.py` + `_refinement_kernels.py`） | 逐颗粒独立中心 `R_base [N, 3, 3]` × 共享局部锥 `Q_cone [M_rot, 3, 3]` × 配对对称 `shift_Offsets_d0` | `0` 四维缓冲；片上寄存器 `[M_shift, BLOCK_K]`（`paired_shifts=True` 减半三角计算） | **所有 `Refine3D` 局部精修默认首选**（`< 12°` 局部锥收敛至 `0.32°`）、跨 CTF 复算，以及 `run_ab_initio_reconstruction` 的二阶段局部细搜。 |
| **`triton_estep_pose_search_v2`**（`kernels.py` / `_kernels_impl.py` + `_kernels_v2.py`） | 共享旋转库 `rotations [M, 3, 3]`（先提取 `[M, 2, K]` 切片，再与 `[N, 3, K]` 特征分块收缩） | $O(NK + MK)$ （`D=320, N=1024, M=64` 仅 `486 MiB`） | **中等规模共享姿态库（`M ≤ 256–512`）**、非圆环结构的任意离散旋转（如粗阶段分块遍历或 `512³–1024³` 大提取框）。 |
| **`score_shared_rotations_fp16_gemm`**（`polar_ring_fft.py` + `_polar_extras.py`） | 较大规模共享任意旋转库 `rotations [J, 3, 3]`（无完整 $SO(2)$ 圆环纤维结构） | 缩放 `FP16` `[N*Q, 2K] @ [2K, J]` + 误差区间 FP32 重打分 | **较大规模任意共享旋转库**（`J ≫ 512`）且基于稀疏/自定义频点集 `coords` 打分、不采用 $S^2 \times SO(2)$ 圆环分解时（`method="fp16_gemm"`，或经 `search_pose_bank` 使用 `cached_v2` / `wmma_v2`）。 |
| **`PolarRingScorer.score_online_lse`**（`polar_ring_fft.py` + `_polar_kernels.py` + `_polar_row_topk.py`） | 全局 / 半全局 $S^2 \times SO(2)$ 极坐标圆环库（`V` 个方向 × `A` 个面内角） | `V = 16,384, A = 256` 全库 `FP16` 仅占 **`0.914 GB`** | **所有结构化全局或大范围 $SO(3)$ 搜索**（`V · A ≥ 10⁴`，如 `< 100 kDa` 小蛋白、盲搜初模 / `--mode global`）；含精确四象限 rFFT 行极大 Top-16，纯打分较笛卡尔 `FP16` GEMM 渐近快 `26.3×`。 |

### 6.2 M-step 三维反投影算子切换阈值（`V2` CSR Gather vs. `V1` 原子写 Scatter）

- **`triton_mstep_backproject_v2`（无锁 $4^3$ 砖块 CSR Gather —— 全局默认）：**
  - 在 **AMD ROCm（`IS_HIP=True`）上全尺寸绝对最优**（RX 9070 XT 上较 `V1` 原子写快 `10.1×–10.5×`）。
  - 在 **所有厂商 GPU 的 `D ≥ 192` 区间占优**（如旗舰 N 卡在 `D = 320`：`RTX 4090` `12.90 ms` vs. `22.08 ms`；`RTX 5090 cu132` `9.57 ms` vs. `15.12 ms`）。
  - **强制必选条件：** 只要启用了二维平移 `shifts`、颗粒权重 `particle_weights`（`Top-K` 贝叶斯加权）、三次插值 `interpolation="cubic"` 或截断半径 `fourier_radius_cutoff < D // 2 - 1`，均必须走 `V2`。
- **`triton_mstep_backproject_v1`（原子写 Scatter）：**
  - 仅在 **配备大容量 L2 的 NVIDIA 显卡于小盒尺寸（`D ≤ 128`，部分 `32–64 MB` L2 Ada 显卡可延展至 `192–256`）**、且整个三维半空间能完全驻留 L2（`shifts=None, particle_weights=None, interpolation="linear"`、全半径）时具备竞争力。
  - 直接调用统一入口 `triton_mstep_backproject(...)` 会依据内置实测表 `_SCATTER_BOXES`（覆盖 `Tesla T4`、`RTX 4060 Ti`、`RTX 4080`、`RTX 4090`、`RTX 5090`）自动在 `V1` 与 `V2` 间派发。

### 6.3 多卡并行分片模式（`triton_cryoem.distributed`）

根据是否跨节点选择单机免配置 `DevicePool(["cuda:0", "cuda:1"])`（对应 CLI 参数 `--devices auto`）或 `torchrun` 多进程网格 `DistributedContext(dp_size=..., mp_size=...)`，并按同步频率匹配通信模式：

| 业务阶段与并行轴 | 核心算子组合 | 通信量与数值精度特征 | 适用条件 |
|---|---|---|---|
| **Axis 1：按姿态分片 Online-LSE + 主卡集中 M-step** | `distributed_pose_sharded_score_fn`（封装 `PolarRingScorer.score_online_lse`）、`distributed_pose_sharded_estep` 或 `distributed_2d_shared_pose_em_step(..., dp_size=1)` | 仅交换 `O(G · N · B)` KB 的 `PoseShardSummary`（`FP64 + int64`），按结合律 `merge_pose_shard_topk_lse` 归并；**M-step 零多卡通信**。 | `Ab-Initio` 频域 SGD 及超大规模全局 $SO(3)$ 姿态库（`10⁴–5×10⁵+` 姿态），单卡显存或算力不足以容纳全库时。 |
| **Axis 2a：按颗粒分片全轮 Batch-EM** | `distributed_estep_local_cone` + `distributed_refine_defocus_1d` + `distributed_gold_standard_mstep(..., compact_active_sphere=True)` | 各卡将本轮所有颗粒批次在 `InVRAMAccumulator`（`FP64`）内本地累加，**整轮结束仅做一次无损 `FP64` `ActiveFourierSphere` 规约**（即使在 `1 GbE` 网卡下开销仍 `< 1%`），严格隔离 Half-A / Half-B。 | **所有常规 `Refine3D` 默认首选**（整轮遍历期间参考体 $V^{(r)}$ 保持不变）。 |
| **Axis 2b：轮内增量 Subset-EM / `Class3D`** | `PeriodicSphereMStepReducer(box_size, sync_every=4, transport_dtype=torch.float32, error_feedback=True)` | 每 `k` 个小批次将 `ActiveFourierSphere` 打包为 `FP32` 通信，并在本地保留 `FP64` 量化残差实现望远镜守恒补偿（`D=192, R_t=40` 下流量最高压缩 `213.3×`）。 | **仅限**按颗粒分片且每经过几个小批次就需即时更新三维参考体的增量式 Subset-EM 或多类 `Class3D`。 |
