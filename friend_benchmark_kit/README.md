# 1-Click Community GPU Benchmark Kit / 显卡一键测速工具

Runs the 5-box (`D = 64..320`) Cryo-EM E-M operator benchmark and Roofline cache/DRAM bandwidth probe in ~3 minutes without modifying global Python environments. Canonical harness and kernel files (`SPEC.md`, `01_probe_roofline.py`, `cryo_bench_harness.py`, `triton_cryoem_kernels.py`) are loaded directly from the repository root (`..`) with zero file duplication.

## Quick Run (from Git clone)

- **Windows:** Double-click [`Run_Benchmark_Windows.bat`](Run_Benchmark_Windows.bat) (reuses an existing CUDA/ROCm PyTorch + Triton environment if found, or creates a local `.bench_venv`).
- **Linux / WSL2:**
  ```bash
  bash friend_benchmark_kit/run_friend_benchmark.sh
  ```

Outputs are written to `friend_benchmark_kit/results_out/` (~40 KB `.zip` bundle + Markdown summary report), ready to attach to a [GPU Benchmark Submission Issue](../../issues/new?template=gpu_benchmark_submission.yml).

## Building a Standalone `.zip` for Friends without Git

To package a self-contained `.zip` into `dist/TritonCryoEM_Friend_Bench_v0.2.3.zip` (git-ignored):

```bash
python friend_benchmark_kit/build_standalone_zip.py
```

---

## 中文说明（免改系统环境一键跑分）

- **Windows**：双击 [`Run_Benchmark_Windows.bat`](Run_Benchmark_Windows.bat)（若本机已有 GPU 版 PyTorch + Triton 则零下载直接开跑；否则在当前文件夹内创建隔离 `.bench_venv`，不污染系统原有环境）。
- **Linux / WSL2**：执行 `bash friend_benchmark_kit/run_friend_benchmark.sh`。
- 跑完后自动打开 `results_out/` 目录并生成约 40 KB 的 `回传结果包_<显卡>_<时间>.zip` 与对比战报，直接拖入 GitHub [显卡跑分提交表单](../../issues/new?template=gpu_benchmark_submission.yml) 即可点亮天梯榜。

## Optional hard E/M autotuning · 在目标 GPU 上自动选方案

Use an environment with the matching GPU build of PyTorch and Triton. On macOS use MPS with `torch.mps.compile_shader`. For XPU use an Intel-compatible Triton environment. The existing Windows and shell launchers still run the standard benchmark. Run these commands separately from the directory containing `tune_hard_em.py`, including after extracting the ZIP.

```bash
python tune_hard_em.py --preview cuda --guarded --units 170 --lanes 32 --cache-mib 96 --shape 320 1024 64
python tune_hard_em.py --shape 192 1024 64 --compare-mstep --out calibration.json
python tune_hard_em.py --shape 192 1024 64 --require-hit --out replay.json
python tune_hard_em.py --shape 192 1024 64 --guarded --out guarded.json
```

- **Preview** requires only Python 3.10+. The numbers in the example describe a hypothetical device. Preview lists candidates without predicting speed or saving a winner.
- **Calibration** runs synthetic batches on the local GPU. Add `--device cuda:0` (also for ROCm), `--device xpu:0` or `--device mps` to select a device. Repeat `--shape D N M` as needed. Warm-up and compilation can take tens of seconds per shape. No files are uploaded.
- **Replay** requires a matching cache entry. A new process may still need to initialize its runtime. The two JSON reports include first-call costs and separate steady-state timings on altered inputs. For the public E operator followed by V1 or V2 M, compare `v1_ms` and `v2_ms` with `auto_ms`.
- **Accuracy** uses direct FP32 scores and requires identical winning indices on the calibration batch. The default (`--preserve-scores`) keeps the public E reduction and tunes M. `--guarded` also tunes E on Triton, disables FMA contraction in the residual and retries close rows with the public reduction, including split-K. `--unguarded` allows FMA and reordered reductions. Either optional policy can change winners on new data. Use a matching policy for `--require-hit`.
- **Scope** is linear hard assignment with a shared rotation bank, unit weights, no shifts and the default cutoff. Soft assignments and local search use their existing entry points.

没有实卡时，第一条命令只列出要试的方案。目标机器已有合适的 PyTorch 和 Triton 环境时，第二条会按该机实测选方案，并在改变输入后复测。第三条用于另起进程验证缓存。默认缓存目录为 `~/.cache/triton-cryoem/hard-em`，可用 `--cache-dir` 指定目录，也可以用 `--retune` 强制重测。切换同形状数据的分布时可以用 `--workload` 区分。缓存中只有键和两项配置名，报告由本机保管。现有双击脚本仍按原流程跑常规基准。

```python
from triton_cryoem import AutoHardEM

step = AutoHardEM()
scores, labels, numerator, coverage = step(volume, particles, rotations, ctf_params)
print(step.last_report["source"], step.last_report["plan"])
```

复用同一个 `step` 实例。默认保留公开 E 步的归约方式，只调 M 步。短任务可用 `AutoHardEM(cache_only=True)`，未命中时走原版。无法识别显卡驱动版本时，仅在进程内缓存方案。

在 Triton 后端，`--guarded` 或 `AutoHardEM(preserve_scores=False)` 可同时调优 E 步，关闭残差的融合乘加，并按相对分差复核接近并列的姿态。大型 GPU 也可在公开 E 步采用分块原子归约时进行搜索。`--unguarded` 对应 `AutoHardEM(preserve_scores=False, guard_scores=False)`。两种可选策略均可能改变后续批次的首选姿态。需要逐批对照时可用 `step(..., verify=True)`，代价是额外一次公开计算和设备同步。
