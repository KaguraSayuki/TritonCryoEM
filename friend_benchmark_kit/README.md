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

To package a self-contained `.zip` into `dist/TritonCryoEM_Friend_Bench_v0.2.1.zip` (git-ignored):

```bash
python friend_benchmark_kit/build_standalone_zip.py
```

---

## 中文说明（免改系统环境一键跑分）

- **Windows**：双击 [`Run_Benchmark_Windows.bat`](Run_Benchmark_Windows.bat)（若本机已有 GPU 版 PyTorch + Triton 则零下载直接开跑；否则在当前文件夹内创建隔离 `.bench_venv`，不污染系统原有环境）。
- **Linux / WSL2**：执行 `bash friend_benchmark_kit/run_friend_benchmark.sh`。
- 跑完后自动打开 `results_out/` 目录并生成约 40 KB 的 `回传结果包_<显卡>_<时间>.zip` 与对比战报，直接拖入 GitHub [显卡跑分提交表单](../../issues/new?template=gpu_benchmark_submission.yml) 即可点亮天梯榜。
