#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

echo "========================================================================"
echo " TritonCryoEM v0.1.0 — Google Colab Tesla T4 Cross-Vendor Bridge"
echo "========================================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[1/4] Recording NVIDIA GPU telemetry & power limit (nvidia-smi -q)..."
    nvidia-smi
    nvidia-smi -q > nvidia_smi_q_T4.txt
fi

echo "[2/4] Running hardware Roofline probe (8 MiB L2 vs 512 MiB DRAM copy + GEMM)..."
python3 01_probe_roofline.py
cp -f hardware_probe.json hardware_probe_T4.json
cp -f HARDWARE_FACTS.md HARDWARE_FACTS_T4.md

echo "[3/4] Ensuring CUDA-enabled warpem/torch-projectors==0.13.1 is built for target SM..."
NEED_TP_BUILD=0
python3 - <<'PY' || NEED_TP_BUILD=1
import torch
import torch_projectors
vol = torch.zeros((1, 8, 8, 5), dtype=torch.complex64, device="cuda")
rot = torch.eye(3, dtype=torch.float32, device="cuda").view(1, 1, 3, 3)
out = torch_projectors.project_3d_to_2d_forw(vol, rot)
torch.cuda.synchronize()
print("[OK] CUDA torch_projectors verified:", tuple(out.shape), out.device)
PY

if [ "${NEED_TP_BUILD}" -ne 0 ]; then
    SM_ARCH="$(python3 -c 'import torch; p=torch.cuda.get_device_properties(0); print(f"{p.major}.{p.minor}")')"
    echo "Building warpem/torch-projectors==0.13.1 from source with CUDA backend for SM ${SM_ARCH}..."
    python3 -m pip install -q pybind11 ninja setuptools wheel
    TORCH_PROJECTORS_BUILD_BACKEND=cuda TORCH_CUDA_ARCH_LIST="${SM_ARCH}" \
        python3 -m pip install --no-build-isolation --no-binary torch-projectors --no-deps --force-reinstall torch-projectors==0.13.1
    python3 - <<'PY'
import torch, torch_projectors
vol = torch.zeros((1, 8, 8, 5), dtype=torch.complex64, device="cuda")
rot = torch.eye(3, dtype=torch.float32, device="cuda").view(1, 1, 3, 3)
out = torch_projectors.project_3d_to_2d_forw(vol, rot)
torch.cuda.synchronize()
print("[OK] Freshly compiled CUDA torch_projectors verified:", tuple(out.shape), out.device)
PY
fi

echo "[4/4] Running SHA-256 locked cryo_bench_harness.py across 5-box phase transition (D=64..320)..."
python3 cryo_bench_harness.py --gpu-tag T4 --boxes 64 128 192 256 320 --require-triton

echo "========================================================================"
echo " [SUCCESS] Exported benchmark_results_T4.json & hardware_probe_T4.json"
echo "========================================================================"
