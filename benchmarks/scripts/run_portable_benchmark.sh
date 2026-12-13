#!/usr/bin/env bash
set -euo pipefail

# Portable 1-click benchmark runner for Stage 2 4-GPU 16GB Matrix:
#   Usage: bash benchmarks/run_portable_benchmark.sh [GPU_TAG]
#   Example tags: gfx1201 | T4 | RTX4070TiSUPER | RTX5070Ti

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

GPU_TAG="${1:-auto}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ "${GPU_TAG}" = "auto" ]; then
    GPU_TAG="$("${PYTHON_BIN}" - <<'PY'
import torch
p = torch.cuda.get_device_properties(0)
if torch.version.hip is not None:
    print(str(getattr(p, "gcnArchName", "rocm")).split(":")[0])
else:
    n = p.name.upper()
    if "T4" in n:
        print("T4")
    elif "4070" in n:
        print("RTX4070TiSUPER")
    elif "5070" in n:
        print("RTX5070Ti")
    else:
        print(f"sm_{p.major}{p.minor}")
PY
)"
fi

echo "[PortableBench] Target GPU_TAG=${GPU_TAG}"
"${PYTHON_BIN}" benchmarks/scripts/probe_gpu_telemetry.py --gpu-tag "${GPU_TAG}"
"${PYTHON_BIN}" 01_probe_roofline.py
cp -f hardware_probe.json "hardware_probe_${GPU_TAG}.json"

# On CUDA hosts, automatically build CUDA torch-projectors==0.13.1 if missing
IS_CUDA="$("${PYTHON_BIN}" -c 'import torch; print(int(torch.version.hip is None and torch.cuda.is_available()))')"
if [ "${IS_CUDA}" = "1" ]; then
    "${PYTHON_BIN}" -c 'import torch, torch_projectors; torch_projectors.project_3d_to_2d_forw(torch.zeros((1,8,8,5),dtype=torch.complex64,device="cuda"), torch.eye(3,device="cuda").view(1,1,3,3))' >/dev/null 2>&1 || {
        SM_ARCH="$("${PYTHON_BIN}" -c 'import torch; p=torch.cuda.get_device_properties(0); print(f"{p.major}.{p.minor}")')"
        "${PYTHON_BIN}" -m pip install -q pybind11 ninja setuptools wheel
        TORCH_PROJECTORS_BUILD_BACKEND=cuda TORCH_CUDA_ARCH_LIST="${SM_ARCH}" \
            "${PYTHON_BIN}" -m pip install --no-build-isolation --no-binary torch-projectors --no-deps --force-reinstall torch-projectors==0.13.1
    }
fi

"${PYTHON_BIN}" cryo_bench_harness.py --gpu-tag "${GPU_TAG}" --boxes 64 128 192 256 320 --require-triton
"${PYTHON_BIN}" benchmarks/plotting/summarize_4gpu_matrix.py
