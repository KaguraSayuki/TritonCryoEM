# Intel Arc B580 operator checks

The XPU path runs the existing Triton Fourier projection, E-step and
backprojection kernels with tensors on an Intel GPU. It also enables the
fused periodic 2-D and 3-D interpolation kernels used by the polar scorer.
The ROCm-specific reconstruction drivers and WMMA kernels still have their
original hardware requirements.

For complex64 XPU tensors, `triton_cryoem.autograd.project_3d_to_2d`
and `triton_cryoem.autograd.backproject_2d_to_3d` use the same Triton
kernels for the forward pass and the adjoint. When you request
`acc_dtype=torch.float64`, backprojection uses the PyTorch reference
on the XPU and requires device support for FP64. Keeping rotation geometry
and interpolation weights in FP32 prevents changes in accumulation
precision from selecting different cells within the same implementation.
Backends may still differ at a cell boundary if one fuses a multiply-add
and the other rounds the products separately. Only the scatter sums use
FP64 accumulation.

The reference path reduces the Fourier phase modulo a full turn before
the FP32 cast, as the Triton projector does. FP64 shift inputs are centered
in `[-D/2, D/2)` before narrowing so that small offsets near a full box
survive the cast. Learnable shifts keep the derivative of the
original, continuous phase across box boundaries. CPU-resident CTF parameters
and particle weights are moved to the input device, and their gradients
return to the original tensors.

## Run from a source checkout on Linux

Use a fresh Python environment with an Intel compute runtime that exposes
the GPU through Level Zero and OpenCL. This run used Ubuntu 24.04, Python
3.12, Intel Compute Runtime 26.44.40734.11, PyTorch 2.16.0+xpu and
Triton XPU 3.9.1. PyTorch's XPU wheel supplies `triton-xpu` under the
`triton` import name. Keep it in a separate environment from the CUDA
distribution of Triton. The commands below use the checkout directly
because the package metadata still requests the CUDA/ROCm distribution.

```bash
python -m pip install torch==2.16.0+xpu --index-url https://download.pytorch.org/whl/xpu
python -m pip install numpy scipy pytest mrcfile pillow
python -c "import torch, triton; assert torch.xpu.is_available(); print(torch.xpu.get_device_name(), torch.__version__, triton.__version__)"
python -m pytest -q tests/test_cryoem_operators.py tests/test_xpu_operators.py tests/test_autograd_periodicity.py tests/test_portable_p1.py
for d in 64 128 192 256 320; do
    python benchmarks/scripts/benchmark_dispatch.py --device xpu --box "$d" \
        --particles 1024 --poses 64 --repetitions 12
done
```

The script defaults to CUDA. XPU uses its own device events for the same
three warmups and twelve timed calls per path. The reported upper median
is the seventh sorted duration. First-call compilation is reported separately.
The locked benchmark harness is unchanged.

The [portable Phase 1 command](EMPIAR_10335.md#optional-phase-1-on-one-gpu-with-a-cpu-optimizer)
runs Q49 on the B580 with a CPU optimizer. Its timing includes host work
and differs from the operator measurements below.

## Dispatch results

Timings are milliseconds per call on one B580 with 12 GB. Each row uses
the same synthetic data and predicted poses across the five paths.
The table gives the ascending sweep. The descending sweep selected the
same faster implementation at every size.

| D | E direct | E split | M V1 scatter | M V2 gather | Public M | Public M in reverse sweep |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.6326 | 0.8794 | 1.3821 | 4.6470 | 1.3876 | 1.3805 |
| 128 | 1.9021 | 2.9491 | 5.0397 | 8.3525 | 5.0412 | 5.0357 |
| 192 | 4.2331 | 6.7417 | 12.5953 | 16.2052 | 13.1136 | 13.1264 |
| 256 | 9.6113 | 12.8717 | 48.8721 | 27.4377 | 27.4468 | 27.4375 |
| 320 | 12.0219 | 18.8885 | 107.3595 | 43.1812 | 43.1760 | 43.1957 |

Both E-step paths recovered 1,024 of 1,024 poses at each size in both
sweeps. The largest relative L2 discrepancy across split vs direct scores
and V1/default vs V2 backprojections was below 5.8e-7. These comparisons
check agreement between GPU implementations. The tests also compare against
independent CPU projection, E-step and weighted M-step references at D=16,
32 and 64 and exercise shifted cubic interpolation, the Hermitian seams,
and a two-tile Q49 conditional draw with a shared stream of uniforms.

The direct E-step is the XPU default. The automatic V1 M-step is restricted
to `Intel(R) Arc(TM) B580 Graphics`, N=1024, D in {64, 128, 192}, linear
full-radius interpolation with CTF, no shifts and no particle weights.
Other XPU inputs use V2. The CUDA SM threshold and RTX 5090 calibration
cache apply only on their original targets.
