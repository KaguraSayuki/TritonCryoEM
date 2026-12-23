# Apple Silicon on macOS

The Darwin backend uses Metal compute shaders and PyTorch MPS on a single
Apple GPU. The wheel includes the shader sources. The same public Fourier
entry points remain available through `triton_cryoem` and the legacy
`triton_cryoem_kernels` module.

## Install and check the GPU

From an arm64 Python environment in a source checkout, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' pillow
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -c 'import torch; assert torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"); print(torch.backends.mps.get_name())'
python -m pytest -q tests/test_metal_operators.py tests/test_metal_backend.py \
    tests/test_metal_proposals.py tests/test_metal_polar.py
```

The tested system used macOS 27.4, Python 3.12.13, PyTorch 2.15.0 and an
M2 Pro with 19 GPU cores and 32 GB of unified memory. The first call compiles
the shaders. Darwin installations omit the Triton dependency.

## Fourier operators

```python
import torch
from triton_cryoem import metal

d = 32
g = torch.Generator().manual_seed(42)
volume = torch.fft.rfftn(torch.randn(d, d, d, generator=g), norm="ortho")
volume = volume.contiguous().to("mps")
rotations = torch.eye(3, device="mps").unsqueeze(0)
particles = metal.project(volume, rotations)
scores = metal.estep_pose_search(volume, particles, rotations)
best = rotations[scores.argmin(1)].contiguous()
numerator, denominator = metal.mstep_backproject(particles, best)
assert scores.shape == (1, 1)
assert numerator.shape == denominator.shape == volume.shape
```

Use contiguous complex64 half spectra and float32 rotations, CTF parameters
and shifts. Shifts are in detector pixels in row, column order. The projection
and backprojection pair supports linear and cubic interpolation. The E-step
tiles particles and rotations and splits long reductions. The M-step can
group identical rotations, gather into volume bricks or scatter directly.
Grouping repeated orientations is useful on a finite pose bank. Use the
distinct-rotation column below for a workload without that reuse.

For gradients, use `triton_cryoem.autograd.project_3d_to_2d` and
`triton_cryoem.autograd.backproject_2d_to_3d` with complex64 MPS tensors.
Both wrappers use the Metal operators above. Learnable shifts keep the phase
in the PyTorch graph. Only the linear shift contributes to its derivative.
Both wrappers reject explicit FP64 accumulation on MPS before launching the
operator. Use CPU tensors for FP64.

At the edge of the Fourier disk, Metal clamps each rotated coordinate to
the grid bounds before indexing. Rounding can place a coordinate just
outside the grid in the unclamped CPU reference. For example, at D=212,
rotating (63, 84) with first row (0.6, 0.8, 0) gives `qx = 105 + 2^-17`
in CPU FP32. Metal uses 105 in both projection and backprojection.

For the RELION bridge, use `--device mps`. The bridge also selects MPS
automatically on a supported Mac. Small synthetic STAR jobs cover Class2D,
ab initio search, global and local refinement, defocus, micelle correction
and the blind workflow. The bridge accepts one MPS device. Its FP64
reductions, posterior decisions and double-precision accumulators run on
the CPU explicitly. Compensated FP32 accumulation is available on MPS.
The ROCm WMMA kernels and CUDA graph capture remain platform-specific.

## Reproduce the operator benchmark

```bash
python benchmarks/scripts/benchmark_metal.py --boxes 64 128 192 256 320 \
    --particles 1024 --poses 64 --warmup 3 --repeat 12 --output metal.json
```

The input is the locked harness's chiral phantom at SNR 0.2. Each cell is
the upper median of twelve synchronized wall times in milliseconds after
three warmups. The last column times the E-step, argmin, rotation lookup
and M-step together in one interval. Device event timings on other platforms
have different synchronization boundaries.

| D | Projection | E | M, assigned poses | M, distinct rotations | E through M |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.2833 | 1.7932 | 2.4947 | 2.5941 | 4.2070 |
| 128 | 0.3499 | 3.6362 | 4.7513 | 5.7078 | 7.3913 |
| 192 | 0.4632 | 7.4315 | 7.2293 | 9.9223 | 13.9577 |
| 256 | 0.6777 | 15.3417 | 11.4873 | 19.2374 | 26.7982 |
| 320 | 1.1593 | 29.1285 | 17.2446 | 45.2093 | 46.2801 |

Each size recovered 1,024 of 1,024 discrete poses. Across all five sizes,
the relative L2 errors against PyTorch MPS stayed below 1.1e-6 for projection,
scores and both backprojection outputs on both rotation distributions.
Independent CPU and adjoint checks are in the tests above.

## EMPIAR-10335 Phase 1

Use a prepared 128-pixel input directory containing `spectra.npy`,
`ctf.npy`, `math_v3/noise_regression.npy` and
`math_v3/signal_prior_regression.npy`. For the synthetic 4 px perturbation
use the jittered stack from the [preparation workflow](EMPIAR_10335.md).
Run from the checkout with a fresh output directory.

```bash
python -m benchmarks.cryoem.repro10335.p1.run_metal \
    "$WORK/inputs/jittered" "$WORK/phase1_metal" --seed 10335061 --stop 480
python -m benchmarks.cryoem.repro10335.p1.run_metal \
    "$WORK/inputs/jittered" "$WORK/phase1_metal" --seed 10335061 --resume
```

Omit `--stop` to run all 600 updates in one call. The runner keeps the
7 by 7 adaptive quadrature, conditional translation posterior, Gumbel
top-15 draw, Horvitz–Thompson weights and D2 checks. Metal handles the polar
gathers, marginal scores and compact projections. The 3-D optimizer,
symmetry decisions and high-precision weight calculation run on the CPU.
The MPS random stream and FP32 contractions differ from the ROCm execution.
Use common uniforms when checking sampler arithmetic across devices.

The output includes the 360, 480 and 600 snapshots, trajectory, per-band
gradient checks and a summary. `resume.pt` stores both random streams and
optimizer state until completion. Reuse the same input and seed when
resuming. The command covers Phase 1 only. The original three-phase
reproduction command still requires the hardware listed in the linked guide.
