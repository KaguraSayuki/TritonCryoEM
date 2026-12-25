# Per-device tuning for hard assignments

Use `AutoHardEM` when the same GPU repeatedly scores **N particles against one shared bank of M rotations** and backprojects one winning rotation per particle. By default, it keeps the public E reduction, tunes M and returns the entire score table. It leaves calls to the individual operators on their existing dispatch paths.

## Use a representative batch

```python
from triton_cryoem import AutoHardEM

step = AutoHardEM(workload="coarse")
scores, labels, numerator, coverage = step(volume, particles, rotations, ctf_params)
print(step.last_report["source"], step.last_report["plan"])
```

Use contiguous inputs on one GPU. For an even box size D, let H = D/2 + 1. Pass a complex64 volume `[D,D,H]`, complex64 particles `[N,D,H]`, float32 rotations `[M,3,3]` and optional float32 CTF parameters `[N,9]` in the [public convention](../SPEC.md). This path uses linear interpolation, radius D/2 − 1, no shifts and unit weights. Use the separate operators for local pose banks, soft assignments, shifted or weighted data, cubic interpolation or different cutoffs.

The outputs are float32 squared residuals `[N,M]`, int64 indices `[N]`, a complex64 numerator and float32 coverage, both `[D,D,H]`. Keep the instance across iterations. The first call may compile, allocate extra buffers and synchronize to measure alternatives. Warm the shape and input parameter tensors before CUDA graph capture.

## How the search works

1. **Bound the search.** The [planner](../triton_cryoem/_schedule.py) uses shape, backend, available parallelism, subgroup size, thread limits and cache capacity. For a slab of W active frequencies, the packed observations, slices, indices and one score partial occupy roughly `W × (12N + 8M + 4) + 4NM` bytes. Try widths around 80% of the reported cache, aligned to 256 frequencies. Without a cache size try 1024, 2048 and 4096. This estimates a working set. Actual memory traffic depends on reuse and eviction.
2. **Vary the work.** When E tuning is enabled, try full or split frequency reductions and packing one frequency slab at a time. The [grouped Triton M step](../triton_cryoem/_hard_em.py) sorts the **predicted indices**. At each frequency, all particles with the same index share a stencil. Sum `CTF × particle` and `CTF²` separately before scattering once per occupied index. Each trial includes fresh zeros and Hermitian boundary handling. Sparse or highly skewed groups can favor scatter or gather instead. Metal uses native kernel options and group sizes.
3. **Time the complete pass.** Screen E and M separately with the same reference labels for every M trial. Measure up to four combinations of the two fastest eligible variants per stage, including projection, packing, scoring, argmin, indexing or sorting, and backprojection. Compare the leading challenger with the public pair again in eight alternating pairs. Accept it only with a median paired speedup of at least 1.03× and at least six wins. Otherwise keep the public pair.
4. **Reuse the result.** The plan key includes device properties, available driver and runtime identifiers, implementation digest, shape, CTF presence, score policy, partial-buffer limit and workload tag. Cache files contain the key and two allowlisted names. No input arrays or executable code are stored. The default path is `$XDG_CACHE_HOME/triton-cryoem/hard-em`, usually under `~/.cache`. Pass `cache_dir=...` to override it. When PyTorch lacks a driver version on Windows, the cache key uses installed display-driver versions for the GPU vendor. If no driver identity is available, plans stay in memory and `last_report["cache_disabled"]` explains why.

The default `max_partial_bytes=64 << 20` bounds additional score partials. Input arrays, reference outputs, packed features and existing operators' own scratch space are separate. A low memory estimate or recoverable resource failure can leave the public pair in place. Check `step.last_report` for the selected plan, timing samples when calibrated and reasons for skipped variants.

Use `AutoHardEM(cache_only=True)` for short runs, with the public pair on a miss. Pass `retune=True` to a call to repeat selection. Change `workload` or retune if a new batch has very different pose occupancy at the same shape. The hot path does not inspect the distribution or pause to retime.

## Numerical policy

Calibration requires the same top-1 index in **every** row as the public E step, nonnegative scores and coverage, and relative L2 errors below `1e-5` for scores, numerator and coverage. All candidates use direct FP32 residuals. Different reductions and fused operations can change the last bits. A small global error can still change an argmin.

| Policy | Python | CLI | E step |
|---|---|---|---|
| Preserve (default) | `AutoHardEM()` | default or `--preserve-scores` | Keep the public reduction and tune M. |
| Guarded | `AutoHardEM(preserve_scores=False)` | `--guarded` | Tune Triton E without FMA contraction and retry ambiguous rows. Metal retains public E. |
| Fast | `AutoHardEM(preserve_scores=False, guard_scores=False)` | `--unguarded` | Allow FMA and reordered reductions, including near ties. |

Preserving E keeps the public arithmetic. Atomic additions in that operator can themselves vary in order. The other policies can change the winning index on new inputs, even after a successful calibration. In particular, fusing `CTF × slice − particle` can change a small residual enough to reverse the two best poses without triggering a gap check.

Guarded mode retries a row if the two lowest scores differ by at most `2e-5 × minimum score`, or if any score is negative or nonfinite. The relative threshold includes exact ties at zero and scales with signal intensity. It is a heuristic. Each retry uses the public reduction for the shape, including split-K atomic reduction on larger GPUs. A cold retry with no warmed public reduction returns the complete public table for that call.

Use `step(..., verify=True)` to check a selected challenger against a fresh public pass on the current batch. A failed check returns the public result and retires the cached choice. Verification synchronizes and cannot run during CUDA graph capture.

## Reproduce on another device

The [standalone kit](../friend_benchmark_kit/README.md) includes `tune_hard_em.py`. From a source checkout, use Python 3.10+ for preview. The following hardware properties are illustrative. Preview enumerates candidates without timing or saving a plan.

```bash
python friend_benchmark_kit/tune_hard_em.py --preview cuda --guarded --units 170 --lanes 32 --cache-mib 96 --shape 320 1024 64
```

With the appropriate GPU build of PyTorch and matching Triton (native MPS on macOS), calibrate on the target and repeat in a new process. Use `--device cuda` for CUDA or ROCm, `--device xpu` for Intel and `--device mps` on macOS. Synthetic data uses the [closed-loop harness](../cryo_bench_harness.py). The CLI has an empty workload tag by default. Set `--workload coarse` to share the key with the example above if the synthetic batch is representative.

```bash
python friend_benchmark_kit/tune_hard_em.py --shape 192 1024 64 --compare-mstep --out tune.json
python friend_benchmark_kit/tune_hard_em.py --shape 192 1024 64 --compare-mstep --require-hit --out replay.json
```

Check `report.public_reduction` for `direct`, `split-atomic` or `metal`. On a large CUDA or HIP GPU, `--guarded` can explore E candidates even when the public reduction is `split-atomic`. Compare `report.e_candidates` with the successful timings in `report.e_ms` and the rejection reasons in `report.skipped` on a calibration run. Repeat the same policy with `--require-hit` to check reuse.

The CLI separates `first_call_ms` from steady-state medians on perturbed particles and a reversed bank. `timings` includes two rounds of 12 calls after three warmups, round drift and peak allocation where supported. A disk hit can still incur runtime and kernel initialization. These times cover one hard E → argmin → M pass. They exclude dataset generation, correctness checks and downstream reconstruction.

For a [near-tie stress test](../benchmarks/scripts/check_hard_em_autotune.py), run the default shape once with each policy using the same cache directory. The script perturbs the rotation bank in 0.001° increments, checks the top-1 indices, and uses a temporary copy when testing plan retirement.

```bash
python friend_benchmark_kit/tune_hard_em.py --cache-dir /tmp/pose-plans
python friend_benchmark_kit/tune_hard_em.py --cache-dir /tmp/pose-plans --guarded
python friend_benchmark_kit/tune_hard_em.py --cache-dir /tmp/pose-plans --unguarded
python -m benchmarks.scripts.check_hard_em_autotune --device cuda --cache-dir /tmp/pose-plans --out stress.json
```
