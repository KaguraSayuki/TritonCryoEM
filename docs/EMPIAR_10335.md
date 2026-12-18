# Recover the 4 px shifts in EMPIAR-10335 streptavidin

[中文教程](EMPIAR_10335_ZH.md) · [Project home](../README.md) · [80S tutorial](EMPIAR_10028.md) · [Operator details](V023_ACTIVE_OPERATORS.md)

Reproduce Figure 2 starting from 11,402 extracted streptavidin particles. Add a translation of 3.5–4.5 pixels in a random direction to each particle, estimate its pose, reconstruct the density and check the resolution.

**Scope of the experiment**

Preparation uses the deposited STAR origins to center the particles before adding synthetic translations. Phases 1–3 fit the perturbed images without the deposited poses, injected shifts or atomic model. This experiment skips Stage 0 and measures recovery after controlled perturbation of centered particles.

| Before you start | Reference setup |
|---|---|
| GPU | AMD RX 9070 XT, 16 GB, `gfx1201`. The Phase 2 WMMA kernels used here require this architecture |
| Data | [EMPIAR-10335](https://www.ebi.ac.uk/empiar/EMPIAR-10335/), [set 2, Polished particle stacks](https://empiar.pdbj.org/en/entry/10335/), from [Han et al.](https://doi.org/10.1073/pnas.1919114117) |
| Disk | About 753 MB to download. Allow 8 GiB for the stacks, centered and perturbed copies, checkpoints and compiler cache |
| Main output | `phase3/postprocess/j3_native_masked.mrc`, 128³, 1.072 Å/px. The recorded run reached **2.639 Å** at corrected half-map FSC 0.143 |

## 1. Choose an environment

Run the commands from the repository root. If you already have a checkout, skip the clone and directory change. Choose a new workspace and keep its absolute path stable so later stages can verify the origin of their inputs.

### Native Windows ROCm · PowerShell

The measured run used Python 3.12.16, [AMD PyTorch 2.9.1 + ROCm 7.13.0](https://repo.amd.com/rocm/whl-multi-arch/torch/) and [triton-windows 3.9.0.post30](https://pypi.org/project/triton-windows/3.9.0.post30/). Start with the AMD driver and uv installed. The launcher looks for the TCC compiler bundled with Triton when `CC` is unset.

```powershell
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
$env:TQDM_DISABLE = "1"
$WORK = "D:\em10335"
uv venv --python 3.12 .venv-10335
$PY = ".\.venv-10335\Scripts\python.exe"
uv pip install --python $PY --index https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1201]==2.9.1+rocm7.13.0"
uv pip install --python $PY --default-index https://pypi.org/simple/ "triton-windows==3.9.0.post30"
uv pip install --python $PY -r benchmarks/cryoem/repro10335/requirements.txt
uv pip install --python $PY --no-deps -e .
& $PY -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_properties(0).gcnArchName)"
```

### Linux · Bash

Start with Python 3.12 and [matching ROCm PyTorch and Triton builds](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html). These commands preserve those packages. The full run has not been timed separately on Linux.

```bash
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
export TQDM_DISABLE=1
export WORK="$HOME/em10335"
python -m pip install -r benchmarks/cryoem/repro10335/requirements.txt
python -m pip install --no-deps -e .
python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_properties(0).gcnArchName)"
```

The device check should print `gfx1201`. Later stage examples use Bash. In PowerShell replace `python` with `& $PY` and use assignments such as `$SOURCE = "D:\10335\data"`.

## 2. Try a small test first

These CPU tests use synthetic particles and mock files. They check the shift sign, random seeds, D2 decision, stage handoffs, FSC correction and handling of missing crossings. No particle download is required.

```bash
python -m pytest -q tests/test_pf10335_inputs.py tests/test_repro10335.py tests/test_repro10335_p1.py tests/test_repro10335_p2.py
```

## 3. Run the entire experiment

Choose either the Windows or Linux commands below. The first line prints the plan, and the second downloads and verifies the data before running `prepare → p1 → p2 → p3 → post`. For existing local stacks or manual control over the stages, skip to Step 4.

**PowerShell**

```powershell
& $PY -m benchmarks.cryoem.repro10335 --data $WORK --download --plan
& $PY -m benchmarks.cryoem.repro10335 --data $WORK --download
```

**Bash**

```bash
python -m benchmarks.cryoem.repro10335 --data "$WORK" --download --plan
python -m benchmarks.cryoem.repro10335 --data "$WORK" --download
```

Each stage runs in its own process. See `prepare.txt`, `p1.txt`, `p2.txt`, `p3.txt` and `post.txt` in the workspace for progress or errors. After a successful run, skip to Step 5.

## 4. Use local stacks and run one stage at a time

Preserve the original EMPIAR layout. Point `--source` to the `data/` directory containing the STAR file. To reuse an earlier download, choose a fresh workspace and pass the previous workspace's `source/` as `--source`.

```text
data/
├── run_data.star
└── Polish/job043/Micrographs/
    ├── stack_..._shiny.mrcs
    └── ...
```

The [input script](../benchmarks/cryoem/pf10335_inputs.py) verifies one STAR file and 405 stacks against the [SHA-256 manifest](../benchmarks/cryoem/pf10335_sha256.txt). With the local files in place, look for `Verified 11,402 particles in 405 stacks`.

```bash
SOURCE="/path/to/10335/data"
python -m benchmarks.cryoem.pf10335_inputs --data "$WORK" --source "$SOURCE" --check-only
python -m benchmarks.cryoem.repro10335 --data "$WORK" --source "$SOURCE" --through prepare
python -m benchmarks.cryoem.repro10335.p1 --data "$WORK" --check-only
```

After preparation, run `python -m benchmarks.cryoem.repro10335 --data "$WORK" --from-step p1` to finish everything or use the commands below. The last command includes postprocessing.

```bash
python -m benchmarks.cryoem.repro10335 --data "$WORK" --from-step p1 --through p1
python -m benchmarks.cryoem.repro10335.p2 --data "$WORK" --check-only
python -m benchmarks.cryoem.repro10335 --data "$WORK" --from-step p2 --through p2
python -m benchmarks.cryoem.repro10335.p3 --data "$WORK" --check-only
python -m benchmarks.cryoem.repro10335 --data "$WORK" --from-step p3
```

| Stage | Reference settings | What to inspect under the workspace |
|---|---|---|
| prepare | Center, then perturb. Each half contains 5,701 particles | `inputs/calibrated/`, `inputs/jittered/`, `inputs/evaluation/manifest.json` |
| Phase 1 | 48 Å coarse centering, Q49, K15, 600 steps. Screen the C1 map for D2 at step 360 and verify it at step 420 | `phase1/screen360.json`, `phase1/verify420.json`, `phase1/phase1_600.mrc` |
| Phase 2 | Inherit a 6 Å seed and each particle's posterior mean shift. Search the D2 fundamental domain for six passes, selecting one of four peaks at the end of pass four | `phase2/seed_symmetry.json`, `phase2/pass6_average.mrc` |
| Phase 3 | Four local EM iterations. The last searches defocus over ±400 Å in 50 Å increments and recomputes the posterior with the updated CTF | `phase3/iter4_half1.mrc`, `phase3/iter4_half2.mrc` |
| post | Hold the Phase 2 soft mask fixed, calculate half-map FSC and measure shift residuals separately | `phase3/postprocess/summary.json` |

Phases 1 and 2 apply a 32–42 px soft mask only in the E-step. Phase 2 combines a 95% narrow shift prior (σ = 2 px, centered on the Phase 1 estimate) with a 5% broad prior (σ = 10 px, centered at zero). It does not inherit Phase 1 rotations.

### Optional Phase 1 on one GPU with a CPU optimizer

After preparation, the portable command takes the directory with the four input arrays and a new output directory. Install the matching [Intel XPU](INTEL_XPU.md), CUDA or [Apple Metal](APPLE_SILICON.md) environment and the packages in `benchmarks/cryoem/repro10335/requirements.txt`. Run from the checkout.

```bash
python -m benchmarks.cryoem.repro10335.p1.run_portable \
    "$WORK/inputs/jittered" "$WORK/p1_xpu" --device xpu --seed 10335061 --deterministic --stop 480
python -m benchmarks.cryoem.repro10335.p1.run_portable \
    "$WORK/inputs/jittered" "$WORK/p1_xpu" --device xpu --seed 10335061 --deterministic --resume
```

For a continuous run, omit `--stop 480` and run the first command once. For a different GPU use a fresh output directory, select `--device cuda` or `--device mps` and omit `--deterministic`. The original `p1.run_metal` command and its checkpoints work with the MPS path.

The portable runner keeps the Q49 grid, 15 orientation samples, conditional adjoint and D2 gates. XPU and CUDA use FP32 polar matrix operands. The CUDA reduction includes the high-low cross terms in angular synthesis. Metal uses the existing specialized kernels. The optimizer, priors and symmetry decisions run on the CPU. Check `summary.json`, `trajectory.json`, the per-band validation files and the snapshots at steps 360, 480 and 600. These are standalone Phase 1 results. Use the original ROCm workflow for the complete three-phase experiment.

Resume with the same input path and contents, device, seed and algorithm setting. The optional XPU flag asks PyTorch to use deterministic algorithms and raise on unsupported operations. It can cost time. The default reductions can give different results even with restored RNG state. Device-specific random streams, custom kernels and library versions limit reproducibility across environments.

### Optional two-start diagnostic for a D2 target

After preparation, run the Phase 1 module directly to try two initializations.
The ordinary three-phase command continues to use one start.

```bash
python -m benchmarks.cryoem.repro10335.p1 --data "$WORK" --pilot-seed 10335061
```

The two seeds are 10335061 and 10335161. Each fit pauses after update 480.
The comparison uses each C1 map's weakest twofold-axis correlation through
shell 18. If either fit already switched to D2 at 420, both scores use the
C1 snapshots from 360 through shell 16. An exact tie selects the first seed.
The selector windows and recenters the stored maps in double precision on
the CPU to reduce sensitivity to FFT rounding during the axis search.
Only pilot ranking breaks ties within the axis search tolerance (1e-12)
in the fixed order of trial rotations.
The symmetry screen and independent frequency-band check still determine
whether to impose D2.

`phase1_pilots/10335061/selection.json` records both scores, the common
step and the winning subdirectory before the selected fit runs to 600.
This costs 1,080 updates and holds two optimizer states during the second
pilot. The regular `phase1/` output and the Phase 2 input path stay unchanged.
The ranking score is specific to targets with a prior D2 hypothesis.
Use separate half maps and external validation to assess the final result.

### How the 4 px perturbation is generated

Keep the original STAR row order and use `(-OriginY, -OriginX)` as the centering shift. After removing DC and the Nyquist axes, apply a positive phase ramp to center the images and a negative ramp to inject the shifts. Converting the 1.08 Å/px STAR calibration to 1.072 Å/px preserves CTF phase.

With NumPy `default_rng(103350404)`, draw all radii `r ~ U(3.5, 4.5)` first and then all directions `θ ~ U(−π, π)`. The stored offsets are `(dy, dx) = (r sin θ, r cos θ)`, with mean magnitude 3.999 px and RMS 4.009 px. The half-set split and Phase 1 use seeds `1033502` and `10335061`, respectively.

## 5. Inspect the maps and resolution

```bash
python -m json.tool "$WORK/phase3/postprocess/summary.json"
```

| Field in `corrected_fsc0143_A` | Recorded value | Map under `phase3/postprocess/` |
|---|---:|---|
| `phase2` | 2.699 Å | `j3_phase2_fixed_masked.mrc` |
| `native` | **2.639 Å** | `j3_native_masked.mrc`, the native map used in Figure 2 |
| `padded` | 2.649 Å | `j3_phase3_fixed_masked.mrc`, reconstructed at 192³ and cropped to 128³ |

`phase3/final.mrc` is the unfiltered average from the oversampled branch. Use the maps in the table to compare both branches under the same mask. In `shift_errors.local_4`, the measured median error was about 0.29 px, the 90th percentile was 2.72 px and 798 particles exceeded 4 px.

`j3_fsc.json` contains the full curves for eight phase randomizations. For `j3_robust.json`, the script averages 128 randomized curves over shells 43–58 with seed `355002`, then corrects the FSC and interpolates the crossing. A crossing outside the interval gives `null`, and `native_MC95_A` captures only Monte Carlo error from phase randomization.

The Phase 1, 2 and 3 timers reported 108.5, 242.9 and 97.2 seconds, totaling about **7 min 29 s**. Download, preparation, separate postprocessing and model validation are timed separately. A cold compiler cache, library versions and reduction order can affect timing and results.

## 6. Optional rigid-body check against 6J6K

Only after reconstruction and FSC analysis do you need the [6J6K](https://www.rcsb.org/structure/6J6K) tetramer with chains A–D. A separate process checks both hands and fits the model as a rigid body, preserving the input map. Use the Bash or PowerShell commands below.

```bash
curl -fL https://files.rcsb.org/download/6J6K.pdb -o "$WORK/6J6K.pdb"
python -m benchmarks.cryoem.repro10335.model --data "$WORK" --pdb "$WORK/6J6K.pdb"
```

```powershell
Invoke-WebRequest -Uri "https://files.rcsb.org/download/6J6K.pdb" -OutFile "$WORK\6J6K.pdb"
& $PY -m benchmarks.cryoem.repro10335.model --data $WORK --pdb "$WORK\6J6K.pdb"
```

In `phase3/postprocess/model/fit.json`, the measured map–model FSC 0.5 was **2.930 Å** and CC_mask was **0.807**. This check rasterizes the atoms with Gaussian smoothing (σ = 1 Å) and uses a binary mask at 5% of the simulated density maximum. Report this metric separately from the half-map FSC.

## Troubleshooting

- **Checksum mismatch** — verify the original archive files and preserve their bytes. The downloader reuses verified files and refuses to overwrite a mismatched one.
- **D2 verification fails** — the driver may retry at step 480 after step 420. If D2 still fails, Phase 2 stops. Inspect `phase1/verify480.json` and `phase1/live.png`.
- **Run interrupted** — start at the first incomplete stage. Keep the completed outputs, move the incomplete stage directory aside, then repeat that stage with `--from-step`. Only load trusted local checkpoints that you generated.
