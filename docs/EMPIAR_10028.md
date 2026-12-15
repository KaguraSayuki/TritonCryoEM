# Reconstruct the 80S ribosome from EMPIAR-10028

[中文教程](EMPIAR_10028_ZH.md) · [Project home](../README.md) · [Operator details](V023_ACTIVE_OPERATORS.md)

Start with extracted *Plasmodium falciparum* 80S particles, reconstruct a 3D map on one AMD GPU, and check the resolution from the two half-maps. The final map is `postprocess/final.mrc`. To try the software before downloading any experimental data, run just Step 1.

| Before you start | This example |
|---|---|
| Input | Processed 360 × 360 particle images at 1.34 Å/px, with the benchmark's particle selection, half-set assignments and CTF parameters |
| What “blind” means | No supplied orientations, shifts or 3D reference. The initial volume starts from white noise with C1 symmetry |
| Disk budget | About 51 GiB of stacks, 17.6 GiB of compact spectra and 5 GiB of results. Allow 90 GiB of free space on a local SSD |
| One measured run | RX 9070 XT 16 GB, PyTorch `2.9.1+rocm7.13.0`, peak PyTorch allocation 4.08 GiB, corrected half-map FSC 0.143 at **3.119 Å** |

## 1. Test the setup with four synthetic particles

These commands use Bash on Linux. Start in a Python 3.10+ environment with [ROCm PyTorch and Triton for your GPU](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html). On ROCm, PyTorch also uses `torch.cuda` to access the GPU.

If you already have a checkout, start at the first `export` in the repository root. Run the remaining steps in that same shell. Put `WORK` on a drive with enough space and avoid names such as `emd_2660`, `emd-2660` and `empiar10028_meta`, which the blind run blocks to keep reference data out.

```bash
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
export TQDM_DISABLE=1
export WORK="$HOME/pf80s-10028"
export DATA="$WORK/data" CACHE="$WORK/compact" OUT="$WORK/run-01"
export TRITON_CACHE_DIR="$WORK/triton-cache"
mkdir -p "$DATA" "$TRITON_CACHE_DIR"
git rev-parse HEAD > "$WORK/commit.txt"

python -m pip install "numpy>=1.24" "scipy>=1.10" "mrcfile>=1.5" pillow pytest > "$WORK/install.txt" 2>&1 &&
python -m pip install --no-deps -e . >> "$WORK/install.txt" 2>&1 &&
python - <<'PY'
import torch, triton
assert torch.version.hip and torch.cuda.is_available(), "ROCm device unavailable"
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.hip, triton.__version__)
PY
```

Check that the last command prints your GPU name and HIP version. The two tests below validate the selection and check that packing, splitting and reading back four synthetic images recovers their Fourier coefficients. Both tests run on the CPU.

```bash
python -m pytest -q tests/test_empiar10028_example.py > "$WORK/test.txt" 2>&1
tail -n 8 "$WORK/test.txt"
```

Look for two passing tests (`..` or `2 passed`). If you already have the three-band int16 cache with the same particle order and half-sets as this run, point `CACHE` to it and skip to Step 4.

## 2. Download only the extracted particles

Open [EMPIAR-10028](https://www.ebi.ac.uk/empiar/EMPIAR-10028/) and select [set 3, Processed shiny particles](https://empiar.pdbj.org/en/entry/10028/). Preserve the [Particles directory layout](https://ftp.empiar.pdbj.org/archive/10028/data/Particles/) using the mirror's file selector or rsync. You can skip `Micrographs/`, reference maps and atomic models.

```bash
mkdir -p "$DATA/Particles"
rsync --recursive --times --partial \
  rsync://empiar.pdbj.org/empiar/archive/10028/data/Particles/ \
  "$DATA/Particles/" > "$WORK/download.txt" 2>&1
```

Point `--data` to the **parent** of `Particles/`. Keep the original STAR file in its deposited order. Filtering or sorting it changes the row IDs used below.

```text
$DATA/
└── Particles/
    ├── shiny_2sets.star
    ├── MRC_0601/*.mrcs
    └── MRC_1901/*.mrcs
```

## 3. Build the compact cache in benchmark order

The original STAR file has 105,247 rows. The [selection table](../benchmarks/cryoem/empiar10028_example.tsv) records the 93,396 images actually used, exported from the benchmark's prepared inputs. Each line groups equal CTF parameters and lists the zero-based STAR row IDs in write order for each half in the last two columns.

The slice in a STAR `number@filename` entry is one-based. To check the original row order before packing, compare `sha256sum "$DATA/Particles/shiny_2sets.star"` with the file used here, `ad8895567b94c9c117ca337b4239b180bade64cf65437547e69ff8a28a511a63`. If the checksum differs, verify the file against the archive before continuing.

The [example packer](../benchmarks/cryoem/pack_empiar10028_example.py) checks the row mapping and stack paths, then reverses image contrast, Fourier transforms the images and quantizes three frequency bands. It needs no `poses.pkl` and applies no shifts. Choose a `CACHE` directory that does not yet exist.

```bash
python -m benchmarks.cryoem.pack_empiar10028_example --data "$DATA" --check-only &&
python -m benchmarks.cryoem.pack_empiar10028_example --data "$DATA" --cache "$CACHE" \
  > "$WORK/pack.txt" 2>&1 &&
tail -n 2 "$WORK/pack.txt"
```

Look for `1076 groups, 46705 + 46691 particles` and `Packed 93,396 images`. The first command checks the manifest and paths, while the packing step checks pixel values. After packing, `n_total` in `$CACHE/summary.json` should be `93396`. You can reuse this cache for subsequent runs.

## 4. Prepare the blind inputs and probe the GPU with 32 particles

`--prepare` creates `blind_80s_inputs.pt` and `blind_80s_provenance.json` in a fresh `OUT` directory. Each half keeps only the count, CTF parameters and row IDs. The driver streams spectra from the cache.

`--probe` takes 32 particles from the first half through a single batch of 2D classification, initial model generation, global search and the first local refinement stage.

```bash
python -m benchmarks.cryoem.run_empiar10028_blind --cache "$CACHE" --out "$OUT" --prepare &&
python -m benchmarks.cryoem.run_empiar10028_blind --cache "$CACHE" --out "$OUT" \
  --probe --phase1-q 9 --phase1-max-shell 16 > "$WORK/probe.txt" 2>&1 &&
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
def load(name):
    return json.loads((out / name).read_text(encoding="utf-8"))
p = load("blind_80s_provenance.json")
status = load("probe/progress.json")["status"]
print(p["counts"], p["metadata_whitelist"], status)
assert p["counts"] == [46705, 46691] and status == "complete"
PY
```

Expect `[46705, 46691] ['N', 'CTF', 'row_ids'] complete`. Triton may take time to compile kernels on first use. Continue with the same `OUT` and run `--prepare` only once.

## 5. Run the reconstruction

On a desktop with Tk, you can open the optional live monitor first. Its labels are in Chinese. For a headless run, skip this command and follow `$OUT/progress.json` and `$OUT/preview.png`.

```bash
python -m benchmarks.cryoem.monitor_empiar10028_blind "$OUT" > "$WORK/monitor.txt" 2>&1 &
```

For the full run, drop `--probe` and keep both Phase 1 flags.

```bash
python -m benchmarks.cryoem.run_empiar10028_blind --cache "$CACHE" --out "$OUT" \
  --phase1-q 9 --phase1-max-shell 16 > "$WORK/run-01.txt" 2>&1
```

**Set `--phase1-q 9` explicitly.** A fresh job defaults to Q49. Q9 searches −1, 0 and +1 pixel on each axis of the 128-pixel grid around the center estimated for each particle in Stage 0.

Shell 16 corresponds to 360 × 1.34 / 16 = 30.15 Å. This cutoff applies only to the initial model. Leave out `--stage0-auto-freeze` to keep the fixed 8+2 classification schedule.

| Progress | What happens | Files under `$OUT` |
|---|---|---|
| Stage 0 | Each half fits 32 classes for eight rounds and estimates shifts for two more rounds with frozen templates | `stage0_half1/trajectory.json`, `stage0_half2/trajectory.json` |
| Phase 1 | One pass over the particles in 730 steps produces a low-frequency seed shared by both halves | `phase1_0145.mrc`, `phase1_0315.mrc`, `phase1_0500.mrc`, `phase1_0730.mrc` |
| Phase 2 · Global search | The halves update separately from the seed, with the widest shift search in the first round | `global_1.mrc` through `global_3.mrc` |
| Phase 2 · Local search | The first four local stages move from 128³ to 192³ and 360³ | `local_1.mrc` through `local_4.mrc` |
| Phase 3 · Refinement | Two more stages at 360³, then per-particle defocus refinement and a final local update | `local_5.mrc`, `local_6.mrc`, `polished.mrc` |
| Postprocessing | Freeze both half-maps, estimate a soft mask, correct the FSC and sharpen the map | In `postprocess/` look for `average.mrc`, `mask.mrc`, `final.mrc` and `fsc.json` |

## 6. Check your result

This check verifies completion, the search settings and the absence of supplied poses, shifts and reference maps before printing the resolution and wall time. A fresh run writes `run.json`. The recorded benchmark switched to Q9 after Stage 0, so its active configuration is in `run_q9.json`.

```bash
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
def load(name):
    return json.loads((out / name).read_text(encoding="utf-8"))
progress = load("progress.json")
if progress["status"] != "complete":
    raise SystemExit((progress["status"], progress["detail"]))
cfg = load("run_q9.json" if (out / "run_q9.json").is_file() else "run.json")
result = load("results.json")
assert (cfg["n"], cfg["q9"]["quadrature"], cfg["shared_seed_shell"]) == (93396, 9, 16)
assert not any(cfg[k] for k in ("prior_pose", "prior_translation", "external_reference"))
for key in ("unmasked_fsc0143_A", "chen2013_fsc_true_0143_A", "sharpening_B_A2"):
    print(key, result["final"][key])
print("seconds", result["elapsed"]["postprocess"], "peak GiB", result["peak_gib"])
print(out / "postprocess" / "final.mrc")
PY
```

| Metric | Measured here | How to use it |
|---|---:|---|
| Unmasked half-map FSC 0.143 | 3.649 Å | Includes solvent noise. Compare with other unmasked results |
| Phase-randomization-corrected half-map FSC 0.143 | **3.119 Å** | The 3.12 Å quoted on the project page. See `fsc_true` in `postprocess/fsc.json` for the full curve |
| Fitted sharpening B factor | −119.4 Å² | Compare `average.mrc` and `final.mrc` to inspect detail and noise after sharpening |
| Wall time | 2,873.5 s, about 47 min 53 s | From launch through postprocessing, including a 139 s handoff in the recorded run. Excludes download, packing, the separate probe and model comparison |

Start with `phase1_seed.mrc` to locate the two ribosomal subunits. Compare `local_4.mrc` with `postprocess/final.mrc` to inspect the rRNA helices. The final half-maps are `polished_half1.mrc` and `polished_half2.mrc`. Early FSC values may be `null` when there is no threshold crossing.

This run converged to the opposite hand from [EMD-2660](https://www.ebi.ac.uk/emdb/EMD-2660), the map associated with [Wong et al.](https://doi.org/10.7554/eLife.03080). For an external comparison, test both hands and fit a rigid transform **after** reconstruction, retaining the original output. Hardware, kernel caching and floating-point reduction order can affect timing and numerical results.

## Pause, resume and troubleshoot

- **Pause** by creating an empty `STOP` file in the run directory from a second terminal. Wait for `status` in `progress.json` to become `paused` and for the process to exit. Move `STOP` out of the directory, then run the resume command below in the original terminal.
- **Packing or preparation failed** — check the end of `$WORK/pack.txt`, STAR order and missing stacks. Use a new cache directory after interrupted packing. For another run with a complete cache, change `OUT` and start at Step 4.
- **GPU probe or reconstruction failed** — inspect `$OUT/probe/failure.txt` or `$OUT/failure.txt`. If ROCm is unavailable, check the Python environment in Step 1.
- **Resume** uses saved checkpoints. Keep the original cache path, inputs, driver and settings. Elapsed time includes the pause.

```bash
python -m benchmarks.cryoem.run_empiar10028_blind --cache "$CACHE" --out "$OUT" \
  --resume >> "$WORK/run-01.txt" 2>&1
```
