# Zero-Prior Reconstruction of a Class A GPCR Complex from EMPIAR-10786

[中文文档](EMPIAR_10786_ZH.md) · [Project Home](../README.md) · [Active Operators](V023_ACTIVE_OPERATORS.md)

This tutorial walks through reconstructing a Class A GPCR membrane-protein complex (`SP6-11–NK1R–miniGs/q70–Gβγ–Nb35` solubilized in an `LMNG/GDN/CHS` detergent micelle) on a single AMD GPU from the public EMPIAR-10786 particle stack without any prior poses, shifts, or external 3D reference map, producing `postprocess/final.mrc` and gold-standard half-map FSC diagnostics. To verify your setup first without downloading experimental data, run only Step 1.

| Before you start | Conditions in this benchmark |
|---|---|
| Starting point | 59,926 deposited, pre-selected particles (320 × 320 px, 0.835 Å/px; ~135 kDa protein + ~50 kDa micelle). Only acquisition CTF parameters are kept, with deterministic even/odd gold-standard half-set splitting |
| Blind scope | No deposited angles, shifts, or 3D reference are passed in. Initial model is built from white noise in `C1`; only experimental sample-buffer metadata noting detergent micelle presence is passed via `--micelle on` (or `--micelle auto` from the blind 2D spectral ratio) |
| Pipeline boundary | Single-class ($K=1$) reconstruction from a pre-curated unaligned stack; **excludes** raw-micrograph picking, motion correction, multi-class `Class3D` curation, and multi-body / focused domain refinement |
| Disk budget | HTTP `Range` streaming packs directly from EBI without storing the ~24.5 GB raw `.mrcs`; compact int16 cache ~9.1 GiB, outputs ~3 GiB; reserve ~15 GiB on a local SSD |
| Reference run | Single RX 9070 XT 16 GB, native Windows ROCm (Python 3.12, PyTorch `2.9.1+rocm7.13.0`), **3.77 GiB** peak allocated VRAM, **2,072.9 s (34 min 33 s)** pure compute wall-clock (35 min 01 s including 28.1 s Phase 1→2 hand-over), locked final half-map $\mathrm{FSC}_{\mathrm{true},0.143}$ = **3.584 Å** (unmasked **4.163 Å**) |

## 1. Verify the Environment and Blind Isolation with Synthetic Data

Commands below are written for Linux + Bash (on native Windows ROCm, set `PYTHONUTF8=0` and `TQDM_DISABLE=1`). Install ROCm PyTorch and Triton in Python 3.10+, then run the CPU unit tests:

```bash
git clone https://github.com/M1yahanya-Yu/TritonCryoEM.git
cd TritonCryoEM
export TQDM_DISABLE=1
export WORK="$HOME/gpcr-10786"
export CACHE="$WORK/compact" OUT="$WORK/run-01"
mkdir -p "$WORK"

python -m pip install "numpy>=1.24" "scipy>=1.10" "mrcfile>=1.5" pillow pytest
python -m pip install --no-deps -e .
python -m pytest -q tests/test_empiar10786_blind.py
```

`tests/test_empiar10786_blind.py` runs purely on CPU and checks the Morton frequency bands, 4-particle quantization round-trip, strict metadata-whitelist rejection of pose keys, blind 2D micelle spectrum diagnostics, and per-half independent solvent masking + 1D gold-standard Wiener filtering. Expect `4 passed`.

## 2. Stream-Pack the Compact Cache (No 24.5 GB Raw Stack on Disk)

The [streaming packer](../benchmarks/cryoem/pack_empiar10786_compact.py) reads only `_rlnImageName` slice indices and CTF acquisition columns from the STAR file (never `_rlnAngle*` or `_rlnOrigin*`), fetches `SP6-11-NK1R-miniGsq70_final_stack.mrcs` from EBI in HTTP `Range` chunks, zeros 38 corrupt/non-finite slices cleanly, computes `rfft2(fftshift(-image))`, and writes a 3-band int16 compact cache (~9.1 GiB) with chunk-level resume (`pack_checkpoint.json`) and optional `--proxy`:

```bash
# Append --proxy http://127.0.0.1:7897 if your network requires an HTTP proxy
python -m benchmarks.cryoem.pack_empiar10786_compact \
  --cache "$CACHE" --workers 24 > "$WORK/pack.log" 2>&1
tail -n 5 "$WORK/pack.log"
```

Confirm `$CACHE/summary.json` reports `n_total = 59926` (`29963 + 29963`). The compact cache is reusable across subsequent runs.

## 3. Sanitize Inputs and Run a 32-Particle GPU Probe

`--prepare` writes `blind_gpcr_inputs.pt` and `blind_gpcr_provenance.json` containing only the whitelisted keys `['N', 'CTF', 'row_ids']`. `--probe` runs 32 particles from Half 1 through Stage 0 → Phase 1 → Phase 2 → Phase 3 `local_1` (including GPU Rank-5 annular micelle deflation $\Pi_n$ and `WideDeposit` FP64 accuracy checks):

```bash
python -m benchmarks.cryoem.run_empiar10786_blind \
  --cache "$CACHE" --out "$OUT" --prepare &&
python -m benchmarks.cryoem.run_empiar10786_blind \
  --cache "$CACHE" --out "$OUT" --probe --micelle on > "$WORK/probe.log" 2>&1 &&
tail -n 5 "$WORK/probe.log"
```

Expect `[GPCR-Probe] PASS (Stage0 -> Phase1 -> Phase2 -> Local1, 32 particles)`. The driver installs a `sys.addaudithook` (`guard()`) that raises `PermissionError` on any attempt to read `.star`, `emd_24572`, `7rmi`, or external reference paths.

## 4. Run the Full Zero-Prior Blind Pipeline

Drop `--probe` and enable `--micelle on` (or `--micelle auto`, which triggers automatically when Stage 0's blind 2D radial power ratio $P(35\text{ Å})/P(8\text{ Å}) \ge 2.5$; measured `5.08` on EMPIAR-10786):

```bash
python -m benchmarks.cryoem.run_empiar10786_blind \
  --cache "$CACHE" --out "$OUT" \
  --micelle on --phase1-q 9 --phase1-max-shell 20 > "$WORK/run.log" 2>&1
```

| Stage | Operation | Key outputs |
|---|---|---|
| Stage 0 | Independent per-half 32-class reference-free 2D classification and centring (`8 update + 2 frozen`, 29.7 → 11.1 Å) plus blind micelle spectral diagnostic | `stage0_half1/centering.pt`, `stage0_half2/centering.pt` |
| Phase 1 | Shared `C1` white-noise 128³ initial model (`Q9`, shell cutoff 20 = 13.4 Å) | `phase1_seed.pt`, `phase1_seed.mrc` |
| Phase 2 | Independent per-half global Polar-Ring search (`1024 → 2048 → 4096 → 8192` views, `16.7 → 6.07 Å`, `r_recon > r_align` + per-half independent soft solvent masking + gentle 50 Å high-pass) | `global_1.mrc` to `global_4.mrc` |
| Phase 3 | Multi-scale local cone EM (`128³ → 192³ → 320³`, `12.0° → 0.80°`) with GPU Rank-5 annular micelle deflation $\Pi_n$ (16–50 Å), per-half independent soft solvent masks, 1D gold-standard `FSC_true(r)` radial Wiener filtering, dynamic `r_align` ceiling, and final 1D per-particle defocus refinement | `local_1.mrc` to `local_5.mrc`, `polished.mrc` |
| PostProcess | Lock final `polished_half1/2`, compute unified soft mask + Chen 2013 phase-randomized FSC + Guinier sharpening | `postprocess/final.mrc`, `postprocess/fsc.json`, `results.json` |

## 5. Inspect Results and Reference Timing

Verify the blind flags and inspect final resolution and peak VRAM:

```bash
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
run = json.loads((out / "run.json").read_text(encoding="utf-8"))
res = json.loads((out / "results.json").read_text(encoding="utf-8"))
assert not run["prior_pose"] and not run["prior_translation"] and not run["external_reference"]
print("FSC_true_0.143 (A):", round(res["final"]["chen2013_fsc_true_0143_A"], 3))
print("Unmasked_0.143 (A):", round(res["final"]["unmasked_fsc0143_A"], 3))
print("Guinier B (A^2):", round(res["final"]["sharpening_B_A2"], 2))
print("Peak VRAM (GiB):", res["peak_gib"])
PY
```

Stage breakdown on a single RX 9070 XT 16 GB (with SHA-256-verified hand-over from Stage 0 + Phase 1 to the upgraded Phase 2 → PostProcess run):

- Stage 0 (`2D Class`, half 1 + half 2): `711.3 s` (`34.3%`)
- Phase 1 (`C1` white-noise initial model, `128³`): `146.6 s` (`7.1%`)
- Phase 2 (global Polar-Ring `1024 → 8192`): `256.1 s` (`12.4%`)
- Phase 3 (`local_1..5`, `128³ → 192³ → 320³`, Rank-5 $\Pi_n$): `846.8 s` (`40.8%`)
- Final 1D `CtfRefine` + `polished` + `PostProcess`: `112.1 s` (`5.4%`)
- **Pure compute sum**: `2,072.9 s` (**34 min 33 s**; `2,101.0 s` / 35 min 01 s including 28.1 s hand-over startup), peak allocated VRAM **3.77 GiB**.

Post-hoc read-only external validation (rigid-body fit against `EMD-24572` and `PDB 7RMI`, 7,205 heavy atoms, 0 atoms moved): same chirality as `EMD-24572` (`hand = +1`), masked correlation `CC_mask = 0.848` and cross-FSC `0.5 = 3.56 Å` vs `EMD-24572`; rigid `PDB 7RMI` `CC_mask = 0.624`, map-to-model $\mathrm{FSC}_{0.5} = 4.24\text{ Å}$, median local CC `0.647` across 119 aromatic residues. Under the same post-processing mask, a single-pass Oracle backprojection using the deposited STAR poses reaches `3.401 Å` (`3.999 Å` unmasked).
