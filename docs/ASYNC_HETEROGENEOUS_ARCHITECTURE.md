# Decoupled Heterogeneous Campus/Lab GPU Pool Architecture (`v0.3` Systems Blueprint)

> **Implementation Scope (`v0.2.1` vs `v0.3.0`)**: `TritonCryoEM v0.2.1` ships synchronous 2D `(Particle × Pose)` sharding (`DevicePool` + `DistributedContext`) together with Hermitian-closed active Fourier-sphere packing (`ActiveFourierSphere`) and periodic error-feedback reduction (`PeriodicSphereMStepReducer`) in [`triton_cryoem/distributed.py`](../triton_cryoem/distributed.py), verified across 2- and 4-rank `Gloo` process grids and single-GPU multi-stream tests. Cross-node mixed-vendor dynamic work-stealing leases and host double-buffering described below form the `v0.3.0` systems blueprint.

![Decoupled Heterogeneous GPU Pool Architecture](../figures/v020/fig_async_heterogeneous_pool.png)

## 1. Motivation: University Lab GPU Pools Without NVLink or P2P

Structural biology groups rarely own dedicated InfiniBand or NVLink clusters, yet a typical university lab often has several desktop workstations with mixed discrete GPUs — for example, an RTX 4090 machine, an RX 9070 XT Linux box, and RTX 4060 Ti student PCs connected over a standard `1–2.5 GbE` Ethernet switch.

Pooling those cards requires crossing three practical barriers: `NCCL` and `RCCL` cannot talk across NVIDIA and AMD runtimes; consumer PCIe slots and LAN links lack peer-to-peer (`P2P`) DMA; and different cryo-EM stages have completely different communication patterns. Instead of forcing one heavy asynchronous `all_reduce` protocol onto every stage, we separate the pipeline into **three exact regimes**:

1. **Axis 1 — `Ab-Initio` Global Search (Pose-Sharded SGD)**: Workers score disjoint $S^2$ viewing shards and return `136 KB` `(Top-8, LSE)` summaries (`FP64 + int64`); the coordinator GPU executes M-step backprojection centrally (`~80 ms`, `k = 1`, zero staleness).
2. **Axis 2a — Standard `Refine3D` (Particle-Sharded Full-Pass Batch EM)**: Reference volume $V^{(r)}$ stays fixed across the entire full-dataset pass (`94k–200k` particles). Each worker accumulates all local chunks in `FP64` VRAM (`InVRAMAccumulator`) and performs **one exact `FP64` active-sphere `all_reduce` per pass** (`< 1%` of pass time even on `1 GbE`, zero lossy compression or periodic staleness needed).
3. **Axis 2b — Online Subset-EM / Multi-Class `Class3D` SGD (Particle-Sharded Mid-Pass Updates)**: Only when particle-sharded workers update references every `k` minibatches inside a pass does M-step bandwidth become tight; `PeriodicSphereMStepReducer` (`FP32` active-sphere transport + `FP64` error feedback + double-buffered overlap) handles that regime specifically.

---

## 2. Pool Capability Tuple, Admission Gate, and Hardware Provenance

Let $\mathcal{P} = \{1, \dots, P\}$ denote candidate GPU nodes linked over PCIe and TCP/Ethernet (`Gloo` pinned host-RAM transport). A 2-second startup micro-probe measures each node's tuple:

$$
\mathcal{C}_p = (\mu_p,\; M_p,\; \beta_p,\; \text{isa}_p)
$$

where $\mu_p$ is measured scoring throughput (pose-particles/s), $M_p$ is usable free VRAM, $\beta_p$ is host-link bandwidth, and $\text{isa}_p$ identifies the matrix instruction path (`sm_89` CUDA Tensor Core vs `gfx1201` RDNA 4 `v_wmma_f32_16x16x16_f16`).

### Throughput Admission Gate (`mu_min`)
Low-power integrated GPUs (such as laptop `Radeon 780M` APUs sharing DDR5 RAM) deliver `< 3%` of a discrete desktop card's throughput while paying full 3D template-preparation and lease-scheduling overhead. Node $p$ enters the active pool $\mathcal{P}_{\text{act}}$ only if:

$$
\mu_p \ge \eta_{\text{admit}} \sum_{q \in \mathcal{P}} \mu_q \quad (\eta_{\text{admit}} = 0.05), \qquad T_{\text{prep}, p} \le 0.20 \, T_{\text{step}}
$$

Nodes below threshold are gated off automatically. Under a work-conserving pull lease of granularity $c$ views, excluding low-throughput (`mu_p < mu_min`) devices bounds the final-chunk tail imbalance by $c / \mu_{\min}$ (plus dispatch overhead):

$$
T_{\text{E}} \le \frac{W}{\sum_{p \in \mathcal{P}_{\text{act}}} \mu_p} + \frac{c}{\mu_{\min}}, \qquad B_p \le \left\lfloor \frac{\eta_{\text{mem}} M_p}{m_{\text{tile}}} \right\rfloor
$$

where $m_{\text{tile}}$ is the per-tile VRAM footprint — explaining formally why adding a slow iGPU can worsen step makespan despite adding nominal FLOP/s. Admitted nodes size local tiles to $B_p$, receive initial shards $w_p$ $\propto$ $\mu_p$, and steal fine tail leases when shared lab machines experience background load. Because CUDA Tensor Cores and RDNA 4 WMMA group `FP16` FMAs differently on near-tied `Top-B` poses, every lease logs `(epoch, lease_id, worker_id, isa_p)` for deterministic replay.

---

## 3. Axis 1 (`Ab-Initio`, Pose-Sharded): Centralized M-Step & Pre-Staged Data

In high-resolution *ab-initio* SGD (`HR-HAIR` regime: minibatch $N = 1000$ particles against $V \approx 10^4$ $S^2$ directions and $N_\phi = 256$ in-plane angles), partitioning along the **pose axis** eliminates M-step collectives completely:

1. **Local SSD Particle Pre-Staging (Eliminating `74 MB/batch` Image Traffic)**:
   Pose-sharded workers all inspect the same $N$ minibatch particles. Sending raw `192 × 192` `FP16` images every step would push `~74 MB/batch` to each node. Instead, the dataset (`200k` particles @ `192²` `FP16` ≈ `15 GB`) is copied **once** to each admitted node's local NVMe SSD at job start (or streamed as Fourier-cropped coefficients within radius $R_t$, `~10 MB/batch`, if uncached). Per-step dispatch transmits only `int32` **`particle_ids` (`4 KB` for $N = 1000$)**.
2. **Per-Shard Polar Template Build Included in $T_{\text{E}}$**:
   Upon receiving the updated active sphere $V_{\text{sphere}}^{(t)}$, worker $p$ resamples and packs the polar harmonic template bank **only for its leased $V_p$ ($\approx w_p V$) viewing directions** (parallelizing 3D template preparation across the pool alongside scoring). Total worker E-step time is therefore:

$$
T_{\text{E}, p}(R_t) = T_{\text{prep}}\!\left(V_p, R_t\right) + T_{\text{score}}\!\left(N, V_p, R_t\right)
$$

   Both terms grow with active frequency cutoff $R_t$ and are measured together when computing network overhead.
3. **Pose-Monoid Gather (`136 KB`) & Centralized Coordinator M-Step (`~80 ms`, $\tau = 0$)**:
   Each worker runs `PolarRingScorer.score_online_lse` (`< 0.8 GB` resident harmonic bank even at $V = 1.3 \times 10^4$) and returns $\mathcal{S}_p = (\text{Top-}8, \text{LSE})$ (`16 N B + 8 N = 136 KB` at $N = 1000, B = 8$ in full `FP64 + int64`, or `72 KB` with `FP32 + int32` wire packing). After `(Top-8(union), logaddexp)` reduction, the coordinator already holds all `8,000` weighted slice assignments. On an `RX 9070 XT` or `RTX 4090` (`9.9 ms` per 1,024 slices at $D = 192$), centralized backprojection takes **`~80 ms`** on the coordinator GPU (`k = 1`, zero stale-volume delay $\tau = 0$ during early $SO(3)$ symmetry breaking).
   - *Coordinator-worker overlap note*: Because the coordinator GPU also acts as an E-step worker, peer GPUs wait `~80 ms` during centralized M-step (`< 2%` when $T_{\text{E}} \approx 4\text{–}5\text{ s}$). As fused WMMA kernels shorten $T_{\text{E}}$, peers can overlap that `80 ms` window by pre-loading and Polar-resampling the next minibatch's `1,000` particle rings from local SSD.
   - After Wiener/EMA update, broadcasting `FP32` $V_{\text{sphere}}^{(t+1)}$ (`1.07 MB` at $R_t = 40$, `13.0 MB` at $R_t = 92$) takes `10–118 ms` on `1 GbE`.
4. **Unsplit Consensus Policy**:
   Independent *ab-initio* half-sets from white noise double compute cost and converge to arbitrary global $SO(3)$ rotations or opposite mirror handedness (enantiomorphs). Matching CryoSPARC practice, `Axis 1` uses **100% unsplit particles** in one consensus model; Gold-Standard Half-A / Half-B splitting begins at `Refine3D`.

---

## 4. Axis 2 (`Refine3D`, Particle-Sharded): Batch-EM Exact Pass vs. Online Subset-EM

At `Refine3D`, particles are statically partitioned into disjoint **Gold-Standard Half-A (`half_id=0`)** and **Half-B (`half_id=1`)** shards across workers. Two distinct execution modes apply:

### 4.1 Axis 2a — Standard Full-Pass Batch-EM `Refine3D` (Default, Zero Lossy Compression Needed)
In standard homogeneous `Refine3D` (RELION `auto-refine`, CryoSPARC homogeneous refinement, and `TritonCryoEM` `refinement_v2.py`), the 3D reference $V^{(r)}$ is **fixed throughout a full dataset pass** (`94k–200k` particles, taking `30–180 s` of local-cone E+M compute).
- Every worker accumulates all of its local chunks directly into its in-VRAM `FP64` `(T_local, W_local)` buffer (`InVRAMAccumulator`) with **zero inter-chunk network traffic**.
- Only **once at the end of the pass** do workers sum `(T, W)` within each half-set. Even an uncompressed `85.82 MB` `FP64` half-cube ($D = 192$) takes `~0.78 s` on `1 GbE` (`< 1%–2%` of full-pass time), and lossless Hermitian-closed `FP64` active-sphere packing (`ActiveFourierSphere`, `3.22–18.8 MB` for $R_t = 40\text{–}72$) trims that end-of-pass sync to **`30–170 ms` with exact `FP64` arithmetic** — requiring neither `FP32` quantization, error feedback, nor periodic-`k` staleness.

### 4.2 Axis 2b — Online Subset-EM / Multi-Class `Class3D` SGD (Mid-Pass Reference Updates)
By contrast, online/incremental Subset-EM and multi-class `Class3D` SGD update 3D references **every `k` minibatches inside a pass** (`T_E, chunk ≈ 50 ms` per particle chunk). Syncing a dense `85.82 MB` `FP64` half-cube after a `50 ms` chunk on `1 GbE` (`~1.56 s` ring `all_reduce`) would stall workers by `~3,100%`. For this online regime, [`PeriodicSphereMStepReducer`](../triton_cryoem/distributed.py) combines:

| Online Subset-EM Stage (`D = 192`, per Half-Set `(T, W)`) | Wire Bytes / Sync | Effective Bytes / Chunk | Reduction |
|---|---:|---:|---:|
| Dense Half-Cube `FP64` (`k = 1` every chunk) | `85.82 MB` | `85.82 MB` | `1.0×` |
| Active Half-Sphere (`|k| <= R_t`, `R_t = 72`, `FP64`) | `18.76 MB` | `18.76 MB` | `4.6×` |
| Active Half-Sphere (`|k| <= R_t`, `R_t = 40`, `FP64`) | `3.22 MB` | `3.22 MB` | `26.7×` |
| Active Sphere `R_t = 40` + `FP32` Wire + `FP64` Error-Feedback | `1.61 MB` | `1.61 MB` | `53.3×` |
| Active Sphere `R_t = 40` + `FP32` Error-Feedback + Periodic `k = 4` | `1.61 MB` | **`0.40 MB`** | **`213.3×`** |

Each worker retains its deterministic `FP32` rounding residual in `FP64`:

$$
\Delta_p^{(e)} = \operatorname{fl}_{32}\!\left(\delta A_p^{(e)} + e_p^{(e-1)}\right), \qquad e_p^{(e)} = \left(\delta A_p^{(e)} + e_p^{(e-1)}\right) - \operatorname{ext}_{64}\!\left(\Delta_p^{(e)}\right), \qquad G^{(E)} + \sum_p e_p^{(E)} = \sum_{p, e} \delta A_p^{(e)}
$$

Telescoping conservation holds up to ordinary `FP64` addition roundoff (and `FP32` collective tree rounding when not upcast before reduction, which `DevicePool` avoids by upcasting transferred `FP32` buffers to `FP64` prior to summation), keeping wire quantization error bounded by current residuals $|e_p^{(E)}| \le 2^{-24} |x^{(E)}|$ rather than growing across epochs $E$.

> **High-Frequency `1 GbE` Bandwidth Ceiling in Online Mode**: At `T_E, chunk = 50 ms` and `k = 4` (`200 ms` compute window), `2.5 GbE` (`275 MB/s`) hides `100%` of online M-step traffic all the way to Nyquist ($R_t = 92$), whereas `1 GbE` (`110 MB/s`) crosses the `100%` overlap ceiling once $R_t > 75$ (`~2.6 Å` at `1.0 Å/px`). Near-Nyquist iterations on `1 GbE` labs should therefore switch naturally from online Subset-EM (`Axis 2b`) to standard full-pass Batch-EM (`Axis 2a`), or increase `k` / chunk size.

---

## 5. Summary Across All Three Regimes

| Stage / Regime | Parallel Axis | Half-Set Policy | M-Step Sync Frequency & Mechanism | `1 GbE` Network Overhead |
|---|---|---|---|---|
| **Axis 1: `Ab-Initio` SGD** | Pose-sharded | 100% unsplit consensus | Every step (`k=1`), **centralized `~80 ms` on coordinator GPU** (`0` `all_reduce`) | **`< 3%`** (`136 KB` gather + `V_sphere` bcast; local SSD pre-stages particles) |
| **Axis 2a: Standard `Refine3D` (Batch EM)** | Particle-sharded | **Strict Half-A / Half-B** | **Once per full 94k–200k pass**, exact `FP64` `ActiveFourierSphere` `all_reduce` | **`< 1%`** (`30–780 ms` once per `30–180 s` pass; 100% lossless) |
| **Axis 2b: Online Subset-EM / `Class3D`** | Particle-sharded | **Strict Half-A / Half-B** | Every `k` chunks, `PeriodicSphereMStepReducer` (`FP32` + `FP64` error-feedback) | Hidden up to $R_t \le 75$ at `k=4` on `1 GbE` (all $R_t$ on `2.5/10 GbE`) |
