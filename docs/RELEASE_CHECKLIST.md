# TritonCryoEM Release Audit Checklist

Every version bump (`X.Y.Z`) must pass `python benchmarks/scripts/audit_release_versions.py` before tagging or publishing.

## 1. Automated Mandatory Sync Files (SSOT = `pyproject.toml`)
`audit_release_versions.py` enforces exact version parity across all 12 files below:

| Category | File(s) | What Must Match `pyproject.toml` |
|---|---|---|
| Package metadata | `pyproject.toml` | `[project].version = "X.Y.Z"` (**Single Source of Truth**) |
| Citation metadata | `CITATION.cff` | `version: X.Y.Z` (+ update `date-released` & Zenodo `doi` on release) |
| Python package | `triton_cryoem/__init__.py`, `triton_cryoem/kernels.py`, `triton_cryoem/agent_api.py` | `__version__ = "X.Y.Z"` |
| AI Agent schema | `agent_kit/tools_schema.json` | `"package_version": "X.Y.Z"` |
| Git homepages | `README.md`, `README_ZH.md` | H1 heading (`vX.Y.Z`), version badge (`badge/version-X.Y.Z-...`), backend/agent badges |
| Core docs | `docs/README.md`, `docs/RELION_BRIDGE.md`, `docs/RELION_BRIDGE_ZH.md` | Active release heading & bridge stage table |
| Community bench kit | `friend_benchmark_kit/run_friend_benchmark.py`, `friend_benchmark_kit/build_standalone_zip.py`, `friend_benchmark_kit/README.md` | Report title & packaged zip filename (`vX.Y.Z`) |

## 2. Manual Release-Review Docs (Update When Scope Changes)
- `docs/ROADMAP.md` & `docs/ROADMAP_ZH.md` (move shipped work out of "In Progress")
- `docs/PATCHES_V02X.md` & `docs/PATCHES_V02X_ZH.md`
- `docs/OPERATOR_SELECTION_GUIDE.md` & `docs/OPERATOR_SELECTION_GUIDE_ZH.md`
- `docs/V023_ACTIVE_OPERATORS.md` & `_ZH.md` (or new minor-version ledger)
- `AGENTS.md` & `skills/*/SKILL.md` (verify any new CLI flags, backends, or autograd capabilities)
- `PACK_INDEX.md` & `paper/` (when cutting a new paper snapshot)

## 3. Mandatory Verification & Benchmarking Gates
1. **Release version & <=1,000-line hygiene**: `python benchmarks/scripts/audit_release_versions.py`
2. **AI agent kit (zero-GPU)**: `python benchmarks/scripts/verify_agent_kit.py`
3. **Autograd CPU + GPU verification**: `verify_autograd_cpu.py` and `verify_autograd_gpu.py`
4. **Cold-start + multi-round steady-state timing policy** (`triton_cryoem.benchmark_operator_steady_state`):
   - Always separate **cold first-call latency** (Triton JIT / autotune / Metal shader compile) from steady-state timings.
   - Run **>= 3 discarded warmups** followed by **>= 2 independent rounds of >= 12 device-event timed calls**; report `cold_first_call_ms`, `steady_median_ms`, `round_medians_ms`, `round_drift_pct`, and `peak_alloc_mib`.
   - When benchmarking after a fresh install or kernel edit, run a second full invocation with warm Triton disk cache to verify steady-state repeatability.
