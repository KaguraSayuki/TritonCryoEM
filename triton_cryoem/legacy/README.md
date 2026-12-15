# Legacy & Experimental Pilot Modules (`triton_cryoem.legacy`)

This subpackage isolates experimental pilots and preprocessing prototypes that are **not** part of the active `v0.2.3` production operator core or fallback paths in `triton_cryoem/`:

- `cnn_manifest.py`, `cnn_training.py`, `train_center_cnn.py`: CPU weakly-supervised / supervised training pilot for `ShiftProposalCNN` (production Stage 0 uses the 16-parameter analytic initialization in `triton_cryoem/cnn_center.py` directly without training).
- `fixed_projection.py`: Fixed-3D-projection Stage 0 re-classification diagnostic pilot.
- `preliminary.py`, `protein_profile.py`: Cross-protein blind preprocessing and preliminary 3D rescue-grid prototypes (CPU-verified on synthetic boxes; cross-protein GPU classification quality not yet validated across diverse targets).

All active `v0.2.3` production operators and fallback implementations remain in the top-level `triton_cryoem/` package (documented in [`docs/V023_ACTIVE_OPERATORS.md`](../../docs/V023_ACTIVE_OPERATORS.md) / [`docs/V023_ACTIVE_OPERATORS_ZH.md`](../../docs/V023_ACTIVE_OPERATORS_ZH.md)).
