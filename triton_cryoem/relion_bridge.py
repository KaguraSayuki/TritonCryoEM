"""Zero-hassle RELION 3.0 / 3.1 / 4.0 / 5.0 SPA drop-in bridge (`triton-cryoem-relion`).

Public compatibility facade re-exporting the modular `triton_cryoem.relion` subpackage:
- `star_io.py`: STAR/MRC I/O, RELION 3–5 metadata checks, Euler/origin/CTF transforms, output nodes
- `particles.py`: bounded-memory streaming `Particles`, cropped Fourier loaders & device resolution
- `refine_ops.py` & `refine_job.py`: Gold-Standard reconstruct/refine, whitening, soft M-step & micelle
- `class2d_mode.py`: Stage 0 reference-free 2D classification & centering (`--mode class2d`)
- `global_mode.py`: Phase 2 independent Polar-Ring global search (`--mode global`)
- `abinitio_blind.py`: Phase 1 (`--mode abinitio`) & full zero-prior blind pipeline (`--mode blind`)
- `hook.py`: official `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` Fourier Wiener inversion hook
- `cli.py`: `triton-cryoem-relion` command-line entry point
"""

from __future__ import annotations

from .relion import (
    Block,
    Loop,
    Particles,
    _accumulate_soft_batch_general,
    _check_axes,
    _check_supported_metadata,
    _clone_args_for_blind_phase3,
    _defocus_grid_from_args,
    _diagnose_half_micelle,
    _evict_page_cache,
    _finalize_halfmap_job,
    _is_zero_zernike,
    _json_safe,
    _physical_shell_index,
    _resolve_input,
    _run_reconstruct_or_refine_core,
    _scatter_whitened_slices,
    _worker_rotation_product,
    abinitio_particle_loader,
    accumulate_half,
    add_initial_reference,
    atomic_text,
    build_point_group_symmetry,
    compact_disk,
    divide_accumulators,
    estimate_ctf_noise_signal_prior,
    estimate_half_shell_noise_variance_parts,
    euler_zyz_to_triton_R,
    even_ceil,
    external_reconstruct_arrays,
    finalize_shell_noise_variance,
    integer,
    load_cropped_spectra,
    load_user_mask,
    main,
    number,
    parse_band_pair,
    parse_float_list,
    parse_int_list,
    parse_star,
    postprocess_half_maps,
    read_mrc,
    read_star,
    refine_stage,
    refinement_reference,
    relion_origins_to_shifts,
    resolve_devices,
    run_abinitio_job,
    run_blind_job,
    run_class2d_job,
    run_class2d_subset,
    run_external_reconstruct,
    run_global_half_rounds,
    run_global_job,
    run_job,
    shifts_to_relion_origins,
    star_text,
    triton_R_to_euler_zyz,
    unfiltered_real_map,
    wavelength_A,
    write_mrc,
    write_mrc_stack,
    write_output_nodes,
    write_star,
)
from .relion import __all__

if __name__ == "__main__":
    raise SystemExit(main())
