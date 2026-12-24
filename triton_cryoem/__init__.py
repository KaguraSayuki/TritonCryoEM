"""TritonCryoEM: Cross-platform fused Cryo-EM 3D Fourier E-M operators."""

import importlib.util as _importlib_util
import sys as _sys

_HAS_TORCH = _importlib_util.find_spec("torch") is not None
_HAS_TRITON = _HAS_TORCH and _importlib_util.find_spec("triton") is not None
_IS_DARWIN_METAL = _HAS_TORCH and _sys.platform == "darwin"
_HAS_KERNEL_BACKEND = _HAS_TRITON or _IS_DARWIN_METAL
__version__ = "0.2.3"

from .agent_api import (
    audit_star_integrity,
    evaluate_halfmaps,
    inspect_dataset,
    list_verified_primitives,
    load_tools_schema,
    probe_hardware,
    run_stage,
)

if _IS_DARWIN_METAL:
    # Keep imports in older drivers working without loading Triton decorators.
    from . import _metal_impl as _kernels_impl
    from . import _metal_refinement as refinement_v2

    _sys.modules[__name__ + "._kernels_impl"] = _kernels_impl
    _sys.modules[__name__ + ".refinement_v2"] = refinement_v2

if _HAS_KERNEL_BACKEND:
    from .kernels import (
        IS_HIP,
        __version__,
        make_autotune_configs,
        triton_estep_pose_search,
        triton_estep_pose_search_v1,
        triton_estep_pose_search_v2,
        triton_mstep_backproject,
        triton_mstep_backproject_v1,
        triton_mstep_backproject_v2,
        triton_project,
        triton_project_v1,
        triton_project_v2,
        wiener_reconstruct_3d,
    )
    from .autotune import AutoHardEM
    from .refinement_v2 import (
        InVRAMAccumulator,
        accumulate_whitened_soft_mstep_batch,
        build_bcc_so3_cone_grid,
        build_octahedral_group,
        build_shift_stencil,
        reconstruct_whitened_wiener,
        rodrigues_exp_so3,
        select_posterior_topk,
        triton_estep_local_cone,
        triton_refine_defocus_1d,
        twosum_add_inplace,
    )
else:
    IS_HIP = False

    def wiener_reconstruct_3d(
        g_num,
        g_den,
        regularization=1.0,
        return_real=True,
    ):
        """Apply regularized Wiener filtering to M-step accumulator half-volumes."""
        import torch

        if g_num.ndim != 3 or g_den.shape != g_num.shape:
            raise ValueError(f"Mismatched G_num {tuple(g_num.shape)} and G_den {tuple(g_den.shape)}")
        d = g_num.shape[0]
        denom = torch.clamp(g_den, min=0.0) + regularization
        f_est = g_num / denom
        if not return_real:
            return f_est
        vol = torch.fft.irfftn(f_est, s=(d, d, d), dim=(0, 1, 2))
        return torch.fft.fftshift(vol, dim=(0, 1, 2))

if _HAS_TORCH:
    from ._bench_utils import benchmark_operator_steady_state
    from .autograd import (
        ShiftProposalCNN,
        backproject_2d_to_3d,
        build_micelle_basis,
        hermitian_project_2d,
        hermitian_project_3d,
        micelle_deflate_residual,
        micelle_deflated_loss,
        parseval_multiplicity,
        parseval_real_inner_2d,
        parseval_real_inner_3d,
        project_3d_to_2d,
        symmetrize_cubic,
    )
    from .math_tools import (
        AnnularProjector,
        FiberTables,
        build_annular_nuisance_projector,
        build_fiber_tables,
        score_defocus_fiber_rank23,
    )
    from .math_tools_nextgen import (
        EwaldOperator,
        SupportNormal,
        compressed_score,
        ewald_points,
        fourier_diagonal,
        gauge_project,
        half_gather,
        half_multiplicity,
        half_project,
        half_scatter,
        half_stencil,
        marginal_gaussian,
        pcg,
        rigid_tangents,
        rigid_transport_tangents,
        spd2_inverse_logdet,
        spd3_inverse_logdet,
        transport_modes,
    )
    from .symmetry import (
        build_point_group,
        cubic_conjugacy_frame,
        deduplicate_local_cone_under_symmetry,
        detect_point_group_cross_half,
        detect_symmetry_from_c1,
        filter_so3_fundamental_domain,
        fold_poses_to_asymmetric_unit,
        is_exact_cubic_lattice_group,
        point_group64,
        symmetrize_halfspace_cubic_exact,
        symmetrize_volume_fourier,
    )
    from .ab_initio import (
        AbInitioConfig,
        AbInitioResult,
        align_global_o3_gauge,
        align_rotations_o3,
        build_uniform_so3_grid,
        evaluate_ctf,
        fourier_coordinates,
        preconditioned_sgd_update,
        project_fourier,
        refit_ab_initio_volume,
        run_ab_initio_reconstruction,
        search_pose_bank,
        super_fibonacci_so3,
    )
    from .ab_initio_bounds import FiniteBankSearchResult, finite_bank_branch_and_bound
    from .polar_ring_fft import (
        PolarRingGrid,
        PolarRingScorer,
        PolarTranslationFTK,
        score_so3_polar_ring_fft,
        score_so3_polar_online_lse,
        score_shared_rotations_fp16_gemm,
        subspace_gaussian_prune,
        anytime_confidence_sequence_prune,
    )
    from .distributed import (
        ActiveFourierSphere,
        pack_active_fourier_sphere,
        unpack_active_fourier_sphere,
        PeriodicSphereMStepReducer,
        DevicePool,
        DistributedContext,
        PoseShardSummary,
        merge_pose_shard_topk_lse,
        distributed_pose_sharded_score_fn,
        distributed_pose_sharded_estep,
        distributed_mstep_backproject,
        distributed_gold_standard_mstep,
        distributed_estep_local_cone,
        distributed_refine_defocus_1d,
        distributed_2d_shared_pose_em_step,
    )
    from .micelle import (
        AnnularMicelleDeflator,
        diagnose_micelle_spectrum,
    )
    from .postprocess import (
        apply_mask_and_wiener,
        build_half_solvent_mask,
        compute_gold_standard_wiener_filter,
        postprocess_half_maps,
    )

__all__ = [
    "AutoHardEM",
    "PolarRingGrid",
    "PolarRingScorer",
    "PolarTranslationFTK",
    "score_so3_polar_ring_fft",
    "score_so3_polar_online_lse",
    "score_shared_rotations_fp16_gemm",
    "subspace_gaussian_prune",
    "anytime_confidence_sequence_prune",
    "DevicePool",
    "ActiveFourierSphere",
    "pack_active_fourier_sphere",
    "unpack_active_fourier_sphere",
    "PeriodicSphereMStepReducer",
    "DistributedContext",
    "PoseShardSummary",
    "merge_pose_shard_topk_lse",
    "distributed_pose_sharded_score_fn",
    "distributed_pose_sharded_estep",
    "distributed_mstep_backproject",
    "distributed_gold_standard_mstep",
    "distributed_estep_local_cone",
    "distributed_refine_defocus_1d",
    "distributed_2d_shared_pose_em_step",
    "FiniteBankSearchResult",
    "finite_bank_branch_and_bound",
    "AbInitioConfig",
    "AbInitioResult",
    "align_global_o3_gauge",
    "align_rotations_o3",
    "build_uniform_so3_grid",
    "evaluate_ctf",
    "fourier_coordinates",
    "preconditioned_sgd_update",
    "project_fourier",
    "refit_ab_initio_volume",
    "run_ab_initio_reconstruction",
    "search_pose_bank",
    "super_fibonacci_so3",
    "__version__",
    "IS_HIP",
    "make_autotune_configs",
    "triton_project",
    "triton_estep_pose_search",
    "triton_mstep_backproject",
    "triton_project_v1",
    "triton_estep_pose_search_v1",
    "triton_mstep_backproject_v1",
    "triton_project_v2",
    "triton_estep_pose_search_v2",
    "triton_mstep_backproject_v2",
    "wiener_reconstruct_3d",
    "InVRAMAccumulator",
    "twosum_add_inplace",
    "rodrigues_exp_so3",
    "build_bcc_so3_cone_grid",
    "build_shift_stencil",
    "build_octahedral_group",
    "triton_estep_local_cone",
    "triton_refine_defocus_1d",
    "select_posterior_topk",
    "accumulate_whitened_soft_mstep_batch",
    "reconstruct_whitened_wiener",
    "point_group64",
    "build_point_group",
    "is_exact_cubic_lattice_group",
    "cubic_conjugacy_frame",
    "symmetrize_halfspace_cubic_exact",
    "symmetrize_volume_fourier",
    "fold_poses_to_asymmetric_unit",
    "filter_so3_fundamental_domain",
    "deduplicate_local_cone_under_symmetry",
    "detect_point_group_cross_half",
    "detect_symmetry_from_c1",
    "AnnularProjector",
    "build_annular_nuisance_projector",
    "FiberTables",
    "build_fiber_tables",
    "score_defocus_fiber_rank23",
    "SupportNormal",
    "compressed_score",
    "half_project",
    "half_multiplicity",
    "half_stencil",
    "half_gather",
    "half_scatter",
    "ewald_points",
    "EwaldOperator",
    "fourier_diagonal",
    "pcg",
    "transport_modes",
    "rigid_tangents",
    "rigid_transport_tangents",
    "gauge_project",
    "spd2_inverse_logdet",
    "spd3_inverse_logdet",
    "marginal_gaussian",
    "AnnularMicelleDeflator",
    "diagnose_micelle_spectrum",
    "apply_mask_and_wiener",
    "build_half_solvent_mask",
    "compute_gold_standard_wiener_filter",
    "postprocess_half_maps",
    "ShiftProposalCNN",
    "benchmark_operator_steady_state",
    "backproject_2d_to_3d",
    "build_micelle_basis",
    "hermitian_project_2d",
    "hermitian_project_3d",
    "micelle_deflate_residual",
    "micelle_deflated_loss",
    "parseval_multiplicity",
    "parseval_real_inner_2d",
    "parseval_real_inner_3d",
    "project_3d_to_2d",
    "symmetrize_cubic",
    "audit_star_integrity",
    "evaluate_halfmaps",
    "inspect_dataset",
    "list_verified_primitives",
    "load_tools_schema",
    "probe_hardware",
    "run_stage",
]

if not _HAS_TORCH:
    __all__ = [
        "__version__",
        "IS_HIP",
        "wiener_reconstruct_3d",
        "audit_star_integrity",
        "evaluate_halfmaps",
        "inspect_dataset",
        "list_verified_primitives",
        "load_tools_schema",
        "probe_hardware",
        "run_stage",
    ]
elif not _HAS_KERNEL_BACKEND:
    _KERNEL_ONLY = {
        "AutoHardEM",
        "make_autotune_configs",
        "triton_project",
        "triton_estep_pose_search",
        "triton_mstep_backproject",
        "triton_project_v1",
        "triton_estep_pose_search_v1",
        "triton_mstep_backproject_v1",
        "triton_project_v2",
        "triton_estep_pose_search_v2",
        "triton_mstep_backproject_v2",
        "InVRAMAccumulator",
        "twosum_add_inplace",
        "rodrigues_exp_so3",
        "build_bcc_so3_cone_grid",
        "build_shift_stencil",
        "build_octahedral_group",
        "triton_estep_local_cone",
        "triton_refine_defocus_1d",
        "select_posterior_topk",
        "accumulate_whitened_soft_mstep_batch",
        "reconstruct_whitened_wiener",
    }
    __all__ = [name for name in __all__ if name not in _KERNEL_ONLY]
