"""Core orthogonal geometry, unit-weighted (1:1:1) objective, and intrinsic MSA v2 tools."""

from __future__ import annotations

from language_native.core.geometry import (
    build_mass_invariant_sdpa_mask,
    eval_retrieval_metrics,
    fit_bures_wasserstein_map,
    fit_procrustes_map,
    fit_ridge_loocv,
    modality_attention_log_bias,
)
from language_native.core.intrinsic_geometry import (
    TangentBasisResult,
    apply_manifold_transform,
    compute_msa_distance,
    compute_msa_over_manifold,
    compute_tangent_basis,
    metric_self_isotropy,
    pullback_metric_tensor,
    validate_ortho_frame,
)
from language_native.core.orthogonal_split import (
    EtaForcingConfig,
    EtaForcingHead,
    OrthogonalFrame,
    resolve_shared_dim,
)
from language_native.core.residual_mlp import ResidualTokenMLP, param_matched_hidden
from language_native.core.schur_kl import (
    compute_gaussian_cov_kl_fp64,
    compute_global_softmin_infonce,
    compute_log_polar_distance,
    compute_private_profile_nll,
    compute_schur_coding_rate_diagnostics,
    compute_token_unbalanced_sinkhorn_infonce,
    compute_unit_weighted_objective,
)
from language_native.core.step_objective import PUBLISHED_STEP_CONFIG, compute_step_losses

__all__ = [
    "EtaForcingConfig",
    "EtaForcingHead",
    "OrthogonalFrame",
    "PUBLISHED_STEP_CONFIG",
    "ResidualTokenMLP",
    "TangentBasisResult",
    "apply_manifold_transform",
    "build_mass_invariant_sdpa_mask",
    "compute_gaussian_cov_kl_fp64",
    "compute_global_softmin_infonce",
    "compute_log_polar_distance",
    "compute_msa_distance",
    "compute_msa_over_manifold",
    "compute_private_profile_nll",
    "compute_schur_coding_rate_diagnostics",
    "compute_step_losses",
    "compute_tangent_basis",
    "compute_token_unbalanced_sinkhorn_infonce",
    "compute_unit_weighted_objective",
    "eval_retrieval_metrics",
    "fit_bures_wasserstein_map",
    "fit_procrustes_map",
    "fit_ridge_loocv",
    "metric_self_isotropy",
    "modality_attention_log_bias",
    "param_matched_hidden",
    "pullback_metric_tensor",
    "resolve_shared_dim",
    "validate_ortho_frame",
]
