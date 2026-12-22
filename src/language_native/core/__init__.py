"""Core orthogonal geometry, unit-weighted objective, NorMuon optimizer, and intrinsic MSA tools."""

from __future__ import annotations

from language_native.core.geometry import (
    DEFAULT_RIDGE_ALPHAS,
    build_mass_invariant_sdpa_mask,
    calibrate_pope_log_odds,
    clustered_sign_flip_pvalue,
    compute_2afc_and_delta_nll,
    covariance_condition_number,
    eval_retrieval_metrics,
    fit_bures_wasserstein_map,
    fit_procrustes_map,
    fit_ridge_loocv,
    foscttm_from_sim,
    l2_center_l2,
    linear_cka,
    modality_attention_log_bias,
    spectral_effective_rank,
    spherical_cka_star,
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
from language_native.core.math_upgrades import solve_unbalanced_sinkhorn_plan
from language_native.core.optimizers import (
    HybridMuon,
    build_ln_alignment_optimizer,
    build_optimizer,
    wsd_lr_multiplier,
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
    "DEFAULT_RIDGE_ALPHAS",
    "EtaForcingConfig",
    "EtaForcingHead",
    "HybridMuon",
    "OrthogonalFrame",
    "PUBLISHED_STEP_CONFIG",
    "ResidualTokenMLP",
    "TangentBasisResult",
    "apply_manifold_transform",
    "build_ln_alignment_optimizer",
    "build_mass_invariant_sdpa_mask",
    "build_optimizer",
    "calibrate_pope_log_odds",
    "clustered_sign_flip_pvalue",
    "compute_2afc_and_delta_nll",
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
    "covariance_condition_number",
    "eval_retrieval_metrics",
    "fit_bures_wasserstein_map",
    "fit_procrustes_map",
    "fit_ridge_loocv",
    "foscttm_from_sim",
    "l2_center_l2",
    "linear_cka",
    "metric_self_isotropy",
    "modality_attention_log_bias",
    "param_matched_hidden",
    "pullback_metric_tensor",
    "resolve_shared_dim",
    "solve_unbalanced_sinkhorn_plan",
    "spectral_effective_rank",
    "spherical_cka_star",
    "validate_ortho_frame",
    "wsd_lr_multiplier",
]
