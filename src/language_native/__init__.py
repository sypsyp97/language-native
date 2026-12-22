"""Reference implementation of Language-Native multimodal representation learning."""

from language_native.core.geometry import (
    build_mass_invariant_sdpa_mask,
    calibrate_pope_log_odds,
    clustered_sign_flip_pvalue,
    compute_2afc_and_delta_nll,
    covariance_condition_number,
    eval_retrieval_metrics,
    fit_bures_wasserstein_map,
    fit_procrustes_map,
    fit_ridge_loocv,
    linear_cka,
    modality_attention_log_bias,
    spectral_effective_rank,
    spherical_cka_star,
)
from language_native.core.intrinsic_geometry import (
    compute_msa_distance,
    compute_tangent_basis,
)
from language_native.core.optimizers import (
    HybridMuon,
    build_ln_alignment_optimizer,
    wsd_lr_multiplier,
)
from language_native.core.orthogonal_split import (
    EtaForcingConfig,
    EtaForcingHead,
    OrthogonalFrame,
)
from language_native.core.residual_mlp import (
    ResidualTokenMLP,
    param_matched_hidden,
)
from language_native.core.schur_kl import (
    compute_gaussian_cov_kl_fp64,
    compute_global_softmin_infonce,
    compute_log_polar_distance,
    compute_private_profile_nll,
    compute_schur_coding_rate_diagnostics,
    compute_token_unbalanced_sinkhorn_infonce,
    compute_unit_weighted_objective,
)
from language_native.splicing.base import CedConfig, CedMultimodalLM

__version__ = "1.0.0"

__all__ = [
    "CedConfig",
    "CedMultimodalLM",
    "EtaForcingConfig",
    "EtaForcingHead",
    "HybridMuon",
    "OrthogonalFrame",
    "ResidualTokenMLP",
    "__version__",
    "build_ln_alignment_optimizer",
    "build_mass_invariant_sdpa_mask",
    "calibrate_pope_log_odds",
    "clustered_sign_flip_pvalue",
    "compute_2afc_and_delta_nll",
    "compute_gaussian_cov_kl_fp64",
    "compute_global_softmin_infonce",
    "compute_log_polar_distance",
    "compute_msa_distance",
    "compute_private_profile_nll",
    "compute_schur_coding_rate_diagnostics",
    "compute_tangent_basis",
    "compute_token_unbalanced_sinkhorn_infonce",
    "compute_unit_weighted_objective",
    "covariance_condition_number",
    "eval_retrieval_metrics",
    "fit_bures_wasserstein_map",
    "fit_procrustes_map",
    "fit_ridge_loocv",
    "linear_cka",
    "modality_attention_log_bias",
    "param_matched_hidden",
    "spectral_effective_rank",
    "spherical_cka_star",
    "wsd_lr_multiplier",
]
