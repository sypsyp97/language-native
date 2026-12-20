"""Language-Native v4.0.0 public library."""

from language_native.core.geometry import (
    build_mass_invariant_sdpa_mask,
    eval_retrieval_metrics,
    fit_bures_wasserstein_map,
    fit_procrustes_map,
    fit_ridge_loocv,
    modality_attention_log_bias,
)
from language_native.core.intrinsic_geometry import (
    compute_msa_distance,
    compute_tangent_basis,
)
from language_native.core.orthogonal_split import (
    EtaForcingConfig,
    EtaForcingHead,
    OrthogonalFrame,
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

__version__ = "4.0.0"

__all__ = [
    "CedConfig",
    "CedMultimodalLM",
    "EtaForcingConfig",
    "EtaForcingHead",
    "OrthogonalFrame",
    "__version__",
    "build_mass_invariant_sdpa_mask",
    "compute_gaussian_cov_kl_fp64",
    "compute_global_softmin_infonce",
    "compute_log_polar_distance",
    "compute_msa_distance",
    "compute_private_profile_nll",
    "compute_schur_coding_rate_diagnostics",
    "compute_tangent_basis",
    "compute_token_unbalanced_sinkhorn_infonce",
    "compute_unit_weighted_objective",
    "eval_retrieval_metrics",
    "fit_bures_wasserstein_map",
    "fit_procrustes_map",
    "fit_ridge_loocv",
    "modality_attention_log_bias",
]
