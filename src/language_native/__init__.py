"""Language-Native v2.0.0 public library."""

from language_native.core.geometry import (
    eval_retrieval_metrics,
    fit_bures_wasserstein_map,
    fit_procrustes_map,
    fit_ridge_loocv,
)
from language_native.core.orthogonal_split import (
    EtaForcingConfig,
    EtaForcingHead,
    OrthogonalFrame,
    compute_eta_forcing_losses,
)
from language_native.splicing.base import CedConfig, CedMultimodalLM

__version__ = "2.0.0"

__all__ = [
    "CedConfig",
    "CedMultimodalLM",
    "EtaForcingConfig",
    "EtaForcingHead",
    "OrthogonalFrame",
    "__version__",
    "compute_eta_forcing_losses",
    "eval_retrieval_metrics",
    "fit_bures_wasserstein_map",
    "fit_procrustes_map",
    "fit_ridge_loocv",
]
