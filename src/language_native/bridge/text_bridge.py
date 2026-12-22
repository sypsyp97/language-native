"""Closed-form pure-text Bures-Wasserstein bridge fitting (`W_BW`) and linear map wrapper."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from language_native.core.geometry import fit_bures_wasserstein_map

__all__ = [
    "LinearBridge",
    "fit_pure_text_bridge",
    "fit_pure_text_bridge_with_diagnostics",
]


class LinearBridge(nn.Module):
    """Affine transport `y = x @ W + bias` between source and target LLM hidden spaces."""

    def __init__(self, weight: Tensor, bias: Tensor) -> None:
        super().__init__()
        if weight.ndim != 2 or bias.ndim != 1 or weight.shape[1] != bias.shape[0]:
            raise ValueError(f"Invalid bridge shapes: weight={tuple(weight.shape)}, bias={tuple(bias.shape)}")
        self.register_buffer("weight", weight.detach().to(dtype=torch.float32).clone())
        self.register_buffer("bias", bias.detach().to(dtype=torch.float32).clone())

    def forward(self, x: Tensor) -> Tensor:
        out = x.to(dtype=self.weight.dtype) @ self.weight + self.bias
        return out.to(dtype=x.dtype)


def fit_pure_text_bridge_with_diagnostics(
    src_hidden: Tensor,
    dst_hidden: Tensor,
    *,
    ridge_rels: tuple[float, ...] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0),
    val_frac: float = 0.1,
    seed: int = 42,
) -> tuple[LinearBridge, dict[str, Any]]:
    """Fit closed-form Bures-Wasserstein affine transport `W_BW` and return fit diagnostics."""
    res = fit_bures_wasserstein_map(
        src_hidden, dst_hidden, ridge_rels=ridge_rels, val_frac=float(val_frac), seed=int(seed)
    )
    bridge = LinearBridge(weight=res["W"], bias=res["bias"])
    diagnostics: dict[str, Any] = {
        "best_ridge_rel": float(res["ridge_rel"]),
        "ridge_rel": float(res["ridge_rel"]),
        "val_cos": float(res["val_cos"]),
        "cov_rel_err": float(res["cov_rel_err"]),
        "train_mse": float(res["train_mse"]),
        "train_r2": float(res["train_r2"]),
        "num_pairs": int(src_hidden.shape[0]),
        "d_src": int(src_hidden.shape[1]),
        "d_dst": int(dst_hidden.shape[1]),
    }
    return bridge, diagnostics


def fit_pure_text_bridge(
    src_hidden: Tensor,
    dst_hidden: Tensor,
    *,
    ridge_rels: tuple[float, ...] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0),
    val_frac: float = 0.1,
    seed: int = 42,
) -> LinearBridge:
    """Fit closed-form Bures-Wasserstein affine transport `W_BW` from paired text hidden states."""
    bridge, _ = fit_pure_text_bridge_with_diagnostics(
        src_hidden, dst_hidden, ridge_rels=ridge_rels, val_frac=val_frac, seed=seed
    )
    return bridge
