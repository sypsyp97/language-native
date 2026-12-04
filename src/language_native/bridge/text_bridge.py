"""Closed-form pure-text Bures-Wasserstein bridge fitting (`W_BW`) and linear map wrapper."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from language_native.core.geometry import fit_bures_wasserstein_map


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


def fit_pure_text_bridge(
    src_hidden: Tensor,
    dst_hidden: Tensor,
    *,
    ridge_rels: tuple[float, ...] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0),
    val_frac: float = 0.1,
    seed: int = 42,
) -> LinearBridge:
    """Fit closed-form Bures-Wasserstein affine transport `W_BW` from paired text hidden states."""
    res = fit_bures_wasserstein_map(
        src_hidden, dst_hidden, ridge_rels=ridge_rels, val_frac=float(val_frac), seed=int(seed)
    )
    return LinearBridge(weight=res["W"], bias=res["bias"])
