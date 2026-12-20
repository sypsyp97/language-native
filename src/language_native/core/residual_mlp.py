"""Zero-initialized residual token MLP for the equal-parameter capacity control."""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["ResidualTokenMLP", "param_matched_hidden"]


def _check_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be int >= 1, got {value!r}")
    return value


class ResidualTokenMLP(nn.Module):
    """Token-wise residual MLP ``h + W2(GELU(W1(LN(h))))``.

    ``W2`` starts at zero, so the module is the exact identity at initialization. The module has
    ``2 * dim + 2 * dim * hidden`` parameters (LayerNorm affine plus two bias-free linear maps).
    """

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.dim = _check_positive_int("dim", dim)
        self.hidden = _check_positive_int("hidden", hidden)
        self.norm = nn.LayerNorm(self.dim)
        self.w1 = nn.Linear(self.dim, self.hidden, bias=False)
        self.act = nn.GELU()
        self.w2 = nn.Linear(self.hidden, self.dim, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.w2.weight)

    def forward(self, h: Tensor) -> Tensor:
        if h.ndim < 1 or int(h.shape[-1]) != self.dim:
            raise ValueError(f"expected (..., {self.dim}), got {tuple(h.shape)}")
        return h + self.w2(self.act(self.w1(self.norm(h))))


def param_matched_hidden(dim: int, target_params: int) -> int:
    """Return the hidden width H such that ``ResidualTokenMLP(dim, H)`` has exactly ``target_params`` parameters.

    Solves ``2 * dim + 2 * dim * H == target_params`` and raises ``ValueError`` when no integer
    ``H >= 1`` satisfies it.
    """
    d = _check_positive_int("dim", dim)
    target = _check_positive_int("target_params", target_params)
    hidden, rem = divmod(target - 2 * d, 2 * d)
    if rem != 0 or hidden < 1:
        raise ValueError(
            f"no integer hidden >= 1 gives 2*dim + 2*dim*hidden == target_params "
            f"(dim={d}, target_params={target})"
        )
    return hidden
