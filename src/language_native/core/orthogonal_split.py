"""SO(d) orthogonal decomposition frame and Language-Native shared-subspace projection head."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F

SUBSPACE_MODES: tuple[str, ...] = ("ortho",)

__all__ = [
    "SUBSPACE_MODES",
    "EtaForcingConfig",
    "EtaForcingHead",
    "OrthogonalFrame",
    "resolve_shared_dim",
]


def _check_int(name: str, value: object, min_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {value!r}")
    return value


def _check_float(
    name: str,
    value: object,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
    max_val: float | None = None,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if (strict_min and val <= min_val) or (not strict_min and val < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {value!r}")
    if max_val is not None:
        if (strict_max and val >= max_val) or (not strict_max and val > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {max_val}, got {value!r}")
    return val


def resolve_shared_dim(
    feature_dim: int,
    *,
    shared_dim: int = 0,
    shared_frac: float | None = None,
    full_shared: bool = False,
) -> int:
    """Resolve ``shared_dim`` from explicit dim, fraction, or ``full_shared`` flag."""
    d = _check_int("feature_dim", feature_dim, 4)
    sd = _check_int("shared_dim", shared_dim, 0)
    if sd > 0 and shared_frac is not None:
        raise ValueError("cannot specify both shared_dim > 0 and shared_frac")
    if full_shared:
        if sd > 0 and sd != d:
            raise ValueError(f"full_shared=True conflicts with shared_dim={sd} (feature_dim={d})")
        if shared_frac is not None and abs(float(shared_frac) - 1.0) > 1e-9:
            raise ValueError(f"full_shared=True conflicts with shared_frac={shared_frac!r}")
        return d
    if sd > 0:
        if sd < 2 or sd > d:
            raise ValueError(f"shared_dim must be in [2, {d}], got {sd}")
        return sd
    if shared_frac is not None:
        frac = _check_float("shared_frac", shared_frac, min_val=0.0, strict_min=True, max_val=1.0, strict_max=False)
        resolved = int(round(float(d) * frac))
        if resolved < 2 or resolved > d:
            raise ValueError(f"shared_frac={frac} resolved to invalid shared_dim={resolved} for feature_dim={d}")
        return resolved
    return max(2, d // 2)


@dataclass(frozen=True)
class EtaForcingConfig:
    """Configuration for the orthogonal decomposition and shared-subspace projector."""

    feature_dim: int
    shared_dim: int
    text_dim: int
    subspace_mode: Literal["ortho"] = "ortho"

    def __post_init__(self) -> None:
        _check_int("feature_dim", self.feature_dim, 4)
        _check_int("shared_dim", self.shared_dim, 1)
        if self.shared_dim > self.feature_dim:
            raise ValueError(
                f"shared_dim ({self.shared_dim}) must be <= feature_dim ({self.feature_dim})"
            )
        _check_int("text_dim", self.text_dim, 1)
        if self.subspace_mode not in SUBSPACE_MODES:
            raise ValueError(f"unsupported subspace_mode {self.subspace_mode!r}; expected one of {SUBSPACE_MODES}")


class OrthogonalFrame(nn.Module):
    """Coordinate-free SO(d) rotation Q = exp(0.5 * (A - A^T)) in FP32."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = _check_int("dim", dim, 2)
        self.A = nn.Parameter(torch.zeros((self.dim, self.dim), dtype=torch.float32))

    def forward(self) -> Tensor:
        with torch.autocast(device_type=self.A.device.type, enabled=False):
            a32 = self.A.float()
            skew = 0.5 * (a32 - a32.T)
            return torch.linalg.matrix_exp(skew)

    def inverse_rotate(self, rotated: Tensor, *, frame: Tensor | None = None) -> Tensor:
        """Apply exact inverse rotation H = rotated @ Q^T to recover native backbone coordinates."""
        if rotated.ndim < 1 or int(rotated.shape[-1]) != self.dim:
            raise ValueError(f"expected (..., {self.dim}), got {tuple(rotated.shape)}")
        with torch.autocast(device_type=rotated.device.type, enabled=False):
            q = self.forward() if frame is None else frame.float()
            return (rotated.float() @ q.T).to(dtype=rotated.dtype)


class EtaForcingHead(nn.Module):
    """Orthogonal shared/private decomposition Q in SO(d) and linear projector P_ref."""

    def __init__(self, config: EtaForcingConfig) -> None:
        super().__init__()
        self.config = config
        self.shared_proj = nn.Linear(config.shared_dim, config.text_dim)
        self.ortho_frame = OrthogonalFrame(config.feature_dim)

    def orthogonal_matrix(self) -> Tensor:
        return self.ortho_frame()

    def ortho_parameters(self) -> list[nn.Parameter]:
        return [self.ortho_frame.A]

    def non_ortho_parameters(self) -> list[nn.Parameter]:
        ortho_ids = {id(p) for p in self.ortho_parameters()}
        return [p for p in self.parameters() if id(p) not in ortho_ids]

    def split_tokens(self, h: Tensor, *, frame: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Decompose H into rotated shared/private coordinates H Q = [H_s | H_p]."""
        if h.ndim != 3 or h.shape[-1] != self.config.feature_dim:
            raise ValueError(f"expected (B, M, {self.config.feature_dim}), got {tuple(h.shape)}")
        k_s = self.config.shared_dim
        with torch.autocast(device_type=h.device.type, enabled=False):
            h32 = h.float()
            q = self.ortho_frame() if frame is None else frame.float()
            return h32 @ q[:, :k_s], h32 @ q[:, k_s:]

    def reconstruct_tokens(
        self,
        h_s: Tensor,
        h_p: Tensor,
        *,
        frame: Tensor | None = None,
    ) -> Tensor:
        """Apply exact inverse rotation H = [H_s | H_p] Q^T back to native encoder coordinates."""
        d_s = self.config.shared_dim
        d_p = self.config.feature_dim - d_s
        if h_s.ndim != 3 or int(h_s.shape[-1]) != d_s:
            raise ValueError(f"expected h_s (B, M, {d_s}), got {tuple(h_s.shape)}")
        if h_p.ndim != 3 or int(h_p.shape[-1]) != d_p or h_p.shape[:2] != h_s.shape[:2]:
            raise ValueError(
                f"expected h_p {(*h_s.shape[:2], d_p)}, got {tuple(h_p.shape)}"
            )
        combined = torch.cat((h_s.float(), h_p.float()), dim=-1)
        return self.ortho_frame.inverse_rotate(combined, frame=frame)

    def project_shared(self, h_shared: Tensor) -> Tensor:
        if h_shared.ndim != 3 or h_shared.shape[-1] != self.config.shared_dim:
            raise ValueError(f"expected (B, M, {self.config.shared_dim}), got {tuple(h_shared.shape)}")
        with torch.autocast(device_type=h_shared.device.type, enabled=False):
            return F.linear(h_shared.float(), self.shared_proj.weight.float(), self.shared_proj.bias.float())
