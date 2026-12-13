"""Intrinsic tangent-space Manifold Similarity Analysis (MSA v2) in fp32/fp64."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import linalg as scipy_linalg
import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F

__all__ = [
    "JAC_MODES",
    "MANIFOLD_BOUNDS",
    "MANIFOLD_NAMES",
    "TangentBasisResult",
    "apply_manifold_transform",
    "compute_msa_distance",
    "compute_msa_over_manifold",
    "compute_tangent_basis",
    "metric_self_isotropy",
    "pullback_metric_tensor",
    "validate_ortho_frame",
]

MANIFOLD_NAMES: tuple[str, ...] = ("M_geom", "M_photo_geom")
JAC_MODES: tuple[str, ...] = ("jvp", "central_diff")

MANIFOLD_BOUNDS: dict[str, tuple[tuple[str, float, float], ...]] = {
    "M_geom": (
        ("rotation_rad", -0.25, 0.25),
        ("log_scale", -0.15, 0.15),
        ("tx", -0.10, 0.10),
        ("ty", -0.10, 0.10),
    ),
    "M_photo_geom": (
        ("rotation_rad", -0.25, 0.25),
        ("log_scale", -0.15, 0.15),
        ("brightness_delta", -0.15, 0.15),
        ("log_contrast", -0.15, 0.15),
    ),
}


@dataclass(frozen=True)
class TangentBasisResult:
    """Pullback tangent-space evaluation at a single manifold coordinate p."""

    primal: Tensor
    jacobian: Tensor
    orthonormal_basis: np.ndarray
    singular_values: np.ndarray
    metric: np.ndarray


@contextmanager
def _exact_fp32_ad_context() -> Any:
    prev_mha_fastpath = bool(torch.backends.mha.get_fastpath_enabled())
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def validate_ortho_frame(
    ortho_frame: Tensor,
    *,
    max_err_inf: float = 5e-3,
) -> float:
    """Validate ||Q^T Q - I||_inf <= max_err_inf in fp64 and return the exact infinity error."""
    if isinstance(max_err_inf, bool) or not isinstance(max_err_inf, (int, float)):
        raise ValueError(f"max_err_inf must be a finite float >= 0, got {max_err_inf!r}")
    tol = float(max_err_inf)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"max_err_inf must be a finite float >= 0, got {max_err_inf!r}")
    if ortho_frame.ndim != 2 or ortho_frame.shape[0] != ortho_frame.shape[1] or ortho_frame.shape[0] < 1:
        raise ValueError(f"ortho_frame must be a non-empty square 2D matrix, got {tuple(ortho_frame.shape)}")
    q64 = ortho_frame.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(q64).all().item()):
        raise ValueError("ortho_frame contains non-finite values")
    eye64 = torch.eye(int(q64.shape[0]), dtype=torch.float64)
    err = float((q64.T @ q64 - eye64).abs().max().item())
    if not math.isfinite(err) or err > tol:
        raise ValueError(f"ortho_frame failed orthonormality ||Q^T Q - I||_inf={err:.3e} > {tol:.3e}")
    return err


def apply_manifold_transform(
    images: Tensor,
    params: Tensor,
    manifold_name: str = "M_geom",
) -> Tensor:
    """Apply smooth differentiable 4D visual manifold warp psi(p; x) before encoder normalization."""
    if manifold_name not in MANIFOLD_BOUNDS:
        raise ValueError(f"Unsupported manifold {manifold_name!r}; expected one of {MANIFOLD_NAMES}")
    squeeze_batch = False
    if images.ndim == 3:
        x = images.unsqueeze(0)
        squeeze_batch = True
    elif images.ndim == 4:
        x = images
    else:
        raise ValueError(f"images must be 3D (C, H, W) or 4D (B, C, H, W), got {tuple(images.shape)}")

    if params.ndim == 1:
        p = params.unsqueeze(0)
        if int(x.shape[0]) > 1:
            p = p.expand(int(x.shape[0]), -1)
    elif params.ndim == 2:
        p = params
    else:
        raise ValueError(f"params must be 1D (4,) or 2D (B, 4), got {tuple(params.shape)}")
    if int(p.shape[1]) != 4 or int(p.shape[0]) != int(x.shape[0]):
        raise ValueError(f"incompatible images {tuple(x.shape)} and params {tuple(p.shape)}")

    x32 = x.to(dtype=torch.float32)
    p32 = p.to(device=x32.device, dtype=torch.float32)
    rot = p32[:, 0]
    scale = torch.exp(p32[:, 1])
    cos_r = torch.cos(rot)
    sin_r = torch.sin(rot)

    if manifold_name == "M_geom":
        tx = p32[:, 2]
        ty = p32[:, 3]
        row0 = torch.stack([scale * cos_r, -scale * sin_r, tx], dim=-1)
        row1 = torch.stack([scale * sin_r, scale * cos_r, ty], dim=-1)
        theta = torch.stack([row0, row1], dim=1)
        grid = F.affine_grid(theta, size=x32.size(), align_corners=False)
        out = F.grid_sample(x32, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    else:
        brightness_delta = p32[:, 2].view(-1, 1, 1, 1)
        contrast = torch.exp(p32[:, 3].view(-1, 1, 1, 1))
        zeros = torch.zeros_like(rot)
        row0 = torch.stack([scale * cos_r, -scale * sin_r, zeros], dim=-1)
        row1 = torch.stack([scale * sin_r, scale * cos_r, zeros], dim=-1)
        theta = torch.stack([row0, row1], dim=1)
        grid = F.affine_grid(theta, size=x32.size(), align_corners=False)
        warped = F.grid_sample(x32, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        out = (warped - 0.5) * contrast + 0.5 + brightness_delta

    return out.squeeze(0) if squeeze_batch else out


def pullback_metric_tensor(jacobian: np.ndarray | Tensor) -> np.ndarray:
    """Compute symmetrized fp64 pullback Riemannian metric tensor G = 0.5 * (J^T J + (J^T J)^T)."""
    j_np = jacobian.detach().cpu().numpy() if isinstance(jacobian, Tensor) else np.asarray(jacobian)
    j64 = np.asarray(j_np, dtype=np.float64)
    if j64.ndim != 2 or j64.shape[0] < 1 or j64.shape[1] < 1:
        raise ValueError(f"jacobian must be 2D non-empty (d, m), got {j64.shape}")
    if not bool(np.all(np.isfinite(j64))):
        raise ValueError("jacobian contains non-finite values")
    g = j64.T @ j64
    return 0.5 * (g + g.T)


def compute_tangent_basis(
    phi_fn: Callable[[Tensor], Tensor],
    p: Tensor,
    *,
    jac_mode: str = "jvp",
    fd_step: float = 1e-3,
) -> TangentBasisResult:
    """Compute fp32 pullback Jacobian J = d(phi)/dp, orthonormal tangent basis, and fp64 metric G = J^T J."""
    if jac_mode not in JAC_MODES:
        raise ValueError(f"Unsupported jac_mode {jac_mode!r}; expected one of {JAC_MODES}")
    if isinstance(fd_step, bool) or not isinstance(fd_step, (int, float)) or not math.isfinite(float(fd_step)) or float(fd_step) <= 0.0:
        raise ValueError(f"fd_step must be finite positive float, got {fd_step!r}")
    p32 = p.detach().to(dtype=torch.float32)
    if p32.ndim != 1 or int(p32.numel()) < 1:
        raise ValueError(f"p must be a 1D non-empty coordinate vector, got {tuple(p32.shape)}")
    m = int(p32.shape[0])

    def _flat_phi(coord: Tensor) -> Tensor:
        return phi_fn(coord).to(dtype=torch.float32).reshape(-1)

    cols: list[Tensor] = []
    with _exact_fp32_ad_context():
        if jac_mode == "jvp":
            y_out: Tensor | None = None
            for j in range(m):
                tangent = torch.zeros_like(p32)
                tangent[j] = 1.0
                y_j, dy_j = torch.func.jvp(_flat_phi, (p32,), (tangent,))
                if y_out is None:
                    y_out = y_j
                cols.append(dy_j)
            assert y_out is not None
        else:
            y_out = _flat_phi(p32)
            h = float(fd_step)
            for j in range(m):
                delta = torch.zeros_like(p32)
                delta[j] = h
                y_pos = _flat_phi(p32 + delta)
                y_neg = _flat_phi(p32 - delta)
                cols.append(((y_pos.double() - y_neg.double()) / (2.0 * h)).to(dtype=torch.float32))

    jac = torch.stack(cols, dim=1).to(dtype=torch.float32)
    if not bool(torch.isfinite(y_out).all().item()) or not bool(torch.isfinite(jac).all().item()):
        raise RuntimeError("Non-finite value encountered during pullback Jacobian computation")

    j64 = jac.detach().cpu().numpy().astype(np.float64, copy=False)
    u_mat, svals, _ = np.linalg.svd(j64, full_matrices=False)
    metric = pullback_metric_tensor(j64)
    return TangentBasisResult(
        primal=y_out.detach(),
        jacobian=jac.detach(),
        orthonormal_basis=u_mat,
        singular_values=svals,
        metric=metric,
    )


def _coerce_metric_matrix(obj: TangentBasisResult | np.ndarray | Tensor) -> np.ndarray:
    if isinstance(obj, TangentBasisResult):
        return np.asarray(obj.metric, dtype=np.float64)
    arr = obj.detach().cpu().numpy() if isinstance(obj, Tensor) else np.asarray(obj)
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
        raise ValueError(f"expected 2D metric or Jacobian matrix, got shape {mat.shape}")
    if mat.shape[0] != mat.shape[1]:
        return pullback_metric_tensor(mat)
    return mat


def compute_msa_distance(
    metric_a: TangentBasisResult | np.ndarray | Tensor,
    metric_b: TangentBasisResult | np.ndarray | Tensor,
    *,
    spd_eps: float = 0.0,
) -> dict[str, Any]:
    """Compute exact MSA v2 spectral-ratio distance d_MSA = 1 - sqrt(lam_min / lam_max) in fp64.

    Accepts either ``TangentBasisResult`` objects, square ``(m, m)`` pullback metric tensors,
    or rectangular ``(d, m)`` Jacobians (automatically converted via ``G = J^T J``).
    """
    if isinstance(spd_eps, bool) or not isinstance(spd_eps, (int, float)) or not math.isfinite(float(spd_eps)) or float(spd_eps) < 0.0:
        raise ValueError(f"spd_eps must be finite and >= 0.0, got {spd_eps!r}")
    a = _coerce_metric_matrix(metric_a)
    b = _coerce_metric_matrix(metric_b)
    if a.shape != b.shape or a.shape[0] != a.shape[1]:
        raise ValueError(f"metrics must be matching square matrices, got {a.shape} and {b.shape}")
    if not bool(np.all(np.isfinite(a))) or not bool(np.all(np.isfinite(b))):
        raise ValueError("metrics must contain only finite float64 entries")

    m = int(a.shape[0])
    a_sym = 0.5 * (a + a.T)
    b_sym = 0.5 * (b + b.T)
    if float(spd_eps) > 0.0:
        eye = np.eye(m, dtype=np.float64) * float(spd_eps)
        a_sym = a_sym + eye
        b_sym = b_sym + eye

    e1 = scipy_linalg.eigvalsh(a_sym)
    e2 = scipy_linalg.eigvalsh(b_sym)
    min_eig_a = float(e1[0])
    min_eig_b = float(e2[0])
    if min_eig_a <= 0.0 or min_eig_b <= 0.0:
        return {
            "valid": False,
            "singular_reason": "non_positive_eigenvalue",
            "d_msa": None,
            "sim_msa": None,
            "lambda_min": None,
            "lambda_max": None,
            "min_eig_a": min_eig_a,
            "min_eig_b": min_eig_b,
        }

    if np.array_equal(a_sym, b_sym):
        return {
            "valid": True,
            "singular_reason": None,
            "d_msa": 0.0,
            "sim_msa": 1.0,
            "lambda_min": 1.0,
            "lambda_max": 1.0,
            "min_eig_a": min_eig_a,
            "min_eig_b": min_eig_b,
        }

    try:
        lam = scipy_linalg.eigh(a_sym, b_sym, eigvals_only=True)
    except scipy_linalg.LinAlgError as exc:
        return {
            "valid": False,
            "singular_reason": f"eigh_linalg_error:{exc}",
            "d_msa": None,
            "sim_msa": None,
            "lambda_min": None,
            "lambda_max": None,
            "min_eig_a": min_eig_a,
            "min_eig_b": min_eig_b,
        }

    if not bool(np.all(np.isfinite(lam))):
        return {
            "valid": False,
            "singular_reason": "non_finite_generalized_eigenvalues",
            "d_msa": None,
            "sim_msa": None,
            "lambda_min": None,
            "lambda_max": None,
            "min_eig_a": min_eig_a,
            "min_eig_b": min_eig_b,
        }

    lam_min = float(lam[0])
    lam_max = float(lam[-1])
    if lam_min <= 0.0 or lam_max <= 0.0:
        return {
            "valid": False,
            "singular_reason": "non_positive_generalized_eigenvalue",
            "d_msa": None,
            "sim_msa": None,
            "lambda_min": lam_min,
            "lambda_max": lam_max,
            "min_eig_a": min_eig_a,
            "min_eig_b": min_eig_b,
        }

    ratio = min(1.0, max(0.0, lam_min / lam_max))
    sim_msa = float(math.sqrt(ratio))
    d_msa = float(1.0 - sim_msa)
    return {
        "valid": True,
        "singular_reason": None,
        "d_msa": d_msa,
        "sim_msa": sim_msa,
        "lambda_min": lam_min,
        "lambda_max": lam_max,
        "min_eig_a": min_eig_a,
        "min_eig_b": min_eig_b,
    }


def metric_self_isotropy(metric: np.ndarray | Tensor, *, spd_eps: float = 0.0) -> dict[str, Any]:
    """Compute metric self-isotropy iso(G) = 1 - d_MSA(G, I_m) = sqrt(lam_min(G) / lam_max(G))."""
    g = _coerce_metric_matrix(metric)
    eye = np.eye(g.shape[0], dtype=np.float64)
    res = compute_msa_distance(g, eye, spd_eps=spd_eps)
    return {
        "valid": res["valid"],
        "iso": res["sim_msa"],
        "d_msa_vs_identity": res["d_msa"],
        "min_eig": res["min_eig_a"],
    }


def compute_msa_over_manifold(
    phi_a: Callable[[Tensor], Tensor],
    phi_b: Callable[[Tensor], Tensor],
    points: Sequence[Tensor] | Tensor,
    *,
    jac_mode: str = "jvp",
    fd_step: float = 1e-3,
    spd_eps: float = 0.0,
) -> dict[str, Any]:
    """Evaluate mean and max MSA distance between two representations across manifold points."""
    point_list = [points[i] for i in range(int(points.shape[0]))] if isinstance(points, Tensor) else list(points)
    if not point_list:
        raise ValueError("points must be non-empty")
    valid_dists: list[float] = []
    valid_sims: list[float] = []
    n_singular = 0
    for p in point_list:
        tb_a = compute_tangent_basis(phi_a, p, jac_mode=jac_mode, fd_step=fd_step)
        tb_b = compute_tangent_basis(phi_b, p, jac_mode=jac_mode, fd_step=fd_step)
        res = compute_msa_distance(tb_a, tb_b, spd_eps=spd_eps)
        if res["valid"]:
            valid_dists.append(float(res["d_msa"]))
            valid_sims.append(float(res["sim_msa"]))
        else:
            n_singular += 1
    if not valid_dists:
        return {
            "n_points": len(point_list),
            "n_valid": 0,
            "n_singular": n_singular,
            "mean_d_msa": None,
            "max_d_msa": None,
            "mean_sim_msa": None,
        }
    return {
        "n_points": len(point_list),
        "n_valid": len(valid_dists),
        "n_singular": n_singular,
        "mean_d_msa": float(sum(valid_dists) / len(valid_dists)),
        "max_d_msa": float(max(valid_dists)),
        "mean_sim_msa": float(sum(valid_sims) / len(valid_sims)),
    }
