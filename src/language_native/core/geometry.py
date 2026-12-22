"""Closed-form linear maps (Bures-Wasserstein, Ridge, Procrustes), retrieval, CKA*, spectral diagnostics, 2AFC, and POPE calibration."""

from __future__ import annotations

from collections.abc import Sequence
import math
import random
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from language_native.core.math_upgrades import (
    build_mass_invariant_sdpa_mask,
    modality_attention_log_bias,
)

__all__ = [
    "DEFAULT_RIDGE_ALPHAS",
    "build_mass_invariant_sdpa_mask",
    "calibrate_pope_log_odds",
    "clustered_sign_flip_pvalue",
    "compute_2afc_and_delta_nll",
    "covariance_condition_number",
    "eval_retrieval_metrics",
    "fit_bures_wasserstein_map",
    "fit_procrustes_map",
    "fit_ridge_loocv",
    "foscttm_from_sim",
    "l2_center_l2",
    "linear_cka",
    "modality_attention_log_bias",
    "spectral_effective_rank",
    "spherical_cka_star",
]

DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = tuple(10.0 ** (k / 2.0) for k in range(-6, 15))
NORM_EPS = 1e-12
VAR_EPS = 1e-18


def _require_2d_finite(name: str, x: Tensor, min_rows: int = 1, min_cols: int = 1) -> Tensor:
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {tuple(x.shape)}")
    if x.shape[0] < min_rows or x.shape[1] < min_cols:
        raise ValueError(f"{name} shape {tuple(x.shape)} smaller than ({min_rows}, {min_cols})")
    xf = x.to(dtype=torch.float64)
    if not torch.isfinite(xf).all():
        raise ValueError(f"{name} contains non-finite values")
    return xf


def _require_same_device(*pairs: tuple[str, Tensor]) -> torch.device:
    dev = pairs[0][1].device
    for name, t in pairs[1:]:
        if t.device != dev:
            raise ValueError(f"{name} on {t.device}, expected {dev}")
    return dev


def _require_row_norms(name: str, x: Tensor) -> Tensor:
    norms = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    if float(norms.min().item()) <= NORM_EPS:
        raise ValueError(f"{name} has row with norm <= {NORM_EPS}")
    return norms


def _top_k_right_svd(a: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Compute top-k (singular_values, Vh) via Gram eigh when well-conditioned, else exact SVD."""
    n, d = a.shape
    if min(n, d) >= 32 and k <= min(n, d):
        if n >= d:
            eigvals, vecs = torch.linalg.eigh(a.T @ a)
            top_eigs = eigvals[-k:].flip(0)
            if float(top_eigs[0].item()) > 0.0 and float(top_eigs[-1].item()) > 1e-10 * float(top_eigs[0].item()):
                return torch.sqrt(top_eigs), vecs[:, -k:].flip(1).T
        else:
            eigvals, vecs = torch.linalg.eigh(a @ a.T)
            top_eigs = eigvals[-k:].flip(0)
            if float(top_eigs[0].item()) > 0.0 and float(top_eigs[-1].item()) > 1e-10 * float(top_eigs[0].item()):
                s = torch.sqrt(top_eigs)
                u_k = vecs[:, -k:].flip(1)
                return s, (u_k.T @ a) / s[:, None]
    _, s, vh = torch.linalg.svd(a, full_matrices=False)
    return s[:k], vh[:k]


def _recall_from_sim(sim: Tensor, k: int) -> tuple[float, float, float]:
    n = sim.shape[0]
    eff_k = min(k, n)
    diag = sim.diag()
    row_rank = (sim > diag[:, None]).sum(dim=1) + (sim == diag[:, None]).sum(dim=1) - 1
    col_rank = (sim > diag[None, :]).sum(dim=0) + (sim == diag[None, :]).sum(dim=0) - 1
    r_i2t = float((row_rank < eff_k).to(torch.float64).mean().item())
    r_t2i = float((col_rank < eff_k).to(torch.float64).mean().item())
    return r_i2t, r_t2i, 0.5 * (r_i2t + r_t2i)


def l2_center_l2(x: Tensor, mean: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """L2-normalize rows, subtract mean, and L2-normalize again."""
    xf = _require_2d_finite("x", x, min_rows=2, min_cols=1)
    norms = _require_row_norms("x", xf)
    x_unit = xf / norms
    if mean is None:
        mu = x_unit.mean(dim=0, keepdim=True)
    else:
        if mean.ndim == 1:
            mu = mean.to(dtype=torch.float64, device=xf.device).unsqueeze(0)
        elif mean.ndim == 2 and mean.shape == (1, xf.shape[1]):
            mu = mean.to(dtype=torch.float64, device=xf.device)
        else:
            raise ValueError(f"mean must have shape ({xf.shape[1]},) or (1, {xf.shape[1]}), got {tuple(mean.shape)}")
        if not torch.isfinite(mu).all():
            raise ValueError("mean contains non-finite values")
    centered = x_unit - mu
    c_norms = _require_row_norms("centered", centered)
    return centered / c_norms, mu.squeeze(0)


def fit_ridge_loocv(
    x_train: Tensor,
    y_train: Tensor,
    alphas: Sequence[float] | None = None,
) -> dict[str, object]:
    """Closed-form ridge regression with exact leave-one-out cross-validation."""
    xf = _require_2d_finite("x_train", x_train, min_rows=3, min_cols=1)
    yf = _require_2d_finite("y_train", y_train, min_rows=3, min_cols=1)
    _require_same_device(("x_train", xf), ("y_train", yf))
    if xf.shape[0] != yf.shape[0]:
        raise ValueError(f"row mismatch: x_train={xf.shape[0]}, y_train={yf.shape[0]}")

    grid_raw = DEFAULT_RIDGE_ALPHAS if alphas is None else list(alphas)
    if len(grid_raw) == 0:
        raise ValueError("alphas must be non-empty")
    grid: list[float] = []
    for a in grid_raw:
        if isinstance(a, bool):
            raise ValueError(f"invalid alpha {a!r}")
        af = float(a)
        if not (math.isfinite(af) and af > 0.0):
            raise ValueError(f"alpha must be finite and > 0, got {a!r}")
        grid.append(af)

    n = xf.shape[0]
    x_mean = xf.mean(dim=0)
    y_mean = yf.mean(dim=0)
    xc = xf - x_mean
    yc = yf - y_mean

    u, s, vh = torch.linalg.svd(xc, full_matrices=False)
    s2 = s * s
    u2 = u * u
    ut_yc = u.T @ yc

    best_alpha = grid[0]
    best_mse = math.inf
    for af in grid:
        filt = s2 / (s2 + af)
        hat = (1.0 / n) + (u2 * filt[None, :]).sum(dim=1)
        one_minus_h = 1.0 - hat
        if float(one_minus_h.min().item()) <= NORM_EPS:
            raise ValueError(f"unit leverage guard triggered for alpha={af}")
        yc_hat = u @ (filt[:, None] * ut_yc)
        loo_err = (yc - yc_hat) / one_minus_h[:, None]
        mse = float((loo_err * loo_err).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_alpha = af

    w = vh.T @ ((s / (s2 + best_alpha))[:, None] * ut_yc)
    bias = y_mean - x_mean @ w
    return {
        "W": w,
        "bias": bias,
        "alpha": float(best_alpha),
        "loo_mse": float(best_mse),
    }


def fit_procrustes_map(
    x_train: Tensor,
    y_train: Tensor,
    pca_dim: int | None = None,
) -> dict[str, object]:
    """Closed-form orthogonal Procrustes rotation + global Frobenius scale."""
    xf = _require_2d_finite("x_train", x_train, min_rows=2, min_cols=1)
    yf = _require_2d_finite("y_train", y_train, min_rows=2, min_cols=1)
    _require_same_device(("x_train", xf), ("y_train", yf))
    if xf.shape[0] != yf.shape[0]:
        raise ValueError(f"row mismatch: x_train={xf.shape[0]}, y_train={yf.shape[0]}")

    n, d_x = xf.shape
    d_y = yf.shape[1]
    x_mean = xf.mean(dim=0)
    y_mean = yf.mean(dim=0)
    xc = xf - x_mean
    yc = yf - y_mean
    x_fro = float(torch.linalg.matrix_norm(xc, ord="fro").item())
    y_fro = float(torch.linalg.matrix_norm(yc, ord="fro").item())
    if x_fro <= NORM_EPS or y_fro <= NORM_EPS:
        raise ValueError("x_train and y_train must both have positive variance")

    if pca_dim is not None:
        if isinstance(pca_dim, bool) or not isinstance(pca_dim, int) or pca_dim < 1:
            raise ValueError(f"pca_dim must be int >= 1, got {pca_dim!r}")
        max_k = min(n - 1, d_x, d_y)
        if pca_dim > max_k:
            raise ValueError(f"pca_dim={pca_dim} exceeds max allowed {max_k}")
        _, vh_x = _top_k_right_svd(xc, pca_dim)
        _, vh_y = _top_k_right_svd(yc, pca_dim)
        vx = vh_x.T
        vy = vh_y.T
        xk = xc @ vx
        yk = yc @ vy
        u_q, _, vh_q = torch.linalg.svd(xk.T @ yk, full_matrices=False)
        q = u_q @ vh_q
        rot = vx @ q @ vy.T
        rot_fro = float(torch.linalg.matrix_norm(xk @ q, ord="fro").item())
        tgt_fro = y_fro
    else:
        u_r, _, vh_r = torch.linalg.svd(xc.T @ yc, full_matrices=False)
        rot = u_r @ vh_r
        rot_fro = float(torch.linalg.matrix_norm(xc @ rot, ord="fro").item())
        tgt_fro = y_fro

    if rot_fro <= NORM_EPS:
        raise ValueError("rotated source features have near-zero spread")
    scale = tgt_fro / rot_fro
    w = rot * scale
    bias = y_mean - x_mean @ w
    train_mse = float(((yc - xc @ w) ** 2).mean().item())
    train_r2 = 1.0 - float(((yc - xc @ w) ** 2).sum().item()) / (y_fro * y_fro)
    return {
        "W": w,
        "R": rot,
        "bias": bias,
        "scale": float(scale),
        "raw_fro_ratio": float(y_fro / x_fro),
        "pca_dim": None if pca_dim is None else int(pca_dim),
        "train_mse": train_mse,
        "train_r2": float(train_r2),
    }


def fit_bures_wasserstein_map(
    x_train: Tensor,
    y_train: Tensor,
    ridge_rels: Sequence[float] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0),
    val_frac: float = 0.1,
    seed: int = 42,
) -> dict[str, object]:
    """Closed-form CCA-Procrustes covariance-matching linear map ``W_BW`` (Section 2.3).

    Computes ``W_BW = (Sigma_x + tau_x I)^(-1/2) U V^T Sigma_y^(1/2)`` with
    ``tau_x = lambda_rel * mean(lambda_x)`` and ``tau_y = 1e-4 * mean(lambda_y)``.
    When ``ridge_rels`` has multiple candidates, ``lambda_rel`` is chosen by maximizing
    held-out cosine similarity on a ``val_frac`` split, then refitted on all samples.
    """
    xf = _require_2d_finite("x_train", x_train, min_rows=16, min_cols=1)
    yf = _require_2d_finite("y_train", y_train, min_rows=16, min_cols=1)
    _require_same_device(("x_train", xf), ("y_train", yf))
    if xf.shape[0] != yf.shape[0]:
        raise ValueError(f"row mismatch: x_train={xf.shape[0]}, y_train={yf.shape[0]}")
    rels = [float(r) for r in ridge_rels]
    if not rels or any(r <= 0.0 or not math.isfinite(r) for r in rels):
        raise ValueError(f"ridge_rels must contain positive finite floats, got {ridge_rels!r}")
    if not (isinstance(val_frac, float) and 0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must be float in (0, 1), got {val_frac!r}")

    xd = xf.to(dtype=torch.float64)
    yd = yf.to(dtype=torch.float64)
    n = int(xd.shape[0])

    def _decompose(x_mat: Tensor, y_mat: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, tuple[Tensor, Tensor]]:
        mx = x_mat.mean(dim=0)
        my = y_mat.mean(dim=0)
        xc = x_mat - mx
        yc = y_mat - my
        denom = float(max(1, x_mat.shape[0] - 1))
        cx = (xc.T @ xc) / denom
        cy = (yc.T @ yc) / denom
        cxy = (xc.T @ yc) / denom
        lx, qx = torch.linalg.eigh(cx)
        ly, qy = torch.linalg.eigh(cy)
        lx = lx.clamp_min(0.0)
        ly = ly.clamp_min(0.0)
        if float(lx.sum().item()) <= VAR_EPS or float(ly.sum().item()) <= VAR_EPS:
            raise ValueError("x_train and y_train must both have positive variance")
        return mx, my, cx, cy, cxy, lx, qx, (ly, qy)

    def _solve_from_eig(
        mx: Tensor,
        my: Tensor,
        cxy: Tensor,
        lx: Tensor,
        qx: Tensor,
        ly: Tensor,
        qy: Tensor,
        rel: float,
    ) -> tuple[Tensor, Tensor]:
        mean_lx = float(lx.mean().item())
        mean_ly = float(ly.mean().item())
        tau_x = rel * max(mean_lx, 1e-12)
        tau_y = 1e-4 * max(mean_ly, 1e-12)
        sx_inv_sqrt = (qx * (lx + tau_x).rsqrt()[None, :]) @ qx.T
        sy_inv_sqrt = (qy * (ly + tau_y).rsqrt()[None, :]) @ qy.T
        sy_sqrt = (qy * ly.sqrt()[None, :]) @ qy.T
        u_r, _, vh_r = torch.linalg.svd(sx_inv_sqrt @ cxy @ sy_inv_sqrt, full_matrices=False)
        rot = u_r @ vh_r
        w = sx_inv_sqrt @ rot @ sy_sqrt
        b = my - mx @ w
        return w, b

    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n, generator=g).to(device=xd.device)
    n_val = max(4, min(n - 8, int(round(n * val_frac))))
    xva, yva = xd[perm[:n_val]], yd[perm[:n_val]]
    xtr, ytr = xd[perm[n_val:]], yd[perm[n_val:]]

    mx_tr, my_tr, _, _, cxy_tr, lx_tr, qx_tr, (ly_tr, qy_tr) = _decompose(xtr, ytr)
    best_rel = rels[0]
    best_val_cos = -math.inf
    for rel in rels:
        w_cand, b_cand = _solve_from_eig(mx_tr, my_tr, cxy_tr, lx_tr, qx_tr, ly_tr, qy_tr, rel)
        pred_va = xva @ w_cand + b_cand
        val_cos = float(F.cosine_similarity(pred_va, yva, dim=-1).mean().item())
        if val_cos > best_val_cos:
            best_val_cos = val_cos
            best_rel = rel

    mx_all, my_all, cx_all, cy_all, cxy_all, lx_all, qx_all, (ly_all, qy_all) = _decompose(xd, yd)
    w_all, b_all = _solve_from_eig(mx_all, my_all, cxy_all, lx_all, qx_all, ly_all, qy_all, best_rel)

    pred_all = xd @ w_all + b_all
    yc_all = yd - my_all
    y_fro_sq = float((yc_all * yc_all).sum().item())
    resid_sq = float(((yd - pred_all) ** 2).sum().item())
    pred_cov = w_all.T @ cx_all @ w_all
    cov_rel_err = float(
        torch.linalg.matrix_norm(pred_cov - cy_all, ord="fro").item()
        / max(NORM_EPS, float(torch.linalg.matrix_norm(cy_all, ord="fro").item()))
    )
    return {
        "W": w_all.to(dtype=xf.dtype),
        "bias": b_all.to(dtype=xf.dtype),
        "ridge_rel": float(best_rel),
        "val_cos": float(best_val_cos),
        "cov_rel_err": float(cov_rel_err),
        "train_mse": float(resid_sq / float(yd.numel())),
        "train_r2": float(1.0 - resid_sq / max(VAR_EPS, y_fro_sq)),
    }


def foscttm_from_sim(sim: Tensor) -> float:
    """Fraction of samples closer than the true match (bidirectional mean)."""
    sf = _require_2d_finite("sim", sim, min_rows=2, min_cols=2)
    if sf.shape[0] != sf.shape[1]:
        raise ValueError(f"sim must be square, got {tuple(sf.shape)}")
    n = sf.shape[0]
    diag = sf.diag()
    off = ~torch.eye(n, dtype=torch.bool, device=sf.device)
    row = (((sf > diag[:, None]).to(torch.float64) + 0.5 * (sf == diag[:, None]).to(torch.float64)) * off).sum(dim=1) / (n - 1)
    col = (((sf > diag[None, :]).to(torch.float64) + 0.5 * (sf == diag[None, :]).to(torch.float64)) * off).sum(dim=0) / (n - 1)
    return float(0.5 * (row.mean().item() + col.mean().item()))


def eval_retrieval_metrics(y_pred: Tensor, y_true: Tensor) -> dict[str, float]:
    """Evaluate paired zero-pair retrieval, rank statistics, centered cosine, and cosine gap."""
    pf = _require_2d_finite("y_pred", y_pred, min_rows=2, min_cols=1)
    tf = _require_2d_finite("y_true", y_true, min_rows=2, min_cols=1)
    _require_same_device(("y_pred", pf), ("y_true", tf))
    if pf.shape != tf.shape:
        raise ValueError(f"shape mismatch: y_pred={tuple(pf.shape)} vs y_true={tuple(tf.shape)}")

    p_norms = _require_row_norms("y_pred", pf)
    t_norms = _require_row_norms("y_true", tf)
    tc = tf - tf.mean(dim=0, keepdim=True)
    pc = pf - pf.mean(dim=0, keepdim=True)
    denom = float((tc * tc).sum().item())
    if denom <= VAR_EPS:
        raise ValueError("y_true has zero variance")
    r2 = 1.0 - float(((tf - pf) ** 2).sum().item()) / denom

    sim = (pf / p_norms) @ (tf / t_norms).T
    n = int(sim.shape[0])
    diag = sim.diag()
    mean_cos = float(diag.mean().item())
    off_mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
    off_mean = float(sim[off_mask].mean().item())
    cosine_gap = mean_cos - off_mean

    pc_norms = torch.linalg.vector_norm(pc, dim=1, keepdim=True)
    tc_norms = torch.linalg.vector_norm(tc, dim=1, keepdim=True)
    if float(pc_norms.min().item()) > NORM_EPS and float(tc_norms.min().item()) > NORM_EPS:
        centered_cos = float(((pc / pc_norms) * (tc / tc_norms)).sum(dim=1).mean().item())
    else:
        centered_cos = 0.0

    # 1-indexed pessimistic tie ranks (consistent with _recall_from_sim) and exact sample median.
    row_ranks = ((sim > diag[:, None]).sum(dim=1) + (sim == diag[:, None]).sum(dim=1)).to(torch.float64)
    col_ranks = ((sim > diag[None, :]).sum(dim=0) + (sim == diag[None, :]).sum(dim=0)).to(torch.float64)
    median_rank = 0.5 * (
        float(torch.quantile(row_ranks, 0.5).item()) + float(torch.quantile(col_ranks, 0.5).item())
    )
    mean_rank = 0.5 * (float(row_ranks.mean().item()) + float(col_ranks.mean().item()))

    foscttm = foscttm_from_sim(sim)
    r1_i2t, r1_t2i, r1 = _recall_from_sim(sim, 1)
    r5_i2t, r5_t2i, r5 = _recall_from_sim(sim, 5)
    r10_i2t, r10_t2i, r10 = _recall_from_sim(sim, 10)
    return {
        "r2": float(r2),
        "mean_cos": mean_cos,
        "diag_cos": mean_cos,
        "centered_cos": centered_cos,
        "cosine_gap": float(cosine_gap),
        "foscttm": foscttm,
        "r1_i2t": r1_i2t,
        "r1_t2i": r1_t2i,
        "r1": r1,
        "r5_i2t": r5_i2t,
        "r5_t2i": r5_t2i,
        "r5": r5,
        "r10_i2t": r10_i2t,
        "r10_t2i": r10_t2i,
        "r10": r10,
        "median_rank": float(median_rank),
        "mean_rank": float(mean_rank),
    }


def linear_cka(x: Tensor, y: Tensor) -> float:
    """Centered linear CKA in fp64 (Kornblith et al., 2019)."""
    xf = _require_2d_finite("x", x, min_rows=2, min_cols=1)
    yf = _require_2d_finite("y", y, min_rows=2, min_cols=1)
    _require_same_device(("x", xf), ("y", yf))
    if xf.shape[0] != yf.shape[0]:
        raise ValueError(f"row mismatch: x={xf.shape[0]}, y={yf.shape[0]}")
    xc = xf - xf.mean(dim=0, keepdim=True)
    yc = yf - yf.mean(dim=0, keepdim=True)
    cross = torch.linalg.matrix_norm(xc.T @ yc, ord="fro") ** 2
    norm_x = torch.linalg.matrix_norm(xc.T @ xc, ord="fro")
    norm_y = torch.linalg.matrix_norm(yc.T @ yc, ord="fro")
    denom = float((norm_x * norm_y).item())
    if denom <= VAR_EPS:
        raise ValueError("linear_cka requires both x and y to have positive variance")
    return float(min(max(float(cross.item()) / denom, 0.0), 1.0))


def _unbiased_hsic_from_grams(k_mat: Tensor, l_mat: Tensor) -> float:
    """Song et al. (2012) exact O(N^2) unbiased HSIC U-statistic in fp64."""
    n = int(k_mat.shape[0])
    if n < 4:
        raise ValueError(f"unbiased HSIC requires N >= 4, got {n}")
    k_tilde = k_mat.clone()
    l_tilde = l_mat.clone()
    k_tilde.fill_diagonal_(0.0)
    l_tilde.fill_diagonal_(0.0)
    tr_kl = float((k_tilde * l_tilde).sum().item())
    row_k = k_tilde.sum(dim=1)
    row_l = l_tilde.sum(dim=1)
    term_prod = float((row_k.sum() * row_l.sum()).item()) / float((n - 1) * (n - 2))
    term_cross = (2.0 / float(n - 2)) * float((row_k * row_l).sum().item())
    return float((tr_kl + term_prod - term_cross) / float(n * (n - 3)))


def spherical_cka_star(
    x: Tensor,
    y_views: Tensor,
    *,
    top_r: int | None = None,
    normalize_rows: bool = True,
) -> dict[str, float | None]:
    """Reliability-corrected spherical CKA* (Kutlu et al., 2026) with optional top-r PCA on ``x``.

    Args:
        x: Feature matrix ``(N, D_x)`` with ``N >= 4``.
        y_views: Multi-view reference matrix ``(N, M, D_y)`` with ``M >= 2`` views per stimulus.
        top_r: Optional positive integer retaining top-``top_r`` principal components of ``x``
            after optional row-L2 normalization (Appendix J).
        normalize_rows: When True (default, spherical CKA*), L2-normalizes each row of ``x`` and
            each view in ``y_views`` before computing unbiased linear HSIC.
    """
    xf = _require_2d_finite("x", x, min_rows=4, min_cols=1)
    if y_views.ndim != 3:
        raise ValueError(f"y_views must be 3D (N, M, D_y), got {tuple(y_views.shape)}")
    yf = y_views.to(dtype=torch.float64)
    if not torch.isfinite(yf).all():
        raise ValueError("y_views contains non-finite values")
    _require_same_device(("x", xf), ("y_views", yf))
    n, m_views, _ = yf.shape
    if xf.shape[0] != n:
        raise ValueError(f"row mismatch: x={xf.shape[0]}, y_views={n}")
    if m_views < 2:
        raise ValueError(f"spherical_cka_star requires M >= 2 reference views, got {m_views}")

    if normalize_rows:
        x_work = xf / _require_row_norms("x", xf)
        y_norms = torch.linalg.vector_norm(yf, dim=-1, keepdim=True)
        if float(y_norms.min().item()) <= NORM_EPS:
            raise ValueError(f"y_views has row with norm <= {NORM_EPS}")
        y_work = yf / y_norms
    else:
        x_work = xf
        y_work = yf

    if top_r is not None:
        if isinstance(top_r, bool) or not isinstance(top_r, int) or top_r < 1:
            raise ValueError(f"top_r must be int >= 1, got {top_r!r}")
        k_eff = min(top_r, int(x_work.shape[0]) - 1, int(x_work.shape[1]))
        xc = x_work - x_work.mean(dim=0, keepdim=True)
        _, vh = _top_k_right_svd(xc, k_eff)
        x_work = xc @ vh.T

    k_x = x_work @ x_work.T
    l_views = [y_work[:, a, :] @ y_work[:, a, :].T for a in range(m_views)]

    hsic_x = _unbiased_hsic_from_grams(k_x, k_x)
    hsic_cross = sum(_unbiased_hsic_from_grams(k_x, l_a) for l_a in l_views) / float(m_views)
    hsic_y_obs = sum(_unbiased_hsic_from_grams(l_a, l_a) for l_a in l_views) / float(m_views)

    pair_sum = 0.0
    n_pairs = 0
    for a in range(m_views):
        for b in range(a + 1, m_views):
            pair_sum += _unbiased_hsic_from_grams(l_views[a], l_views[b])
            n_pairs += 1
    hsic_y_signal = pair_sum / float(n_pairs)

    # Guard against fp64 cancellation noise on constant/degenerate Gram matrices.
    x_var = float((x_work - x_work.mean(dim=0, keepdim=True)).pow(2).sum().item())
    y_var = float((y_work - y_work.mean(dim=0, keepdim=True)).pow(2).sum().item())
    k_scale = float((k_x * k_x).mean().item())
    l_scale = sum(float((l_a * l_a).mean().item()) for l_a in l_views) / float(m_views)
    tol_x = max(VAR_EPS, 1e-12 * k_scale)
    tol_y = max(VAR_EPS, 1e-12 * l_scale)
    x_valid = (x_var > VAR_EPS) and (hsic_x > tol_x)
    y_obs_valid = (y_var > VAR_EPS) and (hsic_y_obs > tol_y)
    y_sig_valid = (y_var > VAR_EPS) and (hsic_y_signal > tol_y)

    rel_ratio = (hsic_y_signal / hsic_y_obs) if y_obs_valid else None
    raw_cka = (
        hsic_cross / math.sqrt(hsic_x * hsic_y_obs)
        if (x_valid and y_obs_valid)
        else None
    )
    cka_star = (
        hsic_cross / math.sqrt(hsic_x * hsic_y_signal)
        if (x_valid and y_sig_valid)
        else None
    )
    return {
        "cka_star": None if cka_star is None else float(cka_star),
        "raw_cka": None if raw_cka is None else float(raw_cka),
        "hsic_cross": float(hsic_cross),
        "hsic_x": float(hsic_x),
        "hsic_y_signal": float(hsic_y_signal),
        "text_reliability_ratio": None if rel_ratio is None else float(rel_ratio),
    }


def spectral_effective_rank(x: Tensor, *, center: bool = True) -> float:
    """Roy-Vetterli spectral effective rank ``exp(H_spec)`` of squared singular values in fp64."""
    xf = _require_2d_finite("x", x, min_rows=2, min_cols=1)
    mat = xf - xf.mean(dim=0, keepdim=True) if center else xf
    s = torch.linalg.svdvals(mat)
    s2 = s * s
    total = float(s2.sum().item())
    if total <= VAR_EPS:
        return 0.0
    p = s2 / total
    p_pos = p[p > 0.0]
    entropy = -float((p_pos * torch.log(p_pos)).sum().item())
    return float(math.exp(entropy))


def covariance_condition_number(x: Tensor, *, delta: float = 0.0) -> float:
    """Condition number ``lambda_max / lambda_min`` of the empirical covariance matrix in fp64."""
    xf = _require_2d_finite("x", x, min_rows=2, min_cols=1)
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(float(delta)) or delta < 0.0:
        raise ValueError(f"delta must be finite >= 0, got {delta!r}")
    xc = xf - xf.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / float(xf.shape[0])
    if delta > 0.0:
        cov = cov + float(delta) * torch.eye(cov.shape[0], dtype=torch.float64, device=cov.device)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    lam_max = float(eigvals[-1].item())
    lam_min = float(eigvals[0].item())
    if lam_max <= 0.0:
        raise ValueError("covariance matrix is identically zero")
    if lam_min <= 0.0:
        return float("inf")
    return float(lam_max / lam_min)


def compute_2afc_and_delta_nll(
    nll_aligned: Sequence[float] | Tensor,
    nll_mismatched: Sequence[float] | Tensor,
) -> dict[str, float | int]:
    """Compute decoding-free ``Delta_NLL = NLL_mismatched - NLL_aligned`` and 2AFC accuracy (Section 3)."""
    a = torch.as_tensor(nll_aligned, dtype=torch.float64).reshape(-1)
    m = torch.as_tensor(nll_mismatched, dtype=torch.float64).reshape(-1)
    if a.numel() == 0 or a.shape != m.shape:
        raise ValueError(f"nll_aligned {tuple(a.shape)} and nll_mismatched {tuple(m.shape)} must be non-empty and equal length")
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(m).all()):
        raise ValueError("NLL inputs must contain only finite values")
    deltas = m - a
    n = int(deltas.numel())
    n_wins = int((deltas > 0.0).sum().item())
    n_losses = int((deltas < 0.0).sum().item())
    n_ties = n - n_wins - n_losses
    return {
        "n_items": n,
        "delta_nll": float(deltas.mean().item()),
        "two_afc": float(n_wins / float(n)),
        "n_wins": n_wins,
        "n_losses": n_losses,
        "n_ties": n_ties,
    }


def calibrate_pope_log_odds(
    log_odds_aligned: Sequence[float] | Tensor,
    *,
    log_odds_text: Sequence[float] | Tensor | None = None,
    log_odds_vis: Sequence[float] | Tensor | None = None,
    log_odds_mismatched: Sequence[float] | Tensor | None = None,
) -> dict[str, Any]:
    """Label-free POPE yes/no log-odds calibration (Appendix G, Table S24).

    Centers yes-no log-odds ``m(x)`` relative to the pure-text centroid, visual centroid,
    mismatched-input mean, and sample median without using ground-truth test labels.
    """
    al = torch.as_tensor(log_odds_aligned, dtype=torch.float64).reshape(-1)
    if al.numel() == 0 or not bool(torch.isfinite(al).all()):
        raise ValueError("log_odds_aligned must be non-empty and finite")

    median_thr = float(torch.quantile(al, 0.5).item())
    out: dict[str, Any] = {
        "median_threshold": median_thr,
        "median_calibrated": (al - median_thr).tolist(),
    }
    if log_odds_text is not None:
        txt = torch.as_tensor(log_odds_text, dtype=torch.float64).reshape(-1)
        if txt.shape != al.shape or not bool(torch.isfinite(txt).all()):
            raise ValueError("log_odds_text must match log_odds_aligned shape and be finite")
        out["vs_text"] = (al - txt).tolist()
    if log_odds_vis is not None:
        vis = torch.as_tensor(log_odds_vis, dtype=torch.float64).reshape(-1)
        if vis.shape != al.shape or not bool(torch.isfinite(vis).all()):
            raise ValueError("log_odds_vis must match log_odds_aligned shape and be finite")
        out["vs_vis"] = (al - vis).tolist()
    if log_odds_mismatched is not None:
        mm = torch.as_tensor(log_odds_mismatched, dtype=torch.float64).reshape(-1)
        if mm.numel() == 0 or not bool(torch.isfinite(mm).all()):
            raise ValueError("log_odds_mismatched must be non-empty and finite")
        mm_thr = float(mm.mean().item())
        out["mismatched_threshold"] = mm_thr
        out["mismatched_calibrated"] = (al - mm_thr).tolist()
    return out


def clustered_sign_flip_pvalue(
    cluster_deltas: Sequence[float] | Tensor,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    exact_max_clusters: int = 20,
) -> float:
    """Two-sided stimulus-clustered sign-flip permutation p-value (Appendix C).

    Uses exact enumeration over all ``2^m`` sign assignments when the number of non-zero
    cluster deltas ``m <= exact_max_clusters``, and Monte Carlo sign flips with ``+1``
    Phipson-Smyth smoothing otherwise.
    """
    vals = torch.as_tensor(cluster_deltas, dtype=torch.float64).reshape(-1)
    if vals.numel() == 0 or not bool(torch.isfinite(vals).all()):
        raise ValueError("cluster_deltas must be non-empty and finite")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError(f"n_resamples must be int >= 1, got {n_resamples!r}")
    if isinstance(exact_max_clusters, bool) or not isinstance(exact_max_clusters, int) or exact_max_clusters < 0:
        raise ValueError(f"exact_max_clusters must be int >= 0, got {exact_max_clusters!r}")

    nz = [float(v) for v in vals.tolist() if v != 0.0]
    m = len(nz)
    if m == 0:
        return 1.0
    obs = abs(sum(nz))
    tol = 1e-12 * sum(abs(v) for v in nz)

    if m <= exact_max_clusters:
        total = 1 << m
        extreme = 0
        for mask in range(total):
            s = 0.0
            for idx, v in enumerate(nz):
                s += v if ((mask >> idx) & 1) else -v
            if abs(s) + tol >= obs:
                extreme += 1
        return float(extreme / float(total))

    rng = random.Random(int(seed))
    extreme = 0
    for _ in range(n_resamples):
        s = 0.0
        for v in nz:
            s += v if rng.getrandbits(1) else -v
        if abs(s) + tol >= obs:
            extreme += 1
    return float((extreme + 1) / float(n_resamples + 1))
