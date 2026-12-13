"""GPU-native tensor geometry, RMT spectral CCA, token variance decomposition, MaxSim, and PORTAL audit."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "DEFAULT_RIDGE_ALPHAS",
    "l2_center_l2",
    "rmt_edge",
    "rmt_rc",
    "rmt_gamma",
    "rmt_invert_gamma",
    "shared_subspace_cca",
    "shared_variance_share",
    "fit_ridge_loocv",
    "fit_rescaled_ridge_loocv",
    "fit_procrustes_map",
    "fit_bures_wasserstein_map",
    "fit_mlp_map",
    "fit_seq_map",
    "foscttm_from_sim",
    "eval_retrieval_metrics",
    "token_dispersion_stats",
    "token_variance_decomposition",
    "token_maxsim_alignment",
    "portal_audit",
    "fit_portal_map",
    "text_bridge_eval",
    "modality_attention_log_bias",
    "build_mass_invariant_sdpa_mask",
]

DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = tuple(10.0 ** (k / 2.0) for k in range(-6, 15))
NORM_EPS = 1e-12
VAR_EPS = 1e-18
ORTHO_TOL = 1e-4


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


def _require_unit_basis(name: str, u: Tensor, dim: int, device: torch.device) -> Tensor:
    if u.ndim != 2 or u.shape[0] != dim:
        raise ValueError(f"{name} must have shape ({dim}, K), got {tuple(u.shape)}")
    if u.device != device:
        raise ValueError(f"{name} on {u.device}, expected {device}")
    uf = u.to(dtype=torch.float64)
    if not torch.isfinite(uf).all():
        raise ValueError(f"{name} contains non-finite values")
    k = uf.shape[1]
    if k > 0:
        eye = torch.eye(k, dtype=torch.float64, device=device)
        if float((uf.T @ uf - eye).abs().max().item()) > ORTHO_TOL:
            raise ValueError(f"{name} columns are not orthonormal within {ORTHO_TOL}")
    return uf


def _require_row_norms(name: str, x: Tensor) -> Tensor:
    norms = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    if float(norms.min().item()) <= NORM_EPS:
        raise ValueError(f"{name} has row with norm <= {NORM_EPS}")
    return norms


def _check_rmt_aspect(c1: float, c2: float) -> tuple[float, float]:
    if isinstance(c1, bool) or isinstance(c2, bool):
        raise ValueError("c1 and c2 must be floats")
    a, b = float(c1), float(c2)
    if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0 and a + b < 1.0):
        raise ValueError(f"need finite c1 > 0, c2 > 0, c1 + c2 < 1; got {c1}, {c2}")
    return a, b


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
    i2t = float((row_rank < eff_k).to(torch.float64).mean().item())
    t2i = float((col_rank < eff_k).to(torch.float64).mean().item())
    return i2t, t2i, 0.5 * (i2t + t2i)


def l2_center_l2(x: Tensor, mean: Tensor | None = None) -> tuple[Tensor, Tensor]:
    xf = _require_2d_finite("x", x, min_rows=1, min_cols=1)
    x1 = xf / _require_row_norms("x", xf)
    if mean is None:
        m = x1.mean(dim=0)
    else:
        if mean.ndim != 1 or mean.shape[0] != xf.shape[1]:
            raise ValueError(f"mean must have shape ({xf.shape[1]},), got {tuple(mean.shape)}")
        m = mean.to(dtype=torch.float64, device=xf.device)
        if not torch.isfinite(m).all():
            raise ValueError("mean contains non-finite values")
    xc = x1 - m
    x2 = xc / _require_row_norms("centered x", xc)
    return x2, m


def rmt_edge(c1: float, c2: float) -> float:
    a, b = _check_rmt_aspect(c1, c2)
    return float((math.sqrt(a * (1.0 - b)) + math.sqrt(b * (1.0 - a))) ** 2)


def rmt_rc(c1: float, c2: float) -> float:
    a, b = _check_rmt_aspect(c1, c2)
    return float(math.sqrt(a * b / ((1.0 - a) * (1.0 - b))))


def rmt_gamma(r: float, c1: float, c2: float) -> float:
    a, b = _check_rmt_aspect(c1, c2)
    if isinstance(r, bool):
        raise ValueError("r must be a float")
    rv = float(r)
    if not (math.isfinite(rv) and 0.0 < rv <= 1.0):
        raise ValueError(f"r must satisfy 0 < r <= 1, got {r}")
    return float(rv * (1.0 - a + a / rv) * (1.0 - b + b / rv))


def rmt_invert_gamma(lam: float, c1: float, c2: float) -> float:
    a, b = _check_rmt_aspect(c1, c2)
    if isinstance(lam, bool):
        raise ValueError("lam must be a float")
    lv = float(lam)
    edge = rmt_edge(a, b)
    if not (math.isfinite(lv) and edge < lv <= 1.0):
        raise ValueError(f"lam must satisfy edge ({edge}) < lam <= 1.0, got {lam}")
    if lv == 1.0:
        return 1.0
    coef_a = (1.0 - a) * (1.0 - b)
    coef_b = lv - a * (1.0 - b) - b * (1.0 - a)
    coef_c = a * b
    disc = max(0.0, coef_b * coef_b - 4.0 * coef_a * coef_c)
    return float((coef_b + math.sqrt(disc)) / (2.0 * coef_a))


def shared_subspace_cca(
    x: Tensor,
    y: Tensor,
    d: int = 64,
    perms: int = 100,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, object]:
    xf = _require_2d_finite("x", x, min_rows=4, min_cols=1)
    yf = _require_2d_finite("y", y, min_rows=4, min_cols=1)
    dev = _require_same_device(("x", xf), ("y", yf))
    if xf.shape[0] != yf.shape[0]:
        raise ValueError(f"row mismatch: x has {xf.shape[0]}, y has {yf.shape[0]}")
    if isinstance(d, bool) or not isinstance(d, int) or d < 1:
        raise ValueError(f"d must be int >= 1, got {d!r}")
    if isinstance(perms, bool) or not isinstance(perms, int) or perms < 1:
        raise ValueError(f"perms must be int >= 1, got {perms!r}")
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) <= 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha <= 1, got {alpha!r}")
    alpha_f = float(alpha)

    n, p = xf.shape
    q = yf.shape[1]
    d_x = min(d, p, n - 1)
    d_y = min(d, q, n - 1)
    if d_x + d_y >= n:
        raise ValueError(f"projected dims d_x={d_x} + d_y={d_y} must be < N={n}")

    xc = xf - xf.mean(dim=0, keepdim=True)
    yc = yf - yf.mean(dim=0, keepdim=True)
    _, vx_h = _top_k_right_svd(xc, d_x)
    _, vy_h = _top_k_right_svd(yc, d_y)
    vx = vx_h.T
    vy = vy_h.T

    qx, rx = torch.linalg.qr(xc @ vx, mode="reduced")
    qy, ry = torch.linalg.qr(yc @ vy, mode="reduced")
    if float(rx.diag().abs().min().item()) <= NORM_EPS or float(ry.diag().abs().min().item()) <= NORM_EPS:
        raise ValueError("rank-deficient projected coordinates in CCA")

    u, sv, vh = torch.linalg.svd(qx.T @ qy, full_matrices=False)
    lam = sv.clamp(0.0, 1.0) ** 2

    gen = torch.Generator(device=dev).manual_seed(int(seed))
    null = torch.empty(perms, dtype=torch.float64, device=dev)
    for idx in range(perms):
        perm = torch.randperm(n, device=dev, generator=gen)
        s0 = torch.linalg.svdvals(qx.T @ qy[perm])[0].clamp(0.0, 1.0)
        null[idx] = s0 * s0

    k_perm = 0
    for val in lam:
        p_val = (1.0 + float((null >= val).sum().item())) / (perms + 1.0)
        if p_val > alpha_f:
            break
        k_perm += 1

    c1, c2 = d_x / n, d_y / n
    edge_val = rmt_edge(c1, c2)
    k_sig = 0
    for i in range(k_perm):
        if float(lam[i].item()) > edge_val:
            k_sig += 1
        else:
            break

    if k_sig > 0:
        r_vals = [rmt_invert_gamma(float(lam[i].item()), c1, c2) for i in range(k_sig)]
        r_hat = torch.tensor(r_vals, dtype=torch.float64, device=dev)
        ux = torch.linalg.qr(vx @ torch.linalg.solve_triangular(rx, u[:, :k_sig], upper=True), mode="reduced").Q
        uy = torch.linalg.qr(vy @ torch.linalg.solve_triangular(ry, vh[:k_sig].T, upper=True), mode="reduced").Q
        r1 = float(r_vals[0])
        s_sum = float(sum(r_vals))
    else:
        r_hat = torch.empty((0,), dtype=torch.float64, device=dev)
        ux = torch.empty((p, 0), dtype=torch.float64, device=dev)
        uy = torch.empty((q, 0), dtype=torch.float64, device=dev)
        r1 = 0.0
        s_sum = 0.0

    null95 = float(torch.quantile(null, 0.95).item())
    return {
        "ux": ux,
        "uy": uy,
        "k_sig": int(k_sig),
        "lam": lam,
        "r_hat": r_hat,
        "r1": r1,
        "S": s_sum,
        "edge": edge_val,
        "null95": null95,
        "d_x": int(d_x),
        "d_y": int(d_y),
    }


def shared_variance_share(x: Tensor, u: Tensor) -> float:
    xf = _require_2d_finite("x", x, min_rows=2, min_cols=1)
    uf = _require_unit_basis("u", u, dim=xf.shape[1], device=xf.device)
    if uf.shape[1] == 0:
        return 0.0
    xc = xf - xf.mean(dim=0, keepdim=True)
    denom = float((xc * xc).sum().item())
    if denom <= VAR_EPS:
        raise ValueError("x has zero variance")
    num = float(((xc @ uf) ** 2).sum().item())
    return float(min(max(num / denom, 0.0), 1.0))


def fit_ridge_loocv(
    x_train: Tensor,
    y_train: Tensor,
    alphas: Sequence[float] | None = None,
) -> dict[str, object]:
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


def fit_rescaled_ridge_loocv(
    x_train: Tensor,
    y_train: Tensor,
    alphas: Sequence[float] | None = None,
) -> dict[str, object]:
    """LOOCV ridge rescaled to match target Frobenius spread around the target mean."""
    base = fit_ridge_loocv(x_train, y_train, alphas=alphas)
    xf = x_train.to(dtype=torch.float64)
    yf = y_train.to(dtype=torch.float64)
    x_mean = xf.mean(dim=0)
    y_mean = yf.mean(dim=0)
    xc = xf - x_mean
    yc = yf - y_mean
    w_raw = base["W"]
    assert isinstance(w_raw, Tensor)
    pred_c = xc @ w_raw
    pred_norm = float(torch.linalg.matrix_norm(pred_c, ord="fro").item())
    target_norm = float(torch.linalg.matrix_norm(yc, ord="fro").item())
    if target_norm == 0.0:
        w_scaled = torch.zeros_like(w_raw)
        bias_scaled = y_mean
        scale = 0.0
    elif pred_norm == 0.0:
        raise ValueError("ridge predictions have zero spread; cannot rescale")
    else:
        scale = target_norm / pred_norm
        w_scaled = w_raw * scale
        bias_scaled = y_mean - x_mean @ w_scaled
    return {
        "W": w_scaled,
        "bias": bias_scaled,
        "alpha": float(base["alpha"]),
        "loo_mse": float(base["loo_mse"]),
        "scale": float(scale),
    }


def fit_procrustes_map(
    x_train: Tensor,
    y_train: Tensor,
    pca_dim: int | None = None,
) -> dict[str, object]:
    """Closed-form orthogonal Procrustes rotation + global Frobenius scale: y_hat = mu_y + s (x - mu_x) R.

    When d_x != d_y, R is semi-orthogonal from thin SVD of X_c^T Y_c. Scale s matches the
    projected spread ||(x - mu_x) R||_F to ||Y_c||_F (identical to ||Y_c||_F / ||X_c||_F when d_x <= d_y).
    Optional pca_dim fits the rotation in each space's top-k principal components and sets
    remaining target components to mu_y.
    """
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
        vx = vh_x.T  # (d_x, k)
        vy = vh_y.T  # (d_y, k)
        xk = xc @ vx
        yk = yc @ vy
        u_q, _, vh_q = torch.linalg.svd(xk.T @ yk, full_matrices=False)
        q = u_q @ vh_q  # (k, k) orthogonal
        rot = vx @ q @ vy.T  # (d_x, d_y)
        rot_fro = float(torch.linalg.matrix_norm(xk @ q, ord="fro").item())
        tgt_fro = y_fro
    else:
        u_r, _, vh_r = torch.linalg.svd(xc.T @ yc, full_matrices=False)
        rot = u_r @ vh_r  # (d_x, d_y) semi-orthogonal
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
    """Closed-form whitened-Procrustes covariance-coloring bridge (Bures-Wasserstein / CCA).

    Computes W_BW = (Sigma_x + tau_x I)^(-1/2) R* Sigma_y^(1/2) where R* is the optimal
    semi-orthogonal Procrustes map in whitened coordinates. Unlike scalar-rescaled Ridge,
    this matches the full target covariance ellipsoid Sigma_y across every principal axis
    (on the d_src-dimensional canonical subspace when d_src < d_tgt)
    while maximizing canonical correlation. The source whitening damping tau_x = rel * mean(lambda_x)
    is selected out-of-sample by maximizing validation cosine similarity.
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

    def _decompose(x_mat: Tensor, y_mat: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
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
        return mx, my, cx, cy, cxy, lx, qx, (ly, qy)  # type: ignore[return-value]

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

    # 1. Select best whitening damping strictly out-of-sample on a held-out split.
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

    # 2. Refit on 100% of data with selected damping.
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


class _InputStandardizer(nn.Module):
    def __init__(self, mean: Tensor, std: Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std


class _CastedMap(nn.Module):
    """Projector-contract wrapper: run inner map in FP32, cast back to input dtype."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, h: Tensor) -> Tensor:
        return self.inner(h.float()).to(h.dtype)


class _SeqMap(nn.Module):
    """Position-free transformer sequence map: Linear in -> encoder stack -> Linear out.

    No positional embedding: output at index i depends on the whole token set plus
    x_i, which transfers from text sequences to image patch sequences of any length.
    """

    def __init__(
        self,
        x_mean: Tensor,
        x_std: Tensor,
        d_in: int,
        d_out: int,
        d_model: int,
        n_layers: int,
        nhead: int,
    ) -> None:
        super().__init__()
        self.norm = _InputStandardizer(x_mean, x_std)
        self.inp = nn.Linear(d_in, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(d_model, d_out)

    def forward(self, h: Tensor, pad_mask: Tensor | None = None) -> Tensor:
        # pad_mask: (B, T) bool, True = padding position (ignored in attention).
        z = self.inp(self.norm(h.float()))
        z = self.enc(z, src_key_padding_mask=pad_mask)
        return self.out(z)


def fit_seq_map(
    x_seqs: Tensor,
    x_mask: Tensor,
    y_seqs: Tensor,
    y_mask: Tensor,
    d_model: int = 1024,
    n_layers: int = 2,
    nhead: int = 8,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 3e-4,
    val_frac: float = 0.1,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Sequence-level map x_seq -> y_seq trained on aligned text token sequences.

    x_seqs: (N,T,Dx), x_mask: (N,T) True = valid token; same for y.
    Returns {"net": _CastedMap(_SeqMap), "map": "seq", "val_mse", "n"}.
    """
    if x_seqs.ndim != 3 or y_seqs.ndim != 3:
        raise ValueError(f"x_seqs/y_seqs must be (N,T,D), got {tuple(x_seqs.shape)} / {tuple(y_seqs.shape)}")
    if x_seqs.shape[0] != y_seqs.shape[0] or x_seqs.shape[1] != y_seqs.shape[1]:
        raise ValueError(f"sequence count/len mismatch: {tuple(x_seqs.shape)} vs {tuple(y_seqs.shape)}")
    if x_mask.shape != x_seqs.shape[:2] or y_mask.shape != y_seqs.shape[:2]:
        raise ValueError("mask must be (N,T) matching sequences")
    # The validation split takes at least 32 sequences; at least one must remain for training.
    if x_seqs.shape[0] < 33:
        raise ValueError(f"fit_seq_map needs >= 33 sequences (32 validation + 1 train), got n={x_seqs.shape[0]}")
    if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model < 8:
        raise ValueError(f"d_model must be int >= 8, got {d_model!r}")
    if d_model % nhead != 0:
        raise ValueError(f"d_model {d_model} not divisible by nhead {nhead}")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be int >= 1, got {epochs!r}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    xs = x_seqs.float()
    ys = y_seqs.float()
    if not torch.isfinite(xs).all() or not torch.isfinite(ys).all():
        raise ValueError("non-finite values in sequences")
    xm = x_mask.bool()
    ym = y_mask.bool()
    n = xs.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_val = max(32, min(n - 1, int(round(n * val_frac))))
    vi, ti = perm[:n_val], perm[n_val:]
    xtr, ytr, xtm, ytm = xs[ti].to(device), ys[ti].to(device), xm[ti].to(device), ym[ti].to(device)
    xva, yva, xvm, yvm = xs[vi].to(device), ys[vi].to(device), xm[vi].to(device), ym[vi].to(device)

    flat = xtr[xtm]
    mu = flat.mean(dim=0)
    sd = flat.std(dim=0).clamp_min(1e-6)
    inner = _SeqMap(mu, sd, xs.shape[2], ys.shape[2], d_model, n_layers, nhead).to(device)
    opt = torch.optim.AdamW(inner.parameters(), lr=lr)

    def masked_mse(pred: Tensor, ref: Tensor, m: Tensor) -> Tensor:
        d2 = (pred - ref) ** 2
        denom = m.sum().clamp_min(1) * d2.shape[-1]
        return (d2 * m.unsqueeze(-1)).sum() / denom

    best_val = math.inf
    best_state: dict[str, Tensor] | None = None
    for _ep in range(epochs):
        inner.train()
        order = torch.randperm(xtr.shape[0], device=device)
        for i in range(0, xtr.shape[0], batch_size):
            j = order[i : i + batch_size]
            loss = masked_mse(inner(xtr[j], pad_mask=~xtm[j]), ytr[j], ytm[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(inner.parameters(), 1.0)
            opt.step()
        inner.eval()
        with torch.no_grad():
            val_mse = float(masked_mse(inner(xva, pad_mask=~xvm), yva, yvm).item())
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().clone() for k, v in inner.state_dict().items()}
    assert best_state is not None
    inner.load_state_dict(best_state)
    inner.eval()
    return {
        "net": _CastedMap(inner),
        "map": "seq",
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "epochs": int(epochs),
        "val_mse": float(best_val),
        "n": int(xtr.shape[0]),
    }


def fit_mlp_map(
    x_train: Tensor,
    y_train: Tensor,
    hidden: int = 2048,
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 1e-3,
    val_frac: float = 0.1,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Per-token nonlinear map x -> y: input-standardized Linear-GELU-Linear MLP.

    Same fit contract as `fit_ridge_loocv` but returns a trained nn.Module under
    "net" (applies to (B, M, D) token tensors via the projector contract).
    """
    xf = _require_2d_finite("x_train", x_train, min_rows=64, min_cols=1)
    yf = _require_2d_finite("y_train", y_train, min_rows=64, min_cols=1)
    if xf.shape[0] != yf.shape[0]:
        raise ValueError(f"row mismatch: x_train={xf.shape[0]}, y_train={yf.shape[0]}")
    # The validation split takes at least 128 rows; the input standardizer needs two training rows for a finite std.
    if xf.shape[0] < 130:
        raise ValueError(f"fit_mlp_map needs >= 130 rows (128 validation + 2 train), got n={xf.shape[0]}")
    if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
        raise ValueError(f"hidden must be int >= 1, got {hidden!r}")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be int >= 1, got {epochs!r}")
    if not (isinstance(val_frac, float) and 0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must be float in (0,1), got {val_frac!r}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n = xf.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_val = max(128, min(n - 1, int(round(n * val_frac))))
    x = xf.to(dtype=torch.float32)
    y = yf.to(dtype=torch.float32)
    xva, yva = x[perm[:n_val]].to(device), y[perm[:n_val]].to(device)
    xtr, ytr = x[perm[n_val:]].to(device), y[perm[n_val:]].to(device)

    mu = xtr.mean(dim=0)
    sd = xtr.std(dim=0).clamp_min(1e-6)
    inner = nn.Sequential(
        _InputStandardizer(mu, sd),
        nn.Linear(xtr.shape[1], hidden),
        nn.GELU(),
        nn.Linear(hidden, ytr.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(inner.parameters(), lr=lr)

    best_val = math.inf
    best_state: dict[str, Tensor] | None = None
    for _ep in range(epochs):
        inner.train()
        order = torch.randperm(xtr.shape[0], device=device)
        for i in range(0, xtr.shape[0], batch_size):
            j = order[i : i + batch_size]
            loss = F.mse_loss(inner(xtr[j]), ytr[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        inner.eval()
        with torch.no_grad():
            val_mse = float(F.mse_loss(inner(xva), yva).item())
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().clone() for k, v in inner.state_dict().items()}
    assert best_state is not None
    inner.load_state_dict(best_state)
    inner.eval()
    return {
        "net": _CastedMap(inner),
        "map": "mlp",
        "hidden": int(hidden),
        "epochs": int(epochs),
        "val_mse": float(best_val),
        "n": int(xtr.shape[0]),
    }


def fit_portal_map(
    x_train_tok: Tensor,
    y_train_tok: Tensor,
    k: int = 256,
) -> dict[str, object]:
    """Unsupervised PORTAL-style top-k PC alignment map x -> y (zero-pairing stock baseline).

    Same construction as `portal_audit`: top-k right-singular vectors per side,
    per-PC scale sigma_t/sigma_s, W = (v_s * scales) @ v_t.T, bias = mu_t - mu_s @ W.
    """
    xs = _require_2d_finite("x_train_tok", x_train_tok, min_rows=4, min_cols=1)
    yt = _require_2d_finite("y_train_tok", y_train_tok, min_rows=4, min_cols=1)
    _require_same_device(("x_train_tok", xs), ("y_train_tok", yt))
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be int >= 1, got {k!r}")
    n_s, d_s = xs.shape
    n_t, d_t = yt.shape
    max_k = min(d_s, d_t, n_s - 1, n_t - 1)
    if k > max_k:
        raise ValueError(f"k={k} exceeds max allowed {max_k}")

    mu_s = xs.mean(dim=0)
    mu_t = yt.mean(dim=0)
    xs_c = xs - mu_s
    yt_c = yt - mu_t
    tot_var = float((xs_c * xs_c).sum().item())
    if tot_var <= VAR_EPS:
        raise ValueError("x_train_tok has zero variance")

    s_s, vh_s = _top_k_right_svd(xs_c, k)
    s_t, vh_t = _top_k_right_svd(yt_c, k)
    sigma_s = s_s / math.sqrt(n_s - 1)
    sigma_t = s_t / math.sqrt(n_t - 1)
    if float(sigma_s.min().item()) <= NORM_EPS:
        raise ValueError(f"source PC std <= {NORM_EPS} within top-{k} PCs")

    scales = sigma_t / sigma_s
    w = (vh_s.T * scales[None, :]) @ vh_t
    bias = mu_t - mu_s @ w
    pc_var_explained = float(((xs_c @ vh_s.T) ** 2).sum().item()) / tot_var
    return {
        "W": w,
        "bias": bias,
        "k": int(k),
        "sigma_s_min": float(sigma_s.min().item()),
        "pc_var_source": pc_var_explained,
    }


def foscttm_from_sim(sim: Tensor) -> float:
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
    pf = _require_2d_finite("y_pred", y_pred, min_rows=2, min_cols=1)
    tf = _require_2d_finite("y_true", y_true, min_rows=2, min_cols=1)
    _require_same_device(("y_pred", pf), ("y_true", tf))
    if pf.shape != tf.shape:
        raise ValueError(f"shape mismatch: y_pred={tuple(pf.shape)} vs y_true={tuple(tf.shape)}")

    p_norms = _require_row_norms("y_pred", pf)
    t_norms = _require_row_norms("y_true", tf)
    tc = tf - tf.mean(dim=0, keepdim=True)
    denom = float((tc * tc).sum().item())
    if denom <= VAR_EPS:
        raise ValueError("y_true has zero variance")
    r2 = 1.0 - float(((tf - pf) ** 2).sum().item()) / denom

    sim = (pf / p_norms) @ (tf / t_norms).T
    mean_cos = float(sim.diag().mean().item())
    foscttm = foscttm_from_sim(sim)
    r1_i2t, r1_t2i, r1 = _recall_from_sim(sim, 1)
    r5_i2t, r5_t2i, r5 = _recall_from_sim(sim, 5)
    return {
        "r2": float(r2),
        "mean_cos": mean_cos,
        "foscttm": foscttm,
        "r1_i2t": r1_i2t,
        "r1_t2i": r1_t2i,
        "r1": r1,
        "r5_i2t": r5_i2t,
        "r5_t2i": r5_t2i,
        "r5": r5,
    }


def token_dispersion_stats(tokens: Tensor, max_sample: int = 8192, seed: int = 0) -> dict[str, float]:
    tf = _require_2d_finite("tokens", tokens, min_rows=4, min_cols=1)
    if isinstance(max_sample, bool) or not isinstance(max_sample, int) or max_sample < 4:
        raise ValueError(f"max_sample must be int >= 4, got {max_sample!r}")
    norms = _require_row_norms("tokens", tf)

    zc = tf - tf.mean(dim=0, keepdim=True)
    m_rows, d_cols = zc.shape
    if m_rows >= 2 * d_cols and d_cols >= 32:
        eigs = torch.linalg.eigvalsh(zc.T @ zc).clamp(min=0.0)
    elif d_cols >= 2 * m_rows and m_rows >= 32:
        eigs = torch.linalg.eigvalsh(zc @ zc.T).clamp(min=0.0)
    else:
        sv = torch.linalg.svdvals(zc)
        eigs = sv * sv
    eig_sum = float(eigs.sum().item())
    if eig_sum <= VAR_EPS:
        raise ValueError("tokens have zero variance")
    d_eff = float((eig_sum * eig_sum) / float((eigs * eigs).sum().item()))

    norms2 = (norms.squeeze(1)) ** 2
    kappa = float((norms2.std(unbiased=True) / norms2.mean()).item())

    m = tf.shape[0]
    s = min(m, max_sample)
    if s < m:
        gen = torch.Generator(device=tf.device).manual_seed(int(seed))
        idx = torch.randperm(m, device=tf.device, generator=gen)[:s]
        u = tf[idx] / norms[idx]
    else:
        u = tf / norms

    gram = u @ u.T
    tri_idx = torch.triu_indices(s, s, offset=1, device=tf.device)
    tri = gram[tri_idx[0], tri_idx[1]]
    return {
        "d_eff": d_eff,
        "kappa": kappa,
        "omega": float(tri.std(unbiased=True).item()),
        "mean_cos": float(tri.mean().item()),
    }


def token_variance_decomposition(item_tokens: Sequence[Tensor] | Tensor, ux: Tensor) -> dict[str, float]:
    if isinstance(item_tokens, Tensor):
        if item_tokens.ndim != 3 or item_tokens.shape[0] < 2 or item_tokens.shape[1] < 2 or item_tokens.shape[2] < 1:
            raise ValueError(f"3D item_tokens must have shape (N>=2, M>=2, P>=1), got {tuple(item_tokens.shape)}")
        items = [item_tokens[i] for i in range(item_tokens.shape[0])]
    else:
        items = list(item_tokens)
        if len(items) < 2:
            raise ValueError(f"item_tokens must have at least 2 items, got {len(items)}")

    dev = items[0].device
    p = items[0].shape[1] if items[0].ndim == 2 else -1
    if p < 1:
        raise ValueError(f"each item must be 2D (M_i>=2, P>=1), got {tuple(items[0].shape)}")

    items_f64: list[Tensor] = []
    for idx, h in enumerate(items):
        if not isinstance(h, Tensor) or h.ndim != 2 or h.shape[0] < 2 or h.shape[1] != p:
            raise ValueError(f"item[{idx}] must be 2D (M_i>=2, {p}), got {type(h)} {getattr(h, 'shape', None)}")
        if h.device != dev:
            raise ValueError(f"item[{idx}] on {h.device}, expected {dev}")
        hf = h.to(dtype=torch.float64)
        if not torch.isfinite(hf).all():
            raise ValueError(f"item[{idx}] contains non-finite values")
        _require_row_norms(f"item[{idx}]", hf)
        items_f64.append(hf)

    uf = _require_unit_basis("ux", ux, dim=p, device=dev)
    k = uf.shape[1]

    all_rows = torch.cat(items_f64, dim=0)
    mu = all_rows.mean(dim=0)
    centered_all = all_rows - mu
    total = float((centered_all * centered_all).sum().item())
    if total <= VAR_EPS:
        raise ValueError("item_tokens have zero total variance")

    between = 0.0
    within = 0.0
    shared_between = 0.0
    shared_within = 0.0
    div_sum = 0.0

    for hf in items_f64:
        m_i = hf.shape[0]
        mu_i = hf.mean(dim=0)
        delta = mu_i - mu
        between += m_i * float((delta * delta).sum().item())
        hc = hf - mu_i
        within += float((hc * hc).sum().item())
        if k > 0:
            du = delta @ uf
            shared_between += m_i * float((du * du).sum().item())
            hcu = hc @ uf
            shared_within += float((hcu * hcu).sum().item())
        hn = hf / torch.linalg.vector_norm(hf, dim=1, keepdim=True)
        gram = hn @ hn.T
        off_mean = float((gram.sum().item() - m_i) / (m_i * (m_i - 1)))
        div_sum += 1.0 - off_mean

    if k > 0:
        eta_tok_total = float(((centered_all @ uf) ** 2).sum().item()) / total
        eta_tok_between = shared_between / between if between > VAR_EPS else 0.0
        eta_tok_within = shared_within / within if within > VAR_EPS else 0.0
    else:
        eta_tok_total = 0.0
        eta_tok_between = 0.0
        eta_tok_within = 0.0

    return {
        "between_frac": float(between / total),
        "within_frac": float(within / total),
        "eta_tok_total": float(eta_tok_total),
        "eta_tok_between": float(eta_tok_between),
        "eta_tok_within": float(eta_tok_within),
        "within_token_diversity": float(div_sum / len(items_f64)),
    }


def token_maxsim_alignment(
    mod_tokens_list: Sequence[Tensor],
    txt_tokens_list: Sequence[Tensor],
    W: Tensor,
    bias: Tensor,
) -> dict[str, float]:
    mods = list(mod_tokens_list)
    txts = list(txt_tokens_list)
    n = len(mods)
    if n < 2 or len(txts) != n:
        raise ValueError(f"need matching lists of length >= 2, got {n} and {len(txts)}")

    wf = _require_2d_finite("W", W, min_rows=1, min_cols=1)
    p, q = wf.shape
    dev = wf.device
    if bias.ndim != 1 or bias.shape[0] != q or bias.device != dev:
        raise ValueError(f"bias must have shape ({q},) on {dev}, got {tuple(bias.shape)} on {bias.device}")
    bf = bias.to(dtype=torch.float64)
    if not torch.isfinite(bf).all():
        raise ValueError("bias contains non-finite values")

    h_hats: list[Tensor] = []
    h_hat_norms: list[Tensor] = []
    y_list: list[Tensor] = []
    y_norms: list[Tensor] = []
    for i in range(n):
        hi = _require_2d_finite(f"mod_tokens_list[{i}]", mods[i], min_rows=1, min_cols=p)
        yi = _require_2d_finite(f"txt_tokens_list[{i}]", txts[i], min_rows=1, min_cols=q)
        if hi.shape[1] != p or yi.shape[1] != q:
            raise ValueError(f"feature dim mismatch at item {i}: {hi.shape[1]} vs {p}, {yi.shape[1]} vs {q}")
        _require_same_device(("W", wf), (f"mod[{i}]", hi), (f"txt[{i}]", yi))
        h_hat = hi @ wf + bf
        h_n = h_hat / _require_row_norms(f"projected mod[{i}]", h_hat)
        y_n = yi / _require_row_norms(f"txt[{i}]", yi)
        h_hats.append(h_hat)
        h_hat_norms.append(h_n)
        y_list.append(yi)
        y_norms.append(y_n)

    # Concatenate all text tokens once for vectorized GPU matrix multiply per modality item.
    y_cat_norm = torch.cat(y_norms, dim=0)
    txt_lengths = [y.shape[0] for y in y_list]
    scores = torch.empty((n, n), dtype=torch.float64, device=dev)
    matched_preds: list[Tensor] = []

    offset = 0
    txt_spans: list[tuple[int, int]] = []
    for length in txt_lengths:
        txt_spans.append((offset, offset + length))
        offset += length

    for i in range(n):
        # (T_total, M_i) -> max over M_i -> (T_total,)
        sims_all = y_cat_norm @ h_hat_norms[i].T
        max_per_tok, argmax_per_tok = sims_all.max(dim=1)
        for j, (lo, hi_idx) in enumerate(txt_spans):
            scores[i, j] = max_per_tok[lo:hi_idx].mean()
        lo_i, hi_i = txt_spans[i]
        matched_preds.append(h_hats[i][argmax_per_tok[lo_i:hi_i]])

    y_all = torch.cat(y_list, dim=0)
    h_matched = torch.cat(matched_preds, dim=0)
    yc = y_all - y_all.mean(dim=0, keepdim=True)
    y_var = float((yc * yc).sum().item())
    if y_var <= VAR_EPS:
        raise ValueError("zero target token variance")
    tok_matched_r2 = 1.0 - float(((y_all - h_matched) ** 2).sum().item()) / y_var

    off_mask = ~torch.eye(n, dtype=torch.bool, device=dev)
    maxsim_pos = float(scores.diag().mean().item())
    maxsim_neg = float(scores[off_mask].mean().item())
    r1_i2t, r1_t2i, r1 = _recall_from_sim(scores, 1)
    return {
        "maxsim_pos": maxsim_pos,
        "maxsim_neg": maxsim_neg,
        "maxsim_margin": maxsim_pos - maxsim_neg,
        "maxsim_foscttm": foscttm_from_sim(scores),
        "maxsim_r1_i2t": r1_i2t,
        "maxsim_r1_t2i": r1_t2i,
        "maxsim_r1": r1,
        "tok_matched_r2": float(tok_matched_r2),
    }


def portal_audit(
    x_train_tok: Tensor,
    y_train_tok: Tensor,
    ux_semantic: Tensor,
    x_test_pool: Tensor,
    y_test_pool: Tensor,
    ks: Sequence[int] = (64, 128, 256, 512),
) -> dict[int, dict[str, float]]:
    xs = _require_2d_finite("x_train_tok", x_train_tok, min_rows=4, min_cols=1)
    yt = _require_2d_finite("y_train_tok", y_train_tok, min_rows=4, min_cols=1)
    xt = _require_2d_finite("x_test_pool", x_test_pool, min_rows=2, min_cols=1)
    yp = _require_2d_finite("y_test_pool", y_test_pool, min_rows=2, min_cols=1)
    dev = _require_same_device(("x_train_tok", xs), ("y_train_tok", yt), ("x_test_pool", xt), ("y_test_pool", yp))

    n_s, d_s = xs.shape
    n_t, d_t = yt.shape
    if xt.shape[1] != d_s or yp.shape[1] != d_t or xt.shape[0] != yp.shape[0]:
        raise ValueError("test pool shape mismatch with training dimensions")
    _require_row_norms("x_test_pool", xt)
    _require_row_norms("y_test_pool", yp)
    ux = _require_unit_basis("ux_semantic", ux_semantic, dim=d_s, device=dev)

    ks_raw = list(ks)
    if len(ks_raw) == 0:
        raise ValueError("ks must be non-empty")
    max_allowed = min(d_s, d_t, n_s - 1, n_t - 1)
    ks_int: list[int] = []
    for k_val in ks_raw:
        if isinstance(k_val, bool) or not isinstance(k_val, int) or k_val < 1 or k_val > max_allowed:
            raise ValueError(f"invalid k={k_val!r}; must be int in [1, {max_allowed}]")
        ks_int.append(k_val)

    mu_s = xs.mean(dim=0)
    mu_t = yt.mean(dim=0)
    xs_c = xs - mu_s
    yt_c = yt - mu_t
    tot_var = float((xs_c * xs_c).sum().item())
    if tot_var <= VAR_EPS:
        raise ValueError("x_train_tok has zero variance")

    max_k = max(ks_int)
    s_s, vh_s = _top_k_right_svd(xs_c, max_k)
    s_t, vh_t = _top_k_right_svd(yt_c, max_k)
    sigma_s = s_s / math.sqrt(n_s - 1)
    sigma_t = s_t / math.sqrt(n_t - 1)
    if float(sigma_s.min().item()) <= NORM_EPS:
        raise ValueError(f"source PC std <= {NORM_EPS} within top-{max_k} PCs")

    v_s_full = vh_s.T
    v_t_full = vh_t.T

    has_sem = ux.shape[1] > 0
    if has_sem:
        xs_u = xs_c @ ux
        sem_var = float((xs_u * xs_u).sum().item())
    else:
        xs_u = None
        sem_var = 0.0

    xt_c = xt - mu_s
    out: dict[int, dict[str, float]] = {}
    for k in ks_int:
        v_s = v_s_full[:, :k]
        v_t = v_t_full[:, :k]
        proj_k = xs_c @ v_s
        pc_energy = float((proj_k * proj_k).sum().item())
        pc_var_explained = pc_energy / tot_var

        if has_sem and sem_var > VAR_EPS:
            assert xs_u is not None
            u_t_vs = ux.T @ v_s
            semantic_capture = float(((xs_u @ u_t_vs) ** 2).sum().item()) / sem_var
            semantic_purity = float(((proj_k @ u_t_vs.T) ** 2).sum().item()) / pc_energy
        else:
            semantic_capture = 0.0
            semantic_purity = 0.0

        scales = sigma_t[:k] / sigma_s[:k]
        w_portal = (v_s * scales[None, :]) @ v_t.T
        y_hat = xt_c @ w_portal + mu_t
        ret = eval_retrieval_metrics(y_hat, yp)
        out[k] = {
            "pc_var_explained": float(pc_var_explained),
            "semantic_capture": float(semantic_capture),
            "semantic_purity": float(semantic_purity),
            "portal_foscttm": ret["foscttm"],
            "portal_r1": ret["r1"],
            "portal_r1_i2t": ret["r1_i2t"],
            "portal_r1_t2i": ret["r1_t2i"],
            "portal_mean_cos": ret["mean_cos"],
            "portal_r2": ret["r2"],
        }
    return out


def text_bridge_eval(
    t_small_train: Tensor,
    l_big_train: Tensor,
    t_small_test: Tensor,
    l_big_test: Tensor,
    alphas: Sequence[float] | None = None,
) -> dict[str, float]:
    fit = fit_ridge_loocv(t_small_train, l_big_train, alphas=alphas)
    w = fit["W"]
    bias = fit["bias"]
    assert isinstance(w, Tensor) and isinstance(bias, Tensor)
    xt = _require_2d_finite("t_small_test", t_small_test, min_rows=2, min_cols=1)
    if xt.shape[1] != w.shape[0] or xt.device != w.device:
        raise ValueError(f"t_small_test shape/device mismatch: {tuple(xt.shape)} on {xt.device}")
    y_pred = xt @ w + bias
    ret = eval_retrieval_metrics(y_pred, l_big_test)
    return {
        "bridge_r2": ret["r2"],
        "bridge_cos": ret["mean_cos"],
        "bridge_foscttm": ret["foscttm"],
        "bridge_r1": ret["r1"],
        "bridge_r5": ret["r5"],
        "bridge_alpha": float(fit["alpha"]),
        "bridge_loo_mse": float(fit["loo_mse"]),
    }


def modality_attention_log_bias(
    stream_lengths: int | Sequence[int],
    m_ref: float = 1.0,
    *,
    normalize_across_streams: bool = True,
    stream_weights: Sequence[float] | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Proposition 1 closed-form key-column logit bias -log(K_s / K_ref) + log(w_s)."""
    from language_native.core.math_upgrades import modality_attention_log_bias as _bias

    return _bias(
        stream_lengths,
        m_ref=m_ref,
        normalize_across_streams=normalize_across_streams,
        stream_weights=stream_weights,
        dtype=dtype,
        device=device,
    )


def build_mass_invariant_sdpa_mask(
    q_pos: Tensor,
    k_pos: Tensor,
    key_valid: Tensor | None,
    *,
    insert_pos: int,
    stream_lengths: int | Sequence[int] | None = None,
    key_bias: Tensor | None = None,
    m_ref: float = 1.0,
    normalize_across_streams: bool = True,
    stream_weights: Sequence[float] | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Proposition 1 additive causal SDPA mask with modality attention-mass logit bias."""
    from language_native.core.math_upgrades import build_mass_invariant_sdpa_mask as _mask

    return _mask(
        q_pos,
        k_pos,
        key_valid,
        insert_pos=insert_pos,
        stream_lengths=stream_lengths,
        key_bias=key_bias,
        m_ref=m_ref,
        normalize_across_streams=normalize_across_streams,
        stream_weights=stream_weights,
        dtype=dtype,
    )
