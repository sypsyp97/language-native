"""Unified first-principles geometry and token-transport objectives for alignable pretraining."""

from __future__ import annotations

import math
import warnings

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from language_native.core.orthogonal_split import _psd_eigvalsh_fp64_cpu

__all__ = [
    "DEFAULT_WITHIN_DIVERSITY_TARGET",
    "LOSS_BALANCE_MODES",
    "PrimalDualLossBalancer",
    "between_gram_bures_loss",
    "bures_wasserstein_subspace_loss",
    "contrastive_ebm_transport_loss",
    "fit_reference_whitener",
    "fit_reference_whitener_from_chunks",
    "gaussian_kl_subspace_loss",
    "helmert_orthonormal_basis",
    "noise_calibrated_transport_loss",
    "profile_ssl_nll_loss",
    "shared_directional_anchor_loss",
    "within_diversity_cap_loss",
]

DEFAULT_WITHIN_DIVERSITY_TARGET: float = 0.4653
LOSS_BALANCE_MODES: tuple[str, ...] = ("fixed", "equal", "primal_dual", "profile_nll")


def _check_finite_float(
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


def profile_ssl_nll_loss(
    h_pred: Tensor,
    h_teacher: Tensor,
    *,
    delta_ssl: float = 0.05,
    eps: float = 1e-8,
) -> Tensor:
    """Profiled Gaussian negative-log-likelihood SSL preservation loss in FP32."""
    if h_pred.ndim != 3 or h_teacher.ndim != 3 or h_pred.shape != h_teacher.shape:
        raise ValueError(
            f"expected 3D tensors with identical shapes, got {tuple(h_pred.shape)} and {tuple(h_teacher.shape)}"
        )
    if h_pred.device != h_teacher.device:
        raise ValueError(f"device mismatch: h_pred on {h_pred.device}, h_teacher on {h_teacher.device}")
    delta_f = _check_finite_float("delta_ssl", delta_ssl, min_val=0.0, strict_min=True)
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)

    with torch.autocast(device_type=h_pred.device.type, enabled=False):
        p32 = h_pred.float()
        t32 = h_teacher.float()
        mse = (p32 - t32).square().mean()
        var = (t32 - t32.mean(dim=(0, 1), keepdim=True)).square().mean().clamp_min(eps_f)
        return (0.5 * (torch.log(mse / var + delta_f) - math.log(delta_f))).clamp_min(0.0)


@dataclass
class PrimalDualLossBalancer:
    """Bounded multiplicative dual updates for SSL and geometry loss weights."""

    lambda_ssl: float = 1.0
    lambda_geom: float = 1.0
    delta_ssl: float = 0.10
    delta_geom: float = 0.35
    dual_lr: float = 0.01
    lambda_min: float = 0.25
    lambda_max: float = 6.0

    def __post_init__(self) -> None:
        self.delta_ssl = _check_finite_float("delta_ssl", self.delta_ssl, min_val=0.0, strict_min=True)
        self.delta_geom = _check_finite_float("delta_geom", self.delta_geom, min_val=0.0, strict_min=True)
        self.dual_lr = _check_finite_float("dual_lr", self.dual_lr, min_val=0.0)
        self.lambda_min = _check_finite_float("lambda_min", self.lambda_min, min_val=0.0, strict_min=True)
        self.lambda_max = _check_finite_float("lambda_max", self.lambda_max, min_val=self.lambda_min)
        self.lambda_ssl = _check_finite_float(
            "lambda_ssl", self.lambda_ssl, min_val=self.lambda_min, max_val=self.lambda_max
        )
        self.lambda_geom = _check_finite_float(
            "lambda_geom", self.lambda_geom, min_val=self.lambda_min, max_val=self.lambda_max
        )

    def step(self, loss_ssl: float, loss_geom: float) -> tuple[float, float]:
        def finite_or_none(value: object) -> float | None:
            if isinstance(value, bool):
                return None
            try:
                val = float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return None
            return val if math.isfinite(val) else None

        ssl_val = finite_or_none(loss_ssl)
        geom_val = finite_or_none(loss_geom)
        if ssl_val is None or geom_val is None:
            return (self.lambda_ssl, self.lambda_geom)
        v_ssl = max(-1.0, min(2.0, (ssl_val - self.delta_ssl) / self.delta_ssl))
        v_geom = max(-1.0, min(2.0, (geom_val - self.delta_geom) / self.delta_geom))
        self.lambda_ssl = min(self.lambda_max, max(self.lambda_min, self.lambda_ssl * math.exp(self.dual_lr * v_ssl)))
        self.lambda_geom = min(self.lambda_max, max(self.lambda_min, self.lambda_geom * math.exp(self.dual_lr * v_geom)))
        return (self.lambda_ssl, self.lambda_geom)

    def state_dict(self) -> dict[str, float]:
        return {"lambda_ssl": float(self.lambda_ssl), "lambda_geom": float(self.lambda_geom)}

    def load_state_dict(self, state: dict[str, object]) -> None:
        for key in ("lambda_ssl", "lambda_geom"):
            if key not in state:
                raise ValueError(f"dual_state missing required key {key!r}")
            value = state[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"dual_state[{key!r}] must be a finite float, got {value!r}")
            setattr(self, key, min(self.lambda_max, max(self.lambda_min, float(value))))


def gaussian_kl_subspace_loss(
    h_shared: Tensor,
    h_private: Tensor,
    *,
    eta_target: float = 0.62,
    eta_between_target: float | None = 0.78,
    reg_eps: float = 1e-3,
    eps: float = 1e-12,
    compute_diagnostics: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Exact dimension-normalized Gaussian KL subspace geometry objective in FP64.

    The KL target keeps the shared block isotropic, leaves the private covariance shape free, and
    uses the shared-energy fraction ``eta_target``. All matrix factorizations in the differentiable
    path are ``slogdet`` calls; matrix inversion and eigensolvers appear only in detached diagnostics.
    """
    if h_shared.ndim != 3 or h_private.ndim != 3 or h_shared.shape[:2] != h_private.shape[:2]:
        raise ValueError(
            f"expected 3D tensors with matching (B, M), got {tuple(h_shared.shape)} and {tuple(h_private.shape)}"
        )
    if h_shared.device != h_private.device:
        raise ValueError(f"device mismatch: h_shared on {h_shared.device}, h_private on {h_private.device}")
    bsz, m_len, k_s = h_shared.shape
    k_p = h_private.shape[-1]
    if bsz * m_len < 2 or k_s < 2 or k_p < 1:
        raise ValueError(
            f"need B*M >= 2, k_s >= 2, k_p >= 1; got {tuple(h_shared.shape)} and {tuple(h_private.shape)}"
        )
    target = _check_finite_float("eta_target", eta_target, min_val=0.0, strict_min=True, max_val=1.0, strict_max=True)
    bet_target = (
        None
        if eta_between_target is None
        else _check_finite_float(
            "eta_between_target", eta_between_target, min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
        )
    )
    reg = _check_finite_float("reg_eps", reg_eps, min_val=0.0, strict_min=True)
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)

    with torch.autocast(device_type=h_shared.device.type, enabled=False):
        s64 = h_shared.double().reshape(bsz * m_len, k_s)
        p64 = h_private.double().reshape(bsz * m_len, k_p)
        if not bool(torch.isfinite(s64).all()) or not bool(torch.isfinite(p64).all()):
            raise ValueError("h_shared and h_private must contain only finite values")

        s_c = s64 - s64.mean(dim=0, keepdim=True)
        p_c = p64 - p64.mean(dim=0, keepdim=True)
        h = torch.cat((s_c, p_c), dim=-1)
        n_tok = int(h.shape[0])
        d = k_s + k_p

        c_h = (h.T @ h) / float(n_tok - 1)
        c_h = 0.5 * (c_h + c_h.T)
        t_raw = c_h.diagonal().sum()
        t_scale = torch.where(t_raw > 0.0, t_raw, t_raw.new_full((), eps_f))
        c_reg = c_h + (reg * t_scale / float(d)) * torch.eye(d, dtype=torch.float64, device=h.device)

        s_reg = c_reg[:k_s, :k_s]
        p_reg = c_reg[k_s:, k_s:]
        t = c_reg.diagonal().sum()
        tr_s = s_reg.diagonal().sum()
        tr_p = p_reg.diagonal().sum()
        e = (tr_s / t).clamp(torch.finfo(torch.float64).tiny, math.nextafter(1.0, 0.0))

        tr_term = k_s * (e / target - 1.0) + k_p * ((1.0 - e) / (1.0 - target) - 1.0)
        sign_c, logdet_c = torch.linalg.slogdet(c_reg)
        sign_p, logdet_p = torch.linalg.slogdet(p_reg)
        if not bool((sign_c > 0).item()) or not bool(torch.isfinite(logdet_c).item()):
            raise FloatingPointError("regularized joint covariance is not positive definite")
        if not bool((sign_p > 0).item()) or not bool(torch.isfinite(logdet_p).item()):
            raise FloatingPointError("regularized private covariance is not positive definite")
        logdet_g = (
            k_s * torch.log(target * t / float(k_s))
            + k_p * torch.log((1.0 - target) * t / tr_p)
            + logdet_p
        )
        d_kl = ((tr_term + logdet_g - logdet_c) / float(d)).clamp_min(0.0)

        e_bet = c_reg.new_zeros(())
        if bsz >= 2:
            hs_m = h_shared.double().mean(dim=1)
            hp_m = h_private.double().mean(dim=1)
            e_s_bet = (hs_m - hs_m.mean(dim=0, keepdim=True)).square().sum() / float(bsz - 1)
            e_p_bet = (hp_m - hp_m.mean(dim=0, keepdim=True)).square().sum() / float(bsz - 1)
            bet_tot = e_s_bet + e_p_bet
            bet_scale = torch.where(bet_tot > 0.0, bet_tot, bet_tot.new_full((), eps_f))
            reg_b = reg * bet_scale / float(d)
            e_s_r = e_s_bet + k_s * reg_b
            e_p_r = e_p_bet + k_p * reg_b
            e_bet = (e_s_r / (e_s_r + e_p_r)).clamp(torch.finfo(torch.float64).tiny, math.nextafter(1.0, 0.0))
            if bet_target is not None:
                def hfun(u: Tensor) -> Tensor:
                    return u - torch.log(u) - 1.0

                d_between = (
                    (k_s * hfun(e_bet / bet_target) + k_p * hfun((1.0 - e_bet) / (1.0 - bet_target))) / float(d)
                ).clamp_min(0.0)
            else:
                d_between = c_reg.new_zeros(())
        else:
            d_between = c_reg.new_zeros(())

        loss_geom = (d_kl + d_between).float()

        with torch.no_grad():
            def hfun_detached(u: Tensor) -> Tensor:
                return u - torch.log(u) - 1.0

            eta_term = (
                k_s * hfun_detached(e.detach() / target)
                + k_p * hfun_detached((1.0 - e.detach()) / (1.0 - target))
            ) / float(d)

            tr_s_raw = c_h[:k_s, :k_s].diagonal().sum()
            tr_p_raw = c_h[k_s:, k_s:].diagonal().sum()
            raw_tot = tr_s_raw + tr_p_raw
            raw_denom = torch.where(raw_tot > 0.0, raw_tot, raw_tot.new_full((), eps_f))
            eta_hat = tr_s_raw / raw_denom

            s32 = h_shared.detach().float()
            if m_len >= 2:
                sn = F.normalize(s32, dim=-1, eps=1e-8)
                gram = torch.bmm(sn, sn.transpose(1, 2))
                off_m = ~torch.eye(m_len, dtype=torch.bool, device=gram.device)
                within_diversity = 1.0 - gram[:, off_m].mean()
            else:
                within_diversity = s32.new_zeros(())

            if compute_diagnostics:
                sign_s, logdet_s = torch.linalg.slogdet(s_reg.detach())
                if not bool((sign_s > 0).item()) or not bool(torch.isfinite(logdet_s).item()):
                    raise FloatingPointError("regularized shared covariance is not positive definite")
                burg_term = (k_s * torch.log(tr_s.detach() / float(k_s)) - logdet_s) / float(d)
                mi_term = (logdet_s + logdet_p.detach() - logdet_c.detach()).clamp_min(0.0) / float(d)
                evals64 = _psd_eigvalsh_fp64_cpu(c_h[:k_s, :k_s])
                eval_sum = evals64.sum() if evals64 is not None else None
                if evals64 is None:
                    eff_rank = s32.new_full((), float("nan"))
                    stable_rank = s32.new_full((), float("nan"))
                    kappa = s32.new_full((), float("nan"))
                elif eval_sum is not None and float(eval_sum.item()) > 1e-12:
                    probs = evals64 / eval_sum
                    pos_probs = probs[probs > 1e-12]
                    eff_rank = torch.exp(-(pos_probs * torch.log(pos_probs)).sum()).to(device=s32.device, dtype=torch.float32)
                    frob_sq = evals64.square().sum()
                    stable_rank = (eval_sum.square() / frob_sq.clamp_min(1e-24)).to(device=s32.device, dtype=torch.float32)
                    kappa = (evals64[-1] / evals64[0].clamp_min(1e-12)).to(device=s32.device, dtype=torch.float32)
                else:
                    eff_rank = s32.new_zeros(())
                    stable_rank = s32.new_zeros(())
                    kappa = s32.new_zeros(())
            else:
                nan_scalar = s32.new_full((), float("nan"))
                burg_term = nan_scalar
                mi_term = nan_scalar
                eff_rank = nan_scalar
                stable_rank = nan_scalar
                kappa = nan_scalar

    return loss_geom, {
        "eta_hat": eta_hat.float().detach(),
        "eta_between": e_bet.float().detach(),
        "within_diversity": within_diversity.detach(),
        "eff_rank": eff_rank.detach(),
        "stable_rank": stable_rank.detach(),
        "kappa": kappa.detach(),
        "loss_burg": burg_term.float().detach(),
        "loss_mi": mi_term.float().detach(),
        "loss_eta_kl": eta_term.float().detach(),
        "loss_d_kl": d_kl.float().detach(),
        "loss_d_between": d_between.float().detach(),
    }


def helmert_orthonormal_basis(
    bsz: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Construct the fixed ``(B, B-1)`` Helmert orthonormal basis ``Q_perp`` with ``Q_perp^T 1 = 0``."""
    b = int(bsz)
    if b < 2:
        raise ValueError(f"helmert_orthonormal_basis requires bsz >= 2, got {b}")
    r = b - 1
    q = torch.zeros((b, r), dtype=dtype, device=device)
    for j in range(r):
        k = j + 1
        scale = 1.0 / math.sqrt(float(k * (k + 1)))
        q[:k, j] = scale
        q[k, j] = -float(k) * scale
    return q


def within_diversity_cap_loss(
    h_shared: Tensor,
    *,
    v_star: float = DEFAULT_WITHIN_DIVERSITY_TARGET,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """One-sided differentiable angular within-item diversity cap ``[((v - v_star)_+) / v_star]^2``."""
    if h_shared.ndim != 3:
        raise ValueError(f"expected 3D h_shared (B, M, k_s), got {tuple(h_shared.shape)}")
    v_lim = _check_finite_float("v_star", v_star, min_val=0.0, strict_min=True, max_val=2.0)
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)
    preserve_fp64 = h_shared.dtype == torch.float64
    work_dtype = torch.float64 if preserve_fp64 else torch.float32
    m_len = int(h_shared.shape[1])
    if m_len < 2:
        zero = h_shared.new_zeros((), dtype=work_dtype)
        return zero, zero
    with torch.autocast(device_type=h_shared.device.type, enabled=False):
        x = h_shared.to(dtype=work_dtype)
        norms = x.norm(dim=-1, keepdim=True).clamp_min(eps_f)
        sn = x / norms
        gram = torch.bmm(sn, sn.transpose(1, 2))
        off_m = ~torch.eye(m_len, dtype=torch.bool, device=gram.device)
        v = 1.0 - gram[:, off_m].mean()
        excess = F.relu(v - v_lim) / v_lim
        loss = excess.square()
    return loss, v


def shared_directional_anchor_loss(
    h_student_eff: Tensor,
    h_teacher: Tensor,
    *,
    u_shared: Tensor | None = None,
    eps: float = 1e-8,
) -> Tensor:
    """Scale-invariant shared-block directional cosine anchor with detached ``U_s`` on both sides."""
    if h_student_eff.ndim != 3 or h_teacher.ndim != 3 or h_student_eff.shape != h_teacher.shape:
        raise ValueError(
            f"expected matching 3D tensors, got {tuple(h_student_eff.shape)} and {tuple(h_teacher.shape)}"
        )
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)
    preserve_fp64 = h_student_eff.dtype == torch.float64 and h_teacher.dtype == torch.float64
    work_dtype = torch.float64 if preserve_fp64 else torch.float32
    with torch.autocast(device_type=h_student_eff.device.type, enabled=False):
        stu = h_student_eff.to(dtype=work_dtype)
        tea = h_teacher.detach().to(dtype=work_dtype)
        if u_shared is not None:
            u_det = u_shared.detach().to(device=stu.device, dtype=work_dtype)
            hs_stu = stu @ u_det
            hs_tea = tea @ u_det
        else:
            hs_stu = stu
            hs_tea = tea
        tea_norm = hs_tea.norm(dim=-1)
        valid = tea_norm >= eps_f
        if not bool(valid.any()):
            return (hs_stu * 0.0).sum()
        stu_norm = hs_stu.norm(dim=-1).clamp_min(eps_f)
        cos_sim = (hs_stu * hs_tea).sum(dim=-1) / (stu_norm * tea_norm.clamp_min(eps_f))
        return (1.0 - cos_sim[valid]).mean()


def between_gram_bures_loss(
    h_shared: Tensor,
    *,
    reg_eps: float = 1e-3,
    eps: float = 1e-12,
) -> Tensor:
    """Between-item Helmert Gram Bures-Wasserstein conditioning loss with zero within-item gradient."""
    if h_shared.ndim != 3:
        raise ValueError(f"expected 3D h_shared (B, M, k_s), got {tuple(h_shared.shape)}")
    reg = _check_finite_float("reg_eps", reg_eps, min_val=0.0, strict_min=True)
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)
    preserve_fp64 = h_shared.dtype == torch.float64
    bsz = int(h_shared.shape[0])
    if bsz < 2:
        return h_shared.new_zeros((), dtype=torch.float64 if preserve_fp64 else torch.float32)
    with torch.autocast(device_type=h_shared.device.type, enabled=False):
        mu = h_shared.double().mean(dim=1)
        q_perp = helmert_orthonormal_basis(bsz, device=mu.device, dtype=torch.float64)
        z = q_perp.T @ mu
        r = bsz - 1
        gram = z @ z.T
        gram = 0.5 * (gram + gram.T)
        tr = gram.diagonal().sum()
        if float(tr.detach().item()) <= eps_f:
            zero64 = (tr * 0.0)
            return zero64 if preserve_fp64 else zero64.float()
        eye_r = torch.eye(r, dtype=torch.float64, device=mu.device)
        g_r = (gram / tr + (reg / float(r)) * eye_r) / (1.0 + reg)
        g_r = 0.5 * (g_r + g_r.T)
        x_chol = torch.linalg.cholesky(g_r)
        with torch.no_grad():
            u_svd, _, vh_svd = torch.linalg.svd(x_chol, full_matrices=False)
            rot = u_svd @ vh_svd
        loss64 = (x_chol - rot / math.sqrt(float(r))).square().sum().clamp_min(0.0)
    return loss64 if preserve_fp64 else loss64.float()


def _polar_factor_exact(mat: Tensor) -> Tensor:
    """Compute exact orthogonal polar factor ``R = U @ V^T`` of square matrix ``mat`` (inside ``no_grad``).

    Uses symmetric eigendecomposition of ``M^T M`` (cuSOLVER ``syevd``, ~15-30x faster than Jacobi
    ``gesvdbj`` on GPU) whenever ``mat`` is well-conditioned (dtype-aware Gram eigenvalue ratio
    ``1e-10`` in fp64, ``1e-4`` in fp32), with exact SVD fallback (``driver="gesvd"`` on CUDA) for
    rank-deficient or ill-conditioned matrices.
    """
    gram = mat.T @ mat
    gram = 0.5 * (gram + gram.T)
    evals, evecs = torch.linalg.eigh(gram)
    rel_tol = 1e-10 if mat.dtype == torch.float64 else 1e-4
    if evals.numel() > 0 and bool((evals[-1] > 0.0) & (evals[0] > evals[-1] * rel_tol)):
        inv_sv = torch.rsqrt(evals)
        return (mat @ evecs) @ (inv_sv.unsqueeze(1) * evecs.T)
    if mat.is_cuda:
        u_s, _, vh_s = torch.linalg.svd(mat, full_matrices=False, driver="gesvd")
    else:
        u_s, _, vh_s = torch.linalg.svd(mat, full_matrices=False)
    return u_s @ vh_s


def bures_wasserstein_subspace_loss(
    h_shared: Tensor,
    h_private: Tensor,
    *,
    eta_target: float | None = 0.62,
    eta_between_target: float | None = 0.78,
    reg_eps: float = 1e-3,
    eps: float = 1e-12,
    fixed_diagonal: bool = False,
    w2_between: bool = False,
    decoupled: bool = False,
    separate_shape_alpha: bool = False,
    decorr_only_shared: bool = False,
    compute_diagnostics: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Scale-invariant Bures-Wasserstein (2-Wasserstein) subspace geometry objective in FP64.

    Uses the trace-normalized regularized covariance ``C = C_reg / tr(C_reg)`` and matches the
    same adaptive private-covariance target ``G_v4`` as ``gaussian_kl_subspace_loss`` by default
    (or the fixed diagonal target when ``fixed_diagonal=True``). Computes ``W_2^2(C, G)`` via the
    envelope-theorem Cholesky-Procrustes form ``||X - Y R*||_F^2`` with ``R*`` detached from SVD,
    avoiding cancellation near ``C = G`` and degenerate-eigenvalue ``eigh`` backward singularities.
    Weighted by the unique zero-hyperparameter local-curvature factor ``alpha_eta`` matching
    ``gaussian_kl_subspace_loss`` to second order along the energy-share path ``e = eta_target``.
    """
    if h_shared.ndim != 3 or h_private.ndim != 3 or h_shared.shape[:2] != h_private.shape[:2]:
        raise ValueError(
            f"expected 3D tensors with matching (B, M), got {tuple(h_shared.shape)} and {tuple(h_private.shape)}"
        )
    if h_shared.device != h_private.device:
        raise ValueError(f"device mismatch: h_shared on {h_shared.device}, h_private on {h_private.device}")
    bsz, m_len, k_s = h_shared.shape
    k_p = h_private.shape[-1]
    if bsz * m_len < 2 or k_s < 2 or k_p < 0:
        raise ValueError(
            f"need B*M >= 2, k_s >= 2, k_p >= 0; got {tuple(h_shared.shape)} and {tuple(h_private.shape)}"
        )
    free_eta = eta_target is None
    if free_eta:
        if k_p == 0 or not decoupled or not separate_shape_alpha:
            raise ValueError("eta_target=None (Free-Eta) requires decoupled=True, separate_shape_alpha=True, and k_p >= 1")
        target = float(k_s) / float(k_s + k_p)
    else:
        target = _check_finite_float(
            "eta_target", eta_target, min_val=0.0, strict_min=True, max_val=1.0, strict_max=(k_p > 0)
        )
    bet_target = (
        None
        if eta_between_target is None
        else _check_finite_float(
            "eta_between_target", eta_between_target, min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
        )
    )
    reg = _check_finite_float("reg_eps", reg_eps, min_val=0.0, strict_min=True)
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)
    if separate_shape_alpha and not decoupled:
        raise ValueError("separate_shape_alpha=True requires decoupled=True")
    if decorr_only_shared and not (decoupled and separate_shape_alpha):
        raise ValueError("decorr_only_shared=True requires decoupled=True and separate_shape_alpha=True")

    preserve_fp64 = bool(decorr_only_shared and h_shared.dtype == torch.float64 and h_private.dtype == torch.float64)

    if k_p == 0:
        with torch.autocast(device_type=h_shared.device.type, enabled=False):
            s64 = h_shared.double().reshape(bsz * m_len, k_s)
            if not bool(torch.isfinite(s64).all()):
                raise ValueError("h_shared must contain only finite values")
            s_c = s64 - s64.mean(dim=0, keepdim=True)
            n_tok = int(s_c.shape[0])
            d = k_s
            c_h = (s_c.T @ s_c) / float(n_tok - 1)
            c_h = 0.5 * (c_h + c_h.T)
            eye_s = torch.eye(d, dtype=torch.float64, device=s_c.device)
            tr_raw = c_h.diagonal().sum()
            s_scale = torch.where(tr_raw > 0.0, tr_raw, tr_raw.new_full((), eps_f))
            c_reg = c_h + (reg * s_scale / float(d)) * eye_s
            c_reg = 0.5 * (c_reg + c_reg.T)
            t = c_reg.diagonal().sum()
            c_norm = 0.5 * ((c_reg / t) + (c_reg / t).T)

            if decorr_only_shared:
                w2_shape_whitened = c_norm.new_zeros(())
                w2_sq = c_norm.new_zeros(())
                d_w2 = c_norm.new_zeros(())
            else:
                x_chol = torch.linalg.cholesky(c_norm)
                f_wh = x_chol * math.sqrt(float(d))
                with torch.no_grad():
                    u_w, _, vh_w = torch.linalg.svd(f_wh, full_matrices=False)
                    rot_w = u_w @ vh_w
                w2_shape_whitened = (f_wh - rot_w).square().sum().clamp_min(0.0)
                w2_sq = w2_shape_whitened / float(d)
                d_w2 = (2.0 / float(d)) * w2_shape_whitened
            loss_geom = d_w2 if preserve_fp64 else d_w2.float()

            with torch.no_grad():
                zero_f = loss_geom.new_zeros(())
                s32 = h_shared.detach().float()
                if m_len >= 2:
                    sn = F.normalize(s32, dim=-1, eps=1e-8)
                    gram = torch.bmm(sn, sn.transpose(1, 2))
                    off_m = ~torch.eye(m_len, dtype=torch.bool, device=gram.device)
                    within_diversity = 1.0 - gram[:, off_m].mean()
                else:
                    within_diversity = zero_f
                if compute_diagnostics:
                    c_det = c_norm.detach()
                    sign_c, logdet_c = torch.linalg.slogdet(c_det)
                    if not bool((sign_c > 0).item()):
                        raise FloatingPointError("regularized normalized covariance is not positive definite")
                    burg_term = (-math.log(float(d)) - logdet_c / float(d)).clamp_min(0.0)
                    d_kl_ref = burg_term
                    evals64 = _psd_eigvalsh_fp64_cpu(c_h)
                    eval_sum = evals64.sum() if evals64 is not None else None
                    if evals64 is None:
                        eff_rank = s32.new_full((), float("nan"))
                        stable_rank = s32.new_full((), float("nan"))
                        kappa = s32.new_full((), float("nan"))
                    elif eval_sum is not None and float(eval_sum.item()) > 1e-12:
                        probs = evals64 / eval_sum
                        pos = probs[probs > 1e-12]
                        eff_rank = torch.exp(-(pos * torch.log(pos)).sum()).to(device=s32.device, dtype=torch.float32)
                        frob_sq = evals64.square().sum()
                        stable_rank = ((eval_sum * eval_sum) / frob_sq.clamp_min(1e-24)).to(device=s32.device, dtype=torch.float32)
                        kappa = (evals64[-1] / evals64[0].clamp_min(1e-12)).to(device=s32.device, dtype=torch.float32)
                    else:
                        eff_rank = zero_f
                        stable_rank = zero_f
                        kappa = zero_f
                else:
                    burg_term = zero_f
                    d_kl_ref = zero_f
                    eff_rank = zero_f
                    stable_rank = zero_f
                    kappa = zero_f
                diag_full: dict[str, Tensor] = {
                    "loss_d_w2": d_w2.detach().float(),
                    "loss_w2_sq": w2_sq.detach().float(),
                    "loss_w2_eta": zero_f,
                    "loss_w2_shared_iso": w2_sq.detach().float(),
                    "loss_w2_cross": zero_f,
                    "loss_d_kl": d_kl_ref.detach().float(),
                    "loss_d_between": zero_f,
                    "loss_burg": burg_term.detach().float(),
                    "loss_mi": zero_f,
                    "loss_eta_kl": zero_f,
                    "eta_hat": loss_geom.new_ones(()),
                    "within_diversity": within_diversity.float(),
                    "eff_rank": eff_rank.float(),
                    "stable_rank": stable_rank.float(),
                    "kappa": kappa.float(),
                }
                if separate_shape_alpha:
                    diag_full["loss_w2_shape_whitened"] = d_w2.detach().float()
            return loss_geom, diag_full

    with torch.autocast(device_type=h_shared.device.type, enabled=False):
        s64 = h_shared.double().reshape(bsz * m_len, k_s)
        p64 = h_private.double().reshape(bsz * m_len, k_p)
        if not bool(torch.isfinite(s64).all()) or not bool(torch.isfinite(p64).all()):
            raise ValueError("h_shared and h_private must contain only finite values")

        s_c = s64 - s64.mean(dim=0, keepdim=True)
        p_c = p64 - p64.mean(dim=0, keepdim=True)
        h = torch.cat((s_c, p_c), dim=-1)
        n_tok = int(h.shape[0])
        d = k_s + k_p

        c_h = (h.T @ h) / float(n_tok - 1)
        c_h = 0.5 * (c_h + c_h.T)
        eye_s = torch.eye(k_s, dtype=torch.float64, device=h.device)
        eye_p = torch.eye(k_p, dtype=torch.float64, device=h.device)

        if decoupled:
            tr_s_raw = c_h[:k_s, :k_s].diagonal().sum()
            tr_p_raw = c_h[k_s:, k_s:].diagonal().sum()
            s_scale = torch.where(tr_s_raw > 0.0, tr_s_raw, tr_s_raw.new_full((), eps_f))
            p_scale = torch.where(tr_p_raw > 0.0, tr_p_raw, tr_p_raw.new_full((), eps_f))
            reg_diag = torch.cat((
                torch.full((k_s,), reg / float(k_s), dtype=torch.float64, device=h.device) * s_scale,
                torch.full((k_p,), reg / float(k_p), dtype=torch.float64, device=h.device) * p_scale,
            ))
            c_reg = c_h + torch.diag(reg_diag)
            c_reg = 0.5 * (c_reg + c_reg.T)
            tr_s_reg = c_reg[:k_s, :k_s].diagonal().sum()
            tr_p_reg = c_reg[k_s:, k_s:].diagonal().sum()
            t = tr_s_reg + tr_p_reg
            c_norm = 0.5 * ((c_reg / t) + (c_reg / t).T)
            s_norm = c_norm[:k_s, :k_s]
            p_norm = c_norm[k_s:, k_s:]
            e = (tr_s_reg / t).clamp(torch.finfo(torch.float64).tiny, math.nextafter(1.0, 0.0))

            if free_eta:
                w2_eta_live = c_reg.new_zeros(())
            else:
                w2_eta_live = (
                    (torch.sqrt(e) - math.sqrt(target)).square()
                    + (torch.sqrt(1.0 - e) - math.sqrt(1.0 - target)).square()
                )
            d_vec = torch.cat((
                torch.sqrt(target / tr_s_reg).expand(k_s),
                torch.sqrt((1.0 - target) / tr_p_reg).expand(k_p),
            ))
            c_tilde = (d_vec[:, None] * c_reg) * d_vec[None, :]
            c_tilde = 0.5 * (c_tilde + c_tilde.T)
            if decorr_only_shared:
                g_s = 0.5 * (c_tilde[:k_s, :k_s] + c_tilde[:k_s, :k_s].T)
            else:
                g_s = (target / float(k_s)) * eye_s
            if fixed_diagonal:
                g_p = ((1.0 - target) / float(k_p)) * eye_p
            else:
                g_p = 0.5 * (c_tilde[k_s:, k_s:] + c_tilde[k_s:, k_s:].T)
            g_mat = torch.block_diag(g_s, g_p)

            x_chol = torch.linalg.cholesky(c_tilde)
            y_chol = torch.linalg.cholesky(g_mat)
            if separate_shape_alpha:
                f_wh = torch.linalg.solve_triangular(y_chol, x_chol, upper=False)
                with torch.no_grad():
                    rot_w = _polar_factor_exact(f_wh)
                w2_shape_whitened: Tensor | None = (f_wh - rot_w).square().sum().clamp_min(0.0)
                if compute_diagnostics:
                    with torch.no_grad():
                        rotation = _polar_factor_exact(y_chol.T @ x_chol)
                        w2_shape = (x_chol - y_chol @ rotation).square().sum().clamp_min(0.0)
                else:
                    w2_shape = c_h.new_full((), float("nan"))
            else:
                w2_shape_whitened = None
                with torch.no_grad():
                    rotation = _polar_factor_exact(y_chol.T @ x_chol)
                w2_shape = (x_chol - y_chol @ rotation).square().sum().clamp_min(0.0)
            w2_sq = w2_eta_live + w2_shape
        else:
            t_raw = c_h.diagonal().sum()
            t_scale = torch.where(t_raw > 0.0, t_raw, t_raw.new_full((), eps_f))
            eye_d = torch.eye(d, dtype=torch.float64, device=h.device)
            c_reg = c_h + (reg * t_scale / float(d)) * eye_d

            t = c_reg.diagonal().sum()
            c_norm = c_reg / t
            c_norm = 0.5 * (c_norm + c_norm.T)
            s_norm = c_norm[:k_s, :k_s]
            p_norm = c_norm[k_s:, k_s:]
            tr_s_norm = s_norm.diagonal().sum()
            tr_p_norm = p_norm.diagonal().sum()
            e = tr_s_norm.clamp(torch.finfo(torch.float64).tiny, math.nextafter(1.0, 0.0))

            g_s = (target / float(k_s)) * eye_s
            if fixed_diagonal:
                g_p = ((1.0 - target) / float(k_p)) * eye_p
            else:
                g_p = (1.0 - target) * (p_norm / tr_p_norm)
                g_p = 0.5 * (g_p + g_p.T)
            g_mat = torch.block_diag(g_s, g_p)

            x_chol = torch.linalg.cholesky(c_norm)
            y_chol = torch.linalg.cholesky(g_mat)
            with torch.no_grad():
                rotation = _polar_factor_exact(y_chol.T @ x_chol)
            w2_sq = (x_chol - y_chol @ rotation).square().sum().clamp_min(0.0)
            w2_eta_live = None
            w2_shape_whitened = None

        alpha = (2.0 / float(d)) * (
            k_s * (1.0 - target) / target + k_p * target / (1.0 - target)
        )
        if separate_shape_alpha:
            assert w2_eta_live is not None and w2_shape_whitened is not None
            if free_eta:
                d_w2 = (2.0 / float(d)) * w2_shape_whitened
            else:
                d_w2 = alpha * w2_eta_live + (2.0 / float(d)) * w2_shape_whitened
        else:
            d_w2 = alpha * w2_sq

        e_bet = c_reg.new_zeros(())
        if bsz >= 2:
            hs_m = h_shared.double().mean(dim=1)
            hp_m = h_private.double().mean(dim=1)
            e_s_bet = (hs_m - hs_m.mean(dim=0, keepdim=True)).square().sum() / float(bsz - 1)
            e_p_bet = (hp_m - hp_m.mean(dim=0, keepdim=True)).square().sum() / float(bsz - 1)
            if decoupled:
                e_s_scale = torch.where(e_s_bet > 0.0, e_s_bet, e_s_bet.new_full((), eps_f))
                e_p_scale = torch.where(e_p_bet > 0.0, e_p_bet, e_p_bet.new_full((), eps_f))
                e_s_r = e_s_bet + reg * e_s_scale
                e_p_r = e_p_bet + reg * e_p_scale
            else:
                bet_tot = e_s_bet + e_p_bet
                bet_scale = torch.where(bet_tot > 0.0, bet_tot, bet_tot.new_full((), eps_f))
                reg_b = reg * bet_scale / float(d)
                e_s_r = e_s_bet + k_s * reg_b
                e_p_r = e_p_bet + k_p * reg_b
            e_bet = (e_s_r / (e_s_r + e_p_r)).clamp(torch.finfo(torch.float64).tiny, math.nextafter(1.0, 0.0))
            if bet_target is not None:
                if w2_between:
                    h_w2_bet = (
                        (torch.sqrt(e_bet) - math.sqrt(bet_target)).square()
                        + (torch.sqrt(1.0 - e_bet) - math.sqrt(1.0 - bet_target)).square()
                    )
                    alpha_bet = (2.0 / float(d)) * (
                        k_s * (1.0 - bet_target) / bet_target + k_p * bet_target / (1.0 - bet_target)
                    )
                    d_between = (alpha_bet * h_w2_bet).clamp_min(0.0)
                else:
                    def hfun(u: Tensor) -> Tensor:
                        return u - torch.log(u) - 1.0

                    d_between = (
                        (k_s * hfun(e_bet / bet_target) + k_p * hfun((1.0 - e_bet) / (1.0 - bet_target))) / float(d)
                    ).clamp_min(0.0)
            else:
                d_between = c_reg.new_zeros(())
        else:
            d_between = c_reg.new_zeros(())

        loss_geom = (d_w2 + d_between) if preserve_fp64 else (d_w2 + d_between).float()

        with torch.no_grad():
            e_det = e.detach()
            def hfun_detached(u: Tensor) -> Tensor:
                return u - torch.log(u) - 1.0

            if free_eta:
                eta_term = c_reg.new_zeros(())
            else:
                eta_term = (
                    k_s * hfun_detached(e_det / target)
                    + k_p * hfun_detached((1.0 - e_det) / (1.0 - target))
                ) / float(d)
            w2_eta = (
                w2_eta_live.detach()
                if w2_eta_live is not None
                else (
                    (torch.sqrt(e_det) - math.sqrt(target)).square()
                    + (torch.sqrt(1.0 - e_det) - math.sqrt(1.0 - target)).square()
                )
            )
            tr_s_raw = c_h[:k_s, :k_s].diagonal().sum()
            tr_p_raw = c_h[k_s:, k_s:].diagonal().sum()
            raw_tot = tr_s_raw + tr_p_raw
            raw_denom = torch.where(raw_tot > 0.0, raw_tot, raw_tot.new_full((), eps_f))
            eta_hat = tr_s_raw / raw_denom

            s32 = h_shared.detach().float()
            if m_len >= 2:
                sn = F.normalize(s32, dim=-1, eps=1e-8)
                gram = torch.bmm(sn, sn.transpose(1, 2))
                off_m = ~torch.eye(m_len, dtype=torch.bool, device=gram.device)
                within_diversity = 1.0 - gram[:, off_m].mean()
            else:
                within_diversity = s32.new_zeros(())

            if compute_diagnostics:
                s_det = s_norm.detach()
                p_det = p_norm.detach()
                c_det = c_norm.detach()
                sign_c, logdet_c = torch.linalg.slogdet(c_det)
                sign_s, logdet_s = torch.linalg.slogdet(s_det)
                sign_p, logdet_p = torch.linalg.slogdet(p_det)
                if (
                    not bool((sign_c > 0).item())
                    or not bool((sign_s > 0).item())
                    or not bool((sign_p > 0).item())
                ):
                    raise FloatingPointError("regularized normalized covariance is not positive definite")
                tr_s_det = s_det.diagonal().sum()
                tr_p_det = p_det.diagonal().sum()
                burg_term = (k_s * torch.log(tr_s_det / float(k_s)) - logdet_s) / float(d)
                mi_term = (logdet_s + logdet_p - logdet_c).clamp_min(0.0) / float(d)
                tr_term = k_s * (e_det / target - 1.0) + k_p * ((1.0 - e_det) / (1.0 - target) - 1.0)
                if fixed_diagonal:
                    logdet_g_ref = (
                        k_s * math.log(target / float(k_s))
                        + k_p * math.log((1.0 - target) / float(k_p))
                    )
                else:
                    logdet_g_ref = (
                        k_s * math.log(target / float(k_s))
                        + k_p * torch.log((1.0 - target) / tr_p_det)
                        + logdet_p
                    )
                d_kl_ref = ((tr_term + logdet_g_ref - logdet_c) / float(d)).clamp_min(0.0)

                if not decorr_only_shared:
                    evals_s_unit = _psd_eigvalsh_fp64_cpu(s_det / e_det)
                    if evals_s_unit is not None:
                        j_s = (1.0 - torch.sqrt(evals_s_unit).sum() / math.sqrt(float(k_s))).clamp_min(0.0)
                        s_scale_iso = torch.full((), target, dtype=torch.float64) if decoupled else torch.sqrt(e_det.cpu() * target)
                        w2_shared_iso = (2.0 * s_scale_iso * j_s).to(device=h.device)
                    else:
                        w2_shared_iso = c_det.new_full((), float("nan"))
                else:
                    w2_shared_iso = c_det.new_zeros(())
                if fixed_diagonal:
                    evals_p_unit = _psd_eigvalsh_fp64_cpu(p_det / tr_p_det)
                    if evals_p_unit is not None:
                        j_p = (1.0 - torch.sqrt(evals_p_unit).sum() / math.sqrt(float(k_p))).clamp_min(0.0)
                        p_scale_iso = (
                            torch.full((), 1.0 - target, dtype=torch.float64)
                            if decoupled
                            else torch.sqrt((1.0 - e_det.cpu()) * (1.0 - target))
                        )
                        w2_priv_iso = (2.0 * p_scale_iso * j_p).to(device=h.device)
                    else:
                        w2_priv_iso = c_det.new_full((), float("nan"))
                else:
                    w2_priv_iso = c_det.new_zeros(())
                w2_cross = (w2_sq.detach() - w2_eta - w2_shared_iso - w2_priv_iso).clamp_min(0.0)

                evals64 = _psd_eigvalsh_fp64_cpu(c_h[:k_s, :k_s])
                eval_sum = evals64.sum() if evals64 is not None else None
                if evals64 is None:
                    eff_rank = s32.new_full((), float("nan"))
                    stable_rank = s32.new_full((), float("nan"))
                    kappa = s32.new_full((), float("nan"))
                elif eval_sum is not None and float(eval_sum.item()) > 1e-12:
                    probs = evals64 / eval_sum
                    pos_probs = probs[probs > 1e-12]
                    eff_rank = torch.exp(-(pos_probs * torch.log(pos_probs)).sum()).to(device=s32.device, dtype=torch.float32)
                    frob_sq = evals64.square().sum()
                    stable_rank = (eval_sum.square() / frob_sq.clamp_min(1e-24)).to(device=s32.device, dtype=torch.float32)
                    kappa = (evals64[-1] / evals64[0].clamp_min(1e-12)).to(device=s32.device, dtype=torch.float32)
                else:
                    eff_rank = s32.new_zeros(())
                    stable_rank = s32.new_zeros(())
                    kappa = s32.new_zeros(())
            else:
                nan_scalar = s32.new_full((), float("nan"))
                burg_term = nan_scalar
                mi_term = nan_scalar
                d_kl_ref = nan_scalar
                w2_shared_iso = nan_scalar
                w2_cross = nan_scalar
                eff_rank = nan_scalar
                stable_rank = nan_scalar
                kappa = nan_scalar

    return loss_geom, {
        "eta_hat": eta_hat.float().detach(),
        "eta_between": e_bet.float().detach(),
        "within_diversity": within_diversity.detach(),
        "eff_rank": eff_rank.detach(),
        "stable_rank": stable_rank.detach(),
        "kappa": kappa.detach(),
        "loss_burg": burg_term.float().detach(),
        "loss_mi": mi_term.float().detach(),
        "loss_eta_kl": eta_term.float().detach(),
        "loss_d_kl": d_kl_ref.float().detach(),
        "loss_d_w2": d_w2.float().detach(),
        "loss_w2_sq": w2_sq.float().detach(),
        "loss_w2_eta": w2_eta.float().detach(),
        "loss_w2_shared_iso": w2_shared_iso.float().detach(),
        "loss_w2_cross": w2_cross.float().detach(),
        "loss_w2_shape_whitened": (
            w2_shape_whitened.float().detach()
            if w2_shape_whitened is not None
            else s32.new_full((), float("nan"))
        ),
        "loss_d_between": d_between.float().detach(),
    }


def _iter_valid_token_chunks(x_tokens: Tensor, mask: Tensor | None, chunk_tokens: int):
    if x_tokens.ndim == 2:
        for start in range(0, int(x_tokens.shape[0]), chunk_tokens):
            stop = min(int(x_tokens.shape[0]), start + chunk_tokens)
            xb = x_tokens[start:stop]
            if mask is not None:
                xb = xb[mask[start:stop].bool()]
            if xb.shape[0] > 0:
                yield xb
    else:
        for b in range(int(x_tokens.shape[0])):
            xb = x_tokens[b]
            if mask is not None:
                xb = xb[mask[b].bool()]
            for start in range(0, int(xb.shape[0]), chunk_tokens):
                stop = min(int(xb.shape[0]), start + chunk_tokens)
                if stop > start:
                    yield xb[start:stop]


def fit_reference_whitener(
    x_tokens: Tensor,
    *,
    rho_rel: float = 1e-3,
    mask: Tensor | None = None,
) -> Tensor:
    """Fit a symmetric FP32 inverse-square-root covariance whitener for pure-text reference tokens.

    The covariance pass is chunked and accumulated in FP64 on CPU, so large token banks do not require
    a second full FP32/FP64 copy. The returned matrix lives on the input device.
    """
    if x_tokens.ndim not in (2, 3):
        raise ValueError(f"x_tokens must be 2D (N, D) or 3D (B, T, D), got {tuple(x_tokens.shape)}")
    if x_tokens.shape[-1] < 1 or x_tokens.numel() == 0:
        raise ValueError(f"x_tokens has an empty dimension: {tuple(x_tokens.shape)}")
    if not torch.is_floating_point(x_tokens):
        raise ValueError(f"x_tokens must be floating point, got dtype {x_tokens.dtype}")
    rho = _check_finite_float("rho_rel", rho_rel, min_val=0.0, strict_min=True)

    dim = int(x_tokens.shape[-1])
    if mask is not None:
        expected = tuple(x_tokens.shape[:-1])
        if mask.shape != expected:
            raise ValueError(f"mask must have shape {expected}, got {tuple(mask.shape)}")
        if mask.device != x_tokens.device:
            raise ValueError(f"mask on {mask.device}, expected {x_tokens.device}")

    chunk_tokens = 4096
    n_tok = 0
    sum_vec = torch.zeros(dim, dtype=torch.float64)
    for xb in _iter_valid_token_chunks(x_tokens, mask, chunk_tokens):
        x64 = xb.to(device="cpu", dtype=torch.float64)
        if not bool(torch.isfinite(x64).all()):
            raise ValueError("x_tokens contains non-finite values on valid tokens")
        n_tok += int(x64.shape[0])
        sum_vec += x64.sum(dim=0)
    if n_tok < 2:
        raise ValueError(f"need at least 2 valid reference tokens, got {n_tok}")

    mean = sum_vec / float(n_tok)
    cov = torch.zeros((dim, dim), dtype=torch.float64)
    for xb in _iter_valid_token_chunks(x_tokens, mask, chunk_tokens):
        x64 = xb.to(device="cpu", dtype=torch.float64) - mean
        cov += x64.T @ x64
    cov /= float(n_tok - 1)
    cov = 0.5 * (cov + cov.T)

    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp_min(0.0)
    rho0 = rho * max(float(evals.mean().item()), 1e-12)
    inv_sqrt = (evals + rho0).rsqrt()
    white = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T
    white = 0.5 * (white + white.T)
    return white.to(device=x_tokens.device, dtype=torch.float32)


def fit_reference_whitener_from_chunks(
    iter_pairs: Callable[[], Iterable[tuple[Tensor, Tensor | None]]],
    dim: int,
    *,
    rho_rel: float = 1e-3,
    device: torch.device | str | None = None,
) -> Tensor:
    """Fit the FP32 inverse-square-root whitener over a streaming shard iterator in two FP64 CPU passes."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"dim must be a positive int, got {dim!r}")
    rho = _check_finite_float("rho_rel", rho_rel, min_val=0.0, strict_min=True)

    chunk_tokens = 4096
    n_tok = 0
    sum_vec = torch.zeros(dim, dtype=torch.float64)
    for x_tok, mask in iter_pairs():
        if x_tok.ndim not in (2, 3) or int(x_tok.shape[-1]) != dim:
            raise ValueError(f"chunk shape {tuple(x_tok.shape)} incompatible with dim={dim}")
        for xb in _iter_valid_token_chunks(x_tok, mask, chunk_tokens):
            x64 = xb.to(device="cpu", dtype=torch.float64)
            if not bool(torch.isfinite(x64).all()):
                raise ValueError("chunk contains non-finite values on valid tokens")
            n_tok += int(x64.shape[0])
            sum_vec += x64.sum(dim=0)
    if n_tok < 2:
        raise ValueError(f"need at least 2 valid reference tokens, got {n_tok}")

    mean = sum_vec / float(n_tok)
    cov = torch.zeros((dim, dim), dtype=torch.float64)
    for x_tok, mask in iter_pairs():
        for xb in _iter_valid_token_chunks(x_tok, mask, chunk_tokens):
            x64 = xb.to(device="cpu", dtype=torch.float64) - mean
            cov += x64.T @ x64
    cov /= float(n_tok - 1)
    cov = 0.5 * (cov + cov.T)

    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp_min(0.0)
    rho0 = rho * max(float(evals.mean().item()), 1e-12)
    inv_sqrt = (evals + rho0).rsqrt()
    white = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T
    white = 0.5 * (white + white.T)
    target_dev = torch.device("cpu") if device is None else torch.device(device)
    return white.to(device=target_dev, dtype=torch.float32)


def _masked_word_variance(cost: Tensor, z_valid: Tensor) -> Tensor:
    """Variance over valid patches for each word column of a ``(B, M, T)`` cost matrix."""
    z_mask = z_valid.unsqueeze(2)
    zero = torch.zeros_like(cost)
    cost_valid = torch.where(z_mask, cost, zero)
    z_count = z_valid.sum(dim=1).clamp_min(1).to(dtype=cost.dtype).unsqueeze(1)
    mean = cost_valid.sum(dim=1) / z_count
    mean_sq = torch.where(z_mask, cost.square(), zero).sum(dim=1) / z_count
    return (mean_sq - mean.square()).clamp_min(0.0)


def _pairwise_sq_distance_per_dim(a: Tensor, b: Tensor) -> Tensor:
    a_sq = a.square().sum(dim=-1)
    b_sq = b.square().sum(dim=-1)
    dist = a_sq.unsqueeze(2) + b_sq.unsqueeze(1) - 2.0 * torch.bmm(a, b.transpose(1, 2))
    return dist.clamp_min(0.0) / float(a.shape[-1])


def noise_calibrated_transport_loss(
    z_mod: Tensor,
    y_tok: Tensor,
    a_whiten: Tensor,
    *,
    y_mask: Tensor | None = None,
    z_mask: Tensor | None = None,
    eps: float = 1e-12,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Noise-calibrated closed-form entropic one-sided transport from words to modality patches.

    The noise scale is estimated only from mismatched batch pairs and detached. The differentiable
    transport objective itself is one log-sum-exp evaluation, with no Sinkhorn iteration.
    """
    if z_mod.ndim != 3 or y_tok.ndim != 3:
        raise ValueError(f"expected 3D z_mod and y_tok, got {tuple(z_mod.shape)} and {tuple(y_tok.shape)}")
    if a_whiten.ndim != 2 or a_whiten.shape[0] != a_whiten.shape[1]:
        raise ValueError(f"a_whiten must be square 2D (D, D), got {tuple(a_whiten.shape)}")
    if z_mod.device != y_tok.device or z_mod.device != a_whiten.device:
        raise ValueError(
            f"device mismatch: z_mod on {z_mod.device}, y_tok on {y_tok.device}, a_whiten on {a_whiten.device}"
        )
    if z_mod.shape[0] != y_tok.shape[0] or z_mod.shape[-1] != y_tok.shape[-1]:
        raise ValueError(f"batch/dim mismatch: z_mod={tuple(z_mod.shape)} vs y_tok={tuple(y_tok.shape)}")
    if a_whiten.shape[0] != z_mod.shape[-1]:
        raise ValueError(f"a_whiten dim {tuple(a_whiten.shape)} does not match token dim {z_mod.shape[-1]}")
    bsz, m_len, dim = z_mod.shape
    t_len = int(y_tok.shape[1])
    if bsz < 1 or m_len < 1 or t_len < 1 or dim < 1:
        raise ValueError(f"empty dimensions not allowed: z_mod={tuple(z_mod.shape)}, y_tok={tuple(y_tok.shape)}")
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)

    device = z_mod.device
    if z_mask is not None:
        if z_mask.ndim != 2 or z_mask.shape != (bsz, m_len):
            raise ValueError(f"z_mask must have shape {(bsz, m_len)}, got {tuple(z_mask.shape)}")
        if z_mask.device != device:
            raise ValueError(f"z_mask on {z_mask.device}, expected {device}")
        z_valid = z_mask.bool()
    else:
        z_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)
    if y_mask is not None:
        if y_mask.ndim != 2 or y_mask.shape != (bsz, t_len):
            raise ValueError(f"y_mask must have shape {(bsz, t_len)}, got {tuple(y_mask.shape)}")
        if y_mask.device != device:
            raise ValueError(f"y_mask on {y_mask.device}, expected {device}")
        y_valid = y_mask.bool()
    else:
        y_valid = torch.ones((bsz, t_len), dtype=torch.bool, device=device)
    if not bool(z_valid.any(dim=1).all()):
        raise ValueError("z_mask has a row with zero valid tokens")
    if not bool(y_valid.any(dim=1).all()):
        raise ValueError("y_mask has a row with zero valid tokens")

    with torch.autocast(device_type=device.type, enabled=False):
        aw = a_whiten.float()
        zw = z_mod.float() @ aw
        xw = y_tok.float() @ aw
        if not bool(torch.isfinite(zw).all()) or not bool(torch.isfinite(xw).all()):
            raise ValueError("z_mod, y_tok, and a_whiten must produce finite whitened tokens")
        d_ij = _pairwise_sq_distance_per_dim(zw, xw)

        with torch.no_grad():
            neg_var_sum = torch.zeros(bsz, dtype=torch.float32, device=device)
            neg_count = torch.zeros(bsz, dtype=torch.float32, device=device)
            if bsz >= 2:
                n_shifts = min(bsz - 1, 8)
                for shift in range(1, n_shifts + 1):
                    xw_shift = torch.roll(xw, shifts=-shift, dims=0)
                    y_valid_shift = torch.roll(y_valid, shifts=-shift, dims=0)
                    d_neg = _pairwise_sq_distance_per_dim(zw, xw_shift)
                    var_word = _masked_word_variance(d_neg, z_valid)
                    neg_var_sum += (var_word * y_valid_shift.float()).sum(dim=1)
                    neg_count += y_valid_shift.sum(dim=1).float()
            else:
                var_word = _masked_word_variance(d_ij, z_valid)
                neg_var_sum += (var_word * y_valid.float()).sum(dim=1)
                neg_count += y_valid.sum(dim=1).float()
            mean_neg_var = neg_var_sum / neg_count.clamp_min(1.0)
            s_b = torch.sqrt(eps_f + mean_neg_var).view(bsz, 1, 1).detach()

        z_count = z_valid.sum(dim=1).clamp_min(1).float()
        log_a = torch.where(
            z_valid,
            (-torch.log(z_count)).unsqueeze(1).expand(bsz, m_len),
            torch.full((bsz, m_len), float("-inf"), dtype=torch.float32, device=device),
        )
        valid_pair = z_valid.unsqueeze(2) & y_valid.unsqueeze(1)
        d_masked = torch.where(valid_pair, d_ij, torch.full_like(d_ij, float("inf")))
        d_min = d_masked.amin(dim=1, keepdim=True)
        d_min = torch.where(torch.isfinite(d_min), d_min, torch.zeros_like(d_min))
        d_centered = torch.where(valid_pair, d_ij - d_min, torch.zeros_like(d_ij))
        logits = log_a.unsqueeze(2) - d_centered / s_b
        logits = torch.where(valid_pair, logits, torch.full_like(logits, float("-inf")))
        lse = torch.logsumexp(logits, dim=1)
        t_word = d_min.squeeze(1) - s_b.squeeze(1) * lse
        t_word = torch.where(y_valid, t_word, torch.zeros_like(t_word))
        y_count = y_valid.sum(dim=1).clamp_min(1).float()
        t_sample = t_word.sum(dim=1) / y_count
        loss_t = t_sample.mean()

        with torch.no_grad():
            diag_logits = log_a.unsqueeze(2) - d_ij / s_b
            w_col = torch.softmax(diag_logits, dim=1)
            w_col = torch.where(y_valid.unsqueeze(1), w_col, torch.zeros_like(w_col))
            b_j = 1.0 / y_count
            r_norm = (w_col * b_j.view(bsz, 1, 1)).sum(dim=2)

            e_q_per_b = (w_col * d_ij * b_j.view(bsz, 1, 1)).sum(dim=(1, 2))
            e_q_dist = e_q_per_b.mean()
            s_noise = s_b.mean()

            h_word = -torch.xlogy(w_col, w_col).sum(dim=1)
            valid_words = y_valid.sum().clamp_min(1).float()
            word_cond_entropy = (h_word * y_valid.float()).sum() / valid_words
            word_eff_patches = (torch.exp(h_word) * y_valid.float()).sum() / valid_words

            h_row = -torch.xlogy(r_norm, r_norm).sum(dim=1)
            effective_patches = torch.exp(h_row).mean()
            mean_word_h_per_b = (h_word * y_valid.float()).sum(dim=1) / y_count
            mutual_info_iq = (h_row - mean_word_h_per_b).mean()

    return loss_t, {
        "e_q_dist": e_q_dist.detach(),
        "s_noise": s_noise.detach(),
        "word_cond_entropy": word_cond_entropy.detach(),
        "word_eff_patches": word_eff_patches.detach(),
        "effective_patches": effective_patches.detach(),
        "mutual_info_iq": mutual_info_iq.detach(),
    }


def _polar_cost_block(
    z_hat: Tensor,
    z_logn: Tensor,
    x_hat: Tensor,
    x_logn: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Canonical log-polar squared distance on ``S^{D-1} x R_+``: ``(1 - cos) + 0.5 * (log||z|| - log||x||)^2``."""
    cos = torch.matmul(z_hat, x_hat.transpose(-2, -1))
    d_ang = (1.0 - cos).clamp_min(0.0)
    d_rad = 0.5 * (z_logn.unsqueeze(-1) - x_logn.unsqueeze(-2)).square()
    return d_ang + d_rad, d_ang, d_rad


def _softmin_free_energy_from_cost(
    d_bc: Tensor,
    z_valid: Tensor,
    y_valid: Tensor,
    log_a: Tensor,
    s_b: Tensor,
) -> Tensor:
    """One-sided latent-variable free energy ``T(Z_b, X_c)`` for batch-aligned cost ``(B, M, T)``."""
    valid_pair = z_valid.unsqueeze(2) & y_valid.unsqueeze(1)
    inf_like = torch.full_like(d_bc, float("inf"))
    d_masked = torch.where(valid_pair, d_bc, inf_like)
    d_min = d_masked.amin(dim=1, keepdim=True)
    d_min = torch.where(torch.isfinite(d_min), d_min, torch.zeros_like(d_min))
    d_centered = torch.where(valid_pair, d_bc - d_min, torch.zeros_like(d_bc))
    logits = log_a.unsqueeze(2) - d_centered / s_b
    logits = torch.where(valid_pair, logits, torch.full_like(logits, float("-inf")))
    lse = torch.logsumexp(logits, dim=1)
    t_word = d_min.squeeze(1) - s_b.squeeze(1) * lse
    t_word = torch.where(y_valid, t_word, torch.zeros_like(t_word))
    y_count = y_valid.sum(dim=1).clamp_min(1).to(dtype=d_bc.dtype)
    return t_word.sum(dim=1) / y_count


_EBM_MAX_BLOCK_ELEMS = 16_000_000


def contrastive_ebm_transport_loss(
    z_mod: Tensor,
    y_tok: Tensor,
    *,
    y_mask: Tensor | None = None,
    z_mask: Tensor | None = None,
    eps: float = 1e-12,
    normalize_contrast: bool = False,
    compute_diagnostics: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Regularized Contrastive Latent-Variable EBM alignment loss in canonical log-polar coordinates.

    Uses the zero-hyperparameter canonical product-manifold distance on ``S^{D-1} x R_+``:
        ``d(z_i, x_j) = (1 - cos(z_i, x_j)) + 0.5 * (log ||z_i|| - log ||x_j||)^2``,
    which eliminates rank-bounded full-whitening floors and attention-sink squared-L2 explosions
    while strictly anchoring both direction and absolute norm (``d(z, x) == 0 <=> z == x``) for
    downstream pure-text bridges.

    Combines positive-pair latent-variable free energy ``mean_b T_{bb}`` with double-centered
    symmetric contrastive free energy ``tau * CE_sym(-T_dc / tau, id)`` over all in-batch pairs
    ``(b, c)``. Double-centering ``T_dc = P_dc(T)`` identically cancels per-sample and per-caption
    baseline offsets ``(u_b, v_c)`` and guarantees zero negative-curvature hub instability.
    """
    if z_mod.ndim != 3 or y_tok.ndim != 3:
        raise ValueError(f"expected 3D z_mod and y_tok, got {tuple(z_mod.shape)} and {tuple(y_tok.shape)}")
    if z_mod.device != y_tok.device:
        raise ValueError(f"device mismatch: z_mod on {z_mod.device}, y_tok on {y_tok.device}")
    if z_mod.shape[0] != y_tok.shape[0] or z_mod.shape[-1] != y_tok.shape[-1]:
        raise ValueError(f"batch/dim mismatch: z_mod={tuple(z_mod.shape)} vs y_tok={tuple(y_tok.shape)}")
    bsz, m_len, dim = z_mod.shape
    t_len = int(y_tok.shape[1])
    if bsz < 1 or m_len < 1 or t_len < 1 or dim < 1:
        raise ValueError(f"empty dimensions not allowed: z_mod={tuple(z_mod.shape)}, y_tok={tuple(y_tok.shape)}")
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)

    device = z_mod.device
    if z_mask is not None:
        if z_mask.ndim != 2 or z_mask.shape != (bsz, m_len):
            raise ValueError(f"z_mask must have shape {(bsz, m_len)}, got {tuple(z_mask.shape)}")
        if z_mask.device != device:
            raise ValueError(f"z_mask on {z_mask.device}, expected {device}")
        z_valid = z_mask.bool()
    else:
        z_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)
    if y_mask is not None:
        if y_mask.ndim != 2 or y_mask.shape != (bsz, t_len):
            raise ValueError(f"y_mask must have shape {(bsz, t_len)}, got {tuple(y_mask.shape)}")
        if y_mask.device != device:
            raise ValueError(f"y_mask on {y_mask.device}, expected {device}")
        y_valid = y_mask.bool()
    else:
        y_valid = torch.ones((bsz, t_len), dtype=torch.bool, device=device)
    work_dtype = torch.float64 if (z_mod.dtype == torch.float64 and y_tok.dtype == torch.float64) else torch.float32

    with torch.autocast(device_type=device.type, enabled=False):
        zf = z_mod.to(dtype=work_dtype)
        xf = y_tok.to(dtype=work_dtype)
        # Single host-device sync on the valid fast path (unpacks exact error only on failure).
        ok_all = (
            z_valid.any(dim=1).all()
            & y_valid.any(dim=1).all()
            & torch.isfinite(zf).all()
            & torch.isfinite(xf).all()
        )
        if not bool(ok_all.item()):
            if not bool(z_valid.any(dim=1).all()):
                raise ValueError("z_mask has a row with zero valid tokens")
            if not bool(y_valid.any(dim=1).all()):
                raise ValueError("y_mask has a row with zero valid tokens")
            raise ValueError("z_mod and y_tok must contain only finite values")

        zf = torch.where(z_valid.unsqueeze(-1), zf, torch.zeros_like(zf))
        xf = torch.where(y_valid.unsqueeze(-1), xf, torch.zeros_like(xf))
        z_sq = zf.square().sum(dim=-1).clamp_min(0.0)
        x_sq = xf.square().sum(dim=-1).clamp_min(0.0)
        z_norm = torch.sqrt(z_sq + eps_f)
        x_norm = torch.sqrt(x_sq + eps_f)
        z_hat = zf / z_norm.unsqueeze(-1)
        x_hat = xf / x_norm.unsqueeze(-1)
        z_logn = 0.5 * torch.log(z_sq + eps_f)
        x_logn = 0.5 * torch.log(x_sq + eps_f)

        z_count = z_valid.sum(dim=1).clamp_min(1).to(dtype=work_dtype)
        y_count = y_valid.sum(dim=1).clamp_min(1).to(dtype=work_dtype)
        log_a = torch.where(
            z_valid,
            (-torch.log(z_count)).unsqueeze(1).expand(bsz, m_len),
            torch.full((bsz, m_len), float("-inf"), dtype=work_dtype, device=device),
        )

        # Single batched GEMM for all (B, B, M, T) pairs (chunked along c only when >_EBM_MAX_BLOCK_ELEMS).
        max_block_elems = int(_EBM_MAX_BLOCK_ELEMS)
        elems_per_c = max(1, bsz * m_len * t_len)
        c_chunk = bsz if (bsz * elems_per_c <= max_block_elems) else max(1, max_block_elems // elems_per_c)

        z_flat = z_hat.reshape(bsz * m_len, dim)
        z_vf = z_valid.to(dtype=work_dtype)
        y_vf = y_valid.to(dtype=work_dtype)

        if c_chunk >= bsz:
            # Fast single-op path (bsz <= 64 standard training batches): 1 GEMM, 0 Python loops.
            x_flat = x_hat.reshape(bsz * t_len, dim)
            cos_all = (z_flat @ x_flat.T).view(bsz, m_len, bsz, t_len).permute(0, 2, 1, 3)
            d_ang_all = (1.0 - cos_all).clamp_min(0.0)
            d_rad_all = 0.5 * (z_logn[:, None, :, None] - x_logn[None, :, None, :]).square()
            d_all = d_ang_all + d_rad_all

            with torch.no_grad():
                d_det = d_all.detach()
                z_mask_4d = z_valid[:, None, :, None]
                zc = z_count[:, None, None]
                d_safe = torch.where(z_mask_4d, d_det, torch.zeros_like(d_det))
                mean_w = d_safe.sum(dim=2) / zc
                diff_w = torch.where(z_mask_4d, d_det - mean_w.unsqueeze(2), torch.zeros_like(d_det))
                var_w = (diff_w.square().sum(dim=2) / zc).clamp_min(0.0)
                if bsz >= 2:
                    pair_w = (~torch.eye(bsz, dtype=torch.bool, device=device)).to(dtype=work_dtype).unsqueeze(2) * y_vf[None, :, :]
                else:
                    pair_w = y_vf[None, :, :]
                mean_neg_var = (var_w * pair_w).sum(dim=(1, 2)) / pair_w.sum(dim=(1, 2)).clamp_min(1.0)
                s_b = torch.sqrt(eps_f + mean_neg_var).view(bsz, 1, 1).detach()

            valid_4d = z_valid[:, None, :, None] & y_valid[None, :, None, :]
            d_masked = d_all.masked_fill(~valid_4d, float("inf"))
            d_min = d_masked.amin(dim=2, keepdim=True)
            d_min = torch.where(torch.isfinite(d_min), d_min, torch.zeros_like(d_min))
            d_centered = torch.where(valid_4d, d_all - d_min, torch.zeros_like(d_all))
            logits = log_a[:, None, :, None] - d_centered / s_b[:, None, :, :]
            logits = logits.masked_fill(~valid_4d, float("-inf"))
            lse = torch.logsumexp(logits, dim=2)
            t_word = d_min.squeeze(2) - s_b[:, None, 0, :] * lse
            t_word = torch.where(y_valid[None, :, :], t_word, torch.zeros_like(t_word))
            t_mat = t_word.sum(dim=2) / y_count[None, :]

            if compute_diagnostics:
                ar = torch.arange(bsz, device=device)
                d_pos = d_all[ar, ar]
                d_pos_ang = d_ang_all[ar, ar]
                d_pos_rad = d_rad_all[ar, ar]
            else:
                d_pos = d_pos_ang = d_pos_rad = None
        else:
            # Memory-bounded chunked path for very large batches.
            with torch.no_grad():
                neg_var_sum = torch.zeros(bsz, dtype=work_dtype, device=device)
                neg_count = torch.zeros(bsz, dtype=work_dtype, device=device)
                z_mask_4d = z_valid[:, None, :, None]
                zc = z_count[:, None, None]
                b_idx = torch.arange(bsz, device=device)
                for c0 in range(0, bsz, c_chunk):
                    c1 = min(bsz, c0 + c_chunk)
                    clen = c1 - c0
                    xc_flat = x_hat[c0:c1].reshape(clen * t_len, dim)
                    cos_blk = (z_flat @ xc_flat.T).view(bsz, m_len, clen, t_len).permute(0, 2, 1, 3)
                    d_blk = (1.0 - cos_blk).clamp_min(0.0) + 0.5 * (
                        z_logn[:, None, :, None] - x_logn[None, c0:c1, None, :]
                    ).square()
                    d_safe = torch.where(z_mask_4d, d_blk, torch.zeros_like(d_blk))
                    mean_w = d_safe.sum(dim=2) / zc
                    diff_w = torch.where(z_mask_4d, d_blk - mean_w.unsqueeze(2), torch.zeros_like(d_blk))
                    var_w = (diff_w.square().sum(dim=2) / zc).clamp_min(0.0)
                    c_idx = torch.arange(c0, c1, device=device)
                    if bsz >= 2:
                        neq = (b_idx[:, None] != c_idx[None, :]).to(dtype=work_dtype).unsqueeze(2)
                        pw = neq * y_vf[None, c0:c1, :]
                    else:
                        pw = y_vf[None, c0:c1, :]
                    neg_var_sum += (var_w * pw).sum(dim=(1, 2))
                    neg_count += pw.sum(dim=(1, 2))
                s_b = torch.sqrt(eps_f + neg_var_sum / neg_count.clamp_min(1.0)).view(bsz, 1, 1).detach()

            t_chunks: list[Tensor] = []
            for c0 in range(0, bsz, c_chunk):
                c1 = min(bsz, c0 + c_chunk)
                clen = c1 - c0
                xc_flat = x_hat[c0:c1].reshape(clen * t_len, dim)
                cos_blk = (z_flat @ xc_flat.T).view(bsz, m_len, clen, t_len).permute(0, 2, 1, 3)
                d_blk = (1.0 - cos_blk).clamp_min(0.0) + 0.5 * (
                    z_logn[:, None, :, None] - x_logn[None, c0:c1, None, :]
                ).square()
                valid_4d = z_valid[:, None, :, None] & y_valid[None, c0:c1, None, :]
                d_masked = d_blk.masked_fill(~valid_4d, float("inf"))
                d_min = d_masked.amin(dim=2, keepdim=True)
                d_min = torch.where(torch.isfinite(d_min), d_min, torch.zeros_like(d_min))
                d_centered = torch.where(valid_4d, d_blk - d_min, torch.zeros_like(d_blk))
                logits = log_a[:, None, :, None] - d_centered / s_b[:, None, :, :]
                logits = logits.masked_fill(~valid_4d, float("-inf"))
                lse = torch.logsumexp(logits, dim=2)
                t_word = d_min.squeeze(2) - s_b[:, None, 0, :] * lse
                t_word = torch.where(y_valid[None, c0:c1, :], t_word, torch.zeros_like(t_word))
                t_chunks.append(t_word.sum(dim=2) / y_count[None, c0:c1])
            t_mat = torch.cat(t_chunks, dim=1)
            if compute_diagnostics:
                d_pos, d_pos_ang, d_pos_rad = _polar_cost_block(z_hat, z_logn, x_hat, x_logn)
            else:
                d_pos = d_pos_ang = d_pos_rad = None

        loss_pos = t_mat.diagonal().mean()
        if bsz >= 2:
            if bsz == 2:
                warnings.warn(
                    "contrastive_ebm_transport_loss called with bsz=2 paired samples: "
                    "a 2x2 double-centered cost matrix has zero off-diagonal variance so raw_tau "
                    "collapses to zero and tau_batch pins to tau_floor; use >= 4 paired samples.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            t_dc = (
                t_mat
                - t_mat.mean(dim=1, keepdim=True)
                - t_mat.mean(dim=0, keepdim=True)
                + t_mat.mean()
            )
            off_mask = ~torch.eye(bsz, dtype=torch.bool, device=device)
            raw_tau = torch.sqrt(eps_f + t_dc.detach()[off_mask].var(unbiased=False))
            if normalize_contrast:
                with torch.no_grad():
                    y_w = y_valid.to(dtype=work_dtype)
                    y_mean = (xf * y_w.unsqueeze(-1)).sum(dim=1) / y_w.sum(dim=1, keepdim=True).clamp_min(1.0)
                    y_bar = y_mean / torch.sqrt(y_mean.square().sum(dim=-1, keepdim=True) + eps_f)
                    sigma_cone = (1.0 - (y_bar @ y_bar.T)[off_mask].mean()).clamp(1e-2, 1.0)
                tau_floor = 0.25 * sigma_cone
                tau_batch = torch.maximum(raw_tau, tau_floor).detach()
                tau_floor_hit = (raw_tau <= tau_floor).float().detach()
            else:
                tau_batch = raw_tau.detach()
                sigma_cone = t_mat.new_zeros(())
                tau_floor_hit = t_mat.new_zeros(())
            logits_c = -t_dc / tau_batch
            labels = torch.arange(bsz, device=device)
            ce_sym = 0.5 * (F.cross_entropy(logits_c, labels) + F.cross_entropy(logits_c.T, labels))
            loss_contrast = (ce_sym / math.log(bsz)) if normalize_contrast else (tau_batch * ce_sym)
            with torch.no_grad():
                ebm_margin = t_mat.detach()[off_mask].mean() - t_mat.detach().diagonal().mean()
                ebm_acc = 0.5 * (
                    (logits_c.detach().argmax(dim=1) == labels).float().mean()
                    + (logits_c.detach().argmax(dim=0) == labels).float().mean()
                )
        else:
            tau_batch = t_mat.new_zeros(())
            sigma_cone = t_mat.new_zeros(())
            tau_floor_hit = t_mat.new_zeros(())
            loss_contrast = t_mat.new_zeros(())
            ebm_margin = t_mat.new_zeros(())
            ebm_acc = t_mat.new_ones(())

        loss_ebm = loss_pos + loss_contrast

        with torch.no_grad():
            s_noise = s_b.mean()
            if compute_diagnostics:
                assert d_pos is not None and d_pos_ang is not None and d_pos_rad is not None
                valid_pair = z_valid.unsqueeze(2) & y_valid.unsqueeze(1)
                d_pos_m = torch.where(valid_pair, d_pos, torch.full_like(d_pos, float("inf")))
                d_pos_min = d_pos_m.amin(dim=1, keepdim=True)
                d_pos_min = torch.where(torch.isfinite(d_pos_min), d_pos_min, torch.zeros_like(d_pos_min))
                diag_logits = log_a.unsqueeze(2) - torch.where(valid_pair, d_pos - d_pos_min, torch.zeros_like(d_pos)) / s_b
                diag_logits = torch.where(valid_pair, diag_logits, torch.full_like(diag_logits, float("-inf")))
                w_col = torch.softmax(diag_logits, dim=1)
                w_col = torch.where(y_valid.unsqueeze(1), w_col, torch.zeros_like(w_col))
                b_j = 1.0 / y_count
                r_norm = (w_col * b_j.view(bsz, 1, 1)).sum(dim=2)

                e_q_dist = (w_col * d_pos * b_j.view(bsz, 1, 1)).sum(dim=(1, 2)).mean()
                e_q_ang = (w_col * d_pos_ang * b_j.view(bsz, 1, 1)).sum(dim=(1, 2)).mean()
                e_q_rad = (w_col * d_pos_rad * b_j.view(bsz, 1, 1)).sum(dim=(1, 2)).mean()

                h_word = -torch.xlogy(w_col, w_col).sum(dim=1)
                valid_words = y_valid.sum().clamp_min(1).to(dtype=work_dtype)
                word_cond_entropy = (h_word * y_vf).sum() / valid_words
                word_eff_patches = (torch.exp(h_word) * y_vf).sum() / valid_words

                h_row = -torch.xlogy(r_norm, r_norm).sum(dim=1)
                effective_patches = torch.exp(h_row).mean()
                mean_word_h_per_b = (h_word * y_vf).sum(dim=1) / y_count
                mutual_info_iq = (h_row - mean_word_h_per_b).mean()
            else:
                nan_s = t_mat.new_full((), float("nan"))
                e_q_dist = e_q_ang = e_q_rad = nan_s
                word_cond_entropy = word_eff_patches = effective_patches = mutual_info_iq = nan_s

    return loss_ebm, {
        "e_q_dist": e_q_dist.float().detach(),
        "e_q_ang": e_q_ang.float().detach(),
        "e_q_rad": e_q_rad.float().detach(),
        "s_noise": s_noise.float().detach(),
        "tau_batch": tau_batch.float().detach(),
        "sigma_cone": sigma_cone.float().detach(),
        "tau_floor_hit": tau_floor_hit.float().detach(),
        "loss_ebm_pos": loss_pos.float().detach(),
        "loss_ebm_contrast": loss_contrast.float().detach(),
        "ebm_margin": ebm_margin.float().detach(),
        "ebm_acc": ebm_acc.float().detach(),
        "word_cond_entropy": word_cond_entropy.float().detach(),
        "word_eff_patches": word_eff_patches.float().detach(),
        "effective_patches": effective_patches.float().detach(),
        "mutual_info_iq": mutual_info_iq.float().detach(),
    }
