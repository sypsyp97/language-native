"""First-principles mathematical upgrades for alignable pretraining and multimodal injection.

Implements four composable modules:
  (A) Unified block-diagonal isotropic geometry loss (`isotropic_block_diag_loss`)
  (B) Log-domain stabilized unbalanced Sinkhorn OT token alignment (`unbalanced_sinkhorn_align_loss`)
  (C) Exact null-space orthogonal gradient projection (`project_grad_orthogonal_to_anchor`)
  (D) Attention-mass-invariant modality logit bias (`modality_attention_log_bias` & `MassInvariantCedWrapper`)
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from language_native.splicing.base import CedMultimodalLM, _build_sdpa_mask
from language_native.core.orthogonal_split import _psd_eigvalsh_fp64_cpu

__all__ = [
    "CED_MASS_INVARIANT_PATCH_SPEC",
    "MassInvariantCedWrapper",
    "build_mass_invariant_sdpa_mask",
    "isotropic_block_diag_loss",
    "make_subspace_anchor_constraints",
    "modality_attention_log_bias",
    "project_grad_orthogonal_to_anchor",
    "solve_unbalanced_sinkhorn_plan",
    "unbalanced_sinkhorn_align_loss",
]

CED_MASS_INVARIANT_PATCH_SPEC = """Exact 10-line integration hook for src/language_native/ced.py:
1. Add optional `stream_lengths: int | Sequence[int] | None = None` and
   `m_ref: float | None = None` arguments to `CedMultimodalLM.forward`.
2. In `_build_sdpa_mask`, accept optional `key_bias: Tensor | None = None`
   (shape `(S_k,)`), and replace the final two lines with:
       base = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
       if key_bias is not None:
           base = base + key_bias.to(dtype=dtype, device=allowed.device).view(1, 1, -1)
       mask = torch.where(allowed, base, torch.full_like(base, torch.finfo(dtype).min))
       return mask.unsqueeze(1)
3. On prefill when `m_ref is not None`, compute:
       bias = modality_attention_log_bias(stream_lengths or m_len, m_ref=m_ref, dtype=hidden.dtype, device=device)
       full_key_bias = torch.zeros((t_len + m_len,), dtype=hidden.dtype, device=device)
       full_key_bias[insert_pos : insert_pos + m_len] = bias
   and pass `key_bias=full_key_bias` to `_build_sdpa_mask` for `upper_mask`
   (`layer0`/`b1_mid`, setting `is_causal=False`) and `upper_b2_mask` (`b2_kv`),
   carrying `(insert_pos, bias)` on cached decode for layers `idx >= split`.
"""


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


# =============================================================================
# (A) Unified Block-Diagonal Isotropic Geometry Loss
# =============================================================================


def isotropic_block_diag_loss(
    h_shared: Tensor,
    h_private: Tensor,
    eta_target: float = 0.62,
    *,
    w_iso: float = 1.0,
    w_burg: float = 0.0,
    burg_delta: float = 1e-3,
    w_cross: float = 1.0,
    w_eta: float = 1.0,
    eta_between_target: float | None = None,
    w_eta_between: float = 0.0,
    eps: float = 1e-8,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Unified second-order moment objective driving Cov(H_shared) -> c*I, Cov(H_shared, H_private) -> 0,
    and shared variance share -> eta_target while leaving Cov(H_private) unconstrained.

    Normalizes Cov(H_shared) by its mean eigenvalue bar_lam_s = tr(Cov(H_shared)) / k_s so both the
    quadratic isotropy term (1/k_s) ||Cov(H_shared) / bar_lam_s - I||_F^2 and the optional
    scale-invariant Burg/Stein log-det barrier log(1 + delta) - (1/k_s) logdet(Cov_ss / bar_lam_s + delta*I)
    are degree-0 scale-invariant (zero radial conflict with eta_target) and O(k_s)-invariant.
    The Burg barrier supplies a -1/(u_i + delta) gradient preventing tail eigenvalue collapse (lambda_min -> 0)
    without requiring eigh in autograd.
    """
    if h_shared.ndim != 3 or h_private.ndim != 3 or h_shared.shape[:2] != h_private.shape[:2]:
        raise ValueError(
            f"expected 3D tensors with matching (B, M), got {tuple(h_shared.shape)} and {tuple(h_private.shape)}"
        )
    if h_shared.device != h_private.device:
        raise ValueError(f"device mismatch: h_shared on {h_shared.device}, h_private on {h_private.device}")
    bsz, m_len, k_s = h_shared.shape
    k_p = h_private.shape[-1]
    n_tok = bsz * m_len
    if n_tok < 2 or k_s < 2 or k_p < 1:
        raise ValueError(
            f"need B*M >= 2, k_s >= 2, k_p >= 1; got {tuple(h_shared.shape)} and {tuple(h_private.shape)}"
        )

    target = _check_float("eta_target", eta_target, min_val=0.0, strict_min=True, max_val=1.0, strict_max=True)
    w_iso_f = _check_float("w_iso", w_iso, min_val=0.0)
    w_burg_f = _check_float("w_burg", w_burg, min_val=0.0)
    burg_delta_f = _check_float("burg_delta", burg_delta, min_val=0.0, strict_min=True)
    w_cross_f = _check_float("w_cross", w_cross, min_val=0.0)
    w_eta_f = _check_float("w_eta", w_eta, min_val=0.0)
    w_bet_f = _check_float("w_eta_between", w_eta_between, min_val=0.0)
    bet_target = (
        None
        if eta_between_target is None
        else _check_float("eta_between_target", eta_between_target, min_val=0.0, strict_min=True, max_val=1.0, strict_max=True)
    )
    eps_f = _check_float("eps", eps, min_val=0.0, strict_min=True)

    with torch.autocast(device_type=h_shared.device.type, enabled=False):
        s32 = h_shared.float()
        p32 = h_private.float()
        s_flat = s32.reshape(n_tok, k_s)
        p_flat = p32.reshape(n_tok, k_p)

        mu_s = s_flat.mean(dim=0, keepdim=True)
        mu_p = p_flat.mean(dim=0, keepdim=True)
        s_c = s_flat - mu_s
        p_c = p_flat - mu_p

        denom = float(n_tok - 1)
        cov_ss = (s_c.T @ s_c) / denom
        cov_sp = (s_c.T @ p_c) / denom

        e_s = cov_ss.diagonal().sum()
        e_p = p_c.square().sum() / denom
        bar_lam_s = e_s / float(k_s)
        bar_lam_p = e_p / float(k_p)

        # 1a. Shared-block quadratic isotropy: drives Cov(H_shared) -> c * I (off-diag -> 0, high stable rank).
        eye_s = torch.eye(k_s, dtype=torch.float32, device=s32.device)
        cov_ss_norm = cov_ss / (bar_lam_s + eps_f)
        loss_iso = (cov_ss_norm - eye_s).square().sum() / float(k_s)

        # 1b. Scale-invariant Burg/Stein log-det barrier (computed in FP64 slogdet, zero eigh in autograd).
        def _burg_logdet_barrier(cov_norm_32: Tensor) -> Tensor:
            sym64 = 0.5 * (cov_norm_32.double() + cov_norm_32.double().T)
            eye64 = torch.eye(k_s, dtype=torch.float64, device=cov_norm_32.device)
            sign, logabsdet = torch.linalg.slogdet(sym64 + burg_delta_f * eye64)
            raw = (math.log(1.0 + burg_delta_f) - logabsdet / float(k_s)).clamp_min(0.0)
            valid = (sign > 0) & torch.isfinite(logabsdet)
            return torch.where(valid, raw, torch.zeros_like(raw)).float()

        if w_burg_f > 0.0:
            loss_burg = _burg_logdet_barrier(cov_ss_norm)
        else:
            with torch.no_grad():
                loss_burg = _burg_logdet_barrier(cov_ss_norm.detach())

        # 2. Block-diagonal cross-covariance penalty: drives Cov(H_shared, H_private) -> 0 without constraining H_private.
        cross_scale = torch.sqrt((bar_lam_s + eps_f) * (bar_lam_p + eps_f))
        cov_sp_norm = cov_sp / cross_scale
        loss_cross = cov_sp_norm.square().sum() / float(min(k_s, k_p))

        # 3. Exact shared energy share pinning: tr(Cov(H_shared)) / tr(Cov(H)) -> eta_target.
        e_tot = e_s + e_p + eps_f
        eta_hat = e_s / e_tot
        loss_eta = (eta_hat - target).square()

        if bet_target is not None and w_bet_f > 0.0 and bsz >= 2:
            hs_m = s32.mean(dim=1)
            hp_m = p32.mean(dim=1)
            e_s_bet_item = (hs_m - hs_m.mean(dim=0, keepdim=True)).square().sum() / float(bsz - 1)
            e_p_bet_item = (hp_m - hp_m.mean(dim=0, keepdim=True)).square().sum() / float(bsz - 1)
            eta_bet_item = e_s_bet_item / (e_s_bet_item + e_p_bet_item + eps_f)
            loss_eta_bet = (eta_bet_item - bet_target).square()
        else:
            loss_eta_bet = s32.new_zeros(())

        loss_total = (
            w_iso_f * loss_iso
            + w_cross_f * loss_cross
            + w_eta_f * loss_eta
            + w_bet_f * loss_eta_bet
        )
        if w_burg_f > 0.0:
            loss_total = loss_total + w_burg_f * loss_burg

        with torch.no_grad():
            item_means = s32.mean(dim=1)
            global_mean = mu_s.squeeze(0)
            e_between = (float(m_len) * (item_means - global_mean).square().sum()) / denom
            e_within = (s32 - item_means.unsqueeze(1)).square().sum() / denom
            eta_between = e_between / e_tot
            eta_within = e_within / e_tot

            if m_len >= 2:
                sn = F.normalize(s32, dim=-1, eps=1e-8)
                gram = torch.bmm(sn, sn.transpose(1, 2))
                off_m = ~torch.eye(m_len, dtype=torch.bool, device=gram.device)
                within_diversity = 1.0 - gram[:, off_m].mean()
            else:
                within_diversity = s32.new_zeros(())

            evals64 = _psd_eigvalsh_fp64_cpu(cov_ss)
            eval_sum = evals64.sum() if evals64 is not None else None
            if evals64 is None:
                eff_rank = s32.new_full((), float("nan"))
                stable_rank = s32.new_full((), float("nan"))
                kappa = s32.new_full((), float("nan"))
            elif float(eval_sum.item()) > 1e-12:
                probs = evals64 / eval_sum
                pos_probs = probs[probs > 1e-12]
                eff_rank = torch.exp(-(pos_probs * torch.log(pos_probs)).sum()).to(device=s32.device, dtype=torch.float32)
                frob_sq = evals64.square().sum()
                stable_rank = (eval_sum.square() / frob_sq.clamp_min(1e-24)).to(device=s32.device, dtype=torch.float32)
                lam_max = evals64[-1]
                lam_min = evals64[0]
                kappa = (lam_max / lam_min.clamp_min(1e-12)).to(device=s32.device, dtype=torch.float32)
            else:
                eff_rank = s32.new_zeros(())
                stable_rank = s32.new_zeros(())
                kappa = s32.new_zeros(())

    return loss_total, {
        "loss_iso": loss_iso.detach(),
        "loss_burg": loss_burg.detach(),
        "loss_cross": loss_cross.detach(),
        "loss_eta": loss_eta.detach(),
        "eta_hat": eta_hat.detach(),
        "eta_between": eta_between.detach(),
        "eta_within": eta_within.detach(),
        "within_diversity": within_diversity.detach(),
        "eff_rank": eff_rank.detach(),
        "stable_rank": stable_rank.detach(),
        "kappa": kappa.detach(),
    }


# =============================================================================
# (B) Unbalanced Sinkhorn Optimal Transport Token Alignment
# =============================================================================


@torch.no_grad()
def solve_unbalanced_sinkhorn_plan(
    cost: Tensor,
    *,
    eps: float = 0.07,
    tau_a: float = 0.5,
    tau_b: float | None = None,
    n_iters: int = 20,
    z_mask: Tensor | None = None,
    y_mask: Tensor | None = None,
    center_cost: bool = False,
) -> dict[str, Tensor]:
    """Log-domain stabilized Unbalanced Sinkhorn OT solver (KL marginal relaxation).

    Solves min_{P >= 0} <C, P> + eps * KL(P || a x b) + tau_a * KL(P 1 || a) + tau_b * KL(P^T 1 || b)
    per batch element in FP32, returning raw plan, normalized plan, conditional barycenter weights,
    foreground patch importance distribution, and converged log-domain dual potentials (f, g).
    When `center_cost=True`, shifts valid costs per batch item by `C - min(C)` so `min(C') = 0`,
    preserving exact `(p_norm, w_col, r_norm)` while keeping dual potentials and raw transport mass
    well-conditioned at sharp `(eps, tau_a)` scales.
    """
    if cost.ndim != 3:
        raise ValueError(f"cost must be 3D (B, M, T), got {tuple(cost.shape)}")
    bsz, m_len, t_len = cost.shape
    if bsz < 1 or m_len < 1 or t_len < 1:
        raise ValueError(f"empty cost dimensions not allowed: {tuple(cost.shape)}")
    eps_f = _check_float("eps", eps, min_val=0.0, strict_min=True)
    tau_a_f = _check_float("tau_a", tau_a, min_val=0.0, strict_min=True)
    tau_b_f = tau_a_f if tau_b is None else _check_float("tau_b", tau_b, min_val=0.0, strict_min=True)
    iters = _check_int("n_iters", n_iters, 1)

    device = cost.device
    if z_mask is not None:
        if z_mask.ndim != 2 or z_mask.shape != (bsz, m_len):
            raise ValueError(f"z_mask must have shape {(bsz, m_len)}, got {tuple(z_mask.shape)}")
        if z_mask.device != device:
            raise ValueError(f"z_mask on {z_mask.device}, expected {device}")
        z_valid = z_mask.bool()
        if not bool(z_valid.any(dim=1).all()):
            raise ValueError("z_mask has a row with zero valid tokens")
    else:
        z_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)

    if y_mask is not None:
        if y_mask.ndim != 2 or y_mask.shape != (bsz, t_len):
            raise ValueError(f"y_mask must have shape {(bsz, t_len)}, got {tuple(y_mask.shape)}")
        if y_mask.device != device:
            raise ValueError(f"y_mask on {y_mask.device}, expected {device}")
        y_valid = y_mask.bool()
        if not bool(y_valid.any(dim=1).all()):
            raise ValueError("y_mask has a row with zero valid tokens")
    else:
        y_valid = torch.ones((bsz, t_len), dtype=torch.bool, device=device)

    with torch.autocast(device_type=device.type, enabled=False):
        valid_pair = z_valid.unsqueeze(2) & y_valid.unsqueeze(1)
        c_safe = torch.where(valid_pair, cost.float(), torch.zeros_like(cost, dtype=torch.float32))
        if not torch.isfinite(c_safe).all():
            raise ValueError("cost contains non-finite values on valid pairs")

        if center_cost:
            c_for_min = torch.where(valid_pair, c_safe, torch.full_like(c_safe, float("inf")))
            c_min = c_for_min.amin(dim=(1, 2), keepdim=True)
            c_work = torch.where(valid_pair, c_safe - c_min, torch.zeros_like(c_safe))
        else:
            c_work = c_safe

        m_counts = z_valid.sum(dim=1, keepdim=True).float()
        t_counts = y_valid.sum(dim=1, keepdim=True).float()
        neg_inf = float("-inf")
        log_a = torch.where(z_valid, -torch.log(m_counts).expand_as(z_valid), torch.full((bsz, m_len), neg_inf, device=device))
        log_b = torch.where(y_valid, -torch.log(t_counts).expand_as(y_valid), torch.full((bsz, t_len), neg_inf, device=device))

        alpha_a = tau_a_f / (tau_a_f + eps_f)
        alpha_b = tau_b_f / (tau_b_f + eps_f)
        f = torch.zeros((bsz, m_len), dtype=torch.float32, device=device)
        g = torch.zeros((bsz, t_len), dtype=torch.float32, device=device)

        for _ in range(iters):
            f_raw = -alpha_a * eps_f * torch.logsumexp(
                log_b.unsqueeze(1) + (g.unsqueeze(1) - c_work) / eps_f,
                dim=-1,
            )
            f = torch.where(z_valid, f_raw, torch.zeros_like(f_raw))
            g_raw = -alpha_b * eps_f * torch.logsumexp(
                log_a.unsqueeze(2) + (f.unsqueeze(2) - c_work) / eps_f,
                dim=1,
            )
            g = torch.where(y_valid, g_raw, torch.zeros_like(g_raw))

        log_p = log_a.unsqueeze(2) + log_b.unsqueeze(1) + (f.unsqueeze(2) + g.unsqueeze(1) - c_work) / eps_f
        log_p_masked = torch.where(valid_pair, log_p, torch.full_like(log_p, neg_inf))
        plan = torch.where(valid_pair, torch.exp(log_p.clamp(max=40.0)), torch.zeros_like(log_p))

        # Normalized joint transport weights (sums to 1 over valid pairs per batch item; immune to underflow).
        p_norm = torch.softmax(log_p_masked.reshape(bsz, -1), dim=-1).reshape(bsz, m_len, t_len)

        # Conditional patch distribution per text token: log_b and g cancel along the patch axis.
        col_logits = log_a.unsqueeze(2) + (f.unsqueeze(2) - c_work) / eps_f
        w_col = torch.softmax(col_logits, dim=1)
        w_col = torch.where(y_valid.unsqueeze(1), w_col, torch.zeros_like(w_col))

        # Normalized foreground modality patch importance: marginal row mass in log domain.
        log_r = torch.logsumexp(log_p_masked, dim=-1)
        r_norm = torch.softmax(log_r, dim=-1)

    return {
        "plan": plan,
        "p_norm": p_norm,
        "w_col": w_col,
        "r_norm": r_norm,
        "f": f,
        "g": g,
    }


def unbalanced_sinkhorn_align_loss(
    z_mod: Tensor,
    y_tok: Tensor,
    y_mask: Tensor | None = None,
    eps: float = 0.07,
    tau: float = 0.5,
    n_iters: int = 20,
    *,
    tau_text: float | None = None,
    tau_global: float = 0.07,
    z_mask: Tensor | None = None,
    norm_weight: float = 0.5,
    global_weight: float = 1.0,
    center_cost: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Log-domain Unbalanced Sinkhorn OT alignment between modality patches Z_mod and text tokens Y_text.

    Uses the Envelope-Theorem normalized transport cost <sg(P_norm), C>, barycentric norm calibration
    on valid text tokens, and OT-foreground-weighted global cosine anchor + symmetric InfoNCE so silent
    or background modality frames drop transport mass rather than collapsing semantic alignment.
    """
    if z_mod.ndim != 3 or y_tok.ndim != 3:
        raise ValueError(f"expected 3D z_mod and y_tok, got {tuple(z_mod.shape)} and {tuple(y_tok.shape)}")
    if z_mod.device != y_tok.device:
        raise ValueError(f"device mismatch: z_mod on {z_mod.device}, y_tok on {y_tok.device}")
    if z_mod.shape[0] != y_tok.shape[0] or z_mod.shape[-1] != y_tok.shape[-1]:
        raise ValueError(f"batch/dim mismatch: z_mod={tuple(z_mod.shape)} vs y_tok={tuple(y_tok.shape)}")
    bsz, m_len, dim = z_mod.shape
    t_len = y_tok.shape[1]
    if bsz < 1 or m_len < 1 or t_len < 1 or dim < 1:
        raise ValueError(f"empty dimensions not allowed: z_mod={tuple(z_mod.shape)}, y_tok={tuple(y_tok.shape)}")

    eps_f = _check_float("eps", eps, min_val=0.0, strict_min=True)
    tau_f = _check_float("tau", tau, min_val=0.0, strict_min=True)
    tau_t_f = tau_f if tau_text is None else _check_float("tau_text", tau_text, min_val=0.0, strict_min=True)
    tg = _check_float("tau_global", tau_global, min_val=0.0, strict_min=True)
    iters = _check_int("n_iters", n_iters, 1)
    nw = _check_float("norm_weight", norm_weight, min_val=0.0)
    gw = _check_float("global_weight", global_weight, min_val=0.0)

    device = z_mod.device
    if y_mask is not None:
        if y_mask.ndim != 2 or y_mask.shape != (bsz, t_len):
            raise ValueError(f"y_mask must have shape {(bsz, t_len)}, got {tuple(y_mask.shape)}")
        if y_mask.device != device:
            raise ValueError(f"y_mask on {y_mask.device}, expected {device}")
        y_valid = y_mask.bool()
        if not bool(y_valid.any(dim=1).all()):
            raise ValueError("y_mask has a row with zero valid tokens")
    else:
        y_valid = torch.ones((bsz, t_len), dtype=torch.bool, device=device)

    if z_mask is not None:
        if z_mask.ndim != 2 or z_mask.shape != (bsz, m_len):
            raise ValueError(f"z_mask must have shape {(bsz, m_len)}, got {tuple(z_mask.shape)}")
        if z_mask.device != device:
            raise ValueError(f"z_mask on {z_mask.device}, expected {device}")
        z_valid = z_mask.bool()
        if not bool(z_valid.any(dim=1).all()):
            raise ValueError("z_mask has a row with zero valid tokens")
    else:
        z_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)

    with torch.autocast(device_type=device.type, enabled=False):
        z32 = z_mod.float()
        y32 = y_tok.float()
        z_clean = torch.where(z_valid.unsqueeze(-1), z32, torch.zeros_like(z32))
        y_clean = torch.where(y_valid.unsqueeze(-1), y32, torch.zeros_like(y32))

        z_unit = F.normalize(z_clean, dim=-1, eps=1e-8)
        y_unit = F.normalize(y_clean, dim=-1, eps=1e-8)
        cost = 1.0 - torch.bmm(z_unit, y_unit.transpose(1, 2))  # (B, M, T) in [0, 2]

        ot = solve_unbalanced_sinkhorn_plan(
            cost.detach(),
            eps=eps_f,
            tau_a=tau_f,
            tau_b=tau_t_f,
            n_iters=iters,
            z_mask=z_valid,
            y_mask=y_valid,
            center_cost=center_cost,
        )

        p_norm = ot["p_norm"]
        w_col = ot["w_col"]
        r_norm = ot["r_norm"]

        loss_ot = (p_norm * cost).sum(dim=(1, 2)).mean()

        z_hat = torch.bmm(w_col.transpose(1, 2), z_clean)  # (B, T, D)
        z_hat_valid = z_hat[y_valid]
        y_valid_toks = y_clean[y_valid]
        z_hat_norm = torch.sqrt(z_hat_valid.square().sum(dim=-1) + 1e-12)
        y_val_norm = torch.sqrt(y_valid_toks.square().sum(dim=-1) + 1e-12)
        tok_norm = F.smooth_l1_loss(z_hat_norm / y_val_norm.clamp_min(1e-6), torch.ones_like(z_hat_norm))
        loss_local = loss_ot + nw * tok_norm

        # Foreground-weighted modality pooling prevents silent/background frames from diluting global contrast.
        z_bar = (r_norm.unsqueeze(-1) * z_clean).sum(dim=1)
        mask_f = y_valid.unsqueeze(-1).float()
        y_bar = (y_clean * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        z_bar_u = F.normalize(z_bar, dim=-1, eps=1e-8)
        y_bar_u = F.normalize(y_bar, dim=-1, eps=1e-8)
        loss_global_anchor = (1.0 - (z_bar_u * y_bar_u).sum(dim=-1)).mean()

        if bsz > 1:
            logits = (z_bar_u @ y_bar_u.T) / tg
            targets = torch.arange(bsz, device=device)
            loss_nce = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
        else:
            loss_nce = z32.new_zeros(())

        total = loss_local + gw * (loss_global_anchor + loss_nce)

        with torch.no_grad():
            transport_mass = ot["plan"].sum(dim=(1, 2)).mean()
            r_safe = r_norm.clamp_min(1e-12)
            entropy = -torch.special.xlogy(r_norm, r_safe).sum(dim=-1)
            effective_patches = torch.exp(entropy).mean()

    return total, {
        "loss_ot": loss_ot.detach(),
        "tok_norm": tok_norm.detach(),
        "loss_local": loss_local.detach(),
        "loss_global_anchor": loss_global_anchor.detach(),
        "loss_nce": loss_nce.detach(),
        "transport_mass": transport_mass.detach(),
        "effective_patches": effective_patches.detach(),
    }


# =============================================================================
# (C) Exact Null-Space Orthogonal Gradient Projection
# =============================================================================


def make_subspace_anchor_constraints(
    h_shared: Tensor,
    n_probes: int = 4,
    generator: torch.Generator | None = None,
) -> list[Tensor]:
    """Build K scalar Rademacher Jacobian-sketch constraints <v_k, H_shared> for step-0-active OGP.

    Unlike MSE(H_shared, H_shared_init) whose gradient vanishes identically when H_shared == H_shared_init,
    linear probe projections produce non-zero gradients J_{H_shared}^T v_k at every step including step 0.
    """
    if not torch.is_floating_point(h_shared) or h_shared.numel() < 1:
        raise ValueError(f"h_shared must be a non-empty floating tensor, got shape {tuple(h_shared.shape)}")
    k = _check_int("n_probes", n_probes, 1)
    scale = 1.0 / math.sqrt(float(h_shared.numel()))
    h32 = h_shared.float()
    constraints: list[Tensor] = []
    gen_dev = generator.device if generator is not None else h_shared.device
    for _ in range(k):
        bits = torch.randint(0, 2, h_shared.shape, device=gen_dev, generator=generator)
        probe = (bits.to(device=h_shared.device, dtype=torch.float32) * 2.0 - 1.0) * scale
        constraints.append((h32 * probe).sum())
    return constraints


def project_grad_orthogonal_to_anchor(
    params: Iterable[nn.Parameter],
    loss_jepa: Tensor,
    loss_anchor: Tensor | Sequence[Tensor],
    *,
    anchor_restore_weight: float = 0.0,
    eps: float = 1e-12,
    retain_graph: bool = False,
) -> dict[str, float]:
    """Project g_jepa orthogonally onto the exact null space of one or more anchor gradients.

    Computes g_jepa = grad(loss_jepa) and G = [grad(L_anchor_1), ..., grad(L_anchor_K)], solves
    g_proj = g_jepa - G (G^T G)^+ G^T g_jepa in FP64 (handling rank-deficient or collinear
    constraints cleanly via eigendecomposition pseudoinverse with iterative refinement), and
    writes `p.grad = g_proj` (+ optional `anchor_restore_weight * g_anchor_0` to correct O(lr^2) drift).
    """
    param_list = [p for p in params if p.requires_grad]
    if not param_list:
        raise ValueError("params must contain at least one trainable parameter with requires_grad=True")
    if not isinstance(loss_jepa, Tensor) or loss_jepa.ndim != 0:
        raise ValueError("loss_jepa must be a scalar Tensor")

    if isinstance(loss_anchor, Tensor):
        if loss_anchor.ndim != 0:
            raise ValueError("loss_anchor must be a scalar Tensor")
        anchor_losses: list[Tensor] = [loss_anchor]
    else:
        anchor_losses = list(loss_anchor)
        if not anchor_losses:
            raise ValueError("loss_anchor sequence must be non-empty")
        for idx, la in enumerate(anchor_losses):
            if not isinstance(la, Tensor) or la.ndim != 0:
                raise ValueError(f"loss_anchor[{idx}] must be a scalar Tensor")

    restore_w = _check_float("anchor_restore_weight", anchor_restore_weight, min_val=0.0)
    eps_f = _check_float("eps", eps, min_val=0.0, strict_min=True)

    n_constraints = len(anchor_losses)
    offload_cpu = n_constraints > 1 and any(p.is_cuda for p in param_list)

    g_anchors: list[tuple[Tensor | None, ...]] = []
    for la in anchor_losses:
        raw_ga = torch.autograd.grad(la, param_list, retain_graph=True, allow_unused=True)
        if offload_cpu:
            g_anchors.append(tuple(None if g is None else g.detach().to(device="cpu") for g in raw_ga))
        else:
            g_anchors.append(tuple(None if g is None else g.detach() for g in raw_ga))
        del raw_ga

    raw_jepa = torch.autograd.grad(loss_jepa, param_list, retain_graph=retain_graph, allow_unused=True)
    g_jepa: list[Tensor | None] = [
        None if g is None else (g.detach().to(device="cpu") if offload_cpu else g.detach())
        for g in raw_jepa
    ]
    del raw_jepa

    gram = torch.zeros((n_constraints, n_constraints), dtype=torch.float64)
    rhs = torch.zeros((n_constraints,), dtype=torch.float64)
    jepa_norm_sq = 0.0

    for p_idx in range(len(param_list)):
        gj = g_jepa[p_idx]
        if gj is not None:
            gj64 = gj.double()
            jepa_norm_sq += float((gj64 * gj64).sum().item())
        else:
            gj64 = None
        ga_cache: list[Tensor | None] = [
            None if g_anchors[a][p_idx] is None else g_anchors[a][p_idx].double()
            for a in range(n_constraints)
        ]
        for a in range(n_constraints):
            ga = ga_cache[a]
            if ga is None:
                continue
            if gj64 is not None:
                rhs[a] += float((ga * gj64).sum().item())
            gram[a, a] += float((ga * ga).sum().item())
            for c in range(a + 1, n_constraints):
                gc = ga_cache[c]
                if gc is not None:
                    dot_ac = float((ga * gc).sum().item())
                    gram[a, c] += dot_ac
                    gram[c, a] += dot_ac

    anchor_norm_sq = float(gram.diagonal().sum().item())
    eigvals, eigvecs = torch.linalg.eigh(gram)
    max_eig = float(eigvals.max().item()) if n_constraints > 0 else 0.0
    tol = max(eps_f, 1e-10 * max_eig)
    active = eigvals > tol
    active_count = int(active.sum().item())

    def _solve_pinv(vec: Tensor) -> Tensor:
        if active_count == 0:
            return torch.zeros_like(vec)
        inv_lam = torch.where(active, 1.0 / eigvals.clamp_min(tol), torch.zeros_like(eigvals))
        return eigvecs @ (inv_lam * (eigvecs.T @ vec))

    coeff = _solve_pinv(rhs)
    coeff_vals = [float(coeff[a].item()) for a in range(n_constraints)]

    def _stream_project_param(p_idx: int, p: nn.Parameter) -> Tensor | None:
        gj = g_jepa[p_idx]
        any_anchor = any(g_anchors[a][p_idx] is not None for a in range(n_constraints))
        if gj is None and not any_anchor:
            return None
        work_dev = torch.device("cpu") if offload_cpu else p.device
        work = (
            gj.double().clone()
            if gj is not None
            else torch.zeros(p.shape, dtype=torch.float64, device=work_dev)
        )
        for a in range(n_constraints):
            ga = g_anchors[a][p_idx]
            ca = coeff_vals[a]
            if ga is not None and ca != 0.0:
                work.add_(ga.double(), alpha=-ca)
        return work

    # Stream FP64 refinement pass one parameter at a time (avoids holding all FP64 gradients in VRAM).
    delta_vals: list[float] | None = None
    if active_count > 1:
        res_rhs = torch.zeros((n_constraints,), dtype=torch.float64)
        for p_idx, p in enumerate(param_list):
            gp = _stream_project_param(p_idx, p)
            if gp is None:
                continue
            for a in range(n_constraints):
                ga = g_anchors[a][p_idx]
                if ga is not None:
                    res_rhs[a] += float((ga.double() * gp).sum().item())
        delta_c = _solve_pinv(res_rhs)
        delta_vals = [float(delta_c[a].item()) for a in range(n_constraints)]

    proj_norm_sq = 0.0
    proj_dots = torch.zeros((n_constraints,), dtype=torch.float64)
    for p_idx, p in enumerate(param_list):
        gp = _stream_project_param(p_idx, p)
        if gp is None:
            p.grad = None
            g_jepa[p_idx] = None
            continue
        if delta_vals is not None:
            for a in range(n_constraints):
                ga = g_anchors[a][p_idx]
                da = delta_vals[a]
                if ga is not None and da != 0.0:
                    gp.add_(ga.double(), alpha=-da)
        gp_cast_work = gp.to(dtype=p.dtype)
        gp_chk = gp_cast_work.double()
        proj_norm_sq += float((gp_chk * gp_chk).sum().item())
        for a in range(n_constraints):
            ga = g_anchors[a][p_idx]
            if ga is not None:
                proj_dots[a] += float((gp_chk * ga.double()).sum().item())
        if restore_w > 0.0 and g_anchors[0][p_idx] is not None:
            final_grad = gp_cast_work + (restore_w * g_anchors[0][p_idx]).to(dtype=p.dtype)
        else:
            final_grad = gp_cast_work
        p.grad = final_grad.to(device=p.device, dtype=p.dtype)
        g_jepa[p_idx] = None

    jepa_norm = math.sqrt(max(0.0, jepa_norm_sq))
    anchor_norm = math.sqrt(max(0.0, anchor_norm_sq))
    proj_norm = math.sqrt(max(0.0, proj_norm_sq))
    removed_sq = max(0.0, jepa_norm_sq - proj_norm_sq)
    removed_frac = removed_sq / (jepa_norm_sq + eps_f) if jepa_norm_sq > 0.0 else 0.0

    max_cos = 0.0
    if proj_norm > math.sqrt(eps_f):
        for a in range(n_constraints):
            ga_norm = math.sqrt(max(0.0, float(gram[a, a].item())))
            if ga_norm > math.sqrt(eps_f):
                cos_a = abs(float(proj_dots[a].item())) / (proj_norm * ga_norm)
                if cos_a > max_cos:
                    max_cos = cos_a

    return {
        "jepa_grad_norm": jepa_norm,
        "anchor_grad_norm": anchor_norm,
        "projected_grad_norm": proj_norm,
        "removed_fraction": min(1.0, max(0.0, removed_frac)),
        "max_anchor_cosine": max_cos,
        "active_constraints": float(active_count),
    }


# =============================================================================
# (D) Attention-Mass-Invariant Modality Logit Bias & CedMultimodalLM Wrapper
# =============================================================================


def modality_attention_log_bias(
    stream_lengths: int | Sequence[int],
    m_ref: float = 1.0,
    *,
    normalize_across_streams: bool = True,
    stream_weights: Sequence[float] | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Closed-form per-token attention logit bias -log(M_s / M_ref) + log(w_s) for attention-mass invariance.

    For a single stream of length M, returns constant `-log(M / m_ref)` so total unnormalized
    attention mass sum_{j=1}^M exp(l_j + b) = M_ref * mean_j exp(l_j) is invariant to M.
    For N concatenated all-modal streams of lengths (M_1, ..., M_N), `normalize_across_streams=True`
    sets w_s = 1/N (or normalized `stream_weights`), so total modality vs text attention mass is
    strictly invariant across both per-stream token budgets M_s and the number of streams N.
    """
    m_ref_f = _check_float("m_ref", m_ref, min_val=0.0, strict_min=True)
    if isinstance(stream_lengths, int) and not isinstance(stream_lengths, bool):
        lengths = [_check_int("stream_lengths", stream_lengths, 1)]
    elif isinstance(stream_lengths, Sequence) and not isinstance(stream_lengths, (str, bytes)):
        if len(stream_lengths) == 0:
            raise ValueError("stream_lengths must be non-empty")
        lengths = [_check_int(f"stream_lengths[{i}]", m, 1) for i, m in enumerate(stream_lengths)]
    else:
        raise ValueError(f"stream_lengths must be int >= 1 or non-empty sequence of ints, got {stream_lengths!r}")

    n_streams = len(lengths)
    if stream_weights is None:
        weights = [1.0 / float(n_streams)] * n_streams if normalize_across_streams else [1.0] * n_streams
    else:
        if len(stream_weights) != n_streams:
            raise ValueError(
                f"stream_weights length ({len(stream_weights)}) must match stream_lengths ({n_streams})"
            )
        w_raw = [_check_float(f"stream_weights[{i}]", w, min_val=0.0, strict_min=True) for i, w in enumerate(stream_weights)]
        if normalize_across_streams:
            w_sum = sum(w_raw)
            weights = [w / w_sum for w in w_raw]
        else:
            weights = w_raw

    chunks: list[Tensor] = []
    for m_s, w_s in zip(lengths, weights):
        bias_val = -math.log(float(m_s) / m_ref_f) + math.log(w_s)
        chunks.append(torch.full((m_s,), bias_val, dtype=dtype, device=device))
    return torch.cat(chunks, dim=0)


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
    """Build additive (B, 1, S_q, S_k) causal + padding SDPA mask with modality key logit bias."""
    if q_pos.ndim != 2 or k_pos.ndim != 2 or q_pos.shape[0] != k_pos.shape[0]:
        raise ValueError(f"q_pos/k_pos must be 2D with matching batch size, got {tuple(q_pos.shape)} and {tuple(k_pos.shape)}")
    ins = _check_int("insert_pos", insert_pos, 0)
    if (stream_lengths is None) == (key_bias is None):
        raise ValueError("provide exactly one of stream_lengths or key_bias")

    if key_bias is not None:
        if key_bias.ndim != 1 or key_bias.shape[0] < 1:
            raise ValueError(f"key_bias must be non-empty 1D tensor, got {tuple(key_bias.shape)}")
        bias_1d = key_bias.to(dtype=dtype, device=k_pos.device)
    else:
        assert stream_lengths is not None
        bias_1d = modality_attention_log_bias(
            stream_lengths,
            m_ref=m_ref,
            normalize_across_streams=normalize_across_streams,
            stream_weights=stream_weights,
            dtype=dtype,
            device=k_pos.device,
        )

    s_k = int(k_pos.shape[1])
    m_total = int(bias_1d.shape[0])
    if ins + m_total > s_k:
        raise ValueError(f"insert_pos ({ins}) + bias_len ({m_total}) exceeds key length S_k ({s_k})")

    allowed = k_pos.unsqueeze(1) <= q_pos.unsqueeze(2)
    if key_valid is not None:
        allowed = allowed & key_valid.unsqueeze(1).bool()
        empty_rows = ~allowed.any(dim=-1, keepdim=True)
        if empty_rows.any():
            fallback = torch.zeros_like(allowed)
            fallback[:, :, 0] = True
            allowed = allowed | (empty_rows & fallback)

    full_bias = torch.zeros((s_k,), dtype=dtype, device=k_pos.device)
    full_bias[ins : ins + m_total] = bias_1d
    bias_grid = full_bias.view(1, 1, s_k).expand_as(allowed)
    mask = torch.where(allowed, bias_grid, torch.full_like(bias_grid, torch.finfo(dtype).min))
    return mask.unsqueeze(1)


class _BiasedPastKV(tuple):
    """Tuple of per-layer (k, v, valid) caches carrying modality bias metadata across decode steps."""

    insert_pos: int
    key_bias: Tensor

    def __new__(
        cls,
        layers_kv: Sequence[tuple[Tensor, Tensor, Tensor]],
        insert_pos: int,
        key_bias: Tensor,
    ) -> _BiasedPastKV:
        obj = super().__new__(cls, layers_kv)
        obj.insert_pos = insert_pos
        obj.key_bias = key_bias
        return obj


class MassInvariantCedWrapper(nn.Module):
    """Drop-in wrapper around CedMultimodalLM applying exact attention-mass-invariant modality logit bias.

    Supports layer0, b1_mid, and b2_kv modes across prefill and incremental KV-cached decoding without
    modifying the wrapped model's source. Pure-text paths remain bit-identical to the wrapped model.
    """

    def __init__(
        self,
        ced_model: CedMultimodalLM,
        *,
        m_ref: float = 64.0,
        normalize_across_streams: bool = True,
        stream_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.ced_model = ced_model
        self.m_ref = _check_float("m_ref", m_ref, min_val=0.0, strict_min=True)
        self.normalize_across_streams = bool(normalize_across_streams)
        self.default_stream_weights = None if stream_weights is None else tuple(stream_weights)

    @property
    def config(self):
        return self.ced_model.config

    @property
    def base_lm(self) -> nn.Module:
        return self.ced_model.base_lm

    @property
    def projector(self) -> nn.Module:
        return self.ced_model.projector

    def __setattr__(self, name: str, value: object) -> None:
        # nn.Module.__setattr__ registers a Module value as a wrapper submodule before a property setter can run.
        if name == "projector":
            self.ced_model.projector = value
            return
        super().__setattr__(name, value)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        modality_tokens: Tensor | None = None,
        insert_pos: int = 0,
        labels: Tensor | None = None,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
        stream_lengths: int | Sequence[int] | None = None,
        stream_weights: Sequence[float] | None = None,
    ) -> dict[str, object]:
        # Pure-text prefill without bias metadata delegates directly to stock CedMultimodalLM.
        if modality_tokens is None and not isinstance(past_key_values, _BiasedPastKV):
            return self.ced_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                modality_tokens=None,
                insert_pos=insert_pos,
                labels=labels,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )

        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
        if modality_tokens is not None and past_key_values is not None:
            raise ValueError("cannot pass both modality_tokens and past_key_values")

        bsz, t_len = input_ids.shape
        device = input_ids.device
        ced = self.ced_model
        layers = ced.base_lm.model.layers
        rotary_emb = ced.base_lm.model.rotary_emb
        split = ced.config.split_layer
        mode = ced.config.mode
        new_caches: list[tuple[Tensor, Tensor, Tensor]] = []

        # Incremental cached decode path preserving the exact modality logit bias on layers >= split.
        if past_key_values is not None:
            assert isinstance(past_key_values, _BiasedPastKV)
            if len(past_key_values) != len(layers):
                raise ValueError(f"expected {len(layers)} cached layers, got {len(past_key_values)}")
            hidden = ced.base_lm.model.embed_tokens(input_ids)
            cur_valid = (
                torch.ones((bsz, t_len), dtype=torch.bool, device=device)
                if attention_mask is None
                else attention_mask[:, -t_len:].bool()
            )
            rotary_cache: dict[int, tuple[Tensor, Tensor]] = {}
            cached_ins = past_key_values.insert_pos
            cached_bias = past_key_values.key_bias.to(dtype=hidden.dtype, device=device)

            for idx, layer in enumerate(layers):
                past_k, past_v, past_valid = past_key_values[idx]
                offset = past_k.shape[2]
                if offset not in rotary_cache:
                    q_pos_1 = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    rotary_cache[offset] = rotary_emb(hidden, q_pos_1)
                cos_q, sin_q = rotary_cache[offset]
                full_valid = torch.cat((past_valid, cur_valid), dim=1)

                if idx >= split:
                    q_pos = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    k_pos = torch.arange(0, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    sdpa_mask = build_mass_invariant_sdpa_mask(
                        q_pos,
                        k_pos,
                        full_valid,
                        insert_pos=cached_ins,
                        key_bias=cached_bias,
                        dtype=hidden.dtype,
                    )
                elif t_len == 1 and bool(full_valid.all()):
                    sdpa_mask = None
                else:
                    q_pos = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    k_pos = torch.arange(0, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    sdpa_mask = _build_sdpa_mask(q_pos, k_pos, full_valid, dtype=hidden.dtype)

                hidden, kv = ced._call_layer(
                    layer,
                    hidden,
                    cos_q=cos_q,
                    sin_q=sin_q,
                    sdpa_mask=sdpa_mask,
                    is_causal=False,
                    key_valid=full_valid,
                    past_kv=(past_k, past_v, past_valid),
                    use_cache=use_cache,
                )
                if use_cache and kv is not None:
                    new_caches.append(kv)

            logits = ced.base_lm.lm_head(ced.base_lm.model.norm(hidden))
            out_cache = _BiasedPastKV(new_caches, cached_ins, cached_bias) if use_cache else None
            return {
                "logits": logits,
                "loss": ced._compute_loss(logits, labels),
                "past_key_values": out_cache,
            }

        # Multimodal prefill path.
        assert modality_tokens is not None
        if isinstance(insert_pos, bool) or not isinstance(insert_pos, int) or not (0 <= insert_pos <= t_len):
            raise ValueError(f"insert_pos must satisfy 0 <= insert_pos <= {t_len}, got {insert_pos!r}")
        if modality_tokens.ndim != 3 or modality_tokens.shape[0] != bsz:
            raise ValueError(
                f"modality_tokens batch mismatch: expected ({bsz}, M, D), got {tuple(modality_tokens.shape)}"
            )

        m_len = int(modality_tokens.shape[1])
        lengths_arg = m_len if stream_lengths is None else stream_lengths
        sw_arg = self.default_stream_weights if stream_weights is None else stream_weights

        has_padding = attention_mask is not None and not bool(attention_mask.bool().all())
        text_valid = None if not has_padding else attention_mask.bool()
        hidden = ced.base_lm.model.embed_tokens(input_ids)

        key_bias = modality_attention_log_bias(
            lengths_arg,
            m_ref=self.m_ref,
            normalize_across_streams=self.normalize_across_streams,
            stream_weights=sw_arg,
            dtype=hidden.dtype,
            device=device,
        )
        if int(key_bias.shape[0]) != m_len:
            raise ValueError(
                f"sum(stream_lengths)={int(key_bias.shape[0])} mismatches modality_tokens.shape[1]={m_len}"
            )

        full_valid: Tensor | None = None
        if has_padding:
            assert text_valid is not None
            mod_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)
            full_valid = torch.cat((text_valid[:, :insert_pos], mod_valid, text_valid[:, insert_pos:]), dim=1)

        full_pos = torch.arange(t_len + m_len, device=device).unsqueeze(0).expand(bsz, -1)
        text_pos_contig = torch.arange(t_len, device=device).unsqueeze(0).expand(bsz, -1)
        cos_lower, sin_lower = rotary_emb(hidden, text_pos_contig)
        lower_mask = (
            _build_sdpa_mask(text_pos_contig, text_pos_contig, text_valid, dtype=hidden.dtype)
            if has_padding
            else None
        )

        if mode in ("layer0", "b1_mid"):
            mod_emb = ced.projector(modality_tokens).to(dtype=hidden.dtype)
            cos_full, sin_full = rotary_emb(hidden, full_pos)
            upper_mask = build_mass_invariant_sdpa_mask(
                full_pos,
                full_pos,
                full_valid,
                insert_pos=insert_pos,
                key_bias=key_bias,
                dtype=hidden.dtype,
            )
            for idx, layer in enumerate(layers):
                if idx == split:
                    hidden = torch.cat((hidden[:, :insert_pos], mod_emb, hidden[:, insert_pos:]), dim=1)
                if idx < split:
                    hidden, kv = ced._call_layer(
                        layer,
                        hidden,
                        cos_q=cos_lower,
                        sin_q=sin_lower,
                        sdpa_mask=lower_mask,
                        is_causal=True,
                        key_valid=text_valid,
                        use_cache=use_cache,
                    )
                else:
                    hidden, kv = ced._call_layer(
                        layer,
                        hidden,
                        cos_q=cos_full,
                        sin_q=sin_full,
                        sdpa_mask=upper_mask,
                        is_causal=False,
                        key_valid=full_valid,
                        use_cache=use_cache,
                    )
                if use_cache and kv is not None:
                    new_caches.append(kv)
            text_hidden = torch.cat((hidden[:, :insert_pos], hidden[:, insert_pos + m_len :]), dim=1)
            logits = ced.base_lm.lm_head(ced.base_lm.model.norm(text_hidden))
            out_cache = _BiasedPastKV(new_caches, insert_pos, key_bias) if use_cache else None
            return {
                "logits": logits,
                "loss": ced._compute_loss(logits, labels),
                "past_key_values": out_cache,
            }

        # mode == "b2_kv": inject projected (K, V) at layers >= split with exact key logit bias.
        raw_kv_pairs = ced.projector(modality_tokens)
        kv_pairs = [(k.to(dtype=hidden.dtype), v.to(dtype=hidden.dtype)) for k, v in raw_kv_pairs]
        modal_pos = full_pos[:, insert_pos : insert_pos + m_len]
        text_pos_shifted = torch.cat((full_pos[:, :insert_pos], full_pos[:, insert_pos + m_len :]), dim=1)
        cos_shifted, sin_shifted = rotary_emb(hidden, text_pos_shifted)
        cos_modal, sin_modal = rotary_emb(hidden, modal_pos)
        upper_b2_mask = build_mass_invariant_sdpa_mask(
            text_pos_shifted,
            full_pos,
            full_valid,
            insert_pos=insert_pos,
            key_bias=key_bias,
            dtype=hidden.dtype,
        )

        for idx, layer in enumerate(layers):
            if idx < split:
                hidden, kv = ced._call_layer(
                    layer,
                    hidden,
                    cos_q=cos_lower,
                    sin_q=sin_lower,
                    sdpa_mask=lower_mask,
                    is_causal=True,
                    key_valid=text_valid,
                    use_cache=use_cache,
                )
            else:
                hidden, kv = ced._call_layer(
                    layer,
                    hidden,
                    cos_q=cos_shifted,
                    sin_q=sin_shifted,
                    sdpa_mask=upper_b2_mask,
                    is_causal=False,
                    key_valid=full_valid,
                    modal_kv=kv_pairs[idx - split],
                    cos_m=cos_modal,
                    sin_m=sin_modal,
                    insert_pos=insert_pos,
                    use_cache=use_cache,
                )
            if use_cache and kv is not None:
                new_caches.append(kv)

        logits = ced.base_lm.lm_head(ced.base_lm.model.norm(hidden))
        out_cache = _BiasedPastKV(new_caches, insert_pos, key_bias) if use_cache else None
        return {
            "logits": logits,
            "loss": ced._compute_loss(logits, labels),
            "past_key_values": out_cache,
        }
