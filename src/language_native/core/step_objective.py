"""Published per-step training objective of the orthogonal-split head and its launch configuration."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F
from language_native.core.orthogonal_split import (
    EtaForcingHead,
    decorr_rank_loss,
    eta_variance_loss,
    ssl_preservation_loss,
    token_soft_align_loss,
    zero_safe_ssl_preservation_loss,
)
from language_native.core.math_upgrades import (
    isotropic_block_diag_loss,
    unbalanced_sinkhorn_align_loss,
)
from language_native.core.objectives import (
    DEFAULT_WITHIN_DIVERSITY_TARGET,
    LOSS_BALANCE_MODES,
    between_gram_bures_loss,
    bures_wasserstein_subspace_loss,
    contrastive_ebm_transport_loss,
    gaussian_kl_subspace_loss,
    noise_calibrated_transport_loss,
    profile_ssl_nll_loss,
    shared_directional_anchor_loss,
    within_diversity_cap_loss,
)

__all__ = ["PUBLISHED_FIXED_STEP_KWARGS", "PUBLISHED_STEP_CONFIG", "compute_step_losses"]

# Objective flags of the published training launch. `hparams` is the formal recipe table entry for `recipe`.
PUBLISHED_STEP_CONFIG: dict[str, Any] = {
    "recipe": "unified_v2_bet_gram",
    "loss_balance": "profile_nll",
    "profile_ssl_delta": 0.05,
    "subspace_mode": "ortho",
    "shared_frac": 0.5,
    "eta_target": 0.95,
    "hparams": {
        "arm": "unified_v2_bet_gram",
        "w_ssl": 4.0,
        "w_tok_align": 1.5,
        "kl_reg_eps": 0.001,
        "w_eta": 20.0,
        "w_eta_between": 10.0,
        "w_iso": 0.0,
        "w_burg": 0.0,
        "burg_delta": 0.001,
        "w_cross": 0.0,
        "w_reg": 0.0,
        "ot_eps": 0.07,
        "ot_tau": 0.5,
        "ot_tau_text": 2.0,
        "ot_iters": 20,
        "ot_center_cost": False,
    },
}

# Step arguments the published trainer sets in code instead of through launch flags.
PUBLISHED_FIXED_STEP_KWARGS: dict[str, Any] = {
    "eta_between_target": None,
    "w2_between": False,
    "separate_shape_alpha": True,
    "ortho_ssl_dim_scale": False,
}


def _combine_balanced_losses(
    loss_balance: str,
    *,
    w_tok_align: float,
    w_ssl: float,
    loss_sem: Tensor,
    loss_geom: Tensor,
    loss_ssl: Tensor,
    lambda_ssl: float,
    lambda_geom: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if loss_balance == "fixed":
        align_term = w_tok_align * loss_sem
        geom_term = loss_geom
        ssl_term = w_ssl * loss_ssl
        return align_term + geom_term + ssl_term, align_term, geom_term, ssl_term
    if loss_balance in ("equal", "profile_nll"):
        return loss_sem + loss_geom + loss_ssl, loss_sem, loss_geom, loss_ssl
    lg = float(lambda_geom)
    ls = float(lambda_ssl)
    geom_term = lg * loss_geom
    ssl_term = ls * loss_ssl
    return loss_sem + geom_term + ssl_term, loss_sem, geom_term, ssl_term


def _compute_semantic_align_loss(
    arm: str,
    head: EtaForcingHead,
    h_s_pair: Tensor,
    y_pair: Tensor,
    m_pair: Tensor | None,
    *,
    use_ebm: bool,
    use_v4: bool,
    use_ot: bool,
    normalize_contrast: bool,
    ref_whitener: Tensor | None,
    ot_eps: float,
    ot_tau: float,
    ot_tau_text: float | None,
    ot_iters: int,
    ot_center_cost: bool,
    w_reg: float,
    second_view: tuple[Tensor, Tensor] | None = None,
    compute_diagnostics: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    z_p = head.project_shared(h_s_pair)
    if use_ebm:
        loss_sem, ot_diag = contrastive_ebm_transport_loss(
            z_p,
            y_pair,
            y_mask=m_pair,
            normalize_contrast=normalize_contrast,
            compute_diagnostics=compute_diagnostics,
        )
        if second_view is not None:
            y2, m2 = second_view
            other, diagnostics = contrastive_ebm_transport_loss(
                z_p,
                y2,
                y_mask=m2,
                normalize_contrast=normalize_contrast,
                compute_diagnostics=compute_diagnostics,
            )
            loss_sem = (loss_sem + other) * 0.5
            ot_diag = {k: (v + diagnostics[k]) * 0.5 for k, v in ot_diag.items()}
        diag = {
            "effective_patches": ot_diag["effective_patches"],
            "e_q_dist": ot_diag["e_q_dist"],
            "s_noise": ot_diag["s_noise"],
            "word_cond_entropy": ot_diag["word_cond_entropy"],
            "word_eff_patches": ot_diag["word_eff_patches"],
            "mutual_info_iq": ot_diag["mutual_info_iq"],
            "loss_ebm_pos": ot_diag["loss_ebm_pos"],
            "loss_ebm_contrast": ot_diag["loss_ebm_contrast"],
            "tau_batch": ot_diag["tau_batch"],
            "sigma_cone": ot_diag["sigma_cone"],
            "tau_floor_hit": ot_diag["tau_floor_hit"],
            "ebm_margin": ot_diag["ebm_margin"],
            "ebm_acc": ot_diag["ebm_acc"],
            "e_q_ang": ot_diag["e_q_ang"],
            "e_q_rad": ot_diag["e_q_rad"],
        }
        return loss_sem, diag
    if use_v4:
        if ref_whitener is None:
            raise ValueError(f"{arm} requires ref_whitener")
        loss_sem, ot_diag = noise_calibrated_transport_loss(
            z_p,
            y_pair,
            ref_whitener.to(z_p.device),
            y_mask=m_pair,
        )
        diag = {
            "effective_patches": ot_diag["effective_patches"],
            "e_q_dist": ot_diag["e_q_dist"],
            "s_noise": ot_diag["s_noise"],
            "word_cond_entropy": ot_diag["word_cond_entropy"],
            "word_eff_patches": ot_diag["word_eff_patches"],
            "mutual_info_iq": ot_diag["mutual_info_iq"],
        }
        return loss_sem, diag
    if use_ot:
        loss_align, ot_diag = unbalanced_sinkhorn_align_loss(
            z_p,
            y_pair,
            m_pair,
            eps=ot_eps,
            tau=ot_tau,
            n_iters=ot_iters,
            tau_text=ot_tau_text,
            center_cost=ot_center_cost,
        )
        if w_reg > 0.0:
            if m_pair is not None:
                mf = m_pair.unsqueeze(-1).float()
                y_bar = (y_pair.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            else:
                y_bar = y_pair.float().mean(dim=1)
            loss_sem = loss_align + w_reg * F.smooth_l1_loss(z_p.float().mean(dim=1), y_bar)
        else:
            loss_sem = loss_align
        return loss_sem, {
            "effective_patches": ot_diag["effective_patches"],
            "transport_mass": ot_diag["transport_mass"],
        }
    loss_align, _ = token_soft_align_loss(z_p, y_pair, m_pair, tau_tok=0.07, tau_global=0.07)
    if m_pair is not None:
        mf = m_pair.unsqueeze(-1).float()
        y_bar = (y_pair.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
    else:
        y_bar = y_pair.float().mean(dim=1)
    loss_sem = loss_align + F.smooth_l1_loss(z_p.float().mean(dim=1), y_bar)
    return loss_sem, {}


def compute_step_losses(
    arm: str,
    head: EtaForcingHead,
    h_student: Tensor,
    h_teacher: Tensor,
    y_tok: Tensor | None,
    y_mask: Tensor | None,
    paired_mask: Tensor | None,
    *,
    eta_target: float | None = 0.62,
    eta_between_target: float | None = 0.78,
    w_ssl: float = 4.0,
    w_tok_align: float = 1.5,
    w_eta: float = 20.0,
    w_eta_between: float = 10.0,
    w_decorr: float = 0.5,
    w_rank: float = 0.5,
    w_iso: float = 0.5,
    w_burg: float = 0.0,
    burg_delta: float = 1e-3,
    w_cross: float = 0.5,
    w_reg: float = 0.0,
    ot_eps: float = 0.07,
    ot_tau: float = 0.5,
    ot_tau_text: float | None = None,
    ot_iters: int = 20,
    ot_center_cost: bool = False,
    ref_whitener: Tensor | None = None,
    kl_reg_eps: float = 1e-3,
    return_grad_terms: bool = False,
    compute_diagnostics: bool = True,
    w2_between: bool = False,
    separate_shape_alpha: bool = False,
    loss_balance: str = "fixed",
    lambda_ssl: float = 1.0,
    lambda_geom: float = 1.0,
    profile_ssl_delta: float = 0.05,
    ortho_ssl_dim_scale: bool = False,
    no_ssl: bool = False,
    within_diversity_target: float = DEFAULT_WITHIN_DIVERSITY_TARGET,
    paired_group_size: int = 0,
    paired_perm: Tensor | None = None,
    second_view: tuple[Tensor, Tensor] | None = None,
) -> dict[str, Tensor]:
    """Compute decoupled continual-pretraining losses for v2fix, v3_*, unified_v4*, unified_v41*, unified_v42*, unified_v43_w2, or unified_v2_*."""
    if arm not in (
        "v2fix",
        "v3_math",
        "v3_iso_only",
        "v3_ot_only",
        "unified_v4",
        "unified_v4_w2",
        "unified_v41",
        "unified_v41_w2",
        "unified_v42",
        "unified_v42_w2",
        "unified_v43_w2",
        "unified_v2_decorr",
        "unified_v2_bet_gram",
    ):
        raise ValueError(f"unsupported continual-pretraining arm: {arm!r}")

    if loss_balance not in LOSS_BALANCE_MODES:
        raise ValueError(f"unsupported loss_balance {loss_balance!r}; expected one of {LOSS_BALANCE_MODES}")

    q_frame = head.orthogonal_matrix()
    h_eff = head.apply_output_residual(h_student, frame=q_frame)
    h_s, h_p = head.split_tokens(h_eff, frame=q_frame)
    full_shared = int(head.config.shared_dim) == int(head.config.feature_dim)
    if no_ssl:
        loss_ssl = h_student.new_zeros((), dtype=torch.float32)
    elif full_shared:
        with torch.autocast(device_type=h_eff.device.type, enabled=False):
            if loss_balance == "profile_nll":
                loss_ssl = profile_ssl_nll_loss(h_eff.float(), h_teacher.detach().float(), delta_ssl=profile_ssl_delta)
            else:
                loss_ssl = zero_safe_ssl_preservation_loss(h_eff.float(), h_teacher.detach().float())
    elif getattr(head.config, "subspace_mode", "slice") == "ortho":
        assert q_frame is not None
        v_priv = q_frame.detach()[:, head.config.shared_dim :]
        with torch.autocast(device_type=h_eff.device.type, enabled=False):
            x_priv = h_eff.float() @ v_priv
            y_priv = h_teacher.detach().float() @ v_priv
            if loss_balance == "profile_nll":
                loss_ssl = profile_ssl_nll_loss(x_priv, y_priv, delta_ssl=profile_ssl_delta)
                if ortho_ssl_dim_scale:
                    priv_dim = int(head.config.feature_dim) - int(head.config.shared_dim)
                    loss_ssl = loss_ssl * (float(priv_dim) / float(head.config.feature_dim))
            else:
                loss_ssl = zero_safe_ssl_preservation_loss(x_priv, y_priv)
    else:
        # Decoupled SSL preservation: backprop only into H_private + ssl_readout.
        h_rec = head.reconstruct_ssl(torch.cat((h_s.detach(), h_p), dim=-1))
        if loss_balance == "profile_nll":
            loss_ssl = profile_ssl_nll_loss(h_rec, h_teacher, delta_ssl=profile_ssl_delta)
        else:
            loss_ssl = ssl_preservation_loss(h_rec, h_teacher)

    use_ot = arm in ("v3_math", "v3_ot_only")
    use_iso = arm in ("v3_math", "v3_iso_only")
    use_v4 = arm in ("unified_v4", "unified_v4_w2")
    use_v41 = arm in ("unified_v41", "unified_v41_w2")
    use_v42 = arm in ("unified_v42", "unified_v42_w2")
    use_v43 = arm == "unified_v43_w2"
    use_v2_decorr = arm == "unified_v2_decorr"
    use_v2_bet_gram = arm == "unified_v2_bet_gram"
    use_v2 = use_v2_decorr or use_v2_bet_gram
    use_ebm = use_v41 or use_v42 or use_v43 or use_v2
    use_unified = use_v4 or use_ebm
    use_w2 = arm in (
        "unified_v4_w2",
        "unified_v41_w2",
        "unified_v42_w2",
        "unified_v43_w2",
        "unified_v2_decorr",
        "unified_v2_bet_gram",
    )
    use_decoupled_w2 = use_v43 or use_v2
    eff_separate_shape_alpha = True if use_v2 else bool(separate_shape_alpha)
    if separate_shape_alpha and not use_decoupled_w2:
        raise ValueError(
            f"separate_shape_alpha=True requires arm in ('unified_v43_w2', 'unified_v2_decorr', 'unified_v2_bet_gram'), got {arm!r}"
        )
    if eta_target is None and not (use_decoupled_w2 and eff_separate_shape_alpha):
        raise ValueError(
            f"eta_target=None (Free-Eta) requires decoupled Wasserstein-2 with separate_shape_alpha=True, got arm={arm!r}, separate_shape_alpha={separate_shape_alpha!r}"
        )
    if eta_between_target is None and not use_unified:
        raise ValueError(f"eta_between_target=None is only supported for unified arms, got {arm!r}")

    effective_patches = h_student.new_zeros((), dtype=torch.float32)
    transport_mass = h_student.new_ones((), dtype=torch.float32) if use_unified else h_student.new_zeros((), dtype=torch.float32)
    e_q_dist = h_student.new_zeros((), dtype=torch.float32)
    s_noise = h_student.new_zeros((), dtype=torch.float32)
    word_cond_entropy = h_student.new_zeros((), dtype=torch.float32)
    word_eff_patches = h_student.new_zeros((), dtype=torch.float32)
    mutual_info_iq = h_student.new_zeros((), dtype=torch.float32)
    ebm_extra: dict[str, Tensor] = {}
    has_pairs = y_tok is not None and (paired_mask is None or bool(paired_mask.bool().any()))
    if second_view is not None:
        if not use_v2 or not has_pairs or paired_group_size != 0:
            raise ValueError("a second view requires v2 and an ungrouped paired batch")
        if paired_mask is not None:
            pm = paired_mask.bool()
            second_view = (second_view[0][pm], second_view[1][pm])
    if has_pairs:
        assert y_tok is not None
        if paired_mask is not None:
            pm = paired_mask.bool()
            h_s_pair = h_s[pm]
            y_pair = y_tok[pm]
            m_pair = None if y_mask is None else y_mask[pm]
        else:
            h_s_pair = h_s
            y_pair = y_tok
            m_pair = y_mask
        n_pair_rows = int(h_s_pair.shape[0])
        if paired_group_size < 0:
            raise ValueError(f"paired_group_size must be >= 0, got {paired_group_size!r}")
        if paired_group_size > 0:
            if n_pair_rows < paired_group_size or n_pair_rows % paired_group_size != 0:
                raise ValueError(
                    f"paired_group_size={paired_group_size} must divide n_pair_rows={n_pair_rows} (>= paired_group_size)"
                )
            if paired_perm is not None:
                if paired_perm.ndim != 1 or int(paired_perm.numel()) != n_pair_rows:
                    raise ValueError(
                        f"paired_perm must be 1D of length {n_pair_rows}, got {tuple(paired_perm.shape)}"
                    )
                perm_idx = paired_perm.to(device=h_s_pair.device, dtype=torch.long)
                h_s_pair = h_s_pair[perm_idx]
                y_pair = y_pair[perm_idx]
                if m_pair is not None:
                    m_pair = m_pair[perm_idx]
            n_groups = n_pair_rows // paired_group_size
            group_losses: list[Tensor] = []
            group_diags: list[dict[str, Tensor]] = []
            for g in range(n_groups):
                sl = slice(g * paired_group_size, (g + 1) * paired_group_size)
                ls_g, diag_g = _compute_semantic_align_loss(
                    arm,
                    head,
                    h_s_pair[sl],
                    y_pair[sl],
                    None if m_pair is None else m_pair[sl],
                    use_ebm=use_ebm,
                    use_v4=use_v4,
                    use_ot=use_ot,
                    normalize_contrast=(use_v42 or use_v43 or use_v2),
                    ref_whitener=ref_whitener,
                    ot_eps=ot_eps,
                    ot_tau=ot_tau,
                    ot_tau_text=ot_tau_text,
                    ot_iters=ot_iters,
                    ot_center_cost=ot_center_cost,
                    w_reg=w_reg,
                    compute_diagnostics=compute_diagnostics,
                )
                group_losses.append(ls_g)
                group_diags.append(diag_g)
            loss_sem = torch.stack(group_losses).mean()
            sem_diag: dict[str, Tensor] = {
                k: torch.stack([d[k] for d in group_diags]).mean()
                for k in group_diags[0]
            }
        else:
            loss_sem, sem_diag = _compute_semantic_align_loss(
                arm,
                head,
                h_s_pair,
                y_pair,
                m_pair,
                use_ebm=use_ebm,
                use_v4=use_v4,
                use_ot=use_ot,
                normalize_contrast=(use_v42 or use_v43 or use_v2),
                ref_whitener=ref_whitener,
                ot_eps=ot_eps,
                ot_tau=ot_tau,
                ot_tau_text=ot_tau_text,
                ot_iters=ot_iters,
                ot_center_cost=ot_center_cost,
                w_reg=w_reg,
                second_view=second_view,
                compute_diagnostics=compute_diagnostics,
            )
        effective_patches = sem_diag.get("effective_patches", effective_patches)
        transport_mass = sem_diag.get("transport_mass", transport_mass)
        e_q_dist = sem_diag.get("e_q_dist", e_q_dist)
        s_noise = sem_diag.get("s_noise", s_noise)
        word_cond_entropy = sem_diag.get("word_cond_entropy", word_cond_entropy)
        word_eff_patches = sem_diag.get("word_eff_patches", word_eff_patches)
        mutual_info_iq = sem_diag.get("mutual_info_iq", mutual_info_iq)
        if use_ebm:
            ebm_extra = {
                k: sem_diag[k]
                for k in (
                    "loss_ebm_pos",
                    "loss_ebm_contrast",
                    "tau_batch",
                    "sigma_cone",
                    "tau_floor_hit",
                    "ebm_margin",
                    "ebm_acc",
                    "e_q_ang",
                    "e_q_rad",
                )
            }
    else:
        loss_sem = h_student.new_zeros((), dtype=torch.float32)

    if use_unified:
        if use_w2:
            loss_geom, geom_diag = bures_wasserstein_subspace_loss(
                h_s,
                h_p,
                eta_target=eta_target,
                eta_between_target=eta_between_target,
                reg_eps=kl_reg_eps,
                w2_between=bool(w2_between),
                decoupled=use_decoupled_w2,
                separate_shape_alpha=eff_separate_shape_alpha,
                decorr_only_shared=use_v2,
                compute_diagnostics=compute_diagnostics,
            )
        else:
            loss_geom, geom_diag = gaussian_kl_subspace_loss(
                h_s,
                h_p,
                eta_target=eta_target,
                eta_between_target=eta_between_target,
                reg_eps=kl_reg_eps,
                compute_diagnostics=compute_diagnostics,
            )
        v2_extra: dict[str, Tensor] = {}
        if use_v2:
            loss_v2_within_cap, _ = within_diversity_cap_loss(
                h_s,
                v_star=within_diversity_target,
            )
            if full_shared:
                loss_v2_dir_s = shared_directional_anchor_loss(h_eff, h_teacher, u_shared=None)
            elif getattr(head.config, "subspace_mode", "slice") == "ortho":
                assert q_frame is not None
                loss_v2_dir_s = shared_directional_anchor_loss(
                    h_eff,
                    h_teacher,
                    u_shared=q_frame.detach()[:, : head.config.shared_dim],
                )
            else:
                loss_v2_dir_s = shared_directional_anchor_loss(
                    h_s,
                    h_teacher[:, :, : head.config.shared_dim],
                    u_shared=None,
                )
            if use_v2_bet_gram:
                loss_v2_bet_gram = between_gram_bures_loss(h_s, reg_eps=kl_reg_eps)
            else:
                loss_v2_bet_gram = loss_geom.new_zeros(())
            loss_geom = loss_geom + loss_v2_within_cap.float() + loss_v2_dir_s.float() + loss_v2_bet_gram.float()
            loss_v2_decorr = (
                (2.0 / float(head.config.feature_dim)) * geom_diag["loss_w2_shape_whitened"]
            ).detach().float()
            v2_extra = {
                "loss_v2_decorr": loss_v2_decorr,
                "loss_v2_within_cap": loss_v2_within_cap.detach().float(),
                "loss_v2_dir_s": loss_v2_dir_s.detach().float(),
                "loss_v2_bet_gram": loss_v2_bet_gram.detach().float(),
            }
        loss_total, grad_align_term, grad_geom_term, grad_ssl_term = _combine_balanced_losses(
            loss_balance,
            w_tok_align=w_tok_align,
            w_ssl=w_ssl,
            loss_sem=loss_sem,
            loss_geom=loss_geom,
            loss_ssl=loss_ssl,
            lambda_ssl=lambda_ssl,
            lambda_geom=lambda_geom,
        )
        out = {
            "loss_total": loss_total,
            "loss_ssl": loss_ssl.detach(),
            "loss_tok_align": loss_sem.detach(),
            "loss_geom": loss_geom.detach(),
            "loss_burg": geom_diag["loss_burg"],
            "eta_hat": geom_diag["eta_hat"],
            "within_diversity": geom_diag["within_diversity"],
            "eff_rank": geom_diag["eff_rank"],
            "kappa": geom_diag["kappa"],
            "stable_rank": geom_diag["stable_rank"],
            "effective_patches": effective_patches.detach(),
            "transport_mass": transport_mass.detach(),
            "loss_mi": geom_diag["loss_mi"],
            "loss_d_kl": geom_diag["loss_d_kl"],
            "loss_d_between": geom_diag["loss_d_between"],
            "loss_eta_kl": geom_diag["loss_eta_kl"],
            "e_q_dist": e_q_dist.detach(),
            "s_noise": s_noise.detach(),
            "word_cond_entropy": word_cond_entropy.detach(),
            "word_eff_patches": word_eff_patches.detach(),
            "mutual_info_iq": mutual_info_iq.detach(),
        }
        if use_w2:
            out["loss_d_w2"] = geom_diag["loss_d_w2"]
            out["loss_w2_sq"] = geom_diag["loss_w2_sq"]
            out["loss_w2_eta"] = geom_diag["loss_w2_eta"]
            out["loss_w2_shared_iso"] = geom_diag["loss_w2_shared_iso"]
            out["loss_w2_cross"] = geom_diag["loss_w2_cross"]
            if eff_separate_shape_alpha:
                out["loss_w2_shape_whitened"] = geom_diag["loss_w2_shape_whitened"]
        if v2_extra:
            out.update(v2_extra)
        if ebm_extra:
            out.update(ebm_extra)
        if return_grad_terms:
            out["_grad_align_term"] = grad_align_term
            out["_grad_geom_term"] = grad_geom_term
            out["_grad_ssl_term"] = grad_ssl_term
        return out

    if use_iso:
        loss_geom, geom_diag = isotropic_block_diag_loss(
            h_s,
            h_p,
            eta_target=eta_target,
            w_iso=w_iso,
            w_burg=w_burg,
            burg_delta=burg_delta,
            w_cross=w_cross,
            w_eta=0.5 * w_eta,
            eta_between_target=eta_between_target,
            w_eta_between=w_eta_between,
        )
        loss_total, grad_align_term, grad_geom_term, grad_ssl_term = _combine_balanced_losses(
            loss_balance,
            w_tok_align=w_tok_align,
            w_ssl=w_ssl,
            loss_sem=loss_sem,
            loss_geom=loss_geom,
            loss_ssl=loss_ssl,
            lambda_ssl=lambda_ssl,
            lambda_geom=lambda_geom,
        )
        out_iso = {
            "loss_total": loss_total,
            "loss_ssl": loss_ssl.detach(),
            "loss_tok_align": loss_sem.detach(),
            "loss_geom": loss_geom.detach(),
            "loss_burg": geom_diag["loss_burg"],
            "eta_hat": geom_diag["eta_hat"],
            "within_diversity": geom_diag["within_diversity"],
            "eff_rank": geom_diag["eff_rank"],
            "kappa": geom_diag["kappa"],
            "stable_rank": geom_diag["stable_rank"],
            "effective_patches": effective_patches.detach(),
            "transport_mass": transport_mass.detach(),
        }
        if return_grad_terms:
            out_iso["_grad_align_term"] = grad_align_term
            out_iso["_grad_geom_term"] = grad_geom_term
            out_iso["_grad_ssl_term"] = grad_ssl_term
        return out_iso

    # v2fix / v3_ot_only geometry path matching v2 arm 3e_eta_decoupled.
    loss_eta_tot, eta_diag = eta_variance_loss(h_s, h_p, eta_target)
    if h_s.shape[0] >= 2:
        hs_m = h_s.float().mean(dim=1)
        hp_m = h_p.float().mean(dim=1)
        e_s_bet = ((hs_m - hs_m.mean(dim=0, keepdim=True)) ** 2).sum()
        e_p_bet = ((hp_m - hp_m.mean(dim=0, keepdim=True)) ** 2).sum()
        eta_bet_ratio = e_s_bet / (e_s_bet + e_p_bet + 1e-6)
        loss_eta_bet = (eta_bet_ratio - eta_between_target) ** 2
    else:
        loss_eta_bet = h_student.new_zeros((), dtype=torch.float32)
    loss_decorr, loss_rank, geom_diag = decorr_rank_loss(h_s, h_p, std_floor=0.5)
    loss_geom = w_eta * (0.5 * loss_eta_tot + 0.5 * loss_eta_bet) + w_decorr * loss_decorr + w_rank * loss_rank
    loss_total, _, _, _ = _combine_balanced_losses(
        loss_balance,
        w_tok_align=w_tok_align,
        w_ssl=w_ssl,
        loss_sem=loss_sem,
        loss_geom=loss_geom,
        loss_ssl=loss_ssl,
        lambda_ssl=lambda_ssl,
        lambda_geom=lambda_geom,
    )

    with torch.no_grad():
        _, iso_diag = isotropic_block_diag_loss(
            h_s.detach(),
            h_p.detach(),
            eta_target=eta_target,
            burg_delta=burg_delta,
        )

    return {
        "loss_total": loss_total,
        "loss_ssl": loss_ssl.detach(),
        "loss_tok_align": loss_sem.detach(),
        "loss_geom": loss_geom.detach(),
        "loss_burg": iso_diag["loss_burg"],
        "eta_hat": eta_diag["eta_hat"],
        "within_diversity": geom_diag["within_diversity"],
        "eff_rank": geom_diag["eff_rank"],
        "kappa": iso_diag["kappa"],
        "stable_rank": iso_diag["stable_rank"],
        "effective_patches": effective_patches.detach(),
        "transport_mass": transport_mass.detach(),
    }
