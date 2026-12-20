"""Published unit-weighted (1:1:1 by default) per-step training objective for the orthogonal-split head."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from language_native.core.orthogonal_split import EtaForcingHead
from language_native.core.schur_kl import compute_unit_weighted_objective

__all__ = ["PUBLISHED_STEP_CONFIG", "compute_step_losses"]

PUBLISHED_STEP_CONFIG: dict[str, Any] = {
    "recipe": "unit_weighted",
    "subspace_mode": "ortho",
    "shared_frac": 0.5,
    "eta_target": 0.5,
    "delta": 0.05,
    "k_neg": 0,
    "ot_iters": 15,
    "ot_tau_a": 0.5,
    "ot_tau_b": 2.0,
    "unfreeze_top_k": 4,
}


def compute_step_losses(
    head: EtaForcingHead,
    h_student: Tensor,
    h_teacher: Tensor,
    y_tok: Tensor | None,
    y_mask: Tensor | None = None,
    paired_mask: Tensor | None = None,
    *,
    z_mask: Tensor | None = None,
    delta: float = 0.05,
    ot_iters: int = 15,
    ot_tau_a: float = 0.5,
    ot_tau_b: float = 2.0,
    compute_diagnostics: bool = True,
    loss_weights: Sequence[float] = (1.0, 1.0, 1.0),
) -> dict[str, Tensor]:
    """Compute the unified unit-weighted (1:1:1) Language-Native step objective on ``EtaForcingHead``.

    Minimizes ``L = L_align(z_ref, y_tok) + L_geom(h_student, h_teacher) + L_ssl(h_p_sg, h_tea_p)``
    with pure in-batch negatives (``K_neg = 0``) and shared smoothness floor ``delta = 0.05``.
    ``loss_weights = (w_align, w_geom, w_ssl)`` scales the three terms for ablations.
    """
    if head.config.subspace_mode != "ortho":
        raise ValueError(f"unit_weighted objective requires subspace_mode='ortho', got {head.config.subspace_mode!r}")

    q_frame = head.orthogonal_matrix()
    assert q_frame is not None
    h_eff = head.apply_output_residual(h_student, frame=q_frame)
    h_s, _ = head.split_tokens(h_eff, frame=q_frame)
    z_ref = head.project_shared(h_s)

    if y_tok is None:
        eff_t = z_ref.detach()
        eff_paired = torch.zeros((int(h_student.shape[0]),), dtype=torch.bool, device=h_student.device)
    else:
        eff_t = y_tok
        eff_paired = paired_mask

    loss_total, metrics = compute_unit_weighted_objective(
        h_eff,
        h_teacher,
        q_frame,
        z_ref,
        eff_t,
        z_mask=z_mask,
        t_mask=y_mask,
        delta=delta,
        shared_dim=int(head.config.shared_dim),
        paired_mask=eff_paired,
        n_iters=ot_iters,
        tau_a=ot_tau_a,
        tau_b=ot_tau_b,
        compute_diagnostics=compute_diagnostics,
        loss_weights=loss_weights,
    )
    out = dict(metrics)
    out["loss_total"] = loss_total
    return out
