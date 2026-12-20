"""Unit-weighted (1:1:1 by default) dual-subspace objective, fp64 Gaussian covariance KL, and Schur coding rate."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

from language_native.core.math_upgrades import solve_unbalanced_sinkhorn_plan

__all__ = [
    "compute_log_polar_distance",
    "compute_global_softmin_infonce",
    "compute_token_unbalanced_sinkhorn_infonce",
    "compute_gaussian_cov_kl_fp64",
    "compute_schur_coding_rate_diagnostics",
    "compute_private_profile_nll",
    "compute_unit_weighted_objective",
]

_MAX_COST_BLOCK_ELEMS = 16_000_000

# Metric keys of the alignment, covariance and Schur terms; a skipped undefined term reports them as NaN.
_GLOBAL_DIAG_KEYS = (
    "global_loss_pos",
    "global_loss_contrast",
    "global_tau_batch",
    "global_margin",
    "global_acc",
    "global_s_noise",
)
_TOK_DIAG_KEYS = ("tok_loss_pos", "tok_loss_contrast", "tok_tau_batch", "tok_margin", "tok_acc", "tok_ot_eps")
_SCHUR_KEYS = ("R_total", "R_s", "R_p", "R_p_given_s", "mutual_info_hs_hp")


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


def _check_loss_weights(loss_weights: object) -> tuple[float, float, float]:
    if isinstance(loss_weights, (str, bytes)) or not isinstance(loss_weights, Sequence) or len(loss_weights) != 3:
        raise ValueError(f"loss_weights must be a sequence of three numbers (align, geom, ssl), got {loss_weights!r}")
    w_align, w_geom, w_ssl = (
        _check_finite_float(f"loss_weights[{i}]", w, min_val=0.0) for i, w in enumerate(loss_weights)
    )
    return w_align, w_geom, w_ssl


def _has_empty_row(mask: Tensor | None) -> bool:
    """Return True when a well-formed 2D token mask has a row without valid tokens."""
    if mask is None or mask.ndim != 2:
        return False
    return not bool(mask.bool().any(dim=1).all().item())


def _prepare_masked_log_polar(
    z: Tensor,
    t: Tensor,
    *,
    z_mask: Tensor | None,
    t_mask: Tensor | None,
    eps: float,
) -> dict[str, Any]:
    """Validate 3D sequence inputs, zero masked padding, and compute log-polar coordinates."""
    if z.ndim != 3 or t.ndim != 3:
        raise ValueError(f"expected 3D z and t tensors, got {tuple(z.shape)} and {tuple(t.shape)}")
    if z.device != t.device:
        raise ValueError(f"device mismatch: z on {z.device}, t on {t.device}")
    if z.shape[0] != t.shape[0] or z.shape[-1] != t.shape[-1]:
        raise ValueError(f"batch/dim mismatch: z={tuple(z.shape)} vs t={tuple(t.shape)}")
    bsz, m_len, dim = z.shape
    t_len = int(t.shape[1])
    if bsz < 1 or m_len < 1 or t_len < 1 or dim < 1:
        raise ValueError(f"empty dimensions not allowed: z={tuple(z.shape)}, t={tuple(t.shape)}")
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)

    device = z.device
    if z_mask is not None:
        if z_mask.ndim != 2 or z_mask.shape != (bsz, m_len):
            raise ValueError(f"z_mask must have shape {(bsz, m_len)}, got {tuple(z_mask.shape)}")
        if z_mask.device != device:
            raise ValueError(f"z_mask on {z_mask.device}, expected {device}")
        z_valid = z_mask.bool()
    else:
        z_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)

    if t_mask is not None:
        if t_mask.ndim != 2 or t_mask.shape != (bsz, t_len):
            raise ValueError(f"t_mask must have shape {(bsz, t_len)}, got {tuple(t_mask.shape)}")
        if t_mask.device != device:
            raise ValueError(f"t_mask on {t_mask.device}, expected {device}")
        t_valid = t_mask.bool()
    else:
        t_valid = torch.ones((bsz, t_len), dtype=torch.bool, device=device)

    work_dtype = torch.float64 if (z.dtype == torch.float64 and t.dtype == torch.float64) else torch.float32
    zf_raw = z.to(dtype=work_dtype)
    tf_raw = t.to(dtype=work_dtype)
    zf = torch.where(z_valid.unsqueeze(-1), zf_raw, torch.zeros_like(zf_raw))
    tf = torch.where(t_valid.unsqueeze(-1), tf_raw, torch.zeros_like(tf_raw))

    if not bool(z_valid.any(dim=1).all().item()):
        raise ValueError("z_mask has a row with zero valid tokens")
    if not bool(t_valid.any(dim=1).all().item()):
        raise ValueError("t_mask has a row with zero valid tokens")
    if not bool((torch.isfinite(zf).all() & torch.isfinite(tf).all()).item()):
        raise ValueError("z and t must contain only finite values on valid tokens")

    z_sq = zf.square().sum(dim=-1).clamp_min(0.0)
    t_sq = tf.square().sum(dim=-1).clamp_min(0.0)
    z_norm = torch.sqrt(z_sq + eps_f)
    t_norm = torch.sqrt(t_sq + eps_f)
    z_hat = zf / z_norm.unsqueeze(-1)
    t_hat = tf / t_norm.unsqueeze(-1)
    z_logn = 0.5 * torch.log(z_sq + eps_f)
    t_logn = 0.5 * torch.log(t_sq + eps_f)

    return {
        "bsz": bsz,
        "m_len": m_len,
        "t_len": t_len,
        "dim": dim,
        "device": device,
        "work_dtype": work_dtype,
        "eps_f": eps_f,
        "z_valid": z_valid,
        "t_valid": t_valid,
        "z_count": z_valid.sum(dim=1).clamp_min(1).to(dtype=work_dtype),
        "t_count": t_valid.sum(dim=1).clamp_min(1).to(dtype=work_dtype),
        "zf": zf,
        "tf": tf,
        "z_hat": z_hat,
        "t_hat": t_hat,
        "z_logn": z_logn,
        "t_logn": t_logn,
    }


def compute_log_polar_distance(z: Tensor, t: Tensor, eps: float = 1e-12) -> Tensor:
    """Compute canonical log-polar distance on S^{D-1} x R_+.

    For token vectors z and t:
        d(z, t) = max(1 - <z_hat, t_hat>, 0) + 0.5 * (log ||z||_eps - log ||t||_eps)^2,
    where ||v||_eps = sqrt(||v||_2^2 + eps) and v_hat = v / ||v||_eps.

    Supports matching 1D ``(D,)`` -> scalar, 2D ``(M, D)`` x ``(T, D)`` -> ``(M, T)``,
    and 3D ``(B, M, D)`` x ``(B, T, D)`` -> ``(B, M, T)`` inputs.
    """
    if z.ndim != t.ndim or z.ndim not in (1, 2, 3):
        raise ValueError(f"expected matching 1D, 2D, or 3D tensors, got {tuple(z.shape)} and {tuple(t.shape)}")
    if z.device != t.device:
        raise ValueError(f"device mismatch: z on {z.device}, t on {t.device}")
    if z.shape[-1] != t.shape[-1] or int(z.shape[-1]) < 1:
        raise ValueError(f"feature dim mismatch or empty dim: z={tuple(z.shape)}, t={tuple(t.shape)}")
    if z.ndim == 3 and z.shape[0] != t.shape[0]:
        raise ValueError(f"batch size mismatch: z={tuple(z.shape)}, t={tuple(t.shape)}")
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)

    work_dtype = torch.float64 if (z.dtype == torch.float64 and t.dtype == torch.float64) else torch.float32
    with torch.autocast(device_type=z.device.type, enabled=False):
        zf = z.to(dtype=work_dtype)
        tf = t.to(dtype=work_dtype)
        if not bool((torch.isfinite(zf).all() & torch.isfinite(tf).all()).item()):
            raise ValueError("z and t must contain only finite values")

        z_sq = zf.square().sum(dim=-1).clamp_min(0.0)
        t_sq = tf.square().sum(dim=-1).clamp_min(0.0)
        z_hat = zf / torch.sqrt(z_sq + eps_f).unsqueeze(-1)
        t_hat = tf / torch.sqrt(t_sq + eps_f).unsqueeze(-1)
        z_logn = 0.5 * torch.log(z_sq + eps_f)
        t_logn = 0.5 * torch.log(t_sq + eps_f)

        if z.ndim == 1:
            cos = (z_hat * t_hat).sum(dim=-1)
            d_ang = (1.0 - cos).clamp_min(0.0)
            d_rad = 0.5 * (z_logn - t_logn).square()
            return d_ang + d_rad

        cos = torch.matmul(z_hat, t_hat.transpose(-2, -1))
        d_ang = (1.0 - cos).clamp_min(0.0)
        d_rad = 0.5 * (z_logn.unsqueeze(-1) - t_logn.unsqueeze(-2)).square()
        return d_ang + d_rad


def _double_centered_batch_contrast(
    cost_mat: Tensor,
    tf: Tensor,
    t_valid: Tensor,
    *,
    eps_f: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Symmetric double-centered in-batch InfoNCE normalized by log(B), guarded for B < 2."""
    bsz = int(cost_mat.shape[0])
    if bsz < 2:
        zero = cost_mat.new_zeros(())
        one = cost_mat.new_ones(())
        return zero, zero, zero, one

    device = cost_mat.device
    work_dtype = cost_mat.dtype
    t_dc = (
        cost_mat
        - cost_mat.mean(dim=1, keepdim=True)
        - cost_mat.mean(dim=0, keepdim=True)
        + cost_mat.mean()
    )
    off_mask = ~torch.eye(bsz, dtype=torch.bool, device=device)
    raw_tau = torch.sqrt(eps_f + t_dc.detach()[off_mask].var(unbiased=False))
    with torch.no_grad():
        t_w = t_valid.to(dtype=work_dtype)
        t_mean = (tf * t_w.unsqueeze(-1)).sum(dim=1) / t_w.sum(dim=1, keepdim=True).clamp_min(1.0)
        t_bar = t_mean / torch.sqrt(t_mean.square().sum(dim=-1, keepdim=True) + eps_f)
        sigma_cone = (1.0 - (t_bar @ t_bar.T)[off_mask].mean()).clamp(1e-2, 1.0)
    tau_floor = 0.25 * sigma_cone
    tau_batch = torch.maximum(raw_tau, tau_floor).detach()

    logits_c = -t_dc / tau_batch
    labels = torch.arange(bsz, device=device)
    ce_sym = 0.5 * (F.cross_entropy(logits_c, labels) + F.cross_entropy(logits_c.T, labels))
    loss_contrast = ce_sym / math.log(float(bsz))
    with torch.no_grad():
        margin = cost_mat.detach()[off_mask].mean() - cost_mat.detach().diagonal().mean()
        acc = 0.5 * (
            (logits_c.detach().argmax(dim=1) == labels).float().mean()
            + (logits_c.detach().argmax(dim=0) == labels).float().mean()
        )
    return loss_contrast, tau_batch, margin, acc


def compute_global_softmin_infonce(
    z: Tensor,
    t: Tensor,
    z_mask: Tensor | None = None,
    t_mask: Tensor | None = None,
    *,
    eps: float = 1e-12,
    compute_diagnostics: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Variance-calibrated one-sided soft-min free energy + double-centered symmetric InfoNCE."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        st = _prepare_masked_log_polar(z, t, z_mask=z_mask, t_mask=t_mask, eps=eps)
        bsz, m_len, t_len, dim = st["bsz"], st["m_len"], st["t_len"], st["dim"]
        device, work_dtype, eps_f = st["device"], st["work_dtype"], st["eps_f"]
        z_valid, t_valid = st["z_valid"], st["t_valid"]
        z_count, t_count = st["z_count"], st["t_count"]
        z_hat, t_hat = st["z_hat"], st["t_hat"]
        z_logn, t_logn = st["z_logn"], st["t_logn"]
        t_vf = t_valid.to(dtype=work_dtype)

        log_a = torch.where(
            z_valid,
            (-torch.log(z_count)).unsqueeze(1).expand(bsz, m_len),
            torch.full((bsz, m_len), float("-inf"), dtype=work_dtype, device=device),
        )

        elems_per_c = max(1, bsz * m_len * t_len)
        c_chunk = bsz if (bsz * elems_per_c <= _MAX_COST_BLOCK_ELEMS) else max(1, _MAX_COST_BLOCK_ELEMS // elems_per_c)
        z_flat = z_hat.reshape(bsz * m_len, dim)

        if c_chunk >= bsz:
            t_flat = t_hat.reshape(bsz * t_len, dim)
            cos_all = (z_flat @ t_flat.T).view(bsz, m_len, bsz, t_len).permute(0, 2, 1, 3)
            d_all = (1.0 - cos_all).clamp_min(0.0) + 0.5 * (
                z_logn[:, None, :, None] - t_logn[None, :, None, :]
            ).square()

            with torch.no_grad():
                d_det = d_all.detach()
                z_mask_4d = z_valid[:, None, :, None]
                zc = z_count[:, None, None]
                d_safe = torch.where(z_mask_4d, d_det, torch.zeros_like(d_det))
                mean_w = d_safe.sum(dim=2) / zc
                diff_w = torch.where(z_mask_4d, d_det - mean_w.unsqueeze(2), torch.zeros_like(d_det))
                var_w = (diff_w.square().sum(dim=2) / zc).clamp_min(0.0)
                if bsz >= 2:
                    pair_w = (~torch.eye(bsz, dtype=torch.bool, device=device)).to(dtype=work_dtype).unsqueeze(2) * t_vf[None, :, :]
                else:
                    pair_w = t_vf[None, :, :]
                mean_neg_var = (var_w * pair_w).sum(dim=(1, 2)) / pair_w.sum(dim=(1, 2)).clamp_min(1.0)
                s_b = torch.sqrt(eps_f + mean_neg_var).view(bsz, 1, 1).detach()

            valid_4d = z_valid[:, None, :, None] & t_valid[None, :, None, :]
            d_masked = d_all.masked_fill(~valid_4d, float("inf"))
            d_min = d_masked.amin(dim=2, keepdim=True)
            d_min = torch.where(torch.isfinite(d_min), d_min, torch.zeros_like(d_min))
            d_centered = torch.where(valid_4d, d_all - d_min, torch.zeros_like(d_all))
            logits = log_a[:, None, :, None] - d_centered / s_b[:, None, :, :]
            logits = logits.masked_fill(~valid_4d, float("-inf"))
            lse = torch.logsumexp(logits, dim=2)
            t_word = d_min.squeeze(2) - s_b[:, None, 0, :] * lse
            t_word = torch.where(t_valid[None, :, :], t_word, torch.zeros_like(t_word))
            t_mat = t_word.sum(dim=2) / t_count[None, :]
        else:
            with torch.no_grad():
                neg_var_sum = torch.zeros(bsz, dtype=work_dtype, device=device)
                neg_count = torch.zeros(bsz, dtype=work_dtype, device=device)
                z_mask_4d = z_valid[:, None, :, None]
                zc = z_count[:, None, None]
                b_idx = torch.arange(bsz, device=device)
                for c0 in range(0, bsz, c_chunk):
                    c1 = min(bsz, c0 + c_chunk)
                    clen = c1 - c0
                    tc_flat = t_hat[c0:c1].reshape(clen * t_len, dim)
                    cos_blk = (z_flat @ tc_flat.T).view(bsz, m_len, clen, t_len).permute(0, 2, 1, 3)
                    d_blk = (1.0 - cos_blk).clamp_min(0.0) + 0.5 * (
                        z_logn[:, None, :, None] - t_logn[None, c0:c1, None, :]
                    ).square()
                    d_safe = torch.where(z_mask_4d, d_blk, torch.zeros_like(d_blk))
                    mean_w = d_safe.sum(dim=2) / zc
                    diff_w = torch.where(z_mask_4d, d_blk - mean_w.unsqueeze(2), torch.zeros_like(d_blk))
                    var_w = (diff_w.square().sum(dim=2) / zc).clamp_min(0.0)
                    c_idx = torch.arange(c0, c1, device=device)
                    if bsz >= 2:
                        neq = (b_idx[:, None] != c_idx[None, :]).to(dtype=work_dtype).unsqueeze(2)
                        pw = neq * t_vf[None, c0:c1, :]
                    else:
                        pw = t_vf[None, c0:c1, :]
                    neg_var_sum += (var_w * pw).sum(dim=(1, 2))
                    neg_count += pw.sum(dim=(1, 2))
                s_b = torch.sqrt(eps_f + neg_var_sum / neg_count.clamp_min(1.0)).view(bsz, 1, 1).detach()

            t_chunks: list[Tensor] = []
            for c0 in range(0, bsz, c_chunk):
                c1 = min(bsz, c0 + c_chunk)
                clen = c1 - c0
                tc_flat = t_hat[c0:c1].reshape(clen * t_len, dim)
                cos_blk = (z_flat @ tc_flat.T).view(bsz, m_len, clen, t_len).permute(0, 2, 1, 3)
                d_blk = (1.0 - cos_blk).clamp_min(0.0) + 0.5 * (
                    z_logn[:, None, :, None] - t_logn[None, c0:c1, None, :]
                ).square()
                valid_4d = z_valid[:, None, :, None] & t_valid[None, c0:c1, None, :]
                d_masked = d_blk.masked_fill(~valid_4d, float("inf"))
                d_min = d_masked.amin(dim=2, keepdim=True)
                d_min = torch.where(torch.isfinite(d_min), d_min, torch.zeros_like(d_min))
                d_centered = torch.where(valid_4d, d_blk - d_min, torch.zeros_like(d_blk))
                logits = log_a[:, None, :, None] - d_centered / s_b[:, None, :, :]
                logits = logits.masked_fill(~valid_4d, float("-inf"))
                lse = torch.logsumexp(logits, dim=2)
                t_word = d_min.squeeze(2) - s_b[:, None, 0, :] * lse
                t_word = torch.where(t_valid[None, c0:c1, :], t_word, torch.zeros_like(t_word))
                t_chunks.append(t_word.sum(dim=2) / t_count[None, c0:c1])
            t_mat = torch.cat(t_chunks, dim=1)

        loss_pos = t_mat.diagonal().mean()
        loss_contrast, tau_batch, margin, acc = _double_centered_batch_contrast(
            t_mat, st["tf"], t_valid, eps_f=eps_f
        )
        loss_global = loss_pos + loss_contrast

        diag: dict[str, Tensor] = {
            "global_loss_pos": loss_pos.float().detach(),
            "global_loss_contrast": loss_contrast.float().detach(),
            "global_tau_batch": tau_batch.float().detach(),
            "global_margin": margin.float().detach(),
            "global_acc": acc.float().detach(),
            "global_s_noise": s_b.mean().float().detach(),
        }
        if not compute_diagnostics:
            diag = {"global_loss_pos": loss_pos.float().detach(), "global_loss_contrast": loss_contrast.float().detach()}
        return loss_global, diag


def compute_token_unbalanced_sinkhorn_infonce(
    z: Tensor,
    t: Tensor,
    z_mask: Tensor | None = None,
    t_mask: Tensor | None = None,
    *,
    n_iters: int = 15,
    tau_a: float = 0.5,
    tau_b: float = 2.0,
    eps_scale: float = 0.15,
    eps_min: float = 0.02,
    eps_max: float = 0.25,
    eps: float = 1e-12,
    compute_diagnostics: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Fine-grained unbalanced Sinkhorn OT token grounding with double-centered batch InfoNCE."""
    tau_a_f = _check_finite_float("tau_a", tau_a, min_val=0.0, strict_min=True)
    tau_b_f = _check_finite_float("tau_b", tau_b, min_val=0.0, strict_min=True)
    if isinstance(n_iters, bool) or not isinstance(n_iters, int) or n_iters < 1:
        raise ValueError(f"n_iters must be int >= 1, got {n_iters!r}")
    eps_scale_f = _check_finite_float("eps_scale", eps_scale, min_val=0.0, strict_min=True)
    eps_min_f = _check_finite_float("eps_min", eps_min, min_val=0.0, strict_min=True)
    eps_max_f = _check_finite_float("eps_max", eps_max, min_val=eps_min_f)

    with torch.autocast(device_type=z.device.type, enabled=False):
        st = _prepare_masked_log_polar(z, t, z_mask=z_mask, t_mask=t_mask, eps=eps)
        bsz, m_len, t_len, dim = st["bsz"], st["m_len"], st["t_len"], st["dim"]
        z_valid, t_valid = st["z_valid"], st["t_valid"]
        z_hat, t_hat = st["z_hat"], st["t_hat"]
        z_logn, t_logn = st["z_logn"], st["t_logn"]
        work_dtype = st["work_dtype"]

        with torch.no_grad():
            cos_pos = torch.bmm(z_hat.detach(), t_hat.detach().transpose(1, 2))
            c_pos_det = (1.0 - cos_pos).clamp_min(0.0) + 0.5 * (
                z_logn.detach().unsqueeze(2) - t_logn.detach().unsqueeze(1)
            ).square()
            valid_pos = z_valid.unsqueeze(2) & t_valid.unsqueeze(1)
            pos_std = float(c_pos_det[valid_pos].std(unbiased=False).item())
            eps_ot = float(max(eps_min_f, min(eps_max_f, eps_scale_f * pos_std)))

        elems_per_c = max(1, bsz * m_len * t_len)
        c_chunk = max(1, min(bsz, _MAX_COST_BLOCK_ELEMS // elems_per_c))
        z_flat = z_hat.reshape(bsz * m_len, dim)

        t_chunks: list[Tensor] = []
        for c0 in range(0, bsz, c_chunk):
            c1 = min(bsz, c0 + c_chunk)
            clen = c1 - c0
            tc_flat = t_hat[c0:c1].reshape(clen * t_len, dim)
            cos_blk = (z_flat @ tc_flat.T).view(bsz, m_len, clen, t_len).permute(0, 2, 1, 3)
            c_blk = (1.0 - cos_blk).clamp_min(0.0) + 0.5 * (
                z_logn[:, None, :, None] - t_logn[None, c0:c1, None, :]
            ).square()
            valid_4d = z_valid[:, None, :, None] & t_valid[None, c0:c1, None, :]
            c_blk_masked = torch.where(valid_4d, c_blk, torch.zeros_like(c_blk))

            with torch.no_grad():
                zm_flat = z_valid[:, None, :].expand(bsz, clen, m_len).reshape(bsz * clen, m_len)
                tm_flat = t_valid[None, c0:c1, :].expand(bsz, clen, t_len).reshape(bsz * clen, t_len)
                ot_res = solve_unbalanced_sinkhorn_plan(
                    c_blk_masked.detach().float().reshape(bsz * clen, m_len, t_len),
                    eps=eps_ot,
                    tau_a=tau_a_f,
                    tau_b=tau_b_f,
                    n_iters=int(n_iters),
                    z_mask=zm_flat,
                    y_mask=tm_flat,
                    center_cost=True,
                )
                p_norm = ot_res["p_norm"].to(dtype=work_dtype).view(bsz, clen, m_len, t_len)

            t_blk = (p_norm * c_blk_masked).sum(dim=(2, 3))
            t_chunks.append(t_blk)

        t_mat = torch.cat(t_chunks, dim=1)
        loss_pos = t_mat.diagonal().mean()
        loss_contrast, tau_batch, margin, acc = _double_centered_batch_contrast(
            t_mat, st["tf"], t_valid, eps_f=st["eps_f"]
        )
        loss_tok = loss_pos + loss_contrast

        diag: dict[str, Tensor] = {
            "tok_loss_pos": loss_pos.float().detach(),
            "tok_loss_contrast": loss_contrast.float().detach(),
            "tok_tau_batch": tau_batch.float().detach(),
            "tok_margin": margin.float().detach(),
            "tok_acc": acc.float().detach(),
            "tok_ot_eps": t_mat.new_full((), eps_ot, dtype=torch.float32).detach(),
        }
        if not compute_diagnostics:
            diag = {"tok_loss_pos": loss_pos.float().detach(), "tok_loss_contrast": loss_contrast.float().detach()}
        return loss_tok, diag


def _cholesky_logdet_fp64(mat: Tensor) -> tuple[Tensor, Tensor]:
    """Compute Cholesky factor and log-determinant of an SPD fp64 matrix with adaptive jitter."""
    chol, info = torch.linalg.cholesky_ex(mat)
    if int(info.item()) != 0:
        dim = int(mat.shape[-1])
        eye = torch.eye(dim, dtype=mat.dtype, device=mat.device)
        max_diag = float(mat.diagonal().abs().max().detach().item())
        jitter = max(1e-12, max_diag * 1e-12)
        for _ in range(16):
            chol, info = torch.linalg.cholesky_ex(mat + jitter * eye)
            if int(info.item()) == 0:
                break
            jitter *= 10.0
        else:
            chol = torch.linalg.cholesky(mat + jitter * eye)
    logdet = 2.0 * chol.diagonal().log().sum()
    return chol, logdet


def compute_gaussian_cov_kl_fp64(
    h_student: Tensor,
    h_teacher: Tensor,
    delta: float = 0.05,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Exact per-dimension Gaussian covariance KL divergence in fp64: D_KL(C_z || C_t) / D.

    Evaluated directly on unrotated (h_student, h_teacher) with shared frozen-teacher RMS
    normalization and Cholesky log-determinants. Strictly non-negative, vanishing iff
    Sigma(h_student) == Sigma(h_teacher), and invariant under simultaneous SO(d) rotations.
    """
    if h_student.shape != h_teacher.shape:
        raise ValueError(f"shape mismatch: h_student={tuple(h_student.shape)} vs h_teacher={tuple(h_teacher.shape)}")
    if h_student.ndim not in (2, 3):
        raise ValueError(f"expected 2D or 3D tensors, got ndim={h_student.ndim}")
    if h_student.device != h_teacher.device:
        raise ValueError(f"device mismatch: h_student on {h_student.device}, h_teacher on {h_teacher.device}")
    delta_f = _check_finite_float("delta", delta, min_val=0.0, strict_min=True)

    dim = int(h_student.shape[-1])
    if dim < 1:
        raise ValueError(f"expected D >= 1, got shape={tuple(h_student.shape)}")
    z_flat = h_student.reshape(-1, dim)
    t_flat = h_teacher.detach().reshape(-1, dim)
    n_tok = int(z_flat.shape[0])
    if n_tok < 2:
        raise ValueError(f"expected N >= 2 and D >= 1, got N={n_tok}, D={dim}")

    device = h_student.device
    with torch.autocast(device_type=device.type, enabled=False):
        z = z_flat.to(dtype=torch.float64)
        t = t_flat.to(dtype=torch.float64)
        if not bool((torch.isfinite(z).all() & torch.isfinite(t).all()).item()):
            raise ValueError("h_student and h_teacher must contain only finite values")

        t_centered = t - t.mean(dim=0, keepdim=True)
        scale = torch.sqrt(t_centered.square().mean().clamp_min(1e-12)).detach()
        eye = torch.eye(dim, dtype=torch.float64, device=device)
        inv_n = 1.0 / float(n_tok)

        with torch.no_grad():
            t_n = t_centered / scale
            c_t = inv_n * (t_n.T @ t_n) + delta_f * eye
            chol_t, ld_t = _cholesky_logdet_fp64(c_t)

        z_c = (z - z.mean(dim=0, keepdim=True)) / scale
        c_z = inv_n * (z_c.T @ z_c) + delta_f * eye
        chol_z, ld_z = _cholesky_logdet_fp64(c_z)

        whitened = torch.linalg.solve_triangular(chol_t, chol_z, upper=False)
        tr_term = (whitened * whitened).sum() - float(dim)
        d_kl_cov = ((tr_term - ld_z + ld_t) / (2.0 * float(dim))).clamp_min(0.0)

    return d_kl_cov, {
        "loss_kl_cov": d_kl_cov.float().detach(),
        "kl_cov_scale": scale.float().detach(),
    }


def compute_schur_coding_rate_diagnostics(
    h_s: Tensor,
    h_p: Tensor,
    scale: Tensor | float,
    delta: float = 0.05,
) -> dict[str, Tensor]:
    """Compute exact fp64 Schur-complement coding-rate decomposition (nats per total dim).

    Returns ``R_total``, ``R_s``, ``R_p``, ``R_p_given_s``, and ``mutual_info_hs_hp``
    satisfying the exact identity ``R_total == R_s + R_p_given_s`` and ``mutual_info_hs_hp >= 0``.
    """
    if h_s.ndim not in (2, 3) or h_p.ndim != h_s.ndim:
        raise ValueError(f"expected matching 2D/3D h_s and h_p, got {tuple(h_s.shape)} and {tuple(h_p.shape)}")
    if h_s.shape[:-1] != h_p.shape[:-1]:
        raise ValueError(f"token shape mismatch: h_s={tuple(h_s.shape)} vs h_p={tuple(h_p.shape)}")
    if h_s.device != h_p.device:
        raise ValueError(f"device mismatch: h_s on {h_s.device}, h_p on {h_p.device}")
    delta_f = _check_finite_float("delta", delta, min_val=0.0, strict_min=True)

    d_s = int(h_s.shape[-1])
    d_p = int(h_p.shape[-1])
    d_tot = d_s + d_p
    s_flat = h_s.detach().reshape(-1, d_s)
    p_flat = h_p.detach().reshape(-1, d_p)
    n_tok = int(s_flat.shape[0])
    if n_tok < 2 or d_s < 1 or d_p < 1:
        raise ValueError(f"expected N >= 2, d_s >= 1, d_p >= 1, got N={n_tok}, d_s={d_s}, d_p={d_p}")

    device = h_s.device
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        if isinstance(scale, Tensor):
            sc = scale.detach().to(device=device, dtype=torch.float64).clamp_min(1e-12)
        else:
            sc_f = _check_finite_float("scale", scale, min_val=0.0, strict_min=True)
            sc = torch.tensor(sc_f, dtype=torch.float64, device=device)
        s_64 = s_flat.to(dtype=torch.float64)
        p_64 = p_flat.to(dtype=torch.float64)
        s_c = (s_64 - s_64.mean(dim=0, keepdim=True)) / sc
        p_c = (p_64 - p_64.mean(dim=0, keepdim=True)) / sc
        inv_n = 1.0 / float(n_tok)

        eye_s = torch.eye(d_s, dtype=torch.float64, device=device)
        eye_p = torch.eye(d_p, dtype=torch.float64, device=device)
        eye_all = torch.eye(d_tot, dtype=torch.float64, device=device)

        sig_ss = inv_n * (s_c.T @ s_c) + delta_f * eye_s
        sig_pp = inv_n * (p_c.T @ p_c) + delta_f * eye_p
        sig_sp = inv_n * (s_c.T @ p_c)
        sp_cat = torch.cat([s_c, p_c], dim=1)
        sig_all = inv_n * (sp_cat.T @ sp_cat) + delta_f * eye_all

        chol_ss, ld_ss = _cholesky_logdet_fp64(sig_ss)
        _, ld_pp = _cholesky_logdet_fp64(sig_pp)
        _, ld_all = _cholesky_logdet_fp64(sig_all)

        schur = sig_pp - sig_sp.T @ torch.cholesky_solve(sig_sp, chol_ss)
        schur = 0.5 * (schur + schur.T)
        _, ld_p_given_s = _cholesky_logdet_fp64(schur)

        log_delta = math.log(delta_f)
        denom = 2.0 * float(d_tot)
        r_total = (ld_all - float(d_tot) * log_delta) / denom
        r_s = (ld_ss - float(d_s) * log_delta) / denom
        r_p = (ld_pp - float(d_p) * log_delta) / denom
        r_p_given_s = (ld_p_given_s - float(d_p) * log_delta) / denom
        mutual_info = (r_p - r_p_given_s).clamp_min(0.0)

    return {
        "R_total": r_total.float().detach(),
        "R_s": r_s.float().detach(),
        "R_p": r_p.float().detach(),
        "R_p_given_s": r_p_given_s.float().detach(),
        "mutual_info_hs_hp": mutual_info.float().detach(),
    }


def compute_private_profile_nll(
    h_p_sg: Tensor,
    h_tea_p: Tensor,
    delta: float = 0.05,
    eps: float = 1e-8,
) -> Tensor:
    """Scale-invariant profile Gaussian negative log-likelihood anchoring private subspace H_p."""
    if h_p_sg.ndim not in (2, 3) or h_tea_p.ndim != h_p_sg.ndim or h_p_sg.shape != h_tea_p.shape:
        raise ValueError(
            f"expected matching 2D or 3D tensors, got {tuple(h_p_sg.shape)} and {tuple(h_tea_p.shape)}"
        )
    if h_p_sg.device != h_tea_p.device:
        raise ValueError(f"device mismatch: h_p_sg on {h_p_sg.device}, h_tea_p on {h_tea_p.device}")
    delta_f = _check_finite_float("delta", delta, min_val=0.0, strict_min=True)
    eps_f = _check_finite_float("eps", eps, min_val=0.0, strict_min=True)

    reduce_dims = (0,) if h_p_sg.ndim == 2 else (0, 1)
    with torch.autocast(device_type=h_p_sg.device.type, enabled=False):
        p32 = h_p_sg.float()
        t32 = h_tea_p.detach().float()
        mse = (p32 - t32).square().mean()
        var = (t32 - t32.mean(dim=reduce_dims, keepdim=True)).square().mean().clamp_min(eps_f)
        return (0.5 * torch.log1p(mse / (delta_f * var))).clamp_min(0.0)


def compute_unit_weighted_objective(
    h_student: Tensor,
    h_teacher: Tensor,
    q_matrix: Tensor,
    z_ref: Tensor,
    t_ref: Tensor,
    z_mask: Tensor | None = None,
    t_mask: Tensor | None = None,
    delta: float = 0.05,
    *,
    shared_dim: int | None = None,
    paired_mask: Tensor | None = None,
    n_iters: int = 15,
    tau_a: float = 0.5,
    tau_b: float = 2.0,
    compute_diagnostics: bool = True,
    loss_weights: Sequence[float] = (1.0, 1.0, 1.0),
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute the unified unit-weighted (1:1:1) Language-Native dual-subspace objective.

    Sums three weighted terms with shared smoothness floor ``delta``:
        L = w_align * L_align(z_ref, t_ref) + w_geom * L_geom(h_student, h_teacher) + w_ssl * L_ssl(h_p_sg, h_tea_p),
    where ``(w_align, w_geom, w_ssl) = loss_weights`` defaults to the published 1:1:1 weights,
    ``L_align = 0.5 * (L_global + L_tok)`` uses pure in-batch negatives, ``L_geom`` is
    evaluated on unrotated ``(h_student, h_teacher)`` so ``dL_geom / dQ == 0``, and ``q_matrix``
    is frame-detached inside ``L_ssl`` so ``dL_ssl / dQ == 0``.

    A zero-weight term adds exactly 0 to ``L`` and is reported as a detached metric. A zero-weight
    term whose inputs leave it undefined is not computed and its metrics are NaN: ``L_align`` when
    no sample is paired or a paired row has no valid tokens, and ``L_geom`` (with the Schur
    diagnostics) when ``B * K < 2``. With ``shared_dim == D`` the private subspace H_p is empty:
    ``w_ssl`` must be 0, ``loss_ssl`` is 0, and the Schur coding-rate diagnostics are omitted.
    """
    if h_student.ndim != 3 or h_teacher.ndim != 3 or h_student.shape != h_teacher.shape:
        raise ValueError(
            f"expected matching 3D (B, K, D) h_student and h_teacher, got {tuple(h_student.shape)} vs {tuple(h_teacher.shape)}"
        )
    bsz, _, dim = h_student.shape
    if q_matrix.ndim != 2 or tuple(q_matrix.shape) != (dim, dim):
        raise ValueError(f"q_matrix must have shape {(dim, dim)}, got {tuple(q_matrix.shape)}")
    w_align, w_geom, w_ssl = _check_loss_weights(loss_weights)
    d_s = dim // 2 if shared_dim is None else int(shared_dim)
    if d_s == dim and w_ssl == 0.0:
        has_private = False
    elif 1 <= d_s < dim:
        has_private = True
    else:
        raise ValueError(f"shared_dim={d_s} must satisfy 1 <= shared_dim < {dim}")

    if paired_mask is not None:
        if paired_mask.ndim != 1 or int(paired_mask.shape[0]) != bsz:
            raise ValueError(f"paired_mask must have shape ({bsz},), got {tuple(paired_mask.shape)}")
        pm = paired_mask.bool()
        has_pairs = bool(pm.any().item())
    else:
        pm = None
        has_pairs = True

    zero = h_student.new_zeros((), dtype=torch.float32)
    nan = h_student.new_full((), float("nan"), dtype=torch.float32)
    n_diag = None if compute_diagnostics else 2
    global_diag: dict[str, Tensor] = {}
    tok_diag: dict[str, Tensor] = {}
    if not has_pairs:
        z_pair = t_pair = zm_pair = tm_pair = None
    elif pm is not None:
        z_pair = z_ref[pm]
        t_pair = t_ref[pm]
        zm_pair = None if z_mask is None else z_mask[pm]
        tm_pair = None if t_mask is None else t_mask[pm]
    else:
        z_pair = z_ref
        t_pair = t_ref
        zm_pair = z_mask
        tm_pair = t_mask
    if w_align == 0.0 and (not has_pairs or _has_empty_row(zm_pair) or _has_empty_row(tm_pair)):
        loss_global = loss_tok = loss_align = nan
        global_diag = dict.fromkeys(_GLOBAL_DIAG_KEYS[:n_diag], nan)
        tok_diag = dict.fromkeys(_TOK_DIAG_KEYS[:n_diag], nan)
    elif has_pairs:
        with torch.set_grad_enabled(torch.is_grad_enabled() and w_align != 0.0):
            loss_global, global_diag = compute_global_softmin_infonce(
                z_pair, t_pair, z_mask=zm_pair, t_mask=tm_pair, compute_diagnostics=compute_diagnostics
            )
            loss_tok, tok_diag = compute_token_unbalanced_sinkhorn_infonce(
                z_pair,
                t_pair,
                z_mask=zm_pair,
                t_mask=tm_pair,
                n_iters=n_iters,
                tau_a=tau_a,
                tau_b=tau_b,
                compute_diagnostics=compute_diagnostics,
            )
            loss_align = 0.5 * (loss_global + loss_tok)
    else:
        loss_global = zero
        loss_tok = zero
        loss_align = zero

    # Frame-detached private basis ensures dL_ssl / dQ == 0.
    q_det = q_matrix.detach().to(device=h_student.device, dtype=torch.float32)
    v_priv = q_det[:, d_s:]
    if has_private:
        with (
            torch.set_grad_enabled(torch.is_grad_enabled() and w_ssl != 0.0),
            torch.autocast(device_type=h_student.device.type, enabled=False),
        ):
            h_p_sg = h_student.float() @ v_priv
            h_tea_p = h_teacher.detach().float() @ v_priv
            loss_ssl = compute_private_profile_nll(h_p_sg, h_tea_p, delta=delta)
    else:
        loss_ssl = zero

    # Unrotated encoder-frame covariance KL ensures dL_geom / dQ == 0.
    cov_undefined = int(h_student.shape[0]) * int(h_student.shape[1]) < 2
    if w_geom == 0.0 and cov_undefined:
        loss_geom = nan
        kl_diag = {"kl_cov_scale": nan}
    else:
        with torch.set_grad_enabled(torch.is_grad_enabled() and w_geom != 0.0):
            loss_geom_fp64, kl_diag = compute_gaussian_cov_kl_fp64(h_student, h_teacher, delta=delta)
        loss_geom = loss_geom_fp64.float()

    # Zero-weight terms are left out of the sum, so they add exactly 0 (also when non-finite).
    loss_total = zero
    weighted = [(w_align, loss_align.float()), (w_geom, loss_geom), (w_ssl, loss_ssl.float())]
    active = [term if w == 1.0 else w * term for w, term in weighted if w != 0.0]
    if active:
        loss_total = active[0]
        for term in active[1:]:
            loss_total = loss_total + term

    metrics: dict[str, Tensor] = {
        "loss_total": loss_total.detach(),
        "loss_align": loss_align.float().detach(),
        "loss_global": loss_global.float().detach(),
        "loss_tok": loss_tok.float().detach(),
        "loss_geom": loss_geom.detach(),
        "loss_ssl": loss_ssl.float().detach(),
        "kl_cov_scale": kl_diag["kl_cov_scale"],
    }
    metrics.update(global_diag)
    metrics.update(tok_diag)

    if compute_diagnostics and has_private and cov_undefined:
        metrics.update(dict.fromkeys(_SCHUR_KEYS, nan))
    elif compute_diagnostics and has_private:
        with torch.no_grad():
            h_s_diag = h_student.detach().float() @ q_det[:, :d_s]
            h_p_diag = h_student.detach().float() @ v_priv
            schur = compute_schur_coding_rate_diagnostics(
                h_s_diag, h_p_diag, scale=kl_diag["kl_cov_scale"], delta=delta
            )
        metrics.update(schur)

    return loss_total, metrics
