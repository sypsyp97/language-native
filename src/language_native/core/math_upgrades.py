"""Unbalanced Sinkhorn optimal transport solver and Proposition 1 attention-mass-invariant splicing."""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import Tensor

__all__ = [
    "build_mass_invariant_sdpa_mask",
    "modality_attention_log_bias",
    "solve_unbalanced_sinkhorn_plan",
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


@torch.no_grad()
def solve_unbalanced_sinkhorn_plan(
    cost: Tensor,
    *,
    eps: float = 0.07,
    tau_a: float = 0.5,
    tau_b: float | None = 2.0,
    n_iters: int = 15,
    z_mask: Tensor | None = None,
    y_mask: Tensor | None = None,
    center_cost: bool = True,
) -> dict[str, Tensor]:
    """Log-domain stabilized Unbalanced Sinkhorn OT solver (KL marginal relaxation).

    Solves min_{P >= 0} <C, P> + eps * KL(P || a x b) + tau_a * KL(P 1 || a) + tau_b * KL(P^T 1 || b)
    per batch element in FP32, returning raw plan, normalized plan, conditional barycenter weights,
    foreground patch importance distribution, and converged log-domain dual potentials (f, g).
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
        log_a = torch.where(
            z_valid, -torch.log(m_counts).expand_as(z_valid), torch.full((bsz, m_len), neg_inf, device=device)
        )
        log_b = torch.where(
            y_valid, -torch.log(t_counts).expand_as(y_valid), torch.full((bsz, t_len), neg_inf, device=device)
        )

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

        p_norm = torch.softmax(log_p_masked.reshape(bsz, -1), dim=-1).reshape(bsz, m_len, t_len)

        col_logits = log_a.unsqueeze(2) + (f.unsqueeze(2) - c_work) / eps_f
        w_col = torch.softmax(col_logits, dim=1)
        w_col = torch.where(y_valid.unsqueeze(1), w_col, torch.zeros_like(w_col))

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


def modality_attention_log_bias(
    stream_lengths: int | Sequence[int],
    m_ref: float = 1.0,
    *,
    normalize_across_streams: bool = True,
    stream_weights: Sequence[float] | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Closed-form per-token attention logit bias -log(K_s / K_ref) + log(w_s) (Proposition 1)."""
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
    insert_pos: int | None = None,
    insert_positions: Sequence[int] | None = None,
    stream_lengths: int | Sequence[int] | None = None,
    key_bias: Tensor | None = None,
    m_ref: float = 1.0,
    normalize_across_streams: bool = True,
    stream_weights: Sequence[float] | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build additive (B, 1, S_q, S_k) causal + padding SDPA mask with Proposition 1 key logit bias.

    Supports either a single contiguous insertion block (``insert_pos``) or multiple non-contiguous
    modality streams (``insert_positions`` with one start index per stream in ``stream_lengths``,
    e.g., ``Video: <video>\\nAudio: <audio>`` multi-stream fusion).
    """
    if q_pos.ndim != 2 or k_pos.ndim != 2 or q_pos.shape[0] != k_pos.shape[0]:
        raise ValueError(f"q_pos/k_pos must be 2D with matching batch size, got {tuple(q_pos.shape)} and {tuple(k_pos.shape)}")
    if (insert_pos is None) == (insert_positions is None):
        raise ValueError("provide exactly one of insert_pos or insert_positions")
    if (stream_lengths is None) == (key_bias is None):
        raise ValueError("provide exactly one of stream_lengths or key_bias")

    s_k = int(k_pos.shape[1])
    full_bias = torch.zeros((s_k,), dtype=dtype, device=k_pos.device)

    if insert_positions is not None:
        if isinstance(insert_positions, (str, bytes)) or not isinstance(insert_positions, Sequence) or len(insert_positions) == 0:
            raise ValueError(f"insert_positions must be a non-empty sequence of ints, got {insert_positions!r}")
        starts = [_check_int(f"insert_positions[{i}]", p, 0) for i, p in enumerate(insert_positions)]
        if stream_lengths is None:
            raise ValueError("insert_positions requires stream_lengths (one length per stream)")
        if isinstance(stream_lengths, int) and not isinstance(stream_lengths, bool):
            lengths = [_check_int("stream_lengths", stream_lengths, 1)]
        elif isinstance(stream_lengths, Sequence) and not isinstance(stream_lengths, (str, bytes)):
            lengths = [_check_int(f"stream_lengths[{i}]", m, 1) for i, m in enumerate(stream_lengths)]
        else:
            raise ValueError(f"stream_lengths must be int >= 1 or sequence of ints, got {stream_lengths!r}")
        if len(starts) != len(lengths):
            raise ValueError(f"insert_positions length ({len(starts)}) must match stream_lengths ({len(lengths)})")
        bias_1d = modality_attention_log_bias(
            lengths,
            m_ref=m_ref,
            normalize_across_streams=normalize_across_streams,
            stream_weights=stream_weights,
            dtype=dtype,
            device=k_pos.device,
        )
        occupied = torch.zeros((s_k,), dtype=torch.bool)
        offset = 0
        for pos_s, len_s in zip(starts, lengths):
            if pos_s + len_s > s_k:
                raise ValueError(f"stream span [{pos_s}, {pos_s + len_s}) exceeds key length S_k ({s_k})")
            if bool(occupied[pos_s : pos_s + len_s].any()):
                raise ValueError(f"overlapping stream span at insert_position={pos_s}, length={len_s}")
            occupied[pos_s : pos_s + len_s] = True
            full_bias[pos_s : pos_s + len_s] = bias_1d[offset : offset + len_s]
            offset += len_s
    else:
        assert insert_pos is not None
        ins = _check_int("insert_pos", insert_pos, 0)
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
        m_total = int(bias_1d.shape[0])
        if ins + m_total > s_k:
            raise ValueError(f"insert_pos ({ins}) + bias_len ({m_total}) exceeds key length S_k ({s_k})")
        full_bias[ins : ins + m_total] = bias_1d

    allowed = k_pos.unsqueeze(1) <= q_pos.unsqueeze(2)
    if key_valid is not None:
        allowed = allowed & key_valid.unsqueeze(1).bool()

    bias_grid = full_bias.view(1, 1, s_k).expand_as(allowed)
    mask = torch.where(allowed, bias_grid, torch.full_like(bias_grid, torch.finfo(dtype).min))
    return mask.unsqueeze(1)
