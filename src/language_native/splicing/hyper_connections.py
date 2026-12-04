"""Per-stream 4-stream Hyper-Connections (`hc_mult=4`) splicing and PMI MCQ calibration."""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F


def splice_hyper_connection_streams(
    streams: Tensor,
    visual_tokens: Tensor,
    vis_mask: Tensor,
    *,
    hc_mult: int = 4,
) -> Tensor:
    """Inject projected visual tokens into the `hc_mult` residual streams at masked positions.

    `visual_tokens` (B, V, D) writes the same token to every stream; (B, V, hc_mult, D) writes
    `visual_tokens[:, :, s]` to stream `s`.
    """
    if streams.ndim != 4 or int(streams.shape[2]) != int(hc_mult):
        raise ValueError(f"Expected streams (B, T, {hc_mult}, D), got {tuple(streams.shape)}")
    if visual_tokens.ndim == 3:
        per_stream = visual_tokens.unsqueeze(2).expand(-1, -1, int(hc_mult), -1)
    elif visual_tokens.ndim == 4 and int(visual_tokens.shape[2]) == int(hc_mult):
        per_stream = visual_tokens
    else:
        raise ValueError(
            f"Expected visual_tokens (B, V, D) or (B, V, {hc_mult}, D), got {tuple(visual_tokens.shape)}"
        )
    out = streams.clone()
    bsz = int(streams.shape[0])
    for bi in range(bsz):
        pos = torch.nonzero(vis_mask[bi], as_tuple=False).squeeze(-1)
        if int(pos.numel()) != int(per_stream.shape[1]):
            raise ValueError(f"Mask count {int(pos.numel())} != visual tokens {int(per_stream.shape[1])}")
        out[bi, pos] = per_stream[bi].to(dtype=out.dtype)
    return out


def score_pmi_mcq(
    cond_logits: Tensor,
    blind_logits: Tensor,
    option_token_ids: Sequence[int],
) -> dict[str, Any]:
    """Score multiple-choice options via blind-calibrated PMI with raw-margin tie-breaking."""
    if cond_logits.ndim != 1 or blind_logits.ndim != 1 or cond_logits.shape != blind_logits.shape:
        raise ValueError(
            f"Expected matching 1D vocab logits, got {tuple(cond_logits.shape)} and {tuple(blind_logits.shape)}"
        )
    opt_ids = [int(tid) for tid in option_token_ids]
    if not opt_ids:
        raise ValueError("option_token_ids must be non-empty")
    vocab_size = int(cond_logits.shape[0])
    if any(tid < 0 or tid >= vocab_size for tid in opt_ids):
        raise ValueError(f"option_token_ids {opt_ids} out of bounds for vocab_size={vocab_size}")
    cond_f = cond_logits.float()
    blind_f = blind_logits.float()
    if not bool(torch.isfinite(cond_f).all() and torch.isfinite(blind_f).all()):
        raise ValueError("Non-finite logits encountered in score_pmi_mcq")
    cond_lp = F.log_softmax(cond_f, dim=-1)
    blind_lp = F.log_softmax(blind_f, dim=-1)
    pmi = [float((cond_lp[tid] - blind_lp[tid]).item()) for tid in opt_ids]
    raw_margins = [float((cond_f[tid] - blind_f[tid]).item()) for tid in opt_ids]
    pred_idx = max(range(len(opt_ids)), key=lambda i: (pmi[i], raw_margins[i], -i))
    return {
        "pred_idx": int(pred_idx),
        "pmi_scores": pmi,
        "raw_margins": raw_margins,
    }
