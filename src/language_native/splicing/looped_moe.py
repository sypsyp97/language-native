"""Dual-stream (hidden + block) mid-layer splicing for looped MoE transformers."""

from __future__ import annotations

import torch
from torch import Tensor


def splice_dual_stream_loop_state(
    hidden_states: Tensor,
    block_states: Tensor,
    modal_hidden: Tensor,
    modal_block: Tensor,
    *,
    insert_pos: int,
) -> tuple[Tensor, Tensor]:
    """Splice projected modal tokens into both hidden and block streams at `insert_pos`."""
    if hidden_states.ndim != 3 or block_states.ndim != 3:
        raise ValueError(
            f"Expected 3D streams (B, T, D), got {tuple(hidden_states.shape)} and {tuple(block_states.shape)}"
        )
    if hidden_states.shape != block_states.shape:
        raise ValueError(f"Stream shape mismatch: {tuple(hidden_states.shape)} != {tuple(block_states.shape)}")
    if modal_hidden.ndim != 3 or modal_block.ndim != 3:
        raise ValueError(
            f"Expected 3D modal tokens (B, M, D), got {tuple(modal_hidden.shape)} and {tuple(modal_block.shape)}"
        )
    if modal_hidden.shape != modal_block.shape:
        raise ValueError(f"Modal token shape mismatch: {tuple(modal_hidden.shape)} != {tuple(modal_block.shape)}")
    if int(modal_hidden.shape[0]) != int(hidden_states.shape[0]) or int(modal_hidden.shape[2]) != int(hidden_states.shape[2]):
        raise ValueError("Batch or hidden dimension mismatch between streams and modal tokens")
    pos = int(insert_pos)
    seq_len = int(hidden_states.shape[1])
    if pos < 0 or pos > seq_len:
        raise ValueError(f"insert_pos={pos} out of bounds for seq_len={seq_len}")

    mh = modal_hidden.to(device=hidden_states.device, dtype=hidden_states.dtype)
    mb = modal_block.to(device=block_states.device, dtype=block_states.dtype)
    out_h = torch.cat((hidden_states[:, :pos, :], mh, hidden_states[:, pos:, :]), dim=1)
    out_b = torch.cat((block_states[:, :pos, :], mb, block_states[:, pos:, :]), dim=1)
    return out_h, out_b


def expand_loop_attention_mask(
    attn_mask_2d: Tensor,
    *,
    insert_pos: int,
    n_modal: int,
) -> Tensor:
    """Expand a 2D attention mask `(B, T)` by `n_modal` active positions at `insert_pos`."""
    if attn_mask_2d.ndim != 2:
        raise ValueError(f"Expected 2D attention mask (B, T), got {tuple(attn_mask_2d.shape)}")
    pos = int(insert_pos)
    k = int(n_modal)
    seq_len = int(attn_mask_2d.shape[1])
    if pos < 0 or pos > seq_len:
        raise ValueError(f"insert_pos={pos} out of bounds for mask length {seq_len}")
    if k < 0:
        raise ValueError(f"n_modal must be >= 0, got {k}")
    if k == 0:
        return attn_mask_2d
    ones = torch.ones((int(attn_mask_2d.shape[0]), k), dtype=attn_mask_2d.dtype, device=attn_mask_2d.device)
    return torch.cat((attn_mask_2d[:, :pos], ones, attn_mask_2d[:, pos:]), dim=1)
