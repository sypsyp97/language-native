"""Strict 2D square-grid pooling and multi-slot interleaved splicing for multi-image inputs."""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor
import torch.nn.functional as F


def pool_item_image_tokens_interleaved(
    images: Sequence[Tensor],
    *,
    target_tokens_per_image: int,
) -> list[Tensor]:
    """Pool each `(N_i, D)` image token map via strict 2D square-grid pooling (no 1D fallback)."""
    k = int(target_tokens_per_image)
    g_out = math.isqrt(k)
    if k < 1 or g_out * g_out != k:
        raise ValueError(f"target_tokens_per_image={k} must be a positive perfect square")
    if not images:
        raise ValueError("images must be non-empty")

    pooled_list: list[Tensor] = []
    for idx, img_toks in enumerate(images):
        if img_toks.ndim != 2:
            raise ValueError(f"images[{idx}] must be 2D (N, D), got {tuple(img_toks.shape)}")
        n_tok, dim = int(img_toks.shape[0]), int(img_toks.shape[1])
        g_in = math.isqrt(n_tok)
        if n_tok < 1 or g_in * g_in != n_tok:
            raise ValueError(f"images[{idx}] token count {n_tok} is not a perfect square (no 1D fallback)")
        if g_in == g_out:
            pooled_list.append(img_toks)
            continue
        grid = img_toks.float().transpose(0, 1).reshape(1, dim, g_in, g_in)
        out = F.adaptive_avg_pool2d(grid, (g_out, g_out)).reshape(dim, k).transpose(0, 1)
        pooled_list.append(out.to(dtype=img_toks.dtype))
    return pooled_list


def splice_multi_slot_tokens(
    hidden: Tensor,
    slot_tokens: Sequence[Tensor],
    insert_positions: Sequence[int],
) -> tuple[Tensor, list[tuple[int, int]]]:
    """Splice multiple `(1, M_i, D)` modal slots into `hidden` `(1, T, D)` at ascending positions."""
    if hidden.ndim != 3 or int(hidden.shape[0]) != 1:
        raise ValueError(f"Expected hidden shape (1, T, D), got {tuple(hidden.shape)}")
    if len(slot_tokens) != len(insert_positions):
        raise ValueError(
            f"slot_tokens length ({len(slot_tokens)}) != insert_positions length ({len(insert_positions)})"
        )
    seq_len = int(hidden.shape[1])
    positions = [int(p) for p in insert_positions]
    if any(p < 0 or p > seq_len for p in positions):
        raise ValueError(f"insert_positions {positions} out of bounds for seq_len={seq_len}")
    if any(positions[i] > positions[i + 1] for i in range(len(positions) - 1)):
        raise ValueError(f"insert_positions must be non-decreasing, got {positions}")

    pieces: list[Tensor] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    out_cursor = 0
    for slot, pos in zip(slot_tokens, positions):
        if slot.ndim != 3 or int(slot.shape[0]) != 1 or int(slot.shape[2]) != int(hidden.shape[2]):
            raise ValueError(f"Expected slot shape (1, M, {int(hidden.shape[2])}), got {tuple(slot.shape)}")
        if pos > cursor:
            seg = hidden[:, cursor:pos, :]
            pieces.append(seg)
            out_cursor += int(seg.shape[1])
            cursor = pos
        st = slot.to(device=hidden.device, dtype=hidden.dtype)
        m_len = int(st.shape[1])
        pieces.append(st)
        spans.append((out_cursor, out_cursor + m_len))
        out_cursor += m_len
    if cursor < seq_len:
        pieces.append(hidden[:, cursor:, :])
    return torch.cat(pieces, dim=1), spans


def strip_multi_slot_tokens(hidden: Tensor, slot_spans: Sequence[tuple[int, int]]) -> Tensor:
    """Remove spliced modal spans from `hidden` `(1, T_spliced, D)` to recover original text positions."""
    if hidden.ndim != 3 or int(hidden.shape[0]) != 1:
        raise ValueError(f"Expected hidden shape (1, T, D), got {tuple(hidden.shape)}")
    seq_len = int(hidden.shape[1])
    keep: list[Tensor] = []
    cursor = 0
    for start, end in slot_spans:
        s, e = int(start), int(end)
        if s < cursor or e < s or e > seq_len:
            raise ValueError(f"Invalid slot span ({s}, {e}) for cursor={cursor}, seq_len={seq_len}")
        if s > cursor:
            keep.append(hidden[:, cursor:s, :])
        cursor = e
    if cursor < seq_len:
        keep.append(hidden[:, cursor:, :])
    if not keep:
        return hidden[:, :0, :]
    return torch.cat(keep, dim=1)
