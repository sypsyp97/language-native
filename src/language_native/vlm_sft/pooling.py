"""Deterministic spatial-temporal token pooling for V-JEPA 2.1 image & video streams."""

from __future__ import annotations

import math
import torch
from torch import Tensor
import torch.nn.functional as F


def pool_vjepa21_tokens(
    tokens: Tensor,
    *,
    is_video: bool,
    video_temporal_patches: int = 8,
    img_grid_out: int = 12,
    vid_grid_out: int = 8,
) -> Tensor:
    """Pool ViT spatial/spatio-temporal patch tokens into 144 (image) or 512 (video) tokens."""
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D tokens (B, N, D), got {tuple(tokens.shape)}")
    bsz, n_tok, dim = tokens.shape
    if not is_video:
        side = int(round(math.sqrt(n_tok)))
        if side * side == n_tok:
            grid = tokens.transpose(1, 2).reshape(bsz, dim, side, side)
            pooled = F.adaptive_avg_pool2d(grid, (int(img_grid_out), int(img_grid_out)))
            return pooled.flatten(2).transpose(1, 2).contiguous()
        target = int(img_grid_out) * int(img_grid_out)
        return F.adaptive_avg_pool1d(tokens.transpose(1, 2), target).transpose(1, 2).contiguous()
    t_p = max(1, int(video_temporal_patches))
    sp = n_tok // t_p
    side = int(round(math.sqrt(sp)))
    if t_p * side * side == n_tok:
        grid = tokens.reshape(bsz, t_p, side, side, dim).permute(0, 4, 1, 2, 3)
        pooled = F.adaptive_avg_pool3d(grid, (t_p, int(vid_grid_out), int(vid_grid_out)))
        return pooled.flatten(2).transpose(1, 2).contiguous()
    target = t_p * int(vid_grid_out) * int(vid_grid_out)
    return F.adaptive_avg_pool1d(tokens.transpose(1, 2), target).transpose(1, 2).contiguous()
