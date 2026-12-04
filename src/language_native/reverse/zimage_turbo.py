"""Route 1 Direct-Layer zero-decoding inverse transport into frozen Z-Image-Turbo."""

from __future__ import annotations

import torch
from torch import Tensor

from language_native.bridge.text_bridge import LinearBridge


def transport_to_diffusion_conditioning(
    source_tokens: Tensor,
    bridge: LinearBridge,
    *,
    target_norm: float | None = None,
) -> Tensor:
    """Map encoder or unseen-LLM hidden states directly into frozen diffusion text-encoder space."""
    if source_tokens.ndim != 3:
        raise ValueError(f"Expected 3D source_tokens (B, L, D), got {tuple(source_tokens.shape)}")
    cond = bridge(source_tokens.to(dtype=torch.float32))
    if target_norm is not None and float(target_norm) > 0.0:
        norms = torch.linalg.vector_norm(cond, dim=-1, keepdim=True).clamp_min(1e-8)
        cond = cond * (float(target_norm) / norms)
    return cond
