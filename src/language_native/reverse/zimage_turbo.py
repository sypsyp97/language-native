"""Direct and text-encoder reverse transport into frozen Z-Image-Turbo (1024px)."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import Tensor, nn

from language_native.bridge.text_bridge import LinearBridge

__all__ = [
    "ZIMAGE_DEFAULT_DIRECT_LAYER",
    "ZIMAGE_DEFAULT_SPLICE_LAYER",
    "ZIMAGE_MAX_SEQ_LEN",
    "forward_zimage_text_encoder_from_layer",
    "transport_to_diffusion_conditioning",
    "transport_zimage_route2_splice",
]

ZIMAGE_DEFAULT_DIRECT_LAYER: int = 35
ZIMAGE_DEFAULT_SPLICE_LAYER: int = 12
ZIMAGE_MAX_SEQ_LEN: int = 512


def transport_to_diffusion_conditioning(
    source_tokens: Tensor,
    bridge: LinearBridge,
    *,
    target_norm: float | None = None,
) -> Tensor:
    """Direct DiT conditioning (Route 1, layer 35) mapping source tokens into Z-Image-Turbo space."""
    if source_tokens.ndim != 3:
        raise ValueError(f"Expected 3D source_tokens (B, L, D), got {tuple(source_tokens.shape)}")
    cond = bridge(source_tokens.to(dtype=torch.float32))
    if target_norm is not None and float(target_norm) > 0.0:
        norms = torch.linalg.vector_norm(cond, dim=-1, keepdim=True).clamp_min(1e-8)
        cond = cond * (float(target_norm) / norms)
    return cond


def _unwrap_backbone(text_encoder: nn.Module) -> nn.Module:
    if hasattr(text_encoder, "model") and hasattr(text_encoder.model, "layers"):
        return text_encoder.model
    return text_encoder


def _build_causal_padding_mask(attention_mask: Tensor, dtype: torch.dtype) -> Tensor:
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    allowed = causal.unsqueeze(0) & attention_mask.bool().unsqueeze(1)
    fmin = torch.finfo(dtype).min
    return torch.where(
        allowed,
        torch.zeros((bsz, seq_len, seq_len), dtype=dtype, device=device),
        torch.full((bsz, seq_len, seq_len), fmin, dtype=dtype, device=device),
    ).unsqueeze(1)


@torch.inference_mode()
def forward_zimage_text_encoder_from_layer(
    text_encoder: nn.Module,
    hidden_states: Tensor,
    attention_mask: Tensor,
    *,
    start_layer: int = ZIMAGE_DEFAULT_SPLICE_LAYER,
    stop_layer: int | None = None,
) -> Tensor:
    """Propagate spliced hidden states at ``start_layer`` through frozen layers ``[start_layer..stop_layer-1]``.

    Default ``stop_layer=None`` stops at ``len(layers) - 1`` (the penultimate hidden state, layer 35
    in 36-layer Qwen3-4B, which Z-Image-Turbo consumes as DiT conditioning).
    """
    backbone = _unwrap_backbone(text_encoder)
    if not hasattr(backbone, "layers"):
        raise ValueError(f"text_encoder {type(text_encoder).__name__} has no .layers attribute")
    layers = backbone.layers
    n_layers = len(layers)
    s_layer = int(start_layer)
    e_layer = (n_layers - 1) if stop_layer is None else int(stop_layer)
    if s_layer < 0 or e_layer <= s_layer or e_layer > n_layers:
        raise ValueError(f"Invalid layer range [{s_layer}, {e_layer}) for n_layers={n_layers}")
    if hidden_states.ndim != 3:
        raise ValueError(f"Expected 3D hidden_states (B, L, D), got {tuple(hidden_states.shape)}")
    if attention_mask.ndim != 2 or tuple(attention_mask.shape) != tuple(hidden_states.shape[:2]):
        raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} != {tuple(hidden_states.shape[:2])}")

    bsz, seq_len, _ = hidden_states.shape
    device = hidden_states.device
    am = attention_mask.to(device=device)
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    mask_4d = _build_causal_padding_mask(am, dtype=hidden_states.dtype)
    rotary = getattr(backbone, "rotary_emb", None)
    pos_emb = rotary(hidden_states, position_ids) if rotary is not None else None

    h = hidden_states.clone()
    for layer in layers[s_layer:e_layer]:
        params = inspect.signature(layer.forward).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if "attention_mask" in params or has_var_kw:
            kwargs["attention_mask"] = mask_4d
        if "position_ids" in params or has_var_kw:
            kwargs["position_ids"] = position_ids
        if "use_cache" in params or has_var_kw:
            kwargs["use_cache"] = False
        if pos_emb is not None and ("position_embeddings" in params or has_var_kw):
            kwargs["position_embeddings"] = pos_emb
        out = layer(h, **kwargs)
        h = out[0] if isinstance(out, tuple) else out
    return h


@torch.inference_mode()
def transport_zimage_route2_splice(
    source_tokens: Tensor,
    bridge: LinearBridge,
    text_encoder: nn.Module,
    *,
    splice_layer: int = ZIMAGE_DEFAULT_SPLICE_LAYER,
    stop_layer: int | None = None,
    prefix_states: Tensor | None = None,
    suffix_states: Tensor | None = None,
    max_seq_len: int = ZIMAGE_MAX_SEQ_LEN,
    target_norm: float | None = None,
) -> Tensor:
    """Text-encoder route (Route 2, layer 12) for Z-Image-Turbo (Appendix G, Table S23).

    Projects ``source_tokens`` through ``bridge`` into layer ``splice_layer`` of the frozen
    text encoder, optionally wraps with template ``prefix_states``/``suffix_states``, and
    propagates upper layers through ``stop_layer`` (default penultimate layer 35).
    """
    mapped = transport_to_diffusion_conditioning(source_tokens, bridge, target_norm=target_norm)
    bsz, _, dim = mapped.shape

    parts: list[Tensor] = []
    n_pfx = 0
    if prefix_states is not None:
        pfx = prefix_states.to(device=mapped.device, dtype=mapped.dtype)
        if pfx.ndim == 2:
            pfx = pfx.unsqueeze(0).expand(bsz, -1, -1)
        if pfx.ndim != 3 or pfx.shape[0] != bsz or pfx.shape[-1] != dim:
            raise ValueError(f"prefix_states shape {tuple(prefix_states.shape)} incompatible with {tuple(mapped.shape)}")
        parts.append(pfx)
        n_pfx = int(pfx.shape[1])

    sfx_3d: Tensor | None = None
    n_sfx = 0
    if suffix_states is not None:
        sfx = suffix_states.to(device=mapped.device, dtype=mapped.dtype)
        if sfx.ndim == 2:
            sfx = sfx.unsqueeze(0).expand(bsz, -1, -1)
        if sfx.ndim != 3 or sfx.shape[0] != bsz or sfx.shape[-1] != dim:
            raise ValueError(f"suffix_states shape {tuple(suffix_states.shape)} incompatible with {tuple(mapped.shape)}")
        sfx_3d = sfx
        n_sfx = int(sfx_3d.shape[1])

    budget = int(max_seq_len) - n_pfx - n_sfx
    if budget < 0:
        raise ValueError(f"max_seq_len={max_seq_len} smaller than bookend length {n_pfx + n_sfx}")
    parts.append(mapped[:, :budget, :])
    if sfx_3d is not None:
        parts.append(sfx_3d)
    spliced = torch.cat(parts, dim=1)

    param0 = next(text_encoder.parameters(), None)
    enc_dev = spliced.device if param0 is None else param0.device
    enc_dtype = spliced.dtype if param0 is None else param0.dtype
    attn_mask = torch.ones((bsz, int(spliced.shape[1])), dtype=torch.long, device=enc_dev)
    out = forward_zimage_text_encoder_from_layer(
        text_encoder,
        spliced.to(device=enc_dev, dtype=enc_dtype),
        attn_mask,
        start_layer=splice_layer,
        stop_layer=stop_layer,
    )
    return out.to(device=source_tokens.device, dtype=source_tokens.dtype)
