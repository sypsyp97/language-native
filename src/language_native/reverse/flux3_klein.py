"""Zero-decoding reverse synthesis helpers for Black Forest Labs FLUX.3 Image Klein."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
import math
from typing import Any

import torch
from torch import Tensor, nn

from language_native.bridge.text_bridge import LinearBridge

__all__ = [
    "FLUX3_MAX_SEQ_LEN",
    "FLUX3_OUT_LAYERS",
    "FLUX3_PAD_MULTIPLE",
    "FLUX3_ROUTES",
    "FLUX3_SPLICE_LAYERS",
    "build_flux3_position_ids",
    "compute_flux3_padded_len",
    "forward_flux3_text_encoder_from_layer",
    "recommended_flux3_route",
    "stack_flux3_layer_hidden_states",
    "transport_flux3_route1_direct",
    "transport_flux3_route2_splice",
    "verify_flux3_splice_parity",
]

FLUX3_OUT_LAYERS: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 28, 32)
FLUX3_PAD_MULTIPLE: int = 80
FLUX3_MAX_SEQ_LEN: int = 8192
FLUX3_ROUTES: tuple[str, ...] = ("r1_direct", "r2_splice")
FLUX3_SPLICE_LAYERS: tuple[int, ...] = (4, 12)

_SENSORY_MODALITIES: frozenset[str] = frozenset({"image", "vision", "audio", "video", "fmri", "timeseries"})
_TEXT_MODALITIES: frozenset[str] = frozenset({"text", "llm"})


def recommended_flux3_route(source_modality: str) -> str:
    """Return the mechanistically optimal FLUX.3 route for a source modality.

    Continuous cross-modal sensory tokens (vision, audio, video, 7T fMRI) use Route 1
    direct 8-layer conditioning projection (``r1_direct``), bypassing the lexical text
    encoder. Unseen text-LLM hidden states use Route 2 shallow/mid-depth text-encoder
    splicing (``r2_splice``).
    """
    key = str(source_modality).strip().lower()
    if key in _SENSORY_MODALITIES:
        return "r1_direct"
    if key in _TEXT_MODALITIES:
        return "r2_splice"
    raise ValueError(
        f"Unsupported source_modality={source_modality!r}; expected one of "
        f"{sorted(_SENSORY_MODALITIES | _TEXT_MODALITIES)}"
    )


def compute_flux3_padded_len(
    real_len: int,
    *,
    pad_multiple: int = FLUX3_PAD_MULTIPLE,
    max_seq_len: int = FLUX3_MAX_SEQ_LEN,
) -> int:
    """Round real_len up to a multiple of pad_multiple (80), capped at max_seq_len."""
    rlen = int(real_len)
    pmul = int(pad_multiple)
    mlen = int(max_seq_len)
    if rlen < 1:
        raise ValueError(f"real_len must be >= 1, got {real_len}")
    if pmul < 1:
        raise ValueError(f"pad_multiple must be >= 1, got {pad_multiple}")
    if mlen < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    return min(int(math.ceil(rlen / pmul)) * pmul, mlen)


def build_flux3_position_ids(attention_mask: Tensor) -> Tensor:
    """Build 2D FLUX.3 position_ids: 0..L-1 on active tokens and 1 on right-padded slots."""
    if attention_mask.ndim != 2:
        raise ValueError(f"attention_mask must be 2D (B, L), got {tuple(attention_mask.shape)}")
    bsz, seq_len = attention_mask.shape
    pos = torch.arange(seq_len, device=attention_mask.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    return pos.masked_fill(attention_mask == 0, 1)


def stack_flux3_layer_hidden_states(
    layer_states: Mapping[int, Tensor] | Sequence[Tensor],
    *,
    out_layers: Sequence[int] = FLUX3_OUT_LAYERS,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Stack FLUX.3 conditioning layers into ``(..., seq_len, len(out_layers) * hidden_dim)``."""
    if not out_layers:
        raise ValueError("out_layers must be non-empty")
    picked: list[Tensor] = []
    for k in out_layers:
        ik = int(k)
        if isinstance(layer_states, Mapping):
            if ik not in layer_states:
                raise KeyError(f"Missing layer {ik} in layer_states (have {sorted(layer_states.keys())})")
            picked.append(layer_states[ik])
        else:
            picked.append(layer_states[ik])

    ndim0 = picked[0].ndim
    if ndim0 not in (2, 3):
        raise ValueError(f"Expected 2D (L, D) or 3D (B, L, D) hidden states, got {tuple(picked[0].shape)}")
    ref_shape = tuple(picked[0].shape)
    for k, t in zip(out_layers, picked):
        if tuple(t.shape) != ref_shape:
            raise ValueError(f"Layer {k} shape {tuple(t.shape)} != expected {ref_shape}")

    tensors_3d = [t.unsqueeze(0) for t in picked] if ndim0 == 2 else picked
    stacked = torch.stack(tensors_3d, dim=1).to(dtype=dtype)
    bsz, n_layers, seq_len, hidden_dim = stacked.shape
    out = stacked.permute(0, 2, 1, 3).reshape(bsz, seq_len, n_layers * hidden_dim).contiguous()
    return out.squeeze(0) if ndim0 == 2 else out


def _apply_norm_and_pad_batch(
    tokens: Tensor,
    *,
    prefix: Tensor | None,
    suffix: Tensor | None,
    pad_vec: Tensor | None,
    pad_multiple: int,
    max_seq_len: int,
    target_norm: float | None,
) -> tuple[Tensor, Tensor]:
    """Optionally scale norms, wrap with bookends, and right-pad to a multiple of pad_multiple."""
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D tokens (B, L, D), got {tuple(tokens.shape)}")
    bsz, seq_len, dim = tokens.shape
    work = tokens
    if target_norm is not None and float(target_norm) > 0.0:
        norms = torch.linalg.vector_norm(work, dim=-1, keepdim=True).clamp_min(1e-8)
        work = work * (float(target_norm) / norms)

    parts: list[Tensor] = []
    if prefix is not None:
        pfx = prefix.to(device=work.device, dtype=work.dtype)
        if pfx.ndim == 2:
            pfx = pfx.unsqueeze(0).expand(bsz, -1, -1)
        if pfx.ndim != 3 or pfx.shape[0] != bsz or pfx.shape[-1] != dim:
            raise ValueError(f"prefix shape {tuple(prefix.shape)} incompatible with tokens {tuple(work.shape)}")
        parts.append(pfx)

    n_pfx = int(parts[0].shape[1]) if parts else 0
    n_sfx = 0
    sfx_3d: Tensor | None = None
    if suffix is not None:
        sfx = suffix.to(device=work.device, dtype=work.dtype)
        if sfx.ndim == 2:
            sfx = sfx.unsqueeze(0).expand(bsz, -1, -1)
        if sfx.ndim != 3 or sfx.shape[0] != bsz or sfx.shape[-1] != dim:
            raise ValueError(f"suffix shape {tuple(suffix.shape)} incompatible with tokens {tuple(work.shape)}")
        sfx_3d = sfx
        n_sfx = int(sfx_3d.shape[1])

    budget = int(max_seq_len) - n_pfx - n_sfx
    if budget < 0:
        raise ValueError(f"max_seq_len={max_seq_len} smaller than bookend length {n_pfx + n_sfx}")
    parts.append(work[:, :budget, :])
    if sfx_3d is not None:
        parts.append(sfx_3d)

    real_seq = torch.cat(parts, dim=1)
    real_len = int(real_seq.shape[1])
    padded_len = compute_flux3_padded_len(real_len, pad_multiple=pad_multiple, max_seq_len=max_seq_len)
    n_pad = padded_len - real_len
    attn_mask = torch.zeros((bsz, padded_len), dtype=torch.long, device=work.device)
    attn_mask[:, :real_len] = 1

    if n_pad > 0:
        if pad_vec is not None:
            pv = pad_vec.to(device=work.device, dtype=work.dtype)
            if pv.ndim == 2 and pv.shape[0] == 1:
                pv = pv.squeeze(0)
            if pv.ndim != 1 or int(pv.shape[0]) != dim:
                raise ValueError(f"pad_vec must have shape ({dim},), got {tuple(pad_vec.shape)}")
            pad_tail = pv.view(1, 1, dim).expand(bsz, n_pad, dim)
        else:
            pad_tail = torch.zeros((bsz, n_pad, dim), dtype=work.dtype, device=work.device)
        full = torch.cat([real_seq, pad_tail], dim=1)
    else:
        full = real_seq
    return full.contiguous(), attn_mask


def transport_flux3_route1_direct(
    source_tokens: Tensor,
    bridges: LinearBridge | Mapping[int, LinearBridge],
    *,
    out_layers: Sequence[int] = FLUX3_OUT_LAYERS,
    prefix_states: Mapping[int, Tensor] | None = None,
    suffix_states: Mapping[int, Tensor] | None = None,
    pad_states: Mapping[int, Tensor] | None = None,
    pad_multiple: int = FLUX3_PAD_MULTIPLE,
    max_seq_len: int = FLUX3_MAX_SEQ_LEN,
    target_norm: float | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Route 1 (R1-8L): direct terminal 8-layer DiT conditioning projection (no text-encoder pass).

    Recommended for continuous cross-modal sensory tokens (vision, audio, video, 7T fMRI).
    Returns a 3D conditioning tensor of shape ``(B, padded_len, len(out_layers) * D_cond)``.
    """
    if source_tokens.ndim != 3:
        raise ValueError(f"Expected 3D source_tokens (B, L, D), got {tuple(source_tokens.shape)}")
    if not out_layers:
        raise ValueError("out_layers must be non-empty")

    src32 = source_tokens.to(dtype=torch.float32)
    per_layer: dict[int, Tensor] = {}
    for k in out_layers:
        ik = int(k)
        if isinstance(bridges, Mapping):
            if ik not in bridges:
                raise KeyError(f"Missing bridge for FLUX.3 layer {ik} (have {sorted(bridges.keys())})")
            mapped = bridges[ik](src32)
        else:
            mapped = bridges(src32)
        padded, _ = _apply_norm_and_pad_batch(
            mapped,
            prefix=None if prefix_states is None else prefix_states.get(ik),
            suffix=None if suffix_states is None else suffix_states.get(ik),
            pad_vec=None if pad_states is None else pad_states.get(ik),
            pad_multiple=pad_multiple,
            max_seq_len=max_seq_len,
            target_norm=target_norm,
        )
        per_layer[ik] = padded

    return stack_flux3_layer_hidden_states(per_layer, out_layers=out_layers, dtype=dtype)


def _unwrap_text_backbone(text_encoder: nn.Module) -> nn.Module:
    if hasattr(text_encoder, "model") and hasattr(text_encoder.model, "language_model"):
        return text_encoder.model.language_model
    if hasattr(text_encoder, "language_model"):
        return text_encoder.language_model
    if hasattr(text_encoder, "model") and hasattr(text_encoder.model, "layers"):
        return text_encoder.model
    return text_encoder


def _build_4d_causal_padding_mask(attention_mask: Tensor, dtype: torch.dtype) -> Tensor:
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    valid_keys = attention_mask.bool().unsqueeze(1)
    allowed = causal.unsqueeze(0) & valid_keys
    fmin = torch.finfo(dtype).min
    return torch.where(
        allowed,
        torch.zeros((bsz, seq_len, seq_len), dtype=dtype, device=device),
        torch.full((bsz, seq_len, seq_len), fmin, dtype=dtype, device=device),
    ).unsqueeze(1)


def _compute_rotary_embeddings(backbone: nn.Module, hidden_states: Tensor, position_ids: Tensor) -> Any:
    rotary = getattr(backbone, "rotary_emb", None)
    if rotary is None:
        return None
    pos_2d = position_ids[0] if position_ids.ndim == 3 else position_ids
    pos_3d = position_ids if position_ids.ndim == 3 else pos_2d.unsqueeze(0).expand(3, -1, -1)
    if hasattr(rotary, "mrope_section"):
        return rotary(hidden_states, pos_3d)
    try:
        return rotary(hidden_states, pos_2d)
    except (RuntimeError, ValueError, IndexError):
        return rotary(hidden_states, pos_3d)


def _invoke_decoder_layer(
    layer: nn.Module,
    hidden: Tensor,
    mask_4d: Tensor,
    pos_2d: Tensor,
    pos_emb: Any,
) -> Tensor:
    sig = inspect.signature(layer.forward)
    params = sig.parameters
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if "attention_mask" in params or has_var_kw:
        kwargs["attention_mask"] = mask_4d
    if "position_ids" in params or has_var_kw:
        kwargs["position_ids"] = pos_2d
    if "use_cache" in params or has_var_kw:
        kwargs["use_cache"] = False
    if pos_emb is not None and ("position_embeddings" in params or has_var_kw):
        kwargs["position_embeddings"] = pos_emb
    out = layer(hidden, **kwargs)
    return out[0] if isinstance(out, tuple) else out


@torch.inference_mode()
def forward_flux3_text_encoder_from_layer(
    text_encoder: nn.Module,
    hidden_states: Tensor,
    attention_mask: Tensor,
    position_ids: Tensor | None = None,
    *,
    start_layer: int,
    out_layers: Sequence[int] = FLUX3_OUT_LAYERS,
) -> dict[int, Tensor]:
    """Propagate spliced hidden states at ``start_layer`` through frozen layers ``[start_layer..max_out-1]``.

    Convention: ``hidden_states[0]`` is the embedding output and ``hidden_states[k]`` for
    ``1 <= k <= n_layers`` is the output of ``layers[k - 1]``.
    """
    backbone = _unwrap_text_backbone(text_encoder)
    if not hasattr(backbone, "layers"):
        raise ValueError(f"text_encoder {type(text_encoder).__name__} has no .layers attribute")
    layers = backbone.layers
    n_layers = len(layers)
    s_layer = int(start_layer)
    wanted = sorted({int(k) for k in out_layers if int(k) >= s_layer})
    if not wanted:
        raise ValueError(f"No requested out_layers >= start_layer={s_layer}: {list(out_layers)}")
    max_out = max(wanted)
    if s_layer < 0 or max_out > n_layers:
        raise ValueError(
            f"Layer range [start_layer={s_layer}, max_out={max_out}] out of bounds for n_layers={n_layers}"
        )

    device = hidden_states.device
    am = attention_mask.to(device=device)
    pos = build_flux3_position_ids(am) if position_ids is None else position_ids.to(device=device, dtype=torch.long)
    pos_2d = pos[0] if pos.ndim == 3 else pos
    h = hidden_states.clone()
    mask_4d = _build_4d_causal_padding_mask(am, dtype=h.dtype)
    pos_emb = _compute_rotary_embeddings(backbone, h, pos)

    captured: dict[int, Tensor] = {}
    if s_layer in wanted:
        captured[s_layer] = h.clone()

    for layer_idx in range(s_layer, max_out):
        h = _invoke_decoder_layer(layers[layer_idx], h, mask_4d, pos_2d, pos_emb)
        out_idx = layer_idx + 1
        if out_idx in wanted:
            captured[out_idx] = h.clone()

    return captured


@torch.inference_mode()
def transport_flux3_route2_splice(
    source_tokens: Tensor,
    bridges: LinearBridge | Mapping[int, LinearBridge],
    text_encoder: nn.Module,
    *,
    splice_layer: int = 4,
    out_layers: Sequence[int] = FLUX3_OUT_LAYERS,
    prefix_states: Mapping[int, Tensor] | None = None,
    suffix_states: Mapping[int, Tensor] | None = None,
    pad_states: Mapping[int, Tensor] | None = None,
    pad_multiple: int = FLUX3_PAD_MULTIPLE,
    max_seq_len: int = FLUX3_MAX_SEQ_LEN,
    target_norm: float | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Route 2 (R2-L4 / R2-L12): splice mapped tokens at ``splice_layer`` and propagate upper layers.

    Recommended for unseen text-LLM states. Any conditioning layers strictly below ``splice_layer``
    (e.g., layers 4 and 8 for ``splice_layer=12``) are projected directly via their per-layer bridges;
    layers ``>= splice_layer`` are produced by propagating through frozen ``text_encoder`` layers.
    """
    if source_tokens.ndim != 3:
        raise ValueError(f"Expected 3D source_tokens (B, L, D), got {tuple(source_tokens.shape)}")
    s_layer = int(splice_layer)
    ordered_layers = [int(k) for k in out_layers]
    if not ordered_layers:
        raise ValueError("out_layers must be non-empty")
    if not any(k >= s_layer for k in ordered_layers):
        raise ValueError(f"splice_layer={s_layer} exceeds all out_layers={ordered_layers}")

    src32 = source_tokens.to(dtype=torch.float32)
    param0 = next(text_encoder.parameters(), None)
    enc_dev = src32.device if param0 is None else param0.device
    enc_dtype = src32.dtype if param0 is None else param0.dtype

    def _map_layer(layer_idx: int) -> Tensor:
        if isinstance(bridges, Mapping):
            if layer_idx not in bridges:
                raise KeyError(f"Missing bridge for layer {layer_idx} (have {sorted(bridges.keys())})")
            return bridges[layer_idx](src32)
        return bridges(src32)

    splice_mapped = _map_layer(s_layer)
    splice_padded, attn_mask = _apply_norm_and_pad_batch(
        splice_mapped,
        prefix=None if prefix_states is None else prefix_states.get(s_layer),
        suffix=None if suffix_states is None else suffix_states.get(s_layer),
        pad_vec=None if pad_states is None else pad_states.get(s_layer),
        pad_multiple=pad_multiple,
        max_seq_len=max_seq_len,
        target_norm=target_norm,
    )

    upper_layers = [k for k in ordered_layers if k >= s_layer]
    propagated = forward_flux3_text_encoder_from_layer(
        text_encoder,
        splice_padded.to(device=enc_dev, dtype=enc_dtype),
        attn_mask.to(device=enc_dev),
        start_layer=s_layer,
        out_layers=upper_layers,
    )

    per_layer: dict[int, Tensor] = {}
    for k in ordered_layers:
        if k < s_layer:
            low_mapped = _map_layer(k)
            low_padded, _ = _apply_norm_and_pad_batch(
                low_mapped,
                prefix=None if prefix_states is None else prefix_states.get(k),
                suffix=None if suffix_states is None else suffix_states.get(k),
                pad_vec=None if pad_states is None else pad_states.get(k),
                pad_multiple=pad_multiple,
                max_seq_len=max_seq_len,
                target_norm=target_norm,
            )
            per_layer[k] = low_padded.to(device=src32.device)
        else:
            per_layer[k] = propagated[k].to(device=src32.device)

    return stack_flux3_layer_hidden_states(per_layer, out_layers=ordered_layers, dtype=dtype)


@torch.inference_mode()
def verify_flux3_splice_parity(
    text_encoder: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor,
    *,
    start_layers: Sequence[int] = FLUX3_SPLICE_LAYERS,
    out_layers: Sequence[int] = FLUX3_OUT_LAYERS,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify exact numerical parity between native forward hidden states and layer-spliced propagation."""
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError(
            f"Expected matching 2D input_ids and attention_mask, got {tuple(input_ids.shape)} and {tuple(attention_mask.shape)}"
        )
    pos_ids = build_flux3_position_ids(attention_mask)
    native_out = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=pos_ids,
        output_hidden_states=True,
        use_cache=False,
    )
    native_hs = native_out.hidden_states
    if native_hs is None or len(native_hs) <= max(out_layers):
        raise RuntimeError(
            f"text_encoder returned {0 if native_hs is None else len(native_hs)} hidden states, need > {max(out_layers)}"
        )

    per_start: dict[str, dict[str, float]] = {}
    max_diff = 0.0
    for s in start_layers:
        s_int = int(s)
        target_layers = [int(k) for k in out_layers if int(k) >= s_int]
        spliced = forward_flux3_text_encoder_from_layer(
            text_encoder,
            native_hs[s_int],
            attention_mask,
            pos_ids,
            start_layer=s_int,
            out_layers=target_layers,
        )
        per_start[str(s_int)] = {}
        for k in target_layers:
            diff = float((spliced[k].float() - native_hs[k].float()).abs().max().item())
            per_start[str(s_int)][str(k)] = diff
            max_diff = max(max_diff, diff)
            if diff > float(atol):
                raise RuntimeError(
                    f"FLUX.3 splice parity failed at start_layer={s_int}, layer={k}: max_abs_diff={diff:.3e} > {atol:.3e}"
                )

    return {
        "passed": True,
        "max_abs_diff": max_diff,
        "tolerance": float(atol),
        "per_start_layer": per_start,
    }
