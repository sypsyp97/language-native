"""Qwen4-35B-A3B hybrid Gated DeltaNet / QSA boundary-delimiter and audio-plugin splicing helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn

__all__ = [
    "DEFAULT_AUDIO_PLUGIN_DELIMITER",
    "QWEN4_AUDIO_PLUGIN_SPLIT_LAYER",
    "QWEN4_GDN_SPLIT_LAYER",
    "QWEN4_HC_COUNT",
    "QWEN4_QSA_SPLIT_LAYER",
    "QWEN4_VISION_END_TOKEN",
    "QWEN4_VISION_END_TOKEN_ID",
    "QWEN4_VISION_START_TOKEN",
    "QWEN4_VISION_START_TOKEN_ID",
    "MultiStreamBWProjector",
    "build_qwen4_audio_plugin_inputs",
    "build_qwen4_vdelim_prompt",
    "find_qwen4_audio_plugin_pos",
    "resolve_qwen4_vision_delimiter_ids",
    "splice_qwen4_hc_streams",
    "validate_qwen4_split_layer",
]

QWEN4_GDN_SPLIT_LAYER: int = 6
QWEN4_QSA_SPLIT_LAYER: int = 7
QWEN4_AUDIO_PLUGIN_SPLIT_LAYER: int = 15
QWEN4_HC_COUNT: int = 4
QWEN4_VISION_START_TOKEN_ID: int = 248053
QWEN4_VISION_END_TOKEN_ID: int = 248054
QWEN4_VISION_START_TOKEN: str = "<|vision_start|>"
QWEN4_VISION_END_TOKEN: str = "<|vision_end|>"
DEFAULT_AUDIO_PLUGIN_DELIMITER: str = "\nAudio: "

_FULL_ATTN_LAYER_TYPES: frozenset[str] = frozenset({"full_attention", "indexed_attention"})
_VALID_LAYER_KINDS: frozenset[str] = frozenset({"qsa", "gdn"})
_SENTINEL: str = "<<LN_QWEN4_SPLICE>>"

_DEFAULT_MODALITY_QUESTIONS: dict[str, str] = {
    "image": "Describe this image concisely.",
    "video": "Describe this video concisely.",
}


def _encode_segment(tokenizer: Any, text: str, *, allow_special: bool = True) -> list[int]:
    if not text:
        return []
    if hasattr(tokenizer, "tokenize_segment") and callable(tokenizer.tokenize_segment):
        return [int(x) for x in tokenizer.tokenize_segment(text, allow_special=allow_special)]
    try:
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    except TypeError:
        return [int(x) for x in tokenizer.encode(text)]


class MultiStreamBWProjector(nn.Module):
    """Per-stream closed-form BW projector mapping ``(B, K, D_in)`` -> 4-stream GatedResidual states."""

    def __init__(self, weights: Tensor, biases: Tensor) -> None:
        super().__init__()
        if weights.ndim != 3 or int(weights.shape[0]) < 1:
            raise ValueError(f"Expected weights of shape (hc_count, D_in, D_out), got {tuple(weights.shape)}")
        hc = int(weights.shape[0])
        d_out = int(weights.shape[2])
        if biases.ndim != 2 or tuple(biases.shape) != (hc, d_out):
            raise ValueError(f"Expected biases of shape ({hc}, {d_out}), got {tuple(biases.shape)}")
        self.register_buffer("weights", weights.detach().float().clone())
        self.register_buffer("biases", biases.detach().float().clone())

    @property
    def hc_count(self) -> int:
        return int(self.weights.shape[0])

    @property
    def d_in(self) -> int:
        return int(self.weights.shape[1])

    @property
    def d_out(self) -> int:
        return int(self.weights.shape[2])

    def forward(self, x: Tensor, *, flatten: bool = True) -> Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, K, D_in), got {tuple(x.shape)}")
        if int(x.shape[-1]) != self.d_in:
            raise ValueError(f"Input dim {int(x.shape[-1])} != expected d_in={self.d_in}")
        x_f = x.to(device=self.weights.device, dtype=torch.float32)
        out = torch.einsum("bki,sio->bkso", x_f, self.weights.float()) + self.biases.float().view(
            1, 1, self.hc_count, self.d_out
        )
        if flatten:
            return out.reshape(int(x.shape[0]), int(x.shape[1]), self.hc_count * self.d_out)
        return out


def validate_qwen4_split_layer(
    text_config: Any,
    split_layer: int,
    *,
    expected_kind: str | None = None,
    num_layers: int | None = None,
) -> dict[str, Any]:
    """Validate that ``split_layer`` is above PLE layers and matches QSA or GDN layer kind."""
    if isinstance(split_layer, bool) or not isinstance(split_layer, int):
        raise ValueError(f"split_layer must be an int, got {split_layer!r}")
    eff_split = int(split_layer)

    exp_k: str | None = None
    if expected_kind is not None:
        exp_k = str(expected_kind).strip().lower()
        if exp_k not in _VALID_LAYER_KINDS:
            raise ValueError(f"expected_kind must be one of {sorted(_VALID_LAYER_KINDS)}, got {expected_kind!r}")

    layer_types_raw = getattr(text_config, "layer_types", None)
    layer_types = [str(x) for x in layer_types_raw] if layer_types_raw else []
    n_layers = (
        int(num_layers)
        if num_layers is not None
        else int(getattr(text_config, "num_hidden_layers", len(layer_types)))
    )
    if n_layers <= 1:
        raise ValueError(f"Invalid num_layers={n_layers} in text_config")
    if not (1 <= eff_split < n_layers):
        raise ValueError(f"split_layer={eff_split} must be in [1, {n_layers - 1}]")

    ple_ids = [int(pid) for pid in (getattr(text_config, "ple_layer_ids", ()) or ())]
    if any(eff_split <= pid for pid in ple_ids):
        raise ValueError(f"split_layer={eff_split} must be strictly greater than ple_layer_ids={ple_ids}")

    if layer_types:
        if len(layer_types) < n_layers:
            raise ValueError(f"layer_types length {len(layer_types)} < num_layers={n_layers}")
        target_type = layer_types[eff_split]
        if target_type in _FULL_ATTN_LAYER_TYPES:
            actual_kind = "qsa"
        elif target_type == "linear_attention":
            actual_kind = "gdn"
        else:
            raise ValueError(f"split_layer={eff_split} has unsupported layer_type={target_type!r}")
        if exp_k is not None and actual_kind != exp_k:
            raise ValueError(f"split_layer={eff_split} has kind={actual_kind!r} ({target_type!r}), expected {exp_k!r}")
        lower_full = sum(1 for i in range(0, eff_split) if layer_types[i] in _FULL_ATTN_LAYER_TYPES)
        upper_full = sum(1 for i in range(eff_split, n_layers) if layer_types[i] in _FULL_ATTN_LAYER_TYPES)
        if lower_full < 1:
            raise ValueError(f"split_layer={eff_split} requires at least one full/indexed attention layer below")
        if upper_full < 1:
            raise ValueError(f"split_layer={eff_split} requires at least one full/indexed attention layer at/above")
    else:
        if exp_k == "gdn":
            raise ValueError(f"split_layer={eff_split} expects gdn but text_config has no layer_types")
        target_type = "full_attention"
        actual_kind = "qsa"
        lower_full = eff_split
        upper_full = n_layers - eff_split

    return {
        "split_layer": eff_split,
        "num_layers": n_layers,
        "depth_frac": round(float(eff_split) / float(n_layers), 6),
        "layer_type": target_type,
        "layer_kind": actual_kind,
        "ple_layer_ids": ple_ids,
        "lower_full_attn_count": int(lower_full),
        "upper_full_attn_count": int(upper_full),
    }


def _resolve_special_id(
    tokenizer: Any,
    token_str: str,
    *,
    model: nn.Module | None,
    config_attr: str,
    expected_id: int | None,
) -> int:
    unk_id = getattr(tokenizer, "unk_token_id", None)
    resolved: int | None = None

    if hasattr(tokenizer, "convert_tokens_to_ids") and callable(tokenizer.convert_tokens_to_ids):
        raw_tid = tokenizer.convert_tokens_to_ids(token_str)
        if isinstance(raw_tid, int) and not isinstance(raw_tid, bool) and raw_tid >= 0:
            if unk_id is None or int(raw_tid) != int(unk_id):
                resolved = int(raw_tid)

    if resolved is None:
        enc = _encode_segment(tokenizer, token_str, allow_special=True)
        if len(enc) == 1 and int(enc[0]) >= 0 and (unk_id is None or int(enc[0]) != int(unk_id)):
            resolved = int(enc[0])

    cfg_id: int | None = None
    if model is not None:
        for obj in (getattr(model, "config", None), getattr(getattr(model, "config", None), "text_config", None)):
            val = getattr(obj, config_attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                cfg_id = int(val)
                break

    if resolved is None:
        if cfg_id is not None:
            resolved = cfg_id
        elif expected_id is not None:
            resolved = int(expected_id)
        else:
            raise ValueError(f"Could not resolve special token ID for {token_str!r}")

    if cfg_id is not None and resolved != cfg_id:
        raise ValueError(f"Resolved {token_str!r} ID {resolved} disagrees with config.{config_attr}={cfg_id}")
    if expected_id is not None and resolved != int(expected_id):
        raise ValueError(f"Resolved {token_str!r} ID {resolved} != expected {int(expected_id)}")
    return int(resolved)


def resolve_qwen4_vision_delimiter_ids(
    tokenizer: Any,
    *,
    model: nn.Module | None = None,
    expected_start_id: int | None = QWEN4_VISION_START_TOKEN_ID,
    expected_end_id: int | None = QWEN4_VISION_END_TOKEN_ID,
) -> tuple[int, int]:
    """Resolve and verify native ``<|vision_start|>`` and ``<|vision_end|>`` delimiter token IDs."""
    start_id = _resolve_special_id(
        tokenizer,
        QWEN4_VISION_START_TOKEN,
        model=model,
        config_attr="vision_start_token_id",
        expected_id=expected_start_id,
    )
    end_id = _resolve_special_id(
        tokenizer,
        QWEN4_VISION_END_TOKEN,
        model=model,
        config_attr="vision_end_token_id",
        expected_id=expected_end_id,
    )
    if start_id == end_id:
        raise ValueError(f"vision_start_id and vision_end_id must differ, both resolved to {start_id}")
    return start_id, end_id


def build_qwen4_vdelim_prompt(
    tokenizer: Any,
    *,
    modality: str = "image",
    question: str | None = None,
    assistant_prefill: str = "",
    model: nn.Module | None = None,
    expected_start_id: int | None = QWEN4_VISION_START_TOKEN_ID,
    expected_end_id: int | None = QWEN4_VISION_END_TOKEN_ID,
) -> tuple[list[int], int, dict[str, Any]]:
    """Build non-thinking Qwen4 prompt with native ``<|vision_start|> / <|vision_end|>`` delimiters.

    Returns ``(prompt_ids, insert_pos, meta)`` guaranteeing
    ``prompt_ids[insert_pos - 1] == vision_start_id`` and ``prompt_ids[insert_pos] == vision_end_id``.
    """
    mod_key = str(modality).strip().lower()
    if mod_key not in ("image", "video"):
        raise ValueError(f"vdelim supports modality='image' or 'video', got {modality!r}")
    q_text = _DEFAULT_MODALITY_QUESTIONS[mod_key] if question is None else str(question)
    prefill = str(assistant_prefill)

    vs_id, ve_id = resolve_qwen4_vision_delimiter_ids(
        tokenizer,
        model=model,
        expected_start_id=expected_start_id,
        expected_end_id=expected_end_id,
    )
    user_msg = f"{_SENTINEL}\nQuestion: {q_text}"

    rendered: str | None = None
    if hasattr(tokenizer, "apply_chat_template") and callable(tokenizer.apply_chat_template):
        for extra_kw in (
            {"enable_thinking": False, "reasoning_effort": "off"},
            {"enable_thinking": False},
            {},
        ):
            try:
                rendered = str(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": user_msg}],
                        tokenize=False,
                        add_generation_prompt=True,
                        **extra_kw,
                    )
                )
                break
            except TypeError:
                continue

    if rendered is None or _SENTINEL not in rendered:
        rendered = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    rendered_with_prefill = rendered + prefill
    if rendered_with_prefill.rfind("<think>") > rendered_with_prefill.rfind("</think>"):
        raise ValueError("Rendered Qwen4 prompt contains an unclosed <think> tag")

    before_str, after_str = rendered.split(_SENTINEL, 1)
    prefix_ids = _encode_segment(tokenizer, before_str, allow_special=True)
    suffix_ids = _encode_segment(tokenizer, after_str + prefill, allow_special=True)
    if not prefix_ids or not suffix_ids:
        raise ValueError(f"Empty encoded prompt side: len(prefix)={len(prefix_ids)}, len(suffix)={len(suffix_ids)}")

    prompt_ids = prefix_ids + [vs_id, ve_id] + suffix_ids
    insert_pos = len(prefix_ids) + 1
    if prompt_ids[insert_pos - 1] != vs_id or prompt_ids[insert_pos] != ve_id:
        raise AssertionError("vdelim placement invariant violated")

    return prompt_ids, insert_pos, {
        "modality": mod_key,
        "delimiter_mode": "vdelim",
        "vision_start_id": vs_id,
        "vision_end_id": ve_id,
    }


def find_qwen4_audio_plugin_pos(
    input_ids_1d: Tensor | Sequence[int],
    tokenizer: Any,
    *,
    has_video: bool,
    vision_end_token_id: int = QWEN4_VISION_END_TOKEN_ID,
) -> int:
    """Locate the exact insertion index for zero-pair audio-plugin tokens (at L15 QSA)."""
    ids = [int(x) for x in (input_ids_1d.tolist() if isinstance(input_ids_1d, Tensor) else input_ids_1d)]
    if not ids:
        raise ValueError("input_ids_1d must be non-empty")
    if has_video:
        ve_id = int(vision_end_token_id)
        matches = [i for i, tid in enumerate(ids) if tid == ve_id]
        if not matches:
            raise ValueError(f"No vision_end_token_id ({ve_id}) found in video prompt input_ids")
        return int(matches[-1]) + 1
    marker_ids = _encode_segment(tokenizer, "<|im_start|>user\n", allow_special=True)
    if marker_ids:
        m_len = len(marker_ids)
        for i in range(0, len(ids) - m_len + 1):
            if ids[i : i + m_len] == marker_ids:
                return i + m_len
    return min(2, len(ids))


def build_qwen4_audio_plugin_inputs(
    input_ids: Tensor,
    attention_mask: Tensor,
    *,
    tokenizer: Any,
    has_video: bool,
    mm_token_type_ids: Tensor | None = None,
    audio_delimiter: str = DEFAULT_AUDIO_PLUGIN_DELIMITER,
    audio_suffix: str = "",
    vision_end_token_id: int = QWEN4_VISION_END_TOKEN_ID,
) -> tuple[dict[str, Tensor], int]:
    """Insert explicit audio-plugin delimiter tokens alongside native vision/video inputs.

    Places ``audio_delimiter`` immediately before the audio splice index and optional
    ``audio_suffix`` (default ``""``) immediately after it.
    """
    if input_ids.ndim != 2 or int(input_ids.shape[0]) != 1:
        raise ValueError(f"Expected input_ids shape (1, S), got {tuple(input_ids.shape)}")
    if attention_mask.shape != input_ids.shape:
        raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} != {tuple(input_ids.shape)}")

    ins = find_qwen4_audio_plugin_pos(
        input_ids[0], tokenizer, has_video=has_video, vision_end_token_id=vision_end_token_id
    )
    eff_delim = str(audio_delimiter) if has_video else str(audio_delimiter).lstrip("\n")
    eff_suffix = str(audio_suffix)
    out: dict[str, Tensor] = {"input_ids": input_ids, "attention_mask": attention_mask}
    if mm_token_type_ids is not None:
        out["mm_token_type_ids"] = mm_token_type_ids

    delim_ids = _encode_segment(tokenizer, eff_delim, allow_special=False) if eff_delim else []
    if eff_delim and not delim_ids:
        raise ValueError(f"Non-empty audio_delimiter {eff_delim!r} encoded to zero tokens")
    suffix_ids = _encode_segment(tokenizer, eff_suffix, allow_special=False) if eff_suffix else []

    inserted = delim_ids + suffix_ids
    if not inserted:
        return out, ins

    ins_t = torch.tensor([inserted], dtype=input_ids.dtype, device=input_ids.device)
    out["input_ids"] = torch.cat((input_ids[:, :ins], ins_t, input_ids[:, ins:]), dim=1)
    ones = torch.ones((1, len(inserted)), dtype=attention_mask.dtype, device=attention_mask.device)
    out["attention_mask"] = torch.cat((attention_mask[:, :ins], ones, attention_mask[:, ins:]), dim=1)
    if mm_token_type_ids is not None:
        zeros = torch.zeros((1, len(inserted)), dtype=mm_token_type_ids.dtype, device=mm_token_type_ids.device)
        out["mm_token_type_ids"] = torch.cat((mm_token_type_ids[:, :ins], zeros, mm_token_type_ids[:, ins:]), dim=1)
    return out, ins + len(delim_ids)


def splice_qwen4_hc_streams(
    hidden_streams: Tensor,
    projected_modal: Tensor,
    insert_pos: int,
) -> Tensor:
    """Splice projected multi-stream modality tokens into Qwen4 GatedResidual states at ``insert_pos``.

    Accepts either 4D ``(B, T, hc_count, D)`` or flattened 3D ``(B, T, hc_count * D)`` states.
    """
    if hidden_streams.ndim not in (3, 4):
        raise ValueError(f"Expected 3D or 4D hidden_streams, got {tuple(hidden_streams.shape)}")
    bsz, t_len = int(hidden_streams.shape[0]), int(hidden_streams.shape[1])
    pos = int(insert_pos)
    if not (0 <= pos <= t_len):
        raise ValueError(f"insert_pos={pos} out of range [0, {t_len}]")
    if projected_modal.ndim != hidden_streams.ndim:
        raise ValueError(
            f"Rank mismatch: hidden_streams={tuple(hidden_streams.shape)} vs projected_modal={tuple(projected_modal.shape)}"
        )
    if int(projected_modal.shape[0]) != bsz or tuple(projected_modal.shape[2:]) != tuple(hidden_streams.shape[2:]):
        raise ValueError(
            f"Incompatible shapes: hidden_streams={tuple(hidden_streams.shape)} vs projected_modal={tuple(projected_modal.shape)}"
        )
    modal_cast = projected_modal.to(device=hidden_streams.device, dtype=hidden_streams.dtype)
    return torch.cat((hidden_streams[:, :pos], modal_cast, hidden_streams[:, pos:]), dim=1)
