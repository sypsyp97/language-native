"""Zero-pair audio splicing, explicit delimiter insertion, and grid preflight for native VLMs."""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F

AUDIO_META_COMPLAINT_PATTERNS: tuple[str, ...] = (
    "the text you provided",
    "text you provided",
    "repetitive, nonsensical",
    "repetitive list of words",
    "nonsensical string of words",
    "string of words related to",
    "contains a logical contradiction",
    "garbled text",
    "corrupted text",
    "cannot determine from the text",
    "as an ai",
    "no audio",
    "without audio",
    "text provided is",
)


def is_audio_meta_complaint(text: str) -> bool:
    """Detect meta-complaint refusal outputs caused by untagged mid-layer audio splicing."""
    low = str(text).strip().lower()
    if not low:
        return False
    return any(pat in low for pat in AUDIO_META_COMPLAINT_PATTERNS)


def normalize_audio_delimiter(delimiter: str, *, has_video: bool) -> str:
    """Return effective delimiter placed immediately before spliced audio tokens."""
    if not delimiter:
        return ""
    raw = str(delimiter)
    return raw if has_video else raw.lstrip("\n")


def apply_audio_delimiter(
    input_ids: Tensor,
    attention_mask: Tensor,
    mm_token_type_ids: Tensor | None,
    *,
    base_insert_pos: int,
    tokenizer: Any,
    delimiter: str,
    has_video: bool,
    post_separator: str = "\n",
) -> tuple[Tensor, Tensor, Tensor | None, int]:
    """Insert modality delimiter before audio splice and separator after, returning updated tensors and splice pos."""
    if input_ids.ndim != 2 or int(input_ids.shape[0]) != 1:
        raise ValueError(f"Expected input_ids shape (1, S), got {tuple(input_ids.shape)}")
    seq_len = int(input_ids.shape[1])
    pos = int(base_insert_pos)
    if pos < 0 or pos > seq_len:
        raise ValueError(f"base_insert_pos={pos} out of bounds for seq_len={seq_len}")
    eff_delim = normalize_audio_delimiter(delimiter, has_video=has_video)
    if not eff_delim:
        return input_ids, attention_mask, mm_token_type_ids, pos
    delim_ids = [int(t) for t in tokenizer.encode(eff_delim, add_special_tokens=False)]
    if not delim_ids:
        raise ValueError(f"Non-empty audio delimiter {eff_delim!r} encoded to zero tokens")
    post_ids = [int(t) for t in tokenizer.encode(str(post_separator), add_special_tokens=False)] if post_separator else []
    ins_toks = delim_ids + post_ids
    n_ins = len(ins_toks)
    ins_t = torch.tensor([ins_toks], dtype=input_ids.dtype, device=input_ids.device)
    new_ids = torch.cat((input_ids[:, :pos], ins_t, input_ids[:, pos:]), dim=1)
    ones = torch.ones((1, n_ins), dtype=attention_mask.dtype, device=attention_mask.device)
    new_mask = torch.cat((attention_mask[:, :pos], ones, attention_mask[:, pos:]), dim=1)
    if mm_token_type_ids is not None:
        zeros = torch.zeros((1, n_ins), dtype=mm_token_type_ids.dtype, device=mm_token_type_ids.device)
        new_mm: Tensor | None = torch.cat((mm_token_type_ids[:, :pos], zeros, mm_token_type_ids[:, pos:]), dim=1)
    else:
        new_mm = None
    return new_ids, new_mask, new_mm, pos + len(delim_ids)


def format_prompt_with_splice_marker(
    input_ids_1d: Tensor | Sequence[int],
    tokenizer: Any,
    *,
    insert_pos: int | None,
) -> str:
    """Decode prompt preserving special tokens and explicitly marking `<AUDIO_SPLICE@pos>`."""
    ids = [int(x) for x in (input_ids_1d.tolist() if isinstance(input_ids_1d, Tensor) else input_ids_1d)]
    if insert_pos is None:
        return str(tokenizer.decode(ids, skip_special_tokens=False))
    pos = int(insert_pos)
    if pos < 0 or pos > len(ids):
        raise ValueError(f"insert_pos={pos} out of bounds for prompt length {len(ids)}")
    before = str(tokenizer.decode(ids[:pos], skip_special_tokens=False))
    after = str(tokenizer.decode(ids[pos:], skip_special_tokens=False))
    return f"{before}<AUDIO_SPLICE@{pos}>{after}"


def validate_modality_token_grids(
    *,
    video_grid_thw: Tensor | None,
    audio_tokens: Tensor | None,
    spatial_merge_size: int = 1,
) -> dict[str, Any]:
    """Fail-closed preflight validating 2D+T video grid (post-merge H>=2, W>=2) and 3D audio token bank."""
    merge = int(spatial_merge_size)
    if merge < 1:
        raise ValueError(f"Invalid spatial_merge_size={merge}")
    if video_grid_thw is None:
        raise ValueError("video_grid_thw is None")
    if video_grid_thw.ndim != 2 or int(video_grid_thw.shape[1]) != 3 or int(video_grid_thw.shape[0]) < 1:
        raise ValueError(f"Invalid video_grid_thw shape {tuple(video_grid_thw.shape)}")
    grid_rows = [[int(v) for v in row] for row in video_grid_thw.detach().cpu().tolist()]
    post_rows: list[list[int]] = []
    for idx, (t_g, h_g, w_g) in enumerate(grid_rows):
        hp, wp = h_g // merge, w_g // merge
        if t_g < 1 or h_g < 2 or w_g < 2 or hp < 2 or wp < 2:
            raise ValueError(f"video_grid_thw[{idx}]=({t_g}, {h_g}, {w_g}) collapsed to 1D/empty (merge={merge})")
        post_rows.append([t_g, hp, wp])
    if audio_tokens is None:
        raise ValueError("audio_tokens is None")
    if audio_tokens.ndim != 3 or int(audio_tokens.shape[0]) != 1 or int(audio_tokens.shape[1]) < 1 or int(audio_tokens.shape[2]) < 1:
        raise ValueError(f"Invalid audio_tokens shape {tuple(audio_tokens.shape)}")
    return {
        "video_grid_thw": grid_rows,
        "video_grid_thw_post_merge": post_rows,
        "spatial_merge_size": merge,
        "audio_tokens_shape": [int(x) for x in audio_tokens.shape],
    }


def pool_audio_tokens_masked(tokens: Tensor, token_mask: Tensor, pool_tokens: int = 64) -> Tensor:
    """Pool ONLY valid (non-silence-padded) audio tokens per clip into `(B, pool_tokens, D)` in fp32."""
    if tokens.ndim != 3:
        raise ValueError(f"expected 3D tokens (B, T, D), got {tuple(tokens.shape)}")
    if int(pool_tokens) < 1:
        raise ValueError(f"pool_tokens must be >= 1, got {pool_tokens!r}")
    mask = token_mask.bool()
    if mask.ndim == 1 and int(tokens.shape[0]) == 1:
        mask = mask.unsqueeze(0)
    if mask.shape != tokens.shape[:2]:
        raise ValueError(f"token_mask shape {tuple(mask.shape)} != tokens[:2] {tuple(tokens.shape[:2])}")
    if int(tokens.shape[0]) == 0:
        return tokens.new_empty((0, int(pool_tokens), int(tokens.shape[-1])))
    rows: list[Tensor] = []
    for bi in range(int(tokens.shape[0])):
        vm = mask[bi]
        if not bool(vm.any()):
            raise ValueError(f"token_mask row {bi} has no valid audio tokens")
        active = tokens[bi, vm]
        pooled = F.adaptive_avg_pool1d(
            active.float().transpose(0, 1).unsqueeze(0), int(pool_tokens)
        ).transpose(1, 2)
        rows.append(pooled.to(dtype=tokens.dtype))
    return torch.cat(rows, dim=0)
