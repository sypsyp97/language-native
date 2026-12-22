"""VLM stitching, L=0 runtime, and anti-shortcut Delta_vis evaluation metrics."""

from __future__ import annotations

from language_native.vlm_sft.metrics import compute_delta_vis_metrics
from language_native.vlm_sft.pooling import pool_vjepa21_tokens
from language_native.vlm_sft.runtime import (
    load_remote_code_synchronized,
    log_rank0,
    prepare_llm_for_lora_sft,
    sync_modality_choice,
)
from language_native.vlm_sft.stitching import (
    DEFAULT_LORA_TARGETS,
    K2_EOS_TOKEN_IDS,
    K2_PAD_TOKEN_ID,
    VLM_STITCH_ARMS,
    LlavaMlpConnector,
    LoRALinear,
    PromptFormatSpec,
    build_stitching_connector,
    extract_ortho_q_from_aligned_head,
    format_mc_eval_prompt,
    format_sft_turn,
    format_sft_turn_parts,
    format_yesno_eval_prompt,
    get_prompt_format_spec,
    inject_native_lora,
    splice_visual_tokens_out_of_place,
)

__all__ = [
    "DEFAULT_LORA_TARGETS",
    "K2_EOS_TOKEN_IDS",
    "K2_PAD_TOKEN_ID",
    "LlavaMlpConnector",
    "LoRALinear",
    "PromptFormatSpec",
    "VLM_STITCH_ARMS",
    "build_stitching_connector",
    "compute_delta_vis_metrics",
    "extract_ortho_q_from_aligned_head",
    "format_mc_eval_prompt",
    "format_sft_turn",
    "format_sft_turn_parts",
    "format_yesno_eval_prompt",
    "get_prompt_format_spec",
    "inject_native_lora",
    "load_remote_code_synchronized",
    "log_rank0",
    "pool_vjepa21_tokens",
    "prepare_llm_for_lora_sft",
    "splice_visual_tokens_out_of_place",
    "sync_modality_choice",
]
