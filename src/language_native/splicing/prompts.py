"""Verbatim inference prompts, symmetric assistant prefills, and refusal detectors (Appendix C & Table S19)."""

from __future__ import annotations

__all__ = [
    "AV_JOINT_PREFILL",
    "CHAT_MODALITY_SENTINEL",
    "SINGLE_STREAM_PREFILLS",
    "UNPREFILLED_TARGETS",
    "format_joint_av_prompt",
    "format_single_stream_prompt",
    "is_model_refusal",
]

CHAT_MODALITY_SENTINEL = "<|modality_input|>"

SINGLE_STREAM_PREFILLS: dict[str, str] = {
    "image": "The scene shows",
    "vision": "The scene shows",
    "video": "The scene shows",
    "audio": "The sound is",
}

AV_JOINT_PREFILL = "The clip shows"

UNPREFILLED_TARGETS: tuple[str, ...] = (
    "qwen3_32b",
    "nemotron3_30b_a3b",
    "deepseek_v4_flash_0731",
)

_MODALITY_LABELS: dict[str, tuple[str, str]] = {
    "image": ("Image", "image"),
    "vision": ("Image", "image"),
    "audio": ("Audio", "audio"),
    "video": ("Video", "video"),
    "fmri": ("Image", "image"),
    "timeseries": ("Time series", "time series"),
}

_REFUSAL_SUBSTRINGS: tuple[str, ...] = (
    "i cannot ",
    "i can't ",
    "i am unable to ",
    "cannot see ",
    "cannot hear ",
    "cannot view ",
    "no image",
    "no audio",
    "no video",
    "not provided",
    "as an ai",
)


def format_single_stream_prompt(modality: str, *, sentinel: str = CHAT_MODALITY_SENTINEL) -> str:
    """Build the verbatim single-stream QA prompt from Appendix C."""
    key = str(modality).strip().lower()
    if key not in _MODALITY_LABELS:
        raise ValueError(f"Unsupported modality {modality!r}; expected one of {sorted(_MODALITY_LABELS)}")
    title, lower = _MODALITY_LABELS[key]
    return f"{title}: {sentinel}\nQuestion: Describe this {lower} concisely.\nAnswer:"


def format_joint_av_prompt(
    *,
    video_sentinel: str = "<|video_input|>",
    audio_sentinel: str = "<|audio_input|>",
) -> str:
    """Build the verbatim joint audio-video captioning prompt from Appendix C (VALOR-32K)."""
    return (
        f"Video: {video_sentinel}\n"
        f"Audio: {audio_sentinel}\n"
        "Question: Describe what happens in this video and audio clip concisely."
    )


def is_model_refusal(text: str) -> bool:
    """Return True if a model generation declines to answer or reports missing media."""
    low = str(text or "").replace("\u2019", "'").strip().lower()
    return bool(low) and any(sub in low for sub in _REFUSAL_SUBSTRINGS)
