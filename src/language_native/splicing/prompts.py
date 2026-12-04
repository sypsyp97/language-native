"""Neutral continuation prompts and model-refusal detectors for zero-pair evaluation."""

from __future__ import annotations

CHAT_MODALITY_SENTINEL = "<|modality_input|>"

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


def is_model_refusal(text: str) -> bool:
    low = str(text or "").replace("\u2019", "'").strip().lower()
    return bool(low) and any(sub in low for sub in _REFUSAL_SUBSTRINGS)
