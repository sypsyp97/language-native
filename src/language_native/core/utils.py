"""Core atomic IO, dtype/autocast resolvers, deterministic derangement, and split guards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import json
import os
from pathlib import Path
import random
import uuid
from typing import Any

import torch


def atomic_write_text(path: Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic_write_text(path, text)


def resolve_compute_dtype(device: torch.device, prefer_bf16: bool = True) -> torch.dtype:
    if prefer_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def autocast_ctx(device: torch.device, dtype: torch.dtype) -> contextlib.AbstractContextManager[Any]:
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def derange_indices(n: int, *, seed: int = 42) -> list[int]:
    """Return a deterministic fixed-point-free permutation of `range(n)` for n >= 2."""
    if n < 2:
        raise ValueError(f"derange_indices requires n >= 2, got {n}")
    rng = random.Random(int(seed))
    items = list(range(n))
    for _ in range(64):
        rng.shuffle(items)
        if all(items[i] != i for i in range(n)):
            return items
    return [(i + 1) % n for i in range(n)]


def assert_disjoint_splits(train_ids: Sequence[str], eval_ids: Sequence[str]) -> None:
    overlap = set(train_ids) & set(eval_ids)
    if overlap:
        raise ValueError(f"Train/eval split leakage detected: {len(overlap)} overlapping IDs")


def reject_sealed_split(record: Mapping[str, Any], ctx: str = "dataset") -> None:
    if str(record.get("split", "")).strip().lower() == "sel":
        raise ValueError(f"Sealed evaluation split forbidden in {ctx}: id={record.get('id')!r}")
