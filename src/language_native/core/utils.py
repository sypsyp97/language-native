"""Core atomic IO and deterministic derangement utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import uuid
from typing import Any

__all__ = ["atomic_write_json", "atomic_write_text", "derange_indices"]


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


def derange_indices(n: int, *, seed: int = 42) -> list[int]:
    """Return a deterministic fixed-point-free permutation of ``range(n)`` for ``n >= 2``."""
    if n < 2:
        raise ValueError(f"derange_indices requires n >= 2, got {n}")
    rng = random.Random(int(seed))
    items = list(range(n))
    for _ in range(64):
        rng.shuffle(items)
        if all(items[i] != i for i in range(n)):
            return items
    return [(i + 1) % n for i in range(n)]
