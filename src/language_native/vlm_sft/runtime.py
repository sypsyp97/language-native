"""Reusable VLM SFT runtime helpers: active GC setup, rank-0 logging, DDP sync."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from torch import nn


def prepare_llm_for_lora_sft(
    llm: nn.Module,
    connector: nn.Module,
    *,
    grad_checkpointing: bool = True,
) -> None:
    """Activate training mode on LLM & connector so gradient checkpointing fires while base params stay frozen."""
    if grad_checkpointing and hasattr(llm, "gradient_checkpointing_enable"):
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm.train()
    connector.train()


def log_rank0(rank: int, msg: str) -> None:
    if int(rank) == 0:
        print(msg, flush=True)


def sync_modality_choice(
    use_video_local: bool,
    *,
    rank: int,
    world_size: int,
    device: torch.device,
) -> bool:
    if int(world_size) <= 1 or not dist.is_initialized():
        return bool(use_video_local)
    flag = torch.tensor([1 if (int(rank) == 0 and use_video_local) else 0], dtype=torch.long, device=device)
    dist.broadcast(flag, src=0)
    return bool(int(flag.item()))


def load_remote_code_synchronized(
    load_fn: Callable[[], Any],
    *,
    rank: int,
    stage_fn: Callable[[], Any] | None = None,
) -> Any:
    if int(rank) == 0:
        if stage_fn is not None:
            stage_fn()
        result = load_fn()
        if dist.is_initialized():
            dist.barrier()
        return result
    if dist.is_initialized():
        dist.barrier()
    return load_fn()
