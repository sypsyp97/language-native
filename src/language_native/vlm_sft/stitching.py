"""Downstream VLM SFT L=0 input-MLP connectors, native FP32 LoRA, and K2-Horizon-3.7B chat formatters.

Implements the exact 3-arm L=0 controlled comparison from arXiv:2612.02712v4 Section 6 & Appendix F
on ``IFM/K2-Horizon-3.7B`` (0M / 10M / 50M / 200M multimodal tokens):
  - ``llava_mlp`` : Stock frozen V-JEPA 2.1 ViT-L + 2-layer GELU MLP @ L=0
  - ``lit_mlp``   : LiT/SigLIP-aligned frozen V-JEPA 2.1 ViT-L + 2-layer GELU MLP @ L=0
  - ``ln_l0``     : Language-Native frozen V-JEPA 2.1 ViT-L (unrotated ``H = [H_s, H_p] Q^T``)
                    + 2-layer GELU MLP @ L=0

Also provides:
  - Out-of-place L=0 visual token splicing (safe under ``use_reentrant=False`` gradient checkpointing).
  - Native PyTorch FP32-master-weight ``LoRALinear`` (default ``r=64, alpha=32``, ``scaling=0.5``,
    zero ``peft`` dependency).
  - Exact ``K2-Horizon-3.7B`` chat-template & thinking-tag formatters for SFT and MC/Yes-No evaluation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "DEFAULT_LORA_TARGETS",
    "K2_EOS_TOKEN_IDS",
    "K2_PAD_TOKEN_ID",
    "LlavaMlpConnector",
    "LoRALinear",
    "PromptFormatSpec",
    "VLM_STITCH_ARMS",
    "build_stitching_connector",
    "extract_ortho_q_from_aligned_head",
    "format_mc_eval_prompt",
    "format_sft_turn",
    "format_sft_turn_parts",
    "format_yesno_eval_prompt",
    "get_prompt_format_spec",
    "inject_native_lora",
    "splice_visual_tokens_out_of_place",
]

VLM_STITCH_ARMS: tuple[str, ...] = (
    "llava_mlp",
    "lit_mlp",
    "ln_l0",
)

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

K2_PAD_TOKEN_ID = 1
K2_EOS_TOKEN_IDS: tuple[int, ...] = (1, 250019)


class LlavaMlpConnector(nn.Module):
    """2-layer GELU MLP connector at L=0 shared across ``llava_mlp``, ``lit_mlp``, and ``ln_l0``."""

    def __init__(self, in_dim: int, llm_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        h_dim = int(hidden_dim) if hidden_dim is not None else int(llm_dim)
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), h_dim),
            nn.GELU(),
            nn.Linear(h_dim, int(llm_dim)),
        )

    def forward(self, x: Tensor, **kwargs: Any) -> Tensor:
        del kwargs
        return self.net(x.to(dtype=self.net[0].weight.dtype))


def build_stitching_connector(
    arm: str,
    *,
    vis_dim: int = 1024,
    llm_dim: int = 2560,
    hidden_dim: int | None = None,
) -> nn.Module:
    """Instantiate the L=0 2-layer GELU MLP connector for one of the three v4 VLM SFT arms."""
    if arm not in VLM_STITCH_ARMS:
        raise ValueError(f"Unsupported VLM SFT arm: {arm!r}; expected one of {VLM_STITCH_ARMS}")
    return LlavaMlpConnector(vis_dim, llm_dim, hidden_dim=hidden_dim)


def splice_visual_tokens_out_of_place(
    hidden_states: Tensor,
    vis_embeds: Tensor,
    vis_mask: Tensor,
) -> Tensor:
    """Out-of-place scatter of ``vis_embeds (B, N_v, D)`` into ``hidden_states (B, S, D)`` at ``vis_mask``.

    Strictly avoids in-place mutation so ``use_reentrant=False`` gradient checkpointing cleanly
    propagates gradients into the L=0 connector and LoRA adapters, and is a no-op during
    single-token autoregressive KV-cache decode steps.
    """
    bsz, seq, dim = hidden_states.shape
    if seq <= 1:
        return hidden_states
    mask_b = vis_mask.to(device=hidden_states.device, dtype=torch.bool)
    if tuple(mask_b.shape) != (bsz, seq):
        return hidden_states
    ve = vis_embeds.to(device=hidden_states.device, dtype=hidden_states.dtype)
    flat_mask = mask_b.reshape(-1)
    flat_vis = ve.reshape(-1, dim)
    n_slots = int(flat_mask.sum().item())
    if n_slots == 0:
        return hidden_states
    if n_slots != int(flat_vis.shape[0]):
        raise ValueError(f"vis_mask slot count {n_slots} != vis_embeds token count {int(flat_vis.shape[0])}")
    placeholder = torch.zeros_like(hidden_states)
    idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    scattered = placeholder.reshape(-1, dim).index_copy(0, idx, flat_vis).reshape(bsz, seq, dim)
    return torch.where(mask_b.unsqueeze(-1), scattered, hidden_states)


class LoRALinear(nn.Module):
    """Native PyTorch FP32-master-weight LoRA wrapper (default ``r=64, alpha=32``) around frozen ``nn.Linear``."""

    def __init__(self, base: nn.Linear, *, r: int = 64, alpha: float = 32.0, dropout: float = 0.0) -> None:
        super().__init__()
        if r < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r!r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((self.r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            delta = F.linear(F.linear(self.drop(x.float()), self.lora_a), self.lora_b) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype)


def inject_native_lora(
    llm_layers: nn.ModuleList,
    *,
    start_layer: int = 0,
    r: int = 64,
    alpha: float = 32.0,
    target_names: Sequence[str] = DEFAULT_LORA_TARGETS,
) -> list[nn.Parameter]:
    """Freeze all LLM layers, then inject FP32-master-weight ``LoRALinear`` on ``layers[start_layer:]``."""
    for p in llm_layers.parameters():
        p.requires_grad_(False)
    targets = {str(t) for t in target_names}
    lora_params: list[nn.Parameter] = []
    for li in range(int(start_layer), len(llm_layers)):
        layer = llm_layers[li]
        for _parent_name, parent in list(layer.named_modules()):
            for child_name, child in list(parent.named_children()):
                if child_name in targets and isinstance(child, nn.Linear):
                    wrapped = LoRALinear(child, r=r, alpha=alpha)
                    setattr(parent, child_name, wrapped)
                    lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


@dataclass(frozen=True)
class PromptFormatSpec:
    family: str
    closed_think_prefix: str
    low_think_prefix: str
    eos_text: str


def get_prompt_format_spec(family: str = "k2_horizon") -> PromptFormatSpec:
    fam = str(family).strip().lower()
    if fam in ("k2_horizon", "k2-horizon", "k2"):
        return PromptFormatSpec(
            family="k2_horizon",
            closed_think_prefix="<|ifm|im_start|>assistant<ifm|think>\n</ifm|think>",
            low_think_prefix="<|ifm|im_start|>assistant\n<ifm|think_faster>\n",
            eos_text="<|ifm|im_end|>",
        )
    raise ValueError(f"Unsupported VLM SFT LLM prompt family: {family!r}; expected 'k2_horizon'")


def format_sft_turn_parts(
    family: str,
    *,
    user_prompt: str,
    assistant_answer: str,
    is_text_replay: bool = False,
    reasoning_think: str = "",
) -> tuple[str, str, str, str, str]:
    """Return ``(prefix_open, user_body, prefix_close, target_body, eos_text)`` for frame-preserving truncation."""
    spec = get_prompt_format_spec(family)
    if is_text_replay and reasoning_think:
        return (
            "<|ifm|im_start|>user\n",
            user_prompt,
            "<|ifm|im_end|>\n<|ifm|im_start|>assistant",
            f"<ifm|think>\n{reasoning_think}</ifm|think>{assistant_answer}",
            spec.eos_text,
        )
    return (
        "<|ifm|im_start|>user\n",
        user_prompt,
        f"<|ifm|im_end|>\n{spec.closed_think_prefix}",
        assistant_answer,
        spec.eos_text,
    )


def format_sft_turn(
    family: str,
    *,
    user_prompt: str,
    assistant_answer: str,
    is_text_replay: bool = False,
    reasoning_think: str = "",
) -> tuple[str, str]:
    """Return ``(prefix_masked_text, target_loss_text)`` for K2-Horizon-3.7B VLM SFT.

    - Multimodal SFT (``is_text_replay=False``): closes the think block before supervision and
      masks everything up to ``</ifm|think>`` (loss only on ``{answer}{eos}``).
    - ``IFM/SFT-Reasoning`` text replay (``is_text_replay=True``): preserves native thinking +
      answer inside the supervised target.
    """
    p_open, u_body, p_close, t_body, eos_txt = format_sft_turn_parts(
        family,
        user_prompt=user_prompt,
        assistant_answer=assistant_answer,
        is_text_replay=is_text_replay,
        reasoning_think=reasoning_think,
    )
    return f"{p_open}{u_body}{p_close}", f"{t_body}{eos_txt}"


def extract_ortho_q_from_aligned_head(head_sd: Mapping[str, Any]) -> Tensor | None:
    """Extract orthogonal basis ``Q`` from a saved aligned ``EtaForcingHead`` state_dict."""
    if not isinstance(head_sd, Mapping):
        return None
    if "ortho_frame.A" in head_sd:
        a_mat = head_sd["ortho_frame.A"].detach().float()
        skew = 0.5 * (a_mat - a_mat.T)
        return torch.linalg.matrix_exp(skew).contiguous()
    if "ortho_q" in head_sd:
        return head_sd["ortho_q"].detach().float().contiguous()
    return None


def format_mc_eval_prompt(family: str, *, question: str, options: Sequence[str]) -> str:
    """Format closed-think first-token multiple-choice evaluation prompt for K2-Horizon-3.7B."""
    spec = get_prompt_format_spec(family)
    letters = "ABCDEFGHIJ"
    opt_lines = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(options))
    user_txt = f"{question}\n{opt_lines}\nAnswer with the option letter only."
    return f"<|ifm|im_start|>user\n{user_txt}<|ifm|im_end|>\n{spec.closed_think_prefix}"


def format_yesno_eval_prompt(family: str, *, question: str) -> str:
    """Format closed-think first-token Yes/No prompt (POPE) matching ``Yes``/``No`` log-prob scoring."""
    spec = get_prompt_format_spec(family)
    user_txt = f"{question}\nAnswer with Yes or No only."
    return f"<|ifm|im_start|>user\n{user_txt}<|ifm|im_end|>\n{spec.closed_think_prefix}"
