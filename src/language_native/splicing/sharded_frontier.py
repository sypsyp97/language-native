"""Multi-GPU layer-sharded CED inference wrapper for 32B-123B+ frontier LLMs.

Wraps Hugging Face CausalLMs loaded with ``device_map="auto"`` across single large-VRAM GPUs
(e.g. 1x96GB RTX PRO 6000) or multi-GPU nodes (e.g. 4xH100) for zero-gradient, zero-pair
multimodal plug-in inference under ``@torch.inference_mode()``.

Architecture compatibility notes:
- Directly supported: standard full-attention GQA/MHA decoder stacks with full-dimension RoPE
  (``Qwen3-32B``, ``Llama-3.3-70B`` BF16/FP8, ``Mistral-Large-123B`` with ``sliding_window=None``,
  ``DeepSeek-R1-Distill-Llama-70B``, ``Llama-3.2-3B``, ``Qwen3-4B``).
- Explicitly guarded (raises ``NotImplementedError`` via ``inspect_sharded_compatibility``):
  1. **Qwen3.5 / Qwen3-Next hybrid linear-attention backbones** (e.g. ``Qwen3.5-4B/9B/27B``,
     requiring ``transformers >= 5.20``):
     Checkpoints load as ``Qwen3_5ForConditionalGeneration`` with nested ``config.text_config``
     and decoder blocks under ``model.language_model.layers``. Three of every four layers use
     ``GatedDeltaNet`` (``block_type == "linear_attention"``, ``layer.linear_attn`` with fixed-size
     ``conv_state`` + ``recurrent_state`` rather than a KV cache), while every fourth layer uses
     ``Qwen3_5Attention`` with 2x output-gated ``q_proj`` (``attn_out * sigmoid(gate)``), partial
     RoPE (``partial_rotary_factor = 0.25``), and 3D interleaved MRoPE (``mrope_section``).
     Consequently, ``b2_kv`` global-KV injection is architecturally inapplicable to linear-attention
     layers, and ``layer0`` / ``b1_mid`` require native HF ``HybridCache`` layer execution rather
     than standard SDPA subcomponent decomposition.
  2. **Llama-4 / Gemma-3 conditional-generation & iRoPE/MoE backbones** (e.g. ``Llama-4-Scout-109B``):
     Nest ``config.text_config`` under ``*ForConditionalGeneration`` and use interleaved NoPE layers
     (``no_rope_layers``), temperature-tuned attention, L2 QK-norm, and ``feed_forward`` MoE blocks,
     which are explicitly rejected rather than silently producing mismatched logits.
  3. **Meta/offloaded Accelerate hooks** (``AlignDevicesHook(offload=True)``):
     Subcomponent calls require materialized weights on their assigned device (GPU or CPU).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from language_native.splicing.base import CedConfig, CedMultimodalLM, _build_sdpa_mask

__all__ = [
    "ShardedCompatibilityReport",
    "get_module_device",
    "inspect_sharded_compatibility",
    "ced_config_from_lm",
    "ShardedCedMultimodalLM",
]

_HYBRID_MODEL_TYPES: frozenset[str] = frozenset({
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen3_next",
})


@dataclass(frozen=True)
class ShardedCompatibilityReport:
    compatible: bool
    model_type: str
    num_hidden_layers: int
    has_hybrid_linear_attn: bool
    linear_attn_layers: tuple[int, ...]
    full_attn_layers: tuple[int, ...]
    reasons: tuple[str, ...]


def _has_meta_or_offload(module: nn.Module) -> bool:
    for submod in module.modules():
        hook = getattr(submod, "_hf_hook", None)
        if hook is not None:
            if bool(getattr(hook, "offload", False)):
                return True
            exec_dev = getattr(hook, "execution_device", None)
            if exec_dev is not None and torch.device(exec_dev).type == "meta":
                return True
    for p in module.parameters():
        if p.device.type == "meta":
            return True
    for b in module.buffers():
        if b.device.type == "meta":
            return True
    return False


def get_module_device(module: nn.Module) -> torch.device:
    """Resolve the execution device of a possibly HF-dispatched module."""
    hook = getattr(module, "_hf_hook", None)
    if hook is not None:
        if bool(getattr(hook, "offload", False)):
            raise RuntimeError(
                f"module {type(module).__name__} has Accelerate offload=True; "
                "materialize weights across devices without disk/CPU meta offload"
            )
        exec_dev = getattr(hook, "execution_device", None)
        if exec_dev is not None:
            dev = torch.device(exec_dev)
            if dev.type == "meta":
                raise RuntimeError(f"module {type(module).__name__} execution_device is meta")
            return dev

    for p in module.parameters():
        if p.device.type == "meta":
            raise RuntimeError(f"module {type(module).__name__} has parameters on meta device")
        return p.device
    for b in module.buffers():
        if b.device.type == "meta":
            raise RuntimeError(f"module {type(module).__name__} has buffers on meta device")
        return b.device
    raise RuntimeError(f"cannot determine device for parameterless module {type(module).__name__}")


def _optional_module_device(module: nn.Module, fallback: torch.device) -> torch.device:
    try:
        return get_module_device(module)
    except RuntimeError as exc:
        if "parameterless" in str(exc):
            return fallback
        raise


def _extract_partial_rotary_factor(cfg: object) -> float:
    prf = getattr(cfg, "partial_rotary_factor", None)
    if prf is not None:
        return float(prf)
    rope_params = getattr(cfg, "rope_parameters", None)
    if isinstance(rope_params, dict) and rope_params.get("partial_rotary_factor") is not None:
        return float(rope_params["partial_rotary_factor"])
    return 1.0


def _extract_mrope_section(cfg: object) -> object:
    for container_name in ("rope_parameters", "rope_scaling"):
        container = getattr(cfg, container_name, None)
        if isinstance(container, dict) and container.get("mrope_section") is not None:
            return container["mrope_section"]
    return getattr(cfg, "mrope_section", None)


def inspect_sharded_compatibility(
    base_lm: nn.Module,
    *,
    mode: Literal["layer0", "b1_mid", "b2_kv"] = "b1_mid",
    split_layer: int | None = None,
) -> ShardedCompatibilityReport:
    """Inspect whether base_lm is compatible with ShardedCedMultimodalLM subcomponent execution."""
    cfg = getattr(base_lm, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    eff_cfg = text_cfg if text_cfg is not None else cfg
    model_type = str(getattr(cfg, "model_type", "unknown"))
    eff_model_type = str(getattr(eff_cfg, "model_type", model_type))
    reasons: list[str] = []

    if cfg is None:
        return ShardedCompatibilityReport(
            compatible=False,
            model_type=model_type,
            num_hidden_layers=0,
            has_hybrid_linear_attn=False,
            linear_attn_layers=(),
            full_attn_layers=(),
            reasons=("base_lm has no .config attribute",),
        )

    inner = getattr(base_lm, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if inner is None or layers is None:
        nested_lm = getattr(inner, "language_model", None) if inner is not None else None
        if nested_lm is None:
            nested_lm = getattr(base_lm, "language_model", None)
        layer_types_nested = getattr(eff_cfg, "layer_types", None)
        linear_nested = tuple(
            i for i, lt in enumerate(layer_types_nested) if str(lt) != "full_attention"
        ) if isinstance(layer_types_nested, Sequence) and not isinstance(layer_types_nested, (str, bytes)) else ()
        full_nested = tuple(
            i for i, lt in enumerate(layer_types_nested) if str(lt) == "full_attention"
        ) if isinstance(layer_types_nested, Sequence) and not isinstance(layer_types_nested, (str, bytes)) else ()
        has_hybrid_nested = bool(linear_nested) or (model_type in _HYBRID_MODEL_TYPES) or (eff_model_type in _HYBRID_MODEL_TYPES)
        hint = (
            " (found nested .language_model / config.text_config; e.g. Qwen3.5 / Gemma-3 / Llama-4 "
            "ConditionalGeneration wrapper)"
            if (nested_lm is not None or text_cfg is not None)
            else ""
        )
        nested_reasons = [f"base_lm lacks standard .model.layers structure{hint}"]
        if has_hybrid_nested:
            nested_reasons.append(
                f"hybrid linear-attention backbone ({model_type}/{eff_model_type}) requires native "
                "HF HybridCache execution and cannot use b2_kv or standard SDPA layer decomposition"
            )
        return ShardedCompatibilityReport(
            compatible=False,
            model_type=model_type,
            num_hidden_layers=int(getattr(eff_cfg, "num_hidden_layers", 0)),
            has_hybrid_linear_attn=has_hybrid_nested,
            linear_attn_layers=linear_nested,
            full_attn_layers=full_nested,
            reasons=tuple(nested_reasons),
        )

    num_layers = len(layers)
    for attr in ("embed_tokens", "norm", "rotary_emb"):
        if not hasattr(inner, attr) or getattr(inner, attr) is None:
            reasons.append(f"base_lm.model lacks required .{attr}")
    if not hasattr(base_lm, "lm_head") or getattr(base_lm, "lm_head") is None:
        reasons.append("base_lm lacks required .lm_head")

    layer_types = getattr(eff_cfg, "layer_types", None)
    linear_layers: list[int] = []
    sliding_layers: list[int] = []
    full_layers: list[int] = []
    for idx, layer in enumerate(layers):
        ltype = (
            str(layer_types[idx])
            if isinstance(layer_types, Sequence) and not isinstance(layer_types, (str, bytes)) and idx < len(layer_types)
            else None
        )
        block_type = getattr(layer, "block_type", None)
        has_linear_mod = getattr(layer, "linear_attn", None) is not None
        has_self_attn = getattr(layer, "self_attn", None) is not None
        is_sliding = (ltype == "sliding_attention") or (block_type is not None and str(block_type) == "sliding_attention")
        is_linear = (
            (ltype is not None and ltype not in ("full_attention", "sliding_attention"))
            or (block_type is not None and str(block_type) not in ("full_attention", "sliding_attention"))
            or has_linear_mod
            or not has_self_attn
        )
        if is_linear:
            linear_layers.append(idx)
        elif is_sliding:
            sliding_layers.append(idx)
        else:
            full_layers.append(idx)

    has_hybrid = bool(linear_layers) or (model_type in _HYBRID_MODEL_TYPES) or (eff_model_type in _HYBRID_MODEL_TYPES)
    if has_hybrid:
        if mode == "b2_kv":
            reasons.append(
                f"hybrid linear-attention backbone ({model_type}, linear_attn_layers={linear_layers[:8]}"
                f"{'...' if len(linear_layers) > 8 else ''}) uses recurrent states without KV caches; "
                "b2_kv global-KV injection is unsupported"
            )
        else:
            reasons.append(
                f"hybrid linear-attention backbone ({model_type}, linear_attn_layers={linear_layers[:8]}"
                f"{'...' if len(linear_layers) > 8 else ''}) contains non-self-attention layers "
                "(e.g. GatedDeltaNet) incompatible with standard SDPA decoder decomposition; "
                "use native HF HybridCache execution or a pure full-attention LLM"
            )

    prf = _extract_partial_rotary_factor(eff_cfg)
    if abs(prf - 1.0) > 1e-6:
        reasons.append(f"partial_rotary_factor={prf} != 1.0 is unsupported by full-dimension RoPE CED path")

    mrope = _extract_mrope_section(eff_cfg)
    if mrope is not None:
        reasons.append(f"3D MRoPE (mrope_section={mrope!r}) is unsupported by 1D RoPE CED path")

    no_rope = getattr(eff_cfg, "no_rope_layers", None)
    if isinstance(no_rope, Sequence) and not isinstance(no_rope, (str, bytes)) and any(int(v) == 0 for v in no_rope):
        reasons.append("no_rope_layers contains NoPE layers (Llama-4 iRoPE), unsupported by uniform-RoPE CED path")

    if bool(getattr(eff_cfg, "attn_temperature_tuning", False)):
        reasons.append("attn_temperature_tuning is unsupported by standard SDPA CED path")

    sw = getattr(eff_cfg, "sliding_window", None)
    use_sw = getattr(eff_cfg, "use_sliding_window", None)
    if sliding_layers or (sw is not None and (use_sw is None or bool(use_sw))):
        reasons.append(f"sliding_window={sw} (sliding_layers={len(sliding_layers)}) is unsupported by full-context SDPA CED path")

    n_heads = getattr(eff_cfg, "num_attention_heads", None)
    h_size = getattr(eff_cfg, "hidden_size", None)
    head_dim = getattr(eff_cfg, "head_dim", None)
    if head_dim is None and isinstance(h_size, int) and isinstance(n_heads, int) and n_heads > 0:
        head_dim = h_size // n_heads
    expected_q_out = int(n_heads) * int(head_dim) if isinstance(n_heads, int) and isinstance(head_dim, int) else None

    for idx, layer in enumerate(layers):
        if _has_meta_or_offload(layer):
            reasons.append(
                f"layer {idx} has meta-device parameters or Accelerate offload=True; "
                "materialize weights across devices before wrapping"
            )
            break
        if idx in linear_layers:
            continue
        for req in ("input_layernorm", "post_attention_layernorm", "mlp"):
            if getattr(layer, req, None) is None:
                extra = " (found .feed_forward instead of .mlp)" if req == "mlp" and hasattr(layer, "feed_forward") else ""
                reasons.append(f"layer {idx} lacks required .{req}{extra}")
                break
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if getattr(attn, proj_name, None) is None:
                    reasons.append(f"layer {idx} self_attn lacks required .{proj_name}")
                    break
            q_proj = getattr(attn, "q_proj", None)
            q_out = getattr(q_proj, "out_features", None)
            if expected_q_out is not None and isinstance(q_out, int) and q_out != expected_q_out:
                reasons.append(
                    f"layer {idx} self_attn.q_proj.out_features={q_out} != "
                    f"num_attention_heads*head_dim ({expected_q_out}), indicating gated/non-standard attention"
                )
                break

    for comp_name, comp in (
        ("embed_tokens", getattr(inner, "embed_tokens", None)),
        ("rotary_emb", getattr(inner, "rotary_emb", None)),
        ("norm", getattr(inner, "norm", None)),
        ("lm_head", getattr(base_lm, "lm_head", None)),
    ):
        if comp is not None and _has_meta_or_offload(comp):
            reasons.append(f"{comp_name} has meta-device parameters or Accelerate offload=True")

    if split_layer is not None and (split_layer < 0 or split_layer >= num_layers):
        reasons.append(f"split_layer={split_layer} out of range for num_hidden_layers={num_layers}")

    return ShardedCompatibilityReport(
        compatible=(len(reasons) == 0),
        model_type=model_type,
        num_hidden_layers=num_layers,
        has_hybrid_linear_attn=has_hybrid,
        linear_attn_layers=tuple(linear_layers),
        full_attn_layers=tuple(full_layers),
        reasons=tuple(reasons),
    )


def ced_config_from_lm(
    base_lm: nn.Module,
    *,
    modality_dim: int,
    mode: Literal["layer0", "b1_mid", "b2_kv"] = "b1_mid",
    split_layer: int | None = None,
    kv_bottleneck_dim: int = 512,
    projector_hidden_dim: int | None = None,
) -> CedConfig:
    """Build a matching CedConfig directly from a loaded CausalLM config."""
    lm_cfg = base_lm.config
    num_layers = int(lm_cfg.num_hidden_layers)
    hidden_size = int(lm_cfg.hidden_size)
    num_heads = int(lm_cfg.num_attention_heads)
    num_kv_heads = int(lm_cfg.num_key_value_heads)
    head_dim = int(getattr(lm_cfg, "head_dim", hidden_size // num_heads))
    resolved_split = 0 if mode == "layer0" else (max(1, num_layers // 3) if split_layer is None else int(split_layer))
    return CedConfig(
        mode=mode,
        split_layer=resolved_split,
        modality_dim=modality_dim,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        kv_bottleneck_dim=kv_bottleneck_dim,
        projector_hidden_dim=projector_hidden_dim,
    )


class ShardedCedMultimodalLM(CedMultimodalLM):
    """Inference-only multi-GPU layer-sharded wrapper compatible with HF ``device_map="auto"``.

    Moves hidden states, RoPE ``(cos, sin)``, SDPA masks, modality tokens / KV pairs, cached
    ``past_key_values``, final norm, and ``lm_head`` inputs cleanly across per-layer devices under
    ``@torch.inference_mode()``. Each layer's KV cache remains resident on that layer's own device.
    """

    def __init__(
        self,
        base_lm: nn.Module,
        config: CedConfig,
        *,
        projector: nn.Module | None = None,
        output_device: torch.device | str | None = None,
    ) -> None:
        report = inspect_sharded_compatibility(
            base_lm, mode=config.mode, split_layer=config.split_layer
        )
        if not report.compatible:
            raise NotImplementedError(
                f"ShardedCedMultimodalLM cannot wrap {report.model_type} (mode={config.mode}): "
                + "; ".join(report.reasons)
            )
        super().__init__(base_lm, config)
        self.compatibility_report = report
        self.output_device = torch.device(output_device) if output_device is not None else None
        if projector is not None:
            self.projector = projector
        else:
            split_dev = self.layer_device(config.split_layer)
            self.projector = self.projector.to(split_dev)
        self.eval()

    @classmethod
    def from_ced(
        cls,
        ced_model: CedMultimodalLM,
        *,
        output_device: torch.device | str | None = None,
    ) -> ShardedCedMultimodalLM:
        """Wrap an existing CedMultimodalLM instance without copying weights."""
        return cls(
            ced_model.base_lm,
            ced_model.config,
            projector=ced_model.projector,
            output_device=output_device,
        )

    def embed_device(self) -> torch.device:
        return get_module_device(self.base_lm.model.embed_tokens)

    def rotary_device(self) -> torch.device:
        return _optional_module_device(self.base_lm.model.rotary_emb, fallback=self.embed_device())

    def layer_device(self, idx: int) -> torch.device:
        return get_module_device(self.base_lm.model.layers[idx])

    def norm_device(self) -> torch.device:
        return get_module_device(self.base_lm.model.norm)

    def lm_head_device(self) -> torch.device:
        return get_module_device(self.base_lm.lm_head)

    def projector_device(self) -> torch.device:
        return _optional_module_device(self.projector, fallback=self.layer_device(self.config.split_layer))

    def _move_tensor(self, tensor: Tensor, target: torch.device) -> Tensor:
        if tensor.device == target:
            return tensor
        return tensor.to(device=target)

    def _move_optional(self, tensor: Tensor | None, target: torch.device) -> Tensor | None:
        if tensor is None:
            return None
        return self._move_tensor(tensor, target)

    def _is_single_device(self) -> bool:
        devs = {
            self.embed_device(),
            self.rotary_device(),
            self.norm_device(),
            self.lm_head_device(),
            *(self.layer_device(i) for i in range(len(self.base_lm.model.layers))),
        }
        return len(devs) == 1

    def device_map_summary(self) -> dict[str, str]:
        """Return resolved device assignment for every execution stage."""
        summary: dict[str, str] = {
            "embed_tokens": str(self.embed_device()),
            "rotary_emb": str(self.rotary_device()),
            "projector": str(self.projector_device()),
        }
        for idx in range(len(self.base_lm.model.layers)):
            summary[f"layers.{idx}"] = str(self.layer_device(idx))
        summary["norm"] = str(self.norm_device())
        summary["lm_head"] = str(self.lm_head_device())
        return summary

    def _finalize(
        self,
        hidden: Tensor,
        labels: Tensor | None,
        new_caches: list[tuple[Tensor, Tensor, Tensor]],
        use_cache: bool,
    ) -> dict[str, object]:
        norm_dev = self.norm_device()
        head_dev = self.lm_head_device()
        hidden = self.base_lm.model.norm(self._move_tensor(hidden, norm_dev))
        logits = self.base_lm.lm_head(self._move_tensor(hidden, head_dev))
        if self.output_device is not None:
            logits = self._move_tensor(logits, self.output_device)
        labels_dev = self._move_optional(labels, logits.device)
        return {
            "logits": logits,
            "loss": self._compute_loss(logits, labels_dev),
            "past_key_values": tuple(new_caches) if use_cache else None,
        }

    @staticmethod
    def _validate_insert_positions(
        insert_positions: Sequence[int],
        n_slots: int,
        t_len: int,
    ) -> list[int]:
        if len(insert_positions) != n_slots:
            raise ValueError(
                f"insert_positions length ({len(insert_positions)}) != modality_tokens slots ({n_slots})"
            )
        out: list[int] = []
        prev = -1
        for p in insert_positions:
            if isinstance(p, bool) or not isinstance(p, int) or not (0 <= p <= t_len):
                raise ValueError(f"insert_positions entry must satisfy 0 <= pos <= {t_len}, got {p!r}")
            if p < prev:
                raise ValueError(f"insert_positions must be non-decreasing, got {list(insert_positions)!r}")
            out.append(p)
            prev = p
        return out

    @staticmethod
    def _splice_sequence_slots(
        base: Tensor,
        slots: Sequence[Tensor],
        positions: Sequence[int],
    ) -> Tensor:
        parts: list[Tensor] = []
        cursor = 0
        for pos, slot in zip(positions, slots):
            if pos > cursor:
                parts.append(base[:, cursor:pos])
            parts.append(slot)
            cursor = pos
        if cursor < int(base.shape[1]):
            parts.append(base[:, cursor:])
        return torch.cat(parts, dim=1)

    @staticmethod
    def _strip_sequence_slots(
        spliced: Tensor,
        positions: Sequence[int],
        slot_lens: Sequence[int],
        t_len: int,
    ) -> Tensor:
        parts: list[Tensor] = []
        cursor = 0
        shift = 0
        for pos, k_len in zip(positions, slot_lens):
            if pos > cursor:
                parts.append(spliced[:, cursor + shift : pos + shift])
            shift += int(k_len)
            cursor = pos
        if cursor < t_len:
            parts.append(spliced[:, cursor + shift : t_len + shift])
        return torch.cat(parts, dim=1) if parts else spliced[:, :0]

    @torch.inference_mode()
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        modality_tokens: Tensor | Sequence[Tensor] | None = None,
        insert_pos: int = 0,
        labels: Tensor | None = None,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
        *,
        insert_positions: Sequence[int] | None = None,
    ) -> dict[str, object]:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
        bsz, t_len = input_ids.shape
        embed_dev = self.embed_device()
        rotary_dev = self.rotary_device()

        # Pure-text fast path: delegate to base_lm only when single-device or HF Accelerate hooks are active.
        if modality_tokens is None and past_key_values is None and not use_cache:
            has_hf_hooks = (
                getattr(self.base_lm, "hf_device_map", None) is not None
                and len(self.base_lm.model.layers) > 0
                and getattr(self.base_lm.model.layers[0], "_hf_hook", None) is not None
            )
            if self._is_single_device() or has_hf_hooks:
                ids_in = self._move_tensor(input_ids, embed_dev)
                mask_in = self._move_optional(attention_mask, embed_dev)
                out = self.base_lm(input_ids=ids_in, attention_mask=mask_in, use_cache=False)
                logits = out.logits
                if self.output_device is not None:
                    logits = self._move_tensor(logits, self.output_device)
                labels_dev = self._move_optional(labels, logits.device)
                return {"logits": logits, "loss": self._compute_loss(logits, labels_dev), "past_key_values": None}

        if modality_tokens is not None and past_key_values is not None:
            raise ValueError("cannot pass both modality_tokens and past_key_values")

        layers = self.base_lm.model.layers
        rotary_emb = self.base_lm.model.rotary_emb
        new_caches: list[tuple[Tensor, Tensor, Tensor]] = []

        # 1. Incremental cached decode path (identical across layer0, b1_mid, b2_kv).
        if past_key_values is not None:
            if len(past_key_values) != len(layers):
                raise ValueError(f"expected {len(layers)} cached layers, got {len(past_key_values)}")
            hidden = self.base_lm.model.embed_tokens(self._move_tensor(input_ids, embed_dev))
            cur_valid_base = (
                torch.ones((bsz, t_len), dtype=torch.bool, device=embed_dev)
                if attention_mask is None
                else self._move_tensor(attention_mask[:, -t_len:].bool(), embed_dev)
            )
            rotary_ref_cache: dict[int, tuple[Tensor, Tensor]] = {}
            rotary_dev_cache: dict[tuple[int, torch.device], tuple[Tensor, Tensor]] = {}
            cur_valid_cache: dict[torch.device, Tensor] = {embed_dev: cur_valid_base}
            h_rot_ref = self._move_tensor(hidden, rotary_dev)

            for idx, layer in enumerate(layers):
                layer_dev = self.layer_device(idx)
                hidden = self._move_tensor(hidden, layer_dev)
                past_k_raw, past_v_raw, past_valid_raw = past_key_values[idx]
                past_k = self._move_tensor(past_k_raw, layer_dev)
                past_v = self._move_tensor(past_v_raw, layer_dev)
                past_valid = self._move_tensor(past_valid_raw, layer_dev)
                offset = int(past_k.shape[2])

                if offset not in rotary_ref_cache:
                    q_pos_1 = torch.arange(offset, offset + t_len, device=rotary_dev).unsqueeze(0).expand(bsz, -1)
                    rotary_ref_cache[offset] = rotary_emb(h_rot_ref, q_pos_1)
                dev_key = (offset, layer_dev)
                if dev_key not in rotary_dev_cache:
                    c_ref, s_ref = rotary_ref_cache[offset]
                    rotary_dev_cache[dev_key] = (
                        self._move_tensor(c_ref, layer_dev),
                        self._move_tensor(s_ref, layer_dev),
                    )
                cos_q, sin_q = rotary_dev_cache[dev_key]

                if layer_dev not in cur_valid_cache:
                    cur_valid_cache[layer_dev] = self._move_tensor(cur_valid_base, layer_dev)
                full_valid = torch.cat((past_valid, cur_valid_cache[layer_dev]), dim=1)

                if t_len == 1 and bool(full_valid.all()):
                    sdpa_mask = None
                else:
                    q_pos = torch.arange(offset, offset + t_len, device=layer_dev).unsqueeze(0).expand(bsz, -1)
                    k_pos = torch.arange(0, offset + t_len, device=layer_dev).unsqueeze(0).expand(bsz, -1)
                    sdpa_mask = _build_sdpa_mask(q_pos, k_pos, full_valid, dtype=hidden.dtype)

                hidden, kv = self._run_decoder_layer(
                    layer,
                    hidden,
                    cos_q=cos_q,
                    sin_q=sin_q,
                    sdpa_mask=sdpa_mask,
                    is_causal=False,
                    key_valid=full_valid,
                    past_kv=(past_k, past_v, past_valid),
                    use_cache=use_cache,
                )
                if use_cache and kv is not None:
                    new_caches.append(kv)
            return self._finalize(hidden, labels, new_caches, use_cache)

        # 2. Prefill paths (pure-text OR multimodal layer0 / b1_mid / b2_kv).
        has_padding = attention_mask is not None and not bool(attention_mask.bool().all())
        text_valid_base = None if not has_padding else self._move_tensor(attention_mask.bool(), embed_dev)
        hidden = self.base_lm.model.embed_tokens(self._move_tensor(input_ids, embed_dev))
        h_rot_ref = self._move_tensor(hidden, rotary_dev)

        def _cache_per_dev(
            cache: dict[torch.device, Tensor], base: Tensor, target: torch.device
        ) -> Tensor:
            if target not in cache:
                cache[target] = self._move_tensor(base, target)
            return cache[target]

        def _cache_pair_per_dev(
            cache: dict[torch.device, tuple[Tensor, Tensor]],
            pair: tuple[Tensor, Tensor],
            target: torch.device,
        ) -> tuple[Tensor, Tensor]:
            if target not in cache:
                cache[target] = (self._move_tensor(pair[0], target), self._move_tensor(pair[1], target))
            return cache[target]

        raw_slots: list[Tensor] = []
        resolved_positions: list[int] = []
        if modality_tokens is not None:
            if isinstance(modality_tokens, Tensor):
                if modality_tokens.ndim != 3 or modality_tokens.shape[0] != bsz:
                    raise ValueError(
                        f"modality_tokens batch mismatch: expected ({bsz}, M, D), got {tuple(modality_tokens.shape)}"
                    )
                if insert_positions is not None:
                    resolved_positions = self._validate_insert_positions(insert_positions, 1, t_len)
                else:
                    if isinstance(insert_pos, bool) or not isinstance(insert_pos, int) or not (0 <= insert_pos <= t_len):
                        raise ValueError(f"insert_pos must satisfy 0 <= insert_pos <= {t_len}, got {insert_pos!r}")
                    resolved_positions = [insert_pos]
                if int(modality_tokens.shape[1]) > 0:
                    raw_slots = [modality_tokens]
                else:
                    resolved_positions = []
            else:
                seq_slots = list(modality_tokens)
                if insert_positions is None:
                    raise ValueError("insert_positions is required when modality_tokens is a sequence of tensors")
                resolved_positions = self._validate_insert_positions(insert_positions, len(seq_slots), t_len)
                kept_slots: list[Tensor] = []
                kept_pos: list[int] = []
                for slot_t, pos in zip(seq_slots, resolved_positions):
                    if not isinstance(slot_t, Tensor) or slot_t.ndim != 3 or slot_t.shape[0] != bsz:
                        raise ValueError(
                            f"each modality slot must be 3D ({bsz}, K_i, D), got {type(slot_t).__name__}"
                        )
                    if int(slot_t.shape[1]) > 0:
                        kept_slots.append(slot_t)
                        kept_pos.append(pos)
                raw_slots = kept_slots
                resolved_positions = kept_pos

        if not raw_slots:
            pos = torch.arange(t_len, device=rotary_dev).unsqueeze(0).expand(bsz, -1)
            cos_t_ref, sin_t_ref = rotary_emb(h_rot_ref, pos)
            text_valid_rot = self._move_optional(text_valid_base, rotary_dev)
            sdpa_mask_ref = (
                _build_sdpa_mask(pos, pos, text_valid_rot, dtype=hidden.dtype) if has_padding else None
            )
            rot_cache: dict[torch.device, tuple[Tensor, Tensor]] = {rotary_dev: (cos_t_ref, sin_t_ref)}
            mask_cache: dict[torch.device, Tensor] = {} if sdpa_mask_ref is None else {rotary_dev: sdpa_mask_ref}
            valid_cache: dict[torch.device, Tensor] = {} if text_valid_base is None else {embed_dev: text_valid_base}

            for idx, layer in enumerate(layers):
                layer_dev = self.layer_device(idx)
                hidden = self._move_tensor(hidden, layer_dev)
                cos_q, sin_q = _cache_pair_per_dev(rot_cache, (cos_t_ref, sin_t_ref), layer_dev)
                sdpa_mask = None if sdpa_mask_ref is None else _cache_per_dev(mask_cache, sdpa_mask_ref, layer_dev)
                key_valid = None if text_valid_base is None else _cache_per_dev(valid_cache, text_valid_base, layer_dev)
                hidden, kv = self._run_decoder_layer(
                    layer,
                    hidden,
                    cos_q=cos_q,
                    sin_q=sin_q,
                    sdpa_mask=sdpa_mask,
                    is_causal=True,
                    key_valid=key_valid,
                    use_cache=use_cache,
                )
                if use_cache and kv is not None:
                    new_caches.append(kv)
            return self._finalize(hidden, labels, new_caches, use_cache)

        slot_lens = [int(s.shape[1]) for s in raw_slots]
        m_len = sum(slot_lens)
        full_valid_base: Tensor | None = None
        if has_padding:
            assert text_valid_base is not None
            mod_valids = [torch.ones((bsz, k_i), dtype=torch.bool, device=embed_dev) for k_i in slot_lens]
            full_valid_base = self._splice_sequence_slots(text_valid_base, mod_valids, resolved_positions)

        full_pos = torch.arange(t_len + m_len, device=rotary_dev).unsqueeze(0).expand(bsz, -1)
        text_pos_contig = torch.arange(t_len, device=rotary_dev).unsqueeze(0).expand(bsz, -1)
        cos_lower_ref, sin_lower_ref = rotary_emb(h_rot_ref, text_pos_contig)
        text_valid_rot = self._move_optional(text_valid_base, rotary_dev)
        full_valid_rot = self._move_optional(full_valid_base, rotary_dev)
        lower_mask_ref = (
            _build_sdpa_mask(text_pos_contig, text_pos_contig, text_valid_rot, dtype=hidden.dtype)
            if has_padding
            else None
        )

        lower_rot_cache: dict[torch.device, tuple[Tensor, Tensor]] = {rotary_dev: (cos_lower_ref, sin_lower_ref)}
        lower_mask_cache: dict[torch.device, Tensor] = {} if lower_mask_ref is None else {rotary_dev: lower_mask_ref}
        text_valid_cache: dict[torch.device, Tensor] = {} if text_valid_base is None else {embed_dev: text_valid_base}
        full_valid_cache: dict[torch.device, Tensor] = {} if full_valid_base is None else {embed_dev: full_valid_base}

        mode = self.config.mode
        split = self.config.split_layer
        proj_dev = self.projector_device()

        if mode in ("layer0", "b1_mid"):
            mod_cat = torch.cat([self._move_tensor(s, proj_dev) for s in raw_slots], dim=1)
            proj_cat = self.projector(mod_cat).to(dtype=hidden.dtype)
            proj_slots = list(torch.split(proj_cat, slot_lens, dim=1))
            cos_full_ref, sin_full_ref = rotary_emb(h_rot_ref, full_pos)
            upper_mask_ref = (
                _build_sdpa_mask(full_pos, full_pos, full_valid_rot, dtype=hidden.dtype) if has_padding else None
            )
            full_rot_cache: dict[torch.device, tuple[Tensor, Tensor]] = {rotary_dev: (cos_full_ref, sin_full_ref)}
            upper_mask_cache: dict[torch.device, Tensor] = (
                {} if upper_mask_ref is None else {rotary_dev: upper_mask_ref}
            )

            for idx, layer in enumerate(layers):
                layer_dev = self.layer_device(idx)
                hidden = self._move_tensor(hidden, layer_dev)
                if idx == split:
                    mod_devs = [self._move_tensor(s, layer_dev) for s in proj_slots]
                    hidden = self._splice_sequence_slots(hidden, mod_devs, resolved_positions)
                if idx < split:
                    cos_q, sin_q = _cache_pair_per_dev(lower_rot_cache, (cos_lower_ref, sin_lower_ref), layer_dev)
                    sdpa_mask = (
                        None
                        if lower_mask_ref is None
                        else _cache_per_dev(lower_mask_cache, lower_mask_ref, layer_dev)
                    )
                    key_valid = (
                        None
                        if text_valid_base is None
                        else _cache_per_dev(text_valid_cache, text_valid_base, layer_dev)
                    )
                else:
                    cos_q, sin_q = _cache_pair_per_dev(full_rot_cache, (cos_full_ref, sin_full_ref), layer_dev)
                    sdpa_mask = (
                        None
                        if upper_mask_ref is None
                        else _cache_per_dev(upper_mask_cache, upper_mask_ref, layer_dev)
                    )
                    key_valid = (
                        None
                        if full_valid_base is None
                        else _cache_per_dev(full_valid_cache, full_valid_base, layer_dev)
                    )
                hidden, kv = self._run_decoder_layer(
                    layer,
                    hidden,
                    cos_q=cos_q,
                    sin_q=sin_q,
                    sdpa_mask=sdpa_mask,
                    is_causal=True,
                    key_valid=key_valid,
                    use_cache=use_cache,
                )
                if use_cache and kv is not None:
                    new_caches.append(kv)

            text_hidden = self._strip_sequence_slots(hidden, resolved_positions, slot_lens, t_len)
            return self._finalize(text_hidden, labels, new_caches, use_cache)

        # mode == "b2_kv": project (K, V) pairs once and dispatch each pair to its target layer device.
        if len(raw_slots) != 1:
            raise NotImplementedError("multi-slot insert_positions is only supported for layer0 and b1_mid modes")
        insert_pos = resolved_positions[0]
        raw_kv_pairs = self.projector(self._move_tensor(raw_slots[0], proj_dev))
        kv_pairs = [(k.to(dtype=hidden.dtype), v.to(dtype=hidden.dtype)) for k, v in raw_kv_pairs]
        modal_pos = full_pos[:, insert_pos : insert_pos + m_len]
        text_pos_shifted = torch.cat((full_pos[:, :insert_pos], full_pos[:, insert_pos + m_len :]), dim=1)
        cos_shifted_ref, sin_shifted_ref = rotary_emb(h_rot_ref, text_pos_shifted)
        cos_modal_ref, sin_modal_ref = rotary_emb(h_rot_ref, modal_pos)
        upper_b2_mask_ref = _build_sdpa_mask(text_pos_shifted, full_pos, full_valid_rot, dtype=hidden.dtype)

        shifted_rot_cache: dict[torch.device, tuple[Tensor, Tensor]] = {rotary_dev: (cos_shifted_ref, sin_shifted_ref)}
        modal_rot_cache: dict[torch.device, tuple[Tensor, Tensor]] = {rotary_dev: (cos_modal_ref, sin_modal_ref)}
        upper_b2_mask_cache: dict[torch.device, Tensor] = {rotary_dev: upper_b2_mask_ref}

        for idx, layer in enumerate(layers):
            layer_dev = self.layer_device(idx)
            hidden = self._move_tensor(hidden, layer_dev)
            if idx < split:
                cos_q, sin_q = _cache_pair_per_dev(lower_rot_cache, (cos_lower_ref, sin_lower_ref), layer_dev)
                sdpa_mask = (
                    None if lower_mask_ref is None else _cache_per_dev(lower_mask_cache, lower_mask_ref, layer_dev)
                )
                key_valid = (
                    None
                    if text_valid_base is None
                    else _cache_per_dev(text_valid_cache, text_valid_base, layer_dev)
                )
                hidden, kv = self._run_decoder_layer(
                    layer,
                    hidden,
                    cos_q=cos_q,
                    sin_q=sin_q,
                    sdpa_mask=sdpa_mask,
                    is_causal=True,
                    key_valid=key_valid,
                    use_cache=use_cache,
                )
            else:
                cos_q, sin_q = _cache_pair_per_dev(shifted_rot_cache, (cos_shifted_ref, sin_shifted_ref), layer_dev)
                cos_m, sin_m = _cache_pair_per_dev(modal_rot_cache, (cos_modal_ref, sin_modal_ref), layer_dev)
                sdpa_mask = _cache_per_dev(upper_b2_mask_cache, upper_b2_mask_ref, layer_dev)
                key_valid = (
                    None
                    if full_valid_base is None
                    else _cache_per_dev(full_valid_cache, full_valid_base, layer_dev)
                )
                mk_raw, mv_raw = kv_pairs[idx - split]
                modal_kv = (self._move_tensor(mk_raw, layer_dev), self._move_tensor(mv_raw, layer_dev))
                hidden, kv = self._run_decoder_layer(
                    layer,
                    hidden,
                    cos_q=cos_q,
                    sin_q=sin_q,
                    sdpa_mask=sdpa_mask,
                    is_causal=False,
                    key_valid=key_valid,
                    modal_kv=modal_kv,
                    cos_m=cos_m,
                    sin_m=sin_m,
                    insert_pos=insert_pos,
                    use_cache=use_cache,
                )
            if use_cache and kv is not None:
                new_caches.append(kv)

        return self._finalize(hidden, labels, new_caches, use_cache)
