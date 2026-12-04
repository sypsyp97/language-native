"""b1_mid mid-layer modality injection for Qwen3.5 hybrid GatedDeltaNet:FullAttn backbones.

Qwen3.5 alternates `linear_attention` (GatedDeltaNet; conv_state + recurrent_state)
and `full_attention` (KV cache) decoder layers. The standard ShardedCedMultimodalLM
path only understands per-layer (K, V) tuples, so hybrid models need a wrapper that
runs the *native* HF decoder layers under a native HF Cache (DynamicCache /
HybridCache) so both cache families advance exactly as in HF greedy decode.

Semantics follow CedMultimodalLM mode="b1_mid":
    - layers[0:split_layer] consume text tokens only,
    - projected modality tokens are spliced at insert_pos before layers[split_layer:],
    - suffix text positions shift right by M for position ids and for every later
      layer's state (full-attn KV offsets and GDN conv/recurrent state order),
    - logits are returned for text positions only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import inspect
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

from language_native.splicing.base import CedConfig


def _cache_kwarg(fn: Any) -> str:
    """Detect whether ``fn`` takes the KV cache as ``cache=`` (newer transformers)
    or ``past_key_values=`` (e.g. transformers 5.20.x on local).

    Masking utilities and decoder layer forwards renamed the cache argument across
    5.x releases; passing the wrong name either TypeErrors outright or is silently
    swallowed by ``**kwargs`` (cache never advances). Inspect the real signature.
    """
    params = inspect.signature(fn).parameters
    if "cache" in params:
        return "cache"
    if "past_key_values" in params:
        return "past_key_values"
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return "cache"
    raise NotImplementedError(
        f"{getattr(fn, '__qualname__', fn)} accepts neither cache= nor past_key_values=; "
        "cannot bind the KV cache"
    )


@dataclass
class HybridCompatReport:
    compatible: bool
    model_type: str
    num_layers: int
    layer_types: list[str] = field(default_factory=list)
    split_boundary_type: str | None = None
    reasons: list[str] = field(default_factory=list)


def unwrap_hybrid_text_lm(base_lm: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return (text_model, lm_head) for qwen3_5 / qwen3_5_text (and qwen3_next-style) LMs."""
    model_type = getattr(getattr(base_lm, "config", None), "model_type", "")
    inner = getattr(base_lm, "model", None)
    lm_head = getattr(base_lm, "lm_head", None)
    text = getattr(inner, "language_model", None) if inner is not None else None
    if text is None and inner is not None and getattr(inner, "layers", None) is not None:
        text = inner
    if text is None or lm_head is None or getattr(text, "layers", None) is None:
        raise NotImplementedError(
            f"unwrap_hybrid_text_lm cannot decompose {type(base_lm).__name__} "
            f"(model_type={model_type!r}): need .model.language_model|.model with .layers and .lm_head"
        )
    return text, lm_head


def inspect_hybrid_compatibility(base_lm: nn.Module, split_layer: int) -> HybridCompatReport:
    """Verify the LM is a hybrid linear/full-attention model this wrapper can drive."""
    reasons: list[str] = []
    model_type = str(getattr(getattr(base_lm, "config", None), "model_type", ""))
    try:
        text, lm_head = unwrap_hybrid_text_lm(base_lm)
    except NotImplementedError as exc:
        return HybridCompatReport(False, model_type, 0, reasons=[str(exc)])
    layers = text.layers
    layer_types = list(getattr(text.config, "layer_types", []) or [])
    if not layer_types or len(layer_types) != len(layers):
        reasons.append(f"layer_types missing/mismatched: got {layer_types!r} for {len(layers)} layers")
    allowed = {"linear_attention", "full_attention"}
    bad = sorted({lt for lt in layer_types if lt not in allowed})
    if bad:
        reasons.append(f"unsupported layer types {bad}; expected subset of {sorted(allowed)}")
    if layer_types and "linear_attention" not in set(layer_types):
        reasons.append("no linear_attention layers found; use ShardedCedMultimodalLM for pure full-attention models")
    for i, lt in enumerate(layer_types):
        if getattr(layers[i], "block_type", lt) != lt:
            reasons.append(f"layers[{i}].block_type={getattr(layers[i], 'block_type', None)!r} != layer_types[{i}]={lt!r}")
    if not (0 < split_layer <= len(layers)):
        reasons.append(f"split_layer={split_layer} out of range (1..{len(layers)})")
    if lm_head is None:
        reasons.append("lm_head missing")
    for name in ("embed_tokens", "norm", "rotary_emb"):
        if getattr(text, name, None) is None:
            reasons.append(f"text model missing {name}")
    boundary = layer_types[split_layer] if layer_types and split_layer < len(layer_types) else None
    return HybridCompatReport(
        compatible=not reasons,
        model_type=model_type,
        num_layers=len(layers),
        layer_types=layer_types,
        split_boundary_type=boundary,
        reasons=reasons,
    )


class CedHybridMultimodalLM(nn.Module):
    """b1_mid modality splice for native HF hybrid (GDN + full-attn) decoder stacks.

    Forward contract mirrors CedMultimodalLM:
        out = ced(input_ids, attention_mask, modality_tokens, insert_pos, past_key_values, use_cache)
    ``past_key_values`` is a real transformers ``Cache`` (created here when use_cache
    and none is given); ``out["past_key_values"]`` returns it for the next step.
    """

    def __init__(
        self,
        base_lm: nn.Module,
        config: CedConfig,
        *,
        projector: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if config.mode != "b1_mid":
            raise ValueError(f"CedHybridMultimodalLM supports mode='b1_mid' only, got {config.mode!r}")
        report = inspect_hybrid_compatibility(base_lm, config.split_layer)
        if not report.compatible:
            raise NotImplementedError(
                "CedHybridMultimodalLM cannot wrap "
                f"{getattr(getattr(base_lm, 'config', None), 'model_type', '?')}: " + "; ".join(report.reasons)
            )
        self.base_lm = base_lm
        self.config = config
        self.compatibility_report = report
        self.text_lm, self.lm_head = unwrap_hybrid_text_lm(base_lm)
        self.projector = projector if projector is not None else nn.Identity()
        self._split = int(config.split_layer)
        self._n_layers = len(self.text_lm.layers)
        self._mask_key_causal = _cache_kwarg(create_causal_mask)
        self._mask_key_recurrent = _cache_kwarg(create_recurrent_attention_mask)
        self._layer_cache_keys = [_cache_kwarg(layer.forward) for layer in self.text_lm.layers]
        self.eval()

    # ---- helpers -----------------------------------------------------------

    def _pos_ids_4(self, start: int, t_len: int, bsz: int, device: torch.device) -> tuple[Tensor, Tensor]:
        pos = torch.arange(start, start + t_len, device=device, dtype=torch.long)
        pos4 = pos.view(1, 1, -1).expand(4, bsz, t_len)
        return pos4[1:], pos4[0]

    def _mask_for_layer(
        self,
        idx: int,
        hidden: Tensor,
        attention_mask: Tensor | None,
        cache: Cache,
        text_position_ids: Tensor,
    ) -> Tensor | None:
        """Build this layer's mask; layer_idx is required since past lengths diverge."""
        full = self._layer_type(idx) == "full_attention"
        kw = dict(
            config=self.text_lm.config,
            inputs_embeds=hidden,
            attention_mask=attention_mask,
            position_ids=text_position_ids,
            layer_idx=idx,
        )
        kw[self._mask_key_causal if full else self._mask_key_recurrent] = cache
        if full:
            return create_causal_mask(**kw)
        return create_recurrent_attention_mask(**kw)

    def _run_layer(
        self,
        idx: int,
        hidden: Tensor,
        *,
        position_embeddings: tuple[Tensor, Tensor] | None,
        attention_mask: Tensor | None,
        position_ids: Tensor | None,
        cache: Cache,
        use_cache: bool,
    ) -> Tensor:
        layer = self.text_lm.layers[idx]
        out = layer(
            hidden,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **{self._layer_cache_keys[idx]: cache},
            use_cache=use_cache,
        )
        return out[0] if isinstance(out, tuple) else out

    def _layer_type(self, idx: int) -> str:
        return str(getattr(self.text_lm.layers[idx], "block_type", self.compatibility_report.layer_types[idx]))

    def _new_cache(self) -> Cache:
        return DynamicCache(config=self.text_lm.config)

    # ---- forward -----------------------------------------------------------

    @staticmethod
    def _validate_insert_positions(insert_positions: Sequence[int], n_slots: int, t_len: int) -> list[int]:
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
    def _splice_sequence_slots(base: Tensor, slots: Sequence[Tensor], positions: Sequence[int]) -> Tensor:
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
        past_key_values: Cache | None = None,
        use_cache: bool = False,
        *,
        insert_positions: Sequence[int] | None = None,
    ) -> dict[str, object]:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
        text = self.text_lm
        bsz, t_len = input_ids.shape

        # Pure-text fast path: delegate to the native text model for exact parity.
        if modality_tokens is None and past_key_values is None and not use_cache:
            out = text(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = self.lm_head(out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])
            loss = None
            if labels is not None:
                loss = F.cross_entropy(
                    logits[:, :-1, :].float().transpose(1, 2), labels[:, 1:].to(logits.device),
                    ignore_index=-100,
                )
            return {"logits": logits, "loss": loss, "past_key_values": None}

        if modality_tokens is not None and past_key_values is not None:
            raise ValueError("cannot pass both modality_tokens and past_key_values")

        cache: Cache = past_key_values if past_key_values is not None else self._new_cache()

        # ---- incremental decode step --------------------------------------
        if past_key_values is not None:
            if modality_tokens is not None:
                raise ValueError("modality_tokens not allowed during cached decode")
            hidden = text.embed_tokens(input_ids)
            cur_valid = (
                torch.ones((bsz, t_len), dtype=torch.bool, device=hidden.device)
                if attention_mask is None
                else attention_mask[:, -t_len:].bool().to(hidden.device)
            )
            # Append this step's positions to the cache-owned segment masks BEFORE
            # building any layer mask: every layer of step t must already see the
            # tokens decoded at step t-1, otherwise padded rows drift.
            if not hasattr(cache, "ced_seg_valid"):
                raise ValueError("past_key_values was not created by this wrapper's prefill; cannot decode safely")
            prev_lower, prev_upper, lower_len, upper_len = cache.ced_seg_valid

            # An unmasked prefill stores None; a masked decode then needs all-valid history of the cached length.
            def extend(prev: Tensor | None, prev_len: int) -> Tensor | None:
                if prev is None:
                    if attention_mask is None:
                        return None
                    prev = torch.ones((bsz, prev_len), dtype=torch.bool, device=hidden.device)
                return torch.cat((prev, cur_valid), dim=1)

            seg_lower = extend(prev_lower, lower_len)
            seg_upper = extend(prev_upper, upper_len)
            for idx in range(self._n_layers):
                lt = self._layer_type(idx)
                seg_valid = seg_lower if idx < self._split else seg_upper
                if lt == "full_attention":
                    off = int(cache.get_seq_length(idx))
                    pos3, text_pos = self._pos_ids_4(off, t_len, bsz, hidden.device)
                    pe = text.rotary_emb(hidden, pos3)
                    kw = dict(
                        config=text.config,
                        inputs_embeds=hidden,
                        attention_mask=seg_valid,
                        position_ids=text_pos,
                        layer_idx=idx,
                    )
                    kw[self._mask_key_causal] = cache
                    mask = create_causal_mask(**kw)
                    hidden = self._run_layer(
                        idx, hidden, position_embeddings=pe, attention_mask=mask,
                        position_ids=text_pos, cache=cache, use_cache=use_cache,
                    )
                else:
                    kw = dict(
                        config=text.config,
                        inputs_embeds=hidden,
                        attention_mask=seg_valid,
                        position_ids=None,
                    )
                    kw[self._mask_key_recurrent] = cache
                    mask = create_recurrent_attention_mask(**kw)
                    hidden = self._run_layer(
                        idx, hidden, position_embeddings=None, attention_mask=mask,
                        position_ids=None, cache=cache, use_cache=use_cache,
                    )
            cache.ced_seg_valid = (seg_lower, seg_upper, lower_len + t_len, upper_len + t_len)
            logits = self.lm_head(text.norm(hidden))
            loss = None
            if labels is not None:
                loss = F.cross_entropy(
                    logits[:, :-1, :].float().transpose(1, 2), labels[:, 1:].to(logits.device),
                    ignore_index=-100,
                )
            return {"logits": logits, "loss": loss, "past_key_values": cache if use_cache else None}

        # ---- prefill -------------------------------------------------------
        text_valid = None if attention_mask is None else attention_mask.bool().to(input_ids.device)
        hidden = text.embed_tokens(input_ids)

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
                elif int(modality_tokens.shape[1]) > 0:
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

        slot_lens = [int(s.shape[1]) for s in raw_slots]
        m_len = sum(slot_lens)

        layers = text.layers

        # Phase 1: lower layers over text only.
        pos3_lo, text_pos_lo = self._pos_ids_4(0, t_len, bsz, hidden.device)
        pe_lo = text.rotary_emb(hidden, pos3_lo)
        for idx in range(self._split):
            lt = self._layer_type(idx)
            pe_arg = pe_lo if lt == "full_attention" else None
            pos_arg = text_pos_lo if lt == "full_attention" else None
            hidden = self._run_layer(
                idx, hidden, position_embeddings=pe_arg,
                attention_mask=self._mask_for_layer(idx, hidden, text_valid, cache, text_pos_lo),
                position_ids=pos_arg, cache=cache, use_cache=use_cache,
            )

        # Splice modality tokens (single or multi-slot interleaved).
        full_valid = text_valid
        if m_len > 0:
            proj_dev = next(self.projector.parameters(), hidden).device
            mod_cat = torch.cat([s.to(device=proj_dev) for s in raw_slots], dim=1)
            proj_cat = self.projector(mod_cat).to(dtype=hidden.dtype, device=hidden.device)
            proj_slots = list(torch.split(proj_cat, slot_lens, dim=1))
            hidden = self._splice_sequence_slots(hidden, proj_slots, resolved_positions)
            if text_valid is not None:
                mod_valids = [torch.ones((bsz, k_i), dtype=torch.bool, device=hidden.device) for k_i in slot_lens]
                full_valid = self._splice_sequence_slots(text_valid, mod_valids, resolved_positions)

        # Phase 2: upper layers over the spliced sequence.
        t_full = t_len + m_len
        pos3_hi, text_pos_hi = self._pos_ids_4(0, t_full, bsz, hidden.device)
        pe_hi = text.rotary_emb(hidden, pos3_hi)
        for idx in range(self._split, self._n_layers):
            lt = self._layer_type(idx)
            pe_arg = pe_hi if lt == "full_attention" else None
            pos_arg = text_pos_hi if lt == "full_attention" else None
            hidden = self._run_layer(
                idx, hidden, position_embeddings=pe_arg,
                attention_mask=self._mask_for_layer(idx, hidden, full_valid, cache, text_pos_hi),
                position_ids=pos_arg, cache=cache, use_cache=use_cache,
            )

        # The segment validity history travels with the cache, so a deepcopied cache decodes like the original.
        # Layout: (lower validity, upper validity, lower cached length, upper cached length).
        cache.ced_seg_valid = (text_valid, full_valid, t_len, t_full)

        if m_len > 0:
            text_hidden = self._strip_sequence_slots(hidden, resolved_positions, slot_lens, t_len)
        else:
            text_hidden = hidden
        logits = self.lm_head(text.norm(text_hidden))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].float().transpose(1, 2), labels[:, 1:].to(logits.device),
                ignore_index=-100,
            )
        return {"logits": logits, "loss": loss, "past_key_values": cache if use_cache else None}
