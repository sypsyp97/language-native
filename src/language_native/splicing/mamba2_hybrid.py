"""b1_mid modality injection for native HF Nemotron-H (Mamba2 / attention / MLP) hybrid backbones.

Drives the native ``transformers.models.nemotron_h`` decoder blocks (no remote code, no
``mamba-ssm``) under one native ``DynamicCache``. Nemotron-H attention uses no rotary
embedding, so only masks and per-layer cache offsets change across the splice:

    - layers[0:split_layer] consume text tokens only,
    - projected modality tokens are spliced at insert_pos before layers[split_layer:],
    - later layers see the spliced sequence: their KV length and Mamba conv/SSM state
      include the M modality positions,
    - logits are returned for text positions only.

Mamba layers advance through the native mixer, so a multi-token cached continuation
updates the conv window and SSM state with every new token, and padded positions are
zeroed by the native recurrent mask before they can enter the state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from typing import Any
import weakref

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

from language_native.splicing.base import CedConfig
from language_native.splicing.sharded_frontier import get_module_device

SUPPORTED_BLOCK_TYPES = ("linear_attention", "full_attention", "mlp", "moe")


def _cache_kwarg(fn: Any) -> str:
    """Name of the cache argument of ``fn``: ``cache=`` (newer) or ``past_key_values=`` (5.20.x)."""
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
class NemotronCompatReport:
    compatible: bool
    model_type: str
    num_layers: int
    layer_types: list[str] = field(default_factory=list)
    split_boundary_type: str | None = None
    reasons: list[str] = field(default_factory=list)


def unwrap_nemotron_text_lm(base_lm: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return ``(model, lm_head)`` for a native ``NemotronHForCausalLM``."""
    model_type = getattr(getattr(base_lm, "config", None), "model_type", None)
    if model_type != "nemotron_h":
        raise NotImplementedError(f"expected model_type='nemotron_h', got {model_type!r}")
    model = getattr(base_lm, "model", None)
    lm_head = getattr(base_lm, "lm_head", None)
    if model is None or lm_head is None:
        raise NotImplementedError(
            f"unwrap_nemotron_text_lm cannot decompose {type(base_lm).__name__}: need native .model and .lm_head "
            "(load with trust_remote_code=False)"
        )
    missing = [name for name in ("embeddings", "layers", "norm_f") if getattr(model, name, None) is None]
    if missing:
        raise NotImplementedError(f"NemotronH model missing required attributes: {', '.join(missing)}")
    return model, lm_head


def inspect_nemotron_compatibility(base_lm: nn.Module, split_layer: int) -> NemotronCompatReport:
    """Verify the LM is a native NemotronH stack built only from block types this wrapper drives."""
    model_type = str(getattr(getattr(base_lm, "config", None), "model_type", ""))
    try:
        model, _lm_head = unwrap_nemotron_text_lm(base_lm)
    except NotImplementedError as exc:
        return NemotronCompatReport(False, model_type, 0, reasons=[str(exc)])
    reasons: list[str] = []
    layers = model.layers
    n_layers = len(layers)
    layer_types = [str(t) for t in (getattr(model.config, "layers_block_type", None) or [])]
    if len(layer_types) != n_layers:
        reasons.append(f"layers_block_type has {len(layer_types)} entries for {n_layers} layers")
    bad = sorted({lt for lt in layer_types if lt not in SUPPORTED_BLOCK_TYPES})
    if bad:
        reasons.append(f"unsupported layer types {bad}; expected subset of {list(SUPPORTED_BLOCK_TYPES)}")
    for i, lt in enumerate(layer_types[:n_layers]):
        block_type = getattr(layers[i], "block_type", None)
        if block_type != lt:
            reasons.append(f"layers[{i}].block_type={block_type!r} != layers_block_type[{i}]={lt!r}")
    if isinstance(split_layer, bool) or not isinstance(split_layer, int) or not (1 <= split_layer < n_layers):
        reasons.append(f"split_layer={split_layer!r} out of range (1..{max(0, n_layers - 1)})")
    boundary = (
        layer_types[split_layer]
        if isinstance(split_layer, int) and not isinstance(split_layer, bool) and 0 <= split_layer < len(layer_types)
        else None
    )
    return NemotronCompatReport(not reasons, model_type, n_layers, layer_types, boundary, reasons)


@dataclass
class _SegmentState:
    """Per-cache splice bookkeeping: 2D validity masks and expected lengths of both segments."""

    lower_valid: Tensor | None
    upper_valid: Tensor | None
    lower_len: int
    upper_len: int


class CedNemotronMultimodalLM(nn.Module):
    """b1_mid modality splice for native HF NemotronH hybrid decoder stacks.

    Forward contract mirrors CedMultimodalLM / CedHybridMultimodalLM:
        out = ced(input_ids, attention_mask, modality_tokens, insert_pos, past_key_values, use_cache)
    ``past_key_values`` is a native ``DynamicCache`` created by this wrapper's prefill.
    A cache that was ``reset()`` (or advanced elsewhere) is rejected on the next decode.
    """

    def __init__(self, base_lm: nn.Module, config: CedConfig, *, projector: nn.Module | None = None) -> None:
        super().__init__()
        if config.mode != "b1_mid":
            raise ValueError(f"CedNemotronMultimodalLM supports mode='b1_mid' only, got {config.mode!r}")
        report = inspect_nemotron_compatibility(base_lm, config.split_layer)
        if not report.compatible:
            raise NotImplementedError("CedNemotronMultimodalLM cannot wrap model: " + "; ".join(report.reasons))
        self.base_lm = base_lm
        self.config = config
        self.compatibility_report = report
        self.text_lm, self.lm_head = unwrap_nemotron_text_lm(base_lm)
        self.projector = projector if projector is not None else nn.Identity()
        self._split = int(config.split_layer)
        self._n_layers = len(self.text_lm.layers)
        self._layer_types = list(report.layer_types)
        self._mask_key_causal = _cache_kwarg(create_causal_mask)
        self._mask_key_recurrent = _cache_kwarg(create_recurrent_attention_mask)
        self._layer_cache_keys = [_cache_kwarg(layer.forward) for layer in self.text_lm.layers]
        self._state_by_cache: weakref.WeakKeyDictionary[Cache, _SegmentState] = weakref.WeakKeyDictionary()
        self.eval()

    # ---- helpers -----------------------------------------------------------

    def _new_cache(self) -> Cache:
        return DynamicCache(config=self.text_lm.config)

    def _mask_for_layer(
        self, idx: int, hidden: Tensor, valid: Tensor | None, cache: Cache, position_ids: Tensor
    ) -> Tensor | None:
        """Native per-layer mask; layer_idx matters because KV lengths differ across the splice."""
        lt = self._layer_types[idx]
        if lt in ("mlp", "moe"):
            return None
        kw: dict[str, Any] = dict(
            config=self.text_lm.config, inputs_embeds=hidden, attention_mask=valid, position_ids=position_ids
        )
        if lt == "full_attention":
            kw[self._mask_key_causal] = cache
            return create_causal_mask(**kw, layer_idx=idx)
        kw[self._mask_key_recurrent] = cache
        return create_recurrent_attention_mask(**kw)

    def _run_layers(
        self,
        lo: int,
        hi: int,
        hidden: Tensor,
        *,
        offset: int,
        valid: Tensor | None,
        cache: Cache,
        use_cache: bool,
    ) -> Tensor:
        """Run blocks [lo, hi) on a segment whose first new position is ``offset`` (native position_ids)."""
        position_ids = torch.arange(offset, offset + hidden.shape[1], device=hidden.device).unsqueeze(0)
        for idx in range(lo, hi):
            layer = self.text_lm.layers[idx]
            layer_dev = get_module_device(layer)
            if hidden.device != layer_dev:
                hidden = hidden.to(layer_dev)
            if position_ids.device != layer_dev:
                position_ids = position_ids.to(layer_dev)
            valid_dev = valid.to(layer_dev) if (valid is not None and valid.device != layer_dev) else valid
            mask = self._mask_for_layer(idx, hidden, valid_dev, cache, position_ids)
            out = layer(
                hidden,
                attention_mask=mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **{self._layer_cache_keys[idx]: cache},
            )
            hidden = out[0] if isinstance(out, tuple) else out
        return hidden

    def _check_cache_in_sync(self, cache: Cache, state: _SegmentState) -> None:
        """Reject a cache whose per-layer state no longer matches what this wrapper prefilled."""
        for idx, lt in enumerate(self._layer_types):
            expected = state.lower_len if idx < self._split else state.upper_len
            if lt == "full_attention":
                have = int(cache.get_seq_length(idx))
                if have != expected:
                    raise ValueError(
                        f"cache layer {idx} holds {have} positions, wrapper expects {expected}; "
                        "the cache was reset or advanced outside this wrapper - prefill again"
                    )
            elif lt == "linear_attention" and not cache.has_previous_state(idx):
                raise ValueError(
                    f"cache layer {idx} has no Mamba state; the cache was reset - prefill again"
                )

    def _finish(self, hidden: Tensor, labels: Tensor | None, cache: Cache, use_cache: bool) -> dict[str, object]:
        norm_dev = get_module_device(self.text_lm.norm_f)
        if hidden.device != norm_dev:
            hidden = hidden.to(norm_dev)
        normed = self.text_lm.norm_f(hidden)
        head_dev = get_module_device(self.lm_head)
        if normed.device != head_dev:
            normed = normed.to(head_dev)
        logits = self.lm_head(normed)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].float().transpose(1, 2), labels[:, 1:].to(logits.device), ignore_index=-100
            )
        return {"logits": logits, "loss": loss, "past_key_values": cache if use_cache else None}

    # ---- forward -----------------------------------------------------------

    @torch.inference_mode()
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        modality_tokens: Tensor | None = None,
        insert_pos: int = 0,
        labels: Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool = False,
    ) -> dict[str, object]:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
        bsz, t_len = input_ids.shape
        device = input_ids.device

        # Pure-text fast path: delegate to the native model for exact parity.
        if modality_tokens is None and past_key_values is None and not use_cache:
            out = self.base_lm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = out.logits if hasattr(out, "logits") else out[0]
            loss = None
            if labels is not None:
                loss = F.cross_entropy(
                    logits[:, :-1, :].float().transpose(1, 2), labels[:, 1:].to(logits.device), ignore_index=-100
                )
            return {"logits": logits, "loss": loss, "past_key_values": None}

        if modality_tokens is not None and past_key_values is not None:
            raise ValueError("cannot pass both modality_tokens and past_key_values")

        # ---- cached continuation (one or more new tokens) ------------------
        if past_key_values is not None:
            cache = past_key_values
            state = self._state_by_cache.get(cache)
            if state is None:
                raise ValueError("past_key_values was not created by this wrapper's prefill; cannot decode safely")
            self._check_cache_in_sync(cache, state)
            cur_valid = (
                torch.ones((bsz, t_len), dtype=torch.bool, device=device)
                if attention_mask is None
                else attention_mask[:, -t_len:].bool().to(device)
            )
            # Extend the segment masks with this step's positions before any layer mask is built.
            def _extend(prev: Tensor | None, prev_len: int) -> Tensor | None:
                if prev is None:
                    if attention_mask is None:
                        return None
                    prev = torch.ones((bsz, prev_len), dtype=torch.bool, device=device)
                return torch.cat((prev, cur_valid), dim=1)

            lower_valid = _extend(state.lower_valid, state.lower_len)
            upper_valid = _extend(state.upper_valid, state.upper_len)
            emb_dev = get_module_device(self.text_lm.embeddings)
            hidden = self.text_lm.embeddings(input_ids.to(emb_dev) if input_ids.device != emb_dev else input_ids)
            hidden = self._run_layers(
                0, self._split, hidden, offset=state.lower_len, valid=lower_valid, cache=cache, use_cache=use_cache
            )
            hidden = self._run_layers(
                self._split, self._n_layers, hidden,
                offset=state.upper_len, valid=upper_valid, cache=cache, use_cache=use_cache,
            )
            self._state_by_cache[cache] = _SegmentState(
                lower_valid, upper_valid, state.lower_len + t_len, state.upper_len + t_len
            )
            return self._finish(hidden, labels, cache, use_cache)

        # ---- prefill -------------------------------------------------------
        m_len = 0 if modality_tokens is None else int(modality_tokens.shape[1])
        if modality_tokens is not None and (modality_tokens.ndim != 3 or modality_tokens.shape[0] != bsz):
            raise ValueError(
                f"modality_tokens batch mismatch: expected ({bsz}, M, D), got {tuple(modality_tokens.shape)}"
            )
        if m_len > 0 and (
            isinstance(insert_pos, bool) or not isinstance(insert_pos, int) or not (0 <= insert_pos <= t_len)
        ):
            raise ValueError(f"insert_pos must satisfy 0 <= insert_pos <= {t_len}, got {insert_pos!r}")

        cache = self._new_cache()
        text_valid = None if attention_mask is None else attention_mask.bool().to(device)
        emb_dev = get_module_device(self.text_lm.embeddings)
        hidden = self.text_lm.embeddings(input_ids.to(emb_dev) if input_ids.device != emb_dev else input_ids)
        hidden = self._run_layers(0, self._split, hidden, offset=0, valid=text_valid, cache=cache, use_cache=use_cache)

        full_valid = text_valid
        if m_len > 0:
            proj_params = list(self.projector.parameters())
            proj_dev = proj_params[0].device if proj_params else hidden.device
            mod_in = modality_tokens.to(proj_dev) if modality_tokens.device != proj_dev else modality_tokens
            mod_emb = self.projector(mod_in).to(dtype=hidden.dtype, device=hidden.device)
            hidden = torch.cat((hidden[:, :insert_pos], mod_emb, hidden[:, insert_pos:]), dim=1)
            if text_valid is not None:
                mod_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)
                full_valid = torch.cat((text_valid[:, :insert_pos], mod_valid, text_valid[:, insert_pos:]), dim=1)

        hidden = self._run_layers(
            self._split, self._n_layers, hidden, offset=0, valid=full_valid, cache=cache, use_cache=use_cache
        )
        self._state_by_cache[cache] = _SegmentState(text_valid, full_valid, t_len, t_len + m_len)

        if m_len > 0:
            hidden = torch.cat((hidden[:, :insert_pos], hidden[:, insert_pos + m_len :]), dim=1)
        return self._finish(hidden, labels, cache, use_cache)
