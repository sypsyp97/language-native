"""Native-HF b1_mid injection for modern full/sliding-attention causal LMs.

This wrapper drives real HF decoder layers instead of decomposing attention. It is
intended for standard ``.model`` causal-LM stacks such as Olmo3 (interleaved
sliding/full attention) and SmolLM3 (mixed RoPE/NoPE layers), including configs
whose default is ``use_cache=False``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask

try:
    from transformers.masking_utils import create_sliding_window_causal_mask
except ImportError:  # older transformers exposed sliding logic through create_causal_mask
    create_sliding_window_causal_mask = None

from language_native.splicing.base import CedConfig

__all__ = [
    "NativeHFCompatReport",
    "inspect_native_hf_compatibility",
    "CedNativeHFMultimodalLM",
    "verify_native_hf_forward_parity",
]


def _cache_kwarg(fn: Any) -> str:
    params = inspect.signature(fn).parameters
    if "cache" in params:
        return "cache"
    if "past_key_values" in params:
        return "past_key_values"
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return "cache"
    raise NotImplementedError(
        f"{getattr(fn, '__qualname__', fn)} accepts neither cache= nor past_key_values="
    )


@dataclass
class NativeHFCompatReport:
    compatible: bool
    model_type: str
    num_layers: int
    layer_types: list[str] = field(default_factory=list)
    split_boundary_type: str | None = None
    reasons: list[str] = field(default_factory=list)


def unwrap_native_hf_text_lm(base_lm: nn.Module) -> tuple[nn.Module, nn.Module]:
    inner = getattr(base_lm, "model", None)
    lm_head = getattr(base_lm, "lm_head", None)
    if inner is None or getattr(inner, "layers", None) is None or lm_head is None:
        raise NotImplementedError(
            f"{type(base_lm).__name__} lacks standard .model.layers and .lm_head structure"
        )
    return inner, lm_head


def inspect_native_hf_compatibility(base_lm: nn.Module, split_layer: int) -> NativeHFCompatReport:
    reasons: list[str] = []
    model_type = str(getattr(getattr(base_lm, "config", None), "model_type", ""))
    try:
        text, lm_head = unwrap_native_hf_text_lm(base_lm)
    except NotImplementedError as exc:
        return NativeHFCompatReport(False, model_type, 0, reasons=[str(exc)])
    layers = text.layers
    layer_types = list(getattr(text.config, "layer_types", []) or [])
    if not layer_types:
        layer_types = ["full_attention"] * len(layers)
    if len(layer_types) != len(layers):
        reasons.append(f"layer_types length {len(layer_types)} != num layers {len(layers)}")
    bad = sorted(set(layer_types) - {"full_attention", "sliding_attention"})
    if bad:
        reasons.append(f"unsupported layer types {bad}; expected full_attention/sliding_attention")
    if not (1 <= int(split_layer) < len(layers)):
        reasons.append(f"split_layer={split_layer} out of range (1..{len(layers) - 1})")
    for name in ("embed_tokens", "norm", "rotary_emb"):
        if getattr(text, name, None) is None:
            reasons.append(f"text model missing {name}")
    if lm_head is None:
        reasons.append("lm_head missing")
    for idx, layer in enumerate(layers):
        if getattr(layer, "self_attn", None) is None:
            reasons.append(f"layer {idx} lacks self_attn")
            break
    if getattr(text.config, "partial_rotary_factor", 1.0) != 1.0:
        reasons.append("partial_rotary_factor != 1.0 is unsupported")
    boundary = layer_types[split_layer] if layer_types and split_layer < len(layer_types) else None
    return NativeHFCompatReport(
        compatible=not reasons,
        model_type=model_type,
        num_layers=len(layers),
        layer_types=layer_types,
        split_boundary_type=boundary,
        reasons=reasons,
    )


class CedNativeHFMultimodalLM(nn.Module):
    """b1_mid modality splice using native HF decoder layers and ``DynamicCache``."""

    def __init__(self, base_lm: nn.Module, config: CedConfig, *, projector: nn.Module | None = None) -> None:
        super().__init__()
        if config.mode != "b1_mid":
            raise ValueError(f"CedNativeHFMultimodalLM supports mode='b1_mid' only, got {config.mode!r}")
        report = inspect_native_hf_compatibility(base_lm, config.split_layer)
        if not report.compatible:
            raise NotImplementedError(
                "CedNativeHFMultimodalLM cannot wrap "
                f"{getattr(getattr(base_lm, 'config', None), 'model_type', '?')}: " + "; ".join(report.reasons)
            )
        self.base_lm = base_lm
        self.config = config
        self.compatibility_report = report
        self.text_lm, self.lm_head = unwrap_native_hf_text_lm(base_lm)
        self.projector = projector if projector is not None else nn.Identity()
        self._split = int(config.split_layer)
        self._n_layers = len(self.text_lm.layers)
        self._mask_key_causal = _cache_kwarg(create_causal_mask)
        self._mask_key_sliding = (
            _cache_kwarg(create_sliding_window_causal_mask)
            if create_sliding_window_causal_mask is not None
            else self._mask_key_causal
        )
        self._layer_cache_keys = [_cache_kwarg(layer.forward) for layer in self.text_lm.layers]
        self._rotary_has_layer_type = "layer_type" in inspect.signature(self.text_lm.rotary_emb.forward).parameters
        self.eval()

    def _layer_type(self, idx: int) -> str:
        types = self.compatibility_report.layer_types
        return str(types[idx]) if idx < len(types) else "full_attention"

    def _new_cache(self) -> Cache:
        return DynamicCache(config=self.text_lm.config)

    def _rotary(self, hidden: Tensor, position_ids: Tensor, layer_type: str) -> tuple[Tensor, Tensor]:
        if self._rotary_has_layer_type:
            return self.text_lm.rotary_emb(hidden, position_ids, layer_type)
        return self.text_lm.rotary_emb(hidden, position_ids)

    def _mask_for_layer(
        self,
        idx: int,
        hidden: Tensor,
        attention_mask: Tensor | None,
        cache: Cache,
        position_ids: Tensor,
    ) -> Tensor | None:
        sliding = self._layer_type(idx) == "sliding_attention" and create_sliding_window_causal_mask is not None
        fn = create_sliding_window_causal_mask if sliding else create_causal_mask
        key = self._mask_key_sliding if sliding else self._mask_key_causal
        kw = dict(
            config=self.text_lm.config,
            inputs_embeds=hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            layer_idx=idx,
        )
        kw[key] = cache
        return fn(**kw)

    def _run_layer(
        self,
        idx: int,
        hidden: Tensor,
        *,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None,
        position_ids: Tensor,
        cache: Cache,
        use_cache: bool,
    ) -> Tensor:
        out = self.text_lm.layers[idx](
            hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            **{self._layer_cache_keys[idx]: cache},
            use_cache=use_cache,
        )
        return out[0] if isinstance(out, tuple) else out

    def _positions(self, start: int, length: int, bsz: int, device: torch.device) -> Tensor:
        return torch.arange(start, start + length, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

    def _loss(self, logits: Tensor, labels: Tensor | None) -> Tensor | None:
        if labels is None:
            return None
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100
        )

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
        text = self.text_lm
        bsz, t_len = input_ids.shape

        if modality_tokens is None and past_key_values is None and not use_cache:
            out = self.base_lm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = out.logits
            return {"logits": logits, "loss": self._loss(logits, labels), "past_key_values": None}

        if modality_tokens is not None and past_key_values is not None:
            raise ValueError("cannot pass both modality_tokens and past_key_values")
        cache = past_key_values if past_key_values is not None else self._new_cache()

        if past_key_values is not None:
            hidden = text.embed_tokens(input_ids)
            cur_valid = (
                torch.ones((bsz, t_len), dtype=torch.bool, device=hidden.device)
                if attention_mask is None
                else attention_mask[:, -t_len:].bool().to(hidden.device)
            )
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
                offset = int(cache.get_seq_length(idx))
                pos = self._positions(offset, t_len, bsz, hidden.device)
                pe = self._rotary(hidden, pos, self._layer_type(idx))
                seg_valid = seg_lower if idx < self._split else seg_upper
                mask = self._mask_for_layer(idx, hidden, seg_valid, cache, pos)
                hidden = self._run_layer(
                    idx, hidden, position_embeddings=pe, attention_mask=mask,
                    position_ids=pos, cache=cache, use_cache=use_cache,
                )
            cache.ced_seg_valid = (seg_lower, seg_upper, lower_len + t_len, upper_len + t_len)
            logits = self.lm_head(text.norm(hidden))
            return {"logits": logits, "loss": self._loss(logits, labels), "past_key_values": cache if use_cache else None}

        text_valid = None if attention_mask is None else attention_mask.bool().to(input_ids.device)
        hidden = text.embed_tokens(input_ids)
        m_len = 0 if modality_tokens is None else int(modality_tokens.shape[1])
        if modality_tokens is not None and (modality_tokens.ndim != 3 or modality_tokens.shape[0] != bsz):
            raise ValueError(
                f"modality_tokens batch mismatch: expected ({bsz}, M, D), got {tuple(modality_tokens.shape)}"
            )
        if m_len > 0 and (isinstance(insert_pos, bool) or not isinstance(insert_pos, int) or not (0 <= insert_pos <= t_len)):
            raise ValueError(f"insert_pos must satisfy 0 <= insert_pos <= {t_len}, got {insert_pos!r}")

        pos_lo = self._positions(0, t_len, bsz, hidden.device)
        for idx in range(self._split):
            pe = self._rotary(hidden, pos_lo, self._layer_type(idx))
            hidden = self._run_layer(
                idx, hidden, position_embeddings=pe,
                attention_mask=self._mask_for_layer(idx, hidden, text_valid, cache, pos_lo),
                position_ids=pos_lo, cache=cache, use_cache=use_cache,
            )

        full_valid = text_valid
        if m_len > 0:
            mod_emb = self.projector(modality_tokens).to(dtype=hidden.dtype, device=hidden.device)
            hidden = torch.cat((hidden[:, :insert_pos], mod_emb, hidden[:, insert_pos:]), dim=1)
            if text_valid is not None:
                mod_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=hidden.device)
                full_valid = torch.cat((text_valid[:, :insert_pos], mod_valid, text_valid[:, insert_pos:]), dim=1)

        t_full = t_len + m_len
        pos_hi = self._positions(0, t_full, bsz, hidden.device)
        for idx in range(self._split, self._n_layers):
            pe = self._rotary(hidden, pos_hi, self._layer_type(idx))
            hidden = self._run_layer(
                idx, hidden, position_embeddings=pe,
                attention_mask=self._mask_for_layer(idx, hidden, full_valid, cache, pos_hi),
                position_ids=pos_hi, cache=cache, use_cache=use_cache,
            )

        # The segment validity history travels with the cache, so a deepcopied cache decodes like the original.
        # Layout: (lower validity, upper validity, lower cached length, upper cached length).
        cache.ced_seg_valid = (text_valid, full_valid, t_len, t_full)
        text_hidden = torch.cat((hidden[:, :insert_pos], hidden[:, insert_pos + m_len :]), dim=1) if m_len else hidden
        logits = self.lm_head(text.norm(text_hidden))
        return {"logits": logits, "loss": self._loss(logits, labels), "past_key_values": cache if use_cache else None}


def _native_cache(out: Any) -> Cache:
    cache = getattr(out, "cache", None)
    if cache is None:
        cache = getattr(out, "past_key_values", None)
    if cache is None:
        raise RuntimeError("native forward did not return a cache")
    return cache


def _call_native(base_lm: nn.Module, **kwargs: Any) -> Any:
    key = _cache_kwarg(base_lm.forward)
    if "cache" in kwargs and key != "cache":
        kwargs["past_key_values"] = kwargs.pop("cache")
    return base_lm(**kwargs)


@torch.inference_mode()
def verify_native_hf_forward_parity(
    base_lm: nn.Module,
    config: CedConfig,
    projector: nn.Module | None = None,
    input_ids: Tensor | None = None,
    attention_mask: Tensor | None = None,
    decode_steps: int = 2,
    atol: float = 1e-4,
    rtol: float = 0.0,
) -> dict[str, float | int]:
    """Run the empty-injection manual path against native HF prefill and teacher-forced decode."""
    wrapped = CedNativeHFMultimodalLM(base_lm, config, projector=projector)
    if input_ids is None:
        vocab = int(base_lm.config.vocab_size)
        input_ids = torch.randint(0, vocab, (2, 7), generator=torch.Generator().manual_seed(19))
    model_device = next(base_lm.parameters()).device
    input_ids = input_ids.to(model_device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(model_device)
    empty = torch.empty(
        (input_ids.shape[0], 0, int(config.modality_dim)), dtype=torch.float32, device=input_ids.device
    )
    native = _call_native(base_lm, input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    got = wrapped(input_ids, attention_mask=attention_mask, modality_tokens=empty, use_cache=True)
    diffs = [float((got["logits"] - native.logits).abs().max())]
    ncache = _native_cache(native)
    wcache = got["past_key_values"]
    for step in range(int(decode_steps)):
        tok = input_ids[:, step % input_ids.shape[1] : step % input_ids.shape[1] + 1]
        native = _call_native(base_lm, input_ids=tok, attention_mask=None, cache=ncache, use_cache=True)
        got = wrapped(tok, past_key_values=wcache, use_cache=True)
        diffs.append(float((got["logits"] - native.logits).abs().max()))
        ncache = _native_cache(native)
        wcache = got["past_key_values"]
    if not all(math.isfinite(v) for v in diffs):
        raise ValueError(f"native HF parity produced non-finite diff(s): {diffs!r}")
    max_diff = max(diffs, default=0.0)
    if not (max_diff <= float(atol) + float(rtol) * float(native.logits.abs().max())):
        raise AssertionError(f"native HF parity failed: max_abs_diff={max_diff} atol={atol} rtol={rtol}")
    return {"max_abs_diff": max_diff, "decode_steps": int(decode_steps)}
