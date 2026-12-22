"""Multimodal splicing interfaces: Layer-0 input injection and B1 mid-layer direct splicing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

__all__ = [
    "CedConfig",
    "ModalityProjector",
    "CedMultimodalLM",
]


def _check_pos_int(name: str, value: object, min_val: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {value!r}")
    return value


@dataclass(frozen=True)
class CedConfig:
    mode: Literal["layer0", "b1_mid"]
    split_layer: int
    modality_dim: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    projector_hidden_dim: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("layer0", "b1_mid"):
            raise ValueError(f"unsupported mode {self.mode!r}")
        _check_pos_int("modality_dim", self.modality_dim, 1)
        _check_pos_int("hidden_size", self.hidden_size, 1)
        _check_pos_int("num_hidden_layers", self.num_hidden_layers, 2)
        _check_pos_int("num_attention_heads", self.num_attention_heads, 1)
        _check_pos_int("num_key_value_heads", self.num_key_value_heads, 1)
        _check_pos_int("head_dim", self.head_dim, 1)
        if self.projector_hidden_dim is not None:
            _check_pos_int("projector_hidden_dim", self.projector_hidden_dim, 1)
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_key_value_heads ({self.num_key_value_heads}) must divide "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if isinstance(self.split_layer, bool) or not isinstance(self.split_layer, int):
            raise ValueError(f"split_layer must be int, got {self.split_layer!r}")
        if self.mode == "layer0":
            if self.split_layer != 0:
                raise ValueError(f"layer0 mode requires split_layer=0, got {self.split_layer}")
        else:
            if not (1 <= self.split_layer < self.num_hidden_layers):
                raise ValueError(
                    f"{self.mode} requires 1 <= split_layer < {self.num_hidden_layers}, got {self.split_layer}"
                )


class ModalityProjector(nn.Module):
    """2-layer GELU MLP + RMSNorm + learnable residual scale for Layer-0 / B1 mid-layer injection."""

    def __init__(self, modality_dim: int, hidden_size: int, projector_hidden_dim: int | None = None) -> None:
        super().__init__()
        self.modality_dim = _check_pos_int("modality_dim", modality_dim, 1)
        self.hidden_size = _check_pos_int("hidden_size", hidden_size, 1)
        proj_h = self.hidden_size if projector_hidden_dim is None else _check_pos_int(
            "projector_hidden_dim", projector_hidden_dim, 1
        )
        self.fc1 = nn.Linear(self.modality_dim, proj_h)
        self.fc2 = nn.Linear(proj_h, self.hidden_size)
        self.norm = nn.RMSNorm(self.hidden_size)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, h_mod: Tensor) -> Tensor:
        if h_mod.ndim != 3 or h_mod.shape[-1] != self.modality_dim:
            raise ValueError(f"expected (B, M, {self.modality_dim}), got {tuple(h_mod.shape)}")
        h = self.fc2(F.gelu(self.fc1(h_mod)))
        return self.norm(h) * self.scale


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    return x * cos.unsqueeze(1) + _rotate_half(x) * sin.unsqueeze(1)


def _build_sdpa_mask(
    q_pos: Tensor,
    k_pos: Tensor,
    key_valid: Tensor | None,
    dtype: torch.dtype,
) -> Tensor:
    """Build additive (B, 1, S_q, S_k) causal + padding mask with finite fallback on fully-masked rows."""
    allowed = k_pos.unsqueeze(1) <= q_pos.unsqueeze(2)
    if key_valid is not None:
        allowed = allowed & key_valid.unsqueeze(1).bool()
        empty_rows = ~allowed.any(dim=-1, keepdim=True)
        if empty_rows.any():
            fallback = torch.zeros_like(allowed)
            fallback[:, :, 0] = True
            allowed = allowed | (empty_rows & fallback)
    mask = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
    mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
    return mask.unsqueeze(1)


class CedMultimodalLM(nn.Module):
    """Unified wrapper implementing Layer-0 and B1 mid-layer direct splicing interfaces."""

    def __init__(self, base_lm: nn.Module, config: CedConfig) -> None:
        super().__init__()
        lm_cfg = base_lm.config
        lm_head_dim = getattr(lm_cfg, "head_dim", lm_cfg.hidden_size // lm_cfg.num_attention_heads)
        checks = (
            ("num_hidden_layers", lm_cfg.num_hidden_layers, config.num_hidden_layers),
            ("hidden_size", lm_cfg.hidden_size, config.hidden_size),
            ("num_attention_heads", lm_cfg.num_attention_heads, config.num_attention_heads),
            ("num_key_value_heads", lm_cfg.num_key_value_heads, config.num_key_value_heads),
            ("head_dim", lm_head_dim, config.head_dim),
        )
        for field_name, got, want in checks:
            if got != want:
                raise ValueError(f"config.{field_name}={want} mismatches base_lm.config.{field_name}={got}")

        self.base_lm = base_lm
        self.config = config
        self.gradient_checkpointing: bool = False
        self.projector: nn.Module = ModalityProjector(
            modality_dim=config.modality_dim,
            hidden_size=config.hidden_size,
            projector_hidden_dim=config.projector_hidden_dim,
        )

    def _run_decoder_layer(
        self,
        layer: nn.Module,
        hidden: Tensor,
        cos_q: Tensor,
        sin_q: Tensor,
        sdpa_mask: Tensor | None,
        is_causal: bool,
        key_valid: Tensor | None = None,
        past_kv: tuple[Tensor, Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor] | None]:
        bsz, seq_len, _ = hidden.shape
        h_q = self.config.num_attention_heads
        h_kv = self.config.num_key_value_heads
        head_dim = self.config.head_dim
        use_gqa = h_q != h_kv

        residual = hidden
        normed = layer.input_layernorm(hidden)
        attn = layer.self_attn

        q = attn.q_proj(normed).view(bsz, seq_len, h_q, head_dim).transpose(1, 2)
        k = attn.k_proj(normed).view(bsz, seq_len, h_kv, head_dim).transpose(1, 2)
        v = attn.v_proj(normed).view(bsz, seq_len, h_kv, head_dim).transpose(1, 2)

        if hasattr(attn, "q_norm"):
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm"):
            k = attn.k_norm(k)

        q = _apply_rotary(q, cos_q, sin_q)
        k = _apply_rotary(k, cos_q, sin_q)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            is_causal=is_causal if sdpa_mask is None else False,
            enable_gqa=use_gqa,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, h_q * head_dim)

        hidden = residual + attn.o_proj(attn_out)
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        if use_cache:
            valid_store = (
                torch.ones((bsz, k.shape[2]), dtype=torch.bool, device=hidden.device)
                if key_valid is None
                else key_valid.bool()
            )
            return hidden, (k, v, valid_store)
        return hidden, None

    def _call_layer(
        self,
        layer: nn.Module,
        hidden: Tensor,
        cos_q: Tensor,
        sin_q: Tensor,
        sdpa_mask: Tensor | None,
        is_causal: bool,
        key_valid: Tensor | None = None,
        past_kv: tuple[Tensor, Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor] | None]:
        if self.training and self.gradient_checkpointing and not use_cache and past_kv is None:
            out = grad_checkpoint(
                lambda h: self._run_decoder_layer(
                    layer, h, cos_q, sin_q, sdpa_mask, is_causal, use_cache=False
                )[0],
                hidden,
                use_reentrant=False,
            )
            return out, None
        return self._run_decoder_layer(
            layer,
            hidden,
            cos_q,
            sin_q,
            sdpa_mask,
            is_causal,
            key_valid=key_valid,
            past_kv=past_kv,
            use_cache=use_cache,
        )

    @staticmethod
    def _compute_loss(logits: Tensor, labels: Tensor | None) -> Tensor | None:
        if labels is None:
            return None
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        modality_tokens: Tensor | None = None,
        insert_pos: int = 0,
        labels: Tensor | None = None,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
    ) -> dict[str, object]:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
        bsz, t_len = input_ids.shape
        device = input_ids.device

        # Exact pure-text fast path: delegates directly to stock base_lm for bit-identical logits.
        if modality_tokens is None and past_key_values is None and not use_cache:
            out = self.base_lm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = out.logits
            return {"logits": logits, "loss": self._compute_loss(logits, labels), "past_key_values": None}

        if modality_tokens is not None and past_key_values is not None:
            raise ValueError("cannot pass both modality_tokens and past_key_values")

        layers = self.base_lm.model.layers
        rotary_emb = self.base_lm.model.rotary_emb
        new_caches: list[tuple[Tensor, Tensor, Tensor]] = []

        # Incremental cached decode path (identical across layer0 and b1_mid).
        if past_key_values is not None:
            if len(past_key_values) != len(layers):
                raise ValueError(f"expected {len(layers)} cached layers, got {len(past_key_values)}")
            hidden = self.base_lm.model.embed_tokens(input_ids)
            cur_valid = (
                torch.ones((bsz, t_len), dtype=torch.bool, device=device)
                if attention_mask is None
                else attention_mask[:, -t_len:].bool()
            )
            rotary_cache: dict[int, tuple[Tensor, Tensor]] = {}
            for idx, layer in enumerate(layers):
                past_k, past_v, past_valid = past_key_values[idx]
                offset = past_k.shape[2]
                if offset not in rotary_cache:
                    q_pos_1 = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    rotary_cache[offset] = rotary_emb(hidden, q_pos_1)
                cos_q, sin_q = rotary_cache[offset]
                full_valid = torch.cat((past_valid, cur_valid), dim=1)
                if t_len == 1 and bool(full_valid.all()):
                    sdpa_mask = None
                else:
                    q_pos = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    k_pos = torch.arange(0, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    sdpa_mask = _build_sdpa_mask(q_pos, k_pos, full_valid, dtype=hidden.dtype)
                hidden, kv = self._call_layer(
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
            logits = self.base_lm.lm_head(self.base_lm.model.norm(hidden))
            return {
                "logits": logits,
                "loss": self._compute_loss(logits, labels),
                "past_key_values": tuple(new_caches) if use_cache else None,
            }

        # Prefill path (text-only with cache OR multimodal layer0 / b1_mid).
        has_padding = attention_mask is not None and not bool(attention_mask.bool().all())
        text_valid = None if not has_padding else attention_mask.bool()
        hidden = self.base_lm.model.embed_tokens(input_ids)

        if modality_tokens is None:
            pos = torch.arange(t_len, device=device).unsqueeze(0).expand(bsz, -1)
            cos_t, sin_t = rotary_emb(hidden, pos)
            sdpa_mask = _build_sdpa_mask(pos, pos, text_valid, dtype=hidden.dtype) if has_padding else None
            for layer in layers:
                hidden, kv = self._call_layer(
                    layer,
                    hidden,
                    cos_q=cos_t,
                    sin_q=sin_t,
                    sdpa_mask=sdpa_mask,
                    is_causal=True,
                    key_valid=text_valid,
                    use_cache=use_cache,
                )
                if use_cache and kv is not None:
                    new_caches.append(kv)
            logits = self.base_lm.lm_head(self.base_lm.model.norm(hidden))
            return {
                "logits": logits,
                "loss": self._compute_loss(logits, labels),
                "past_key_values": tuple(new_caches) if use_cache else None,
            }

        if isinstance(insert_pos, bool) or not isinstance(insert_pos, int) or not (0 <= insert_pos <= t_len):
            raise ValueError(f"insert_pos must satisfy 0 <= insert_pos <= {t_len}, got {insert_pos!r}")
        if modality_tokens.ndim != 3 or modality_tokens.shape[0] != bsz:
            raise ValueError(
                f"modality_tokens batch mismatch: expected ({bsz}, M, D), got {tuple(modality_tokens.shape)}"
            )

        m_len = modality_tokens.shape[1]
        full_valid: Tensor | None = None
        if has_padding:
            assert text_valid is not None
            mod_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)
            full_valid = torch.cat((text_valid[:, :insert_pos], mod_valid, text_valid[:, insert_pos:]), dim=1)

        full_pos = torch.arange(t_len + m_len, device=device).unsqueeze(0).expand(bsz, -1)
        text_pos_contig = torch.arange(t_len, device=device).unsqueeze(0).expand(bsz, -1)
        cos_lower, sin_lower = rotary_emb(hidden, text_pos_contig)
        lower_mask = (
            _build_sdpa_mask(text_pos_contig, text_pos_contig, text_valid, dtype=hidden.dtype)
            if has_padding
            else None
        )

        split = self.config.split_layer
        mod_emb = self.projector(modality_tokens).to(dtype=hidden.dtype)
        cos_full, sin_full = rotary_emb(hidden, full_pos)
        upper_mask = _build_sdpa_mask(full_pos, full_pos, full_valid, dtype=hidden.dtype) if has_padding else None
        for idx, layer in enumerate(layers):
            if idx == split:
                hidden = torch.cat((hidden[:, :insert_pos], mod_emb, hidden[:, insert_pos:]), dim=1)
            if idx < split:
                hidden, kv = self._call_layer(
                    layer,
                    hidden,
                    cos_q=cos_lower,
                    sin_q=sin_lower,
                    sdpa_mask=lower_mask,
                    is_causal=True,
                    key_valid=text_valid,
                    use_cache=use_cache,
                )
            else:
                hidden, kv = self._call_layer(
                    layer,
                    hidden,
                    cos_q=cos_full,
                    sin_q=sin_full,
                    sdpa_mask=upper_mask,
                    is_causal=True,
                    key_valid=full_valid,
                    use_cache=use_cache,
                )
            if use_cache and kv is not None:
                new_caches.append(kv)
        text_hidden = torch.cat((hidden[:, :insert_pos], hidden[:, insert_pos + m_len :]), dim=1)
        logits = self.base_lm.lm_head(self.base_lm.model.norm(text_hidden))
        return {
            "logits": logits,
            "loss": self._compute_loss(logits, labels),
            "past_key_values": tuple(new_caches) if use_cache else None,
        }
