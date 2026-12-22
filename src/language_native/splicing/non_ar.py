"""Zero-leakage mid-depth splicing helpers for non-autoregressive language models (FLUNG & LLaDA)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

__all__ = [
    "FLUNG_DEFAULT_BLOCK_SIZE",
    "FLUNG_DEFAULT_SPLIT_LAYER",
    "LLADA_DEFAULT_MASK_ID",
    "LLADA_DEFAULT_SPLIT_LAYER",
    "build_flung_splice_masks",
    "build_llada_pre_splice_bias",
    "flung_forward_decode_spliced",
    "flung_prefill_spliced",
    "llada_forward_spliced",
    "select_non_ar_mid_layer",
]

FLUNG_DEFAULT_BLOCK_SIZE: int = 128
FLUNG_DEFAULT_SPLIT_LAYER: int = 14
LLADA_DEFAULT_MASK_ID: int = 126336
LLADA_DEFAULT_SPLIT_LAYER: int = 6


def select_non_ar_mid_layer(
    layer_val_cos: Mapping[int, float | Mapping[str, Any]],
    *,
    num_layers: int,
) -> int:
    """Select optimal mid-layer strictly from held-out pure-text bridge validation cosine.

    Restricts candidates to ``0 < layer <= floor(0.75 * num_layers)`` so terminal unembedding
    layers are excluded. Ties break toward the lower layer index.
    """
    n_layers = int(num_layers)
    if n_layers < 2:
        raise ValueError(f"num_layers must be >= 2, got {num_layers}")
    max_mid = int(math.floor(0.75 * n_layers))
    candidates = [int(k) for k in sorted(layer_val_cos.keys()) if 0 < int(k) <= max_mid]
    if not candidates:
        raise ValueError(
            f"No positive mid-layer candidates in (0, {max_mid}] within keys {list(layer_val_cos.keys())}"
        )

    def _score(entry: float | Mapping[str, Any]) -> float:
        raw = entry["val_cos"] if isinstance(entry, Mapping) else entry
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite val_cos: {raw!r}")
        return val

    best_l = candidates[0]
    best_cos = _score(layer_val_cos[best_l])
    for layer_idx in candidates[1:]:
        sc = _score(layer_val_cos[layer_idx])
        if sc > best_cos:
            best_cos = sc
            best_l = layer_idx
    return best_l


def _flung_block_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    sf = getattr(cfg, "sampler_fixed", None) if cfg is not None else None
    if isinstance(sf, Mapping) and "block_size" in sf:
        return int(sf["block_size"])
    return FLUNG_DEFAULT_BLOCK_SIZE


def build_flung_splice_masks(
    prefix_len: int,
    modal_len: int,
    suffix_len: int,
    *,
    block_size: int = FLUNG_DEFAULT_BLOCK_SIZE,
    pad_offset: int | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Build block-causal pre/post splice attention and KV masks for continuous-flow TextDiT (FLUNG).

    For ``modal_len > 0``, ``pre_mask`` masks out modality key columns in ``blocks[0..split_layer-1]``
    while keeping each modality query row's diagonal unmasked so softmax stays finite before the
    modality hidden states are overwritten at ``split_layer``.
    """
    l_pre = int(prefix_len)
    k_mod = int(modal_len)
    l_suf = int(suffix_len)
    blk = int(block_size)
    if l_pre < 0 or k_mod < 0 or l_suf < 0 or (l_pre + k_mod + l_suf) < 1:
        raise ValueError(f"Invalid sequence lengths: pre={l_pre}, modal={k_mod}, suf={l_suf}")
    if blk < 1:
        raise ValueError(f"block_size must be >= 1, got {blk}")

    l_prompt = l_pre + k_mod + l_suf
    offset = ((-l_prompt) % blk) if pad_offset is None else int(pad_offset)
    positions = torch.arange(offset, offset + l_prompt, device=device, dtype=torch.long)
    chunk_ids = positions // blk
    chunk_mask = chunk_ids[:, None] >= chunk_ids[None, :]

    is_mod = torch.zeros(l_prompt, dtype=torch.bool, device=device)
    if k_mod > 0:
        is_mod[l_pre : l_pre + k_mod] = True

    pre_mask_2d = (chunk_mask & (~is_mod[None, :])) | torch.diag(is_mod)
    pre_mask = pre_mask_2d[None, None, :, :]
    post_mask = None if bool(chunk_mask.all().item()) else chunk_mask[None, None, :, :]
    kv_mask_pre = (~is_mod).unsqueeze(0)
    kv_mask_post = torch.ones((1, l_prompt), dtype=torch.bool, device=device)

    return {
        "pre_mask": pre_mask,
        "post_mask": post_mask,
        "kv_mask_pre": kv_mask_pre,
        "kv_mask_post": kv_mask_post,
        "pad_offset": offset,
        "positions": positions.unsqueeze(0),
    }


@torch.no_grad()
def flung_prefill_spliced(
    model: nn.Module,
    prefix_ids: Tensor,
    suffix_ids: Tensor,
    modal_tokens: Tensor | None,
    split_layer: int,
    *,
    pad_offset: int | None = None,
    dummy_token_id: int = 0,
) -> tuple[list[tuple[Tensor, Tensor]], Tensor, Tensor, int]:
    """Prefill a continuous-flow TextDiT prompt with zero-leakage mid-depth splicing.

    When ``modal_tokens is None`` or ``K == 0``, matches stock prefill exactly. For ``split_layer > 0``
    and ``K > 0``, modality key columns are strictly masked in ``blocks[0..split_layer-1]`` and
    overwritten with ``modal_tokens`` immediately before ``blocks[split_layer]``.
    """
    param0 = next(model.parameters(), None)
    dev = prefix_ids.device if param0 is None else param0.device
    pre = prefix_ids.to(device=dev, dtype=torch.long).reshape(1, -1)
    suf = suffix_ids.to(device=dev, dtype=torch.long).reshape(1, -1)
    l_pre = int(pre.shape[1])
    l_suf = int(suf.shape[1])
    k_mod = 0 if modal_tokens is None else int(modal_tokens.shape[-2])
    n_blocks = len(model.blocks)
    if split_layer < 0 or split_layer >= n_blocks:
        raise ValueError(f"FLUNG split_layer={split_layer} out of range [0, {n_blocks - 1}]")

    block_size = _flung_block_size(model)
    l_prompt = l_pre + k_mod + l_suf
    offset = ((-l_prompt) % block_size) if pad_offset is None else int(pad_offset)

    if k_mod == 0:
        prompt_1d = torch.cat([pre, suf], dim=1)[0]
        caches: list[tuple[Tensor, Tensor] | None] = [None] * n_blocks
        start = 0
        while start < int(prompt_1d.numel()):
            end = min(int(prompt_1d.numel()), start + block_size - (offset + start) % block_size)
            positions = torch.arange(offset + start, offset + end, device=dev)[None]
            clean = model.clean_state_from_ids(prompt_1d[None, start:end])
            sigma = torch.zeros((1, end - start), device=dev, dtype=torch.float32)
            hint = clean if getattr(model, "self_conditioning", False) else None
            _, kvs = model.forward_decode(clean, sigma, positions, caches, self_cond=hint)
            for i, (k_t, v_t) in enumerate(kvs):
                caches[i] = (
                    (k_t, v_t)
                    if caches[i] is None
                    else (torch.cat([caches[i][0], k_t], dim=2), torch.cat([caches[i][1], v_t], dim=2))
                )
            start = end
        all_true = torch.ones((1, l_prompt), dtype=torch.bool, device=dev)
        return caches, all_true, all_true, offset  # type: ignore[return-value]

    assert modal_tokens is not None
    z_dev = modal_tokens.to(device=dev)
    if z_dev.ndim == 2:
        z_dev = z_dev.unsqueeze(0)
    if z_dev.ndim != 3 or int(z_dev.shape[0]) != 1 or int(z_dev.shape[1]) != k_mod:
        raise ValueError(f"expected modal_tokens shape [1, {k_mod}, d], got {tuple(z_dev.shape)}")

    masks = build_flung_splice_masks(l_pre, k_mod, l_suf, block_size=block_size, pad_offset=offset, device=dev)
    positions = masks["positions"]
    pe = model.rope(1, l_prompt, positions, dev)
    sigma = torch.zeros((1, l_prompt), device=dev, dtype=torch.float32)
    c = model._time_cond(sigma, None)
    use_self_cond = bool(getattr(model, "self_conditioning", False))

    if split_layer == 0:
        clean_pre = model.clean_state_from_ids(pre)
        clean_suf = model.clean_state_from_ids(suf)
        h_pre = model.input_head(model._embed_inputs(clean_pre, clean_pre if use_self_cond else None))
        h_suf = model.input_head(model._embed_inputs(clean_suf, clean_suf if use_self_cond else None))
        h = torch.cat([h_pre, z_dev.to(dtype=h_pre.dtype), h_suf], dim=1)
        caches_out: list[tuple[Tensor, Tensor]] = []
        for blk in model.blocks:
            h, kv = blk(h, c, pe, attn_mask=masks["post_mask"], past_kv=None, return_kv=True)
            caches_out.append(kv)
        all_true = torch.ones((1, l_prompt), dtype=torch.bool, device=dev)
        return caches_out, all_true, all_true, offset

    dummy = torch.full((1, k_mod), int(dummy_token_id), dtype=torch.long, device=dev)
    full_ids = torch.cat([pre, dummy, suf], dim=1)
    clean_full = model.clean_state_from_ids(full_ids)
    h = model.input_head(model._embed_inputs(clean_full, clean_full if use_self_cond else None))

    caches_mid: list[tuple[Tensor, Tensor]] = []
    for i, blk in enumerate(model.blocks):
        if i == split_layer:
            h = h.clone()
            h[:, l_pre : l_pre + k_mod, :] = z_dev.to(dtype=h.dtype)
        mask_i = masks["pre_mask"] if i < split_layer else masks["post_mask"]
        h, kv = blk(h, c, pe, attn_mask=mask_i, past_kv=None, return_kv=True)
        caches_mid.append(kv)

    return caches_mid, masks["kv_mask_pre"], masks["kv_mask_post"], offset


@torch.no_grad()
def flung_forward_decode_spliced(
    model: nn.Module,
    x_t: Tensor,
    t: Tensor,
    position_ids: Tensor,
    caches: Sequence[tuple[Tensor, Tensor]],
    kv_mask_pre: Tensor,
    kv_mask_post: Tensor,
    split_layer: int,
    *,
    self_cond: Tensor | None = None,
    t_ref: Tensor | None = None,
    return_flow: bool = False,
) -> tuple[Any, ...]:
    """Per-layer KV-masked FLUNG decode step matching ``split_layer`` pre/post masks."""
    x_in = model._embed_inputs(x_t, self_cond)
    h = model.input_head(x_in)
    c = model._time_cond(t, t_ref)
    pe = model.rope(x_in.shape[0], x_in.shape[1], position_ids, x_in.device)
    active = torch.ones(x_in.shape[:2], dtype=torch.bool, device=x_in.device)
    mask_pre = torch.cat([kv_mask_pre, active], dim=-1)[:, None, None, :] if not bool(kv_mask_pre.all().item()) else None
    mask_post = (
        torch.cat([kv_mask_post, active], dim=-1)[:, None, None, :] if not bool(kv_mask_post.all().item()) else None
    )

    cur_kvs: list[tuple[Tensor, Tensor]] = []
    for i, blk in enumerate(model.blocks):
        mask_i = mask_pre if i < split_layer else mask_post
        h, cur_kv = blk(h, c, pe, attn_mask=mask_i, past_kv=caches[i], return_kv=True)
        cur_kvs.append(cur_kv)
    h = model.norm_out(h)
    logits = model.output_head(h)
    if return_flow:
        return logits, cur_kvs, model.flow_velocity_head(h)
    return logits, cur_kvs


def _llada_inner_and_blocks(model: nn.Module) -> tuple[nn.Module, list[nn.Module]]:
    inner = model.model if hasattr(model, "model") and hasattr(model.model, "transformer") else model
    tr = inner.transformer
    if hasattr(tr, "blocks"):
        blocks = list(tr.blocks)
    elif hasattr(tr, "block_groups"):
        blocks = [blk for grp in tr.block_groups for blk in grp]
    else:
        raise ValueError(f"Unsupported LLaDA transformer structure: {type(tr).__name__}")
    return inner, blocks


def build_llada_pre_splice_bias(
    attention_mask: Tensor | None,
    *,
    batch_size: int,
    seq_len: int,
    modal_starts: Sequence[int] | int,
    modal_len: int,
    device: torch.device | None = None,
) -> tuple[Tensor | None, Tensor]:
    """Build base and pre-splice additive attention biases for bidirectional LLaDA denoising.

    Masks out modality key columns ``[start, start + modal_len)`` in ``blocks[0..split_layer-1]``
    so neither text nor ``[MASK]`` tokens attend to placeholder slots before injection.
    """
    bsz = int(batch_size)
    slen = int(seq_len)
    k_mod = int(modal_len)
    if bsz < 1 or slen < 1 or k_mod < 0:
        raise ValueError(f"Invalid shapes: batch_size={bsz}, seq_len={slen}, modal_len={k_mod}")
    starts = [int(modal_starts)] * bsz if isinstance(modal_starts, int) else [int(v) for v in modal_starts]
    if len(starts) != bsz:
        raise ValueError(f"len(modal_starts)={len(starts)} != batch_size={bsz}")
    for bi, st in enumerate(starts):
        if st < 0 or st + k_mod > slen:
            raise ValueError(f"modal span [{st}, {st + k_mod}) out of bounds for seq_len={slen} at batch {bi}")

    fmin = torch.finfo(torch.float32).min
    base_bias: Tensor | None = None
    if attention_mask is not None:
        if attention_mask.shape != (bsz, slen):
            raise ValueError(f"attention_mask shape {tuple(attention_mask.shape)} != {(bsz, slen)}")
        if bool((attention_mask == 0).any().item()):
            am = attention_mask.to(device=device, dtype=torch.float32).view(bsz, 1, 1, slen)
            base_bias = (1.0 - am) * fmin
            base_bias = base_bias.masked_fill(base_bias == float("-inf"), fmin)

    bias_pre = (
        base_bias.clone()
        if base_bias is not None
        else torch.zeros((bsz, 1, 1, slen), dtype=torch.float32, device=device)
    )
    if k_mod > 0:
        for bi, st in enumerate(starts):
            bias_pre[bi, 0, 0, st : st + k_mod] = fmin
    if not bool((bias_pre > fmin * 0.5).any(dim=-1).all().item()):
        raise ValueError("LLaDA pre-splice bias masked every key position in at least one row")
    return base_bias, bias_pre


@torch.no_grad()
def llada_forward_spliced(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor | None,
    modal_tokens: Tensor | None,
    modal_starts: Sequence[int] | int,
    split_layer: int = LLADA_DEFAULT_SPLIT_LAYER,
) -> Tensor:
    """Bidirectional masked-diffusion (LLaDA) forward with zero-leakage splicing at ``split_layer``."""
    inner, blocks = _llada_inner_and_blocks(model)
    tr = inner.transformer
    cfg = inner.config
    n_layers = len(blocks)
    if split_layer < 0 or split_layer >= n_layers:
        raise ValueError(f"LLaDA split_layer={split_layer} out of range [0, {n_layers - 1}]")

    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    dev = input_ids.device
    k_mod = 0 if modal_tokens is None else int(modal_tokens.shape[1])

    x = tr.wte(input_ids)
    if getattr(cfg, "input_emb_norm", False):
        x = x * (float(cfg.d_model) ** 0.5)
    if hasattr(tr, "wpe"):
        pos = torch.arange(0, seq_len, dtype=torch.long, device=dev).unsqueeze(0)
        x = x + tr.wpe(pos)
    if hasattr(tr, "emb_drop"):
        x = tr.emb_drop(x)

    if k_mod == 0:
        base_bias, _ = build_llada_pre_splice_bias(
            attention_mask, batch_size=bsz, seq_len=seq_len, modal_starts=0, modal_len=0, device=dev
        )
        for blk in blocks:
            out = blk(x, attention_bias=base_bias, layer_past=None, use_cache=False)
            x = out[0] if isinstance(out, tuple) else out
    else:
        assert modal_tokens is not None
        starts = [int(modal_starts)] * bsz if isinstance(modal_starts, int) else [int(v) for v in modal_starts]
        z_dev = modal_tokens.to(device=dev, dtype=x.dtype)
        if z_dev.ndim != 3 or z_dev.shape[0] != bsz or z_dev.shape[1] != k_mod:
            raise ValueError(f"expected modal_tokens shape [{bsz}, {k_mod}, d], got {tuple(z_dev.shape)}")

        base_bias, bias_pre = build_llada_pre_splice_bias(
            attention_mask, batch_size=bsz, seq_len=seq_len, modal_starts=starts, modal_len=k_mod, device=dev
        )
        if split_layer == 0:
            x = x.clone()
            for bi, st in enumerate(starts):
                x[bi, st : st + k_mod, :] = z_dev[bi]
            for blk in blocks:
                out = blk(x, attention_bias=base_bias, layer_past=None, use_cache=False)
                x = out[0] if isinstance(out, tuple) else out
        else:
            for blk_idx in range(split_layer):
                out = blocks[blk_idx](x, attention_bias=bias_pre, layer_past=None, use_cache=False)
                x = out[0] if isinstance(out, tuple) else out
            x = x.clone()
            for bi, st in enumerate(starts):
                x[bi, st : st + k_mod, :] = z_dev[bi]
            for blk_idx in range(split_layer, n_layers):
                out = blocks[blk_idx](x, attention_bias=base_bias, layer_past=None, use_cache=False)
                x = out[0] if isinstance(out, tuple) else out

    x = tr.ln_f(x)
    if getattr(cfg, "weight_tying", False):
        logits = F.linear(x, tr.wte.weight, None)
    else:
        logits = tr.ff_out(x)
    if getattr(cfg, "scale_logits", False):
        logits = logits * (1.0 / math.sqrt(float(cfg.d_model)))
    return logits
