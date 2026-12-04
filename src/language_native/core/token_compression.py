"""Zero-retraining token compression primitives and extreme sparse modal attention.

All compression primitives share a unified contract:
    (compressed_tokens, log_masses) = compress_*(tokens, k, ...)
where:
  - compressed_tokens has shape (B, K_eff, D) with K_eff = min(k, M)
  - log_masses has shape (B, K_eff), float32, satisfying sum_j exp(log_masses[b, j]) == M

Combining per-token log_masses with Theorem 5 mass-calibrated logit bias
    b_{b,j} = log_masses[b, j] - log(M / m_ref)   (or log_masses[b, j] when m_ref is None)
preserves exact Softmax attention invariance whenever identical tokens are merged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from language_native.splicing.base import CedMultimodalLM, _build_sdpa_mask

__all__ = [
    "COMPRESSION_METHODS",
    "compress_spatial_2d",
    "compress_linear_1d",
    "compress_mass_preserving_tome",
    "compress_leverage_saliency",
    "compress_query_knn",
    "compress_tokens",
    "log_masses_to_key_bias",
    "extract_split_query_hidden",
    "build_mass_weighted_sdpa_mask",
    "MassWeightedCedWrapper",
    "build_extreme_sparse_sdpa_mask",
    "ExtremeSparseModalWrapper",
]

COMPRESSION_METHODS: tuple[str, ...] = (
    "spatial_2d",
    "linear_1d",
    "mass_preserving_tome",
    "leverage_saliency",
    "query_knn_topk",
    "query_knn_mmr",
)


def _check_pos_int(name: str, value: object, min_val: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {value!r}")
    return value


def _check_float(
    name: str,
    value: object,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
    max_val: float | None = None,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if (strict_min and val <= min_val) or (not strict_min and val < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {value!r}")
    if max_val is not None:
        if (strict_max and val >= max_val) or (not strict_max and val > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {max_val}, got {value!r}")
    return val


def _validate_tokens_3d(name: str, tokens: Tensor) -> tuple[int, int, int]:
    if tokens.ndim != 3 or not torch.is_floating_point(tokens):
        raise ValueError(f"{name} must be a 3D floating tensor (B, M, D), got {tuple(tokens.shape)} ({tokens.dtype})")
    bsz, m_len, dim = tokens.shape
    if bsz < 1 or m_len < 1 or dim < 1:
        raise ValueError(f"{name} must have positive dimensions, got {tuple(tokens.shape)}")
    return bsz, m_len, dim


def _best_2d_grid(target_tokens: int, side: int) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    best_gap = target_tokens + 1
    root = math.isqrt(target_tokens)
    for gh in range(1, root + 1):
        if target_tokens % gh != 0:
            continue
        gw = target_tokens // gh
        if gh <= side and gw <= side and (gw - gh) < best_gap:
            best = (gh, gw)
            best_gap = gw - gh
    return best


def _uniform_log_masses(bsz: int, m_len: int, k_eff: int, device: torch.device) -> Tensor:
    val = math.log(float(m_len) / float(k_eff))
    return torch.full((bsz, k_eff), val, dtype=torch.float32, device=device)


# =============================================================================
# 1. Core Compression Primitives -> (compressed_tokens [B, K, D], log_masses [B, K])
# =============================================================================


def compress_spatial_2d(tokens: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Uniform 2D spatial average pooling (falling back to 1D if non-square/non-factorable)."""
    bsz, m_len, dim = _validate_tokens_3d("tokens", tokens)
    k_int = _check_pos_int("k", k, 1)
    k_eff = min(k_int, m_len)
    if k_eff == m_len:
        return tokens, torch.zeros((bsz, m_len), dtype=torch.float32, device=tokens.device)

    with torch.autocast(device_type=tokens.device.type, enabled=False):
        x = tokens.float()
        side = math.isqrt(m_len)
        grid = _best_2d_grid(k_eff, side) if side * side == m_len else None
        if grid is not None:
            gh, gw = grid
            x2d = x.transpose(1, 2).reshape(bsz, dim, side, side)
            pooled = F.adaptive_avg_pool2d(x2d, (gh, gw)).flatten(2).transpose(1, 2).contiguous()
        else:
            pooled = F.adaptive_avg_pool1d(x.transpose(1, 2), k_eff).transpose(1, 2).contiguous()

    return pooled.to(tokens.dtype), _uniform_log_masses(bsz, m_len, k_eff, tokens.device)


def compress_linear_1d(tokens: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Uniform 1D average pooling along the token axis with exact uniform log_masses."""
    bsz, m_len, _ = _validate_tokens_3d("tokens", tokens)
    k_int = _check_pos_int("k", k, 1)
    k_eff = min(k_int, m_len)
    if k_eff == m_len:
        return tokens, torch.zeros((bsz, m_len), dtype=torch.float32, device=tokens.device)

    with torch.autocast(device_type=tokens.device.type, enabled=False):
        x = tokens.float()
        pooled = F.adaptive_avg_pool1d(x.transpose(1, 2), k_eff).transpose(1, 2).contiguous()

    return pooled.to(tokens.dtype), _uniform_log_masses(bsz, m_len, k_eff, tokens.device)


def compress_mass_preserving_tome(
    tokens: Tensor,
    k: int,
    *,
    n_rounds: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Mass-preserving cosine token merging tracking exact cluster sizes m_j (sum m_j == M).

    In each round, finds every token's highest-cosine strictly-earlier match (forming a cycle-free
    DAG over indices j < i), merges the top-r most similar pairs via exact pointer-doubled root
    resolution and mass-weighted averaging, and tracks cumulative cluster masses m_j so
    `log_masses = log(m_j)` maintains exact Softmax attention invariance under identical-token merges
    regardless of token ordering.
    """
    bsz, m_len, dim = _validate_tokens_3d("tokens", tokens)
    k_int = _check_pos_int("k", k, 1)
    rounds_req = None if n_rounds is None else _check_pos_int("n_rounds", n_rounds, 1)
    k_eff = min(k_int, m_len)
    device = tokens.device
    if k_eff == m_len:
        return tokens, torch.zeros((bsz, m_len), dtype=torch.float32, device=device)

    with torch.autocast(device_type=device.type, enabled=False):
        x = tokens.float()
        masses = torch.ones((bsz, m_len), dtype=torch.float32, device=device)
        round_idx = 0

        while int(x.shape[1]) > k_eff:
            cur_len = int(x.shape[1])
            need = cur_len - k_eff
            max_r = max(1, cur_len // 2)
            if rounds_req is not None:
                rem_rounds = max(1, rounds_req - round_idx)
                r = min(need, max_r, max(1, math.ceil(need / rem_rounds)))
            else:
                r = min(need, max_r)
            round_idx += 1

            x_u = F.normalize(x, dim=-1, eps=1e-8)
            sim = torch.bmm(x_u, x_u.transpose(1, 2))  # (B, L, L)
            # Restrict directed merges to strictly earlier targets (j < i) to guarantee a cycle-free DAG.
            upper_mask = torch.triu(torch.ones((cur_len, cur_len), dtype=torch.bool, device=device), diagonal=0)
            sim = sim.masked_fill(upper_mask.unsqueeze(0), -2.0)

            best_sim, best_dst = sim[:, 1:, :].max(dim=-1)  # (B, L - 1) for i = 1..L-1
            order = torch.argsort(best_sim, dim=-1, descending=True, stable=True)
            src_rel = order[:, :r]  # indices into 1..L-1 (offset by -1)
            src_idx = src_rel + 1  # (B, r) in 1..L-1
            dst_idx = best_dst.gather(1, src_rel)  # (B, r), strictly < src_idx

            # Resolve any multi-hop merge chains (a -> b -> c) to exact unmerged roots in <= ceil(log2(L)) steps.
            parent = torch.arange(cur_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1).clone()
            parent.scatter_(1, src_idx, dst_idx)
            while True:
                nxt = parent.gather(1, parent)
                if torch.equal(nxt, parent):
                    break
                parent = nxt

            new_masses = torch.zeros_like(masses)
            new_masses.scatter_add_(1, parent, masses)
            new_weighted = torch.zeros_like(x)
            new_weighted.scatter_add_(1, parent.unsqueeze(-1).expand(-1, -1, dim), x * masses.unsqueeze(-1))

            # Unmerged roots are exact fixed points (exactly cur_len - r per batch item, in ascending order).
            is_merged = torch.zeros((bsz, cur_len), dtype=torch.bool, device=device)
            is_merged.scatter_(1, src_idx, True)
            keep_mask = ~is_merged
            n_keep = cur_len - r
            keep_idx = torch.nonzero(keep_mask, as_tuple=False)[:, 1].view(bsz, n_keep)

            masses = new_masses.gather(1, keep_idx)
            kept_weighted = new_weighted.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, dim))
            x = kept_weighted / masses.unsqueeze(-1).clamp_min(1e-12)

        log_masses = torch.log(masses.clamp_min(1e-12))

    return x.to(tokens.dtype), log_masses


def compress_leverage_saliency(
    tokens: Tensor,
    k: int,
    *,
    include_residual: bool = True,
    ridge_scale: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """Geometry-only statistical leverage saliency selection + optional residual summary token.

    Scores each centered token by its exact ridge statistical leverage L_ii = [G (G + lam I)^-1]_ii
    on the M x M centered Gram matrix G = H_c H_c^T. Redundant background clusters receive low
    leverage (~1/n_bg) while rare foreground/distinctive tokens receive high leverage (~1).
    """
    bsz, m_len, dim = _validate_tokens_3d("tokens", tokens)
    k_int = _check_pos_int("k", k, 1)
    ridge_f = _check_float("ridge_scale", ridge_scale, min_val=0.0, strict_min=True)
    k_eff = min(k_int, m_len)
    device = tokens.device
    if k_eff == m_len:
        return tokens, torch.zeros((bsz, m_len), dtype=torch.float32, device=device)

    with torch.autocast(device_type=device.type, enabled=False):
        x = tokens.float()
        if include_residual and k_eff == 1:
            mean_tok = x.mean(dim=1, keepdim=True)
            log_m = torch.full((bsz, 1), math.log(float(m_len)), dtype=torch.float32, device=device)
            return mean_tok.to(tokens.dtype), log_m

        xc = x - x.mean(dim=1, keepdim=True)
        gram = torch.bmm(xc, xc.transpose(1, 2))  # (B, M, M)
        mean_diag = gram.diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1e-12)
        lam = (ridge_f * mean_diag).view(bsz, 1, 1)
        eye = torch.eye(m_len, dtype=torch.float32, device=device).unsqueeze(0)
        try:
            proj = torch.linalg.solve(gram + lam * eye, gram)
            scores = proj.diagonal(dim1=1, dim2=2)
            if not bool(torch.isfinite(scores).all()):
                scores = xc.square().sum(dim=-1)
        except RuntimeError:
            scores = xc.square().sum(dim=-1)

        n_keep = (k_eff - 1) if include_residual else k_eff
        top_idx = torch.topk(scores, n_keep, dim=-1).indices
        keep_idx = torch.sort(top_idx, dim=-1).values  # (B, n_keep)
        kept = x.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, dim))

        if include_residual:
            keep_mask = torch.zeros((bsz, m_len), dtype=torch.bool, device=device)
            keep_mask.scatter_(1, keep_idx, True)
            rem_mask = (~keep_mask).unsqueeze(-1).float()
            n_rem = float(m_len - n_keep)
            residual = (x * rem_mask).sum(dim=1, keepdim=True) / n_rem
            out_x = torch.cat((kept, residual), dim=1)
            log_m = torch.zeros((bsz, k_eff), dtype=torch.float32, device=device)
            log_m[:, -1] = math.log(n_rem)
        else:
            out_x = kept
            log_m = _uniform_log_masses(bsz, m_len, k_eff, device)

    return out_x.to(tokens.dtype), log_m


def compress_query_knn(
    tokens_mapped: Tensor,
    query_hidden: Tensor,
    k: int,
    *,
    mmr_lambda: float = 0.7,
    query_mask: Tensor | None = None,
    include_residual: bool = True,
) -> tuple[Tensor, Tensor]:
    """Zero-training cross-modal kNN / MMR selection in shared frozen-LLM L_split space.

    Computes per-token relevance s_i = max_t cos(h_i, q_t) against valid query_hidden states,
    selects top tokens via pure Top-K (mmr_lambda=1.0) or greedy Maximal Marginal Relevance
    (0 <= mmr_lambda < 1.0), and appends 1 exact mean residual summary token when
    include_residual=True and 2 <= k < M so sum(exp(log_masses)) == M.
    """
    bsz, m_len, dim = _validate_tokens_3d("tokens_mapped", tokens_mapped)
    q_bsz, q_len, q_dim = _validate_tokens_3d("query_hidden", query_hidden)
    if q_bsz != bsz or q_dim != dim:
        raise ValueError(
            f"tokens_mapped {tuple(tokens_mapped.shape)} and query_hidden {tuple(query_hidden.shape)} "
            "must match in batch and hidden dim"
        )
    if tokens_mapped.device != query_hidden.device:
        raise ValueError(f"device mismatch: tokens_mapped on {tokens_mapped.device}, query_hidden on {query_hidden.device}")
    k_int = _check_pos_int("k", k, 1)
    lam = _check_float("mmr_lambda", mmr_lambda, min_val=0.0, max_val=1.0)
    k_eff = min(k_int, m_len)
    device = tokens_mapped.device

    q_valid: Tensor | None = None
    if query_mask is not None:
        if query_mask.ndim != 2 or query_mask.shape != (bsz, q_len):
            raise ValueError(f"query_mask must have shape {(bsz, q_len)}, got {tuple(query_mask.shape)}")
        if query_mask.device != device:
            raise ValueError(f"query_mask on {query_mask.device}, expected {device}")
        q_valid = query_mask.bool()
        if not bool(q_valid.any(dim=1).all()):
            raise ValueError("query_mask has a row with zero valid query tokens")

    if k_eff == m_len:
        return tokens_mapped, torch.zeros((bsz, m_len), dtype=torch.float32, device=device)

    with torch.autocast(device_type=device.type, enabled=False):
        x = tokens_mapped.float()
        q = query_hidden.float()
        tok_u = F.normalize(x, dim=-1, eps=1e-8)
        qry_u = F.normalize(q, dim=-1, eps=1e-8)

        rel_mat = torch.bmm(tok_u, qry_u.transpose(1, 2))  # (B, M, L_q)
        if q_valid is not None:
            rel_mat = rel_mat.masked_fill(~q_valid.unsqueeze(1), float("-inf"))
        rel = rel_mat.amax(dim=-1)  # (B, M)

        use_res = include_residual and k_eff >= 2
        n_select = (k_eff - 1) if use_res else k_eff

        if lam >= 1.0 - 1e-12 or n_select == 1:
            sel_idx = torch.topk(rel, n_select, dim=-1).indices
        else:
            tok_sim = torch.bmm(tok_u, tok_u.transpose(1, 2))  # (B, M, M)
            batch_ar = torch.arange(bsz, device=device)
            chosen: list[Tensor] = []
            selected_mask = torch.zeros((bsz, m_len), dtype=torch.bool, device=device)

            first = rel.argmax(dim=-1)  # (B,)
            chosen.append(first)
            selected_mask[batch_ar, first] = True
            max_sim_to_sel = tok_sim[batch_ar, :, first]  # (B, M)

            for _ in range(1, n_select):
                mmr_score = lam * rel - (1.0 - lam) * max_sim_to_sel
                mmr_score = mmr_score.masked_fill(selected_mask, float("-inf"))
                nxt = mmr_score.argmax(dim=-1)
                chosen.append(nxt)
                selected_mask[batch_ar, nxt] = True
                max_sim_to_sel = torch.maximum(max_sim_to_sel, tok_sim[batch_ar, :, nxt])

            sel_idx = torch.stack(chosen, dim=1)  # (B, n_select)

        keep_idx = torch.sort(sel_idx, dim=-1).values
        kept = x.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, dim))

        if use_res:
            keep_mask = torch.zeros((bsz, m_len), dtype=torch.bool, device=device)
            keep_mask.scatter_(1, keep_idx, True)
            rem_mask = (~keep_mask).unsqueeze(-1).float()
            n_rem = float(m_len - n_select)
            residual = (x * rem_mask).sum(dim=1, keepdim=True) / n_rem
            out_x = torch.cat((kept, residual), dim=1)
            log_m = torch.zeros((bsz, k_eff), dtype=torch.float32, device=device)
            log_m[:, -1] = math.log(n_rem)
        else:
            out_x = kept
            log_m = _uniform_log_masses(bsz, m_len, k_eff, device)

    return out_x.to(tokens_mapped.dtype), log_m


def compress_tokens(
    method: str,
    tokens: Tensor,
    k: int,
    *,
    query_hidden: Tensor | None = None,
    query_mask: Tensor | None = None,
    mmr_lambda: float = 0.7,
    include_residual: bool = True,
) -> tuple[Tensor, Tensor]:
    """Unified dispatcher over COMPRESSION_METHODS returning (compressed_tokens, log_masses)."""
    if method == "spatial_2d":
        return compress_spatial_2d(tokens, k)
    if method == "linear_1d":
        return compress_linear_1d(tokens, k)
    if method == "mass_preserving_tome":
        return compress_mass_preserving_tome(tokens, k)
    if method == "leverage_saliency":
        return compress_leverage_saliency(tokens, k, include_residual=include_residual)
    if method == "query_knn_topk":
        if query_hidden is None:
            raise ValueError("query_knn_topk requires query_hidden")
        return compress_query_knn(
            tokens, query_hidden, k, mmr_lambda=1.0, query_mask=query_mask, include_residual=include_residual
        )
    if method == "query_knn_mmr":
        if query_hidden is None:
            raise ValueError("query_knn_mmr requires query_hidden")
        return compress_query_knn(
            tokens, query_hidden, k, mmr_lambda=mmr_lambda, query_mask=query_mask, include_residual=include_residual
        )
    raise ValueError(f"unsupported compression method {method!r}; expected one of {COMPRESSION_METHODS}")


# =============================================================================
# 2. Theorem 5 Mass-Weighted Logit Bias & Lower-Layer Query State Helper
# =============================================================================


def log_masses_to_key_bias(
    log_masses: Tensor,
    *,
    m_ref: float | None = None,
) -> Tensor:
    """Convert per-token log_masses (K,) or (B, K) into exact Theorem 5 attention key logit bias.

    - m_ref is None : returns log_masses directly (preserves exact uncompressed total mass M = sum m_j).
    - m_ref > 0     : returns log_masses - log(M) + log(m_ref) = log(m_j / M * m_ref), preserving both
                      exact relative cluster weights and invariant total modality mass M_ref.
    """
    if log_masses.ndim not in (1, 2) or not torch.is_floating_point(log_masses) or log_masses.numel() < 1:
        raise ValueError(f"log_masses must be non-empty 1D or 2D floating tensor, got {tuple(log_masses.shape)}")
    lm = log_masses.float()
    if not bool(torch.isfinite(lm).all()):
        raise ValueError("log_masses must be finite")
    if m_ref is None:
        return lm
    m_ref_f = _check_float("m_ref", m_ref, min_val=0.0, strict_min=True)
    log_total_m = torch.logsumexp(lm, dim=-1, keepdim=True)
    return lm - log_total_m + math.log(m_ref_f)


@torch.no_grad()
def extract_split_query_hidden(
    ced_model: CedMultimodalLM,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Run only the pure-text lower layers (0..split_layer-1) of ced_model to get L_split query states."""
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
    bsz, t_len = input_ids.shape
    device = input_ids.device
    hidden = ced_model.base_lm.model.embed_tokens(input_ids)
    split = int(ced_model.config.split_layer)
    if split <= 0:
        return hidden

    has_padding = attention_mask is not None and not bool(attention_mask.bool().all())
    text_valid = None if not has_padding else attention_mask.bool()
    text_pos = torch.arange(t_len, device=device).unsqueeze(0).expand(bsz, -1)
    cos_lower, sin_lower = ced_model.base_lm.model.rotary_emb(hidden, text_pos)
    lower_mask = _build_sdpa_mask(text_pos, text_pos, text_valid, dtype=hidden.dtype) if has_padding else None

    for idx in range(split):
        hidden, _ = ced_model._call_layer(
            ced_model.base_lm.model.layers[idx],
            hidden,
            cos_q=cos_lower,
            sin_q=sin_lower,
            sdpa_mask=lower_mask,
            is_causal=True,
            key_valid=text_valid,
            use_cache=False,
        )
    return hidden


# =============================================================================
# 3. Per-Item Mass-Weighted SDPA Mask & Wrapper (Exact Theorem 5 for ToMe / Saliency / kNN)
# =============================================================================


def build_mass_weighted_sdpa_mask(
    q_pos: Tensor,
    k_pos: Tensor,
    key_valid: Tensor | None,
    *,
    insert_pos: int,
    key_bias: Tensor,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build additive (B, 1, S_q, S_k) causal + padding SDPA mask with 1D (K,) or 2D (B, K) modal bias."""
    if q_pos.ndim != 2 or k_pos.ndim != 2 or q_pos.shape[0] != k_pos.shape[0]:
        raise ValueError(f"q_pos/k_pos must be 2D with matching batch size, got {tuple(q_pos.shape)} and {tuple(k_pos.shape)}")
    bsz = int(q_pos.shape[0])
    s_k = int(k_pos.shape[1])
    ins = _check_pos_int("insert_pos", insert_pos, 0)

    if key_bias.ndim == 1:
        bias_2d = key_bias.to(dtype=dtype, device=k_pos.device).unsqueeze(0).expand(bsz, -1)
    elif key_bias.ndim == 2 and key_bias.shape[0] == bsz:
        bias_2d = key_bias.to(dtype=dtype, device=k_pos.device)
    else:
        raise ValueError(f"key_bias must have shape (K,) or ({bsz}, K), got {tuple(key_bias.shape)}")
    m_total = int(bias_2d.shape[1])
    if m_total < 1 or ins + m_total > s_k:
        raise ValueError(f"insert_pos ({ins}) + bias_len ({m_total}) invalid for key length S_k ({s_k})")

    allowed = k_pos.unsqueeze(1) <= q_pos.unsqueeze(2)
    if key_valid is not None:
        allowed = allowed & key_valid.unsqueeze(1).bool()
        empty_rows = ~allowed.any(dim=-1, keepdim=True)
        if empty_rows.any():
            fallback = torch.zeros_like(allowed)
            fallback[:, :, 0] = True
            allowed = allowed | (empty_rows & fallback)

    full_bias = torch.zeros((bsz, s_k), dtype=dtype, device=k_pos.device)
    full_bias[:, ins : ins + m_total] = bias_2d
    bias_grid = full_bias.unsqueeze(1).expand_as(allowed)
    mask = torch.where(allowed, bias_grid, torch.full_like(bias_grid, torch.finfo(dtype).min))
    return mask.unsqueeze(1)


class _MassWeightedPastKV(tuple):
    """Per-layer KV cache carrying per-item modality key biases across incremental decode steps."""

    insert_pos: int
    key_bias: Tensor

    def __new__(
        cls,
        layers_kv: Sequence[tuple[Tensor, Tensor, Tensor]],
        insert_pos: int,
        key_bias: Tensor,
    ) -> _MassWeightedPastKV:
        obj = super().__new__(cls, layers_kv)
        obj.insert_pos = insert_pos
        obj.key_bias = key_bias
        return obj


class MassWeightedCedWrapper(nn.Module):
    """Drop-in CedMultimodalLM wrapper applying per-item Theorem 5 mass-weighted modality key biases."""

    def __init__(self, ced_model: CedMultimodalLM, *, m_ref: float | None = 64.0) -> None:
        super().__init__()
        self.ced_model = ced_model
        self.m_ref = None if m_ref is None else _check_float("m_ref", m_ref, min_val=0.0, strict_min=True)

    @property
    def config(self):
        return self.ced_model.config

    @property
    def base_lm(self) -> nn.Module:
        return self.ced_model.base_lm

    @property
    def projector(self) -> nn.Module:
        return self.ced_model.projector

    def __setattr__(self, name: str, value: object) -> None:
        # nn.Module.__setattr__ registers a Module value as a wrapper submodule before a property setter can run.
        if name == "projector":
            self.ced_model.projector = value
            return
        super().__setattr__(name, value)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        modality_tokens: Tensor | None = None,
        insert_pos: int = 0,
        labels: Tensor | None = None,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
        log_masses: Tensor | None = None,
        m_ref: float | None = None,
    ) -> dict[str, object]:
        if modality_tokens is None and not isinstance(past_key_values, _MassWeightedPastKV):
            return self.ced_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                modality_tokens=None,
                insert_pos=insert_pos,
                labels=labels,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )

        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
        if modality_tokens is not None and past_key_values is not None:
            raise ValueError("cannot pass both modality_tokens and past_key_values")

        bsz, t_len = input_ids.shape
        device = input_ids.device
        ced = self.ced_model
        layers = ced.base_lm.model.layers
        rotary_emb = ced.base_lm.model.rotary_emb
        split = ced.config.split_layer
        mode = ced.config.mode
        new_caches: list[tuple[Tensor, Tensor, Tensor]] = []

        if past_key_values is not None:
            assert isinstance(past_key_values, _MassWeightedPastKV)
            if len(past_key_values) != len(layers):
                raise ValueError(f"expected {len(layers)} cached layers, got {len(past_key_values)}")
            hidden = ced.base_lm.model.embed_tokens(input_ids)
            cur_valid = (
                torch.ones((bsz, t_len), dtype=torch.bool, device=device)
                if attention_mask is None
                else attention_mask[:, -t_len:].bool()
            )
            rotary_cache: dict[int, tuple[Tensor, Tensor]] = {}
            cached_ins = past_key_values.insert_pos
            cached_bias = past_key_values.key_bias.to(dtype=hidden.dtype, device=device)

            for idx, layer in enumerate(layers):
                past_k, past_v, past_valid = past_key_values[idx]
                offset = int(past_k.shape[2])
                if offset not in rotary_cache:
                    q_pos_1 = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    rotary_cache[offset] = rotary_emb(hidden, q_pos_1)
                cos_q, sin_q = rotary_cache[offset]
                full_valid = torch.cat((past_valid, cur_valid), dim=1)

                if idx >= split:
                    q_pos = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    k_pos = torch.arange(0, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    sdpa_mask = build_mass_weighted_sdpa_mask(
                        q_pos,
                        k_pos,
                        full_valid,
                        insert_pos=cached_ins,
                        key_bias=cached_bias,
                        dtype=hidden.dtype,
                    )
                elif t_len == 1 and bool(full_valid.all()):
                    sdpa_mask = None
                else:
                    q_pos = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    k_pos = torch.arange(0, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    sdpa_mask = _build_sdpa_mask(q_pos, k_pos, full_valid, dtype=hidden.dtype)

                hidden, kv = ced._call_layer(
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

            logits = ced.base_lm.lm_head(ced.base_lm.model.norm(hidden))
            out_cache = _MassWeightedPastKV(new_caches, cached_ins, cached_bias) if use_cache else None
            return {"logits": logits, "loss": ced._compute_loss(logits, labels), "past_key_values": out_cache}

        assert modality_tokens is not None
        if isinstance(insert_pos, bool) or not isinstance(insert_pos, int) or not (0 <= insert_pos <= t_len):
            raise ValueError(f"insert_pos must satisfy 0 <= insert_pos <= {t_len}, got {insert_pos!r}")
        if modality_tokens.ndim != 3 or modality_tokens.shape[0] != bsz:
            raise ValueError(
                f"modality_tokens batch mismatch: expected ({bsz}, K, D), got {tuple(modality_tokens.shape)}"
            )
        m_len = int(modality_tokens.shape[1])
        use_m_ref = self.m_ref if m_ref is None else _check_float("m_ref", m_ref, min_val=0.0, strict_min=True)
        if log_masses is None:
            lm_2d = torch.zeros((bsz, m_len), dtype=torch.float32, device=device)
        else:
            lm_2d = log_masses.to(device=device)
            if lm_2d.ndim == 1:
                lm_2d = lm_2d.unsqueeze(0).expand(bsz, -1)
            if lm_2d.shape != (bsz, m_len):
                raise ValueError(f"log_masses shape {tuple(lm_2d.shape)} mismatches modality tokens {(bsz, m_len)}")
        hidden = ced.base_lm.model.embed_tokens(input_ids)
        key_bias = log_masses_to_key_bias(lm_2d, m_ref=use_m_ref).to(dtype=hidden.dtype, device=device)

        has_padding = attention_mask is not None and not bool(attention_mask.bool().all())
        text_valid = None if not has_padding else attention_mask.bool()
        full_valid: Tensor | None = None
        if has_padding:
            assert text_valid is not None
            mod_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)
            full_valid = torch.cat((text_valid[:, :insert_pos], mod_valid, text_valid[:, insert_pos:]), dim=1)

        full_pos = torch.arange(t_len + m_len, device=device).unsqueeze(0).expand(bsz, -1)
        text_pos_contig = torch.arange(t_len, device=device).unsqueeze(0).expand(bsz, -1)
        cos_lower, sin_lower = rotary_emb(hidden, text_pos_contig)
        lower_mask = _build_sdpa_mask(text_pos_contig, text_pos_contig, text_valid, dtype=hidden.dtype) if has_padding else None

        if mode in ("layer0", "b1_mid"):
            mod_emb = ced.projector(modality_tokens).to(dtype=hidden.dtype)
            cos_full, sin_full = rotary_emb(hidden, full_pos)
            upper_mask = build_mass_weighted_sdpa_mask(
                full_pos,
                full_pos,
                full_valid,
                insert_pos=insert_pos,
                key_bias=key_bias,
                dtype=hidden.dtype,
            )
            for idx, layer in enumerate(layers):
                if idx == split:
                    hidden = torch.cat((hidden[:, :insert_pos], mod_emb, hidden[:, insert_pos:]), dim=1)
                if idx < split:
                    hidden, kv = ced._call_layer(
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
                    hidden, kv = ced._call_layer(
                        layer,
                        hidden,
                        cos_q=cos_full,
                        sin_q=sin_full,
                        sdpa_mask=upper_mask,
                        is_causal=False,
                        key_valid=full_valid,
                        use_cache=use_cache,
                    )
                if use_cache and kv is not None:
                    new_caches.append(kv)
            text_hidden = torch.cat((hidden[:, :insert_pos], hidden[:, insert_pos + m_len :]), dim=1)
            logits = ced.base_lm.lm_head(ced.base_lm.model.norm(text_hidden))
            out_cache = _MassWeightedPastKV(new_caches, insert_pos, key_bias) if use_cache else None
            return {"logits": logits, "loss": ced._compute_loss(logits, labels), "past_key_values": out_cache}

        raw_kv_pairs = ced.projector(modality_tokens)
        kv_pairs = [(k.to(dtype=hidden.dtype), v.to(dtype=hidden.dtype)) for k, v in raw_kv_pairs]
        modal_pos = full_pos[:, insert_pos : insert_pos + m_len]
        text_pos_shifted = torch.cat((full_pos[:, :insert_pos], full_pos[:, insert_pos + m_len :]), dim=1)
        cos_shifted, sin_shifted = rotary_emb(hidden, text_pos_shifted)
        cos_modal, sin_modal = rotary_emb(hidden, modal_pos)
        upper_b2_mask = build_mass_weighted_sdpa_mask(
            text_pos_shifted,
            full_pos,
            full_valid,
            insert_pos=insert_pos,
            key_bias=key_bias,
            dtype=hidden.dtype,
        )
        for idx, layer in enumerate(layers):
            if idx < split:
                hidden, kv = ced._call_layer(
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
                hidden, kv = ced._call_layer(
                    layer,
                    hidden,
                    cos_q=cos_shifted,
                    sin_q=sin_shifted,
                    sdpa_mask=upper_b2_mask,
                    is_causal=False,
                    key_valid=full_valid,
                    modal_kv=kv_pairs[idx - split],
                    cos_m=cos_modal,
                    sin_m=sin_modal,
                    insert_pos=insert_pos,
                    use_cache=use_cache,
                )
            if use_cache and kv is not None:
                new_caches.append(kv)
        logits = ced.base_lm.lm_head(ced.base_lm.model.norm(hidden))
        out_cache = _MassWeightedPastKV(new_caches, insert_pos, key_bias) if use_cache else None
        return {"logits": logits, "loss": ced._compute_loss(logits, labels), "past_key_values": out_cache}


# =============================================================================
# 4. Extreme Sparse Modal Attention (Full KV Bank + Per-Query Top-k Masking)
# =============================================================================


def build_extreme_sparse_sdpa_mask(
    q_pos: Tensor,
    k_pos: Tensor,
    key_valid: Tensor | None,
    *,
    insert_pos: int,
    modal_len: int,
    topk_indices: Tensor,
    sparse_query_mask: Tensor | None = None,
    m_ref: float | None = 64.0,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build additive (B, 1, S_q, S_k) SDPA mask restricting each text query to its Top-k modal keys.

    All M modal tokens remain in the KV bank, while every query row with `sparse_query_mask=True`
    attends exclusively to `topk_indices[b, q, :]` within `[insert_pos, insert_pos + modal_len)`,
    calibrated with exact Theorem 5 logit bias `-log(k_eff / m_ref)` (or `0.0` if `m_ref is None`).
    """
    if q_pos.ndim != 2 or k_pos.ndim != 2 or q_pos.shape[0] != k_pos.shape[0]:
        raise ValueError(f"q_pos/k_pos must be 2D with matching batch size, got {tuple(q_pos.shape)} and {tuple(k_pos.shape)}")
    bsz, s_q = int(q_pos.shape[0]), int(q_pos.shape[1])
    s_k = int(k_pos.shape[1])
    ins = _check_pos_int("insert_pos", insert_pos, 0)
    m_len = _check_pos_int("modal_len", modal_len, 1)
    if ins + m_len > s_k:
        raise ValueError(f"insert_pos ({ins}) + modal_len ({m_len}) exceeds key length S_k ({s_k})")
    if topk_indices.ndim != 3 or topk_indices.shape[:2] != (bsz, s_q) or topk_indices.shape[2] < 1:
        raise ValueError(f"topk_indices must have shape ({bsz}, {s_q}, k >= 1), got {tuple(topk_indices.shape)}")
    if topk_indices.device != k_pos.device:
        raise ValueError(f"topk_indices on {topk_indices.device}, expected {k_pos.device}")
    idx_long = topk_indices.long()
    if bool((idx_long < 0).any()) or bool((idx_long >= m_len).any()):
        raise ValueError(f"topk_indices values must be in [0, {m_len - 1}]")
    k_eff = int(idx_long.shape[2])

    if sparse_query_mask is None:
        apply_sparse = torch.ones((bsz, s_q), dtype=torch.bool, device=k_pos.device)
    else:
        if sparse_query_mask.ndim != 2 or sparse_query_mask.shape != (bsz, s_q):
            raise ValueError(f"sparse_query_mask must have shape {(bsz, s_q)}, got {tuple(sparse_query_mask.shape)}")
        apply_sparse = sparse_query_mask.to(device=k_pos.device, dtype=torch.bool)

    allowed = k_pos.unsqueeze(1) <= q_pos.unsqueeze(2)
    if key_valid is not None:
        allowed = allowed & key_valid.unsqueeze(1).bool()

    modal_keep = torch.zeros((bsz, s_q, m_len), dtype=torch.bool, device=k_pos.device)
    modal_keep.scatter_(2, idx_long, True)

    allowed_modal = allowed[:, :, ins : ins + m_len]
    sparse_modal = torch.where(apply_sparse.unsqueeze(-1), allowed_modal & modal_keep, allowed_modal)
    allowed = allowed.clone()
    allowed[:, :, ins : ins + m_len] = sparse_modal

    empty_rows = ~allowed.any(dim=-1, keepdim=True)
    if empty_rows.any():
        fallback = torch.zeros_like(allowed)
        fallback[:, :, 0] = True
        allowed = allowed | (empty_rows & fallback)

    if m_ref is not None:
        m_ref_f = _check_float("m_ref", m_ref, min_val=0.0, strict_min=True)
        bias_val = -math.log(float(k_eff) / m_ref_f)
    else:
        bias_val = 0.0

    bias_grid = torch.zeros((bsz, s_q, s_k), dtype=dtype, device=k_pos.device)
    if bias_val != 0.0:
        modal_bias = torch.where(
            apply_sparse.unsqueeze(-1),
            torch.full((bsz, s_q, m_len), bias_val, dtype=dtype, device=k_pos.device),
            torch.zeros((bsz, s_q, m_len), dtype=dtype, device=k_pos.device),
        )
        bias_grid[:, :, ins : ins + m_len] = modal_bias

    mask = torch.where(allowed, bias_grid, torch.full_like(bias_grid, torch.finfo(dtype).min))
    return mask.unsqueeze(1)


class _SparsePastKV(tuple):
    """Per-layer KV cache carrying normalized L_split modal bank & Top-k metadata for exact decode parity."""

    insert_pos: int
    modal_len: int
    modal_unit: Tensor
    top_k: int
    m_ref: float | None

    def __new__(
        cls,
        layers_kv: Sequence[tuple[Tensor, Tensor, Tensor]],
        insert_pos: int,
        modal_len: int,
        modal_unit: Tensor,
        top_k: int,
        m_ref: float | None,
    ) -> _SparsePastKV:
        obj = super().__new__(cls, layers_kv)
        obj.insert_pos = insert_pos
        obj.modal_len = modal_len
        obj.modal_unit = modal_unit
        obj.top_k = top_k
        obj.m_ref = m_ref
        return obj


class ExtremeSparseModalWrapper(nn.Module):
    """Full-KV-bank extreme sparse modal attention wrapper around CedMultimodalLM.

    Keeps all M modal tokens in KV cache while masking every text/decode query at layers >= split_layer
    to attend strictly to its Top-k highest-cosine-similarity modal tokens in L_split space with exact
    Theorem 5 `-log(k_eff / m_ref)` mass calibration. Because lower layers (0..split_layer-1) are pure
    text, per-decode-token Top-k selection is mathematically identical between prefill and cached decode.
    """

    def __init__(
        self,
        ced_model: CedMultimodalLM,
        *,
        top_k: int = 16,
        m_ref: float | None = 64.0,
    ) -> None:
        super().__init__()
        if ced_model.config.mode not in ("layer0", "b1_mid"):
            raise ValueError(
                f"ExtremeSparseModalWrapper requires mode in ('layer0', 'b1_mid'), got {ced_model.config.mode!r}"
            )
        self.ced_model = ced_model
        self.top_k = _check_pos_int("top_k", top_k, 1)
        self.m_ref = None if m_ref is None else _check_float("m_ref", m_ref, min_val=0.0, strict_min=True)
        self.last_modal_density: float | None = None

    @property
    def config(self):
        return self.ced_model.config

    @property
    def base_lm(self) -> nn.Module:
        return self.ced_model.base_lm

    @property
    def projector(self) -> nn.Module:
        return self.ced_model.projector

    def __setattr__(self, name: str, value: object) -> None:
        # nn.Module.__setattr__ registers a Module value as a wrapper submodule before a property setter can run.
        if name == "projector":
            self.ced_model.projector = value
            return
        super().__setattr__(name, value)

    @staticmethod
    def _select_topk_modal(query_hidden: Tensor, modal_unit: Tensor, k_eff: int) -> Tensor:
        with torch.autocast(device_type=query_hidden.device.type, enabled=False):
            q_u = F.normalize(query_hidden.float(), dim=-1, eps=1e-8)
            sim = torch.bmm(q_u, modal_unit.float().transpose(1, 2))  # (B, S_q, M)
            return torch.topk(sim, k_eff, dim=-1).indices

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        modality_tokens: Tensor | None = None,
        insert_pos: int = 0,
        labels: Tensor | None = None,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
        top_k: int | None = None,
        m_ref: float | None = None,
    ) -> dict[str, object]:
        if modality_tokens is None and not isinstance(past_key_values, _SparsePastKV):
            self.last_modal_density = None
            return self.ced_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                modality_tokens=None,
                insert_pos=insert_pos,
                labels=labels,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )

        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, T), got {tuple(input_ids.shape)}")
        if modality_tokens is not None and past_key_values is not None:
            raise ValueError("cannot pass both modality_tokens and past_key_values")

        bsz, t_len = input_ids.shape
        device = input_ids.device
        ced = self.ced_model
        layers = ced.base_lm.model.layers
        rotary_emb = ced.base_lm.model.rotary_emb
        split = int(ced.config.split_layer)
        new_caches: list[tuple[Tensor, Tensor, Tensor]] = []

        # Incremental cached decode path: computes exact L_split query states -> identical Top-k indices.
        if past_key_values is not None:
            assert isinstance(past_key_values, _SparsePastKV)
            if len(past_key_values) != len(layers):
                raise ValueError(f"expected {len(layers)} cached layers, got {len(past_key_values)}")
            hidden = ced.base_lm.model.embed_tokens(input_ids)
            cur_valid = (
                torch.ones((bsz, t_len), dtype=torch.bool, device=device)
                if attention_mask is None
                else attention_mask[:, -t_len:].bool()
            )
            rotary_cache: dict[int, tuple[Tensor, Tensor]] = {}
            cached_ins = past_key_values.insert_pos
            cached_m_len = past_key_values.modal_len
            cached_mod_u = past_key_values.modal_unit.to(device=device)
            k_eff = min(past_key_values.top_k if top_k is None else _check_pos_int("top_k", top_k, 1), cached_m_len)
            use_m_ref = past_key_values.m_ref if m_ref is None else _check_float("m_ref", m_ref, min_val=0.0, strict_min=True)
            upper_mask: Tensor | None = None

            for idx, layer in enumerate(layers):
                past_k, past_v, past_valid = past_key_values[idx]
                offset = int(past_k.shape[2])
                if offset not in rotary_cache:
                    q_pos_1 = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    rotary_cache[offset] = rotary_emb(hidden, q_pos_1)
                cos_q, sin_q = rotary_cache[offset]
                full_valid = torch.cat((past_valid, cur_valid), dim=1)

                if idx == split:
                    topk_step = self._select_topk_modal(hidden, cached_mod_u, k_eff)
                    q_pos = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    k_pos = torch.arange(0, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    upper_mask = build_extreme_sparse_sdpa_mask(
                        q_pos,
                        k_pos,
                        full_valid,
                        insert_pos=cached_ins,
                        modal_len=cached_m_len,
                        topk_indices=topk_step,
                        sparse_query_mask=torch.ones((bsz, t_len), dtype=torch.bool, device=device),
                        m_ref=use_m_ref,
                        dtype=hidden.dtype,
                    )
                    self.last_modal_density = float(k_eff) / float(cached_m_len)

                if idx >= split:
                    sdpa_mask = upper_mask
                elif t_len == 1 and bool(full_valid.all()):
                    sdpa_mask = None
                else:
                    q_pos = torch.arange(offset, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    k_pos = torch.arange(0, offset + t_len, device=device).unsqueeze(0).expand(bsz, -1)
                    sdpa_mask = _build_sdpa_mask(q_pos, k_pos, full_valid, dtype=hidden.dtype)

                hidden, kv = ced._call_layer(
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

            logits = ced.base_lm.lm_head(ced.base_lm.model.norm(hidden))
            out_cache = (
                _SparsePastKV(new_caches, cached_ins, cached_m_len, cached_mod_u, k_eff, use_m_ref)
                if use_cache
                else None
            )
            return {"logits": logits, "loss": ced._compute_loss(logits, labels), "past_key_values": out_cache}

        # Multimodal prefill path.
        assert modality_tokens is not None
        if isinstance(insert_pos, bool) or not isinstance(insert_pos, int) or not (0 <= insert_pos <= t_len):
            raise ValueError(f"insert_pos must satisfy 0 <= insert_pos <= {t_len}, got {insert_pos!r}")
        if modality_tokens.ndim != 3 or modality_tokens.shape[0] != bsz:
            raise ValueError(
                f"modality_tokens batch mismatch: expected ({bsz}, M, D), got {tuple(modality_tokens.shape)}"
            )

        m_len = int(modality_tokens.shape[1])
        k_req = self.top_k if top_k is None else _check_pos_int("top_k", top_k, 1)
        k_eff = min(k_req, m_len)
        use_m_ref = self.m_ref if m_ref is None else _check_float("m_ref", m_ref, min_val=0.0, strict_min=True)

        has_padding = attention_mask is not None and not bool(attention_mask.bool().all())
        text_valid = None if not has_padding else attention_mask.bool()
        hidden = ced.base_lm.model.embed_tokens(input_ids)
        mod_emb = ced.projector(modality_tokens).to(dtype=hidden.dtype)
        with torch.autocast(device_type=device.type, enabled=False):
            modal_unit = F.normalize(mod_emb.float(), dim=-1, eps=1e-8)

        full_valid: Tensor | None = None
        if has_padding:
            assert text_valid is not None
            mod_valid = torch.ones((bsz, m_len), dtype=torch.bool, device=device)
            full_valid = torch.cat((text_valid[:, :insert_pos], mod_valid, text_valid[:, insert_pos:]), dim=1)

        full_pos = torch.arange(t_len + m_len, device=device).unsqueeze(0).expand(bsz, -1)
        text_pos_contig = torch.arange(t_len, device=device).unsqueeze(0).expand(bsz, -1)
        cos_lower, sin_lower = rotary_emb(hidden, text_pos_contig)
        cos_full, sin_full = rotary_emb(hidden, full_pos)
        lower_mask = _build_sdpa_mask(text_pos_contig, text_pos_contig, text_valid, dtype=hidden.dtype) if has_padding else None

        upper_mask = None
        for idx, layer in enumerate(layers):
            if idx == split:
                topk_text = self._select_topk_modal(hidden, modal_unit, k_eff)  # (B, T, k_eff)
                dummy_modal = torch.zeros((bsz, m_len, k_eff), dtype=torch.long, device=device)
                topk_full = torch.cat((topk_text[:, :insert_pos], dummy_modal, topk_text[:, insert_pos:]), dim=1)
                sparse_q_mask = torch.ones((bsz, t_len + m_len), dtype=torch.bool, device=device)
                sparse_q_mask[:, insert_pos : insert_pos + m_len] = False
                upper_mask = build_extreme_sparse_sdpa_mask(
                    full_pos,
                    full_pos,
                    full_valid,
                    insert_pos=insert_pos,
                    modal_len=m_len,
                    topk_indices=topk_full,
                    sparse_query_mask=sparse_q_mask,
                    m_ref=use_m_ref,
                    dtype=hidden.dtype,
                )
                self.last_modal_density = float(k_eff) / float(m_len)
                hidden = torch.cat((hidden[:, :insert_pos], mod_emb, hidden[:, insert_pos:]), dim=1)

            if idx < split:
                hidden, kv = ced._call_layer(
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
                hidden, kv = ced._call_layer(
                    layer,
                    hidden,
                    cos_q=cos_full,
                    sin_q=sin_full,
                    sdpa_mask=upper_mask,
                    is_causal=False,
                    key_valid=full_valid,
                    use_cache=use_cache,
                )
            if use_cache and kv is not None:
                new_caches.append(kv)

        text_hidden = torch.cat((hidden[:, :insert_pos], hidden[:, insert_pos + m_len :]), dim=1)
        logits = ced.base_lm.lm_head(ced.base_lm.model.norm(text_hidden))
        out_cache = (
            _SparsePastKV(new_caches, insert_pos, m_len, modal_unit, k_eff, use_m_ref)
            if use_cache
            else None
        )
        return {"logits": logits, "loss": ced._compute_loss(logits, labels), "past_key_values": out_cache}
