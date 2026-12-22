"""Numerical-only Chronos-3 time-series orthogonal-split adapter (5th modality)."""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from language_native.core.orthogonal_split import OrthogonalFrame, resolve_shared_dim

__all__ = [
    "CHRONOS3_NUM_QUANTILES",
    "SplitChronos3Adapter",
    "apply_orthogonal_subspace_mode",
    "left_pad_series_batch",
    "pool_valid_context_tokens",
]

CHRONOS3_NUM_QUANTILES: int = 103


def _assert_no_text_input(text: Any) -> None:
    if text is not None:
        raise ValueError("SplitChronos3Adapter enforces strict numerical-only inputs: text must be None")


def left_pad_series_batch(
    series_list: list[Tensor] | tuple[Tensor, ...],
    *,
    max_context_len: int = 1024,
    patch_size: int = 16,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    """Right-align and left-pad variable-length 1D series with NaN/mask=0 to a multiple of ``patch_size``."""
    if not series_list:
        raise ValueError("series_list must be non-empty")
    if max_context_len < patch_size:
        raise ValueError(f"max_context_len={max_context_len} must be >= patch_size={patch_size}")

    trimmed: list[Tensor] = []
    max_len = 0
    for idx, seq in enumerate(series_list):
        t = seq.detach().to(dtype=torch.float32).reshape(-1)
        if t.numel() == 0:
            raise ValueError(f"Empty time series at batch index {idx}")
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"Non-finite values in time series at batch index {idx}")
        if t.numel() > max_context_len:
            t = t[-max_context_len:]
        trimmed.append(t)
        if t.numel() > max_len:
            max_len = int(t.numel())

    padded_len = ((max_len + patch_size - 1) // patch_size) * patch_size
    bsz = len(trimmed)
    ctx = torch.full((bsz, padded_len), float("nan"), dtype=torch.float32)
    mask = torch.zeros((bsz, padded_len), dtype=torch.float32)
    for i, t in enumerate(trimmed):
        n = int(t.numel())
        ctx[i, padded_len - n :] = t
        mask[i, padded_len - n :] = 1.0
    if device is not None:
        ctx = ctx.to(device=device, non_blocking=True)
        mask = mask.to(device=device, non_blocking=True)
    return ctx, mask


def pool_valid_context_tokens(
    ctx_hidden: Tensor,
    patched_context_mask: Tensor,
    *,
    pool_tokens: int,
) -> Tensor:
    """Adaptively resample only observed (non-padded) context patch embeddings to ``(B, pool_tokens, D)``."""
    if ctx_hidden.ndim != 3:
        raise ValueError(f"ctx_hidden must be 3D (B, P, D), got {tuple(ctx_hidden.shape)}")
    if patched_context_mask.ndim != 2 or patched_context_mask.shape != ctx_hidden.shape[:2]:
        raise ValueError(
            f"patched_context_mask shape {tuple(patched_context_mask.shape)} != {tuple(ctx_hidden.shape[:2])}"
        )
    if pool_tokens < 1:
        raise ValueError(f"pool_tokens must be >= 1, got {pool_tokens}")

    bsz, _, dim = ctx_hidden.shape
    mask_bool = patched_context_mask.bool()
    pooled_rows: list[Tensor] = []
    for b in range(bsz):
        valid_idx = torch.nonzero(mask_bool[b], as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            raise ValueError(f"Batch index {b} has zero valid observed context patches")
        v = ctx_hidden[b, valid_idx, :]
        if int(v.shape[0]) == int(pool_tokens):
            pooled_rows.append(v)
        elif int(v.shape[0]) == 1:
            pooled_rows.append(v.expand(int(pool_tokens), dim))
        else:
            resampled = F.interpolate(
                v.transpose(0, 1).unsqueeze(0),
                size=int(pool_tokens),
                mode="linear",
                align_corners=False,
            )
            pooled_rows.append(resampled.squeeze(0).transpose(0, 1))
    return torch.stack(pooled_rows, dim=0)


def apply_orthogonal_subspace_mode(
    hidden: Tensor,
    q_frame: Tensor,
    *,
    shared_dim: int,
    mode: str = "full",
) -> Tensor:
    """Rotate ``hidden`` by ``Q in SO(D)``, optionally isolate a subspace, and invert via ``Q^T``."""
    if mode not in ("full", "hp_only", "hs_only"):
        raise ValueError(f"Unsupported subspace mode {mode!r}; expected 'full', 'hp_only', or 'hs_only'")
    if hidden.shape[-1] != q_frame.shape[0] or q_frame.shape[0] != q_frame.shape[1]:
        raise ValueError(f"Shape mismatch: hidden={tuple(hidden.shape)}, q_frame={tuple(q_frame.shape)}")
    dim = int(hidden.shape[-1])
    if not (1 <= int(shared_dim) < dim):
        raise ValueError(f"shared_dim={shared_dim} must be in [1, {dim - 1}]")

    orig_dtype = hidden.dtype
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        q32 = q_frame.to(device=hidden.device, dtype=torch.float32)
        h_rot = hidden.float() @ q32
        if mode == "hp_only":
            h_rot = torch.cat([torch.zeros_like(h_rot[..., :shared_dim]), h_rot[..., shared_dim:]], dim=-1)
        elif mode == "hs_only":
            h_rot = torch.cat([h_rot[..., :shared_dim], torch.zeros_like(h_rot[..., shared_dim:])], dim=-1)
        reconstructed = h_rot @ q32.transpose(0, 1)
    return reconstructed.to(dtype=orig_dtype)


class SplitChronos3Adapter(nn.Module):
    """Numerical-only Chronos-3 adapter with ``SO(d)`` orthogonal ``[H_s | H_p]`` split.

    Enforces ``text=None`` on every public entrypoint so time-series tokens contain strictly
    numerical context with zero text-covariate leakage, supports optional top-k block unfreezing
    with a frozen teacher snapshot, and preserves the native 103-quantile forecasting head.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        feature_dim: int,
        shared_dim: int = 0,
        unfreeze_top_k: int = 0,
        keep_teacher_copy: bool = False,
        num_quantiles: int = CHRONOS3_NUM_QUANTILES,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        self.shared_dim = resolve_shared_dim(self.feature_dim, shared_dim=int(shared_dim))
        self.num_quantiles = int(num_quantiles)
        if self.num_quantiles < 1:
            raise ValueError(f"num_quantiles must be >= 1, got {num_quantiles}")
        self.ortho_frame = OrthogonalFrame(self.feature_dim)

        self.unfreeze_top_k = 0
        self.teacher_top_blocks: nn.ModuleList | None = None
        self.teacher_final_ln: nn.Module | None = None
        self.configure_top_k_unfreezing(unfreeze_top_k, keep_teacher_copy=keep_teacher_copy)

    def _resolve_encoder_blocks(self) -> tuple[nn.ModuleList | None, nn.Module | None]:
        enc = getattr(self.backbone, "encoder", self.backbone)
        blocks = getattr(enc, "block", None)
        if blocks is None:
            blocks = getattr(enc, "blocks", None)
        if blocks is None:
            blocks = getattr(enc, "layers", None)
        final_ln = getattr(enc, "final_layer_norm", getattr(enc, "norm", None))
        return blocks, final_ln

    def configure_top_k_unfreezing(self, top_k: int, *, keep_teacher_copy: bool = False) -> int:
        """Freeze the base backbone and optionally unfreeze the top ``top_k`` encoder blocks."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError(f"top_k must be int >= 0, got {top_k!r}")
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.teacher_top_blocks = None
        self.teacher_final_ln = None

        blocks, final_ln = self._resolve_encoder_blocks()
        if top_k == 0:
            self.unfreeze_top_k = 0
            return 0
        if blocks is None:
            raise ValueError("Cannot unfreeze top_k > 0: backbone has no encoder block/blocks/layers module list")
        n_layers = len(blocks)
        if top_k > n_layers:
            raise ValueError(f"top_k={top_k} exceeds backbone encoder depth {n_layers}")

        split_idx = n_layers - top_k
        for blk in blocks[split_idx:]:
            blk.requires_grad_(True)
        if final_ln is not None:
            final_ln.requires_grad_(True)
        if keep_teacher_copy:
            self.teacher_top_blocks = copy.deepcopy(nn.ModuleList(list(blocks[split_idx:])))
            self.teacher_top_blocks.requires_grad_(False)
            self.teacher_top_blocks.eval()
            if final_ln is not None:
                self.teacher_final_ln = copy.deepcopy(final_ln)
                self.teacher_final_ln.requires_grad_(False)
                self.teacher_final_ln.eval()
        self.unfreeze_top_k = top_k
        return split_idx

    def orthogonal_matrix(self) -> Tensor:
        return self.ortho_frame()

    def split_tokens(self, hidden: Tensor, *, frame: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Rotate ``hidden`` by ``Q in SO(d)`` and return orthogonal ``(H_s, H_p)`` halves."""
        if hidden.ndim != 3 or int(hidden.shape[-1]) != self.feature_dim:
            raise ValueError(f"expected 3D (B, K, {self.feature_dim}), got {tuple(hidden.shape)}")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            q = self.ortho_frame() if frame is None else frame.float()
            h_rot = hidden.float() @ q.to(device=hidden.device, dtype=torch.float32)
            return h_rot[..., : self.shared_dim], h_rot[..., self.shared_dim :]

    def reconstruct_tokens(self, h_s: Tensor, h_p: Tensor, *, frame: Tensor | None = None) -> Tensor:
        """Exact orthogonal inverse ``[H_s | H_p] Q^T``."""
        with torch.autocast(device_type=h_s.device.type, enabled=False):
            q = self.ortho_frame() if frame is None else frame.float()
            cat = torch.cat((h_s.float(), h_p.float()), dim=-1)
            return cat @ q.to(device=cat.device, dtype=torch.float32).transpose(0, 1)

    def encode(
        self,
        context: Tensor,
        context_mask: Tensor | None = None,
        *,
        text: Any = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode numerical time-series context with fail-closed ``text=None`` guard.

        Returns ``(h_full, h_s, h_p)`` where ``[h_s | h_p] = h_full @ Q``.
        """
        _assert_no_text_input(text)
        if hasattr(self.backbone, "encode_numerical") and callable(self.backbone.encode_numerical):
            h_full = self.backbone.encode_numerical(context, context_mask=context_mask, **kwargs)
        else:
            out = self.backbone(context, context_mask=context_mask, **kwargs) if context_mask is not None else self.backbone(context, **kwargs)
            h_full = out[0] if isinstance(out, tuple) else out
        if h_full.ndim != 3 or int(h_full.shape[-1]) != self.feature_dim:
            raise ValueError(
                f"backbone output must have shape (B, K, {self.feature_dim}), got {tuple(h_full.shape)}"
            )
        h_s, h_p = self.split_tokens(h_full)
        return h_full, h_s, h_p

    def forward_student_and_teacher(
        self,
        context: Tensor,
        context_mask: Tensor | None = None,
        *,
        text: Any = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor]:
        """Compute matched ``(h_student, h_teacher)`` hidden states (strict ``text=None``).

        When ``unfreeze_top_k == 0`` or no teacher snapshot was kept, returns ``(h_full, h_full.detach())``.
        When top blocks are unfrozen with ``keep_teacher_copy=True``, captures the frozen lower-block
        input to the unfrozen tail and runs the frozen teacher snapshot on that identical activation.
        """
        _assert_no_text_input(text)
        blocks, final_ln = self._resolve_encoder_blocks()
        if (
            self.unfreeze_top_k == 0
            or self.teacher_top_blocks is None
            or blocks is None
        ):
            h_full, _, _ = self.encode(context, context_mask=context_mask, text=None, **kwargs)
            return h_full, h_full.detach()

        split_idx = len(blocks) - self.unfreeze_top_k
        captured: dict[int, tuple[tuple[Any, ...], dict[str, Any]]] = {}

        def _make_hook(offset: int):
            def _capture_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kw: dict[str, Any]) -> None:
                captured[offset] = (
                    tuple(a.detach() if isinstance(a, Tensor) else a for a in args),
                    {k: (v.detach() if isinstance(v, Tensor) else v) for k, v in kw.items()},
                )

            return _capture_pre_hook

        handles = [
            blocks[split_idx + i].register_forward_pre_hook(_make_hook(i), with_kwargs=True)
            for i in range(self.unfreeze_top_k)
        ]
        try:
            h_student, _, _ = self.encode(context, context_mask=context_mask, text=None, **kwargs)
        finally:
            for handle in handles:
                handle.remove()

        if 0 not in captured:
            raise RuntimeError(f"Failed to capture frozen stem activation at block {split_idx}")

        def _extract_hidden_and_key(
            args: tuple[Any, ...], kw: dict[str, Any]
        ) -> tuple[Tensor, str | None]:
            if args and isinstance(args[0], Tensor):
                return args[0], None
            for cand in ("hidden_states", "x", "inputs", "input"):
                if cand in kw and isinstance(kw[cand], Tensor):
                    return kw[cand], cand
            raise RuntimeError(
                f"Block at offset 0 received neither positional Tensor nor recognized keyword hidden tensor (kwargs={sorted(kw)})"
            )

        with torch.no_grad():
            h_t, _ = _extract_hidden_and_key(*captured[0])
            for i, blk in enumerate(self.teacher_top_blocks):
                layer_args, layer_kw = captured.get(i, captured[0])
                if layer_args and isinstance(layer_args[0], Tensor):
                    out = blk(h_t, *layer_args[1:], **layer_kw)
                else:
                    _, h_key = _extract_hidden_and_key(layer_args, layer_kw)
                    assert h_key is not None
                    call_kw = dict(layer_kw)
                    call_kw[h_key] = h_t
                    out = blk(*layer_args, **call_kw)
                h_t = out[0] if isinstance(out, tuple) else out
            if self.teacher_final_ln is not None:
                h_t = self.teacher_final_ln(h_t)
        return h_student, h_t.detach()

    @torch.inference_mode()
    def forecast(
        self,
        context: Tensor,
        context_mask: Tensor | None = None,
        *,
        mode: str = "full",
        text: Any = None,
        **kwargs: Any,
    ) -> Tensor:
        """Decode probabilistic quantile forecasts through the frozen native head (strict ``text=None``)."""
        _assert_no_text_input(text)
        if mode not in ("stock", "full", "hp_only", "hs_only"):
            raise ValueError(f"Unsupported forecast mode {mode!r}; expected 'stock', 'full', 'hp_only', or 'hs_only'")
        h_full, _, _ = self.encode(context, context_mask=context_mask, text=None, **kwargs)
        if mode != "stock":
            q = self.orthogonal_matrix()
            h_dec = apply_orthogonal_subspace_mode(h_full, q, shared_dim=self.shared_dim, mode=mode)
        else:
            h_dec = h_full
        if hasattr(self.backbone, "decode") and callable(self.backbone.decode):
            return self.backbone.decode(h_dec)
        if hasattr(self.backbone, "output_patch_embedding") and callable(self.backbone.output_patch_embedding):
            return self.backbone.output_patch_embedding(h_dec)
        raise AttributeError("backbone must implement .decode(hidden) or .output_patch_embedding(hidden)")
