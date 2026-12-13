"""Unified split encoder adapters for 2025-2026 SOTA multi-modal backbones.

Every adapter follows the exact v2 / v2 split-encoder contract:
- Frozen stem + frozen lower transformer blocks execute once under ``torch.no_grad()``.
- Top-k blocks and final norm branch into a frozen teacher copy and a trainable student copy.
- ``forward_student_and_teacher(x, **kwargs)`` returns ``(h_student, h_teacher)`` of shape ``(B, M, D)``.
- ``encode_student_patches(x, **kwargs)`` returns ``(B, M, D)`` under ``torch.inference_mode()``.
- ``trainable_parameters()`` returns only trainable student top-k parameters.
"""

from __future__ import annotations

import contextlib
import copy
import filecmp
import importlib
import importlib.util
import inspect
import math
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from language_native.encoders.registry import EncoderSpec, Modality, SOTA_ENCODERS, get_encoder

__all__ = [
    "ESMC_PURE_TORCH_MIRRORS",
    "SUPPORTED_SOTA_ADAPTERS",
    "SplitSotaEncoder",
    "SplitHfVitEncoder",
    "SplitHfDinov3Encoder",
    "SplitIJepaEncoder",
    "SplitTimmEvaEncoder",
    "SplitTipsv2HfEncoder",
    "SplitCRadioV4Encoder",
    "SplitVjepa2Encoder",
    "SplitDashengEncoder",
    "SplitEatSotaEncoder",
    "SplitOpenClipVitEncoder",
    "SplitEsmcEncoder",
    "list_supported_sota_adapters",
    "wrap_split_sota_encoder",
    "build_split_sota_encoder",
    "load_cradio_direct_safetensors",
]

ESMC_PURE_TORCH_MIRRORS: dict[str, str] = {
    "esmc_300m": "Synthyra/ESMplusplus_small",
    "esmc_600m": "Synthyra/ESMplusplus_large",
}


def _validate_positive_int(name: str, val: object, min_val: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {val!r}")
    return val


def _validate_unfreeze_top_k(unfreeze_top_k: int, n_layers: int) -> int:
    _validate_positive_int("n_layers", n_layers, 1)
    k = _validate_positive_int("unfreeze_top_k", unfreeze_top_k, 0)
    if k > n_layers:
        raise ValueError(f"unfreeze_top_k ({k}) exceeds encoder depth ({n_layers})")
    return k


def _extract_tensor(out: Any) -> Tensor:
    if isinstance(out, Tensor):
        return out
    if isinstance(out, tuple) and out and isinstance(out[0], Tensor):
        return out[0]
    if hasattr(out, "last_hidden_state") and isinstance(out.last_hidden_state, Tensor):
        return out.last_hidden_state
    raise TypeError(f"Expected Tensor or tuple starting with Tensor from block, got {type(out).__name__}")


def _resolve_local_snapshot(path_str: str) -> str | None:
    """Resolve either a direct checkpoint dir or an HF hub cache models--* directory."""
    root = Path(path_str)
    if not root.exists():
        return None
    if (root / "config.json").is_file() or (root / "open_clip_config.json").is_file():
        return str(root)
    refs_main = root / "refs" / "main"
    snapshots_dir = root / "snapshots"
    if refs_main.is_file() and snapshots_dir.is_dir():
        rev = refs_main.read_text(encoding="utf-8").strip()
        candidate = snapshots_dir / rev
        if candidate.is_dir():
            return str(candidate)
    if snapshots_dir.is_dir():
        candidates = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
        if candidates:
            return str(candidates[-1])
    return None


def _signature_param_names(fn: Callable[..., Any]) -> frozenset[str]:
    return frozenset(inspect.signature(fn).parameters.keys())


def _infer_hidden_dim(norm: nn.Module, spec_key: str) -> int:
    if hasattr(norm, "normalized_shape"):
        shape = norm.normalized_shape
        if isinstance(shape, (tuple, list)) and shape:
            return int(shape[-1])
        if isinstance(shape, int):
            return int(shape)
    if hasattr(norm, "weight") and isinstance(norm.weight, Tensor) and norm.weight.ndim >= 1:
        return int(norm.weight.shape[-1])
    if spec_key in SOTA_ENCODERS:
        return SOTA_ENCODERS[spec_key].hidden_dim
    raise ValueError(f"Could not infer hidden_dim for {spec_key!r}")


class SplitSotaEncoder(nn.Module):
    """Base split-backbone wrapper sharing one frozen lower pass between teacher and student top blocks."""

    def __init__(
        self,
        *,
        spec_key: str,
        hidden_dim: int,
        layers: Sequence[nn.Module],
        norm: nn.Module,
        unfreeze_top_k: int,
        drop_prefix: int,
    ) -> None:
        super().__init__()
        if not isinstance(spec_key, str) or not spec_key.strip():
            raise ValueError(f"spec_key must be a non-empty string, got {spec_key!r}")
        _validate_positive_int("hidden_dim", hidden_dim, 1)
        _validate_positive_int("drop_prefix", drop_prefix, 0)

        layer_list = list(layers)
        n_layers = len(layer_list)
        k = _validate_unfreeze_top_k(unfreeze_top_k, n_layers)

        self.spec_key: str = spec_key
        self.hidden_dim: int = hidden_dim
        self.num_layers: int = n_layers
        self.unfreeze_top_k: int = k
        self.split: int = n_layers - k
        self.drop_prefix: int = drop_prefix

        self.lower_layers = nn.ModuleList(layer_list[: self.split])
        self.student_layers = nn.ModuleList(layer_list[self.split :])
        self.student_norm: nn.Module = norm
        self.teacher_layers = copy.deepcopy(self.student_layers)
        self.teacher_norm: nn.Module = copy.deepcopy(self.student_norm)
        self._block_sig_cache: dict[int, tuple[frozenset[str], int]] = {}

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        """Subclasses return all frozen stem/auxiliary submodules (excluding lower/teacher layers)."""
        return ()

    def _extra_frozen_parameters(self) -> tuple[nn.Parameter, ...]:
        """Subclasses return any direct stem nn.Parameters (e.g. cls_token, pos_embed) to keep frozen."""
        return ()

    def _all_frozen_modules(self) -> tuple[nn.Module, ...]:
        return (
            *self._extra_frozen_modules(),
            self.lower_layers,
            self.teacher_layers,
            self.teacher_norm,
        )

    def _finalize_freezing(self) -> None:
        for mod in self._all_frozen_modules():
            mod.eval()
            for param in mod.parameters():
                param.requires_grad_(False)
        for param in self._extra_frozen_parameters():
            param.requires_grad_(False)
        for mod in (self.student_layers, self.student_norm):
            if self.unfreeze_top_k == 0:
                mod.eval()
                for param in mod.parameters():
                    param.requires_grad_(False)
            else:
                for param in mod.parameters():
                    param.requires_grad_(True)

    def train(self, mode: bool = True) -> SplitSotaEncoder:
        super().train(mode)
        for mod in self._all_frozen_modules():
            mod.eval()
        if self.unfreeze_top_k == 0:
            self.student_layers.eval()
            self.student_norm.eval()
        return self

    def _block_signature(self, blk: nn.Module) -> tuple[frozenset[str], int]:
        key = id(blk)
        cached = self._block_sig_cache.get(key)
        if cached is None:
            params = inspect.signature(blk.forward).parameters
            cached = (frozenset(params.keys()), len(params))
            self._block_sig_cache[key] = cached
        return cached

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        """Run frozen stem/embeddings and return ``(hidden_states, context_dict)``."""
        raise NotImplementedError

    def _run_block(self, blk: nn.Module, h: Tensor, layer_idx: int, ctx: dict[str, Any]) -> Tensor:
        """Execute a single transformer block at global depth ``layer_idx``."""
        del layer_idx, ctx
        return _extract_tensor(blk(h))

    def _run_block_stack(
        self,
        h: Tensor,
        blocks: nn.ModuleList,
        norm: nn.Module,
        start_idx: int,
        ctx: dict[str, Any],
    ) -> Tensor:
        for offset, blk in enumerate(blocks):
            h = self._run_block(blk, h, start_idx + offset, ctx)
        return norm(h)

    def _postprocess_tokens(self, h: Tensor, ctx: dict[str, Any]) -> Tensor:
        del ctx
        if self.drop_prefix == 0:
            return h
        if h.shape[1] <= self.drop_prefix:
            raise ValueError(
                f"{self.spec_key}: sequence length {h.shape[1]} must exceed drop_prefix={self.drop_prefix}"
            )
        return h[:, self.drop_prefix :, :]

    def forward_student_and_teacher(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, Tensor]:
        """Return ``(h_student_patches, h_teacher_patches)`` of shape ``(B, M, D)`` sharing one frozen lower pass."""
        with torch.no_grad():
            h, ctx = self._prepare_lower_input(x, **kwargs)
            for idx, blk in enumerate(self.lower_layers):
                h = self._run_block(blk, h, idx, ctx)
            h_teacher_full = self._run_block_stack(h, self.teacher_layers, self.teacher_norm, self.split, ctx)
            h_teacher = self._postprocess_tokens(h_teacher_full, ctx)
        if self.unfreeze_top_k == 0:
            with torch.no_grad():
                h_student_full = self._run_block_stack(h.detach(), self.student_layers, self.student_norm, self.split, ctx)
                h_student = self._postprocess_tokens(h_student_full, ctx)
            return h_student, h_teacher
        h_student_full = self._run_block_stack(h.detach(), self.student_layers, self.student_norm, self.split, ctx)
        h_student = self._postprocess_tokens(h_student_full, ctx)
        return h_student, h_teacher

    @torch.inference_mode()
    def encode_student_patches(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Return student patch/sequence embeddings ``(B, M, D)`` under inference mode."""
        h, ctx = self._prepare_lower_input(x, **kwargs)
        for idx, blk in enumerate(self.lower_layers):
            h = self._run_block(blk, h, idx, ctx)
        h_full = self._run_block_stack(h, self.student_layers, self.student_norm, self.split, ctx)
        return self._postprocess_tokens(h_full, ctx)

    def trainable_parameters(self) -> list[nn.Parameter]:
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for param in (*self.student_layers.parameters(), *self.student_norm.parameters()):
            if param.requires_grad and id(param) not in seen:
                seen.add(id(param))
                params.append(param)
        return params


class SplitHfVitEncoder(SplitSotaEncoder):
    """Split HF ViT adapter for DINOv2, RAD-DINO, RAD-DINO-MAIRA-2, SigLIP2, and MedSigLIP."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str,
        unfreeze_top_k: int = 6,
        drop_prefix: int | None = None,
    ) -> None:
        vision = base_model.vision_model if hasattr(base_model, "vision_model") else base_model
        if not hasattr(vision, "embeddings") or not hasattr(vision, "encoder"):
            raise ValueError(f"{spec_key}: expected HF vision model with embeddings and encoder")

        encoder = vision.encoder
        if hasattr(encoder, "layers"):
            layers = encoder.layers
        elif hasattr(encoder, "layer"):
            layers = encoder.layer
        else:
            raise ValueError(f"{spec_key}: encoder has neither 'layers' nor 'layer'")

        if hasattr(vision, "post_layernorm"):
            norm = vision.post_layernorm
            default_drop = 0
        elif hasattr(vision, "layernorm"):
            norm = vision.layernorm
            cfg = getattr(vision, "config", None)
            default_drop = 1 + int(getattr(cfg, "num_register_tokens", 0))
        else:
            raise ValueError(f"{spec_key}: vision model has neither 'post_layernorm' nor 'layernorm'")

        resolved_drop = default_drop if drop_prefix is None else drop_prefix
        hidden_dim = _infer_hidden_dim(norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=layers,
            norm=norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=resolved_drop,
        )
        self.embeddings: nn.Module = vision.embeddings
        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        return (self.embeddings,)

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        if x.ndim != 4:
            raise ValueError(f"{self.spec_key}: expected 4D image tensor (B, C, H, W), got {tuple(x.shape)}")
        del kwargs
        return self.embeddings(x), {}

    def _run_block(self, blk: nn.Module, h: Tensor, layer_idx: int, ctx: dict[str, Any]) -> Tensor:
        del layer_idx, ctx
        param_names, param_count = self._block_signature(blk)
        if "attention_mask" in param_names:
            return _extract_tensor(blk(h, attention_mask=None))
        if param_count >= 2:
            return _extract_tensor(blk(h, None))
        return _extract_tensor(blk(h))


class SplitHfDinov3Encoder(SplitSotaEncoder):
    """Split HF DINOv3ViTModel adapter preserving 2D RoPE and dropping CLS + register tokens."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str = "dinov3_vitl16",
        unfreeze_top_k: int = 6,
        drop_prefix: int | None = None,
    ) -> None:
        for attr in ("embeddings", "rope_embeddings", "layer", "norm"):
            if not hasattr(base_model, attr):
                raise ValueError(f"{spec_key}: expected HF DINOv3 model with attribute {attr!r}")

        cfg = getattr(base_model, "config", None)
        if drop_prefix is not None:
            resolved_drop = drop_prefix
        elif cfg is not None and hasattr(cfg, "num_register_tokens"):
            resolved_drop = 1 + int(cfg.num_register_tokens)
        elif spec_key in SOTA_ENCODERS:
            resolved_drop = SOTA_ENCODERS[spec_key].prefix_tokens
        else:
            resolved_drop = 5

        hidden_dim = _infer_hidden_dim(base_model.norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=base_model.layer,
            norm=base_model.norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=resolved_drop,
        )
        self.embeddings: nn.Module = base_model.embeddings
        self.rope_embeddings: nn.Module = base_model.rope_embeddings
        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        return (self.embeddings, self.rope_embeddings)

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        if x.ndim != 4:
            raise ValueError(f"{self.spec_key}: expected 4D image tensor (B, C, H, W), got {tuple(x.shape)}")
        del kwargs
        pos_emb = self.rope_embeddings(x)
        h = self.embeddings(x)
        return h, {"position_embeddings": pos_emb}

    def _run_block(self, blk: nn.Module, h: Tensor, layer_idx: int, ctx: dict[str, Any]) -> Tensor:
        del layer_idx
        param_names, _ = self._block_signature(blk)
        kwargs: dict[str, Any] = {}
        if "attention_mask" in param_names:
            kwargs["attention_mask"] = None
        if "position_embeddings" in param_names:
            kwargs["position_embeddings"] = ctx["position_embeddings"]
        if kwargs:
            return _extract_tensor(blk(h, **kwargs))
        return _extract_tensor(blk(h))


class SplitIJepaEncoder(SplitSotaEncoder):
    """Split HuggingFace I-JEPA ViT encoder supporting both transformers 4.x (encoder.layer) and 5.x (layers)."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str = "ijepa_vith14_1k",
        unfreeze_top_k: int = 6,
        drop_prefix: int | None = None,
    ) -> None:
        if not hasattr(base_model, "embeddings"):
            raise ValueError(f"{spec_key}: expected HF IJepaModel with embeddings")
        if hasattr(base_model, "encoder") and hasattr(base_model.encoder, "layer"):
            layers = base_model.encoder.layer
        elif hasattr(base_model, "layers"):
            layers = base_model.layers
        elif hasattr(base_model, "encoder") and hasattr(base_model.encoder, "layers"):
            layers = base_model.encoder.layers
        else:
            raise ValueError(f"{spec_key}: expected HF IJepaModel with encoder.layer or layers")

        norm = getattr(base_model, "layernorm", None) or getattr(base_model, "norm", None)
        if norm is None:
            raise ValueError(f"{spec_key}: expected HF IJepaModel with layernorm or norm")

        resolved_drop = 0 if drop_prefix is None else int(drop_prefix)
        hidden_dim = _infer_hidden_dim(norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=layers,
            norm=norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=resolved_drop,
        )
        self.embeddings: nn.Module = base_model.embeddings
        cfg = getattr(base_model, "config", None)
        img_sz = getattr(cfg, "image_size", 224)
        self._native_image_size: tuple[int, int] = (
            (int(img_sz[0]), int(img_sz[1])) if isinstance(img_sz, (tuple, list)) else (int(img_sz), int(img_sz))
        )
        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        return (self.embeddings,)

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        if x.ndim != 4:
            raise ValueError(f"{self.spec_key}: expected 4D image tensor (B, C, H, W), got {tuple(x.shape)}")
        del kwargs
        emb_param = next(self.embeddings.parameters(), None)
        if emb_param is not None and x.is_floating_point() and x.dtype != emb_param.dtype:
            x = x.to(dtype=emb_param.dtype)
        need_interp = (int(x.shape[2]), int(x.shape[3])) != self._native_image_size
        emb_params, _ = self._block_signature(self.embeddings)
        if need_interp and "interpolate_pos_encoding" in emb_params:
            h = self.embeddings(x, interpolate_pos_encoding=True)
        else:
            h = self.embeddings(x)
        return _extract_tensor(h), {}

    def _run_block(self, blk: nn.Module, h: Tensor, layer_idx: int, ctx: dict[str, Any]) -> Tensor:
        del layer_idx, ctx
        param_names, _ = self._block_signature(blk)
        kwargs: dict[str, Any] = {}
        if "attention_mask" in param_names:
            kwargs["attention_mask"] = None
        elif "head_mask" in param_names:
            kwargs["head_mask"] = None
        if kwargs:
            return _extract_tensor(blk(h, **kwargs))
        return _extract_tensor(blk(h))


class SplitTimmEvaEncoder(SplitSotaEncoder):
    """Split timm Eva / VisionTransformer adapter for DINOv3 S/B/L/H+, PE-Core, PE-Spatial, and UNI2-h."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str,
        unfreeze_top_k: int = 6,
        drop_prefix: int | None = None,
    ) -> None:
        for attr in ("patch_embed", "blocks", "norm"):
            if not hasattr(base_model, attr):
                raise ValueError(f"{spec_key}: expected timm Eva/ViT model with attribute {attr!r}")

        if drop_prefix is not None:
            resolved_drop = drop_prefix
        elif hasattr(base_model, "num_prefix_tokens"):
            resolved_drop = int(base_model.num_prefix_tokens)
        elif spec_key in SOTA_ENCODERS:
            resolved_drop = SOTA_ENCODERS[spec_key].prefix_tokens
        else:
            cls_n = int(base_model.cls_token.shape[1]) if getattr(base_model, "cls_token", None) is not None else 0
            reg_n = int(base_model.reg_token.shape[1]) if getattr(base_model, "reg_token", None) is not None else 0
            resolved_drop = cls_n + reg_n

        hidden_dim = _infer_hidden_dim(base_model.norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=base_model.blocks,
            norm=base_model.norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=resolved_drop,
        )

        self.patch_embed: nn.Module = base_model.patch_embed
        self.norm_pre: nn.Module = getattr(base_model, "norm_pre", None) or nn.Identity()
        self.pos_drop: nn.Module = getattr(base_model, "pos_drop", None) or nn.Identity()
        self.patch_drop: nn.Module | None = getattr(base_model, "patch_drop", None)
        self.rope: nn.Module | None = getattr(base_model, "rope", None)

        cls_tok = getattr(base_model, "cls_token", None)
        reg_tok = getattr(base_model, "reg_token", None)
        pos_emb = getattr(base_model, "pos_embed", None)
        self.cls_token: nn.Parameter | None = cls_tok if isinstance(cls_tok, nn.Parameter) else None
        self.reg_token: nn.Parameter | None = reg_tok if isinstance(reg_tok, nn.Parameter) else None
        self.pos_embed: nn.Parameter | None = pos_emb if isinstance(pos_emb, nn.Parameter) else None

        self.dynamic_img_size: bool = bool(getattr(base_model, "dynamic_img_size", False))
        self.no_embed_class: bool = bool(getattr(base_model, "no_embed_class", False))
        self.rope_mixed: bool = bool(getattr(base_model, "rope_mixed", False))
        self.num_prefix_tokens: int = resolved_drop

        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        mods: list[nn.Module] = [self.patch_embed, self.norm_pre, self.pos_drop]
        if self.patch_drop is not None:
            mods.append(self.patch_drop)
        if self.rope is not None:
            mods.append(self.rope)
        return tuple(mods)

    def _extra_frozen_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(p for p in (self.cls_token, self.reg_token, self.pos_embed) if p is not None)

    def _resample_pos_embed(self, pos_embed: Tensor, new_size: tuple[int, int]) -> Tensor:
        old_size = getattr(self.patch_embed, "grid_size", None)
        if old_size is None or tuple(old_size) == tuple(new_size):
            return pos_embed
        from timm.layers import resample_abs_pos_embed

        return resample_abs_pos_embed(
            pos_embed,
            new_size=new_size,
            old_size=tuple(old_size),
            num_prefix_tokens=0 if self.no_embed_class else self.num_prefix_tokens,
        )

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        if x.ndim != 4:
            raise ValueError(f"{self.spec_key}: expected 4D image tensor (B, C, H, W), got {tuple(x.shape)}")
        del kwargs

        h = self.patch_embed(x)
        rot_pos_embed: Any = None

        if h.ndim == 4:
            batch_size, grid_h, grid_w, channels = h.shape
            pos_embed = self._resample_pos_embed(self.pos_embed, (grid_h, grid_w)) if self.pos_embed is not None else None
            h = h.reshape(batch_size, grid_h * grid_w, channels)
            if self.rope is not None:
                rot_pos_embed = (
                    self.rope.get_embed(shape=(grid_h, grid_w))
                    if hasattr(self.rope, "get_embed")
                    else self.rope(h)
                )
        elif h.ndim == 3:
            pos_embed = self.pos_embed
            if self.rope is not None:
                if hasattr(self.rope, "get_embed"):
                    if hasattr(self.rope, "feat_shape"):
                        rot_pos_embed = self.rope.get_embed()
                    else:
                        grid_size = getattr(self.patch_embed, "grid_size", None)
                        rot_pos_embed = (
                            self.rope.get_embed(shape=grid_size)
                            if grid_size is not None
                            else self.rope.get_embed()
                        )
                else:
                    rot_pos_embed = self.rope(h)
        else:
            raise ValueError(f"{self.spec_key}: unexpected patch_embed output shape {tuple(h.shape)}")

        to_cat: list[Tensor] = []
        if self.cls_token is not None:
            to_cat.append(self.cls_token.expand(h.shape[0], -1, -1))
        if self.reg_token is not None:
            to_cat.append(self.reg_token.expand(h.shape[0], -1, -1))

        if self.no_embed_class:
            if pos_embed is not None:
                h = h + pos_embed
            if to_cat:
                h = torch.cat([*to_cat, h], dim=1)
        else:
            if to_cat:
                h = torch.cat([*to_cat, h], dim=1)
            if pos_embed is not None:
                h = h + pos_embed

        h = self.pos_drop(h)
        h = self.norm_pre(h)
        return h, {"rot_pos_embed": rot_pos_embed}

    def _run_block(self, blk: nn.Module, h: Tensor, layer_idx: int, ctx: dict[str, Any]) -> Tensor:
        rot_pos_embed = ctx["rot_pos_embed"]
        param_names, _ = self._block_signature(blk)
        if rot_pos_embed is not None and "rope" in param_names:
            rope_for_layer = rot_pos_embed[layer_idx] if self.rope_mixed else rot_pos_embed
            return _extract_tensor(blk(h, rope=rope_for_layer))
        return _extract_tensor(blk(h))


class SplitCRadioV4Encoder(SplitSotaEncoder):
    """Split NVIDIA C-RADIOv4 adapter preserving input_conditioner, CPE patch_generator, and summary stripping."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str = "c_radiov4_so400m",
        unfreeze_top_k: int = 6,
        drop_prefix: int | None = None,
    ) -> None:
        radio = getattr(base_model, "radio_model", base_model)
        if not hasattr(radio, "model"):
            raise ValueError(f"{spec_key}: expected C-RADIOv4 model exposing .model VisionTransformer")
        vit = radio.model
        if not hasattr(vit, "blocks") or not hasattr(vit, "norm"):
            raise ValueError(f"{spec_key}: C-RADIOv4 backbone must expose .blocks and .norm")

        patch_gen = getattr(vit, "patch_generator", None)
        if drop_prefix is not None:
            resolved_drop = drop_prefix
        elif patch_gen is not None and hasattr(patch_gen, "num_skip"):
            resolved_drop = int(patch_gen.num_skip)
        elif hasattr(radio, "num_summary_tokens"):
            resolved_drop = int(radio.num_summary_tokens)
        elif hasattr(vit, "num_prefix_tokens"):
            resolved_drop = int(vit.num_prefix_tokens)
        else:
            resolved_drop = 1

        hidden_dim = _infer_hidden_dim(vit.norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=vit.blocks,
            norm=vit.norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=resolved_drop,
        )

        self.input_conditioner: nn.Module = getattr(radio, "input_conditioner", None) or nn.Identity()
        self.feature_normalizer: nn.Module = getattr(radio, "feature_normalizer", None) or nn.Identity()
        self.min_resolution_step: int | None = getattr(radio, "min_resolution_step", None)
        self.patch_generator: nn.Module | None = patch_gen

        if patch_gen is None:
            if not hasattr(vit, "patch_embed"):
                raise ValueError(f"{spec_key}: C-RADIOv4 backbone has neither patch_generator nor patch_embed")
            self.patch_embed: nn.Module | None = vit.patch_embed
            self.norm_pre: nn.Module = getattr(vit, "norm_pre", None) or nn.Identity()
            self.pos_drop: nn.Module = getattr(vit, "pos_drop", None) or nn.Identity()
            cls_tok = getattr(vit, "cls_token", None)
            reg_tok = getattr(vit, "reg_token", None)
            pos_emb = getattr(vit, "pos_embed", None)
            self.cls_token: nn.Parameter | None = cls_tok if isinstance(cls_tok, nn.Parameter) else None
            self.reg_token: nn.Parameter | None = reg_tok if isinstance(reg_tok, nn.Parameter) else None
            self.pos_embed: nn.Parameter | None = pos_emb if isinstance(pos_emb, nn.Parameter) else None
        else:
            self.patch_embed = None
            self.norm_pre = nn.Identity()
            self.pos_drop = nn.Identity()
            self.cls_token = None
            self.reg_token = None
            self.pos_embed = None

        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        mods: list[nn.Module] = [self.input_conditioner, self.feature_normalizer, self.norm_pre, self.pos_drop]
        if self.patch_generator is not None:
            mods.append(self.patch_generator)
        if self.patch_embed is not None:
            mods.append(self.patch_embed)
        return tuple(mods)

    def _extra_frozen_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(p for p in (self.cls_token, self.reg_token, self.pos_embed) if p is not None)

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        if x.ndim != 4:
            raise ValueError(f"{self.spec_key}: expected 4D image tensor (B, C, H, W), got {tuple(x.shape)}")
        del kwargs
        step = self.min_resolution_step
        if step is not None and (x.shape[-2] % step != 0 or x.shape[-1] % step != 0):
            raise ValueError(
                f"{self.spec_key}: spatial resolution {tuple(x.shape[-2:])} must be a multiple of {step}"
            )
        x_cond = self.input_conditioner(x)
        if self.patch_generator is not None:
            h = self.patch_generator(x_cond)
        else:
            assert self.patch_embed is not None
            h = self.patch_embed(x_cond)
            if h.ndim == 4:
                h = h.reshape(h.shape[0], -1, h.shape[-1])
            to_cat: list[Tensor] = []
            if self.cls_token is not None:
                to_cat.append(self.cls_token.expand(h.shape[0], -1, -1))
            if self.reg_token is not None:
                to_cat.append(self.reg_token.expand(h.shape[0], -1, -1))
            if to_cat:
                h = torch.cat([*to_cat, h], dim=1)
            if self.pos_embed is not None:
                h = h + self.pos_embed
            h = self.pos_drop(h)
            h = self.norm_pre(h)
        return h, {}

    def _postprocess_tokens(self, h: Tensor, ctx: dict[str, Any]) -> Tensor:
        spatial = super()._postprocess_tokens(h, ctx)
        return self.feature_normalizer(spatial)


class SplitVjepa2Encoder(SplitSotaEncoder):
    """Split V-JEPA 2 and V-JEPA 2.1 video world-model encoder supporting (B, T, C, H, W) inputs."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str = "vjepa2_vitl",
        unfreeze_top_k: int = 6,
        drop_prefix: int | None = None,
    ) -> None:
        enc = base_model.encoder if hasattr(base_model, "encoder") else base_model
        if not hasattr(enc, "embeddings") or not hasattr(enc, "layer"):
            raise ValueError(f"{spec_key}: expected V-JEPA 2/2.1 encoder with embeddings and layer")

        is_vjepa21 = hasattr(enc, "norms_block")
        if is_vjepa21:
            if len(enc.norms_block) == 0:
                raise ValueError(f"{spec_key}: V-JEPA 2.1 norms_block is empty")
            norm = enc.norms_block[-1]
        elif hasattr(enc, "layernorm"):
            norm = enc.layernorm
        elif hasattr(enc, "norm"):
            norm = enc.norm
        else:
            raise ValueError(f"{spec_key}: V-JEPA encoder missing layernorm/norms_block")

        cfg = getattr(enc, "config", getattr(base_model, "config", None))
        if drop_prefix is not None:
            resolved_drop = drop_prefix
        elif cfg is not None and hasattr(cfg, "n_registers"):
            cls_n = 1 if bool(getattr(cfg, "has_cls_first", False)) else 0
            resolved_drop = cls_n + int(cfg.n_registers)
        else:
            resolved_drop = 0

        hidden_dim = _infer_hidden_dim(norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=enc.layer,
            norm=norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=resolved_drop,
        )
        self.embeddings: nn.Module = enc.embeddings
        self._is_vjepa21: bool = is_vjepa21
        self.in_chans: int = int(getattr(cfg, "in_chans", 3))
        self.patch_size: int = int(getattr(cfg, "patch_size", 16))
        self.tubelet_size: int = int(getattr(cfg, "tubelet_size", 2))
        self.img_temporal_dim_size: int | None = getattr(cfg, "img_temporal_dim_size", None)
        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        return (self.embeddings,)

    def _normalize_video_input(self, x: Tensor) -> tuple[Tensor, int, int, int]:
        """Return ``(model_ready_video, T_patches, H_patches, W_patches)``."""
        if x.ndim == 4 and self._is_vjepa21 and self.img_temporal_dim_size == 1:
            # Image input (B, C, H, W) -> (B, C, 1, H, W) for V-JEPA 2.1.
            x_bcthw = x.unsqueeze(2)
            t_raw, height, width = 1, x_bcthw.shape[3], x_bcthw.shape[4]
            return x_bcthw, 1, height // self.patch_size, width // self.patch_size

        if x.ndim != 5:
            raise ValueError(
                f"{self.spec_key}: expected 5D video tensor (B, T, C, H, W), got {tuple(x.shape)}"
            )

        # Standard HF pixel_values_videos layout is (B, T, C, H, W).
        # Accept (B, C, T, H, W) unambiguously when dim 1 == in_chans and dim 2 != in_chans.
        if x.shape[2] == self.in_chans:
            x_btchw = x
            x_bcthw = x.permute(0, 2, 1, 3, 4)
        elif x.shape[1] == self.in_chans:
            x_bcthw = x
            x_btchw = x.permute(0, 2, 1, 3, 4)
        else:
            raise ValueError(
                f"{self.spec_key}: expected channel dim of size {self.in_chans} at axis 2 (B,T,C,H,W) "
                f"or axis 1 (B,C,T,H,W), got {tuple(x.shape)}"
            )

        t_raw = x_bcthw.shape[2]
        height = x_bcthw.shape[3]
        width = x_bcthw.shape[4]
        is_image = self.img_temporal_dim_size is not None and t_raw == self.img_temporal_dim_size
        t_patches = t_raw if is_image else max(t_raw // self.tubelet_size, 1)
        h_patches = height // self.patch_size
        w_patches = width // self.patch_size

        ready = x_bcthw if self._is_vjepa21 else x_btchw
        return ready, t_patches, h_patches, w_patches

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        del kwargs
        ready, t_patches, h_patches, w_patches = self._normalize_video_input(x)
        emb_out = self.embeddings(ready)
        h = emb_out[0] if isinstance(emb_out, tuple) else emb_out
        ctx = {
            "T_patches": t_patches,
            "H_patches": h_patches,
            "W_patches": w_patches,
        }
        return h, ctx

    def _run_block(self, blk: nn.Module, h: Tensor, layer_idx: int, ctx: dict[str, Any]) -> Tensor:
        del layer_idx
        param_names, param_count = self._block_signature(blk)
        if "H_patches" in param_names and "W_patches" in param_names:
            kwargs: dict[str, Any] = {
                "T": ctx["T_patches"],
                "H_patches": ctx["H_patches"],
                "W_patches": ctx["W_patches"],
            }
            if "position_mask" in param_names:
                kwargs["position_mask"] = None
            if "output_attentions" in param_names:
                kwargs["output_attentions"] = False
            return _extract_tensor(blk(h, **kwargs))
        if "position_mask" in param_names:
            kwargs = {"position_mask": None}
            if "head_mask" in param_names:
                kwargs["head_mask"] = None
            if "output_attentions" in param_names:
                kwargs["output_attentions"] = False
            return _extract_tensor(blk(h, **kwargs))
        if param_count >= 2:
            return _extract_tensor(blk(h, None))
        return _extract_tensor(blk(h))


class SplitDashengEncoder(SplitSotaEncoder):
    """Split Dasheng pure-SSL audio encoder (base / 0.6B / 1.2B) preserving long-clip chunking."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str = "dasheng_base",
        unfreeze_top_k: int = 4,
        drop_prefix: int | None = None,
    ) -> None:
        enc = base_model.encoder if hasattr(base_model, "encoder") else base_model
        for attr in ("patch_embed", "blocks", "norm", "time_pos_embed", "freq_pos_embed"):
            if not hasattr(enc, attr):
                raise ValueError(f"{spec_key}: expected Dasheng encoder with attribute {attr!r}")

        pooling = str(getattr(enc, "pooling", "mean"))
        has_cls = pooling == "token" and getattr(enc, "cls_token", None) is not None
        resolved_drop = (1 if has_cls else 0) if drop_prefix is None else drop_prefix

        hidden_dim = _infer_hidden_dim(enc.norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=list(enc.blocks),
            norm=enc.norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=resolved_drop,
        )

        self.init_bn: nn.Module | None = getattr(enc, "init_bn", None)
        self.patch_embed: nn.Module = enc.patch_embed
        self.pos_drop: nn.Module = getattr(enc, "pos_drop", None) or nn.Identity()
        self.time_pos_embed: nn.Parameter = enc.time_pos_embed
        self.freq_pos_embed: nn.Parameter = enc.freq_pos_embed
        cls_tok = getattr(enc, "cls_token", None)
        tok_pos = getattr(enc, "token_pos_embed", None)
        self.cls_token: nn.Parameter | None = cls_tok if isinstance(cls_tok, nn.Parameter) else None
        self.token_pos_embed: nn.Parameter | None = tok_pos if isinstance(tok_pos, nn.Parameter) else None

        self.pooling: str = pooling
        self.target_length: int = int(getattr(enc, "target_length", 1008))
        self.pad_last: bool = bool(getattr(enc, "pad_last", True))
        raw_stride = getattr(enc, "patch_stride", (64, 4))
        self.time_patch_stride: int = int(raw_stride[-1]) if isinstance(raw_stride, (tuple, list)) else int(raw_stride)
        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        mods: list[nn.Module] = [self.patch_embed, self.pos_drop]
        if self.init_bn is not None:
            mods.append(self.init_bn)
        return tuple(mods)

    def _extra_frozen_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(
            p
            for p in (self.time_pos_embed, self.freq_pos_embed, self.cls_token, self.token_pos_embed)
            if p is not None
        )

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        del kwargs
        if x.ndim == 3:
            x_4d = x.unsqueeze(1)
        elif x.ndim == 4:
            x_4d = x
        else:
            raise ValueError(
                f"{self.spec_key}: expected 3D (B, n_mels, T) or 4D (B, 1, n_mels, T) mel tensor, got {tuple(x.shape)}"
            )

        if self.init_bn is not None:
            x_4d = self.init_bn(x_4d)

        padding_start = 0
        if x_4d.shape[-1] > self.target_length:
            splits = x_4d.split(self.target_length, dim=-1)
            if splits[-1].shape[-1] < self.target_length:
                if self.pad_last:
                    pad = torch.zeros(
                        *x_4d.shape[:-1],
                        self.target_length,
                        device=x_4d.device,
                        dtype=x_4d.dtype,
                    )
                    pad[..., : splits[-1].shape[-1]] = splits[-1]
                    padding_start = x_4d.shape[-1] // self.time_patch_stride
                    stacked = torch.stack((*splits[:-1], pad), dim=0)
                else:
                    stacked = torch.stack(splits[:-1], dim=0)
            else:
                stacked = torch.stack(splits, dim=0)
            n_splits = stacked.shape[0]
            x_4d = torch.flatten(stacked, 0, 1)
        else:
            n_splits = 1

        h = self.patch_embed(x_4d)
        t_patches = h.shape[-1]
        if t_patches > self.time_pos_embed.shape[-1]:
            raise ValueError(
                f"{self.spec_key}: time patch count {t_patches} exceeds time_pos_embed length "
                f"{self.time_pos_embed.shape[-1]}"
            )
        h = h + self.time_pos_embed[:, :, :, :t_patches]
        h = h + self.freq_pos_embed
        h = torch.permute(torch.flatten(h, 2, 3), (0, 2, 1))
        if self.pooling == "token" and self.cls_token is not None:
            cls_tok = self.cls_token.expand(h.shape[0], -1, -1)
            if self.token_pos_embed is not None:
                cls_tok = cls_tok + self.token_pos_embed
            h = torch.cat((cls_tok, h), dim=1)
        h = self.pos_drop(h)
        return h, {"n_splits": n_splits, "padding_start": padding_start}

    def _postprocess_tokens(self, h: Tensor, ctx: dict[str, Any]) -> Tensor:
        if self.drop_prefix > 0:
            if h.shape[1] <= self.drop_prefix:
                raise ValueError(
                    f"{self.spec_key}: chunk length {h.shape[1]} must exceed drop_prefix={self.drop_prefix}"
                )
            h = h[:, self.drop_prefix :, :]
        n_splits = int(ctx["n_splits"])
        padding_start = int(ctx["padding_start"])
        h = h.reshape(n_splits, -1, *h.shape[1:]).transpose(0, 1).flatten(1, 2)
        if padding_start > 0:
            h = h[:, :padding_start, :]
        return h


class SplitEatSotaEncoder(SplitSotaEncoder):
    """Split EAT-base / EAT-large audio SSL adapter sharing one frozen lower-block pass."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str = "eat_large",
        unfreeze_top_k: int = 4,
        drop_prefix: int | None = None,
    ) -> None:
        eat = base_model.model if hasattr(base_model, "model") else base_model
        for attr in ("local_encoder", "extra_tokens", "pre_norm", "blocks"):
            if not hasattr(eat, attr):
                raise ValueError(f"{spec_key}: expected EAT model with attribute {attr!r}")

        norm = getattr(eat, "norm", None) or nn.Identity()
        resolved_drop = int(eat.extra_tokens.shape[1]) if drop_prefix is None else drop_prefix
        hidden_dim = int(eat.extra_tokens.shape[-1])
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=eat.blocks,
            norm=norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=resolved_drop,
        )

        self.local_encoder: nn.Module = eat.local_encoder
        self.fixed_positional_encoder: nn.Module | None = getattr(eat, "fixed_positional_encoder", None)
        self.extra_tokens: nn.Parameter = eat.extra_tokens
        self.pre_norm: nn.Module = eat.pre_norm
        self.pos_drop: nn.Module = getattr(eat, "pos_drop", None) or nn.Identity()
        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        mods: list[nn.Module] = [self.local_encoder, self.pre_norm, self.pos_drop]
        if self.fixed_positional_encoder is not None:
            mods.append(self.fixed_positional_encoder)
        return tuple(mods)

    def _extra_frozen_parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.extra_tokens,)

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        del kwargs
        if x.ndim == 3:
            x_4d = x.unsqueeze(1)
        elif x.ndim == 4:
            x_4d = x
        else:
            raise ValueError(
                f"{self.spec_key}: expected 3D (B, T, F) or 4D (B, 1, T, F) mel tensor, got {tuple(x.shape)}"
            )
        batch_size = x_4d.shape[0]
        h = self.local_encoder(x_4d)
        if self.fixed_positional_encoder is not None:
            pos = self.fixed_positional_encoder(h, None)
            if h.size(1) > pos.size(1):
                raise ValueError(
                    f"{self.spec_key}: patch sequence length {h.size(1)} exceeds positional table {pos.size(1)}"
                )
            h = h + pos[:, : h.size(1), :].to(device=h.device, dtype=h.dtype)
        h = torch.cat((self.extra_tokens.expand(batch_size, -1, -1), h), dim=1)
        h = self.pre_norm(h)
        h = self.pos_drop(h)
        return h, {}


class SplitOpenClipVitEncoder(SplitSotaEncoder):
    """Split open_clip VisionTransformer adapter (e.g., OpenVision-2 ViT-L/14)."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str = "openvision2_vitl14_224",
        unfreeze_top_k: int = 6,
        drop_prefix: int = 1,
    ) -> None:
        vis = base_model.visual if hasattr(base_model, "visual") else base_model
        if not hasattr(vis, "conv1") or not hasattr(vis, "transformer") or not hasattr(vis.transformer, "resblocks"):
            raise ValueError(f"{spec_key}: expected open_clip VisionTransformer with conv1 and transformer.resblocks")

        use_post_norm = not bool(getattr(vis, "final_ln_after_pool", False))
        norm = getattr(vis, "ln_post", None) if use_post_norm else None
        norm = norm or nn.Identity()
        hidden_dim = int(vis.class_embedding.shape[-1]) if hasattr(vis, "class_embedding") else _infer_hidden_dim(norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=vis.transformer.resblocks,
            norm=norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=drop_prefix,
        )

        self.conv1: nn.Module = vis.conv1
        self.class_embedding: nn.Parameter = vis.class_embedding
        self.positional_embedding: nn.Parameter = vis.positional_embedding
        self.patch_dropout: nn.Module = getattr(vis, "patch_dropout", None) or nn.Identity()
        self.ln_pre: nn.Module = getattr(vis, "ln_pre", None) or nn.Identity()
        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        return (self.conv1, self.patch_dropout, self.ln_pre)

    def _extra_frozen_parameters(self) -> tuple[nn.Parameter, ...]:
        return (self.class_embedding, self.positional_embedding)

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        if x.ndim != 4:
            raise ValueError(f"{self.spec_key}: expected 4D image tensor (B, C, H, W), got {tuple(x.shape)}")
        del kwargs
        h = self.conv1(x)
        grid_h, grid_w = int(h.shape[2]), int(h.shape[3])
        h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
        cls_tok = self.class_embedding.to(h.dtype).reshape(1, 1, -1).expand(h.shape[0], 1, -1)
        h = torch.cat([cls_tok, h], dim=1)
        pos = self.positional_embedding
        if int(pos.shape[0]) != int(h.shape[1]):
            cls_pos = pos[:1]
            patch_pos = pos[1:]
            base_g = int(round(math.sqrt(int(patch_pos.shape[0]))))
            if base_g * base_g != int(patch_pos.shape[0]):
                raise ValueError(
                    f"{self.spec_key}: cannot interpolate non-square positional_embedding ({int(patch_pos.shape[0])})"
                )
            patch_pos = patch_pos.float().reshape(1, base_g, base_g, -1).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(patch_pos, size=(grid_h, grid_w), mode="bicubic", align_corners=False)
            patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(grid_h * grid_w, -1)
            pos = torch.cat([cls_pos.float(), patch_pos], dim=0)
        h = h + pos.to(dtype=h.dtype, device=h.device)
        h = self.patch_dropout(h)
        h = self.ln_pre(h)
        return h, {}


class SplitEsmcEncoder(SplitSotaEncoder):
    """Split ESM-C / ESM++ protein sequence SSL adapter for 300M and 600M backbones."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str = "esmc_300m",
        unfreeze_top_k: int = 6,
        drop_prefix: int = 1,
        drop_eos: bool = False,
    ) -> None:
        inner = base_model.model if (hasattr(base_model, "model") and not hasattr(base_model, "embed")) else base_model

        rotary_emb: nn.Module | None = None
        if hasattr(inner, "embed") and hasattr(inner, "transformer"):
            embed = inner.embed
            transformer = inner.transformer
            if not hasattr(transformer, "blocks") or not hasattr(transformer, "norm"):
                raise ValueError(f"{spec_key}: ESM-C transformer must expose .blocks and .norm")
            layers = transformer.blocks
            norm = transformer.norm
        elif hasattr(inner, "embed_tokens") and hasattr(inner, "layers"):
            embed = inner.embed_tokens
            layers = inner.layers
            norm = getattr(inner, "norm", None) or getattr(inner, "emb_layer_norm_after", None)
            if norm is None:
                raise ValueError(f"{spec_key}: HF ESMC model missing final norm")
            rotary_emb = getattr(inner, "rotary_emb", None)
        else:
            raise ValueError(
                f"{spec_key}: expected ESM-C/ESM++ model with (embed, transformer.blocks/norm) "
                "or HF EsmcModel with (embed_tokens, layers, norm)"
            )

        hidden_dim = int(embed.embedding_dim) if hasattr(embed, "embedding_dim") else _infer_hidden_dim(norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=layers,
            norm=norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=drop_prefix,
        )
        self.embed: nn.Module = embed
        self.rotary_emb: nn.Module | None = rotary_emb
        self.drop_eos: bool = bool(drop_eos)
        cfg = getattr(inner, "config", getattr(base_model, "config", None))
        self.pad_token_id: int | None = getattr(cfg, "pad_token_id", 1)
        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        if self.rotary_emb is not None:
            return (self.embed, self.rotary_emb)
        return (self.embed,)

    def _prepare_lower_input(
        self,
        x: Tensor,
        *,
        attention_mask: Tensor | None = None,
        sequence_id: Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, dict[str, Any]]:
        del kwargs
        if x.ndim != 2:
            raise ValueError(f"{self.spec_key}: expected 2D protein token IDs (B, L), got {tuple(x.shape)}")
        if x.is_floating_point():
            raise ValueError(f"{self.spec_key}: input_ids must have integer dtype, got {x.dtype}")

        min_len = self.drop_prefix + (1 if self.drop_eos else 0) + 1
        if x.shape[1] < min_len:
            raise ValueError(
                f"{self.spec_key}: sequence length {x.shape[1]} too short for "
                f"drop_prefix={self.drop_prefix}, drop_eos={self.drop_eos}"
            )

        if attention_mask is not None and attention_mask.shape != x.shape:
            raise ValueError(
                f"{self.spec_key}: attention_mask shape {tuple(attention_mask.shape)} != input_ids {tuple(x.shape)}"
            )
        if sequence_id is not None and sequence_id.shape != x.shape:
            raise ValueError(
                f"{self.spec_key}: sequence_id shape {tuple(sequence_id.shape)} != input_ids {tuple(x.shape)}"
            )

        if attention_mask is None and sequence_id is None and self.pad_token_id is not None:
            non_pad = x.ne(self.pad_token_id)
            if not bool(non_pad.all()):
                attention_mask = non_pad

        h = self.embed(x)

        mask_2d: Tensor | None = None
        mask_4d: Tensor | None = None
        if sequence_id is not None:
            if sequence_id.dtype == torch.bool:
                mask_2d = sequence_id
                mask_4d = mask_2d[:, None, None, :]
            else:
                mask_2d = sequence_id.ge(0)
                same_seq = sequence_id.unsqueeze(-1).eq(sequence_id.unsqueeze(-2))
                # Padding queries attend to real keys so SDPA softmax stays finite (no all-False row).
                valid_key = mask_2d.unsqueeze(-2)
                query_ok = same_seq | (~mask_2d.unsqueeze(-1))
                mask_4d = (query_ok & valid_key).unsqueeze(1)
        elif attention_mask is not None:
            mask_2d = attention_mask.bool()
            mask_4d = mask_2d[:, None, None, :]

        pos_emb: Any = None
        if self.rotary_emb is not None:
            pos_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0).expand(x.shape[0], -1)
            pos_emb = self.rotary_emb(h, pos_ids)

        ctx = {
            "attention_mask": mask_2d,
            "attention_mask_2d": mask_2d,
            "attention_mask_4d": mask_4d,
            "sequence_id": sequence_id if sequence_id is not None else mask_2d,
            "position_embeddings": pos_emb,
        }
        return h, ctx

    def _run_block(self, blk: nn.Module, h: Tensor, layer_idx: int, ctx: dict[str, Any]) -> Tensor:
        del layer_idx
        param_names, _ = self._block_signature(blk)
        kwargs: dict[str, Any] = {}
        if "attention_mask_2d" in param_names:
            kwargs["attention_mask_2d"] = ctx["attention_mask_2d"]
        if "attention_mask_4d" in param_names:
            kwargs["attention_mask_4d"] = ctx["attention_mask_4d"]
        if "flex_block_mask" in param_names:
            kwargs["flex_block_mask"] = None
        if "sequence_id" in param_names:
            kwargs["sequence_id"] = ctx["sequence_id"]
        if "attention_mask" in param_names and "attention_mask_2d" not in param_names:
            kwargs["attention_mask"] = ctx["attention_mask"]
        if "position_embeddings" in param_names and ctx["position_embeddings"] is not None:
            kwargs["position_embeddings"] = ctx["position_embeddings"]
        if kwargs:
            return _extract_tensor(blk(h, **kwargs))
        return _extract_tensor(blk(h))

    def _postprocess_tokens(self, h: Tensor, ctx: dict[str, Any]) -> Tensor:
        out = super()._postprocess_tokens(h, ctx)
        if self.drop_eos:
            if out.shape[1] <= 1:
                raise ValueError(f"{self.spec_key}: cannot drop EOS from length-{out.shape[1]} sequence")
            out = out[:, :-1, :]
        return out


class SplitTipsv2HfEncoder(SplitSotaEncoder):
    """Split HF TIPSv2 adapter for google/tipsv2-* checkpoints exposing .vision_encoder and register_tokens."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        spec_key: str = "tipsv2_vitb14",
        unfreeze_top_k: int = 6,
        drop_prefix: int | None = None,
    ) -> None:
        vit = base_model.vision_encoder if hasattr(base_model, "vision_encoder") else base_model
        for attr in ("patch_embed", "cls_token", "pos_embed", "blocks", "norm"):
            if not hasattr(vit, attr):
                raise ValueError(f"{spec_key}: expected TIPSv2 vision encoder with attribute {attr!r}")

        reg_tok = getattr(vit, "register_tokens", None)
        reg_param = reg_tok if isinstance(reg_tok, nn.Parameter) else None
        num_reg = int(reg_param.shape[1]) if reg_param is not None else 0
        resolved_drop = (1 + num_reg) if drop_prefix is None else drop_prefix

        hidden_dim = _infer_hidden_dim(vit.norm, spec_key)
        super().__init__(
            spec_key=spec_key,
            hidden_dim=hidden_dim,
            layers=vit.blocks,
            norm=vit.norm,
            unfreeze_top_k=unfreeze_top_k,
            drop_prefix=resolved_drop,
        )

        self.patch_embed: nn.Module = vit.patch_embed
        self.cls_token: nn.Parameter = vit.cls_token
        self.register_tokens: nn.Parameter | None = reg_param
        self.pos_embed: nn.Parameter = vit.pos_embed
        raw_ps = getattr(vit, "patch_size", getattr(vit.patch_embed, "patch_size", 14))
        self.patch_size: int = int(raw_ps[0]) if isinstance(raw_ps, (tuple, list)) else int(raw_ps)
        self.interpolate_antialias: bool = bool(getattr(vit, "interpolate_antialias", True))
        self.interpolate_offset: float = float(getattr(vit, "interpolate_offset", 0.0))
        self._finalize_freezing()

    def _extra_frozen_modules(self) -> tuple[nn.Module, ...]:
        return (self.patch_embed,)

    def _extra_frozen_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(p for p in (self.cls_token, self.register_tokens, self.pos_embed) if p is not None)

    def _interpolate_pos_encoding(self, h: Tensor, height: int, width: int) -> Tensor:
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"{self.spec_key}: image size {(height, width)} must be divisible by patch_size={self.patch_size}"
            )
        previous_dtype = h.dtype
        npatch = h.shape[1] - 1
        num_patches = self.pos_embed.shape[1] - 1
        if npatch == num_patches and height == width:
            return self.pos_embed.to(previous_dtype)
        num_patches_dim = math.isqrt(num_patches)
        if num_patches_dim * num_patches_dim != num_patches:
            raise ValueError(f"{self.spec_key}: pos_embed patch count {num_patches} is not a square grid")

        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, :1]
        patch_pos_embed = pos_embed[:, 1:]
        dim = h.shape[-1]
        h0 = height // self.patch_size
        w0 = width // self.patch_size

        interp_kwargs: dict[str, Any] = {}
        if self.interpolate_offset:
            interp_kwargs["scale_factor"] = (
                float(h0 + self.interpolate_offset) / num_patches_dim,
                float(w0 + self.interpolate_offset) / num_patches_dim,
            )
        else:
            interp_kwargs["size"] = (h0, w0)

        patch_pos_embed = F.interpolate(
            patch_pos_embed.reshape(1, num_patches_dim, num_patches_dim, dim).permute(0, 3, 1, 2),
            mode="bilinear",
            antialias=self.interpolate_antialias,
            **interp_kwargs,
        )
        if patch_pos_embed.shape[-2:] != (h0, w0):
            raise ValueError(
                f"{self.spec_key}: interpolated pos_embed grid {tuple(patch_pos_embed.shape[-2:])} != {(h0, w0)}"
            )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1).to(previous_dtype)

    def _prepare_lower_input(self, x: Tensor, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        if x.ndim != 4:
            raise ValueError(f"{self.spec_key}: expected 4D image tensor (B, C, H, W), got {tuple(x.shape)}")
        del kwargs
        height, width = int(x.shape[-2]), int(x.shape[-1])
        h = self.patch_embed(x)
        if h.ndim == 4:
            h = h.reshape(h.shape[0], -1, h.shape[-1])
        h = torch.cat((self.cls_token.expand(h.shape[0], -1, -1), h), dim=1)
        h = h + self._interpolate_pos_encoding(h, height, width)
        if self.register_tokens is not None:
            h = torch.cat((h[:, :1], self.register_tokens.expand(h.shape[0], -1, -1), h[:, 1:]), dim=1)
        return h, {}


SUPPORTED_SOTA_ADAPTERS: dict[str, type[SplitSotaEncoder]] = {
    "dinov3_vitb16": SplitTimmEvaEncoder,
    "dinov3_vitl16": SplitHfDinov3Encoder,
    "openvision2_vitl14_224": SplitOpenClipVitEncoder,
    "c_radiov3_l": SplitCRadioV4Encoder,
    "pe_spatial_l14_448": SplitTimmEvaEncoder,
    "tipsv2_vitl14": SplitTimmEvaEncoder,
    "siglip2_vitl16_512": SplitHfVitEncoder,
    "vjepa2_1_vitl_384": SplitVjepa2Encoder,
    "dasheng_0_6b": SplitDashengEncoder,
}

# Validate at import time that every adapter key exists in the verified registry.
_UNKNOWN_KEYS = [k for k in SUPPORTED_SOTA_ADAPTERS if k not in SOTA_ENCODERS]
if _UNKNOWN_KEYS:
    raise RuntimeError(f"SUPPORTED_SOTA_ADAPTERS references unknown registry keys: {_UNKNOWN_KEYS}")


def list_supported_sota_adapters(*, modality: Modality | None = None) -> list[str]:
    """Return supported encoder registry keys, optionally filtered by modality."""
    if modality is None:
        return list(SUPPORTED_SOTA_ADAPTERS.keys())
    if modality not in ("image", "video", "audio", "fmri", "timeseries"):
        raise ValueError(f"unsupported modality: {modality!r}")
    return [k for k in SUPPORTED_SOTA_ADAPTERS if SOTA_ENCODERS[k].modality == modality]


def _select_adapter_cls(spec_key: str, base_model: nn.Module) -> type[SplitSotaEncoder]:
    spec = get_encoder(spec_key)
    if spec_key not in SUPPORTED_SOTA_ADAPTERS:
        raise ValueError(
            f"encoder {spec_key!r} (family={spec.family!r}, loader={spec.loader!r}) has no split adapter; "
            f"supported keys: {sorted(SUPPORTED_SOTA_ADAPTERS)}"
        )
    # DINOv3 weights can come from either HF DINOv3ViTModel or timm Eva.
    if spec.family == "dinov3":
        if hasattr(base_model, "rope_embeddings") and hasattr(base_model, "layer"):
            return SplitHfDinov3Encoder
        if hasattr(base_model, "patch_embed") and hasattr(base_model, "blocks"):
            return SplitTimmEvaEncoder
    # TIPSv2 weights can come from either timm VisionTransformer or HF google/tipsv2-* TIPSv2Model.
    if spec.family == "tipsv2":
        if hasattr(base_model, "vision_encoder") or hasattr(base_model, "register_tokens"):
            return SplitTipsv2HfEncoder
        if hasattr(base_model, "patch_embed") and hasattr(base_model, "blocks"):
            return SplitTimmEvaEncoder
    return SUPPORTED_SOTA_ADAPTERS[spec_key]


def wrap_split_sota_encoder(
    spec_key: str,
    base_model: nn.Module,
    *,
    unfreeze_top_k: int = 6,
    **adapter_kwargs: Any,
) -> SplitSotaEncoder:
    """Wrap an already-instantiated backbone into its verified SplitSotaEncoder adapter."""
    adapter_cls = _select_adapter_cls(spec_key, base_model)
    return adapter_cls(base_model, spec_key=spec_key, unfreeze_top_k=unfreeze_top_k, **adapter_kwargs)


def _resolve_load_source(
    spec: EncoderSpec,
    *,
    model_path: str | None,
    prefer_ungated: bool,
) -> tuple[str, bool]:
    """Return ``(source_id_or_path, is_local_path)`` for loading pretrained weights."""
    if model_path is not None:
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError(f"model_path must be a non-empty string when set, got {model_path!r}")
        resolved = _resolve_local_snapshot(model_path)
        return (resolved if resolved is not None else model_path), Path(model_path).exists()

    if spec.local_cache_path is not None:
        resolved = _resolve_local_snapshot(spec.local_cache_path)
        if resolved is not None:
            return resolved, True

    hf_id = spec.resolve_hf_id(prefer_ungated=prefer_ungated)
    return hf_id, False


def _stage_local_remote_code_modules(source: str | Path) -> Path | None:
    """Mirror all local ``*.py`` modules (including nested packages) into ``HF_MODULES_CACHE``.

    Transformers' local-directory branch in ``dynamic_module_utils.get_cached_module_file`` only
    copies depth-1 relative imports of the entry file, missing transitive siblings (e.g.
    ``utils.py`` or ``model_core.py``) and subpackages (e.g. ``fastplms/``) under offline mode.
    """
    src_root = Path(source)
    if not src_root.is_dir():
        return None
    try:
        from transformers import dynamic_module_utils as dmu
    except ImportError:
        return None

    cache_root = getattr(dmu, "HF_MODULES_CACHE", None)
    dyn_pkg = getattr(dmu, "TRANSFORMERS_DYNAMIC_MODULE_NAME", "transformers_modules")
    sanitize = getattr(dmu, "_sanitize_module_name", None)
    create_dyn = getattr(dmu, "create_dynamic_module", None)
    if not cache_root or not callable(sanitize) or not callable(create_dyn):
        return None

    submodule = sanitize(src_root.name)
    full_submodule = f"{dyn_pkg}{os.path.sep}{submodule}"
    create_dyn(full_submodule)
    dst_root = Path(cache_root) / full_submodule

    copied = False
    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(src_root)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or not filecmp.cmp(str(py_file), str(dst), shallow=False):
            shutil.copy2(py_file, dst)
            copied = True
    if copied:
        importlib.invalidate_caches()
    return dst_root


@contextlib.contextmanager
def _esmc_attn_implementation_compat(pretrained_cls: type[Any]) -> Iterator[None]:
    """Accept FastPLMs ``allow_all_kernels`` kwarg on Transformers <5 ``PreTrainedModel``."""
    orig = getattr(pretrained_cls, "_check_and_adjust_attn_implementation", None)
    if orig is None:
        yield
        return
    try:
        params = inspect.signature(orig).parameters
    except (TypeError, ValueError):
        params = {}
    if "allow_all_kernels" in params:
        yield
        return

    def _compat(
        self: Any,
        attn_implementation: str | None,
        is_init_check: bool = False,
        allow_all_kernels: bool = False,
    ) -> str:
        del allow_all_kernels
        return orig(self, attn_implementation, is_init_check=is_init_check)

    setattr(pretrained_cls, "_check_and_adjust_attn_implementation", _compat)
    try:
        yield
    finally:
        setattr(pretrained_cls, "_check_and_adjust_attn_implementation", orig)


def _load_backbone(
    spec: EncoderSpec,
    *,
    source: str,
    is_local: bool,
    dtype: torch.dtype | None,
    local_files_only: bool,
) -> nn.Module:
    if spec.loader == "timm":
        if spec.family == "tipsv2" and not is_local and not source.startswith(("timm/", "hf-hub:timm/")):
            from transformers import AutoModel

            hf_kwargs: dict[str, Any] = {
                "trust_remote_code": True,
                "local_files_only": local_files_only,
            }
            if dtype is not None:
                hf_kwargs["torch_dtype"] = dtype
            return AutoModel.from_pretrained(source, **hf_kwargs)

        import timm

        if is_local:
            timm_id = source if source.startswith("local-dir:") else f"local-dir:{source}"
        else:
            timm_id = source if source.startswith(("hf-hub:", "local-dir:")) else f"hf-hub:{source}"
        return timm.create_model(timm_id, pretrained=True, num_classes=0)

    if spec.loader == "open_clip":
        import json

        from open_clip.factory import get_model_config, load_state_dict
        from open_clip.model import _build_vision_tower
        from open_clip.pretrained import download_pretrained_from_hf

        if is_local:
            cfg_file = Path(source) / "open_clip_config.json"
            if not cfg_file.is_file():
                raise FileNotFoundError(f"{spec.key}: expected open_clip_config.json in {source}")
            model_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))["model_cfg"]
            ckpt = Path(source) / "open_clip_model.safetensors"
            if not ckpt.is_file():
                ckpt = Path(source) / "open_clip_pytorch_model.bin"
            if not ckpt.is_file():
                raise FileNotFoundError(f"{spec.key}: no open_clip weights found in {source}")
            ckpt_path = str(ckpt)
        else:
            repo_id = source.removeprefix("hf-hub:")
            model_cfg = get_model_config(f"hf-hub:{repo_id}")
            ckpt_path = download_pretrained_from_hf(repo_id)

        vision_tower = _build_vision_tower(model_cfg["embed_dim"], model_cfg["vision_cfg"])
        state_dict = load_state_dict(ckpt_path)
        if any(k.startswith("visual.") for k in state_dict):
            state_dict = {k.removeprefix("visual."): v for k, v in state_dict.items() if k.startswith("visual.")}
        vision_tower.load_state_dict(state_dict, strict=True)
        return vision_tower

    if spec.loader == "direct_safetensors":
        src_path = Path(source)
        if not src_path.is_dir():
            from huggingface_hub import snapshot_download

            src_path = Path(snapshot_download(source, local_files_only=local_files_only))
        model = load_cradio_direct_safetensors(src_path, local_files_only=local_files_only)
        return model.to(dtype=dtype) if dtype is not None else model

    if spec.loader in ("transformers", "custom_remote_code"):
        import transformers
        from transformers import AutoModel

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": spec.trust_remote_code,
            "local_files_only": local_files_only,
        }
        if dtype is not None:
            load_kwargs["torch_dtype"] = dtype

        if is_local and load_kwargs["trust_remote_code"]:
            _stage_local_remote_code_modules(source)

        if spec.family in ("siglip2", "medsiglip"):
            from transformers import SiglipVisionModel

            return SiglipVisionModel.from_pretrained(source, **load_kwargs)

        if spec.family == "esmc":
            load_kwargs.setdefault("attn_implementation", "sdpa")
            if not is_local:
                has_esm_pkg = importlib.util.find_spec("esm") is not None
                tf_major = int(transformers.__version__.split(".", 1)[0])
                if not has_esm_pkg and tf_major < 5 and spec.key in ESMC_PURE_TORCH_MIRRORS:
                    source = ESMC_PURE_TORCH_MIRRORS[spec.key]
                    load_kwargs["trust_remote_code"] = True
            with _esmc_attn_implementation_compat(transformers.PreTrainedModel):
                return AutoModel.from_pretrained(source, **load_kwargs)

        return AutoModel.from_pretrained(source, **load_kwargs)

    raise ValueError(f"{spec.key}: unsupported loader {spec.loader!r}")


def load_cradio_direct_safetensors(
    model_dir: str | Path,
    *,
    local_files_only: bool = True,
) -> nn.Module:
    """Load C-RADIOv3-L directly from AutoConfig + safetensors without transformers 5.x meta-init conflicts."""
    import json
    from safetensors.torch import load_file as safetensors_load_file
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    src = Path(model_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"C-RADIO model directory does not exist: {src}")
    cfg = AutoConfig.from_pretrained(str(src), trust_remote_code=True, local_files_only=bool(local_files_only))
    auto_map = getattr(cfg, "auto_map", None) or {}
    class_ref = auto_map.get("AutoModel")
    if not class_ref:
        raise RuntimeError(f"Missing auto_map['AutoModel'] in {src / 'config.json'}")
    model_cls = get_class_from_dynamic_module(class_ref, str(src), local_files_only=bool(local_files_only))
    model = model_cls(cfg)

    state_dict: dict[str, Tensor] = {}
    st_single = src / "model.safetensors"
    st_index = src / "model.safetensors.index.json"
    if st_single.is_file():
        state_dict = safetensors_load_file(str(st_single), device="cpu")
    elif st_index.is_file():
        idx_data = json.loads(st_index.read_text(encoding="utf-8"))
        weight_map = idx_data.get("weight_map") or {}
        for shard_name in sorted(set(weight_map.values())):
            shard_path = src / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard {shard_path}")
            state_dict.update(safetensors_load_file(str(shard_path), device="cpu"))
    else:
        st_shards = sorted(src.glob("*.safetensors"))
        if not st_shards:
            raise FileNotFoundError(f"No .safetensors weight files found in {src}")
        for shard_path in st_shards:
            state_dict.update(safetensors_load_file(str(shard_path), device="cpu"))

    model.load_state_dict(state_dict, strict=True)
    return model.eval()


def build_split_sota_encoder(
    spec_key: str,
    unfreeze_top_k: int = 6,
    device: torch.device | str | None = None,
    *,
    model_path: str | None = None,
    prefer_ungated: bool = True,
    dtype: torch.dtype | None = None,
    local_files_only: bool = False,
    **adapter_kwargs: Any,
) -> SplitSotaEncoder:
    """Load any supported SOTA encoder from sota_registry and wrap it as a SplitSotaEncoder."""
    spec = get_encoder(spec_key)
    if spec_key not in SUPPORTED_SOTA_ADAPTERS:
        raise ValueError(
            f"encoder {spec_key!r} (family={spec.family!r}, loader={spec.loader!r}) has no split adapter; "
            f"supported keys: {sorted(SUPPORTED_SOTA_ADAPTERS)}"
        )
    _validate_unfreeze_top_k(unfreeze_top_k, spec.num_layers)

    source, is_local = _resolve_load_source(spec, model_path=model_path, prefer_ungated=prefer_ungated)
    base_model = _load_backbone(
        spec,
        source=source,
        is_local=is_local,
        dtype=dtype,
        local_files_only=local_files_only,
    )
    split_encoder = wrap_split_sota_encoder(
        spec_key,
        base_model,
        unfreeze_top_k=unfreeze_top_k,
        **adapter_kwargs,
    )
    if device is not None or dtype is not None:
        split_encoder = split_encoder.to(device=device, dtype=dtype)
    return split_encoder
