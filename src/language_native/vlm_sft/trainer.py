#!/usr/bin/env python3
"""Downstream VLM SFT L=0 Trainer for K2-Horizon-3.7B (arXiv:2612.02712v4 Section 6 & Appendix F).

Trains the three controlled L=0 input-MLP stitching arms (``llava_mlp``, ``lit_mlp``, ``ln_l0``)
on ``IFM/K2-Horizon-3.7B`` using the decontaminated ``vlm-pack`` WebDataset pack with:
  - 100% frozen vision encoder (``V-JEPA 2.1 ViT-L``: 144 image / 512 video pooled tokens)
  - Fail-closed ``vlm_data_manifest.json`` (``manifest_sha256`` + ``order_sha256`` + shard SHA256)
  - Exact multimodal token accounting (``0 / 10M / 50M / 200M``) strictly separated from
    12.5% native text replay tokens (``IFM/SFT-Reasoning``)
  - Native PyTorch FP32-master-weight LoRA (``r=64, alpha=32``, ``scaling=0.5``) on all 36 layers
    with ``use_reentrant=False`` gradient checkpointing
  - Differential LRs: ``lr_lora=2e-4``, ``lr_connector_fresh=1e-3``
  - AdamW (``betas=(0.9, 0.95)``, ``wd=0.01``, clip ``1.0``), 3% linear warmup + cosine to ``0.1x``
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tarfile
import time
import uuid
from typing import Any

from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from language_native.core.utils import atomic_write_json  # noqa: E402
from language_native.vlm_sft.runtime import (  # noqa: E402
    load_remote_code_synchronized,
    log_rank0,
    prepare_llm_for_lora_sft,
    sync_modality_choice,
)
from language_native.vlm_sft.stitching import (  # noqa: E402
    K2_PAD_TOKEN_ID,
    VLM_STITCH_ARMS,
    build_stitching_connector,
    extract_ortho_q_from_aligned_head,
    format_sft_turn_parts,
    inject_native_lora,
    splice_visual_tokens_out_of_place,
)

VLM_SFT_SCHEMA_VERSION = "vlm_sft_v4"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_MILESTONES = (0, 10_000_000, 50_000_000, 200_000_000)


# ---------------------------------------------------------------------------
# 1. Fail-Closed Helpers: Manifest Verification, Atomic IO, Token Accounting
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_est_tok_per_sample(
    manifest: Mapping[str, Any] | None,
    num_mm_rows: int,
    img_vis_tokens: int,
) -> float:
    """Compute mean multimodal tokens per sample from manifest totals, falling back to img_vis_tokens + 64."""
    mod_totals = manifest.get("modality_token_totals") if isinstance(manifest, Mapping) else None
    total_mm_tok = int(mod_totals.get("total_mm_tokens", 0)) if isinstance(mod_totals, Mapping) else 0
    if total_mm_tok > 0 and int(num_mm_rows) > 0:
        if int(img_vis_tokens) <= 0:
            shards = manifest.get("shards") if isinstance(manifest, Mapping) else None
            if isinstance(shards, Mapping):
                n_img = sum(
                    int(s.get("num_samples", 0))
                    for s in (shards.get("image") or ())
                    if isinstance(s, Mapping)
                )
                n_vid = sum(
                    int(s.get("num_samples", 0))
                    for s in (shards.get("video") or ())
                    if isinstance(s, Mapping)
                )
                baked_vis_tok = n_img * 144 + n_vid * 512
                if baked_vis_tok > 0:
                    text_tok = max(0, total_mm_tok - baked_vis_tok)
                    return max(1.0, float(text_tok) / float(int(num_mm_rows)))
        return max(1.0, float(total_mm_tok) / float(int(num_mm_rows)))
    return float(max(1, int(img_vis_tokens) + 64))


def _atomic_save_pt(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _assert_no_sel(obj: Mapping[str, Any], *, ctx: str = "record") -> None:
    if str(obj.get("split", "")).strip().lower() == "sel":
        raise ValueError(f"Sealed split=='sel' encountered in {ctx}")


def verify_vlm_pack_fail_closed(manifest_path: Path) -> dict[str, Any]:
    """Verify canonical ``vlm-pack`` manifest (``shards`` dict + order + eval_index) or compact list-shard manifest."""
    mp = Path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Missing vlm-pack manifest: {mp}")
    raw = json.loads(mp.read_text(encoding="utf-8"))
    expected_msha = str(raw.get("manifest_sha256", ""))
    if not expected_msha:
        raise ValueError(f"Manifest {mp} missing manifest_sha256")

    pack_dir = mp.parent
    order_file = pack_dir / str(raw.get("order_file", "vlm_train_order.jsonl"))
    if not order_file.is_file():
        raise FileNotFoundError(f"Missing vlm-pack order file: {order_file}")
    actual_osha = _sha256_file(order_file)
    expected_osha = str(raw.get("order_sha256", ""))
    if actual_osha != expected_osha:
        raise ValueError(f"Order SHA256 mismatch: expected {expected_osha}, got {actual_osha}")

    shards_obj = raw.get("shards", [])
    if isinstance(shards_obj, Mapping):
        all_shards: list[dict[str, Any]] = []
        for grp in ("image", "video", "text_replay", "eval_frames32_512"):
            for sh in shards_obj.get(grp) or ():
                tar_p = pack_dir / str(sh["file"])
                if not tar_p.is_file():
                    raise FileNotFoundError(f"Missing vlm-pack shard tar: {tar_p}")
                got_sha = _sha256_file(tar_p)
                if got_sha != str(sh["sha256"]):
                    raise ValueError(f"Shard {tar_p} SHA256 mismatch: expected {sh['sha256']}, got {got_sha}")
                all_shards.append(dict(sh))
        eval_idx_sha = ""
        if "eval_index_sha256" in raw:
            ep = pack_dir / str(raw.get("eval_index_file", "vlm_pack_eval_index.jsonl"))
            if not ep.is_file():
                raise FileNotFoundError(f"Missing vlm-pack eval index: {ep}")
            eval_idx_sha = _sha256_file(ep)
            if eval_idx_sha != str(raw["eval_index_sha256"]):
                raise ValueError(f"Eval index SHA256 mismatch: expected {raw['eval_index_sha256']}, got {eval_idx_sha}")
        cuts_canonical = json.dumps(raw.get("token_cuts", {}), sort_keys=True, separators=(",", ":"), allow_nan=False)
        h = hashlib.sha256()
        h.update(actual_osha.encode("utf-8"))
        if eval_idx_sha:
            h.update(eval_idx_sha.encode("utf-8"))
        h.update(cuts_canonical.encode("utf-8"))
        for s in sorted(all_shards, key=lambda d: d["file"]):
            h.update(f"{s['file']}:{s['size_bytes']}:{s['sha256']}\n".encode("utf-8"))
        if h.hexdigest() != expected_msha:
            raise ValueError(f"Manifest SHA256 mismatch in {mp}: expected {expected_msha}, got {h.hexdigest()}")
        return raw

    check_copy = dict(raw)
    check_copy.pop("manifest_sha256", None)
    canonical = json.dumps(check_copy, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    actual_msha = hashlib.sha256(canonical).hexdigest()
    if actual_msha != expected_msha:
        raise ValueError(f"Manifest SHA256 mismatch in {mp}: expected {expected_msha}, got {actual_msha}")
    for sh in shards_obj:
        tar_p = pack_dir / str(sh.get("path", sh.get("file", "")))
        if not tar_p.is_file():
            raise FileNotFoundError(f"Missing vlm-pack shard tar: {tar_p}")
        got_sha = _sha256_file(tar_p)
        if got_sha != str(sh["sha256"]):
            raise ValueError(f"Shard {tar_p} SHA256 mismatch: expected {sh['sha256']}, got {got_sha}")
    return raw


@dataclass
class TokenAccountingLedger:
    """Exact multimodal token ledger strictly separating 12.5% text replay from MM budget."""

    mm_tokens_seen: int = 0
    vis_tokens_seen: int = 0
    loss_tokens_seen: int = 0
    text_replay_tokens_seen: int = 0
    mm_samples_seen: int = 0
    text_replay_samples_seen: int = 0

    def record_multimodal(self, *, n_vis: int, n_seq_nonpad: int, n_loss: int, n_samples: int) -> None:
        self.mm_tokens_seen += int(n_seq_nonpad)
        self.vis_tokens_seen += int(n_vis)
        self.loss_tokens_seen += int(n_loss)
        self.mm_samples_seen += int(n_samples)

    def record_text_replay(self, *, n_seq_nonpad: int, n_samples: int) -> None:
        self.text_replay_tokens_seen += int(n_seq_nonpad)
        self.text_replay_samples_seen += int(n_samples)

    def to_dict(self) -> dict[str, int]:
        return {
            "mm_tokens_seen": int(self.mm_tokens_seen),
            "vis_tokens_seen": int(self.vis_tokens_seen),
            "loss_tokens_seen": int(self.loss_tokens_seen),
            "text_replay_tokens_seen": int(self.text_replay_tokens_seen),
            "mm_samples_seen": int(self.mm_samples_seen),
            "text_replay_samples_seen": int(self.text_replay_samples_seen),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TokenAccountingLedger:
        return cls(
            mm_tokens_seen=int(d.get("mm_tokens_seen", 0)),
            vis_tokens_seen=int(d.get("vis_tokens_seen", 0)),
            loss_tokens_seen=int(d.get("loss_tokens_seen", 0)),
            text_replay_tokens_seen=int(d.get("text_replay_tokens_seen", 0)),
            mm_samples_seen=int(d.get("mm_samples_seen", 0)),
            text_replay_samples_seen=int(d.get("text_replay_samples_seen", 0)),
        )


def format_budget_tag(tokens: int) -> str:
    t = int(tokens)
    if t == 0:
        return "0"
    if t % 1_000_000 == 0:
        return f"{t // 1_000_000}M"
    if t % 1_000 == 0:
        return f"{t // 1_000}k"
    return str(t)


def warmup_cosine_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float = 0.03,
    min_lr_ratio: float = 0.1,
) -> float:
    """3% linear warmup + cosine decay to ``0.1x``."""
    tot = max(1, int(total_steps))
    s = max(0, min(int(step), tot))
    warm = max(1, int(round(float(warmup_frac) * tot)))
    if s < warm:
        return max(1e-3, float(s + 1) / float(warm))
    prog = float(s - warm) / float(max(1, tot - warm))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_val


# ---------------------------------------------------------------------------
# 2. Pre-Decoded vlm-pack Tar Stream Reader
# ---------------------------------------------------------------------------


def _pil_to_norm_tensor(im: Image.Image, *, size: int = 384) -> Tensor:
    import numpy as np

    rgb = im.convert("RGB")
    raw = torch.from_numpy(np.asarray(rgb, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
    if rgb.size != (size, size):
        h, w = rgb.height, rgb.width
        scale = float(size) / float(min(h, w))
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = F.interpolate(raw.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False, antialias=False)[0]
        top = max(0, (nh - size) // 2)
        left = max(0, (nw - size) // 2)
        crop = resized[:, top : top + size, left : left + size]
    else:
        crop = raw
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return ((crop - mean) / std).contiguous()


def load_vlm_pack_samples(
    pack_dir: Path,
    manifest: Mapping[str, Any],
    *,
    max_mm_samples: int = 0,
    max_replay_samples: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load deterministic ordered multimodal & text-replay sample records from a verified vlm-pack."""
    order_path = Path(pack_dir) / str(manifest.get("order_file", "vlm_train_order.jsonl"))
    shards_obj = manifest.get("shards", [])
    shard_rel_paths: list[str] = []
    if isinstance(shards_obj, Mapping):
        for grp in ("image", "video", "text_replay"):
            for sh in shards_obj.get(grp) or ():
                shard_rel_paths.append(str(sh["file"]))
    else:
        for sh in shards_obj:
            shard_rel_paths.append(str(sh.get("path", sh.get("file", ""))))

    tar_index_pair: dict[tuple[str, str], tuple[Path, tuple[int, int], list[tuple[str, int, int]]]] = {}
    for rel in shard_rel_paths:
        tar_p = Path(pack_dir) / rel
        with tarfile.open(tar_p, "r") as tf:
            by_key: dict[str, tuple[tuple[int, int] | None, list[tuple[str, int, int]]]] = {}
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                name = m.name
                span = (int(m.offset_data), int(m.size))
                if name.endswith(".json"):
                    key = name[: -len(".json")]
                    prev_m = by_key.get(key, (None, []))[1]
                    by_key[key] = (span, prev_m)
                elif name.endswith(".jpg") or name.endswith(".jpeg"):
                    if "/" in name:
                        base = name.split("/", 1)[0]
                    elif ".frame_" in name:
                        base = name.split(".frame_")[0]
                    else:
                        base = name.rsplit(".", 1)[0]
                    prev_j, prev_m = by_key.get(base, (None, []))
                    prev_m.append((name, span[0], span[1]))
                    by_key[base] = (prev_j, prev_m)
            for key, (jspan, mspans) in by_key.items():
                if jspan is not None:
                    mspans.sort(key=lambda x: x[0])
                    tar_index_pair[(tar_p.name, key)] = (tar_p, jspan, mspans)

    shards_by_key: dict[str, list[str]] = {}
    for sh, key in tar_index_pair:
        shards_by_key.setdefault(key, []).append(sh)

    mm_records: list[dict[str, Any]] = []
    replay_records: list[dict[str, Any]] = []
    with order_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            _assert_no_sel(row, ctx="vlm_pack_train_order")
            is_replay = str(row.get("modality", "")) == "text_replay" or (not bool(row.get("counted_in_mm_budget", True)))
            row_id = str(row["id"])
            mkey = str(row.get("member_key", row_id))
            shard = row.get("shard")
            sh_name = "" if shard is None else str(shard)
            holders = shards_by_key.get(mkey, [])
            if sh_name:
                if (sh_name, mkey) not in tar_index_pair and holders:
                    raise ValueError(
                        f"vlm_pack row id={row_id!r}: member {mkey!r} not in its shard {sh_name!r}; found in {sorted(holders)}"
                    )
                hit = tar_index_pair.get((sh_name, mkey))
            else:
                if len(holders) > 1:
                    raise ValueError(
                        f"vlm_pack row id={row_id!r}: member {mkey!r} is ambiguous without a shard; found in {sorted(holders)}"
                    )
                hit = tar_index_pair[(holders[0], mkey)] if holders else None
            if hit is None and mkey != row_id and row_id in shards_by_key:
                raise ValueError(
                    f"vlm_pack row id={row_id!r}: member_key {mkey!r} is in no shard; refusing to bind member {row_id!r}"
                )
            if hit is not None:
                tar_p, jspan, mspans = hit
                row["_tar_path"] = str(tar_p)
                row["_json_span"] = jspan
                row["_media_spans"] = [(off, sz) for _, off, sz in mspans]
            if is_replay:
                if max_replay_samples <= 0 or len(replay_records) < max_replay_samples:
                    replay_records.append(row)
            else:
                if max_mm_samples <= 0 or len(mm_records) < max_mm_samples:
                    mm_records.append(row)
    return mm_records, replay_records


def read_sample_payload(row: Mapping[str, Any], *, image_size: int = 384) -> dict[str, Any]:
    """Hydrate prompt/answer/visual tensor for one sample via O(1) byte-offset seek."""
    tar_p = row.get("_tar_path")
    meta = dict(row)
    vis_tensor: Tensor | None = None
    if tar_p:
        jspan = row.get("_json_span")
        mspans = row.get("_media_spans") or ()
        if jspan is not None:
            with open(tar_p, "rb") as fh:
                fh.seek(int(jspan[0]))
                jbytes = fh.read(int(jspan[1]))
                loaded = json.loads(jbytes.decode("utf-8"))
                _assert_no_sel(loaded, ctx=f"tar:{row['id']}")
                meta.update(loaded)
                if mspans:
                    frames: list[Tensor] = []
                    for off, sz in mspans:
                        fh.seek(int(off))
                        fbytes = fh.read(int(sz))
                        with Image.open(io.BytesIO(fbytes)) as im:
                            frames.append(_pil_to_norm_tensor(im, size=image_size))
                    if str(meta.get("modality", "image")) == "video":
                        vis_tensor = torch.stack(frames, dim=0)
                    else:
                        vis_tensor = frames[0]
        elif row.get("_json_member"):
            with tarfile.open(tar_p, "r") as tf:
                jbytes = tf.extractfile(str(row["_json_member"])).read()
                loaded = json.loads(jbytes.decode("utf-8"))
                _assert_no_sel(loaded, ctx=f"tar:{row['id']}")
                meta.update(loaded)
                mnames = list(row.get("_media_members", []))
                if mnames:
                    frames = []
                    for mn in mnames:
                        fbytes = tf.extractfile(mn).read()
                        with Image.open(io.BytesIO(fbytes)) as im:
                            frames.append(_pil_to_norm_tensor(im, size=image_size))
                    vis_tensor = torch.stack(frames, dim=0) if str(meta.get("modality", "image")) == "video" else frames[0]
    meta["visual_tensor"] = vis_tensor
    return meta


# ---------------------------------------------------------------------------
# 3. Stitched L=0 VLM Wrapper & Optimizer
# ---------------------------------------------------------------------------


def _get_llm_layers(llm: nn.Module) -> nn.ModuleList:
    if hasattr(llm, "model") and hasattr(llm.model, "layers"):
        return llm.model.layers
    if hasattr(llm, "layers"):
        return llm.layers
    raise AttributeError(f"Cannot locate transformer layers on LLM {type(llm).__name__}")


def _get_embed_tokens(llm: nn.Module) -> nn.Embedding:
    if hasattr(llm, "get_input_embeddings") and llm.get_input_embeddings() is not None:
        return llm.get_input_embeddings()
    if hasattr(llm, "model") and hasattr(llm.model, "embed_tokens"):
        return llm.model.embed_tokens
    raise AttributeError(f"Cannot locate embed_tokens on LLM {type(llm).__name__}")


class StitchedVLM(nn.Module):
    """L=0 stitched VLM wrapper binding a 2-layer MLP connector + LoRA-adapted K2-Horizon-3.7B."""

    def __init__(
        self,
        *,
        arm: str,
        llm: nn.Module,
        connector: nn.Module,
        llm_dim: int,
    ) -> None:
        super().__init__()
        if arm not in VLM_STITCH_ARMS:
            raise ValueError(f"Unsupported arm {arm!r}; expected one of {VLM_STITCH_ARMS}")
        self.arm = str(arm)
        self.llm = llm
        self.connector = connector
        self.llm_dim = int(llm_dim)

    def project_visual(self, vis_feats: Tensor) -> Tensor:
        """Project pooled vision features ``(B, N_v, D_v)`` -> ``(B, N_v, D_llm)``."""
        return self.connector(vis_feats)

    def forward_multimodal(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        labels: Tensor,
        vis_feats: Tensor,
        vis_mask: Tensor,
    ) -> Tensor:
        """Compute causal LM CE loss with L=0 out-of-place visual token injection."""
        emb_layer = _get_embed_tokens(self.llm)
        tok_embeds = emb_layer(input_ids)
        vis_embeds = self.project_visual(vis_feats)
        spliced = splice_visual_tokens_out_of_place(tok_embeds, vis_embeds, vis_mask)
        out = self.llm(inputs_embeds=spliced, attention_mask=attention_mask, labels=labels, use_cache=False)
        return out.loss

    def forward_text_only(self, *, input_ids: Tensor, attention_mask: Tensor, labels: Tensor) -> Tensor:
        """Text-only forward pass for 12.5% native ``IFM/SFT-Reasoning`` replay."""
        out = self.llm(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
        return out.loss


def build_differential_optimizer(
    connector: nn.Module,
    lora_params: Sequence[nn.Parameter],
    *,
    lr_lora: float = 2e-4,
    lr_connector_fresh: float = 1e-3,
    weight_decay: float = 0.01,
) -> tuple[torch.optim.Optimizer, list[nn.Parameter]]:
    """Build AdamW with differential LRs: ``lr_connector_fresh`` for the L=0 MLP and ``lr_lora`` for LoRA."""
    conn_params = [p for p in connector.parameters() if p.requires_grad]
    groups: list[dict[str, Any]] = []
    if lora_params:
        groups.append({"params": list(lora_params), "lr": float(lr_lora), "weight_decay": float(weight_decay), "name": "lora"})
    if conn_params:
        groups.append({"params": conn_params, "lr": float(lr_connector_fresh), "weight_decay": float(weight_decay), "name": "connector_fresh"})
    all_trainable = [p for g in groups for p in g["params"]]
    use_fused = bool(all_trainable and all(p.is_cuda for p in all_trainable))
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
    return opt, all_trainable


def _truncate_prompt_preserving_framing(
    tokenizer: Any,
    p_open: str,
    u_body: str,
    p_close: str,
    p_keep: int,
) -> tuple[list[int], bool]:
    """Truncate middle ``user_body`` when ``len(p_ids) > p_keep`` while preserving open+close chat/think tags."""
    full_ids = list(tokenizer.encode(f"{p_open}{u_body}{p_close}", add_special_tokens=False))
    if len(full_ids) <= p_keep:
        return full_ids, False
    if p_keep <= 0:
        return [], True
    open_ids = list(tokenizer.encode(p_open, add_special_tokens=False))
    close_ids = list(tokenizer.encode(p_close, add_special_tokens=False))
    body_ids = list(tokenizer.encode(u_body, add_special_tokens=False))
    if len(close_ids) >= p_keep:
        return close_ids[-p_keep:], True
    if len(open_ids) + len(close_ids) >= p_keep:
        rem_open = max(0, p_keep - len(close_ids))
        return open_ids[:rem_open] + close_ids, True
    rem_body = p_keep - len(open_ids) - len(close_ids)
    return open_ids + body_ids[:rem_body] + close_ids, True


def _truncate_target_preserving_eos(
    tokenizer: Any,
    t_body: str,
    eos_txt: str,
    t_keep: int,
    *,
    keep_tail_body: bool = False,
    think_open_prefix: str = "",
) -> tuple[list[int], bool]:
    """Truncate target while preserving trailing EOS token(s) and opening think tag on reasoning replay."""
    full_ids = list(tokenizer.encode(f"{t_body}{eos_txt}", add_special_tokens=False))
    if len(full_ids) <= t_keep:
        return full_ids, False
    if t_keep <= 0:
        return [], True
    eos_ids = list(tokenizer.encode(eos_txt, add_special_tokens=False)) if eos_txt else []
    body_ids = list(tokenizer.encode(t_body, add_special_tokens=False))
    if not eos_ids:
        return (full_ids[-t_keep:] if keep_tail_body else full_ids[:t_keep]), True
    if len(eos_ids) >= t_keep:
        return eos_ids[-t_keep:], True
    rem_body = t_keep - len(eos_ids)
    if keep_tail_body and think_open_prefix and t_body.startswith(think_open_prefix):
        open_ids = list(tokenizer.encode(think_open_prefix, add_special_tokens=False))
        tail_ids = list(tokenizer.encode(t_body[len(think_open_prefix) :], add_special_tokens=False))
        if len(open_ids) < rem_body:
            rem_tail = rem_body - len(open_ids)
            return open_ids + tail_ids[-rem_tail:] + eos_ids, True
    kept_body = body_ids[-rem_body:] if keep_tail_body else body_ids[:rem_body]
    return kept_body + eos_ids, True


def encode_sft_batch(
    samples: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    llm_family: str,
    pad_token_id: int,
    n_vis_tokens: int,
    is_text_replay: bool,
    max_seq_len: int = 1024,
) -> dict[str, Tensor]:
    """Tokenize a batch of multimodal or text-replay turns with exact prompt-masking (``labels=-100``)."""
    all_ids: list[list[int]] = []
    all_labels: list[list[int]] = []
    all_vis_masks: list[list[bool]] = []
    n_vis_total = 0
    truncated_prompt_count = 0
    truncated_target_count = 0

    for s in samples:
        p_open, u_body, p_close, t_body, eos_txt = format_sft_turn_parts(
            llm_family,
            user_prompt=str(s.get("prompt", "")),
            assistant_answer=str(s.get("answer", "")),
            is_text_replay=is_text_replay,
            reasoning_think=str(s.get("reasoning_think", "")),
        )
        p_ids = list(tokenizer.encode(f"{p_open}{u_body}{p_close}", add_special_tokens=False))
        t_ids = list(tokenizer.encode(f"{t_body}{eos_txt}", add_special_tokens=False))
        if not t_ids:
            t_ids = [pad_token_id]

        keep_tail = bool(is_text_replay and str(s.get("reasoning_think", "")))
        think_open = "<ifm|think>\n" if (keep_tail and t_body.startswith("<ifm|think>\n")) else ""
        if is_text_replay or n_vis_tokens <= 0:
            if len(p_ids) + len(t_ids) <= int(max_seq_len):
                p_trunc, t_trunc = p_ids, t_ids
            else:
                t_keep = min(len(t_ids), max(1, int(max_seq_len) // 2))
                p_keep = max(0, int(max_seq_len) - t_keep)
                p_trunc, p_was_trunc = _truncate_prompt_preserving_framing(tokenizer, p_open, u_body, p_close, p_keep)
                t_trunc, t_was_trunc = _truncate_target_preserving_eos(
                    tokenizer, t_body, eos_txt, t_keep, keep_tail_body=keep_tail, think_open_prefix=think_open
                )
                truncated_prompt_count += int(p_was_trunc)
                truncated_target_count += int(t_was_trunc)
            seq_ids = p_trunc + t_trunc
            seq_labels = [-100] * len(p_trunc) + list(t_trunc)
            vis_mask = [False] * len(seq_ids)
        else:
            max_txt = max(0, int(max_seq_len) - int(n_vis_tokens))
            if max_txt < 1:
                raise ValueError(
                    f"max_seq_len={max_seq_len} leaves 0 text tokens after n_vis_tokens={n_vis_tokens}"
                )
            vis_slots = [pad_token_id] * int(n_vis_tokens)
            if len(p_ids) + len(t_ids) <= max_txt:
                p_trunc, t_trunc = p_ids, t_ids
            else:
                t_keep = min(len(t_ids), max(1, max_txt // 2))
                p_keep = max(0, max_txt - t_keep)
                p_trunc, p_was_trunc = _truncate_prompt_preserving_framing(tokenizer, p_open, u_body, p_close, p_keep)
                t_trunc, t_was_trunc = _truncate_target_preserving_eos(
                    tokenizer, t_body, eos_txt, t_keep, keep_tail_body=False
                )
                truncated_prompt_count += int(p_was_trunc)
                truncated_target_count += int(t_was_trunc)
            txt_ids = p_trunc + t_trunc
            seq_ids = vis_slots + txt_ids
            seq_labels = [-100] * (int(n_vis_tokens) + len(p_trunc)) + list(t_trunc)
            vis_mask = [True] * int(n_vis_tokens) + [False] * len(txt_ids)
            n_vis_total += int(n_vis_tokens)

        all_ids.append(seq_ids)
        all_labels.append(seq_labels)
        all_vis_masks.append(vis_mask)

    max_len = max(len(x) for x in all_ids)
    bsz = len(all_ids)
    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    vis_mask_t = torch.zeros((bsz, max_len), dtype=torch.bool)
    for bi in range(bsz):
        sl = len(all_ids[bi])
        input_ids[bi, :sl] = torch.tensor(all_ids[bi], dtype=torch.long)
        attention_mask[bi, :sl] = 1
        labels[bi, :sl] = torch.tensor(all_labels[bi], dtype=torch.long)
        vis_mask_t[bi, :sl] = torch.tensor(all_vis_masks[bi], dtype=torch.bool)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "vis_mask": vis_mask_t,
        "n_vis_tokens": torch.tensor(n_vis_total, dtype=torch.long),
        "n_nonpad_tokens": attention_mask.sum(),
        "n_loss_tokens": (labels != -100).sum(),
        "truncated_prompt_count": torch.tensor(truncated_prompt_count, dtype=torch.long),
        "truncated_target_count": torch.tensor(truncated_target_count, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# 4. CLI & Main Training Loop
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Downstream VLM SFT L=0 Trainer (K2-Horizon-3.7B)")
    ap.add_argument("--arm", type=str, required=True, choices=list(VLM_STITCH_ARMS))
    ap.add_argument("--llm-family", type=str, default="k2_horizon", choices=["k2_horizon"])
    ap.add_argument("--llm-path", type=Path, required=True)
    ap.add_argument("--vision-path", type=Path, required=True)
    ap.add_argument("--vision-ckpt", type=Path, default=None, help="Aligned Language-Native or LiT/SigLIP checkpoint")
    ap.add_argument("--manifest-path", type=Path, required=True, help="Verified vlm_data_manifest.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=None, help="Defaults to lora_r / 2.0 (32.0 for r=64, scaling=0.5)")
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--lr-connector-fresh", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size-per-gpu", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--replay-batch-size", type=int, default=2)
    ap.add_argument("--token-budget", type=int, default=200_000_000)
    ap.add_argument("--save-token-budgets", type=str, default="0,10000000,50000000,200000000")
    ap.add_argument("--save-every-steps", type=int, default=200)
    ap.add_argument("--log-every-steps", type=int, default=20)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--img-vis-tokens", type=int, default=144)
    ap.add_argument("--vid-vis-tokens", type=int, default=512)
    ap.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    return ap.parse_args(argv)


def _init_dist() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    return 0, 1, 0, device


def _load_k2_llm_and_tokenizer(
    llm_path: Path,
    *,
    model_dtype: torch.dtype,
    local_files_only: bool,
    device: torch.device,
    rank: int,
) -> tuple[nn.Module, Any]:
    """Load K2-Horizon-3.7B with synchronized rank-0 dynamic-module staging."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from language_native.encoders.loaders import _stage_local_remote_code_modules

    def _do_load() -> tuple[nn.Module, Any]:
        tok = AutoTokenizer.from_pretrained(
            str(llm_path),
            trust_remote_code=True,
            local_files_only=bool(local_files_only),
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(llm_path),
            torch_dtype=model_dtype,
            trust_remote_code=True,
            local_files_only=bool(local_files_only),
        ).to(device)
        return model, tok

    return load_remote_code_synchronized(
        _do_load,
        rank=rank,
        stage_fn=lambda: _stage_local_remote_code_modules(llm_path),
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    llm_override: Callable[[torch.device], tuple[nn.Module, Any, int, int]] | None = None,
    vision_override: Callable[[torch.device], Callable[[Sequence[Mapping[str, Any]], bool], Tensor]] | None = None,
) -> dict[str, Any]:
    args = parse_args(argv)
    if args.lora_alpha is None:
        args.lora_alpha = float(args.lora_r) / 2.0
    rank, world_size, _local_rank, device = _init_dist()
    torch.manual_seed(int(args.seed) + rank)
    random.seed(int(args.seed) + rank)

    try:
        manifest = verify_vlm_pack_fail_closed(args.manifest_path)
        pack_dir = args.manifest_path.parent
        mm_rows, replay_rows = load_vlm_pack_samples(pack_dir, manifest)
        if not mm_rows:
            raise ValueError(f"Zero multimodal samples loaded from {args.manifest_path}")

        model_dtype = torch.bfloat16 if (args.dtype == "bf16" and device.type == "cuda") else torch.float32
        if llm_override is not None:
            llm, tokenizer, llm_dim, _num_layers = llm_override(device)
        else:
            llm, tokenizer = _load_k2_llm_and_tokenizer(
                args.llm_path,
                model_dtype=model_dtype,
                local_files_only=bool(args.local_files_only),
                device=device,
                rank=rank,
            )
            llm_dim = int(llm.config.hidden_size)

        tokenizer.pad_token_id = K2_PAD_TOKEN_ID
        pad_id = int(tokenizer.pad_token_id)

        for p in llm.parameters():
            p.requires_grad_(False)
        lora_params = inject_native_lora(
            _get_llm_layers(llm),
            start_layer=0,
            r=int(args.lora_r),
            alpha=float(args.lora_alpha),
        )

        vis_dim = 1024
        v_state: Mapping[str, Any] | None = None
        vision_ckpt_sha256 = ""
        if args.arm == "llava_mlp" and args.vision_ckpt is not None:
            raise ValueError("llava_mlp uses the stock frozen vision encoder and forbids --vision-ckpt")
        if vision_override is None and args.arm in ("lit_mlp", "ln_l0"):
            if args.vision_ckpt is None:
                raise ValueError(f"--vision-ckpt is required for aligned arm {args.arm!r}")
        if args.vision_ckpt is not None:
            if not args.vision_ckpt.is_file():
                raise FileNotFoundError(f"Missing --vision-ckpt: {args.vision_ckpt}")
            vision_ckpt_sha256 = _sha256_file(args.vision_ckpt)
            v_state = torch.load(args.vision_ckpt, map_location="cpu", weights_only=False)
            head_ortho_q = extract_ortho_q_from_aligned_head(v_state.get("head", {}))
            if args.arm == "ln_l0" and head_ortho_q is None:
                raise ValueError(f"Aligned ckpt {args.vision_ckpt} missing ortho_frame.A/ortho_q for ln_l0")
            if args.arm == "lit_mlp" and head_ortho_q is not None:
                raise ValueError(
                    f"lit_mlp requires a LiT/SigLIP checkpoint (no ortho_frame), got LN checkpoint {args.vision_ckpt}"
                )

        if vision_override is not None:
            vision_fn = vision_override(device)
        else:
            from language_native.encoders.loaders import build_split_sota_encoder
            from language_native.vlm_sft.pooling import pool_vjepa21_tokens

            ckpt_top_k = int((v_state or {}).get("run_sig", {}).get("unfreeze_top_k", 4)) if v_state is not None else 0
            v_enc = build_split_sota_encoder(
                "vjepa2_1_vitl_384",
                unfreeze_top_k=ckpt_top_k,
                device=device,
                model_path=str(args.vision_path),
                dtype=model_dtype,
                local_files_only=bool(args.local_files_only),
            )
            if v_state is not None:
                if "wrapper" not in v_state:
                    raise KeyError(f"Aligned ckpt {args.vision_ckpt} missing 'wrapper' state_dict")
                v_enc.load_state_dict(v_state["wrapper"], strict=True)
            v_enc.eval()
            for p in v_enc.parameters():
                p.requires_grad_(False)
            vis_dim = int(v_enc.hidden_dim)

            @torch.no_grad()
            def vision_fn(batch_payloads: Sequence[Mapping[str, Any]], is_video: bool) -> Tensor:
                tensors = [p["visual_tensor"] for p in batch_payloads]
                xb = torch.stack(tensors, dim=0).to(device=device, dtype=model_dtype)
                toks = v_enc.encode_student_patches(xb)
                t_patches = max(1, int(xb.shape[1]) // 2) if (is_video and xb.ndim == 5) else 8
                return pool_vjepa21_tokens(
                    toks, is_video=is_video, video_temporal_patches=t_patches, img_grid_out=12, vid_grid_out=8
                )

        connector = build_stitching_connector(args.arm, vis_dim=vis_dim, llm_dim=llm_dim).to(
            device=device, dtype=torch.float32
        )
        prepare_llm_for_lora_sft(llm, connector, grad_checkpointing=bool(args.grad_checkpointing))

        if world_size > 1:
            for p in connector.parameters():
                dist.broadcast(p.data, src=0)
            for p in lora_params:
                dist.broadcast(p.data, src=0)

        vlm = StitchedVLM(arm=args.arm, llm=llm, connector=connector, llm_dim=llm_dim)
        optimizer, all_trainable = build_differential_optimizer(
            connector,
            lora_params,
            lr_lora=float(args.lr_lora),
            lr_connector_fresh=float(args.lr_connector_fresh),
            weight_decay=float(args.weight_decay),
        )

        milestones = sorted({int(x.strip()) for x in str(args.save_token_budgets).split(",") if x.strip()})
        run_sig = {
            "schema_version": VLM_SFT_SCHEMA_VERSION,
            "arm": str(args.arm),
            "llm_family": str(args.llm_family),
            "splice_layer": 0,
            "manifest_sha256": str(manifest["manifest_sha256"]),
            "order_sha256": str(manifest["order_sha256"]),
            "vision_ckpt_sha256": vision_ckpt_sha256,
            "lora_r": int(args.lora_r),
            "lora_alpha": float(args.lora_alpha),
            "lr_lora": float(args.lr_lora),
            "lr_connector_fresh": float(args.lr_connector_fresh),
            "token_budget": int(args.token_budget),
            "seed": int(args.seed),
        }

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        latest_ckpt = out_dir / "checkpoint_latest.pt"

        def _rank_shard(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if not rows:
                return []
            if len(rows) >= world_size:
                return rows[rank::world_size]
            return [rows[(rank + k) % len(rows)] for k in range(len(rows))]

        img_queue = _rank_shard([r for r in mm_rows if str(r.get("modality", "image")) != "video"])
        vid_queue = _rank_shard([r for r in mm_rows if str(r.get("modality", "image")) == "video"])
        rep_queue = _rank_shard(replay_rows)
        if not img_queue and not vid_queue:
            img_queue = _rank_shard(mm_rows)

        ledger = TokenAccountingLedger()
        img_cursor = 0
        vid_cursor = 0
        replay_cursor = 0
        img_mm_tokens = 0
        vid_mm_tokens = 0
        global_step = 0
        saved_milestones: list[int] = []
        history: list[dict[str, Any]] = []
        truncated_prompts_total = 0
        truncated_targets_total = 0

        if args.resume and latest_ckpt.is_file():
            st = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
            if st.get("run_sig") != run_sig:
                raise ValueError(f"Checkpoint {latest_ckpt} run_sig mismatch under --resume")
            connector.load_state_dict(st["connector"], strict=True)
            lora_sd = st.get("lora", {})
            for name, p in llm.named_parameters():
                if p.requires_grad and name in lora_sd:
                    p.data.copy_(lora_sd[name].to(device=p.device, dtype=p.dtype))
            optimizer.load_state_dict(st["optimizer"])
            ledger = TokenAccountingLedger.from_dict(st["ledger"])
            img_cursor = int(st.get("img_cursor", st.get("sample_cursor", 0)))
            vid_cursor = int(st.get("vid_cursor", 0))
            replay_cursor = int(st.get("replay_cursor", 0))
            img_mm_tokens = int(st.get("img_mm_tokens", 0))
            vid_mm_tokens = int(st.get("vid_mm_tokens", 0))
            global_step = int(st.get("global_step", 0))
            saved_milestones = list(st.get("saved_milestones", []))
            history = list(st.get("history", []))
            truncated_prompts_total = int(st.get("truncated_prompt_count", 0))
            truncated_targets_total = int(st.get("truncated_target_count", 0))

        def _export_lora_sd() -> dict[str, Tensor]:
            return {k: v.detach().cpu() for k, v in llm.named_parameters() if v.requires_grad}

        def _save_ckpt(path: Path) -> None:
            if rank != 0:
                return
            _atomic_save_pt(
                {
                    "schema_version": VLM_SFT_SCHEMA_VERSION,
                    "run_sig": run_sig,
                    "arm": str(args.arm),
                    "llm_family": str(args.llm_family),
                    "splice_layer": 0,
                    "connector": connector.state_dict(),
                    "lora": _export_lora_sd(),
                    "optimizer": optimizer.state_dict(),
                    "ledger": ledger.to_dict(),
                    "img_cursor": int(img_cursor),
                    "vid_cursor": int(vid_cursor),
                    "sample_cursor": int(img_cursor + vid_cursor),
                    "replay_cursor": int(replay_cursor),
                    "img_mm_tokens": int(img_mm_tokens),
                    "vid_mm_tokens": int(vid_mm_tokens),
                    "global_step": int(global_step),
                    "saved_milestones": list(saved_milestones),
                    "history": history,
                    "truncated_prompt_count": int(truncated_prompts_total),
                    "truncated_target_count": int(truncated_targets_total),
                },
                path,
            )
            log_rank0(
                rank,
                f"[vlm-sft] saved_ckpt path={path.name} step={global_step} "
                f"mm_tok={ledger.mm_tokens_seen}/{int(args.token_budget)}",
            )

        if 0 in milestones and 0 not in saved_milestones:
            _save_ckpt(out_dir / "ckpt_0.pt")
            saved_milestones.append(0)

        est_tok_per_sample = compute_est_tok_per_sample(manifest, len(mm_rows), int(args.img_vis_tokens))
        est_tok_per_step = max(
            1.0, float(int(args.batch_size_per_gpu) * int(args.grad_accum) * world_size) * est_tok_per_sample
        )
        est_total_steps = max(1, int(math.ceil(float(args.token_budget) / est_tok_per_step)))
        trainable_lora_params = int(sum(p.numel() for p in lora_params if p.requires_grad))
        trainable_connector_params = int(sum(p.numel() for p in connector.parameters() if p.requires_grad))

        bs = max(1, int(args.batch_size_per_gpu))
        ga = max(1, int(args.grad_accum))
        save_every = max(1, int(args.save_every_steps))
        log_every = max(1, int(args.log_every_steps))
        t0 = time.perf_counter()
        mm_tokens_start = int(ledger.mm_tokens_seen)
        log_rank0(
            rank,
            f"[vlm-sft] start arm={args.arm} llm_family={args.llm_family} world_size={world_size} "
            f"lora_params={trainable_lora_params} conn_params={trainable_connector_params} "
            f"token_budget={int(args.token_budget)} est_total_steps={est_total_steps} "
            f"resumed_step={global_step} mm_tok={ledger.mm_tokens_seen}",
        )

        while ledger.mm_tokens_seen < int(args.token_budget):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            lr_mult = warmup_cosine_lr_multiplier(global_step, est_total_steps)
            for g in optimizer.param_groups:
                base_lr = float(args.lr_lora) if g.get("name") == "lora" else float(args.lr_connector_fresh)
                g["lr"] = base_lr * lr_mult

            loc_vis = 0
            loc_nonpad = 0
            loc_loss = 0
            loc_samples = 0
            loc_img_tok = 0
            loc_vid_tok = 0
            loc_trunc_p = 0
            loc_trunc_t = 0
            for _mb_idx in range(ga):
                use_vid_local = bool(vid_queue) and (
                    not img_queue or (vid_mm_tokens + loc_vid_tok * world_size) < (img_mm_tokens + loc_img_tok * world_size)
                )
                use_vid = sync_modality_choice(use_vid_local, rank=rank, world_size=world_size, device=device)
                if use_vid:
                    batch_rows = [vid_queue[(vid_cursor + k) % len(vid_queue)] for k in range(bs)]
                    vid_cursor += bs
                else:
                    batch_rows = [img_queue[(img_cursor + k) % len(img_queue)] for k in range(bs)]
                    img_cursor += bs

                payloads = [read_sample_payload(r, image_size=int(args.image_size)) for r in batch_rows]
                vis_feats = vision_fn(payloads, use_vid)
                n_vis_tok = int(vis_feats.shape[1])
                enc = encode_sft_batch(
                    payloads,
                    tokenizer=tokenizer,
                    llm_family=args.llm_family,
                    pad_token_id=pad_id,
                    n_vis_tokens=n_vis_tok,
                    is_text_replay=False,
                    max_seq_len=int(args.max_seq_len),
                )
                loc_trunc_p += int(enc["truncated_prompt_count"].item())
                loc_trunc_t += int(enc["truncated_target_count"].item())
                if int(enc["n_loss_tokens"].item()) <= 0:
                    raise ValueError(f"Zero supervised loss tokens in multimodal batch at step={global_step}")
                loss_mm = vlm.forward_multimodal(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                    labels=enc["labels"].to(device),
                    vis_feats=vis_feats.to(device),
                    vis_mask=enc["vis_mask"].to(device),
                )
                if not bool(torch.isfinite(loss_mm).item()):
                    raise FloatingPointError(f"Non-finite multimodal loss at step={global_step}")
                (loss_mm / float(ga)).backward()
                step_loss += float(loss_mm.detach().item()) / float(ga)
                mb_nonpad = int(enc["n_nonpad_tokens"].item())
                loc_vis += int(enc["n_vis_tokens"].item())
                loc_nonpad += mb_nonpad
                loc_loss += int(enc["n_loss_tokens"].item())
                loc_samples += len(batch_rows)
                if use_vid:
                    loc_vid_tok += mb_nonpad
                else:
                    loc_img_tok += mb_nonpad

            if world_size > 1:
                mm_counts = torch.tensor(
                    [loc_vis, loc_nonpad, loc_loss, loc_samples, loc_img_tok, loc_vid_tok, loc_trunc_p, loc_trunc_t],
                    dtype=torch.long,
                    device=device,
                )
                dist.all_reduce(mm_counts, op=dist.ReduceOp.SUM)
                loc_vis, loc_nonpad, loc_loss, loc_samples, loc_img_tok, loc_vid_tok, loc_trunc_p, loc_trunc_t = [
                    int(x) for x in mm_counts.tolist()
                ]
            truncated_prompts_total += loc_trunc_p
            truncated_targets_total += loc_trunc_t
            img_mm_tokens += loc_img_tok
            vid_mm_tokens += loc_vid_tok
            ledger.record_multimodal(
                n_vis=loc_vis,
                n_seq_nonpad=loc_nonpad,
                n_loss=loc_loss,
                n_samples=loc_samples,
            )

            if rep_queue and int(args.replay_batch_size) > 0:
                rb = [rep_queue[(replay_cursor + k) % len(rep_queue)] for k in range(int(args.replay_batch_size))]
                replay_cursor += len(rb)
                r_payloads = [read_sample_payload(r, image_size=int(args.image_size)) for r in rb]
                r_enc = encode_sft_batch(
                    r_payloads,
                    tokenizer=tokenizer,
                    llm_family=args.llm_family,
                    pad_token_id=pad_id,
                    n_vis_tokens=0,
                    is_text_replay=True,
                    max_seq_len=int(args.max_seq_len),
                )
                if int(r_enc["n_loss_tokens"].item()) <= 0:
                    raise ValueError(f"Zero supervised loss tokens in text replay batch at step={global_step}")
                loss_rep = vlm.forward_text_only(
                    input_ids=r_enc["input_ids"].to(device),
                    attention_mask=r_enc["attention_mask"].to(device),
                    labels=r_enc["labels"].to(device),
                )
                if not bool(torch.isfinite(loss_rep).item()):
                    raise FloatingPointError(f"Non-finite text replay loss at step={global_step}")
                (0.125 * loss_rep).backward()
                r_nonpad = int(r_enc["n_nonpad_tokens"].item())
                r_samps = len(rb)
                r_trunc_p = int(r_enc["truncated_prompt_count"].item())
                r_trunc_t = int(r_enc["truncated_target_count"].item())
                if world_size > 1:
                    rep_counts = torch.tensor(
                        [r_nonpad, r_samps, r_trunc_p, r_trunc_t], dtype=torch.long, device=device
                    )
                    dist.all_reduce(rep_counts, op=dist.ReduceOp.SUM)
                    r_nonpad, r_samps, r_trunc_p, r_trunc_t = [int(x) for x in rep_counts.tolist()]
                truncated_prompts_total += r_trunc_p
                truncated_targets_total += r_trunc_t
                ledger.record_text_replay(n_seq_nonpad=r_nonpad, n_samples=r_samps)

            if world_size > 1:
                for p in all_trainable:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p.data)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

            gn = nn.utils.clip_grad_norm_(all_trainable, 1.0)
            if not bool(torch.isfinite(gn).item()):
                raise FloatingPointError(f"Non-finite grad norm at step={global_step}")
            optimizer.step()
            global_step += 1

            history.append(
                {
                    "step": global_step,
                    "mm_tokens_seen": ledger.mm_tokens_seen,
                    "text_replay_tokens_seen": ledger.text_replay_tokens_seen,
                    "loss": round(step_loss, 6),
                }
            )

            hit_milestone = False
            for ms in milestones:
                if ms > 0 and ms not in saved_milestones and ledger.mm_tokens_seen >= ms:
                    _save_ckpt(out_dir / f"ckpt_{format_budget_tag(ms)}.pt")
                    saved_milestones.append(ms)
                    hit_milestone = True
            if hit_milestone or (global_step % save_every == 0) or (ledger.mm_tokens_seen >= int(args.token_budget)):
                _save_ckpt(latest_ckpt)

            if global_step == 1 or (global_step % log_every == 0) or (ledger.mm_tokens_seen >= int(args.token_budget)):
                elapsed = max(1e-6, time.perf_counter() - t0)
                tok_delta = max(0, int(ledger.mm_tokens_seen) - mm_tokens_start)
                tok_s = float(tok_delta) / elapsed
                rem_tok = max(0, int(args.token_budget) - int(ledger.mm_tokens_seen))
                eta_s = (float(rem_tok) / tok_s) if tok_s > 0.0 else 0.0
                cur_lr = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else 0.0
                peak_vram_gb = (
                    float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
                    if device.type == "cuda"
                    else 0.0
                )
                log_rank0(
                    rank,
                    f"[vlm-sft] step={global_step}/{est_total_steps} loss={step_loss:.4f} lr={cur_lr:.3e} "
                    f"mm_tok={ledger.mm_tokens_seen}/{int(args.token_budget)} rep_tok={ledger.text_replay_tokens_seen} "
                    f"tok_s={tok_s:.1f} elapsed={elapsed:.1f}s eta={eta_s:.1f}s peak_vram_gb={peak_vram_gb:.2f}",
                )

        summary = {
            "schema_version": VLM_SFT_SCHEMA_VERSION,
            "run_sig": run_sig,
            "arm": str(args.arm),
            "llm_family": str(args.llm_family),
            "splice_layer": 0,
            "lora_scaling": round(float(args.lora_alpha) / float(args.lora_r), 6),
            "global_step": int(global_step),
            "trainable_lora_params": int(trainable_lora_params),
            "trainable_connector_params": int(trainable_connector_params),
            "est_tok_per_sample": round(float(est_tok_per_sample), 4),
            "est_total_steps": int(est_total_steps),
            "truncated_prompt_count": int(truncated_prompts_total),
            "truncated_target_count": int(truncated_targets_total),
            "ledger": ledger.to_dict(),
            "saved_milestones": saved_milestones,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "history": history[-50:],
        }
        if rank == 0:
            atomic_write_json(out_dir / "vlm_sft_summary.json", summary)
            log_rank0(
                rank,
                f"[vlm-sft] done arm={args.arm} step={global_step} mm_tok={ledger.mm_tokens_seen} "
                f"elapsed={summary['elapsed_sec']:.1f}s summary={out_dir / 'vlm_sft_summary.json'}",
            )
        return summary
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
