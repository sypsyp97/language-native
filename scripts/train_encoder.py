#!/usr/bin/env python3
"""Orthogonal-split head training CLI on precomputed features with the v3 unit-weighted (1:1:1) objective."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from language_native.core.orthogonal_split import EtaForcingConfig, EtaForcingHead, resolve_shared_dim
from language_native.core.step_objective import PUBLISHED_STEP_CONFIG, compute_step_losses
from language_native.core.utils import atomic_write_json

# Student and teacher tokens are pooled to at most this count before the step objective.
MAX_ALIGN_TOKENS = 256


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train the orthogonal-split head on precomputed features with the unit-weighted (1:1:1) objective."
    )
    p.add_argument(
        "--features-safetensors",
        type=Path,
        required=True,
        help="File with 'x_enc' (B, N, D) and 'y_text' (B, T, Dt); optional 'h_teacher' (B, N, D), "
        "'y_mask' (B, T) bool and 'paired_mask' (B,) bool, both all True when absent.",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=20,
        help="Optimizer updates (>= 0). With 0 the objective is evaluated once and the head is not updated.",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--delta", type=float, default=float(PUBLISHED_STEP_CONFIG["delta"]))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-ckpt", type=Path, required=True)
    p.add_argument("--summary-json", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.steps < 0:
        parser.error(f"--steps must be >= 0, got {args.steps}")
    if args.delta <= 0.0 or not math.isfinite(float(args.delta)):
        parser.error(f"--delta must be finite and > 0, got {args.delta}")
    torch.manual_seed(int(args.seed))
    data = load_file(str(args.features_safetensors), device="cpu")
    x_enc = data["x_enc"].float()
    h_teacher = data["h_teacher"].float() if "h_teacher" in data else x_enc
    y_text = data["y_text"].float()
    if x_enc.ndim != 3 or y_text.ndim != 3 or int(y_text.shape[0]) != int(x_enc.shape[0]):
        parser.error(
            f"x_enc (B, N, D) and y_text (B, T, Dt) required, got {tuple(x_enc.shape)} and {tuple(y_text.shape)}"
        )
    if h_teacher.shape != x_enc.shape:
        parser.error(f"h_teacher shape {tuple(h_teacher.shape)} != x_enc shape {tuple(x_enc.shape)}")
    bsz = int(x_enc.shape[0])
    y_mask = data["y_mask"].bool() if "y_mask" in data else torch.ones(y_text.shape[:2], dtype=torch.bool)
    paired_mask = data["paired_mask"].bool() if "paired_mask" in data else torch.ones(bsz, dtype=torch.bool)
    if y_mask.shape != y_text.shape[:2]:
        parser.error(f"y_mask shape {tuple(y_mask.shape)} != y_text (B, T) {tuple(y_text.shape[:2])}")
    if paired_mask.shape != (bsz,):
        parser.error(f"paired_mask shape {tuple(paired_mask.shape)} != (B,) = ({bsz},)")
    if int(x_enc.shape[1]) > MAX_ALIGN_TOKENS:
        x_enc = F.adaptive_avg_pool1d(x_enc.transpose(1, 2), MAX_ALIGN_TOKENS).transpose(1, 2)
        h_teacher = F.adaptive_avg_pool1d(h_teacher.transpose(1, 2), MAX_ALIGN_TOKENS).transpose(1, 2)

    cfg = PUBLISHED_STEP_CONFIG
    enc_dim = int(x_enc.shape[-1])
    txt_dim = int(y_text.shape[-1])
    head = EtaForcingHead(
        EtaForcingConfig(
            feature_dim=enc_dim,
            shared_dim=resolve_shared_dim(enc_dim, shared_frac=float(cfg["shared_frac"])),
            text_dim=txt_dim,
            eta_target=float(cfg["eta_target"]),
            subspace_mode=cfg["subspace_mode"],
        )
    )
    opt = torch.optim.AdamW(head.parameters(), lr=float(args.lr), weight_decay=0.01)
    n_updates = int(args.steps)
    for step in range(max(n_updates, 1)):
        losses = compute_step_losses(
            head,
            x_enc,
            h_teacher,
            y_text,
            y_mask,
            paired_mask,
            delta=float(args.delta),
            ot_iters=int(cfg["ot_iters"]),
            ot_tau_a=float(cfg["ot_tau_a"]),
            ot_tau_b=float(cfg["ot_tau_b"]),
        )
        if not bool(torch.isfinite(losses["loss_total"])):
            raise FloatingPointError(f"non-finite loss_total at step {step}")
        if step < n_updates:
            opt.zero_grad(set_to_none=True)
            losses["loss_total"].backward()
            opt.step()

    final_losses: dict[str, float | None] = {}
    for key, val in losses.items():
        if key.startswith("loss_"):
            num = float(val.detach().item())
            final_losses[key] = num if math.isfinite(num) else None
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(args.out_ckpt))
    if args.summary_json is not None:
        atomic_write_json(
            args.summary_json,
            {
                **cfg,
                "delta": float(args.delta),
                "steps": n_updates,
                "final_losses": final_losses,
                "enc_dim": enc_dim,
                "text_dim": txt_dim,
            },
        )
    print(
        f"[train-encoder] recipe=unit_weighted steps={n_updates} loss_total={final_losses['loss_total']:.4f} "
        f"saved={args.out_ckpt}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
