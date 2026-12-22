#!/usr/bin/env python3
"""Train the orthogonal-split head on precomputed features with the unit-weighted (1:1:1) objective.

This CLI trains the rotation Q and the shared projection of the head. The encoder features are
precomputed and stay fixed. Only the alignment term L_align has a gradient with respect to these
parameters: L_geom compares the fixed features with the teacher, and L_ssl detaches Q.
The G and S weights of --loss-weights A:G:S thus change the reported loss_total, not the update.
A must be > 0; A == 0 is an argument error. --steps 0 evaluates the objective once and exits.

The paper's loss ablation applies these weights while it fine-tunes the top four encoder blocks.
There, L_geom and L_ssl also have gradients. This CLI does not fine-tune encoder blocks.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from language_native.core.optimizers import build_ln_alignment_optimizer, wsd_lr_multiplier
from language_native.core.orthogonal_split import EtaForcingConfig, EtaForcingHead, resolve_shared_dim
from language_native.core.step_objective import PUBLISHED_STEP_CONFIG, compute_step_losses
from language_native.core.utils import atomic_write_json

# Student and teacher tokens are pooled to at most this count before the step objective.
MAX_ALIGN_TOKENS = 256


def parse_loss_weights(text: str) -> tuple[float, float, float]:
    """Parse ``A:G:S`` into three finite non-negative loss weights (align, geom, ssl)."""
    parts = str(text).split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"expected three weights A:G:S, got {text!r}")
    weights: list[float] = []
    for part in parts:
        try:
            val = float(part)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected three numbers A:G:S, got {text!r}") from None
        if not math.isfinite(val) or val < 0.0:
            raise argparse.ArgumentTypeError(f"loss weights must be finite and >= 0, got {text!r}")
        weights.append(val)
    return weights[0], weights[1], weights[2]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    p.add_argument(
        "--optimizer",
        choices=("adamw", "normuon"),
        default="adamw",
        help="Optimizer for head updates: 'adamw' (default, matches v3/v4 regression fixtures) or "
        "'normuon' (NorMuon + 5-step Polar Express on shared_proj.weight and AdamW wd=0 on ortho_frame.A).",
    )
    p.add_argument(
        "--schedule",
        choices=("constant", "wsd"),
        default="constant",
        help="Learning-rate schedule: 'constant' (default, matches v3/v4 regression fixtures) or "
        "'wsd' (Warmup-Stable-Decay via wsd_lr_multiplier).",
    )
    p.add_argument("--delta", type=float, default=float(PUBLISHED_STEP_CONFIG["delta"]))
    p.add_argument(
        "--loss-weights",
        type=parse_loss_weights,
        default=(1.0, 1.0, 1.0),
        metavar="A:G:S",
        help="Weights of L_align, L_geom and L_ssl (default 1:1:1). A must be > 0. Only L_align trains the "
        "rotation and the shared projection, so G and S do not change the update here.",
    )
    p.add_argument(
        "--shared-frac",
        type=float,
        default=float(PUBLISHED_STEP_CONFIG["shared_frac"]),
        help="Shared-subspace fraction d_s / d in (0, 1]. With 1.0 the private subspace is empty "
        "and the L_ssl weight must be 0.",
    )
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
    shared_frac = float(args.shared_frac)
    if not (math.isfinite(shared_frac) and 0.0 < shared_frac <= 1.0):
        parser.error(f"--shared-frac must satisfy 0 < F <= 1, got {args.shared_frac}")
    loss_weights = tuple(float(w) for w in args.loss_weights)
    if loss_weights[0] == 0.0:
        parser.error(
            "--loss-weights needs A > 0: this CLI trains the rotation and the shared projection, "
            "and only the alignment term trains these parameters"
        )
    if shared_frac == 1.0 and loss_weights[2] != 0.0:
        parser.error("--shared-frac 1.0 leaves no private subspace; set the L_ssl weight to 0 (e.g. 1:0:0)")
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
    try:
        shared_dim = resolve_shared_dim(enc_dim, shared_frac=shared_frac)
    except ValueError as err:
        parser.error(f"--shared-frac {shared_frac}: {err}")
    if shared_dim == enc_dim and loss_weights[2] != 0.0:
        parser.error(
            f"--shared-frac {shared_frac} gives shared_dim == feature_dim == {enc_dim}; set the L_ssl weight to 0"
        )
    head = EtaForcingHead(
        EtaForcingConfig(
            feature_dim=enc_dim,
            shared_dim=shared_dim,
            text_dim=txt_dim,
            subspace_mode=cfg["subspace_mode"],
        )
    )
    if args.optimizer == "normuon":
        opt = build_ln_alignment_optimizer(
            head,
            proj_lr=float(args.lr),
            ortho_lr=float(args.lr),
            weight_decay=0.01,
        )
    else:
        opt = torch.optim.AdamW(head.parameters(), lr=float(args.lr), weight_decay=0.01)
    base_lrs = [float(group["lr"]) for group in opt.param_groups]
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
            loss_weights=loss_weights,
        )
        if not bool(torch.isfinite(losses["loss_total"])):
            raise FloatingPointError(f"non-finite loss_total at step {step}")
        if step < n_updates:
            if args.schedule == "wsd":
                mult = wsd_lr_multiplier(step, n_updates)
                for group, base_lr in zip(opt.param_groups, base_lrs, strict=True):
                    group["lr"] = base_lr * mult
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
                "optimizer": str(args.optimizer),
                "schedule": str(args.schedule),
                "shared_frac": shared_frac,
                "loss_weights": list(loss_weights),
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
