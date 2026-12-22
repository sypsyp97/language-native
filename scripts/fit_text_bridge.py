#!/usr/bin/env python3
"""Closed-form pure-text Bures-Wasserstein bridge fitter CLI (`.safetensors` IO)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from safetensors.torch import load_file, save_file

from language_native.bridge.text_bridge import fit_pure_text_bridge_with_diagnostics
from language_native.core.geometry import eval_retrieval_metrics
from language_native.core.utils import atomic_write_json

MAX_RETRIEVAL_EVAL_PAIRS = 4096


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fit closed-form pure-text Bures-Wasserstein bridge (W_BW).")
    p.add_argument("--pairs-safetensors", type=Path, required=True, help="File with 'src' and 'dst' 2D tensors.")
    p.add_argument("--out-bridge", type=Path, required=True, help="Output .safetensors path for weight & bias.")
    p.add_argument(
        "--ridge-rel",
        type=float,
        default=None,
        help="Optional single relative damping lambda_rel > 0 (e.g., 1.0 for diffusion/fMRI bridges); "
        "omit to cross-validate over the default grid.",
    )
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Validation holdout fraction in (0, 1) for ridge selection and val_cos reporting (default 0.1).",
    )
    p.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional RFC-8259 summary JSON. Always records bridge_fit diagnostics and includes "
        "full N x N retrieval metrics when num_pairs <= 4096.",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ridge_rel is not None:
        if not (math.isfinite(float(args.ridge_rel)) and float(args.ridge_rel) > 0.0):
            parser.error(f"--ridge-rel must be finite and > 0, got {args.ridge_rel}")
        ridge_rels: tuple[float, ...] = (float(args.ridge_rel),)
    else:
        ridge_rels = (1e-3, 1e-2, 5e-2, 2e-1, 1.0)
    if not (math.isfinite(float(args.val_frac)) and 0.0 < float(args.val_frac) < 1.0):
        parser.error(f"--val-frac must be in (0, 1), got {args.val_frac}")

    tensors = load_file(str(args.pairs_safetensors), device="cpu")
    src = tensors["src"].float()
    dst = tensors["dst"].float()
    bridge, fit_diag = fit_pure_text_bridge_with_diagnostics(
        src,
        dst,
        ridge_rels=ridge_rels,
        val_frac=float(args.val_frac),
        seed=int(args.seed),
    )
    args.out_bridge.parent.mkdir(parents=True, exist_ok=True)
    save_file({"weight": bridge.weight.contiguous(), "bias": bridge.bias.contiguous()}, str(args.out_bridge))
    if args.summary_json is None:
        print(
            f"[fit-text-bridge] saved={args.out_bridge} ridge_rel={fit_diag['best_ridge_rel']:.4g} "
            f"val_cos={fit_diag['val_cos']:.4f}",
            flush=True,
        )
        return 0

    num_pairs = int(src.shape[0])
    payload: dict[str, object] = {
        "num_pairs": num_pairs,
        "bridge_fit": fit_diag,
    }
    if num_pairs <= MAX_RETRIEVAL_EVAL_PAIRS:
        metrics = eval_retrieval_metrics(bridge(src), dst)
        payload["metrics"] = metrics
        msg_extra = f" r1={metrics['r1']:.4f}"
    else:
        msg_extra = f" val_cos={fit_diag['val_cos']:.4f}"
    atomic_write_json(args.summary_json, payload)
    print(f"[fit-text-bridge] saved={args.out_bridge}{msg_extra}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
