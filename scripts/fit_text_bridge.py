#!/usr/bin/env python3
"""Closed-form pure-text Bures-Wasserstein bridge fitter CLI (`.safetensors` IO)."""

from __future__ import annotations

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file

from language_native.bridge.text_bridge import fit_pure_text_bridge
from language_native.core.geometry import eval_retrieval_metrics
from language_native.core.utils import atomic_write_json


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fit closed-form pure-text Bures-Wasserstein bridge (W_BW).")
    p.add_argument("--pairs-safetensors", type=Path, required=True, help="File with 'src' and 'dst' 2D tensors.")
    p.add_argument("--out-bridge", type=Path, required=True, help="Output .safetensors path for weight & bias.")
    p.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional RFC-8259 metrics JSON. Only this option runs the retrieval evaluation, "
        "which allocates an N x N similarity matrix for N pairs.",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tensors = load_file(str(args.pairs_safetensors), device="cpu")
    src = tensors["src"].float()
    dst = tensors["dst"].float()
    bridge = fit_pure_text_bridge(src, dst, seed=int(args.seed))
    args.out_bridge.parent.mkdir(parents=True, exist_ok=True)
    save_file({"weight": bridge.weight.contiguous(), "bias": bridge.bias.contiguous()}, str(args.out_bridge))
    if args.summary_json is None:
        print(f"[fit-text-bridge] saved={args.out_bridge}", flush=True)
        return 0
    metrics = eval_retrieval_metrics(bridge(src), dst)
    atomic_write_json(args.summary_json, {"num_pairs": int(src.shape[0]), "metrics": metrics})
    print(f"[fit-text-bridge] saved={args.out_bridge} r1={metrics['r1']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
