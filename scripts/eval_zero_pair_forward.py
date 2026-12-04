#!/usr/bin/env python3
"""Zero-pair forward bridge evaluation CLI (`.safetensors` IO)."""

from __future__ import annotations

import argparse
from pathlib import Path

from safetensors.torch import load_file

from language_native.bridge.text_bridge import LinearBridge
from language_native.core.geometry import eval_retrieval_metrics
from language_native.core.utils import atomic_write_json


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate zero-pair bridge transport on held-out features.")
    p.add_argument("--bridge-safetensors", type=Path, required=True)
    p.add_argument("--eval-safetensors", type=Path, required=True, help="File with 'src' and 'dst' 2D tensors.")
    p.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    b_sd = load_file(str(args.bridge_safetensors), device="cpu")
    e_sd = load_file(str(args.eval_safetensors), device="cpu")
    bridge = LinearBridge(b_sd["weight"], b_sd["bias"])
    pred = bridge(e_sd["src"].float())
    metrics = eval_retrieval_metrics(pred, e_sd["dst"].float())
    atomic_write_json(args.out_json, {"num_eval": int(pred.shape[0]), "metrics": metrics})
    print(f"[eval-zero-pair-forward] r1={metrics['r1']:.4f} out={args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
