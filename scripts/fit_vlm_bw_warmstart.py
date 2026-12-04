#!/usr/bin/env python3
"""Pure-text Bures-Wasserstein / Ridge warm-start initializer for VLM SFT."""

from __future__ import annotations

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file

from language_native.core.utils import atomic_write_json
from language_native.vlm_sft.stitching import fit_closed_form_ridge_warmstart, fit_pure_text_bw_warmstart


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fit pure-text BW or Ridge warmstart for VLM stitching.")
    p.add_argument("--pairs-safetensors", type=Path, required=True, help="File with 'src' and 'dst' 2D tensors.")
    p.add_argument("--method", choices=("bw", "ridge"), default="bw")
    p.add_argument("--out-safetensors", type=Path, required=True)
    p.add_argument("--summary-json", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tensors = load_file(str(args.pairs_safetensors), device="cpu")
    src = tensors["src"].float()
    dst = tensors["dst"].float()
    if args.method == "bw":
        res = fit_pure_text_bw_warmstart(src, dst)
    else:
        res = fit_closed_form_ridge_warmstart(src, dst)
    w, b = res["weight"], res["bias"]
    args.out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    save_file({"weight": w.float().contiguous(), "bias": b.float().contiguous()}, str(args.out_safetensors))
    if args.summary_json is not None:
        atomic_write_json(
            args.summary_json,
            {"method": args.method, "weight_shape": list(w.shape), "bias_shape": list(b.shape)},
        )
    print(f"[fit-vlm-warmstart] method={args.method} saved={args.out_safetensors}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
