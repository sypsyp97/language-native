#!/usr/bin/env python3
"""Zero-decoding Route 1 inverse transport CLI for diffusion conditioning (`.safetensors` IO)."""

from __future__ import annotations

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file

from language_native.bridge.text_bridge import LinearBridge
from language_native.core.utils import atomic_write_json
from language_native.reverse.zimage_turbo import transport_to_diffusion_conditioning


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Transport source tokens directly into frozen diffusion conditioning space.")
    p.add_argument("--bridge-safetensors", type=Path, required=True)
    p.add_argument("--tokens-safetensors", type=Path, required=True, help="File with 3D 'tokens' tensor.")
    p.add_argument("--target-norm", type=float, default=None)
    p.add_argument("--out-conditioning", type=Path, required=True)
    p.add_argument("--summary-json", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    b_sd = load_file(str(args.bridge_safetensors), device="cpu")
    t_sd = load_file(str(args.tokens_safetensors), device="cpu")
    bridge = LinearBridge(b_sd["weight"], b_sd["bias"])
    cond = transport_to_diffusion_conditioning(t_sd["tokens"].float(), bridge, target_norm=args.target_norm)
    args.out_conditioning.parent.mkdir(parents=True, exist_ok=True)
    save_file({"conditioning": cond.float().contiguous()}, str(args.out_conditioning))
    if args.summary_json is not None:
        atomic_write_json(args.summary_json, {"conditioning_shape": list(cond.shape)})
    print(f"[eval-reverse-synthesis] shape={tuple(cond.shape)} saved={args.out_conditioning}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
