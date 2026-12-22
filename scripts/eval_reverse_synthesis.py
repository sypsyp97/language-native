#!/usr/bin/env python3
"""Zero-decoding inverse transport CLI for frozen 1024px diffusion conditioning (`.safetensors` IO)."""

from __future__ import annotations

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file

from language_native.bridge.text_bridge import LinearBridge
from language_native.core.utils import atomic_write_json
from language_native.reverse.flux3_klein import (
    FLUX3_OUT_LAYERS,
    FLUX3_PAD_MULTIPLE,
    FLUX3_ROUTES,
    transport_flux3_route1_direct,
)
from language_native.reverse.zimage_turbo import transport_to_diffusion_conditioning


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Transport source tokens into frozen Z-Image-Turbo or FLUX.3 Image Klein conditioning space."
    )
    p.add_argument("--generator", choices=("zimage", "flux3_klein"), default="zimage")
    p.add_argument("--route", choices=FLUX3_ROUTES, default="r1_direct")
    p.add_argument("--bridge-safetensors", type=Path, required=True)
    p.add_argument("--tokens-safetensors", type=Path, required=True, help="File with 3D 'tokens' tensor.")
    p.add_argument("--target-norm", type=float, default=None)
    p.add_argument("--pad-multiple", type=int, default=FLUX3_PAD_MULTIPLE)
    p.add_argument("--out-conditioning", type=Path, required=True)
    p.add_argument("--summary-json", type=Path, default=None)
    return p


def _load_flux3_bridges(state: dict) -> LinearBridge | dict[int, LinearBridge]:
    if "weight" in state and "bias" in state:
        return LinearBridge(state["weight"], state["bias"])
    bridges: dict[int, LinearBridge] = {}
    for layer_idx in FLUX3_OUT_LAYERS:
        wk = f"layer_{layer_idx}.weight"
        bk = f"layer_{layer_idx}.bias"
        if wk in state and bk in state:
            bridges[layer_idx] = LinearBridge(state[wk], state[bk])
    if len(bridges) != len(FLUX3_OUT_LAYERS):
        raise ValueError(
            "FLUX.3 bridge safetensors must contain either ('weight', 'bias') or all 8 "
            f"'layer_<k>.weight/bias' pairs for layers {FLUX3_OUT_LAYERS}"
        )
    return bridges


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    b_sd = load_file(str(args.bridge_safetensors), device="cpu")
    t_sd = load_file(str(args.tokens_safetensors), device="cpu")
    tokens = t_sd["tokens"].float()

    if args.generator == "zimage":
        if args.route == "r2_splice":
            parser.error(
                "CLI --generator zimage --route r2_splice requires a loaded Qwen3-4B text encoder; call "
                "language_native.reverse.zimage_turbo.transport_zimage_route2_splice directly from Python."
            )
        bridge = LinearBridge(b_sd["weight"], b_sd["bias"])
        cond = transport_to_diffusion_conditioning(tokens, bridge, target_norm=args.target_norm)
    else:
        if args.route == "r2_splice":
            parser.error(
                "CLI --route r2_splice requires a loaded Qwen3-VL text encoder; call "
                "language_native.reverse.flux3_klein.transport_flux3_route2_splice directly from Python."
            )
        bridges = _load_flux3_bridges(b_sd)
        cond = transport_flux3_route1_direct(
            tokens,
            bridges,
            pad_multiple=int(args.pad_multiple),
            target_norm=args.target_norm,
        )

    args.out_conditioning.parent.mkdir(parents=True, exist_ok=True)
    save_file({"conditioning": cond.float().contiguous()}, str(args.out_conditioning))
    if args.summary_json is not None:
        atomic_write_json(
            args.summary_json,
            {
                "generator": args.generator,
                "route": args.route,
                "conditioning_shape": list(cond.shape),
            },
        )
    print(
        f"[eval-reverse-synthesis] generator={args.generator} route={args.route} "
        f"shape={tuple(cond.shape)} saved={args.out_conditioning}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
