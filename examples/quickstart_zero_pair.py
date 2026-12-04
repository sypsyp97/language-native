#!/usr/bin/env python3
"""Minimal runnable CPU quickstart demonstrating Language-Native orthogonal split & BW bridge."""

from __future__ import annotations

import torch

from language_native.bridge.text_bridge import fit_pure_text_bridge
from language_native.core.orthogonal_split import OrthogonalFrame
from language_native.reverse.zimage_turbo import transport_to_diffusion_conditioning


def main() -> None:
    torch.manual_seed(0)
    frame = OrthogonalFrame(dim=64)
    x = torch.randn(2, 8, 64)
    rot = x @ frame()
    h_s, h_p = rot[..., :32], rot[..., 32:]
    bridge = fit_pure_text_bridge(torch.randn(128, 32), torch.randn(128, 48))
    cond = transport_to_diffusion_conditioning(h_s, bridge)
    print(f"h_s={tuple(h_s.shape)} h_p={tuple(h_p.shape)} cond={tuple(cond.shape)}", flush=True)


if __name__ == "__main__":
    main()
