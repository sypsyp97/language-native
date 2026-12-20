#!/usr/bin/env python3
"""Minimal offline CPU quickstart for Language-Native v4: orthogonal decomposition, 1:1:1 objective, and pure-text linear map."""

from __future__ import annotations

import torch

from language_native.bridge.text_bridge import fit_pure_text_bridge
from language_native.core.orthogonal_split import OrthogonalFrame
from language_native.core.schur_kl import compute_unit_weighted_objective
from language_native.reverse.flux3_klein import FLUX3_OUT_LAYERS, transport_flux3_route1_direct


def main() -> None:
    torch.manual_seed(0)
    frame = OrthogonalFrame(dim=64)
    q = frame()
    h_teacher = torch.randn(4, 8, 64)
    h_student = (h_teacher + 0.05 * torch.randn_like(h_teacher)).requires_grad_(True)
    rot = h_student @ q
    h_s, h_p = rot[..., :32], rot[..., 32:]

    proj = torch.nn.Linear(32, 48)
    z_ref = proj(h_s)
    t_ref = torch.randn(4, 6, 48)
    loss, metrics = compute_unit_weighted_objective(h_student, h_teacher, q, z_ref, t_ref)
    loss.backward()

    bridge = fit_pure_text_bridge(torch.randn(128, 48), torch.randn(128, 32))
    cond = transport_flux3_route1_direct(z_ref.detach(), bridge, out_layers=FLUX3_OUT_LAYERS)
    print(
        f"loss_total={metrics['loss_total'].item():.4f} h_s={tuple(h_s.shape)} "
        f"h_p={tuple(h_p.shape)} flux3_r1_cond={tuple(cond.shape)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
