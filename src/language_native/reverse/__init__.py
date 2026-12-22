"""Zero-decoding reverse synthesis adapters (Z-Image-Turbo and FLUX.3 Image Klein)."""

from __future__ import annotations

from language_native.reverse.flux3_klein import (
    FLUX3_MAX_SEQ_LEN,
    FLUX3_OUT_LAYERS,
    FLUX3_PAD_MULTIPLE,
    FLUX3_ROUTES,
    FLUX3_SPLICE_LAYERS,
    build_flux3_position_ids,
    compute_flux3_padded_len,
    forward_flux3_text_encoder_from_layer,
    recommended_flux3_route,
    stack_flux3_layer_hidden_states,
    transport_flux3_route1_direct,
    transport_flux3_route2_splice,
    verify_flux3_splice_parity,
)
from language_native.reverse.zimage_turbo import (
    ZIMAGE_DEFAULT_DIRECT_LAYER,
    ZIMAGE_DEFAULT_SPLICE_LAYER,
    ZIMAGE_MAX_SEQ_LEN,
    forward_zimage_text_encoder_from_layer,
    transport_to_diffusion_conditioning,
    transport_zimage_route2_splice,
)

__all__ = [
    "FLUX3_MAX_SEQ_LEN",
    "FLUX3_OUT_LAYERS",
    "FLUX3_PAD_MULTIPLE",
    "FLUX3_ROUTES",
    "FLUX3_SPLICE_LAYERS",
    "ZIMAGE_DEFAULT_DIRECT_LAYER",
    "ZIMAGE_DEFAULT_SPLICE_LAYER",
    "ZIMAGE_MAX_SEQ_LEN",
    "build_flux3_position_ids",
    "compute_flux3_padded_len",
    "forward_flux3_text_encoder_from_layer",
    "forward_zimage_text_encoder_from_layer",
    "recommended_flux3_route",
    "stack_flux3_layer_hidden_states",
    "transport_flux3_route1_direct",
    "transport_flux3_route2_splice",
    "transport_to_diffusion_conditioning",
    "transport_zimage_route2_splice",
    "verify_flux3_splice_parity",
]
