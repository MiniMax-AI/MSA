"""Whole-layer TP4 Attention + MoE single kernel (decode_layer structure="whole-kernel")."""

from inference.high_tps.msa_v1.deprecated.layer_tp4_mega.api import (
    m3_decode_megakernel,
    prepack_router_weight_gamma,
)

__all__ = ["m3_decode_megakernel", "prepack_router_weight_gamma"]
