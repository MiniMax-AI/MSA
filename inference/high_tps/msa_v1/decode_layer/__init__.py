"""MiniMax-M3.1 decode layer on one eight-GPU NVLink node: Attention DP2 x TP4 feeding MoE TP8.

structure="module-pipeline" composes the TP4 Attention runner of this rank's data-parallel group
(non-mega or mega, 1..32 requests per group) with a MoE TP8 runner (the mega MoE, 1..64 requests per
call, or the non-mega MoE, 1 and 7..64 requests per call); create_decode_layer_context creates the
TP4 groups, their Attention contexts and the MoE context of its moe_backend.
structure="whole-kernel" runs the deprecated whole-layer TP4 kernel (deprecated/layer_tp4_mega).
"""

from inference.high_tps.msa_v1.decode_layer.communication import (
    DecodeLayerContext,
    create_decode_layer_context,
)
from inference.high_tps.msa_v1.decode_layer.interface import (
    DecodeLayerWeights,
    create_decode_layer_runner,
)
from inference.high_tps.msa_v1.decode_layer.plan import DecodeLayerPlan

__all__ = [
    "DecodeLayerContext",
    "DecodeLayerPlan",
    "DecodeLayerWeights",
    "create_decode_layer_context",
    "create_decode_layer_runner",
]
