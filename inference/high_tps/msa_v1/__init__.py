"""MiniMax-M3.1 high-TPS decode: Attention (DP2 x TP4), MoE TP8 and the decode layer."""

from inference.high_tps.msa_v1.attention import create_attention_runner
from inference.high_tps.msa_v1.decode_layer import (
    DecodeLayerWeights,
    create_decode_layer_context,
    create_decode_layer_runner,
)
from inference.high_tps.msa_v1.mega_moe import create_moe_dp2tp8_context, create_moe_dp2tp8_runner

__all__ = [
    "DecodeLayerWeights",
    "create_attention_runner",
    "create_decode_layer_context",
    "create_decode_layer_runner",
    "create_moe_dp2tp8_context",
    "create_moe_dp2tp8_runner",
]
