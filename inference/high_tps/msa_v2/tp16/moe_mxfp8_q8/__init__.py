"""TP16 MXFP8 MoE decode layer (eight tokens per step, SM103)."""

from inference.high_tps.msa_v2.tp16.moe_mxfp8_q8.interface import MoeMxfp8DecodeOutputs
from inference.high_tps.msa_v2.tp16.moe_mxfp8_q8.interface import MoeMxfp8DecodeTp16Wrapper

__all__ = [
    "MoeMxfp8DecodeOutputs",
    "MoeMxfp8DecodeTp16Wrapper",
]
