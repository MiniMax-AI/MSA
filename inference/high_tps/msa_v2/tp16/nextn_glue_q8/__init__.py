"""TP16 NextN glue (eight rows per call, SM103)."""

from inference.high_tps.msa_v2.tp16.nextn_glue_q8.interface import NextnGlueDecodeOutputs
from inference.high_tps.msa_v2.tp16.nextn_glue_q8.interface import NextnGlueDecodeTp16Wrapper

__all__ = [
    "NextnGlueDecodeOutputs",
    "NextnGlueDecodeTp16Wrapper",
]
