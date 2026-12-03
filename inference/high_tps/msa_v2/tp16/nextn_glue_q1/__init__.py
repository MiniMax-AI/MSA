"""Single-token TP16 NextN glue (the MTP / NextN draft chain, SM103)."""

from inference.high_tps.msa_v2.tp16.nextn_glue_q1.interface import NextnGlueDraftDecodeOutputs
from inference.high_tps.msa_v2.tp16.nextn_glue_q1.interface import NextnGlueDraftDecodeTp16Wrapper

__all__ = [
    "NextnGlueDraftDecodeOutputs",
    "NextnGlueDraftDecodeTp16Wrapper",
]
