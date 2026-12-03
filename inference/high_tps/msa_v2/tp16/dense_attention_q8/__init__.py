"""TP16 dense attention decode layer (eight tokens per step, SM103)."""

from inference.high_tps.msa_v2.tp16.dense_attention_q8.interface import DenseAttentionDecodeOutputs
from inference.high_tps.msa_v2.tp16.dense_attention_q8.interface import DenseAttentionDecodeTp16Wrapper

__all__ = [
    "DenseAttentionDecodeOutputs",
    "DenseAttentionDecodeTp16Wrapper",
]
