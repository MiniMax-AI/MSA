"""TP16 dense attention decode layer at one token per step (the plain decode row, SM103)."""

from inference.high_tps.msa_v2.tp16.dense_attention_q1.interface import DenseAttentionDecodeQ1Outputs
from inference.high_tps.msa_v2.tp16.dense_attention_q1.interface import DenseAttentionDecodeQ1Tp16Wrapper

__all__ = [
    "DenseAttentionDecodeQ1Outputs",
    "DenseAttentionDecodeQ1Tp16Wrapper",
]
