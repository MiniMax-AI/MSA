"""TP16 dense MLP decode layer at one token per step (the plain decode row, SM103)."""

from inference.high_tps.msa_v2.tp16.dense_mlp_q1.interface import DenseMlpDecodeQ1Outputs
from inference.high_tps.msa_v2.tp16.dense_mlp_q1.interface import DenseMlpDecodeQ1Tp16Wrapper

__all__ = [
    "DenseMlpDecodeQ1Outputs",
    "DenseMlpDecodeQ1Tp16Wrapper",
]
