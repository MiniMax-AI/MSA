"""TP16 dense MLP decode layer (eight tokens per step, SM103)."""

from inference.high_tps.msa_v2.tp16.dense_mlp_q8.interface import DenseMlpDecodeOutputs
from inference.high_tps.msa_v2.tp16.dense_mlp_q8.interface import DenseMlpDecodeTp16Wrapper

__all__ = [
    "DenseMlpDecodeOutputs",
    "DenseMlpDecodeTp16Wrapper",
]
