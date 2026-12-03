"""Mega dense MLP: the q=8 dense-layer MLP (MiniMax-M3.1 layers 0-2, SwiGLU-OAI, intermediate 12288, MXFP8) TP8
behind attention DP2 x TP4 on one eight-GPU NVLink node. Data-parallel group g (ranks 4g..4g+3) holds n_g requests
of eight tokens and binds hidden (the post-attention norm), residual and output [8 n_g, 6144], identical on its
four ranks. One cooperative kernel per call moves each group's MXFP8 rows to the other group; every rank computes
its 1536-channel slice for all call tokens (FP32 accumulation, SwiGLU-OAI and MXFP8 requantization of the
activation) and each token's rank-ordered FP32 TP8 sum of BF16 partials, rounded once, plus the residual,
rounded once, returns to its own group.
"""

from inference.high_tps.msa_v1.mega_dense_mlp.dispatch import KERNELS, MAX_GROUP_REQUESTS, select_kernel
from inference.high_tps.msa_v1.mega_dense_mlp.interface import (
    DenseMlpDp2Tp8Context,
    DenseMlpDp2Tp8Plan,
    DenseMlpDp2Tp8Runner,
    create_dense_mlp_dp2tp8_context,
    create_dense_mlp_dp2tp8_runner,
)
from inference.high_tps.msa_v1.mega_dense_mlp.weights import (
    TP8_INTERMEDIATE,
    DenseMlpTp8Weights,
    shard_tp8_dense_weights,
)

__all__ = [
    "KERNELS",
    "MAX_GROUP_REQUESTS",
    "TP8_INTERMEDIATE",
    "DenseMlpDp2Tp8Context",
    "DenseMlpDp2Tp8Plan",
    "DenseMlpDp2Tp8Runner",
    "DenseMlpTp8Weights",
    "create_dense_mlp_dp2tp8_context",
    "create_dense_mlp_dp2tp8_runner",
    "select_kernel",
    "shard_tp8_dense_weights",
]
