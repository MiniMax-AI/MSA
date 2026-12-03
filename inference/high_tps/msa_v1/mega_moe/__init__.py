"""Mega MoE: the q=8 MoE TP8 behind Attention DP2 x TP4 on one eight-GPU NVLink node, 1 to 64 requests per call.

Data-parallel group g (ranks 4g..4g+3) holds n_g requests of eight tokens and binds hidden, residual
and output [8 n_g, 6144], identical on its four ranks. One cooperative kernel per call moves each
group's rows to the other group, routes every token (FP32 router, sigmoid, top-4 by sigmoid +
correction bias), runs the MXFP8 shared expert and the NVFP4 routed experts of this rank's
384-channel intermediate slice with FP32 accumulation, and returns each token's rank-ordered FP32
TP8 sum of BF16 partials, rounded once, plus the residual, rounded once, to its own group.
select_kernel(n_0, n_1) names the kernel of a layout (one extension per kernel,
csrc/mega_moe/<kernel>). Optionally (locality_domains=True with weights from place_routed_weights),
calls of 17 to 64 requests run the locality-domain variant on devices of two locality domains.
"""

from inference.high_tps.msa_v1.mega_moe.communication import (
    MoeDp2Tp8Context,
    create_moe_dp2tp8_context,
)
from inference.high_tps.msa_v1.mega_moe.dispatch import (
    KERNELS,
    LOCALITY_VARIANTS,
    MAX_GROUP_REQUESTS,
    MAX_REQUESTS,
    select_kernel,
)
from inference.high_tps.msa_v1.mega_moe.interface import MoeDp2Tp8Runner, create_moe_dp2tp8_runner
from inference.high_tps.msa_v1.mega_moe.locality import (
    locality_domains_supported,
    place_routed_weights,
)
from inference.high_tps.msa_v1.mega_moe.plan import MoeDp2Tp8Plan
from inference.high_tps.msa_v1.mega_moe.weights import MoeTp8Weights, shard_tp8_weights

__all__ = [
    "KERNELS",
    "LOCALITY_VARIANTS",
    "MAX_GROUP_REQUESTS",
    "MAX_REQUESTS",
    "MoeDp2Tp8Context",
    "MoeDp2Tp8Plan",
    "MoeDp2Tp8Runner",
    "MoeTp8Weights",
    "create_moe_dp2tp8_context",
    "create_moe_dp2tp8_runner",
    "locality_domains_supported",
    "place_routed_weights",
    "select_kernel",
    "shard_tp8_weights",
]
