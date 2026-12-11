"""Non-mega MoE: the q=8 MoE TP8 behind Attention DP2 x TP4 on one eight-GPU NVLink node.

The same contract and arithmetic as the mega MoE (inference.high_tps.msa_v1.mega_moe), run as a
fixed chain of stage kernels per call linked with programmatic dependent launch: a route kernel
(input exchange between the data-parallel groups, router, top-4 selection, expert groups), the FC1
and FC2 kernels of the shared and routed experts, and a combine kernel (rank-ordered TP8 sum plus
residual). It serves calls of 1 and of 7 to 64 requests (at most 32 per data-parallel group);
select_kernel(n_0, n_1) names the kernel of a layout (one extension per kernel, csrc/moe/<kernel>).
The weights are the mega MoE's MoeTp8Weights.
"""

from inference.high_tps.msa_v1.mega_moe.weights import MoeTp8Weights, shard_tp8_weights
from inference.high_tps.msa_v1.moe.communication import (
    MoeDp2Tp8Context,
    create_moe_dp2tp8_context,
)
from inference.high_tps.msa_v1.moe.dispatch import (
    KERNELS,
    MAX_GROUP_REQUESTS,
    MAX_REQUESTS,
    select_kernel,
)
from inference.high_tps.msa_v1.moe.interface import MoeDp2Tp8Runner, create_moe_dp2tp8_runner
from inference.high_tps.msa_v1.moe.plan import MoeDp2Tp8Plan

__all__ = [
    "KERNELS",
    "MAX_GROUP_REQUESTS",
    "MAX_REQUESTS",
    "MoeDp2Tp8Context",
    "MoeDp2Tp8Plan",
    "MoeDp2Tp8Runner",
    "MoeTp8Weights",
    "create_moe_dp2tp8_context",
    "create_moe_dp2tp8_runner",
    "select_kernel",
    "shard_tp8_weights",
]
