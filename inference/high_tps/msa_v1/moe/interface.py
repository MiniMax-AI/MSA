"""Non-mega MoE runner: one layer's rank-local TP8 weights, plans for every supported DP2 request layout."""

from inference.high_tps.msa_v1.common import moe_runtime
from inference.high_tps.msa_v1.mega_moe.weights import MoeTp8Weights
from inference.high_tps.msa_v1.moe._build import FAMILY
from inference.high_tps.msa_v1.moe.communication import MoeDp2Tp8Context
from inference.high_tps.msa_v1.moe.plan import MoeDp2Tp8Plan


class MoeDp2Tp8Runner(moe_runtime.Dp2Tp8Runner):
    """Own one layer's immutable rank-local TP8 weights, shared by the plans of every request layout."""

    family = FAMILY
    weights_type = MoeTp8Weights
    context_type = MoeDp2Tp8Context
    plan_type = MoeDp2Tp8Plan


def create_moe_dp2tp8_runner(*, weights, tp_context, routed_scaling_factor=2.0):
    """Bind one layer's rank-local TP8 weights; their FC2 alpha excludes routed_scaling_factor."""
    return MoeDp2Tp8Runner(
        weights=weights, tp_context=tp_context, routed_scaling_factor=routed_scaling_factor
    )
