"""Bound inputs of one request layout of the non-mega MoE."""

from inference.high_tps.msa_v1.common import moe_runtime


class MoeDp2Tp8Plan(moe_runtime.Dp2Tp8Plan):
    """Sequential plan with stable input and output addresses.

    Warm up collectively before graph capture and keep the plan, its runner and its context alive
    until every graph using it is destroyed. `output` is this group's [8 n_g, 6144] rows of the
    context's shared output, overwritten by the next call of any plan of the context.
    """
