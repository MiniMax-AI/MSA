"""Fixed q=8 TP8 decode MoE for the TP8 attention layout (tokens replicated on all eight ranks).

The weights are those of mega_moe (MoeTp8Weights, shard_tp8_weights); the context, runner, plan and
kernel loader of this layout build the kernel source tree csrc/deprecated/moe_tp8_mega.
"""

from inference.high_tps.msa_v1.deprecated.moe_tp8.communication import MoeTp8Context, create_moe_tp8_context
from inference.high_tps.msa_v1.deprecated.moe_tp8.interface import MoeTp8Runner, create_moe_tp8_runner
from inference.high_tps.msa_v1.deprecated.moe_tp8.plan import MoeTp8Plan
from inference.high_tps.msa_v1.mega_moe.weights import MoeTp8Weights, shard_tp8_weights

__all__ = [
    "MoeTp8Context",
    "MoeTp8Plan",
    "MoeTp8Runner",
    "MoeTp8Weights",
    "create_moe_tp8_context",
    "create_moe_tp8_runner",
    "shard_tp8_weights",
]
