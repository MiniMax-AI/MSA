"""MiniMax-M3.1 DSpark draft backbone (five dense layers) on one TP4 NVLink node."""

from inference.high_tps.msa_v1.mega_draft.backbone import (
    DraftBackboneInputs,
    DraftBackbonePlan,
    DraftBackboneWeights,
    DraftLayerWeights,
    DraftTpContext,
    create_draft_tp_context,
)

__all__ = [
    "DraftBackboneInputs",
    "DraftBackbonePlan",
    "DraftBackboneWeights",
    "DraftLayerWeights",
    "DraftTpContext",
    "create_draft_tp_context",
]
