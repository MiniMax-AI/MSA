"""DSpark draft decode step on the 8 tensor-parallel ranks of one node of 8 SM103 GPUs."""

from inference.high_tps.msa_v2.tp8.dspark_draft_tp8.interface import (
    MIN_SM_COUNT,
    WORLD_SIZE,
    DSparkDraftDecodeTp8Wrapper,
    draft_plan_tensors,
)

__all__ = ["MIN_SM_COUNT", "WORLD_SIZE", "DSparkDraftDecodeTp8Wrapper", "draft_plan_tensors"]
