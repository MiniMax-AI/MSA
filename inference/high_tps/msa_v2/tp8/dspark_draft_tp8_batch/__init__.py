"""Batched DSpark draft decode step (2 .. 64 requests per step) on the 8 tensor-parallel ranks of one node of 8 SM103 GPUs."""

from inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch.interface import (
    CONTEXT_RING,
    MAX_REQUESTS,
    MIN_REQUESTS,
    WORLD_SIZE,
    DSparkDraftDecodeTp8BatchWrapper,
    context_ring,
    draft_plan_tensors,
    ffn_per_rank,
    max_requests,
    q_heads_per_rank,
    vocab_shard,
)

__all__ = ["CONTEXT_RING", "MAX_REQUESTS", "MIN_REQUESTS", "WORLD_SIZE", "DSparkDraftDecodeTp8BatchWrapper", "context_ring",
           "draft_plan_tensors", "ffn_per_rank", "max_requests", "q_heads_per_rank", "vocab_shard"]
