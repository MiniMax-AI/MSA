"""Multi-request TP7 layer stack (2 .. 64 requests per call) on the 8 ranks of one node of SM103 GPUs."""

from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch.interface import (
    IA_PLAN_TENSORS,
    MOE_ALL_PLAN_TENSORS,
    MOE_NVFP4_PLAN_TENSORS,
    MOE_PLAN_TENSORS,
    SEGMENTS,
    BatchRequests,
    IaMoeStackOutputs,
    IaMoeStackTp7BatchWrapper,
    allocate_paged_caches,
    index_key_capacity_for,
    pool_shapes,
    segment_of,
    table_pitch,
)

__all__ = ["IA_PLAN_TENSORS", "MOE_ALL_PLAN_TENSORS", "MOE_NVFP4_PLAN_TENSORS", "MOE_PLAN_TENSORS", "SEGMENTS",
           "BatchRequests", "IaMoeStackOutputs", "IaMoeStackTp7BatchWrapper", "allocate_paged_caches",
           "index_key_capacity_for", "pool_shapes", "segment_of", "table_pitch"]
