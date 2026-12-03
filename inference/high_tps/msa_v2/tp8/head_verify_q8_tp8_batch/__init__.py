"""Batched verify-step head (eight rows per request, 2 .. 64 requests per call) on the 8 ranks of one node of SM103 GPUs."""

from inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch.interface import (
    MAX_REQUESTS,
    MIN_REQUESTS,
    WORLD_SIZE,
    HeadVerifyDecodeOutputs,
    HeadVerifyDecodeTp8BatchWrapper,
    max_requests,
    vocab_shard,
)

__all__ = [
    "MAX_REQUESTS",
    "MIN_REQUESTS",
    "WORLD_SIZE",
    "HeadVerifyDecodeOutputs",
    "HeadVerifyDecodeTp8BatchWrapper",
    "max_requests",
    "vocab_shard",
]
