"""TP8 attention with replicated K cache, DCP8 indexer and TP8 FFN/MoE."""

from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8.interface import BLOCK_TOKENS, WORLD_SIZE, local_blocks
from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8.interface import IaMoeStackDecodeTp8Wrapper


def attention_cache_rows(cache_capacity: int) -> int:
    """Rows of the replicated attention cache, padded to a 128-token boundary."""
    return local_blocks(cache_capacity) * WORLD_SIZE * BLOCK_TOKENS


class IaMoeStackAttentionTp8Wrapper(IaMoeStackDecodeTp8Wrapper):
    """Eight-rank Q8 layer stack with head-sharded attention and a replicated K cache.

    The plan/run/close API is the DCP8 stack's. Each layer's ``cache`` has shape
    ``[attention_cache_rows(capacity), 1, 256]`` on every rank. Index caches retain
    the DCP8 shapes and ownership. The key groups and arithmetic match the DCP8
    attention decomposition; Q and PV records stay on the head-owning rank.
    """

    _extension_name = "ia_moe_q8_tp8"
    _replicated_attention = True
