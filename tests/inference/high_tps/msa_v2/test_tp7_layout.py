"""Role ownership of the single-request seven-plus-one backend."""
import torch

from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import heads_of_rank, head_base_of_rank
from inference.high_tps.msa_v2.runtime.config import EngineConfig
from inference.high_tps.msa_v2.runtime.state import allocate_layer_caches
from inference.high_tps.msa_v2.runtime.mtp_step import verify_stack
from inference.high_tps.msa_v2 import _build


def test_head_ownership_is_disjoint_and_complete():
    assert [heads_of_rank(r) for r in range(8)] == [0, 19, 19, 18, 18, 18, 18, 18]
    heads = [h for r in range(1, 8)
             for h in range(head_base_of_rank(r), head_base_of_rank(r) + heads_of_rank(r))]
    assert heads == list(range(128))


def test_rank0_has_only_index_cache():
    cfg = EngineConfig(world_size=8, attention_parallel="tp7_index1", max_context=1024)
    cache = allocate_layer_caches(cfg, 0, torch.device("cpu"))
    assert cache.cache is None
    assert cache.idx_cache.shape == (65, 4, 64)
    assert cache.idx_cache_scales.shape == (65, 4, 8)
    assert cache.idx_tail.shape == (32, 128)
    for rank in range(1, 8):
        cache = allocate_layer_caches(cfg, rank, torch.device("cpu"))
        assert cache.cache.shape == (1152, 1, 256)
        assert cache.idx_cache is cache.idx_cache_scales is cache.idx_tail is None


def test_tp7_dispatch_and_sources_are_independent():
    wrapper, _ = verify_stack(8, "tp7_index1")
    assert wrapper._extension_name == "ia_moe_q8_tp7"
    assert _build._module_spec("ia_moe_q8_tp7").csrc == "tp8/ia_moe_q8_tp7"
    assert _build._module_spec("ia_moe_q8_tp8").csrc == "tp8/ia_moe_q8_tp8"
    assert _build._module_spec("ia_moe_q8_dcp8").csrc == "tp8/ia_moe_q8_dcp8"


def test_lookahead_schedule_computes_each_layer_once():
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7.interface import _index_schedule
    for looks in [(0,), (0,0), (0,0,1,1,1,1), (0,1,0,1,0,1), (1,1,1,1)]:
        for distance in (0,1,2,3):
            for overlap in (False,True):
                schedule = _index_schedule(looks,distance,overlap)
                indices, owners = [], []
                for owner, calls in enumerate(schedule):
                    for index, flags in calls:
                        if flags & 1: indices.append(index)
                        if flags & 2: owners.append(owner)
                    assert owner in indices
                assert indices == list(range(len(looks)))
                assert owners == list(range(len(looks)))
    assert _index_schedule((0,0,1,1),2) == (((0,3),),((1,1),(2,3)),((3,3),),((3,2),))
