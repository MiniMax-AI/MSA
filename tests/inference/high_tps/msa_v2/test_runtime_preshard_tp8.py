"""The 16-rank to 8-rank preshard conversion on small synthetic shards (CPU only).

The attention tensors of the 16-rank group's ranks 1..15 (9 / 8 heads each) reassemble into head order and cut into 16 heads
per rank; the index tensors of rank 0 cut into two index heads per rank; the expert, shared-expert and dense-FFN slices of
ranks ``2 r`` / ``2 r + 1`` merge into the 640-column slice of rank ``r`` with the gate rows of both before the up rows of
both; the lm_head shards concatenate; replicated tensors must agree. A toy directory round-trips through ``convert`` and the
8-rank preshard reader.
"""

from __future__ import annotations

import pytest
import torch

from inference.high_tps.msa_v2.runtime.preshard import (
    assemble_attention,
    convert,
    cut_attention,
    cut_index,
    heads_of_rank_tp16,
    heads_of_rank_tp8,
    merge_dense,
    merge_gate_up,
    merge_head,
    merge_routed,
    merge_shared,
)

HIDDEN = 64  # toy hidden size of the attention / shared-expert tensors (the readers do not check it)
MODEL_HIDDEN = 7168  # the dense-FFN pieces are expanded against the model's hidden size by the loader rule
HEAD_ROWS = 4  # toy wq rows per head
VALUE_COLS = 3  # toy wo columns per head
INDEX_ROWS = 2  # toy idx_wq rows per index head


def _full_attention() -> dict[str, torch.Tensor]:
    rows = 128 * HEAD_ROWS
    cols = 128 * VALUE_COLS
    return {"wq": torch.arange(rows, dtype=torch.int32)[:, None].expand(rows, HIDDEN).to(torch.uint8),
            "wq_scales": torch.arange(rows, dtype=torch.int32)[:, None].expand(rows, 2).to(torch.uint8),
            "wo": torch.arange(cols, dtype=torch.int32)[None, :].expand(HIDDEN, cols).to(torch.uint8),
            "wo_scales": torch.arange(128, dtype=torch.int32)[None, :].expand(HIDDEN, 128).to(torch.uint8),
            "wk": torch.full((HEAD_ROWS, HIDDEN), 7, dtype=torch.uint8), "wk_scales": torch.full((HEAD_ROWS, 2), 3, dtype=torch.uint8),
            "q_gamma": torch.ones(HEAD_ROWS, dtype=torch.bfloat16), "k_gamma": torch.full((HEAD_ROWS,), 2.0, dtype=torch.bfloat16)}


def _shards16(full: dict[str, torch.Tensor]) -> dict[int, dict[str, torch.Tensor]]:
    shards = {}
    for rank in range(1, 16):
        heads = heads_of_rank_tp16(rank)
        shards[rank] = {"wq": full["wq"][heads.start * HEAD_ROWS:heads.stop * HEAD_ROWS],
                        "wq_scales": full["wq_scales"][heads.start * HEAD_ROWS:heads.stop * HEAD_ROWS],
                        "wo": full["wo"][:, heads.start * VALUE_COLS:heads.stop * VALUE_COLS],
                        "wo_scales": full["wo_scales"][:, heads.start:heads.stop],
                        "wk": full["wk"], "wk_scales": full["wk_scales"], "q_gamma": full["q_gamma"], "k_gamma": full["k_gamma"]}
    return shards


def test_head_ranges() -> None:
    covered = [h for rank in range(1, 16) for h in heads_of_rank_tp16(rank)]
    assert covered == list(range(128))
    assert [len(heads_of_rank_tp16(r)) for r in range(1, 16)] == [9] * 8 + [8] * 7
    assert [h for rank in range(8) for h in heads_of_rank_tp8(rank)] == list(range(128))
    with pytest.raises(ValueError):
        heads_of_rank_tp16(0)
    with pytest.raises(ValueError):
        heads_of_rank_tp8(8)


def test_attention_reassembly_and_cut() -> None:
    full = _full_attention()
    assembled = assemble_attention(_shards16(full))
    for name, tensor in full.items():
        assert torch.equal(assembled[name], tensor), name
    for rank in range(8):
        cut = cut_attention(assembled, rank)
        heads = heads_of_rank_tp8(rank)
        assert torch.equal(cut["wq"], full["wq"][heads.start * HEAD_ROWS:heads.stop * HEAD_ROWS])
        assert torch.equal(cut["wq_scales"], full["wq_scales"][heads.start * HEAD_ROWS:heads.stop * HEAD_ROWS])
        assert torch.equal(cut["wo"], full["wo"][:, heads.start * VALUE_COLS:heads.stop * VALUE_COLS])
        assert torch.equal(cut["wo_scales"], full["wo_scales"][:, heads.start:heads.stop])
        assert torch.equal(cut["wk"], full["wk"]) and torch.equal(cut["k_gamma"], full["k_gamma"])
        assert cut["wq"].shape[0] == 16 * HEAD_ROWS and cut["wo"].shape[1] == 16 * VALUE_COLS
    broken = _shards16(full)
    broken[5]["wk"] = broken[5]["wk"] + 1
    with pytest.raises(ValueError):
        assemble_attention(broken)


def test_index_cut() -> None:
    rows = 16 * INDEX_ROWS
    rank0 = {"idx_wq": torch.arange(rows, dtype=torch.int32)[:, None].expand(rows, HIDDEN).to(torch.uint8),
             "idx_wq_scales": torch.arange(rows, dtype=torch.int32)[:, None].expand(rows, 2).to(torch.uint8),
             "idx_wk": torch.ones(INDEX_ROWS, HIDDEN, dtype=torch.uint8), "idx_wk_scales": torch.ones(INDEX_ROWS, 2, dtype=torch.uint8),
             "idx_q_gamma": torch.ones(4, dtype=torch.bfloat16), "idx_k_gamma": torch.ones(4, dtype=torch.bfloat16),
             "idx_compress_query": torch.ones(4, dtype=torch.bfloat16)}
    for rank in range(8):
        cut = cut_index(rank0, rank)
        assert torch.equal(cut["idx_wq"], rank0["idx_wq"][2 * rank * INDEX_ROWS:(2 * rank + 2) * INDEX_ROWS])
        assert torch.equal(cut["idx_wq_scales"], rank0["idx_wq_scales"][2 * rank * INDEX_ROWS:(2 * rank + 2) * INDEX_ROWS])
        assert cut["idx_wk"] is rank0["idx_wk"] and cut["idx_compress_query"] is rank0["idx_compress_query"]


def _slice(seed: int, experts: int, f: int, k: int, h: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    t = lambda *shape: torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)  # noqa: E731
    return {"gate_up": t(experts, 2 * f, k), "gate_up_scales": t(experts, 2 * f, k // 2), "down": t(experts, h, f // 2),
            "down_scales": t(experts, h, f // 4), "gate_up_global": torch.ones(experts), "down_global": torch.full((experts,), 2.0)}


def test_merge_gate_up_and_routed() -> None:
    a, b = _slice(1, 3, 4, 6, 5), _slice(2, 3, 4, 6, 5)
    merged = merge_routed(a, b)
    gu = merged["gate_up"]
    assert tuple(gu.shape) == (3, 16, 6)
    assert torch.equal(gu[:, 0:4], a["gate_up"][:, 0:4]) and torch.equal(gu[:, 4:8], b["gate_up"][:, 0:4])
    assert torch.equal(gu[:, 8:12], a["gate_up"][:, 4:8]) and torch.equal(gu[:, 12:16], b["gate_up"][:, 4:8])
    assert torch.equal(merged["down"], torch.cat([a["down"], b["down"]], dim=2))
    assert torch.equal(merged["down_scales"], torch.cat([a["down_scales"], b["down_scales"]], dim=2))
    assert torch.equal(merged["gate_up_global"], a["gate_up_global"]) and torch.equal(merged["down_global"], a["down_global"])
    with pytest.raises(ValueError):
        merge_routed(a, {**b, "down_global": b["down_global"] + 1})
    scales = torch.tensor([1.0, 3.5, 16.0])
    with pytest.raises(ValueError, match="down_input_global differs"):
        merge_routed({**a, "down_input_global": scales}, {**b, "down_input_global": scales.flip(0)})
    with pytest.raises(ValueError):
        merge_gate_up(torch.zeros(3, 5), torch.zeros(3, 5), 1)


def test_merge_shared_dense_head() -> None:
    gen = torch.Generator().manual_seed(9)
    t = lambda *shape: torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)  # noqa: E731
    common = {"norm_weight": torch.ones(HIDDEN, dtype=torch.bfloat16), "router": torch.ones(4, HIDDEN, dtype=torch.bfloat16),
              "bias": torch.zeros(4)}
    a = {**common, "sh_gate_up": t(8, HIDDEN), "sh_gate_up_scales": t(8, 2), "sh_down": t(HIDDEN, 4), "sh_down_scales": t(HIDDEN, 1)}
    b = {**common, "sh_gate_up": t(8, HIDDEN), "sh_gate_up_scales": t(8, 2), "sh_down": t(HIDDEN, 4), "sh_down_scales": t(HIDDEN, 1)}
    merged = merge_shared(a, b)
    assert torch.equal(merged["sh_gate_up"], torch.cat([a["sh_gate_up"][:4], b["sh_gate_up"][:4], a["sh_gate_up"][4:], b["sh_gate_up"][4:]]))
    assert torch.equal(merged["sh_down"], torch.cat([a["sh_down"], b["sh_down"]], dim=1)) and torch.equal(merged["router"], common["router"])
    with pytest.raises(ValueError):
        merge_shared(a, {**b, "bias": torch.ones(4)})
    da = {"norm_weight": common["norm_weight"], "gate_up": t(2, 8, HIDDEN), "gate_up_scales": t(2, 8, 2), "down": t(2, HIDDEN, 4),
          "down_scales": t(2, HIDDEN, 1)}
    db = {"norm_weight": common["norm_weight"], "gate_up": t(2, 8, HIDDEN), "gate_up_scales": t(2, 8, 2), "down": t(2, HIDDEN, 4),
          "down_scales": t(2, HIDDEN, 1)}
    dense = merge_dense(da, db)
    assert tuple(dense["gate_up"].shape) == (2, 16, HIDDEN) and torch.equal(dense["gate_up"][:, 4:8], db["gate_up"][:, :4])
    assert torch.equal(dense["down"], torch.cat([da["down"], db["down"]], dim=2))
    ha = {"lm_head_shard": torch.randn(6, HIDDEN, generator=gen).to(torch.bfloat16), "norm_gamma": common["norm_weight"]}
    hb = {"lm_head_shard": torch.randn(6, HIDDEN, generator=gen).to(torch.bfloat16), "norm_gamma": common["norm_weight"]}
    head = merge_head(ha, hb)
    assert torch.equal(head["lm_head_shard"], torch.cat([ha["lm_head_shard"], hb["lm_head_shard"]])) and head["lm_head_shard"].shape[0] == 12


def test_convert_directory(tmp_path) -> None:
    _check_convert_directory(tmp_path, scale_ranks=())


def test_convert_directory_fc2_input_scale(tmp_path) -> None:
    _check_convert_directory(tmp_path, scale_ranks=(5, 15))


def _check_convert_directory(tmp_path, scale_ranks: tuple[int, ...]) -> None:
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from inference.high_tps.msa_v2.runtime.config import ModelConfig
    from inference.high_tps.msa_v2.runtime.mtp_step import verify_stack
    from inference.high_tps.msa_v2.runtime.weights import PreshardedWeights, StackLayerArgs

    src, dst = tmp_path / "tp16", tmp_path / "tp8"
    full = _full_attention()
    shards = _shards16(full)
    gen = torch.Generator().manual_seed(11)
    t = lambda *shape: torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)  # noqa: E731
    rows = 16 * INDEX_ROWS
    index = {"idx_wq": t(rows, HIDDEN), "idx_wq_scales": t(rows, 2), "idx_wk": t(INDEX_ROWS, HIDDEN), "idx_wk_scales": t(INDEX_ROWS, 2),
             "idx_q_gamma": torch.ones(4, dtype=torch.bfloat16), "idx_k_gamma": torch.ones(4, dtype=torch.bfloat16),
             "idx_compress_query": torch.ones(4, dtype=torch.bfloat16)}
    gamma = torch.randn(HIDDEN, generator=gen).to(torch.bfloat16)
    common = {"norm_weight": gamma.clone(), "router": torch.ones(3, HIDDEN, dtype=torch.bfloat16), "bias": torch.zeros(3)}
    routed16, shared16, dense16, head16 = {}, {}, {}, {}
    fc2_scales = torch.tensor([1.0, 3.5, 16.0])
    for rank in range(16):
        ia = {"input_gamma": gamma, **(index if rank == 0 else shards[rank])}
        routed16[rank] = _slice(100 + rank, 3, 4, 6, HIDDEN)
        if rank in scale_ranks:
            routed16[rank]["down_input_global"] = fc2_scales
        shared16[rank] = {**common, "sh_gate_up": t(8, HIDDEN), "sh_gate_up_scales": t(8, 2), "sh_down": t(HIDDEN, 4), "sh_down_scales": t(HIDDEN, 1)}
        dense16[rank] = {"norm_weight": torch.ones(MODEL_HIDDEN, dtype=torch.bfloat16), "gate_up": t(2, 64, MODEL_HIDDEN),
                         "gate_up_scales": t(2, 64, MODEL_HIDDEN // 32), "down": t(2, MODEL_HIDDEN, 32), "down_scales": t(2, MODEL_HIDDEN, 1)}
        head16[rank] = {"lm_head_shard": torch.randn(6, HIDDEN, generator=gen).to(torch.bfloat16), "norm_gamma": gamma.clone()}
        for layer in (0, 1):
            (src / f"layer{layer:02d}").mkdir(parents=True, exist_ok=True)
        save_file({"ia." + k: v.contiguous() for k, v in ia.items()}, str(src / "layer00" / f"rank{rank:02d}.safetensors"))
        save_file(dense16[rank], str(src / "layer00" / f"dmoe_rank{rank:02d}.safetensors"))
        save_file({**{"ia." + k: v.contiguous() for k, v in ia.items()}, **{"moe." + k: v for k, v in shared16[rank].items()}},
                  str(src / "layer01" / f"rank{rank:02d}.safetensors"))
        save_file({"moe." + k: v for k, v in routed16[rank].items()}, str(src / "layer01" / f"nvmoe_rank{rank:02d}.safetensors"))
        (src / "head").mkdir(exist_ok=True)
        save_file(head16[rank], str(src / "head" / f"rank{rank:02d}.safetensors"))
    save_file({"embed_table": torch.randn(5, HIDDEN, generator=gen).to(torch.bfloat16)}, str(src / "common.safetensors"))

    convert(src, dst, num_layers=2, dense_ffn_layers=(0,))
    model = ModelConfig(num_layers=2, dense_ffn_layers=(0,), lookahead_distance=0, lookahead_start=0)
    _, tp7_names = verify_stack(8, "tp7_index1")
    for rank in range(8):
        w = PreshardedWeights(dst, rank, torch.device("cpu"), model, world_size=8)
        ia = w.ia(1)
        heads = heads_of_rank_tp8(rank)
        assert torch.equal(ia["wq"], full["wq"][heads.start * HEAD_ROWS:heads.stop * HEAD_ROWS])
        assert torch.equal(ia["wo"], full["wo"][:, heads.start * VALUE_COLS:heads.stop * VALUE_COLS])
        assert torch.equal(ia["idx_wq"], index["idx_wq"][2 * rank * INDEX_ROWS:(2 * rank + 2) * INDEX_ROWS])
        assert torch.equal(ia["idx_wk"], index["idx_wk"]) and torch.equal(ia["input_gamma"], gamma)
        moe1 = w.moe(1)
        tp7_layers = StackLayerArgs(w, model, tp7_names)
        if scale_ranks:
            assert torch.equal(moe1["down_input_global"], fc2_scales)
            assert torch.equal(tp7_layers[1]["down_input_global"], fc2_scales)
        else:
            assert "down_input_global" not in moe1
            with pytest.raises(ValueError, match=r"layer 1: TP7 NVFP4 .*moe\.down_input_global"):
                tp7_layers[1]
        a, b = routed16[2 * rank], routed16[2 * rank + 1]
        assert torch.equal(moe1["gate_up_fp4"], merge_routed(a, b)["gate_up"]) and torch.equal(moe1["down_fp4"], torch.cat([a["down"], b["down"]], dim=2))
        assert torch.equal(moe1["sh_down"], torch.cat([shared16[2 * rank]["sh_down"], shared16[2 * rank + 1]["sh_down"]], dim=1))
        head = w.head()
        assert torch.equal(head["lm_head_shard"], torch.cat([head16[2 * rank]["lm_head_shard"], head16[2 * rank + 1]["lm_head_shard"]]))
        assert w.embed_table().shape == (5, HIDDEN)
    # the dense layer's pieces, read back through the loader rule (the compact form of the 8-rank stack: four expert slots),
    # hold the merged 64-column slice (toy F = 32 per 16-rank shard)
    moe0 = PreshardedWeights(dst, 2, torch.device("cpu"), model, world_size=8).moe(0)
    assert tuple(moe0["gate_up"].shape) == (4, 128, MODEL_HIDDEN)
    assert torch.equal(moe0["gate_up"][:2], merge_dense(dense16[4], dense16[5])["gate_up"])
    assert tuple(moe0["down"].shape) == (4, MODEL_HIDDEN, 64) and torch.equal(moe0["down"][:2], torch.cat([dense16[4]["down"], dense16[5]["down"]], dim=2))
