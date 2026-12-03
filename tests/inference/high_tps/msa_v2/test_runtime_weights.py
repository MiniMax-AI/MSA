"""Host-side pieces of the decode runtime: the prefill schedules, the dense-FFN-as-MoE rule, the preshard reader (the
sparse layers' NVFP4 routed-expert shards, the dense-FFN files and the rejection of a ``moe.*`` file lacking a key), the
draft configuration and checkpoint reader, the runtime configuration defaults and validation, and the rotary tables (CPU
only)."""

from __future__ import annotations

import json

import pytest
import torch

from inference.high_tps.msa_v2.runtime.config import DraftConfig, EngineConfig, GenerationConfig, ModelConfig
from inference.high_tps.msa_v2.runtime.prefill import mtp_prefill_schedule, plain_prefill_emit_modes
from inference.high_tps.msa_v2.runtime.rope import plain_rope_table, yarn_rope_table
from inference.high_tps.msa_v2.runtime.weights import EXPERTS, F_SLICE, DraftCheckpoint, PreshardedWeights, dense_ffn_as_moe

HIDDEN = 7168
# The ``moe.*`` keys of ``layerLL/rankRR.safetensors`` a sparse layer serves, and the keys of
# ``layerLL/nvmoe_rankRR.safetensors`` with the plan names they are served under.
MOE_COMMON = ("norm_weight", "router", "bias", "sh_gate_up", "sh_gate_up_scales", "sh_down", "sh_down_scales")
NVMOE_SERVED = {"gate_up": "gate_up_fp4", "gate_up_scales": "gate_up_fp4_scales", "down": "down_fp4",
                "down_scales": "down_fp4_scales", "gate_up_global": "gate_up_global", "down_global": "down_global"}


@pytest.mark.parametrize("length", [1, 2, 7, 8, 9, 16, 17, 23, 64, 171])
def test_mtp_prefill_schedule(length: int) -> None:
    prompt = [1000 + i for i in range(length)]
    words = mtp_prefill_schedule(prompt)
    full = (length - 1) // 8
    k = length - 8 * full
    assert len(words) == full + 1
    covered = []
    for c, w in enumerate(words[:-1]):
        assert (w.chunk, w.graph, w.accept_override, w.teacher_rows, w.emit_mode) == (c, "chunk", 8, 8, 0)
        assert list(w.tokens) == prompt[8 * c:8 * c + 8]
        assert list(w.next_tokens) == prompt[8 * c + 1:8 * c + 9]
        covered += list(w.tokens)
    last = words[-1]
    assert (last.chunk, last.graph, last.accept_override, last.teacher_rows, last.emit_mode) == (full, "step", k, k - 1, 1)
    assert list(last.tokens[:k]) == prompt[8 * full:]
    assert all(t == 0 for t in last.tokens[k:])
    assert list(last.next_tokens[:k - 1]) == prompt[8 * full + 1:]
    assert all(t == 0 for t in last.next_tokens[k - 1:])
    covered += list(last.tokens[:k])
    assert covered == prompt


@pytest.mark.parametrize("length", [1, 2, 9, 40])
def test_plain_prefill_emit_modes(length: int) -> None:
    modes = plain_prefill_emit_modes(length)
    assert len(modes) == length
    assert modes[-1] == 2
    assert all(m == 0 for m in modes[:-1])


def test_prefill_rejects_empty_prompt() -> None:
    with pytest.raises(ValueError):
        mtp_prefill_schedule([])
    with pytest.raises(ValueError):
        plain_prefill_emit_modes(0)


@pytest.mark.parametrize("pieces", [1, 2, 4])
def test_dense_ffn_as_moe(pieces: int) -> None:
    gen = torch.Generator().manual_seed(pieces)
    rnd = lambda *shape: torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)  # noqa: E731
    src = {"norm_weight": torch.randn(HIDDEN, generator=gen).to(torch.bfloat16),
           "gate_up": rnd(pieces, 2 * F_SLICE, HIDDEN), "gate_up_scales": rnd(pieces, 2 * F_SLICE, HIDDEN // 32),
           "down": rnd(pieces, HIDDEN, F_SLICE), "down_scales": rnd(pieces, HIDDEN, F_SLICE // 32)}
    moe = dense_ffn_as_moe(src, HIDDEN, torch.device("cpu"))
    assert torch.equal(moe["norm_weight"], src["norm_weight"])
    assert moe["router"].shape == (EXPERTS, HIDDEN) and not moe["router"].any()
    assert moe["bias"].dtype == torch.float32
    assert torch.equal(moe["bias"][:pieces], torch.ones(pieces)) and not moe["bias"][pieces:].any()
    for name in ("gate_up", "gate_up_scales", "down", "down_scales"):
        assert moe[name].shape[0] == EXPERTS
        assert torch.equal(moe[name][:pieces], src[name]), name
        assert not moe[name][pieces:].any(), name
    for name in ("sh_gate_up", "sh_gate_up_scales", "sh_down", "sh_down_scales"):
        assert not moe[name].any(), name
    assert moe["sh_gate_up"].shape == (2 * F_SLICE, HIDDEN) and moe["sh_down"].shape == (HIDDEN, F_SLICE)


def _write_preshard(root, rank: int) -> dict:
    """A toy preshard of one dense-FFN layer (0) and one sparse layer (1) for ``rank`` (toy shapes: the reader does not check
    them). The sparse layer's ``rankRR`` file also carries a ``moe.gate_up`` that the reader must leave unserved."""

    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(100 + rank)
    t = lambda *shape: torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)  # noqa: E731
    bf = lambda *shape: torch.randn(*shape, generator=gen).to(torch.bfloat16)  # noqa: E731
    sparse = {"ia.input_gamma": bf(HIDDEN), "ia.idx_compress_query": torch.ones(128), "ia.wq": t(16, 32),
              "moe.norm_weight": bf(HIDDEN), "moe.router": bf(4, 8), "moe.bias": torch.randn(4, generator=gen),
              "moe.sh_gate_up": t(4, 8), "moe.sh_gate_up_scales": t(4, 2), "moe.sh_down": t(8, 4), "moe.sh_down_scales": t(8, 1),
              "moe.gate_up": t(2, 4, 8)}
    nvmoe = {"moe.gate_up": t(3, 4, 4), "moe.gate_up_scales": t(3, 4, 1), "moe.down": t(3, 8, 2), "moe.down_scales": t(3, 8, 1),
             "moe.gate_up_global": torch.rand(3, generator=gen) + 1.0, "moe.down_global": torch.rand(3, generator=gen) + 1.0}
    dense = {"ia.input_gamma": bf(HIDDEN), "ia.wq": t(16, 32)}
    dmoe = {"norm_weight": bf(HIDDEN), "gate_up": t(4, 2 * F_SLICE, HIDDEN), "gate_up_scales": t(4, 2 * F_SLICE, HIDDEN // 32),
            "down": t(4, HIDDEN, F_SLICE), "down_scales": t(4, HIDDEN, F_SLICE // 32)}
    head = {"lm_head_shard": bf(16, HIDDEN), "norm_gamma": bf(HIDDEN)}
    for layer, files in ((0, {"rank": dense, "dmoe_rank": dmoe}), (1, {"rank": sparse, "nvmoe_rank": nvmoe})):
        (root / f"layer{layer:02d}").mkdir(exist_ok=True)
        for stem, tensors in files.items():
            save_file(tensors, str(root / f"layer{layer:02d}" / f"{stem}{rank:02d}.safetensors"))
    (root / "head").mkdir(exist_ok=True)
    save_file(head, str(root / "head" / f"rank{rank:02d}.safetensors"))
    embed = bf(32, HIDDEN)
    save_file({"embed_table": embed, "norm_gamma": head["norm_gamma"]}, str(root / "common.safetensors"))
    return {"sparse": sparse, "nvmoe": nvmoe, "dense": dense, "dmoe": dmoe, "head": head, "embed": embed}


@pytest.mark.parametrize("rank", [0, 5])
def test_preshard_reader(tmp_path, rank: int) -> None:
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    src = _write_preshard(tmp_path, rank)
    w = PreshardedWeights(tmp_path, rank, torch.device("cpu"), ModelConfig(num_layers=2, dense_ffn_layers=(0,), lookahead_distance=0,
                                                                           lookahead_start=0))
    ia1 = w.ia(1)
    assert torch.equal(ia1["input_gamma"], src["sparse"]["ia.input_gamma"]) and torch.equal(ia1["wq"], src["sparse"]["ia.wq"])
    assert ("idx_compress_query" in ia1) == (rank == 0)
    moe1 = w.moe(1)
    # exactly the served names: the MXFP8 routed tensor left in rankRR is not served
    assert sorted(moe1) == sorted(MOE_COMMON + tuple(NVMOE_SERVED.values()) + ("down_input_global",))
    assert torch.equal(moe1["down_input_global"], torch.full((EXPERTS,), 16.0, dtype=torch.float32))
    for name in MOE_COMMON:
        assert torch.equal(moe1[name], src["sparse"]["moe." + name]), name
    for key, name in NVMOE_SERVED.items():
        assert torch.equal(moe1[name], src["nvmoe"]["moe." + key]) and moe1[name].dtype == src["nvmoe"]["moe." + key].dtype, name
    moe0 = w.moe(0)
    assert torch.equal(moe0["gate_up"][:4], src["dmoe"]["gate_up"]) and not moe0["gate_up"][4:].any()
    assert torch.equal(moe0["norm_weight"], src["dmoe"]["norm_weight"])
    head = w.head()
    assert torch.equal(head["lm_head_shard"], src["head"]["lm_head_shard"]) and torch.equal(head["norm_gamma"], src["head"]["norm_gamma"])
    assert torch.equal(w.embed_table(), src["embed"])
    with pytest.raises(ValueError):
        w.draft_config()
    with pytest.raises(ValueError):
        w.draft()
    # other moe.* keys of nvmoe_rankRR are not read either; a listed moe.* key missing from either file is reported with the file
    nv_path = tmp_path / "layer01" / f"nvmoe_rank{rank:02d}.safetensors"
    save_file({**src["nvmoe"], "moe.norm_weight": torch.ones(HIDDEN, dtype=torch.bfloat16)}, str(nv_path))
    extra = w.moe(1)
    assert sorted(extra) == sorted(moe1) and torch.equal(extra["norm_weight"], src["sparse"]["moe.norm_weight"])
    save_file({k: v for k, v in src["nvmoe"].items() if k != "moe.down_global"}, str(nv_path))
    with pytest.raises(ValueError, match=r"nvmoe_rank\d\d\.safetensors lacks moe\.down_global"):
        w.moe(1)
    save_file({k: v for k, v in src["sparse"].items() if k != "moe.bias"}, str(tmp_path / "layer01" / f"rank{rank:02d}.safetensors"))
    with pytest.raises(ValueError, match=r"/rank\d\d\.safetensors lacks moe\.bias"):
        w.moe(1)


def test_preshard_reader_index_rank(tmp_path) -> None:
    """With ``index_rank`` the layer files are those of the logical rank and the head shard is the process's own."""

    pytest.importorskip("safetensors")
    model = ModelConfig(num_layers=2, dense_ffn_layers=(0,), lookahead_distance=0, lookahead_start=0)
    logical = _write_preshard(tmp_path, 0)
    head_dir = tmp_path / "head"
    (tmp_path / "own").mkdir()
    own = _write_preshard(tmp_path / "own", 5)["head"]
    (head_dir / "rank05.safetensors").write_bytes((tmp_path / "own" / "head" / "rank05.safetensors").read_bytes())
    w = PreshardedWeights(tmp_path, 5, torch.device("cpu"), model, index_rank=5)
    ia1 = w.ia(1)
    assert torch.equal(ia1["wq"], logical["sparse"]["ia.wq"]) and "idx_compress_query" in ia1
    assert torch.equal(w.moe(1)["router"], logical["sparse"]["moe.router"])
    assert torch.equal(w.head()["lm_head_shard"], own["lm_head_shard"])
    with pytest.raises(ValueError, match="index_rank"):
        PreshardedWeights(tmp_path, 0, torch.device("cpu"), model, world_size=8, index_rank=1)


def test_draft_config(tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"dspark_noise_token_id": 200058, "dspark_target_layer_ids": [4, 19, 35, 51, 67],
                                                      "dspark_block_size": 7, "text_config": {"vocab_size": 200064}}))
    cfg = DraftConfig.from_dir(tmp_path)
    assert (cfg.mask_token_id, cfg.vocab_size, cfg.target_layers, cfg.block_size) == (200058, 200064, (4, 19, 35, 51, 67), 7)
    (tmp_path / "config.json").write_text(json.dumps({"dspark_noise_token_id": 1, "dspark_target_layer_ids": [1], "dspark_block_size": 4}))
    with pytest.raises(ValueError):
        DraftConfig.from_dir(tmp_path)


def test_draft_checkpoint(tmp_path) -> None:
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(7)
    prefix = "language_model.model.dspark."
    shards = {
        "a.safetensors": {"fc.weight": torch.randn(64, 32, generator=gen).to(torch.bfloat16),
                          "layers.0.decoder_layer.self_attn.q_proj.weight": torch.randint(0, 256, (16, 32), generator=gen, dtype=torch.uint8)},
        "b.safetensors": {"hidden_norm.weight": torch.randn(32, generator=gen).to(torch.bfloat16),
                          "markov_head.markov_w2.weight": torch.randn(40, 8, generator=gen)},
    }
    weight_map = {}
    for name, tensors in shards.items():
        save_file({prefix + k: v for k, v in tensors.items()}, str(tmp_path / name))
        weight_map.update({prefix + k: name for k in tensors})
    save_file({"language_model.model.layers.0.mlp.weight": torch.zeros(4)}, str(tmp_path / "c.safetensors"))
    weight_map["language_model.model.layers.0.mlp.weight"] = "c.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    ckpt = DraftCheckpoint(tmp_path, torch.device("cpu"))
    want = {k: v for tensors in shards.values() for k, v in tensors.items()}
    assert len(ckpt) == len(want) and sorted(ckpt) == sorted(want)
    for name, tensor in want.items():
        assert torch.equal(ckpt[name], tensor) and ckpt[name].dtype == tensor.dtype, name
    with pytest.raises(KeyError):
        ckpt["language_model.model.layers.0.mlp.weight"]


def test_configs() -> None:
    m = ModelConfig()
    assert (m.num_layers, m.ring_slots, m.lookahead_on(1), m.lookahead_on(2)) == (68, 3, False, True)
    assert EngineConfig(max_context=16384).cache_capacity == 16399
    for bad in ({"lookahead_distance": 3}, {"lookahead_source": "x"}, {"dense_ffn_layers": (68,)}, {"idx_force_end": 0}):
        with pytest.raises(ValueError):
            ModelConfig(**bad)
    with pytest.raises(ValueError):
        EngineConfig(mode="other")
    with pytest.raises(ValueError):
        GenerationConfig(max_new_tokens=0)
    with pytest.raises(ValueError):
        GenerationConfig(eos_token_ids=tuple(range(9)))


def test_rope_tables() -> None:
    plain = plain_rope_table(64, 64, 500000.0, torch.device("cpu"))
    assert plain.shape == (64, 64) and plain.dtype == torch.float32
    assert torch.equal(plain[0, :32], torch.ones(32)) and torch.equal(plain[0, 32:], torch.zeros(32))
    yarn = yarn_rope_table(4096, 64, 500000.0, (48.0, 24576.0, 32.0, 1.0, 1.0), torch.device("cpu"))
    assert yarn.shape == (4096, 64) and yarn.dtype == torch.float32
    assert torch.equal(yarn[0, :32], torch.ones(32)) and torch.equal(yarn[0, 32:], torch.zeros(32))
    # the highest frequency is extrapolated (unscaled), the lowest interpolated (divided by the factor)
    assert torch.allclose(yarn[1, 0], plain[1, 0]) and torch.allclose(yarn[1, 32], plain[1, 32])
    lowest = 500000.0 ** (-62 / 64) / 48.0
    assert abs(float(yarn[1000, 63]) - torch.sin(torch.tensor(1000 * lowest, dtype=torch.float32)).item()) < 1e-6
    assert torch.isfinite(yarn).all()
