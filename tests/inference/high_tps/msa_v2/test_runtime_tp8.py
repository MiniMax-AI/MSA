"""Host-side pieces of the decode runtime for the 8-rank group (CPU only).

The configuration (``world_size=8``: the caches sharded over the 8 ranks by 16-token block, the local block slots, no plain
mode), the per-layer cache allocation of both groups, the preshard reader on an 8-rank directory (index tensors on every
rank, dense-FFN pieces of 640 columns), the layer-stack lookup of both groups, and the MTP step's plan and verify launches
on stand-ins for the layer stack, the head and the draft: every module is planned with ``world_size=8``, the stack receives
the four local-slot caches of every layer and the launches run without a GPU.
"""

from __future__ import annotations

import pytest
import torch

from inference.high_tps.msa_v2.runtime.config import EngineConfig, ModelConfig
from inference.high_tps.msa_v2.runtime.state import allocate_layer_caches, allocate_state
from inference.high_tps.msa_v2.runtime.weights import PreshardedWeights, dense_ffn_as_moe, f_slice
from tests.inference.high_tps.msa_v2.runtime_reference import SyntheticWeights

HIDDEN = 7168
LAYERS = 6
MAX_CONTEXT = 1024
CPU = torch.device("cpu")


def _model() -> ModelConfig:
    return ModelConfig(num_layers=LAYERS, dense_ffn_layers=(0, 1), lookahead_distance=2, lookahead_start=2, lookahead_source="ffn")


def test_tp8_config() -> None:
    cfg = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, model=_model(), world_size=8)
    assert (cfg.world_size, cfg.cache_shards, cfg.cache_capacity) == (8, 8, MAX_CONTEXT + 15)
    assert cfg.local_blocks == -(-(-(-cfg.cache_capacity // 16)) // 8) == 9
    base = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, model=_model())
    assert (base.world_size, base.cache_shards, base.local_blocks) == (16, 1, 65)
    assert f_slice(16) == 320 and f_slice(8) == 640
    with pytest.raises(ValueError):
        EngineConfig(mode="plain", max_context=MAX_CONTEXT, world_size=8)
    with pytest.raises(ValueError):
        EngineConfig(mode="mtp", max_context=MAX_CONTEXT, world_size=4)
    with pytest.raises(ValueError):
        EngineConfig(world_size=16, attention_parallel="tp8")
    with pytest.raises(ValueError):
        EngineConfig(world_size=8, attention_parallel="invalid")


@pytest.mark.parametrize("mode", ["plain", "mtp"])
def test_tp16_rejects_mismatched_index_rank_before_planning(tmp_path, mode):
    from inference.high_tps.msa_v2.runtime import DecodeEngine

    cfg = EngineConfig(mode=mode, max_context=MAX_CONTEXT, model=_model(), index_rank=5)
    engine = DecodeEngine(cfg, rank=5, device=CPU)
    weights = PreshardedWeights(tmp_path, 5, CPU, cfg.model)
    with pytest.raises(ValueError, match="weights are read for index rank 0, the engine runs index rank 5"):
        engine.plan(weights)
    assert engine.state is None


def test_tp8_attention_replicates_only_k_cache() -> None:
    cfg = EngineConfig(max_context=MAX_CONTEXT, model=_model(), world_size=8, attention_parallel="tp8")
    assert cfg.local_blocks == 9 and cfg.cache_shards == 8
    for rank in (0, 7):
        caches = allocate_layer_caches(cfg, rank, CPU)
        assert caches.cache.shape == (1152, 1, 256)
        assert caches.idx_cache.shape == (9, 4, 64)
        assert caches.idx_cache_scales.shape == (9, 4, 8)
        assert caches.idx_tail.shape == (32, 128)


def test_layer_caches_of_both_groups() -> None:
    cfg8 = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, model=_model(), world_size=8)
    local = cfg8.local_blocks
    for rank in range(8):
        c = allocate_layer_caches(cfg8, rank, CPU)
        assert tuple(c.cache.shape) == (16 * local, 1, 256) and c.cache.dtype == torch.uint8
        assert tuple(c.idx_cache.shape) == (local, 4, 64) and tuple(c.idx_cache_scales.shape) == (local, 4, 8)
        assert tuple(c.idx_tail.shape) == (32, 128) and c.idx_tail.dtype == torch.bfloat16
        assert all(t is not None for t in c.as_dict().values())
    cfg16 = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, model=_model())
    c0, c3 = allocate_layer_caches(cfg16, 0, CPU), allocate_layer_caches(cfg16, 3, CPU)
    assert c0.cache is None and tuple(c0.idx_cache.shape) == (65, 4, 64) and tuple(c0.idx_tail.shape) == (32, 128)
    assert tuple(c3.cache.shape) == (cfg16.cache_capacity, 1, 256) and c3.idx_cache is None and c3.idx_tail is None
    # the index caches follow the logical rank: with index_rank 5, process 5 holds them and process 0 a K cache
    cfg16i = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, model=_model(), index_rank=5)
    assert [cfg16i.role(r) for r in (5, 6, 4, 0)] == [0, 1, 15, 11]
    c5, c0 = allocate_layer_caches(cfg16i, 5, CPU), allocate_layer_caches(cfg16i, 0, CPU)
    assert c5.cache is None and tuple(c5.idx_cache.shape) == (65, 4, 64) and tuple(c5.idx_tail.shape) == (32, 128)
    assert tuple(c0.cache.shape) == (cfg16i.cache_capacity, 1, 256) and c0.idx_cache is None
    with pytest.raises(ValueError, match="index_rank"):
        EngineConfig(mode="mtp", max_context=MAX_CONTEXT, world_size=8, index_rank=1)
    with pytest.raises(ValueError, match="index_rank"):
        EngineConfig(mode="mtp", max_context=MAX_CONTEXT, index_rank=16)
    state = allocate_state(cfg8, 5, CPU, aux_layers=5)
    assert len(state.caches) == LAYERS and tuple(state.act.aux.shape) == (5, 8, HIDDEN)
    assert tuple(state.rope.shape) == (cfg8.cache_capacity, 64)
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import local_blocks

    assert local == local_blocks(cfg8.cache_capacity)


def _write_preshard_tp8(root, rank: int) -> dict:
    """A toy 8-rank preshard of one dense-FFN layer (0) and one sparse layer (1) for ``rank``: every rank carries index
    tensors; the dense pieces have 640 intermediate columns."""

    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(300 + rank)
    t = lambda *shape: torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)  # noqa: E731
    bf = lambda *shape: torch.randn(*shape, generator=gen).to(torch.bfloat16)  # noqa: E731
    f = f_slice(8)
    sparse = {"ia.input_gamma": bf(HIDDEN), "ia.idx_compress_query": torch.ones(128), "ia.idx_wq": t(256, 32), "ia.wq": t(16, 32),
              "moe.norm_weight": bf(HIDDEN), "moe.router": bf(4, 8), "moe.bias": torch.randn(4, generator=gen),
              "moe.sh_gate_up": t(2 * f, 8), "moe.sh_gate_up_scales": t(2 * f, 2), "moe.sh_down": t(8, f), "moe.sh_down_scales": t(8, f // 32)}
    nvmoe = {"moe.gate_up": t(3, 2 * f, 4), "moe.gate_up_scales": t(3, 2 * f, 1), "moe.down": t(3, 8, f // 2), "moe.down_scales": t(3, 8, f // 16),
             "moe.gate_up_global": torch.rand(3, generator=gen) + 1.0, "moe.down_global": torch.rand(3, generator=gen) + 1.0}
    dense = {"ia.input_gamma": bf(HIDDEN), "ia.idx_compress_query": torch.ones(128), "ia.wq": t(16, 32)}
    dmoe = {"norm_weight": bf(HIDDEN), "gate_up": t(4, 2 * f, HIDDEN), "gate_up_scales": t(4, 2 * f, HIDDEN // 32),
            "down": t(4, HIDDEN, f), "down_scales": t(4, HIDDEN, f // 32)}
    head = {"lm_head_shard": bf(16, HIDDEN), "norm_gamma": bf(HIDDEN)}
    for layer, files in ((0, {"rank": dense, "dmoe_rank": dmoe}), (1, {"rank": sparse, "nvmoe_rank": nvmoe})):
        (root / f"layer{layer:02d}").mkdir(exist_ok=True)
        for stem, tensors in files.items():
            save_file(tensors, str(root / f"layer{layer:02d}" / f"{stem}{rank:02d}.safetensors"))
    (root / "head").mkdir(exist_ok=True)
    save_file(head, str(root / "head" / f"rank{rank:02d}.safetensors"))
    save_file({"embed_table": bf(32, HIDDEN)}, str(root / "common.safetensors"))
    return {"sparse": sparse, "nvmoe": nvmoe, "dense": dense, "dmoe": dmoe, "head": head}


@pytest.mark.parametrize("rank", [0, 5])
def test_tp8_preshard_reader(tmp_path, rank: int) -> None:
    pytest.importorskip("safetensors")
    src = _write_preshard_tp8(tmp_path, rank)
    model = ModelConfig(num_layers=2, dense_ffn_layers=(0,), lookahead_distance=0, lookahead_start=0)
    w = PreshardedWeights(tmp_path, rank, CPU, model, world_size=8)
    ia1 = w.ia(1)
    # every rank of the 8-rank group carries its index tensors
    assert torch.equal(ia1["idx_compress_query"], src["sparse"]["ia.idx_compress_query"])
    assert torch.equal(ia1["idx_wq"], src["sparse"]["ia.idx_wq"]) and torch.equal(ia1["wq"], src["sparse"]["ia.wq"])
    moe1 = w.moe(1)
    assert tuple(moe1["sh_down"].shape) == (8, 640) and tuple(moe1["gate_up_fp4"].shape) == (3, 1280, 4)
    moe0 = w.moe(0)  # the compact dense-FFN form of the 8-rank stack: four expert slots
    assert tuple(moe0["gate_up"].shape) == (4, 1280, HIDDEN) and tuple(moe0["down"].shape) == (4, HIDDEN, 640)
    assert tuple(moe0["sh_gate_up"].shape) == (1280, HIDDEN) and tuple(moe0["sh_down_scales"].shape) == (HIDDEN, 20)
    assert torch.equal(moe0["gate_up"], src["dmoe"]["gate_up"])
    with pytest.raises(ValueError):
        PreshardedWeights(tmp_path, 8, CPU, model, world_size=8)
    with pytest.raises(ValueError):
        PreshardedWeights(tmp_path, rank, CPU, model, world_size=4)


def test_dense_ffn_as_moe_reads_the_slice_off_the_pieces() -> None:
    for f in (320, 640):
        pieces = {"norm_weight": torch.zeros(HIDDEN, dtype=torch.bfloat16), "gate_up": torch.ones(2, 2 * f, HIDDEN, dtype=torch.uint8),
                  "gate_up_scales": torch.ones(2, 2 * f, HIDDEN // 32, dtype=torch.uint8), "down": torch.ones(2, HIDDEN, f, dtype=torch.uint8),
                  "down_scales": torch.ones(2, HIDDEN, f // 32, dtype=torch.uint8)}
        moe = dense_ffn_as_moe(pieces, HIDDEN, CPU)
        assert tuple(moe["gate_up"].shape) == (384, 2 * f, HIDDEN) and tuple(moe["down_scales"].shape) == (384, HIDDEN, f // 32)
        assert tuple(moe["sh_gate_up"].shape) == (2 * f, HIDDEN) and tuple(moe["sh_down"].shape) == (HIDDEN, f)
        assert moe["bias"][:2].tolist() == [1.0, 1.0] and not moe["bias"][2:].any()
    bad = {**pieces, "gate_up": torch.ones(2, 2 * 320, HIDDEN, dtype=torch.uint8)}
    with pytest.raises(ValueError):
        dense_ffn_as_moe(bad, HIDDEN, CPU)


def test_verify_stack_lookup() -> None:
    from inference.high_tps.msa_v2.runtime.mtp_step import verify_stack

    stack16, names16 = verify_stack(16)
    assert stack16.__module__ == "inference.high_tps.msa_v2.tp16.ia_moe_q8_stack.interface" and "gate_up_fp4" in names16
    stack8, names8 = verify_stack(8)
    assert stack8.__name__ == "IaMoeStackDecodeTp8Wrapper" and "gate_up_fp4" in names8 and "gate_up" in names8
    replicated, replicated_names = verify_stack(8, "tp8")
    assert replicated.__name__ == "IaMoeStackAttentionTp8Wrapper"
    assert replicated_names == names8


# -- the MTP step's plan / launch path on stand-ins -------------------------------------------------------------------
class _Recorder:
    """Records the keyword arguments of every call by name."""

    calls: dict[str, list[dict]] = {}

    def __init__(self) -> None:
        self.plan_kwargs: dict | None = None
        self.run_kwargs: list[dict] = []

    def plan(self, **kwargs) -> None:
        self.plan_kwargs = kwargs
        _Recorder.calls.setdefault(type(self).__name__ + ".plan", []).append(kwargs)

    def run(self, *args, **kwargs) -> None:
        kwargs["_args"] = args
        self.run_kwargs.append(kwargs)
        _Recorder.calls.setdefault(type(self).__name__ + ".run", []).append(kwargs)

    def close(self) -> None:
        pass


class _Stack(_Recorder):
    pass


class _Head(_Recorder):
    pass


class _Draft(_Recorder):
    def bind_step(self, *args) -> None:
        pass

    def run_step(self, parity: int) -> None:
        pass

    def reset(self) -> None:
        pass


class _StepControl:
    error_flag = torch.zeros(1, dtype=torch.int32)

    def plan(self, **kwargs) -> None:
        self.plan_kwargs = kwargs

    def embed_gather(self, tokens, table, out) -> None:
        out.copy_(table[tokens.long()])

    def step_ctl(self, **kwargs) -> None:
        self.ctl_kwargs = kwargs

    def close(self) -> None:
        pass


class _LightWeights(SyntheticWeights):
    """The synthetic weights with a small embedding table (the stand-ins never read the layer tensors)."""

    def embed_table(self) -> torch.Tensor:
        return torch.zeros(64, HIDDEN, dtype=torch.bfloat16)


def test_tp8_mtp_step_plan_and_launches_on_stand_ins(monkeypatch) -> None:
    import inference.high_tps.msa_v2.tp8.dspark_draft_tp8 as draft_pkg
    import inference.high_tps.msa_v2.head_verify_q8 as head_pkg
    from inference.high_tps.msa_v2.runtime import mtp_step

    _Recorder.calls = {}
    # the stand-ins run on the host, whatever process group the session holds
    monkeypatch.setattr(mtp_step.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(mtp_step, "verify_stack", lambda world: (_Stack, ("norm_weight", "router", "gate_up_fp4")))
    monkeypatch.setattr(head_pkg, "HeadVerifyDecodeTp8Wrapper", _Head)
    monkeypatch.setattr(draft_pkg, "DSparkDraftDecodeTp8Wrapper", _Draft)
    monkeypatch.setattr(draft_pkg, "draft_plan_tensors", lambda weights, **kw: {"world_size": kw["world_size"]})
    model = _model()
    cfg = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, model=model, world_size=8)
    rank = 3
    step = mtp_step.MtpStep(cfg, rank, CPU)
    step.step_control = _StepControl()
    step.plan(_LightWeights(model, rank, CPU, world_size=8))

    plan = step.stack.plan_kwargs
    assert (plan["rank"], plan["world_size"], plan["cache_capacity"], plan["first_layer"]) == (rank, 8, cfg.cache_capacity, 0)
    assert (plan["lookahead_distance"], plan["lookahead_source"]) == (2, "ffn") and len(plan["layers"]) == LAYERS
    head = step.head.plan_kwargs
    assert (head["rank"], head["world_size"]) == (rank, 8) and tuple(head["lm_head_shard"].shape) == (25008, HIDDEN)
    draft = step.draft.plan_kwargs
    assert (draft["rank"], draft["world_size"], draft["cache_capacity"]) == (rank, 8, cfg.cache_capacity)
    assert draft["weights"] == {"world_size": 8} and tuple(draft["aux8"].shape) == (5, 8, HIDDEN)
    assert tuple(draft["lm_head_shard"].shape) == (25008, HIDDEN) and draft["rope"] is step.state.rope

    # the verify launches of parity 0 against the stand-ins
    for launch in step._verify_launches(0, chunk=False):
        launch()
    run = step.stack.run_kwargs[0]
    assert len(run["caches"]) == LAYERS
    local = cfg.local_blocks
    for c in run["caches"]:
        assert tuple(c["cache"].shape) == (16 * local, 1, 256) and tuple(c["idx_cache"].shape) == (local, 4, 64)
        assert tuple(c["idx_cache_scales"].shape) == (local, 4, 8) and tuple(c["idx_tail"].shape) == (32, 128)
    assert run["past"].data_ptr() == step.state.control.past_verify[0:1].data_ptr() and tuple(run["past"].shape) == (1,)
    assert run["past_max"] == MAX_CONTEXT and tuple(run["positions"].shape) == (8,)
    assert len(run["ring"]) == 3 and len(run["aux"]) == 5 and run["aux_layers"] == tuple(range(1, LAYERS))
    assert tuple(run["hidden_states"].shape) == (8, HIDDEN) and tuple(run["route_ids"].shape) == (8, 4)
    assert tuple(run["_args"][0].shape) == (8, HIDDEN) and tuple(run["_args"][1].shape) == (8, HIDDEN)
    head_run = step.head.run_kwargs[0]
    assert tuple(head_run["_args"][0].shape) == (8, HIDDEN) and tuple(head_run["target_predict"].shape) == (8,)
    assert tuple(head_run["hidden_norm"].shape) == (8, HIDDEN) and tuple(head_run["top_logit"].shape) == (8,)
    ctl = step.step_control.ctl_kwargs
    assert tuple(ctl["past_in"].shape) == (1,) and tuple(ctl["past_out"].shape) == (1,) and tuple(ctl["bonus"].shape) == (1,)
    step.close()


def test_tp16_mtp_step_keeps_its_verify_path(monkeypatch) -> None:
    """The 16-rank engine on stand-ins: the 16-rank head and draft forms, the stack called with the step's
    ``past_verify`` word and ``past_max``, the four verify launches, the 16-rank cache layout, and no 8-rank module
    imported by the 16-rank stack lookup."""

    import sys

    import inference.high_tps.msa_v2.tp16.dspark_draft as draft_pkg
    import inference.high_tps.msa_v2.head_verify_q8 as head_pkg
    from inference.high_tps.msa_v2.runtime import mtp_step
    from inference.high_tps.msa_v2.runtime.state import ControlWords

    for name in [n for n in sys.modules if n.startswith("inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8")]:
        monkeypatch.delitem(sys.modules, name)
    stack16, _ = mtp_step.verify_stack(16)
    assert stack16.__name__ == "IaMoeStackDecodeTp16Wrapper"
    assert not any(n.startswith("inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8") for n in sys.modules)
    assert not any("request" in f for f in ControlWords.__dataclass_fields__)

    _Recorder.calls = {}
    # the stand-ins run on the host, whatever process group the session holds
    monkeypatch.setattr(mtp_step.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(mtp_step, "verify_stack", lambda world: (_Stack, ("norm_weight", "router", "gate_up_fp4")))
    monkeypatch.setattr(head_pkg, "HeadVerifyDecodeTp16Wrapper", _Head)
    monkeypatch.setattr(draft_pkg, "DSparkDraftDecodeTp16Wrapper", _Draft)
    monkeypatch.setattr(draft_pkg, "draft_plan_tensors", lambda weights, **kw: {"world_size": kw["world_size"]})
    model = _model()
    cfg = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, model=model)
    rank = 3
    step = mtp_step.MtpStep(cfg, rank, CPU)
    step.step_control = _StepControl()
    step.plan(_LightWeights(model, rank, CPU))

    assert step.stack.plan_kwargs["world_size"] == 16 and step.head.plan_kwargs["world_size"] == 16
    assert step.stack.plan_kwargs["index_rank"] == 0
    assert tuple(step.head.plan_kwargs["lm_head_shard"].shape) == (12504, HIDDEN)
    assert step.draft.plan_kwargs["weights"] == {"world_size": 16}
    launches = step._verify_launches(1, chunk=False)
    assert len(launches) == 4  # gather, layers, head, step control: no copy of the past word
    for launch in launches:
        launch()
    run = step.stack.run_kwargs[0]
    assert run["past"].data_ptr() == step.state.control.past_verify[1:2].data_ptr() and run["past_max"] == MAX_CONTEXT
    for c in run["caches"]:
        assert tuple(c["cache"].shape) == (cfg.cache_capacity, 1, 256)
        assert c["idx_cache"] is None and c["idx_cache_scales"] is None and c["idx_tail"] is None
    step.close()


def test_tp16_mtp_step_passes_the_index_rank(monkeypatch) -> None:
    """With ``EngineConfig.index_rank`` the 16-rank stack is planned with that index rank, and the process serving the
    index holds the index caches."""

    import inference.high_tps.msa_v2.tp16.dspark_draft as draft_pkg
    import inference.high_tps.msa_v2.head_verify_q8 as head_pkg
    from inference.high_tps.msa_v2.runtime import mtp_step

    _Recorder.calls = {}
    monkeypatch.setattr(mtp_step.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(mtp_step, "verify_stack", lambda world: (_Stack, ("norm_weight", "router", "gate_up_fp4")))
    monkeypatch.setattr(head_pkg, "HeadVerifyDecodeTp16Wrapper", _Head)
    monkeypatch.setattr(draft_pkg, "DSparkDraftDecodeTp16Wrapper", _Draft)
    monkeypatch.setattr(draft_pkg, "draft_plan_tensors", lambda weights, **kw: {"rank": kw["rank"]})
    model = _model()
    cfg = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, model=model, index_rank=3)
    step = mtp_step.MtpStep(cfg, 3, CPU)
    step.step_control = _StepControl()
    step.plan(_LightWeights(model, 3, CPU))
    assert step.stack.plan_kwargs["index_rank"] == 3 and step.stack.plan_kwargs["rank"] == 3
    # the draft and the head keep the process rank
    assert step.draft.plan_kwargs["weights"] == {"rank": 3} and step.head.plan_kwargs["rank"] == 3
    assert all(c.cache is None and c.idx_cache is not None for c in step.state.caches)
    step.close()
