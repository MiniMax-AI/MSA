"""The decode runtime's plain mode on a synthetic four-layer model against an eager host-driven reference (16 SM103 GPUs).

The engine (one ``ia_moe_q1_stack`` call per step inside CUDA graphs, device-side step control, one readback per burst)
must emit exactly the tokens of a host-driven decode over a separately planned ``ia_moe_q1_stack`` (one call per step,
the position passed from the host) and ``head_draft_q1`` (``runtime_reference.PlainReference``). Layers 0 and 1 carry
a dense FFN served as an MoE block of MXFP8 experts; layers 2 and 3 are sparse layers with NVFP4 routed experts and
read the residual stream two layers earlier as their index input. Further checks: bursts that end mid-burst, a stop
token, a second request on the same engine (reset), bitwise determinism and identical streams on all 16 ranks.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import STEP_DEADLINE_SECONDS, Tp16Context, deadline
from tests.inference.high_tps.msa_v2.conftest import require_world
from tests.inference.high_tps.msa_v2.runtime_reference import PlainReference, SyntheticWeights

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

LAYERS = 4
MAX_CONTEXT = 1024
PROMPTS = ([200021, 5, 77, 1023, 99999, 4, 4, 4, 18000, 3, 150000], [42], list(range(100, 117)))
MAX_NEW = (37, 9, 24)


def _model():
    from inference.high_tps.msa_v2.runtime import ModelConfig

    return ModelConfig(num_layers=LAYERS, dense_ffn_layers=(0, 1), lookahead_distance=2, lookahead_start=2, lookahead_source="ffn")


@pytest.fixture(scope="module")
def plain_pair(tp16: Tp16Context):
    from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig

    require_world(tp16, 16)
    model = _model()
    cfg = EngineConfig(mode="plain", max_context=MAX_CONTEXT, burst_steps=8, model=model)
    with deadline(STEP_DEADLINE_SECONDS, "plan the plain engine and its reference"):
        engine = DecodeEngine(cfg, tp16.rank, tp16.device)
        engine.plan(SyntheticWeights(model, tp16.rank, tp16.device))
        engine.capture()
        reference = PlainReference(model, SyntheticWeights(model, tp16.rank, tp16.device), tp16.rank, tp16.device,
                                   cfg.cache_capacity, engine.state.rope)
        torch.cuda.synchronize()
        dist.barrier()
    yield engine, reference
    engine.close()
    reference.close()
    torch.cuda.synchronize()


def _same_on_all_ranks(tokens: list[int], tag: str) -> None:
    rows = [None] * dist.get_world_size()
    dist.all_gather_object(rows, tokens)
    for rank, row in enumerate(rows):
        assert row == tokens, f"{tag}: rank {rank} emitted a different stream"


@pytest.mark.parametrize("case", range(len(PROMPTS)))
def test_plain_engine_matches_reference(plain_pair, case: int) -> None:
    from inference.high_tps.msa_v2.runtime import GenerationConfig

    engine, reference = plain_pair
    prompt, max_new = PROMPTS[case], MAX_NEW[case]
    with deadline(STEP_DEADLINE_SECONDS, f"plain case {case}"):
        got = engine.generate(prompt, GenerationConfig(max_new_tokens=max_new, ignore_eos=True))
        want = reference.generate(prompt, max_new)
    assert len(got.token_ids) == max_new
    assert len(set(got.token_ids)) > max_new // 4, f"case {case}: a degenerate stream {got.token_ids}"
    assert got.accept_lengths and all(n == 1 for n in got.accept_lengths)
    for i, (g, w) in enumerate(zip(got.token_ids, want)):
        assert g == w, f"case {case}: token {i}: engine {g}, reference {w} (engine {got.token_ids}, reference {want})"
    _same_on_all_ranks(got.token_ids, f"case {case}")


def test_plain_engine_stop_token_and_determinism(plain_pair) -> None:
    from inference.high_tps.msa_v2.runtime import GenerationConfig

    engine, _ = plain_pair
    prompt = PROMPTS[0]
    with deadline(STEP_DEADLINE_SECONDS, "plain stop token"):
        first = engine.generate(prompt, GenerationConfig(max_new_tokens=30, ignore_eos=True)).token_ids
        again = engine.generate(prompt, GenerationConfig(max_new_tokens=30, ignore_eos=True)).token_ids
        stop = first[5]
        cut = first.index(stop) + 1
        stopped = engine.generate(prompt, GenerationConfig(max_new_tokens=30, eos_token_ids=(stop,))).token_ids
        ignored = engine.generate(prompt, GenerationConfig(max_new_tokens=30, eos_token_ids=(stop,), ignore_eos=True)).token_ids
    assert again == first, "the same request must give the same tokens"
    assert stopped == first[:cut], f"stop token {stop}: {stopped} vs {first}"
    assert ignored == first
    with pytest.raises(ValueError):
        engine.prefill(prompt)
        next(engine.decode(GenerationConfig(max_new_tokens=8, acceptance=_AlwaysTwo())))


class _AlwaysTwo:
    def accept_length(self, step: int) -> int:
        return 2
