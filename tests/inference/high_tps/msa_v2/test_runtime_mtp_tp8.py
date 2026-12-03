"""The decode runtime's MTP mode on a synthetic six-layer model against the eager host-driven reference, on 8 SM103 GPUs.

The checks are those of the 16-rank test (``test_runtime_mtp_tp16``: every prefill shape, forced accept lengths 1..8, a stop
token, a second request, bitwise determinism, identical streams on all ranks) with ``world_size=8``: the engine plans the
8-rank layer stack (``ia_moe_q8_dcp8``), the 8-rank head and draft builds and the block-sharded caches.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import STEP_DEADLINE_SECONDS, Tp16Context, deadline
from tests.inference.high_tps.msa_v2.conftest import require_world
from tests.inference.high_tps.msa_v2.runtime_reference import MtpReference, SyntheticWeights
from tests.inference.high_tps.msa_v2.test_runtime_mtp_tp16 import MAX_CONTEXT, MAX_NEW, PROMPTS, _check, _Cycle, _model, _same_on_all_ranks

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

WORLD = 8


@pytest.fixture(scope="module")
def mtp_pair_tp8(tp16: Tp16Context):
    from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig

    require_world(tp16, WORLD)
    model = _model()
    cfg = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, burst_steps=8, model=model, world_size=WORLD)
    with deadline(STEP_DEADLINE_SECONDS, "plan the 8-rank MTP engine and its reference"):
        engine = DecodeEngine(cfg, tp16.rank, tp16.device)
        engine.plan(SyntheticWeights(model, tp16.rank, tp16.device, world_size=WORLD))
        engine.capture()
        torch.cuda.empty_cache()
        reference = MtpReference(model, SyntheticWeights(model, tp16.rank, tp16.device, world_size=WORLD), tp16.rank, tp16.device,
                                 cfg.cache_capacity, engine.state.rope, MAX_CONTEXT, world_size=WORLD)
        torch.cuda.synchronize()
        dist.barrier()
    yield engine, reference
    engine.close()
    reference.close()
    torch.cuda.synchronize()


@pytest.mark.parametrize("case", range(len(PROMPTS)))
def test_mtp_engine_tp8_matches_reference(mtp_pair_tp8, case: int) -> None:
    from inference.high_tps.msa_v2.runtime import GenerationConfig

    engine, reference = mtp_pair_tp8
    prompt, max_new = PROMPTS[case], MAX_NEW[case]
    with deadline(STEP_DEADLINE_SECONDS, f"MTP TP8 case {case}"):
        got = engine.generate(prompt, GenerationConfig(max_new_tokens=max_new, ignore_eos=True))
        want = reference.generate(prompt, max_new)
    assert len(got.token_ids) == max_new
    assert len(set(got.token_ids)) > max_new // 4, f"case {case}: a degenerate stream {got.token_ids}"
    assert all(1 <= n <= 8 for n in got.accept_lengths)
    _check(got, want, f"TP8 case {case}")
    _same_on_all_ranks((got.token_ids, got.accept_lengths), f"TP8 case {case}")


@pytest.mark.parametrize("case", [0, 2])
def test_mtp_engine_tp8_forced_acceptance(mtp_pair_tp8, case: int) -> None:
    from inference.high_tps.msa_v2.runtime import GenerationConfig

    engine, reference = mtp_pair_tp8
    prompt, policy = PROMPTS[case], _Cycle()
    with deadline(STEP_DEADLINE_SECONDS, f"MTP TP8 forced acceptance, case {case}"):
        got = engine.generate(prompt, GenerationConfig(max_new_tokens=120, ignore_eos=True, acceptance=policy))
        want = reference.generate(prompt, 120, accept=policy.accept_length)
    assert got.accept_lengths == [policy.accept_length(i) for i in range(len(got.accept_lengths))]
    assert len(got.token_ids) == 120
    _check(got, want, f"TP8 forced, case {case}")
    _same_on_all_ranks((got.token_ids, got.accept_lengths), f"TP8 forced, case {case}")


def test_mtp_engine_tp8_stop_token_and_determinism(mtp_pair_tp8) -> None:
    from inference.high_tps.msa_v2.runtime import GenerationConfig

    engine, reference = mtp_pair_tp8
    prompt = PROMPTS[0]
    with deadline(STEP_DEADLINE_SECONDS, "MTP TP8 stop token"):
        first = engine.generate(prompt, GenerationConfig(max_new_tokens=40, ignore_eos=True))
        again = engine.generate(prompt, GenerationConfig(max_new_tokens=40, ignore_eos=True))
        stop = first.token_ids[11]
        cut = first.token_ids.index(stop) + 1
        stopped = engine.generate(prompt, GenerationConfig(max_new_tokens=40, eos_token_ids=(stop,)))
        want = reference.generate(prompt, 40, eos=(stop,))
    assert (again.token_ids, again.accept_lengths) == (first.token_ids, first.accept_lengths)
    assert stopped.token_ids == first.token_ids[:cut], f"stop token {stop}: {stopped.token_ids} vs {first.token_ids}"
    _check(stopped, want, "TP8 stop token")
