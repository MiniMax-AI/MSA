"""The decode runtime's MTP mode on a synthetic six-layer model against an eager host-driven reference (16 SM103 GPUs).

The engine (verify and draft steps inside CUDA graphs, device-side step control and draft loop, one readback per burst)
must emit exactly the tokens and accept lengths of a host-driven speculative decode over separately planned
``ia_moe_q8_stack``, ``head_verify_q8`` and ``dspark_draft`` modules with host-side positions, acceptance and next tokens
(``runtime_reference.MtpReference``). Layers 0 and 1 carry a dense FFN served as an MoE block of MXFP8 experts; layers
2..5 are sparse layers with NVFP4 routed experts and read the residual stream two layers earlier as their index input;
layers 1..5 feed the draft. Prompts cover every prefill shape (no full chunk, one and two full chunks). Further checks:
forced accept lengths 1..8, a stop token, a second request on the same engine, bitwise determinism and identical
streams on all 16 ranks.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import STEP_DEADLINE_SECONDS, Tp16Context, deadline
from tests.inference.high_tps.msa_v2.conftest import require_world
from tests.inference.high_tps.msa_v2.runtime_reference import MtpReference, SyntheticWeights

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

LAYERS = 6
MAX_CONTEXT = 1024
PROMPTS = ([200021, 5, 77, 1023, 99999, 4, 4, 4, 18000, 3, 150000], [42], list(range(100, 117)), list(range(300, 308)))
MAX_NEW = (37, 9, 24, 70)


def _model():
    from inference.high_tps.msa_v2.runtime import ModelConfig

    return ModelConfig(num_layers=LAYERS, dense_ffn_layers=(0, 1), lookahead_distance=2, lookahead_start=2, lookahead_source="ffn")


class _Cycle:
    """Accept lengths 1, 4, 7, 2, 5, 8, 3, 6, 1, ...: every length once per eight steps."""

    def accept_length(self, step: int) -> int:
        return 1 + (3 * step) % 8


@pytest.fixture(scope="module")
def mtp_pair(tp16: Tp16Context):
    from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig

    require_world(tp16, 16)
    model = _model()
    cfg = EngineConfig(mode="mtp", max_context=MAX_CONTEXT, burst_steps=8, model=model)
    with deadline(STEP_DEADLINE_SECONDS, "plan the MTP engine and its reference"):
        engine = DecodeEngine(cfg, tp16.rank, tp16.device)
        engine.plan(SyntheticWeights(model, tp16.rank, tp16.device))
        engine.capture()
        torch.cuda.empty_cache()
        reference = MtpReference(model, SyntheticWeights(model, tp16.rank, tp16.device), tp16.rank, tp16.device,
                                 cfg.cache_capacity, engine.state.rope, MAX_CONTEXT)
        torch.cuda.synchronize()
        dist.barrier()
    yield engine, reference
    engine.close()
    reference.close()
    torch.cuda.synchronize()


def _same_on_all_ranks(stream: tuple[list[int], list[int]], tag: str) -> None:
    rows = [None] * dist.get_world_size()
    dist.all_gather_object(rows, stream)
    for rank, row in enumerate(rows):
        assert row == stream, f"{tag}: rank {rank} emitted a different stream"


def _check(got, want: tuple[list[int], list[int]], tag: str) -> None:
    tokens, accepts = want
    assert len(got.token_ids) == len(tokens), f"{tag}: {len(got.token_ids)} tokens, reference {len(tokens)}"
    for i, (g, w) in enumerate(zip(got.token_ids, tokens)):
        assert g == w, f"{tag}: token {i}: engine {g}, reference {w} (engine {got.token_ids}, reference {tokens})"
    assert got.accept_lengths == accepts, f"{tag}: accept lengths {got.accept_lengths}, reference {accepts}"


@pytest.mark.parametrize("case", range(len(PROMPTS)))
def test_mtp_engine_matches_reference(mtp_pair, case: int) -> None:
    from inference.high_tps.msa_v2.runtime import GenerationConfig

    engine, reference = mtp_pair
    prompt, max_new = PROMPTS[case], MAX_NEW[case]
    with deadline(STEP_DEADLINE_SECONDS, f"MTP case {case}"):
        got = engine.generate(prompt, GenerationConfig(max_new_tokens=max_new, ignore_eos=True))
        want = reference.generate(prompt, max_new)
    assert len(got.token_ids) == max_new
    assert len(set(got.token_ids)) > max_new // 4, f"case {case}: a degenerate stream {got.token_ids}"
    assert all(1 <= n <= 8 for n in got.accept_lengths)
    _check(got, want, f"case {case}")
    _same_on_all_ranks((got.token_ids, got.accept_lengths), f"case {case}")


@pytest.mark.parametrize("case", [0, 2])
def test_mtp_engine_forced_acceptance(mtp_pair, case: int) -> None:
    from inference.high_tps.msa_v2.runtime import GenerationConfig

    engine, reference = mtp_pair
    prompt, policy = PROMPTS[case], _Cycle()
    with deadline(STEP_DEADLINE_SECONDS, f"MTP forced acceptance, case {case}"):
        got = engine.generate(prompt, GenerationConfig(max_new_tokens=120, ignore_eos=True, acceptance=policy))
        want = reference.generate(prompt, 120, accept=policy.accept_length)
    assert got.accept_lengths == [policy.accept_length(i) for i in range(len(got.accept_lengths))]
    assert len(got.token_ids) == 120
    _check(got, want, f"forced, case {case}")
    _same_on_all_ranks((got.token_ids, got.accept_lengths), f"forced, case {case}")


def test_mtp_engine_stop_token_and_determinism(mtp_pair) -> None:
    from inference.high_tps.msa_v2.runtime import GenerationConfig

    engine, reference = mtp_pair
    prompt = PROMPTS[0]
    with deadline(STEP_DEADLINE_SECONDS, "MTP stop token"):
        first = engine.generate(prompt, GenerationConfig(max_new_tokens=40, ignore_eos=True))
        again = engine.generate(prompt, GenerationConfig(max_new_tokens=40, ignore_eos=True))
        stop = first.token_ids[11]
        cut = first.token_ids.index(stop) + 1
        stopped = engine.generate(prompt, GenerationConfig(max_new_tokens=40, eos_token_ids=(stop,)))
        want = reference.generate(prompt, 40, eos=(stop,))
    assert (again.token_ids, again.accept_lengths) == (first.token_ids, first.accept_lengths)
    assert stopped.token_ids == first.token_ids[:cut], f"stop token {stop}: {stopped.token_ids} vs {first.token_ids}"
    _check(stopped, want, "stop token")
