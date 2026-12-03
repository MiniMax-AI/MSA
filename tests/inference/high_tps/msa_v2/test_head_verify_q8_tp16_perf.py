"""Per-step timing of the TP16 verify-step head on 16 SM103 GPUs.

For every fixture case every rank plans eight independent lm_head shards and checks the eager
outputs of each. The headline metric is the steady-state per-call latency of one CUDA graph
holding 128 consecutive ``run()`` calls that rotate over the eight shards (call ``i`` uses
shard ``i % 8``); the secondary metric times single-launch graph replays. The outputs must be
finite and byte-identical on all ranks; ``target_predict`` and ``top_logit`` must match the
planted design of the case, ``accept_len`` the accept rule on the kernel's own ids, and
``hidden_norm`` a BF16 RMSNorm reference within one BF16 rounding step.

The fixture cases plant lm_head rows so that the argmax of a row is known (a logit of about 8
against a natural maximum of about 5): every row planted with four accepted drafts (0), no
accepted draft (1), every draft accepted (2), exact logit ties at several ids where the
smaller id must win (3), natural logits without plants (4), the accept override 8 (5) and 3
(6), and an all-zero row (argmax id 0) next to a row scaled by 2^-40 (7).
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    HEAD_CASES,
    HEAD_PLANT_LOGIT,
    HEAD_VOCAB,
    STEP_DEADLINE_SECONDS,
    Tp16Context,
    WARMUP_REPLAYS,
    WEIGHT_SETS,
    WORLD_SIZE,
    assert_finite,
    assert_identical_across_ranks,
    capture_graph,
    capture_rotating_graph,
    deadline,
    format_timing_report,
    gather_to_rank0,
    head_verify_chain_accept,
    head_verify_normalized_rows,
    make_head_verify_step_inputs,
    make_head_verify_weights,
    time_graph_replays,
    time_rotating_graph,
)
from tests.inference.high_tps.msa_v2.conftest import require_world

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 7401
WEIGHT_SEED = 8301
PLANT_LOGIT_TOLERANCE = 0.25
NORM_RTOL = 2.0**-6


def _check_outputs(step, tag: str) -> None:
    for name in ("target_predict", "accept_len", "hidden_norm", "top_logit"):
        tensor = getattr(step, name)
        assert_finite(tensor, f"{name}[{tag}]")
        assert_identical_across_ranks(tensor, f"{name}[{tag}]")
    predict = step.target_predict.cpu()
    assert bool(((predict >= 0) & (predict < HEAD_VOCAB)).all()), f"target_predict[{tag}] out of range"
    accept = int(step.accept_len.cpu()[0])
    override = int(step.accept_override.cpu()[0])
    assert accept == head_verify_chain_accept(step.draft_tokens.cpu(), predict, override), (
        f"accept_len[{tag}] {accept} violates the accept rule"
    )
    if step.expected_accept is not None:
        assert accept == step.expected_accept, f"accept_len[{tag}] {accept} != designed {step.expected_accept}"
    designed = step.expected_predict >= 0
    assert torch.equal(predict.to(torch.int64)[designed], step.expected_predict[designed]), (
        f"target_predict[{tag}] differs from the planted design"
    )
    planted = torch.tensor([gid >= 0 for gid in step.planted])
    if bool(planted.any()):
        logits = step.top_logit.cpu()[planted]
        assert bool(((logits - HEAD_PLANT_LOGIT).abs() <= PLANT_LOGIT_TOLERANCE).all()), (
            f"top_logit[{tag}] of the planted rows {logits.tolist()} is not about {HEAD_PLANT_LOGIT}"
        )
    reference = head_verify_normalized_rows(step).float()
    delta = (step.hidden_norm.float() - reference).abs()
    assert bool((delta <= NORM_RTOL * reference.abs()).all()), f"hidden_norm[{tag}] outside the BF16 band"


@pytest.mark.parametrize("case", HEAD_CASES, ids=lambda case: f"case{case}")
def test_head_verify_step_timing(
    tp16: Tp16Context, timing_samples: int, graph_launches: int, case: int
) -> None:
    from inference.high_tps.msa_v2.head_verify_q8 import HeadVerifyDecodeTp16Wrapper

    require_world(tp16, WORLD_SIZE)
    label = f"HeadVerify case={case}"
    step = make_head_verify_step_inputs(tp16.device, seed=STEP_SEED + case, case=case)
    wrappers: list[HeadVerifyDecodeTp16Wrapper] = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, label):
            for weight_set in range(WEIGHT_SETS):
                weights = make_head_verify_weights(
                    tp16.device,
                    seed=WEIGHT_SEED + 100 * weight_set,
                    rank=tp16.rank,
                    step=step,
                )
                wrapper = HeadVerifyDecodeTp16Wrapper()
                wrapper.plan(
                    rank=tp16.rank,
                    world_size=WORLD_SIZE,
                    device=tp16.device,
                    **weights,
                )
                wrappers.append(wrapper)
                del weights
            torch.cuda.synchronize()
            dist.barrier()

            # One closure per shard; all of them write the same output buffers.
            steps = [
                lambda w=wrapper: w.run(
                    step.hidden, step.residual, step.draft_tokens, step.accept_override, **step.run_kwargs()
                )
                for wrapper in wrappers
            ]
            graphs = []
            for index, run_step in enumerate(steps):
                graphs.append(capture_graph(run_step))
                _check_outputs(step, f"{label} eager set {index}")

            # Headline: steady-state graph of graph_launches calls rotating over the sets.
            steady_graph = capture_rotating_graph(steps, launches=graph_launches)
            steady = time_rotating_graph(
                steady_graph,
                launches=graph_launches,
                warmup=WARMUP_REPLAYS,
                samples=timing_samples,
            )
            _check_outputs(step, f"{label} steady replay")

            # Secondary: single-launch graphs replayed round-robin.
            dist.barrier()
            launch = time_graph_replays(
                graphs, warmup=WARMUP_REPLAYS, samples=timing_samples
            )
            _check_outputs(step, f"{label} single-launch replay")

            steady_rows = gather_to_rank0(steady)
            launch_rows = gather_to_rank0(launch.as_dict())
            if steady_rows is not None:
                print(format_timing_report(label, steady_rows, launch_rows))
    finally:
        for wrapper in wrappers:
            wrapper.close()
        torch.cuda.synchronize()
