"""Per-step timing of the single-token TP16 MoE decode layer of the MXFP8 checkpoint on 16 SM103 GPUs.

For every fixture case every rank plans eight independent weight sets and checks the eager
outputs of each. The headline metric is the steady-state per-call latency of one CUDA
graph holding 128 consecutive ``run()`` calls that rotate over the eight sets (call ``i``
uses set ``i % 8``); the secondary metric times single-launch graph replays. The outputs
must be finite and byte-identical on all ranks, the selected expert ids must be valid, and
the designed cases must select their designed experts; no numerical reference is evaluated
here.

The fixture cases are those of the eight-token MXFP8 MoE test on the one draft row: the
Gaussian layer inputs and weights (case 0), an all-zero row (1, its ``hidden_states`` must
be zero), gate / up scales four times larger so that the activation clamps are active (2),
the row scaled by 2^-40 so that its norm statistic is dominated by epsilon (3), every fourth
MXFP8 weight group zero (4), four experts forced by the selection bias (5), an exact routing
tie for the fourth slot that the smaller expert id must win (6), and saturated E4M3 codes
together with the smallest scale byte and a 2^41 input spike (7, the saturated expert must
be selected).
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    DRAFT_TOKENS,
    MOE_MXFP8_CASES,
    MOE_MXFP8_SATURATED_EXPERT,
    STEP_DEADLINE_SECONDS,
    Tp16Context,
    WARMUP_REPLAYS,
    WEIGHT_SETS,
    WORLD_SIZE,
    assert_finite,
    assert_identical_across_ranks,
    assert_route_ids_valid,
    capture_graph,
    capture_rotating_graph,
    deadline,
    format_timing_report,
    gather_to_rank0,
    make_moe_mxfp8_step_inputs,
    make_moe_mxfp8_weights,
    moe_mxfp8_designed_route_set,
    time_graph_replays,
    time_rotating_graph,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 5311
WEIGHT_SEED = 6211


def _check_outputs(step, case: int, tag: str) -> None:
    for name in ("hidden_states", "residual_out", "output"):
        tensor = getattr(step, name)
        assert_finite(tensor, f"{name}[{tag}]")
        assert_identical_across_ranks(tensor, f"{name}[{tag}]")
    assert_route_ids_valid(step.route_ids, DRAFT_TOKENS)
    assert_identical_across_ranks(step.route_ids, f"route_ids[{tag}]")
    row = step.route_ids.cpu()[0].tolist()
    designed = moe_mxfp8_designed_route_set(case)
    if designed is not None:
        assert set(row) == designed, f"route_ids[{tag}]: {row} != {sorted(designed)}"
    if case == 7:
        assert MOE_MXFP8_SATURATED_EXPERT in row, f"route_ids[{tag}]: {row} lack the saturated expert"
    if case == 1:
        assert bool((step.hidden_states == 0).all()), f"hidden_states[{tag}] of the zero row is not zero"
        assert torch.equal(step.output, step.residual_out), f"output[{tag}] != residual_out for the zero row"


@pytest.mark.parametrize("case", MOE_MXFP8_CASES, ids=lambda case: f"case{case}")
def test_moe_mxfp8_draft_step_timing(
    tp16: Tp16Context, timing_samples: int, graph_launches: int, case: int
) -> None:
    from inference.high_tps.msa_v2.tp16.moe_mxfp8_q1 import MoeMxfp8DraftDecodeTp16Wrapper

    label = f"MoeMxfp8Draft case={case}"
    step = make_moe_mxfp8_step_inputs(
        tp16.device, seed=STEP_SEED + case, case=case, tokens=DRAFT_TOKENS
    )
    wrappers: list[MoeMxfp8DraftDecodeTp16Wrapper] = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, label):
            for weight_set in range(WEIGHT_SETS):
                weights = make_moe_mxfp8_weights(
                    tp16.device,
                    seed=WEIGHT_SEED + 100 * weight_set,
                    rank=tp16.rank,
                    case=case,
                )
                wrapper = MoeMxfp8DraftDecodeTp16Wrapper()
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

            # One closure per weight set; all of them write the same output buffers.
            steps = [
                lambda w=wrapper: w.run(step.attn_out, step.residual, **step.run_kwargs())
                for wrapper in wrappers
            ]
            graphs = []
            for index, run_step in enumerate(steps):
                graphs.append(capture_graph(run_step))
                _check_outputs(step, case, f"{label} eager set {index}")

            # Headline: steady-state graph of graph_launches calls rotating over the sets.
            steady_graph = capture_rotating_graph(steps, launches=graph_launches)
            steady = time_rotating_graph(
                steady_graph,
                launches=graph_launches,
                warmup=WARMUP_REPLAYS,
                samples=timing_samples,
            )
            _check_outputs(step, case, f"{label} steady replay")

            # Secondary: single-launch graphs replayed round-robin.
            dist.barrier()
            launch = time_graph_replays(
                graphs, warmup=WARMUP_REPLAYS, samples=timing_samples
            )
            _check_outputs(step, case, f"{label} single-launch replay")

            steady_rows = gather_to_rank0(steady)
            launch_rows = gather_to_rank0(launch.as_dict())
            if steady_rows is not None:
                print(format_timing_report(label, steady_rows, launch_rows))
    finally:
        for wrapper in wrappers:
            wrapper.close()
        torch.cuda.synchronize()
