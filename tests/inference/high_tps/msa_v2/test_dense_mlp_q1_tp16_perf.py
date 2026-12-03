"""Per-step timing of the single-token TP16 dense MLP decode layer on 16 SM103 GPUs.

For every fixture case every rank plans eight independent weight sets and checks the eager
outputs of each on the one input row. The headline metric is the steady-state per-call
latency of one CUDA graph holding 128 consecutive ``run()`` calls that rotate over the eight
sets (call ``i`` uses set ``i % 8``); the secondary metric times single-launch graph replays.
The outputs must be finite and byte-identical on all ranks; no numerical reference is
evaluated here.

The fixture cases are those of the eight-token dense MLP test applied to the one row: the
Gaussian layer inputs and weights (case 0) and four variants inside the data contract: an
all-zero row (1), gate / up scales four times larger so that the activation clamps are active
(2), a row scaled by 2^-40 so that its norm statistic is dominated by epsilon (3), and every
fourth MXFP8 weight group zero (4).
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    DENSE_MLP_CASES,
    DRAFT_TOKENS,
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
    make_dense_mlp_step_inputs,
    make_dense_mlp_weights,
    time_graph_replays,
    time_rotating_graph,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 7501
WEIGHT_SEED = 8401


def _check_outputs(step, tag: str) -> None:
    for name in ("hidden_states", "residual_out", "output"):
        tensor = getattr(step, name)
        assert_finite(tensor, f"{name}[{tag}]")
        assert_identical_across_ranks(tensor, f"{name}[{tag}]")


@pytest.mark.parametrize("case", DENSE_MLP_CASES, ids=lambda case: f"case{case}")
def test_dense_mlp_single_token_step_timing(
    tp16: Tp16Context, timing_samples: int, graph_launches: int, case: int
) -> None:
    from inference.high_tps.msa_v2.tp16.dense_mlp_q1 import DenseMlpDecodeQ1Tp16Wrapper

    label = f"DenseMlp single case={case}"
    step = make_dense_mlp_step_inputs(
        tp16.device, seed=STEP_SEED + case, case=case, tokens=DRAFT_TOKENS
    )
    wrappers: list[DenseMlpDecodeQ1Tp16Wrapper] = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, label):
            for weight_set in range(WEIGHT_SETS):
                weights = make_dense_mlp_weights(
                    tp16.device,
                    seed=WEIGHT_SEED + 100 * weight_set,
                    rank=tp16.rank,
                    case=case,
                )
                wrapper = DenseMlpDecodeQ1Tp16Wrapper()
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
