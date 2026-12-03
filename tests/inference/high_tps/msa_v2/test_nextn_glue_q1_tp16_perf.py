"""Per-call timing of the single-token TP16 NextN glue on 16 SM103 GPUs.

For every fixture case every rank plans eight independent eh_proj slices (the embedding table
and the two Gemma weights are shared) and checks the eager output of each set. The headline
metric is the steady-state per-call latency of one CUDA graph holding 128 consecutive
``run()`` calls that rotate over the eight sets (call ``i`` uses set ``i % 8``); the secondary
metric times single-launch graph replays. The output must be finite, byte-identical on all
ranks and inside the BF16 band of an FP32 torch reference of the same computation (every
element equal to the reference or one of its two BF16 neighbours, or within 2^-10 of the row
RMS); the fraction of non-identical elements is reported.

The fixture cases run at two table sizes (200064 and 4096 rows) on the one draft row: the
Gaussian fixture (0) and four variants inside the data contract: the last table row as the id
(1), the row at position 0 (2), an all-zero hidden row (3), and ``1 + gamma`` exactly zero on
every seventh / eleventh channel (4).
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    DRAFT_TOKENS,
    NEXTN_GLUE_CASES,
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
    make_nextn_glue_step_inputs,
    make_nextn_glue_weights,
    nextn_glue_band_check,
    nextn_glue_reference,
    time_graph_replays,
    time_rotating_graph,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 9701
WEIGHT_SEED = 9801


def _check_output(step, tag: str, reference: torch.Tensor | None = None) -> None:
    assert_finite(step.h, f"h[{tag}]")
    assert_identical_across_ranks(step.h, f"h[{tag}]")
    if reference is not None:
        stats = nextn_glue_band_check(reference, step.h)
        assert stats["outside"] == 0, f"h[{tag}] outside the BF16 band: {stats}"
        if dist.get_rank() == 0:
            print(
                f"{tag}: {stats['nonidentical']} of {stats['elements']} elements differ from the FP32 reference "
                f"({stats['adjacent_only']} adjacent, {stats['near_zero_only']} below the row floor), "
                f"max abs error {stats['max_abs_error']:.6f}"
            )


@pytest.mark.parametrize("vocab,case", NEXTN_GLUE_CASES, ids=lambda value: f"v{value}" if value > 4 else f"case{value}")
def test_nextn_glue_draft_step_timing(
    tp16: Tp16Context, timing_samples: int, graph_launches: int, vocab: int, case: int
) -> None:
    from inference.high_tps.msa_v2.tp16.nextn_glue_q1 import NextnGlueDraftDecodeTp16Wrapper

    label = f"NextnGlueDraft V={vocab} case={case}"
    step = make_nextn_glue_step_inputs(
        tp16.device, seed=STEP_SEED + case, vocab=vocab, case=case, tokens=DRAFT_TOKENS
    )
    wrappers: list[NextnGlueDraftDecodeTp16Wrapper] = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, label):
            references = []
            for weight_set in range(WEIGHT_SETS):
                weights = make_nextn_glue_weights(
                    tp16.device,
                    seed=WEIGHT_SEED + 100 * weight_set,
                    rank=tp16.rank,
                    step=step,
                )
                references.append(nextn_glue_reference(step, weights["eh_proj_shard"]))
                wrapper = NextnGlueDraftDecodeTp16Wrapper()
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

            # One closure per weight set; all of them write the same output buffer.
            steps = [
                lambda w=wrapper: w.run(step.tokens, step.prev_hidden, step.positions, **step.run_kwargs())
                for wrapper in wrappers
            ]
            graphs = []
            for index, run_step in enumerate(steps):
                graphs.append(capture_graph(run_step))
                _check_output(step, f"{label} eager set {index}", references[index])

            # Headline: steady-state graph of graph_launches calls rotating over the sets.
            steady_graph = capture_rotating_graph(steps, launches=graph_launches)
            steady = time_rotating_graph(
                steady_graph,
                launches=graph_launches,
                warmup=WARMUP_REPLAYS,
                samples=timing_samples,
            )
            _check_output(step, f"{label} steady replay", references[(graph_launches - 1) % WEIGHT_SETS])

            # Secondary: single-launch graphs replayed round-robin.
            dist.barrier()
            launch = time_graph_replays(
                graphs, warmup=WARMUP_REPLAYS, samples=timing_samples
            )
            _check_output(step, f"{label} single-launch replay")

            steady_rows = gather_to_rank0(steady)
            launch_rows = gather_to_rank0(launch.as_dict())
            if steady_rows is not None:
                print(format_timing_report(label, steady_rows, launch_rows))
    finally:
        for wrapper in wrappers:
            wrapper.close()
        torch.cuda.synchronize()
