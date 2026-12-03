"""Per-step timing of the TP16 Indexer + Attention decode layer on 16 SM103 GPUs.

For every tested history length ``P`` each rank plans eight independent weight sets, each
paired with its own decode-step inputs and KV cache, and checks the eager outputs of
each. The headline metric is the steady-state per-call latency of one CUDA graph holding
128 consecutive ``run()`` calls that rotate over the eight sets (call ``i`` uses set
``i % 8``); the secondary metric times single-launch graph replays. The outputs must be
finite and byte-identical on all ranks; no numerical reference is evaluated here.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    INDEXER_ATTENTION_PAST_VALUES,
    STEP_DEADLINE_SECONDS,
    Tp16Context,
    WARMUP_REPLAYS,
    WEIGHT_SETS,
    WORLD_SIZE,
    assert_finite,
    assert_identical_across_ranks,
    cache_capacity_for,
    capture_graph,
    capture_rotating_graph,
    deadline,
    format_timing_report,
    gather_to_rank0,
    make_indexer_attention_step_inputs,
    make_indexer_attention_weights,
    time_graph_replays,
    time_rotating_graph,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 1701
WEIGHT_SEED = 2401


def _check_outputs(step, tag: str) -> None:
    assert_finite(step.attn_out, f"attn_out[{tag}]")
    assert_finite(step.residual_out, f"residual_out[{tag}]")
    assert_identical_across_ranks(step.attn_out, f"attn_out[{tag}]")
    assert_identical_across_ranks(step.residual_out, f"residual_out[{tag}]")


@pytest.mark.parametrize("past", INDEXER_ATTENTION_PAST_VALUES, ids=lambda past: f"P{past}")
def test_indexer_attention_decode_step_timing(
    tp16: Tp16Context, timing_samples: int, graph_launches: int, past: int
) -> None:
    from inference.high_tps.msa_v2.tp16.indexer_attention import IndexerAttentionDecodeTp16Wrapper

    capacity = cache_capacity_for(past)
    label = f"P={past}"
    wrappers: list[IndexerAttentionDecodeTp16Wrapper] = []
    inputs = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"IndexerAttn {label}"):
            for weight_set in range(WEIGHT_SETS):
                seed = WEIGHT_SEED + 100 * weight_set + tp16.rank
                weights = make_indexer_attention_weights(tp16.rank, tp16.device, seed=seed)
                wrapper = IndexerAttentionDecodeTp16Wrapper()
                wrapper.plan(
                    rank=tp16.rank,
                    world_size=WORLD_SIZE,
                    device=tp16.device,
                    cache_capacity=capacity,
                    **weights,
                )
                wrappers.append(wrapper)
                del weights
                inputs.append(
                    make_indexer_attention_step_inputs(
                        tp16.rank,
                        tp16.device,
                        past=past,
                        seed=STEP_SEED + WEIGHT_SETS * past + weight_set,
                    )
                )
            torch.cuda.synchronize()
            dist.barrier()

            # One closure per set: its own weights, decode-step inputs and KV cache.
            steps = [
                lambda w=wrapper, s=step: w.run(s.x, s.residual, **s.run_kwargs())
                for wrapper, step in zip(wrappers, inputs)
            ]
            graphs = []
            for index, run_step in enumerate(steps):
                graphs.append(capture_graph(run_step))
                _check_outputs(inputs[index], f"{label} eager set {index}")

            # Headline: steady-state graph of graph_launches calls rotating over the sets.
            steady_graph = capture_rotating_graph(steps, launches=graph_launches)
            steady = time_rotating_graph(
                steady_graph,
                launches=graph_launches,
                warmup=WARMUP_REPLAYS,
                samples=timing_samples,
            )
            for index, step in enumerate(inputs):
                _check_outputs(step, f"{label} steady replay set {index}")

            # Secondary: single-launch graphs replayed round-robin.
            dist.barrier()
            launch = time_graph_replays(
                graphs, warmup=WARMUP_REPLAYS, samples=timing_samples
            )
            for index, step in enumerate(inputs):
                _check_outputs(step, f"{label} single-launch replay set {index}")

            steady_rows = gather_to_rank0(steady)
            launch_rows = gather_to_rank0(launch.as_dict())
            if steady_rows is not None:
                print(format_timing_report(f"IndexerAttn {label}", steady_rows, launch_rows))
    finally:
        for wrapper in wrappers:
            wrapper.close()
        torch.cuda.synchronize()
