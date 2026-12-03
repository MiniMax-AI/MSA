"""Per-step timing of the single-token TP16 dense attention decode layer on 16 SM103 GPUs.

For every tested history length ``P`` each rank plans eight independent weight sets, each
paired with its own one-row decode-step inputs and K / V caches, and checks the eager outputs
of each. The headline metric is the steady-state per-call latency of one CUDA graph holding
128 consecutive ``run()`` calls that rotate over the eight sets (call ``i`` uses set
``i % 8``); the secondary metric times single-launch graph replays. The outputs must be
finite and byte-identical on all ranks; no numerical reference is evaluated here.

The history lengths are those of the indexer-attention tests plus the boundary at which
the single-token attention body switches from its short form to its long form (37887 /
37888). The device-readable ``past`` form (int32 ``[1]`` tensor + ``past_max``), which
selects the body on the device, must reproduce the int form's outputs and caches
byte-identically at every history length.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    DENSE_ATTENTION_Q1_PAST_VALUES,
    DRAFT_TOKENS,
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
    make_dense_attention_step_inputs,
    make_dense_attention_weights,
    time_graph_replays,
    time_rotating_graph,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 5301
WEIGHT_SEED = 6401


def _check_outputs(step, tag: str) -> None:
    assert_finite(step.attn_out, f"attn_out[{tag}]")
    assert_finite(step.residual_out, f"residual_out[{tag}]")
    for name in ("attn_out", "residual_out", "xq", "xq_scales"):
        assert_identical_across_ranks(getattr(step, name), f"{name}[{tag}]")


@pytest.mark.parametrize("past", DENSE_ATTENTION_Q1_PAST_VALUES, ids=lambda past: f"P{past}")
def test_dense_attention_single_token_step_timing(
    tp16: Tp16Context, timing_samples: int, graph_launches: int, past: int
) -> None:
    from inference.high_tps.msa_v2.tp16.dense_attention_q1 import DenseAttentionDecodeQ1Tp16Wrapper

    capacity = cache_capacity_for(past)
    label = f"P={past}"
    wrappers: list[DenseAttentionDecodeQ1Tp16Wrapper] = []
    inputs = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"DenseAttn single {label}"):
            for weight_set in range(WEIGHT_SETS):
                weights = make_dense_attention_weights(
                    tp16.device, seed=WEIGHT_SEED + 100 * weight_set, rank=tp16.rank
                )
                wrapper = DenseAttentionDecodeQ1Tp16Wrapper()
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
                    make_dense_attention_step_inputs(
                        tp16.rank,
                        tp16.device,
                        past=past,
                        seed=STEP_SEED + WEIGHT_SETS * past + weight_set,
                        tokens=DRAFT_TOKENS,
                    )
                )
            torch.cuda.synchronize()
            dist.barrier()

            # One closure per set: its own weights, one-row decode-step inputs and K / V caches.
            steps = [
                lambda w=wrapper, s=step: w.run(s.x, s.residual, **s.run_kwargs())
                for wrapper, step in zip(wrappers, inputs)
            ]
            graphs = []
            for index, run_step in enumerate(steps):
                graphs.append(capture_graph(run_step))
                _check_outputs(inputs[index], f"{label} eager set {index}")

            # Device-readable `past` (int32 [1] tensor + past_max) on fresh copies of set 0's
            # inputs: every output and both caches must be byte-identical to the int form.
            device_step = make_dense_attention_step_inputs(
                tp16.rank,
                tp16.device,
                past=past,
                seed=STEP_SEED + WEIGHT_SETS * past,
                tokens=DRAFT_TOKENS,
            )
            device_kwargs = device_step.run_kwargs()
            device_kwargs["past"] = torch.full(
                (1,), past, dtype=torch.int32, device=tp16.device
            )
            device_kwargs["past_max"] = past
            wrappers[0].run(device_step.x, device_step.residual, **device_kwargs)
            torch.cuda.synchronize()
            for name in ("attn_out", "residual_out", "xq", "xq_scales", "k_cache", "v_cache"):
                assert torch.equal(
                    getattr(device_step, name), getattr(inputs[0], name)
                ), f"{name}[{label}]: device-past form differs from the int form"
            del device_step, device_kwargs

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
                print(
                    format_timing_report(f"DenseAttn single {label}", steady_rows, launch_rows)
                )
    finally:
        for wrapper in wrappers:
            wrapper.close()
        torch.cuda.synchronize()
