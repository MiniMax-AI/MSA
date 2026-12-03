"""Per-step timing of the TP16 MXFP8 MoE decode layer on 16 SM103 GPUs.

For every fixture case every rank plans eight independent weight sets and checks the eager
outputs of each. The headline metric is the steady-state per-call latency of one CUDA
graph holding 128 consecutive ``run()`` calls that rotate over the eight sets (call ``i``
uses set ``i % 8``); the secondary metric times single-launch graph replays. Every call
of this test uses the plain launch form (``programmatic=False``): the module's default
launch form is meant for the attention node of the same layer, and here one MoE call
follows another directly on the stream. The outputs
must be finite and byte-identical on all ranks, the selected expert ids must be valid, and
the designed cases must select their designed experts; no numerical reference is evaluated
here.

The fixture cases are the Gaussian layer inputs and weights (case 0) and seven variants
inside the data contract: an all-zero token row (1, its ``hidden_states`` row must be
zero), gate / up scales four times larger so that the activation clamps are active (2), a
token row scaled by 2^-40 so that its norm statistic is dominated by epsilon (3), every
fourth MXFP8 weight group zero (4), four experts selected by every token (5), an exact
routing tie for the fourth slot that the smaller expert id must win (6), and saturated
E4M3 codes together with the smallest scale byte and a 2^41 input spike (7). Every case
also hands ``run()`` a plan receipt of another weight page format (and one without a
format) and a 16-byte misaligned output view, and requires both rejections before any
launch.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    HIDDEN,
    MOE_MXFP8_CASES,
    STEP_DEADLINE_SECONDS,
    TOKENS,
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

STEP_SEED = 5301
WEIGHT_SEED = 6201
MISALIGNED_ELEMENTS = 4  # 8 bytes past a 16-byte boundary: contiguous, right shape, wrong alignment


def _check_outputs(step, case: int, tag: str) -> None:
    for name in ("hidden_states", "residual_out", "output"):
        tensor = getattr(step, name)
        assert_finite(tensor, f"{name}[{tag}]")
        assert_identical_across_ranks(tensor, f"{name}[{tag}]")
    assert_route_ids_valid(step.route_ids)
    assert_identical_across_ranks(step.route_ids, f"route_ids[{tag}]")
    designed = moe_mxfp8_designed_route_set(case)
    if designed is not None:
        for token, row in enumerate(step.route_ids.cpu().tolist()):
            assert set(row) == designed, f"route_ids[{tag}] token {token}: {row} != {sorted(designed)}"
    if case == 1:
        assert bool((step.hidden_states[0] == 0).all()), f"hidden_states[{tag}] row 0 of the zero input is not zero"
        assert torch.equal(step.output[0], step.residual_out[0]), f"output[{tag}] row 0 != residual_out row 0"


def _check_stale_receipt_rejected(wrapper, step) -> None:
    """A plan receipt of another module version (another weight page format, or none) is rejected before any launch."""
    state = wrapper._state  # noqa: SLF001 -- the receipt plan() returned; run() checks its page format
    # Bitwise snapshot: hidden_states may still be uninitialized here (torch.empty), and torch.equal on
    # BF16 values reports a NaN bit pattern as a difference even when the bytes are unchanged.
    before = step.hidden_states.view(torch.int16).clone()
    stale_receipts = (
        dict(state, page_format=state["page_format"] - 1),
        {key: value for key, value in state.items() if key != "page_format"},
    )
    for stale in stale_receipts:
        try:
            wrapper._extension.run(  # noqa: SLF001
                stale, step.attn_out, step.residual, step.hidden_states, step.residual_out, step.output, step.route_ids, False
            )
        except RuntimeError as error:
            assert "page format" in str(error), f"unexpected rejection of a stale receipt: {error}"
        else:
            raise AssertionError("run() accepted a plan receipt of another weight page format")
    torch.cuda.synchronize()
    assert torch.equal(step.hidden_states.view(torch.int16), before), "a rejected run() call wrote hidden_states"


def _check_misaligned_output_rejected(wrapper, step) -> None:
    """A 16-byte misaligned output view is refused before any launch (the kernel moves the rows with 16-byte accesses)."""
    pool = torch.empty(TOKENS * HIDDEN + 2 * MISALIGNED_ELEMENTS, dtype=torch.bfloat16, device=step.hidden_states.device)
    misaligned = pool[MISALIGNED_ELEMENTS:MISALIGNED_ELEMENTS + TOKENS * HIDDEN].view(TOKENS, HIDDEN)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 == 2 * MISALIGNED_ELEMENTS, "the probe view is not misaligned as designed"
    before = step.hidden_states.view(torch.int16).clone()
    positional = [step.attn_out, step.residual, step.hidden_states, step.residual_out, step.output, step.route_ids, False]
    for name, index in (("hidden_states", 2), ("residual_out", 3), ("output", 4)):
        kwargs = step.run_kwargs()
        kwargs[name] = misaligned
        kwargs["programmatic"] = False
        try:
            wrapper.run(step.attn_out, step.residual, **kwargs)  # the wrapper's own check
        except ValueError as error:
            assert "16-byte" in str(error), f"unexpected rejection of a misaligned {name}: {error}"
        else:
            raise AssertionError(f"run() accepted a misaligned {name}")
        args = list(positional)
        args[index] = misaligned
        try:
            wrapper._extension.run(wrapper._state, *args)  # noqa: SLF001 -- the binding's check, wrapper bypassed
        except RuntimeError as error:
            assert "16-byte" in str(error), f"unexpected rejection of a misaligned {name} by the binding: {error}"
        else:
            raise AssertionError(f"the binding accepted a misaligned {name}")
    torch.cuda.synchronize()
    assert torch.equal(step.hidden_states.view(torch.int16), before), "a rejected run() call wrote hidden_states"


@pytest.mark.parametrize("case", MOE_MXFP8_CASES, ids=lambda case: f"case{case}")
def test_moe_mxfp8_decode_step_timing(
    tp16: Tp16Context, timing_samples: int, graph_launches: int, case: int
) -> None:
    from inference.high_tps.msa_v2.tp16.moe_mxfp8_q8 import MoeMxfp8DecodeTp16Wrapper

    label = f"MoeMxfp8 case={case}"
    step = make_moe_mxfp8_step_inputs(tp16.device, seed=STEP_SEED + case, case=case)
    wrappers: list[MoeMxfp8DecodeTp16Wrapper] = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, label):
            for weight_set in range(WEIGHT_SETS):
                weights = make_moe_mxfp8_weights(
                    tp16.device,
                    seed=WEIGHT_SEED + 100 * weight_set,
                    rank=tp16.rank,
                    case=case,
                )
                wrapper = MoeMxfp8DecodeTp16Wrapper()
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
                lambda w=wrapper: w.run(step.attn_out, step.residual, programmatic=False, **step.run_kwargs())
                for wrapper in wrappers
            ]
            graphs = []
            for index, run_step in enumerate(steps):
                graphs.append(capture_graph(run_step))
                _check_outputs(step, case, f"{label} eager set {index}")
            _check_stale_receipt_rejected(wrappers[0], step)
            _check_misaligned_output_rejected(wrappers[0], step)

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
