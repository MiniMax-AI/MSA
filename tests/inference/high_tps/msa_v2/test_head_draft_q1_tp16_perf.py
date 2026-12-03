"""Per-step timing of the TP16 draft-step head on 16 SM103 GPUs.

For every fixture case every rank plans eight independent lm_head shards and checks the eager
outputs of each. The headline metric is the steady-state per-call latency of one CUDA graph
holding 128 consecutive ``run()`` calls that rotate over the eight shards (call ``i`` uses
shard ``i % 8``); the secondary metric times single-launch graph replays. The outputs must be
finite and byte-identical on all ranks; ``token`` and ``top_logit`` must match the planted
design of the selected row and ``hidden_norm`` a BF16 RMSNorm reference within one BF16
rounding step. Every case also sweeps ``row_sel`` over all eight candidate rows through the
device word, eagerly and in the captured graph replayed with the word changed, and a
separate test replays one planned state 1024 times in a row (every call resets and re-arms the
kernel's rank-wide argmax word, and the exchange banks alternate every call).

The fixture cases plant lm_head rows so that the argmax of every candidate row is known (a
logit of about 8 against a natural maximum of about 5): every row planted with ``row_sel = 1 +
seed mod 8`` (0), ``row_sel = 8`` (1), ``row_sel = 1`` (2), exact logit ties at several ids where
the smaller id must win (3), natural logits without plants (4), and an all-zero selected row
(argmax id 0) next to a row scaled by 2^-40 (5).
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    HEAD_DRAFT_CASES,
    HEAD_DRAFT_LONG_REPLAY_LAUNCHES,
    HEAD_DRAFT_ROWS,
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
    head_draft_normalized_rows,
    make_head_draft_step_inputs,
    make_head_draft_weights,
    time_graph_replays,
    time_rotating_graph,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 7501
WEIGHT_SEED = 8401
PLANT_LOGIT_TOLERANCE = 0.25
NORM_RTOL = 2.0**-6
OUTPUT_NAMES = ("token", "hidden_norm", "top_logit")


def _check_outputs(step, tag: str, row: int | None = None) -> None:
    row = step.selected_row if row is None else row
    for name in OUTPUT_NAMES:
        tensor = getattr(step, name)
        assert_finite(tensor, f"{name}[{tag}]")
        assert_identical_across_ranks(tensor, f"{name}[{tag}]")
    token = int(step.token.cpu()[0])
    assert 0 <= token < HEAD_VOCAB, f"token[{tag}] {token} out of range"
    expected = int(step.expected_token[row])
    if expected >= 0:
        assert token == expected, f"token[{tag}] {token} differs from the planted design {expected} of row {row}"
    top_logit = float(step.top_logit.cpu()[0])
    if step.planted[row] >= 0:
        assert abs(top_logit - HEAD_PLANT_LOGIT) <= PLANT_LOGIT_TOLERANCE, (
            f"top_logit[{tag}] {top_logit} of the planted row {row} is not about {HEAD_PLANT_LOGIT}"
        )
    if row == step.zero_row:
        assert top_logit == 0.0, f"top_logit[{tag}] {top_logit} of the all-zero row is not zero"
        assert float(step.hidden_norm.float().abs().max()) == 0.0, f"hidden_norm[{tag}] of the all-zero row is not zero"
    reference = head_draft_normalized_rows(step)[row : row + 1].float()
    delta = (step.hidden_norm.float() - reference).abs()
    assert bool((delta <= NORM_RTOL * reference.abs()).all()), f"hidden_norm[{tag}] outside the BF16 band"


def _snapshot(step) -> dict[str, torch.Tensor]:
    return {name: getattr(step, name).clone() for name in OUTPUT_NAMES}


def _poison(step) -> None:
    """Outputs to NaN / -1, so that a missing write is visible."""

    step.token.fill_(-1)
    step.hidden_norm.fill_(float("nan"))
    step.top_logit.fill_(float("nan"))


def _assert_same(step, reference: dict[str, torch.Tensor], tag: str) -> None:
    torch.cuda.synchronize()
    for name in OUTPUT_NAMES:
        assert torch.equal(getattr(step, name), reference[name]), f"{name}[{tag}] differs from the eager call"


def _sweep_row_sel(step, run_step, graph: torch.cuda.CUDAGraph, label: str) -> None:
    """Select every candidate row through the device word: eager call and replay of the captured graph."""

    for value in range(1, HEAD_DRAFT_ROWS + 1):
        step.row_sel.fill_(value)
        run_step()
        torch.cuda.synchronize()
        _check_outputs(step, f"{label} row_sel={value} eager", row=value - 1)
        eager = _snapshot(step)
        _poison(step)
        graph.replay()
        _assert_same(step, eager, f"{label} row_sel={value} graph replay")
    step.row_sel.fill_(step.selected_row + 1)


@pytest.mark.parametrize("case", HEAD_DRAFT_CASES, ids=lambda case: f"case{case}")
def test_head_draft_step_timing(
    tp16: Tp16Context, timing_samples: int, graph_launches: int, case: int
) -> None:
    from inference.high_tps.msa_v2.tp16.head_draft_q1 import HeadDraftDecodeTp16Wrapper

    label = f"HeadDraft case={case}"
    step = make_head_draft_step_inputs(tp16.device, seed=STEP_SEED + case, case=case)
    wrappers: list[HeadDraftDecodeTp16Wrapper] = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, label):
            for weight_set in range(WEIGHT_SETS):
                weights = make_head_draft_weights(
                    tp16.device,
                    seed=WEIGHT_SEED + 100 * weight_set,
                    rank=tp16.rank,
                    step=step,
                )
                wrapper = HeadDraftDecodeTp16Wrapper()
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
                lambda w=wrapper: w.run(step.x, step.residual, step.row_sel, **step.run_kwargs())
                for wrapper in wrappers
            ]
            graphs = []
            for index, run_step in enumerate(steps):
                graphs.append(capture_graph(run_step))
                _check_outputs(step, f"{label} eager set {index}")

            # Every candidate row through the device word (eager and captured graph) on set 0.
            _sweep_row_sel(step, steps[0], graphs[0], label)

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


def test_head_draft_single_state_long_replay(tp16: Tp16Context) -> None:
    """One planned state replayed 1024 times in a row reproduces the eager call byte for byte.

    A graph of 1024 consecutive ``run()`` calls of the same wrapper, then a one-call graph
    replayed 1024 times, then one more eager call: every variant must leave the outputs
    byte-identical to the first eager call (the kernel's rank-wide argmax word is reset and
    re-armed by every call; the two exchange banks alternate every call).
    """

    from inference.high_tps.msa_v2.tp16.head_draft_q1 import HeadDraftDecodeTp16Wrapper

    label = "HeadDraft long replay"
    step = make_head_draft_step_inputs(tp16.device, seed=STEP_SEED + 50, case=0)
    wrapper = HeadDraftDecodeTp16Wrapper()
    try:
        with deadline(STEP_DEADLINE_SECONDS, label):
            weights = make_head_draft_weights(tp16.device, seed=WEIGHT_SEED + 5000, rank=tp16.rank, step=step)
            wrapper.plan(rank=tp16.rank, world_size=WORLD_SIZE, device=tp16.device, **weights)
            del weights
            torch.cuda.synchronize()
            dist.barrier()

            def run_step() -> None:
                wrapper.run(step.x, step.residual, step.row_sel, **step.run_kwargs())

            run_step()
            torch.cuda.synchronize()
            _check_outputs(step, f"{label} eager")
            eager = _snapshot(step)

            launches = HEAD_DRAFT_LONG_REPLAY_LAUNCHES
            long_graph = capture_rotating_graph([run_step], launches=launches)
            _poison(step)
            torch.cuda.synchronize()
            long_graph.replay()
            _assert_same(step, eager, f"{label} graph of {launches} calls")
            del long_graph

            single = capture_graph(run_step)
            _poison(step)
            torch.cuda.synchronize()
            for _ in range(launches):
                single.replay()
            _assert_same(step, eager, f"{label} one-call graph x {launches}")

            _poison(step)
            run_step()
            _assert_same(step, eager, f"{label} eager after the replays")
            dist.barrier()
    finally:
        wrapper.close()
        torch.cuda.synchronize()
