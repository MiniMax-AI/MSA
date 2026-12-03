"""Correctness and per-step timing of the 8-rank verify-step head (``HeadVerifyDecodeTp8Wrapper``) on 8 SM103 GPUs.

The 8-rank form holds 25008 lm_head rows per rank: its rank-local keys carry a 15-bit local id (the 16-rank form's 14
bits would alias the rows above 16383). Every fixture case of the 16-rank test runs here with ``world_size = 8`` plus case
8, which plants every row near the top of a shard (local ids above 16383) and ties ids at the shard edges (the last id of
rank 0 against the first of rank 1; 16383 against 16384; the last two ids of the vocabulary). The checks of the 16-rank
test apply (finite outputs, byte-identical on all ranks, planted argmax and logit, the accept rule, the norm band) and
every case is further compared with a torch reference of the argmax computed from the kernel's own normalized rows: the
kernel's pick must be within two BF16 units of the reference maximum, and equal to the reference id whenever the
reference's margin over the runner-up exceeds that. The timing metrics are those of the 16-rank test.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    HEAD_CASES_TP8,
    HEAD_PLANT_LOGIT,
    HEAD_VOCAB,
    STEP_DEADLINE_SECONDS,
    Tp16Context,
    WARMUP_REPLAYS,
    WEIGHT_SETS,
    assert_finite,
    assert_identical_across_ranks,
    capture_graph,
    capture_rotating_graph,
    deadline,
    format_timing_report,
    gather_to_rank0,
    head_verify_chain_accept,
    head_verify_normalized_rows,
    head_vocab_shard,
    make_head_verify_step_inputs,
    make_head_verify_weights,
    time_graph_replays,
    time_rotating_graph,
)
from tests.inference.high_tps.msa_v2.conftest import require_world

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

WORLD = 8
STEP_SEED = 7401
WEIGHT_SEED = 8301
PLANT_LOGIT_TOLERANCE = 0.25
NORM_RTOL = 2.0**-6
REFERENCE_ULPS = 2.0  # FP32 accumulation order of the lm_head GEMV: one BF16 rounding of the logits
LOCAL_ID_EDGE = 16384  # the first local id a 14-bit field cannot hold


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    mag = x.abs().to(torch.float32).clamp(min=2.0**-120)
    return torch.exp2(torch.floor(torch.log2(mag)) - 7.0)


def _reference_argmax(hidden_norm: torch.Tensor, shard: torch.Tensor, rank: int) -> dict[str, torch.Tensor]:
    """The global argmax of the BF16 logits of ``hidden_norm`` (the kernel's rows) against every rank's shard.

    Returns per row the maximum, its id (the smallest id among equal maxima), the largest value of another id and
    the reference values of every id as this rank's ``local`` logits (for the picked ids). Collective.
    """

    rows = head_vocab_shard(WORLD)
    logits = (hidden_norm.float() @ shard.float().T).to(torch.bfloat16).float()  # [8, rows]
    ids = torch.arange(rows, device=logits.device, dtype=torch.float32) + rank * rows
    valid = ids < HEAD_VOCAB
    logits = torch.where(valid[None, :], logits, torch.full_like(logits, float("-inf")))
    top = torch.topk(logits, 2, dim=1)
    local = torch.stack([top.values[:, 0], top.indices[:, 0].to(torch.float32) + rank * rows, top.values[:, 1]], dim=1)
    gathered = torch.empty(WORLD, local.shape[0], 3, dtype=torch.float32, device=logits.device)
    dist.all_gather_into_tensor(gathered, local.contiguous())
    best, second, best_id = [], [], []
    for row in range(local.shape[0]):
        values = gathered[:, row, 0]
        winner = int(torch.argmax(values))  # the smallest rank among equal maxima = the smallest id
        others = torch.cat([values[torch.arange(WORLD, device=values.device) != winner], gathered[winner, row, 2:3]])
        best.append(values[winner])
        best_id.append(gathered[winner, row, 1])
        second.append(others.max())
    return {"best": torch.stack(best), "best_id": torch.stack(best_id).to(torch.int64), "second": torch.stack(second),
            "logits": logits}


def _picked_values(logits: torch.Tensor, predict: torch.Tensor, rank: int) -> torch.Tensor:
    """The reference logit of every row's picked id (this rank fills the ids of its shard; summed across ranks)."""

    rows = head_vocab_shard(WORLD)
    mine = torch.zeros(predict.shape[0], dtype=torch.float32, device=logits.device)
    for row in range(predict.shape[0]):
        pick = int(predict[row])
        if rank * rows <= pick < (rank + 1) * rows:
            mine[row] = logits[row, pick - rank * rows]
    dist.all_reduce(mine)
    return mine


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


def _check_reference(step, shard: torch.Tensor, rank: int, tag: str) -> int:
    """The kernel's argmax against the torch reference on the kernel's normalized rows; returns the confident rows."""

    ref = _reference_argmax(step.hidden_norm, shard, rank)
    picked = _picked_values(ref["logits"], step.target_predict, rank)
    tol = REFERENCE_ULPS * _bf16_ulp(ref["best"])
    confident = 0
    for row in range(step.target_predict.shape[0]):
        pick = int(step.target_predict[row])
        assert float(picked[row]) >= float(ref["best"][row] - tol[row]), (
            f"{tag} row {row}: pick {pick} (reference logit {float(picked[row])}) vs maximum {float(ref['best'][row])}"
            f" at id {int(ref['best_id'][row])}"
        )
        top = float(step.top_logit[row])
        assert abs(top - float(picked[row])) <= float(tol[row]), (
            f"{tag} row {row}: top_logit {top} vs the reference logit {float(picked[row])} of id {pick}"
        )
        if float(ref["best"][row] - ref["second"][row]) > float(tol[row]):
            confident += 1
            assert pick == int(ref["best_id"][row]), f"{tag} row {row}: pick {pick} vs the clear maximum {int(ref['best_id'][row])}"
    return confident


@pytest.mark.parametrize("case", HEAD_CASES_TP8, ids=lambda case: f"case{case}")
def test_head_verify_tp8_step(tp16: Tp16Context, timing_samples: int, graph_launches: int, case: int) -> None:
    from inference.high_tps.msa_v2.head_verify_q8 import HeadVerifyDecodeTp8Wrapper

    require_world(tp16, WORLD)
    label = f"HeadVerify TP8 case={case}"
    step = make_head_verify_step_inputs(tp16.device, seed=STEP_SEED + case, case=case, world_size=WORLD)
    rows = head_vocab_shard(WORLD)
    if case == 8:
        assert max(gid % rows for gid in step.planted) >= LOCAL_ID_EDGE, "case 8 must plant local ids above 16383"
    wrappers: list[HeadVerifyDecodeTp8Wrapper] = []
    shards: list[torch.Tensor] = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, label):
            for weight_set in range(WEIGHT_SETS):
                weights = make_head_verify_weights(
                    tp16.device, seed=WEIGHT_SEED + 100 * weight_set, rank=tp16.rank, step=step, world_size=WORLD
                )
                wrapper = HeadVerifyDecodeTp8Wrapper()
                wrapper.plan(rank=tp16.rank, world_size=WORLD, device=tp16.device, **weights)
                assert wrapper.world_size == WORLD
                wrappers.append(wrapper)
                shards.append(weights["lm_head_shard"])
                del weights
            torch.cuda.synchronize()
            dist.barrier()

            steps = [
                lambda w=wrapper: w.run(
                    step.hidden, step.residual, step.draft_tokens, step.accept_override, **step.run_kwargs()
                )
                for wrapper in wrappers
            ]
            graphs = []
            confident = []
            for index, run_step in enumerate(steps):
                graphs.append(capture_graph(run_step))
                _check_outputs(step, f"{label} eager set {index}")
                confident.append(_check_reference(step, shards[index], tp16.rank, f"{label} set {index}"))

            steady_graph = capture_rotating_graph(steps, launches=graph_launches)
            steady = time_rotating_graph(steady_graph, launches=graph_launches, warmup=WARMUP_REPLAYS, samples=timing_samples)
            _check_outputs(step, f"{label} steady replay")

            dist.barrier()
            launch = time_graph_replays(graphs, warmup=WARMUP_REPLAYS, samples=timing_samples)
            _check_outputs(step, f"{label} single-launch replay")

            steady_rows = gather_to_rank0(steady)
            launch_rows = gather_to_rank0(launch.as_dict())
            if steady_rows is not None:
                print(format_timing_report(label, steady_rows, launch_rows))
                print(f"{label:<20} reference argmax: {sum(confident)}/{8 * WEIGHT_SETS} rows with a clear maximum, all matched")
    finally:
        for wrapper in wrappers:
            wrapper.close()
        torch.cuda.synchronize()
