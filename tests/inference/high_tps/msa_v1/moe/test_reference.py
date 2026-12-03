"""Check the non-mega MoE (TP8 behind Attention DP2 x TP4) against an independent reference and the mega MoE.

Every kernel, its boundaries and DP-imbalanced layouts, balanced and random routes, against the FP64-accumulation
reference with single-decision certificates (the mega MoE suite's checks); bitwise repeat; bitwise equality with the
mega MoE on the same weights and rows; one CUDA Graph over every kernel; request independence; edge cases; rejected
invalid usage (including calls of 2 to 6 requests). Run with eight single-node processes:
    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 \
        -m tests.inference.high_tps.msa_v1.moe.test_reference
"""

import argparse
import json
import logging
import os
import uuid
from datetime import timedelta

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1 import mega_moe, moe
from tests.inference.high_tps.msa_v1.mega_moe.reference import WORLD
from tests.inference.high_tps.msa_v1.mega_moe.test_reference import (
    Call,
    check,
    check_determinism,
    check_graph,
    check_request_independence,
    expect_error,
    timed_run,
)

logger = logging.getLogger(__name__)
Q = 8
# Every kernel, its boundaries and DP-imbalanced layouts (n_0, n_1).
LAYOUTS = [
    (1, 0), (0, 1), (4, 3), (1, 6), (7, 1), (1, 8), (5, 5), (8, 4), (8, 8), (15, 1), (9, 7), (16, 1), (9, 8),
    (10, 10), (12, 12), (14, 14), (16, 15), (16, 16), (17, 1), (17, 16), (18, 18), (22, 22), (26, 26), (30, 30),
    (32, 31), (1, 32), (32, 32),
]  # fmt: skip


def check_equals_mega(call, group, mega_context, label):
    """The output is bitwise equal to the mega MoE's on the same weights and rows."""
    runner = mega_moe.create_moe_dp2tp8_runner(
        weights=call.weights, tp_context=mega_context, routed_scaling_factor=call.runner.routed_scaling_factor
    )
    plan = runner.prepare(q_len=Q, requests=call.requests, hidden=call.hidden.clone(), residual=call.residual.clone())
    plan.output.fill_(float("nan"))
    call.plan.output.fill_(float("nan"))
    torch.cuda.synchronize()
    dist.barrier(group=group)
    plan.run()
    torch.cuda.synchronize()
    reference = plan.output.clone()
    dist.barrier(group=group)
    call.plan.run()
    torch.cuda.synchronize()
    equal = torch.equal(call.plan.output, reference)
    verdicts = [None] * WORLD
    dist.all_gather_object(verdicts, equal, group=group)
    if not all(verdicts):
        raise AssertionError(f"{label}: output differs from the mega MoE ({plan.kernel})")
    return {"case": label, "passed": True, "mega_kernel": plan.kernel}


def run_suite(group, rank, args):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    identifiers = ["moe-reference-" + uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(identifiers, src=dist.get_global_rank(group, 0), group=group)
    context = moe.create_moe_dp2tp8_context(group=group, group_id=identifiers[0])
    mega_context = mega_moe.create_moe_dp2tp8_context(group=group, group_id=identifiers[0] + "-mega")

    def call(requests, seed, **options):
        return Call(context, rank, requests, seed, create_runner=moe.create_moe_dp2tp8_runner, **options)

    results, kept = [], {}
    try:
        for index, requests in enumerate(LAYOUTS):
            for random_routes in (False, True):
                item = call(requests, args.seed + 37 * index + random_routes, random_routes=random_routes)
                label = item.label("_random" if random_routes else "_balanced")
                if item.plan.kernel != moe.select_kernel(*requests):
                    raise AssertionError(f"{label}: plan runs {item.plan.kernel}")
                item.plan.output.fill_(float("nan"))
                timed_run(item.plan, label)
                results.append(check(item, group, label, rank))
                results.append(check_equals_mega(item, group, mega_context, label + "_equals_mega"))
                if not random_routes:
                    results.append(check_determinism(item, label))
                    kept.setdefault(item.plan.kernel, item)
        calls = [kept[name] for name in moe.KERNELS]
        results.extend(check_graph(calls, group, rank, args.graph_replays))
        for item in calls[1:]:
            for request in (0, sum(item.requests) - 1):
                results.append(
                    check_request_independence(item, group, request, f"independence_{item.label()}_request_{request}")
                )
        for requests in ((8, 8), (16, 16), (32, 32)):
            tiny = call(requests, args.seed + 500, random_routes=False, routed_scaling_factor=2**-200)
            tiny.plan.output.fill_(float("nan"))
            tiny.plan.run()
            results.append(check(tiny, group, tiny.label("_tiny_routing_factor"), rank))
            edge = call(requests, args.seed + 600, random_routes=False, zero_scales=True)
            edge.plan.output.fill_(float("nan"))
            edge.plan.run()
            results.append(check(edge, group, edge.label("_zero_scales_signed_zero"), rank))
            edge.hidden.zero_()
            edge.plan.output.fill_(float("nan"))
            edge.plan.run()
            torch.cuda.synchronize()
            if not torch.equal(edge.plan.output, edge.residual):
                raise AssertionError("zero input must return the residual exactly")
            results.append({"case": edge.label("_zero_input_returns_residual"), "passed": True})
        probe = calls[1]
        for bad, label in (
            ((1, 1), "two_requests"),
            ((3, 3), "six_requests"),
            ((4, 0), "empty_group"),
            ((33, 1), "group_over_32"),
            ((3,), "not_a_pair"),
        ):
            results.append(
                expect_error(
                    f"requests_{label}_rejected",
                    ValueError,
                    lambda bad=bad: probe.runner.prepare(
                        q_len=Q, requests=bad, hidden=probe.hidden, residual=probe.residual
                    ),
                )
            )
        results.append(
            expect_error(
                "kernel_without_capacity_rejected",
                ValueError,
                lambda: probe.runner.prepare(
                    q_len=Q, requests=probe.requests, hidden=probe.hidden, residual=probe.residual, kernel="b1"
                ),
            )
        )
        results.append(
            expect_error(
                "mega_context_rejected",
                TypeError,
                lambda: moe.create_moe_dp2tp8_runner(weights=probe.weights, tp_context=mega_context),
            )
        )
        results.append(
            expect_error(
                "wrong_rows_rejected",
                ValueError,
                lambda: probe.runner.prepare(
                    q_len=Q, requests=probe.requests, hidden=probe.hidden[Q:], residual=probe.residual[Q:]
                ),
            )
        )
    finally:
        torch.cuda.synchronize()
        mega_context.close()
        context.close()
    results.append(expect_error("closed_context_rejected", RuntimeError, calls[0].plan.run))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4879)
    parser.add_argument("--graph-replays", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if os.environ.get("RANK") == "0" else logging.WARNING)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        if dist.get_world_size() != WORLD:
            raise ValueError("run eight single-node processes")
        group = dist.new_group(ranks=list(range(WORLD)), backend="gloo")
        results = run_suite(group, dist.get_rank(), args)
        if dist.get_rank() == 0:
            logger.info(json.dumps({"passed": True, "checks": results}))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
