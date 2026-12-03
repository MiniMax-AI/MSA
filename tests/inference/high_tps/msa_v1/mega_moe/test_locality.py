"""Check the mega MoE's locality-domain kernel (b17_64_ld, 17 to 64 requests) and its fallback.

On a device of two locality domains: placed weights equal the originals; the SM table lists both domains; with
locality_domains=True and placed weights, calls of 17 to 64 requests run the locality-domain kernel and match the
FP64-accumulation reference (the mega MoE suite's checks) and the default kernel's output bitwise, also with the
default kernel on the placed weights and the locality-domain kernel on unplaced weights; smaller calls keep their
default kernels; a long run of repeated calls stays bitwise identical. Everywhere: locality_domains=True on unplaced
weights falls back to the default kernels. Run with eight single-node processes:
    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 \
        -m tests.inference.high_tps.msa_v1.mega_moe.test_locality
"""

import argparse
import json
import logging
import os
import time
import uuid
from datetime import timedelta

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1 import mega_moe
from inference.high_tps.msa_v1.mega_moe import locality
from tests.inference.high_tps.msa_v1.mega_moe.reference import WORLD
from tests.inference.high_tps.msa_v1.mega_moe.test_reference import Call, check, timed_run

logger = logging.getLogger(__name__)
Q = 8
# Calls of 17 to 64 requests, which run the locality-domain kernel, and of 8 and 16 requests, which keep their
# default kernel; a layout's index sets its seed.
LAYOUTS = [
    (9, 8), (1, 16), (16, 16), (17, 16), (18, 18), (1, 32), (26, 26), (32, 31), (32, 32), (4, 4), (8, 8), (17, 1),
]  # fmt: skip
# Unplaced weights keep the default kernel at 17 to 64 requests.
FALLBACK = [(9, 8), (16, 16), (17, 1), (32, 31), (32, 32)]


def every_rank(group, value):
    values = [None] * WORLD
    dist.all_gather_object(values, value, group=group)
    return all(values)


def run_plan(plan):
    plan.output.fill_(float("nan"))
    plan.run()
    torch.cuda.synchronize()
    return plan.output.clone()


def locality_runner(call, weights, context, group):
    runner = mega_moe.create_moe_dp2tp8_runner(
        weights=weights,
        tp_context=context,
        routed_scaling_factor=call.runner.routed_scaling_factor,
        locality_domains=True,
    )
    return runner, runner.prepare(q_len=Q, requests=call.requests, hidden=call.hidden, residual=call.residual)


def run_suite(group, rank, args):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    identifiers = ["mega-moe-locality-" + uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(identifiers, src=dist.get_global_rank(group, 0), group=group)
    context = mega_moe.create_moe_dp2tp8_context(group=group, group_id=identifiers[0])
    supported = every_rank(group, mega_moe.locality_domains_supported(device))
    results = [{"case": "locality_domains_supported", "value": supported}]
    try:
        # Fallback: unplaced weights keep the default kernel.
        for index, requests in enumerate(FALLBACK):
            call = Call(context, rank, requests, args.seed + index, random_routes=False)
            runner, plan = locality_runner(call, call.weights, context, group)
            if runner.locality_domains or plan.kernel != mega_moe.select_kernel(*requests):
                raise AssertionError(f"{requests}: unplaced weights must keep the default kernel, ran {plan.kernel}")
            results.append({"case": call.label("_unplaced_weights_fall_back"), "passed": True})
        if not supported:
            return results
        table = locality.sm_locality_table(device).cpu()
        domains = set(table.tolist())
        counts = [int((table == d).sum()) for d in (0, 1)]
        if not domains <= {-1, 0, 1} or min(counts) == 0:
            raise AssertionError(f"SM table without two domains: {sorted(domains)} {counts}")
        results.append({"case": "sm_table_two_domains", "passed": True, "sms_per_domain": counts})
        for index, requests in enumerate(LAYOUTS):
            for random_routes in (False, True):
                call = Call(context, rank, requests, args.seed + 37 * index + random_routes, random_routes=random_routes)
                label = call.label("_random" if random_routes else "_balanced")
                placed = locality.place_routed_weights(call.weights)
                same = all(
                    torch.equal(getattr(placed, name), getattr(call.weights, name)) for name in locality.ROUTED_TENSORS
                )
                if not every_rank(group, same and locality.routed_weights_placed(placed)):
                    raise AssertionError(f"{label}: placed weights differ from the originals or are not placed")
                default = run_plan(call.plan)
                runner, plan = locality_runner(call, placed, context, group)
                want = mega_moe.select_kernel(*requests, locality_domains=True)
                if not runner.locality_domains or plan.kernel != want:
                    raise AssertionError(f"{label}: ran {plan.kernel}, expected {want}")
                ld_output = run_plan(plan)
                # The default kernel on the placed weights, and the locality runner's kernel on unplaced ones.
                on_placed = mega_moe.create_moe_dp2tp8_runner(
                    weights=placed, tp_context=context, routed_scaling_factor=call.runner.routed_scaling_factor
                ).prepare(q_len=Q, requests=requests, hidden=call.hidden, residual=call.residual)
                default_on_placed = run_plan(on_placed)
                unplaced = call.runner.prepare(
                    q_len=Q, requests=requests, hidden=call.hidden, residual=call.residual, kernel=plan.kernel
                )
                ld_on_unplaced = run_plan(unplaced)
                equal = all(torch.equal(default, item) for item in (ld_output, default_on_placed, ld_on_unplaced))
                if not every_rank(group, equal):
                    raise AssertionError(f"{label}: outputs differ between kernels or weight placements")
                call.plan = plan
                plan.output.copy_(ld_output)
                results.append(check(call, group, label + "_locality", rank))
                results.append({"case": label + "_bitwise_across_kernels_and_placements", "passed": True})
        # Repeated calls of the locality-domain kernel stay bitwise identical at 32, 63 and 64 requests.
        for requests in ((16, 16), (32, 31), (32, 32)):
            call = Call(context, rank, requests, args.seed + 900, random_routes=True)
            placed = locality.place_routed_weights(call.weights)
            _, plan = locality_runner(call, placed, context, group)
            first = run_plan(plan)
            start = time.time()
            for _ in range(args.repeats):
                plan.run()
            torch.cuda.synchronize()
            elapsed = time.time() - start
            if not every_rank(group, torch.equal(first, plan.output)):
                raise AssertionError(f"{call.label()}: {args.repeats} repeated calls are not bitwise identical")
            timed_run(plan, call.label("_after_repeats"))
            results.append({"case": call.label(f"_{args.repeats}_repeats"), "passed": True, "seconds": elapsed})
    finally:
        torch.cuda.synchronize()
        context.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7919)
    parser.add_argument("--repeats", type=int, default=2000)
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
