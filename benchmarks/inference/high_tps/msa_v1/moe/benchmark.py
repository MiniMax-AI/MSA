"""Latency of the q=8 MoE TP8 (mega and non-mega) for 1 to 64 requests per call (eight GPUs, CUDA Graph, cold L2).

For every request count: the balanced DP2 layout (one request in group 0 for a call of one), LAYERS distinct
weight sets with their own routes, so every call streams its weights from HBM as in a real layer sequence. Each
layer's router is solved so that the call routes as given (synthetic: every request spreads its 32 routes over its
own 18 experts). Every arm runs the same calls: a CUDA Graph replays ROTATIONS passes over the layers; of two
back-to-back replays the second is timed; per-call time = elapsed / (ROTATIONS x LAYERS), slowest rank, median of
SAMPLES; the arms' graphs are sampled in rotating order.

Arms: `mega` and `non-mega` (where it serves the request count); with --locality, on weights placed by locality
domain: `mega-locality` (runner with locality_domains=True: the locality-domain kernel for 17 to 64 requests,
the default kernels otherwise).

    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m benchmarks.inference.high_tps.msa_v1.moe.benchmark \\
        --requests 1 7 8 12 16 20 24 28 32 36 44 52 60 64 --locality --output moe.json
"""

import argparse
import json
import logging
import os
import statistics
from datetime import timedelta

import torch
import torch.distributed as dist

from benchmarks.inference.high_tps.msa_v1.decode_layer.benchmark import (
    capture,
    moe_weights,
    sample,
    solve_router,
    synthetic_routes,
)
from inference.high_tps.msa_v1 import mega_moe, moe

logger = logging.getLogger(__name__)
HIDDEN = 6144
GROUP_RANKS = 4


def layout(requests_total):
    return (requests_total, 0) if requests_total == 1 else (requests_total - requests_total // 2, requests_total // 2)


def non_mega_serves(requests):
    try:
        moe.select_kernel(*requests)
    except ValueError:
        return False
    return True


class Case:
    """One request count: per arm a chain of LAYERS plans on the same weights, rows and routes."""

    def __init__(self, contexts, group, rank, args, requests_total, weights, placed):
        self.requests = layout(requests_total)
        device = torch.device("cuda", torch.cuda.current_device())
        data_parallel_group = rank // GROUP_RANKS
        rows = 8 * self.requests[data_parallel_group]
        # Distinct rows per data-parallel group (the router is solved over both groups' rows).
        generator = torch.Generator(device=device).manual_seed(args.seed + requests_total + 7919 * data_parallel_group)
        routes = torch.Generator().manual_seed(args.seed + requests_total)
        self.hidden, self.residual = [], []
        for layer in range(args.layers):
            hidden = (torch.randn((rows, HIDDEN), generator=generator, device=device) * 0.7).bfloat16()
            residual = (torch.randn((rows, HIDDEN), generator=generator, device=device) * 0.35).bfloat16()
            solve_router(weights[layer], hidden, group, synthetic_routes(requests_total, routes))
            if placed is not None:
                placed[layer].router_weight.copy_(weights[layer].router_weight)
            self.hidden.append(hidden)
            self.residual.append(residual)
        self.plans, self.kernels = {}, {}
        arms = [("mega", mega_moe, weights, {})]
        if non_mega_serves(self.requests):
            arms.append(("non-mega", moe, weights, {}))
        if placed is not None:
            arms.append(("mega-locality", mega_moe, placed, {"locality_domains": True}))
        for name, package, layer_weights, options in arms:
            chain = []
            for layer in range(args.layers):
                runner = package.create_moe_dp2tp8_runner(
                    weights=layer_weights[layer], tp_context=contexts[package], **options
                )
                chain.append(
                    runner.prepare(
                        q_len=8,
                        requests=self.requests,
                        hidden=self.hidden[layer],
                        residual=self.residual[layer],
                    )
                )
            self.plans[name] = chain
            self.kernels[name] = chain[0].kernel


def run(args):
    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    group = dist.new_group(ranks=list(range(8)), backend="gloo")
    port = os.environ.get("MASTER_PORT", "0")
    contexts = {
        mega_moe: mega_moe.create_moe_dp2tp8_context(group=group, group_id=f"moe-benchmark-mega-{port}"),
        moe: moe.create_moe_dp2tp8_context(group=group, group_id=f"moe-benchmark-{port}"),
    }
    generator = torch.Generator(device=device).manual_seed(args.seed + 17 * rank)
    weights = [moe_weights(device, generator) for _ in range(args.layers)]
    placed = None
    if args.locality:
        if not mega_moe.locality_domains_supported(device):
            raise RuntimeError("--locality needs a device of two locality domains")
        placed = [mega_moe.place_routed_weights(w) for w in weights]
    stream = torch.cuda.Stream(device=device)
    rows = []
    try:
        for requests_total in args.requests:
            case = Case(contexts, group, rank, args, requests_total, weights, placed)
            calls = args.rotations * args.layers
            graphs = {
                name: capture([plan.run for plan in chain], args.rotations, stream, group)
                for name, chain in case.plans.items()
            }
            names = list(graphs)
            for name in names:
                sample(graphs[name], stream, group, calls)
            values = {name: [] for name in names}
            for s in range(args.samples):
                for name in names[s % len(names):] + names[: s % len(names)]:
                    values[name].append(sample(graphs[name], stream, group, calls))
            median = {name: statistics.median(v) for name, v in values.items()}
            rows.append(
                {
                    "requests": requests_total,
                    "layout": list(case.requests),
                    "kernels": case.kernels,
                    "us": median,
                    "samples": values,
                    "layers": args.layers,
                }
            )
            if rank == 0:
                logger.info(
                    "requests %d %s: %s",
                    requests_total,
                    case.requests,
                    ", ".join(f"{name} ({case.kernels[name]}) {median[name]:.1f} us" for name in names),
                )
            del graphs, case
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            dist.barrier(group=group)
    finally:
        torch.cuda.synchronize()
        for context in contexts.values():
            context.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests", nargs="+", type=int, default=(1, 8, 16, 32, 48, 64))
    parser.add_argument("--locality", action="store_true")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--rotations", type=int, default=4)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    if any(not 1 <= n <= 64 for n in args.requests):
        raise ValueError("request counts must be in [1, 64]")
    logging.basicConfig(level=logging.INFO if os.environ.get("RANK") == "0" else logging.WARNING)
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        torch.cuda.set_device(dist.get_rank())
        rows = run(args)
        if dist.get_rank() == 0 and args.output:
            with open(args.output, "w") as output:
                json.dump(rows, output, indent=1)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
