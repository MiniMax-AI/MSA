"""Per-layer latency of the decode layer for 1 to 64 requests per call (eight GPUs, CUDA Graph, cold L2).

For every (requests, KV length): the balanced DP2 layout (one request in group 0 for a call of one), LAYERS distinct
layers (own Attention and MoE weights, own KV pools while they fit --pool-budget-gb, own routes), so every call
reads its weights and pages from HBM as in a real layer sequence. Each layer's router is solved so that the call
routes as given (synthetic: every request spreads its 32 routes over its own 18 experts). The layers form a chain
(layer l + 1 reads layer l's output); a CUDA Graph replays ROTATIONS passes over it. Of two back-to-back replays
the second is timed (aligned start on every rank); per-layer time = elapsed / (ROTATIONS x LAYERS), slowest rank,
median of SAMPLES; the graphs of a case are sampled in rotating order.

Arms per Attention kind (--backends: non-mega, mega, mega-long, and the deprecated composed baseline, which needs
FlashInfer and the MSA Q8KV4 package): the layer, and the same calls' Attention only; plus the MoE only (each layer
on its own copy of its Attention rows, so the routing is unchanged). layer - (Attention + MoE) is the cost of the
kernel boundaries. The baseline layer is the composed Attention feeding the same mega MoE (the repository has no
runner of another MoE for this layout); COMPOSED_KV_SPLITS=auto runs it with the Attention wrapper's own split count
(composed-auto). mega-long is the selection of a host keeping one graph per mega Attention variant: on the cases
whose group requests reach the long variant's rule (mega_attention.selects_long) the layer runs the long modules
(variant="long", every kernel instance with the context-parallel indexer mode), on every other case the default
modules, as mega (--long-select always: the long modules on every case); the row records the choice. The default KV
lengths include 524288 tokens, past every long rule (the case of 64 requests, 32 a group, then runs the long modules).

    ALLOW_JIT=1 COMPOSED_KV_SPLITS=auto torchrun --standalone --nproc-per-node=8 \\
        -m benchmarks.inference.high_tps.msa_v1.decode_layer.benchmark \\
        --requests 1 2 4 8 16 32 64 --kv-lens 2048 8192 131072 --backends non-mega mega composed \\
        --output layer.json
"""

import argparse
import dataclasses
import json
import logging
import os
import statistics
from datetime import timedelta

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.attention import (
    AttentionCache,
    AttentionWeights,
    create_attention_runner,
    create_batch_attention_plan,
)
from inference.high_tps.msa_v1.decode_layer import create_decode_layer_context, create_decode_layer_runner
from inference.high_tps.msa_v1.mega_attention import selects_long
from inference.high_tps.msa_v1.mega_moe import MoeTp8Weights, create_moe_dp2tp8_runner, select_kernel

logger = logging.getLogger(__name__)
HIDDEN, PAGE, EXPERTS, TOP, INTER = 6144, 128, 128, 4, 384
GROUP_RANKS = 4
# The Attention kinds and the attention backend of their context (mega-long: a mega context, with peer mappings).
BACKENDS = {"non-mega": None, "mega": "mega", "mega-long": "mega", "composed": "composed"}


def attention_weights(device, layer, tp_rank, seed):
    """TP4 shard `tp_rank` of layer `layer` (the same in both groups), with replicated gammas."""

    def make(generator):
        def e4m3(shape):
            return (torch.randn(shape, generator=generator, device=device) * 0.02).to(torch.float8_e4m3fn)

        def scales(count):
            return torch.randint(124, 129, (count,), generator=generator, device=device, dtype=torch.uint8)

        def gamma(count):
            return (torch.randn(count, generator=generator, device=device) * 0.05).to(torch.bfloat16)

        return AttentionWeights(projection=e4m3((2560, HIDDEN)), projection_sf=scales(2560 * HIDDEN // 32),
                                output_projection=e4m3((HIDDEN, 2048)), output_projection_sf=scales(HIDDEN * 64),
                                input_norm=gamma(HIDDEN), q_norm=gamma(128), k_norm=gamma(128), qi_norm=gamma(128),
                                ki_norm=gamma(128), post_attention_norm=gamma(HIDDEN))

    shard = make(torch.Generator(device=device).manual_seed(seed + 31 * layer + tp_rank))
    replicated = make(torch.Generator(device=device).manual_seed(seed + 31 * layer + 1000))
    names = ("input_norm", "q_norm", "k_norm", "qi_norm", "ki_norm", "post_attention_norm")
    return dataclasses.replace(shard, **{name: getattr(replicated, name) for name in names})


def moe_weights(device, generator):
    """Rank-local TP8 MoE weights with a zero router (solved per case)."""

    def normal(shape):
        return (torch.randn(shape, device=device, generator=generator) * 0.025).to(torch.float8_e4m3fn)

    def codes(shape, low, high):
        return torch.randint(low, high, shape, device=device, dtype=torch.uint8, generator=generator)

    return MoeTp8Weights(
        router_weight=torch.zeros((EXPERTS, HIDDEN), device=device),
        router_correction_bias=torch.zeros(EXPERTS, device=device),
        shared_fc1_weight=normal((2 * INTER, HIDDEN)),
        shared_fc1_weight_sf=codes((2 * INTER, HIDDEN // 32), 126, 129),
        shared_fc2_weight=normal((HIDDEN, INTER)),
        shared_fc2_weight_sf=codes((HIDDEN, INTER // 32), 126, 129),
        routed_fc1_weight=codes((EXPERTS, 2 * INTER, HIDDEN // 2), 0, 256),
        routed_fc1_weight_sf=codes((EXPERTS, 2 * INTER, HIDDEN // 16), 48, 65).view(torch.float8_e4m3fn),
        routed_fc1_alpha=torch.linspace(0.001, 0.008, EXPERTS, device=device),
        routed_fc2_weight=codes((EXPERTS, HIDDEN, INTER // 2), 0, 256),
        routed_fc2_weight_sf=codes((EXPERTS, HIDDEN, INTER // 16), 48, 65).view(torch.float8_e4m3fn),
        routed_fc2_alpha=torch.linspace(0.00025, 0.002, EXPERTS, device=device),
    )


def kv_pool(device, generator, pages, table):
    """One layer's dense NVFP4 K / V / KI pages (random codes, scale 0.125) behind the call's page tables."""

    def payload():
        return torch.randint(0, 256, (pages, 1, PAGE, 64), generator=generator, device=device, dtype=torch.uint8)

    def scales():
        return torch.full((pages, 1, PAGE, 8), 0.125, device=device).to(torch.float8_e4m3fn)

    return AttentionCache(k=payload(), v=payload(), ki=payload(), k_scale=scales(), v_scale=scales(),
                          ki_scale=scales(), kv_indices=table, indexer_page_table=table.clone())


def synthetic_routes(requests_total, generator):
    rows = []
    for _ in range(requests_total):
        experts = torch.randperm(EXPERTS, generator=generator)[:18]
        rows.append(experts[torch.arange(8 * TOP) % 18].view(8, TOP)[torch.randperm(8, generator=generator)])
    return torch.cat(rows)


def solve_router(weights, rows, group, route_ids):
    """Write a router that selects `route_ids` for the call's rows (gathered from both groups)."""
    gathered = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, rows.float().cpu(), group=group)
    x = torch.cat([gathered[0], gathered[GROUP_RANKS]]).to(rows.device).double()
    ids = route_ids.to(rows.device)
    holder = [None]
    if dist.get_rank(group) == 0:
        target = torch.full((x.shape[0], EXPERTS), -12.0, dtype=torch.float64, device=x.device)
        target.scatter_(1, ids, torch.tensor((12.0, 10.0, 8.0, 6.0), dtype=torch.float64,
                                             device=x.device).expand(x.shape[0], TOP))
        holder[0] = (torch.linalg.solve(x @ x.T, target).T @ x).float().cpu()
    dist.broadcast_object_list(holder, src=dist.get_global_rank(group, 0), group=group)
    weights.router_weight.copy_(holder[0])


class Case:
    """One (requests, KV length) case: per Attention kind a chain of LAYERS layer plans, and the MoE-only plans."""

    def __init__(self, contexts, group, rank, args, requests_total, kv, weights):
        first = next(iter(contexts.values()))
        device = first.device
        self.requests = (1, 0) if requests_total == 1 else ((requests_total + 1) // 2, requests_total // 2)
        self.local = self.requests[rank // GROUP_RANKS]
        own = torch.Generator(device=device).manual_seed(args.seed + 17 * rank + 1000 * requests_total + kv)
        shared = torch.Generator(device=device).manual_seed(args.seed + 7 * (rank // GROUP_RANKS) + 1000 * requests_total)
        pages_per_request = (kv + PAGE - 1) // PAGE
        pool_pages = 1 + self.local * pages_per_request
        pool_bytes = pool_pages * PAGE * (3 * 64 + 3 * 8)
        self.pool_sets = max(1, min(args.layers, int(args.pool_budget_gb * 2**30 // max(pool_bytes, 1))))
        operands = {}
        if self.local:
            order = torch.randperm(self.local * pages_per_request, generator=shared, device=device).to(torch.int32)
            table = order.view(self.local, pages_per_request)
            new_rows = torch.arange(kv - 8, kv, device=device)
            pools = [kv_pool(device, own, pool_pages, table) for _ in range(self.pool_sets)]
            # RoPE positions only index the table; a short identity table keeps the case small.
            rope = torch.zeros((16, 64), dtype=torch.bfloat16, device=device)
            rope[:, :32] = 1.0
            operands = dict(
                positions=torch.arange(8, device=device).repeat(self.local),
                slot_mapping=(table[:, new_rows // PAGE].to(torch.int64) * PAGE + new_rows % PAGE).reshape(-1),
                cos_sin_cache=rope,
                plan_info=create_batch_attention_plan(torch.full((self.local,), kv, dtype=torch.int32),
                                                      device=device),
            )
            self.layer_input = (torch.randn((8 * self.local, HIDDEN), generator=shared, device=device)
                                * 0.75).to(torch.bfloat16)
        attention, moe = weights
        self.moe_weights = [dataclasses.replace(w, router_weight=torch.zeros_like(w.router_weight)) for w in moe]
        self.plans, moe_runners = {}, {}
        # The mega Attention build of every kind's runners: mega-long takes the long modules on the cases the
        # production rule routes to them (this group's requests reach the long variant's rule), or on every case.
        self.variants = {kind: None for kind in contexts}
        if "mega-long" in contexts and (args.long_select == "always" or (
                self.local and selects_long(device.index, self.local, [kv] * self.local))):
            self.variants["mega-long"] = "long"
        for kind, context in contexts.items():
            chain = []
            for layer in range(args.layers):
                runner = create_decode_layer_runner(
                    structure="module-pipeline",
                    attention=create_attention_runner(weights=attention[layer], tp_context=context.attention,
                                                      backend=BACKENDS[kind], variant=self.variants[kind]),
                    moe=create_moe_dp2tp8_runner(weights=self.moe_weights[layer], tp_context=context.moe),
                )
                moe_runners.setdefault(layer, runner.moe)
                bound = {}
                if self.local:
                    bound = dict(operands, cache=pools[layer % self.pool_sets],
                                 buffers=context.attention_buffers(self.local),
                                 layer_input=self.layer_input if layer == 0 else chain[-1].output)
                chain.append(runner.prepare(requests=self.requests, q_len=8, **bound))
            self.plans[kind] = chain
        # Solve every layer's router from its actual rows (first kind), layer by layer along the chain.
        routes = torch.Generator().manual_seed(args.seed + requests_total)
        copies = []
        for layer, plan in enumerate(next(iter(self.plans.values()))):
            if plan.attention is not None:
                plan.attention.run()
                rows = plan.attention.buffers.post_attention_norm[: 8 * self.local]
                residual = plan.attention.buffers.attention_residual[: 8 * self.local]
                copies.append((rows.clone(), residual.clone()))
            else:
                rows = torch.empty((0, HIDDEN), dtype=torch.bfloat16, device=device)
                copies.append((rows, rows.clone()))
            solve_router(self.moe_weights[layer], rows, group, synthetic_routes(requests_total, routes))
            plan.moe.run()
        torch.cuda.synchronize()
        self.moe_plans = [moe_runners[layer].prepare(q_len=8, requests=self.requests, hidden=h, residual=r)
                          for layer, (h, r) in enumerate(copies)]
        self.kernel = select_kernel(*self.requests)

    def arms(self):
        """{arm: the calls of one pass} for every arm of the case."""
        arms = {}
        for kind, chain in self.plans.items():
            arms[f"layer[{kind}]"] = [plan.run for plan in chain]
            arms[f"attention[{kind}]"] = [plan.attention.run for plan in chain if plan.attention is not None]
        arms["moe"] = [plan.run for plan in self.moe_plans]
        return arms


def capture(calls, rotations, stream, group):
    """A graph of `rotations` passes over `calls` (None for an arm without calls on this rank)."""
    for _ in range(2):
        for call in calls:
            call()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    if not calls:
        return None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(rotations):
            for call in calls:
                call()
    torch.cuda.synchronize()
    return graph


def sample(graph, stream, group, calls):
    """Per-call time (us) of the second of two back-to-back replays, slowest rank."""
    torch.cuda.synchronize()
    dist.barrier(group=group)
    mine = 0.0
    if graph is not None:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            graph.replay()
            start.record(stream)
            graph.replay()
            end.record(stream)
        torch.cuda.synchronize()
        mine = start.elapsed_time(end) * 1000.0 / calls
    everyone = [None] * dist.get_world_size(group)
    dist.all_gather_object(everyone, mine, group=group)
    return max(everyone)


def run(args):
    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    group = dist.new_group(ranks=list(range(8)), backend="gloo")
    port = os.environ.get("MASTER_PORT", "0")
    # One context per backend: a mega context maps the peer ranks' workspaces for its context-parallel indexer
    # mode (the production configuration); a non-mega context does not.
    contexts = {kind: create_decode_layer_context(group=group, group_id=f"layer-benchmark-{kind}-{port}",
                                                  attention_backend=BACKENDS[kind])
                for kind in args.backends}
    generator = torch.Generator(device=device).manual_seed(args.seed + 17 * rank)
    weights = ([attention_weights(device, layer, rank % GROUP_RANKS, args.seed) for layer in range(args.layers)],
               [moe_weights(device, generator) for _ in range(args.layers)])
    stream = torch.cuda.Stream(device=device)
    rows = []
    try:
        for requests_total in args.requests:
            for kv in args.kv_lens:
                case = Case(contexts, group, rank, args, requests_total, kv, weights)
                calls = args.rotations * args.layers
                arms = case.arms()
                graphs = {arm: capture(work, args.rotations, stream, group) for arm, work in arms.items()}
                names = list(graphs)
                for name in names:
                    sample(graphs[name], stream, group, calls)
                values = {name: [] for name in names}
                for s in range(args.samples):
                    for name in names[s % len(names):] + names[:s % len(names)]:
                        values[name].append(sample(graphs[name], stream, group, calls))
                median = {name: statistics.median(v) for name, v in values.items()}
                row = dict(requests=requests_total, layout=list(case.requests), kv=kv, moe_kernel=case.kernel,
                           layers=args.layers, pool_sets=case.pool_sets, moe_us=median["moe"], samples=values)
                for kind in args.backends:
                    layer, attention = median[f"layer[{kind}]"], median[f"attention[{kind}]"]
                    row[kind] = dict(layer_us=layer, attention_us=attention,
                                     boundary_us=layer - attention - median["moe"])
                    if kind == "mega-long":
                        row[kind]["variant"] = case.variants[kind] or "default"
                for numerator, denominator in (("composed", "non-mega"), ("composed", "mega"), ("non-mega", "mega"),
                                               ("mega", "mega-long")):
                    if numerator in row and denominator in row:
                        row[f"speedup_{denominator}_over_{numerator}"] = dict(
                            layer=row[numerator]["layer_us"] / row[denominator]["layer_us"],
                            attention=row[numerator]["attention_us"] / row[denominator]["attention_us"])
                rows.append(row)
                if rank == 0:
                    logger.info("requests %d %s kv %d: %s, MoE %.1f us", requests_total, case.requests, kv,
                                ", ".join(f"{kind} layer {row[kind]['layer_us']:.1f} (Attention "
                                          f"{row[kind]['attention_us']:.1f}, boundaries "
                                          f"{row[kind]['boundary_us']:+.1f})" for kind in args.backends),
                                median["moe"])
                del graphs, arms, case
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                dist.barrier(group=group)
    finally:
        torch.cuda.synchronize()
        for context in {id(c): c for c in contexts.values()}.values():
            context.close()
    if "mega-long" in args.backends and rank == 0 and all(row["mega-long"]["variant"] == "default" for row in rows):
        logger.warning("mega-long ran the default modules on every case: no case reaches the long variant's rule "
                       "(a group of 10-12 or 17-32 requests with a KV length past it, or --long-select always)")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests", nargs="+", type=int, default=(1, 2, 4, 8, 16, 32, 64))
    parser.add_argument("--kv-lens", nargs="+", type=int, default=(2048, 8192, 131072, 524288))
    parser.add_argument("--backends", nargs="+", choices=tuple(BACKENDS), default=tuple(BACKENDS))
    parser.add_argument("--long-select", choices=("rule", "always"), default="rule",
                        help="mega-long: the long modules on the cases the production rule selects, or on every case")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--rotations", type=int, default=4)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--pool-budget-gb", type=float, default=48.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    if any(not 1 <= n <= 64 for n in args.requests):
        parser.error("--requests must lie in 1..64")
    logging.basicConfig(level=logging.INFO if os.environ.get("RANK") == "0" else logging.WARNING,
                        format="%(asctime)s %(message)s")
    dist.init_process_group("gloo", timeout=timedelta(minutes=60))
    try:
        if dist.get_world_size() != 8:
            raise ValueError("run eight single-node processes")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", dist.get_rank())))
        rows = run(args)
        if dist.get_rank() == 0 and args.output:
            info = dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                        composed_kv_splits=os.environ.get("COMPOSED_KV_SPLITS", ""), args=vars(args))
            with open(args.output, "w") as handle:
                json.dump({"info": info, "rows": rows}, handle, indent=1)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
