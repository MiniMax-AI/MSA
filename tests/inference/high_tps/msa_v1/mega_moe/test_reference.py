"""Check the mega MoE (TP8 behind Attention DP2 x TP4) against an independent reference, 1 to 64 requests per call.

Every kernel, its boundaries and DP-imbalanced layouts, balanced and random routes, against the FP64-accumulation
reference with single-decision certificates (certificate.py); bitwise repeat; one CUDA Graph over every kernel;
request independence; edge cases; for one request in either group, bitwise equality with the deprecated TP8
attention layout (deprecated.moe_tp8) on the same tokens; rejected invalid usage. Run with eight single-node processes:
    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 \
        -m tests.inference.high_tps.msa_v1.mega_moe.test_reference
"""

import argparse
from datetime import timedelta
import json
import logging
import os
import time
import uuid

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.deprecated.moe_tp8 import create_moe_tp8_context, create_moe_tp8_runner
from inference.high_tps.msa_v1.mega_moe import (
    KERNELS,
    MoeTp8Weights,
    create_moe_dp2tp8_context,
    create_moe_dp2tp8_runner,
    select_kernel,
)

from tests.inference.high_tps.msa_v1.mega_moe import certificate
from tests.inference.high_tps.msa_v1.mega_moe.reference import (
    E,
    H,
    I,
    K,
    WORLD,
    activation,
    bf16_round,
    mx_decode,
    mx_quant,
    nv_decode,
    nv_quant,
    shared_activation,
)

logger = logging.getLogger(__name__)
Q = 8
GROUP_RANKS = 4
# Every kernel, its boundaries and DP-imbalanced layouts (n_0, n_1).
LAYOUTS = [
    (1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (3, 3), (4, 2), (5, 1), (1, 5), (4, 3), (4, 4),
    (7, 1), (1, 8), (5, 5), (6, 6), (8, 4), (9, 1), (7, 7), (8, 8), (15, 1), (1, 16), (9, 8), (10, 10), (12, 12),
    (14, 14), (16, 15), (16, 16), (17, 1), (17, 16), (18, 18), (20, 20), (24, 24), (28, 28), (30, 30), (32, 31),
    (1, 32), (32, 32), (16, 1),
]  # fmt: skip
# Layouts whose balanced call also runs in the CUDA Graph check and, for calls of two or more requests, the
# request-independence check; they cover every kernel.
REPRESENTATIVE = ((1, 0), (1, 1), (2, 1), (3, 2), (5, 1), (1, 16), (9, 8), (17, 1), (32, 32))


def make_call(device, rank, requests, seed, *, random_routes, zero_scales=False):
    """Rank-local random weights and every call token's rows, with a router that selects known experts.

    Request q routes its eight tokens over its own set of 4..32 experts; the sets of different requests overlap at
    random. Returns the weights and the call's hidden and residual [8 (n_0 + n_1), 6144] (identical on every rank).
    """
    tokens = Q * sum(requests)
    common = torch.Generator(device=device).manual_seed(seed)
    local = torch.Generator(device=device).manual_seed(seed + 101 * (rank + 1))
    hidden = (torch.randn((tokens, H), device=device, generator=common) * 0.7).bfloat16()
    residual = (torch.randn((tokens, H), device=device, generator=common) * 0.35).bfloat16()
    host = torch.Generator().manual_seed(seed)
    ids = []
    for _ in range(sum(requests)):
        active = int(torch.randint(4, 33, (1,), generator=host))
        experts = torch.randperm(E, generator=host)[:active]
        # A token's four routes are four consecutive (hence distinct) entries of the request's expert cycle.
        if random_routes:
            start = torch.randint(0, active, (Q,), generator=host)
        else:
            start = torch.arange(0, Q * K, K)
        ids.append(experts[(start[:, None] + torch.arange(K)) % active])
    ids = torch.cat(ids).to(device)
    target = torch.full((tokens, E), -12.0, device=device)
    target.scatter_(1, ids, torch.tensor([12.0, 10.0, 8.0, 6.0], device=device).expand(tokens, K))
    x = hidden.float()
    router = (torch.linalg.solve(x @ x.T, target).T @ x).contiguous()

    def normal(shape):
        return (torch.randn(shape, device=device, generator=local) * 0.025).to(torch.float8_e4m3fn)

    def codes(shape, low, high):
        return torch.randint(low, high, shape, device=device, dtype=torch.uint8, generator=local)

    tensors = dict(
        router_weight=router,
        router_correction_bias=torch.zeros(E, device=device),
        shared_fc1_weight=normal((2 * I, H)),
        shared_fc1_weight_sf=codes((2 * I, H // 32), 126, 129),
        shared_fc2_weight=normal((H, I)),
        shared_fc2_weight_sf=codes((H, I // 32), 126, 129),
        routed_fc1_weight=codes((E, 2 * I, H // 2), 0, 256),
        routed_fc1_weight_sf=codes((E, 2 * I, H // 16), 48, 65).view(torch.float8_e4m3fn),
        routed_fc1_alpha=torch.linspace(0.001, 0.008, E, device=device),
        routed_fc2_weight=codes((E, H, I // 2), 0, 256),
        routed_fc2_weight_sf=codes((E, H, I // 16), 48, 65).view(torch.float8_e4m3fn),
        routed_fc2_alpha=torch.linspace(0.00025, 0.002, E, device=device),
    )
    if zero_scales:
        for name in ("shared_fc1_weight_sf", "shared_fc2_weight_sf", "routed_fc1_weight_sf", "routed_fc2_weight_sf"):
            tensors[name].view(torch.uint8).zero_()
        # Signed E2M1 zero with nonzero scales in one selected expert.
        for prefix in ("routed_fc1", "routed_fc2"):
            tensors[prefix + "_weight"][ids[0, 0]].fill_(0x88)
            tensors[prefix + "_weight_sf"][ids[0, 0]].view(torch.uint8).fill_(56)
    return MoeTp8Weights(**tensors), hidden, residual


def _mm(a, b):
    """a @ b.T accumulated in FP64 and rounded to FP32 once, where the FP32 reference rounds its accumulator: the
    reference's own accumulation error must not move a quantization decision across its boundary."""
    return (a.double() @ b.double().T).float()


def local_partial(weights, hidden, fc2_alpha):
    """This rank's BF16 partial [tokens, 6144] of every token (moe_tp8 reference arithmetic, any token count)."""
    device = hidden.device
    tokens = hidden.shape[0]
    x = hidden.float()
    raw = torch.sigmoid(_mm(x, weights.router_weight))
    ids = torch.argsort(raw + weights.router_correction_bias, dim=-1, descending=True, stable=True)[..., :K]
    selected = raw.gather(-1, ids)
    denom = selected.sum(-1, keepdim=True)
    route_weights = selected / torch.where(denom > 0, denom, torch.ones_like(denom))
    shared_input = mx_decode(*mx_quant(x))
    routed_input = nv_decode(*nv_quant(x))
    fc1 = mx_decode(weights.shared_fc1_weight.view(torch.uint8), weights.shared_fc1_weight_sf)
    shared_dot = _mm(shared_input, fc1)
    shared_mid = mx_decode(*mx_quant(shared_activation(shared_dot[:, :I], shared_dot[:, I:])))
    fc2 = mx_decode(weights.shared_fc2_weight.view(torch.uint8), weights.shared_fc2_weight_sf)
    shared = _mm(shared_mid, fc2)
    routed = torch.zeros_like(shared)
    flat_ids = ids.flatten()
    token_ids = torch.arange(tokens, device=device).repeat_interleave(K)
    for e in sorted(set(flat_ids.cpu().tolist())):
        routes = torch.nonzero(flat_ids == e, as_tuple=True)[0]
        w1 = nv_decode(weights.routed_fc1_weight[e], weights.routed_fc1_weight_sf[e])
        dot = _mm(routed_input[token_ids[routes]], w1) * weights.routed_fc1_alpha[e]
        mid = nv_decode(*nv_quant(activation(dot[:, :I], dot[:, I:])))
        w2 = nv_decode(weights.routed_fc2_weight[e], weights.routed_fc2_weight_sf[e])
        down = bf16_round(_mm(mid, w2) * fc2_alpha[e])
        weighted = down * bf16_round(route_weights.flatten()[routes]).unsqueeze(-1)
        routed.index_add_(0, token_ids[routes], weighted)
    return (bf16_round(shared) + routed).bfloat16()


class Call:
    """One request layout: the call's operands, this rank's bound rows and its plan."""

    def __init__(
        self,
        context,
        rank,
        requests,
        seed,
        *,
        random_routes,
        zero_scales=False,
        routed_scaling_factor=2.0,
        create_runner=create_moe_dp2tp8_runner,
    ):
        device = context.device
        self.requests = requests
        self.weights, self.all_hidden, self.all_residual = make_call(
            device, rank, requests, seed, random_routes=random_routes, zero_scales=zero_scales
        )
        group = rank // GROUP_RANKS
        start = Q * (requests[0] if group else 0)
        self.rows = slice(start, start + Q * requests[group])
        self.hidden = self.all_hidden[self.rows].clone()
        self.residual = self.all_residual[self.rows].clone()
        self.runner = create_runner(
            weights=self.weights, tp_context=context, routed_scaling_factor=routed_scaling_factor
        )
        self.plan = self.runner.prepare(q_len=Q, requests=requests, hidden=self.hidden, residual=self.residual)

    def label(self, suffix=""):
        return f"{self.requests[0]}+{self.requests[1]}_{self.plan.kernel}{suffix}"

    def expected(self, group):
        partial = local_partial(self.weights, self.all_hidden, self.runner.fc2_alpha)
        partials = [None] * WORLD
        dist.all_gather_object(partials, partial.cpu(), group=group)
        total = torch.zeros((self.hidden.shape[0], H), dtype=torch.float32)
        for item in partials:  # rank order 0..7
            total += item[self.rows].float()
        return (total.bfloat16().float() + self.residual.cpu().float()).bfloat16()


def certified(call, group, rows, actual):
    """Whether every listed row is explained by one flipped decision of that token on one rank (certificate.py)."""
    verdicts = []
    for row in rows:
        base, info = certificate.token_row(call.weights, call.all_hidden, call.runner.fc2_alpha, row)
        flips = [
            certificate.token_row(call.weights, call.all_hidden, call.runner.fc2_alpha, row, override)[0].cpu()
            for _, override in certificate.flip_candidates(info)
        ]
        every = [None] * WORLD
        dist.all_gather_object(every, (base.cpu(), flips), group=group)
        local = row - call.rows.start
        if 0 <= local < call.hidden.shape[0]:
            residual = call.residual[local].cpu().float()

            def total(parts):
                value = torch.zeros(H)
                for part in parts:  # rank order 0..7
                    value += part.float()
                return (value.bfloat16().float() + residual).bfloat16()

            bases = [item[0] for item in every]
            verdicts.append(
                any(
                    torch.equal(total(bases[:r] + [flip] + bases[r + 1:]), actual[local].bfloat16())
                    for r in range(WORLD)
                    for flip in every[r][1]
                )
            )
    return all(verdicts)


def check(call, group, label, rank):
    reference = call.expected(group).float()
    actual = call.plan.output.cpu().float()
    failures, misses = [], []
    if actual.numel():
        if not torch.isfinite(actual).all():
            failures.append("non-finite output")
        # Only the GEMM accumulation order differs from the reference.
        relative = torch.linalg.vector_norm(actual - reference) / torch.linalg.vector_norm(reference).clamp_min(1e-20)
        if relative > 0.002:
            failures.append(f"output differs from the reference (relative L2 {relative.item():.3g})")
        close = torch.isclose(actual, reference, rtol=0.02, atol=0.0625)
        misses = [call.rows.start + row for row in (~close.all(1)).nonzero().flatten().tolist()]
    # A missed row passes only with a single-decision certificate; at most two such tokens per call.
    rows = [None] * WORLD
    dist.all_gather_object(rows, misses, group=group)
    rows = sorted({row for item in rows for row in item})
    if len(rows) > 2:
        failures.append(f"rows {rows[:8]} differ from the reference")
    elif rows and not certified(call, group, rows, actual):
        failures.append(f"rows {rows} differ from the reference without a single-decision certificate")
    # The four ranks of a data-parallel group hold the same output.
    outputs = [None] * WORLD
    dist.all_gather_object(outputs, call.plan.output.cpu(), group=group)
    mine = rank // GROUP_RANKS
    first = GROUP_RANKS * mine
    if not all(torch.equal(outputs[first], outputs[r]) for r in range(first, first + GROUP_RANKS)):
        failures.append("the ranks of a data-parallel group disagree")
    reports = [None] * WORLD
    dist.all_gather_object(reports, failures, group=group)
    if any(reports):
        raise AssertionError(json.dumps({"case": label, "rank_failures": reports}))
    return {"case": label, "passed": True, "certified_rows": rows}


def timed_run(plan, label):
    torch.cuda.synchronize()
    start = time.time()
    plan.run()  # A run exceeding 30 seconds is a deadlock.
    torch.cuda.synchronize()
    logger.info("%s ran in %.3f ms", label, (time.time() - start) * 1e3)


def check_determinism(call, label):
    timed_run(call.plan, label)
    first = call.plan.output.clone()
    call.plan.output.fill_(float("nan"))
    timed_run(call.plan, label)
    if not torch.equal(first, call.plan.output):
        raise AssertionError(f"{label}: repeated execution is not bitwise identical")
    return {"case": label + "_bitwise_repeat", "passed": True}


def check_graph(calls, group, rank, replays):
    """One CUDA graph runs plans of several layouts in turn; each output equals eager, before and after changed inputs."""
    results, eager = [], []
    for call in calls:
        call.plan.run()
        eager.append(call.plan.output.clone())
    torch.cuda.synchronize()
    dist.barrier(group=group)
    saved = [torch.empty_like(item) for item in eager]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for call, target in zip(calls, saved):
            call.plan.run()
            target.copy_(call.plan.output)
    for _ in range(replays):
        graph.replay()
    torch.cuda.synchronize()
    for call, before, after in zip(calls, eager, saved):
        if not torch.equal(before, after):
            raise AssertionError(f"graph_{call.label()}: graph replay differs from eager execution")
        results.append({"case": f"graph_equals_eager_{call.label()}", "passed": True})
    # New rows: every token takes its predecessor's row (negated rows would saturate the solved router into exact
    # score ties among most experts, where the top-4 set is not defined).
    for call in calls:
        call.all_hidden.copy_(call.all_hidden.roll(1, 0))
        call.hidden.copy_(call.all_hidden[call.rows])
        call.residual.add_(0.125)
        call.all_residual.add_(0.125)
    graph.replay()
    torch.cuda.synchronize()
    for call, target in zip(calls, saved):
        call.plan.output.copy_(target)
        results.append(check(call, group, f"graph_changed_inputs_{call.label()}", rank))
    del graph
    return results


def check_request_independence(call, group, request, label):
    """Changing one request's rows leaves every other request's output rows bit for bit."""
    call.plan.run()
    torch.cuda.synchronize()
    before = call.plan.output.clone()
    local = Q * request - call.rows.start
    if 0 <= local < call.hidden.shape[0]:
        call.hidden[local:local + Q].mul_(-1.5)
    call.plan.run()
    torch.cuda.synchronize()
    keep = torch.ones(call.hidden.shape[0], dtype=torch.bool, device=before.device)
    if 0 <= local < call.hidden.shape[0]:
        keep[local:local + Q] = False
    same = torch.equal(before[keep], call.plan.output[keep])
    verdicts = [None] * WORLD
    dist.all_gather_object(verdicts, same, group=group)
    if not all(verdicts):
        raise AssertionError(f"{label}: other requests' rows changed")
    return {"case": label, "passed": True}


def check_equals_tp8(call, group, tp8_context, label):
    """One request: the holding group's output is bitwise equal to the deprecated TP8 layout (every rank binds the
    request's rows) on the same weights and tokens."""
    runner = create_moe_tp8_runner(
        weights=call.weights, tp_context=tp8_context, routed_scaling_factor=call.runner.routed_scaling_factor
    )
    plan = runner.prepare(q_len=Q, hidden=call.all_hidden.clone(), residual=call.all_residual.clone())
    plan.output.fill_(float("nan"))
    call.plan.output.fill_(float("nan"))
    torch.cuda.synchronize()
    dist.barrier(group=group)
    plan.run()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    call.plan.run()
    torch.cuda.synchronize()
    equal = call.hidden.shape[0] == 0 or torch.equal(call.plan.output, plan.output)
    verdicts = [None] * WORLD
    dist.all_gather_object(verdicts, equal, group=group)
    if not all(verdicts):
        raise AssertionError(f"{label}: output differs from the deprecated TP8 layout")
    return {"case": label, "passed": True}


def expect_error(label, error_types, function):
    try:
        function()
    except error_types:
        return {"case": label, "passed": True}
    raise AssertionError(f"{label}: invalid usage was accepted")


def run_suite(group, rank, args):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    identifiers = ["mega-moe-reference-" + uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(identifiers, src=dist.get_global_rank(group, 0), group=group)
    context = create_moe_dp2tp8_context(group=group, group_id=identifiers[0])
    tp8_context = create_moe_tp8_context(group=group, group_id=identifiers[0] + "-tp8")
    results, kept = [], {}
    try:
        for index, requests in enumerate(LAYOUTS):
            for random_routes in (False, True):
                call = Call(context, rank, requests, args.seed + 37 * index + random_routes, random_routes=random_routes)
                label = call.label("_random" if random_routes else "_balanced")
                if call.plan.kernel != select_kernel(*requests):
                    raise AssertionError(f"{label}: plan runs {call.plan.kernel}")
                call.plan.output.fill_(float("nan"))
                timed_run(call.plan, label)
                results.append(check(call, group, label, rank))
                if not random_routes:
                    results.append(check_determinism(call, label))
                    if requests in REPRESENTATIVE:
                        kept[requests] = call
                if sum(requests) == 1:
                    results.append(check_equals_tp8(call, group, tp8_context, label + "_equals_tp8"))
        calls = [kept[requests] for requests in REPRESENTATIVE]
        if {call.plan.kernel for call in calls} != set(KERNELS):
            raise AssertionError("the representative layouts must cover every kernel")
        results.extend(check_graph(calls, group, rank, args.graph_replays))
        for call in calls:
            if sum(call.requests) == 1:
                continue
            for request in (0, sum(call.requests) - 1):
                results.append(
                    check_request_independence(call, group, request, f"independence_{call.label()}_request_{request}")
                )
        for requests in ((1, 1), (4, 4), (16, 16), (32, 32)):
            tiny = Call(context, rank, requests, args.seed + 500, random_routes=False, routed_scaling_factor=2**-200)
            tiny.plan.output.fill_(float("nan"))
            tiny.plan.run()
            results.append(check(tiny, group, tiny.label("_tiny_routing_factor"), rank))
            edge = Call(context, rank, requests, args.seed + 600, random_routes=False, zero_scales=True)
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
        probe = kept[(2, 1)]
        for bad, label in (((2, 0), "empty_group"), ((33, 1), "group_over_32"), ((3,), "not_a_pair")):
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
                    q_len=Q, requests=(16, 16), hidden=probe.hidden, residual=probe.residual, kernel="b3_4"
                ),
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
        results.append(
            expect_error(
                "q_len_below_8_rejected",
                ValueError,
                lambda: probe.runner.prepare(
                    q_len=7, requests=probe.requests, hidden=probe.hidden, residual=probe.residual
                ),
            )
        )
    finally:
        torch.cuda.synchronize()
        tp8_context.close()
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
