"""Check the multi-request TP4 M3.1 DSpark draft backbone against the FP64 reference, request by request.

Run with four single-node processes:
    ALLOW_JIT=1 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
        -m tests.inference.high_tps.msa_v1.mega_draft_batch.test_reference

Each request of a call is checked as the one-request test checks its block: the request's output rows and every
layer's block K/V within 1.5x the distance of an independent FP32 implementation to the FP64 reference (cosine
>= 0.99), layer 0's K/V within one BF16 ulp of each row's largest reference value, cache bytes outside the
blocks' slots unchanged, all ranks bitwise identical. Calls mix KV lengths (the block alone to 64K) across the
requests; also: bitwise repeat, CUDA graph replay equal to eager and after changed inputs, request independence
(changing one request's ids leaves every other request's rows bitwise unchanged), and a CUDA Graph timing.
"""

import argparse
import json
import logging
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.mega_draft_batch import DraftBatchInputs, DraftBatchPlan, create_draft_batch_tp_context
from tests.inference.high_tps.msa_v1.mega_draft.reference import HEAD_DIM, HIDDEN, LAYERS, PAGE, ROWS, TP, Reference
from tests.inference.high_tps.msa_v1.mega_draft.test_reference import (
    MASK_ID,
    MIN_COSINE,
    TOLERANCE_FACTOR,
    VOCAB,
    cos_sin_cache,
    cosine,
    gather,
    make_weights,
    reference_ranks,
    within_one_row_ulp,
)

logger = logging.getLogger(__name__)
KV_CYCLE = [7, 1000, 4096, 4103, 8192, 12, 4224, 3000, 130, 5000]
LONG_KV = 65536  # request 0 of the smallest calls


def make_inputs(device, requests, max_kv, seed):
    """Step buffers of `requests` blocks over one shared cache pool; every request owns disjoint pages."""
    pages = (max_kv + PAGE - 1) // PAGE + 1
    total = requests * pages + 8
    perm = torch.randperm(total, generator=torch.Generator().manual_seed(seed))
    page_table = perm[: requests * pages].view(requests, pages).to(torch.int32).to(device)
    generator = torch.Generator(device=device).manual_seed(seed + 99)

    def cache():
        return torch.randn(total * PAGE, HEAD_DIM, generator=generator, device=device).to(torch.bfloat16)
    return DraftBatchInputs(
        input_ids=torch.zeros(ROWS * requests, dtype=torch.int64, device=device),
        positions=torch.zeros(ROWS * requests, dtype=torch.int64, device=device),
        slot_mapping=torch.full((ROWS * requests,), -1, dtype=torch.int64, device=device),
        page_table=page_table.contiguous(),
        kv_len=torch.zeros(requests, dtype=torch.int32, device=device),
        cos_sin=cos_sin_cache(max_kv + 8, device),
        k_caches=[cache() for _ in range(LAYERS)],
        v_caches=[cache() for _ in range(LAYERS)])


def stage(inputs, kv_lens, seed, mask_rows=True):
    device = inputs.positions.device
    for b, kv_len in enumerate(kv_lens):
        keys = torch.arange(kv_len - ROWS, kv_len, device=device)
        bonus = (1 + 7919 * (seed + b)) % VOCAB
        ids = [bonus] + [MASK_ID if mask_rows else (bonus + 13 * i) % VOCAB for i in range(1, ROWS)]
        rows = slice(ROWS * b, ROWS * (b + 1))
        inputs.input_ids[rows].copy_(torch.tensor(ids, device=device))
        inputs.positions[rows].copy_(keys)
        inputs.slot_mapping[rows].copy_(inputs.page_table[b][keys // PAGE].long() * PAGE + keys % PAGE)
        inputs.kv_len[b] = kv_len


def check(group, rank, label, run, inputs, out, ranks, expect_bits=None):
    requests = inputs.kv_len.numel()
    gathered = [(gather(k, group), gather(v, group)) for k, v in zip(inputs.k_caches, inputs.v_caches)]
    rank_caches = [[(k[r], v[r]) for k, v in gathered] for r in range(TP)]
    refs = {}
    for name, reference in (("exact", Reference(torch.float64)), ("bound", Reference(torch.float32, chunked=True))):
        caches = [[(k.clone(), v.clone()) for k, v in layers] for layers in rank_caches]
        rows = []
        for b in range(requests):
            r = slice(ROWS * b, ROWS * (b + 1))
            snap = {"input_ids": inputs.input_ids[r], "positions": inputs.positions[r],
                    "slot_mapping": inputs.slot_mapping[r], "page_table": inputs.page_table[b],
                    "kv_len": inputs.kv_len[b : b + 1], "cos_sin": inputs.cos_sin}
            rows.append(reference.forward(ranks, snap, caches))
        refs[name] = (torch.cat(rows), caches)
    before = [(k.clone(), v.clone()) for k, v in zip(inputs.k_caches, inputs.v_caches)]
    out.fill_(float("nan"))
    torch.cuda.synchronize()
    dist.barrier(group=group)
    start = time.time()
    run()
    torch.cuda.synchronize()
    logger.info("%s ran in %.3f ms", label, (time.time() - start) * 1e3)
    exact, exact_caches = refs["exact"]
    bound, bound_caches = refs["bound"]
    failures = [] if bool(torch.isfinite(out.float()).all()) else ["non-finite output"]
    worst = 1.0
    for b in range(requests):
        r = slice(ROWS * b, ROWS * (b + 1))
        slots = inputs.slot_mapping[r]
        valid = slots[slots >= 0]
        tensors = [("out", out[r], exact[r], bound[r])]
        for l in range(LAYERS):
            for i, name in ((0, "k"), (1, "v")):
                kv = inputs.k_caches[l] if i == 0 else inputs.v_caches[l]
                tensors.append((f"{name}{l}", kv[valid], exact_caches[rank][l][i][valid],
                                bound_caches[rank][l][i][valid]))
        for name, got, want, alt in tensors:
            c, c_bound = cosine(got, want), cosine(alt, want)
            limit = max(1.0 - TOLERANCE_FACTOR * max(1.0 - c_bound, 1e-6), MIN_COSINE)
            if name == "out":
                worst = min(worst, c)
            if c < limit:
                failures.append(f"request {b} {name}: cosine {c:.6f} < {limit:.6f}")
        for i, name in ((0, "k0"), (1, "v0")):
            cache = inputs.k_caches[0] if i == 0 else inputs.v_caches[0]
            if not within_one_row_ulp(cache[valid], exact_caches[rank][0][i][valid]):
                failures.append(f"request {b} {name}: not within one row ulp of the reference")
    valid = inputs.slot_mapping[inputs.slot_mapping >= 0]
    for (k, v), (k0, v0) in zip(zip(inputs.k_caches, inputs.v_caches), before):
        if not (torch.equal(k.index_fill(0, valid, 0), k0.index_fill(0, valid, 0))
                and torch.equal(v.index_fill(0, valid, 0), v0.index_fill(0, valid, 0))):
            failures.append("cache changed outside the blocks' slots")
            break
    outs = [None] * TP
    dist.all_gather_object(outs, out.cpu(), group=group)
    if not all(torch.equal(outs[0], o) for o in outs):
        failures.append("ranks differ")
    if expect_bits is not None and not torch.equal(out, expect_bits):
        failures.append("not bitwise equal to the earlier call")
    verdicts = [None] * TP
    dist.all_gather_object(verdicts, failures, group=group)
    failures = sorted({f"rank {r}: {f}" for r, fs in enumerate(verdicts) for f in fs})
    return {"case": label, "requests": requests, "worst_out_cosine": worst, "failures": failures[:8]}


def snapshot(inputs):
    return [(k.clone(), v.clone()) for k, v in zip(inputs.k_caches, inputs.v_caches)]


def restore(inputs, snap):
    for (k, v), (k0, v0) in zip(zip(inputs.k_caches, inputs.v_caches), snap):
        k.copy_(k0)
        v.copy_(v0)


def time_graph(plan, calls=10, replays=10):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            plan.run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            plan.run()
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    del graph
    return start.elapsed_time(end) * 1000 / (calls * replays)


def run_suite(group, rank, args):
    device = torch.device("cuda", torch.cuda.current_device())
    context = create_draft_batch_tp_context(group)
    results = []
    try:
        weights = make_weights(rank, device, args.seed)
        ranks = reference_ranks(weights, group)
        for requests in args.requests:
            kv_lens = [KV_CYCLE[(requests + b) % len(KV_CYCLE)] for b in range(requests)]
            if requests <= 3:
                kv_lens[0] = LONG_KV
            inputs = make_inputs(device, requests, max(kv_lens) + 64, args.seed + requests)
            out = torch.empty(ROWS * requests, HIDDEN, dtype=torch.bfloat16, device=device)
            plan = DraftBatchPlan(context, weights, inputs, out)
            stage(inputs, kv_lens, requests, mask_rows=True)
            snap = snapshot(inputs)
            results.append(check(group, rank, f"B{requests}_mask", plan.run, inputs, out, ranks))
            first = out.clone()
            restore(inputs, snap)
            results.append(check(group, rank, f"B{requests}_repeat", plan.run, inputs, out, ranks, expect_bits=first))
            # request independence: request 0's ids change, every other request's rows stay bitwise
            restore(inputs, snap)
            inputs.input_ids[1:ROWS] = (inputs.input_ids[1:ROWS] + 101) % VOCAB
            plan.run()
            torch.cuda.synchronize()
            same = bool(torch.equal(out[ROWS:], first[ROWS:]))
            results.append({"case": f"B{requests}_independent", "requests": requests, "worst_out_cosine": 1.0,
                            "failures": [] if same else ["other requests changed"]})
            # graph replay after changed inputs (token blocks, shifted KV lengths)
            restore(inputs, snap)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                plan.run()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan.run()
            torch.cuda.synchronize()
            cap = max(kv_lens) + 64  # the page tables' capacity
            stage(inputs, [max(ROWS, min(cap, k - 3 + 5 * (b % 4))) for b, k in enumerate(kv_lens)], requests + 50,
                  mask_rows=False)
            results.append(check(group, rank, f"B{requests}_graph", graph.replay, inputs, out, ranks))
            del graph
            results[-1]["graph_us"] = time_graph(plan)
        torch.cuda.synchronize()
    finally:
        context.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, nargs="+", default=[2, 4, 5, 16, 17, 32])
    parser.add_argument("--seed", type=int, default=4879)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if os.environ.get("RANK") == "0" else logging.WARNING)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        rank = dist.get_rank()
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
        group = dist.new_group(ranks=list(range(TP)), backend="gloo")
        results = run_suite(group, rank, args)
        if rank == 0:
            ok = all(not r["failures"] for r in results)
            for r in results:
                timing = f" {r['graph_us']:.1f} us/call" if "graph_us" in r else ""
                print(f"{r['case']}: cos {r['worst_out_cosine']:.5f}{timing} {'; '.join(r['failures'])}")
            print("PASS" if ok else "FAIL")
            if args.output:
                with open(args.output, "w") as f:
                    json.dump({"pass": ok, "results": results}, f, indent=1)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
