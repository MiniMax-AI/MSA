"""CUDA Graph E2E latency of the one-kernel TP4 decode Attention backends (mega, mega_v0).

Each Graph holds 120 public ``plan.run()`` calls that rotate over ``--slots`` independent weight /
cache sets per rank, so every call reads cold weights once the rotation exceeds twice the L2. The
backends share one TP4 context and are replayed in ABBA order; each sample is the slowest rank's time
of the second of two back-to-back replays divided by the call count, and a session's value is the
median of its timed replays. The second-captured backend can run up to ~1 % slower or faster from its
capture position alone, so every case runs two sessions with the capture order swapped and reports
the geometric mean of the two session medians.

Run on one node with four GPUs:

    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 \
        -m benchmarks.inference.high_tps.msa_v1.attention.benchmark --output /path/result.json
"""

import argparse
import json
import math
import os
import statistics

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.attention import (
    AttentionBuffers,
    AttentionCache,
    AttentionConfig,
    AttentionWeights,
    create_attention_plan,
    create_attention_runner,
    create_attention_tp_context,
)

HIDDEN = 6144
ROWS = 8
HEADS = 16
HEAD_DIM = 128
PAGE = 128
TOPK = 16
CALLS_PER_GRAPH = 120
BACKENDS = ("mega", "mega_v0")


def make_weights(device, generator):
    def e4m3(shape):
        return (torch.randn(shape, generator=generator, device=device) * 0.02).to(
            torch.float8_e4m3fn
        )

    def scales(count):
        return torch.randint(124, 129, (count,), generator=generator, device=device,
                             dtype=torch.uint8)

    def gamma(count):
        return (torch.randn(count, generator=generator, device=device) * 0.05).to(torch.bfloat16)

    return AttentionWeights(
        projection=e4m3((2560, HIDDEN)),
        projection_sf=scales(2560 * (HIDDEN // 32)),
        output_projection=e4m3((HIDDEN, HEADS * HEAD_DIM)),
        output_projection_sf=scales(HIDDEN * (HEADS * HEAD_DIM // 32)),
        input_norm=gamma(HIDDEN),
        q_norm=gamma(HEAD_DIM),
        k_norm=gamma(HEAD_DIM),
        qi_norm=gamma(HEAD_DIM),
        ki_norm=gamma(HEAD_DIM),
        post_attention_norm=gamma(HIDDEN),
    )


def make_cache(device, generator, kv_len):
    pages = (kv_len + PAGE - 1) // PAGE

    def payload():
        return torch.randint(0, 256, (pages, 1, PAGE, HEAD_DIM // 2), generator=generator,
                             device=device, dtype=torch.uint8)

    def scales():
        return torch.full((pages, 1, PAGE, HEAD_DIM // 16), 0.125, device=device).to(
            torch.float8_e4m3fn
        )

    return AttentionCache(
        k=payload(),
        v=payload(),
        ki=payload(),
        k_scale=scales(),
        v_scale=scales(),
        ki_scale=scales(),
        kv_indices=torch.arange(pages, dtype=torch.int32, device=device).view(1, pages),
        indexer_page_table=torch.arange(pages, dtype=torch.int32, device=device),
    )


def make_buffers(device):
    return AttentionBuffers(
        q=torch.empty((ROWS, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
        qi=torch.empty((ROWS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
        projection_data=torch.empty(ROWS * HIDDEN, dtype=torch.uint8, device=device),
        projection_scale=torch.empty(ROWS * (HIDDEN // 32), dtype=torch.uint8, device=device),
        projection_grid_epoch=torch.zeros(32, dtype=torch.int32, device=device),
        projection_special_partial=torch.empty(4 * 4 * ROWS * HEAD_DIM, dtype=torch.float32,
                                               device=device),
        projection_special_epochs=torch.zeros(128, dtype=torch.int32, device=device),
        kv_block_indexes=torch.full((ROWS, 1, TOPK), -1, dtype=torch.int32, device=device),
        output=torch.empty((ROWS, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
        output_scale=torch.empty(16 * 512, dtype=torch.uint8, device=device),
        attention_residual=torch.empty((ROWS, HIDDEN), dtype=torch.bfloat16, device=device),
        post_attention_norm=torch.empty((ROWS, HIDDEN), dtype=torch.bfloat16, device=device),
    )


def build_case(device, rank, seed, q_len, kv_len, slots):
    """Rank-local operands shared by every backend for one (Q, KV) case."""
    generator = torch.Generator(device=device).manual_seed(seed + rank * 100003)
    slot_mapping = torch.arange(kv_len - ROWS, kv_len, dtype=torch.int64, device=device)
    slot_mapping[: ROWS - q_len] = -1
    rope = torch.zeros((16, 64), dtype=torch.bfloat16, device=device)
    rope[:, :32] = 1.0
    return dict(
        layer_input=(torch.randn((ROWS, HIDDEN), generator=generator, device=device) * 0.75).to(
            torch.bfloat16),
        positions=torch.arange(ROWS, dtype=torch.int64, device=device),
        slot_mapping=slot_mapping,
        cos_sin_cache=rope,
        layers=[(make_weights(device, generator), make_cache(device, generator, kv_len))
                for _ in range(slots)],
        plan_info=create_attention_plan(
            torch.tensor([ROWS], dtype=torch.int32), torch.tensor([kv_len], dtype=torch.int32),
            topk=TOPK, device=device,
        ),
    )


def capture_backend(case, backend, context, q_len):
    buffers = make_buffers(case["layer_input"].device)
    plans = []
    for weights, cache in case["layers"]:
        runner = create_attention_runner(weights=weights, tp_context=context, backend=backend,
                                         config=AttentionConfig())
        plans.append(runner.prepare(
            q_len=q_len, layer_input=case["layer_input"], positions=case["positions"],
            slot_mapping=case["slot_mapping"], cos_sin_cache=case["cos_sin_cache"], cache=cache,
            buffers=buffers, plan_info=case["plan_info"],
        ))
    for plan in plans:  # the eager warmup also builds the backend
        plan.run()
    torch.cuda.synchronize()
    dist.barrier()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for call in range(CALLS_PER_GRAPH):
            plans[call % len(plans)].run()
    torch.cuda.synchronize()
    return graph, plans, buffers


def timed_replay(graph):
    # Only the second of two back-to-back replays is timed: the host barrier releases the ranks
    # with up to ~1 ms of skew that the TP4 mailbox would charge to the first calls, and the first
    # replay ends with every rank aligned.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    dist.barrier()
    graph.replay()
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    local = torch.tensor([start.elapsed_time(end) * 1000.0 / CALLS_PER_GRAPH])
    gathered = [torch.zeros(1) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    return max(value.item() for value in gathered)


def run_session(case, backends, context, q_len, warmup, replays):
    graphs, keep = {}, []
    for backend in backends:
        graph, plans, buffers = capture_backend(case, backend, context, q_len)
        graphs[backend] = graph
        keep.append((plans, buffers))
    for _ in range(warmup):
        for backend in backends:
            timed_replay(graphs[backend])
    samples = {backend: [] for backend in backends}
    for replay in range(replays):
        for backend in backends if replay % 2 == 0 else backends[::-1]:
            samples[backend].append(timed_replay(graphs[backend]))
    del graphs, keep
    torch.cuda.synchronize()
    return samples


def run_case(device, rank, args, q_len, kv_len, context):
    case = build_case(device, rank, args.seed, q_len, kv_len, args.slots)
    sessions = [run_session(case, order, context, q_len, args.warmup, args.replays)
                for order in (list(args.backends), list(args.backends)[::-1])]
    result = {}
    for backend in args.backends:
        medians = [statistics.median(session[backend]) for session in sessions]
        cv = max(statistics.pstdev(session[backend]) / statistics.fmean(session[backend])
                 for session in sessions)
        result[backend] = dict(latency_us=math.sqrt(medians[0] * medians[1]),
                               session_medians_us=medians, cv=cv)
    del case
    torch.cuda.synchronize()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    parser.add_argument("--kv-lens", nargs="+", type=int,
                        default=(2048, 8192, 32768, 131072, 524288, 1048576))
    parser.add_argument("--q", nargs="+", type=int, default=(8,))
    parser.add_argument("--slots", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--replays", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    assert dist.get_world_size() == 4
    context = create_attention_tp_context(
        backend="mega", group_id=f"attn-bench-{os.environ['MASTER_PORT']}"
    )
    properties = torch.cuda.get_device_properties(device)
    report = dict(device=properties.name, sm_count=properties.multi_processor_count,
                  torch=torch.__version__, cuda=torch.version.cuda,
                  calls_per_graph=CALLS_PER_GRAPH, slots=args.slots, warmup=args.warmup,
                  replays=args.replays, cases=[])
    try:
        for q_len in args.q:
            for kv_len in args.kv_lens:
                result = run_case(device, rank, args, q_len, kv_len, context)
                report["cases"].append(dict(q=q_len, kv_len=kv_len, result=result))
                if rank == 0:
                    summary = "  ".join(f"{backend} {value['latency_us']:.2f} us (cv {value['cv']:.3f})"
                                        for backend, value in result.items())
                    print(f"q={q_len} kv={kv_len}  {summary}", flush=True)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        context.close()
        if rank == 0 and args.output:
            with open(args.output, "w") as handle:
                json.dump(report, handle, indent=1)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
