"""CUDA Graph E2E latency of TP4 decode Attention calls of B requests (non-mega, mega, composed).

The protocol of ``benchmark.py`` with ``B`` requests per call (each with its own pages, page-table
row and KV length; 8 physical rows per request): 120 public ``plan.run()`` calls per CUDA Graph
rotating over ``--slots`` weight / cache sets, the second of two back-to-back replays timed, the
slowest rank, ABBA order inside a session, and two sessions with the capture order reversed (the
per-backend value is the geometric mean of the two session medians). ``--backend`` (alias
``--backends``) selects any of ``non-mega`` (the default ``create_attention_runner(backend=None)``
stage-kernel chains), ``mega`` (the single kernel), ``mega-long`` (the long variant of the mega
backend, ``variant="long"``: the modules whose every kernel instance compiles the context-parallel
indexer mode, on a context with peer mappings; the cells a host routes to it are those of
``mega_attention.selects_long``) and ``composed`` (the deprecated multi-kernel
backend kept as the multi-request baseline; it needs FlashInfer and the MSA Q8KV4 package); each
backend has its own TP4 context. Every case reports each backend's ``us`` and, per pair present,
``speedup`` (composed / mega), ``speedup_non_mega`` (composed / non-mega),
``mega_over_non_mega`` (non-mega / mega) and ``long_over_mega`` (mega / mega-long; only where the
long variant's module is a separate build, ``long_module``: 10-12 and 17-32 requests, the other
request counts' long module being the default module), with ``long_selected``, the choice of
``mega_attention.selects_long`` for the case.

    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 \\
        -m benchmarks.inference.high_tps.msa_v1.attention.batch_benchmark \\
        --batch 1 2 4 8 16 32 --kv-lens 2048 32768 1048576 --neighbor-mb 256 --output result.json

``--mixed 2048,1048576`` adds a case whose requests use the listed KV lengths.

``--neighbor-mb N`` (cold L2, the real call pattern with the layer's MoE between two Attention
calls) streams an N MB buffer through L2 after every call inside each Graph the way the mega MoE
streams its weights: non-coherent loads that bypass L1 under an L2 evict-first policy. The lines a
call leaves dirty are written back during the stream and the rotating weight / cache sets stay
cold, while the small L2-resident state the kernels carry from call to call (code, the shared
workspace, per-step inputs) survives, as it does in the decode layer. A default-policy read sweep
would evict that state too, which the layer never does, and overcharge the single-kernel ``mega``
backend by 9-16 us per call at up to 8 requests (the composed baseline by 6-11 us; B300, against
the decode-layer benchmark). A neighbour-only Graph is timed in the same ABBA order and every
backend reports ``us`` = its per-call time minus the neighbour's (``us_with_neighbor`` keeps the
raw value).

``COMPOSED_KV_SPLITS=auto`` runs the composed baseline with the Attention wrapper's own split
count (one split and no reduction kernel at large B) instead of the backend's fixed eight splits.
"""

import argparse
import functools
import json
import math
import os
import statistics

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load_inline

from benchmarks.inference.high_tps.msa_v1.attention.benchmark import (
    CALLS_PER_GRAPH,
    HEAD_DIM,
    HEADS,
    HIDDEN,
    PAGE,
    TOPK,
    make_weights,
    timed_replay,
)
from inference.high_tps.msa_v1.attention import (
    AttentionBuffers,
    AttentionCache,
    AttentionConfig,
    create_attention_plan,
    create_attention_runner,
    create_attention_tp_context,
    create_batch_attention_plan,
)
from inference.high_tps.msa_v1.attention.plan import ComposedBuffers
from inference.high_tps.msa_v1.mega_attention import long_variant_batches, selects_long

ROWS_PER_REQUEST = 8
_NEIGHBOR_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// One pass over `vectors` 16-byte words: non-coherent loads that skip L1 and carry an L2 evict-first
// policy, so the stream replaces its own lines first and leaves the rest of L2 in place.
__global__ void stream_evict_first(const int4 *__restrict__ data, int64_t vectors, int *sink) {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  int checksum = 0;
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < vectors;
       i += int64_t(gridDim.x) * blockDim.x) {
    int x, y, z, w;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.s32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                 : "l"(data + i), "l"(policy));
    checksum ^= x ^ y ^ z ^ w;
  }
  if (checksum == 0x7f123456) *sink = checksum;  // keeps the loads; the buffer holds ones
}

void stream(torch::Tensor data, torch::Tensor sink) {
  constexpr int kThreads = 512, kBlocksPerSm = 4;
  int const blocks = at::cuda::getCurrentDeviceProperties()->multiProcessorCount * kBlocksPerSm;
  stream_evict_first<<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const int4 *>(data.data_ptr()), data.numel() / 16, sink.data_ptr<int>());
}
"""


@functools.cache
def _neighbor_module():
    return load_inline(
        name="msa_v1_attention_benchmark_neighbor",
        cpp_sources="void stream(torch::Tensor data, torch::Tensor sink);",
        cuda_sources=_NEIGHBOR_SOURCE,
        functions=["stream"],
        extra_cuda_cflags=["-gencode=arch=compute_100a,code=sm_100a",
                           "-gencode=arch=compute_103a,code=sm_103a"],
    )


class Neighbor:
    """The --neighbor-mb stream: an N MB buffer read through L2 with an evict-first policy."""

    def __init__(self, megabytes, device):
        self.data = torch.ones(megabytes << 20, dtype=torch.uint8, device=device)
        self.sink = torch.zeros(1, dtype=torch.int32, device=device)
        self.module = _neighbor_module()

    def run(self):
        self.module.stream(self.data, self.sink)
BACKENDS = ("non-mega", "mega", "mega-long", "composed")
# The benchmark's backend names and the create_attention_runner / context backend they select.
API_BACKEND = {"non-mega": None, "mega": "mega", "mega-long": "mega", "composed": "composed"}
# The mega backend variant of a backend name (create_attention_runner(variant=...)).
API_VARIANT = {"mega-long": "long"}


def rope_cache(device):
    cache = torch.zeros((16, 64), dtype=torch.bfloat16, device=device)
    cache[:, :32] = 1.0
    return cache


def make_cache(device, generator, kv_lens):
    """Request b owns a contiguous block of pages and row b of both page tables."""
    pages = [(kv + PAGE - 1) // PAGE for kv in kv_lens]
    total, width = sum(pages), max(pages)

    def payload():
        return torch.randint(0, 256, (total, 1, PAGE, HEAD_DIM // 2), generator=generator,
                             device=device, dtype=torch.uint8)

    def scales():
        return torch.full((total, 1, PAGE, HEAD_DIM // 16), 0.125, device=device).to(
            torch.float8_e4m3fn)

    table = torch.zeros((len(kv_lens), width), dtype=torch.int32, device=device)
    base = 0
    for request, count in enumerate(pages):
        table[request, :count] = torch.arange(base, base + count, dtype=torch.int32, device=device)
        base += count
    cache = AttentionCache(
        k=payload(), v=payload(), ki=payload(), k_scale=scales(), v_scale=scales(),
        ki_scale=scales(), kv_indices=table,
        indexer_page_table=table.clone() if len(kv_lens) > 1 else table.clone().view(-1),
    )
    return cache, pages


def make_buffers(device, batch, q_len):
    rows = ROWS_PER_REQUEST * batch
    computed = q_len if batch == 1 else rows  # rows the composed backend computes

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    composed = ComposedBuffers(
        input_norm=empty((computed, HIDDEN), torch.bfloat16),
        input_quant=empty((computed, HIDDEN), torch.float8_e4m3fn),
        input_scale=empty((128 * 192 * ((computed + 127) // 128),), torch.uint8),
        projection_output=empty((computed, 2560), torch.bfloat16),
        attention_bf16=empty((computed, HEADS, HEAD_DIM), torch.bfloat16),
        output_projection_local=empty((computed, HIDDEN), torch.bfloat16),
        tp_sum=empty((computed, HIDDEN), torch.bfloat16),
    )
    return AttentionBuffers(
        q=empty((rows, HEADS, HEAD_DIM), torch.float8_e4m3fn),
        qi=empty((rows, HEAD_DIM), torch.float8_e4m3fn),
        projection_data=empty(rows * HIDDEN, torch.uint8),
        projection_scale=empty(rows * (HIDDEN // 32), torch.uint8),
        projection_grid_epoch=torch.zeros(32, dtype=torch.int32, device=device),
        projection_special_partial=empty(4 * 4 * rows * HEAD_DIM, torch.float32),
        projection_special_epochs=torch.zeros(128, dtype=torch.int32, device=device),
        kv_block_indexes=torch.full((rows, 1, TOPK), -1, dtype=torch.int32, device=device),
        output=empty((rows, HEADS, HEAD_DIM), torch.float8_e4m3fn),
        output_scale=empty(16 * 512 * ((rows + 127) // 128), torch.uint8),
        attention_residual=empty((rows, HIDDEN), torch.bfloat16),
        post_attention_norm=empty((rows, HIDDEN), torch.bfloat16),
        composed=composed,
    )


def build_case(device, rank, seed, q_len, kv_lens, slots):
    """Rank-local operands shared by every backend for one (Q, per-request KV) case."""
    generator = torch.Generator(device=device).manual_seed(seed + rank * 100003)
    batch = len(kv_lens)
    rows = ROWS_PER_REQUEST * batch
    layers = [(make_weights(device, generator), make_cache(device, generator, kv_lens))
              for _ in range(slots)]
    # Physical slot of row r of request b (contiguous pages per request, one layout per slot).
    pages = layers[0][1][1]
    slot_mapping = torch.empty(rows, dtype=torch.int64, device=device)
    base = 0
    for request, kv in enumerate(kv_lens):
        slot_mapping[8 * request:8 * request + 8] = torch.arange(
            base * PAGE + kv - 8, base * PAGE + kv, dtype=torch.int64, device=device)
        slot_mapping[8 * request:8 * request + 8 - q_len] = -1
        base += pages[request]
    lengths = torch.tensor(kv_lens, dtype=torch.int32)
    if batch == 1:
        plan_info = create_attention_plan(torch.tensor([8], dtype=torch.int32), lengths,
                                          topk=TOPK, device=device)
    else:
        plan_info = create_batch_attention_plan(lengths, device=device)
    return dict(
        batch=batch,
        layer_input=(torch.randn((rows, HIDDEN), generator=generator, device=device) * 0.75).to(
            torch.bfloat16),
        positions=torch.arange(8, dtype=torch.int64, device=device).repeat(batch),
        slot_mapping=slot_mapping,
        cos_sin_cache=rope_cache(device),
        layers=[(weights, cache) for weights, (cache, _) in layers],
        plan_info=plan_info,
    )


def capture_backend(case, backend, context, q_len, neighbor=None):
    buffers = make_buffers(case["layer_input"].device, case["batch"], q_len)
    plans = []
    for weights, cache in case["layers"]:
        runner = create_attention_runner(weights=weights, tp_context=context,
                                         backend=API_BACKEND[backend], variant=API_VARIANT.get(backend),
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
            if neighbor is not None:
                neighbor.run()
    torch.cuda.synchronize()
    return graph, plans, buffers


def capture_neighbor(neighbor):
    neighbor.run()
    torch.cuda.synchronize()
    dist.barrier()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(CALLS_PER_GRAPH):
            neighbor.run()
    torch.cuda.synchronize()
    return graph


def run_case(device, rank, args, q_len, kv_lens, contexts):
    case = build_case(device, rank, args.seed, q_len, kv_lens, args.slots)
    names = list(args.backends)
    neighbor = None
    if args.neighbor_mb > 0:
        neighbor = Neighbor(args.neighbor_mb, device)
        names.append("neighbor")
    sessions = []
    for order in (names, names[::-1]):
        graphs, keep = {}, []
        for name in order:
            if name == "neighbor":
                graphs[name] = capture_neighbor(neighbor)
                continue
            graph, plans, buffers = capture_backend(case, name, contexts[name], q_len, neighbor)
            graphs[name] = graph
            keep.append((plans, buffers))
        for _ in range(args.warmup):
            for name in order:
                timed_replay(graphs[name])
        samples = {name: [] for name in order}
        for replay in range(args.replays):
            for name in order if replay % 2 == 0 else order[::-1]:
                samples[name].append(timed_replay(graphs[name]))
        sessions.append({name: dict(median_us=statistics.median(values),
                                    cv=statistics.pstdev(values) / statistics.fmean(values))
                         for name, values in samples.items()})
        del graphs, keep
        torch.cuda.synchronize()
    del case
    torch.cuda.synchronize()
    result = {name: dict(us=math.sqrt(sessions[0][name]["median_us"] * sessions[1][name]["median_us"]),
                         sessions=[session[name] for session in sessions]) for name in names}
    if neighbor is not None:
        for name in args.backends:
            result[name]["us_with_neighbor"] = result[name]["us"]
            result[name]["us"] = result[name]["us"] - result["neighbor"]["us"]
        del neighbor
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", "--backend", nargs="+", choices=BACKENDS, default=BACKENDS)
    parser.add_argument("--batch", nargs="+", type=int, default=(1, 2, 4, 8, 16, 32))
    parser.add_argument("--kv-lens", nargs="+", type=int,
                        default=(2048, 8192, 32768, 131072, 524288, 1048576))
    parser.add_argument("--mixed", nargs="*", default=(), help="comma-separated per-request KV lengths")
    parser.add_argument("--q", type=int, default=8)
    parser.add_argument("--slots", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--neighbor-mb", type=int, default=0)
    parser.add_argument("--peer-mappings", choices=("on", "off"), default="on",
                        help="mega context with peer mappings (its context-parallel indexer mode; "
                             "the mega-long context always has them)")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    composed_kv_splits = os.environ.get("COMPOSED_KV_SPLITS", "")
    if composed_kv_splits not in ("", "auto"):
        raise ValueError("COMPOSED_KV_SPLITS supports 'auto' only")
    if composed_kv_splits == "auto" and "composed" in args.backends:
        from inference.msa_v1.attention.decode import q8kv4

        plan = q8kv4.BatchDecodeWithPagedKVCacheWrapper.plan

        def plan_auto(self, *positional, **keywords):
            if "num_kv_splits" in keywords:
                keywords["num_kv_splits"] = None
            return plan(self, *positional, **keywords)

        q8kv4.BatchDecodeWithPagedKVCacheWrapper.plan = plan_auto

    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    assert dist.get_world_size() == 4
    cases = [[kv] * batch for batch in args.batch for kv in args.kv_lens]
    cases += [[int(value) for value in spec.split(",")] for spec in args.mixed]
    max_tokens = ROWS_PER_REQUEST * max(len(kv_lens) for kv_lens in cases)
    port = os.environ["MASTER_PORT"]
    contexts = {backend: create_attention_tp_context(backend=API_BACKEND[backend],
                                                     max_tokens=max_tokens,
                                                     group_id=f"attn-batch-bench-{backend}-{port}",
                                                     peer_mappings=backend == "mega-long"
                                                     or (backend == "mega" and args.peer_mappings == "on"))
                for backend in args.backends}
    properties = torch.cuda.get_device_properties(device)
    report = dict(device=properties.name, sm_count=properties.multi_processor_count,
                  torch=torch.__version__, cuda=torch.version.cuda, q=args.q,
                  calls_per_graph=CALLS_PER_GRAPH, slots=args.slots, warmup=args.warmup,
                  replays=args.replays, neighbor_mb=args.neighbor_mb,
                  composed_kv_splits=composed_kv_splits or "8", cases=[])
    # The request counts whose long variant is a separate build (the others' long module is the default module).
    separate = long_variant_batches(device.index) if "mega-long" in args.backends else ()
    try:
        for kv_lens in cases:
            result = run_case(device, rank, args, args.q, kv_lens, contexts)
            entry = dict(batch=len(kv_lens), kv_lens=kv_lens, result=result)
            if "mega-long" in result:
                entry["long_module"] = "separate" if len(kv_lens) in separate else "default"
                entry["long_selected"] = selects_long(device.index, len(kv_lens), kv_lens)
            for key, slower, faster in (("speedup", "composed", "mega"),
                                        ("speedup_non_mega", "composed", "non-mega"),
                                        ("mega_over_non_mega", "non-mega", "mega"),
                                        ("long_over_mega", "mega", "mega-long")):
                if slower in result and faster in result and (key != "long_over_mega"
                                                              or entry["long_module"] == "separate"):
                    entry[key] = result[slower]["us"] / result[faster]["us"]
            report["cases"].append(entry)
            if rank == 0:
                label = (f"B={len(kv_lens)} kv={kv_lens[0] if len(set(kv_lens)) == 1 else kv_lens}")
                summary = "  ".join(f"{name} {value['us']:.2f} us" for name, value in result.items())
                ratios = "".join(f"  {key} {entry[key]:.3f}" for key in
                                 ("speedup", "speedup_non_mega", "mega_over_non_mega", "long_over_mega")
                                 if key in entry)
                print(f"{label}  {summary}{ratios}", flush=True)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        for context in contexts.values():
            context.close()
        if rank == 0 and args.output:
            with open(args.output, "w") as handle:
                json.dump(report, handle, indent=1)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
