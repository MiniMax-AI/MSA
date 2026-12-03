#!/usr/bin/env python3
"""Fair CUDA-Graph benchmark for the MSA v2 inference prefill attention kernel.

Protocol (per case): correctness gate first, then a retained CUDA Graph
holding ``--invocations`` back-to-back kernel calls captured outside timing,
a poisoned-replay repaint gate, ``--warmup`` un-timed replays, ``--replays``
timed replays (one CUDA-event interval per replay, reported as us per
invocation), a max/min spread gate, and a post-timing correctness re-check.
Compilation, planning, allocation, and capture never touch the timed region.

Run:
    python benchmarks/inference/msa_v2/attention/benchmark.py --suite full \
        --out inference_attention_bench.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from benchmarks.inference.msa_v2.attention.cases import (  # noqa: E402
    prefill_cases,
)
from benchmarks.sparse_indices import inference_topk  # noqa: E402
from datas.inference.tensors import cumulative_lengths  # noqa: E402
from inference.msa_v2.attention import sparse_attn_fp8_prefill_func  # noqa: E402

MAX_SPREAD = 1.25


def _graph_timing(launch, *, invocations, warmup, replays):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(invocations):
            launch()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(invocations):
                launch()
    stream.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            graph.replay()
    stream.synchronize()
    samples = []
    for _ in range(replays):
        with torch.cuda.stream(stream):
            start.record(stream)
            graph.replay()
            end.record(stream)
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / invocations)
    spread = max(samples) / min(samples)
    if spread > MAX_SPREAD:
        raise RuntimeError(f"unstable timing: max/min {spread:.3f} > {MAX_SPREAD}")
    return graph, stream, {
        "mean_us": statistics.fmean(samples),
        "median_us": statistics.median(samples),
        "min_us": min(samples),
        "max_us": max(samples),
        "spread": spread,
        "invocations_per_replay": invocations,
        "timed_replays": replays,
    }


def bench_prefill(case, args) -> dict:
    device = torch.device("cuda")
    generator = torch.Generator(device=device)
    generator.manual_seed(case.seed)
    q_source = torch.empty(
        (case.total_q, 128, 256), dtype=torch.bfloat16, device=device
    )
    q_source.normal_(generator=generator).mul_(0.5)
    q = q_source.to(torch.float8_e4m3fn)
    kv_source = torch.empty(
        (case.total_k, 1, 256), dtype=torch.bfloat16, device=device
    )
    kv_source.normal_(generator=generator).mul_(0.5)
    kv = kv_source.to(torch.float8_e4m3fn)
    del q_source, kv_source
    indices, counts = inference_topk(case.query_lens, case.final_kv_lens, case.seed)
    topk = torch.from_numpy(indices).unsqueeze(0).to(device)
    lengths = torch.from_numpy(counts).unsqueeze(0).to(device)
    out = torch.empty((case.total_q, 128, 192), dtype=torch.bfloat16, device=device)
    cu_q = torch.tensor(
        cumulative_lengths(case.query_lens), dtype=torch.int32, device=device
    )
    cu_k = torch.tensor(
        cumulative_lengths(case.final_kv_lens), dtype=torch.int32, device=device
    )

    def launch() -> None:
        sparse_attn_fp8_prefill_func(
            q,
            kv,
            topk,
            topk_length=lengths,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            out=out,
        )

    launch()
    torch.cuda.synchronize()
    baseline = out.clone()
    assert torch.isfinite(out.float()).all(), f"{case.name}: non-finite output"

    graph, stream, stats = _graph_timing(
        launch,
        invocations=args.invocations,
        warmup=args.warmup,
        replays=args.replays,
    )
    out.fill_(float("nan"))
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    assert torch.equal(out, baseline), f"{case.name}: replay diverged"

    runtime_ms = stats["mean_us"] / 1.0e3
    return {
        "kernel": "prefill",
        "case": case.name,
        "tags": case.tags,
        "representative_weight": case.representative_weight,
        "stratum": case.stratum,
        "count": case.shape.count,
        "batch_size": case.batch,
        "query_lens": case.query_lens,
        "prefix_lens": case.prefix_lens,
        "final_kv_lens": case.final_kv_lens,
        "total_q": case.total_q,
        "total_k": case.total_k,
        **stats,
        "useful_flops": case.useful_flops,
        "useful_tflops": case.useful_flops / runtime_ms / 1.0e9,
        "flops_model": "sparse useful: QK + PV",
        "correctness": "passed (bitwise replay vs eager launch)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--kernel", choices=("prefill",), default="prefill")
    parser.add_argument("--invocations", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--replays", type=int, default=100)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if torch.cuda.get_device_capability() not in {(10, 0), (10, 3)}:
        raise RuntimeError("SM100-family GPU (B200/GB300) required")
    torch.backends.cuda.matmul.allow_tf32 = False

    rows = []
    # prefill runs ~ms-scale; keep replays bounded via fewer invocations
    args.invocations = args.invocations or 10
    for case in prefill_cases(args.suite):
        rows.append(bench_prefill(case, args))
        print(json.dumps(rows[-1]))

    is_formal_prefill = args.suite == "full" and len(rows) == 128
    representative = (
        [row for row in rows if "representative" in row["tags"]]
        if is_formal_prefill
        else []
    )
    represented_calls = sum(
        int(row["representative_weight"]) for row in representative
    )
    weighted_time = sum(
        int(row["representative_weight"]) * float(row["mean_us"])
        for row in representative
    )
    weighted_flops = sum(
        int(row["representative_weight"]) * int(row["useful_flops"])
        for row in representative
    )
    result = {
        "device": torch.cuda.get_device_name(0),
        "suite": args.suite,
        "protocol": {
            "warmup_replays": args.warmup,
            "timed_replays": args.replays,
            "max_spread": MAX_SPREAD,
            "capture_outside_timing": True,
        },
        "prefill_aggregate": {
            "formal": is_formal_prefill,
            "representative_cases": len(representative),
            "represented_calls": represented_calls,
            "weighted_mean_latency_us": (
                weighted_time / represented_calls if represented_calls else None
            ),
            "aggregate_useful_tflops": (
                weighted_flops / weighted_time / 1.0e6 if weighted_time else None
            ),
        },
        "results": rows,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
