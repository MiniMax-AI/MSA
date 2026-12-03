#!/usr/bin/env python3
"""Fair CUDA-Graph benchmark for the Q8KV4 MSA v2 inference indexer (bs=1).

Same protocol as the attention benchmark: a retained multi-invocation CUDA
Graph captured outside timing, warmup replays, per-replay CUDA-event timing, and
a spread gate. The Q8KV4 inputs (E4M3 Q, NVFP4-packed compact centers with a
per-16 E4M3 scale) are built once before capture; the on-device NVFP4 -> E4M3
dequant is part of the measured ``runner.run`` (the K dequant stage), so it is not
precomputed. The FLOPs model counts a dense causal score GEMM over visible tokens,
while the runtime also covers the dequant and the TopK select:
2 * INDEX_DIM * INDEX_HEADS * sum(visible tokens per query).

The full suite uses every selected real batch-size-1 benchmark shape. The smoke
suite uses the 16 representative strata and is diagnostic only.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from datas.inference.cases import load_prefill_benchmark_cases  # noqa: E402
from inference.msa_v2.indexer.q8kv4 import InferenceIndexerRunner  # noqa: E402

INDEX_HEADS = 16
INDEX_DIM = 128
PAGE_SIZE = 128
COMPACT_PAGE_SIZE = PAGE_SIZE // 16 * 4  # four centers per 16-token block
SCALE_GROUP_SIZE = 16
MAX_SPREAD = 1.25
E4M3 = torch.float8_e4m3fn

# Bucketize boundaries between adjacent signed E2M1 magnitudes (round-to-nearest).
_E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def benchmark_cases(suite: str):
    """Return the diagnostic smoke or formal full real-shape selection."""
    if suite not in {"smoke", "full"}:
        raise ValueError("suite must be 'smoke' or 'full'")
    selections = load_prefill_benchmark_cases(operator="msa_v2_indexer")
    if suite == "smoke":
        selections = tuple(
            selection for selection in selections if selection.is_representative
        )
    return selections


def _quantize_k_to_nvfp4(k_e4m3):
    """Quantize E4M3 K ``[n, 1, 128]`` -> packed NVFP4 + per-16 E4M3 scale.

    Each 16-channel group is scaled by ``amax / 6`` (rounded to E4M3), then
    every channel is rounded to the nearest signed E2M1 code and two codes are
    packed per byte (even channel low nibble, odd channel high nibble).
    """
    device = k_e4m3.device
    vals = k_e4m3.float()
    n, h, d = vals.shape
    num_groups = d // SCALE_GROUP_SIZE
    grouped = vals.reshape(n, h, num_groups, SCALE_GROUP_SIZE)
    amax = grouped.abs().amax(dim=-1)
    scale_f = torch.where(amax == 0, 1.0, amax / 6.0).to(E4M3).float()
    tiny = torch.finfo(E4M3).tiny
    scale_f = torch.where((amax != 0) & (scale_f == 0), tiny, scale_f)
    scaled = (grouped / scale_f.unsqueeze(-1)).reshape(n, h, d)
    boundaries = torch.tensor(_E2M1_BOUNDARIES, dtype=torch.float32, device=device)
    magnitude = torch.bucketize(scaled.abs(), boundaries).to(torch.uint8)
    sign = (scaled < 0).to(torch.uint8) * 8
    nibbles = sign | magnitude
    fp4_packed = nibbles[:, :, 0::2] | (nibbles[:, :, 1::2] << 4)
    return fp4_packed, scale_f.to(E4M3)


def _build_inputs(q_len, kv_len, device):
    """Build the kernel-fed Q8KV4 tensors for one (q_len, kv_len) shape.

    Each logical 128-token page holds 32 compact center rows. The centers are
    cast to E4M3, quantized to NVFP4 and laid out ``[pages, 1, 32, *]``. Returns
    tensors ready for ``runner.run``; the dequant runs on device.
    """
    generator = torch.Generator(device=device)
    generator.manual_seed(q_len + kv_len)
    qi = torch.randn(
        (q_len, INDEX_HEADS, INDEX_DIM),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).bfloat16()
    num_pages = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE
    ki = torch.randn(
        (num_pages * COMPACT_PAGE_SIZE, 1, INDEX_DIM),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).bfloat16()
    q_e4m3 = qi.to(E4M3).contiguous()

    fp4_flat, scale_flat = _quantize_k_to_nvfp4(ki.to(E4M3))
    k_packed = (
        fp4_flat.reshape(num_pages, COMPACT_PAGE_SIZE, 1, INDEX_DIM // 2)
        .transpose(1, 2)
        .contiguous()
    )
    k_scale = (
        scale_flat.reshape(
            num_pages, COMPACT_PAGE_SIZE, 1, INDEX_DIM // SCALE_GROUP_SIZE
        )
        .transpose(1, 2)
        .contiguous()
    )
    return q_e4m3, k_packed, k_scale


def bench_case(selection, args) -> dict:
    case = selection.case
    q_len = case.query_lens[0]
    kv_len = case.final_kv_lens[0]
    device = torch.device("cuda")
    q_e4m3, k_packed, k_scale = _build_inputs(q_len, kv_len, device)
    runner = InferenceIndexerRunner(q_len, kv_len, device)

    # Warm compilation and bind this case's caller-owned workspace before
    # capture. The exact selection is the post-timing correctness anchor.
    topk_idx, topk_length = runner.run(q_e4m3, k_packed, k_scale)
    torch.cuda.synchronize()
    baseline_idx = topk_idx.clone()
    baseline_length = topk_length.clone()

    def launch() -> None:
        runner.run(q_e4m3, k_packed, k_scale)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(args.invocations):
            launch()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(args.invocations):
                launch()
    stream.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            graph.replay()
    stream.synchronize()
    samples = []
    for _ in range(args.replays):
        with torch.cuda.stream(stream):
            start.record(stream)
            graph.replay()
            end.record(stream)
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / args.invocations)
    spread = max(samples) / min(samples)
    if spread > MAX_SPREAD:
        raise RuntimeError(f"unstable timing: max/min {spread:.3f} > {MAX_SPREAD}")

    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    torch.cuda.current_stream().wait_stream(stream)
    topk_idx2, topk_length2 = runner.run(q_e4m3, k_packed, k_scale)
    torch.cuda.synchronize()
    assert torch.equal(topk_length2, baseline_length), (
        "post-timing selection lengths diverged"
    )
    assert torch.equal(topk_idx2, baseline_idx), "post-timing selection ids diverged"
    idx = topk_idx2[0].long()
    lengths = topk_length2[0].long()
    slots = torch.arange(idx.shape[-1], device=idx.device)
    valid = slots[None, :] < lengths[:, None]
    num_blocks = (kv_len + 15) // 16
    assert bool(((idx >= 0) & (idx < num_blocks) | ~valid).all()), (
        "post-timing selection ids out of range"
    )
    ordered = torch.sort(torch.where(valid, idx, num_blocks), dim=1).values
    assert not bool(((ordered[:, 1:] == ordered[:, :-1]) & valid[:, 1:]).any()), (
        "post-timing selection ids not unique"
    )

    visible = kv_len - q_len + torch.arange(q_len, dtype=torch.float64) + 1
    flops = int(2 * INDEX_DIM * INDEX_HEADS * float(visible.sum()))
    mean_us = statistics.fmean(samples)
    result = {
        "case": case.case_id,
        "tags": selection.tags,
        "representative_weight": selection.representative_weight,
        "stratum": selection.stratum,
        "count": case.count,
        "batch_size": 1,
        "prefix_len": case.prefix_lens[0],
        "q_len": q_len,
        "kv_len": kv_len,
        "mean_us": mean_us,
        "median_us": statistics.median(samples),
        "min_us": min(samples),
        "spread": spread,
        "invocations_per_replay": args.invocations,
        "useful_flops": flops,
        "useful_tflops": flops / (mean_us / 1.0e3) / 1.0e9,
        "flops_model": "dense causal score GEMM; runtime includes NVFP4 dequant + score + TopK",
        "correctness": "passed (bitwise-stable ids/lengths and valid post-timing selection)",
    }
    graph.reset()
    runner.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--invocations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if torch.cuda.get_device_capability() not in {(10, 0), (10, 3)}:
        raise RuntimeError("SM100-family GPU (B200/GB300) required")

    selections = benchmark_cases(args.suite)
    rows = [bench_case(selection, args) for selection in selections]
    for row in rows:
        print(json.dumps(row))
    is_formal = args.suite == "full" and len(rows) == 128
    representative = (
        [row for row in rows if "representative" in row["tags"]] if is_formal else []
    )
    represented_calls = sum(int(row["representative_weight"]) for row in representative)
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
        "aggregate": {
            "formal": is_formal,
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
