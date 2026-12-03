#!/usr/bin/env python3
"""CUDA Graph E2E benchmark for TP1 Q8KV8 paged sparse decode.

The formal suites consume the canonical decode workload manifest without
copying its shape table or production weights. The diagnostic suite is an
unweighted qlen-8/16, batch-1-through-64 grid at the largest canonical
sequence length; diagnostic rows never contribute to a formal aggregate.

Only the device work captured from the public
``BatchAttentionWithPagedKVCacheWrapper.run()`` is timed, including its
per-call TopK translation; the wrapper selects the kernel family from the
batch shape. Compilation, planning, metadata validation, allocation, input
generation, graph capture, warmup, and correctness checks are outside the
measured interval. Each CUDA Graph contains 120 calls. Replays
rotate disjoint, randomly permuted physical-page banks whose minimum cyclic KV
reuse distance is greater than twice the device L2 capacity.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

from packaging.version import Version

import cutlass
import torch

REPO_ROOT = Path(__file__).resolve().parents[6]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.sparse_indices import inference_topk  # noqa: E402
from benchmarks.inference.msa_v1.hardware import roofline_metrics  # noqa: E402
from benchmarks.inference.msa_v2.attention.q8kv8.gqa128.cases import (  # noqa: E402
    FORMAL_CASE_SOURCE,
    HEAD_DIM,
    HEAD_DIM_V,
    NUM_Q_HEADS,
    SPARSE_BLOCK_SIZE,
    TOPK_CAPACITY,
    DecodeBenchmarkSelection,
    benchmark_cases,
    logical_work,
    make_seq_lens,
)
from inference.msa_v2.attention import (  # noqa: E402
    BatchAttentionWithPagedKVCacheWrapper,
)

PAGE_SIZE = 128
NUM_KV_HEADS = 1
GRAPH_CALLS = 120
WARMUP_REPLAYS = 5
TIMED_REPLAYS = 20
MAX_CV = 0.03
MAX_TIMING_ATTEMPTS = 3
KV_BLOCK_WORKING_SET_BYTES = SPARSE_BLOCK_SIZE * HEAD_DIM
VALUE_OFFSET = HEAD_DIM - HEAD_DIM_V
REFERENCE_ROWS_PER_CHUNK = 8


@dataclass(frozen=True)
class SlotMetadata:
    topk_indices: torch.Tensor
    topk_length: torch.Tensor
    page_table: torch.Tensor
    page_begin: int
    page_end: int


def _make_finite_e4m3(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Generate finite, moderate E4M3 values without a wider temporary."""

    bits = torch.randint(
        0,
        128,
        shape,
        dtype=torch.uint8,
        generator=generator,
        device=device,
    )
    sign = torch.bitwise_left_shift(torch.bitwise_and(bits, 0x40), 1)
    bits.bitwise_and_(0x3F)
    bits.bitwise_or_(sign)
    return bits.view(torch.float8_e4m3fn)


def _make_topk(
    selection: DecodeBenchmarkSelection,
    seq_lens: torch.Tensor,
    slot: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Generate correlated rows and count distinct logical blocks per request."""
    queries = selection.q_len_per_req
    seed = (
        selection.seed * 1_000_003
        + selection.batch_size * 100_003
        + selection.nominal_seq_len * 1_009
        + queries * 503
        + slot * 131
    )
    indices, counts = inference_topk(
        [queries] * selection.batch_size, seq_lens.tolist(), seed
    )
    topk = torch.from_numpy(indices).unsqueeze(0)
    selected_blocks = 0
    for rows in topk[0].split(queries):
        selected_blocks += rows[rows >= 0].unique().numel()
    return topk, torch.from_numpy(counts).unsqueeze(0), selected_blocks * KV_BLOCK_WORKING_SET_BYTES


def _make_page_table(
    selection: DecodeBenchmarkSelection,
    seq_lens: torch.Tensor,
    *,
    slot: int,
    page_begin: int,
) -> tuple[torch.Tensor, int]:
    """Create a one-to-one random mapping inside one disjoint physical bank."""

    page_counts = torch.div(
        seq_lens + PAGE_SIZE - 1,
        PAGE_SIZE,
        rounding_mode="floor",
    )
    total_pages = int(page_counts.sum())
    page_end = page_begin + total_pages
    generator = torch.Generator().manual_seed(
        selection.seed
        + selection.batch_size * 1_009
        + selection.nominal_seq_len * 17
        + selection.q_len_per_req
        + slot * 10_007
    )
    physical_pages = torch.randperm(total_pages, generator=generator).add_(page_begin)
    page_table = torch.full(
        (selection.batch_size, int(page_counts.max())),
        -1,
        dtype=torch.int32,
    )
    offset = 0
    for batch_idx, page_count_tensor in enumerate(page_counts):
        page_count = int(page_count_tensor)
        page_table[batch_idx, :page_count] = physical_pages[
            offset : offset + page_count
        ].to(torch.int32)
        offset += page_count
    return page_table, page_end


def _aligned_slot_count(minimum_slots: int) -> int:
    if minimum_slots <= GRAPH_CALLS:
        return next(
            slots
            for slots in range(minimum_slots, GRAPH_CALLS + 1)
            if GRAPH_CALLS % slots == 0
        )
    return ((minimum_slots + GRAPH_CALLS - 1) // GRAPH_CALLS) * GRAPH_CALLS


def _make_slots(
    selection: DecodeBenchmarkSelection,
    seq_lens: torch.Tensor,
    *,
    l2_bytes: int,
) -> tuple[list[SlotMetadata], int]:
    """Build a graph-compatible bank with a strictly greater-than-2x-L2 gap."""

    slots: list[SlotMetadata] = []
    total_working_set = 0
    maximum_slot_working_set = 0
    page_begin = 0
    while (
        len(slots) < 2 or total_working_set - maximum_slot_working_set <= 2 * l2_bytes
    ):
        slot_index = len(slots)
        topk, topk_length, working_set_bytes = _make_topk(
            selection, seq_lens, slot_index
        )
        page_table, page_end = _make_page_table(
            selection,
            seq_lens,
            slot=slot_index,
            page_begin=page_begin,
        )
        slots.append(
            SlotMetadata(
                topk_indices=topk,
                topk_length=topk_length,
                page_table=page_table,
                page_begin=page_begin,
                page_end=page_end,
            )
        )
        page_begin = page_end
        total_working_set += working_set_bytes
        maximum_slot_working_set = max(maximum_slot_working_set, working_set_bytes)

    aligned_count = _aligned_slot_count(len(slots))
    while len(slots) < aligned_count:
        slot_index = len(slots)
        topk, topk_length, working_set_bytes = _make_topk(
            selection, seq_lens, slot_index
        )
        page_table, page_end = _make_page_table(
            selection,
            seq_lens,
            slot=slot_index,
            page_begin=page_begin,
        )
        slots.append(
            SlotMetadata(
                topk_indices=topk,
                topk_length=topk_length,
                page_table=page_table,
                page_begin=page_begin,
                page_end=page_end,
            )
        )
        page_begin = page_end
        total_working_set += working_set_bytes
        maximum_slot_working_set = max(maximum_slot_working_set, working_set_bytes)

    reuse_distance = total_working_set - maximum_slot_working_set
    if reuse_distance <= 2 * l2_bytes:
        raise RuntimeError("slot rotation does not exceed twice the device L2")
    for slot_index, slot in enumerate(slots):
        if slot_index and slot.page_begin != slots[slot_index - 1].page_end:
            raise RuntimeError("physical page banks overlap or contain a gap")
        live_pages = slot.page_table[slot.page_table >= 0]
        if not bool(
            ((live_pages >= slot.page_begin) & (live_pages < slot.page_end)).all()
        ):
            raise RuntimeError("page table escaped its disjoint physical bank")
        if int(torch.unique(live_pages).numel()) != int(live_pages.numel()):
            raise RuntimeError("physical page mapping is not one-to-one")
    return slots, reuse_distance


def _schedule(slot_count: int) -> tuple[tuple[int, ...], ...]:
    if slot_count <= GRAPH_CALLS:
        if GRAPH_CALLS % slot_count:
            raise ValueError("slot count must divide calls per graph")
        return (tuple(call % slot_count for call in range(GRAPH_CALLS)),)
    if slot_count % GRAPH_CALLS:
        raise ValueError("slot count must be a multiple of calls per graph")
    return tuple(
        tuple(range(begin, begin + GRAPH_CALLS))
        for begin in range(0, slot_count, GRAPH_CALLS)
    )


def _reference(
    q: torch.Tensor,
    paged_kv: torch.Tensor,
    slot: SlotMetadata,
    seq_lens: torch.Tensor,
    *,
    q_len_per_req: int,
) -> torch.Tensor:
    """Compute the paged sparse-attention contract with FP32 PyTorch ops."""

    total_q = int(q.shape[0])
    output = torch.empty(
        (total_q, NUM_Q_HEADS, HEAD_DIM_V),
        dtype=torch.bfloat16,
        device=q.device,
    )
    flat_kv_blocks = paged_kv.view(
        -1,
        SPARSE_BLOCK_SIZE,
        HEAD_DIM,
    )
    batch_ids = torch.arange(total_q, dtype=torch.int64).div(
        q_len_per_req,
        rounding_mode="floor",
    )
    query_offsets = torch.arange(total_q, dtype=torch.int64).remainder(q_len_per_req)
    query_positions = (
        seq_lens.to(torch.int64).repeat_interleave(q_len_per_req)
        - q_len_per_req
        + query_offsets
    )
    local_valid_tokens = query_positions.remainder(SPARSE_BLOCK_SIZE).add(1)
    slot_ids = torch.arange(TOPK_CAPACITY, dtype=torch.int64)
    token_ids = torch.arange(SPARSE_BLOCK_SIZE, dtype=torch.int64)
    scale = HEAD_DIM**-0.5

    for row_begin in range(0, total_q, REFERENCE_ROWS_PER_CHUNK):
        row_end = min(row_begin + REFERENCE_ROWS_PER_CHUNK, total_q)
        rows = row_end - row_begin
        lengths = slot.topk_length[0, row_begin:row_end].to(torch.int64)
        logical_blocks = slot.topk_indices[0, row_begin:row_end].to(torch.int64)
        live_blocks = slot_ids[None, :] < lengths[:, None]
        safe_blocks = torch.where(
            live_blocks,
            logical_blocks,
            torch.zeros_like(logical_blocks),
        )
        logical_pages = torch.div(
            safe_blocks,
            PAGE_SIZE // SPARSE_BLOCK_SIZE,
            rounding_mode="floor",
        )
        blocks_in_page = safe_blocks.remainder(PAGE_SIZE // SPARSE_BLOCK_SIZE)
        physical_pages = slot.page_table.index_select(
            0,
            batch_ids[row_begin:row_end],
        ).gather(1, logical_pages)
        physical_blocks = (
            physical_pages.to(torch.int64) * (PAGE_SIZE // SPARSE_BLOCK_SIZE)
            + blocks_in_page
        )
        kv = flat_kv_blocks.index_select(
            0,
            physical_blocks.reshape(-1).to(device=q.device),
        ).reshape(rows, TOPK_CAPACITY * SPARSE_BLOCK_SIZE, HEAD_DIM)
        kv_fp32 = kv.float()
        scores = torch.einsum(
            "rhd,rnd->rhn",
            q[row_begin:row_end].float(),
            kv_fp32,
        ).mul_(scale)

        final_block = slot_ids[None, :] == lengths[:, None].sub(1)
        valid_tokens = live_blocks[:, :, None] & (
            (~final_block[:, :, None])
            | (
                token_ids[None, None, :]
                < local_valid_tokens[row_begin:row_end, None, None]
            )
        )
        valid_tokens = valid_tokens.reshape(
            rows,
            TOPK_CAPACITY * SPARSE_BLOCK_SIZE,
        ).to(device=q.device)
        scores.masked_fill_(~valid_tokens[:, None, :], -torch.inf)
        probability = torch.softmax(scores, dim=-1)
        nonempty = lengths.gt(0).to(device=q.device)
        probability = torch.where(
            nonempty[:, None, None],
            probability,
            torch.zeros_like(probability),
        )
        reference_chunk = torch.einsum(
            "rhn,rnd->rhd",
            probability,
            kv_fp32[:, :, VALUE_OFFSET:],
        )
        output[row_begin:row_end].copy_(reference_chunk.to(torch.bfloat16))
    return output


def _assert_reference_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> dict[str, float]:
    """Apply the full-output TP1 numerical acceptance contract."""

    actual_fp32 = actual.float()
    expected_fp32 = expected.float()
    if not bool(torch.isfinite(actual_fp32).all()):
        raise RuntimeError("decode output contains non-finite values")
    error = (actual_fp32 - expected_fp32).abs()
    torch.testing.assert_close(
        actual_fp32,
        expected_fp32,
        atol=0.125,
        rtol=0.0625,
    )
    mean_error = float(error.mean())
    outlier_fraction = float(error.gt(0.015625).float().mean())
    if mean_error > 0.004:
        raise RuntimeError(f"mean absolute error {mean_error:.6f} exceeds 0.004")
    if outlier_fraction > 0.0125:
        raise RuntimeError(
            f"absolute-error outlier fraction {outlier_fraction:.6f} exceeds 0.0125"
        )
    return {
        "max_abs_error": float(error.max()),
        "mean_abs_error": mean_error,
        "abs_error_over_0p015625_fraction": outlier_fraction,
    }


def _time_graphs(
    graphs: list[torch.cuda.CUDAGraph],
    *,
    validate_first_replay: Callable[[], None] | None = None,
) -> tuple[list[float], float, int]:
    """Return the first stable sample set, retrying a case at most three times."""

    total_calls = GRAPH_CALLS * len(graphs)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    last_cv = float("inf")
    for attempt in range(1, MAX_TIMING_ATTEMPTS + 1):
        for _ in range(WARMUP_REPLAYS):
            for graph in graphs:
                graph.replay()
            if validate_first_replay is not None:
                torch.cuda.synchronize()
                validate_first_replay()
                validate_first_replay = None
        torch.cuda.synchronize()
        samples = []
        for _ in range(TIMED_REPLAYS):
            start.record()
            for graph in graphs:
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000.0 / total_calls)
        sample_mean = statistics.fmean(samples)
        last_cv = statistics.pstdev(samples) / sample_mean
        if last_cv <= MAX_CV:
            return samples, last_cv, attempt
    raise RuntimeError(
        f"unstable timing after {MAX_TIMING_ATTEMPTS} attempts: "
        f"CV {last_cv:.4f} > {MAX_CV:.4f}"
    )


def _run(
    wrapper: BatchAttentionWithPagedKVCacheWrapper,
    q: torch.Tensor,
    paged_kv: torch.Tensor,
    topk: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
) -> torch.Tensor:
    # The paged wrapper takes E4M3 pages as [pages, PAGE_SIZE, HEAD_DIM].
    return wrapper.run(q, paged_kv.view(-1, PAGE_SIZE, HEAD_DIM), *topk, out=out)


def _assert_outputs_bitwise_equal(
    outputs: list[torch.Tensor],
    expected_outputs: list[torch.Tensor],
    *,
    phase: str,
) -> None:
    for slot_index, (output, expected) in enumerate(
        zip(outputs, expected_outputs, strict=True)
    ):
        if not torch.equal(output, expected):
            raise RuntimeError(f"{phase} changed slot {slot_index}'s full output")


def run_case(selection: DecodeBenchmarkSelection) -> dict[str, object]:
    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    seq_lens_cpu = make_seq_lens(selection)

    input_start = time.perf_counter()
    slots, reuse_distance = _make_slots(
        selection,
        seq_lens_cpu,
        l2_bytes=properties.L2_cache_size,
    )
    total_physical_pages = slots[-1].page_end
    generator = torch.Generator(device=device).manual_seed(
        selection.seed
        + selection.batch_size * 1_009
        + selection.nominal_seq_len * 17
        + selection.q_len_per_req
    )
    total_q = selection.batch_size * selection.q_len_per_req
    q = _make_finite_e4m3(
        (total_q, NUM_Q_HEADS, HEAD_DIM),
        generator=generator,
        device=device,
    )
    paged_kv = _make_finite_e4m3(
        (total_physical_pages, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM),
        generator=generator,
        device=device,
    )
    outputs = [
        torch.empty(
            (total_q, NUM_Q_HEADS, HEAD_DIM_V),
            dtype=torch.bfloat16,
            device=device,
        )
        for _ in slots
    ]
    seq_lens = seq_lens_cpu.to(device=device)
    input_seconds = time.perf_counter() - input_start

    topks = [
        (
            slot.topk_indices.to(device=device),
            slot.topk_length.to(device=device),
        )
        for slot in slots
    ]
    plan_start = time.perf_counter()
    wrappers = []
    cu_seqlens_q = (
        torch.arange(selection.batch_size + 1, dtype=torch.int32)
        * selection.q_len_per_req
    )
    for slot in slots:
        wrapper = BatchAttentionWithPagedKVCacheWrapper()
        wrapper.plan(cu_seqlens_q, seq_lens, slot.page_table.to(device=device))
        wrappers.append(wrapper)
    plan_seconds = time.perf_counter() - plan_start
    # run() trusts its TopK; check every slot's contents once, outside timing.
    for wrapper, topk in zip(wrappers, topks, strict=True):
        wrapper.validate_metadata(*topk, kv_cache=paged_kv)

    for wrapper, topk, output in zip(wrappers, topks, outputs, strict=True):
        _run(wrapper, q, paged_kv, topk, output)
    torch.cuda.synchronize()
    expected_outputs = [output.clone() for output in outputs]
    reference = _reference(
        q,
        paged_kv,
        slots[0],
        seq_lens_cpu,
        q_len_per_req=selection.q_len_per_req,
    )
    reference_metrics = _assert_reference_close(expected_outputs[0], reference)

    graph_schedule = _schedule(len(slots))
    graphs = []
    for slot_indices in graph_schedule:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for slot_index in slot_indices:
                _run(
                    wrappers[slot_index],
                    q,
                    paged_kv,
                    topks[slot_index],
                    outputs[slot_index],
                )
        graphs.append(graph)

    for output in outputs:
        output.fill_(float("nan"))
    samples, cv, timing_attempt = _time_graphs(
        graphs,
        validate_first_replay=partial(
            _assert_outputs_bitwise_equal,
            outputs,
            expected_outputs,
            phase="CUDA Graph replay",
        ),
    )
    _assert_outputs_bitwise_equal(
        outputs,
        expected_outputs,
        phase="timed replay",
    )
    latency_us = statistics.median(samples)
    sample_mean = statistics.fmean(samples)
    sample_std = statistics.pstdev(samples)
    work = logical_work(selection, seq_lens_cpu)
    result = {
        "case": selection.name,
        "category": selection.category,
        "production_weight": selection.production_weight,
        "batch_size": selection.batch_size,
        "nominal_seq_len": selection.nominal_seq_len,
        "q_len_per_req": selection.q_len_per_req,
        "seed": selection.seed,
        "kv_length_min": int(seq_lens_cpu.min()),
        "kv_length_max": int(seq_lens_cpu.max()),
        "kv_length_mean": float(seq_lens_cpu.to(torch.float64).mean()),
        "device": properties.name,
        "capability": list(torch.cuda.get_device_capability(device)),
        "physical_page_policy": "disjoint_one_to_one_random_permutation",
        "physical_pages": total_physical_pages,
        "slots": len(slots),
        "graph_count": len(graphs),
        "calls_per_graph": GRAPH_CALLS,
        "calls_per_replay": GRAPH_CALLS * len(graphs),
        "warmup_replays": WARMUP_REPLAYS,
        "timed_replays": TIMED_REPLAYS,
        "timing_attempt": timing_attempt,
        "latency_us_samples": samples,
        "latency_us": latency_us,
        "latency_us_mean": sample_mean,
        "latency_us_std": sample_std,
        "cv": cv,
        "selected_blocks": work.selected_blocks,
        "selected_tokens": work.selected_tokens,
        "useful_flops": work.useful_flops,
        "useful_tflops": work.useful_flops / latency_us / 1.0e6,
        "query_tokens_per_second": total_q / latency_us * 1.0e6,
        "logical_bytes": work.logical_bytes,
        "logical_tb_s": work.logical_bytes / latency_us / 1.0e6,
        "l2_bytes": properties.L2_cache_size,
        "reuse_distance_bytes": reuse_distance,
        "reuse_distance_over_l2": reuse_distance / properties.L2_cache_size,
        "input_generation_seconds": input_seconds,
        "plan_seconds": plan_seconds,
        "correctness": (
            "passed (independent FP32 reference for a full rotation slot + "
            "bitwise eager/graph equality for every full slot output)"
        ),
        "reference": reference_metrics,
        **roofline_metrics(
            device_name=properties.name,
            useful_flops=work.useful_flops,
            logical_bytes=work.logical_bytes,
            latency_us=latency_us,
        ),
    }
    del (
        expected_outputs,
        graphs,
        outputs,
        paged_kv,
        q,
        reference,
        seq_lens,
        slots,
        topks,
        wrappers,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _selected_cases(args: argparse.Namespace) -> tuple[DecodeBenchmarkSelection, ...]:
    cases = benchmark_cases(args.suite)
    if args.case_id:
        requested = set(args.case_id)
        cases = tuple(case for case in cases if case.name in requested)
    if args.limit is not None:
        cases = cases[: args.limit]
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("formal-smoke", "formal-full", "diagnostic"),
        default="formal-smoke",
    )
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if Version(getattr(cutlass, "__version__", "0")) < Version("4.5.2"):
        raise RuntimeError("benchmark requires nvidia-cutlass-dsl>=4.5.2")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        raise RuntimeError("TP1 Q8KV8 decode benchmark requires SM100 or SM103")
    cases = _selected_cases(args)
    if not cases:
        parser.error("benchmark selection is empty")

    previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    try:
        for selection in cases:
            row = run_case(selection)
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32

    formal_full_selection = (
        args.suite == "formal-full"
        and not args.case_id
        and args.limit is None
        and all(row["category"] == "formal" for row in rows)
    )
    result: dict[str, object] = {
        "schema_version": 1,
        "implementation": "msa_v2_decode_q8kv8_tp1",
        "cutlass_dsl_version": cutlass.__version__,
        "protocol": {
            "suite": args.suite,
            "formal_full_selection": formal_full_selection,
            "formal_case_source": FORMAL_CASE_SOURCE,
            "diagnostic_cases_have_production_weights": False,
            "e2e_scope": "BatchAttentionWithPagedKVCacheWrapper.run only",
            "compile_plan_allocate_capture_reference_in_timing": False,
            "cuda_graph": True,
            "calls_per_graph": GRAPH_CALLS,
            "warmup_replays": WARMUP_REPLAYS,
            "timed_replays": TIMED_REPLAYS,
            "statistic": "median per-call latency",
            "maximum_cv": MAX_CV,
            "maximum_timing_attempts": MAX_TIMING_ATTEMPTS,
            "cold_cache_policy": (
                "disjoint one-to-one physical-page banks with cyclic KV "
                "reuse distance greater than twice L2"
            ),
            "topk_policy": "sink-local-overlap, ascending logical block IDs with local block last",
            "effective_throughput": (
                "Jerry MSA useful QK+PV FLOPs divided by median run E2E latency"
            ),
        },
        "results": rows,
    }
    if formal_full_selection:
        total_weight = sum(int(row["production_weight"]) for row in rows)
        weighted_latency = sum(
            int(row["production_weight"]) * float(row["latency_us"]) for row in rows
        )
        weighted_flops = sum(
            int(row["production_weight"]) * int(row["useful_flops"]) for row in rows
        )
        result["aggregate"] = {
            "total_production_weight": total_weight,
            "weighted_mean_e2e_latency_us": weighted_latency / total_weight,
            "aggregate_useful_tflops": weighted_flops / weighted_latency / 1.0e6,
            "case_contributions_us": {
                str(row["case"]): int(row["production_weight"])
                * float(row["latency_us"])
                / total_weight
                for row in rows
            },
        }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
