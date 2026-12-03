#!/usr/bin/env python3
"""CUDA Graph E2E benchmark of the Q4KV4 batch indexer on synthetic cases.

Times the public ``BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4").run()``
(every row window's NVFP4 Q quantization, score GEMM and TopK) per layer.
Cases come from ``datas.inference.msa_v2_topk_inputs``: MTP7 decode steps and
extend/prefill row windows with seeded synthetic request lengths; every requested layer's
BF16 index Q and paged NVFP4 index K are generated once, all layers sharing one
page table and one ``plan()``. One graph runs ``run()`` for every (layer,
replica) slot, the replicas making one replay read at least 2x L2 of index K;
``plan()``, allocation, input generation and capture are outside timing.
``--verify`` checks every layer's full selection against the independent
indexer oracle (exact NVFP4 operands, FP32 scores) within the score tolerance.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from benchmarks.inference.msa_v2.indexer import graph_timing  # noqa: E402
from datas.inference.msa_v2_topk_inputs import DATASET, indexer_inputs, load_topk_cases  # noqa: E402
from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper  # noqa: E402

logger = logging.getLogger("q4kv4_indexer_benchmark")

# Sample early, middle and late layers of the synthetic input bank.
DEFAULT_LAYERS = "0,2,8,16,32,48,64"
INDEX_DIM = 128


@dataclass(frozen=True)
class _Rows:
    visible_blocks: torch.Tensor


@dataclass(frozen=True)
class _Step:
    """The request metadata the indexer oracle reads."""

    max_kv_len: int
    total_q: int
    cu_seqlens_q: torch.Tensor
    page_table: torch.Tensor
    rows: _Rows


def _verify_layer(case, inputs, topk_indices, topk_length) -> int:
    """Check one layer's full selection against the indexer oracle.

    Returns the number of rows whose set differs from the oracle's (all within tolerance).
    """
    from tests.inference.msa_v2.unified.caches import IndexCache
    from tests.inference.msa_v2.unified.indexer_oracle import (
        check_selection_against_reference,
        check_selection_structure,
        indexer_reference,
    )

    device = inputs["q"].device
    visible = torch.tensor(case.visible_blocks(), dtype=torch.int32, device=device)
    step = _Step(
        case.max_kv_len, case.rows, inputs["cu_seqlens_q"], inputs["page_table"], _Rows(visible)
    )
    cache = IndexCache(
        k_cache=inputs["k_cache"],
        k_scale=inputs["k_scale"],
        scale_order="split",
        layout="paged",
        storage=(inputs["k_cache"], inputs["k_scale"]),
    )
    reference = indexer_reference(
        inputs["q"],
        cache,
        step,
        sm_scale=INDEX_DIM**-0.5,
        max_kv_len=case.max_kv_len,
        init_blocks=case.init_blocks,
        local_blocks=case.local_blocks,
    )
    check_selection_structure(topk_indices, topk_length, visible)
    return check_selection_against_reference(topk_indices, reference)


def _breakdown(wrapper, bank) -> dict:
    """Eager device time per layer split into the TopK stage and the rest (diagnostic)."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for inputs in bank:
            wrapper.run(inputs["q"], inputs["k_cache"], inputs["k_scale"])
        torch.cuda.synchronize()
    topk = other = 0.0
    for event in prof.events():
        if event.device_type.name != "CUDA":
            continue
        if "Selector" in event.name or "IndexerTopk" in event.name:
            topk += event.device_time_total
        else:
            other += event.device_time_total
    return dict(topk_us=round(topk / len(bank), 2), other_us=round(other / len(bank), 2))


def bench_case(case, args, device) -> dict:
    layers = [int(x) for x in args.layers.split(",")]
    t0 = time.time()
    bank = [indexer_inputs(case, layer, device=device) for layer in layers]
    torch.cuda.synchronize(device)
    gen_s = time.time() - t0
    k_bytes = sum(b["k_cache"].numel() + b["k_scale"].numel() for b in bank)
    replicas = graph_timing.rotation_replicas(k_bytes, device)
    slots = list(bank)
    for _ in range(1, replicas):
        slots += [
            {**b, **{k: b[k].clone() for k in ("q", "k_cache", "k_scale")}} for b in bank
        ]

    shared = bank[0]
    wrapper = BatchIndexerWithPagedKVCacheWrapper(
        kv_format="q4kv4", init_blocks=case.init_blocks, local_blocks=case.local_blocks
    )
    graph_timing.timed_call(
        f"{case.case_id} plan",
        lambda: wrapper.plan(shared["cu_seqlens_q"], shared["seq_lens"], shared["page_table"],
                             max_kv_len=case.max_kv_len),
    )
    graph_timing.timed_call(
        f"{case.case_id} first run (compile)",
        lambda: wrapper.run(shared["q"], shared["k_cache"], shared["k_scale"]),
    )
    differing = None
    if args.verify:
        differing = []
        for layer, inputs in zip(layers, bank):
            idx, length = wrapper.run(inputs["q"], inputs["k_cache"], inputs["k_scale"])
            torch.cuda.synchronize(device)
            differing.append(_verify_layer(case, inputs, idx.clone(), length.clone()))
            logger.info(
                "%s layer %d verified (%d rows differ within tolerance)",
                case.case_id, layer, differing[-1],
            )
    breakdown = _breakdown(wrapper, bank)

    def run_all():
        for inputs in slots:
            wrapper.run(inputs["q"], inputs["k_cache"], inputs["k_scale"])

    graph = graph_timing.capture(run_all, device)
    timing = graph_timing.measure(graph, len(slots), warmup=args.warmup, replays=args.replays)
    del graph
    result = dict(
        case=case.case_id,
        workload=case.workload,
        modality=case.modality,
        requests=case.batch_size,
        rows=case.rows,
        max_kv_len=case.max_kv_len,
        kv_block_stride=case.kv_block_stride,
        layers=layers,
        replicas=replicas,
        index_k_mib_per_layer=round(k_bytes / len(layers) / 2**20, 1),
        gen_s=round(gen_s, 1),
        e2e_us_per_layer=timing["median_us"],
        timing=timing,
        eager_breakdown=breakdown,
        verified_rows_within_tolerance=differing,
    )
    logger.info(
        "RESULT %s rows=%d %.2f us/layer cv=%.4f (eager TopK %.1f us, rest %.1f us)",
        case.case_id, case.rows, timing["median_us"], timing["cv"],
        breakdown["topk_us"], breakdown["other_us"],
    )
    del wrapper, slots, bank
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--cases", default=None, help="comma-separated case ids (default: all)")
    parser.add_argument("--layers", default=DEFAULT_LAYERS, help="comma-separated layer ids")
    parser.add_argument("--warmup", type=int, default=graph_timing.WARMUP)
    parser.add_argument("--replays", type=int, default=graph_timing.REPLAYS)
    parser.add_argument(
        "--verify", action="store_true", help="check every layer against the indexer oracle"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) not in {(10, 0), (10, 3)}:
        raise RuntimeError("SM100/SM103 GPU required")
    cases = load_topk_cases(args.suite)
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = tuple(c for c in cases if c.case_id in wanted)
        if len(cases) != len(wanted):
            missing = sorted(wanted - {c.case_id for c in cases})
            raise SystemExit(f"unknown case ids for suite {args.suite}: {missing}")
    rows = [bench_case(case, args, device) for case in cases]
    result = dict(
        benchmark="msa_v2_q4kv4_batch_indexer",
        metric="CUDA Graph E2E of the public run() per layer",
        environment=graph_timing.environment(device),
        dataset=DATASET,
        suite=args.suite,
        protocol=dict(warmup=args.warmup, replays=args.replays, max_cv=graph_timing.MAX_CV),
        all_valid=all(r["timing"]["valid"] for r in rows),
        results=rows,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
