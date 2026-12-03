#!/usr/bin/env python3
"""Diagnostic CUDA Graph benchmark of the Q4KV4 indexer's TopK stage on synthetic scores.

The formal indexer metric is the public ``run()`` E2E
(``benchmarks.inference.msa_v2.indexer.q4kv4.benchmark``); this benchmark
times the TopK stage alone to attribute it. Cases come from
``datas.inference.msa_v2_topk_inputs``: every requested layer's FP32 score
surface is generated once (as the score GEMM stores it), the selector is the
Q4KV4 forward's own (``InferenceIndexerQ4ForwardSm100.topk``) launched through
its row-table form, and rows are split into the forward's row windows. One
graph selects every (layer, window, replica) slot, the replicas making one
replay read at least 2x L2 of scores; the result is TopK time per layer (all
windows). ``--verify`` compares every layer's full output with the exact
oracle selection.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import cuda.bindings.driver as cuda  # noqa: E402
import torch  # noqa: E402

from benchmarks.inference.msa_v2.indexer import graph_timing  # noqa: E402
from datas.inference.msa_v2_topk_inputs import (  # noqa: E402
    DATASET,
    NUM_LAYERS,
    TOPK,
    load_topk_cases,
    score_surface,
)
from inference.msa_v2.indexer._runtime import (  # noqa: E402
    as_dynamic_tensor,
    max_kv_blocks_for,
    stream_context,
)
from inference.msa_v2.indexer.interface import (  # noqa: E402
    DEFAULT_MAX_SCORE_BYTES,
    _q4_row_windows,
)
from inference.msa_v2.indexer.q4kv4.score_topk import InferenceIndexerQ4ForwardSm100  # noqa: E402

logger = logging.getLogger("topk_benchmark")

MAX_SCORE_ELEMENTS = 1 << 31
SCORE_FAMILIES = (1, 4, 8, 16, 32)


class _RowTableLaunch:
    """The selector's row-table launch as one compiled callable."""

    def __init__(self, selector):
        self.selector = selector

    @cute.jit
    def __call__(
        self,
        mTopkScore: cute.Tensor,
        mRowVisibleBlocks: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        num_rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.selector.select_rows(
            mTopkScore, mRowVisibleBlocks, mTopkIdx, mTopkLength, num_rows, stream
        )


_COMPILED: dict = {}


def _task_queries(q_lens) -> int:
    """Score family of the window: the smallest that holds its longest request."""
    longest = max(q_lens)
    return next((f for f in SCORE_FAMILIES if longest <= f), SCORE_FAMILIES[-1])


def _compiled_topk(case, tier: int, task_queries: int, device: torch.device):
    key = (tier, task_queries, case.init_blocks, case.local_blocks)
    if key not in _COMPILED:
        forward = InferenceIndexerQ4ForwardSm100(
            max_kv_blocks=tier,
            score_dtype=cutlass.Float32,
            init_blocks=case.init_blocks,
            local_blocks=case.local_blocks,
            sm103=torch.cuda.get_device_capability(device) == (10, 3),
            task_queries=task_queries,
        )
        score = torch.zeros((2, tier), dtype=torch.float32, device=device)
        meta = torch.ones((2,), dtype=torch.int32, device=device)
        idx = torch.zeros((2, TOPK), dtype=torch.int32, device=device)
        t0 = time.time()
        _COMPILED[key] = cute.compile(
            _RowTableLaunch(forward.topk),
            as_dynamic_tensor(score),
            as_dynamic_tensor(meta),
            as_dynamic_tensor(idx),
            as_dynamic_tensor(meta),
            cutlass.Int32(2),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        logger.info(
            "compiled TopK tier=%d task_queries=%d in %.1fs", tier, task_queries, time.time() - t0
        )
    return _COMPILED[key]


def _launch(compiled, score, visible, idx, length) -> None:
    with stream_context(score.device):
        compiled(
            as_dynamic_tensor(score),
            as_dynamic_tensor(visible),
            as_dynamic_tensor(idx),
            as_dynamic_tensor(length),
            cutlass.Int32(score.shape[0]),
        )


def _row_windows(case) -> list[tuple[int, int]]:
    """The Q4KV4 plan's row windows of the case (FP32 scores, default score budget)."""
    stride = case.kv_block_stride
    window_rows = min(DEFAULT_MAX_SCORE_BYTES // (4 * stride), (MAX_SCORE_ELEMENTS - 1) // stride)
    window_rows = max(4, window_rows // 4 * 4)
    starts = [0]
    for q in case.q_lens[:-1]:
        starts.append(starts[-1] + q)
    return _q4_row_windows(case.q_lens, starts, case.rows, window_rows)


def _layers(spec: str, case, bank_bytes: int) -> list[int]:
    layers = list(range(NUM_LAYERS)) if spec == "all" else [int(x) for x in spec.split(",")]
    keep = max(1, min(len(layers), bank_bytes // (case.rows * case.kv_block_stride * 4)))
    if keep < len(layers):
        step = len(layers) / keep
        layers = [layers[int(i * step)] for i in range(keep)]
    return layers


def _kernel_names(fn) -> list[str]:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = []
    for event in prof.events():
        if event.device_type.name == "CUDA" and event.name not in names:
            names.append(event.name)
    return names


def bench_case(case, args, device) -> dict:
    from tests.inference.msa_v2.unified.indexer_oracle import (
        check_selection_structure,
        expected_selection,
    )

    tier = max_kv_blocks_for(case.max_kv_len)
    tq = _task_queries(case.q_lens)
    windows = _row_windows(case)
    layers = _layers(args.layers, case, int(args.bank_gib * 2**30))
    t0 = time.time()
    bank = [score_surface(case, layer, device=device) for layer in layers]
    torch.cuda.synchronize(device)
    gen_s = time.time() - t0
    read_bytes = sum(int(((v.long() - 1).clamp_min(0) * (v > TOPK)).sum()) * 4 for _, v in bank)
    replicas = graph_timing.rotation_replicas(read_bytes, device)
    slots = list(bank)
    for _ in range(1, replicas):
        slots += [(s.clone(), v.clone()) for s, v in bank]
    compiled = _compiled_topk(case, tier, tq, device)
    idx = torch.empty((case.rows, TOPK), dtype=torch.int32, device=device)
    length = torch.empty((case.rows,), dtype=torch.int32, device=device)

    def select(score, visible):
        for r0, r1 in windows:
            _launch(compiled, score[r0:r1], visible[r0:r1], idx[r0:r1], length[r0:r1])

    graph_timing.timed_call(f"{case.case_id} first TopK run", lambda: select(*bank[0]))
    verified = None
    if args.verify:
        for layer, (score, visible) in zip(layers, bank):
            select(score, visible)
            torch.cuda.synchronize(device)
            ref_idx, ref_len = expected_selection(
                score, visible, init_blocks=case.init_blocks, local_blocks=case.local_blocks
            )
            check_selection_structure(idx, length, visible)
            if not (torch.equal(idx, ref_idx[0]) and torch.equal(length, ref_len[0])):
                raise AssertionError(
                    f"{case.case_id} layer {layer}: selection differs from the exact oracle"
                )
        verified = len(layers)
    kernels = _kernel_names(lambda: select(*bank[0]))

    def run_all():
        for score, visible in slots:
            select(score, visible)

    graph = graph_timing.capture(run_all, device)
    timing = graph_timing.measure(
        graph, len(layers) * replicas, warmup=args.warmup, replays=args.replays
    )
    del graph
    result = dict(
        case=case.case_id,
        workload=case.workload,
        modality=case.modality,
        requests=case.batch_size,
        rows=case.rows,
        max_kv_len=case.max_kv_len,
        kv_block_stride=case.kv_block_stride,
        tier=tier,
        task_queries=tq,
        windows=[list(w) for w in windows],
        layers=layers,
        replicas=replicas,
        score_read_mib_per_layer=round(read_bytes / len(layers) / 2**20, 2),
        gen_s=round(gen_s, 2),
        topk_us_per_layer=timing["median_us"],
        timing=timing,
        kernels=kernels,
        verified_layers=verified,
    )
    logger.info("RESULT %s rows=%d stride=%d %.2f us/layer cv=%.4f", case.case_id, case.rows,
                case.kv_block_stride, timing["median_us"], timing["cv"])
    del slots, bank
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--cases", default=None, help="comma-separated case ids (default: all)")
    parser.add_argument("--layers", default="all", help="'all' or comma-separated layer ids")
    parser.add_argument(
        "--bank-gib", type=float, default=64.0, help="score bank budget; layers thinned to fit"
    )
    parser.add_argument("--warmup", type=int, default=graph_timing.WARMUP)
    parser.add_argument("--replays", type=int, default=graph_timing.REPLAYS)
    parser.add_argument(
        "--verify", action="store_true", help="check every layer against the exact oracle"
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
        benchmark="msa_v2_indexer_topk_stage",
        metric="TopK stage time per layer (diagnostic; the formal metric is the indexer run() E2E)",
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
