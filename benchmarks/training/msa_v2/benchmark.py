#!/usr/bin/env python3
"""Single-GPU benchmark over Magi-dispatched CP rank metadata."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import cutlass
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
TRAINING_ROOT = REPO_ROOT / "training"
for source_root in (REPO_ROOT, TRAINING_ROOT):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from benchmarks.training.msa_v2.cases import (
    BENCHMARK_CASE_COUNT,
    EXPECTED_BENCHMARK_DIGEST,
    MsaBenchmarkCase,
    benchmark_manifest,
    benchmark_manifest_digest,
)
from benchmarks.sparse_indices import training_topk  # noqa: E402
from datas.training.cases import (
    DEFAULT_SCENARIO,
    MSA_V2_SPEC,
    OFFICIAL_SCENARIOS,
    SYNTHETIC_SCENARIOS,
    CpRankCase,
    iter_rank_cases,
    make_torch_metadata,
    make_torch_topk,
)
from tests.training.msa_v2.cute.compact_indexer import compact_keys
from msa_v2 import attention, indexer, kl
from msa_v2.indexer.interface import (
    allocate_indexer_schedule,
    allocate_indexer_workspace,
    indexer_gemm,
    prepare_indexer_schedule,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernel",
        choices=("attention-fwd", "attention-bwd", "indexer", "topk-select", "kl"),
        required=True,
    )
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument(
        "--scenario",
        choices=tuple(OFFICIAL_SCENARIOS),
        default=DEFAULT_SCENARIO,
    )
    workload.add_argument(
        "--synthetic-scenario",
        choices=tuple(SYNTHETIC_SCENARIOS),
        help="run one supplemental synthetic workload instead of the official workload",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--case-suite",
        choices=("smoke", "full", "all"),
        default="smoke",
        help="16-case smoke, fixed 32-case full, or every rank-local case",
    )
    parser.add_argument(
        "--benchmark-case-id",
        type=int,
        help=f"run one standard manifest item (0..{BENCHMARK_CASE_COUNT - 1})",
    )
    parser.add_argument(
        "--case-limit",
        type=int,
        default=None,
        help="legacy debug mode: select a prefix of global packs and all their ranks",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--return-lse", action="store_true", help="return full LSE in attention-fwd"
    )
    parser.add_argument(
        "--ignore-local-block",
        action="store_true",
        help="also return nonlocal LSE in attention-fwd (requires --return-lse)",
    )
    parser.add_argument(
        "--use-fp16-score",
        action="store_true",
        help="store and rank indexer scores as FP16",
    )
    return parser.parse_args()


def _time_ms(call, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        call()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) / iterations


def _make_inputs(case: CpRankCase, device: torch.device, *, attention_inputs: bool) -> dict[str, object]:
    metadata = make_torch_metadata(case, device=device)
    torch.manual_seed(1000003 * case.case_id + case.rank)
    q = torch.randn(case.total_q, 128, 256, dtype=torch.bfloat16, device=device).mul_(
        0.2
    )
    kv = torch.randn(case.total_kv, 1, 256, dtype=torch.bfloat16, device=device).mul_(
        0.2
    )
    qi = torch.randn(case.total_q, 16, 128, dtype=torch.bfloat16, device=device).mul_(
        0.2
    )
    ki = torch.randn(case.total_kv, 1, 128, dtype=torch.bfloat16, device=device).mul_(
        0.2
    )
    if attention_inputs:
        indices, lengths = training_topk(case)
        topk = torch.from_numpy(indices).unsqueeze(0).to(device)
        topk_length = torch.from_numpy(lengths).unsqueeze(0).to(device)
    else:
        topk, topk_length = make_torch_topk(case, device=device)
    return {
        **metadata,
        "q": q,
        "kv": kv,
        "qi": qi,
        "ki": ki,
        "topk": topk,
        "topk_length": topk_length,
    }


def _benchmark_rank(
    kernel_name: str,
    case: CpRankCase,
    device: torch.device,
    warmup: int,
    iterations: int,
    benchmark_case_id: int | None,
    representative_weight: int,
    stratum: str,
    use_fp16_score: bool,
    return_lse: bool = False,
    ignore_local_block: bool = False,
) -> dict[str, float | int | str | None]:
    values = _make_inputs(
        case, device, attention_inputs=kernel_name in ("attention-fwd", "attention-bwd")
    )
    cu_q = values["cu_seqlens_q"]
    cu_kv = values["cu_seqlens_kv"]
    fragments = values["fragment_indices"]
    topk = values["topk"]
    topk_length = values["topk_length"]
    preprocess_call = None
    cold_e2e_call = None

    if kernel_name in ("indexer", "topk-select", "kl"):
        compact_ki, cu_ki, values["ki"] = compact_keys(values["ki"], cu_kv, fragments)

    if kernel_name == "attention-fwd":
        call = lambda: attention.forward(
            values["q"],
            values["kv"],
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=topk_length,
            return_lse=return_lse,
            ignore_local_block=ignore_local_block,
        )
        work_elements = case.sparse_attention_elements
        flops = 2 * (256 + 192) * 128 * work_elements
        flops_model = "sparse useful: QK + PV"
    elif kernel_name == "attention-bwd":
        out, lse = attention.forward(
            values["q"],
            values["kv"],
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=topk_length,
            return_lse=True,
        )
        dout = torch.randn_like(out)
        call = lambda: attention.backward(
            values["q"],
            values["kv"],
            dout,
            out,
            lse,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=topk_length,
            max_seqlen_kv=case.max_seqlen_kv,
        )
        work_elements = case.sparse_attention_elements
        flops = 2 * (3 * 256 + 2 * 192) * 128 * work_elements
        flops_model = "sparse useful: QK recompute + dP + dV + dQ + dK"
    elif kernel_name in ("indexer", "topk-select"):
        schedule_workspace = allocate_indexer_schedule(
            total_q=case.total_q,
            batch=len(case.fragments),
            device=device,
            use_fp16_score=use_fp16_score,
        )

        def preprocess_call():
            return prepare_indexer_schedule(
                cu_q,
                cu_kv,
                total_q=case.total_q,
                fragment_indices=fragments,
                schedule=schedule_workspace,
                cu_seqlens_ki=cu_ki,
                use_fp16_score=use_fp16_score,
            )

        schedule = preprocess_call()
        if kernel_name == "indexer":
            workspace = allocate_indexer_workspace(
                total_q=case.total_q,
                max_seqlen_k=case.max_seqlen_kv,
                device=device,
                init_blocks=0,
                local_blocks=1,
                use_fp16_score=use_fp16_score,
            )
            call = lambda: indexer.forward(
                values["qi"],
                compact_ki,
                cu_seqlens_ki=cu_ki,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_kv,
                fragment_indices=fragments,
                schedule=schedule,
                max_seqlen_q=case.max_seqlen_q,
                max_seqlen_kv=case.max_seqlen_kv,
                sm_scale=128**-0.5,
                workspace=workspace,
                use_fp16_score=use_fp16_score,
            )
            cq, ck, roots = cu_q.tolist(), cu_kv.tolist(), fragments.tolist()
            work_elements = sum(
                sum(
                    (n + 3) // 4
                    for n in range(
                        ck[b + 1] - ck[root] - (cq[b + 1] - cq[b]) + 1,
                        ck[b + 1] - ck[root] + 1,
                    )
                )
                for b, root in enumerate(roots)
            )
            flops = 2 * 128 * 16 * work_elements
            flops_model = "compact-center causal K1 GEMM; runtime includes K1 + K2"
        else:
            topk_score, _, _ = indexer_gemm(
                values["qi"],
                compact_ki,
                cu_q,
                cu_kv,
                cu_seqlens_ki=cu_ki,
                fragment_indices=fragments,
                max_seqlen_k=case.max_seqlen_kv,
                sm_scale=128**-0.5,
                use_fp16_score=use_fp16_score,
            )
            topk_workspace = indexer.allocate_topk_select_workspace(
                total_q=case.total_q,
                device=device,
            )
            call = lambda: indexer.topk_select(
                topk_score,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_kv,
                fragment_indices=fragments,
                schedule=schedule,
                max_seqlen_q=case.max_seqlen_q,
                max_seqlen_kv=case.max_seqlen_kv,
                workspace=topk_workspace,
            )
            work_elements = case.causal_elements // 16
            flops = 0
            flops_model = "fixed causal TopK-128 selection"

        def cold_e2e_call():
            preprocess_call()
            return call()

    else:
        topk, topk_length, lsei, _ = indexer.forward(
            values["qi"],
            compact_ki,
            cu_seqlens_ki=cu_ki,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            max_seqlen_q=case.max_seqlen_q,
            max_seqlen_kv=case.max_seqlen_kv,
            sm_scale=128**-0.5,
        )
        _, lse = attention.forward(
            values["q"],
            values["kv"],
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=topk_length,
            return_lse=True,
        )
        call = lambda: kl.backward(
            values["q"],
            values["kv"],
            lse,
            values["qi"],
            values["ki"],
            lsei,
            topk,
            topk_length,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
        )
        work_elements = case.sparse_attention_elements
        flops = 2 * (256 * 128 + 3 * 128 * 16) * work_elements
        flops_model = "sparse useful: teacher QK + student QK + dQI + dKI"

    runtime_ms = _time_ms(call, warmup, iterations)
    row = {
        "scenario": case.scenario,
        "benchmark_case_id": benchmark_case_id,
        "case_id": case.case_id,
        "rank": case.rank,
        "representative_weight": representative_weight,
        "stratum": stratum,
        "runtime_ms": runtime_ms,
        "useful_flops": flops,
        "useful_tflops": flops / runtime_ms / 1e9,
        "flops_model": flops_model,
        "work_elements": work_elements,
        "causal_elements": case.causal_elements,
        "sparse_attention_elements": case.sparse_attention_elements,
        "physical_kv_tokens": case.total_kv,
        "use_fp16_score": use_fp16_score,
    }
    if preprocess_call is not None and cold_e2e_call is not None:
        row["preprocess_runtime_ms"] = _time_ms(
            preprocess_call,
            warmup,
            iterations,
        )
        row["cold_e2e_runtime_ms"] = _time_ms(
            cold_e2e_call,
            warmup,
            iterations,
        )
    return row


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _select_rank_cases(
    args: argparse.Namespace,
) -> tuple[str, list[MsaBenchmarkCase], str | None]:
    """Resolve the requested fixed, full, or legacy-prefix case selection."""

    if args.case_limit is not None and args.case_limit < 1:
        raise ValueError("--case-limit must be positive")
    if args.benchmark_case_id is not None:
        if args.case_suite == "all" or args.case_limit is not None:
            raise ValueError(
                "--benchmark-case-id cannot be combined with --case-suite=all "
                "or --case-limit"
            )
        if not 0 <= args.benchmark_case_id < BENCHMARK_CASE_COUNT:
            raise ValueError(
                f"--benchmark-case-id must be in [0, {BENCHMARK_CASE_COUNT})"
            )

    scenario = args.synthetic_scenario or args.scenario
    synthetic = args.synthetic_scenario is not None

    if args.case_limit is not None:
        cases = [
            MsaBenchmarkCase(-1, case, 1, "unweighted_debug")
            for case in iter_rank_cases(
                scenario,
                sparse_spec=MSA_V2_SPEC,
                allow_synthetic=synthetic,
            )
            if case.case_id < args.case_limit
        ]
        return "global-prefix", cases, None
    if args.case_suite == "all":
        cases = [
            MsaBenchmarkCase(-1, case, 1, "unweighted_all")
            for case in iter_rank_cases(
                scenario,
                sparse_spec=MSA_V2_SPEC,
                allow_synthetic=synthetic,
            )
        ]
        return "all", cases, None

    manifest = benchmark_manifest(scenario, synthetic=synthetic)
    digest = benchmark_manifest_digest(manifest)
    if not synthetic and digest != EXPECTED_BENCHMARK_DIGEST:
        raise RuntimeError(f"{scenario} benchmark manifest digest changed: {digest}")
    if args.benchmark_case_id is not None:
        manifest = (manifest[args.benchmark_case_id],)
    elif args.case_suite == "smoke":
        manifest = manifest[:16]
    return args.case_suite, list(manifest), digest


def main() -> None:
    args = _parse_args()
    if args.warmup < 1 or args.iterations < 1:
        raise ValueError("warmup and iterations must be positive")
    if args.use_fp16_score and args.kernel not in ("indexer", "topk-select"):
        raise ValueError("--use-fp16-score requires indexer or topk-select")
    if (args.return_lse or args.ignore_local_block) and args.kernel != "attention-fwd":
        raise ValueError("--return-lse and --ignore-local-block require attention-fwd")
    if args.ignore_local_block and not args.return_lse:
        raise ValueError("--ignore-local-block requires --return-lse")
    device = torch.device("cuda", args.device)
    print(
        f"CUTLASS DSL {cutlass.__version__}; device={torch.cuda.get_device_name(device)}"
    )
    compile_start = time.time()
    case_suite, selected_cases, manifest_digest = _select_rank_cases(args)
    rows = [
        _benchmark_rank(
            args.kernel,
            item.rank_case,
            device,
            args.warmup,
            args.iterations,
            (item.benchmark_case_id if item.benchmark_case_id >= 0 else None),
            item.representative_weight,
            item.stratum,
            args.use_fp16_score,
            args.return_lse,
            args.ignore_local_block,
        )
        for item in selected_cases
    ]
    runtimes = [float(row["runtime_ms"]) for row in rows]
    tflops = [float(row["useful_tflops"]) for row in rows]
    total_flops = sum(int(row["useful_flops"]) for row in rows)
    total_runtime_ms = sum(runtimes)
    weights = [int(row["representative_weight"]) for row in rows]
    weighted_flops = sum(
        int(row["useful_flops"]) * weight
        for row, weight in zip(rows, weights, strict=True)
    )
    weighted_runtime_ms = sum(
        runtime * weight for runtime, weight in zip(runtimes, weights, strict=True)
    )
    scenario = args.synthetic_scenario or args.scenario
    summary = {
        "kernel": args.kernel,
        "use_fp16_score": args.use_fp16_score,
        "return_lse": args.return_lse,
        "ignore_local_block": args.ignore_local_block,
        "scenario": scenario,
        "workload_kind": "synthetic" if args.synthetic_scenario else "real",
        "case_suite": case_suite,
        "formal_full_selection": case_suite == "full" and len(rows) == 32,
        "manifest_digest": manifest_digest,
        "cutlass_dsl": cutlass.__version__,
        "device": torch.cuda.get_device_name(device),
        "rank_cases": len(rows),
        "runtime_ms_mean": statistics.fmean(runtimes),
        "runtime_ms_weighted_mean": weighted_runtime_ms / sum(weights),
        "runtime_ms_max": max(runtimes),
        "runtime_ms_p50": statistics.median(runtimes),
        "runtime_ms_p95": _percentile(runtimes, 0.95),
        "useful_tflops_rank_mean": statistics.fmean(tflops),
        "useful_tflops_aggregate": total_flops / total_runtime_ms / 1e9,
        "useful_tflops_weighted_aggregate": weighted_flops / weighted_runtime_ms / 1e9,
        "represented_calls": sum(weights),
        "total_useful_flops": total_flops,
        "flops_model": rows[0]["flops_model"],
        "elapsed_s": time.time() - compile_start,
    }
    if args.kernel in ("indexer", "topk-select"):
        summary["preprocess_runtime_ms_mean"] = statistics.fmean(
            float(row["preprocess_runtime_ms"]) for row in rows
        )
        summary["cold_e2e_runtime_ms_mean"] = statistics.fmean(
            float(row["cold_e2e_runtime_ms"]) for row in rows
        )
    payload = {"summary": summary, "ranks": rows}
    print(json.dumps(summary, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
