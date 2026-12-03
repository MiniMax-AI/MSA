#!/usr/bin/env python3
"""Run MSA v2 correctness and performance suites.

One entry point for attention, prefill/decode and smoke/full. --quick
changes timing only. Correctness uses full-output independent references.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import importlib.metadata
import io
import json
import logging
import os
import platform
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datas.inference.cases import load_prefill_benchmark_cases, load_prefill_test_cases
from inference.msa_v1._build_utils import require_cuda_version
from tests.inference.msa_v2.attention.input_preparation import UnsupportedShape

LOGGER = logging.getLogger("attention_compare")
ARMS = ("msa_decode", "msa_prefill")
CSV_FIELDS = [
    "Test",
    "Workload",
    "Case ID",
    "Correctness",
    "Path 1 RMSE",
    "Path 2 RMSE",
    "BS",
    "Q",
    "KV",
    "Path 1 Latency",
    "Path 1 Throughput",
    "Path 2 Latency",
    "Path 2 Throughput",
    "Our Best TF",
]
ARM_COLUMNS = {
    "msa_decode": ("Path 1 Latency", "Path 1 Throughput"),
    "msa_prefill": ("Path 2 Latency", "Path 2 Throughput"),
}


def source_files(root):
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and not any(
            part in {".git", "__pycache__", ".pytest_cache", "build"}
            for part in p.relative_to(root).parts
        )
        and p.suffix not in {".pyc", ".so", ".o"}
    )


def source_hash(root, files):
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare_environment(args):
    """Configure all caches before importing the kernel implementation."""
    import cutlass
    from packaging.version import Version
    import torch

    if Version(cutlass.__version__) < Version("4.8.1"):
        raise RuntimeError("CuTe DSL >=4.8.1 is required")
    if cutlass.CUDA_VERSION.major < 13:
        raise RuntimeError("Use the CuTe DSL cu13 backend or newer")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one SM100/SM103 GPU to the container")
    capability = torch.cuda.get_device_capability()
    if capability not in ((10, 0), (10, 3)):
        raise RuntimeError(f"SM100/SM103 required, got {capability}")
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    require_cuda_version(component="MSA v2 attention validation", toolkit_root=cuda_home)
    nvcc = subprocess.check_output(
        [str(cuda_home / "bin/nvcc"), "--version"], text=True
    )

    msa_hash = source_hash(REPO_ROOT, source_files(REPO_ROOT / "inference/msa_v2"))
    cache = args.cache_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    versions = {
        "gpu": torch.cuda.get_device_name(),
        "arch": capability,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cute_dsl": cutlass.__version__,
        "cute_cuda": f"{cutlass.CUDA_VERSION.major}.{cutlass.CUDA_VERSION.minor}",
        "tvm_ffi": importlib.metadata.version("apache-tvm-ffi"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "nvcc": nvcc,
        "msa_root": str(REPO_ROOT),
        "msa_sha256": msa_hash,
    }
    key = hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()[:20]
    for name, folder in (
        ("MSA_V2_AOT_CACHE", "cute"),
        ("CUDA_CACHE_PATH", "cuda"),
    ):
        path = cache / "build" / key / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["CUDA_HOME"] = str(cuda_home)
    torch.cuda.set_device(0)
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    torch.backends.cuda.matmul.allow_tf32 = False
    LOGGER.info("Environment: %s", json.dumps(versions))
    return versions


def generate_cases(*, suite="full", purpose="performance", workload="prefill"):
    """Load the selected workloads with eight queries per decode request.

    Never filter or truncate shapes to fit an implementation. Case IDs and
    seeds distinguish repeated shapes in the canonical correctness selection.
    """
    if suite not in ("smoke", "full"):
        raise ValueError("suite must be smoke or full")
    if purpose not in ("correctness", "performance"):
        raise ValueError("purpose must be correctness or performance")
    if workload not in ("prefill", "decode"):
        raise ValueError("workload must be prefill or decode")
    if workload == "prefill":
        if purpose == "correctness":
            selected = load_prefill_test_cases(f"msa_v1_{suite}")
        else:
            selected = tuple(
                e.case
                for e in load_prefill_benchmark_cases()
                if suite == "full" or "batch_anchor" in e.tags
            )
        return [
            {
                "bs": c.batch_size,
                "q": list(c.query_lens),
                "kv": list(c.final_kv_lens),
                "case_id": c.case_id,
                "seed": c.seed,
            }
            for c in selected
        ]
    if purpose == "correctness":
        from tests.inference.msa_v1.decode.cases import correctness_cases, make_seq_lens

        selected = correctness_cases(suite)
    else:
        from benchmarks.inference.msa_v1.decode.cases import make_seq_lens
        from benchmarks.inference.msa_v2.attention.q8kv8.gqa128.cases import (
            benchmark_cases,
        )

        selected = [case.workload for case in benchmark_cases(f"formal-{suite}")]
    return [
        {
            "bs": c.batch_size,
            "q": [8] * c.batch_size,
            "kv": make_seq_lens(c).tolist(),
            "case_id": c.case_id if purpose == "correctness" else c.name,
            "seed": c.seed,
        }
        for c in selected
    ]


def load_cases(args):
    purposes = ("correctness", "performance") if args.mode == "both" else (args.mode,)
    workloads = ("prefill", "decode") if args.workload == "all" else (args.workload,)
    result = []
    for purpose in purposes:
        for workload in workloads:
            if args.cases:
                cases = json.loads(args.cases.read_text())
            else:
                cases = generate_cases(
                    suite=args.suite, purpose=purpose, workload=workload
                )
            if not isinstance(cases, list) or not cases:
                raise ValueError("cases must be a nonempty JSON array")
            for index, case in enumerate(cases):
                if not isinstance(case, dict) or not {"bs", "q", "kv"} <= case.keys():
                    raise ValueError("each case must contain bs/q/kv")
                if args.cases and set(case) != {"bs", "q", "kv"}:
                    raise ValueError("custom cases must contain exactly bs/q/kv")
                bs, qs, ks = case["bs"], case["q"], case["kv"]
                if (
                    type(bs) is not int
                    or bs <= 0
                    or not isinstance(qs, list)
                    or not isinstance(ks, list)
                ):
                    raise ValueError("bs must be positive; q and kv must be arrays")
                if (
                    len(qs) != bs
                    or len(ks) != bs
                    or any(type(n) is not int for n in qs + ks)
                ):
                    raise ValueError("q and kv must contain exactly bs integers")
                if sum(qs) <= 0 or any(q < 0 or k < q for q, k in zip(qs, ks)):
                    raise ValueError("require total Q > 0 and 0 <= Q <= KV per request")
                if workload == "decode" and set(qs) != {8}:
                    raise ValueError("decode suite requires Q=8 for every request")
                case = dict(case, purpose=purpose, workload=workload)
                case.setdefault("case_id", f"custom-{index}")
                if not args.limit or index < args.limit:
                    result.append(case)
    return result


def case_input_seed(case, seed):
    """Retain canonical seed/ID entropy when decode Q lengths are adapted to 8."""
    if case["case_id"].startswith("custom-"):
        return seed
    payload = f"{seed}:{case.get('seed', seed)}:{case['case_id']}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & (
        (1 << 63) - 1
    )


def make_inputs(case, precision, seed, backend="cuda", on_timeout=None):
    if backend == "cuda":
        from tests.inference.msa_v2.attention.input_preparation import make_inputs_cuda

        inputs = make_inputs_cuda(case, precision, seed, on_timeout=on_timeout)
    elif backend == "cpu":
        inputs = make_inputs_cpu(case, precision, seed)
    else:
        raise ValueError("input backend must be cpu or cuda")
    if case.get("purpose") == "performance":
        import torch
        from benchmarks.sparse_indices import inference_topk

        indices, counts = inference_topk(case["q"], case["kv"], seed)
        inputs["indices"].copy_(torch.from_numpy(indices).unsqueeze(0))
        inputs["lengths"].copy_(torch.from_numpy(counts).unsqueeze(0))
    return inputs


def make_inputs_cpu(case, precision, seed):
    """Use the shared generator, preserving ragged order and random page tails."""
    import torch

    from datas.inference.msa_v2_inputs import generate_inputs, shape_seed

    generated = generate_inputs(case, seed=shape_seed(case, seed), layout="paged")
    payload = generated[precision]
    del generated
    tensors = payload["tensors"]
    qs, ks = case["q"], case["kv"]
    # Match the CUDA backend's four-column-aligned page-table width. Only its
    # inactive suffix is padded; active pages and request order are unchanged.
    source_table = tensors["page_table"]
    cols = (source_table.shape[1] + 3) // 4 * 4
    page_table = torch.full(
        (case["bs"], cols), tensors["kv"].shape[0] - 1, dtype=torch.int32
    )
    page_table[:, : source_table.shape[1]].copy_(source_table)
    paged_kv = tensors["kv"].cuda()
    paged_scale = tensors.get("kv_scale")
    if paged_scale is not None:
        paged_scale = paged_scale.cuda()
    pages = page_table.cuda()

    def flatten(source):
        if source is None:
            return None
        flat = torch.empty(
            (sum(ks), 1, source.shape[-1]), dtype=source.dtype, device="cuda"
        )
        offset = 0
        for batch, klen in enumerate(ks):
            if klen:
                ids = pages[batch, : (klen + 127) // 128].long()
                selected = source.view(torch.uint8).index_select(0, ids)
                flat.view(torch.uint8)[offset : offset + klen].copy_(
                    selected.reshape(-1, 1, source.shape[-1])[:klen]
                )
            offset += klen
        return flat

    lengths = tensors["topk_length"]
    useful_tokens = 16 * (int(lengths.sum()) - sum(qs))
    for qlen, klen in zip(qs, ks):
        useful_tokens += int(
            (torch.arange(klen - qlen, klen, dtype=torch.int64) % 16 + 1).sum()
        )
    return {
        "q": tensors["q"].cuda(),
        "kv": flatten(paged_kv),
        "scale": flatten(paged_scale),
        "paged_kv": paged_kv,
        "paged_scale": paged_scale,
        "indices": tensors["topk_indices"].cuda(),
        "lengths": lengths.cuda(),
        "pages": pages,
        "cu_q": tensors["cu_seqlens_q"].cuda(),
        "cu_k": tensors["cu_seqlens_k"].cuda(),
        "cu_q_host": tensors["cu_seqlens_q"].to(torch.int32).cpu(),
        "cu_k_host": tensors["cu_seqlens_k"].to(torch.int32).cpu(),
        "qs": qs,
        "ks": ks,
        "sm_scale": payload["sm_scale"],
        "useful_flops": 2 * 128 * (256 + 192) * useful_tokens,
        "seed": payload["seed"],
    }


def make_arm(name, precision, inputs, *, check_aux=False):
    import torch

    from inference.msa_v2.attention import (
        BatchAttentionWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
        sparse_attn_fp8_prefill_func,
    )

    if (
        name == "msa_prefill"
        and precision == "q8kv4"
        and sum(inputs["ks"]) * 16 >= 2**31
    ):
        raise UnsupportedShape("Q8KV4 flat prefill exceeds the backend int32 range")

    out = torch.empty(
        (sum(inputs["qs"]), 128, 192), dtype=torch.bfloat16, device="cuda"
    )
    if name == "msa_decode":
        # Path 1 covers the uniform decode query lengths only; E4M3 pages are
        # passed as [pages, 128, 256].
        supported = range(1, 17) if precision == "q8kv4" else (8, 16)
        if len(set(inputs["qs"])) != 1 or inputs["qs"][0] not in supported:
            raise UnsupportedShape("decode requires a supported uniform per-request Q")
        paged_kv = inputs["paged_kv"]
        if paged_kv.dtype != torch.uint8:
            paged_kv = paged_kv.view(-1, *paged_kv.shape[2:])
        wrapper = BatchAttentionWithPagedKVCacheWrapper()
        wrapper.plan(
            inputs["cu_q_host"],
            inputs["cu_k"].diff(),
            inputs["pages"],
            kv_dtype=inputs["kv"].dtype,
            sm_scale=inputs["sm_scale"],
        )
        # One explicit content check outside timing; run() trusts its TopK.
        wrapper.validate_metadata(
            inputs["indices"],
            inputs["lengths"],
            kv_cache=paged_kv,
            kv_scale=inputs["paged_scale"],
        )

        def run():
            wrapper.run(
                inputs["q"],
                paged_kv,
                inputs["indices"],
                inputs["lengths"],
                kv_scale=inputs["paged_scale"],
                out=out,
            )
    elif precision == "q8kv4":
        import inference.msa_v2.attention.q8kv4.gqa128.interface as backend

        def select_prefill(eligible, *_):
            if "prefill" not in eligible:
                raise UnsupportedShape("prefill is not eligible for this shape")
            return "prefill"

        wrapper = BatchPrefillWithRaggedKVCacheWrapper()
        # Diagnostic forcing is restricted to eager planning. The original
        # selector is restored before any public run or graph capture.
        with patch.object(backend, "_select_path", select_prefill):
            wrapper.plan(inputs["cu_q_host"], inputs["cu_k_host"], sm_scale=inputs["sm_scale"])
        if wrapper._backend.selected_path != "prefill":
            raise RuntimeError("the prefill arm did not select the prefill path")
        wrapper.validate_metadata(inputs["indices"], inputs["lengths"])

        def run():
            wrapper.run(
                inputs["q"],
                inputs["kv"],
                inputs["indices"],
                inputs["lengths"],
                kv_scale=inputs["scale"],
                out=out,
            )
    else:

        def run():
            returned = sparse_attn_fp8_prefill_func(
                inputs["q"],
                inputs["kv"],
                inputs["indices"],
                topk_length=inputs["lengths"],
                cu_seqlens_q=inputs["cu_q"],
                cu_seqlens_k=inputs["cu_k"],
                softmax_scale=inputs["sm_scale"],
                out=out,
                return_lse=check_aux,
            )
            if check_aux:
                run.lse = returned[1]

    return run, out


def measure(run, args, on_timeout):
    import torch

    # The first call may JIT compile; it is outside the device-run watchdog.
    start = time.perf_counter()
    run()
    watchdog = threading.Timer(30, on_timeout)
    watchdog.daemon = True
    watchdog.start()
    try:
        torch.cuda.synchronize()
    finally:
        watchdog.cancel()
        watchdog.join()
    first_call_seconds = time.perf_counter() - start
    LOGGER.info("First run/compile finished in %.3fs", first_call_seconds)
    start = time.perf_counter()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(args.calls_per_replay):
            run()
    capture_seconds = time.perf_counter() - start
    start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    start = time.perf_counter()
    # Bound each replay separately; a long total sweep is not a kernel hang.
    for replay in range(args.warmup + args.replays):
        watchdog = threading.Timer(30, on_timeout)
        watchdog.daemon = True
        watchdog.start()
        try:
            start_event.record()
            graph.replay()
            end_event.record()
            end_event.synchronize()
            if replay >= args.warmup:
                samples.append(
                    start_event.elapsed_time(end_event) * 1000 / args.calls_per_replay
                )
        finally:
            watchdog.cancel()
            watchdog.join()
    replay_seconds = time.perf_counter() - start
    LOGGER.info("Graph warmup/replays finished in %.3fms", replay_seconds * 1000)
    return {
        "median_us": statistics.median(samples),
        "cv": statistics.pstdev(samples) / statistics.fmean(samples),
        "samples_us": samples,
        "first_call_seconds": first_call_seconds,
        "capture_seconds": capture_seconds,
        "replay_wall_seconds": replay_seconds,
    }


def shape_columns(case):
    def compact(lengths):
        return (
            lengths[0]
            if len(set(lengths)) == 1
            else json.dumps(lengths, separators=(",", ":"))
        )

    return {"BS": case["bs"], "Q": compact(case["q"]), "KV": compact(case["kv"])}


def result_columns(row, records, useful_flops):
    checks = [
        r["correctness"]["passed"] for r in records.values() if "correctness" in r
    ]
    if checks:
        row["Correctness"] = "PASS" if all(checks) else "FAIL"
    for arm, result in records.items():
        label = {"msa_decode": "Path 1", "msa_prefill": "Path 2"}[arm]
        correctness = result.get("correctness", {})
        if "rmse" in correctness:
            row[f"{label} RMSE"] = f"{correctness['rmse']:.8g}"
        latency, throughput = ARM_COLUMNS[arm]
        if result["status"] == "ok" and "median_us" in result:
            row[latency] = f"{result['median_us']:.3f}"
            row[throughput] = f"{useful_flops / result['median_us'] / 1e6:.3f}"
        elif result["status"] not in ("ok", "correctness_failed"):
            row[latency] = result["status"].upper()
    eligible = [
        records[arm]
        for arm in ARMS
        if records.get(arm, {}).get("status") == "ok" and "median_us" in records[arm]
    ]
    if eligible:
        best = min(result["median_us"] for result in eligible)
        row["Our Best TF"] = f"{useful_flops / best / 1e6:.3f}"
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="One CSV; include the precision in its filename",
    )
    parser.add_argument(
        "--cases", type=Path, help="Optional JSON array of shapes with bs/q/kv fields"
    )
    parser.add_argument(
        "--suite",
        choices=("smoke", "full"),
        default="full",
        help="MSA v1-sized separate correctness and performance selections",
    )
    parser.add_argument(
        "--mode", choices=("correctness", "performance", "both"), default="performance"
    )
    parser.add_argument(
        "--workload", choices=("prefill", "decode", "all"), default="all"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum cases per purpose/workload group; 0 means all",
    )
    parser.add_argument("--dtype", choices=("q8kv4", "q8kv8"), default="q8kv4")
    parser.add_argument(
        "--input-backend",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Input preparation: fused GPU kernels (default) or original CPU generator",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache/msa_v2_attention_compare",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use 2 warmups, 4 timed replays and 5 calls per replay; explicit counts override",
    )
    parser.add_argument(
        "--warmup", type=int, help="Warmup graph replays (default: 5; --quick: 2)"
    )
    parser.add_argument(
        "--replays", type=int, help="Timed graph replays (default: 20; --quick: 4)"
    )
    parser.add_argument(
        "--calls-per-replay",
        type=int,
        help="Complete run calls captured per replay (default: 10; --quick: 5)",
    )
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args(argv)
    defaults = (2, 4, 5) if args.quick else (5, 20, 10)
    for name, value in zip(("warmup", "replays", "calls_per_replay"), defaults):
        if getattr(args, name) is None:
            setattr(args, name, value)
    if min(args.warmup, args.replays, args.calls_per_replay) <= 0 or args.limit < 0:
        parser.error("counts must be positive; --limit must be nonnegative")
    if not 0 <= args.seed < 2**63:
        parser.error("seed must be in [0, 2**63)")
    if args.cases and (args.mode == "both" or args.workload == "all"):
        parser.error("--cases requires one explicit --mode and --workload")
    return args


def main():
    def interrupted(signum, _frame):
        raise RuntimeError(f"Benchmark interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        filename=args.output.with_suffix(".log"),
        force=True,
    )
    details_path = args.output.with_suffix(".details.json")
    status_path = args.output.with_suffix(".status.json")
    wall_start = time.perf_counter()
    last_brief = wall_start
    last_status = wall_start - 60
    details = {
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "completed_cases": 0,
        "unsupported_paths": 0,
        "unstable_paths": 0,
        "dtype": args.dtype,
        "operator": "attention",
        "case_suite": "custom" if args.cases else args.suite,
        "input_backend": args.input_backend,
        "mode": args.mode,
        "workload": args.workload,
        "correctness_checked": args.mode != "performance",
        "correctness_failed_cases": 0,
        "missing_required_cases": 0,
        "correctness_contract": "full FP32 oracle; v1 elementwise tolerances",
        "path_1": "decode",
        "path_2": "prefill",
        "latency_unit": "us",
        "throughput_unit": "TFLOPS",
        "timing_preset": "quick" if args.quick else "standard",
        "warmup": args.warmup,
        "replays": args.replays,
        "calls_per_replay": args.calls_per_replay,
        "status": "initializing",
        "reporting_seconds": 0.0,
        "cases": [],
    }

    def save_details():
        nonlocal last_status
        start = time.perf_counter()
        details["elapsed_seconds"] = time.perf_counter() - wall_start
        terminal = details["status"] in (
            "complete",
            "coverage_failed",
            "correctness_failed",
            "unstable",
            "error",
        )
        if not terminal and start - last_status < 60:
            return
        last_status = start
        # Detailed results stay in host memory until completion or failure.
        # Periodic progress is independent of the accumulated case history.
        status = {
            key: value
            for key, value in details.items()
            if key not in ("cases", "environment")
        }
        temporary = status_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(status, separators=(",", ":")) + "\n")
        temporary.replace(status_path)
        if terminal or details["status"] == "initializing":
            args.output.write_text(output.getvalue())
            temporary = details_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(details, indent=2) + "\n")
            temporary.replace(details_path)
        details["reporting_seconds"] += time.perf_counter() - start

    def print_brief(final=False):
        elapsed = time.perf_counter() - wall_start
        label = details["status"].upper() if final else "PROGRESS"
        location = ""
        if details["status"] == "error":
            location = f"; case={details.get('current_case', '-')}, stage={details.get('current_stage', 'setup')}"
        completed = details["completed_cases"]
        eta = (
            ((details.get("total_cases", completed) - completed) * elapsed / completed)
            if completed
            else None
        )
        eta_text = f"; eta={eta:.0f}s" if eta is not None else ""
        print(
            f"{label}: {args.dtype}; {details['completed_cases']}/{details.get('total_cases', '?')} cases; "
            f"elapsed={elapsed:.1f}s; unsupported={details['unsupported_paths']}; "
            f"unstable={details['unstable_paths']}; correctness_failed={details['correctness_failed_cases']}{location}{eta_text}",
            flush=True,
        )
        if final:
            print(f"CSV: {args.output}", flush=True)

    with io.StringIO(newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        output.flush()
        save_details()
        try:
            cases = load_cases(args)
            details["total_cases"] = len(cases)
            details["case_population_sha256"] = hashlib.sha256(
                json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            print(
                f"START: {args.dtype}; {len(cases)} cases; CUDA Graph "
                f"warmup={args.warmup}, replay={args.replays}, calls/replay={args.calls_per_replay}; mode={args.mode}; suite={args.suite}",
                flush=True,
            )
            start = time.perf_counter()
            details["environment"] = prepare_environment(args)
            details["environment_seconds"] = time.perf_counter() - start
            input_files = source_files(REPO_ROOT / "datas/inference")
            details["input_generator_sha256"] = source_hash(REPO_ROOT, input_files)
            details["input_preparation_sha256"] = source_hash(
                REPO_ROOT,
                [
                    Path(__file__).with_name(name)
                    for name in ("input_preparation.py", "input_kernels.py")
                ],
            )
            details["case_file_sha256"] = (
                hashlib.sha256(args.cases.read_bytes()).hexdigest()
                if args.cases
                else None
            )
            details["status"] = "running"
            for index, case in enumerate(cases):
                row = dict(
                    shape_columns(case), Test=case["purpose"], Workload=case["workload"]
                )
                row["Case ID"] = case["case_id"]
                record = {"index": index, "shape": case, "arms": {}}
                checking = case["purpose"] == "correctness"
                reference = None
                details["current_case"] = index
                details["current_stage"] = "input_generation"
                save_details()
                try:

                    def input_timed_out(record=record, row=row):
                        record["input_error"] = (
                            "Fused input preparation exceeded 30 seconds"
                        )
                        row["Path 1 Latency"] = "ERROR"
                        writer.writerow(row)
                        output.flush()
                        details["cases"].append(record)
                        details["status"] = "error"
                        details["error"] = record["input_error"]
                        details["finished_at_utc"] = datetime.datetime.now(
                            datetime.timezone.utc
                        ).isoformat()
                        save_details()
                        print_brief(final=True)
                        os._exit(124)

                    start = time.perf_counter()
                    inputs = make_inputs(
                        case,
                        args.dtype,
                        case_input_seed(case, args.seed),
                        args.input_backend,
                        on_timeout=input_timed_out,
                    )
                    if not checking:
                        record["topk_policy"] = "sink-local-overlap"
                    record["input_preparation_seconds"] = time.perf_counter() - start
                    LOGGER.info(
                        "Case %d input preparation: %.3fs",
                        index,
                        record["input_preparation_seconds"],
                    )
                    record["seed"] = inputs["seed"]
                    record["useful_flops"] = inputs["useful_flops"]
                    if checking:
                        from tests.inference.msa_v2.attention.correctness import (
                            attention_reference,
                            check_run,
                        )

                        details["current_stage"] = "reference"
                        save_details()
                        start = time.perf_counter()
                        reference = attention_reference(inputs)
                        record["reference_seconds"] = time.perf_counter() - start
                    for arm in ARMS:
                        details["current_stage"] = arm
                        save_details()
                        run = out = None

                        def timed_out(
                            record=record,
                            arm=arm,
                            row=row,
                            useful_flops=inputs["useful_flops"],
                        ):
                            record["arms"][arm] = {
                                "status": "error",
                                "error": "GPU execution exceeded 30 seconds",
                            }
                            writer.writerow(
                                result_columns(row, record["arms"], useful_flops)
                            )
                            output.flush()
                            details["cases"].append(record)
                            details["status"] = "error"
                            details["error"] = record["arms"][arm]["error"]
                            details["finished_at_utc"] = datetime.datetime.now(
                                datetime.timezone.utc
                            ).isoformat()
                            save_details()
                            print_brief(final=True)
                            os._exit(124)

                        try:
                            start = time.perf_counter()
                            run, out = make_arm(arm, args.dtype, inputs)
                            plan_seconds = time.perf_counter() - start
                            LOGGER.info(
                                "Case %d %s plan: %.3fs",
                                index,
                                arm,
                                plan_seconds,
                            )
                            if checking:
                                check = check_run(
                                    run,
                                    out,
                                    reference,
                                    workload=case["workload"],
                                    full=args.suite == "full",
                                    precision=args.dtype,
                                    on_timeout=timed_out,
                                )
                                if arm == "msa_prefill" and args.dtype == "q8kv8":
                                    # return_lse selects a different public dispatch. Validate
                                    # it in addition to, never instead of, the default path.
                                    aux_run, aux_out = make_arm(
                                        arm, args.dtype, inputs, check_aux=True
                                    )
                                    try:
                                        aux_check = check_run(
                                            aux_run,
                                            aux_out,
                                            reference,
                                            workload=case["workload"],
                                            full=args.suite == "full",
                                            on_timeout=timed_out,
                                        )
                                        check["lse_api"] = aux_check
                                        check["passed"] &= aux_check["passed"]
                                    finally:
                                        del aux_run, aux_out
                                result = {
                                    "correctness": check,
                                    "status": "ok"
                                    if check["passed"]
                                    else "correctness_failed",
                                }
                            else:
                                result = measure(run, args, timed_out)
                                result["status"] = (
                                    "ok" if result["cv"] <= 0.03 else "unstable"
                                )
                                details["unstable_paths"] += result["cv"] > 0.03
                            result["plan_seconds"] = plan_seconds
                            record["arms"][arm] = result
                        except AssertionError as exc:
                            if not checking:
                                raise
                            record["arms"][arm] = {
                                "status": "correctness_failed",
                                "correctness": {"passed": False, "error": str(exc)},
                            }
                        except UnsupportedShape as exc:
                            details["unsupported_paths"] += 1
                            record["arms"][arm] = {
                                "status": "unsupported",
                                "error": str(exc),
                            }
                        except Exception as exc:
                            record["arms"][arm] = {"status": "error", "error": str(exc)}
                            raise
                        finally:
                            del run, out
                    if checking:
                        failed = any(
                            not value.get("correctness", {}).get("passed", True)
                            for value in record["arms"].values()
                        )
                        details["correctness_failed_cases"] += failed
                    required = f"msa_{case['workload']}"
                    unsupported = record["arms"][required]["status"] == "unsupported"
                    missing = [required] if unsupported else []
                    record["missing_required_arms"] = missing
                    details["missing_required_cases"] += bool(missing)
                    writer.writerow(
                        result_columns(row, record["arms"], inputs["useful_flops"])
                    )
                    output.flush()
                    details["cases"].append(record)
                    details["completed_cases"] += 1
                    save_details()
                    if time.perf_counter() - last_brief >= 60:
                        print_brief()
                        last_brief = time.perf_counter()
                    del inputs, reference
                except Exception as exc:
                    # Preserve the failing shape and completed arms, then stop.
                    if not record["arms"]:
                        row["Path 1 Latency"] = "ERROR"
                        record["input_error"] = str(exc)
                    writer.writerow(
                        result_columns(
                            row, record["arms"], record.get("useful_flops", 0)
                        )
                    )
                    output.flush()
                    details["cases"].append(record)
                    raise
            details["status"] = (
                "correctness_failed"
                if details["correctness_failed_cases"]
                else "unstable"
                if details["unstable_paths"]
                else "complete"
            )
            if details["missing_required_cases"]:
                details["status"] = "coverage_failed"
            details["finished_at_utc"] = datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat()
            details.pop("current_case", None)
            details.pop("current_stage", None)
            save_details()
        except Exception as exc:
            LOGGER.exception("Benchmark stopped")
            details["status"] = "error"
            details["error"] = str(exc)
            details["finished_at_utc"] = datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat()
            save_details()
            print_brief(final=True)
            return 1
    print_brief(final=True)
    return {"coverage_failed": 2, "correctness_failed": 3, "unstable": 4}.get(
        details["status"], 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
