"""Paired v2/tree useful-TFLOPS acceptance on the v1 tree causal shapes."""

import argparse
from functools import partial
import importlib.metadata
import json
import logging
from pathlib import Path
import statistics
import signal
import subprocess
import sys
import time

import torch
import cutlass

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]

from msa_v2 import indexer, indexer_tree  # noqa: E402
from msa_v2.indexer.interface import allocate_indexer_workspace  # noqa: E402


def measure(call, iterations):
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(iterations):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def check_exclusive_gpu():
    device_uuid = str(torch.cuda.get_device_properties(0).uuid)
    if not device_uuid.startswith("GPU-"):
        device_uuid = "GPU-" + device_uuid
    processes = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                device_uuid,
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    if len(processes) != 1:
        raise RuntimeError(
            "benchmark requires exactly its own context on the target GPU"
        )


def compile_and_warm(name, call):
    module = importlib.import_module(
        "msa_v2.indexer.interface"
        if name == "normal"
        else "msa_v2.indexer_tree.interface"
    )
    original = module._call_compiled

    def guarded(compiled, *arguments):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        previous_handler = signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(30)
        try:
            result = original(compiled, *arguments)
            torch.cuda.synchronize()
            logging.info(
                "%s compiled kernel run: %.3fms",
                name,
                (time.perf_counter() - begin) * 1000,
            )
            return result
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous_handler)

    module._call_compiled = guarded
    try:
        call()
    finally:
        module._call_compiled = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("msa_v2._common.aot_cache").setLevel(logging.DEBUG)
    if args.iterations < 1 or args.warmup < 1 or args.rounds < 2:
        parser.error("require iterations >= 1, warmup >= 1, rounds >= 2")
    torch.manual_seed(101)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    rows = []
    from tests.training.msa_v2.cute.compact_indexer import compact_keys

    q_len = 7168
    for fp16 in (False, True):
        for k_len in (32768, 65536, 131072):
            check_exclusive_gpu()
            qi = torch.randn(q_len, 16, 128, dtype=torch.bfloat16, device="cuda")
            ki = torch.randn(k_len, 1, 128, dtype=torch.bfloat16, device="cuda")
            func = torch.full(
                (1, 1, 1, q_len + 256), k_len, dtype=torch.int32, device="cuda"
            )
            func[0, 0, 0, :q_len] = (
                torch.arange(q_len, device="cuda") + k_len - q_len + 1
            )
            plan = indexer_tree.compile_plan(func, q_len, k_len, compressed_ki=False)
            compact, cu_ki, ki = compact_keys(ki, plan.cu_k)
            tree_workspace = indexer_tree.allocate_workspace(plan, use_fp16_score=fp16)
            normal_workspace = allocate_indexer_workspace(
                total_q=q_len,
                max_seqlen_k=k_len,
                device=qi.device,
                init_blocks=0,
                local_blocks=1,
                use_fp16_score=fp16,
            )
            schedule = indexer.prepare_indexer_schedule(
                plan.cu_q,
                plan.cu_k,
                total_q=q_len,
                cu_seqlens_ki=cu_ki,
                use_fp16_score=fp16,
            )
            normal = partial(
                indexer.forward,
                qi,
                compact,
                cu_seqlens_ki=cu_ki,
                cu_seqlens_q=plan.cu_q,
                cu_seqlens_kv=plan.cu_k,
                max_seqlen_q=q_len,
                max_seqlen_kv=k_len,
                sm_scale=128**-0.5,
                schedule=schedule,
                workspace=normal_workspace,
                use_fp16_score=fp16,
            )
            tree = partial(
                indexer_tree.forward,
                qi,
                ki,
                plan,
                workspace=tree_workspace,
                use_fp16_score=fp16,
            )
            for name, call in (("normal", normal), ("tree", tree)):
                begin = time.perf_counter()
                compile_and_warm(name, call)
                torch.cuda.synchronize()
                logging.info(
                    "%s first call including compile: %.3fs",
                    name,
                    time.perf_counter() - begin,
                )
                for _ in range(args.warmup):
                    call()
                torch.cuda.synchronize()
            baseline, candidate = [], []
            for round_idx in range(args.rounds):
                check_exclusive_gpu()
                order = ((normal, baseline), (tree, candidate))
                if round_idx % 2:
                    order = order[::-1]
                for call, samples in order:
                    samples.append(measure(call, args.iterations))
            flops = 2 * 128 * 16 * (q_len * (k_len - q_len) + q_len * (q_len + 1) // 2)
            center_pairs = sum(
                (n + 3) // 4 for n in range(k_len - q_len + 1, k_len + 1)
            )
            compact_flops = 2 * 128 * 16 * center_pairs
            normal_ms, tree_ms = (
                statistics.median(baseline),
                statistics.median(candidate),
            )
            normal_tflops = compact_flops / normal_ms / 1e9
            tree_tflops = flops / tree_ms / 1e9
            ratio = tree_tflops / normal_tflops
            row = dict(
                q_len=q_len,
                k_len=k_len,
                use_fp16_score=fp16,
                deterministic=False,
                normal_ms=normal_ms,
                tree_ms=tree_ms,
                normal_ki_layout="compact4",
                tree_ki_layout="token",
                normal_tflops=normal_tflops,
                tree_tflops=tree_tflops,
                tflops_ratio=ratio,
                latency_ratio=normal_ms / tree_ms,
                passed=ratio >= 0.8,
                normal_stdev_ms=statistics.stdev(baseline),
                tree_stdev_ms=statistics.stdev(candidate),
                normal_samples_ms=baseline,
                tree_samples_ms=candidate,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
            del normal, tree, normal_workspace, tree_workspace, schedule, plan, qi, ki
    payload = dict(
        device=torch.cuda.get_device_name(),
        device_uuid=str(torch.cuda.get_device_properties(0).uuid),
        cutlass_dsl=importlib.metadata.version("nvidia-cutlass-dsl"),
        cuda_backend=str(cutlass.CUDA_VERSION),
        torch_version=torch.__version__,
        capability=torch.cuda.get_device_capability(),
        protocol=vars(args) | {"output": str(args.output)},
        rows=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    if not all(row["passed"] for row in rows):
        raise SystemExit("FAIL: one or more TFLOPS ratios below 0.8")


if __name__ == "__main__":
    main()
