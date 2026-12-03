#!/usr/bin/env python3
"""Single-GPU benchmark of ops.rmsnorm against PyTorch's RMSNorm, with and without die-local placement.

Every variant runs as a CUDA Graph of back-to-back calls; variants are replayed in interleaved order and the median
per-call time is reported. Variants: ``torch`` (torch.nn.functional.rms_norm; the backward as FP32 PyTorch
operations), ``ordinary``
(ops.rmsnorm on ordinary memory: one row queue), and on GPUs with two locality domains ``striped`` (inputs in a
DieStripedPool, per-domain row queues) and ``striped-no-domains`` (same memory, all-zero SM table: no domain
preference).
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
TRAINING_ROOT = REPO_ROOT / "training"
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from ops import rmsnorm  # noqa: E402
from ops.common import die_queue, locality  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 777, 3000, 12288])
    parser.add_argument("--plain-gamma", action="store_true", help="gamma instead of zero-centered gamma + 1")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--calls", type=int, default=20, help="calls per CUDA Graph")
    parser.add_argument("--warmup", type=int, default=5, help="graph replays before timing")
    parser.add_argument("--repeats", type=int, default=30, help="timed replays per variant")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _nvidia_smi(device: torch.device, *query: str) -> list[str]:
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    command = ["nvidia-smi", "-i", uuid, *query, "--format=csv,noheader"]
    return subprocess.check_output(command, text=True).strip().splitlines()


def _check_exclusive(device: torch.device) -> None:
    """Formal timing needs the GPU to itself: abort when another compute process runs on it."""
    if len(_nvidia_smi(device, "--query-compute-apps=pid")) != 1:
        raise RuntimeError("the benchmark requires exactly its own CUDA context on the target GPU")


def _versions(device: torch.device) -> dict:
    import cutlass

    return {
        "device": torch.cuda.get_device_name(device),
        "driver": _nvidia_smi(device, "--query-gpu=driver_version")[0],
        "cutlass_dsl": cutlass.__version__,
        "cutlass_dsl_cuda": str(cutlass.CUDA_VERSION),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }


def _graph(call, calls: int) -> torch.cuda.CUDAGraph:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            call()
    torch.cuda.synchronize()
    return graph


def _replay_us(graph: torch.cuda.CUDAGraph, calls: int) -> float:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1e3 / calls


def _interleaved(variants: dict, args) -> dict:
    graphs = {name: _graph(call, args.calls) for name, call in variants.items()}
    for _ in range(args.warmup):
        for graph in graphs.values():
            _replay_us(graph, args.calls)
    samples = {name: [] for name in graphs}
    names = list(graphs)
    for repeat in range(args.repeats):
        order = names if repeat % 2 == 0 else names[::-1]
        for name in order:
            samples[name].append(_replay_us(graphs[name], args.calls))
    return {name: statistics.median(values) for name, values in samples.items()}


def main() -> int:
    args = _parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    zero_centered = not args.plain_gamma
    hidden = args.hidden
    striped = locality.domain_count(device) == 2
    workspace = rmsnorm.RMSNormWorkspace(hidden, device)
    no_domains = rmsnorm.RMSNormWorkspace(
        hidden, device, sm_table=torch.zeros(die_queue.SM_TABLE_SIZE, dtype=torch.int32, device=device)
    )
    pool = locality.DieStripedPool(device) if striped else None
    _check_exclusive(device)
    versions = _versions(device)
    print(" ".join(f"{key}={value}" for key, value in versions.items()), flush=True)
    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    weight = (torch.randn(hidden, device=device, generator=generator) * 0.1).to(torch.bfloat16)
    gamma = weight.float() + (1.0 if zero_centered else 0.0)
    gamma_bf16 = gamma.to(torch.bfloat16)

    def torch_backward(dz, x, rstd):
        y = x.float() * rstd[:, None]
        dy = dz.float() * gamma
        dx = rstd[:, None] * (dy - (dy * y).mean(dim=-1, keepdim=True) * y)
        return dx.to(torch.bfloat16), (dz.float() * y).sum(dim=0).to(torch.bfloat16)
    results = []
    for rows in args.rows:
        x = (torch.randn(rows, hidden, device=device, generator=generator) * 3).to(torch.bfloat16)
        dz = torch.randn(rows, hidden, device=device, generator=generator).to(torch.bfloat16)
        _, rstd = rmsnorm.rmsnorm_fwd(x, weight, args.eps, zero_centered, workspace=workspace)
        forward = {
            "torch": lambda: torch.nn.functional.rms_norm(x, (hidden,), gamma_bf16, args.eps),
            "ordinary": lambda: rmsnorm.rmsnorm_fwd(x, weight, args.eps, zero_centered, workspace=workspace),
        }
        backward = {
            "torch": lambda: torch_backward(dz, x, rstd),
            "ordinary": lambda: rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, zero_centered, workspace=workspace),
        }
        if striped:
            with pool:
                xs, dzs = x.clone(), dz.clone()
            forward["striped"] = lambda: rmsnorm.rmsnorm_fwd(xs, weight, args.eps, zero_centered, workspace=workspace)
            forward["striped-no-domains"] = lambda: rmsnorm.rmsnorm_fwd(
                xs, weight, args.eps, zero_centered, workspace=no_domains
            )
            backward["striped"] = lambda: rmsnorm.rmsnorm_bwd(dzs, xs, rstd, weight, zero_centered, workspace=workspace)
            backward["striped-no-domains"] = lambda: rmsnorm.rmsnorm_bwd(
                dzs, xs, rstd, weight, zero_centered, workspace=no_domains
            )
        for direction, variants in (("forward", forward), ("backward", backward)):
            times = _interleaved(variants, args)
            moved = rows * hidden * 2 * (2 if direction == "forward" else 3)
            for name, microseconds in times.items():
                results.append({"direction": direction, "rows": rows, "hidden": hidden, "variant": name,
                                "us": microseconds, "gb_per_s": moved / microseconds / 1e3})
                print(f"{direction:8s} rows {rows:6d} {name:20s} {microseconds:9.2f} us "
                      f"{moved / microseconds / 1e3:8.1f} GB/s", flush=True)
    if args.output is not None:
        meta = {**versions, "domain_count": locality.domain_count(device),
                "zero_centered_gamma": zero_centered, "calls": args.calls, "repeats": args.repeats}
        args.output.write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
