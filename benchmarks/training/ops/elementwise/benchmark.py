#!/usr/bin/env python3
"""Single-GPU benchmark of ops.elementwise against the equivalent PyTorch expressions, with and without die-local
placement.

Every variant runs as a CUDA Graph of back-to-back calls with preallocated outputs where the operator accepts one;
variants are replayed in interleaved order and the median per-call time is reported. Variants: ``torch``
(``Tensor.to``, ``a + b [+ c]``, a table-lookup NVFP4 decode), ``ordinary`` (ops.elementwise on ordinary memory: one
chunk queue), and on GPUs with two locality domains ``striped`` (operands and output in a DieStripedPool, per-domain
chunk queues) and ``striped-no-domains`` (same memory, all-zero SM table: no domain preference).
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

from ops import elementwise  # noqa: E402
from ops.common import die_queue, locality  # noqa: E402

OPERATORS = ("cast-e4m3", "cast-bf16", "add2", "add3", "nvfp4", "nvfp4-row-scale")
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operators", nargs="+", choices=OPERATORS, default=list(OPERATORS))
    parser.add_argument("--rows", type=int, nargs="+", default=[3, 777, 2900, 12288])
    parser.add_argument("--hidden", type=int, default=7168)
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


def _torch_nvfp4(data, scales, amax, row_scale, table):
    rows = data.shape[0]
    codes = torch.stack([data & 0xF, data >> 4], dim=-1).view(rows, -1).long()
    block = (scales.view(torch.float8_e4m3fn).float() * amax) * (1.0 / (6.0 * 448.0))
    out = (table[codes] * block.repeat_interleave(16, dim=1)).to(torch.bfloat16)
    return out if row_scale is None else (out.float() * row_scale[:, None]).to(torch.bfloat16)


def main() -> int:
    args = _parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    striped = locality.domain_count(device) == 2
    workspace = elementwise.DieQueueWorkspace(device)
    no_domains = elementwise.DieQueueWorkspace(
        device, sm_table=torch.zeros(die_queue.SM_TABLE_SIZE, dtype=torch.int32, device=device)
    )
    pool = locality.DieStripedPool(device) if striped else None
    _check_exclusive(device)
    versions = _versions(device)
    print(" ".join(f"{key}={value}" for key, value in versions.items()), flush=True)
    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    table = torch.tensor(E2M1_VALUES, device=device)
    hidden = args.hidden
    results = []

    def placed(*tensors):
        with pool:
            return [t.clone() for t in tensors]

    for rows in args.rows:
        shape = (rows, hidden)
        for operator in args.operators:
            if operator.startswith("cast"):
                src = torch.float8_e4m3fn if operator == "cast-e4m3" else torch.bfloat16
                dst = torch.bfloat16 if operator == "cast-e4m3" else torch.float32
                operands = [(torch.randn(shape, device=device, generator=generator) * 3).to(src)]
                out_dtype = dst

                def run(ops, out, ws, dst=dst):
                    return elementwise.widening_cast(ops[0], dst, out=out, workspace=ws)

                def reference(ops, dst=dst):
                    return ops[0].to(dst)

                moved = rows * hidden * (torch.empty((), dtype=src).element_size()
                                         + torch.empty((), dtype=dst).element_size())
            elif operator.startswith("add"):
                count = int(operator[-1])
                operands = [torch.randn(shape, device=device, generator=generator).to(torch.bfloat16)
                            for _ in range(count)]
                out_dtype = torch.bfloat16

                def run(ops, out, ws):
                    return elementwise.residual_add(*ops, out=out, workspace=ws)

                def reference(ops):
                    return ops[0] + ops[1] if len(ops) == 2 else (ops[0] + ops[1]) + ops[2]

                moved = rows * hidden * 2 * (count + 1)
            else:
                data = torch.randint(0, 256, (rows, hidden // 2), device=device, generator=generator,
                                     dtype=torch.int32).to(torch.uint8)
                scales = (torch.rand(rows, hidden // 16, device=device, generator=generator) * 447 + 1).to(
                    torch.float8_e4m3fn).view(torch.uint8)
                amax = torch.rand(1, device=device, generator=generator) + 0.5
                row_scale = torch.rand(rows, device=device, generator=generator) + 0.5
                operands = [data, scales, amax] + ([row_scale] if operator == "nvfp4-row-scale" else [])
                out_dtype = torch.bfloat16

                def run(ops, out, ws):
                    return elementwise.nvfp4_dequant_rows(
                        ops[0], ops[1], ops[2], row_scale=ops[3] if len(ops) == 4 else None, out=out, workspace=ws
                    )

                def reference(ops):
                    return _torch_nvfp4(ops[0], ops[1], ops[2], ops[3] if len(ops) == 4 else None, table)

                moved = rows * hidden * (0.5 + 1 / 16 + 2)
            out = torch.empty(shape, dtype=out_dtype, device=device)
            variants = {
                "torch": lambda: reference(operands),
                "ordinary": lambda: run(operands, out, workspace),
            }
            if striped:
                operands_s = placed(*operands)
                out_s = placed(out)[0]
                variants["striped"] = lambda: run(operands_s, out_s, workspace)
                variants["striped-no-domains"] = lambda: run(operands_s, out_s, no_domains)
            for name, microseconds in _interleaved(variants, args).items():
                results.append({"operator": operator, "rows": rows, "hidden": hidden, "variant": name,
                                "us": microseconds, "gb_per_s": moved / microseconds / 1e3})
                print(f"{operator:16s} rows {rows:6d} {name:20s} {microseconds:9.2f} us "
                      f"{moved / microseconds / 1e3:8.1f} GB/s", flush=True)
    if args.output is not None:
        meta = {**versions, "domain_count": locality.domain_count(device),
                "calls": args.calls, "repeats": args.repeats}
        args.output.write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
