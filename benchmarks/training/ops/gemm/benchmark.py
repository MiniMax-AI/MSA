#!/usr/bin/env python3
"""Single-GPU benchmark of ops.gemm against PyTorch (cuBLAS), with and without die-local placement.

Operations: BF16 ``dgrad`` and ``wgrad`` and MXFP8 ``mxfp8_fprop`` (DieAwareGemm), NVFP4 ``nvfp4_expert_fprop`` and
``nvfp4_expert_dgrad`` (DieAwareGroupedGemm), on the shapes of one decoder layer at 12288 tokens. Every variant runs as
a CUDA Graph of back-to-back calls; variants are replayed in interleaved order and the median per-call time is
reported. Variants: ``torch`` (the PyTorch / cuBLAS call of the same product, see README), ``ordinary`` (ops.gemm on
ordinary memory), and on GPUs with two locality domains ``striped`` (operands in a DieStripedPool: plans divide the
work between the dies) and ``striped-no-domains`` (same memory, objects with an all-zero SM table: no domain
preference).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
TRAINING_ROOT = REPO_ROOT / "training"
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from ops.common import locality  # noqa: E402
from ops.gemm import DieAwareGemm, DieAwareGroupedGemm, Nvfp4Tensor, jit  # noqa: E402

BF16 = torch.bfloat16
# (name, T, N_out, K_in) of the dense layers; MXFP8 forward uses (T, N, K) = (T, N_out, K_in)
DENSE = [("qkv", 12288, 33024, 7168), ("out_proj", 12288, 7168, 24576), ("fc1", 12288, 10240, 7168),
         ("fc2", 12288, 7168, 5120), ("index_q", 12288, 2048, 7168), ("index_k", 12288, 128, 7168),
         ("expert_fc1", 6912, 10240, 7168), ("expert_fc2", 7296, 7168, 5120)]
MXFP8 = DENSE[:6]
ROUTED = [8128, 7296, 9152, 6912, 8256, 8448]
# (name, N, K, rows per expert): forward N x K weights; expert dgrad N_out x K_in weights
EXPERTS = [("fc1", 10240, 7168, ROUTED), ("fc2", 7168, 5120, ROUTED)]
OPERATIONS = ("dgrad", "wgrad", "mxfp8_fprop", "nvfp4_expert_fprop", "nvfp4_expert_dgrad")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops", nargs="+", choices=OPERATIONS, default=list(OPERATIONS))
    parser.add_argument("--shapes", nargs="+", help="shape names to run (default: all)")
    parser.add_argument("--calls", type=int, default=10, help="calls per CUDA Graph")
    parser.add_argument("--warmup", type=int, default=3, help="graph replays before timing")
    parser.add_argument("--repeats", type=int, default=15, help="timed replays per variant")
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
    extension = Path(jit.load_extension(device).__file__).name
    toolkit = re.search(r"_cuda(\d+?)(\d)_", extension)
    return {
        "device": torch.cuda.get_device_name(device),
        "driver": _nvidia_smi(device, "--query-gpu=driver_version")[0],
        "cuda_toolkit": f"{toolkit.group(1)}.{toolkit.group(2)}" if toolkit else "unknown",
        "extension": extension,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }


def _graph(call, calls: int) -> torch.cuda.CUDAGraph:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call()  # plans, workspaces and compilation outside the capture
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
    graphs = {}
    for name, call in variants.items():
        try:
            graphs[name] = _graph(call, args.calls)
        except (RuntimeError, TypeError) as error:  # a PyTorch baseline this build does not provide
            print(f"  {name}: unavailable ({str(error).splitlines()[0][:100]})", flush=True)
    for _ in range(args.warmup):
        for graph in graphs.values():
            _replay_us(graph, args.calls)
    samples = {name: [] for name in graphs}
    names = list(graphs)
    for repeat in range(args.repeats):
        order = names if repeat % 2 == 0 else names[::-1]
        for name in order:
            samples[name].append(_replay_us(graphs[name], args.calls))
    del graphs
    return {name: statistics.median(values) for name, values in samples.items()}


def _blocked_scales(scales: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Row-wise block scales [rows, cols] in the 128 x 4 tiled layout of cuBLAS block-scaled GEMMs (flattened)."""
    rb, cb = -(-rows // 128), -(-cols // 4)
    padded = torch.zeros(rb * 128, cb * 4, dtype=torch.uint8, device=scales.device)
    padded[:rows, :cols] = scales[:rows, :cols]
    blocks = padded.view(rb, 128, cb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten().contiguous()


def _rand_bytes(gen, rows, cols, lo, hi, device):
    return torch.randint(lo, hi, (rows, cols), device=device, generator=gen, dtype=torch.int32).to(torch.uint8)


class Setup:
    """Objects and memory of the variants: ordinary memory, die-striped memory, and an all-zero SM table."""

    def __init__(self, device: torch.device):
        self.device = device
        self.striped = locality.domain_count(device) == 2
        self.pool = locality.DieStripedPool(device) if self.striped else None
        zeros = torch.zeros(locality.SM_TABLE_SIZE, dtype=torch.int32, device=device)
        self.gemm, self.gemm_nd = DieAwareGemm(device), DieAwareGemm(device, sm_table=zeros)
        self.grouped, self.grouped_nd = DieAwareGroupedGemm(device), DieAwareGroupedGemm(device, sm_table=zeros)

    def placements(self):
        """(label, memory context, dense object, grouped object) of the ops.gemm variants."""
        yield "ordinary", contextlib.nullcontext(), self.gemm, self.grouped
        if self.striped:
            yield "striped", self.pool, self.gemm, self.grouped
            yield "striped-no-domains", self.pool, self.gemm_nd, self.grouped_nd


def _dense_variants(op, s: Setup, gen, T, n_out, k_in):
    d = s.device
    variants = {}
    for label, memory, g, _ in s.placements():
        with memory:
            W = (torch.randn(n_out, k_in, device=d, generator=gen) * 0.05).to(BF16)
            dY = (torch.randn(T, n_out, device=d, generator=gen) * 0.5).to(BF16)
            if op == "dgrad":
                out = torch.empty(T, k_in, dtype=BF16, device=d)
                variants[label] = (lambda g=g, W=W, dY=dY, out=out: g.dgrad(W, dY, out))
            else:
                x = torch.randn(T, k_in, device=d, generator=gen).to(BF16)
                main = torch.zeros(n_out, k_in, device=d)
                variants[label] = (lambda g=g, x=x, dY=dY, main=main: g.wgrad(x, dY, main))
        if label == "ordinary":
            if op == "dgrad":
                variants = {"torch": (lambda W=W, dY=dY, out=out: torch.matmul(dY, W, out=out)), **variants}
            else:
                variants = {"torch": (lambda x=x, dY=dY, main=main:
                                      torch.addmm(main, dY.t(), x, out_dtype=torch.float32, out=main)), **variants}
    return variants


def _mxfp8_variants(s: Setup, gen, T, N, K):
    d = s.device
    variants = {}
    for label, memory, g, _ in s.placements():
        with memory:
            x, w = _rand_bytes(gen, T, K, 0, 120, d), _rand_bytes(gen, N, K, 0, 120, d)
            xs, ws = _rand_bytes(gen, T, K // 32, 120, 134, d), _rand_bytes(gen, N, K // 32, 120, 134, d)
            out = torch.empty(T, N, dtype=BF16, device=d)
        variants[label] = (lambda g=g, x=x, w=w, xs=xs, ws=ws, out=out: g.mxfp8_fprop(w, ws, x, xs, out))
        if label == "ordinary":
            e8m0 = torch.float8_e8m0fnu
            xb, wb = _blocked_scales(xs, T, K // 32).view(e8m0), _blocked_scales(ws, N, K // 32).view(e8m0)
            x8, w8 = x.view(torch.float8_e4m3fn), w.view(torch.float8_e4m3fn)
            variants = {"torch": (lambda: torch._scaled_mm(x8, w8.t(), xb, wb, out_dtype=BF16)), **variants}
    return variants


def _nvfp4_operands(gen, rows, k, d):
    data = _rand_bytes(gen, rows, k // 2, 0, 256, d)
    scale = _rand_bytes(gen, rows, k // 16, 0x28, 0x48, d)
    return Nvfp4Tensor(data, scale, torch.ones(1, device=d))


def _nvfp4_fprop_variants(s: Setup, gen, N, K, rows):
    d = s.device
    variants = {}
    for label, memory, _, g in s.placements():
        with memory:
            weights = [_nvfp4_operands(gen, N, K, d) for _ in rows]
            inputs = [_nvfp4_operands(gen, m, K, d) for m in rows]
            out = torch.empty(sum(rows), N, dtype=BF16, device=d)
        variants[label] = (lambda g=g, w=weights, x=inputs, out=out: g.nvfp4_expert_fprop(w, x, out))
        if label == "ordinary" and hasattr(torch, "float4_e2m1fn_x2"):
            fp4, e4m3 = torch.float4_e2m1fn_x2, torch.float8_e4m3fn
            per_expert, o = [], 0
            for w, x, m in zip(weights, inputs, rows):
                sa = _blocked_scales(x.scale, m, K // 16).view(e4m3)
                sb = _blocked_scales(w.scale, N, K // 16).view(e4m3)
                per_expert.append((x.data.view(fp4), w.data.view(fp4).t(), sa, sb, out[o : o + m]))
                o += m

            def baseline(per_expert=per_expert):
                for a, b, sa, sb, dst in per_expert:
                    torch._scaled_mm(a, b, sa, sb, out_dtype=BF16, out=dst)

            variants = {"torch": baseline, **variants}
    return variants


def _nvfp4_dgrad_variants(s: Setup, gen, n_out, k_in, rows):
    d = s.device
    variants = {}
    for label, memory, _, g in s.placements():
        with memory:
            weights = [_nvfp4_operands(gen, n_out, k_in, d) for _ in rows]
            dy = (torch.randn(sum(rows), n_out, device=d, generator=gen) * 0.3).to(BF16)
            grad_input = torch.empty(sum(rows), k_in, dtype=BF16, device=d)
            workspace = torch.empty(min(16, len(rows)) * n_out * k_in, dtype=BF16, device=d)
        variants[label] = (lambda g=g, w=weights, dy=dy, gi=grad_input, ws=workspace:
                           g.nvfp4_expert_dgrad(w, dy, gi, rows, ws))
        if label == "ordinary":
            dequantized = [torch.randn(n_out, k_in, device=d, generator=gen).to(BF16) for _ in rows]
            slices, o = [], 0
            for m in rows:
                slices.append((dy[o : o + m], grad_input[o : o + m]))
                o += m

            def baseline(dequantized=dequantized, slices=slices):
                for wq, (a, dst) in zip(dequantized, slices):
                    torch.matmul(a, wq, out=dst)

            variants = {"torch": baseline, **variants}
    return variants


def main() -> int:
    args = _parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    setup = Setup(device)
    _check_exclusive(device)
    versions = _versions(device)
    print(" ".join(f"{key}={value}" for key, value in versions.items()), flush=True)
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    results = []

    def run(op, name, shape, variants):
        times = _interleaved(variants, args)
        base = times.get("torch")
        for variant, us in times.items():
            ratio = base / us if base else float("nan")
            results.append({"op": op, "shape": name, "dims": shape, "variant": variant, "us": us,
                            "torch_over_variant": ratio})
            print(f"{op:20s} {name:11s} {variant:20s} {us:10.2f} us  torch/variant {ratio:6.3f}", flush=True)

    wanted = (lambda name: args.shapes is None or name in args.shapes)
    for op in args.ops:
        if op in ("dgrad", "wgrad"):
            for name, T, n_out, k_in in DENSE:
                if wanted(name):
                    run(op, name, [T, n_out, k_in], _dense_variants(op, setup, gen, T, n_out, k_in))
        elif op == "mxfp8_fprop":
            for name, T, N, K in MXFP8:
                if wanted(name):
                    run(op, name, [T, N, K], _mxfp8_variants(setup, gen, T, N, K))
        else:
            for name, N, K, rows in EXPERTS:
                if wanted(name):
                    make = _nvfp4_fprop_variants if op == "nvfp4_expert_fprop" else _nvfp4_dgrad_variants
                    run(op, name, [N, K, rows], make(setup, gen, N, K, rows))
        torch.cuda.empty_cache()
    if args.output is not None:
        meta = {**versions, "capability": list(torch.cuda.get_device_capability(device)),
                "domain_count": locality.domain_count(device), "calls": args.calls, "repeats": args.repeats}
        args.output.write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
