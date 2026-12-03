# Die-aware GEMM benchmark

[简体中文](README.zh-CN.md)

`benchmark.py` times the five `ops.gemm` operations on one GPU against the PyTorch / cuBLAS call of the same product,
on the shapes of one decoder layer at 12288 tokens:

| Operation | PyTorch variant (`torch`) |
|---|---|
| `dgrad` | `torch.matmul(dY, W, out=dX)` (BF16) |
| `wgrad` | `torch.addmm(main_grad, dY.t(), x, out_dtype=torch.float32, out=main_grad)` |
| `mxfp8_fprop` | `torch._scaled_mm` with E8M0 block scales, scales pre-arranged in the cuBLAS layout outside the timing |
| `nvfp4_expert_fprop` | one `torch._scaled_mm` per expert with E4M3 block scales (pre-arranged, no output scale) |
| `nvfp4_expert_dgrad` | one BF16 `torch.matmul` per expert on weights that are already dequantized (the dequantization is not timed) |

The `ops.gemm` variants are `ordinary` (operands in ordinary memory) and, on GPUs with two locality domains,
`striped` (operands in a `DieStripedPool`: the plans divide the work between the dies) and `striped-no-domains`
(the same memory through objects with an all-zero SM-to-domain table). A PyTorch variant that the installed build
does not provide is skipped.

## Usage

```bash
python benchmarks/training/ops/gemm/benchmark.py
python benchmarks/training/ops/gemm/benchmark.py --ops dgrad wgrad --shapes fc1 fc2
python benchmarks/training/ops/gemm/benchmark.py --output gemm.json
```

## Timing

Each variant runs once on a side stream (plans, workspaces and compilation happen there) and is then captured in a
CUDA Graph of `--calls` back-to-back calls (default 10). After `--warmup` replays of every graph (default 3), the
graphs are replayed `--repeats` times (default 15) in alternating order, and the median per-call time from CUDA
events is reported with the ratio of the PyTorch time to the variant's time. Input generation and compilation are
outside the timed region. The benchmark stops unless its own process is the only compute process on the GPU, and
prints (and writes with `--output`) the device, driver, CUDA Toolkit of the extension, torch and torch CUDA versions.
