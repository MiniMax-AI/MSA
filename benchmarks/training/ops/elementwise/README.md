# Elementwise operator benchmark

[简体中文](README.zh-CN.md)

`benchmark.py` times the `ops.elementwise` operators on one GPU against the PyTorch expressions they replace
(`Tensor.to`, `a + b [+ c]`, and a table-lookup NVFP4 decode). On GPUs with two locality domains it also times
die-striped operands and outputs with the default SM-to-domain table (`striped`) and with an all-zero table
(`striped-no-domains`, the same memory without domain preference).

## Usage

```bash
python benchmarks/training/ops/elementwise/benchmark.py
python benchmarks/training/ops/elementwise/benchmark.py --operators add3 nvfp4-row-scale --rows 777 12288
python benchmarks/training/ops/elementwise/benchmark.py --output elementwise.json
```

Operators: `cast-e4m3` (float8_e4m3fn to BF16), `cast-bf16` (BF16 to FP32), `add2`, `add3`, `nvfp4`,
`nvfp4-row-scale`. Defaults: all operators, rows 3, 777, 2900 and 12288, hidden size 7168.

## Timing

Each variant is captured in a CUDA Graph of `--calls` back-to-back calls (default 20) after one warm-up call; the
`ops.elementwise` variants write into preallocated outputs. After `--warmup` replays of every graph, the graphs are
replayed `--repeats` times (default 30) in alternating order and the median per-call time from CUDA events is
reported, together with the bytes the operation must move divided by that time. Input generation and kernel
compilation are outside the timed region. The script stops when another compute process runs on the GPU, and its
printed and JSON output record the driver, CuTe DSL (with its CUDA version) and PyTorch versions.
