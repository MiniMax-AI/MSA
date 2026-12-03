# RMSNorm benchmark

[简体中文](README.zh-CN.md)

`benchmark.py` times `ops.rmsnorm` forward and backward on one GPU against PyTorch
(`torch.nn.functional.rms_norm` for the forward, FP32 PyTorch operations for the backward). On GPUs with two locality
domains it also times die-striped inputs with the default SM-to-domain table (`striped`) and with an all-zero table
(`striped-no-domains`, the same memory without domain preference).

## Usage

```bash
python benchmarks/training/ops/rmsnorm/benchmark.py
python benchmarks/training/ops/rmsnorm/benchmark.py --hidden 5000 --rows 1 64 4096 --plain-gamma
python benchmarks/training/ops/rmsnorm/benchmark.py --output rmsnorm.json
```

Defaults: hidden size 7168, rows 1, 777, 3000 and 12288, zero-centered gamma, `eps = 1e-6`.

## Timing

Each variant is captured in a CUDA Graph of `--calls` back-to-back calls (default 20) after one warm-up call. After
`--warmup` replays of every graph, the graphs are replayed `--repeats` times (default 30) in alternating order and
the median per-call time from CUDA events is reported, together with the bytes the operation must move divided by
that time. Input generation and kernel compilation are outside the timed region. The script stops when another compute
process runs on the GPU, and its printed and JSON output record the driver, CuTe DSL (with its CUDA version) and
PyTorch versions.
