# RMSNorm benchmark

[English](README.md)

`benchmark.py` 在单张 GPU 上测量 `ops.rmsnorm` 前向与反向的耗时，并与 PyTorch 对比（前向用
`torch.nn.functional.rms_norm`，反向用 FP32 的 PyTorch 运算）。GPU 有两个 locality domain 时，还会测量 die 条带
输入在默认 SM 到 domain 映射表下（`striped`）和全零映射表下（`striped-no-domains`，内存相同但不做 domain 优先）
的耗时。

## 用法

```bash
python benchmarks/training/ops/rmsnorm/benchmark.py
python benchmarks/training/ops/rmsnorm/benchmark.py --hidden 5000 --rows 1 64 4096 --plain-gamma
python benchmarks/training/ops/rmsnorm/benchmark.py --output rmsnorm.json
```

默认值：hidden size 7168，行数 1、777、3000 和 12288，zero-centered gamma，`eps = 1e-6`。

## 计时

每个变体先调用一次预热，再捕获为包含 `--calls` 次连续调用（默认 20）的 CUDA Graph。每个 graph 先重放
`--warmup` 次，然后按交替顺序重放 `--repeats` 次（默认 30），报告 CUDA event 计时的单次调用中位数，以及该运算
必须搬运的字节数除以该耗时。输入生成与 kernel 编译不计入计时。GPU 上有其他计算进程时
脚本会终止；打印和 JSON 输出记录 driver、CuTe DSL（及其 CUDA 版本）和 PyTorch 的版本。
