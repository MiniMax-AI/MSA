# 逐元素算子 benchmark

[English](README.md)

`benchmark.py` 在单张 GPU 上测量 `ops.elementwise` 各算子的耗时，并与它们所替代的 PyTorch 表达式对比
（`Tensor.to`、`a + b [+ c]` 以及查表实现的 NVFP4 解码）。GPU 有两个 locality domain 时，还会测量 die 条带操作数
与输出在默认 SM 到 domain 映射表下（`striped`）和全零映射表下（`striped-no-domains`，内存相同但不做 domain 优先）
的耗时。

## 用法

```bash
python benchmarks/training/ops/elementwise/benchmark.py
python benchmarks/training/ops/elementwise/benchmark.py --operators add3 nvfp4-row-scale --rows 777 12288
python benchmarks/training/ops/elementwise/benchmark.py --output elementwise.json
```

算子：`cast-e4m3`（float8_e4m3fn 转 BF16）、`cast-bf16`（BF16 转 FP32）、`add2`、`add3`、`nvfp4`、
`nvfp4-row-scale`。默认值：全部算子，行数 3、777、2900 和 12288，hidden size 7168。

## 计时

每个变体先调用一次预热，再捕获为包含 `--calls` 次连续调用（默认 20）的 CUDA Graph；`ops.elementwise` 变体写入
预先分配的输出。每个 graph 先重放 `--warmup` 次，然后按交替顺序重放 `--repeats` 次（默认 30），报告 CUDA event
计时的单次调用中位数，以及该运算必须搬运的字节数除以该耗时。输入生成与 kernel 编译不计入计时。GPU 上有其他
计算进程时脚本会终止；打印和 JSON 输出记录 driver、CuTe DSL（及其 CUDA 版本）和 PyTorch 的版本。
