# Die 感知 GEMM benchmark

[English](README.md)

`benchmark.py` 在单张 GPU 上测量 `ops.gemm` 五个运算的耗时，并与同一乘积的 PyTorch / cuBLAS 调用对比，形状取
12288 个 token 时一个 decoder 层的形状：

| 运算 | PyTorch 变体（`torch`） |
|---|---|
| `dgrad` | `torch.matmul(dY, W, out=dX)`（BF16） |
| `wgrad` | `torch.addmm(main_grad, dY.t(), x, out_dtype=torch.float32, out=main_grad)` |
| `mxfp8_fprop` | 使用 E8M0 块 scale 的 `torch._scaled_mm`，scale 在计时之外预先排成 cuBLAS 布局 |
| `nvfp4_expert_fprop` | 每个专家一次使用 E4M3 块 scale 的 `torch._scaled_mm`（scale 预先排好，无输出 scale） |
| `nvfp4_expert_dgrad` | 每个专家一次 BF16 `torch.matmul`，权重已预先反量化（反量化不计时） |

`ops.gemm` 的变体为 `ordinary`（操作数在普通内存中），以及在有两个 locality domain 的 GPU 上的 `striped`（操作数
在 `DieStripedPool` 中：计划把工作分给两个 die）和 `striped-no-domains`（同样的内存，经全零 SM 到 domain 映射表的
对象调用）。当前 PyTorch 版本不提供的 PyTorch 变体会被跳过。

## 用法

```bash
python benchmarks/training/ops/gemm/benchmark.py
python benchmarks/training/ops/gemm/benchmark.py --ops dgrad wgrad --shapes fc1 fc2
python benchmarks/training/ops/gemm/benchmark.py --output gemm.json
```

## 计时

每个变体先在一条辅助流上运行一次（计划、workspace 与编译都在这一步完成），再捕获为包含 `--calls` 次连续调用
（默认 10）的 CUDA Graph。每个 graph 先重放 `--warmup` 次（默认 3），然后按交替顺序重放 `--repeats` 次（默认
15），报告 CUDA event 计时的单次调用中位数，以及 PyTorch 耗时与该变体耗时之比。输入生成与编译不计入计时。
GPU 上除本进程外还有其他计算进程时 benchmark 直接退出；它会打印（使用 `--output` 时也写入）设备、驱动、扩展所用的
CUDA Toolkit、torch 与 torch CUDA 版本。
