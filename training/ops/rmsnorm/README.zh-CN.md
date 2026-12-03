# Die 本地 RMSNorm

[English](README.md)

## 功能

`ops.rmsnorm` 在 SM100（B200）和 SM103（B300）GPU 上对 BF16 激活的最后一维做 RMSNorm 前向与反向。输入位于
die 条带内存（`ops.common.locality.DieStripedPool`）且 GPU 有两个 locality domain 时，每一行由持有该行的 die 上的
SM 处理；其他输入运行同一组 kernel，只是不做本地化。

前向逐条复现 Transformer Engine 通用 RMSNorm 前向 kernel（每行 128 线程、16 字节向量）的运算，因此在
Transformer Engine 选用该 kernel 的配置下（例如 hidden size 7168），`z` 与 `rstd` 和它逐位一致。

## 公开接口

```python
import torch

from ops.rmsnorm import RMSNorm, RMSNormWorkspace, rmsnorm, rmsnorm_bwd, rmsnorm_fwd

device = torch.device("cuda", torch.cuda.current_device())
x = torch.randn(4096, 7168, device=device).to(torch.bfloat16).requires_grad_()

norm = RMSNorm(7168, eps=1e-6, zero_centered_gamma=True, device=device)
y = norm(x)                                   # 对 x 和 norm.weight 可微

workspace = RMSNormWorkspace(7168, device)
weight = norm.weight.detach()
z, rstd = rmsnorm_fwd(x.detach(), weight, 1e-6, True, workspace=workspace)
dx, dgamma = rmsnorm_bwd(torch.ones_like(z), x.detach(), rstd, weight, True, workspace=workspace)
```

| 名称 | 契约 |
|---|---|
| `rmsnorm_fwd(x, weight, eps, zero_centered_gamma=False, *, workspace) -> (z, rstd)` | 前向。`z` 与 `x` 同形；`rstd`（FP32）形状为 `x.shape[:-1]`。 |
| `rmsnorm_bwd(dz, x, rstd, weight, zero_centered_gamma=False, *, workspace, deterministic=False) -> (dx, dgamma)` | 反向。`dx` 与 `x` 同形；`dgamma` 为 BF16 `[H]`。 |
| `rmsnorm(x, weight, eps=1e-5, zero_centered_gamma=False, *, workspace, deterministic=False) -> z` | 可微前向（`torch.autograd.Function`）：`x` 与 `weight` 的梯度由 `rmsnorm_bwd` 计算。 |
| `RMSNorm(hidden_size, eps=1e-5, zero_centered_gamma=False, *, device=None, deterministic=False)` | `torch.nn.Module`，含形状 `[hidden_size]` 的 BF16 `weight`（初值为 1，`zero_centered_gamma` 时为 0）和自有 workspace（`module.workspace`）。 |
| `RMSNormWorkspace(hidden_size, device=None, *, sm_table=None)` | 调用方持有的 workspace，对应一个 hidden size 和一个设备。 |
| `MAX_HIDDEN_SIZE` | 支持的最大 hidden size，8192。 |

`sm_table` 可替换 SM 到 domain 的映射表（默认 `ops.common.locality.sm_domain_table`）；传入形状 `(256,)` 的全零
int32 tensor 时，kernel 不做 domain 优先。

## 数据契约

- `x`、`dz` 与输出 `z`、`dx`：BF16，最后一维为 `H`，前置维度任意（展平为行），连续，存储 16 字节对齐。
  `weight`：BF16 `[H]`，连续，16 字节对齐。`rstd`：FP32，连续，形状 `x.shape[:-1]`。所有 tensor 与 workspace
  在同一设备。
- `H` 为 8 的倍数，取值 8 到 8192，且等于 workspace 的 `hidden_size`。
- 前向（逐行）：`rstd = 1 / sqrt(sum(x**2) / H + eps)`，`z = bf16(g * (rstd * x))`，`g = weight` 或
  `g = weight + 1`（`zero_centered_gamma`）。平方和用 FP32：128 个线程中的第 `t` 个按顺序用 FMA 链累加列
  `t * 8 + 1024 * i + j`（`j < 8`），warp 内为 shuffle-down 归约树，四个 warp 的和按 warp 顺序相加；`eps` 与
  `1 / H` 舍入到 FP32，`rsqrt` 用硬件近似指令。平方在 FP32 中溢出的输入得到 `rstd = 0`。
- `eps` 可以为 0。若某行的 `sum(x**2) / H + eps` 在 FP32 中为 subnormal，该值保留（不清零），`rstd` 仍为有限值；
  `eps = 0` 时全零行得到 `rstd = inf`，`z` 与 `dx` 为 NaN。
- 反向（逐行，FP32）：`y = rstd * x`，`dy = g * dz`，`dx = bf16(rstd * (dy - mean(dy * y) * y))`，其中
  `dy - mean * y` 为一次 FMA：前 1024 列为 `fma(-mean, y, dy)`（`dy` 先舍入），其余列为
  `fma(g, dz, -(mean * y))`（`mean * y` 先舍入）。`dy * y` 的求和顺序固定：256 个线程中的第 `t` 个对列 `4 * t + 1024 * i + j`
  （`j < 4`）按 slab `i` 顺序各用一条 FMA 链累加，再按顺序相加这四列的和；warp 内为 XOR shuffle 蝶形归约
  （偏移 16、8、4、2、1），八个 warp 的和按同样的蝶形归约（偏移 4、2、1）合并。`dgamma = bf16(各行 dz * y 之和)`，
  每个 CTA 用 FP32 累加，各 CTA 的部分和再用 FP32 相加，最后一次舍入到 BF16。
- `z`、`rstd`、`dx` 逐行计算，不受放置位置和调度影响。`deterministic=False`（默认）时，每个 CTA 累加哪些行进入 `dgamma`
  部分和取决于调度，因此多次运行的 `dgamma` 末位可能不同。`deterministic=True` 时，每个 domain 的行 ticket 划分为固定的
  等步长逻辑 worker 集合并写入固定部分和槽位，再按固定顺序归约，在同一放置方式下跨运行与跨 SM 调度 `dgamma` 逐位一致，
  且不增加额外 workspace 显存。
- 放置：按 `x` 与输出中第一个位于 die 条带段内的 tensor 给行分配 domain，一行属于其首字节所在的 domain。
  每个 SM 先处理本 domain 的行，再协助处理另一个 domain 的行。
- 输出为当前 allocator 新分配的 tensor（处于激活的 `DieStripedPool` 内时为 die 条带内存）。
- `rmsnorm` 与 `RMSNorm` 在反向前把非连续或未对齐的输入梯度复制为稠密行；函数式 `rmsnorm_bwd` 只接受稠密行。
- 非法参数抛出 `TypeError` 或 `ValueError`；其他 GPU 架构抛出 `RuntimeError`。

## 运行约束

- SM100 或 SM103 GPU，`nvidia-cutlass-dsl[cu13]>=4.8.1`，带 CUDA 的 PyTorch。本地化另需设备有两个 locality
  domain（见 `ops.common`）。
- kernel 在首次使用时由 CuTe DSL 编译，每个进程对每种 GPU 架构、hidden size、gamma 模式和反向确定性模式编译一次，所有行数
  复用同一产物。在 CUDA Graph 中捕获某个配置前，先运行一次该配置。
- workspace 持有按 domain 划分的行队列计数器、SM 到 domain 映射表和 FP32 `dgamma` 部分和（每个反向 CTA
  `4 * H` 字节，每个 SM 三个 CTA）。kernel 返回前会把计数器复位，所以同一 workspace 可在一个 stream 上以及
  CUDA Graph 中反复使用，无需重新初始化。可能在不同 stream 上并发的调用需要不同的 workspace。workspace 须在
  CUDA Graph 捕获之外创建，其显存随 workspace 释放。
- `RMSNorm` 在 weight 所在的 CUDA 设备上创建 workspace（构造时创建；模块换设备后在第一次前向时重建）。

## 验证命令

```bash
python -m pytest tests/training/ops/rmsnorm tests/training/ops/common/test_die_queue.py --ops-require-domains
python benchmarks/training/ops/rmsnorm/benchmark.py
```

GPU 没有两个 locality domain 时去掉 `--ops-require-domains`，放置相关的检查会被跳过。
