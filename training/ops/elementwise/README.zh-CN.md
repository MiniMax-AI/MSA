# Die 本地逐元素算子

[English](README.md)

## 功能

`ops.elementwise` 为 SM100（B200）和 SM103（B300）GPU 提供三个访存受限的算子：

- `widening_cast`：精确的加宽转换 `float8_e4m3fn -> bfloat16` 与 `bfloat16 -> float32`；
- `residual_add`：两个或三个 BF16 tensor 求和，舍入方式与 PyTorch 相同；
- `nvfp4_dequant_rows`：按行把 NVFP4 解码为 BF16，可选逐行 FP32 再缩放。

输出位于 die 条带内存（`ops.common.locality.DieStripedPool`）且 GPU 有两个 locality domain 时，输出的每一部分都由
持有它的 die 上的 SM 写入；其他输出运行同一组 kernel，只是不做本地化。

## 公开接口

```python
import torch

from ops.elementwise import DieQueueWorkspace, nvfp4_dequant_rows, residual_add, widening_cast

device = torch.device("cuda", torch.cuda.current_device())
workspace = DieQueueWorkspace(device)

payload = torch.randn(4096, 7168, device=device).to(torch.float8_e4m3fn)
x = widening_cast(payload, torch.bfloat16, workspace=workspace)
h = residual_add(x, x, x, workspace=workspace)

rows, hidden = 4096, 7168
data = torch.randint(0, 256, (rows, hidden // 2), dtype=torch.uint8, device=device)
scales = torch.full((rows, hidden // 16), 1.0, device=device).to(torch.float8_e4m3fn)
amax = torch.ones(1, device=device)
row_scale = torch.rand(rows, device=device)
decoded = nvfp4_dequant_rows(data, scales, amax, row_scale=row_scale, workspace=workspace)
```

| 名称 | 契约 |
|---|---|
| `widening_cast(x, dtype, *, out=None, workspace) -> Tensor` | `float8_e4m3fn -> bfloat16` 与 `bfloat16 -> float32` 的 `x.to(dtype)`；可微（梯度为 `grad.to(x.dtype)`）。 |
| `residual_add(a, b, c=None, *, out=None, workspace) -> Tensor` | `a + b` 或 `(a + b) + c`；可微（梯度原样传给每个操作数）。 |
| `nvfp4_dequant_rows(data, scales, amax, *, e4m3_max=448, row_scale=None, out=None, workspace) -> Tensor` | 由按行 NVFP4 得到 BF16 `[rows, H]`。 |
| `DieQueueWorkspace(device=None, *, sm_table=None)` | 调用方持有的 workspace，对应一个设备（与 `ops.common.die_queue.DieQueueWorkspace` 为同一对象）。 |

`out` 用于接收结果而不新建 tensor，例如供 CUDA Graph 重放写入的 die 条带缓冲区；带 `out` 的调用不可微。
`sm_table` 可替换 SM 到 domain 的映射表（默认 `ops.common.locality.sm_domain_table`）；传入形状 `(256,)` 的全零
int32 tensor 时，kernel 不做 domain 优先。

## 数据契约

- 所有 tensor 与 workspace 在同一设备。输入与 `out` 连续；`x`、`a`、`b`、`c`、`data` 与 `out` 的存储 16 字节对齐。
- `widening_cast`：`x` 的元素数为 16 的倍数；结果与 `x` 同形，与 `x.to(dtype)` 逐位一致（两种转换都是精确的；
  NaN 仍为 NaN）。
- `residual_add`：`a`、`b`（及 `c`）为同形 BF16 tensor，元素数为 16 的倍数。每次加法用 FP32 计算并一次舍入到
  BF16（就近舍入、偶数优先），因此结果与 PyTorch 计算的 `a + b` 或 `(a + b) + c` 逐位一致。
- `nvfp4_dequant_rows`：
  - `data`：uint8 `[rows, H / 2]`，每字节两个 E2M1 码，低半字节为偶数号元素；`H` 为小于 `2**30` 的 16 的倍数。
  - `scales`：uint8 或 float8_e4m3fn `[>= rows, H / 16]`，连续：每行每 16 个相邻元素一个 E4M3 scale，行主序
    （不做 swizzle）；超出 `rows` 的行被忽略。
  - `amax`：只含一个元素的 FP32 tensor（全局 amax）；`e4m3_max`：448 或 256，即量化时使用的 E4M3 最大值。
  - `row_scale`：可选 FP32 `[rows]`。
  - 元素 `(r, k)` 为 `bf16(e2m1 * ((fp32(scale[r, k // 16]) * amax) * factor))`，其中
    `factor = fp32(1 / (6 * e4m3_max))` 在 host 上计算；给出 `row_scale` 时再计算
    `bf16(fp32(value) * row_scale[r])`。NaN scale 使其对应的 16 个元素为 NaN。
- 放置：输出切成 64 KiB 的块，在 die 条带输出中每块位于一个条带内；每个 SM 先处理本 domain 的块，再协助处理
  另一个 domain 的块。放置不改变任何数值。
- 未给出 `out` 时，结果为当前 allocator 新分配的 tensor（处于激活的 `DieStripedPool` 内时为 die 条带内存）。
- 非法参数抛出 `TypeError` 或 `ValueError`；梯度模式开启时 `out` 与需要梯度的输入同时出现会抛出 `RuntimeError`；
  其他 GPU 架构抛出 `RuntimeError`。

## 运行约束

- SM100 或 SM103 GPU，`nvidia-cutlass-dsl[cu13]>=4.8.1`，带 CUDA 的 PyTorch。本地化另需设备有两个 locality
  domain（见 `ops.common`）。
- kernel 在首次使用时由 CuTe DSL 编译，每个进程对每种 GPU 架构和变体（转换的 dtype 组合、两个或三个操作数、
  是否带 `row_scale`）编译一次，所有尺寸复用同一产物。在 CUDA Graph 中捕获某个变体前，先运行一次该变体。
- workspace 持有按 domain 划分的块队列计数器和 SM 到 domain 映射表。kernel 返回前会把计数器复位，所以同一
  workspace 可在一个 stream 上以及 CUDA Graph 中反复使用，无需重新初始化。可能在不同 stream 上并发的调用需要
  不同的 workspace。workspace 须在 CUDA Graph 捕获之外创建。
- CUDA Graph 捕获期间，算子自行分配的结果来自该 graph 的内存池，不带放置信息；要在捕获的 graph 中保持本地化，
  请传入 die 条带内存的 `out` 缓冲区。

## 验证命令

```bash
python -m pytest tests/training/ops/elementwise tests/training/ops/common/test_die_queue.py --ops-require-domains
python benchmarks/training/ops/elementwise/benchmark.py
```

GPU 没有两个 locality domain 时去掉 `--ops-require-domains`，放置相关的检查会被跳过。
