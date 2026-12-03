# Die 感知 GEMM

[English](README.md)

## 功能

`ops.gemm` 在 SM100（B200）和 SM103（B300）GPU 上提供 decoder 层训练步中的 GEMM，kernel 用 CUDA C++ 编写，经
`ops.common.jit` 构建：

| 运算 | 乘积 |
|---|---|
| `DieAwareGemm.dgrad` | BF16 `dX = dY @ W` |
| `DieAwareGemm.wgrad` | `main_grad += dY^T @ x`（BF16 输入，FP32 `main_grad`） |
| `DieAwareGemm.wgrad_many` | 跨单条或多条流批量执行 `main_grads[e] += dY_e^T @ x_e` |
| `DieAwareGemm.mxfp8_fprop` | MXFP8 前向 `out = x @ W^T`（Transformer Engine 的 TN 布局，BF16 输出） |
| `DieAwareGroupedGemm.nvfp4_expert_fprop` | 最多 16 个路由专家的 NVFP4 前向，一次 launch 完成 |
| `DieAwareGroupedGemm.nvfp4_expert_dgrad` | NVFP4 权重路由专家的 dgrad |

在有两个 locality domain（die）的 GPU 上，把操作数分配在 die 条带内存（`ops.common.locality.DieStripedPool`）中，
每个 die 就会计算自己持有的行：

- `dgrad`、`mxfp8_fprop`：token 行（`grad_output` 或 `out`，`input` 或 `out`）决定哪个 die 计算哪些输出行。
- `wgrad`、`wgrad_many`：`wgrad_ownership="ksplit"`（默认）按 `grad_output` 或 `input` 的 token 行分配各 die 累加的
  token。`"mowner"` 计划为每个 256 行输出块分配一个 die。双 die 上的非确定性 wgrad 按 `main_grad` 在各条带中的有效
  字节分配输出块，跳过行间 padding。沿 K 切分尾部时，同一元素可能收到多次 FP32 reduce-add。
  `"auto"` 综合输入输出大小和放置方式选择策略。两个 die 的显式 M tile 列表共享 4064 项容量，输出超过 4064 个
  M tile 时选用 `"ksplit"`。
- `nvfp4_expert_fprop`：专家权重位于 die 条带内存时，每个输出块都在持有其权重行的 die 上计算；否则由输入或输出的
  token 行决定。
- `nvfp4_expert_dgrad`：权重被精确反量化到调用方提供的 BF16 `workspace`。workspace 位于 die 条带内存时，每个 die
  反量化、写入并读取每个权重中属于自己的一半（按 die 切分）；否则由 `grad_output` 或 `grad_input` 的 token 行决定。

操作数不在 die 条带内存中、或 GPU 没有两个 locality domain 时，满足同样的契约，只是不做 domain 优先（FP32 求和顺序随放置
方式变化，末位可能不同）。

## 公开接口

```python
import torch

from ops.common import locality
from ops.gemm import DieAwareGemm, DieAwareGroupedGemm, Nvfp4Tensor

device = torch.device("cuda", torch.cuda.current_device())
gemm = DieAwareGemm(device)
with locality.DieStripedPool(device):          # 可选：die 本地放置
    dy = torch.randn(12288, 7168, device=device).to(torch.bfloat16)
    x = torch.randn(12288, 5120, device=device).to(torch.bfloat16)
w = torch.randn(7168, 5120, device=device).to(torch.bfloat16)
dx = gemm.dgrad(w, dy, torch.empty(12288, 5120, dtype=torch.bfloat16, device=device))
main_grad = torch.zeros(7168, 5120, device=device)
gemm.wgrad(x, dy, main_grad)                   # main_grad += dy^T @ x
```

| 名称 | 契约 |
|---|---|
| `DieAwareGemm(device=None, *, plan_cache_size=1024, sm_table=None, wgrad_ownership="ksplit", deterministic=False)` | 一个 CUDA 设备上的稠密 GEMM（`wgrad_ownership`：`"ksplit"`、`"mowner"` 或 `"auto"`；`deterministic=True` 时 `dgrad` / `wgrad` / `wgrad_many` 与放置偏移无关且逐位确定）。 |
| `DieAwareGemm.dgrad(weight, grad_output, out) -> out` | `out[T, K_in] = grad_output[T, N_out] @ weight[N_out, K_in]`。 |
| `DieAwareGemm.wgrad(input, grad_output, main_grad, *, accumulate=True) -> main_grad` | `main_grad[N_out, K_in] += grad_output^T @ input`（`accumulate=False` 时为 `=`）。 |
| `DieAwareGemm.wgrad_many(inputs, grad_outputs, main_grads, *, accumulate=True, streams=None, workspaces=None) -> main_grads` | 在一次 C++ 调用中完成多组 `main_grads[e] (+)= grad_outputs[e]^T @ inputs[e]` 的规划与发射。 |
| `DieAwareGemm.mxfp8_fprop(weight, weight_scale, input, input_scale, out) -> out` | `out[T, N] = dequant(input)[T, K] @ dequant(weight)[N, K]^T`。 |
| `DieAwareGroupedGemm(device=None, *, plan_cache_size=1024, sm_table=None, deterministic=False)` | 一个 CUDA 设备上路由专家的分组 GEMM（`deterministic=True` 时 `nvfp4_expert_dgrad` 与放置偏移无关且逐位确定）。 |
| `DieAwareGroupedGemm.nvfp4_expert_fprop(weights, inputs, out) -> out` | `out` 中专家 e 的行 = `alpha_e * dequant(inputs[e]) @ dequant(weights[e])^T`。 |
| `DieAwareGroupedGemm.nvfp4_expert_dgrad(weights, grad_output, grad_input, m_splits, workspace) -> grad_input` | `grad_input` 中专家 e 的行 = `grad_output_e @ dequant(weights[e])`。 |
| `Nvfp4Tensor(data, scale, amax, e4m3_max=448)` | 矩阵的按行 NVFP4 存储，与 Transformer Engine 的保存方式一致。 |

`sm_table` 可替换 SM 到 domain 的映射表（默认 `ops.common.locality.sm_domain_table`）：形状 `(256,)`、取值 0 / 1
的 int32 CUDA tensor。全零映射表下每次调用都不做 domain 优先。

## 数据契约

- 所有 tensor 都是对象所属设备上的 CUDA tensor，且当前 CUDA 设备必须是该设备。二维操作数的行连续；输出原地写入，
  不得与输入重叠，并作为返回值返回。
- `dgrad`：BF16 `weight [N_out, K_in]`、`grad_output [T, N_out]`、`out [T, K_in]`；行 16 字节对齐，`N_out >= 1`，
  `K_in` 为 8 的正整数倍，`T >= 0`（`T = 0` 时不发起 launch）。乘积以 FP32 累加，每个输出元素只舍入一次到 BF16。
  FP32 加法的顺序由计划（形状、放置、设备）确定；同一调用每次结果逐位相同。
- `wgrad`：BF16 `input [T, K_in]` 与 `grad_output [T, N_out]`，FP32 `main_grad [N_out, K_in]`；对齐与范围同
  `dgrad`。`deterministic=False`（默认）时，部分和由 GPU 的 reduce-add 以 FP32 加到 `main_grad`，加法顺序不固定，因此
  多次运行的结果末位可能不同。`deterministic=True` 时关闭尾块 K 切分，并在双 die `"ksplit"` 下先于 scratch 中按固定
  die 顺序合并两份部分和，再对每个元素做一次 FP32 reduce-add，使同一调用每次结果逐位相同（含 `accumulate=True` 与
  `False`）。`accumulate=False` 时先在流上把 `main_grad` 清零（`T = 0` 时也如此）。
- `wgrad_many`：等长序列 `inputs`、`grad_outputs` 与 `main_grads`，每项契约同 `wgrad`（空序列直接返回 `main_grads`）。
  `streams` 可选指定每项所属 `torch.cuda.Stream`（默认为当前流）；跨多条 CUDA 流发射时，`workspaces` 必须为每项提供互不并发
  复用的 16 个 int32 计数器缓冲。所有项在发起第一次 launch 之前完成校验。
- `mxfp8_fprop`：E4M3 数据 `input [T, K]` 与 `weight [N, K]`（`torch.uint8` 或 `torch.float8_e4m3fn`，每行恰为 `K`
  字节，16 字节对齐）；每行每 32 个元素一个 E8M0 scale，紧凑行主序 `[>= rows, >= K / 32]`（`torch.uint8` 或
  `torch.float8_e8m0fnu`，即 Transformer Engine 未做 GEMM swizzle 的按行 `scale_inv`）；BF16 `out [T, N]`；`K` 为
  128 的正整数倍，`N` 为 8 的正整数倍。乘积沿 K 按升序以 FP32 累加，只舍入一次到 BF16。
- `nvfp4_expert_fprop`：1 到 16 个专家，共享 `N` 与 `K`；`weights[e]` 为 `[N, K]`，`inputs[e]` 为 `[m_e, K]`
  （`m_e` 可为 0），各带一个 FP32 amax 值，`e4m3_max = 448`；数据行与 scale 行 16 字节对齐；`K` 为 256 的正整数倍，
  `N` 为 8 的正整数倍；BF16 `out [sum m_e, N]`，各专家的行依次相接。
  `alpha_e = fl(fl(amax_w * amax_x) * fl(1 / (6 * 6 * 448 * 448)))`；乘积沿 K 按升序以 FP32 累加，`alpha_e * acc`
  只舍入一次到 BF16。紧凑 scale 在 launch 内转换为 GEMM 布局。
- `nvfp4_expert_dgrad`：`weights[e]` 为 `[N_out, K_in]` 的 NVFP4，amax 为一个值或每行一个值，`e4m3_max` 为 448 或
  256；`grad_output` 为一个 BF16 tensor `[T, N_out]`，或每个专家一个 `[m_splits[e], N_out]` tensor；BF16
  `grad_input [T, K_in]`，各专家的行依次相接；`N_out` 为 8 的正整数倍，`K_in` 为 16 的正整数倍；激活行 16 字节对齐
  （权重存储的行无对齐要求）。`workspace`：连续、16 字节对齐的 BF16 tensor，至少 `min(16, 有行的专家数) * N_out * K_in` 个元素。
  权重按 `BF16_RN(E2M1 * ((E4M3 * amax) * (1 / (6 * e4m3_max))))` 反量化（FP32 逐步计算，即 Transformer Engine 的
  反量化）；乘积以 FP32 累加，每个输出元素只舍入一次到 BF16。有行的专家超过 16 个时分成多个 launch 组。按 die
  切分需要两个 locality domain、`K_in` 为 1024 的倍数、`N_out` 为 64 的倍数，且 workspace 位于 die 条带内存。
- `Nvfp4Tensor`：`data [rows, K / 2]` 字节，每字节两个 E2M1 编码（低 4 位为偶数列；`torch.uint8` 或
  `torch.float4_e2m1fn_x2`）；`scale` 为每行每 16 个元素一个 E4M3 scale，紧凑行主序 `[>= rows, >= K / 16]`
  （`torch.uint8` 或 `torch.float8_e4m3fn`）；`amax` 为连续的 FP32 tensor。
- 单次 launch 的容量：最多 65534 个工作项，两个 die 的显式列表合计最多 4064 项。输出块大小如下：`dgrad` 及
  `deterministic=True` 的 `wgrad` 为 256 行 x 512 列，`deterministic=False` 的 `wgrad` 按形状与序列长度选用 256 x 256 或
  256 x 512，`mxfp8_fprop` 为 256 x 384，`nvfp4_expert_fprop` 在 SM103 上为 256 x 448、在 SM100 上为
  256 x 384。一个尾部输出块可能拆成多个工作项。M 列表每项代表 256 行，`wgrad` 的 K 列表每项代表 64 个 token。
  `nvfp4_expert_fprop` 最多容纳 4064 个 256
  行的块（各专家 `ceil(m_e / 256)` 之和）；`nvfp4_expert_dgrad` 每个 launch 组 16 个专家，每组最多 4064 个这样的块。
  超出这些限制的调用抛出 `ValueError`。
- 非法参数（包括超出容量的调用）在发起任何 launch 之前抛出 `TypeError` 或 `ValueError`，输出保持不变；
  `nvfp4_expert_dgrad` 在第一次 launch 之前规划好所有 launch 组。其他 GPU 架构抛出 `RuntimeError`。

## 运行约束

- SM100 或 SM103 GPU、带 CUDA 的 PyTorch、CUDA Toolkit 13.4 或更新版本（`ops.common.jit`）。die 本地放置还需要设备
  有两个 locality domain（见 `ops.common`）。
- 扩展在首次使用时编译，每个进程、每种 GPU 架构一次，此后所有形状复用。
- 对象持有它的计划（每种调用形状与操作数地址一个，最多 `plan_cache_size` 个，按最近最少使用淘汰；每个计划只占几块
  小的设备缓冲）；还持有 K 切分 scratch 缓冲（`dgrad` 在 148 个 SM 的 GPU 上约 42 MB；`deterministic=True` 运行双 die
  `"ksplit"` `wgrad` 时按每条并发流见过的最大 `[N_out, K_in]` 矩阵增长），以及转换后 scale 的缓冲（随最大的调用增长）。`dgrad`、`wgrad` 与 `wgrad_many` 在计划不超
  过 1024 项时直接在 C++ 中构建并通过 kernel 启动参数内联传递，无需设备缓冲与主机到设备拷贝；更大的计划以及 `mxfp8_fprop`、
  `nvfp4_expert_fprop` 在首次遇到时于主机侧构建并上传缓存，此后的调用直接复用，不做主机同步。
- 调用排入当前流。经同一对象的调用必须在 GPU 上有序（同一条流，或用 event 排序的多条流）；并发运行的每条流各用一个
  对象。一个对象只在一个主机线程中使用。
- 操作数、scale 与 amax 可以在两次调用之间、两次 graph 重放之间原地改写：每次 launch 都读取它们当前的内容（scale
  在每次 launch 中重新转换）。
- CUDA Graph：同一调用（形状与 tensor 相同）先在捕获之外运行过一次后，才能被捕获；捕获尚未运行过的调用会抛出
  `RuntimeError`。被捕获的 graph 用到的计划随对象一直保留。
- 这些调用不参与 autograd，只写入传入的输出。

## 验证命令

```bash
python -m pytest tests/training/ops/gemm --ops-require-domains
python benchmarks/training/ops/gemm/benchmark.py
```

在没有两个 locality domain 的 GPU 上去掉 `--ops-require-domains`，放置相关的检查会被跳过。`--ops-suite smoke`
运行缩减的形状集合。
