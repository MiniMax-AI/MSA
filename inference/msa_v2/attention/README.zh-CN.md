# MSA v2 推理 Attention

[English](README.md)

## 功能与环境

MSA v2 推理 attention 使用 128 个 query head 和 1 个 KV head。Q 和 K 的每个 head 有 256 个通道，V 有 192 个通道。
批量接口支持在 paged 或 flat Q8KV8/Q8KV4 cache 上执行 decode、verify、extend 和 prefill。两种格式也各有变长 prefill 接口。
Q8KV4 要求 CuTe DSL >=4.8.1，默认使用 cu13 backend，支持 SM100、SM103；
运行验收使用 GB300/SM103。SM100 的编译检查与 GPU 运行验收分别记录。
这里的 CuTe DSL Q8KV4 接口不依赖 MSA v1 的 CUTLASS C++ prefill 工具链。

```bash
python -m pip install 'nvidia-cutlass-dsl[cu13]>=4.8.1'
```

## 公开接口

统一从 `inference.msa_v2.attention` 导入：

| 接口 | KV 格式与布局 |
|---|---|
| `BatchAttentionWithPagedKVCacheWrapper` | E4M3 Q，E4M3 或打包的 NVFP4 KV，paged 或 flat；每请求任意 Q，可在同一 batch 混排，并提供支持 CUDA Graph capture 的 `refresh` 及 `plan_ragged` / `refresh_ragged`（E4M3 paged） |
| `BatchPrefillWithRaggedKVCacheWrapper` | packed NVFP4，flat；真实变长 Q/KV |
| `sparse_attn_fp8_prefill_func` | E4M3 Q 和 KV，变长 prefill |

两个 wrapper 都无需构造参数。`plan()` 返回 `None`，`run()` 返回 BF16 tensor；
传入 `out` 时返回同一个对象（在 `BatchAttentionWithPagedKVCacheWrapper` 的单路不切分 Q8KV8
paged decode plan 上传 `emit_mxfp8=True` 且 `out=None`，或在 SM103 paged prefill 上传入下文所述的 scale 缓冲区时，返回 `(out_fp8, out_scale)`）。Paged plan 的 `kv_dtype` 默认是
`torch.float8_e4m3fn`。

### Batch attention（任意 query 长度）

`BatchAttentionWithPagedKVCacheWrapper` 在 decode、verify、extend 和 prefill 时均接收
形状为 `[total_q, 128, 256]` 的 E4M3 Q。一个 plan 接收一批请求，每个请求的 query
长度任意（0、1、奇数、verify 窗口或 prefill chunk，可在同一 batch 混排），按 batch 形状选择
kernel；调用方无需声明当前 step 是 decode 还是 prefill。`run()` 直接接收
`inference.msa_v2.indexer.BatchIndexerWithPagedKVCacheWrapper.run` 返回的 TopK。

```python
import torch
from inference.msa_v2.attention import BatchAttentionWithPagedKVCacheWrapper

wrapper = BatchAttentionWithPagedKVCacheWrapper()
# 每个 step 一次：host cu_seqlens_q，device seq_lens 和 page_table。
wrapper.plan(cu_seqlens_q, seq_lens, page_table, kv_dtype=torch.uint8, max_kv_len=max_context)
for layer in layers:
    # 每层一次：TopK 来自该层 indexer。
    layer.out = wrapper.run(
        layer.q, layer.kv_cache, layer.topk_indices, layer.topk_length,
        kv_scale=layer.kv_scale, out=layer.out,
    )
```

`plan(cu_seqlens_q, seq_lens, page_table=None, *, cu_seqlens_k=None,
kv_dtype=torch.float8_e4m3fn, sm_scale=None, max_kv_len=None,
topk_mode="paged_logical", num_kv_pages=None, total_k=None)`，在 CUDA Graph capture
之外调用：

- `cu_seqlens_q`：host（CPU）int32 `[B+1]` query 偏移，从 0 开始且不减。plan 只读取这类由调用方
  提供的 host metadata，不会把 device tensor 读回 host。
- `seq_lens`：device int32 `[B]`，每个请求包含当前 query token 的 KV 长度
  （`0 <= q_len <= seq_len`，bottom-right causal）。
- `topk_mode`：`"paged_logical"`（默认：`topk_indices` 为请求内逻辑 16-token block ID，经 `page_table`
  或 `cu_seqlens_k` 解析）、`"global_blocks"`（`kv_cache` 为 `num_kv_pages` 页 128-token E4M3 池，
  `topk_indices` 直接存放池级 block ID `0 .. num_kv_pages * 8 - 1`，可先用
  `BatchAttentionWithPagedKVCacheWrapper.supports_topk_mode(...)` 查询）或 `"row_packed"`
  （每行独立拥有 128 个打包 16-token E4M3 block，`run()` 可接收显式槽位下标与 `topk_length`，
  也可传 `slot_block_ids` 槽位标签并设 `topk_length=None` 及可选 `row_seq_lens`）。
- 对 `topk_mode="paged_logical"`，`page_table`（device int32 `[B, max_pages]`，128-token page 映射）与 `cu_seqlens_k`
  （host（CPU）int32 `[B+1]`，flat cache 中每个请求一段连续 KV 的偏移）二选一，必须且只能传一个。
- `kv_dtype`：`torch.float8_e4m3fn`（Q8KV8）或 `torch.uint8`（packed NVFP4，Q8KV4）。
- `sm_scale`：默认 `1/16`。
- `max_kv_len`（paged plan）：每个请求 KV 长度的上界，默认等于 page table 容量；plan 的
  workspace 按它分配。应传入 serving 的上下文长度。
- `total_k`（可选 host 整数）：本 step 各请求 KV 长度（每个按 128-token page 向上取整）
  之和的上界。只有走 prefill kernel 的 Q8KV4 paged plan 用它确定 workspace 大小（见
  [Q8KV4 prefill 数值与 workspace](#q8kv4-prefill-数值与-workspace)），其他 plan 忽略。
  必须是不小于本 step query 行数之和的正整数。

Paged plan 的原地刷新条件见[生命周期与 CUDA Graph](#生命周期与-cuda-graph)。
`plan_ragged` / `refresh_ragged` 支持 `topk_mode` 以及 device 侧的 `q_lens`、
`seq_lens` 或 `prefix_lens`、可选的 `num_reqs`（也可调用 `prepare_ragged_metadata`）。

`run(q, kv_cache, topk_indices, topk_length=None, *, kv_scale=None, row_seq_lens=None,
out=None, emit_mxfp8=False, mxfp8_scale_layout="col_major", out_scale=None)` 每层调用一次，
支持直接传入 E4M3 或 BF16 `q`（BF16 在算子内饱和转换至
plan 持有的 E4M3 缓冲区），返回 BF16 输出 `[total_q, 128, 192]`（当在单路不切分
Q8KV8 paged decode plan 上传 `emit_mxfp8=True` 且 `out=None` 时，返回 plan 持有的
`(out_fp8, out_scale)` 二元组，分别为 E4M3 `[total_q, 128, 192]` 与 TMA 对齐的列主序打包
UE8M0 group-32 int32 缩放因子 `[total_q, 192]`，stride 为 `(1, ceil_div(total_q, 4) * 4)`）。
`mxfp8_scale_layout` 选择缩放因子布局，仅当 `run()` 返回 `(out_fp8, out_scale)` 时生效；
返回 BF16 时忽略该参数；产生 MXFP8 输出时取值不是
`"col_major"` 或 `"swizzled_128x4"` 会抛出 `ValueError`。选择 `"swizzled_128x4"` 时，`out_scale`
为展平的 `uint8` tensor，共 `ceil_div(total_q, 128) * 192 * 512` 字节，采用 128x4 块缩放布局：
每个 128 行 × 4 组的 tile 占 512 字节，tile 顺序为先行 tile、再组四元组（`group // 4`，每个行
tile 192 个），tile 内第 `r` 行第 `g` 组的字节位于 `(r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4`；
填充行为零。两种布局下 `out_fp8` 与缩放值相同。单路 decode 的输出二元组由 plan 持有（每种布局各一组 buffer），
会被同一布局的下一次 `run()` 覆盖。

SM103 的 Q8KV8 paged prefill 在传入 `emit_mxfp8=True` 和调用方分配的 `out_scale` 时返回
`(out_fp8, out_scale)`。可选的 `out` 为连续的 E4M3 `[total_q, 128, 192]`。scale 缓冲区使用上述所选布局，
可取自更大的分配。列主序视图的起点可有 16 字节对齐的行偏移。kernel 只写有效行；空 batch 直接返回空输出和传入的 scale 缓冲区。使用默认值 `out_scale=None` 时，prefill 返回 BF16。

| Tensor | Q8KV8（`kv_dtype=torch.float8_e4m3fn`） | Q8KV4（`kv_dtype=torch.uint8`） |
|---|---|---|
| `q` | E4M3 `[total_q, 128, 256]` | E4M3 `[total_q, 128, 256]` |
| paged `kv_cache` | E4M3 `[physical_pages, 128, 256]` | uint8，见 [Q8KV4 数据契约](#q8kv4-数据契约) |
| flat `kv_cache` | E4M3 `[total_kv, 1, 256]` | uint8 `[total_kv, 1, 128]` |
| `kv_scale` | 不使用 | E4M3，见 Q8KV4 数据契约 |
| `topk_indices` / `topk_length` | int32 `[1, total_q, 128]` / `[1, total_q]` | 同左 |
| `out` | BF16 `[total_q, 128, 192]` | 同左 |

- TopK tensor 为 contiguous，`topk_indices` 16 字节对齐。TopK 表示请求内 logical
  16-token block ID，`topk_length` 范围 0..128；有效 block 唯一、causal、离散无序，最后一项
  是该行的 local block。这些内容是调用方契约，非法 TopK 属于未定义行为。
  `wrapper.validate_metadata(topk_indices, topk_length, kv_cache=None, kv_scale=None)`
  在 capture 外检查它们和 plan 的长度（一次 D2H）；对 paged plan，传入 cache 时还按其
  page 数约束被选中的 page。设置 `MSA_V2_DEBUG_VALIDATE=1`（import 时读取一次，默认关闭）后，
  capture 之外的每次 `run()` 会先执行同样的检查。
- Q8KV8 paged：Q 和 `out` 为 contiguous 且 128 字节对齐；KV cache 经 page table 原地读取，
  可以是 stride 为 `(page_stride, 256, 1)` 的视图，`page_stride` 为 16 字节的倍数且不小于
  一页，基址 16 字节对齐。Q8KV8 flat 的要求同下文 `sparse_attn_fp8_prefill_func`。Q8KV4 见
  [Q8KV4 数据契约](#q8kv4-数据契约)。
- 省略 `out` 时返回 plan 持有的输出，下次调用会覆盖它；flat Q8KV8 plan 例外，此时每次调用
  都会分配输出，应传入 `out`。
- `run()` 不把 device metadata 读回 host，也不同步。CUDA Graph capture 前，对 Graph 将使用
  的每种 KV cache 布局（page 连续排列或带 stride 的 page 视图）各完成一次 eager 调用。
  其余遵循下文的[生命周期规则](#生命周期与-cuda-graph)。

### Q8KV8 flat/varlen prefill

```python
from inference.msa_v2.attention import sparse_attn_fp8_prefill_func

result = sparse_attn_fp8_prefill_func(
    q, kv, topk_indices, topk_length=topk_length,
    cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
    softmax_scale=1 / 16, out=out,
)
```

Q 和 KV 为 E4M3，shape 分别为 `[total_q, 128, 256]`、`[total_kv, 1, 256]`；
输出为 BF16 `[total_q, 128, 192]`，V 取 KV 的后 192 列。TopK 使用请求内
16-token block ID，shape 为 `[1, total_q, 128]`，有效长度为 `[1, total_q]`。
支持多请求、真实变长和 bottom-right causal，保留离散无序、有效项唯一及
local-block-last 约定；无效 TopK 后缀忽略。

SM103 上会根据总 Q 和 KV 历史长度自动选择小 Q 实现，无需调整调用参数：
总 Q≤32 且每请求平均 KV 历史长度不少于 2048 token 时，每个 query 行使用 4 路 KV split；
其余总 Q≤128 的情况每个 query 行使用一个 CTA。
其余情况、SM100 或 `return_lse=True` 使用通用 prefill 实现。
Q/KV/out 使用 canonical contiguous strides，至少 16 字节对齐；128 字节对齐
可使用小 Q 实现。首次 eager 调用完成编译后可 capture CUDA Graph。

### Q8KV4 flat/varlen prefill

```python
from inference.msa_v2.attention import BatchPrefillWithRaggedKVCacheWrapper

wrapper = BatchPrefillWithRaggedKVCacheWrapper()
# 每个 step 一次：host（CPU int32）累计长度；不从 device 读回任何数据。
wrapper.plan(cu_seqlens_q_cpu, cu_seqlens_k_cpu, sm_scale=1 / 16)
for layer in layers:
    layer.out = wrapper.run(
        layer.q, layer.packed_kv_cache, layer.topk_indices, layer.topk_length,
        kv_scale=layer.kv_scale, out=layer.out,
    )
```

`kv_scale` 是 keyword-only 参数。Q8KV4 必须提供，Q8KV8 不接受。
`plan()` 在 `device`（keyword-only，默认当前 CUDA 设备）上构建 metadata 与 workspace，
返回前已拷走 host 偏移，调用方可立即复用或覆写这些 tensor。早期版本向 `plan()` 传 device
`cu_seqlens_q`/`cu_seqlens_k` 的调用方，现在改传 host（CPU int32）副本；传 device tensor 会抛出
`ValueError`。
Flat wrapper 自动选择原生兼容路径；不要求调用者传入 backend 或 workspace 参数。
与 paged decode 相同，TopK 内容是调用方契约，可在 capture
外调用 `wrapper.validate_metadata(topk_indices, topk_length)` 检查（一次 D2H）；
`MSA_V2_DEBUG_VALIDATE=1` 时每次 `run()` 也会执行同样的检查。

### Q8KV4 prefill 数值与 workspace

走 prefill kernel 的每次 Q8KV4 `run()`（flat 或 paged）先把 plan 的全部 KV 按
[Q8KV4 数据契约](#q8kv4-数据契约)反量化为 E4M3，写入 plan 持有的 workspace，再在其上
运行 Q8KV8 prefill，包括按 `sparse_attn_fp8_prefill_func` 相同规则选择的 SM103 小 Q 实现。
输出遵循 Q8KV8 prefill 在反量化 KV 上的数值路径；decode kernel 在自身流水线内反量化，
行为不变。转换覆盖 plan 的全部 KV token，与 TopK 选择无关（flat：`total_k` 个 token；
paged：每个有 query 行的请求在 `seq_lens` 以内的所有 page），因此长 KV 短 query 也要
转换整段 KV。

Workspace 每 token 256 字节，向上取整到 128-token page：

| Plan | Workspace token 数 |
|---|---|
| Flat prefill | `cu_seqlens_k` 的 `total_k` |
| Paged prefill，不传 `total_k` | `active * max_kv_len` |
| Paged prefill，传 `total_k` | `min(total_k, active * max_kv_len)` |

`active` 是有 query 行的请求数，`max_kv_len` 向上取整到整页（默认为 page table 容量）。
已知本 step 总 KV 时建议对 paged plan 传 `total_k`：不传时，在长 page table 上混合大量短请求
与一个长请求的 step 会为每个请求预留整段容量。传入后，每次运行在 device 上按请求顺序把
各请求的有效 page 连续排入 workspace。调用方须保证本 step 各请求 KV 长度（每个按整页
向上取整）之和不超过 `total_k`；超出时不会越界写 workspace，但输出未定义。

## Q8KV4 数据契约

全部 tensor 位于 plan 的同一 CUDA device。每个 KV head 对应 128 个 query heads，
当前固定 1 个 KV head、QK dim=256、V dim=192。V 是反量化 KV 的 `[64:256]`。

| Tensor | dtype | shape |
|---|---|---|
| `q` | E4M3 | `[total_q, 128, 256]` |
| flat KV | uint8 | `[total_kv, 1, 128]` |
| flat `kv_scale` | E4M3 | `[total_kv, 1, 16]` |
| paged KV | uint8 | `[physical_pages, 1, 128, 128]` 或 `[physical_pages, 128, 128]` |
| paged `kv_scale` | E4M3 | `[physical_pages, 1, 128, 16]` 或 `[physical_pages, 128, 16]` |
| `out` | BF16 | `[total_q, 128, 192]` |
| `topk_indices` | int32 | `[1, total_q, 128]` |
| `topk_length` | int32 | `[1, total_q]` |
| `page_table` | int32 | `[B, max_pages]` |
| `seq_lens` | int32 | `[B]`，包含当前 query chunk 的最终 KV 长度 |
| `cu_seqlens_q` / `cu_seqlens_k` | int32 | `[B+1]`，从 0 开始的累积长度；传给 `plan()` 的为 host（CPU）tensor |

- NVFP4：每字节低 nibble 对应偶数 channel，高 nibble 对应奇数 channel；
  每 16 个 channel 共享一个 E4M3 scale。反量化后 clamp 到 ±448，再舍入到 E4M3。
- Q、flat cache 与输出使用 canonical contiguous strides。Paged Q/out 需 128 字节对齐。
  Paged KV 与 `kv_scale` 原地读取，可以是带独立 page stride 的视图：channel stride 为 1，
  token stride 等于行宽（128 或 16 字节），page stride 为 16 字节的倍数且不小于一页
  （例如更宽的每页行中的一个分量），基址 16 字节对齐，每个视图覆盖的范围不超过 64 GiB。
  Flat Q/out 与 packed KV 至少需 16 字节对齐；当每请求 Q 相等且在 1..16 内、
  每段 KV 长度均为 128 的正整数倍时，为兼容自动 decode 路径，Q/out 应使用 128 字节对齐；
  在 SM103 上 128 字节对齐也使 prefill 可使用小 Q 实现。
- Plan metadata 必须 contiguous；plan 内部复制并规范化对齐及 singleton strides。
- TopK 表示请求内 logical **16-token block ID**，不是 physical page ID。
  有效数量由 `topk_length` 明确给出，范围 0..128；无效后缀内容忽略。
  有效 block 唯一、离散无序，最后一项必须是当前 query 的 local block。
- Causal 采用 bottom-right 对齐：`query_position = kv_len - q_len + query_idx`。
  每个请求要求 `0 <= q_len <= kv_len`；总 query 数必须为正。零有效 TopK 的行输出零。
- Paged 访问始终通过 `page_table`，支持乱序、离散和共享 physical pages。
- Q8KV4 要求 `total_q < 2**31`。Flat plan 还要求 `16 * total_k < 2**31`；
  paged plan 引用的 physical page 范围按 token 计必须小于 `2**31`。混合 query 长度、
  走 prefill kernel 的 paged plan 以 32 位 token 偏移寻址其 E4M3 workspace：
  workspace（见 [Q8KV4 prefill 数值与 workspace](#q8kv4-prefill-数值与-workspace)）
  必须小于 `2**31` token。
- `sm_scale` 默认为 `1/16`，必须为正且有限。改变 metadata 或该参数须重新 plan。
- 输出不得与输入或 plan 持有的缓冲区重叠。非法 dtype、shape、stride、alignment、
  metadata 或调用顺序会抛出 `TypeError`、`ValueError` 或 `RuntimeError`。

## 生命周期与 CUDA Graph

`plan()` 执行编译和内存准备，不能在 Graph capture 内调用。Plan 持有独立的 metadata
快照、默认输出和所需 workspace，不持有当前层 Q/KV/scale；调用者修改原始 metadata
不会更新已有 plan。失败的 replan 会使 wrapper 回到未规划状态。

- Paged attention 每个 step 调用一次 `plan()`，所有层复用这个 plan。在同一设备上，
  `cu_seqlens_q`、`kv_dtype`、`sm_scale` 和 `topk_mode` 相同时，更新 `seq_lens` 可原地刷新。
  `paged_logical` 还要求 page table 形状、`max_kv_len` 和 `total_k` 相同，页表内容可以更新。
  `global_blocks` 要求 `num_kv_pages` 相同。改变这些条件后必须重新 capture。
  对 `plan_ragged()`，在已规划的容量内调用 `refresh_ragged()` 更新 metadata，容量变化后重新 capture。
- Flat prefill：`plan()` 每个 step 一次，使用 host 累计长度；同一 plan 供该 step 的所有
  layer 复用。每次 replan 后都需要重新 capture。

使用 decode kernel（Q8KV8 或 Q8KV4）的 plan 按行数和设备占用决定每个 query 行由多少个 CTA
处理；设备占用由该设备上首次做这类 plan 时查询，因此 `plan()` 须在 CUDA Graph capture 之外执行。
plan 假定所在进程独占该设备。

Flat Q8KV8 每次调用 `run()` 时，若省略 `out`，就会分配新的输出。传入预分配的 `out` 可复用其存储。
其他路径省略 `out` 时返回 plan 持有的缓冲区，后续调用可能覆盖其内容。

Capture 前，按 Graph 实际使用的 Q dtype、KV 布局与输出格式进行 eager 预热。
`BatchAttentionWithPagedKVCacheWrapper` 首次接收 BF16 Q 时会分配转换缓冲区，非连续 BF16 Q 还需要连续副本。
若返回 MXFP8 输出，每种 `mxfp8_scale_layout` 都需要单独预热，以分配对应的输出和 scale 缓冲区。

```python
wrapper.run(q, packed_kv_cache, topk_indices, topk_length, kv_scale=kv_scale, out=out)
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    wrapper.run(q, packed_kv_cache, topk_indices, topk_length, kv_scale=kv_scale, out=out)
graph.replay()
```

Graph 固定 tensor 地址；更新同地址的 Q/KV/scale/TopK 内容后可 replay。
同一 wrapper 为 single-flight：即使 `out` 不同，并发 streams/graphs 也必须使用不同实例。
在重新 plan 或释放 wrapper 前完成所有已有工作。
执行时当前 CUDA device 必须与 plan device 一致。

## 验证

```bash
python -m pytest tests/inference/msa_v2/attention/test_pdl.py \
  tests/inference/msa_v2/attention/test_aot_cache.py -q
python -m pytest tests/inference/msa_v2/attention/q8kv4/gqa128/test_interface.py \
  tests/inference/msa_v2/attention/q8kv4/gqa128/test_paged_prefill.py -q --log-cli-level=INFO
python -m pytest tests/inference/msa_v2/attention/q8kv8/gqa128/test_decode_api_contract.py \
  tests/inference/msa_v2/attention/q8kv8/gqa128/test_decode_plan.py -q
python -m pytest tests/inference/msa_v2/attention/test_interface.py \
  tests/inference/msa_v2/attention/test_prefill_empty_rows.py -q
```

最后一条命令覆盖 batch attention wrapper：输出对独立 FP32 reference 及 flat prefill 入口的比较、kernel
选择、metadata 校验、CUDA Graph replay 和空行。

Q8KV4 集成测试使用小规模完整输出 FP32 reference，覆盖量化 scale、真实 varlen、
TopK/local 边界、page permutation、metadata/workspace ownership、重复执行、
Graph 数据刷新、非法别名、失败 replan、编译复用和极值。它不代表所有生产 shape
的完整精度验收。

Q8KV8 的正式正确性与性能使用[统一入口](../../../tests/inference/msa_v2/attention/README.zh-CN.md)，
case 数量与 MSA v1 的 smoke/full 对齐，正确性和性能分别选择。Decode 与 prefill
分别对完整 FP32 reference 做比较，采用 v1 输出容差。默认执行路径和 LSE 接口分别校验。

```bash
python tests/inference/msa_v2/attention/run_validation.py \
  --dtype q8kv8 --mode correctness --suite smoke --output /path/to/correctness.csv
python -m pytest tests/inference/msa_v2/attention/test_prefill_api_lifetime.py -q
```

第二条为 metadata、输出复用和 split 生命周期专项回归；它不代替统一入口的完整 shape suite。

## 升级与预热

kernel 改动（例如 Q8KV4 prefill 改为在反量化 KV 上运行 Q8KV8 prefill kernel）会使现有
MSA v2 AOT 缓存失效。升级后，在 CUDA Graph capture 或接入服务流量前，对需要的执行路径
完成 eager 预热；首次 plan 或运行可能触发 kernel 编译。

共享请求 metadata 准备接口见 [MSA v2 请求 metadata](../metadata/README.zh-CN.md)。
