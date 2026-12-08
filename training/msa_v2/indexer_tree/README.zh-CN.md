# MSA v2 Tree Indexer

[English](README.md)

## 功能与支持范围

支持 batch=1 的 tree/Func indexer forward，以及与
`msa_v2.attention`、`msa_v2.kl.backward` 的组合。要求 CUDA 13 backend、
`nvidia-cutlass-dsl[cu13]>=4.8.1` 和 SM100/B200 或 SM103/B300 GPU。

输入均为同一 CUDA 设备上的连续张量，首地址按 16 bytes 对齐：

| 输入 | dtype | shape |
|---|---|---|
| qi | BF16 | [Q,16,128] |
| ki | BF16 | 默认 [ceil(K/4),1,128]，`compressed_ki=False` 时为 [K,1,128] |
| arbitrary_func | int32 | [1,1,n_func,func_q_len] |
| local_block_positions（可选） | int32 | [Q] |
| block_bases（可选） | int32 | [Q] |

`1 <= Q <= K <= 1048576`，block size 固定为 16，TopK 固定为 128。
所有累加、归一化和 LSE 计算使用 FP32。

## Func 与索引契约

`n_func` 为正奇数，`func_q_len >= Q+256`。每个 query 的可见区间为：

```text
[0,F0(q)) U [F1(q),F2(q)) U [F3(q),F4(q)) U ...
```

Endpoint 位于 [0,K]，区间 begin 不大于 end，非空区间按 begin 升序排列；
重叠部分只计一次。空区间可使用 [K,K)。非空区间 begin 按 16 tokens 对齐，
end 也必须对齐，只有当前 query 的 local causal endpoint 允许例外。
每行必须包含 local token，且不得包含 local token 之后的 token。

默认 local token 为 `K-Q+q`；可通过 `local_block_positions` 指定 flat K 中的位置。
TopK 先保留最前 `init_blocks` 个和最后 `local_blocks` 个可见 blocks（跳过兄弟分支空隙），
其余槽位按 score 选择。
最后一个有效 TopK 槽位始终为 local block，其余有效 block 全部可见。
`block_bases[q]` 从最终有效 block id 中减去，padding -1 不变；调用方必须确保
重映射后的有效 id 非负，并与下游 KV/metadata 的坐标系一致。

打分沿用 v2 的最大 scaled-QK：

```text
score[q,b] = max_h(max_visible_k_in_b(qi[q,h] dot token_key[k] * sm_scale))
score_log2[q,b] = score[q,b] * log2(e)
```

### 压缩 KI

`compile_plan()` 默认使用压缩 KI（`compressed_ki=True`）。`ki` 每 4 个 token 存一个中心，
形状 `[ceil(K/4),1,128]`，第 `c` 个中心代表从序列起点算起的 token `[4c, 4c+4)`（最后一个中心
可能不足 4 个 token）。Func、local 位置、block id 和全部输出仍使用 token 坐标，语义不变。
每个可见 token 使用其中心的 key，因此结果等同于把中心复制回 token 长度后传入：block score 取其可见
中心的最大值，LSE 按每个中心的可见 token 数加权（local causal endpoint 处为 1–4，其余为 4，
因为区间端点按 16 tokens 对齐）。index GEMM 只读取四分之一的 key。压缩布局下，`token_key[k] = ki[k // 4]`。
已有调用方如果每个 token 提供一个 key，须在 `compile_plan` 中传入 `compressed_ki=False`，
此时 `token_key[k] = ki[k]`。`forward` 须传入与 plan 布局匹配的 KI。

## 公开 API

```python
from msa_v2 import indexer_tree

plan = indexer_tree.compile_plan(func, q_len, kv_len)
workspace = indexer_tree.allocate_workspace(plan, use_fp16_score=False)
indices, lengths, selected_lse, index_lse = indexer_tree.forward(
    qi,
    compact_ki,
    plan,
    workspace=workspace,
    sm_scale=128**-0.5,
    deterministic=True,
    use_fp16_score=False,
    init_blocks=0,
    local_blocks=1,
    ignore_local_block=False,
)
```

`compile_plan` 是显式离线操作：在 GPU 上校验并构建计划，将校验摘要读回 host，
遇到非法输入会同步抛出错误。首次调用包含 JIT 编译，必须在训练 step 和
CUDA Graph capture 之前执行。拓扑不变时可复用 plan；
修改 Func 或 local 位置后必须重新构建。不要修改 plan 内部张量。

`allocate_workspace` 为可选接口；省略 workspace 时 forward 自动分配。
并发 stream、请求和 CUDA Graph 必须分别持有自己的 workspace。Plan 可只读共享，
返回的输出属于 workspace，下次调用会覆盖。
逐块 score 与 LSE 中间张量按每个 query 的可见 block 逐行紧凑存放（每行向上对齐到
32 个 block），通过 `plan.score_row_offsets` 寻址；workspace 容量随各 query 可见
block 数之和线性增长，而非 `Q * K` 或 `Q * max_visible_blocks`。每个 block 存一个 score
和一个跨 16 个 index head 合并后的 LSE（FP32 score 时每个可见 block 8 字节，FP16 score 时 6 字节）。

四个返回值依次为 int32 [1,Q,128] indices、int32 [1,Q] lengths、
FP32 [Q,16] selected LSE、FP32 [Q,16] 全可见范围 index LSE。
LSE 均为自然对数。有效块不足 128 时用 -1 padding。
`use_fp16_score=True` 仅将上述 log2 排序 score 存为 FP16，其余计算精度不变。
`deterministic=True` 保证同一设备和软件环境中重复执行结果一致。
要求 `init_blocks >= 0`、`local_blocks >= 1`，且两者之和不超过 128。

selected LSE 计算 `log(sum_h Z_h / 16)` 并广播到所有 index heads；
全可见范围 index LSE 保留逐 head 数值。Index Q/K 梯度由 KL backward 计算。
`ignore_local_block=True` 仅在 selected LSE 中排除当前 16-token block；排除后为空时返回 `-inf`。

## Attention 与 KL

将 indices/lengths 传给现有 `msa_v2.attention.forward/backward`；将 attention LSE
和 selected LSE 传给 `msa_v2.kl.backward`。下游使用真实 `cu_seqlens_q/cu_seqlens_kv`
及所需 `fragment_indices`。这些 metadata 必须与 indexer 的 local 位置和重映射
一致。对默认 batch=1 suffix 输入，使用 `cu_q=[0,Q]`、`cu_kv=[0,K]`。
节点边界对齐，因此非 local block 不需要额外 tree mask。

compress-then-copy 的 key 需在 indexer、attention 和 KL 上都设置 `ignore_local_block=True`。
此时 attention 在 `return_lse=True` 下返回 `(out, lse, nonlocal_lse)`；KL 传
`nonlocal_lse`，attention backward 仍传完整 `lse`。

## 输入校验与错误

非法 Func、shape、dtype 或设备会抛出明确错误。调用前请确认输入满足上述契约；
`compile_plan` 不能在 CUDA Graph capture 中调用。
