# TP4 上 1–32 个请求的 M3.1 DSpark draft backbone

[English](README.md) | 简体中文 | [单请求 backbone](../mega_draft/README.zh-CN.md)

`inference.high_tps.msa_v1.mega_draft_batch` 在一个 4 GPU NVLink 节点上，以每个 rank 一次
kernel launch 运行 MiniMax-M3.1 DSpark draft 模型 B = 1–32 个请求的 backbone：每个请求的
7 行 draft block、vocab-parallel embedding、5 个 dense decoder 层和 final norm。逐层计算、
舍入点、权重和 cache 与单请求 backbone（[`mega_draft`](../mega_draft/README.zh-CN.md)）相同；
每个请求在自己的 page 上对最后 4096 个 key 做 attention。draft head（lm_head、采样）不在
本次调用中。

每次 TP4 求和都按 rank 顺序以 FP32 累加 4 个 rank 的 BF16 partial、只舍入一次，因此所有
rank 返回逐位相同的输出，重复调用逐位相同，且一个请求的行不依赖同一次调用中的其他请求。

`select_kernel(B)` 返回一次调用对应的 kernel；每个 kernel 是独立的 extension
（`csrc/mega_draft_batch/<kernel>`）：

| Kernel | 每次调用的请求数 |
|---|---|
| `b1` | 1 |
| `b2_4` | 2–4 |
| `b5_16` | 5–16（可服务 2–16） |
| `b17_32` | 17–32 |

`DraftBatchPlan(..., kernel=...)` 接受容量能容纳 B 的其他 kernel（按表中顺序，容量为 1、4、16、32 个请求）；kernel 只在 `select_kernel` 分配给它的请求数范围内经过验证（`b5_16` 自身声明 2–16）。

## 输入与生命周期

```python
from inference.high_tps.msa_v1.mega_draft import DraftBackboneWeights, DraftLayerWeights
from inference.high_tps.msa_v1.mega_draft_batch import DraftBatchInputs, DraftBatchPlan, create_draft_batch_tp_context

context = create_draft_batch_tp_context(tp_group)    # 集体调用；首次使用某个 kernel 时创建 IPC arena
weights = DraftBackboneWeights(layers=[DraftLayerWeights(...) for _ in range(5)],
                               embed=embed_shard, vocab_start=rank * 50016, final_norm=final_norm, eps=1e-6)
inputs = DraftBatchInputs(input_ids=..., positions=..., slot_mapping=..., page_table=..., kv_len=...,
                          cos_sin=..., k_caches=[...], v_caches=[...])
plan = DraftBatchPlan(context, weights, inputs, out)   # out: BF16 [7 B, 6144]
plan.run()                                             # 可 capture；返回 out
```

| 每步输入（每 rank） | dtype | shape |
|---|---|---|
| `input_ids`、`positions`、`slot_mapping` | int64 | `[7 B]`，按请求排列（`slot_mapping` 为 -1 时跳过该行写入） |
| `page_table` | int32 | `[B, max_pages]`：每个请求的 page |
| `kv_len` | int32 | `[B]`：每个请求已缓存的 token 数（含其 block） |
| `cos_sin` | FP32 | `[positions,64]`（cos、sin） |
| `k_caches`、`v_caches` | BF16，每层一个 | `[slots,128]`，slot = page * 128 + row |

权重操作数与 `mega_draft` 相同。B 为 `kv_len` 的长度；一个 plan 只服务一个 B。所有操作数
在创建 plan 时绑定；权重、cache 和每步输入可以在两次调用之间原地修改（每次 graph replay
前重写每步输入）。每个请求的 `kv_len` 可以是 7 到其 page table 容量之间的任意值，page
不必连续。每次调用只写各 cache 中 block 所在的 slot 以及输出。

在每个 rank 上按相同顺序、在 graph capture 之外创建 context 和 plan，并在 capture
`plan.run()` 之前先 warm up 每个 plan。同一 context 的 plan 按 stream 顺序执行，每个 rank
都必须发起每一次调用。集体调用 `context.close()` 之前，先销毁 graph 并完成所有未完成的
工作。需要 SM100/SM103、同一节点上 4 个支持 CUDA IPC peer access 的不同设备以及 CUDA
toolkit；首次使用某个 kernel 时编译其 extension（设置 `ALLOW_JIT=1`）。运行验证覆盖
SM103（B300）；SM100 仅完成编译检查。

## 验证

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.mega_draft_batch.test_reference
```

一次调用中的每个请求，都按单请求测试检查其 block 的方式检查：该请求的输出行和每层写入的
K/V 与 FP64 reference 的距离不超过独立 FP32 实现距离的 1.5 倍（且 cosine >= 0.99），第 0 层
K/V 与每行最大值相差不超过一个 BF16 ulp，block slot 之外的 cache 不被写入，各 rank 逐位
相同。每次调用中各请求的 KV 长度从只有 block 到 64K 混合分布。测试还要求重复调用逐位相同、
CUDA Graph replay 与 eager 一致且输入变化后仍正确、请求之间相互独立（改变一个请求的 id，
其他请求的行逐位不变），并报告 CUDA Graph 单次调用耗时。
