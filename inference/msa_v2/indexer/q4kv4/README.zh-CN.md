# MSA v2 Q4KV4 Indexer

[English](README.md)

## Paged 批量请求

任意 batch 的请求（decode、verify、extend 与 prefill chunk、没有行的空闲请求，可混在同一 batch）使用
`inference.msa_v2.indexer.BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")`。
输入为 contiguous BF16 Q `[total_q, 16, 128]`，NVFP4 量化包含在 `run()` 中；
支持每请求任意数量的 query，KV 长度最长 1M token。score kernel 按行窗口内最大的 query 数构建，
窗口不会把每请求不超过 16 个 query 的请求与更长的请求混在一起，因此窗口除了按 score 预算切分，
也会在这类边界处结束。K page 与 scale 顺序、forced block、
行窗口存储及 CUDA Graph 生命周期遵循[批量 indexer API](../README.zh-CN.md#paged-cache-上的-batch-indexer)。

### 显式选择短 KV decode 路径

每个请求最多一个 query 的 decode batch，可以通过同一个批量 API 选择
面向较短有效 KV 长度的独立路径：

```python
from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper

indexer = BatchIndexerWithPagedKVCacheWrapper(
    kv_format="q4kv4",
    q4_options={"short_decode": True},
)
```

规划和执行方式遵循上面的批量 API。支持零 query 的空闲请求及混合 KV 长度；
某个请求含有多个 query 时，`plan()` 会拒绝。该选项保持量化、score 及精确选择
语义，不增加 KV 长度限制。请根据实际负载的测量结果显式选择；省略该选项或
传入 `False` 时使用正常分流。该选项不会给 `run()` 增加长度回读或同步。

`q4_options` 只接受 `short_decode`。

### 融合 score 与精确 TopK

在 SM103（B300/GB300）上，用 `plan()` 规划的行窗口同时满足以下条件时，只 launch 一个融合
kernel：同一次 launch 内为窗口各行打分并选出精确的 top-128 block，不写稠密 score 表，也不再
launch TopK kernel：

- FP16 score（`use_fp16_score=True`）；
- 窗口使用 32 query score 族（窗口内最长的请求超过 16 个 query），例如 extend 与 prefill；
- 窗口的 32 query task 数不少于 `ceil(SMs / 2)`（`SMs` 为流的 SM 数）。

选择结果与两 kernel 路径相同。哪些窗口走融合 kernel 只取决于 `plan()` 的 metadata，与 KV 长度和
score 取值无关，因此在 `refresh()` 之后依然成立。其余窗口（FP32 score、每请求不超过 16 个 query
的 decode 与 verify 窗口、更小的 32 query 窗口、`plan_ragged()` 规划的窗口，以及 SM103 以外的
设备）走两 kernel 路径。
