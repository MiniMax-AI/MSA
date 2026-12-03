# MSA v2 Q4KV4 Indexer

[简体中文](README.zh-CN.md)

## Batched paged requests

For any batch of requests (decode, verify, extend and prefill chunks, idle
requests without rows, mixed in one batch), use
`inference.msa_v2.indexer.BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")`.
It accepts contiguous BF16 Q `[total_q, 16, 128]`, performs NVFP4 quantization
inside `run()`, and supports any number of queries per request with KV lengths
up to 1M tokens. The score kernel is built per row window for the largest
query count in the window, and windows never mix requests of at most 16
queries with longer ones, so a window may end at that class boundary as well
as at the score budget. K pages and scale order, forced blocks, row-window
storage, and CUDA Graph lifetime follow the [batch indexer API](../README.md#batch-indexer-over-a-paged-cache).

### Explicit short-KV decode path

For decode batches with at most one query per request, the same batch API offers
an independently selectable path intended for short active KV lengths:

```python
from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper

indexer = BatchIndexerWithPagedKVCacheWrapper(
    kv_format="q4kv4",
    q4_options={"short_decode": True},
)
```

Planning and execution use the batch API above. Idle requests with zero queries
and mixed KV lengths are supported; a request with more than one query is rejected
by `plan()`. This option preserves the quantization, score and exact selection
semantics and does not impose an additional KV-length limit. Select it explicitly
after measuring the workload; omitting it or passing `False` uses normal dispatch.
The option adds no length readback or synchronization to `run()`.

`q4_options` accepts only `short_decode`.

### Fused score and exact TopK

On SM103 (B300/GB300), a row window planned with `plan()` takes one fused kernel
that scores the window's rows and selects their exact top-128 blocks in the same
launch, without writing the dense score table or launching the TopK kernel, when
all of these hold:

- FP16 scores (`use_fp16_score=True`);
- the window uses the 32-query score family (its longest request has more than
  16 queries), such as extend and prefill steps;
- the window has at least `ceil(SMs / 2)` 32-query tasks (where `SMs` is the
  stream's SM count).

The selection is the same as the two-kernel path's. Which windows take the fused
kernel depends only on `plan()` metadata, never on KV lengths or score values, so
the choice stays valid across `refresh()`. Every other window (FP32 scores,
decode and verify windows of at most 16 queries per request, smaller 32-query
windows, windows planned with `plan_ragged()`, and devices other than SM103) uses
the two-kernel path.
