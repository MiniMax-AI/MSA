# Q8KV4 Prefill Attention

[English](README.md)

## 功能

面向 SM100/SM103 的 paged sparse causal prefill attention。Q 使用 E4M3，K/V 使用
packed E2M1 和 E4M3 scale，输出为 BF16，并支持 varlen chunk prefill。

Attention 概率按 `E4M3(P × 448)` 量化，并在归一化时补偿该缩放；返回的 LSE
保持原始 logits 的自然对数语义。概率量化语义与 decode 对齐，但不承诺最终输出跨路径逐位一致。

## 公开接口

```python
from inference.msa_v1.attention.prefill.q8kv4 import (
    BatchPrefillWithPagedKVCacheWrapper,
)

wrapper = BatchPrefillWithPagedKVCacheWrapper()
wrapper.plan(
    topk_indices,
    cu_seqlens_q,
    cu_seqlens_k,
    page_table,
    total_k=total_k,
    total_rows=total_rows,
    max_seqlen_q=max_seqlen_q,
    max_seqlen_k=max_seqlen_k,
)
out, lse = wrapper.run(
    q,
    (packed_k_cache, packed_v_cache),
    kv_cache_sf=(k_scale, v_scale),
    return_lse=True,
)
```

调用方可以向 `run()` 传入预分配的 `out` 和 `lse`。

## 数据契约

- `q`：`[total_q, Hq, 128]`，E4M3；默认 `Hq = 16 * Hkv`，以 `q_heads_per_kv=8` 构造的 wrapper 为
  `Hq = 8 * Hkv`。
- `packed_k_cache` / `packed_v_cache`：`[physical_pages, Hkv, 128, 64]`，packed E2M1。
- `k_scale` / `v_scale`：`[physical_pages, Hkv, 128, 8]`，E4M3，线性非 swizzle 布局。
- `topk_indices`：`[Hkv, total_q, 16]`，logical page ID。有效项位于前缀，无效后缀为
  `-1`；历史页允许离散无序，local page 必须是最后一个有效项。
- `cu_seqlens_q` / `cu_seqlens_k`：`[B + 1]`，CUDA `torch.int32`。
- `page_table`：`[B, max_pages]`，logical-to-physical page mapping。
- `out`：`[total_q, Hq, 128]`，BF16；`lse`：`[total_q, Hq]`，FP32。

## 运行约束

- 仅支持 paged KV 和 causal attention；chunk prefill 使用 bottom-right causal 对齐。
- head 数由 TopK 的首维确定，支持 64/4 和 16/1 本地 query/KV heads，无需复制 heads。
- `BatchPrefillWithPagedKVCacheWrapper(q_heads_per_kv=8)` 选择按每个 KV head 对应 8 个 query head
  构建的 kernel（例如本地 32/4 或 8/1 heads）。每个比例是独立的 extension，首次使用时编译；默认值为 16。
- `cu_seqlens_k` 是 KV 长度的唯一来源。请求 `b` 的第 `q_idx` 个 query 位于
  `kv_len[b] - q_len[b] + q_idx`。
- `topk_indices`、`page_table` 和累积长度不变时，同一个 plan 可供所有层使用；其中任一变化时重新调用 `plan()`。
- `plan()` 必须在 CUDA Graph capture 外调用；capture 时应预分配 `out` 和 `lse`。
- NVFP4 dequant 要求 CUDA Toolkit 13.4 或更高版本。

## Cache 布局

Cache 数据的最后一个存储维度（dim）须连续（`stride(-1) == 1`）。
Cache 数据地址及非单例外层维度的字节 stride 必须为 16 的倍数。
Scale 每页内部的 `[Hkv, 128, 8]` 必须紧密排列。
仅页间 stride 可以包含填充；它必须覆盖完整一页，且为 16 字节的倍数。Scale 起始地址须
16 字节对齐。数据与 scale 可以使用不同的 page stride。Scale 不支持 token/head 间填充
或外层维度置换。
K/V 的 stride 须一致；K/V scale 的 stride 也须一致。
字节 stride 等于 tensor 元素 stride 乘以 `element_size()`。广播、重叠和负 stride cache
不在支持范围内。Q、metadata 和输出的布局要求见上文。

CUDA Graph capture 后，cache 地址、shape
或 stride 改变时须重新 capture。不同 wrapper 保持独立 workspace。
