# Q8KV4 Prefill Attention

[简体中文](README.zh-CN.md)

## Purpose

Paged sparse causal prefill attention for SM100 and SM103. Q uses E4M3, K/V use packed E2M1
with E4M3 scales, the output uses BF16, and varlen chunk prefill is supported.

Attention probabilities use `E4M3(P * 448)` with compensation during normalization.
Returned LSE retains the natural-log semantics of the original logits. Probability
quantization follows decode semantics; final outputs are not guaranteed bitwise identical across paths.

## Public API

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

Callers may pass preallocated `out` and `lse` tensors to `run()`.

## Data contract

- `q`: `[total_q, Hq, 128]`, E4M3; `Hq = 16 * Hkv` by default, or `Hq = 8 * Hkv` for a wrapper
  constructed with `q_heads_per_kv=8`.
- `packed_k_cache` / `packed_v_cache`: `[physical_pages, Hkv, 128, 64]`, packed E2M1.
- `k_scale` / `v_scale`: `[physical_pages, Hkv, 128, 8]`, E4M3 in a linear, non-swizzled
  layout.
- `topk_indices`: `[Hkv, total_q, 16]` logical page IDs. Valid entries form a prefix followed by
  `-1`; historical pages may be scattered and unordered, and the local page must be the final
  valid entry.
- `cu_seqlens_q` / `cu_seqlens_k`: `[B + 1]`, CUDA `torch.int32`.
- `page_table`: `[B, max_pages]`, mapping logical pages to physical pages.
- `out`: `[total_q, Hq, 128]`, BF16; `lse`: `[total_q, Hq]`, FP32.

## Runtime requirements

- Only paged KV and causal attention are supported; chunk prefill uses bottom-right causal
  alignment.
- Head counts are inferred from TopK's leading dimension. Local 64/4 and 16/1
  heads are supported without head replication.
- `BatchPrefillWithPagedKVCacheWrapper(q_heads_per_kv=8)` selects a kernel built for 8 query heads
  per KV head (for example local 32/4 or 8/1 heads). Each ratio is a separate extension, compiled on
  first use; the default is 16.
- `cu_seqlens_k` is the only source of KV lengths. Query `q_idx` of request `b` sits at
  `kv_len[b] - q_len[b] + q_idx`.
- One plan serves every layer while `topk_indices`, `page_table` and the cumulative lengths
  stay unchanged; call `plan()` again when any of them changes.
- Call `plan()` outside CUDA Graph capture and preallocate `out` and `lse` during capture.
- NVFP4 dequantization requires CUDA Toolkit 13.4 or newer.

## Cache layout

Cache data must be contiguous along the last (dim) storage dimension (`stride(-1) == 1`).
Cache data pointers and non-singleton outer byte strides must be multiples of 16.
Each scale page must have tightly packed `[Hkv, 128, 8]` storage. Only the page stride may include padding; it must cover a complete page and
be a multiple of 16 bytes. Scale pointers must be 16-byte aligned. Data and scale may
have different page strides. Scale token/head padding or outer-axis permutations are not supported.
K/V strides must match; K/V scale strides must also match.
Byte strides equal tensor element strides multiplied by `element_size()`. Broadcast,
overlapping, and negative-stride caches are outside the supported contract. Q, metadata,
and output must follow the layout requirements above.

After CUDA Graph capture, changing a cache
address, shape, or stride requires recapture. Separate wrappers retain separate workspaces.
