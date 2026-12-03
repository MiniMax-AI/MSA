# MSA v2 Inference Indexer

[简体中文](README.zh-CN.md)

This directory provides the MSA v2 inference indexers for SM100 and SM103: the
batch indexer `BatchIndexerWithPagedKVCacheWrapper` over a paged cache, in two
KV formats, and a batch-size-1 Q8KV4 runner:

- `q8kv4`: E4M3 query with compact NVFP4 key centers and E4M3 scale; it also
  provides the bs=1 `InferenceIndexerRunner`.
- [`q4kv4`](q4kv4/README.md): the batch indexer's Q4KV4 kernels; BF16 query
  quantized to NVFP4 inside `run()`, NVFP4 key centers.

The Q8KV4 runner and the batch indexer own their workspace; process-wide caches
retain compiled artifacts only. Launch schedules are sized from device capacity,
so each compile key includes it; devices with different capacity compile
separately. All msa_v2 indexers require `nvidia-cutlass-dsl[cu13]>=4.8.1`. They
are validated on SM103; the Q4KV4 batch path also runs on SM100.

The first use of a device queries device occupancy, and every Q4KV4 `plan()`
that is not an in-place refresh reads the SM count of the current stream's
partition (a green context's, or the whole device's) from the driver, which
compiles nothing. `plan()` and the runner's construction must run outside CUDA
Graph capture.

## Batch indexer over a paged cache

`inference.msa_v2.indexer.BatchIndexerWithPagedKVCacheWrapper` takes 16 index query heads
of 128 channels each, sharing one index key head in a paged compact NVFP4 cache.
It supports any number of query rows per request (including zero), mixed decode,
verify and prefill chunks in one batch, and KV lengths up to 1M tokens. The default `kv_format="q8kv4"` takes
E4M3 index Q; `kv_format="q4kv4"` takes BF16 index Q and supports the same
query lengths. Its row windows keep requests of at most 16 queries (decode and
verify) apart from longer ones (extend and prefill), so a Q4KV4 window may end
at such a class boundary as well as at the score budget.

- Constructor: `BatchIndexerWithPagedKVCacheWrapper(*, kv_format="q8kv4", scale_order="split",
  use_fp16_score=False, init_blocks=1, local_blocks=9, q4_options=None, workspace=None)`. A row with `V`
  visible blocks always selects its first `init_blocks` and last
  `local_blocks` blocks (sglang's forced blocks; the defaults are the M4
  checkpoint's `sparse_init_block` / `sparse_local_block`) and fills the rest
  of its 128 slots by score. `local_blocks >= 1` (the row's own block), at
  most 128 forced blocks in all. `workspace` optionally shares the score
  surface and Stage A buffers across wrappers that run serially on one stream
  (such as per-bucket CUDA Graphs).
- `plan(cu_seqlens_q, seq_lens, page_table, *, max_kv_len=None, sm_scale=None,
  max_score_bytes=None)`, outside CUDA Graph capture. `cu_seqlens_q` is the
  host `[B + 1]` row offsets (the only metadata read on the host), `seq_lens`
  the device `[B]` int32 KV length of each request including its current
  queries, `page_table` the device `[B, max_pages]` int32 map of 128-token
  pages. `max_kv_len` (default: the page table's capacity, at most 1M) sizes
  the score surface; `max_score_bytes` (default 1 GiB) bounds the score surface
  held at once, and larger steps are selected in consecutive row windows.
  Replanning with the same `cu_seqlens_q`, page-table shape, `max_kv_len`,
  `sm_scale` and `max_score_bytes` refreshes the plan in place, so captured
  Graphs stay valid while `seq_lens` and the page table change. A plan
  (including `plan_ragged`) rewrites the device tables and workspace that the
  previous plan's runs read: call it on the stream of those runs, or after they
  complete.
- `plan_ragged(batch_size, max_rows, max_q_len, page_table, *, max_kv_len=None,
  sm_scale=None, max_score_bytes=None)` and `refresh_ragged(cu_seqlens_q=None,
  seq_lens=None, page_table=None, *, q_lens=None, prefix_lens=None, num_reqs=None)`
  (plus `refresh(seq_lens, page_table=None)` for static query layouts): fixed-capacity
  dynamic ragged plans whose per-request query counts (`0 <= q_b <= max_q_len`)
  and active query rows (`cu_seqlens_q[B] <= max_rows`) vary on the device across
  replays without host reads (`refresh` and `refresh_ragged` are CUDA-Graph capturable,
  and `wrapper.topk_length` is populated immediately on `plan` / `refresh` /
  `refresh_ragged`). Ghost rows past `cu_seqlens_q[B]` emit `-1` indices and
  `topk_length = 0`.
- `run(q, k_cache, k_scale)` per layer: contiguous 16-byte-aligned index Q
  `[total_q, 16, 128]` (any storage address per call or CUDA Graph private-pool
  pointer after eager warmup of the execution path; new KV buffers with
  compatible layouts are also accepted during capture), E4M3 for Q8KV4 or
  BF16 for Q4KV4;
  packed centers `k_cache` `[pages, 32, 64]` uint8 and their E4M3 scales in
  the split order `[pages, 2, 32, 4]` uint8 (construct with
  `scale_order="natural"` for `[pages, 32, 8]`), each with any 16-byte-multiple
  page stride. It returns plan-owned `topk_indices` `[1, total_q, 128]` (each
  row's blocks ascending, the local block last, `-1` padding) and
  `topk_length` `[1, total_q]` = `min(visible blocks, 128)`, rewritten by the
  next `run`. `run` makes no host synchronization or allocation.
- `validate_metadata(k_cache=None)` checks `seq_lens` and the page coverage
  (one host synchronization, outside capture). With `MSA_V2_DEBUG_VALIDATE=1`
  (read once at import; off by default), `plan`, `refresh` and `refresh_ragged`
  run the same check outside CUDA Graph capture.

Q4KV4 quantizes each head of BF16 Q into NVFP4 with one E4M3 scale per 16
channels, using the sglang Q4K4 recipe with global scale 1. Quantization is
part of every `run()`. Products accumulate in FP32; selection follows the
same forced-block and score-storage rules as Q8KV4, without LSE. It is
checked against the independent Q4 oracle within the score tolerance;
bitwise agreement with sglang's selected set is not required for ties or
near ties within that tolerance.

```python
from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper

indexer = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")
indexer.plan(cu_seqlens_q, seq_lens, page_table, max_kv_len=max_kv_len)
topk_indices, topk_length = indexer.run(q_bf16, k_cache, k_scale)
```

## Usage

```python
import torch

from inference.msa_v2.indexer.q8kv4 import InferenceIndexerRunner

runner = InferenceIndexerRunner(
    q_len=8,
    kv_len=current_kv_len,
    device=q.device,
    q_capacity=16,
    kv_capacity=max_request_kv_len,
)

topk_idx, topk_length = runner.run(q, k_packed, k_scale)
torch.cuda.synchronize(q.device)
runner.close()  # after all launches and Graphs have completed
```

For compact Q8KV4, `run()` takes `(q, k_packed, k_scale)` with optional
`sm_scale`. Each logical block of 16 original tokens has four key
centers, so a logical 128-token page stores 32 rows: packed keys have shape
`[pages, 1, 32, 64]` and scales `[pages, 1, 32, 8]`. Lengths and TopK IDs
remain in original-token units. Keys must follow contiguous logical page order;
this single-request interface does not accept a page table.

The compact Q8KV4 runner uses Zero LSE: it accepts no `alpha` or
`beta`. Each block score is the maximum over its four centers and sixteen
query heads of the scaled query-center product. A block is visible when its
first original token is visible, and all four of its centers then count.
Dense score/staging buffers are implementation details, not additional public
outputs.

The runner computes scores in FP32 and accepts the
keyword-only `use_fp16_score=False`; `True` rounds each final block score once
to FP16 and selects on those stored values, still preferring smaller block IDs
on ties.

## Q8KV4 lifetime

- `q_capacity` / `kv_capacity` fix the backing storage. `plan()` does not
  reallocate within capacity. Repeating the same valid shape is a no-op that is
  also allowed during capture; a rejected shape leaves the Runner unplanned
  until a plan succeeds. Wait for prior work to finish before changing shape.
- Before CUDA Graph capture, call `run()` once with the same tensors on the
  capture stream. Construction/`plan()` and the first `run()` must be ordered
  on one stream or explicitly by the caller. Then keep tensor storage and
  layout stable; after changing shape, warm up and capture again.
- Use a distinct Runner for each concurrent request, stream, or Graph. Keep it
  alive until that work and its Graphs finish; `close()` does not synchronize.
- `run()` returns workspace views that a later call may overwrite.

The Q8KV4 runner uses `Hq=16`, `Hkv=1`, head dimension 128, block size 16, and
TopK 128; `q_len` must be positive and at most `kv_len`, and `kv_len` is limited
to 524288. A query row that sees fewer than 128 blocks returns all of them
(`topk_length` below 128, -1 padding).

## Validation

The compact index cache contract is validated by the public-call tests in the
[test guide](../../../tests/inference/msa_v2/indexer/README.md#compact-index-cache-correctness).

## Upgrade and warmup

This preprocessing reorganization invalidates the existing MSA v2 AOT cache.
After upgrading, run an eager warmup for each required execution path before
CUDA Graph capture or serving traffic; the first run may compile kernels.

Shared request metadata preparation is documented in
[MSA v2 request metadata](../metadata/README.md).
