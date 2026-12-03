# MSA v2 Inference Attention

[简体中文](README.zh-CN.md)

## Features and environment

MSA v2 inference attention uses 128 query heads and one KV head, with 256 channels
for Q and K and 192 for V. The batch wrapper supports decode, verify, extend and
prefill over paged or flat Q8KV8/Q8KV4 caches. Separate interfaces support
variable-length prefill for both formats.
Q8KV4 requires CuTe DSL >=4.8.1, defaults to the cu13 backend, and supports SM100 and
SM103. Runtime validation uses GB300/SM103; SM100 compilation checks and GPU
runtime acceptance are reported separately. These CuTe DSL Q8KV4 interfaces
do not depend on the MSA v1 CUTLASS C++ prefill toolchain.

```bash
python -m pip install 'nvidia-cutlass-dsl[cu13]>=4.8.1'
```

## Public interfaces

Import from `inference.msa_v2.attention`:

| Interface | KV format and layout |
|---|---|
| `BatchAttentionWithPagedKVCacheWrapper` | E4M3 Q, E4M3 or packed NVFP4 KV, paged or flat; any per-request Q, mixed in one batch, plus CUDA-Graph-capturable `refresh` and `plan_ragged` / `refresh_ragged` (E4M3 paged) |
| `BatchPrefillWithRaggedKVCacheWrapper` | Packed NVFP4, flat; genuine variable Q/KV lengths |
| `sparse_attn_fp8_prefill_func` | E4M3 Q and KV, variable-length prefill |

The two wrappers have no constructor arguments. `plan()` returns `None`; `run()`
returns a BF16 tensor, or the same `out` object when supplied. The batch wrapper also returns MXFP8 output and scales on SM103 paged prefill with caller-owned scales, or
when `emit_mxfp8=True` and `out=None` on an unsplit Q8KV8 paged decode plan. Paged plans
default to `kv_dtype=torch.float8_e4m3fn`.

### Batch attention (any query lengths)

`BatchAttentionWithPagedKVCacheWrapper` accepts E4M3 Q shaped `[total_q, 128, 256]`
for decode, verify, extend and prefill. One plan takes a batch
of requests with any query length each (0, 1, odd, a verify window or a prefill
chunk, mixed in one batch) and chooses the kernel from the batch shape; the caller
never states whether a step is decode or prefill. `run()` takes the TopK that
`inference.msa_v2.indexer.BatchIndexerWithPagedKVCacheWrapper.run` returns as it is.

```python
import torch
from inference.msa_v2.attention import BatchAttentionWithPagedKVCacheWrapper

wrapper = BatchAttentionWithPagedKVCacheWrapper()
# Once per step: host cu_seqlens_q, device seq_lens and page_table.
wrapper.plan(cu_seqlens_q, seq_lens, page_table, kv_dtype=torch.uint8, max_kv_len=max_context)
for layer in layers:
    # Once per layer with that layer's indexer TopK.
    layer.out = wrapper.run(
        layer.q, layer.kv_cache, layer.topk_indices, layer.topk_length,
        kv_scale=layer.kv_scale, out=layer.out,
    )
```

`plan(cu_seqlens_q, seq_lens, page_table=None, *, cu_seqlens_k=None,
kv_dtype=torch.float8_e4m3fn, sm_scale=None, max_kv_len=None,
topk_mode="paged_logical", num_kv_pages=None, total_k=None)`, outside CUDA Graph
capture:

- `cu_seqlens_q`: host (CPU) int32 `[B+1]` query offsets, starting at 0 and
  non-decreasing. Plans read only such caller-provided host metadata and never
  read device tensors back to the host.
- `seq_lens`: device int32 `[B]`, the KV length of each request including its
  current query tokens (`0 <= q_len <= seq_len`; bottom-right causal).
- `topk_mode`: `"paged_logical"` (default: `topk_indices` holds per-request
  logical 16-token block IDs resolved via `page_table` or `cu_seqlens_k`),
  `"global_blocks"` (`kv_cache` is a pool of `num_kv_pages` 128-token E4M3 pages
  and `topk_indices` holds direct pool block IDs `0 .. num_kv_pages * 8 - 1`;
  query `BatchAttentionWithPagedKVCacheWrapper.supports_topk_mode(...)` first),
  or `"row_packed"` (each query row owns 128 packed 16-token E4M3 blocks and
  `run()` accepts either explicit slot indices `[0, 128)` with `topk_length` or
  per-slot block tags `slot_block_ids` with `-1` empty markers, `topk_length=None`,
  and optional `row_seq_lens`).
- For `topk_mode="paged_logical"`, pass either `page_table`, a device int32
  `[B, max_pages]` map of 128-token pages, or `cu_seqlens_k`, host (CPU) int32
  `[B+1]` offsets of one contiguous KV sequence per request in a flat cache; pass
  exactly one.
- `kv_dtype`: `torch.float8_e4m3fn` (Q8KV8) or `torch.uint8` (packed NVFP4, Q8KV4).
- `sm_scale`: default `1/16`.
- `max_kv_len` (paged plans): bounds every request's KV length, by default the
  page table's capacity; it sizes the plan's workspaces. Pass the serving context
  length.
- `total_k` (optional host integer): an upper bound on this step's KV lengths
  summed over the requests, each rounded up to 128-token pages. Only a Q8KV4
  paged plan that runs the prefill kernels uses it, to size its workspace (see
  [Q8KV4 prefill numerics and workspace](#q8kv4-prefill-numerics-and-workspace));
  other plans ignore it. It must be a positive integer of at least the step's
  query rows.

See [Lifecycle and CUDA Graphs](#lifecycle-and-cuda-graphs) for the conditions for refreshing a paged plan in place.
`plan_ragged` / `refresh_ragged` also support `topk_mode` and device-side `q_lens`
with `seq_lens` or `prefix_lens` and optional `num_reqs` (also available via `prepare_ragged_metadata`).

`run(q, kv_cache, topk_indices, topk_length=None, *, kv_scale=None, row_seq_lens=None,
out=None, emit_mxfp8=False, mxfp8_scale_layout="col_major", out_scale=None)` per layer accepts E4M3 or
BF16 `q` (BF16 is clamped and converted to E4M3 into a plan-owned workspace buffer) and
returns the BF16 output `[total_q, 128, 192]` (or,
when `emit_mxfp8=True` and `out=None` on an unsplit Q8KV8 paged decode plan, a
plan-owned `(out_fp8, out_scale)` tuple of E4M3 `[total_q, 128, 192]` and
TMA-aligned column-major packed UE8M0 group-32 int32 scales `[total_q, 192]`
with stride `(1, ceil_div(total_q, 4) * 4)`).
`mxfp8_scale_layout` selects the scale layout and is ignored unless `run()` returns
the `(out_fp8, out_scale)` tuple; any other value than `"col_major"` or `"swizzled_128x4"` raises
`ValueError` when MXFP8 output is produced. With `"swizzled_128x4"`, `out_scale` is
instead a flat `uint8` tensor of `ceil_div(total_q, 128) * 192 * 512` bytes in the
128x4 block-scale layout: each 128-row by 4-group tile occupies 512 bytes, tiles are
ordered row tile first and then group quad (`group // 4`, 192 per row tile), and inside
a tile the byte of row `r` and group `g` sits at
`(r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4`. Padding rows are zero. `out_fp8` and
the scale values are identical in both layouts. The tuple is plan-owned (one buffer set
per layout) on unsplit decode and is overwritten by the next `run()` of that layout.

On SM103 Q8KV8 paged prefill, pass `emit_mxfp8=True` and a caller-owned `out_scale` to return
`(out_fp8, out_scale)`. The optional `out` is contiguous E4M3 of shape `[total_q, 128, 192]`.
Scale storage follows the selected layout above and may be a view into a larger allocation.
A column-major view may start at any 16-byte-aligned row offset. Only active rows are written, and an empty batch returns empty output and the supplied scale buffer without launching the kernel. With `out_scale=None`, prefill returns BF16.

| Tensor | Q8KV8 (`kv_dtype=torch.float8_e4m3fn`) | Q8KV4 (`kv_dtype=torch.uint8`) |
|---|---|---|
| `q` | E4M3 `[total_q, 128, 256]` | E4M3 `[total_q, 128, 256]` |
| Paged `kv_cache` | E4M3 `[physical_pages, 128, 256]` | uint8, as in the [Q8KV4 data contract](#q8kv4-data-contract) |
| Flat `kv_cache` | E4M3 `[total_kv, 1, 256]` | uint8 `[total_kv, 1, 128]` |
| `kv_scale` | not used | E4M3, as in the Q8KV4 data contract |
| `topk_indices` / `topk_length` | int32 `[1, total_q, 128]` / `[1, total_q]` | same |
| `out` | BF16 `[total_q, 128, 192]` | same |

- TopK tensors are contiguous, `topk_indices` 16-byte aligned. TopK holds
  request-local logical 16-token block IDs with `topk_length` in 0..128; live
  blocks are unique, causal and unordered, with the row's local block last. These
  contents are a caller contract: invalid TopK is undefined behavior.
  `wrapper.validate_metadata(topk_indices, topk_length, kv_cache=None, kv_scale=None)`
  checks them and the plan's lengths outside capture (one D2H read); on a paged
  plan, passing the cache also bounds the selected pages by its page count. With
  `MSA_V2_DEBUG_VALIDATE=1` (read once at import; off by default) every `run()`
  outside CUDA Graph capture runs the same checks first.
- Q8KV8 paged: Q and `out` are contiguous and 128-byte aligned; the KV cache is
  read in place through the page table and may be a view with strides
  `(page_stride, 256, 1)`, `page_stride` a multiple of 16 bytes and at least one
  page, with a 16-byte-aligned base. Q8KV8 flat follows `sparse_attn_fp8_prefill_func`
  below. Q8KV4 follows the [Q8KV4 data contract](#q8kv4-data-contract).
- Omitting `out` returns a plan-owned output that the next call overwrites, except
  for a flat Q8KV8 plan, where each call then allocates its output; pass `out` there.
- `run()` neither reads device metadata back to the host nor synchronizes. Before
  CUDA Graph capture, complete an eager call with each KV-cache layout the Graph
  will use (back-to-back pages or a strided page view). The
  [lifecycle rules](#lifecycle-and-cuda-graphs) below apply.

### Q8KV8 flat/varlen prefill

```python
from inference.msa_v2.attention import sparse_attn_fp8_prefill_func

result = sparse_attn_fp8_prefill_func(
    q, kv, topk_indices, topk_length=topk_length,
    cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
    softmax_scale=1 / 16, out=out,
)
```

Q and KV are E4M3 with shapes `[total_q, 128, 256]` and `[total_kv, 1, 256]`.
Output is BF16 `[total_q, 128, 192]`; V uses the last 192 KV columns. TopK contains
request-local 16-token block IDs with shape `[1, total_q, 128]` and explicit
lengths `[1, total_q]`. Multiple requests, genuine variable lengths, and
bottom-right causal masking are supported. Live blocks remain unordered and
unique, with the local block last; inactive TopK suffixes are ignored.

On SM103, total Q and KV prefix lengths automatically select the small-Q
implementation without extra call parameters: four KV splits per query row for
total Q <=32 when the mean KV prefix per request is at least 2048 tokens, and
one CTA per query row for any other total Q <=128. Other cases, SM100, and
`return_lse=True` use general prefill. Q/KV/out require
canonical contiguous strides and at least 16-byte alignment; 128-byte alignment
enables the small-Q implementation. Complete compilation in an eager call
before CUDA Graph capture.

### Q8KV4 flat/varlen prefill

```python
from inference.msa_v2.attention import BatchPrefillWithRaggedKVCacheWrapper

wrapper = BatchPrefillWithRaggedKVCacheWrapper()
# Once per step: host (CPU int32) cumulative lengths; nothing is read back from the device.
wrapper.plan(cu_seqlens_q_cpu, cu_seqlens_k_cpu, sm_scale=1 / 16)
for layer in layers:
    layer.out = wrapper.run(
        layer.q, layer.packed_kv_cache, layer.topk_indices, layer.topk_length,
        kv_scale=layer.kv_scale, out=layer.out,
    )
```

`kv_scale` is keyword-only: required for Q8KV4 and rejected for Q8KV8.
`plan()` builds its metadata and workspace on `device` (keyword-only, the
current CUDA device by default). It copies the host offsets before it returns,
so the caller may reuse or overwrite them at once. Callers that passed device
`cu_seqlens_q`/`cu_seqlens_k` to earlier versions pass host (CPU int32) copies
now; a device tensor raises `ValueError`. The flat wrapper selects an eligible native
path automatically. Callers do not supply backend or workspace parameters. As for paged decode, TopK
contents are a caller contract;
`wrapper.validate_metadata(topk_indices, topk_length)` checks them outside
capture with one D2H read, as does every `run()` under `MSA_V2_DEBUG_VALIDATE=1`.

### Q8KV4 prefill numerics and workspace

Every Q8KV4 run that takes a prefill kernel, flat or paged, first dequantizes
the plan's whole KV to E4M3 (as in the [Q8KV4 data contract](#q8kv4-data-contract))
into a plan-owned workspace, then runs the Q8KV8 prefill on it, including the
SM103 small-Q launches selected as for `sparse_attn_fp8_prefill_func`. Its
output follows the Q8KV8 prefill numerics on the dequantized KV; the decode
kernels dequantize inside their own pipeline and are unchanged. The
conversion covers every token of the plan's KV whatever TopK selects (flat:
`total_k` tokens; paged: every page below `seq_lens` of each request with query
rows), so short queries over long KV pay for the whole KV.

The workspace holds 256 bytes per token, rounded up to 128-token pages:

| Plan | Workspace tokens |
|---|---|
| Flat prefill | `total_k` of `cu_seqlens_k` |
| Paged prefill without `total_k` | `active * max_kv_len` |
| Paged prefill with `total_k` | `min(total_k, active * max_kv_len)` |

`active` is the number of requests with query rows and `max_kv_len` is
rounded up to whole pages (the page-table capacity by default). Pass
`total_k` to paged plans whenever the step's total KV is known: without it,
a step that mixes many short requests with a long one over a long page table
reserves a whole capacity per request. With `total_k`, every run packs the
live pages of the requests in request order on the device. The caller
guarantees that the step's KV lengths, each rounded up to whole pages, sum
to at most `total_k`; past it no write leaves the workspace, but the output
is undefined.

## Q8KV4 data contract

All tensors reside on the plan's CUDA device. The current configuration has
one KV head, 128 query heads, QK dimension 256 and V dimension 192.
V is dequantized KV channels `[64:256]`.

| Tensor | dtype | shape |
|---|---|---|
| `q` | E4M3 | `[total_q, 128, 256]` |
| Flat KV | uint8 | `[total_kv, 1, 128]` |
| Flat `kv_scale` | E4M3 | `[total_kv, 1, 16]` |
| Paged KV | uint8 | `[physical_pages, 1, 128, 128]` or `[physical_pages, 128, 128]` |
| Paged `kv_scale` | E4M3 | `[physical_pages, 1, 128, 16]` or `[physical_pages, 128, 16]` |
| `out` | BF16 | `[total_q, 128, 192]` |
| `topk_indices` | int32 | `[1, total_q, 128]` |
| `topk_length` | int32 | `[1, total_q]` |
| `page_table` | int32 | `[B, max_pages]` |
| `seq_lens` | int32 | `[B]`, final KV lengths including the current query chunk |
| `cu_seqlens_q` / `cu_seqlens_k` | int32 | `[B+1]`, cumulative lengths starting at zero; host (CPU) tensors for `plan()` |

- NVFP4 uses the low nibble for the even channel and the high nibble for the odd
  channel. Each 16-channel group shares one E4M3 scale. Dequantization clamps to
  ±448 and rounds to E4M3.
- Q, flat caches and output use canonical contiguous strides. Paged Q/out
  require 128-byte alignment. Paged KV and `kv_scale` are read in place and may
  be views with their own page stride: unit channel stride, a token stride equal
  to the row width (128 or 16 bytes), a page stride that is a multiple of 16
  bytes and at least one page (for example a component inside a wider per-page
  row), 16-byte base alignment, and at most 64 GiB spanned by each view. Flat
  Q/out and packed KV require at least 16-byte alignment. Use 128-byte
  alignment for Q/out when per-request Q is uniform in 1..16 and every KV
  segment is a positive multiple of 128, to support automatic decode; on SM103
  it also enables the small-Q prefill launches.
- Plan metadata must be contiguous. Planning copies it into canonical aligned
  storage, including canonical singleton strides.
- TopK contains request-local logical **16-token block IDs**, not physical page
  IDs. `topk_length` explicitly gives the valid count, from 0 to 128; padding
  values are ignored. Live blocks are unique, noncontiguous and unordered;
  the last entry must be the current query's local block.
- Causality is bottom-right aligned:
  `query_position = kv_len - q_len + query_idx`. Each request requires
  `0 <= q_len <= kv_len`, with a positive total query count. Empty TopK rows
  produce zero output.
- Paged access always uses `page_table`, including permuted, disjoint and shared
  physical pages.
- Q8KV4 requires `total_q < 2**31`. Flat plans additionally require
  `16 * total_k < 2**31`; paged plans require the referenced physical-page
  extent in tokens to be below `2**31`. Paged plans of mixed query lengths that
  run the prefill kernels address their E4M3 workspace in 32-bit token offsets:
  the workspace (see [Q8KV4 prefill numerics and workspace](#q8kv4-prefill-numerics-and-workspace))
  must be below `2**31` tokens.
- `sm_scale` defaults to `1/16` and must be positive and finite. Changing it or
  metadata requires replanning.
- Output must not overlap inputs or plan-owned buffers. Invalid dtype, shape,
  stride, alignment, metadata or lifecycle raises `TypeError`, `ValueError`
  or `RuntimeError`.

## Lifecycle and CUDA Graphs

`plan()` compiles and prepares memory; it cannot run during graph capture.
The plan owns independent metadata snapshots, default output and required
workspace, without retaining current-layer Q/KV/scales. Mutating caller
metadata does not update an existing plan. A failed replan leaves the wrapper
unplanned.

- Paged attention uses one `plan()` per step across all layers. On the same device, replanning with
  the same `cu_seqlens_q`, `kv_dtype`, `sm_scale` and `topk_mode` can refresh `seq_lens` in place.
  For `paged_logical`, keep the page-table shape, `max_kv_len` and `total_k` fixed. Page-table contents may change.
  For `global_blocks`, keep `num_kv_pages` fixed. Recapture after changing any of these conditions.
  With `plan_ragged()`, use `refresh_ragged()` to update metadata within the planned capacities and recapture if capacities change.
- Flat prefill: `plan()` runs once per step on the host cumulative lengths; the
  plan serves every layer of that step. Every replan requires a new capture.

A plan that runs the decode kernels (Q8KV8 or Q8KV4) chooses how many CTAs
serve each query row from its row count and the device's occupancy, which the
first such plan on a device queries; `plan()` therefore runs outside CUDA Graph
capture. The plan assumes that its process has the device to itself.

Flat Q8KV8 allocates a fresh output on every `run()` when `out` is omitted. Pass a preallocated `out` to reuse its storage.
On other paths, omitting `out` returns plan-owned buffers that subsequent calls can overwrite.

Before capture, warm up with the Q dtype, KV layout and output format the Graph will use.
`BatchAttentionWithPagedKVCacheWrapper` allocates a conversion buffer on the first call with BF16 Q.
Noncontiguous BF16 Q also requires a contiguous copy. When returning MXFP8, warm up each
`mxfp8_scale_layout` separately to allocate its output and scale buffers.

```python
wrapper.run(q, packed_kv_cache, topk_indices, topk_length, kv_scale=kv_scale, out=out)
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    wrapper.run(q, packed_kv_cache, topk_indices, topk_length, kv_scale=kv_scale, out=out)
graph.replay()
```

Graphs retain tensor addresses; updating Q/KV/scales/TopK at those addresses is
supported. A wrapper is single-flight: concurrent streams/graphs require
separate instances even with distinct outputs. Finish outstanding work before
replanning or releasing the wrapper. The current
CUDA device must match the plan device while running.

## Validation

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

The last command covers the batch attention wrapper: outputs against an
independent FP32 reference and against the flat prefill entry point, kernel selection,
metadata validation, CUDA Graph replay and empty rows.

Q8KV4 integration tests compare full small outputs against an independent FP32
reference, covering scales, genuine varlen, TopK/local boundaries, page
permutations, metadata/workspace ownership, repeated execution, graph data
refresh, invalid aliasing, failed replanning, compile reuse and extreme values.
They do not constitute full correctness acceptance across every production shape.

Q8KV8 correctness and performance use the [unified entry point](../../../tests/inference/msa_v2/attention/README.md),
with separate correctness/performance selections matching MSA v1 smoke/full counts.
Decode and prefill are each compared to a full FP32 reference using v1 output
tolerances. The default path and LSE-returning API are checked separately.

```bash
python tests/inference/msa_v2/attention/run_validation.py \
  --dtype q8kv8 --mode correctness --suite smoke --output /path/to/correctness.csv
python -m pytest tests/inference/msa_v2/attention/test_prefill_api_lifetime.py -q
```

The second command covers metadata, output reuse and split lifetime regressions.
It does not replace the unified entry point's full shape suite.

## Upgrade and warmup

Kernel changes, such as the Q8KV4 prefill running the Q8KV8 prefill kernel on
dequantized KV, invalidate the existing MSA v2 AOT cache. After upgrading, run
an eager warmup for each required execution path before CUDA Graph capture or
serving traffic; the first plan or run may compile kernels.

Shared request metadata preparation is documented in
[MSA v2 request metadata](../metadata/README.md).
