# M3 Decode Attention

English | [简体中文](README.zh-CN.md)

The unified entry is `inference.high_tps.msa_v1.attention.create_attention_runner`. Its `backend` argument selects one of five backends with the same MiniMax-M3.1 decode Attention input and output contract:

| `backend` | Execution |
| --- | --- |
| `None` (default): non-mega | A fixed chain of stage kernels per call, from input normalization through post-attention norm, linked with programmatic dependent launch; 1–32 requests per call |
| `"mega"` | One kernel from input normalization through post-attention norm; 1–32 requests per call |
| `"mega_v0"` (deprecated) | One kernel from input normalization through post-attention norm, with selectable cluster placement |
| `"composed"` (deprecated) | Independent operators with Split-KV Attention, combine, and output quantization; 1–32 requests per call (the multi-request baseline) |
| `"composed-subgraph"` (deprecated) | Multiple kernels with fused cache postprocess, Cluster8 Attention/output quantization, and TP4/residual/postnorm tail |

The deprecated backends are kept unchanged for comparison.

## Mega and non-mega

The package provides two kinds of Attention kernels built from the same operations (input
RMSNorm and MXFP8 quantization, the QKV/indexer projection, head norms, RoPE and the NVFP4 cache
writes, indexer scoring and TopK 16, sparse attention, the output projection, the TP4 exchange,
residual and post-attention norm). The default, unlabeled kind (`backend=None`) runs them as a
fixed chain of stage kernels per call; `backend="mega"` runs them inside one kernel per call. Both
kinds serve 1–32 requests per call with the same weights, cache, buffers, plans, TP4 context and
validation, meet the same numerical contract, and are deterministic run to run; they do not
promise bitwise equal outputs to each other. Each kind compiles one extension per range of
request counts on the first call of a count in that range: 1–2, 3–8, 9–12, 13–16, 17–24 and 25–32
for the non-mega kind; 1–2, 3–8, 9–12, 13–16 and 17–32 for `mega` (both of its variants).
An extension is keyed by its range of request counts (its source tree), not by the exact count:
its shared library holds a finite static set of kernel instances, one per request count of the
range, because the CTA role tables, the grids of the non-mega stage kernels and the arena layout
are compile-time functions of the request count. Changing the request count inside a range never
compiles anything. The 1–2 extension of `mega` holds two kernel designs, one for one request and
one for two, with their own CTA role tables (the one-request table has no room for the input-norm
work of two requests); they share the extension's compile and the call contract, and their
context-parallel rules differ (below).

```python
from inference.high_tps.msa_v1.attention import create_attention_runner, create_attention_tp_context

tp_context = create_attention_tp_context(group_id="decode-attention", max_tokens=8 * 32)
runner = create_attention_runner(weights=attention_weights, tp_context=tp_context)  # non-mega
mega_runner = create_attention_runner(
    weights=attention_weights, tp_context=tp_context, backend="mega"
)
```

The lower-level `create_attention_plan` entry point remains available; the MegaAttention kernel
entry `m3_decode_mega_atten` of `mega_v0` lives in `inference.high_tps.msa_v1.deprecated.attention_mega_v0.api`.

`AttentionConfig(enable_placement=False)` is the default for `mega_v0`; the lower-level
`m3_decode_mega_atten` accepts the same keyword. This mode requires canonical hardware
cluster placement. Concurrent GPU work can change placement; a mismatch reports
`M3_DECODE_CANONICAL_PLACEMENT_REQUIRED` and a CUDA launch failure. Use
`enable_placement=True` when non-canonical placement must be supported. After a launch
failure, terminate the TP worker group and recreate its CUDA contexts. The whole-layer
kernel retains its existing placement behavior. The non-mega and `mega` backends have no placement mode.

Placement and diagnostic-timeout modes select separate compiled kernels. Choose and warm up
the mode before Graph capture; changing it requires a new runner/plan and Graph capture.
Within each static mode, all supported KV lengths and page capacities reuse one compiled
kernel, with one kernel launch per call (`mega`, `mega_v0`) or one fixed chain of stage-kernel
launches per call (non-mega). A workspace may be shared sequentially across modes.

`AttentionPlan.run()` returns `(attention_residual, post_attention_norm)`, both BF16 `[Q,6144]`. Physical input and output storage remains eight rows; the final Q rows are valid. Create `plan_info` for eight physical query rows, including when Q<8. For Q<8, set the leading `8-Q` slot mappings to `-1`; these padded rows must not update the cache. The caller owns consistency of token positions, slot mapping, and causal lengths. Compact Q<8 input storage is not accepted.

## Multiple requests per call

The non-mega and `mega` backends (and the deprecated `composed` baseline) serve B = 1–32
independent requests in one call; `mega_v0` and `composed-subgraph` serve one. Each request owns eight physical rows
with its Q valid tokens at the tail: request b occupies rows `8b .. 8b+7` of `layer_input`,
`positions`, `slot_mapping` (its leading `8-Q` rows at `-1`) and every row-indexed buffer
(`q`, `qi`, `output`, `kv_block_indexes`, `attention_residual`, `post_attention_norm`, all
`[8B, ...]`; `output_scale` holds `8192 * ceil(8B / 128)` bytes in the 128x4 layout). The
requests share the paged cache tensors; `kv_indices` and `indexer_page_table` hold one int32 row
per request (`[B, S]`). `create_batch_attention_plan(kv_segment_lens)` returns a `BatchPlanInfo`
whose device int32 `[B]` lengths every call reads, so they may be updated in place between
Graph replays; each length must stay within `[8, 128 S]`. `plan.run()` returns `[B, Q, 6144]`
views for B > 1.

Create the TP4 context with `create_attention_tp_context(backend=..., max_tokens=8 * B_max)`
(the same `backend` values as the runner; `None` is the default); calls on it serve at most
`B_max` requests. The non-mega and `mega` contexts reserve the TP4 workspace regions of the
multi-request kernels (and, for `mega`, of the context-parallel indexer mode below) and initialize
them once on every rank at creation, so the extension of the context's backend serving B_max
requests is compiled then. The non-mega, `mega` and
`mega_v0` backends use one TP4 communication layout: a context created for any of them serves
runners of all three (multi-request calls: non-mega and `mega`). Calls of either kind and of any
request count up to B_max may then share the context in any order, also inside one Graph,
provided every rank issues the same sequence of calls. A kernel that is enqueued between two
Attention calls with programmatic dependent launch must wait for its predecessor before it
completes, so that each Attention call starts after the previous one has finished.

The context also owns the kernel arenas: one arena per kernel kind and request count, created
zeroed by the first plan that uses it and holding that instance's call epoch, counters and per-call
intermediates. Every runner on the context uses them, so the arena memory does not grow with the
number of layers (runners). All runners on a context therefore share its writable storage (the TP4
workspace and the arenas; in the decode layer also the Attention buffers). This sharing is a
deliberate exception to the rule that plans do not share a writable workspace, and it is valid only
under the serialized-call contract above: every rank issues the same calls in the same order on one
stream or in one Graph. Separate contexts share nothing; calls that may run concurrently need
separate contexts.

`peer_mappings=True` additionally maps every peer rank's workspace allocation into each process
(`workspace.peer_ptrs`). On a `mega` context this enables the context-parallel indexer mode of the
mega kernels for 1–2, 3–8, 9 and 13–16 requests: a request with a long enough history (4608
history pages for one request per call, 12288 pages over both requests of a two-request call, 2048
pages per request at 3–9 and 13–16 requests) has its indexer pages scored over
the four ranks instead of one index head per rank; the ranks exchange the index queries and either
their local top-15 lists (3–8 and 13–16 requests) or the page scores (1, 2 and 9 requests, and
10–12 and 17–32 on the long variant) through a peer-exchange region of
the TP4 workspace. Shorter requests, every request of the other request counts (10–12 and 17–32)
on the default modules and every request on a context without peer mappings take the head-sharded
path; both paths produce bitwise identical outputs. The mode relies on the indexer key path being
identical on the four ranks, as in the TP-replicated production layout: `layer_input`,
`input_norm`, the KI rows of the projection with their scales, `ki_norm`, the KI cache with its
scales and both page tables. The decode layer and the serving integration create their `mega`
contexts with peer mappings.

`create_attention_runner(backend="mega", variant="long")` selects the long variant of the `mega`
backend: the long modules, whose every kernel instance compiles
the context-parallel indexer mode: the 9–12 tree built once more with `MEGA_ATTENTION_CP4=1`
(2048 history pages per request), the 17–32 tree built from its long source directory
(`csrc/mega_attention/b17_32_long`, 17–32 requests: one threshold for every request count, 2048
history pages per request, the build define `MEGA_ATTENTION_CP4_MIN_PAGES`; exchanging the page
scores); the long modules of the other trees are their default
modules. The default modules are unchanged. Which request counts compile the mode into the default
build is a tuning choice for B300: an instance that compiles it decides at run time between the
context-parallel and the head-sharded path, while the default instances for 10–12 and 17–32
requests contain only the head-sharded path, so a host that scores long requests of these counts
context-parallel keeps one graph per variant. Both variants run
on one context with peer mappings (the same workspace layout and mailbox protocol; the instances
the long variant builds keep their own arenas) and produce bitwise identical outputs. The variant serves a host
that keeps one graph per variant and picks per step, as the serving integration's two verify
graphs do: `mega_attention.long_variant_batches(device)` lists the request counts whose default
instance has no mode while the long one has (10–12 and 17–32), `mega_attention.long_rule(device, B)` is the
long module's rule (`cp4_rule(B)`: the history pages a request needs, per request or summed over
the call), and `mega_attention.selects_long(device, B, kv_lens)` applies both to a call's KV
lengths: a call with a request at or above the rule runs on the long modules, every other call on
the default modules. `tests.inference.high_tps.msa_v1.mega_attention.test_batch` covers both
variants on one context; `batch_benchmark.py --backends mega mega-long` and the decode-layer
benchmark's `mega-long` arm time them.

## Inputs and lifecycle

Per request, requires Q=1–8, TP4, hidden=6144, 16 Q heads, 1 KV head, head_dim=128, page_size=128, and TopK=16. The query buffers use FP8 E4M3 `[8,16,128]`; K/V/KI caches use NVFP4 packed uint8 `[pages,1,128,64]` with one FP8 scale per 16 values. The non-mega, `mega` and `mega_v0` backends also accept page-strided cache views (see the [root README](../README.md#paged-cache-layout)); the composed backends require dense tensors. `layer_input` is contiguous BF16 `[8,6144]`; projection/OProj weights use 128×4-swizzled MXFP8 scales. `composed` uses Split-KV with eight splits; `composed-subgraph` uses an in-kernel Cluster8 combine. The output is written to caller-provided BF16 `[8,6144]` buffers. The non-mega and `mega` backends check these shapes, dtypes, strides and alignments once in `runner.prepare(...)` and require their output buffers not to overlap each other or the inputs.

Create weights and a TP4 context outside CUDA Graph capture, then bind each slot's existing cache, metadata, and preallocated buffers with `runner.prepare(...)`. Preallocate the outputs and warm up each path before capture; the runner does not deliberately allocate or prepack in `plan.run()`. `AttentionWeights`, `AttentionCache`, `AttentionBuffers`, and `ComposedBuffers` define the required tensors. `ComposedBuffers` is only needed by the two multi-kernel backends. The [backend test](../../../../tests/inference/high_tps/msa_v1/attention/test_backends.py) shows complete allocations and calls.

```python
from inference.high_tps.msa_v1.attention import create_attention_runner, create_attention_tp_context

tp_context = create_attention_tp_context(
    backend="composed-subgraph", group_id="decode-attention"
)
runner = create_attention_runner(
    weights=attention_weights, tp_context=tp_context,
    backend="composed-subgraph",
)
plan = runner.prepare(
    q_len=q_len, layer_input=layer_input, positions=positions,
    slot_mapping=slot_mapping, cos_sin_cache=cos_sin_cache,
    cache=attention_cache, buffers=attention_buffers, plan_info=plan_info,
)
attention_residual, post_attention_norm = plan.run()
# Close tp_context collectively after Graphs and outstanding GPU work finish.
```

All tensors reside on the rank-local CUDA device, selected before calling. All four ranks must create compatible TP4 contexts collectively. Prepare metadata and outputs, then warm up and capture the Graph. Calls may modify K/V/KI cache and outputs; the operator never modifies weights. After all in-flight calls finish, the non-mega, `mega` and `mega_v0` backends permit in-place updates of directly consumed weights and scales, consistently across TP ranks. Replacing storage requires a new plan and Graph capture. Graph input/output addresses remain stable. Calls sharing a workspace must execute sequentially. Destroy Graphs and wait for outstanding GPU work before calling `tp_context.close()` collectively.

The non-mega, `mega` and `mega_v0` backends use the same low-latency TP4 mailbox collective (inside the single kernel, or in the output-projection and final stage kernels of the non-mega chain), so one TP4 context can serve all three. Each rank's OProj output is rounded to BF16, summed in FP32 in rank order, and added to the residual before BF16 rounding and FP32 RMSNorm. Negative-zero communication values are canonicalized to positive zero. There is no alternate NVLS reduction backend for them; CUDA multicast and a single-node NVLink-connected TP4 group are still required. The context allocates and initializes communication storage outside capture. Never reset or reuse that storage while any rank has outstanding work, and use ordinary completion dependencies between complete Attention calls.

To check the reduction rounding contract, cache isolation, and repeated Graph execution:

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.attention_mega_v0.test_mailbox --output /path/to/results
```

The multi-kernel backends additionally require a compatible MiniMax MSA Q8KV4 Python package and FlashInfer with MXFP8 GEMM, quantization, and TP4 AllReduce fusion. They are imported lazily, so the non-mega, `mega` and `mega_v0` backends do not depend on either package at runtime. `AttentionConfig(enable_pdl=True)` enables supported producer launches of the composed backends; PDL is disabled by default there (the non-mega chain always links its stage kernels with programmatic dependent launch). `AttentionConfig(wait_timeout_s=...)` bounds the cross-CTA and cross-rank waits of the non-mega, `mega` and `mega_v0` kernels. A stuck wait reports `attention wait timeout` (non-mega) or `mega attention wait timeout` (`mega`), with the rank, CTA and wait site, or `M3_DECODE_WAIT_DEADLINE` (`mega_v0`), and traps; the timeout is diagnostic and does not recover the CUDA context (see the [MegaKernel README](../deprecated/layer_tp4_mega/README.md)).

See the [root README](../../../../README.md) for build instructions. To exercise all four backends with generated test inputs on four GPUs:

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.attention.test_backends --q 8 --kv-len 8192
```

The `mega` backend's correctness suite (references for every output, determinism, CUDA Graph replay with runtime KV-length changes, alternation with `mega_v0` on one context) and its CUDA Graph latency against `mega_v0`:

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.mega_attention.test_mega_attention
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m benchmarks.inference.high_tps.msa_v1.attention.benchmark
```

Calls of 1–32 requests (every request against the references, every request count, mixed KV
lengths, alternation of every extension on one context, CUDA Graph replay with per-request
KV-length changes) on the non-mega backend, also interleaved with `mega` calls on one context and
in one Graph, and on the `mega` backend; then their cold-L2 CUDA Graph latency (non-mega, `mega`
and the `composed` baseline with automatic split counts, `--backend` selects a subset):

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.attention.test_batch
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.mega_attention.test_batch
COMPOSED_KV_SPLITS=auto ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 \
    -m benchmarks.inference.high_tps.msa_v1.attention.batch_benchmark \
    --batch 1 2 4 8 16 32 --kv-lens 2048 32768 1048576 --neighbor-mb 256 --output result.json
```

`--neighbor-mb 256` streams 256 MB through L2 after every call under an evict-first policy, as the
layer's MoE streams its weights between two Attention calls, and subtracts the stream's own time.
The decode-layer benchmark measures Attention in the real layer chain.
