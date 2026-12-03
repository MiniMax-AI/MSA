# MiniMax-M3.1 high-TPS decode

[简体中文](README.zh-CN.md)

This package provides model-level decode paths for MiniMax-M3.1 on one NVLink
node: Attention data-parallel DP2 x TP4 (TP4 inside each data-parallel group)
and MoE TP8. A `mega` prefix marks a single-kernel implementation of a module;
packages without a label are non-mega (chains of stage kernels). Superseded
implementations are kept unchanged under `deprecated/` for comparison.

| Package | Contents |
| --- | --- |
| [`attention`](attention/README.md) | Public Attention API (`create_attention_runner`, weights, cache, buffers, plans, TP4 context) shared by every Attention backend, and the non-mega TP4 decode Attention (the default `backend=None`: a chain of stage kernels per call), 1–32 requests per call: one extension per request-count range (`csrc/attention/b1_2`, `b3_8`, `b9_12`, `b13_16`, `b17_24`, `b25_32`) |
| `mega_attention` | Single-kernel TP4 decode Attention, backend `mega`, 1–32 requests per call: one extension per request-count range (`csrc/mega_attention/b1_2` for 1–2 requests, `b3_8` for 3–8, `b9_12` for 9–12, `b13_16` for 13–16, `b17_32` for 17–32) |
| [`mega_moe`](mega_moe/README.md) | Single-kernel q=8 MoE TP8 for attention DP2 x TP4, 1–64 requests per call (at most 32 per data-parallel group): one extension per request-count range (`csrc/mega_moe/b1` for 1 request, `b2` for 2 (one per group), `b3_4` for 3–4, `b5_16` for 5–16, `b17_64` for 17–64), and an optional locality-domain variant of `b17_64` (`b17_64_ld`, 17–64 requests) for routed weights placed by expert on the two dies |
| [`mega_draft`](mega_draft/README.md) | One-launch TP4 DSpark draft backbone (seven-row draft block, five layers) |
| [`mega_dense_mlp`](mega_dense_mlp/README.md) | Single-kernel q=8 dense-layer MLP TP8 (layers 0-2) for attention DP2 x TP4, 2–64 requests per call (at least one and at most 32 per data-parallel group): one extension per request-count range (`csrc/mega_dense_mlp/b2`, `b3_4`, `b5_16`, `b17_32`, `b33_64`) |
| [`mega_draft_batch`](mega_draft_batch/README.md) | One-launch TP4 DSpark draft backbone of 1–32 requests per call: one extension per request-count range (`csrc/mega_draft_batch/b1`, `b2_4`, `b5_16`, `b17_32`) |
| [`moe`](moe/README.md) | Non-mega q=8 MoE TP8 for attention DP2 x TP4 (a chain of stage kernels per call), 1 and 7–64 requests per call (at most 32 per data-parallel group), outputs bitwise equal to the mega MoE: one extension per request-count range (`csrc/moe/b1`, `b7_16`, `b17_32`, `b33_63`, `b64`) |
| [`decode_layer`](decode_layer/README.md) | Decode layer on eight GPUs, 1–64 requests per call: `module-pipeline` composes the TP4 Attention of each data-parallel group (non-mega or `mega`) with the MoE TP8 (mega by default, or non-mega); `whole-kernel` runs the deprecated whole-layer TP4 kernel |
| `common` | TP4 multicast workspace, plan metadata and the JIT cache location shared by the packages (host extension `_msa_v1_common_cpp`), and the host runtime shared by the two MoE kinds (`moe_runtime`) |
| `deprecated` | `common` (MegaKernel host extension `_msa_v1_m3_decode_cpp`, variant JIT and shared kernel headers), `attention_mega_v0` (backend `mega_v0`), `attention_composed`, `attention_composed_subgraph`, [`moe_tp4`](deprecated/moe_tp4/README.md), [`moe_tp8`](deprecated/moe_tp8/README.md), [`layer_tp4_mega`](deprecated/layer_tp4_mega/README.md), `layer_tp4_pipeline` (the former TP4 module pipeline: TP4 Attention + deprecated TP4 MoE) |

The decode paths use physical query capacity eight per request, hidden size
6144, sparse topK 16, and paged NVFP4 K/V/KI cache. An Attention call of the
non-mega (default) and `mega` backends (and of the deprecated `composed`
baseline) serves 1–32 independent requests; the mega MoE and the decode layer serve 1–64
requests per call over the two data-parallel groups (at most 32 per group). EP is not supported.
The non-mega MoE serves 1 and 7–64 requests per call. See the [Attention](attention/README.md),
[mega MoE](mega_moe/README.md), [non-mega MoE](moe/README.md) and
[decode layer](decode_layer/README.md) contracts for buffer shapes, weight layouts, and
backend-specific dependencies.

| Layer structure | GPUs | Attention backend | MoE | CUDA work per layer and rank |
| --- | --- | --- | --- | --- |
| `module-pipeline` | 8 | non-mega (default) | mega MoE TP8 | the group's Attention stage kernels, then one MoE kernel |
| `module-pipeline` | 8 | `mega` | mega MoE TP8 | two kernels |
| `module-pipeline` | 8 | `composed` (deprecated, baseline) | mega MoE TP8 | composed Attention operators, then one MoE kernel |
| `module-pipeline` | 8 | non-mega or `mega` | non-mega MoE TP8 (`moe_backend=None`) | the group's Attention kernels, then the MoE stage kernels |
| `whole-kernel` (deprecated) | 4 | Integrated | Integrated | one kernel; one request, logical Q=1–8 |

`create_decode_layer_context(group=..., group_id=...)` creates the two TP4
groups, their Attention contexts and the TP8 MoE context (`moe_backend="mega"` by default,
`None` for the non-mega MoE).
`create_decode_layer_runner(structure="module-pipeline", attention=..., moe=...)`
accepts the prepared runners of one layer (an `AttentionRunner` on the group's
TP4 context and a `MoeDp2Tp8Runner`); `runner.prepare(requests=(n_0, n_1),
q_len=8, ...)` binds one call and `plan.run()` returns the group's BF16 next
hidden rows `[8 n_g, 6144]`; see the [decode layer](decode_layer/README.md)
contract. `structure="whole-kernel"` instead takes
`DecodeLayerWeights(attention=..., moe=...)` and a mega-enabled
`MoeTpContext` and returns BF16 `next_hidden` from `plan.run()`. The
whole-kernel output is the `next_hidden` owned by the TP4 workspace; the
lower-level `deprecated.layer_tp4_mega.m3_decode_megakernel` return value is *not*
the layer output.
The one-kernel path processes eight physical rows and returns a view of the
last Q valid rows. For Q<8, set the leading `slot_mapping` entries to `-1`;
the corresponding leading `layer_input` rows are padding. All eight
`positions` entries must still index the supplied RoPE cache.

Prepare weights, TP4 communication, metadata, cache, and graph-stable buffers
outside capture. `runner.prepare(...)` binds one slot; `plan.run()` enqueues
only the selected CUDA work and updates the paged cache. The caller keeps
weights, plan, buffers, and TP4 context alive until graph destruction and
outstanding GPU work complete, then closes the context collectively. Do not
share a writable workspace between concurrent streams or graphs.

### Paged cache layout

`AttentionCache` (and the `k`/`v`/`indexer_k` operands of the Mega kernels)
holds `P` physical pages per component. `k`, `v`, and `ki` pages are
`[128,64]` packed E2M1 bytes (`[P,1,128,64]`; `ki` may also be `[P,128,64]`);
`k_scale`, `v_scale`, and `ki_scale` pages are `[128,8]` E4M3 bytes
(`[P,1,128,8]`; `ki_scale` may also be `[P,128,8]`). Rows are dense inside a
page. `stride(0)` is the page stride in bytes and may be any multiple of 16 in
`[dense page bytes, 2^40)` (dense page bytes: 8192 for data, 1024 for scales);
`k` and `v` additionally need a 32-byte multiple page stride and a 32-byte
aligned base (packed-FP4 TMA requirement). Strides are chosen
independently per component, so the caches may be views into larger per-page
slabs (for example one 18432-byte row holding k, k_scale, v, v_scale). Dense
tensors remain valid. The non-mega, `mega`, `mega_v0` and `whole-kernel` paths write only the new
rows selected by `slot_mapping` (slot = page·128 + row) and never touch bytes
between components. The `composed` backends still require dense tensors.
`inference.high_tps.msa_v1.common.paged_cache.validate_paged_cache` checks the six
cache views against this contract.

### Capacity-sized plans for CUDA graphs

The non-mega, `mega` and `mega_v0` Attention backends read the current KV length from
`plan_info.kv_segment_lens` on every call. Create the plan with the page-table capacity (up to 1048576 tokens),
then update that device tensor and the page mapping in place before replay.
Entries beyond the visible length are not read. All legal KV lengths and page
capacities reuse one compiled kernel for each static placement/diagnostic mode.
`mega_v0` defaults to `AttentionConfig(enable_placement=False)`, requiring canonical
hardware placement; enable it for non-canonical placement. The non-mega and `mega` backends
have no placement mode.
See the [Attention contract](attention/README.md) for failure handling and Graph mode changes.
Wave-balanced dispatch is disabled. Selection returns
the exact FP32 top 15 historical pages plus the local page, with page-ID tie
breaking and ascending valid IDs; short rows use `-1` padding.

One non-mega, `mega` or `mega_v0` Graph node can be replayed repeatedly on the same workspace,
including long/short KV switches. Calls sharing a workspace must be serialized.
Q=1–8 remains supported through physical eight-row padding; padded slots must
be `-1`. Attention weights may be updated in place after all in-flight calls
finish. Replacing their storage requires a new binding and Graph capture.

The whole-layer kernel retains its separate capacity-planning contract: build
its plan with `kv_len = C - 1`, where `C` is the page-table capacity, and update
the device length before execution. Its selected TopK order can differ between
capacity tiers. Unlike `mega_v0`, its workspace still requires at least two
distinct whole-layer nodes between repeated executions of the same Graph node;
a single-node repeated Graph is unsupported.

The package requires CUDA Toolkit 13.4 or newer with QMUL4 support,
PyTorch, TVM-FFI, Jinja2, and the repository CUTLASS submodule. The composed
Attention and MoE paths additionally require FlashInfer; see the
[TP4 MoE README](deprecated/moe_tp4/README.md). Import does not compile any backend: the non-mega
and `mega` Attention backends build their extension in `runner.prepare(...)` (a TP4 context for
several requests per call builds the one serving its largest call at creation), `mega_v0` and the
whole-layer kernel on their first call, each MoE kernel (mega or non-mega) when the first plan using it is
prepared. On a fresh installation, set `ALLOW_JIT=1` for that preparation or
call; later runs may reuse the compiled cache.

The [decode-layer test fixtures](../../../tests/inference/high_tps/msa_v1/decode_layer/fixtures.py)
contain complete tensor construction. After installing the backend dependencies, run the layer
check on eight GPUs and the deprecated whole-kernel entry check on four:

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.decode_layer.test_decode_layer --quick
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_decode_layer_entry --kv-len 8192 --active-experts 20
```
