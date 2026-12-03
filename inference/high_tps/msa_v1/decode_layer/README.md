# Decode layer: Attention DP2 x TP4 feeding MoE TP8

English | [简体中文](README.zh-CN.md)

## Purpose

`inference.high_tps.msa_v1.decode_layer` runs one MiniMax-M3.1 sparse decode
layer (eight query rows per request) on one eight-GPU NVLink node for 1 to 64
requests per call:

| Stage | Ranks | Per call |
| --- | --- | --- |
| Attention | data-parallel group `g` = ranks `4g..4g+3` (TP4) serves its own `n_g` requests, `n_g` <= 32 | the [Attention](../attention/README.md) call of the group's requests: the non-mega kernels (`backend=None`) or the single-kernel `mega` backend |
| MoE | all eight ranks (TP8), `n_0 + n_1` <= 64 requests | one [mega MoE](../mega_moe/README.md) call (or the [non-mega MoE](../moe/README.md), 1 or 7 to 64 requests); each group receives its own requests' rows |

A call of two or more requests needs at least one request in each group; a call
of one request runs Attention on the group holding it only. The MoE reads the
group's Attention outputs `post_attention_norm` / `attention_residual` as its
hidden / residual without a copy, and the layer output (the group's next hidden
rows) is the next layer's input. The deprecated whole-layer TP4 kernel remains
available as `structure="whole-kernel"` (four GPUs, one request,
[`deprecated/layer_tp4_mega`](../deprecated/layer_tp4_mega/README.md)).

## Public API

```python
from inference.high_tps.msa_v1.attention import create_attention_runner
from inference.high_tps.msa_v1.decode_layer import create_decode_layer_context, create_decode_layer_runner
from inference.high_tps.msa_v1.mega_moe import create_moe_dp2tp8_runner

context = create_decode_layer_context(group=world8, group_id="decoder")  # every process, same order
runners = [
    create_decode_layer_runner(
        structure="module-pipeline",
        attention=create_attention_runner(weights=attention[l], tp_context=context.attention),  # or backend="mega"
        moe=create_moe_dp2tp8_runner(weights=moe[l], tp_context=context.moe),
    )
    for l in range(layers)
]
# One chain of plans per request layout (n0, n1); a rank of a group without requests passes no operand.
n_g = (n0, n1)[context.data_parallel_group]
plans, layer_input = [], step_input
for runner, cache in zip(runners, caches):
    operands = {}
    if n_g:
        operands = dict(layer_input=layer_input, positions=positions, slot_mapping=slot_mapping,
                        cos_sin_cache=rope, cache=cache, buffers=context.attention_buffers(n_g),
                        plan_info=plan_info)
    plan = runner.prepare(requests=(n0, n1), q_len=8, **operands)
    plans.append(plan)
    layer_input = plan.output
for plan in plans:
    hidden = plan.run()  # this group's [8 n_g, 6144] next hidden rows
```

- `create_decode_layer_context(*, group=None, group_id, attention_backend=None,
  moe_backend="mega", max_group_requests=32)` creates, collectively on every process of the default
  process group, the two TP4 process groups (`context.attention_group` is this
  rank's), this group's TP4 Attention context `context.attention` (sized for
  `max_group_requests` requests per call), the TP8 MoE context `context.moe` and
  one set of Attention buffers (`context.attention_buffers(n)`: views for a call
  of `n` requests). `attention_backend` is `None` or `"mega"` (either context
  serves runners of both the non-mega and the `mega` kernels) or the deprecated
  `"composed"`. `moe_backend` is `"mega"` (`context.moe` is a mega MoE context)
  or `None` (a non-mega MoE context, [`moe`](../moe/README.md)).
  `context.layer_output` is the MoE output every plan writes;
  `context.data_parallel_group` is `rank // 4`. Call `context.close()` on every
  rank after all graphs and GPU work have finished.
- `create_decode_layer_runner(structure="module-pipeline", attention=...,
  moe=...)` takes prepared runners of one layer: an `AttentionRunner` on
  `context.attention` and a `MoeDp2Tp8Runner` of the MoE kind of
  `moe_backend` on `context.moe`.
- `runner.prepare(*, requests, q_len, **attention_inputs)` binds one call:
  `requests` = `(n_0, n_1)`, `q_len` = 8, and the keyword operands of
  `AttentionRunner.prepare` (`layer_input`, `positions`, `slot_mapping`,
  `cos_sin_cache`, `cache`, `buffers`, `plan_info`) for this group's `n_g`
  requests; a rank whose group holds no request passes none. Every rank must
  prepare the same layouts in the same order; an invalid operand on any rank
  raises `ValueError` on every rank.
- `DecodeLayerPlan.run()` enqueues the group's Attention call (if any) and the
  MoE call on the current stream and returns `plan.output`. `plan.attention` and
  `plan.moe` are the two bound plans.
- `create_decode_layer_runner(structure="whole-kernel", weights=DecodeLayerWeights(...),
  tp_context=...)` is unchanged (deprecated; TP4 Attention weights, the deprecated
  TP4 MoE weights and a mega-enabled TP4 MoE context).

Changes from the TP4 module pipeline: `structure="module-pipeline"` now pairs a
TP4 Attention runner with the TP8 `MoeDp2Tp8Runner` instead of the deprecated
TP4 MoE runner; `prepare` takes the call's `requests` and serves `q_len = 8`
only (the MoE contract); it rejects `attention_config` / `moe_config`, which the
runners carry. The former pipeline (TP4 Attention + deprecated TP4 MoE, one
request) is `inference.high_tps.msa_v1.deprecated.layer_tp4_pipeline.ModulePipeline`.

## Data contract

- Request `b` of a group owns rows `8b..8b+7` of every row-indexed operand and
  page-table row `b` (see the [Attention contract](../attention/README.md));
  `plan_info` is `create_batch_attention_plan(kv_segment_lens)` of the group's
  `n_g` requests (or `create_attention_plan` for one).
- The four ranks of a group pass the same `layer_input`, positions, slots, page
  tables and KV lengths, and hold the same Attention TP shard as the matching
  rank of the other group with replicated norm gammas, so their Attention rows
  are bitwise identical (the MoE input contract). Each rank's caches hold its
  own KV head; the indexer key path (the KI cache with its scales, both page
  tables, the KI rows of the projection with their scales, `input_norm` and
  `ki_norm`) is identical on the four ranks, the TP-replicated layout the `mega`
  Attention's context-parallel indexer mode relies on (see the
  [Attention README](../attention/README.md)).
- MoE weights are rank-local TP8 shards (`shard_tp8_weights`); the router is
  replicated on all eight ranks.
- `plan.output` is this group's leading `8 n_g` rows of `context.layer_output`,
  overwritten by the next MoE call of the context; pass it as the next layer's
  `layer_input`. The Attention buffers of `context.attention_buffers` are shared
  by every plan of the context; a caller that needs isolated buffers passes its
  own `AttentionBuffers`.

## Runtime requirements

All calls on one context run serialized: every rank issues the same plans in the
same order on one stream (eagerly or in a CUDA Graph captured after a collective
warm-up of every plan). Neither stage is launched with programmatic dependent
launch, so each MoE call waits for the group's Attention call and each Attention
call for the previous MoE call. Requires SM100/SM103, eight distinct devices of
one node with CUDA multicast and IPC peer access, and a CUDA toolkit; the first
use of an extension compiles it (set `ALLOW_JIT=1`).

Every plan of a context shares the context's writable storage: the Attention
buffers of `context.attention_buffers`, the TP4 workspace and the Attention
kernel arenas of `context.attention` (one per kernel kind and request count,
used by the runners of every layer, so the memory does not grow with the layer
count), and the MoE output and IPC arenas of `context.moe`. This is a deliberate
exception to the repository rule that plans do not share a writable workspace;
it is valid only under the serialized-call contract above. Calls that may run
concurrently need separate contexts.

## Validation and performance testing

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.decode_layer.test_decode_layer
ALLOW_JIT=1 COMPOSED_KV_SPLITS=auto torchrun --standalone --nproc-per-node=8 \
    -m benchmarks.inference.high_tps.msa_v1.decode_layer.benchmark \
    --requests 1 2 4 8 16 32 64 --kv-lens 2048 8192 131072 --backends non-mega mega composed --output layer.json
```

The test runs 14 layouts (each Attention request-count range on both groups,
every MoE kernel, a group without requests; `--quick`: 8) with the Attention
kinds non-mega, `mega` and the long variant of `mega` (`variant="long"`, bit for
bit the layer of `mega`) on one context. Each half of the layer is checked against an FP32 golden
on the same quantized weights and KV cache bytes, fed the golden's inputs of
that half: the kernel's relative L2 error must stay within 1.1 times that of a
torch emulation of the documented rounding points (the design error), and its
distance from the emulation within 0.5 times the design error, for the
Attention output, the new K / V / KI cache rows, the residual, the
post-attention norm and the MoE output; the layer output within 1.1 times the
emulated layer's error. It also checks the page selection, the untouched cache
bytes, the operands' indexer key path identical within a group, bitwise
identical rows within a group, bitwise determinism, CUDA Graph
replay, an in-place two-layer chain, the layer with the non-mega MoE equal to
the layer with the mega MoE bit for bit on every layout it serves, and the
rejection of invalid calls.

The benchmark times chains of distinct layers (cold L2) per request count and KV
length for each Attention kind, with the Attention-only and MoE-only times of the
same calls; the `composed` arm is the deprecated composed Attention (needs
FlashInfer and the MSA Q8KV4 package) feeding the same MoE; the `mega-long` arm
runs the long modules on the cases the production rule
(`mega_attention.selects_long`) routes to them and the default modules on the
others (`--long-select always`: the long modules on every case), and the row
records the choice.
