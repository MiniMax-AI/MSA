# M3.1 DSpark draft backbone of 1 to 32 requests on TP4

English | [简体中文](README.zh-CN.md) | [One-request backbone](../mega_draft/README.md)

`inference.high_tps.msa_v1.mega_draft_batch` runs the MiniMax-M3.1 DSpark draft
model's backbone for B = 1 to 32 requests in one kernel launch per rank on one
four-GPU NVLink node: each request's seven-row draft block, the vocab-parallel
embedding, the five dense decoder layers and the final norm. The per-layer math,
rounding points, weights and caches are those of the one-request backbone
([`mega_draft`](../mega_draft/README.md)); every request attends its own pages over
the last 4096 keys. The draft head (lm_head, sampling) is not part of this call.

Each TP4 sum adds the four ranks' BF16 partials in rank order in FP32 and rounds
once, so all ranks return bitwise identical output, repeated calls are bitwise
identical, and a request's rows do not depend on the other requests of the call.

`select_kernel(B)` returns the kernel of a call; each kernel is its own extension
(`csrc/mega_draft_batch/<kernel>`):

| Kernel | Requests per call |
|---|---|
| `b1` | 1 |
| `b2_4` | 2 to 4 |
| `b5_16` | 5 to 16 (serves 2 to 16) |
| `b17_32` | 17 to 32 |

`DraftBatchPlan(..., kernel=...)` accepts another kernel whose capacity holds B
(1, 4, 16 and 32 requests in table order); the kernels are validated only for the
request counts `select_kernel` gives them (`b5_16` declares 2 to 16).

## Inputs and lifecycle

```python
from inference.high_tps.msa_v1.mega_draft import DraftBackboneWeights, DraftLayerWeights
from inference.high_tps.msa_v1.mega_draft_batch import DraftBatchInputs, DraftBatchPlan, create_draft_batch_tp_context

context = create_draft_batch_tp_context(tp_group)    # collective; IPC arenas created on first use of a kernel
weights = DraftBackboneWeights(layers=[DraftLayerWeights(...) for _ in range(5)],
                               embed=embed_shard, vocab_start=rank * 50016, final_norm=final_norm, eps=1e-6)
inputs = DraftBatchInputs(input_ids=..., positions=..., slot_mapping=..., page_table=..., kv_len=...,
                          cos_sin=..., k_caches=[...], v_caches=[...])
plan = DraftBatchPlan(context, weights, inputs, out)   # out: BF16 [7 B, 6144]
plan.run()                                             # capturable; returns out
```

| Step input (per rank) | dtype | shape |
|---|---|---|
| `input_ids`, `positions`, `slot_mapping` | int64 | `[7 B]`, request-major (`slot_mapping` -1 skips the row's write) |
| `page_table` | int32 | `[B, max_pages]`: each request's pages |
| `kv_len` | int32 | `[B]`: each request's cached tokens including its block |
| `cos_sin` | FP32 | `[positions,64]` (cos, sin) |
| `k_caches`, `v_caches` | BF16, one per layer | `[slots,128]`, slot = page * 128 + row |

The weight operands are those of `mega_draft`. B is the length of `kv_len`; a plan
serves one B. Every operand is bound at plan creation; weights, caches and step
inputs may change in place between calls (rewrite the step inputs before each graph
replay). Each request's `kv_len` may be anything from 7 to its page table's capacity,
and pages need not be contiguous. Each call writes only the blocks' slots of each
cache and the output.

Create the context and the plans on every rank in the same order, outside graph
capture, and warm each plan up before capturing `plan.run()`. Plans of one context
run in stream order, and every rank must issue every call. Destroy graphs and finish
outstanding work before calling `context.close()` collectively. Requires SM100/SM103,
four distinct devices of one node with CUDA IPC peer access, and a CUDA toolkit; the
first use of a kernel compiles its extension (set `ALLOW_JIT=1`). Runtime validation
covers SM103 (B300); the SM100 build is compile-checked only.

## Validation

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.mega_draft_batch.test_reference
```

Each request of a call is checked as the one-request test checks its block: the
request's output rows and every layer's written K/V within 1.5x the distance of an
independent FP32 implementation to the FP64 reference (and cosine >= 0.99), layer
0's K/V within one BF16 ulp of each row's largest value, no cache writes outside the
blocks' slots, and bitwise identical ranks. Calls mix KV lengths from the block alone
to 64K across their requests. The test also requires bitwise repeats, CUDA Graph
replay equal to eager and correct after changed inputs, and request independence
(changing one request's ids leaves every other request's rows bitwise unchanged), and
reports the CUDA Graph time per call.
