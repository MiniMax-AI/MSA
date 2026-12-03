# M3.1 DSpark draft backbone on TP4

English | [简体中文](README.zh-CN.md)

One kernel launch per rank for the MiniMax-M3.1 DSpark draft model's backbone on one four-GPU NVLink
node: one request's seven-row draft block (row 0 the bonus token, rows 1-6 the mask token, or any
tokens), the vocab-parallel embedding, the five dense decoder layers and the final norm. It replaces the
per-layer operator sequence of SGLang's standard draft path. The draft head (lm_head, sampling) is not
part of this call.

Per layer, with SGLang's rounding points: Gemma RMSNorm, MXFP8 QKV (16 Q heads and one KV head per
rank, head dim 128), per-head Gemma q/k norm and NeoX RoPE on the first 64 dims, the block's K/V written
to the layer's BF16 paged cache, sliding-window attention over the last 4096 keys (every block row sees
the whole block), MXFP8 o_proj, TP4 sum + residual + Gemma RMSNorm, MXFP8 gate_up (3072 + 3072 rows per
rank), SwiGLU-OAI (alpha 1.702, limit 7), MXFP8 down, TP4 sum + residual + the next norm. Activations are
quantized to MXFP8 per 32 values (UE8M0 scale, E4M3 RNE); GEMMs, norms, softmax statistics and the TP4
sums accumulate in FP32. Each TP4 sum adds the four ranks' BF16 partials in rank order in FP32 and
rounds once, so all ranks return bitwise identical output and repeated calls are bitwise identical.

The whole backbone, including the embedding's and each layer's two TP4 sums, runs inside one
cooperative launch per rank; the ranks exchange their partials through the context's IPC arenas,
without NCCL or a separate all-reduce.

## Inputs and lifecycle

```python
from inference.high_tps.msa_v1.mega_draft import (
    DraftBackboneInputs, DraftBackbonePlan, DraftBackboneWeights, DraftLayerWeights, create_draft_tp_context)

context = create_draft_tp_context(tp_group)          # collective; one 32 MiB IPC arena per rank
weights = DraftBackboneWeights(layers=[DraftLayerWeights(...) for _ in range(5)],
                               embed=embed_shard, vocab_start=rank * 50016, final_norm=final_norm, eps=1e-6)
inputs = DraftBackboneInputs(input_ids=..., positions=..., slot_mapping=..., page_table=..., kv_len=...,
                             cos_sin=..., k_caches=[...], v_caches=[...])
plan = DraftBackbonePlan(context, weights, inputs, out)   # out: BF16 [7, 6144]
plan.run()                                                # capturable; returns out
```

| Operand (per rank) | dtype | shape |
|---|---|---|
| `qkv` / `qkv_sf` | E4M3 / UE8M0 | `[2304,6144]` / `[2304,192]` (q 16 heads, k, v) |
| `o` / `o_sf` | E4M3 / UE8M0 | `[6144,2048]` / `[6144,64]` |
| `gate_up` / `gate_up_sf` | E4M3 / UE8M0 | `[6144,6144]` / `[6144,192]` (gate 3072, up 3072) |
| `down` / `down_sf` | E4M3 / UE8M0 | `[6144,3072]` / `[6144,96]` |
| norm weights | BF16 raw Gemma `w` (applied as `1 + w`) | `[6144]`, q/k `[128]` |
| `embed` | BF16 | `[50016,6144]`: rows `[50016 r, 50016 r + 50016)` of the vocabulary |
| `k_caches`, `v_caches` | BF16, one per layer | `[slots,128]`, slot = page * 128 + row |
| `input_ids`, `positions`, `slot_mapping` | int64 | `[7]` (`slot_mapping` -1 skips the row's write) |
| `page_table`, `kv_len` | int32 | `[max_pages]`, `[1]` (cached tokens including the block) |
| `cos_sin` | FP32 | `[positions,64]` (cos, sin) |

Weights use the checkpoint's row-major layouts (the MXFP8 scales are the row-major `weight_scale_inv`,
not a swizzled copy). Every operand is bound at plan creation; weights, caches and step inputs may change
in place between calls (rewrite the step inputs before each graph replay). Any `kv_len` from 7 to the page
table's capacity is supported, and pages need not be contiguous. Each call writes only the block's slots
of each cache and the output.

Create contexts and plans on every rank in the same order, outside graph capture, and warm each plan up
before capturing `plan.run()`. Plans of one context run in stream order; every rank must issue every
call (if a rank misses one, the other ranks' kernels wait for it: they carry no timer, so a
serving framework's watchdog is what ends a hung call).
Destroy graphs and finish outstanding work before calling `context.close()` collectively. Requires
SM100/SM103, four distinct devices of one node with CUDA IPC peer access, and a CUDA toolkit; the first
use compiles the extension (set `ALLOW_JIT=1`). Runtime validation covers SM103 (B300); the SM100
build is compile-checked only.

## Validation

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.mega_draft.test_reference
```

The test compares every call with an FP64 reference. The MXFP8 requantization before every GEMM turns
any legitimate rounding difference (accumulation order, BF16 attention probabilities) into E4M3 code
changes that compound over the five layers, so the bound is relative: the output and every layer's
written K/V must be within 1.5x the distance of an independent FP32 implementation to the reference
(and cosine >= 0.99), and layer 0's K/V within one BF16 ulp of each row's largest value. It also
requires bitwise identical ranks, no cache writes outside the block's slots, CUDA Graph replay equal
to eager and correct after changed inputs, bitwise repeats, weights changed in place after plan
creation, alternating plans and large norm weights, over kv lengths 7-65536 with mask and token
blocks.
