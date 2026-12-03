# Mega dense MLP: q=8 dense-layer MLP TP8 for attention DP2 x TP4

English | [简体中文](README.zh-CN.md) | [Mega MoE](../mega_moe/README.md)

`inference.high_tps.msa_v1.mega_dense_mlp` is the single-kernel MLP of the
MiniMax-M3.1 dense layers 0-2 (SwiGLU-OAI, intermediate 12288, MXFP8 weights) TP8
on one eight-GPU NVLink node, fed by attention DP2 x TP4, for 2 to 64 requests of
eight tokens per call. Data-parallel group `g` (ranks `4g..4g+3`) holds `n_g`
requests; a call serves the layout `(n_0, n_1)`:

| Item | Contract |
|---|---|
| Per-rank hidden / residual / output | BF16 `[8 n_g, 6144]`, request-major, bitwise identical on the four ranks of a group; hidden is the post-attention norm, residual the attention residual |
| Layouts | `n_0, n_1 >= 1`, `n_0 + n_1 <= 64`, at most 32 per group |
| Per call | one cooperative kernel on every rank: each group's MXFP8 rows are pushed to the other group, every rank computes its TP8 share for all tokens, each token's rank-ordered sum returns to its own group |

`select_kernel(n_0, n_1)` returns the kernel of a layout; each kernel is its own
extension (`csrc/mega_dense_mlp/<kernel>`):

| Kernel | Requests per call | Capacity (per group, per call) |
|---|---|---|
| `b2` | 2 (one per group) | 1, 2 |
| `b3_4` | 3 to 4 | 3, 4 |
| `b5_16` | 5 to 16 | 15, 16 |
| `b17_32` | 17 to 32 | 31, 32 |
| `b33_64` | 33 to 64 | 32, 64 |

`runner.prepare(..., kernel=...)` may choose another kernel whose capacity holds
the layout.

Math: the input rows are quantized to MXFP8 (one UE8M0 scale per 32 values, E4M3
RNE); FC1 (gate and up, this rank's 1536 channels each) accumulates in FP32 and
rounds to BF16; SwiGLU-OAI (alpha 1.702, limit 7) in FP32 rounds to BF16 and is
requantized to MXFP8; FC2 accumulates in FP32 into this rank's BF16 partial. The
eight partials of a token are summed in rank order in FP32 and rounded to BF16
once, and the residual is added and rounded once. A request's output does not
depend on the other requests of the call, the four ranks of a group return
bitwise identical rows, and repeated calls are bitwise identical.

## Inputs and lifecycle

```python
from inference.high_tps.msa_v1.mega_dense_mlp import (
    create_dense_mlp_dp2tp8_context, create_dense_mlp_dp2tp8_runner, shard_tp8_dense_weights)

context = create_dense_mlp_dp2tp8_context(group=cpu_group, group_id="dense")   # collective over the 8 ranks
weights = shard_tp8_dense_weights(rank, gate_up_weight=..., gate_up_weight_sf=...,
                                  down_weight=..., down_weight_sf=...)
runner = create_dense_mlp_dp2tp8_runner(weights=weights, tp_context=context)   # one per dense layer
plan = runner.prepare(q_len=8, requests=(n0, n1), hidden=hidden, residual=residual)
out = plan.run()                                                                # capturable
```

| Operand (per rank) | dtype | shape |
|---|---|---|
| `fc1_weight` / `fc1_weight_sf` | E4M3 / UE8M0 | `[3072,6144]` / `[3072,192]` (this rank's gate rows, then its up rows) |
| `fc2_weight` / `fc2_weight_sf` | E4M3 / UE8M0 | `[6144,1536]` / `[6144,48]` |
| `hidden`, `residual` | BF16 | `[8 n_g, 6144]` |

`shard_tp8_dense_weights` slices the full checkpoint weights (gate_up
`[24576,6144]`: all gate rows, then all up rows; down `[6144,12288]`; row-major
scales): rank `r` owns intermediate channels `[1536 r, 1536 r + 1536)`. Weights are
bound at runner creation and must stay unchanged while a plan or graph uses them;
hidden and residual are bound at plan creation and may change in place between
calls. `plan.output` is this group's rows of the context's shared output, which the
next call of any plan of the context overwrites.

Create contexts, runners and plans on every rank in the same order, outside graph
capture. Calls on a context run serialized: every rank issues the same calls in the
same order on one stream. Destroy graphs and finish outstanding work before calling
`context.close()` collectively. Requires SM100/SM103, eight distinct devices of one
node with CUDA IPC peer access, and a CUDA toolkit; the first use compiles the
kernel's extension (set `ALLOW_JIT=1`). Runtime validation covers SM103 (B300); the
SM100 build is compile-checked only.

## Validation

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_dense_mlp.test_reference
```

The test runs every kernel's boundary layouts and DP-imbalanced layouts against a
reference with the kernel's quantization points and FP32 accumulation. Every row
that differs from it must be reproduced bit for bit from the FP64-accumulation
reference by flipping rounding decisions that lie within the kernel's FP32 error
bound of their boundary: at most two of the token's FC1 outputs or activations, then
at most three FC2 partials per differing element (`certificate.py`). It also
requires bitwise repeats, bitwise identical ranks within a group and sequential
calls on changing inputs, and reports the CUDA Graph time per call of every layout.
