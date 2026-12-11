# Non-mega MoE: q=8 MoE TP8 for attention DP2 x TP4

English | [简体中文](README.zh-CN.md) | [Mega MoE](../mega_moe/README.md)

`inference.high_tps.msa_v1.moe` is the non-mega q=8 MoE TP8 on one eight-GPU
NVLink node, fed by attention DP2 x TP4: the contract, the arithmetic and the
outputs of the [mega MoE](../mega_moe/README.md), run as a fixed chain of
stage kernels per call linked with programmatic dependent launch instead of one
kernel. Data-parallel group `g` (ranks `4g..4g+3`) holds `n_g` requests of eight
tokens; a call serves the layout `(n_0, n_1)`:

| Item | Contract |
|---|---|
| Per-rank hidden / residual / output | BF16 `[8 n_g, 6144]`, request-major, bitwise identical on the four ranks of a group |
| Layouts | `n_0 + n_1` = 1 or 7..64, at most 32 per group; a call of two or more requests needs at least one request in each group; calls of 2 to 6 requests are not supported |
| Per call | four stream-ordered kernels on every rank (five for one request): route (each group's rows pushed to the other group, router, top-4 selection, expert groups), FC1, FC2 (shared and routed experts) and combine (rank-ordered TP8 sum and residual, returned to each token's group); the route kernel starts after all earlier work, the others launch programmatically |

`select_kernel(n_0, n_1)` returns the kernel of a layout; each kernel is its own
extension (`csrc/moe/<kernel>`):

| Kernel | Requests per call | Capacity (per group, per call) |
|---|---|---|
| `b1` | 1 (in either group) | 1, 1 |
| `b7_16` | 7 to 16 (at most 16 per group) | 16, 32 |
| `b17_32` | 17 to 32 (at most 16 per group) | 16, 32 |
| `b33_63` | 33 to 63, or any call of up to 63 requests with more than 16 in one group | 32, 64 |
| `b64` | 64 (32 per group) | 32, 64 |

`runner.prepare(..., kernel=...)` may choose another kernel whose capacity holds
the layout. The output of every supported layout is bitwise equal to the mega
MoE's on the same weights and rows (the math is described in the
[mega MoE README](../mega_moe/README.md)).

## Usage

The weights are the mega MoE's `MoeTp8Weights` (`shard_tp8_weights` slices them
for one rank); the lifecycle and the binding rules are the mega MoE's, with the
names of this package:

```python
from inference.high_tps.msa_v1.moe import create_moe_dp2tp8_context, create_moe_dp2tp8_runner

context = create_moe_dp2tp8_context(group=tp8_group, group_id="decoder-moe")
runner = create_moe_dp2tp8_runner(weights=weights, tp_context=context)
plan = runner.prepare(q_len=8, requests=(n0, n1), hidden=hidden_rows, residual=residual_rows)
output = plan.run()  # this group's [8 n_g, 6144] rows
```

Create contexts, runners and plans collectively in the same order on every
rank outside graph capture, warm every plan up before capture, run the plans of
one context sequentially (every rank issues every call in the same order), and
call `context.close()` collectively after all graphs and GPU work. A context of
this package serves only runners of this package. The first use of a kernel
compiles its extension (set `ALLOW_JIT=1`). In the decode layer,
`create_decode_layer_context(..., moe_backend=None)` selects this MoE.

## Validation and performance testing

```bash
python -m pytest -q tests/inference/high_tps/msa_v1/moe/test_dispatch.py
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.moe.test_reference
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m benchmarks.inference.high_tps.msa_v1.moe.benchmark
```

The dispatch test checks the kernel of every layout up to 33 requests per
group. The reference test runs 27 layouts over all five kernels (balanced,
unbalanced and a group without requests; balanced and random routes) against
the mega MoE suite's FP64-accumulation reference with single-decision
certificates, and checks bitwise equality with the mega MoE, bitwise repeat,
one CUDA Graph over all five kernels, request independence, a tiny routing
factor, zero scales, zero input, and rejected invalid usage (including calls of
2 to 6 requests).

Latency per call on 8x B300 (SM103, default clocks; CUDA Toolkit 13.4, PyTorch 2.14.1, driver
580.126.09, locality-domain API through the CUDA 13.4 compatibility libraries), us, from the
benchmark and
the method of the [mega MoE latency table](../mega_moe/README.md#validation-and-performance-testing)
(cold weights, CUDA Graph, slowest rank, median of nine samples, arms in rotating
order, each value the median of three runs):

| Requests | Kernel | Non-mega MoE | Mega MoE (kernel) | Mega / non-mega time |
|---|---|---|---|---|
| 1 | `b1` | 25.2 | 23.8 (`b1`) | 0.95 |
| 7 | `b7_16` | 69.5 | 61.7 (`b5_16`) | 0.89 |
| 8 | `b7_16` | 72.1 | 63.7 (`b5_16`) | 0.88 |
| 12 | `b7_16` | 81.8 | 75.7 (`b5_16`) | 0.93 |
| 16 | `b7_16` | 90.1 | 82.0 (`b5_16`) | 0.91 |
| 20 | `b17_32` | 89.8 | 86.7 (`b17_64`) | 0.97 |
| 24 | `b17_32` | 92.1 | 89.9 (`b17_64`) | 0.98 |
| 28 | `b17_32` | 93.7 | 90.4 (`b17_64`) | 0.96 |
| 32 | `b17_32` | 94.3 | 91.2 (`b17_64`) | 0.97 |
| 36 | `b33_63` | 100.5 | 93.1 (`b17_64`) | 0.93 |
| 44 | `b33_63` | 102.5 | 94.3 (`b17_64`) | 0.92 |
| 52 | `b33_63` | 104.5 | 96.4 (`b17_64`) | 0.92 |
| 60 | `b33_63` | 107.0 | 99.4 (`b17_64`) | 0.93 |
| 64 | `b64` | 107.3 | 100.9 (`b17_64`) | 0.94 |

The non-mega MoE takes 2-13% more time per call than the mega MoE.
