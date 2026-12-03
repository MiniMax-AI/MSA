# Mega MoE: q=8 MoE TP8 for attention DP2 x TP4

English | [简体中文](README.zh-CN.md) | [Non-mega MoE](../moe/README.md) | [Deprecated TP4 MoE](../deprecated/moe_tp4/README.md)

`inference.high_tps.msa_v1.mega_moe` is the single-kernel q=8 MoE TP8 on one
eight-GPU NVLink node, fed by attention DP2 x TP4, for 1 to 64 requests of eight
tokens per call. Data-parallel group `g` (ranks `4g..4g+3`) holds `n_g`
requests; a call serves the layout `(n_0, n_1)`:

| Item | Contract |
|---|---|
| Per-rank hidden / residual / output | BF16 `[8 n_g, 6144]`, request-major, bitwise identical on the four ranks of a group |
| Layouts | `n_0 + n_1` in 1..64, at most 32 per group; a call of two or more requests needs at least one request in each group |
| Per call | one cooperative kernel on every rank: each group's rows are pushed to the other group, every rank computes its TP8 share for all tokens, each token's rank-ordered sum returns to its own group |

`select_kernel(n_0, n_1)` returns the kernel of a layout; each kernel is its own
extension (`csrc/mega_moe/<kernel>`):

| Kernel | Requests per call | Capacity (per group, per call) | IPC arena per rank |
|---|---|---|---|
| `b1` | 1 (in either group) | 1, 1 | 16 MiB per group holding the request |
| `b2` | 2 (one per group) | 1, 2 | 16 MiB |
| `b3_4` | 3 to 4 | 4, 6 | 32 MiB |
| `b5_16` | 5 to 16 | 16, 32 | 112 MiB |
| `b17_64` | 17 to 64 (at most 32 per group) | 32, 64 | 232 MiB |

`runner.prepare(..., kernel=...)` may choose another kernel whose capacity holds
the layout (a kernel of the table or `b17_64_ld`); other names raise `ValueError`.
`select_kernel` moves from `b3_4` to `b5_16` at 5 requests and from `b5_16` to `b17_64` at 17
requests, although `b3_4` holds up to 6 requests and `b5_16` up to 32: every kernel computes any
layout its capacity holds, and these switch points are a tuning choice for B300 (for example
`kernel="b5_16"` serves a call of 17 to 32 requests with at most 16 in each group).

Former kernel names: `b17_32`, `b33_63` and `b64` map to `b17_64`; `b17_32_ld`, `b33_63_ld` and
`b64_ld` to `b17_64_ld`. The former names are rejected with `ValueError`; extensions cached under
them are not reused, so the first use of each kernel compiles it (warm every plan up before
serving).

The math is that of the deprecated TP4 MoE `mega` backend (`../deprecated/moe_tp4`): FP32 router, sigmoid, top-4 by
sigmoid + correction bias, MXFP8 shared expert, NVFP4 routed experts, SwiGLU
alpha 1.702 limit 7, FP32 accumulation. The per-rank intermediate is 384 (global
3072). Each rank's BF16 partial is summed over the eight ranks in rank order in
FP32, rounded to BF16 once, and the residual is added and rounded once. A
request's output does not depend on the other requests of the call, the four
ranks of a group return bitwise identical rows, and repeated calls are bitwise
identical. For one request the output equals that of the deprecated TP8
attention layout (`inference.high_tps.msa_v1.deprecated.moe_tp8`, tokens
replicated on all eight ranks) on the same tokens bit for bit. Because the TP8
sum adds eight BF16 partials instead of four, TP8 and TP4 outputs differ by
about 4e-3 relative L2.

## Locality domains

A B300 has two locality domains (dies), each with its own HBM and L2 slice; ordinary
allocations interleave both. `b17_64_ld` is a variant of `b17_64` (17 to 64 requests, the same
capacity, its own 232 MiB arena) with the same arithmetic and output that schedules each CTA's routed work by its SM's domain: with the
routed weights of experts 0..63 placed on domain 0 and of experts 64..127 on domain 1, most
weight reads stay on the reading die.

```python
from inference.high_tps.msa_v1.mega_moe import locality_domains_supported, place_routed_weights

if locality_domains_supported():
    weights = place_routed_weights(weights)  # same tensors, routed weights placed by expert
runner = create_moe_dp2tp8_runner(weights=weights, tp_context=context, locality_domains=True)
```

`locality_domains` is off by default. When it is on, calls of 17 to 64 requests run the
locality-domain variant if every rank's routed weights were placed by
`place_routed_weights` on a device that reports two locality domains; otherwise the runner logs
the reason once and keeps the default kernels (also for every later call). Other request counts
always run their default kernels, on placed or unplaced weights. Placement needs a driver and a
CUDA toolkit with the locality-domain API (CUDA 13.4 or newer); its helper extension
(`csrc/mega_moe/locality`) compiles on first use like the kernels. Placed weights keep their
shapes, strides and contents (one virtual address range per tensor); free them like any tensor.
On placed weights the default kernels of calls of 1 to 16 requests run slower than on ordinary
allocations (latency table below): enable locality domains where calls of 17 to 64 requests
dominate, or keep an unplaced copy of the routed weights for the runners of smaller calls.

## Weights

`MoeTp8Weights` holds one rank's immutable weights with the field names, dtypes
and layouts of `MoeWeights` (`../deprecated/moe_tp4/README.md`), with intermediate 384:
FC1 `[768,6144]` / `[128,768,3072]` (384 gate rows then 384 up rows), FC2
`[6144,384]` / `[128,6144,192]`. `shard_tp8_weights(rank, **full_weights)` slices
full-intermediate (3072-channel) logical weights for one rank: rank `r` owns
channels `[384r, 384r+384)` of both FC1 halves and the matching FC2 columns.
FC2 alpha excludes the routing multiplier; the runner applies
`routed_scaling_factor` (default 2.0) once.

## Lifecycle

Initialize a single-node eight-rank `torch.distributed` group and select each
rank's CUDA device. Create contexts, runners and plans collectively in the same
order on every rank, outside graph capture:

```python
from inference.high_tps.msa_v1.mega_moe import (
    create_moe_dp2tp8_context,
    create_moe_dp2tp8_runner,
    shard_tp8_weights,
)

weights = shard_tp8_weights(rank, **full_weights)

context = create_moe_dp2tp8_context(group=tp8_group, group_id="decoder-moe")
runner = create_moe_dp2tp8_runner(weights=weights, tp_context=context)
# hidden_rows / residual_rows: the [8 n_g, 6144] rows of this rank's group g = rank // 4.
plan = runner.prepare(q_len=8, requests=(n0, n1), hidden=hidden_rows, residual=residual_rows)

output = plan.run()  # this group's [8 n_g, 6144] rows
```

`hidden` and `residual` are this group's `[8 n_g, 6144]` rows (`[0, 6144]` on a
group without requests, which only happens in a call of one request):
contiguous, 16-byte aligned BF16 CUDA tensors on the weights' device, read-only,
bound without copy and identical on the group's four ranks. A context owns one
IPC arena per kernel and rank (two for `b1`, one per group holding the request),
created by the first plan that uses the kernel, and one output tensor shared by
all its plans; `plan.output` is this group's leading rows of it and each call
overwrites them. Plans of different layers and layouts share one context. Warm
every plan up on all ranks before capture, capture `plan.run()` in the caller's
CUDA Graph, and run plans of one context sequentially. The kernels are
cooperative launches that wait on peer ranks, so every rank must issue every
call of every plan in the same order. Keep weights, plans and contexts alive
until graphs and outstanding GPU work are finished, then call `context.close()`
collectively. Requires SM100/SM103, eight distinct devices of one node with
CUDA IPC peer access, and a CUDA toolkit; the first use of a kernel compiles its
extension (set `ALLOW_JIT=1`).

The deprecated TP8 attention layout takes the same weights through
`create_moe_tp8_context(group=..., group_id=...)` and
`create_moe_tp8_runner(weights=..., tp_context=...)` from
`inference.high_tps.msa_v1.deprecated.moe_tp8`; there every rank binds the
request's `[8, 6144]` rows and receives the output.

## Validation and performance testing

```bash
python -m pytest -q tests/inference/high_tps/msa_v1/mega_moe/test_dispatch.py
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_moe.test_reference
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_moe.test_locality
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.deprecated.moe_tp8.test_reference
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m benchmarks.inference.high_tps.msa_v1.moe.benchmark --locality
```

The dispatch test checks the kernel of every layout up to 33 requests per
group, with and without locality domains. The reference test runs 40 layouts over all five
kernels, including
unbalanced ones and a group without requests, with balanced and random routes
of 4 to 32 active experts per request, against an independent reference with
FP64 accumulation: relative L2 at most 2e-3, every element
`isclose(rtol=0.02, atol=0.0625)` except at most two rows per call that one
flipped quantization decision of that token explains bit for bit. It also
checks bitwise repeat, the four ranks of a group equal, one CUDA Graph over plans
of all five kernels equal to eager and after changed inputs, request independence, a
tiny routing factor, zero scales, zero input, bitwise equality with the
deprecated TP8 layout for one request in either group, and rejected invalid
usage. The locality test (on a device of two locality domains) checks placed weights, the SM
table, the locality-domain kernel against the reference and bitwise against the default kernel
(also with each kernel kind on the other weight placement), 2000 repeated calls of the
locality-domain kernel at 32, 63 and 64 requests, and the fallback on unplaced weights.

Latency of one request on 8x B300 (SM103, default clocks), us per call, TP4
versus the DP2 x TP8 kernel `b1`. Each graph replays 96 calls over 12 rotated
weight/input sets per rank, each call followed by a non-PDL 16 MiB copy that is
timed alone and subtracted; the slowest rank counts, variants are interleaved, and
each value is the interquartile mean of 31 samples averaged over three runs. TP4
is the deprecated `../deprecated/moe_tp4` backend `mega` on four GPUs of the same node; DP2 x TP8 uses
group 0 and includes its entry push and owner-group reduce.

| Active experts | TP4 | DP2 x TP8 | Speedup |
|---|---|---|---|
| 10 | 36.2 | 27.1 | 1.34x |
| 20 | 44.6 | 30.7 | 1.45x |
| 28 | 48.5 | 32.9 | 1.47x |
| 32 | 53.0 | 34.8 | 1.52x |
| 28, random routes | 48.9 | 33.3 | 1.47x |
| Geomean | 45.9 | 31.7 | 1.45x |

The three runs give 1.44x, 1.44x and 1.47x geomean; with unlocked clocks each
profile varies by about ±3% between runs. The decode-layer benchmark
(`../decode_layer/README.md`) reports the MoE time of every request count.

Latency per call of 1 to 64 requests on 8x B300 (SM103, default clocks; CUDA Toolkit 13.4,
PyTorch 2.14.1, driver 580.126.09, locality-domain API through the CUDA 13.4 compatibility
libraries), us (`benchmarks.inference.high_tps.msa_v1.moe.benchmark --locality` with `--requests`
set to the request counts of the table): the balanced DP2 layout,
synthetic routes (each request spreads its 32 routes over its own 18 experts), eight distinct
weight sets called in turn so that every call streams its weights from HBM, a CUDA Graph of 32
calls, the second of two back-to-back replays, the slowest rank, the median of nine samples per
arm (all samples within 0.9% of their median), arms sampled in rotating order; each value is the
median of three runs. The placed-weights
columns are a runner with `locality_domains=True` on weights placed by `place_routed_weights`.

| Requests | Kernel | Default weights | Kernel, placed weights (`locality_domains=True`) | Placed weights | Speedup |
|---|---|---|---|---|---|
| 1 | `b1` | 23.8 | `b1` | 25.2 | 0.95x |
| 4 | `b3_4` | 45.9 | `b3_4` | 54.4 | 0.84x |
| 7 | `b5_16` | 61.7 | `b5_16` | 74.0 | 0.83x |
| 8 | `b5_16` | 63.7 | `b5_16` | 75.0 | 0.85x |
| 12 | `b5_16` | 75.7 | `b5_16` | 87.8 | 0.86x |
| 16 | `b5_16` | 82.0 | `b5_16` | 101.4 | 0.81x |
| 20 | `b17_64` | 86.7 | `b17_64_ld` | 86.3 | 1.00x |
| 24 | `b17_64` | 89.9 | `b17_64_ld` | 88.6 | 1.01x |
| 28 | `b17_64` | 90.4 | `b17_64_ld` | 89.4 | 1.01x |
| 32 | `b17_64` | 91.2 | `b17_64_ld` | 90.3 | 1.01x |
| 36 | `b17_64` | 93.1 | `b17_64_ld` | 91.3 | 1.02x |
| 44 | `b17_64` | 94.3 | `b17_64_ld` | 92.6 | 1.02x |
| 52 | `b17_64` | 96.4 | `b17_64_ld` | 94.4 | 1.02x |
| 60 | `b17_64` | 99.4 | `b17_64_ld` | 96.4 | 1.03x |
| 64 | `b17_64` | 100.9 | `b17_64_ld` | 98.0 | 1.03x |

For 20 to 64 requests the locality-domain kernel takes up to 3% less time; on the same placed
weights the default kernels of 1 to 16 requests take 6-24% more time than on ordinary allocations.
