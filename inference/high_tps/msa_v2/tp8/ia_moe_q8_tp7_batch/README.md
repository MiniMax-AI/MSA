# Multi-Request TP7 Layer Stack (`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch` computes consecutive M4 layers of the MTP verify step for
B = 2 .. 64 requests per `run()` call on one node of 8 B300 GPUs. Every request carries 8 rows, so a call
carries N = 8 B rows; rows `[8 b, 8 b + 8)` belong to request slot `b`.

The partition is that of the single-request stack [`ia_moe_q8_tp7`](../ia_moe_q8_tp7/README.md): rank 0 computes the
16 index heads of every request and holds the compressed index-key pools; ranks 1–7 own 19, 19, 18, 18, 18, 18, 18
attention heads (16 main heads plus 3 or 2 tail heads) and the complete K pool; all eight ranks execute the TP8 MoE.
The per-layer launch order and the rank-0 index schedule (with the lookahead residual ring) are those of the
single-request stack; only the row count and the request metadata differ.

The request metadata of a step lives in device memory (`BatchRequests`): one request table per parity (N, B, the
history length `past` and the resident request id of every slot) and the block tables of the paged pools. The kernels
read them at entry, so a captured CUDA graph serves every later step whose table fits the plan.

By default (`segmented=True`) a plan loads kernel instances compiled for request-count segments (B = 2..4, 5..8,
9..16, 17..32, 33..64), each specialized for its range. A call launches the instances of the segment of its B on the
plan's weights and buffers, so one graph is captured per (segment, parity).
With `segmented=False`, one whole-range instance of each layer kernel serves every B (one graph per parity)
and provides the tolerance reference for validation.

A step of one request is not served by this module: on these pools it is served by
[`ia_moe_q8_tp7_paged`](../ia_moe_q8_tp7_paged/README.md), whose plan adopts this plan's MoE pages (`moe_pages`);
with contiguous caches by `ia_moe_q8_tp7`.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 8.
- CUDA Toolkit: validated on 13.4; the JIT build targets `sm_103a`.
- 8 SM103 (B300) GPUs of one node connected by NVLink (peer memory through CUDA IPC), each exposing at least 148 SMs.
  The persistent kernels require exclusive use of the participating GPUs while a call runs.
- No separate install step: the first `plan()` JIT-compiles the module's extensions and caches them under
  `$TORCH_EXTENSIONS_DIR/minimax_msa/` (default `~/.cache/torch_extensions/minimax_msa/`). A segmented plan builds the
  plan extension `ia_moe_q8_tp7_batch` and the five segment kernel extensions `ia_moe_q8_tp7_batch_b2_4` ..
  `ia_moe_q8_tp7_batch_b33_64`; `segmented=False` builds the plan extension and the whole-range kernel extension
  `ia_moe_q8_tp7_batch_full`.
- Device memory per rank: the slab of `arena_pool` layer slots (at most one per layer) of 912 MiB each (about 3.6 GiB
  with the default pool of 4), the packed weights of the planned layers and, on rank 0, a 34 MiB projection scratch
  and one index arena per layer (about 19 MiB plus 4 bytes per `index_key_capacity` word and 8 KiB per 1K tokens of
  `max_context`). Everything stays allocated until `close()`.

## Public API

```python
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import (
    IA_PLAN_TENSORS, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS, MOE_PLAN_TENSORS, SEGMENTS, BatchRequests,
    IaMoeStackOutputs, IaMoeStackTp7BatchWrapper, allocate_paged_caches, index_key_capacity_for, pool_shapes,
    segment_of, table_pitch)

class IaMoeStackTp7BatchWrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, batch_capacity: int,
             max_requests: int, max_context: int, pool_pages: int, index_key_capacity: int,
             layers: Sequence[dict], first_layer: int, lookahead_distance: int, lookahead_source: str = "ffn",
             arena_pool: int | None = None, segmented: bool = True) -> None
    def run(self, x, residual, *, requests: BatchRequests, parity: int, positions, rope, ring, caches,
            idx_force_begin: int, idx_force_end: int, hidden_states, residual_out, output, route_ids, attn_out,
            aux=(), aux_layers=(), segment: int | None = None) -> IaMoeStackOutputs
    def close(self) -> None
    def __enter__(self) -> IaMoeStackTp7BatchWrapper; def __exit__(self, *exc) -> None   # with: close() at the end
    def make_requests(self) -> BatchRequests   # a BatchRequests of the plan's geometry
    def moe_pages(self, i: int) -> dict        # the MoE pages of planned layer i (read-only, for adoption)
    device, num_layers, geometry, arena_pool, segmented   # properties

class BatchRequests:
    def __init__(self, *, device, batch_capacity: int, max_requests: int, max_context: int, pool_pages: int,
                 index_key_capacity: int) -> None
    def write(self, parity: int, slots: Sequence[tuple[int, int]]) -> None     # slot b = (req_id, past)
    def write_pages(self, rid: int, pages: Sequence[int]) -> None              # block-table row of request rid
    def validate_requests(self, parity: int, *, allow_shared_history: bool = False) -> None
```

- The public names are the 13 above (the package's `__all__`): `IaMoeStackTp7BatchWrapper`, `BatchRequests`,
  `IaMoeStackOutputs` (what `run()` returns), the plan tensor tables `IA_PLAN_TENSORS`, `MOE_PLAN_TENSORS` (MXFP8
  routed experts), `MOE_NVFP4_PLAN_TENSORS` (NVFP4 routed experts) and `MOE_ALL_PLAN_TENSORS` (the names of both),
  the segments `SEGMENTS` / `segment_of`, and the helpers `allocate_paged_caches`, `index_key_capacity_for`,
  `pool_shapes`, `table_pitch`. The JIT extensions and the plan-state dictionaries are internal to the wrapper; their
  attributes are not part of the API.
- `plan()` is collective on the default `torch.distributed` group (`world_size` = 8) and synchronizes the GPU; it must
  run outside CUDA Graph capture. `batch_capacity` (2 .. 64) bounds B of a call; `max_requests` is the number of
  resident request ids (rows of the block tables); `max_context` bounds `past`; `pool_pages` is the page count of every
  pool; `index_key_capacity` is the index-key workspace of a call (`index_key_capacity_for(pasts)`). `layers[i]` holds
  the plan tensors of layer `first_layer + i` as for `ia_moe_q8_tp7`, with a BF16 or FP32 MoE router
  of shape `[384, 7168]` and the shared expert of an MXFP8 layer is optional (all four `sh_*` tensors or none).
- The MoE forms of a layer: NVFP4 routed experts with the MXFP8 shared expert (the sparse layers); the MXFP8 dense-FFN
  form (no shared expert, fewer than 384 experts, a zero router and bias 1 on the layer's experts, 0 elsewhere); MXFP8
  routed experts with a shared expert. `plan()` refuses an MXFP8 layer without a shared expert that is not the
  dense-FFN form, and a segmented plan refuses MXFP8 routed experts with a shared expert: only `segmented=False` serves
  that form.
- `segmented=True` (default) loads the per-segment instances (the performance path); `segmented=False` the
  whole-range reference instances. On a segmented plan `run(segment=...)` selects the segment whose instances the call
  launches (default: the segment of the B last written by `BatchRequests.write()` for that parity); a graph captured
  for a segment serves every table of that segment. A non-segmented plan refuses `segment`.
- `plan()` checks the arguments of every layer (dtypes, shapes, devices and the MoE form, reading the router, the bias
  and the NVFP4 global scales to the host) before it loads an extension or allocates device memory. A plan holds 1 ..
  256 layers; `arena_pool` is at least min(layers, 3).
- A failure of `plan()` on any rank is raised on every rank after every rank has released what it mapped.
- `run()` issues the planned layers on the current stream without host synchronization or allocation and is CUDA-Graph
  capturable. It checks dtype, device and shape only. All 8 ranks call it for the same step together.
- `BatchRequests.write()` / `write_pages()` are host writes between replays; `write()` takes 2 .. `batch_capacity`
  slots. `validate_requests()` checks the contents of one parity (2 <= B <= `batch_capacity`, distinct request ids,
  positions, page coverage and ownership, index-key capacity) with one device-to-host copy; it is never called during
  capture.
- `close()` is collective and idempotent and frees the slab; the wrapper is then unplanned. `with wrapper:` closes it at
  the end of the block, on every rank together.
- The kernels wait for the other ranks' records of a call without a deadline: every rank must run every call, and a rank
  that stops part-way leaves the others waiting.

Differences from the FlashInfer conventions of `inference/` (the names are kept; the conversions):

- Sequence lengths are the request table's `past[b]` (committed rows before the step), not a `seq_lens` tensor:
  `seq_lens[b] = past[b] + 8`. The table is packed int32 words with two parities (`run(parity=)`) so that a graph
  captured once serves later steps.
- The page mapping is `block_tables` `[max_requests, table_pitch]`, indexed by the resident request id `req_id[b]`
  (pages of 512 tokens), where FlashInfer and the repository's paged paths take `page_table` rows per batch entry:
  `page_table[b] = block_tables[req_id[b]]`.
- Content validation is `BatchRequests.validate_requests()` (the repository's convention is `validate_metadata()`).
- `run()` takes `idx_force_begin` / `idx_force_end` (how many of the first and of the last visible blocks of a row the
  index selection always keeps), `aux` / `aux_layers` (capture rows) and, on segmented plans, `segment`; the
  request-count segments (`SEGMENTS`, `segment_of`, `plan(segmented=)`) are public because a captured graph belongs
  to one segment.

## Data Contract

`run()` tensors (CUDA, contiguous, on `device`; `rows_cap = 8 batch_capacity`; the kernels read and write the first
N = 8 B rows and leave the other rows untouched):

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `x`, `residual` | BF16 | [rows_cap, 7168] | inputs of the first layer |
| `requests` | | | `words[parity]`: int32 [132] request table (`n_tokens` = 8 B, `n_requests` = B, two zero words, `past[64]`, `req_id[64]`); `block_tables`: int32 [max_requests, table_pitch(max_context)] |
| `positions` | int64 | [rows_cap] | the rows' positions, row `8 b + j` at position `past_b + j`, consistent with the request words of the same parity; `requests.positions[parity]` is the buffer `BatchRequests.write()` fills and `validate_requests()` checks |
| `rope` | FP32 | [>= max_context + 8, 64] | RoPE table |
| `ring` | BF16 | `lookahead_distance + 1` x [rows_cap, 7168] | residual ring, read and written in place |
| `caches[i]` | | | pools of layer `first_layer + i` on this rank (`pool_shapes(pool_pages, max_requests)`): ranks 1–7 `cache` uint8 [512 pool_pages, 1, 256]; rank 0 `pool_ki` uint8 [32 pool_pages, 4, 64], `pool_ki_scales` uint8 [32 pool_pages, 4, 8], `idx_tail` BF16 [max_requests, 32, 128] |
| `hidden_states`, `residual_out`, `output`, `attn_out` | BF16 | [rows_cap, 7168] | outputs of the last layer; `hidden_states` / `residual_out` may alias `x` / `residual` |
| `route_ids` | int32 | [rows_cap, 4] | expert ids of the last layer |
| `aux[k]` | BF16 | [rows_cap, 7168] | capture rows (lookahead source `ffn` only): the residual stream after layer `aux_layers[k]` |

Pages hold 512 tokens (32 blocks of 16). Page `i` of resident request `rid` is physical page `block_tables[rid, i]` of
every pool (-1: unallocated); physical page ids need not be ordered or contiguous. Every request appends its 8 rows
to its own pages; a page the step writes must belong to one request of the call.

The router multiplies BF16 activations by BF16 gate weights and accumulates logits in FP32.
Each NVFP4 expert uses a static FC2 input scale, `down_input_global[e]`, from
`experts.{e}.w2.input_global_scale`. Map each checkpoint placeholder of 1.0 to 16 when preparing this vector.
MSA uses the supplied per-expert vector directly. Planning rejects non-positive or non-finite scales and scales
whose FP32 reciprocals are non-finite.
The indexer scales each block maximum by `1/sqrt(128) * log2(e)` in FP32, clamps it to the finite FP16 range
and rounds to FP16 for ranking. Equal scores favor the lower block ID.
Attention stores split output vectors in BF16 and merges them in FP32 using FP32 log-sum-exp (LSE) statistics.

Every layer keeps the BF16 layer boundary, the E4M3 K cache, the NVFP4 index keys, the MXFP8 attention
projections and the NVFP4 W4A4 (or MXFP8) routed experts of the single-request stack. The validation checks each
layer on its own inputs against a staged FP32 / FP64 reference on the kernel's own block selection and expert choice:

- Attention: the 8 rows of every request within 3 % relative L2 of the staged exact-softmax reference, for E4M3 keys
  of unit-scale Gaussian data and the real top-k selection, at every history length.
- MoE: every `hidden_states` / `output` row within 2e-3 relative L2 of the staged reference (the kernel's attention
  rows, expert choice, norm statistic and activations).
- Index (rank 0): the attention ranks must read exactly the ordered block IDs selected by the FP16 reference
  for the kernel's Q image and index keys; the Q image, the raw-key ring
  rows and the completed blocks' index keys equal the reference bit for bit.

Every output is identical on the eight ranks, and a graph replay equals the eager call.

Inside one GPU every GEMM partial sum is FP32 until its sum is complete, and every instance, the
segments' and the whole-range ones, is held to the bounds above against the staged reference. The whole-range
instances are the tolerance reference the segments are validated beside, not a bitwise one: the segments compute
differently in the places below, so a request's outputs depend on the segment of its call's B and are not bitwise
equal across segments (a near-tie of a greedy choice can flip).

Attention: the segments keep the whole-range kernel's softmax probabilities and their column sums, its exponential
instruction and the RN(x - M) form of its arguments, its final division, its tile order and the RMS-norm statistics
of the layer input and of the Q / K head rows, and no accumulation chain of a segment is longer than the longest
chain of the same kind in the whole-range kernel (for the tile merge: one segment of 16 tiles). They differ where
this table lists, each time in a mathematically equal form of the whole-range kernel's computation:

| Segment | Stage | What differs from the whole-range kernel |
| --- | --- | --- |
| B = 2..4 | Q / K projection | each main-head chain of 7 pages (56 K32 steps) runs as two alternating sub-accumulators of 32 + 24 steps, each tail-head chain of 2 pages as 8 + 8 |
| B = 2..4 | output projection | K halves of 10 pages (ranks 1, 2) or 9 pages (ranks 3..7) and 5 pages, each in two alternating sub-accumulators (40 + 40 or 40 + 32, and 24 + 16 steps), where the whole-range kernel has halves of 8 and 7 pages in one accumulator each |
| B = 9..16 | output projection | first K half of 9, 10 or 11 pages (even tiles, odd tiles, tiles 7r .. 7r + 6 on rank r), pages 0..7 in one accumulator and the rest in a second; second half of 6, 5 or 4 pages |
| B = 33..64 | output projection | the K32 steps of the tail heads a rank does not have are skipped (their products are exact zeros), so the value is the same except possibly the sign of an exact-zero sum |
| B = 5..8 | tile split | a token's T selected tiles form two segments: the first min(T, 10) tiles and the rest (10 + 6 of a full selection), where the whole-range kernel splits them 8 + 8 at these B; the bounds depend only on the token's own T |
| B = 2..4 | tile and segment merge | the tiles' unnormalized PV values and the split segments are merged max-first (weights from the maximum, no running rescaling) |
| B = 5..64 | tile merge | the tiles' unnormalized PV sums are merged in the tile-maximum frame, with no per-tile reciprocal or logarithm, where the whole-range kernel normalizes each tile (RN(O^T rcp.rn(l))) and merges in the log-sum-exp frame |

MoE and index:

- MoE: the dense-FFN form and, in some segments, the shared expert and the router accumulate their GEMMs along FP32
  tensor-core chains in their own K order;
- index: each segment splits the projection's K its own way, and B = 5..64 swap the operands of the score MMA (the
  same exact products), so the FP32 sums are associated differently.

Fixed geometry: 8 rows per request, H = 7168, 16 index heads of dimension 128 on rank 0, 128 query heads of dimension
256 over ranks 1–7, TopK = 128 blocks of 16 tokens, E = 384, top-4, world = 8.

## Support Scope

- Validated: 8 x B300 (SM103, 148 SMs) in one node, CUDA IPC, CUDA Toolkit 13.4; B = 2 .. 64; precision cells of
  4K histories (every B), 128K-edge histories (B = 2, 3, 5, 8, 9, 16, 17, 32, 33, 64), 1M histories (B = 2, 5, 16, 17,
  32, 33, 64) and one 1M history among 7, 15, 31 or 63 4K histories.
- Compiles for `sm_103a` only. There is no SM100 / B200 implementation, and **B200 is not validated**.
- Segmented plans serve NVFP4 routed experts and the MXFP8 dense-FFN form; MXFP8 routed experts with a shared expert
  only `segmented=False`.
- A slot's epoch is a 32-bit count of the layer calls it has served. A plan must be closed and re-created before a
  slot has served 2^32 calls: a decode step makes layers / pool calls per slot, 17 at the default 68 layers and pool
  of 4, so 2^32 calls are about 29 days at 100 steps per second and about 89 days at 33.
- B = 1 is served by `ia_moe_q8_tp7_paged` on these pools (or `ia_moe_q8_tp7`). `inference.high_tps.msa_v2.runtime` decodes one request at a time and does not
  call this module; scheduling requests, writing the request tables and block tables, and capturing one graph per
  (segment, parity) are the caller's.

## Tests and Benchmark

```bash
# host-side layout, ABI and reference tests (no GPU)
python -m pytest tests/inference/high_tps/msa_v2 -k 'tp7_batch or dspark_draft_tp8_batch or head_verify_q8_tp8_batch' -q
# one node of 8 GPUs, segmented plans (the default), every acceptance cell group
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks host,precision,functional,evolution,schedule --host-run --k-scale 1.0 \
  --cells default,cov4k,cov128k,cov1m,mixed1m --out result.json
# consecutive decode steps through every segment, at 4K histories (--steps-tier 131072: 128K)
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks steps --steps-tier 4096 --k-scale 1.0 --out steps_4k.json
# a predecessor kernel of one rank starting late
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks delayed --out delayed.json
# a plan closed and planned again in the same process (its own process: the first plan of the process)
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks replan --out replan.json
# stale and foreign bytes in the records of the B = 5..32 segment kernels before a call
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks stale --out stale.json
# the same precision and functional checks on the whole-range reference instances
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks precision,functional --k-scale 1.0 --windows 2 --cells default --no-segmented --out reference.json
# stack-only step time, B = 2 .. 64 at 4K histories (segmented plan; --grid 128k or long-context: longer histories)
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m benchmarks.inference.high_tps.msa_v2.benchmark_tp7_batch_stack \
  --path batch --grid 4k-all --pair --rounds 3 --eager-check --out step_time.json
```

The checks of the validation: `replan` that a plan made after another plan of the process was closed gives the first
plan's results bit for bit, although every byte the first plan left in its slab looks current to a fresh plan's first
calls, `host` the host-side plan and argument contract, `precision` the bounds above,
`functional` rank agreement, graph replay against the eager call and that a step writes nothing outside its own rows,
`evolution` a 16-layer stack over steps whose B changes as requests join and leave (the steps of one request on the
single-request stack), `steps` consecutive decode steps of one layer whose B moves through every segment, each step
against the reference, `stale` that the B = 5..8, 9..16 and 17..32 attention kernels take none of their
self-validating records from stale or foreign bytes (each call after a fill of the slot's pair buffer and PV records,
or of the whole slab with the last call's epoch words, bitwise equal to a clean call), `schedule` the overlapped
rank-0 index schedule against its serial form, `delayed` unchanged results when a predecessor kernel of one rank starts
late. `--k-scale 1.0` draws the K history from the service
distribution (the bounds above); `--host-run` adds one gated call of the whole-range and of the segmented plan to
`host`; `--windows 2` runs at most two windows per cell group. A check that does not run its cells, or an unknown check
or cell name, fails.

The stack benchmark reports `INVALID` instead of `PASS` (and exits non-zero) when another process holds one of the
GPUs, or the GPU process list cannot be read, before the first or after any timed cell.

The kernel sources and the cross-kernel protocol are described in [`csrc/README.md`](csrc/README.md).
