# Batched TP8 DSpark Draft Step (`inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch` runs the DSpark draft of the M4 speculative decode step for
2 .. 64 greedy requests per step on the 8 tensor-parallel GPUs of one node. One step is one chain of programmatically dependent
launches on the caller's stream for every request of the step: the commit of the accepted verify rows into the
context caches, five decoder layers over the anchor token and six mask tokens of every request, and `lm_head` with seven
sequential greedy markov steps. The projections, the FFN and `lm_head` run as tensor-core GEMMs over the rows of all
requests of the call, so every weight streams once per step.

Each request keeps a sliding-window ring of 2048 context K / V rows per layer. A step of one request is served by the
single-request draft [`dspark_draft_tp8`](../dspark_draft_tp8/README.md), whose context caches use another layout (rows
by absolute position).

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 8.
- CUDA Toolkit 13.4 (the validated version); the JIT build targets `sm_103a` (module `dspark_draft_tp8_batch`,
  compile-time constants `DSPARK_TP=8`, `DSPARK_BCAP=64`, `DSPARK_CTX_RING=2048`).
- 8 SM103 (B300) GPUs of one node connected by NVLink (peer memory through CUDA IPC). `plan()` accepts GPUs exposing
  120 .. 160 SMs; only 148 SMs are validated. The kernels are persistent with one CTA per SM; run the step on otherwise
  idle GPUs.

## Public API

```python
from inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch import (
    CONTEXT_RING, MAX_REQUESTS, MIN_REQUESTS, WORLD_SIZE, DSparkDraftDecodeTp8BatchWrapper, context_ring,
    draft_plan_tensors, ffn_per_rank, max_requests, q_heads_per_rank, vocab_shard)

class DSparkDraftDecodeTp8BatchWrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, weights: Mapping[str, torch.Tensor],
             embed_table: torch.Tensor, lm_head_shard: torch.Tensor, rope: torch.Tensor, aux8: torch.Tensor,
             cache_capacity: int, mask_token_id: int, rms_norm_eps: float = 1e-6, max_requests: int | None = None,
             shared_context: "DSparkDraftDecodeTp8BatchWrapper | None" = None) -> None
    def reset(self, rid: int = 0) -> None
    def commit(self, start: int, rows: int, *, rid: int = 0, slot: int = 0) -> None
    def draft(self, anchor: int, past: int, *, rid: int = 0, slot: int = 0) -> torch.Tensor
    def bind_step(self, past_verify, accept_len, draft_tokens, *, num_requests, slots) -> None
    def run_step(self, parity: int, requests_cap: int | None = None) -> None
    def close(self) -> None
    ids: torch.Tensor                      # int32 [64 x 7]: the draft ids of request slot b at [7 b, 7 b + 7)
    hidden: torch.Tensor                   # property, bf16 [64 x 7, 7168]: the final-normed rows of the last call
    def context_cache(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]   # bf16 [64 x 2048, 256] K and V
    def context_rows(self, layer: int, rid: int, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]
    world_size, max_requests               # properties: 8 and R of the planned wrapper
```

- Exported names: `DSparkDraftDecodeTp8BatchWrapper`; `draft_plan_tensors` (`weights, *, rank, world_size, device`:
  this rank's operands from the full draft checkpoint tensors); the constants `CONTEXT_RING` (2048), `MAX_REQUESTS`
  (64, the build's request slots), `MIN_REQUESTS` (2) and `WORLD_SIZE` (8); the functions of `world_size` (which
  accept only 8) `context_ring` (2048), `max_requests` (64), `vocab_shard` (25008), `q_heads_per_rank` (16) and
  `ffn_per_rank` (2560).

- Sizes: R = `max_requests` (2 .. 64, default 64) is the number of requests the caller serves at once; it sizes `aux8`
  and the step words. The build has 64 request slots (`MAX_REQUESTS`): `ids`, `hidden` and the context caches always
  cover all 64, whatever R.
- `plan()` is collective (all 8 ranks, `world_size` = 8) and must run outside CUDA Graph capture. With
  `shared_context`, the wrapper reads and writes the context caches of another planned wrapper of this class with the
  same `cache_capacity`. `plan()` raises `ValueError` for a `world_size` other than 8 or R outside 2 .. 64. Every rank then checks, before its first collective, the process group (8 ranks, `rank` = this
  process's rank), its GPU (120 .. 160 SMs), `lm_head_shard`, `rope`, `aux8`, `cache_capacity` and `shared_context`;
  one collective combines the results and every rank raises `RuntimeError` when any rank failed. Failures of the
  operand binding are agreed the same way before the cross-rank memory is exchanged. A second `plan()` before
  `close()` raises `RuntimeError`.
- **Device-resident step**: `bind_step()` binds the verify step's control words and the request table once
  (`past_verify` int32 [2, R], `accept_len` int32 [R], `draft_tokens` int32 [2, R, 8], `num_requests` int32 [1] = B,
  `slots` int32 [R] = slot -> request id; each a contiguous tensor of exactly that shape on the plan's device, else
  `TypeError` / `ValueError`). `run_step(p, requests_cap)` (`p` in {0, 1}; capturable once per parity and request cap,
  `2 <= requests_cap <= R`) commits every request's rows `[past_verify[p][rid], + accept_len[rid])` and drafts at
  `past_verify[1 - p][rid]` with anchor `draft_tokens[1 - p][rid][0]`; it writes the 7 ids of each request to its slot's
  rows of `ids` and to `draft_tokens[1 - p][rid][1 .. 7]`, and the final rows of slot `b` to rows `[7 b, 7 b + 7)` of
  `hidden`.
- **Host-driven step**: `commit(start, rows, rid=, slot=)` and `draft(anchor, past, rid=, slot=)` serve one request,
  extending its context in order from `reset(rid)`. A draft is a call of this one request: its ids go to rows
  `[7 slot, 7 slot + 7)` of `ids`, its final rows to rows `[0, 7)` of `hidden`, whatever `slot` is.
- `commit()`, `draft()` and `run_step()` only enqueue work on the current stream, with no host-device synchronization
  and no allocation, and are CUDA-Graph capturable. Consecutive calls are ordered by the stream alone: no host
  synchronization or barrier is needed between a `commit()` and the next call. `reset()` and `bind_step()` only update host state;
  `context_rows()` returns newly allocated copies (a read helper, not for capture). `close()` is collective and
  idempotent.
- Memory per rank, held from `plan()` to `close()`: the 64 MiB arena mapped by every peer, about 0.35 GiB of local
  scratch, the GEMM weights re-laid out as stage blocks (about 0.96 GiB, in addition to the operand tensors of
  `draft_plan_tensors()`, which the wrapper keeps referenced) and, unless `shared_context` is given, the context caches
  (640 MiB).
- Waits: every cross-CTA and cross-rank wait of the kernels traps after 10 s, so a step whose peers do not all run
  their part within 10 s (for example after a host stall of more than 10 s on one rank) fails with a CUDA error, which
  leaves the CUDA context unusable, instead of hanging.
- Interface naming: there is no FlashInfer counterpart of this module; the names follow the single-request
  `dspark_draft_tp8` package.

## Data Contract

The operands are those of [`dspark_draft_tp8`](../dspark_draft_tp8/README.md) (`draft_plan_tensors()` with
`world_size=8`: 16 query heads, 2560 FFN channels, 896 fc outputs and 25008 vocabulary rows per rank), except
`aux8`: BF16 [5, 8 R, 7168], the target feature rows of the 8 verify rows of every request slot (slot `b` at rows
`[8 b, 8 b + 8)`). Request `rid`'s context row of position `p` in layer `l` is row `2048 rid + p mod 2048` of
`context_cache(l)`; a ring takes 10 MiB per request over the five layers (K and V), whatever the context length.

Numerics follow the single-request draft: MXFP8 W8A8 projections (E4M3 values, UE8M0 scales per 32, FP32
accumulation), BF16 `fc` and `lm_head` GEMMs with FP32 accumulation, BF16 probabilities in P @ V with an FP32
log-sum-exp merge, and markov picks of the largest value (smallest id on ties). The GEMMs reduce their partial sums in
one fixed order, which differs from the single-request draft, so results are not bit-identical to it. Every rank
produces the same ids, rows and caches. The module is compiled with multiply-add contraction.

## Support Scope

- Validated: 8 x B300 (SM103, 148 SMs) in one node, CUDA IPC, 2 .. 64 requests per step.
- Compiles for `sm_103a` only. There is no SM100 / B200 implementation, and **B200 is not validated**.
- World size 8 and the fixed geometry of `dspark_draft_tp8`; greedy drafting only.

## Tests

On one node of 8 GPUs:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_dspark_draft_tp8_batch.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

Without `torchrun` and `--high-tps-perf`,
`python -m pytest tests/inference/high_tps/msa_v2/test_dspark_draft_tp8_batch.py` runs only the plan checks, which need
no GPU.
