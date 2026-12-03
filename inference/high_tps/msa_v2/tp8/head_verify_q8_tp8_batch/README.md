# Batched TP8 Verify-Step Head (`inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch` computes the head of the M4 verify step for 2 .. 64
requests of 8 rows per call on the 8 GPUs of one node, in one short chain of three dependent kernel launches per rank:
the final Gemma RMSNorm of the call's rows, the BF16 logits of the rank's 25008-row shard of the 200064-row `lm_head`,
the per-row argmax merged across the 8 ranks into the global argmax inside the kernels (value descending, the smaller
id on ties), and the greedy accept chain of every request against its draft tokens. The shard streams once per call as
one tensor-core GEMM over the call's rows, whatever the number of requests.

A step of one request is served by the single-request head (`HeadVerifyDecodeTp8Wrapper` of
[`head_verify_q8`](../../head_verify_q8/README.md)).

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 8.
- CUDA Toolkit 13.4 (the validated version); the JIT build targets `sm_103a` (module `head_verify_q8_tp8_batch`,
  compile-time constants `M3_WORLD=8`, `M3_GRID=148`, `M3_HEAD_BCAP=64`).
- 8 SM103 (B300) GPUs of one node connected by NVLink (peer memory through CUDA IPC), each exposing at least 148 SMs.

## Public API

```python
from inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch import (
    MAX_REQUESTS, MIN_REQUESTS, WORLD_SIZE, HeadVerifyDecodeOutputs, HeadVerifyDecodeTp8BatchWrapper, max_requests,
    vocab_shard)

class HeadVerifyDecodeTp8BatchWrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_gamma: torch.Tensor, lm_head_shard: torch.Tensor, max_requests: int | None = None) -> None
    def run(self, hidden, residual, draft_tokens, accept_override, *, num_requests, slots, rows_cap: int | None = None,
            target_predict=None, accept_len=None, hidden_norm=None, top_logit=None) -> HeadVerifyDecodeOutputs
    def close(self) -> None
    device, rank, world_size, max_requests, retained_bytes, arena_bytes   # properties
```

- Exported names: `HeadVerifyDecodeTp8BatchWrapper`; `HeadVerifyDecodeOutputs` (the named tuple `run()` returns:
  `target_predict`, `accept_len`, `hidden_norm`, `top_logit`); `MAX_REQUESTS` (64, the requests one call serves at
  most), `MIN_REQUESTS` (2), `WORLD_SIZE` (8); the functions of `world_size` (which accept only 8) `max_requests`
  (64) and `vocab_shard` (25008, the `lm_head` rows of one rank).
- `plan()` is collective (all 8 ranks, `world_size` = 8) and synchronizes the GPU: it packs this rank's `lm_head`
  shard into the GEMM's weight blocks, clones the norm weight and maps the cross-rank memory. `max_requests` (R,
  2 .. 64, default 64) sizes the buffers `run()` takes. It must run outside CUDA Graph capture. It raises
  `RuntimeError` without an initialized process group or when called again before `close()`, and `ValueError` for a
  `world_size` other than 8 or R outside 2 .. 64. Every rank then checks, before its first collective, the process
  group (8 ranks, `rank` = this process's rank), its GPU (at least 148 SMs) and the two tensors; one collective
  combines the results and every rank raises `RuntimeError` when any rank failed. Failures of the weight packing,
  the kernel residency and the arena allocation are agreed the same way before the cross-rank memory is exchanged.
- Memory per rank, held from `plan()` to `close()`: the `lm_head` shard as weight blocks (342 MiB), the split-K
  partial scratch of the GEMM (37 MiB) and the cloned norm weight (`retained_bytes`), and an 8 MiB arena mapped by
  every peer (`arena_bytes`).
- `run()` issues three dependent launches on the current stream with no host-device synchronization; with all four
  outputs provided it allocates nothing and is CUDA-Graph capturable. `num_requests` and `slots` are required device
  words. `close()` is collective and idempotent.
- Waits: a wait inside the GEMM kernel that lasts more than 30 s traps, so the launch fails with a CUDA error (which
  leaves the CUDA context unusable) instead of hanging. The cross-rank exchange of the FINISH kernel waits for the
  records of every peer without a deadline: a rank that does not run its part of a call leaves the FINISH kernels of
  the other ranks waiting.
- Interface naming: there is no FlashInfer counterpart of this module; the names follow the single-request
  `head_verify_q8` package.

## Data Contract

`plan()`: `norm_gamma` BF16 [7168] (applied as `1 + gamma`); `lm_head_shard` BF16 [25008, 7168], rows
`[25008 r, 25008 r + 25008)` of `lm_head.weight` on rank `r`.

`run()` (R = `max_requests`; the call works on rows `[0, 8 B)`, B the device word `num_requests`; row `8 b + j` belongs
to request `slots[b]`, whose id indexes the per-request tensors):

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `hidden`, `residual` | BF16 | [8 R, 7168] | the last layer's `hidden_states` and `residual_out`, identical on every rank |
| `draft_tokens` | int32 | [8 R] or [R, 8] | `[bonus, d1 .. d7]` of request `rid` at `[8 rid, 8 rid + 8)` |
| `accept_override` | int32 | [R] | per request id: 0 = greedy compare, `k` in `[1, 8]` = accept exactly `k` |
| `num_requests` | int32 | [1] | device word B in `[2, R]` |
| `slots` | int32 | [R] | `slots[b]` = the request id of rows `[8 b, 8 b + 8)` |
| `rows_cap` | int | | a multiple of 8 with `max(16, 8 B) <= rows_cap <= 8 R`: the launch grids (default `8 R`) |
| `target_predict`, `top_logit` | int32 / FP32 | [8 R] | outputs by row |
| `accept_len` | int32 | [R] | output by request id |
| `hidden_norm` | BF16 | [8 R, 7168] | output by row |

Numerics: `z = RN(FP32(hidden) + FP32(residual))`, `hidden_norm = B(RN(RN(z rs) RN(1 + gamma)))` with
`rs = (mean(z^2) + 1e-6)^-1/2`; every logit accumulates its 7168 products in FP32, is rounded once to BF16 and compared
after that rounding. These are the rounding rules of the single-request head, but the FP32 accumulation order of the
logits differs (a tensor-core GEMM whose K split depends on the geometry only), so results are not bit-identical to the
single-request head; near ties can pick a different id. Every row's results are the same whatever the other rows of
the call. All outputs are identical on every rank.

## Support Scope

- Validated: 8 x B300 (SM103, 148 SMs) in one node, CUDA IPC, 2 .. 64 requests per call.
- Compiles for `sm_103a` only. There is no SM100 / B200 implementation, and **B200 is not validated**.
- World size 8, 8 rows per request, V = 200064.

## Tests

On one node of 8 GPUs:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_head_verify_q8_tp8_batch.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

Without `torchrun` and `--high-tps-perf`,
`python -m pytest tests/inference/high_tps/msa_v2/test_head_verify_q8_tp8_batch.py` runs only the geometry and plan
checks, which need no GPU.
