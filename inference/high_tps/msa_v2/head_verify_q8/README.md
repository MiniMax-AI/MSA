# Verify-Step Head on 16 or 8 Ranks (`inference.high_tps.msa_v2.head_verify_q8`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.head_verify_q8` computes the head of the M4 verify step in one short chain of three dependent kernel launches per rank: 8 rows, BF16 layer boundary, on 16 ranks (`HeadVerifyDecodeTp16Wrapper`) or on the 8 ranks of one node (`HeadVerifyDecodeTp8Wrapper`). Every rank runs the same chain for its contiguous shard of the 200064-row `lm_head` (12504 rows on 16 ranks, 25008 on 8): the final Gemma RMSNorm of the eight rows, the BF16 logits of the shard, the per-row argmax over the shard, the merge of the rank winners into the global argmax inside the kernels (value descending, the smaller id on ties), and the greedy accept chain against the draft tokens. Every rank produces the complete `target_predict` (int32 [8]), `accept_len` (int32 [1]), `hidden_norm` (BF16 [8, 7168]) and `top_logit` (FP32 [8]).

All four outputs are bit-identical on all ranks.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16 (`HeadVerifyDecodeTp16Wrapper`) or 8 (`HeadVerifyDecodeTp8Wrapper`).
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 ranks: 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs; the `nvidia-imex` daemon healthy on all four nodes with the same node list. The cross-rank memory is mapped through the fabric.
- 8 ranks: 8 SM103 (B300) GPUs of one node connected by NVLink, each exposing at least 148 SMs (the kernels run a persistent grid of 148 CTAs); the cross-rank memory is mapped with CUDA IPC (no IMEX fabric). `plan()` raises on every rank when a rank's device has fewer SMs.
- No separate install step: the repository only has to be importable from its root. Each class JIT-compiles its extension on its first `plan()` (built and cached separately from the other `high_tps` modules); the cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.head_verify_q8 import (
    HeadVerifyDecodeOutputs, HeadVerifyDecodeTp8Wrapper, HeadVerifyDecodeTp16Wrapper, vocab_shard)

def vocab_shard(world_size: int) -> int   # lm_head rows of one rank: 12504 (world_size 16) or 25008 (world_size 8)

class HeadVerifyDecodeTp16Wrapper:   # 16 ranks; HeadVerifyDecodeTp8Wrapper: the same methods and properties on 8 ranks
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_gamma: torch.Tensor, lm_head_shard: torch.Tensor) -> None
    def run(self, hidden: torch.Tensor, residual: torch.Tensor,
            draft_tokens: torch.Tensor, accept_override: torch.Tensor, *,
            target_predict: torch.Tensor | None = None, accept_len: torch.Tensor | None = None,
            hidden_norm: torch.Tensor | None = None, top_logit: torch.Tensor | None = None) -> HeadVerifyDecodeOutputs
    def close(self) -> None
    device: torch.device      # property
    rank: int                 # property
    world_size: int           # property: 16 (8 for HeadVerifyDecodeTp8Wrapper)
    retained_bytes: int       # property: lm_head pages + the norm weight kept per rank (about 179 MB; 359 MB on 8 ranks)
    arena_bytes: int          # property: cross-rank communication memory (2 MiB)

class HeadVerifyDecodeOutputs(NamedTuple):
    target_predict: torch.Tensor
    accept_len: torch.Tensor
    hidden_norm: torch.Tensor
    top_logit: torch.Tensor
```

- `plan()` is collective (all ranks of the default `torch.distributed` group call it together): `world_size` must be the class's group size and the size of the process group, and `rank` the process-group rank. It validates and packs this rank's `lm_head` shard into kernel pages, clones the norm weight, allocates and exchanges the cross-rank communication memory, and synchronizes the GPU; the caller may release its weight tensors afterwards. `plan()` must run outside CUDA Graph capture; after any weight change call `close()` and `plan()` again. One process may keep this wrapper planned together with the other `high_tps` wrappers (each owns its own communication memory).
- `run()` issues three dependent kernel launches on the current stream with no host-device synchronization (the second and the third launch carry the programmatic stream-serialization attribute, so the chain is one unit of work for the stream and for CUDA Graph capture); when all four outputs are provided it allocates nothing and is CUDA-Graph capturable. Outputs passed as `None` are allocated on demand (not capturable). `draft_tokens` and `accept_override` are read on the device, so a captured graph follows their current values. All ranks call `run()` for the same step together (the kernels wait for their peers inside the chain).
- `close()` is collective and idempotent. The properties raise before `plan()`.

## Data Contract

`plan()` inputs (all CUDA, contiguous, on `device`; with `S = vocab_shard(world_size)`, rank `r` passes rows `[S r, S r + S)` of `lm_head.weight`):

| Tensor | dtype | shape | Layout |
| --- | --- | --- | --- |
| `norm_gamma` | BF16 | [7168] | Gemma gamma of the final RMSNorm (applied as `1 + gamma`), identical on every rank |
| `lm_head_shard` | BF16 | [S, 7168] | row `j` of the shard is vocabulary id `S r + j`; the vocabulary of 200064 ids is a multiple of 64 and splits into 16 shards of 12504 rows or 8 shards of 25008 rows without padding |

`run()` inputs / outputs:

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `hidden`, `residual` | BF16 | [8, 7168] | read only (`hidden_states` and `residual_out` of the last layer, identical on every rank) |
| `draft_tokens` | int32 | [8] | read only, `[bonus, d1 .. d7]`; ids in `[0, 200064)` |
| `accept_override` | int32 | [1] | read only, device word: 0 = greedy compare, `k` in `[1, 8]` = accept exactly `k` |
| `target_predict` | int32 | [8] | output, the global argmax id of every row, identical on all ranks |
| `accept_len` | int32 | [1] | output, `accept_override` when positive, else `1 + ` the number of leading `j` in `1..7` with `draft_tokens[j] == target_predict[j - 1]` |
| `hidden_norm` | BF16 | [8, 7168] | output, the normalized rows, identical on all ranks |
| `top_logit` | FP32 | [8] | output, `FP32(B(logit[i, target_predict[i]]))` |

The emitted tokens of a step are `target_predict[0 .. accept_len - 1]`.

Numerics (`B` = round to BF16, `RN` = FP32 rounding), the same on both group sizes: `z = RN(FP32(hidden) + FP32(residual))`; the RMSNorm statistic `mean(z^2)` is accumulated in FP32 (fixed association), `rs = (mean + 1e-6)^-1/2` is formed in FP32 within 2^-20 relative of the exact value, and `hidden_norm = B(RN(RN(z rs) RN(1 + gamma)))`. Every logit accumulates the 7168 products of the normalized row and the BF16 weight row in FP32 (tensor-core FP32 accumulation and an FP32 fold), is rounded once to BF16 and compared after that rounding: the argmax is the largest BF16 logit and, among equal BF16 logits (signed zeros compare equal), the smallest id, applied identically at every merge level so that the result is the same on every rank by construction. Ids outside the vocabulary never win. No value is flushed to zero.

Fixed geometry: Q = 8, H = 7168, V = 200064; world = 16 (12504 rows per rank) or 8 (25008 rows per rank).

## Support Scope

- Validated: `HeadVerifyDecodeTp16Wrapper` on 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric); `HeadVerifyDecodeTp8Wrapper` on 8 x B300 (SM103, 148 SMs, one node, CUDA IPC).
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation and **B200 is not validated**.
- World sizes 16 and 8, one class per group size, with the fixed geometry above; other row counts, vocabularies and shardings are not supported. This module is the verify form (eight rows, draft tokens, accept chain); a single-row draft-step head is not part of it.

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.head_verify_q8 import HeadVerifyDecodeTp8Wrapper, HeadVerifyDecodeTp16Wrapper, vocab_shard

dist.init_process_group("nccl")
rank, world_size = dist.get_rank(), dist.get_world_size()   # 16, or 8 on one 8 x B300 node
device = torch.device("cuda", rank % torch.cuda.device_count())

shard = vocab_shard(world_size)
lm_head_shard = lm_head_weight[shard * rank : shard * (rank + 1)].to(device)
head = HeadVerifyDecodeTp16Wrapper() if world_size == 16 else HeadVerifyDecodeTp8Wrapper()
head.plan(rank=rank, world_size=world_size, device=device, norm_gamma=norm_gamma, lm_head_shard=lm_head_shard)

predict = torch.empty(8, dtype=torch.int32, device=device)
accept = torch.empty(1, dtype=torch.int32, device=device)
hnorm = torch.empty(8, 7168, dtype=torch.bfloat16, device=device)
top = torch.empty(8, dtype=torch.float32, device=device)

# CUDA-Graph capturable: all outputs preallocated, run() neither allocates nor synchronizes
result = head.run(hidden, residual, draft_tokens, accept_override,
                  target_predict=predict, accept_len=accept, hidden_norm=hnorm, top_logit=top)
head.close()
```

## Performance Tests

16 ranks:

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_head_verify_q8_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```

8 ranks, on one node of 8 GPUs (the same checks plus a torch argmax reference and ties at the shard edges):

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_head_verify_q8_tp8_perf.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```
