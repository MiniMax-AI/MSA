# Single-Token TP16 NextN Glue (`inference.high_tps.msa_v2.tp16.nextn_glue_q1`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.nextn_glue_q1` computes the input of the M4 NextN (MTP) draft layer for one row in one kernel launch per rank: the draft chain of EAGLE speculative decoding at batch size 1 feeds the previous draft token and the previous draft layer's normalized hidden row into the next draft step. 1 row, TP16, BF16 layer boundary. Every rank runs the same kernel for its contiguous 448-row slice of the output rows of `eh_proj`: the gather of the embedding row by token id (zero when the position is 0), the Gemma RMSNorm of the embedding row and of the previous hidden row, the projection of the concatenated normalized row `[enorm(e) | hnorm(prev_hidden)]` against the slice over the complete K = 14336, and the all-gather of the 16 BF16 slices inside the kernel. Every rank produces the complete `h` (BF16 [1, 7168]). The eight-row form of the verify step is `inference.high_tps.msa_v2.tp16.nextn_glue_q8`.

`h` is bit-identical on all ranks.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 128 SMs (the kernel runs as 32 co-resident clusters of four CTAs; `plan()` checks that the device can hold them); the `nvidia-imex` daemon healthy on all four nodes with the same node list.
- No separate install step: the repository only has to be importable from its root. The extension is JIT-compiled on the first `plan()` (built and cached separately from the other `high_tps` modules); the cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.nextn_glue_q1 import NextnGlueDraftDecodeOutputs, NextnGlueDraftDecodeTp16Wrapper

class NextnGlueDraftDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             embed_table: torch.Tensor, enorm_gamma: torch.Tensor, hnorm_gamma: torch.Tensor,
             eh_proj_shard: torch.Tensor) -> None
    def run(self, tokens: torch.Tensor, prev_hidden: torch.Tensor, positions: torch.Tensor, *,
            h: torch.Tensor | None = None) -> NextnGlueDraftDecodeOutputs
    def close(self) -> None
    device: torch.device      # property
    rank: int                 # property
    vocab_size: int           # property: row count V of the planned embedding table
    retained_bytes: int       # property: eh_proj pages + the two norm weights kept per rank (about 12.9 MB)
    arena_bytes: int          # property: cross-rank communication memory (1 MiB, mapped at the fabric granularity: 2 MiB on GB300)

class NextnGlueDraftDecodeOutputs(NamedTuple):
    h: torch.Tensor
```

- `plan()` is collective (all 16 ranks of the default `torch.distributed` group call it together): it validates and packs this rank's `eh_proj` slice into kernel pages, clones the two norm weights, allocates and exchanges the cross-rank communication memory, and synchronizes the GPU; the caller may release `enorm_gamma`, `hnorm_gamma` and `eh_proj_shard` afterwards. `embed_table` is not copied: it is read in place by every `run()` and must stay allocated and unchanged until `close()`. `plan()` must run outside CUDA Graph capture; after any weight change call `close()` and `plan()` again. One process may keep this wrapper planned together with the other `high_tps` wrappers (each owns its own communication memory). The layout of the packed pages is internal to this module: every `plan()` rebuilds it from `eh_proj_shard`, and pages built by `inference.high_tps.msa_v2.tp16.nextn_glue_q8` or by another version of this module are not interchangeable with this kernel.
- `run()` issues one kernel launch on the current stream with no host-device synchronization; when `h` is provided it allocates nothing and is CUDA-Graph capturable (`h=None` allocates the output, not capturable). `tokens`, `prev_hidden` and `positions` are read on the device, so a captured graph follows their current values. All 16 ranks call `run()` for the same step together (the kernel waits for its peers inside the launch), and every rank issues the same sequence of calls per planned wrapper.
- `close()` is collective and idempotent.

## Data Contract

`plan()` inputs (all CUDA, contiguous, on `device`; rank `r` passes rows `[448 r, 448 r + 448)` of `eh_proj.weight`):

| Tensor | dtype | shape | Layout |
| --- | --- | --- | --- |
| `embed_table` | BF16 | [V, 7168] | the replicated embedding table, any V >= 1, identical on every rank; read in place |
| `enorm_gamma` | BF16 | [7168] | Gemma gamma of the embedding norm (applied as `1 + gamma`), identical on every rank |
| `hnorm_gamma` | BF16 | [7168] | Gemma gamma of the previous-hidden norm (applied as `1 + gamma`), identical on every rank |
| `eh_proj_shard` | BF16 | [448, 14336] | row `j` of the slice is output row `448 r + j` of `eh_proj.weight`; the K axis is `[embedding norm (7168) | previous-hidden norm (7168)]` |

`run()` inputs / output:

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `tokens` | int32 | [1] | read only, the id whose embedding row is gathered (the previous draft token); `0 <= id < V` (not checked on the device), identical on every rank |
| `prev_hidden` | BF16 | [1, 7168] | read only, the post-norm hidden row of the previous draft step, identical on every rank |
| `positions` | int64 | [1] | read only; only the predicate `positions[0] == 0` is used (the embedding row is zero before the norm) |
| `h` | BF16 | [1, 7168] | output, the NextN layer input, identical on all ranks |

Numerics (`B` = round to BF16, `RN` = FP32 rounding): `e = embed_table[tokens[0]]` (the BF16 bytes verbatim; zero where `positions[0] == 0`); for each norm the statistic `mean(v^2)` of the FP32 row is accumulated in FP32 (fixed association), `rs = (mean + 1e-6)^-1/2` is formed in FP32 within 2^-20 relative of the exact value, and the normalized row is `B(RN(RN(v rs) RN(1 + gamma)))`; every element of `h` accumulates the 14336 products of the concatenated normalized row and the BF16 weight row in FP32 (tensor-core FP32 accumulation and FP32 folds of the partial sums) and is rounded once to BF16; the all-gather moves those bytes unchanged. No value is flushed to zero. The FP32 association of the norm statistic and the inverse square root may move an element of the normalized row, and through it an element of `h`, across one BF16 rounding boundary relative to an FP32 torch evaluation of the same formulas.

Fixed geometry: Q = 1, H = 7168, K = 14336 (448 output rows per rank), world = 16; V is free.

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric) for all fixture cases of the repository test at both table sizes.
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation and **B200 is not validated**.
- Fixed world size 16 and the fixed geometry above; other row counts and shardings are not supported. This module is the one-row form (the draft chain); the eight-row form of the verify step is `inference.high_tps.msa_v2.tp16.nextn_glue_q8`.

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.nextn_glue_q1 import NextnGlueDraftDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

glue = NextnGlueDraftDecodeTp16Wrapper()
glue.plan(rank=rank, world_size=16, device=device, embed_table=embed_table,
          enorm_gamma=enorm_gamma, hnorm_gamma=hnorm_gamma, eh_proj_shard=eh_proj_shard)

h = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)

# CUDA-Graph capturable: the output preallocated, run() neither allocates nor synchronizes
result = glue.run(draft_token, draft_hidden_norm, draft_position, h=h)
glue.close()
```

## Performance Tests

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_nextn_glue_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
