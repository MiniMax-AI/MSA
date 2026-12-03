# TP16 Draft-Step Head (`inference.high_tps.msa_v2.tp16.head_draft_q1`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.head_draft_q1` computes the head of the M4 draft step in one kernel launch per rank: one selected row, TP16, BF16 layer boundary. Every rank runs the same kernel for its contiguous 12504-row shard of the 200064-row `lm_head`: the final Gemma RMSNorm of the row `row_sel - 1` of `x`, the BF16 logits of the shard, the argmax over the shard, and the merge of the 16 rank winners into the global argmax inside the kernel (value descending, the smaller id on ties). Every rank produces the complete `token` (int32 [1]), `hidden_norm` (BF16 [1, 7168]) and `top_logit` (FP32 [1]).

All three outputs are bit-identical on all ranks.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs; the `nvidia-imex` daemon healthy on all four nodes with the same node list.
- No separate install step: the repository only has to be importable from its root. The extension is JIT-compiled on the first `plan()` (built and cached separately from the other `high_tps` modules); the cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.head_draft_q1 import HeadDraftDecodeOutputs, HeadDraftDecodeTp16Wrapper

class HeadDraftDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_gamma: torch.Tensor, lm_head_shard: torch.Tensor) -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, row_sel: torch.Tensor, *,
            token: torch.Tensor | None = None, hidden_norm: torch.Tensor | None = None,
            top_logit: torch.Tensor | None = None) -> HeadDraftDecodeOutputs
    def close(self) -> None
    device: torch.device      # property
    rank: int                 # property
    retained_bytes: int       # property: lm_head pages + the norm weight kept per rank (about 179 MB)
    arena_bytes: int          # property: cross-rank communication memory (2 MiB)

class HeadDraftDecodeOutputs(NamedTuple):
    token: torch.Tensor
    hidden_norm: torch.Tensor
    top_logit: torch.Tensor
```

- `plan()` is collective (all 16 ranks of the default `torch.distributed` group call it together): it validates and packs this rank's `lm_head` shard into kernel pages, clones the norm weight, allocates and exchanges the cross-rank communication memory, and synchronizes the GPU; the caller may release its weight tensors afterwards. `plan()` must run outside CUDA Graph capture; after any weight change call `close()` and `plan()` again. The kernel pages are private to this module (they are not interchangeable with the pages of `head_verify_q8`; `plan()` always repacks from the public shard). One process may keep this wrapper planned together with the other `high_tps` wrappers (each owns its own communication memory).
- `run()` issues one kernel launch on the current stream with no host-device synchronization; when all three outputs are provided it allocates nothing and is CUDA-Graph capturable. Outputs passed as `None` are allocated on demand (not capturable). `row_sel` is read on the device at every call, so a captured graph follows its current value. All 16 ranks call `run()` for the same step together (the kernel waits for its peers inside the launch).
- **Launch ordering requirement.** Consecutive `run()` calls of one wrapper must be fully ordered on their stream: never launch them with programmatic dependent launch (`cudaLaunchAttributeProgrammaticStreamSerialization` / `griddepcontrol`), never let two calls of the same wrapper overlap on different streams, and never add programmatic edges between their kernel nodes in a captured graph. The kernel's rank-wide argmax word is reset at the end of every call and relies on the previous call having completed before the next one starts. Plain stream order and plain CUDA Graph edges (what `torch.cuda.graph` captures) satisfy this.
- `close()` is collective and idempotent.

## Data Contract

`plan()` inputs (all CUDA, contiguous, on `device`; rank `r` passes rows `[12504 r, 12504 r + 12504)` of `lm_head.weight`):

| Tensor | dtype | shape | Layout |
| --- | --- | --- | --- |
| `norm_gamma` | BF16 | [7168] | Gemma gamma of the final RMSNorm (applied as `1 + gamma`), identical on every rank |
| `lm_head_shard` | BF16 | [12504, 7168] | row `j` of the shard is vocabulary id `12504 r + j`; the vocabulary of 200064 ids is a multiple of 64 and splits into 16 equal shards without padding |

`run()` inputs / outputs:

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `x` | BF16 | [rows, 7168], rows >= 1 | read only, the candidate rows of the draft step (the draft layer's output rows), identical on every rank |
| `residual` | BF16 | [1, 7168] | read only, added to the selected row before the norm (the all-zero row in the draft step) |
| `row_sel` | int32 | [1] | read only, device word: the selected row is `x[row_sel - 1]`; values outside `[1, rows]` are clamped on the device |
| `token` | int32 | [1] | output, the global argmax id, identical on all ranks |
| `hidden_norm` | BF16 | [1, 7168] | output, the normalized selected row, identical on all ranks |
| `top_logit` | FP32 | [1] | output, `FP32(B(logit[token]))` |

Numerics (`B` = round to BF16, `RN` = FP32 rounding): `z = RN(FP32(x[row_sel - 1]) + FP32(residual))`; the RMSNorm statistic `mean(z^2)` is accumulated in FP32 in the order of `torch.mean` over one row of 7168, and `rs = (mean + 1e-6)^-1/2` is formed as the `rsqrt.approx` estimate refined by one FP64 Newton step and rounded once to FP32 (within one FP32 ulp of the correctly rounded value; relative error below 2^-23, inside the layer's 2^-20 budget); `hidden_norm = B(RN(RN(z rs) RN(1 + gamma)))`. Every logit accumulates the 7168 products of the normalized row and the BF16 weight row in FP32 (tensor-core FP32 accumulation in fixed chains and an FP32 fold in fixed order), is rounded once to BF16 and compared after that rounding: the argmax is the largest BF16 logit and, among equal BF16 logits (signed zeros compare equal), the smallest id, applied identically at every merge level so that the result is the same on every rank by construction. Ids outside the vocabulary never win. No value is flushed to zero.

Fixed geometry: Q = 1 (one selected row per call), H = 7168, V = 200064 (12504 per rank), world = 16. The vocabulary size is a compile-time constant of the kernel: the balanced streaming map of the shard is derived from it, so another vocabulary needs a re-derived map and a rebuild (it does not fail silently; the build stops).

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric).
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation and **B200 is not validated**.
- Fixed world size 16 and the fixed geometry above; other vocabularies and shardings are not supported. This module is the draft form (one selected row, no draft tokens, no accept chain); the eight-row verify-step head is `inference.high_tps.msa_v2.head_verify_q8`.
- Consecutive calls of one wrapper must be fully ordered on their stream (see the launch ordering requirement above).

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.head_draft_q1 import HeadDraftDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

head = HeadDraftDecodeTp16Wrapper()
head.plan(rank=rank, world_size=16, device=device, norm_gamma=norm_gamma, lm_head_shard=lm_head_shard)

token = torch.empty(1, dtype=torch.int32, device=device)
hnorm = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
top = torch.empty(1, dtype=torch.float32, device=device)
residual = torch.zeros(1, 7168, dtype=torch.bfloat16, device=device)
row_sel = torch.ones(1, dtype=torch.int32, device=device)   # device word: select row 0 of x

# CUDA-Graph capturable: all outputs preallocated, run() neither allocates nor synchronizes
result = head.run(x, residual, row_sel, token=token, hidden_norm=hnorm, top_logit=top)
head.close()
```

## Performance Tests

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_head_draft_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
# CPU only: the lossless page layout of plan()
pytest tests/inference/high_tps/msa_v2/test_head_draft_q1_pack.py -q
```
