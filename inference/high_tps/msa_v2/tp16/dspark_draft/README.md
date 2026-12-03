# TP16 DSpark Draft Step (`inference.high_tps.msa_v2.tp16.dspark_draft`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.dspark_draft` runs the DSpark draft of the M4 speculative decode step on 16 GPUs (TP16, one greedy request). One draft step is one chain of 12 programmatically dependent launches on the caller's stream:

- **Commit**: the context K / V of the accepted verify rows. The five target feature rows go through `fc`, `hidden_norm`, and per layer `k_norm(W_k h)` + RoPE and `W_v h`, into the draft's context caches.
- **Backbone**: five decoder layers (sliding-window attention with one KV head, SwiGLU-OAI MLP) over the anchor token and six mask tokens.
- **Head**: `lm_head` plus seven sequential greedy markov steps, which produce the 7 draft ids.

Every rank computes its tensor-parallel shard and produces bit-identical ids, final rows and caches.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain; the `nvidia-imex` daemon healthy on all nodes.
- No separate install step: the extension is JIT-compiled on the first `plan()` and cached under `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.dspark_draft import DSparkDraftDecodeTp16Wrapper, draft_plan_tensors

def draft_plan_tensors(weights: Mapping[str, torch.Tensor], *, rank: int, world_size: int,
                       device: torch.device) -> dict[str, torch.Tensor]

class DSparkDraftDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device, weights: Mapping[str, torch.Tensor],
             embed_table: torch.Tensor, lm_head_shard: torch.Tensor, rope: torch.Tensor, aux8: torch.Tensor,
             cache_capacity: int, mask_token_id: int, rms_norm_eps: float = 1e-6) -> None
    def reset(self) -> None
    def commit(self, start: int, rows: int) -> None
    def draft(self, anchor: int, past: int) -> torch.Tensor
    def bind_step(self, past_verify: torch.Tensor, accept_len: torch.Tensor, draft_tokens: torch.Tensor) -> None
    def run_step(self, parity: int) -> None
    def close(self) -> None
    ids: torch.Tensor                      # int32 [7]: the ids of the last draft
    hidden: torch.Tensor                   # property, bf16 [7, 7168]: the final-normed rows of the last draft
    def context_cache(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]   # bf16 [cache_capacity, 256] K and V
```

- `draft_plan_tensors()` slices this rank's operands from the full draft checkpoint tensors (names without the checkpoint prefix, for example `layers.0.decoder_layer.self_attn.q_proj.weight`, `fc.weight`, `markov_head.markov_w2.weight`).
- `plan()` is collective: all 16 ranks call it together. It binds the operands, allocates the context caches and the step tensors, and exchanges the per-rank communication memory (a 32 MiB fabric arena per rank). It must run outside CUDA Graph capture.
- `reset()` starts a new request (host-side state only; the caches are overwritten by position).
- **Host-driven step**: `commit(start, rows)` writes the context K / V of positions `[start, start + rows)` from rows `0 .. rows - 1` of `aux8`. Then `draft(anchor, past)` drafts the 7 tokens after `anchor` at position `past`; the context must hold rows `[0, past)`. Host-driven commits extend the context in order from `reset()`, and `draft()` checks that `past` equals the committed rows. The values are launch arguments, so a captured graph replays the values it was captured with. The block rows occupy positions `past .. past + 6`, so `past + 7 <= cache_capacity`.
- **Device-resident step**: `bind_step()` binds the verify step's control words once. `run_step(p)`, which can be captured once per parity `p`, commits rows `[past_verify[p], past_verify[p] + accept_len)` and drafts at `past_verify[1 - p]` with anchor `draft_tokens[1 - p][0]`. It writes the 7 ids to `ids` and to `draft_tokens[1 - p][1 .. 7]`.
- Every call only enqueues work on the current stream, with no host-device synchronization and no allocation, and is CUDA-Graph capturable. All 16 ranks issue the same calls in the same order.
- **Exclusive GPU requirement**: the kernels are persistent, with one CTA per SM and grid = SM count. Do not run other kernels concurrently with a draft step. A step's launches are programmatic dependents of each other; consecutive steps are ordered by the stream.
- `close()` is collective and idempotent.

## Data Contract

`plan()` inputs (CUDA, contiguous, 16-byte aligned, on `device`):

| Tensor | dtype | shape | Layout |
| --- | --- | --- | --- |
| `weights` | | | the output of `draft_plan_tensors()` for this rank: MXFP8 projections as e4m3 codes with UE8M0 group-of-32 codes, BF16 norms (Gemma, applied as `1 + w`), BF16 `fc` rows `[448 r, 448 r + 448)`, BF16 `markov_w1` (replicated) and `markov_w2` rows `[12504 r, 12504 r + 12504)` |
| `embed_table` | BF16 | [200064, 7168] | the target's token embedding, identical on every rank |
| `lm_head_shard` | BF16 | [12504, 7168] | rows `[12504 r, 12504 r + 12504)` of the target's `lm_head` |
| `rope` | FP32 | [>= cache_capacity, 64] | per absolute position: 32 cos values, then 32 sin values (the target's table) |
| `aux8` | BF16 | [5, 8, 7168] | the target feature rows of the 8 verify rows (layers 4, 19, 35, 51, 67); a commit reads rows `0 .. rows - 1` |

Step control words (`bind_step()`): `past_verify` int32 [2], `accept_len` int32 [1], `draft_tokens` int32 [2, 8].

Numerics:
- The decoder-layer and context K / V projections are MXFP8 W8A8. Activations are quantized per 32 values: the UE8M0 scale is the smallest power of two that brings the group's magnitude within 448, and the values round to E4M3 with round-to-nearest-even and saturation. Products accumulate in FP32.
- The TP16 sums of `o_proj` and `down` add the 16 BF16 partials in rank order in FP32, then round once to BF16.
- RMSNorm statistics use one fixed reduction order on every rank.
- Attention keeps BF16 probabilities in P @ V with an FP32 log-sum-exp merge.
- `fc` and `lm_head` are BF16 GEMMs with FP32 accumulation.
- A markov step value is `bf16(f32(base) + f32(bf16(markov_w2 . markov_w1[prev])))`. The pick is the largest value, the smallest id on ties.
- This module is compiled with multiply-add contraction.

Fixed geometry: 5 layers, H = 7168, 128 query heads (8 per rank), one KV head of 256 with a 64-dimension rotary part, FFN 20480 (1280 per rank), vocabulary 200064 (12504 per rank), markov rank 256, sliding window 2048, 7 draft rows, 8 commit rows, world = 16.

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric).
- Compiles for `sm_103a` only. There is no SM100 / B200 implementation, and **B200 is not validated**.
- Fixed world size 16 and the fixed geometry above; greedy drafting only.

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.dspark_draft import DSparkDraftDecodeTp16Wrapper, draft_plan_tensors

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

ops = draft_plan_tensors(checkpoint, rank=rank, world_size=16, device=device)
draft = DSparkDraftDecodeTp16Wrapper()
draft.plan(rank=rank, world_size=16, device=device, weights=ops, embed_table=embed, lm_head_shard=lm_head_shard,
           rope=rope, aux8=aux8, cache_capacity=16384 + 15, mask_token_id=200058)

draft.reset()                      # a new request
draft.commit(0, 8)                 # context rows 0 .. 7 from aux8
ids = draft.draft(anchor, 8)       # int32 [7]

draft.bind_step(past_verify, accept_len, draft_tokens)
graphs = []
for p in range(2):                 # one graph per verify parity
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        draft.run_step(p)
    graphs.append(g)
draft.close()
```

## Tests

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_dspark_draft_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```
