# Single-Token TP16 Indexer + Attention Decode Layer (`inference.high_tps.msa_v2.tp16.indexer_attention_q1`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.indexer_attention_q1` is the single-token form of `inference.high_tps.msa_v2.tp16.indexer_attention`: it computes the sparse-attention half of an M4 layer in one `run()` call per rank per step for the MTP / NextN draft step (EAGLE speculative decoding at batch size 1 processes one draft token per step). The rank roles, the weight contract and the numerics are identical to the 8-token module (rank 0: indexer with 16 index heads, NVFP4 index KV cache, exact top-128 block selection with the block ids pushed directly to the other ranks; ranks 1..15: Q / K projection and RoPE, E4M3 K cache append, sparse attention over the selected blocks, MXFP8 o_proj, TP16 reduce-scatter / all-gather inside the kernel); each call processes one token: the inputs `x` and `residual` are BF16 [1, 7168], `positions` is int64 [1], every call appends exactly one row `past` to each cache, and the outputs are `attn_out`, `residual_out` (BF16 [1, 7168]) and, optionally, the MXFP8 normalized input `xq` / `xq_scales`.

`attn_out` is bit-identical on all ranks; `residual_out` is bit-exact. Block selection is exact: for every history length it equals the element-wise sorted top-128 (apart from the forced window, see the data contract).

## Installation and Dependencies

The same as `inference.high_tps.msa_v2.tp16.indexer_attention`:

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs; the `nvidia-imex` daemon healthy on every node with the same node list.
- No separate install step: the repository only has to be importable from its root. The extension is JIT-compiled on the first `plan()` (built and cached separately from the `indexer_attention` module); the cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.indexer_attention_q1 import (
    IndexerAttentionDraftDecodeOutputs, IndexerAttentionDraftDecodeTp16Wrapper, heads_of_rank)

def heads_of_rank(rank: int) -> int      # rank 0 -> 16 (index heads); ranks 1..8 -> 9; ranks 9..15 -> 8

class IndexerAttentionDraftDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             cache_capacity: int, input_gamma: torch.Tensor,
             # ranks 1..15 (attention)
             q_gamma: torch.Tensor | None = None, k_gamma: torch.Tensor | None = None,
             wq: torch.Tensor | None = None, wq_scales: torch.Tensor | None = None,
             wk: torch.Tensor | None = None, wk_scales: torch.Tensor | None = None,
             wo: torch.Tensor | None = None, wo_scales: torch.Tensor | None = None,
             # rank 0 (indexer)
             idx_wq: torch.Tensor | None = None, idx_wq_scales: torch.Tensor | None = None,
             idx_wk: torch.Tensor | None = None, idx_wk_scales: torch.Tensor | None = None,
             idx_q_gamma: torch.Tensor | None = None, idx_k_gamma: torch.Tensor | None = None,
             idx_compress_query: torch.Tensor | None = None, idx_lookahead: int = 0) -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *,
            past: int | torch.Tensor, past_max: int | None = None,
            positions: torch.Tensor, rope: torch.Tensor,
            cache: torch.Tensor | None = None,
            idx_cache: torch.Tensor | None = None, idx_cache_scales: torch.Tensor | None = None,
            idx_tail: torch.Tensor | None = None, x_idx: torch.Tensor | None = None,
            idx_force_begin: int, idx_force_end: int,
            attn_out: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            xq: torch.Tensor | None = None, xq_scales: torch.Tensor | None = None,
            xq_idx: torch.Tensor | None = None, xq_idx_scales: torch.Tensor | None = None,
            ) -> IndexerAttentionDraftDecodeOutputs
    def close(self) -> None
    device: torch.device      # property
    heads: int                # property: heads served by this rank (16 on rank 0)
    cache_capacity: int       # property
    retained_bytes: int       # property: weight pages + small vectors kept per rank
    arena_bytes: int          # property: cross-rank communication memory (10 MiB; larger on rank 0 when cache_capacity > 262144)

class IndexerAttentionDraftDecodeOutputs(NamedTuple):
    attn_out: torch.Tensor
    residual_out: torch.Tensor
    xq: torch.Tensor | None
    xq_scales: torch.Tensor | None
    xq_idx: torch.Tensor
    xq_idx_scales: torch.Tensor
```

- `plan()` is collective (all 16 ranks of the default `torch.distributed` group call it together): it validates and packs the weights of this rank's role, allocates and exchanges the cross-rank communication memory, then synchronizes the GPU; the caller may release the original weight tensors afterwards. The role follows `rank` (0 = indexer); the other role's keyword tensors must be `None`. `plan()` must run outside CUDA Graph capture; after any weight or `cache_capacity` change call `close()` and `plan()` again. One process may keep an `indexer_attention` and an `indexer_attention_q1` wrapper planned at the same time (each owns its own communication memory).
- `run()` issues the kernel launches of one step on the current stream with no host-device synchronization (rank 0: the persistent indexer kernel and its dependent output-exchange kernel; ranks 1..15: one persistent attention kernel that performs its own operand transfers and the output-exchange receive); when `attn_out` and `residual_out` are supplied it allocates nothing and is CUDA-Graph capturable. `None` outputs are allocated eagerly (not capturable). `past` is either a Python int (captured by value into the graph, so a different value needs a new capture) or an int32 `[1]` CUDA tensor that the kernels read at launch (`past_max`, the upper bound of the device value, is then required; it is checked against `cache_capacity` and selects the indexer image; that image then serves every device value `past <= past_max`, the short histories of a long-context plan included), so one captured graph replays with every `past` a preceding kernel writes. `xq` / `xq_scales` are optional outputs and must be passed together.
- `close()` is collective and idempotent.

## Data Contract

`plan()` inputs are identical to `inference.high_tps.msa_v2.tp16.indexer_attention` (all CUDA, contiguous, on `device`; `heads = heads_of_rank(rank)`):

| Tensor | Ranks | dtype | shape | Layout |
| --- | --- | --- | --- | --- |
| `input_gamma` | all | BF16 | [7168] | Input RMSNorm gamma (applied as `1 + gamma`) |
| `q_gamma`, `k_gamma` | 1..15 | BF16 | [256] | Q / K RMSNorm gamma |
| `wq`, `wq_scales` | 1..15 | uint8 | [heads*256, 7168], [heads*256, 224] | E4M3 weights + UE8M0 group32 scales |
| `wk`, `wk_scales` | 1..15 | uint8 | [256, 7168], [256, 224] | same |
| `wo`, `wo_scales` | 1..15 | uint8 | [7168, heads*192], [7168, heads*6] | same |
| `idx_wq`, `idx_wq_scales` | 0 | uint8 | [2048, 7168], [2048, 224] | Index Q projection |
| `idx_wk`, `idx_wk_scales` | 0 | uint8 | [128, 7168], [128, 224] | Index K projection |
| `idx_q_gamma`, `idx_k_gamma` | 0 | BF16 | [128] | Index Q / K RMSNorm gamma |
| `idx_compress_query` | 0 | BF16 | [128] | Compression query (plan-owned) |
| `idx_lookahead` | all | int | scalar | 0 = shared input; 1 = separate `x_idx` |

`run()` inputs / outputs:

| Tensor | Ranks | dtype | shape | Semantics |
| --- | --- | --- | --- | --- |
| `x`, `residual` | all | BF16 | [1, 7168] | read only |
| `past` | all | int or int32 tensor | scalar or [1] | Cached token count P, `0 <= past`, `past + 1 <= cache_capacity`; int: captured by value into a graph; int32 `[1]` CUDA tensor: read at launch, `0 <= *past <= past_max` |
| `past_max` | all | int | scalar | Required with the tensor form of `past`: its upper bound, `past_max + 1 <= cache_capacity`; `None` with the int form |
| `positions` | all | int64 | [1] | RoPE table row of the token, in `[0, rope.shape[0])` |
| `rope` | all | FP32 | [rows, 64] | `[cos(32) \| sin(32)]` per row |
| `cache` | 1..15 | uint8 | [cache_capacity, 1, 256] | E4M3 K cache; row `past` is written in place |
| `idx_cache` | 0 | uint8 | [ceil(cache_capacity / 16), 4, 64] | Four NVFP4 centroid rows per block |
| `idx_cache_scales` | 0 | uint8 | [ceil(cache_capacity / 16), 4, 8] | UE4M3 group-16 scales, bytes in [0x00, 0x7E] |
| `idx_tail` | 0 | BF16 | [32, 128] | Mutable rotated-K ring |
| `x_idx` | all | BF16 | [1, 7168] | Read by rank 0 in lookahead mode |
| `idx_force_begin`, `idx_force_end` | all | int | scalar | Forced window, begin `>= 0`, end `>= 1`, sum `<= 128` |
| `attn_out` | all | BF16 | [1, 7168] | output, bit-identical on all ranks |
| `residual_out` | all | BF16 | [1, 7168] | output, `= B(RN(FP32(x) + FP32(residual)))`, bit-exact |
| `xq`, `xq_scales` | all | uint8 | [1, 7168], [1, 224] | optional outputs: E4M3 payload and UE8M0 scales of the MXFP8 normalized input |
| `xq_idx` | all | uint8 | [1, 7168] | Indexer auxiliary output; zero on attention ranks |
| `xq_idx_scales` | all | uint8 | [1, 224] | Indexer auxiliary scales; zero on attention ranks |

Layer-input mapping of the draft step: `x` is the `eh_proj` output row of the NextN layer and `residual` is an all-zero BF16 [1, 7168]; `residual_out` then equals `x` bit-exactly (the `transformer_layer(residual=None)` semantics). All other cache rows (the history `[0, past)` and the unused capacity `(past, cache_capacity)`) are left unchanged.

Forced window: the token sees `C = floor(past / 16) + 1` blocks; the forced set is `F = [0, min(idx_force_begin, C)) ∪ [max(C - idx_force_end, 0), C)`. When `C <= 128` (that is, `past <= 2047`) every block is selected; otherwise exactly 128 blocks are selected (forced blocks always, the rest by score), ties resolve to the smaller id.

Numerics as in the `indexer_attention` module: all accumulation is FP32 and rounds to BF16 only at the layer boundaries; the RMSNorm statistics follow torch's reduction order; the index Q / K projections are exactly rounded (the exact real dot product rounded once to FP32, then to BF16). The roped index Q row of every head is quantized to NVFP4 like the centroid rows (one E4M3 scale per 16 dims `E4M3(RN(amax x RN(1 / 6)))` with amax the largest magnitude of the group (= E4M3(RN(amax / 6)) for a BF16 row), E4M3 saturating at 448, E2M1 codes rounded to nearest even and saturating at 6, codes 0 under a zero scale, global scale 1); the block scorer multiplies the decoded Q and centroid values exactly and accumulates the products in FP32 (order not specified), and the block score is the FP16 value `F16(clamp(RN(m x c), -65504, 65504))`, `c = RN(RN(128^-0.5) x RN(log2 e))` (the score of the production FP16 indexer), with m the maximum of these dot products over the block's four centroid rows and the 16 heads.

Fixed geometry: Q = 1, H = 7168, D = 256, V = 192, 64 RoPE dims, 16-token blocks, TopK 128, world = 16.

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric), history lengths P from 0 to 196608.
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation and **B200 is not validated**.
- Fixed world size 16 and the fixed geometry above; single token only (use `inference.high_tps.msa_v2.tp16.indexer_attention` for 8 tokens).

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.indexer_attention_q1 import IndexerAttentionDraftDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

idx_lookahead = 0
indexer_attention = IndexerAttentionDraftDecodeTp16Wrapper()
if rank == 0:
    indexer_attention.plan(rank=rank, world_size=16, device=device, cache_capacity=cap, input_gamma=g,
            idx_wq=idx_wq, idx_wq_scales=idx_wq_scales, idx_wk=idx_wk, idx_wk_scales=idx_wk_scales,
            idx_q_gamma=idx_q_gamma, idx_k_gamma=idx_k_gamma, idx_compress_query=idx_compress_query, idx_lookahead=idx_lookahead)
else:
    indexer_attention.plan(rank=rank, world_size=16, device=device, cache_capacity=cap, input_gamma=g,
            q_gamma=q_gamma, k_gamma=k_gamma, wq=wq, wq_scales=wq_scales,
            wk=wk, wk_scales=wk_scales, wo=wo, wo_scales=wo_scales)

attn_out = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
attn_residual = torch.empty_like(attn_out)

# CUDA-Graph capturable: outputs preallocated, run() neither allocates nor synchronizes; past is an int (captured by value) or an int32 [1] device tensor (+ past_max)
out = indexer_attention.run(x, residual, past=past, positions=positions, rope=rope,
             cache=cache if rank else None,
             idx_cache=idx_cache if rank == 0 else None,
             idx_cache_scales=idx_cache_scales if rank == 0 else None,
             idx_tail=idx_tail if rank == 0 else None,
             idx_force_begin=1, idx_force_end=9,
             attn_out=attn_out, residual_out=attn_residual)
indexer_attention.close()
```

## Performance Tests

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_indexer_attention_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```

## Compressed Index Cache

The rank-0 index cache stores four NVFP4 centroid rows per 16-token block: `idx_cache` is uint8 `[ceil(cache_capacity / 16), 4, 64]` and `idx_cache_scales` is uint8 `[ceil(cache_capacity / 16), 4, 8]`. Pass the BF16 `[128]` compression query to `plan(idx_compress_query=...)` and the mutable BF16 `[32, 128]` ring to `run(idx_tail=...)`. A call updates centroid rows only when it completes a block.

`plan(idx_lookahead=0)` uses the shared attention input image. With `idx_lookahead=1`, rank 0 must pass a BF16 `x_idx` with the same shape as `x`; it supplies the independent indexer input. Attention inputs are unchanged. `idx_force_end` must be at least one. The outputs additionally expose `xq_idx` and `xq_idx_scales`; these are zero on attention ranks. Auxiliary output buffers belong to the wrapper when the caller does not supply them, and are released by `close()`. All outputs are written on every invocation.
