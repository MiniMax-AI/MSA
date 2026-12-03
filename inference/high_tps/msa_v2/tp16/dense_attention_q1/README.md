# Single-Token TP16 Dense Attention Decode Layer (`inference.high_tps.msa_v2.tp16.dense_attention_q1`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.dense_attention_q1` is the single-token form of `inference.high_tps.msa_v2.tp16.dense_attention_q8`: it computes the attention half of a dense M4 layer (a layer without indexer and block selection) in one kernel launch per rank per decode step for the plain, non-speculative decode row (one token per step). The weight contract and the numerics are those of the eight-token module. Every rank runs the same persistent 152-CTA kernel for its eight query heads (heads `8 * rank .. 8 * rank + 7` of the 128) and the single K / V head of the layer, whose projection weights and E4M3 caches are replicated on every rank: input RMSNorm and MXFP8 quantization of the row, the MXFP8 Q / K / V projections, Q / K RMSNorm and RoPE, the K and V cache append, dense causal attention over the whole history, the MXFP8 output projection and the TP16 reduce-scatter / all-gather of the output inside the kernel. Each call processes one token: the inputs `x` and `residual` are BF16 [1, 7168], `positions` is int64 [1], every call appends exactly one row `past` to each cache, and every rank writes the complete `attn_out` and `residual_out` (BF16 [1, 7168]) and, optionally, the MXFP8 normalized input `xq` / `xq_scales`.

`attn_out` is bit-identical on all ranks; `residual_out` is bit-exact. The attention body has two forms chosen from `past` (`past <= 37887` and `past >= 37888`) with the same numerics.

## Installation and Dependencies

The same as `inference.high_tps.msa_v2.tp16.dense_attention_q8`:

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs; the `nvidia-imex` daemon healthy on all four nodes with the same node list.
- No separate install step: the repository only has to be importable from its root. The extension is JIT-compiled on the first `plan()` (built and cached separately from the other `high_tps` modules); the cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.dense_attention_q1 import DenseAttentionDecodeQ1Outputs, DenseAttentionDecodeQ1Tp16Wrapper

class DenseAttentionDecodeQ1Tp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             cache_capacity: int, input_gamma: torch.Tensor,
             q_gamma: torch.Tensor, k_gamma: torch.Tensor,
             wq: torch.Tensor, wq_scales: torch.Tensor,
             wk: torch.Tensor, wk_scales: torch.Tensor,
             wv: torch.Tensor, wv_scales: torch.Tensor,
             wo: torch.Tensor, wo_scales: torch.Tensor) -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *,
            past: int | torch.Tensor, past_max: int | None = None,
            positions: torch.Tensor, rope: torch.Tensor,
            k_cache: torch.Tensor, v_cache: torch.Tensor,
            attn_out: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            xq: torch.Tensor | None = None, xq_scales: torch.Tensor | None = None,
            ) -> DenseAttentionDecodeQ1Outputs
    def close(self) -> None
    device: torch.device      # property
    heads: int                # property: query heads served by every rank (8)
    cache_capacity: int       # property
    retained_bytes: int       # property: weight pages + small vectors kept per rank (about 34 MB)
    arena_bytes: int          # property: cross-rank communication memory (16 MiB)

class DenseAttentionDecodeQ1Outputs(NamedTuple):
    attn_out: torch.Tensor
    residual_out: torch.Tensor
    xq: torch.Tensor | None
    xq_scales: torch.Tensor | None
```

- `plan()` is collective (all 16 ranks of the default `torch.distributed` group call it together): it validates and packs the weights of this rank, allocates and exchanges the cross-rank communication memory, then synchronizes the GPU; the caller may release the original weight tensors afterwards. Every rank passes the same keyword tensors (the K / V head is replicated); they are exactly the tensors of the eight-token module's `plan()`. `plan()` must run outside CUDA Graph capture; after any weight or `cache_capacity` change call `close()` and `plan()` again. One process may keep this wrapper planned together with the other `high_tps` wrappers (each owns its own communication memory).
- `run()` issues exactly one kernel launch on the current stream with no host-device synchronization; when `attn_out` and `residual_out` are supplied it allocates nothing and is CUDA-Graph capturable. `None` outputs are allocated eagerly (not capturable). `past` is either a Python int (captured by value into the graph, so a different value needs a new capture) or an int32 `[1]` CUDA tensor that the kernel reads at launch (`past_max`, the upper bound of the device value, is then required and checked against `cache_capacity`), so one captured graph replays with every `past` a preceding kernel writes; in both forms the attention body (`past <= 37887` / `past >= 37888`, see above) follows the actual `past` of the call. `xq` / `xq_scales` are optional outputs and must be passed together.
- `close()` is collective and idempotent.

## Data Contract

`plan()` inputs (all CUDA, contiguous, on `device`; identical shapes on every rank):

| Tensor | dtype | shape | Layout |
| --- | --- | --- | --- |
| `input_gamma` | BF16 | [7168] | Input RMSNorm gamma (applied as `1 + gamma`) |
| `q_gamma`, `k_gamma` | BF16 | [256] | Q / K RMSNorm gamma (shared by all heads) |
| `wq`, `wq_scales` | uint8 | [2048, 7168], [2048, 224] | E4M3 weights + UE8M0 group32 scales of this rank's eight Q heads, head-major (rows `[256 h, 256 h + 256)` = head `8 * rank + h`) |
| `wk`, `wk_scales` | uint8 | [256, 7168], [256, 224] | K projection of the single K / V head (identical on every rank) |
| `wv`, `wv_scales` | uint8 | [256, 7168], [256, 224] | V projection of the single K / V head (identical on every rank) |
| `wo`, `wo_scales` | uint8 | [7168, 2048], [7168, 64] | Output projection columns of this rank's eight heads x 256 value dims, head-major |

`run()` inputs / outputs:

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `x`, `residual` | BF16 | [1, 7168] | read only (identical on every rank) |
| `past` | int or int32 tensor | scalar or [1] | Cached token count P, `0 <= past`, `past + 1 <= cache_capacity`; int: captured by value into a graph; int32 `[1]` CUDA tensor: read at launch, `0 <= *past <= past_max` |
| `past_max` | int | scalar | Required with the tensor form of `past`: its upper bound, `past_max + 1 <= cache_capacity`; `None` with the int form |
| `positions` | int64 | [1] | RoPE table row of the token, in `[0, rope.shape[0])` |
| `rope` | FP32 | [rows, 64] | `[cos(32) \| sin(32)]` per row |
| `k_cache` | uint8 | [cache_capacity, 1, 256] | E4M3 K cache of this rank's replica; row `past` is written in place |
| `v_cache` | uint8 | [cache_capacity, 1, 256] | E4M3 V cache of this rank's replica; row `past` is written in place |
| `attn_out` | BF16 | [1, 7168] | output, bit-identical on all ranks |
| `residual_out` | BF16 | [1, 7168] | output, `= B(RN(FP32(x) + FP32(residual)))`, bit-exact |
| `xq`, `xq_scales` | uint8 | [1, 7168], [1, 224] | optional outputs: E4M3 payload and UE8M0 scales of the MXFP8 normalized input |

The token attends the keys `[0, past + 1)` of both caches, that is the whole history and its own key. All other cache rows (the history `[0, past)` and the unused capacity `(past, cache_capacity)`) are left unchanged. For a layer without residual input (the first layer) pass `x` = the embedding row and an all-zero `residual`; `residual_out` then equals `x` bit-exactly.

Numerics (`B` = round to BF16, `RN` = FP32 rounding, `E4M3` = saturating E4M3 encode): `z = RN(FP32(x) + FP32(residual))`, `residual_out = B(z)`; the RMSNorm statistic of `z` follows torch's reduction order and the normalized row is quantized to MXFP8 (`xq`, group-32 UE8M0 scales, zero groups flushed to scale byte 0). The Q / K / V projections accumulate in FP32 over the complete hidden dimension and round once to BF16; Q and K take the per-head Gemma RMSNorm (`eps = 1e-6`) and neox RoPE on dims `[0, 64)`, V takes neither; `Q8 = E4M3(Q)`, `K8 = E4M3(K)`, `V8 = E4M3(V)` with unit scales, K8 and V8 appended to the caches before attention. Attention: `S = Q8 . K8` in FP32, softmax in the log2 domain with the constant `RN(log2(e) / 16)` (head dim 256), probabilities encoded once as `P8 = E4M3(p)` relative to the running maximum of the keys seen so far (no rebias), the denominator accumulated in FP32 from the unrounded probabilities, `O = P8 . V8` in FP32; the history is split over 148 key ranges whose FP32 partials (output, maximum, denominator) are merged in FP32, and the attention output is rounded once to BF16 before its MXFP8 quantization. The output projection accumulates in FP32 over the complete rank-local contraction (2048) and rounds once to BF16 per rank; `attn_out = B(sum of the 16 rank partials in FP32)`, summed in ascending rank order on the owning rank and distributed as bytes, so it is identical on all ranks. Approximate `2^x` (`ex2.approx`) is used at the softmax only; every other division, square root and reciprocal is IEEE rounded, and no value is flushed to zero.

Fixed geometry: Q = 1, H = 7168, D = 256, V = 256, 8 heads per rank, 1 K / V head, 64 RoPE dims, world = 16.

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric), history lengths P from 0 to 196608.
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation and **B200 is not validated**.
- Fixed world size 16 and the fixed geometry above; single token only (use `inference.high_tps.msa_v2.tp16.dense_attention_q8` for 8 tokens).

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.dense_attention_q1 import DenseAttentionDecodeQ1Tp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

dense_attention = DenseAttentionDecodeQ1Tp16Wrapper()
dense_attention.plan(rank=rank, world_size=16, device=device, cache_capacity=cap, input_gamma=g,
        q_gamma=q_gamma, k_gamma=k_gamma, wq=wq, wq_scales=wq_scales,
        wk=wk, wk_scales=wk_scales, wv=wv, wv_scales=wv_scales, wo=wo, wo_scales=wo_scales)

attn_out = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
attn_residual = torch.empty_like(attn_out)

# CUDA-Graph capturable: outputs preallocated, run() neither allocates nor synchronizes; past is an int (captured by value) or an int32 [1] device tensor (+ past_max)
out = dense_attention.run(x, residual, past=past, positions=positions, rope=rope,
             k_cache=k_cache, v_cache=v_cache,
             attn_out=attn_out, residual_out=attn_residual)
dense_attention.close()
```

## Performance Tests

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_dense_attention_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
