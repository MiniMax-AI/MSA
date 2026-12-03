# DCP8 + TP8 Sparse-Layer Stack of the Verify Step (`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8` computes consecutive M4 sparse layers of the MTP verify step (eight rows per request) on one node of eight GPUs in one `run()` call: for every layer the attention half (every rank's 16 query heads, the K and index caches sharded over the ranks by 16-token block, the distributed block selection of the next layer) followed by the layer's TP8 MoE half, layer after layer, with the index-lookahead residual ring carried between the layers. The MoE half of a layer either has NVFP4 routed experts (the sparse layers 4..67 of the served model) or is the MXFP8 MoE form of a dense FFN (layers 0..3); the form is chosen per layer by the tensors passed to `plan()`. The layers are launched as one programmatically dependent kernel chain on the current stream; the attention kernel that follows the call's first index-only kernel is launched in plain stream order (it waits for that kernel at its entry in any case).

One call carries the eight rows of one request. The step's committed rows are an int32 device word (`past`) that the kernels read, so a captured call serves every later step. Block `b` (16 tokens) of a layer's K and index caches lives on rank `b % 8` at local block slot `b // 8`.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 8.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 8 SM103 (B300) GPUs of one node connected by NVLink (peer memory through CUDA IPC), each exposing at least 148 SMs (`MIN_SMS`): both kernels run a persistent grid of 148 co-resident CTAs.
- No separate install step: the extension is JIT-compiled on the first `plan()` and cached in `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import (
    IA_PLAN_TENSORS, MIN_SMS, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS, MOE_PLAN_TENSORS, TOKENS, WORLD_SIZE,
    IaMoeStackDecodeTp8Wrapper, IaMoeStackOutputs, local_blocks)

class IaMoeStackDecodeTp8Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             cache_capacity: int, layers: Sequence[dict], first_layer: int,
             lookahead_distance: int, lookahead_source: str = "attn",
             arena_pool: int | None = None) -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *,
            past: torch.Tensor, past_max: int, positions: torch.Tensor, rope: torch.Tensor,
            ring: Sequence[torch.Tensor], caches: Sequence[dict],
            idx_force_begin: int, idx_force_end: int,
            hidden_states: torch.Tensor, residual_out: torch.Tensor, output: torch.Tensor,
            route_ids: torch.Tensor, attn_out: torch.Tensor,
            aux: Sequence[torch.Tensor] = (), aux_layers: Sequence[int] = ()) -> IaMoeStackOutputs
    def close(self) -> None
    device: torch.device      # property
    num_layers: int           # property
    cache_capacity: int       # property
    arena_pool: int           # property: arena slots of the rank's slab

def local_blocks(cache_capacity: int) -> int  # block slots of one rank's caches: ceil(ceil(cache_capacity / 16) / 8)
```

- `plan()` is collective on the default `torch.distributed` group (`world_size` = 8) and synchronizes the GPU. `layers[i]` holds the plan arguments of layer `first_layer + i`: the attention-half tensors named in `IA_PLAN_TENSORS` (every rank: its 16 query heads, the replicated K head, its two index heads, the replicated index K head and the norms), the MoE tensors of the layer (the eleven MXFP8 tensors named in `MOE_PLAN_TENSORS` with 4 .. 384 experts, or the thirteen tensors named in `MOE_NVFP4_PLAN_TENSORS`; the form is selected by the routed-expert tensors present, a layer carrying both forms is rejected; `MOE_ALL_PLAN_TENSORS` is the tuple of both name sets) and `idx_lookahead` (0 or 1). The sequence is read once, in layer order, so it may build each layer's tensors on access. `arena_pool` is the number of arena slots of the rank's slab (default 4; see "Arenas"). `plan()` must run outside CUDA Graph capture.
- A failure of `plan()` on any rank (a device below `MIN_SMS` SMs, a kernel that cannot be co-resident, an allocation or peer mapping, an invalid layer tensor) is raised on every rank, after every rank has released what it mapped.
- `run()` issues the planned layers on the current stream without host synchronization or allocation and is CUDA-Graph capturable. All 8 ranks call it for the same step together.
- `close()` is collective and idempotent.

## Data Contract

`run()` tensors (CUDA, contiguous, on `device`):

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `x`, `residual` | BF16 | [8, 7168] | inputs of the first layer |
| `past` | int32 | [1] | the step's committed rows: the eight rows are the positions `past .. past + 7`; written by the host or the step control kernel between replays |
| `past_max` | int | | the bound of `past` at replay: `past_max + 8 <= cache_capacity` |
| `positions` | int64 | [8] | RoPE positions of the eight rows |
| `rope` | FP32 | [rows, 64] | RoPE table, at least `past_max + 8` rows |
| `ring` | BF16 | `lookahead_distance + 1` x [8, 7168] | residual ring, read and written in place |
| `caches[i]` | | | in-place caches of layer `first_layer + i` on this rank, with `L = local_blocks(cache_capacity)` block slots: `cache` (uint8 `[16 L, 1, 256]`: 16 K rows per block slot), `idx_cache` (uint8 `[L, 4, 64]`), `idx_cache_scales` (uint8 `[L, 4, 8]`) and `idx_tail` (BF16 `[32, 128]`: the raw-key ring, the same on every rank) |
| `hidden_states`, `residual_out`, `output`, `attn_out` | BF16 | [8, 7168] | outputs: the last layer's MoE results and its attention output; `hidden_states` / `residual_out` may alias `x` / `residual` |
| `route_ids` | int32 | [8, 4] | output: the last layer's expert ids |
| `aux[k]` | BF16 | [8, 7168] | capture rows (lookahead source `ffn` only): the residual stream after layer `aux_layers[k]` |

### Caches

The K and index caches of a layer are 16-token blocks `b = 0, 1, ...`: block `b` lives on rank `b % 8` at local block slot `b // 8` (K rows `[16 (b // 8), 16 (b // 8) + 16)` of `cache`, row `b // 8` of `idx_cache` / `idx_cache_scales`), so every rank writes only the rows of its own blocks. Every layer appends the eight rows `[past, past + 8)` to its caches.

Lookahead routing:
- `lookahead_source="attn"`: layer `l` writes its attention residual into `ring[l % len(ring)]`. When its index lookahead is on, layer `l` reads its index input from `ring[(l - lookahead_distance) % len(ring)]`.
- `lookahead_source="ffn"`: layer `l` writes its MoE `residual_out` (the residual before the MoE norm) into `ring[l % len(ring)]`; the last layer writes it into `residual_out` instead. Layer `l` reads its residual from `ring[(l - 1) % len(ring)]` and its index input from `ring[(l - lookahead_distance) % len(ring)]`.
- With `lookahead_distance` = 0 the ring has one slot and every layer reads its own `x`.

Fixed geometry: 8 rows per request, H = 7168, 16 query heads and 2 index heads of dimension 256 / 128 per rank, E = 384, top-4, F = 5120 (640 per rank), world = 8; NVFP4 blocks of 16 (448 per hidden row, 40 per rank slice) for NVFP4 routed experts, MXFP8 groups of 32 (224 per hidden row, 20 per rank slice) for MXFP8 experts and the shared expert.

### Plan tensors of the attention half (`IA_PLAN_TENSORS`, every rank)

| Tensor | dtype | shape |
| --- | --- | --- |
| `input_gamma` | BF16 | [7168] |
| `q_gamma`, `k_gamma` | BF16 | [256] |
| `wq`, `wq_scales` | uint8 | [4096, 7168], [4096, 224] (the rank's 16 heads x 256 rows, MXFP8) |
| `wk`, `wk_scales` | uint8 | [256, 7168], [256, 224] (the replicated K head) |
| `wo`, `wo_scales` | uint8 | [7168, 3072], [7168, 96] |
| `idx_wq`, `idx_wq_scales` | uint8 | [256, 7168], [256, 224] (the rank's two index heads) |
| `idx_wk`, `idx_wk_scales` | uint8 | [128, 7168], [128, 224] (the replicated index K head) |
| `idx_q_gamma`, `idx_k_gamma`, `idx_compress_query` | BF16 | [128] |

### Plan tensors of the MoE half

MXFP8 form (`MOE_PLAN_TENSORS`, the dense-FFN layers): `norm_weight` BF16 [7168], `router` BF16 [384, 7168], `bias` FP32 [384], `gate_up` / `gate_up_scales` uint8 [E, 1280, 7168] / [E, 1280, 224], `down` / `down_scales` uint8 [E, 7168, 640] / [E, 7168, 20] for 4 <= E <= 384 experts (E < 384 is the dense-FFN form: router zero, bias 1 on experts 0 .. E - 1), and the shared expert `sh_gate_up` / `sh_gate_up_scales` / `sh_down` / `sh_down_scales` uint8 [1280, 7168] / [1280, 224] / [7168, 640] / [7168, 20]; rank `r` passes its slice `[640 r, 640 r + 640)` of the intermediate dimension.

NVFP4 form (`MOE_NVFP4_PLAN_TENSORS`, the sparse layers): `norm_weight`, `router`, `bias` and the MXFP8 shared expert as above; `gate_up_fp4` / `gate_up_fp4_scales` uint8 [384, 1280, 3584] / [384, 1280, 448] (per expert the rows `[gate(640); up(640)]` of the rank's slice: E2M1 codes, two per byte, low nibble = even K index; E4M3 block scales per 16 K elements), `down_fp4` / `down_fp4_scales` uint8 [384, 7168, 320] / [384, 7168, 40], `gate_up_global` / `down_global` FP32 [384] (per expert the global scales, positive and finite with a finite FP32 reciprocal). A weight element is `code x scale x RN(1 / global)`.

## Arenas

Every rank holds one slab (CUDA IPC, mapped by every peer): a pool of `arena_pool` arena slots, each an IA arena (351 MB) and a MoE arena (240 MB). Layer `i` of a call uses slot `i mod arena_pool`. With the default pool of 4 a slot is reused only after every reader of its previous use has completed, with a whole layer of margin; `plan()` refuses pools below 3 for three or more layers, and a pool of `len(layers)` gives every layer its own slot. Memory per rank: `arena_pool` x 591 MB (about 2.4 GB with the default pool).

## Support Scope

- Validated: 8 x B300 (SM103) in one node, the TP8 + DCP8 decomposition.
- Compiles for `sm_103a` only; B200 is not validated.
- The kernels are persistent with one CTA per SM and wait on each other across ranks: run nothing else concurrently on the GPUs during `run()`.
- Fixed world size 8, one request of eight rows per step and the fixed geometry above.

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import IaMoeStackDecodeTp8Wrapper, local_blocks

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

stack = IaMoeStackDecodeTp8Wrapper()
stack.plan(rank=rank, world_size=8, device=device, cache_capacity=capacity,
           layers=layer_args, first_layer=0, lookahead_distance=2, lookahead_source="ffn")

L = local_blocks(capacity)
u8 = {"dtype": torch.uint8, "device": device}
caches = [{"cache": torch.zeros(16 * L, 1, 256, **u8), "idx_cache": torch.zeros(L, 4, 64, **u8),
           "idx_cache_scales": torch.zeros(L, 4, 8, **u8),
           "idx_tail": torch.zeros(32, 128, dtype=torch.bfloat16, device=device)} for _ in layer_args]
past = torch.zeros(1, dtype=torch.int32, device=device)  # the step's committed rows
ring = [torch.zeros(8, 7168, dtype=torch.bfloat16, device=device) for _ in range(3)]
outs = stack.run(x, residual, past=past, past_max=capacity - 8, positions=positions, rope=rope,
                 ring=ring, caches=caches, idx_force_begin=1, idx_force_end=9,
                 hidden_states=x, residual_out=residual, output=output, route_ids=route_ids,
                 attn_out=attn_out)
stack.close()
```

## Tests

The stack against an independent torch reference (the same quantized weights, FP32 / FP64; every layer of every call on every rank): the index selection exactly (the distributed top-128 with score ties and forced windows, the dense branch, block / rank / local slot boundaries, histories up to 1M), the attention and MoE outputs within the tolerances the test documents, the new cache rows, both lookahead sources, and a `plan()` failure on one rank raised on every rank:

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q8_dcp8_tp8.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

The TP8 MTP runtime end to end over this stack (six synthetic layers, forced acceptance, graph replays against the eager reference):

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_runtime_mtp_tp8.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```
