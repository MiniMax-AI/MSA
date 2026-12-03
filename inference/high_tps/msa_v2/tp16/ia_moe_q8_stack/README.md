# TP16 Sparse-Layer Stack of the Verify Step (`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack` computes consecutive M4 sparse layers of the eight-token verify step in one `run()` call: for every layer the indexer (rank 0) or sparse attention (ranks 1..15) of [`indexer_attention`](../indexer_attention/README.md) followed by the layer's MoE half, layer after layer, with the index-lookahead residual ring carried between the layers. The MoE half of a layer either has NVFP4 routed experts (the sparse layers 4..67 of the served model: the checkpoint's E2M1 codes with E4M3 block scales, activations quantized to NVFP4 at run time; see "NVFP4 routed experts" below) or is the MXFP8 form of [`moe_mxfp8_q8`](../moe_mxfp8_q8/README.md) (layers 0..3, whose dense FFN runs as MXFP8 experts); the form is chosen per layer by the tensors passed to `plan()`. The layers are launched as one programmatically dependent kernel chain on the current stream, so a layer's kernels start while their predecessors finish.

For layers planned with MXFP8 MoE tensors the results are bitwise equal to calling `indexer_attention` and `moe_mxfp8_q8` layer by layer on the same weights, inputs and caches: the last layer's outputs, every ring slot, every capture row and every layer's caches. The attention half of a layer with NVFP4 routed experts is that of `indexer_attention` (the expert format selects only the MoE kernel); its MoE half has no per-layer module and is specified under "NVFP4 routed experts" below.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs.
- No separate install step: the extension is JIT-compiled on the first `plan()` and cached in `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.ia_moe_q8_stack import (
    IaMoeStackDecodeTp16Wrapper, IaMoeStackOutputs, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS,
    MOE_PLAN_TENSORS)

class IaMoeStackDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             cache_capacity: int, layers: Sequence[dict], first_layer: int,
             lookahead_distance: int, lookahead_source: str = "attn") -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *,
            past: int | torch.Tensor, past_max: int | None = None,
            positions: torch.Tensor, rope: torch.Tensor,
            ring: Sequence[torch.Tensor], caches: Sequence[dict],
            idx_force_begin: int, idx_force_end: int,
            hidden_states: torch.Tensor, residual_out: torch.Tensor, output: torch.Tensor,
            route_ids: torch.Tensor, attn_out: torch.Tensor,
            aux: Sequence[torch.Tensor] = (), aux_layers: Sequence[int] = ()) -> IaMoeStackOutputs
    def close(self) -> None
    device: torch.device      # property
    num_layers: int           # property
    cache_capacity: int       # property
```

- `plan()` is collective on the default `torch.distributed` group and synchronizes the GPU. `layers[i]` holds the plan arguments of layer `first_layer + i`: `input_gamma` and the indexer (rank 0) or attention (ranks 1..15) tensors of `indexer_attention.plan()`; the MoE tensors of the layer, either the eleven MXFP8 tensors named in `MOE_PLAN_TENSORS` (those of `moe_mxfp8_q8.plan()`) or the fourteen tensors named in `MOE_NVFP4_PLAN_TENSORS` for a layer with NVFP4 routed experts (the form is selected by the routed-expert tensors present: NVFP4 when any of `gate_up_fp4` .. `down_input_global` is given, MXFP8 otherwise; a layer carrying routed-expert tensors of both forms is rejected; `MOE_ALL_PLAN_TENSORS` is the tuple of the names of both sets); and `idx_lookahead` (0 or 1; only rank 0's value is used). The sequence is read once, in layer order, so it may build each layer's tensors on access; the caller may release them afterwards. `plan()` must run outside CUDA Graph capture.
- `run()` issues the planned layers on the current stream without host synchronization or allocation and is CUDA-Graph capturable. All 16 ranks call it for the same step together.
- `close()` is collective and idempotent.

## Data Contract

`run()` tensors (CUDA, contiguous, on `device`):

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `x`, `residual` | BF16 | [8, 7168] | inputs of the first layer |
| `past` | int or int32 [1] | | history length; with the tensor form `past_max` bounds it |
| `positions` | int64 | [8] | RoPE positions of the eight rows |
| `rope` | FP32 | [rows, 64] | RoPE table |
| `ring` | BF16 | `lookahead_distance + 1` x [8, 7168] | residual ring, read and written in place |
| `caches[i]` | | | in-place caches of layer `first_layer + i`: `cache` (uint8 `[cache_capacity, 1, 256]`) on ranks 1..15; `idx_cache` (uint8 `[ceil(cache_capacity / 16), 4, 64]`), `idx_cache_scales` (uint8 `[ceil(cache_capacity / 16), 4, 8]`) and `idx_tail` (BF16 `[32, 128]`) on rank 0 |
| `hidden_states`, `residual_out`, `output`, `attn_out` | BF16 | [8, 7168] | outputs: the last layer's MoE results and its attention output; `hidden_states` / `residual_out` may alias `x` / `residual` |
| `route_ids` | int32 | [8, 4] | output: the last layer's expert ids |
| `aux[k]` | BF16 | [8, 7168] | capture rows (lookahead source `ffn` only): the residual stream after layer `aux_layers[k]` |

Every layer appends the eight rows `[past, past + 8)` to its own caches.

Lookahead routing:
- `lookahead_source="attn"`: layer `l` writes its attention residual into `ring[l % len(ring)]`. When its index lookahead is on, layer `l` reads its index input from `ring[(l - lookahead_distance) % len(ring)]`.
- `lookahead_source="ffn"`: layer `l` writes its MoE `residual_out` (the residual before the MoE norm) into `ring[l % len(ring)]`; the last layer writes it into `residual_out` instead. Layer `l` reads its residual from `ring[(l - 1) % len(ring)]` and its index input from `ring[(l - lookahead_distance) % len(ring)]`.
- With `lookahead_distance` = 0 the ring has one slot and every layer reads its own `x`.

Numerics: the attention half, and a MoE half planned with MXFP8 tensors, are identical to the layer-by-layer composition of `indexer_attention` and `moe_mxfp8_q8` (see their data contracts); a MoE half planned with NVFP4 tensors follows "NVFP4 routed experts" below.

Fixed geometry: Q = 8, H = 7168, 16 index heads on rank 0, 9 (ranks 1..8) or 8 (ranks 9..15) attention heads of dimension 256, E = 384, top-4, F = 5120, world = 16; NVFP4 blocks of 16 (448 per hidden row, 20 per rank slice) for NVFP4 routed experts, MXFP8 groups of 32 (224 per hidden row, 10 per rank slice) for MXFP8 experts and the shared expert.

### NVFP4 routed experts

A layer whose `layers[i]` carries `gate_up_fp4` is planned with NVFP4 routed experts. Its MoE-half `plan()` tensors (all CUDA, contiguous, on `device`; rank `r` passes its slice `[320 r, 320 r + 320)` of the intermediate dimension of every routed expert and of the shared expert):

| Tensor | dtype | shape | Layout |
| --- | --- | --- | --- |
| `norm_weight`, `router`, `bias` | BF16 / BF16 / FP32 | [7168] / [384, 7168] / [384] | as in `moe_mxfp8_q8` |
| `gate_up_fp4` | uint8 | [384, 640, 3584] | per expert the rows `[gate(320); up(320)]` of this rank's slice, K = 7168: E2M1 codes, two per byte (low nibble = even K index) |
| `gate_up_fp4_scales` | uint8 | [384, 640, 448] | E4M3 block scales, one per 16 K elements |
| `down_fp4` | uint8 | [384, 7168, 160] | per expert the 7168 down rows, columns = this rank's slice: E2M1 codes, two per byte |
| `down_fp4_scales` | uint8 | [384, 7168, 20] | E4M3 block scales, one per 16 slice elements |
| `gate_up_global` | FP32 | [384] | per expert the global scale of gate and up (the served checkpoint's gate and up scales are equal, so one value serves both); positive and finite, with a finite FP32 reciprocal |
| `down_global` | FP32 | [384] | per expert the global scale of down; positive and finite, with a finite FP32 reciprocal |
| `down_input_global` | FP32 | [384] | per expert the static encode scale `gs` of the down-projection input (the checkpoint's `w2.input_global_scale`); positive and finite; `plan()` serves an entry of exactly 1.0 (the placeholder of older checkpoint converters) as 16 |
| `sh_gate_up`, `sh_gate_up_scales`, `sh_down`, `sh_down_scales` | uint8 | [640, 7168] / [640, 224] / [7168, 320] / [7168, 10] | the MXFP8 shared expert, as in `moe_mxfp8_q8` |

A weight element is `code x scale x RN(1 / global)`: the E2M1 code times its E4M3 block scale times the correctly rounded FP32 reciprocal of the expert's global scale (`g1 = RN(1 / gate_up_global[e])` for gate and up, `g2 = RN(1 / down_global[e])` for down). `plan()` rejects a global scale that is not positive and finite or whose FP32 reciprocal overflows, naming the tensor and the expert index.

Numerics (`B` = round to BF16, `RN` = FP32 rounding, `E4M3(v)` = round to nearest even E4M3 saturating at 448, `E2M1(v)` = round to nearest E2M1 with ties to the even code, saturating at +-6): the residual add, `residual_out`, the RMSNorm, the normalized BF16 row `n`, the router, the top-4 selection, the route weights `w_k` and the MXFP8 shared expert are those of `moe_mxfp8_q8`. The routed experts read one NVFP4 image of `n` per token, shared by its four experts:

- the row scale `s = RN(amax x RN(1 / 2688))` with `amax` the largest `|n|` of the 7168 values (2688 = 6 x 448, the largest E2M1 value times the largest E4M3 value); `inv_s = min(RN(1 / s), FLT_MAX)`, 0 when `s = 0`;
- per block of 16 consecutive values, `SF = E4M3(RN(RN(bmax x RN(1 / 6)) x inv_s))` with `bmax` the block's largest `|n|`; `SF = 0` when `bmax = 0`;
- the codes `q = E2M1(RN(n x m))` with `m = min(RN(1 / RN(SF x s)), FLT_MAX)`, 0 when `RN(SF x s) = 0`; a block whose scale is 0 decodes to 0, and an all-zero row gives zero scales and codes.

Per selected expert `e`, gate and up accumulate the exact products `(q x SF)(code_w x SF_w)` in FP32 over the complete hidden dimension and are scaled once: `gate = RN(acc_gate x RN(s x g1))`, `up = RN(acc_up x RN(s x g1))`; neither is rounded to BF16. The activation `a = g sigmoid(1.702 g) (u + 1)` with `g = min(gate, 7)`, `u = clamp(up, -7, 7)` is one FP32 chain and `h = B(a)`. For the down projection each rank quantizes its 320 values of `h` with the expert's static scale `gs` (`down_input_global[e]`), in the production recipe with `rcp(v)` = `rcp.approx.ftz.f32`: per block of 16 values `SF = E4M3(RN(gs x RN(bmax x rcp(6))))` with `bmax` the block's largest `|h|`, codes `E2M1(RN(h x rcp(RN(SF x rcp(gs)))))` (0 when `SF = 0`), 20 block scales; the rank's FP32 partial over the slice is scaled once by `alpha2 = RN(RN(1 / gs) x g2)` (computed at plan time), the 16 rank partials are summed in FP32 in a fixed order on the owning rank, and the sum is rounded once to BF16 per (token, expert): `y_e = B(sum over the 16 ranks of RN(partial x alpha2))`. The routed result `r = B(w_0 y_0 + w_1 y_1 + w_2 y_2 + w_3 y_3)` is accumulated in FP32 in selection order; `hidden_states = B(RN(r + shared))` and `output = B(RN(hidden_states + residual_out))` as in `moe_mxfp8_q8`, computed once per element on the owning rank and distributed as bytes, so they are identical on all ranks.

The FP32 accumulation order of the three projections is not specified. It moves only the rounding decisions downstream of it (the BF16 rounding of `h`, the E4M3 block scales and E2M1 codes of `h`, and the BF16 roundings of `y_e`, `r`, `hidden_states` and `output`); `tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py` evaluates these operations with exact sums, and `test_ia_moe_q8_stack_nvfp4_tp16.py` bounds the stack against it.

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric).
- Compiles for `sm_103a` only; B200 is not validated.
- The kernels are persistent with one CTA per SM and wait on each other across ranks: run nothing else concurrently on the GPUs during `run()`.
- Fixed world size 16 and the fixed geometry above.

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.ia_moe_q8_stack import IaMoeStackDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

stack = IaMoeStackDecodeTp16Wrapper()
stack.plan(rank=rank, world_size=16, device=device, cache_capacity=capacity,
           layers=layer_args, first_layer=0, lookahead_distance=2, lookahead_source="ffn")

ring = [torch.zeros(8, 7168, dtype=torch.bfloat16, device=device) for _ in range(3)]
outs = stack.run(x, residual, past=past_dev, past_max=capacity - 8, positions=positions, rope=rope,
                 ring=ring, caches=caches, idx_force_begin=1, idx_force_end=9,
                 hidden_states=x, residual_out=residual, output=output, route_ids=route_ids,
                 attn_out=attn_out)
stack.close()
```

## Tests

Layers with MXFP8 routed experts: the stack against the layer-by-layer composition (history lengths over every rank-0 indexer image, both lookahead sources, per-layer lookahead patterns, capture rows, CUDA-graph replay and the device-tensor form of `past`):

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q8_stack_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```

Layers with NVFP4 routed experts against the torch reference of their MoE half (`tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py`): one NVFP4 layer; NVFP4 layers mixed with MXFP8 layers in one call with the lookahead ring; the served model's chain under lookahead source `ffn` (a dense-FFN-form layer followed by NVFP4 layers, the ring carrying the MoE `residual_out`); and two consecutive calls of one planned stack with different inputs and histories; each eagerly and under CUDA-graph replay (`residual_out` and `route_ids` exact; `hidden_states` / `output` within the rounding decisions an FP32 accumulation order can move; identical on all ranks; the graph replay byte-identical to the eager call):

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q8_stack_nvfp4_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```
