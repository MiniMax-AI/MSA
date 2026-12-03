# Single-Token TP16 Sparse-Layer Stack (`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack` computes consecutive sparse layers of the single-token TP16 decode step in one `run()` call per rank per step. Layer `first_layer + i` is the indexer + attention half of `inference.high_tps.msa_v2.tp16.indexer_attention_q1` followed by the layer's MoE half: with NVFP4 routed experts (the sparse layers 4..67 of the served model) or in the MXFP8 form of `inference.high_tps.msa_v2.tp16.moe_mxfp8_q1` (layers 0..3, whose dense FFN runs as MXFP8 experts), chosen per layer by the tensors passed to `plan()`. The index-lookahead residual ring is carried between the layers, and every layer appends one row to its own caches.

The result of a call whose layers are all planned with MXFP8 MoE tensors is bit-identical to that of calling the two per-layer modules layer by layer: the last layer's outputs, every ring slot and every layer's caches. The stack issues all kernels of a call as one programmatic dependent launch chain and hands data between layers through cross-rank records, so consecutive layers overlap. The weight contract and the numerics of the attention half and of an MXFP8 MoE half are those of the two per-layer modules; those of a MoE half with NVFP4 routed experts are those of `inference.high_tps.msa_v2.tp16.ia_moe_q8_stack` ([`ia_moe_q8_stack/README.md`](../ia_moe_q8_stack/README.md), "NVFP4 routed experts") for one row.

## Installation and Dependencies

The same as `inference.high_tps.msa_v2.tp16.indexer_attention_q1`:

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs. The `nvidia-imex` daemon must be healthy on every node with the same node list.
- No separate install step: the repository only has to be importable from its root. The extension is JIT-compiled on the first `plan()` and cached separately from the other `high_tps` modules. The cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.ia_moe_q1_stack import (
    IaMoeStackDecodeQ1Tp16Wrapper, IaMoeStackOutputs, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS,
    MOE_PLAN_TENSORS)

class IaMoeStackDecodeQ1Tp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, cache_capacity: int,
             layers: Sequence[dict], first_layer: int, lookahead_distance: int,
             lookahead_source: str = "attn") -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *, past: int | torch.Tensor, past_max: int | None = None,
            positions: torch.Tensor, rope: torch.Tensor, ring: Sequence[torch.Tensor], caches: Sequence[dict],
            idx_force_begin: int, idx_force_end: int, hidden_states: torch.Tensor, residual_out: torch.Tensor,
            output: torch.Tensor, route_ids: torch.Tensor, attn_out: torch.Tensor) -> IaMoeStackOutputs
    def close(self) -> None
    device: torch.device      # property
    num_layers: int           # property
    cache_capacity: int       # property

class IaMoeStackOutputs(NamedTuple):
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor
    attn_out: torch.Tensor
```

- `plan()` is collective: all 16 ranks of the default `torch.distributed` group call it together.
  - It validates and packs the weights of every layer, maps every layer's cross-rank communication memory, and synchronizes the GPU.
  - `layers` is read once, in layer order, so it may be a lazy sequence that builds each layer's arguments on access.
  - `plan()` must run outside CUDA Graph capture. After a weight change call `close()` and `plan()` again.
- `run()` launches the kernels of all layers on the current stream. It does no host-device synchronization and allocates nothing, so it is CUDA-Graph capturable. All 16 ranks call `run()` for the same step together.
- `close()` is collective and idempotent.

## Data Contract

`layers[i]` holds the plan arguments of layer `first_layer + i`:
- `input_gamma`;
- the indexer tensors of `indexer_attention_q1` on rank 0, or its attention tensors on ranks 1..15. The tensors of the other role must be `None`;
- the MoE tensors of the layer: either the eleven MXFP8 tensors of `moe_mxfp8_q1` (`norm_weight`, `router`, `bias`, `gate_up`, `gate_up_scales`, `down`, `down_scales`, `sh_gate_up`, `sh_gate_up_scales`, `sh_down`, `sh_down_scales`; `MOE_PLAN_TENSORS`), or the fourteen tensors of a layer with NVFP4 routed experts (`norm_weight`, `router`, `bias`, `gate_up_fp4`, `gate_up_fp4_scales`, `down_fp4`, `down_fp4_scales`, `gate_up_global`, `down_global`, `down_input_global`, `sh_gate_up`, `sh_gate_up_scales`, `sh_down`, `sh_down_scales`; `MOE_NVFP4_PLAN_TENSORS`); the form is selected by the routed-expert tensors present (`gate_up_fp4` and the other NVFP4 names, or `gate_up` and the other MXFP8 names; a layer carrying routed-expert tensors of both forms is rejected), and `MOE_ALL_PLAN_TENSORS` names the union of the two sets;
- `idx_lookahead` (0 or 1; 1 requires `lookahead_distance > 0` and `first_layer + i - lookahead_distance >= 0`).

Dtypes, shapes and layouts are those of the two per-layer modules; those of the NVFP4 tensors are given in [`ia_moe_q8_stack/README.md`](../ia_moe_q8_stack/README.md), "NVFP4 routed experts", and are the same here: `gate_up_fp4` uint8 [384, 640, 3584] and `gate_up_fp4_scales` uint8 [384, 640, 448] (the rows `[gate(320); up(320)]` of this rank's slice; two E2M1 codes per byte, one E4M3 block scale per 16 K elements), `down_fp4` uint8 [384, 7168, 160] and `down_fp4_scales` uint8 [384, 7168, 20] (the down projection over this rank's slice), `gate_up_global` and `down_global` FP32 [384] (per expert, the global scale shared by gate and up, and that of down; positive and finite), `down_input_global` FP32 [384] (per expert, the checkpoint's static encode scale of the down-projection input; positive and finite, 1.0 served as 16).

`run()` inputs and outputs:

| Tensor | Ranks | dtype | shape | Semantics |
| --- | --- | --- | --- | --- |
| `x`, `residual` | all | BF16 | [1, 7168] | input of the first layer; read only (`hidden_states` / `residual_out` may alias them) |
| `past`, `past_max` | all | int or int32 tensor | scalar or [1] | as in `indexer_attention_q1`; shared by all layers of the call |
| `positions`, `rope` | all | int64 / FP32 | [1] / [rows, 64] | as in `indexer_attention_q1` |
| `ring` | all | BF16 | `lookahead_distance + 1` x [1, 7168] | index-lookahead residual ring, read and written in place |
| `caches[i]` | all | dict | | layer `first_layer + i`: `cache` on ranks 1..15; `idx_cache`, `idx_cache_scales`, `idx_tail` on rank 0 (shapes of `indexer_attention_q1`); row `past` is written in place |
| `idx_force_begin`, `idx_force_end` | all | int | scalar | forced window of every layer, as in `indexer_attention_q1` |
| `hidden_states`, `residual_out`, `output`, `route_ids` | all | BF16 / int32 | [1, 7168] / [1, 4] | outputs: the last layer's MoE outputs |
| `attn_out` | all | BF16 | [1, 7168] | output: the last layer's attention output |

Ring routing:
- With `lookahead_source="attn"`, layer `i` writes its attention residual into `ring[(first_layer + i) % len(ring)]`. When its index lookahead is on, it reads its index input from `ring[(first_layer + i - lookahead_distance) % len(ring)]`.
- With `lookahead_source="ffn"` (the index input is the residual in front of the FFN norm), the ring carries the MoE `residual_out` instead:
  - layer `i > 0` reads its residual from `ring[(first_layer + i - 1) % len(ring)]`;
  - its MoE writes `residual_out` into `ring[(first_layer + i) % len(ring)]`, and the last layer writes the `residual_out` output;
  - the attention residual goes to a private scratch row.
- With `lookahead_distance = 0`, the ring has one slot and every layer reads its own input.

Numerics of a MoE half with NVFP4 routed experts (`B` = round to BF16, `RN` = FP32 rounding): those of `ia_moe_q8_stack` ("NVFP4 routed experts") for one row. The residual add, the RMSNorm, the normalized BF16 row `n`, the router, the top-4 selection, the route weights and the MXFP8 shared expert are those of `moe_mxfp8_q1`. The routed experts read one NVFP4 image of `n`, shared by its four experts: the row scale `s = RN(amax x RN(1 / 2688))` over the 7168 values, one E4M3 block scale per 16 values and E2M1 codes. Gate and up accumulate in FP32 over the complete 7168-wide K and are scaled once by `RN(s x g1)` with `g1 = RN(1 / gate_up_global[e])`; neither is rounded to BF16. The SwiGLU-OAI activation `a` is one FP32 chain and `h = B(a)`. Each rank quantizes its 320 values of `h` per expert with the expert's static scale `gs` (`down_input_global[e]`) in the recipe of `ia_moe_q8_stack`; the rank's FP32 partial of the down projection is scaled once by `alpha2 = RN(RN(1 / gs) x g2)` with `g2 = RN(1 / down_global[e])`, the 16 rank partials are summed in FP32 and rounded once to BF16 per expert, and the routed result `B(w_0 y_0 + w_1 y_1 + w_2 y_2 + w_3 y_3)` is accumulated in FP32 in selection order; `hidden_states` and `output` are formed as in `moe_mxfp8_q1`. The FP32 accumulation order of the three projections is not specified; `tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py` evaluates these operations with exact sums.

Constraints:
- The kernels are persistent with one CTA per SM and wait for their peers inside the launch. No other kernel may run concurrently on the same GPUs.
- One process may keep this wrapper planned together with the other `high_tps` wrappers; each owns its own communication memory.

## Support Scope

- Validated on 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric) with history lengths P from 0 to 262200, both lookahead sources, per-layer lookahead patterns, the device-tensor form of `past` and CUDA-Graph replay.
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation.
- Fixed world size 16; single token only.

## Usage Example

```python
from inference.high_tps.msa_v2.tp16.ia_moe_q1_stack import IaMoeStackDecodeQ1Tp16Wrapper

stack = IaMoeStackDecodeQ1Tp16Wrapper()
stack.plan(rank=rank, world_size=16, device=device, cache_capacity=cap, layers=layer_args,
           first_layer=0, lookahead_distance=2, lookahead_source="ffn")
ring = [torch.zeros(1, 7168, dtype=torch.bfloat16, device=device) for _ in range(3)]
out = stack.run(x, residual, past=past, positions=positions, rope=rope, ring=ring, caches=caches,
                idx_force_begin=1, idx_force_end=9, hidden_states=hidden_states, residual_out=residual_out,
                output=output, route_ids=route_ids, attn_out=attn_out)
stack.close()
```

## Tests

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q1_stack_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```

For layers with MXFP8 routed experts, the test compares one stack call against the layer-by-layer composition of `indexer_attention_q1` and `moe_mxfp8_q1` on every rank. It requires every output, ring slot and per-layer cache to be byte-identical, eagerly and under CUDA-Graph replay.

Layers with NVFP4 routed experts: each case plans a stack whose last layer has NVFP4 routed experts (one NVFP4 layer; NVFP4 layers mixed with MXFP8 layers in one call with the lookahead ring; the served model's chain under lookahead source `ffn`, a dense-FFN-form layer followed by NVFP4 layers with the ring carrying the MoE `residual_out`; and two consecutive calls of one planned stack with different inputs and histories) and checks that layer's MoE half against the torch reference `tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py` on the layer's own inputs, eagerly and under CUDA-Graph replay: `residual_out` and `route_ids` are exact, `hidden_states` / `output` agree within the rounding decisions an FP32 accumulation order can move, every rank holds the same outputs, and the graph replay is byte-identical to the eager call:

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q1_stack_nvfp4_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```
