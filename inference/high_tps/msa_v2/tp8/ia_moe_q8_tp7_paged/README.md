# Single-Request TP7 Layer Stack on Paged Pools (`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged` computes consecutive M4 layers of the MTP verify step for one
request (8 rows) per `run()` call on one node of 8 B300 GPUs, on the paged pools of the multi-request stack
[`ia_moe_q8_tp7_batch`](../ia_moe_q8_tp7_batch/README.md). The two stacks read and write the same K pool, index-key
pools and raw index-key rings, so a request can be served by either stack from one step to the next.

The partition and the launch schedule are those of the single-request stack [`ia_moe_q8_tp7`](../ia_moe_q8_tp7/README.md):
rank 0 computes the 16 index heads; ranks 1–7 own 19, 19, 18, 18, 18, 18, 18 attention heads (16 main heads plus a
tail panel); all eight ranks execute the TP8 MoE. The request is a request table of `BatchRequests` (one request:
`n_tokens` = 8, `n_requests` = 1) and its block-table row; the kernels read them on the device, so a captured CUDA graph
serves every later step.

The router multiplies BF16 activations by BF16 gate weights and accumulates logits in FP32.
Each NVFP4 expert uses a static FC2 input scale, `down_input_global[e]`, from
`experts.{e}.w2.input_global_scale`. Map each checkpoint placeholder of 1.0 to 16 when preparing this vector.
MSA uses the supplied per-expert vector directly. Planning rejects non-positive or non-finite scales and scales
whose FP32 reciprocals are non-finite.
The indexer scales each block maximum by `1/sqrt(128) * log2(e)` in FP32, clamps it to the finite FP16 range
and rounds to FP16 for ranking. Equal scores favor the lower block ID.
Attention stores split output vectors in BF16 and merges them in FP32 using FP32 log-sum-exp (LSE) statistics.
All GEMMs accumulate in FP32.

The MoE pages of a layer are the multi-request plan's (`plan(moe_from=...)`): adopted, not copied. The attention and
index weights are packed by this plan.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 8.
- CUDA Toolkit 13.4 or newer; the JIT build targets `sm_103a`.
- 8 SM103 (B300) GPUs of one node connected by NVLink (peer memory through CUDA IPC), each exposing at least 148 SMs,
  used exclusively while a call runs. SM100 (B200) is not validated.
- No separate install step: the first `plan()` JIT-compiles the extension `ia_moe_q8_tp7_paged` under
  `$TORCH_EXTENSIONS_DIR/minimax_msa/`.
- Device memory per rank: the slab of `arena_pool` layer slots of about 20 MiB each (`slab_bytes`; about 79 MiB with
  the default pool of 4), the attention pages of every layer on ranks 1–7 (two panels, about 113 MB per layer) and the
  index pages and one index arena per layer on rank 0. Adopted MoE pages stay allocated while either plan holds them.

## Public API

```python
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged import (
    IA_PLAN_TENSORS, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS, MOE_PLAN_TENSORS, TOKENS, IaMoeStackOutputs,
    IaMoeStackTp7PagedWrapper, request_errors, validate_request, write_request)

class IaMoeStackTp7PagedWrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, max_context: int,
             pool_pages: int, max_requests: int, layers: Sequence[dict], first_layer: int, lookahead_distance: int,
             lookahead_source: str = "ffn", moe_from: IaMoeStackTp7BatchWrapper | None = None,
             arena_pool: int | None = None) -> None
    def run(self, x, residual, *, requests: BatchRequests, parity: int, positions, rope, ring, caches,
            idx_force_begin: int, idx_force_end: int, hidden_states, residual_out, output, route_ids, attn_out,
            aux=(), aux_layers=()) -> IaMoeStackOutputs
    def validate_request(self, requests: BatchRequests, parity: int) -> None
    def close(self) -> None
    device, num_layers, geometry, arena_pool, slab_bytes   # properties

def write_request(requests: BatchRequests, parity: int, rid: int, past: int) -> None
def validate_request(requests: BatchRequests, parity: int) -> None
```

- `plan()` is collective on the default `torch.distributed` group (`world_size` = 8) and synchronizes the GPU; it must
  run outside CUDA Graph capture. `max_context` bounds `past`; `pool_pages` and `max_requests` are the pools' page
  count and resident request ids (`ia_moe_q8_tp7_batch.pool_shapes`). `layers[i]` holds the attention-half tensors of
  layer `first_layer + i` (`IA_PLAN_TENSORS`, the TP8 shards of every rank) and `idx_lookahead`.
- `moe_from`: a planned `IaMoeStackTp7BatchWrapper` of the same layers on the same device; every layer adopts its MoE
  pages. With `moe_from=None` `layers[i]` also holds the MoE tensors (`MOE_PLAN_TENSORS`: MXFP8 routed experts with the
  BF16 or FP32 router and an optional shared expert; `MOE_NVFP4_PLAN_TENSORS`: NVFP4 routed experts), packed by this plan.
- A failure of `plan()` on any rank is raised on every rank after every rank has released what it mapped.
- `run()` issues the planned layers on the current stream without host synchronization or allocation and is CUDA-Graph
  capturable; it checks dtype, device and shape only. All 8 ranks call it for the same step together.
- `write_request()` is the host write of a parity's one-request table between replays; `validate_request()` checks its
  contents (one request, positions, page coverage) with one device-to-host copy, never during capture. The wrapper's
  `validate_request()` first checks that `requests` were made for the plan's geometry, as `run()` does.
- `close()` is collective and idempotent and frees the slab.

## Data Contract

`run()` tensors (CUDA, contiguous, on `device`):

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `x`, `residual` | BF16 | [8, 7168] | inputs of the first layer |
| `requests` | | | `words[parity]`: the request table (`n_tokens` = 8, `n_requests` = 1, `past[0]`, `req_id[0]`); `block_tables`: int32 [max_requests, pitch]; made for the plan's `max_context`, `pool_pages` and `max_requests` (the multi-request plan's `make_requests()` of the same geometry) |
| `positions` | int64 | [8] | positions past .. past + 7 (`requests.positions[parity][:8]`) |
| `rope` | FP32 | [≥ max_context + 8, 64] | RoPE table |
| `ring` | BF16 | `lookahead_distance + 1` × [8, 7168] | residual ring, read and written in place |
| `caches[i]` | | | the multi-request stack's pools of layer `first_layer + i`: ranks 1–7 `cache` uint8 [512 pool_pages, 1, 256]; rank 0 `pool_ki` uint8 [32 pool_pages, 4, 64], `pool_ki_scales` uint8 [32 pool_pages, 4, 8], `idx_tail` BF16 [max_requests, 32, 128] |
| `hidden_states`, `residual_out`, `output`, `attn_out` | BF16 | [8, 7168] | outputs of the last layer |
| `route_ids` | int32 | [8, 4] | expert ids of the last layer |
| `aux[k]` | BF16 | [8, 7168] | capture rows (lookahead source `ffn` only) |

Page `i` of resident request `rid` is physical page `block_tables[rid, i]` of every pool (pages of 512 tokens, ids in
any order). A step appends the request's rows `[past, past + 8)`: their K rows on ranks 1–7, their raw index keys in
ring row `rid` and, when the step completes a 16-token block, that block's index keys on rank 0. The kernels stop
(trap) on a table that does not hold exactly one request. Unallocated pages below `past + 8` are undefined behavior
(`validate_request` checks them).

## Validation

```bash
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v2.tp7_paged_validation \
    --checks precision,equivalence,dense_batch --out result.json
python -m pytest tests/inference/high_tps/msa_v2/test_tp7_paged_layout.py
```

Each layer is checked on its own inputs against the staged reference of the multi-request stack, with the gates of
the single-request stack: the attention rows within 3 % relative L2 of the staged exact-softmax reference on the
kernel's block selection (E4M3 keys of unit-scale Gaussian data, the real top-k selection); every `hidden_states` /
`output` row within 2e-3 relative L2 of the staged MoE reference; the router logits within the FP32 accumulation bound
of the dot product with the BF16 gate. The selected IDs must match the ordered FP16 reference exactly. The Q image,
ring rows and completed blocks' index keys must match bit for bit; no pool byte changed outside the step's rows.
The layers cover the dense-FFN layers 0..3 and sparse layers. The equivalence check places the same KV bytes at two
page placements and requires bitwise equal outputs and writes; `dense_batch` compares a dense-FFN layer's rows with
the multi-request stack's on the same pools and inputs.

Step time: `benchmarks/inference/high_tps/msa_v2/benchmark_tp7_batch_stack.py --path paged`.
