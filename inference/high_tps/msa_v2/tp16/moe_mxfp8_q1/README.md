# Single-Token TP16 MXFP8 MoE Decode Layer (`inference.high_tps.msa_v2.tp16.moe_mxfp8_q1`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.moe_mxfp8_q1` computes the MXFP8 form of the MoE half of an M4 layer (the form in which layers 0..3 run their dense FFN; the NVFP4 routed experts of layers 4..67 are computed by the stacks `ia_moe_q8_stack` / `ia_moe_q1_stack`, see [E2E_DEFINITIONS.md](../../E2E_DEFINITIONS.md), section 1.4) in one kernel launch per rank per step for the MTP / NextN draft step (EAGLE speculative decoding at batch size 1 processes one draft token per step): Gemma RMSNorm, BF16 router + selection bias, sigmoid top-4 routing, the MXFP8 routed experts and the MXFP8 shared expert of the 5120-wide intermediate dimension (every rank holds the contiguous 320-wide slice of gate, up and down of every expert), and the in-kernel TP16 reduce-scatter / all-gather. Each call processes one row: the inputs `attn_out` and `residual` are BF16 [1, 7168], the outputs `hidden_states`, `residual_out`, `output` (BF16 [1, 7168]) and `route_ids` (int32 [1, 4]). The routing and the weight contract are those of `inference.high_tps.msa_v2.tp16.moe_mxfp8_q8` (the eight-token form of the same layer).

`hidden_states`, `output` and `route_ids` are bit-identical on all ranks; `residual_out` is bit-exact.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs; the `nvidia-imex` daemon healthy on every node with the same node list.
- No separate install step: the repository only has to be importable from its root. The extension is JIT-compiled on the first `plan()` (built and cached separately from the other `high_tps` modules); the cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.moe_mxfp8_q1 import MoeMxfp8DraftDecodeOutputs, MoeMxfp8DraftDecodeTp16Wrapper

class MoeMxfp8DraftDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_weight: torch.Tensor, router: torch.Tensor, bias: torch.Tensor,
             gate_up: torch.Tensor, gate_up_scales: torch.Tensor,
             down: torch.Tensor, down_scales: torch.Tensor,
             sh_gate_up: torch.Tensor, sh_gate_up_scales: torch.Tensor,
             sh_down: torch.Tensor, sh_down_scales: torch.Tensor) -> None
    def run(self, attn_out: torch.Tensor, residual: torch.Tensor, *,
            hidden_states: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            output: torch.Tensor | None = None, route_ids: torch.Tensor | None = None) -> MoeMxfp8DraftDecodeOutputs
    def close(self) -> None
    device: torch.device      # property
    rank: int                 # property
    retained_bytes: int       # property: weight pages + small vectors kept per rank (about 2.74 GB)
    arena_bytes: int          # property: cross-rank communication memory (4 MiB)

class MoeMxfp8DraftDecodeOutputs(NamedTuple):
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor
```

- `plan()` is collective (all 16 ranks of the default `torch.distributed` group call it together): it validates and packs the weights, clones `norm_weight` and `bias`, allocates and exchanges the cross-rank communication memory, and synchronizes the GPU; the caller may release its weight tensors afterwards. `plan()` must run outside CUDA Graph capture; after any weight change call `close()` and `plan()` again. One process may keep this wrapper planned together with the other `high_tps` wrappers (each owns its own communication memory).
- `run()` launches one kernel on the current stream with no host-device synchronization; when all four outputs are provided it allocates nothing and is CUDA-Graph capturable. Outputs passed as `None` are allocated on demand (not capturable). All 16 ranks call `run()` for the same step together (the kernel waits for its peers inside the launch).
- `close()` is collective and idempotent.

## Data Contract

`plan()` inputs (all CUDA, contiguous, on `device`; rank `r` passes the contiguous slice `[320 r, 320 r + 320)` of the 5120-wide intermediate dimension of gate, up and down of every routed expert and of the shared expert):

| Tensor | dtype | shape | Layout |
| --- | --- | --- | --- |
| `norm_weight` | BF16 | [7168] | Gemma gamma (applied as `1 + gamma`) |
| `router` | BF16 | [384, 7168] | router weight |
| `bias` | FP32 | [384] | selection bias (enters only the top-4 key, not the weight) |
| `gate_up` | uint8 | [384, 640, 7168] | E4M3 payload, rows [gate(320); up(320)] of this rank's slice |
| `gate_up_scales` | uint8 | [384, 640, 224] | UE8M0, one scale per 32 K elements |
| `down` | uint8 | [384, 7168, 320] | E4M3 payload over this rank's 320-wide slice |
| `down_scales` | uint8 | [384, 7168, 10] | UE8M0, one scale per 32 slice elements |
| `sh_gate_up` | uint8 | [640, 7168] | E4M3, rows [gate(320); up(320)] of the shared expert's slice |
| `sh_gate_up_scales` | uint8 | [640, 224] | UE8M0, group32 |
| `sh_down` | uint8 | [7168, 320] | E4M3 over the shared expert's slice |
| `sh_down_scales` | uint8 | [7168, 10] | UE8M0, group32 |

Payload bytes must be finite E4M3 codes (0x7F and 0xFF are not allowed) and scale bytes must not be 255; a scale byte 0 with payload 0 is a zero group. The weights are re-laid out losslessly into kernel pages at `plan()`.

`run()` inputs / outputs:

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `attn_out`, `residual` | BF16 | [1, 7168] | read only (the draft step's attention output and its `residual_out`) |
| `residual_out` | BF16 | [1, 7168] | output, `= B(RN(FP32(attn_out) + FP32(residual)))`, bit-exact |
| `hidden_states` | BF16 | [1, 7168] | output, MoE result (routed + shared experts), bit-identical on all ranks |
| `output` | BF16 | [1, 7168] | output, `= B(RN(FP32(hidden_states) + FP32(residual_out)))`, bit-identical on all ranks |
| `route_ids` | int32 | [1, 4] | output, the four expert ids of the token in selection order (distinct, in `[0, 384)`) |

Numerics (`B` = round to BF16, `RN` = FP32 rounding): `z = RN(FP32(attn_out) + FP32(residual))`; the RMSNorm statistic `mean(z^2)` is accumulated in FP32 in a fixed association (not the lane order of a torch reduction, so the statistic agrees with a torch reference within FP32 rounding), `rs = (mean + 1e-6)^-1/2` is formed in FP32 within 2^-20 relative of the exact value, and the normalized row `n = B(RN(RN(z rs) RN(1 + gamma)))` is rounded once to BF16. The router logits accumulate BF16 `n` and the BF16 router rows in FP32 on the tensor cores; `p = sigmoid(logit)` in FP32 (library exponential, IEEE division); the four experts are the largest `RN(p + bias)` with the smaller id on exact ties; the route weights `RN(p / S) x 2` (S = the sum of the four selected `p`, or 1 when it is 0) stay in FP32 and multiply only the per-expert down outputs. The expert input is the per-32-group MXFP8 quantization of `n` (UE8M0 scale = the smallest power of two with `|n| / scale <= 448`, E4M3 payload rounded to nearest; an all-zero group carries scale byte 0 and payload 0); gate and up accumulate the exact E4M3 x E4M3 products with their power-of-two scales in FP32 over the complete 7168-wide K and are rounded once to BF16; the SwiGLU activation `a = g sigmoid(1.702 g) (u + 1)` with `g = min(gate, 7)` and `u = clamp(up, -7, 7)` stays in FP32 for the routed experts and is rounded once to BF16 for the shared expert; the down input is the per-32-group MXFP8 quantization of that activation (of the FP32 value for the routed experts, of the BF16 value for the shared expert); every down output accumulates in FP32 over the complete 5120-wide intermediate dimension across the 16 ranks and is rounded once to BF16 per expert; `r = B(sum_k w_k v_k)` in FP32, `hidden_states = B(RN(r + v_s))`, `output = B(RN(hidden_states + residual_out))`.

Fixed geometry: Q = 1, H = 7168, E = 384, top-4, F = 5120 (320 per rank for the routed and the shared expert), world = 16.

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric).
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation and **B200 is not validated**.
- Fixed world size 16 and the fixed geometry above; single token only. The eight-token form of the same layer is `inference.high_tps.msa_v2.tp16.moe_mxfp8_q8`.

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.moe_mxfp8_q1 import MoeMxfp8DraftDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

moe = MoeMxfp8DraftDecodeTp16Wrapper()
moe.plan(rank=rank, world_size=16, device=device,
         norm_weight=norm_weight, router=router, bias=bias,
         gate_up=gate_up, gate_up_scales=gate_up_scales,
         down=down, down_scales=down_scales,
         sh_gate_up=sh_gate_up, sh_gate_up_scales=sh_gate_up_scales,
         sh_down=sh_down, sh_down_scales=sh_down_scales)

hidden = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
res_out = torch.empty_like(hidden)
out = torch.empty_like(hidden)
ids = torch.empty(1, 4, dtype=torch.int32, device=device)

# CUDA-Graph capturable: all outputs preallocated, run() neither allocates nor synchronizes
result = moe.run(attn_out, residual,
                 hidden_states=hidden, residual_out=res_out, output=out, route_ids=ids)
moe.close()
```

## Performance Tests

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_moe_mxfp8_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
