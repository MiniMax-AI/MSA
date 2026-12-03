# TP16 MXFP8 MoE Decode Layer (`inference.high_tps.msa_v2.tp16.moe_mxfp8_q8`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.moe_mxfp8_q8` computes the MXFP8 form of the MoE half of an M4 sparse layer (the form in which layers 0..3 run their dense FFN; the NVFP4 routed experts of layers 4..67 are computed by the stacks `ia_moe_q8_stack` / `ia_moe_q1_stack`, see [E2E_DEFINITIONS.md](../../E2E_DEFINITIONS.md), section 1.4) in one kernel launch per rank per decode step: 8 tokens, TP16, BF16 layer boundary. Every rank runs the same persistent 152-CTA kernel: the residual add and Gemma RMSNorm of the eight rows with their MXFP8 quantization, the BF16 router with the selection bias and sigmoid top-4 routing, the MXFP8 gate / up projections, SwiGLU activations and down projections of the four selected experts and of the shared expert on this rank's contiguous 320-wide slice of the 5120-wide intermediate dimension, and the TP16 reduce-scatter / all-gather of the result inside the kernel. Every rank produces the complete `hidden_states`, `residual_out`, `output` (BF16 [8, 7168]) and the selected `route_ids` (int32 [8, 4]).

`hidden_states`, `output` and `route_ids` are bit-identical on all ranks; `residual_out` is bit-exact.

## Installation and Dependencies

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs; the `nvidia-imex` daemon healthy on all four nodes with the same node list.
- No separate install step: the repository only has to be importable from its root. The extension is JIT-compiled on the first `plan()` (built and cached separately from the other `high_tps` modules); the cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.moe_mxfp8_q8 import MoeMxfp8DecodeOutputs, MoeMxfp8DecodeTp16Wrapper

class MoeMxfp8DecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_weight: torch.Tensor, router: torch.Tensor, bias: torch.Tensor,
             gate_up: torch.Tensor, gate_up_scales: torch.Tensor,
             down: torch.Tensor, down_scales: torch.Tensor,
             sh_gate_up: torch.Tensor, sh_gate_up_scales: torch.Tensor,
             sh_down: torch.Tensor, sh_down_scales: torch.Tensor) -> None
    def run(self, attn_out: torch.Tensor, residual: torch.Tensor, *,
            hidden_states: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            output: torch.Tensor | None = None, route_ids: torch.Tensor | None = None,
            programmatic: bool = True) -> MoeMxfp8DecodeOutputs
    def close(self) -> None
    device: torch.device      # property
    rank: int                 # property
    retained_bytes: int       # property: weight pages + the cloned vectors kept per rank (about 2.74 GB)
    arena_bytes: int          # property: cross-rank communication memory (10 MiB)
    page_format: int          # property: format tag of the packed weight pages of this module version (4)
    packer_format: str        # property: name of that page layout ("gu_mode7_panels421_slab1x_down_mode5_panels41_seq_v1")

class MoeMxfp8DecodeOutputs(NamedTuple):
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor
```

- `plan()` is collective (all 16 ranks of the default `torch.distributed` group call it together): it validates and packs the router and this rank's expert weight slices, allocates and exchanges the cross-rank communication memory, and synchronizes the GPU; the caller may release its weight tensors afterwards. `plan()` must run outside CUDA Graph capture; after any weight change call `close()` and `plan()` again. One process may keep this wrapper planned together with the other `high_tps` wrappers (each owns its own communication memory). The plan receipt records the format tag of the packed weight pages (`page_format`, named by `packer_format`); the pages are internal to the module, kernel pages of different module versions are not interchangeable (the pages of the two earlier versions differ in page order and in the placement of the scale bytes inside a page), and `run()` rejects a receipt whose tag is not this version's (or that carries none) instead of consuming its pages. Any cache of plan receipts keyed by weight bytes alone must include the format tag.
- `run()` launches one kernel on the current stream with no host-device synchronization; when all four outputs are provided it allocates nothing and is CUDA-Graph capturable. Outputs passed as `None` are allocated on demand (not capturable). The five BF16 [8, 7168] tensors of a call (`attn_out`, `residual`, `hidden_states`, `residual_out`, `output`) must start at a 16-byte boundary: every fresh torch allocation does, and a view into a larger buffer qualifies only when its first element lies on a 16-byte boundary; `run()` refuses a misaligned tensor before any launch. All 16 ranks call `run()` for the same step together (the kernel waits for its peers inside the launch).
- `close()` is collective and idempotent.

## Data Contract

`plan()` inputs (all CUDA, contiguous, on `device`; rank `r` passes its slice `[320 r, 320 r + 320)` of the intermediate dimension of every routed expert and of the shared expert):

| Tensor | dtype | shape | Layout |
| --- | --- | --- | --- |
| `norm_weight` | BF16 | [7168] | Gemma gamma of the post-attention RMSNorm (applied as `1 + gamma`), identical on every rank |
| `router` | BF16 | [384, 7168] | router weight, identical on every rank |
| `bias` | FP32 | [384] | selection bias (enters only the top-4 key, not the route weight), identical on every rank |
| `gate_up` | uint8 | [384, 640, 7168] | E4M3 rows `[gate(320); up(320)]` of this rank's slice per expert, K = 7168 |
| `gate_up_scales` | uint8 | [384, 640, 224] | UE8M0 scales, one per 32 K elements |
| `down` | uint8 | [384, 7168, 320] | E4M3 down projection per expert, columns = this rank's slice |
| `down_scales` | uint8 | [384, 7168, 10] | UE8M0 scales, one per 32 slice elements |
| `sh_gate_up` | uint8 | [640, 7168] | E4M3 rows `[gate(320); up(320)]` of the shared expert's slice |
| `sh_gate_up_scales` | uint8 | [640, 224] | UE8M0 scales, one per 32 K elements |
| `sh_down` | uint8 | [7168, 320] | E4M3 down projection of the shared expert, columns = this rank's slice |
| `sh_down_scales` | uint8 | [7168, 10] | UE8M0 scales, one per 32 slice elements |

`run()` inputs / outputs (all CUDA, contiguous, on `device`; the five BF16 tensors 16-byte aligned):

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `attn_out`, `residual` | BF16 | [8, 7168] | read only (attention output and `residual_out` of the preceding half layer, identical on every rank) |
| `residual_out` | BF16 | [8, 7168] | output, `= B(RN(FP32(attn_out) + FP32(residual)))`, bit-exact |
| `hidden_states` | BF16 | [8, 7168] | output, the MoE result (routed + shared experts), bit-identical on all ranks |
| `output` | BF16 | [8, 7168] | output, `= B(RN(FP32(hidden_states) + FP32(residual_out)))`, bit-identical on all ranks |
| `route_ids` | int32 | [8, 4] | output, the four expert ids of token t in selection order (distinct, in `[0, 384)`), bit-identical on all ranks |

Numerics (`B` = round to BF16, `RN` = FP32 rounding): `z = RN(FP32(attn_out) + FP32(residual))`, `residual_out = B(z)`; the RMSNorm statistic of `z` is accumulated in FP32 (four interleaved partial sums per thread, then a fixed tree), `rs = 1 / sqrt(mean + 1e-6)` is the FP32 reciprocal square root, and the normalized row `B(RN(RN(z rs) RN(1 + gamma)))` is quantized once to MXFP8 (group-32 UE8M0 scales, zero groups flushed to scale byte 0); the same quantized row feeds the routed and the shared experts, and the router consumes the same BF16 row (rebuilt from the same inputs with the same operation sequence). The router logits are exact BF16 x BF16 products accumulated in FP32; `p = sigmoid(logit)` in FP32 (library exponential, IEEE division); the top-4 is the argmax of `p + bias` with exact ties resolved to the smaller expert id; the route weights `w = RN(p / sum of the four selected p) x 2` stay FP32 (the bias enters only the key). Per selected expert the gate and up projections accumulate in FP32 over the complete hidden dimension and round once to BF16 each; the activation `a = g sigmoid(1.702 g) (u + 1)` with `g = min(gate, 7)`, `u = clamp(up, -7, 7)` is one FP32 chain without a BF16 rounding and is quantized to MXFP8 per 32-group of the FP32 values; the down projection accumulates in FP32 over the complete 5120-wide intermediate dimension (each rank's partial over its 320-wide slice is the FP32 sum of two five-group FP32 chains; the 16 rank partials are summed in FP32 in a fixed order on the owning rank) and rounds once to BF16 per expert; `r = B(sum of the four FP32-weighted expert outputs)`. The shared expert follows the same path with one BF16 rounding at its activation; `hidden_states = B(RN(r + shared))` is computed once per element on the owning rank and distributed as bytes, so it is identical on all ranks; `output` likewise. No value is flushed to zero.

Fixed geometry: Q = 8, H = 7168, E = 384, top-4, F = 5120 (320 per rank for the routed and the shared expert), world = 16.

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric).
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation and **B200 is not validated**.
- Fixed world size 16 and the fixed geometry above; other batch / token counts, expert counts and intermediate sizes are not supported.
- `run()` launches its kernel with the programmatic-stream-serialization attribute (`programmatic=True`, the default). The launch is correct after any stream predecessor: every read of `attn_out` / `residual` sits behind one of the kernel's grid-dependency waits (at kernel entry, the thread of each normalization CTA that stages a token's normalization rows and the thread of each router CTA that stages its raw router operands; the normalization consumers before their first row read; every other consumer thread including those of the idle CTAs; the router page issuers before their first readiness poll; and the shared-expert page issuers), and before its wait the kernel touches only this call's `norm_weight` and `bias`, the weight pages packed by `plan()` and its own communication memory (epoch counters, stamps, counters and the quantized token rows that the normalization stamps publish). Issued directly after `indexer_attention.run()` of the same layer on the same stream, the MoE kernel therefore becomes a programmatic dependent of the attention kernel and may become resident while that kernel finishes; its outputs equal those of a plainly ordered launch, and a captured decode-step graph ([E2E_DEFINITIONS.md](../../E2E_DEFINITIONS.md)) carries one such edge per sparse layer. Any other work between the two launches forfeits the overlap, not correctness. `programmatic=False` issues a plain launch with full stream ordering; use it when two `run()` calls of this module follow each other directly on one stream (the performance test does), because the kernel's entry bookkeeping is ordered against the previous call only through a full dependency.

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.moe_mxfp8_q8 import MoeMxfp8DecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

moe = MoeMxfp8DecodeTp16Wrapper()
moe.plan(rank=rank, world_size=16, device=device,
         norm_weight=norm_weight, router=router, bias=bias,
         gate_up=gate_up, gate_up_scales=gate_up_scales, down=down, down_scales=down_scales,
         sh_gate_up=sh_gate_up, sh_gate_up_scales=sh_gate_up_scales,
         sh_down=sh_down, sh_down_scales=sh_down_scales)

hidden = torch.empty(8, 7168, dtype=torch.bfloat16, device=device)
res_out = torch.empty_like(hidden)
out = torch.empty_like(hidden)
ids = torch.empty(8, 4, dtype=torch.int32, device=device)

# CUDA-Graph capturable: all outputs preallocated, run() neither allocates nor synchronizes
result = moe.run(attn_out, residual,
                 hidden_states=hidden, residual_out=res_out, output=out, route_ids=ids)
moe.close()
```

## Performance Tests

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_moe_mxfp8_q8_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
