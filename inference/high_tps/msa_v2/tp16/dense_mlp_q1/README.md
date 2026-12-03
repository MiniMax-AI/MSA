# Single-Token TP16 Dense MLP Decode Layer (`inference.high_tps.msa_v2.tp16.dense_mlp_q1`)

[简体中文](README.zh-CN.md)

## Features

`inference.high_tps.msa_v2.tp16.dense_mlp_q1` is the single-token form of `inference.high_tps.msa_v2.tp16.dense_mlp_q8`: it computes the MLP half of a dense M4 layer (a layer without routed experts) in one kernel launch per rank per decode step for the plain, non-speculative decode row (one token per step). The weight contract and the numerics are those of the eight-token module. Every rank runs the same persistent 152-CTA kernel for its contiguous 896-wide slice of the 14336-wide intermediate dimension: the residual add and Gemma RMSNorm of the row with its MXFP8 quantization, the MXFP8 gate / up projection of the slice, the SwiGLU activation, the MXFP8 down projection over the slice, and the TP16 reduce-scatter / all-gather of the result inside the kernel. Each call processes one row: the inputs `attn_out` and `residual` are BF16 [1, 7168], and every rank produces the complete `hidden_states`, `residual_out` and `output` (BF16 [1, 7168]).

`hidden_states` and `output` are bit-identical on all ranks; `residual_out` is bit-exact.

## Installation and Dependencies

The same as `inference.high_tps.msa_v2.tp16.dense_mlp_q8`:

- PyTorch (with CUDA and the NCCL backend) and an initialized default `torch.distributed` process group of world size 16.
- CUDA Toolkit >= 13.4 (cu13 by default); the JIT build targets `sm_103a`.
- 16 SM103 (GB300) GPUs in one NVLink fabric (IMEX) domain, each exposing at least 152 SMs; the `nvidia-imex` daemon healthy on all four nodes with the same node list.
- No separate install step: the repository only has to be importable from its root. The extension is JIT-compiled on the first `plan()` (built and cached separately from the other `high_tps` modules); the cache directory is `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions/minimax_msa/`.

## Public API

```python
from inference.high_tps.msa_v2.tp16.dense_mlp_q1 import DenseMlpDecodeQ1Outputs, DenseMlpDecodeQ1Tp16Wrapper

class DenseMlpDecodeQ1Tp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_weight: torch.Tensor, gate_up: torch.Tensor, gate_up_scales: torch.Tensor,
             down: torch.Tensor, down_scales: torch.Tensor) -> None
    def run(self, attn_out: torch.Tensor, residual: torch.Tensor, *,
            hidden_states: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            output: torch.Tensor | None = None) -> DenseMlpDecodeQ1Outputs
    def close(self) -> None
    device: torch.device      # property
    rank: int                 # property
    retained_bytes: int       # property: weight pages + the norm weight kept per rank (about 20 MB)
    arena_bytes: int          # property: cross-rank communication memory (2 MiB)

class DenseMlpDecodeQ1Outputs(NamedTuple):
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
```

- `plan()` is collective (all 16 ranks of the default `torch.distributed` group call it together): it validates and packs the weight slices of this rank, allocates and exchanges the cross-rank communication memory, and synchronizes the GPU; the caller may release its weight tensors afterwards. The tensors are exactly those of the eight-token module's `plan()`. `plan()` must run outside CUDA Graph capture; after any weight change call `close()` and `plan()` again. One process may keep this wrapper planned together with the other `high_tps` wrappers (each owns its own communication memory).
- `run()` launches one kernel on the current stream with no host-device synchronization; when all three outputs are provided it allocates nothing and is CUDA-Graph capturable. Outputs passed as `None` are allocated on demand (not capturable). All 16 ranks call `run()` for the same step together (the kernel waits for its peers inside the launch).
- `close()` is collective and idempotent.

## Data Contract

`plan()` inputs (all CUDA, contiguous, on `device`; rank `r` passes its slice `[896 r, 896 r + 896)` of the intermediate dimension):

| Tensor | dtype | shape | Layout |
| --- | --- | --- | --- |
| `norm_weight` | BF16 | [7168] | Gemma gamma of the post-attention RMSNorm (applied as `1 + gamma`), identical on every rank |
| `gate_up` | uint8 | [1792, 7168] | E4M3 rows `[gate(896); up(896)]` of this rank's slice, K = 7168 |
| `gate_up_scales` | uint8 | [1792, 224] | UE8M0 scales, one per 32 K elements |
| `down` | uint8 | [7168, 896] | E4M3 down projection, columns = this rank's slice |
| `down_scales` | uint8 | [7168, 28] | UE8M0 scales, one per 32 slice elements |

`run()` inputs / outputs:

| Tensor | dtype | shape | Semantics |
| --- | --- | --- | --- |
| `attn_out`, `residual` | BF16 | [1, 7168] | read only (attention output and `residual_out` of the preceding half layer, identical on every rank) |
| `residual_out` | BF16 | [1, 7168] | output, `= B(RN(FP32(attn_out) + FP32(residual)))`, bit-exact |
| `hidden_states` | BF16 | [1, 7168] | output, the MLP result, bit-identical on all ranks |
| `output` | BF16 | [1, 7168] | output, `= B(RN(FP32(hidden_states) + FP32(residual_out)))`, bit-identical on all ranks |

Numerics (`B` = round to BF16, `RN` = FP32 rounding): `z = RN(FP32(attn_out) + FP32(residual))`, `residual_out = B(z)`; the RMSNorm statistic of `z` is accumulated in FP32 in torch's reduction order, `rs = 1 / sqrt(mean + 1e-6)` is correctly rounded to FP32, and the normalized row `B(RN(RN(z rs) RN(1 + gamma)))` is quantized to MXFP8 (group-32 UE8M0 scales, zero groups flushed to scale byte 0). The gate and up projections accumulate in FP32 over the complete hidden dimension and round once to BF16 each; the activation `a = B(g sigmoid(1.702 g) (u + 1))` with `g = min(gate, 7)`, `u = clamp(up, -7, 7)` is one FP32 chain with one BF16 rounding (the sigmoid uses the FP32 library exponential and an IEEE division), then quantized to MXFP8 per 32-group. The down projection accumulates in FP32 over the rank's 896-wide slice and rounds once to BF16 per rank; `hidden_states = B(sum of the 16 rank partials in FP32)`, summed in ascending rank order on the owning rank and distributed as bytes, so it is identical on all ranks; `output` is computed once per element on the owning rank and distributed the same way. No value is flushed to zero; every division and square root other than the sigmoid's exponential is IEEE rounded.

Fixed geometry: Q = 1, H = 7168, F = 14336 (896 per rank), world = 16.

## Support Scope

- Validated: 16 x GB300 (SM103, TP16, 4 nodes x 4 GPUs, IMEX fabric).
- Compiles for `sm_103a` only; there is no SM100 / B200 implementation and **B200 is not validated**.
- Fixed world size 16 and the fixed geometry above; single token only (use `inference.high_tps.msa_v2.tp16.dense_mlp_q8` for 8 tokens); other intermediate sizes are not supported.

## Usage Example

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.dense_mlp_q1 import DenseMlpDecodeQ1Tp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

dense_mlp = DenseMlpDecodeQ1Tp16Wrapper()
dense_mlp.plan(rank=rank, world_size=16, device=device, norm_weight=norm_weight,
               gate_up=gate_up, gate_up_scales=gate_up_scales, down=down, down_scales=down_scales)

hidden = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
res_out = torch.empty_like(hidden)
out = torch.empty_like(hidden)

# CUDA-Graph capturable: all outputs preallocated, run() neither allocates nor synchronizes
result = dense_mlp.run(attn_out, residual, hidden_states=hidden, residual_out=res_out, output=out)
dense_mlp.close()
```

## Performance Tests

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_dense_mlp_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
