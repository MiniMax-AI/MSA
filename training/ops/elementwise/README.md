# Die-local elementwise operators

[简体中文](README.zh-CN.md)

## Purpose

`ops.elementwise` provides three memory-bound operators for SM100 (B200) and SM103 (B300) GPUs:

- `widening_cast`: the exact widening conversions `float8_e4m3fn -> bfloat16` and `bfloat16 -> float32`;
- `residual_add`: the sum of two or three BF16 tensors with PyTorch's roundings;
- `nvfp4_dequant_rows`: row-wise NVFP4 to BF16 decoding with an optional FP32 per-row rescale.

When the output lies in die-striped memory (`ops.common.locality.DieStripedPool`) on a GPU with two locality domains,
every part of the output is written by an SM of the die that holds it; any other output runs the same kernels
without locality.

## Public API

```python
import torch

from ops.elementwise import DieQueueWorkspace, nvfp4_dequant_rows, residual_add, widening_cast

device = torch.device("cuda", torch.cuda.current_device())
workspace = DieQueueWorkspace(device)

payload = torch.randn(4096, 7168, device=device).to(torch.float8_e4m3fn)
x = widening_cast(payload, torch.bfloat16, workspace=workspace)
h = residual_add(x, x, x, workspace=workspace)

rows, hidden = 4096, 7168
data = torch.randint(0, 256, (rows, hidden // 2), dtype=torch.uint8, device=device)
scales = torch.full((rows, hidden // 16), 1.0, device=device).to(torch.float8_e4m3fn)
amax = torch.ones(1, device=device)
row_scale = torch.rand(rows, device=device)
decoded = nvfp4_dequant_rows(data, scales, amax, row_scale=row_scale, workspace=workspace)
```

| Name | Contract |
|---|---|
| `widening_cast(x, dtype, *, out=None, workspace) -> Tensor` | `x.to(dtype)` for `float8_e4m3fn -> bfloat16` and `bfloat16 -> float32`; differentiable (gradient `grad.to(x.dtype)`). |
| `residual_add(a, b, c=None, *, out=None, workspace) -> Tensor` | `a + b`, or `(a + b) + c`; differentiable (the gradient passes unchanged to every operand). |
| `nvfp4_dequant_rows(data, scales, amax, *, e4m3_max=448, row_scale=None, out=None, workspace) -> Tensor` | BF16 `[rows, H]` from row-wise NVFP4. |
| `DieQueueWorkspace(device=None, *, sm_table=None)` | Caller-owned workspace of the operators on one device (same object as `ops.common.die_queue.DieQueueWorkspace`). |

`out` receives the result instead of a new tensor, for example a die-striped buffer that a CUDA Graph replays into;
calls with `out` are not differentiable. `sm_table` optionally replaces the SM-to-domain table
(`ops.common.locality.sm_domain_table`); an all-zero int32 tensor of shape `(256,)` runs the kernels without domain
preference.

## Data contract

- All tensors live on the workspace's device. Inputs and `out` are contiguous; `x`, `a`, `b`, `c`, `data` and `out`
  have 16-byte aligned storage.
- `widening_cast`: `x` holds a multiple of 16 elements; the result has the shape of `x` and is bitwise equal to
  `x.to(dtype)` (both conversions are exact; NaN stays NaN).
- `residual_add`: `a`, `b` (and `c`) are BF16 tensors of one shape with a multiple of 16 elements. Each add is
  computed in FP32 and rounded once to BF16 (round to nearest even), so the result is bitwise `a + b` or
  `(a + b) + c` as PyTorch computes it.
- `nvfp4_dequant_rows`:
  - `data`: uint8 `[rows, H / 2]`, two E2M1 codes per byte, the low nibble holding the even element; `H` is a multiple
    of 16 below `2**30`.
  - `scales`: uint8 or float8_e4m3fn `[>= rows, H / 16]`, contiguous: one E4M3 scale per 16 consecutive elements of a
    row, in row-major order (not swizzled); rows past `rows` are ignored.
  - `amax`: FP32 tensor with one element (the global amax); `e4m3_max`: 448 or 256, the E4M3 maximum of the
    quantization.
  - `row_scale`: optional FP32 `[rows]`.
  - Element `(r, k)` is `bf16(e2m1 * ((fp32(scale[r, k // 16]) * amax) * factor))` with
    `factor = fp32(1 / (6 * e4m3_max))` computed on the host; with `row_scale` the value is then
    `bf16(fp32(value) * row_scale[r])`. A NaN scale gives NaN for its 16 elements.
- Placement: the output is cut into 64 KiB chunks, each inside one stripe of a die-striped output; every SM takes the
  chunks of its own domain first and then helps with the other domain's chunks. Placement does not change any value.
- Results are new tensors from the current allocator (inside an active `DieStripedPool` they are die-striped) unless
  `out` is given.
- Invalid arguments raise `TypeError` or `ValueError`; `out` together with inputs that require gradients (with
  gradient mode on) raises `RuntimeError`; other GPU architectures raise `RuntimeError`.

## Runtime requirements

- SM100 or SM103 GPU, `nvidia-cutlass-dsl[cu13]>=4.8.1`, PyTorch with CUDA. Locality additionally needs a device
  with two locality domains (see `ops.common`).
- The kernels are compiled with CuTe DSL on first use, once per process for each GPU architecture and variant (cast
  dtype pair, two or three operands, with or without `row_scale`), and are reused for every size. Run each variant
  once before capturing it in a CUDA Graph.
- The workspace holds the claim counters of the per-domain chunk queues and the SM-to-domain table. Kernels reset the
  counters before they return, so a workspace serves any number of calls on one stream and inside CUDA Graphs
  without re-initialization. Calls that may run concurrently on different streams need different workspaces.
  Construct workspaces outside CUDA Graph capture.
- Under CUDA Graph capture, results allocated by the operators come from the graph's memory pool and carry no
  placement; pass die-striped `out` buffers to keep locality in captured graphs.

## Validation commands

```bash
python -m pytest tests/training/ops/elementwise tests/training/ops/common/test_die_queue.py --ops-require-domains
python benchmarks/training/ops/elementwise/benchmark.py
```

On a GPU without two locality domains, omit `--ops-require-domains`; the placement checks are then skipped.
