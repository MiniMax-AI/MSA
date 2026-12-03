# Die-aware GEMMs

[简体中文](README.zh-CN.md)

## Purpose

`ops.gemm` provides the GEMMs of a decoder layer's training step on SM100 (B200) and SM103 (B300) GPUs as CUDA C++
kernels built with `ops.common.jit`:

| Operation | Product |
|---|---|
| `DieAwareGemm.dgrad` | BF16 `dX = dY @ W` |
| `DieAwareGemm.wgrad` | `main_grad += dY^T @ x` (BF16 inputs, fp32 `main_grad`) |
| `DieAwareGemm.wgrad_many` | Batched `main_grads[e] += dY_e^T @ x_e` across one or more streams |
| `DieAwareGemm.mxfp8_fprop` | MXFP8 forward `out = x @ W^T` (Transformer Engine layout TN, BF16 output) |
| `DieAwareGroupedGemm.nvfp4_expert_fprop` | NVFP4 forward of up to 16 routed experts in one launch |
| `DieAwareGroupedGemm.nvfp4_expert_dgrad` | dgrad of routed experts with NVFP4 weights |

On a GPU with two locality domains (dies), allocate the operands in die-striped memory
(`ops.common.locality.DieStripedPool`) to let each die compute on the rows it holds:

- `dgrad`, `mxfp8_fprop`: the token rows (`grad_output` or `out`, `input` or `out`) decide which die computes which
  output rows.
- `wgrad`, `wgrad_many`: with `wgrad_ownership="ksplit"` (default), token rows of `grad_output` or `input` determine
  which tokens each die sums. An `"mowner"` plan assigns each 256-row output block to one die. For non-deterministic wgrad on
  two dies, ownership uses the active bytes of `main_grad` in each stripe, excluding row padding. Splitting a tail
  along K can produce multiple fp32 reduce-adds to the same element.
  `"auto"` considers input and output sizes and placement. It uses `"ksplit"` when the output needs more than
  4064 M tiles, since the explicit M-tile lists share that capacity.
- `nvfp4_expert_fprop`: with the expert weights in die-striped memory every output block is computed on the die that
  holds its weight rows; otherwise the token rows of the inputs or the output decide.
- `nvfp4_expert_dgrad`: the weights are dequantized exactly into the caller's BF16 `workspace`. A workspace in
  die-striped memory lets each die dequantize, store and read its own half of every weight (the die split); otherwise
  the token rows of `grad_output` or `grad_input` decide.

Operands outside die-striped memory, and GPUs without two locality domains, satisfy the same contract without domain
preference (the fp32 summation order, and so the last bits, can differ with the placement).

## Public API

```python
import torch

from ops.common import locality
from ops.gemm import DieAwareGemm, DieAwareGroupedGemm, Nvfp4Tensor

device = torch.device("cuda", torch.cuda.current_device())
gemm = DieAwareGemm(device)
with locality.DieStripedPool(device):          # optional: die-local placement
    dy = torch.randn(12288, 7168, device=device).to(torch.bfloat16)
    x = torch.randn(12288, 5120, device=device).to(torch.bfloat16)
w = torch.randn(7168, 5120, device=device).to(torch.bfloat16)
dx = gemm.dgrad(w, dy, torch.empty(12288, 5120, dtype=torch.bfloat16, device=device))
main_grad = torch.zeros(7168, 5120, device=device)
gemm.wgrad(x, dy, main_grad)                   # main_grad += dy^T @ x
```

| Name | Contract |
|---|---|
| `DieAwareGemm(device=None, *, plan_cache_size=1024, sm_table=None, wgrad_ownership="ksplit", deterministic=False)` | Dense GEMMs of one CUDA device (`wgrad_ownership`: `"ksplit"`, `"mowner"` or `"auto"`; `deterministic=True`: placement-invariant bitwise-deterministic `dgrad` / `wgrad` / `wgrad_many`). |
| `DieAwareGemm.dgrad(weight, grad_output, out) -> out` | `out[T, K_in] = grad_output[T, N_out] @ weight[N_out, K_in]`. |
| `DieAwareGemm.wgrad(input, grad_output, main_grad, *, accumulate=True) -> main_grad` | `main_grad[N_out, K_in] += grad_output^T @ input` (`=` with `accumulate=False`). |
| `DieAwareGemm.wgrad_many(inputs, grad_outputs, main_grads, *, accumulate=True, streams=None, workspaces=None) -> main_grads` | Plans and launches `main_grads[e] (+)= grad_outputs[e]^T @ inputs[e]` in one C++ call. |
| `DieAwareGemm.mxfp8_fprop(weight, weight_scale, input, input_scale, out) -> out` | `out[T, N] = dequant(input)[T, K] @ dequant(weight)[N, K]^T`. |
| `DieAwareGroupedGemm(device=None, *, plan_cache_size=1024, sm_table=None, deterministic=False)` | Grouped GEMMs of routed experts on one CUDA device (`deterministic=True`: placement-invariant `nvfp4_expert_dgrad`). |
| `DieAwareGroupedGemm.nvfp4_expert_fprop(weights, inputs, out) -> out` | Rows of expert e in `out` = `alpha_e * dequant(inputs[e]) @ dequant(weights[e])^T`. |
| `DieAwareGroupedGemm.nvfp4_expert_dgrad(weights, grad_output, grad_input, m_splits, workspace) -> grad_input` | Rows of expert e in `grad_input` = `grad_output_e @ dequant(weights[e])`. |
| `Nvfp4Tensor(data, scale, amax, e4m3_max=448)` | Row-wise NVFP4 storage of a matrix, as Transformer Engine keeps it. |

`sm_table` optionally replaces the SM-to-domain table (`ops.common.locality.sm_domain_table`): an int32 CUDA tensor of
shape `(256,)` with entries 0 / 1. An all-zero table plans every call without domain preference.

## Data contract

- All tensors are CUDA tensors on the object's device, and the current CUDA device must be that device. 2-D operands
  have contiguous rows; outputs are written in place, must not overlap the inputs and are returned.
- `dgrad`: BF16 `weight [N_out, K_in]`, `grad_output [T, N_out]`, `out [T, K_in]`; rows 16-byte aligned, `N_out >= 1`,
  `K_in` a positive multiple of 8, `T >= 0` (`T = 0` launches nothing). Products are accumulated in fp32 and every
  output element is rounded to BF16 once. The order of the fp32 additions is fixed by the plan (shape, placement,
  device); a call gives the same bits every time.
- `wgrad`: BF16 `input [T, K_in]` and `grad_output [T, N_out]`, fp32 `main_grad [N_out, K_in]`; same alignment and
  extents as `dgrad`. With `deterministic=False` (default), partial sums are added to `main_grad` in fp32 by the GPU's
  reduce-add in an unspecified order, so results can differ in the last bits between runs. With `deterministic=True`,
  K-splitting tail cuts are disabled and two-die `"ksplit"` partials are combined in die order in scratch memory before
  one fp32 reduce-add per element, so a call gives the same bits every time (both `accumulate=True` and `False`).
  `accumulate=False` zeroes `main_grad` on the stream first (also when `T = 0`).
- `wgrad_many`: sequences `inputs`, `grad_outputs` and `main_grads` of the same length, each entry following `wgrad`
  (empty sequences return `main_grads`). `streams` optionally gives one `torch.cuda.Stream` per entry (default: current
  stream); when `streams` span multiple CUDA streams, `workspaces` must give one 16-int32 claim-counter buffer per
  entry without concurrent reuse across streams. All entries are validated before the first launch.
- `mxfp8_fprop`: E4M3 data `input [T, K]` and `weight [N, K]` (`torch.uint8` or `torch.float8_e4m3fn`, rows of exactly
  `K` bytes, 16-byte aligned), E8M0 scales of 32 consecutive elements of a row, compact row-major
  `[>= rows, >= K / 32]` (`torch.uint8` or `torch.float8_e8m0fnu`, Transformer Engine's row-wise `scale_inv` without
  GEMM swizzle), BF16 `out [T, N]`; `K` a positive multiple of 128, `N` a positive multiple of 8. Products are
  accumulated in fp32 over K in ascending order and rounded to BF16 once.
- `nvfp4_expert_fprop`: 1 to 16 experts sharing `N` and `K`; `weights[e]` `[N, K]`, `inputs[e]` `[m_e, K]` (`m_e` may
  be 0), each with one fp32 amax value and `e4m3_max = 448`; data and scale rows 16-byte aligned; `K` a positive
  multiple of 256, `N` a positive multiple of 8; BF16 `out [sum m_e, N]`, the experts' rows back to back.
  `alpha_e = fl(fl(amax_w * amax_x) * fl(1 / (6 * 6 * 448 * 448)))`; products are accumulated in fp32 over K in
  ascending order and `alpha_e * acc` is rounded to BF16 once. The compact scales are converted into the GEMM layout
  inside the launch.
- `nvfp4_expert_dgrad`: `weights[e]` `[N_out, K_in]` NVFP4 with one amax value or one per row and `e4m3_max` 448 or
  256; `grad_output` one BF16 tensor `[T, N_out]` or one `[m_splits[e], N_out]` tensor per expert; BF16
  `grad_input [T, K_in]`, the experts' rows back to back; `N_out` a positive multiple of 8, `K_in` of 16; activation
  rows 16-byte aligned (weight storage rows need no alignment). `workspace`: contiguous, 16-byte aligned BF16 tensor of at
  least `min(16, experts with rows) * N_out * K_in` elements. Weights are dequantized as
  `BF16_RN(E2M1 * ((E4M3 * amax) * (1 / (6 * e4m3_max))))` (fp32 steps, Transformer Engine's dequantization); products
  are accumulated in fp32 and every output element is rounded to BF16 once. More than 16 experts with rows run as
  several launch groups. The die split needs two locality domains, `K_in` a multiple of 1024, `N_out` a multiple of 64
  and the workspace in die-striped memory.
- `Nvfp4Tensor`: `data [rows, K / 2]` bytes, two E2M1 codes per byte (low nibble = even column; `torch.uint8` or
  `torch.float4_e2m1fn_x2`); `scale` E4M3 scales of 16 consecutive elements of a row, compact row-major
  `[>= rows, >= K / 16]` (`torch.uint8` or `torch.float8_e4m3fn`); `amax` contiguous fp32.
- Capacity of one launch: at most 65534 work items and at most 4064 explicit list entries across both dies. Output blocks are
  256 rows x 512 columns (`dgrad`, and `wgrad` with `deterministic=True`), 256 x 256 or 256 x 512 (`wgrad`
  with `deterministic=False`, chosen by shape and K extent), 256 x 384 (`mxfp8_fprop`), or 256 x 448 on SM103 and
  256 x 384 on SM100 (`nvfp4_expert_fprop`). A tail block can be split into several work items. An M-list entry
  represents 256 rows and a `wgrad` K-list entry represents 64 tokens.
  `nvfp4_expert_fprop` holds at most 4064 blocks of 256 rows (sum over experts of `ceil(m_e / 256)`);
  `nvfp4_expert_dgrad` runs 16 experts per launch group and each group holds at most 4064 such blocks. Calls beyond
  these limits raise `ValueError`.
- Invalid arguments (including calls beyond the capacity) raise `TypeError` or `ValueError` before anything is launched,
  and outputs stay untouched; `nvfp4_expert_dgrad` plans every launch group before the first launch. Other GPU
  architectures raise `RuntimeError`.

## Runtime requirements

- SM100 or SM103 GPU, PyTorch with CUDA, CUDA Toolkit 13.4 or newer (`ops.common.jit`). Die-local placement
  additionally needs a device with two locality domains (see `ops.common`).
- The extension is compiled on first use, once per process and GPU architecture, and is reused for every shape.
- An object owns its plans (one per call shape and operand addresses; at most `plan_cache_size`, least recently used
  first out; each holds a few small device buffers), its K-split scratch buffer(s) (about 42 MB on a 148-SM GPU for
  `dgrad`, or sized to the largest `[N_out, K_in]` output matrix per concurrent stream when `deterministic=True` runs a
  two-die `"ksplit"` `wgrad`) and the buffers of the converted scales, which grow to the largest call.
  `dgrad`, `wgrad` and `wgrad_many` plan calls of up to 1024 plan entries directly in C++ and pass the plan in the
  kernel launch parameters without a device buffer or host-to-device copy; larger plans and `mxfp8_fprop` /
  `nvfp4_expert_fprop` build and upload a cached device plan when first seen and reuse it without host synchronization.
- Calls are enqueued on the current stream. Calls through one object must be ordered on the GPU (one stream, or
  streams ordered with events); use one object per concurrently running stream. An object is used from one host
  thread.
- Operands, scales and amax may be rewritten in place between calls and between graph replays: every launch reads
  their current contents (the scales are converted again at every launch).
- CUDA Graphs: a call can be captured after the same call (shapes and tensors) has run once outside the capture;
  capturing a call that has not run raises `RuntimeError`. Plans used by a captured graph stay alive with the object.
- The calls do not take part in autograd; they write the outputs passed in.

## Validation commands

```bash
python -m pytest tests/training/ops/gemm --ops-require-domains
python benchmarks/training/ops/gemm/benchmark.py
```

On a GPU without two locality domains, omit `--ops-require-domains`; the placement checks are then skipped.
`--ops-suite smoke` runs a reduced shape set.
