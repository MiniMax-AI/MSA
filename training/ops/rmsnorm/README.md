# Die-local RMSNorm

[简体中文](README.zh-CN.md)

## Purpose

`ops.rmsnorm` computes RMSNorm over the last dimension of BF16 activations, forward and backward, on SM100 (B200)
and SM103 (B300) GPUs. When the input lies in die-striped memory (`ops.common.locality.DieStripedPool`) on a GPU with
two locality domains, every row is normalized by an SM of the die that holds the row; any other input runs the same
kernels without locality.

The forward repeats the arithmetic of Transformer Engine's general RMSNorm forward kernel with 128 threads per row
and 16-byte vectors, so `z` and `rstd` are bitwise equal to Transformer Engine's wherever it selects that kernel
(for example a hidden size of 7168).

## Public API

```python
import torch

from ops.rmsnorm import RMSNorm, RMSNormWorkspace, rmsnorm, rmsnorm_bwd, rmsnorm_fwd

device = torch.device("cuda", torch.cuda.current_device())
x = torch.randn(4096, 7168, device=device).to(torch.bfloat16).requires_grad_()

norm = RMSNorm(7168, eps=1e-6, zero_centered_gamma=True, device=device)
y = norm(x)                                   # differentiable in x and norm.weight

workspace = RMSNormWorkspace(7168, device)
weight = norm.weight.detach()
z, rstd = rmsnorm_fwd(x.detach(), weight, 1e-6, True, workspace=workspace)
dx, dgamma = rmsnorm_bwd(torch.ones_like(z), x.detach(), rstd, weight, True, workspace=workspace)
```

| Name | Contract |
|---|---|
| `rmsnorm_fwd(x, weight, eps, zero_centered_gamma=False, *, workspace) -> (z, rstd)` | Forward. `z` has the shape of `x`; `rstd` (FP32) has shape `x.shape[:-1]`. |
| `rmsnorm_bwd(dz, x, rstd, weight, zero_centered_gamma=False, *, workspace, deterministic=False) -> (dx, dgamma)` | Backward. `dx` has the shape of `x`; `dgamma` is BF16 `[H]`. |
| `rmsnorm(x, weight, eps=1e-5, zero_centered_gamma=False, *, workspace, deterministic=False) -> z` | Differentiable forward (`torch.autograd.Function`): gradients of `x` and `weight` through `rmsnorm_bwd`. |
| `RMSNorm(hidden_size, eps=1e-5, zero_centered_gamma=False, *, device=None, deterministic=False)` | `torch.nn.Module` with a BF16 `weight` of shape `[hidden_size]` (ones, or zeros with `zero_centered_gamma`) and its own workspace (`module.workspace`). |
| `RMSNormWorkspace(hidden_size, device=None, *, sm_table=None)` | Caller-owned workspace for one hidden size on one device. |
| `MAX_HIDDEN_SIZE` | Largest supported hidden size, 8192. |

`sm_table` optionally replaces the SM-to-domain table (`ops.common.locality.sm_domain_table`); an all-zero int32
tensor of shape `(256,)` runs the kernels without domain preference.

## Data contract

- `x`, `dz` and the outputs `z`, `dx`: BF16, last dimension `H`, any number of leading dimensions (flattened into
  rows), contiguous, 16-byte aligned storage. `weight`: BF16 `[H]`, contiguous, 16-byte aligned. `rstd`: FP32,
  contiguous, shape `x.shape[:-1]`. All tensors on the workspace's device.
- `H` is a multiple of 8 between 8 and 8192 and equals the workspace's `hidden_size`.
- Forward, per row: `rstd = 1 / sqrt(sum(x**2) / H + eps)` and `z = bf16(g * (rstd * x))` with `g = weight` or
  `g = weight + 1` (`zero_centered_gamma`). Squares are summed in FP32: thread `t` of 128 sums the columns
  `t * 8 + 1024 * i + j` (`j < 8`) with a sequential fused multiply-add chain, the per-warp sums are a shuffle-down
  tree and the four warp sums are added in warp order; `eps` and `1 / H` are rounded to FP32 and `rsqrt` is the
  hardware approximation. Inputs whose squares overflow FP32 give `rstd = 0`.
- `eps` may be 0. A row whose `sum(x**2) / H + eps` is FP32-subnormal keeps that value (it is not flushed to zero),
  so its `rstd` stays finite; with `eps = 0` an all-zero row gives `rstd = inf` and NaN in `z` and `dx`.
- Backward, per row in FP32: `y = rstd * x`, `dy = g * dz`, `dx = bf16(rstd * (dy - mean(dy * y) * y))` with
  `dy - mean * y` as one fused multiply-add: `fma(-mean, y, dy)` with `dy` rounded in the first 1024 columns,
  `fma(g, dz, -(mean * y))` with `mean * y` rounded in the others. The sum of `dy * y` has a fixed order: thread `t` of 256 accumulates the
  columns `4 * t + 1024 * i + j` (`j < 4`) over the slabs `i` with one fused multiply-add chain per column, adds its
  four column sums in order, the warp sums are an XOR-shuffle butterfly (offsets 16, 8, 4, 2, 1) and the eight warp
  sums the same butterfly over offsets 4, 2, 1. `dgamma = bf16(sum over rows of dz * y)`, accumulated in FP32 per
  CTA and summed over CTAs in FP32 before one rounding to BF16.
- `z`, `rstd` and `dx` are computed row by row and do not depend on placement or scheduling. With `deterministic=False`
  (default), which rows a CTA accumulates into its `dgamma` partial sum depends on scheduling, so `dgamma` can differ
  in the last bits between runs. With `deterministic=True`, each domain's row tickets are partitioned into fixed strided
  worker sets written to fixed partial slots before the ordered reduction, so `dgamma` is bitwise identical across runs
  and SM schedules for a given placement without additional workspace memory.
- Placement: rows are assigned to domains by the first of `x` and the output that lies in a die-striped segment; a
  row belongs to the domain of its first byte. Every SM takes the rows of its own domain first and then helps with
  the other domain's rows.
- Outputs are new tensors from the current allocator (inside an active `DieStripedPool` they are die-striped).
- `rmsnorm` and `RMSNorm` copy a non-contiguous or misaligned incoming gradient into dense rows before the backward;
  the functional `rmsnorm_bwd` accepts only dense rows.
- Invalid arguments raise `TypeError` or `ValueError`; other GPU architectures raise `RuntimeError`.

## Runtime requirements

- SM100 or SM103 GPU, `nvidia-cutlass-dsl[cu13]>=4.8.1`, PyTorch with CUDA. Locality additionally needs a device
  with two locality domains (see `ops.common`).
- The kernels are compiled with CuTe DSL on first use, once per process for each GPU architecture, hidden size, gamma
  mode and backward determinism mode, and are reused for every row count. Run each configuration once before capturing
  it in a CUDA Graph.
- A workspace holds the claim counters of the per-domain row queues, the SM-to-domain table and the FP32 `dgamma`
  partial sums (`4 * H` bytes per backward CTA, three CTAs per SM). Kernels reset the counters before they return, so
  a workspace serves any number of calls on one stream and inside CUDA Graphs without re-initialization. Calls that
  may run concurrently on different streams need different workspaces. Construct workspaces outside CUDA Graph
  capture; the memory is released with the workspace.
- `RMSNorm` creates its workspace on the weight's CUDA device (at construction, or at the first forward after the
  module moved to another device).

## Validation commands

```bash
python -m pytest tests/training/ops/rmsnorm tests/training/ops/common/test_die_queue.py --ops-require-domains
python benchmarks/training/ops/rmsnorm/benchmark.py
```

On a GPU without two locality domains, omit `--ops-require-domains`; the placement checks are then skipped.
