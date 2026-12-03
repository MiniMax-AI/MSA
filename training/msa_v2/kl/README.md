# MSA v2 sparse KL backward

[简体中文](README.zh-CN.md)

`msa_v2.kl.backward` computes FP32 indexer gradients from BF16 teacher Q/K,
BF16 indexer Q/K, FP32 natural-log LSEs, and variable-length sparse selections.
It supports SM100 and SM103, teacher heads/dimension 128/256, indexer
heads/dimension 16/128, 16-token blocks, and up to 128 selected blocks per query.

Both methods require `nvidia-cutlass-dsl[cu13]>=4.8.1`.

## Usage

```python
from msa_v2 import kl

dqi, dki = kl.backward(
    q, k, lse, qi, ki, lsei, topk_idx, topk_length,
    cu_seqlens_q=cu_q, cu_seqlens_kv=cu_k,
    fragment_indices=fragments,
    method="2-k",
    ignore_local_block=True,
)
```

`q` / `qi` have shapes `[Nq, 128, 256]` / `[Nq, 16, 128]`; `k` / `ki`
have shapes `[Nk, 1, 256]` / `[Nk, 1, 128]`. LSEs have shapes `[Nq, 128]`
and `[Nq, 16]`. `topk_idx` / `topk_length` are INT32 `[1, Nq, 128]` /
`[1, Nq]`; the last valid block is the query's local block when selected.
Inputs must be contiguous CUDA tensors on the same device. Outputs are FP32
`[Nq, 16, 128]` and `[Nk, 1, 128]`.

| Option | Contract |
| --- | --- |
| `method="2-k"` (default) | Two-stage implementation; temporary workspace is allocated inside the interface. |
| `method="1-k"` | Original fused implementation. |
| `deterministic=True` | Both methods support compact KI; fixes accumulation order on the same device and software build. Expanded-token KI requires `method="1-k"`. |
| `ignore_local_block=True` | Excludes the local block; supply matching nonlocal teacher and indexer LSEs. Default: `False`. |
| `sm_scale`, `sm_scale_i` | Teacher and indexer score scales; default to inverse square roots of their head dimensions. |
| `loss_coeff` | Gradient multiplier; default: `1.0`. |

`fragment_indices` optionally redirects each fragment's K start to a shared
prefix; its K endpoint remains the fragment's original endpoint. Empty nonlocal
sets have `-inf` LSEs and zero gradients. Without deterministic mode, accumulation order may vary between calls.

## Compact KI

Pass `cu_seqlens_ki` (contiguous CUDA INT32 `[B+1]`) to `kl.backward` to
use the same compact KI as Indexer. KI and dKI then have shapes
`[Ncenters, 1, 128]`; each center represents four original tokens.
`cu_seqlens_ki[root]` gives the physical center start for a fragment's
shared prefix. Offsets, physical padding and shared-prefix mapping must
match the Indexer metadata. TopK IDs remain logical 16-token block IDs;
`lse` and `lsei` retain their existing shapes and token-space normalization.
Padding centers receive zero gradients. No expanded KI/dKI tensor is required.
Dense operands must have 16-byte aligned storage; contiguous INT32 TopK
metadata only requires element alignment.

Compact KI supports both methods with `deterministic=False` (default) or
`deterministic=True`. The existing
expanded-token path remains available, including `method="1-k"` and its
deterministic mode, when `cu_seqlens_ki` is omitted.

## Workspace and CUDA Graph

Temporary buffers belong to each invocation. No workspace is stored in a
process-global cache, and no workspace argument is required. For compact KI,
the temporary tensor budget with `deterministic=True` is 1,000,000,000 bytes for
`method="2-k"` and 1,110,000,000 bytes for `method="1-k"`. Both budgets exclude
caller inputs and final outputs. Large inputs are processed in chunks.
Repeatability covers eager calls and CUDA Graph replay on the same GPU and
software build; it does not imply identical results across methods or devices.
Outside CUDA Graph,
temporary storage becomes reusable after its queued work completes. CUDA Graph
may retain allocations in its private memory pool for replay; this is distinct
from live per-call workspace. Warm up the selected configuration before capture.

## Validation

```bash
PYTHONPATH=training:. pytest tests/training/msa_v2/cute/test_kl_loss.py tests/training/msa_v2/cute/test_kl_two_stage.py tests/training/msa_v2/cute/test_kl_compact.py --msa-suite full
```
