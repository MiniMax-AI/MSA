# MSA v2 request metadata

[简体中文](README.zh-CN.md)

Prepare ragged request metadata for MSA v2 attention and indexer wrappers on
SM100/SM103 (B200/B300), with `nvidia-cutlass-dsl[cu13]>=4.8.1` and the project's
[installation dependencies](../../../README.md).

```python
import torch
from inference.msa_v2.metadata import prepare_ragged_metadata

q_lens = torch.tensor([2, 0, 3], dtype=torch.int32, device="cuda")
prefix_lens = torch.tensor([100, 200, 300], dtype=torch.int32, device="cuda")
cu_q, seq_lens, prefix = prepare_ragged_metadata(q_lens, prefix_lens=prefix_lens)
# cu_q = [0, 2, 2, 5], seq_lens = [102, 0, 303], prefix = [100, 0, 300]
```

`prepare_ragged_metadata(q_lens, *, seq_lens=None, prefix_lens=None,
num_reqs=None, out_cu_seqlens_q=None, out_seq_lens=None, out_prefix_lens=None)`
returns `(cu_seqlens_q, seq_lens, prefix_lens)` without reading device values on
the host. The existing export from `inference.msa_v2.attention` remains available.

- `q_lens` is a nonempty CUDA integer vector `[B]`. Supply exactly one of
  `seq_lens` (total KV lengths including queries) and `prefix_lens`, also `[B]`
  on the same device. Inputs accept int32/int64; int64 or noncontiguous inputs
  require conversion/copy. Use contiguous int32 inputs to avoid those allocations.
- Optional `num_reqs` is a nonempty integer vector on the same device. Its first
  element specifies the active request-slot count, clamped to `[0, B]`.
- Negative query lengths become zero. Inactive or zero-query slots produce zero
  KV/prefix lengths. For active slots, prefix lengths are clamped to zero, or
  total KV lengths are clamped to at least the query length. Cumulative offsets
  and lengths must fit int32; use int32-representable input values.
- Outputs are contiguous CUDA int32 tensors on the input device, with shapes
  `[B + 1]`, `[B]`, `[B]`. Supplied output buffers are written in place; omitted
  outputs are allocated. Use distinct output buffers that do not overlap inputs.
- Warm up eagerly before CUDA Graph capture and preallocate all three outputs.
  Callers retain buffers for the Graph lifetime and order cross-stream writes
  and consumption with CUDA events. Wrappers can instead use their own
  `refresh_ragged()` paths and plan-owned buffers.
- Invalid input/output shape, dtype or device raises `ValueError`; device values
  are not checked for overflow on the host.

The preprocessing reorganization invalidates the existing MSA v2 AOT cache.
Warm up required paths again before capture or serving traffic.

Run integration checks from the repository root:

```bash
pytest tests/inference/msa_v2/attention/test_interface.py -k 'ragged or global_blocks'
pytest tests/inference/msa_v2/indexer/test_interface.py -k 'ragged or q_lens_refresh'
```
