# Q8K8 Paged Sparse Decode Attention

[简体中文](README.zh-CN.md)

## Purpose

This module adapts MSA per-query sparse metadata to an external FlashInfer Q8K8 block-sparse
decode backend. Q/K/V use E4M3, and the output uses BF16. The API does not perform implicit FP4
dequantization.

## Public API

```python
from inference.msa_v1.attention.decode.q8kv8 import (
    BatchDecodeWithPagedKVCacheWrapper,
)

wrapper = BatchDecodeWithPagedKVCacheWrapper()
wrapper.plan(
    topk_indices,
    page_table,
    seq_lens,
    q_len_per_req=8,
    num_q_heads=32,
    num_kv_heads=4,
)
out = wrapper.run(q, (k_cache, v_cache))
```

Callers may pass a preallocated `out` to `run()`.

## Data contract

- `q`: `[B * q_len_per_req, Hq, 128]`, E4M3.
- `k_cache` / `v_cache`: `[physical_pages, Hkv, 128, 128]`, E4M3.
- `topk_indices`: `[B * q_len_per_req, Hkv, topk]`, where `topk <= 16`. Valid entries form a
  prefix followed by `-1`; historical pages may be scattered and unordered, and the local page
  must be the final valid entry.
- `page_table`: `[B, max_pages]`, mapping logical pages to physical pages.
- `seq_lens`: `[B]`, final KV lengths including the current decode/MTP query chunk.
- `out`: `[B * q_len_per_req, Hq, 128]`, BF16.

The default configuration is `Hq=64`, `Hkv=4`, head dimension 128, and page size 128.

`topk_indices`, `page_table`, and `seq_lens` must be contiguous CUDA `torch.int32` tensors.
Q and output must also be contiguous. All tensors reside on the same CUDA device.

## Runtime requirements

FlashInfer is an optional external dependency. This repository does not copy or distribute
FlashInfer source code or cubins; install a version with a compatible block-sparse decode backend
before use. Call `plan()` outside CUDA Graph capture, run one warmup `run()` before the first
capture, and use preallocated outputs during capture.

- GQA=8/16 is supported on B200/SM100 and B300/SM103; `q_len_per_req=8` means one main token plus seven MTP tokens.
- FlashInfer paths require `seq_lens[b] >= q_len_per_req` and unique historical TopK pages preceding the local page.
- FlashInfer `plan()` builds the block tables on the GPU and reads no device data back to the host; metadata that breaks the contract gives undefined results. Set `MSA_V1_DEBUG_VALIDATE=1` to check the metadata in `plan()` and the K/V page coverage in `run()`; the checks synchronize with the host, are skipped during Graph capture, and the variable is read once at import (earlier versions always ran the checks in `plan()`; callers that rely on the errors set it). Re-plan after metadata contents change and recapture existing Graphs.
- Warm up `run()` before the first capture and preallocate `out` during capture. Concurrent streams/Graphs use separate wrappers.
- Q, K/V, and output must have 16-byte aligned addresses and reside on the same GPU.
- `Hq/Hkv` supports 8 or 16 through FlashInfer; the default remains `64/4`. Only the final K/V dimension must be contiguous, with matching K/V strides.

Install the optional dependency from the repository root with CuTe DSL >=4.5.2 (4.8.1 recommended):

```bash
python -m pip install -e '.[flashinfer]'
```

This extra pins `flashinfer-python==0.6.17`. First use may download or build official kernels; a missing compatible backend/cubin raises an error.
The repository does not distribute FlashInfer source code or cubins.

## Validation commands

Run from the repository root. Tests cover `32/4` and `64/4`; benchmarks select configurations using actual head counts.

```bash
python -m pytest tests/inference/msa_v1/attention/decode/q8kv8 -q -s --msa-inference-suite=smoke
python -m pytest tests/inference/msa_v1/attention/decode/q8kv8 -q -s --msa-inference-suite=full
python -m benchmarks.inference.msa_v1.attention.decode.q8kv8.benchmark --suite full --num-q-heads 32 --num-kv-heads 4
```

## Cache layout

Cache data must be contiguous along the last (dim) storage dimension (`stride(-1) == 1`).
Cache data pointers and non-singleton outer byte strides must be multiples of 16.
Each outer element stride must fit in signed int32 (`<= 2**31 - 1`), as required by FlashInfer.
K/V strides must match.
Byte strides equal tensor element strides multiplied by `element_size()`. Broadcast,
overlapping, and negative-stride caches are outside the supported contract. Q, metadata,
and output must follow the layout requirements above.

After CUDA Graph capture, changing a cache
address, shape, or stride requires recapture. Separate wrappers retain separate workspaces.
