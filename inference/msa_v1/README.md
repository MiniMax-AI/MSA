# MSA v1 Inference Operators

[简体中文](README.zh-CN.md)

## Overview

MSA v1 provides decode and prefill APIs for paged sparse attention and indexers. Every public
operator follows a `plan()` / `run()` lifecycle: `plan()` accepts request-level metadata, and
`run()` accepts tensors for the current layer and returns results.

## Public APIs

| Operator | Package | Public wrapper |
| --- | --- | --- |
| Decode attention | `inference.msa_v1.attention.decode.<dtype>` | `BatchDecodeWithPagedKVCacheWrapper` |
| Prefill attention | `inference.msa_v1.attention.prefill.<dtype>` | `BatchPrefillWithPagedKVCacheWrapper` |
| Decode indexer | `inference.msa_v1.indexer.decode.<variant>` | `BatchDecodeIndexerWithPagedKVCacheWrapper` |
| [Decode block scores (pooled keys)](indexer/decode/README.md) | `inference.msa_v1.indexer.decode.interface` | `BatchDecodeBlockScoreWrapper` |
| Prefill indexer | `inference.msa_v1.indexer.prefill.<variant>` | `BatchPrefillIndexerWithPagedKVCacheWrapper` |

Available formats and constraints:

- Attention: BF16 decode/prefill, Q8KV4 decode/prefill, and Q8KV8 decode/prefill.
- Indexer: H=1/2/4 BF16 prefill, H=1/2/4 BF16/Q8KV4/Q8KV8 decode, and H=1/2/4 Q8KV8 prefill.
- BF16/Q8KV4/Q8KV8 decode indexers support Q=1–16 and return `[H,B*Q,16]`;
  `inference.msa_v1.indexer.decode.BatchDecodeIndexerPlan` supports sharing across layers and updates inside Graphs.
- BF16 paged prefill attention accepts contiguous and SGLang-style strided K/V views.
- BF16 paged prefill indexer supports one, two, or four local index heads and returns
  `[num_index_heads, total_q, 16]`.
- BF16 prefill `BatchPrefillBlockScoreWrapper` returns FP32 block scores over pooled keys, without TopK.
- Q8KV4 and Q8KV8 decode attention support GQA=8/16 on B200/SM100 and B300/SM103,
  dispatch by the actual `Hq/Hkv`, and return BF16. Query length is configured through the public
  interface. Q8KV4 uses native CUTLASS C++ and retains SM107 GQA=16 support with
  CUDA 13.5 or newer.
- Q8KV8 prefill attention supports GQA group sizes 1, 2, 4, 8, and 16.

SM107 (Rubin) supports BF16/Q8KV8 prefill attention, Q8KV8 prefill indexing,
BF16/Q8KV8/Q8KV4 decode indexing, shared decode plans, BF16/E4M3 decode block scores,
and dense/selected-page NVFP4-to-FP8 conversion, in addition to GQA=16 Q8KV4 decode attention.
The complete SM107 decode path requires CUDA Toolkit >=13.5 and CuTe DSL >=4.8.0
(4.8.1 recommended), plus a CUDA-enabled PyTorch build with SM107 support.
BF16 prefill indexing, Q8KV4 prefill attention, GQA=8 Q8KV4 decode attention, and the pinned
FlashInfer BF16/Q8KV8 sparse decode backend remain unsupported on SM107.
See the [SM107 toolchain requirements](../../README.md#sm107-rubin), including the PyTorch build requirements.

See the README in each operator directory for exact tensor shapes, dtypes, and usage examples.

## Common data contract

- Only paged KV caches are supported. Varlen requests must provide their real length metadata.
- TopK logical pages may be scattered and unordered; callers must not assume they are
  contiguous or sorted.
- Valid TopK entries form a prefix followed by `-1`, and the final valid entry must be the local
  page.
- Call `plan()` outside CUDA Graph capture. Paths used with graph capture must be warmed up
  first and use preallocated outputs during capture.
- Wrappers do not silently sort TopK entries or copy and reorder K/V to bypass input
  restrictions.

## Optional dependencies and format conversion

`inference.dequant` provides dense and TopK-selected paged NVFP4-to-E4M3 conversion.

BF16/Q8KV8 decode attention uses an external FlashInfer backend. This repository does not distribute
FlashInfer source code or cubins. Install the pinned `flashinfer-python==0.6.17` dependency with
`python -m pip install -e '.[flashinfer]'`. The adapter does not perform implicit FP4 dequantization.

## Validation

- Decode correctness: a 96-case smoke suite and a 256-case full suite.
- Prefill correctness: a 32-case smoke suite and a 512-case full suite.
- Correctness tests compare every element of public outputs and required auxiliary outputs
  against an independent reference.
- The full decode benchmarks use 28 RL-rollout cases; prefill uses 128 fixed production cases.
- Benchmarks report end-to-end latency of the public `run()` path inside a CUDA
  Graph.

See the repository [README](../../README.md),
[inference data manifests](../../datas/inference/README.md) for shared cases, commands, and measurement methods.

BF16 decode indexing supports H=1/2/4 and Q=1–16; BF16 decode attention supports GQA=8/16. See the [BF16 indexer](indexer/decode/bf16/README.md) and [BF16 attention](attention/decode/bf16/README.md) for input layouts, metadata and lifecycle requirements. BF16 attention uses the same optional FlashInfer 0.6.17 dependency as Q8KV8.

## Cache views

BF16, Q8KV8, and Q8KV4 attention/indexer cache data must be contiguous along the
last (dim) storage dimension. See each operator README for alignment and K/V matching
requirements. Q8KV4 scale pages must remain tightly packed; only their page stride
may vary, covering a full page with 16-byte pointer/page-stride alignment. Data and scale
page strides may differ. Q8KV4 prefill indexer is not provided. Changing captured cache addresses,
shapes, or strides requires CUDA Graph recapture.
