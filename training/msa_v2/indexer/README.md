# Training Indexer

[中文](README.zh-CN.md)

MSA v2 training Indexer for BF16 QI and BF16 KI (compact or original token length) on SM100/SM103.
Requires CuTe DSL >= 4.8.1. Accumulation and LSE remain FP32; selection scores
may use FP16 or FP32.

## Inputs and outputs

- `qi`: contiguous BF16 `[total_q, 16, 128]`.
- `ki`: contiguous BF16. With `cu_seqlens_ki`, use `[total_centers, 1, 128]`.
  Each logical 16-token block
  contains four adjacent centers, each representing four original tokens.
  A partial final window needs one center; unused rows may be padded between
  documents. Pass centers directly, without repeating them to token length.
  Without `cu_seqlens_ki`, use `[total_kv, 1, 128]`, one row per original
  token, addressed by `cu_seqlens_kv` and `fragment_indices`.
- `cu_seqlens_q`, `cu_seqlens_kv`: contiguous CUDA int32 cumulative lengths in
  original token coordinates, including the final boundary.
- `cu_seqlens_ki` (optional): contiguous CUDA int32 physical center offsets with the same
  shape as `cu_seqlens_kv`. Its first value is zero; its last equals
  `ki.shape[0]`. For fragment `b`, the K prefix begins at
  `cu_seqlens_ki[fragment_indices[b]]` (or `[b]` without shared prefixes).
  That prefix must contain `ceil(logical_prefix_length / 4)` adjacent centers.
- `max_seqlen_q`, `max_seqlen_kv` remain original token lengths. KV length is
  at most 1M. `sm_scale` is finite and positive.

`forward` returns `(topk_idx, topk_length, topk_lse, idx_lse)`. TopK IDs remain
indices of original 16-token blocks; compression does not reduce the number of
candidate blocks. The current local block is the last valid selection.

LSE uses original token-space normalization. In compact mode, a center's
exponential is weighted by its number of causally visible tokens (one to four);
in uncompressed mode, each visible token contributes once. `idx_lse` is per head;
`topk_lse = logsumexp(per_head_selected_lse) - log(16)` is broadcast across
index heads. With `ignore_local_block=True`, only selected LSE excludes the
current block. Indices, lengths, and full LSE stay unchanged; an empty selected
support has LSE `-inf`. Pair this value with nonlocal teacher LSE for KL.

`deterministic=True` fixes TopK ties and output order on the same device and
binary. It does not change score precision.

`topk_select` also accepts stored FP16 or FP32 scores independently of the
Indexer GEMM. FP16 selection ranks the stored FP16 values and prefers smaller
block IDs on ties. FP32 selection preserves FP32 comparisons; nondeterministic
mode may select any equally ranked IDs. Neither path modifies the score input.
Selection indices, lengths, and local-block placement follow the same contract
as `forward`.

## Calling the Indexer

```python
from msa_v2 import indexer

schedule = indexer.prepare_indexer_schedule(
    cu_q,
    cu_kv,
    total_q=qi.shape[0],
    cu_seqlens_ki=cu_ki,
    fragment_indices=fragments,
    use_fp16_score=True,
)
outputs = indexer.forward(
    qi,
    ki_centers,
    cu_seqlens_q=cu_q,
    cu_seqlens_kv=cu_kv,
    cu_seqlens_ki=cu_ki,
    max_seqlen_q=max_q,
    max_seqlen_kv=max_kv,
    sm_scale=128**-0.5,
    fragment_indices=fragments,
    schedule=schedule,
    use_fp16_score=True,
    ignore_local_block=True,
)
```

For uncompressed KI, pass `ki_tokens` and omit `cu_seqlens_ki` from both
`prepare_indexer_schedule` and `forward`. The interface does not compress or
expand KI automatically. A prepared schedule must match the input layout.

For two independent documents of lengths 17 and 67, compact lengths can be
5 and 17: `cu_kv=[0,17,84]`, `cu_ki=[0,5,22]`. For two fragments sharing one
prefix and ending at tokens 33 and 49: `cu_kv=[0,33,49]`,
`fragment_indices=[0,0]`, `cu_ki=[0,9,13]`. Both fragments read the same
center sequence, with their own causal visibility.

## Workspace and CUDA Graph

Compact forward stores intermediate scores and block LSE for each query's
visible logical KV blocks, with each row rounded up to 32 candidates. Each
candidate holds one score and one LSE merged over the 16 index heads. These
row offsets and all scheduling metadata are generated on the GPU. Preparation,
updates and forward do not copy tensor data between host and device.

`prepare_indexer_schedule(..., score_capacity=None)` and
`forward(..., score_capacity=None)` accept an optional nonnegative integer
capacity, measured in score elements across all queries (not bytes or heads).
By default, forward reserves
`total_q * align_up(ceil(max_seqlen_kv / 16), 32)` elements. The block-LSE
buffer reserves the same number of FP32 elements. The actual row layout
remains compact; unused capacity is not an output. The default can reserve
more memory than the previous exact-size allocation. A caller that knows a
tighter bound on the host can pass it without reading CUDA metadata back.
An explicit forward capacity must match a capacity already set on the schedule.
Repreparing a schedule retains its explicit capacity unless another is supplied.
Uncompressed forward retains its dense intermediate layout. Standalone TopK
accepts 2D scores. Explicit `score_capacity` requires `cu_seqlens_ki`.

Shape, dtype, device, stride and host parameter errors are reported immediately.
Invalid device metadata, insufficient compact KI storage, inconsistent length
bounds or insufficient score capacity cause an asynchronous CUDA device error,
reported by a subsequent CUDA operation or synchronization; they no longer
raise an immediate Python `ValueError`. A device error invalidates the CUDA
context, so restart the affected process. The library does not synchronize to
retrieve or format these errors.

Prepare the schedule and warm up outside CUDA Graph capture. Reuse a schedule
only while its metadata is unchanged; reprepare when lengths, fragment mapping,
or physical offsets change, even at the same addresses. When storage sizes
remain unchanged, preparation updates buffers in place. Order updates and
consumption on the same stream or with events. Plans and workspaces own their
CUDA storage; concurrent calls and Graphs need separate writable workspaces.
Do not resize or rebind storage used by a live Graph. Retain inputs, schedule
and workspace while a captured graph is in use. The first run after upgrading
rebuilds affected compiled kernels; warm up before serving or capturing.

## Validation

Run the API, boundary and Graph checks first, then smoke-test each KI layout:

```bash
python -m pytest tests/training/msa_v2/cute/test_indexer_schedule.py --msa-suite full
python -m pytest tests/training/msa_v2/cute/test_indexer.py --msa-suite full -k "not test_indexer_real_cases"
for ki_layout in token-ki compact-ki; do
    python -m pytest tests/training/msa_v2/cute/test_indexer.py --msa-suite smoke -k "test_indexer_real_cases and $ki_layout"
done
```

For the full real-varlen matrix, run each KI layout and score precision separately.
Each run covers all 1,500 workloads with both determinism settings:

```bash
for ki_layout in token-ki compact-ki; do
    for score_precision in fp32-score fp16-score; do
        python -m pytest tests/training/msa_v2/cute/test_indexer.py --msa-suite full -k "test_indexer_real_cases and $ki_layout and $score_precision"
    done
done
python -m pytest tests/training/msa_v2/cute/test_topk.py --msa-suite full
```
