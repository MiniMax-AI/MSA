# MSA v2 Tree Indexer

[简体中文](README.zh-CN.md)

## Features and supported configurations

Batch-one tree/Func indexer forward and integration with `msa_v2.attention` and
`msa_v2.kl.backward`. Requires the CUDA 13
backend, `nvidia-cutlass-dsl[cu13]>=4.8.1`, and an SM100/B200 or SM103/B300 GPU.

All inputs are contiguous CUDA tensors on the same device with 16-byte aligned addresses:

| Input | dtype | shape |
|---|---|---|
| qi | BF16 | [Q,16,128] |
| ki | BF16 | [ceil(K/4),1,128] by default, [K,1,128] with `compressed_ki=False` |
| arbitrary_func | int32 | [1,1,n_func,func_q_len] |
| local_block_positions (optional) | int32 | [Q] |
| block_bases (optional) | int32 | [Q] |

`1 <= Q <= K <= 1048576`; block size is 16 and TopK is 128.
Accumulation, normalization, and LSE arithmetic use FP32.

## Func and index contracts

`n_func` is positive and odd; `func_q_len >= Q+256`. Visibility for each query is:

```text
[0,F0(q)) U [F1(q),F2(q)) U [F3(q),F4(q)) U ...
```

Endpoints lie in [0,K], interval begin must not exceed end, and nonempty intervals
are ordered by begin. Overlap is counted once. Empty intervals may use [K,K).
Nonempty interval starts are 16-token aligned, as are ends except for the current
query's local causal endpoint. Every row includes its local token and no later token.

The default local token is `K-Q+q`; `local_block_positions` overrides its position
in flat K. TopK reserves the first `init_blocks` and last `local_blocks` visible
blocks (sibling gaps skipped), then fills remaining slots by score. The last valid
TopK slot is always the local block; other valid blocks are fully visible.
`block_bases[q]` is subtracted from valid output block IDs; padding -1 is
preserved. Callers must ensure rebased IDs are nonnegative and match downstream
KV and metadata coordinates.

Scoring follows v2 maximum scaled-QK:

```text
score[q,b] = max_h(max_visible_k_in_b(qi[q,h] dot token_key[k] * sm_scale))
score_log2[q,b] = score[q,b] * log2(e)
```

### Compact KI

`compile_plan()` uses compact KI by default (`compressed_ki=True`). The tensor `ki` holds
one center per four tokens, `[ceil(K/4),1,128]`, and center `c` stands for tokens
`[4c, 4c+4)` from the start of the sequence (the last center may cover fewer
tokens). Func, local positions, block ids and all outputs stay in token
coordinates and are unchanged. Each visible token sees its center's key, so the
result equals passing the centers copied back to token length: a block's score is
the maximum over its visible centers, and the LSEs weight each center by its
visible tokens (1-4 at the local causal endpoint, 4 elsewhere, since interval
endpoints are 16-token aligned). The index GEMM then reads a quarter of the keys.
With compact KI, `token_key[k] = ki[k // 4]`. Existing callers that supply one
key per token must pass `compressed_ki=False` to `compile_plan`; then
`token_key[k] = ki[k]`. Pass the matching KI layout to `forward`.

## Public API

```python
from msa_v2 import indexer_tree

plan = indexer_tree.compile_plan(func, q_len, kv_len)
workspace = indexer_tree.allocate_workspace(plan, use_fp16_score=False)
indices, lengths, selected_lse, index_lse = indexer_tree.forward(
    qi,
    compact_ki,
    plan,
    workspace=workspace,
    sm_scale=128**-0.5,
    deterministic=True,
    use_fp16_score=False,
    init_blocks=0,
    local_blocks=1,
    ignore_local_block=False,
)
```

`compile_plan` is an explicit offline operation: it validates and builds the plan
on the GPU, reads a validation summary back to the host, and synchronously raises
on invalid input. The first call includes JIT compilation. Call it before training
steps and CUDA Graph capture. Reuse the plan while topology is unchanged; changing Func or local
positions requires a new plan. Do not mutate tensors inside the plan.

`allocate_workspace` is optional; forward allocates storage when workspace is
omitted. Concurrent streams, requests, and CUDA Graphs need separate workspaces.
Per-block score and LSE intermediates are packed row by row over each query's
visible blocks (each row rounded up to 32 blocks) and addressed via
`plan.score_row_offsets`, so workspace capacity scales with the sum of per-query
visible blocks rather than `Q * K` or `Q * max_visible_blocks`. Each block stores
one score and one LSE merged over the 16 index heads (8 bytes per visible block
with FP32 scores, 6 bytes with FP16 scores).
A plan may be shared read-only. Outputs belong to the workspace and are
overwritten by its next invocation.

The four outputs are int32 [1,Q,128] indices, int32 [1,Q] lengths, FP32 [Q,16]
selected LSE, and FP32 [Q,16] full-visible index LSE. All LSE values use natural
logarithms. Rows with fewer than 128 blocks use -1 padding.
`use_fp16_score=True` stores the log2 ranking scores above in FP16 without changing other
arithmetic precision. `deterministic=True` makes repeated execution reproducible
on the same device and software environment.
`init_blocks >= 0`, `local_blocks >= 1`, and their sum must not exceed 128.

The selected LSE computes `log(sum_h Z_h / 16)` and broadcasts it to every
index head. The full-visible index LSE retains its per-head values. Index Q/K
gradients are computed by KL backward. `ignore_local_block=True` excludes the
current 16-token block from the selected LSE only; an empty remainder yields
`-inf`.

## Attention and KL

Pass indices/lengths to existing `msa_v2.attention.forward/backward`, and pass
attention LSE and selected LSE to `msa_v2.kl.backward`. Supply real downstream
`cu_seqlens_q/cu_seqlens_kv` and optional `fragment_indices`. These metadata
must match the indexer's local positions and rebasing. For default batch-one
suffix inputs, use `cu_q=[0,Q]` and `cu_kv=[0,K]`. Aligned node boundaries mean
non-local blocks require no additional tree mask.

For compress-then-copy keys, set `ignore_local_block=True` on indexer, attention,
and KL. Attention with `return_lse=True` then returns `(out, lse, nonlocal_lse)`;
pass `nonlocal_lse` to KL and the full `lse` to attention backward.

## Input validation and errors

Invalid Func, shape, dtype, or device raises an error. Ensure inputs satisfy the
contracts above before calling the API; `compile_plan` cannot run during CUDA
Graph capture.
