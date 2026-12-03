# Inference workloads

[Simplified Chinese](README.zh-CN.md)

This directory stores normalized prefill workloads derived from local
inference shape dumps. It is the shared data source for MSA v1/v2 Attention
and Indexer tests and benchmarks and does not contain tensor payloads. It also
holds the synthetic MSA v2 indexer TopK cases described below.

## Data semantics

Only records with `batch_type == "prefill"` are processed. The original
`kv_lens` represents the cached prefix before the current prefill call:

```text
final_kv_lens[i] = prefix_lens[i] + query_lens[i]
query_position    = prefix_lens[i] + q_idx
local_page        = floor(query_position / 128)
```

The 10,937 original prefill records normalize to 10,562 unique shapes with a
total call weight of 14,805. Original dumps are excluded by `.gitignore`; the
committed manifests do not store DP ranks, source file names, or source file
hashes.

## Files and schema

- `prefill_cases_v1/part-*.jsonl`: unique shapes, call weights, and shape
  metrics, deterministically split into 4,096-line shards. Files are loaded in
  file-name order as one logical manifest, and each shard is smaller than
  5 MiB.
- `prefill_cases_v1.meta.json`: schema, shard list and checksums,
  normalization rules, and aggregate counts.
- `prefill_test_cases_v1.json`: the `static_all`, `smoke`, `full`,
  `msa_v1_smoke`, `msa_v1_full`, `gemm_topk_e2e`, `cuda_graph`, and
  `exhaustive` test tiers.
- `prefill_benchmark_cases_v1.json`: fixed 128-case benchmark selection whose
  representative weights sum to 14,805.

Each manifest case contains:

```text
schema_version
case_id
batch_size
query_lens
prefix_lens
final_kv_lens
count
metrics
```

`case_id` is a SHA256 prefix of the normalized shape JSON and is independent
of input file order. `metrics` stores workspace, FLOPs, and shape-related audit
metrics.

## Test tiers

`prefill_test_cases_v1.json` defines these shared tiers:

- `static_all`: schema, lengths, FLOPs, uniqueness, and selection-reference
  checks for all 10,562 cases.
- `msa_v1_smoke`: 32 deterministic real cases for MSA v1 quick correctness checks.
- `msa_v1_full`: 512 real cases for full-output MSA v1 correctness checks.
- `smoke`: the existing 96 deterministic real cases used by MSA v2 and other
  existing paths.
- `full`: the existing 1,024 real cases used by MSA v2 and other existing
  paths.
- `gemm_topk_e2e`: 1,024 end-to-end Indexer cases.
- `cuda_graph`: 16 cases covering different batches, workspace sizes, and
  workload imbalance.
- `exhaustive`: GPU execution over all 10,562 cases.

Tests derive reproducible inputs and randomized, non-contiguous physical page
tables from `case_id`; data files do not store tensor payloads.

## Benchmark selection

The MSA v1 `full` benchmark contains 128 representative, hot, batch anchor, and
stress cases. Weighted statistics use its production-representative cases with
`representative_weight`, whose weights sum to 14,805. The complete dataset contains
10,562 shapes for broader coverage checks. Statistics are computed as follows:

```text
weighted_mean_latency =
    sum(representative_weight[i] * latency[i])
    / sum(representative_weight[i])

aggregate_useful_TFLOPS =
    sum(representative_weight[i] * useful_flops[i])
    / sum(representative_weight[i] * latency_seconds[i])
    / 1e12
```

Cases with `useful_flops == 0` report latency without an individual TFLOPS
value.

## FLOPs convention

For query row `q_idx` in sequence `i`, the workload counts complete historical
pages before the forced tail:

```text
historical_pages(i, q_idx) = floor((prefix_lens[i] + q_idx) / 128)

useful_flops =
    2 * 128 * 128
    * sum_i sum_q_idx historical_pages(i, q_idx)
```

The first 128 is the page token count and the second is the head dimension.
TopK is not included in the TFLOPS count.

## Generation and validation

```bash
python3 datas/inference/generate_cases.py
python3 datas/inference/generate_cases.py --check
```

Tests and benchmarks read data through `datas.inference.cases`.

This prefill benchmark measures the complete public `run()` E2E path under CUDA
Graph replay, excluding `plan()`. Component timings do not replace E2E.
Prefill uses disjoint multi-tensor rotation with a reuse
distance greater than twice L2, 5 warmups, 20 replays, and a per-case
`CV <= 3%` requirement.

```bash
python3 -m benchmarks.inference.msa_v1.indexer.prefill.q8kv8.benchmark \
  --suite full --num-index-heads 1 --out /path/to/baseline.json

python3 -m benchmarks.inference.msa_v1.indexer.prefill.q8kv8.benchmark \
  --suite full --num-index-heads 4 --verify \
  --baseline /path/to/baseline.json --out /path/to/candidate.json
```

Use `smoke` for a quick check; `full` uses the complete 128-case benchmark selection.

## MSA v2 benchmark inputs

The attention validation entry point prepares inputs during the run:

```bash
python tests/inference/msa_v2/attention/run_validation.py \
  --dtype q8kv8 --output /path/to/attention.csv
```

Q8KV4/Q8KV8 attention has separate correctness/performance
smoke/full selections: prefill correctness 32/512 and performance 18/128; decode
correctness 96/256 and performance 2/18 (full batches 32, 64 and 128, nominal KV lengths from 4,000 to 200,000). Prefill keeps the original selection;
decode reuses BS/KV distributions with Q fixed to 8. `--mode` selects
`correctness|performance|both`, and `--workload` selects `prefill|decode|all`.
`--quick` only reduces timing samples. `--cases FILE` accepts an array
such as `{"bs": 2, "q": [8, 8], "kv": [8192, 8192]}` and requires one mode/workload.
Q/KV preserve request order, KV includes current Q, and `--limit N` takes N per group.
Q/KV tensors are generated on the GPU by default. Attention performance cases use
the sink/local sampler for TopK; correctness cases also exercise unordered historical blocks.
See the [attention benchmark guide](../../tests/inference/msa_v2/attention/README.md).

## MSA v2 random inputs (Python)

`msa_v2_inputs.py` provides `generate_inputs()` to generate **actual tensors**
on CPU on demand. Both precisions share Q, length
metadata and page mappings. Q8KV4 KV is quantized from the same Q8KV8 E4M3
cache. Inputs contain nontrivial random values; each 16-channel FP4 scale is
amax/6 rounded to E4M3, and FP4 encoding uses round-to-nearest-even.

```python
from datas.inference.msa_v2_inputs import generate_inputs

shape = {"bs": 2, "q": [7, 16], "kv": [4097, 8192]}

# Default: flat KV. Both precisions are returned together.
attention = generate_inputs(shape, seed=42)
q8kv4_attention = attention["q8kv4"]["tensors"]

# Paged KV with a page table.
paged = generate_inputs(shape, seed=42, layout="paged")
```

Each case contains `operator`, `precision`, `shape`, `seed`, `layout`,
`sm_scale` and `tensors`. All tensors are contiguous CPU tensors; callers
move them to the target device before execution. Clone tensors shared by
the two precisions before modifying them independently. This API constructs
inputs only: it does not run kernels, generate expected outputs or save
`.pt` files.

| Layout | Q | Q8KV8 KV | Q8KV4 KV | Q8KV4 scale |
| --- | --- | --- | --- | --- |
| Flat (default) | `q: [sum(Q),128,256]` | `kv: [sum(KV),1,256]` | `kv: [sum(KV),1,128]` | `kv_scale: [sum(KV),1,16]` |
| Paged | Same as above | `kv: [P,1,128,256]` | `kv: [P,1,128,128]` | `kv_scale: [P,1,128,16]` |

Q, Q8KV8 KV and scales use `torch.float8_e4m3fn`; Q8KV4 packed KV uses
`uint8`. Low nibbles encode even channels and high nibbles encode odd
channels. Attention V is the `[64:256]` slice of dequantized KV; no separate
V tensor is generated.

- Each case also contains int32 `topk_indices [1,sum(Q),128]`,
  `topk_length [1,sum(Q)]`, and `cu_seqlens_q/cu_seqlens_k [BS+1]`. Each row
  samples distinct unordered historical 16-token blocks and appends the
  current local block last. Its valid length is `min(128, local_block + 1)`;
  remaining slots are -1. Empty Q segments remain in cumulative lengths.
- `layout="paged"` adds `page_table` and int32 `seq_lens [BS]`.
- Int32 `page_table [BS,max_pages]` has randomized, scattered, disjoint active
  mappings. `P = sum(ceil(KV[i]/128)) + 1`; the extra page is reserved for
  inactive table suffixes. Tokens beyond a request's KV length in its final
  page still contain random data, so callers must respect length boundaries.

Request order and lengths are preserved. **Generating inputs does not imply
backend support**; callers must still check the public interface's supported domain.

Pass a case's recorded seed to `generate_inputs()` to reproduce it.
Results are byte-reproducible within the same code and PyTorch environment,
without changing global random state. Tensor generation needs PyTorch with E4M3
support, with no CUDA or CuTe compilation. CPU checks:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest \
  tests/inference/test_msa_v2_input_cases.py -q
```

Q8KV8 prefill indexer accepts `--num-index-heads` 1/2/4 and returns `[H, total_q, 16]`.
Useful FLOPs equal the single-head count above multiplied by H. Production-weighted
throughput is the weighted FLOPs sum divided by the weighted E2E time sum.
`--verify` independently checks every
head/query outside timing. Baseline and candidate must use the same device, DSL
version, timing protocol, and cold-cache slot count.

## Synthetic MSA v2 indexer TopK cases

The 26 cases in `msa_v2_topk_cases_v1.json` exercise MTP7 decode (8 query rows per
request) and extend/prefill with single and batched requests. Each case specifies a batch
size, query length, inclusive KV length range and seed. The loader draws one KV length
per request uniformly from that range. Fixed ranges exercise long contexts up to 512K
tokens. Each length includes the current query. Every row uses bottom-right causal
visibility and forces the first block and the last nine blocks.

The `full` suite runs all 26 cases and `smoke` selects nine. Scores and index Q/K
tensors use deterministic synthetic layer parameters. The multimodal scenario adds
synthetic spans to the score surface. Both benchmark JSON reports identify this
dataset as `synthetic-v1`.

```python
from datas.inference.msa_v2_topk_inputs import indexer_inputs, load_topk_cases, score_surface

case = load_topk_cases("smoke")[1]
# TopK stage input: FP32 [rows, kv_block_stride], -1e30 at forced blocks and slots >= V.
scores, visible_blocks = score_surface(case, layer=32, device="cuda")
# Q4KV4 batch indexer input: BF16 Q, paged NVFP4 K, split scale; one page table per case.
inputs = indexer_inputs(case, layer=32, device="cuda")
```

`max_kv_len` is the case's longest request rounded up to a 128-token page.
Generation is reproducible within the same code, PyTorch build and device type.

Two benchmarks use these cases; both time a CUDA Graph over every layer slot
with replicas that read at least 2x L2 per replay, 5 warmup and 20 timed
replays, and re-measure a case whose CV exceeds 3% at most 3 more times:

```bash
# Formal: public BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4").run() E2E per layer.
python3 -m benchmarks.inference.msa_v2.indexer.q4kv4.benchmark --suite full --verify --out q4kv4.json

# Diagnostic: the Q4KV4 forward's TopK stage alone, per layer.
python3 -m benchmarks.inference.msa_v2.indexer.topk.benchmark --suite full --verify --out topk.json
```

The E2E benchmark generates layers 0, 2, 8, 16, 32, 48 and 64 by default and
`--verify` checks each layer's full selection against the indexer oracle within
the score tolerance. The TopK benchmark generates all 68 layers (thinned to
`--bank-gib`) and `--verify` requires each layer's output to equal the exact
selection of its surface. CPU checks of the cases and generators:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest \
  tests/inference/test_msa_v2_topk_cases.py -q
```
