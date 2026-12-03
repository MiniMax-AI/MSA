# Indexer correctness and performance tests

[简体中文](README.zh-CN.md)

## Compact index cache correctness

Q4KV4 and Q8KV4 use 16 index query heads of 128 channels each and one shared
index key head. They consume four centers per logical 16-token block (32 rows per
logical 128-token page), use Zero LSE and do not accept `alpha`/`beta`. Public-call
tests of the bs=1 Q8KV4 runner and the TopK stage:

```bash
python -m pytest -q tests/inference/msa_v2/indexer/q8kv4/test_indexer.py
python -m pytest -q tests/inference/msa_v2/indexer/test_runner_lifecycle_cuda.py
python -m pytest -q tests/inference/msa_v2/indexer/test_topk.py
```

Run all three for the compact correctness/lifecycle suite on an isolated
SM100/SM103 device (`TP=1`).
Q8 checks every score and selection for Gaussian/clustered inputs. It also
runs with `use_fp16_score=True` and requires the FP32 scores rounded once.
Lifecycle tests run the Q8KV4 runner and check capacity reuse, ownership and
the PDL input wait. The TopK selection test checks exact
selection on synthetic score surfaces for every bitmap tier up to 65536 blocks
(1M KV tokens), flat row tables and multi-request launches, 1 to 64K rows, rows
with fewer than 128 visible blocks, score-row strides above the selector's tier,
odd query lengths, heavy ties and NaN in
slots that never compete; it also runs the Q8KV4 runner on odd `q_len` and
short rows. Auxiliary score checks do not make workspace buffers a public API. Use the same DSL version for comparisons, and
report which architecture/version actually ran.

The Q4KV4 batch indexer tests in `q4kv4/test_indexer_paged.py` also cover the
32768-block TopK tier up to KV 524288. FP32 and FP16 score storage are compared
with the FP32 oracle on the complete score surface (TF32 disabled,
`atol=rtol=1e-4`, plus half an FP16 ulp for FP16 storage); FP16 storage must equal
the FP32 scores rounded once and the selection must be exact on the stored scores.
The batch wrapper with FP16 scores also runs a decode, verify and prefill batch at
this tier.
`q8kv4/test_indexer_paged.py` runs the same tier for Q8KV4 (FP32 and FP16
storage against the FP32 oracle). For both formats a warm batch wrapper run must
allocate nothing, make no host synchronization and return the same plan-owned
buffers.
