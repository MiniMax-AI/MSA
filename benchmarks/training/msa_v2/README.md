# MSA v2 training benchmark

[Simplified Chinese](README.zh-CN.md)

This benchmark covers Attention FWD, Attention BWD, Indexer, Indexer TopK
select, and KL backward. By default it uses the real
`192K / CP16 / 12 chunks per rank` workload. The smoke suite runs one case per
CP rank, while the 32 full-suite shape strata use weights that represent 1,500
real calls.

Attention FWD/BWD use the synthetic sink/local workload. Each query selects up
to 128 blocks of 16 tokens. The current block is mandatory. Blocks intersecting
the first 16 or latest 128 visible tokens enter the preferred set with probability
0.9. A slowly rotating pool of historical blocks and a length-dependent overlap
target correlate successive queries (40% overlap at 65,536 visible tokens).
Selected IDs are ascending, with the local block last. The sampler advances
through skipped CP rows and resets at document boundaries. KL inputs still
sample distinct history blocks independently per query.

## Usage

```bash
python benchmarks/training/msa_v2/benchmark.py --kernel attention-fwd --output attention-fwd.json
python benchmarks/training/msa_v2/benchmark.py --kernel attention-fwd --case-suite full --return-lse
python benchmarks/training/msa_v2/benchmark.py --kernel attention-fwd --case-suite full --return-lse --ignore-local-block
python benchmarks/training/msa_v2/benchmark.py --kernel attention-bwd
python benchmarks/training/msa_v2/benchmark.py --kernel indexer
python benchmarks/training/msa_v2/benchmark.py --kernel topk-select --use-fp16-score
python benchmarks/training/msa_v2/benchmark.py --kernel kl
```

The default is `--case-suite smoke`. Use `--case-suite full` for the formal
32-case selection, `--benchmark-case-id` for one fixed case, or
`--case-suite all` for every rank-local case. `indexer` and `topk-select`
accept `--use-fp16-score` to enable the FP16 score option. The measured
`topk-select` scope excludes K1, schedule preprocessing, and workspace
allocation. Legacy synthetic workloads are available only through explicit
arguments, for example:

```bash
python benchmarks/training/msa_v2/benchmark.py \
  --kernel attention-fwd \
  --synthetic-scenario 128k_cp16
```

For `attention-fwd`, `--return-lse` includes the full LSE output; adding
`--ignore-local-block` measures the additional nonlocal LSE on the same workload.
`runtime_ms_weighted_mean` reports latency weighted by the real call distribution.

## Timing and FLOPs

Input construction, JIT compilation, metadata allocation, and planning are
excluded from hot-path CUDA Event timing. Results also retain preprocess and
cold-E2E metrics and use `representative_weight` for the production-weighted
aggregate.

```text
FWD FLOPs = 2 * (Dqk + Dv) * Hq * sparse_elements
BWD FLOPs = 2 * (3 * Dqk + 2 * Dv) * Hq * sparse_elements
Indexer FLOPs = 2 * Di * Hi * causal_elements
KL FLOPs = 2 * (Dqk * Hq + 3 * Di * Hi) * sparse_elements
```

MSA v2 uses `Dqk=256`, `Dv=192`, `Di=128`, `Hq=128`, `Hi=16`,
`block_size=16`, and `topK=128`.

By default the benchmark prints the summary to stdout. Pass `--output FILE` to save
the summary and per-case results together in a JSON file.
