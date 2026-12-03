# MSA v2 Attention Correctness and Performance Validation

[简体中文](README.zh-CN.md)

`run_validation.py` is the common entry point for Q8KV8/Q8KV4 correctness and
performance, with smoke/full selections. It checks MSA v2 decode and prefill
against an independent FP32 reference and measures both paths. Each invocation
selects one precision.

## Cases and modes

Q8KV4/Q8KV8 correctness and performance use separate case selections:

| Purpose | smoke | full |
| --- | ---: | ---: |
| Prefill correctness | 32 | 512 |
| Prefill performance | 18 | 128 |
| Decode correctness | 96 | 256 |
| Decode performance | 2 | 18 |

Prefill directly uses the v1 correctness/benchmark manifests in `datas/inference`,
including original BS, Q, KV and request order. Decode reuses v1 BS, KV distributions
and case seeds. The full decode performance suite covers B=32/64/128 at nominal KV lengths of
4,000, 5,000, 10,000, 50,000, 100,000 and 200,000 tokens. Smoke uses B=128
at 100,000 and 200,000 tokens.
The single-GPU decode tests (`TP=1`) fix Q at 8, omitting the
v1 correctness cases with Q=1/2/4/16. Each smoke is a subset of its full selection. Page mapping,
local-block-last and quantization follow v2 contracts; inputs are not claimed
bitwise identical to v1. Input seeds derive from the CLI seed, canonical seed and
case ID, so adapting Q to 8 does not turn repeated shapes into identical inputs. The mixed 128-case, exhaustive and training-output parity
entry points have been removed.

- `--mode correctness|performance|both`, default `performance`.
- `--workload prefill|decode|all`, default `all`.
- `--suite smoke|full`, default `full`.
- `both` runs the separate correctness and performance lists. Smoke/all has 128
  correctness and 20 performance cases; full/all has 768 and 146 respectively.
- `--quick` only reduces timing samples, never case counts or correctness checks.
- `--limit N` takes the first N cases per purpose/workload group for debugging;
  this is not a complete suite.
- `--cases FILE` accepts a `bs/q/kv` JSON array and requires a single `--mode` and
  `--workload`, excluding `both/all`, so one custom list cannot stand for both suites.

## Environment and commands

Run from the repository root with exactly one SM100/SM103 GPU and CuTe DSL >=4.8.1 with the cu13 backend:

```bash
python tests/inference/msa_v2/attention/run_validation.py \
  --dtype q8kv8 --mode correctness --suite smoke \
  --cache-dir /path/to/cache --output /path/to/correctness.csv

python tests/inference/msa_v2/attention/run_validation.py \
  --dtype q8kv8 --mode performance --suite full --quick \
  --cache-dir /path/to/cache --output /path/to/performance.csv
```

Select `--workload prefill` or `decode` individually, or `--mode both` for both
purposes. `--dtype q8kv4|q8kv8` defaults to `q8kv4`. The first run JIT-compiles;
caches distinguish sources, devices and toolchains.

Build the base CUDA 13.4.3/PyTorch 2.10/cu130 environment with:

```bash
docker build -f tests/inference/msa_v2/attention/Dockerfile -t msa-attention-bench:cu134 .
```

CuTe DSL must be >=4.8.1; use one fixed version within each performance comparison.
Mount repository, writable cache and result directories, exposing only the
allocated GPU UUID.

Performance uses the synthetic sink/local distribution and ascending block IDs
for both input backends. Each request starts at its actual prefix length.
The current block is mandatory; blocks intersecting the first 16 and latest
128 tokens enter the preferred set with probability 0.9. At 65,536 visible
tokens adjacent queries target 40% overlap. Input generation is outside timing.

The default `--input-backend cuda` generates Q/KV on the GPU. Correctness
cases exercise unordered historical blocks. Both backends preserve variable
lengths, request order, scattered pages and the local block at the last valid
position. CPU and CUDA tensor payloads may differ for the same seed.

## Correctness

Every query, head and output element is compared. The independent reference reads
KV through the actual page table and uses FP32 QK, softmax and PV with TF32 disabled.
FP4 is dequantized as E2M1 times E4M3 scale and rounded to the interface's E4M3 input.
The oracle never calls a tested kernel or additionally quantizes probabilities or
outputs. This differs from v1 references that simulate FP8 probabilities and BF16
intermediates; the aligned parts are counts, tiers and these tolerances.

| Comparison | atol | rtol | Additional checks |
| --- | ---: | ---: | --- |
| Q8KV8 prefill output | 0.03 | 0.1 | All finite |
| Q8KV4 prefill output | 0.03 | 0.03 | All finite |
| Decode output | 0.05 | 0.05 | All finite, overall cosine ≥ 0.999 |
| Q8KV8 prefill LSE | 0.003 | 0.003 | All valid rows finite |

Each path is compared to this reference with the tolerances above; RMSE, maximum
absolute error and cosine are saved. Q8KV8 prefill's
default path is checked first, then its public LSE-returning API separately: requesting
LSE changes dispatch and cannot alone validate the default path. APIs without public
LSE expose only output checks; internal auxiliary validation is not claimed.

Full clones the first output before two eager repeats and one CUDA Graph replay,
poisoning outputs before each repeat and requiring complete bitwise equality to the
snapshot. The LSE API is repeated separately. Correctness generates no latency.
Numerical failures are saved while remaining cases continue, ending with nonzero
status; compile/runtime errors stop immediately. Targeted API/lifetime regressions
remain in `test_prefill_api_lifetime.py`.

## Synchronization checks

The Q8KV8 decode and prefill regressions cover warp-role rendezvous, split/head-group
variants, empty rows and CUDA Graph replay. Run them under Compute Sanitizer
in addition to numerical correctness; ordinary output comparisons do not
validate barrier participation:

```bash
compute-sanitizer --tool synccheck --error-exitcode 99 \
  python -m pytest -q \
    tests/inference/msa_v2/attention/q8kv8/gqa128/test_decode_cuda_graph.py \
    tests/inference/msa_v2/attention/q8kv8/gqa128/test_paged_prefill.py
```

Validate both supported CuTe DSL versions and SM100/SM103 when changing
synchronization. A report on the baseline does not count as a passing check.

## Performance

Performance cases do not evaluate references. Defaults are 5 warmups, 20 timed
Graph replays and 10 full public calls per replay; `--quick` selects 2/4/5. Explicit
`--warmup`, `--replays` and `--calls-per-replay` take precedence. Input preparation,
plan, compilation and capture are excluded.

Report median per-call latency. CV>3% is `UNSTABLE` in CSV; JSON retains the
raw measurements. Unstable results are excluded from Best, and the run
returns exit code 4.
Path 1=decode and Path 2=prefill; unsupported decode Q is explicit, without substituting
another path. `Our Best TF` is the highest stable measured throughput of the two paths,
which may differ from automatic dispatch. Useful FLOPs are
`2×128×(256+192)×number of valid causal KV tokens`.

## Results and exit codes

Each CSV row contains Test, Workload, Case ID, BS/Q/KV, correctness status/errors,
and path latencies/throughputs. Varlen arrays retain complete request order.
Timing columns are blank for correctness; error columns are blank for performance.
Unsupported/error paths are labeled rather than assigned fabricated zero values.

The sibling `.details.json` saves environment/source hashes, groups/seeds, per-path
numerical/repeat results, raw timing samples, CV, stage wall times and errors.
`.status.json` updates lightweight progress about once per minute; `.log` contains
compile/run logs. Full results are written at completion or a catchable failure.

Exit codes: 0 complete; 1 input/compile/runtime error; 2 missing required workload
path; 3 correctness failure; 4 unstable timing;
124 single GPU execution exceeding 30 seconds.
Compilation is excluded from execution timeout. Performance completion alone is
not precision acceptance. Output defaults to start, minute progress and final summary.

CPU and GPU input contract tests:

```bash
python -m pytest -q tests/inference/test_attention_benchmark_cli.py \
  tests/inference/test_msa_v2_correctness_cli.py tests/inference/test_msa_v2_input_cases.py
python -m pytest -q tests/inference/test_attention_gpu_inputs.py
```
