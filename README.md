# MiniMax MSA

[Simplified Chinese](README.zh-CN.md)

MiniMax Sparse Attention (MSA) selects TopK blocks for each query and computes attention over those blocks.
This repository provides MSA v1 and M3.1 High-TPS. [Algorithm paper](https://github.com/MiniMax-AI/MSA/blob/d86bfc80135674a338550c348b32e1e6b0f27218/docs/MiniMaxSparseAttention.pdf).

[MSA v1](#msa-v1) · [M3.1 High-TPS](#m31-high-tps) · [Installation](#requirements-and-installation)

## MSA v1

Use `msa_v1` for training, `inference.msa_v1` for inference, and `inference.dequant` for quantized-format conversion.

### MSA v1 training operators

| Operator | Main inputs | Outputs | Supported scope |
| --- | --- | --- | --- |
| Sparse Attention | BF16 Q/K/V | BF16 O, FP32 LSE; BF16 dQ/dK/dV | Forward / Backward with variable-length sequences |
| Sparse Attention: FP8 forward | FP8 E4M3 Q/K/V | BF16 O, FP32 LSE | Forward only; no Backward for native FP8 Q/K/V |
| Sparse Attention: probability QAT | BF16 Q/K/V; `sparse_attn_p_mode="fp8"` | BF16 O, FP32 LSE; BF16 dQ/dK/dV | Forward / Backward with FP8 quantization-aware training of attention probabilities |
| Indexer (including TopK) | BF16 Q/K | INT32 TopK indices, FP32 selected LSE | Causal block selection for variable-length sequences |
| Tree Indexer (including TopK) | BF16 Q/K, precompiled mask plan | INT32 TopK indices, FP32 selected LSE | Batch-1 tree / custom visibility selection |
| Sparse KL Backward | BF16 teacher Q/K and indexer Q/K, FP32 LSE | BF16 indexer dQ/dK | Indexer gradients from the sparse KL objective |

LSE is returned according to interface options; the table does not imply that
every call returns LSE. Public training Attention uses head dimension=128,
64 Q heads, 4 KV heads, block size=128, and TopK=16.
See the [training interfaces](#msa-v1-training) for entry points.

### MSA v1 inference operators

| Operator | Supported input formats | Outputs | Use and constraints |
| --- | --- | --- | --- |
| Prefill Attention | BF16 Q/K/V; Q8KV8; Q8KV4 | BF16 O, optional FP32 LSE | Paged sparse causal attention with variable-length chunk prefill |
| Decode Attention | BF16 Q/K/V; Q8KV8; Q8KV4 | BF16 O by default; Q8KV4 optionally emits MXFP8 O | Paged sparse decode / MTP; BF16 and Q8KV8 require the optional FlashInfer dependency |
| Prefill Indexer (including TopK) | BF16 Q/K; FP8 E4M3 Q/K | INT32 logical page indices | BF16 and FP8 support 1/2/4 local index heads |
| Decode Indexer (including TopK) | BF16 Q/K; FP8 E4M3 Q/K; FP8 E4M3 Q + NVFP4 K | INT32 logical page indices | 1/2/4 local index heads and 1–16 queries per request |
| NVFP4 → FP8 conversion | Packed E2M1 data + E4M3 scales | FP8 E4M3 data | Dense conversion or conversion of only TopK-selected paged K/V |

See the [inference interfaces](#msa-v1-inference) for package paths and the
[inference documentation](inference/msa_v1/README.md) and its operator README
links for shape, scale, paging, and CUDA Graph contracts.

### Data types

- **BF16**: `torch.bfloat16`.
- **FP8 E4M3**: `torch.float8_e4m3fn`; Q8/K8/V8 denotes floating-point FP8, not INT8.
- **NVFP4**: packed E2M1 data with E4M3 group scales; both must be supplied according
  to the operator contract.
- **Q8KV8**: FP8 E4M3 Q/K/V. **Q8KV4**: FP8 E4M3 Q with NVFP4 K/V.
  Indexers read only Q/K, not V.
- The tables describe public input/output formats. Tensor Core accumulation uses
  FP32; FP16 intermediate-storage options do not imply public FP16 Q/K/V support.

All varlen interfaces use real length metadata. Valid TopK entries retain sparse,
unordered semantics, with the local block in the last valid position.

### MSA v1 training

```python
from msa_v1 import attention, indexer, indexer_tree, kl

topk_indices, indexer_lse = indexer.forward(...)
metadata = attention.prepare(...)
out, lse = attention.forward(..., metadata, return_softmax_lse=True)
dq, dk, dv = attention.backward(..., out, lse, metadata)
dqi, dki = kl.backward(..., indexer_lse, metadata)
```

Each layer must call `attention.prepare()` with its current `topk_indices`. The
returned `AttentionMetadata` is reused only by the corresponding Attention
forward, Attention backward, and KL backward. Run `prepare()` again after TopK
changes. If TopK changes between CUDA Graph replays, capture `prepare()` so each
replay rebuilds the metadata.

`attention.prepare(..., deterministic=False)` is the default: it retains the
original atomic reservation path for physical KL CSR rows and launches no extra
ordered fragment-offset kernel. Shared-K fragment order may vary; mathematical
semantics are unchanged.

For deterministic shared-K KL backward, opt in at **both** preparation and
backward. `attention.prepare(..., deterministic=True)` orders each physical KL
CSR row by ascending global Q index, including shared-K fragment groups; use its
metadata with `kl.backward(..., deterministic=True)`. With identical inputs and
execution environment, this pair provides bitwise-identical dQI and dKI across
fresh metadata rebuilds and CUDA Graph replays, not just reuse of one metadata
instance. No caller-side CSR canonicalization or Python sorting is needed.
`AttentionMetadata.deterministic` records the preparation mode. If shared-K
metadata (`fragment_indices is not None`) was prepared with the default False,
deterministic KL backward raises `ValueError` directing the caller to rebuild it
with `attention.prepare(..., deterministic=True)`. Nonfragment deterministic KL
backward does not require this preparation opt-in.

For example, using the current TopK, sequence/fragment metadata, and Attention LSE:

```python
metadata = attention.prepare(
    topk_indices, cu_seqlens_q, cu_seqlens_k,
    total_k=k.shape[0], total_rows=total_rows,
    max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
    fragment_indices=fragment_indices, deterministic=True,
)
out, lse = attention.forward(q, k, v, metadata, return_softmax_lse=True)
dqi, dki = kl.backward(
    q, k, lse, qi, ki, indexer_lse, metadata, deterministic=True,
)
```

Both modes support SM100/B200 and SM103/B300. Neither mode changes the indexer's
TopK order or its local-block-last contract.

MSA v1 Attention E4M3 probability paths, including `sparse_attn_p_mode="fp8"` QAT,
use `E4M3(P * 448)` with compensation in normalization and backward probability
reconstruction. LSE retains the natural-log semantics of the original logits, and
the logical softmax STE definition is unchanged. This contract does not guarantee
bitwise-identical final training and inference outputs.
QAT/FP8 paths and decode use hardware exp2; ordinary BF16 paths retain their existing
emulation settings. Scaling and compensation semantics are aligned; quantized P need not match bitwise across paths.

| Module | Public API |
| --- | --- |
| `msa_v1.indexer` | `prepare_indexer_schedule`, `forward` |
| `msa_v1.attention` | `prepare`, `forward`, `backward` |
| `msa_v1.indexer_tree` | `compile_plan`, `forward` |
| `msa_v1.kl` | `backward` |

See
[`training/msa_v1/indexer_tree/tree_indexer_usage.md`](training/msa_v1/indexer_tree/tree_indexer_usage.md)
for Tree Indexer usage.

### MSA v1 inference

Cache data must be contiguous along the last (dim) storage dimension. Q8KV4 scales
must be contiguous within each page. See the [cache layout requirements](inference/msa_v1/README.md#cache-views).

Decode indexers also expose `BatchDecodeIndexerPlan`: construct and bind it outside capture.
Its `update()` can run inside a Graph to refresh length metadata shared by layers in the same step.

MSA v1 inference operators use a common `plan()` / `run()` lifecycle.
`plan()` accepts request-level metadata, while `run()` accepts per-layer data.
Complete `plan()` and any required warmup before CUDA Graph capture, and use
preallocated outputs during capture.

| Operator | Package | Input format |
| --- | --- | --- |
| Decode Attention | [`inference.msa_v1.attention.decode.bf16`](inference/msa_v1/attention/decode/bf16/README.md) | BF16 Q/K/V; GQA=8/16 |
| Decode Attention | `inference.msa_v1.attention.decode.q8kv4` | E4M3 Q + NVFP4 K/V |
| Decode Attention | `inference.msa_v1.attention.decode.q8kv8` | E4M3 Q/K/V |
| Prefill Attention | `inference.msa_v1.attention.prefill.bf16` | BF16 Q/K/V |
| Prefill Attention | `inference.msa_v1.attention.prefill.q8kv4` | E4M3 Q + NVFP4 K/V |
| Prefill Attention | `inference.msa_v1.attention.prefill.q8kv8` | E4M3 Q/K/V |
| Decode Indexer | [`inference.msa_v1.indexer.decode.bf16`](inference/msa_v1/indexer/decode/bf16/README.md) | BF16 Q/K; H=1/2/4, Q=1–16 |
| Decode Indexer | `inference.msa_v1.indexer.decode.q8kv4` | E4M3 Q + NVFP4 K |
| Decode Indexer | `inference.msa_v1.indexer.decode.q8kv8` | E4M3 Q/K |
| Prefill Indexer | `inference.msa_v1.indexer.prefill.bf16` | BF16 Q/K |
| Prefill Indexer | `inference.msa_v1.indexer.prefill.q8kv8` | E4M3 Q/K |

Q8KV4 Decode Attention example:

```python
from inference.msa_v1.attention.decode.q8kv4 import (
    BatchDecodeWithPagedKVCacheWrapper,
)

wrapper = BatchDecodeWithPagedKVCacheWrapper()
wrapper.plan(
    topk_indices,
    page_table,
    seq_lens,
    q_len_per_req=q_len_per_req,
    num_q_heads=64,
    num_kv_heads=4,
)
out = wrapper.run(
    q,
    (packed_k_cache, packed_v_cache),
    kv_cache_sf=(k_scale, v_scale),
)
```

See each operator's README for its shape, dtype, TopK/page contract, and
optional arguments.

## M3.1 High-TPS

| Capability | Entry point | Supported scope |
| --- | --- | --- |
| Attention, MoE and decode layer | [high_tps](inference/high_tps/msa_v1/README.md) | Non-mega and single-kernel TP4 Attention for DP2×TP4 (1–32 requests per group), DP2×TP8 MoE and the eight-GPU decode layer (1–64 requests per call); deprecated TP4/TP8 paths kept for comparison; check each backend's Q and topology constraints |
| DSpark draft backbone | [mega_draft](inference/high_tps/msa_v1/mega_draft/README.md) | TP4, one request with 7 rows, embedding + 5 decoder layers + final norm; draft head excluded |

MSA v1 high_tps and draft target SM100/SM103; see each operator's documented runtime coverage.
Existing draft runtime validation covers SM103; SM100 is compile-checked only. SM107 is not supported.

## Requirements and installation

| GPU | Architecture | Status |
| --- | --- | --- |
| NVIDIA GB200/B200 | SM100 | Supported |
| NVIDIA GB300/B300 | SM103 | Supported |
| NVIDIA Rubin | SM107 | Selected MSA v1 inference paths; see [SM107 requirements](#sm107-rubin) |

The minimum CUDA Toolkit (`nvcc`) version is **13.4**. MSA v1 Q8KV4 decode attention on SM107 requires **13.5** or newer.

MSA v1 retains the following minimum CuTe DSL requirement:

```text
nvidia-cutlass-dsl[cu13]>=4.5.2
```

Install the project with:

```bash
python -m pip install "/path/to/minimax_msa-0.1.0rc1-py3-none-any.whl"
python -c 'from importlib.metadata import version; print(version("minimax-msa"))'
python -m pip check
```

`minimax-msa` includes both training and inference. Its distribution version is
independent of the `msa_v1` operator name. The first wheel is a release
candidate; these instructions do not imply it has been published on PyPI.
It does not replace the older `fmha_sm100` distribution or preserve that package's
import paths. Existing imports documented below remain unchanged.

The wheel contains runtime JIT sources, templates, and pinned CUTLASS headers.
Installation does not compile kernels; C++ JIT paths still require Linux, a
compatible CUDA Toolkit with `nvcc`, and a C++20 host compiler at first use.
The `py3-none-any` filename describes the packaged Python/source payload, not
support for arbitrary operating systems or GPUs. A driver-only runtime image is
insufficient for C++ JIT. The installation directory may be read-only; compilation
requires a writable cache directory. MSA v1 attention AOT paths require
`FMHA_SM100_ALLOW_JIT=1` to populate a cold cache; existing warmed AOT-only
operation remains available.

For an editable development install, initialize the pinned dependency first:

```bash
git submodule update --init third_party/cutlass
python -m pip install -e ".[test]"
```

Rebuild AOT artifacts after upgrading DSL; do not reuse compiled
caches across DSL or CUDA backend versions. This project installs the cu13 backend
by default. Install and verify the loaded versions with:

```bash
python -m pip install "nvidia-cutlass-dsl[cu13]==4.8.1"
python -c 'import cutlass; print(cutlass.__version__, cutlass.CUDA_VERSION)'
```

Q8KV4 C++ operators use the standard `CUDA_HOME`, `CUTLASS_ROOT`, and
`TORCH_EXTENSIONS_DIR` configuration. Runtime JIT selects the architecture of the input tensor's device.
The Blackwell targets are `sm_100a` and `sm_103a`. MSA v1 Q8KV4 decode attention also supports
`sm_107a` with GQA=16 and CUDA Toolkit 13.5 or newer. For tensor-less offline builds, set
`MM_SPARSE_TARGET_ARCH` to `100a` or `103a`, or to `107a` for Q8KV4 decode attention,
Q8KV4 decode indexing, and NVFP4-to-FP8 conversion.
When unset, the build targets the visible GPU, defaulting to `103a` if none is visible.
The build sets `TORCH_CUDA_ARCH_LIST` internally.
Q8KV4 Decode Attention and Decode Indexer probe the selected toolchain for QMUL4 support and select QMUL4 or the exact FP16 fallback accordingly.

BF16 and Q8KV8 sparse decode are provided through an optional external FlashInfer
TRTLLM-GEN backend. This repository does not include FlashInfer source code or
cubins. Install `flashinfer-python==0.6.17` with `python -m pip install -e '.[flashinfer]'`.
Q8KV4 decode uses native CUTLASS C++. All three decode attention formats support GQA=8/16 and BF16
output on B200/B300, selecting the implementation by the actual `Hq/Hkv`.
Q8KV4 decode also retains SM107 GQA=16 support, requiring CUDA Toolkit 13.5 or newer.

### SM107 (Rubin)

SM107 support is limited to these MSA v1 inference paths, selected from the input tensor device:

- BF16/Q8KV8 prefill attention and Q8KV8 prefill indexing.
- Q8KV4 decode attention with GQA=16.
- BF16/Q8KV8/Q8KV4 decode indexing, shared decode plans, and BF16/E4M3 decode block scores.
- Dense and selected-page [NVFP4-to-FP8 conversion](inference/dequant/nvfp4_to_fp8/README.md).

For the complete SM107 decode path, use CUDA Toolkit **13.5 or newer** (including `nvcc`),
an R615 or newer compatible NVIDIA driver, and `nvidia-cutlass-dsl[cu13]>=4.8.0` (4.8.1 recommended).
The general 4.5.2 DSL minimum above applies to the existing SM100/SM103 paths, not SM107.
Use a CUDA-enabled PyTorch build that supports execution on SM107 and accepts `10.7a` in
`TORCH_CUDA_ARCH_LIST` for C++ JIT (upstream PyTorch **2.14 or newer**, or a vendor build
with equivalent support). The version-independent `torch` package requirement alone does not
guarantee SM107 support. Standalone NVFP4 conversion and Q8KV4 decode indexing retain the
CUDA Toolkit 13.4 minimum; validation of these SM107 paths used 13.5.

On SM107, NVFP4-to-FP8 conversion and the Q8KV4 decode indexer use the FP16 dequantization
fallback, with saturation and rounding to E4M3 before consumption. Rebuild compiled artifacts
and warm up the required configurations before CUDA Graph capture after changing toolchains.

SM107 support does not extend to BF16 prefill indexing, Q8KV4 prefill attention,
Q8KV4 decode attention with GQA=8, or the pinned FlashInfer BF16/Q8KV8 sparse decode backend.
It does not imply SM107 support for training or High-TPS operators. See each operator README
for its remaining shape, layout, and lifecycle constraints.

### Module-name migration

The aliases listed in [module-renames.json](release/module-renames.json) remain available throughout
`0.1.x`. For changes to the MSA v1 mega MoE kernel names, see the
[mega MoE README](inference/high_tps/msa_v1/mega_moe/README.md).
The CSR builder now lives in `k2q_csr_builder.py`; imports of `SparseK2qCsrBuilderSm100`
from `prepare_k2q_csr` remain available throughout `0.1.x` and return the same class.

Renames change the source fingerprint used by AOT caches. Expect first-use recompilation after
upgrading and warm the required model paths before serving traffic. Use a writable cache and do
not force reuse of artifacts from an older source fingerprint. Roll back by installing the previous
validated wheel with its matching dependency environment.

## Correctness tests

Run from the repository root. Set `FMHA_SM100_ALLOW_JIT=1` to enable initial compilation; compilation is excluded from kernel execution timing.

MSA v1 and package checks:

```bash
export FMHA_SM100_ALLOW_JIT=1
python -m pytest tests/test_package_layout.py tests/test_training_workloads.py -q
python -m pytest tests/training/msa_v1/cute -q -s --msa-v1-suite=smoke
python -m pytest tests/training/msa_v1/cute -q -s --msa-v1-suite=full
python -m pytest tests/inference/msa_v1 -q -s --msa-inference-suite=smoke
python -m pytest tests/inference/msa_v1 -q -s --msa-inference-suite=full
```

Run the shared dequantization tests and Blackwell compilation checks separately.

```bash
python -m pytest tests/inference/dequant -q
python -m pytest tests/inference/test_blackwell_compile.py -q
```

## Benchmark

### Datasets and workloads

| Scenario | Data source | Benchmark scope |
| --- | --- | --- |
| Training | [Training workloads](datas/training/README.md) | Selected with the training benchmark's `--case-suite` |
| Inference Prefill | [Inference workloads](datas/inference/README.md): 10,562 sanitized unique shapes | `--suite full` runs a fixed 128-case selection; representative weights sum to 14,805 |
| Inference Decode / MTP | [Fixed workload configuration](benchmarks/inference/msa_v1/decode/cases.py) | `--suite full` runs 28 cases: 4 batch sizes × 7 nominal sequence lengths |

The Prefill manifest stores query/prefix/KV lengths and call weights. Attention
and Indexer share these shapes; tensor values and non-contiguous physical page
tables are generated reproducibly at runtime. Decode uses batch=8/32/64/128 and
nominal sequence lengths of 1,000/4,000/5,000/10,000/50,000/100,000/200,000, with
8 queries per request (1 main token + 7 draft tokens). Using base seed 1701,
actual sequence lengths vary within each batch around the nominal length while
preserving that exact mean. Decode is a fixed synthetic workload suite.
These data contain no tensor payloads or raw business data.

Indexers accept Q=1–16 through `--query-length` and H=1/2/4 through `--num-index-heads`.
The separate `--suite low-latency` covers batch=1/2/4 × KV length=1,000/4,000/8,000/32,000
and reports latency for these 12 cases independently.

### Examples

Run from the repository root and enable initial JIT compilation as described
in the preceding section. Training smoke benchmark:

```bash
python benchmarks/training/msa_v1/benchmark.py --kernel indexer --case-suite smoke
```

Inference Prefill Indexer: smoke and complete 128-case benchmark:

```bash
python -m benchmarks.inference.msa_v1.indexer.prefill.bf16.benchmark \
  --suite smoke --out agent/agent_benchmark/prefill_bf16_smoke.json
python -m benchmarks.inference.msa_v1.indexer.prefill.bf16.benchmark \
  --suite full --out agent/agent_benchmark/prefill_bf16_full.json
```

Inference Decode Indexer: complete 28-case benchmark:

```bash
python -m benchmarks.inference.msa_v1.indexer.decode.q8kv8.benchmark \
  --suite full --graph-calls 120 --warmup 5 --replays 20 \
  --out agent/agent_benchmark/decode_q8kv8_full.json
```

These are executable Indexer examples. Attention benchmarks are under
[`benchmarks/inference/msa_v1/attention/`](benchmarks/inference/msa_v1/attention/);
select the entry point for the decode/prefill phase and dtype. See the
[training benchmark documentation](benchmarks/training/msa_v1/README.md)
for full training usage.

### Timing protocol

Input construction, compilation, planning, and warmup are excluded from benchmark
metrics. Inference measures the complete public `run()` E2E path inside CUDA
Graph; Indexer timing includes score computation and TopK. Prefill rotates
disjoint tensor sets with a reuse distance greater than twice L2 capacity.
Decode defaults to 120 calls per Graph and rotates inputs for cold-cache timing.
Defaults are 5 warmup replays and 20 timed replays, reporting median latency per
call and CV. Prefill calls per Graph depend on tensor slots and are not fixed
at 120.

Use `smoke` for quick checks and unfiltered `full` to compare results across the
complete suite. The inference Indexer entry points above accept
`--baseline <baseline.json>` to compare E2E performance on the same workload.
The examples save results to the Git-ignored `agent/` directory; `--out` selects the output path.

## Acknowledgement

We thank the [FlashAttention](https://github.com/Dao-AILab/flash-attention/tree/145b1010051dbfd4bdc41a0ae55d495b08d7a458) and [CUTLASS](https://github.com/NVIDIA/cutlass/tree/dc45f979ae336a235da1676b311f35efeb30149a) teams for their open-source work on which MSA builds.

## Third-party licenses

This repository uses the [MIT license](LICENSE). Third-party attribution and license notices are documented in [NOTICE](NOTICE); original source copyright/license headers are preserved.
The CUTLASS submodule is at `third_party/cutlass` (BSD-3-Clause).
Shared CuTe training and inference components are adapted from FlashAttention; its full BSD-3-Clause license is reproduced in [NOTICE](NOTICE).
FlashInfer-derived C++ sources retain their Apache-2.0 notices; other inherited upstream attributions remain in NOTICE. Python runtime dependencies retain their distributed licenses.
