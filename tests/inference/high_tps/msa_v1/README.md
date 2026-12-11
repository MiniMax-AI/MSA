# Correctness checks

English | [简体中文](README.zh-CN.md)

Install dependencies and set PYTHONPATH as described in the root README. The test tree mirrors `inference/high_tps/msa_v1`; tests of the deprecated packages live under `deprecated/`.

| Package | Module entry | GPUs |
|---|---|---|
| `mega_attention` (also the context-parallel indexer mode of long requests, against a context without peer mappings) | `tests.inference.high_tps.msa_v1.mega_attention.test_mega_attention` | 4 |
| `mega_attention` (1..32 requests per call, the context-parallel indexer mode of long requests, the long variant beside the default modules) | `tests.inference.high_tps.msa_v1.mega_attention.test_batch` | 4 |
| `attention` (non-mega, 1..32 requests per call; also interleaved with `mega` on one context) | `tests.inference.high_tps.msa_v1.attention.test_batch` | 4 |
| `attention` (all backends) | `tests.inference.high_tps.msa_v1.attention.test_backends` | 4 |
| `mega_moe` (1..64 requests per call) | `tests.inference.high_tps.msa_v1.mega_moe.test_reference` | 8 |
| `mega_moe` (kernel selection, host only) | `pytest tests/inference/high_tps/msa_v1/mega_moe/test_dispatch.py` | 0 |
| `mega_moe` (locality-domain kernel and fallback) | `tests.inference.high_tps.msa_v1.mega_moe.test_locality` | 8 |
| `moe` (1 and 7..64 requests per call) | `tests.inference.high_tps.msa_v1.moe.test_reference` | 8 |
| `moe` (kernel selection, host only) | `pytest tests/inference/high_tps/msa_v1/moe/test_dispatch.py` | 0 |
| `mega_draft` | `tests.inference.high_tps.msa_v1.mega_draft.test_reference` | 4 |
| `mega_dense_mlp` (2..64 requests per call) | `tests.inference.high_tps.msa_v1.mega_dense_mlp.test_reference` | 8 |
| `mega_dense_mlp` (kernel selection, host only) | `pytest tests/inference/high_tps/msa_v1/mega_dense_mlp/test_dispatch.py` | 0 |
| `mega_draft_batch` (1..32 requests per call) | `tests.inference.high_tps.msa_v1.mega_draft_batch.test_reference` | 4 |
| `mega_draft_batch` (kernel selection, host only) | `pytest tests/inference/high_tps/msa_v1/mega_draft_batch/test_dispatch.py` | 0 |
| `decode_layer` (Attention DP2 x TP4 + MoE TP8 against an FP32 layer golden, 1..64 requests per call) | `tests.inference.high_tps.msa_v1.decode_layer.test_decode_layer` | 8 |

## Deprecated TP4 execution paths

The execution-path entries below run with torchrun on single-node TP4. Composed paths also require the optional dependencies in the TP4 MoE guide.

| Path | Module entry |
|---|---|
| `mega` | `tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_mega` |
| `whole-kernel` decode-layer entry | `tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_decode_layer_entry` |
| `attn_mega` | `tests.inference.high_tps.msa_v1.deprecated.attention_mega_v0.test_attn_mega` |
| `moe_mega` | `tests.inference.high_tps.msa_v1.deprecated.moe_tp4.test_moe_mega` |
| `moe_composed` | `tests.inference.high_tps.msa_v1.deprecated.moe_tp4.test_moe_composed` |
| `attn_mega_moe_mega` | `tests.inference.high_tps.msa_v1.deprecated.integration.test_attn_mega_moe_mega` |
| `attn_mega_moe_composed` | `tests.inference.high_tps.msa_v1.deprecated.integration.test_attn_mega_moe_composed` |

```bash
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.integration.test_attn_mega_moe_mega --q 8 --output out/tests/integration
```

Entries using the MoE `mega` backend (`moe_mega`, `attn_mega_moe_mega`) accept only Q=8; the other entries accept Q=1–8. Attention and the whole-layer MegaKernel execute 8 physical rows; Q identifies the last Q valid output rows. Integration measures both complete chains rather than substituting summed component latency.

## Coverage

Default zero-weight checks use an independent analytic oracle: MoE or whole-block output equals the residual; Attention output is the input Gemma-RMSNorm. Checks cover finite values, Graph node counts for 10 complete operations, repeated replay, and reverse-Q plan reuse. GPU execution exceeding 10 seconds fails; compilation is excluded.

`--nonzero` uses nonzero weights and saves per-rank `.pt` outputs for identical-input cross-version comparison; finite checks alone are not an independent correctness proof.

`deprecated/moe_tp4/test_reference.py` checks the Q8 `mega` MoE against an independent FP32 reference built from the msa_v1 quantization and rounding rules, over balanced and random routes with several active-expert counts. It also checks bitwise repeatability, Graph replay with changed inputs, alternating plans, zero scales and invalid usage.

```bash
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.moe_tp4.test_reference
```

`deprecated/moe_tp8/test_reference.py` applies the same checks to the eight-GPU Q8 MoE of the TP8 attention layout. `mega_moe/test_reference.py` checks the DP2 x TP8 mega MoE over 40 request layouts of 1..64 requests per call (all five kernels, unbalanced layouts and a group without requests) against an FP64-accumulation reference, where a missed row passes only with a single-decision certificate; it also requires bitwise equality with the TP8 layout for one request in either group. `mega_moe/test_locality.py` checks the locality-domain kernel `b17_64_ld` on placed weights (the same reference checks, bitwise equality with the default kernel on either weight placement, 2000 repeated calls at 32, 63 and 64 requests) and the fallback to the default kernel on unplaced weights. `moe/test_reference.py` checks the non-mega MoE over 27 layouts of 1 and 7..64 requests (all five kernels) with the same reference checks and requires bitwise equality with the mega MoE on the same weights and rows.

`decode_layer/test_decode_layer.py` checks the eight-GPU decode layer (non-mega and mega Attention) layer-wise against an FP32 golden on the same quantized weights and KV cache bytes: per half and per layout, the kernel's error must stay within 1.1x the error of a torch emulation of the documented rounding points and its distance from the emulation within 0.5x that error.

```bash
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.deprecated.moe_tp8.test_reference
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_moe.test_reference
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_moe.test_locality
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.moe.test_reference
```

Each rank writes JSON, tensor dumps, and Graph DOT. Failures return a nonzero exit code. These tests do not report formal latency.

Use `--disable-pdl` to verify the composed path without PDL.

## Cache and conversion checks

The cache dependency test requires no GPU. The QMUL4 conversion check requires
one supported GPU and compares all 65,536 four-lane codes across 127 finite
nonnegative scale rotations against an FP32 reference.

```bash
python -m pytest -q tests/inference/high_tps/msa_v1/deprecated/common/test_build_cache.py
python -m tests.inference.high_tps.msa_v1.deprecated.common.check_qmul
```

## Runtime KV and serving contracts

The runtime-KV test compares selected pages with an independent FP32 oracle,
checks the complete output with the existing FP8 storage tolerance, and replays
one Graph across short/long lengths up to 1M without recompilation. The stride
test compares contiguous and padded slab views, including cache-write canaries.

```bash
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.attention_mega_v0.test_runtime_kv
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_strided_cache --q 1 2 3 4 5 6 7 8
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.moe_tp4.test_weight_refresh --backend mega
```

Use `--backend composed` for the weight-refresh check with FlashInfer installed.
The test updates original weights and scales, refreshes the runner, and compares
the retained Graph with a freshly prepared runner.

The standalone device-selection regression checks ties, quantization-boundary
collisions, internal widths, and named-barrier participation inside a 512-thread
CTA. Build outside the source tree; use `sm_100a` for B200 or `sm_103a` for B300:

```bash
nvcc -O3 -std=c++17 -arch=sm_103a \
  -I inference/high_tps/msa_v1/csrc \
  tests/inference/high_tps/msa_v1/common/test_topk_device.cu \
  -o /tmp/msa_topk_test
/tmp/msa_topk_test
```
