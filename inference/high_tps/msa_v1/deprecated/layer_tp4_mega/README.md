# Whole-block MegaKernel

English | [简体中文](README.zh-CN.md)

The entry is `inference.high_tps.msa_v1.deprecated.layer_tp4_mega.m3_decode_megakernel`. Attention and MoE execute inside one kernel, not a Python-side chain. Physical Q=8 is required. `prepack_router_weight_gamma` folds norm gamma into router weights at model load; its use must match `router_weight_gamma_prepacked`.

## Inputs and lifecycle

Requires one request, TP4, hidden=6144, 16 Q heads, 1 KV head, head_dim=128, page_size=128, TopK=16, and split=8. Q is FP8 E4M3 `[8,16,128]`; K/V are NVFP4 packed uint8 `[pages,1,128,64]` with one FP8 scale per 16 values; every cache component may be page-strided (`stride(0)` any multiple of 16 bytes, 32 bytes for K/V data, ≥ the dense page size, rows dense inside a page; see the [root README](../../README.md#paged-cache-layout)); the input residual is contiguous BF16 `[8,6144]`. Projection/OProj weights use the existing MXFP8 layouts.

All tensors reside on the rank-local CUDA device, selected before calling. Collectively create the TP4 workspace, prepare metadata and all outputs, then warm up and capture the Graph. Calls may modify KV cache and outputs; weights stay immutable. Graph input/output addresses remain stable. Calls sharing a workspace must execute sequentially. Destroy Graphs and wait for outstanding GPU work before collectively releasing communication resources.

Concurrent GPU work can change the placement available to a launch. The `mega_v0` Attention backend
requires canonical placement by default; `AttentionConfig(enable_placement=True)`
enables remapping for the additional supported shapes (see the
[attention contract](../../attention/README.md)). The whole-layer kernel always enables
remapping and has a narrower supported set. Unsupported placement fails with
`M3_DECODE_CLUSTER_SHAPE_TRAP` / `cudaErrorLaunchFailure`. An application must
abort peer collective execution after a rank fails.

`wait_timeout_s=0` selects the production binary, with device wait-deadline checks
compiled out. A finite positive value selects a separate diagnostic binary and
sets its runtime deadline in seconds from CTA startup. A detected stuck software
wait reports `M3_DECODE_WAIT_DEADLINE` and fails the launch. Select and warm up
this mode before capture. Its overhead is separate from production performance;
the timeout is diagnostic and does not recover a failed CUDA context.

The [shared fixture](../../../../../tests/inference/high_tps/msa_v1/common/m3_decode_fixture.py) provides full input shapes, dtypes, layouts, and runnable calls; see the [root README](../../README.md) for dependencies and build instructions.

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_mega --q 8 --output /tmp/m3-decode-check
```
