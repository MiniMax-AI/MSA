# Whole-block MegaKernel

[English](README.md) | 简体中文

入口为 `inference.high_tps.msa_v1.deprecated.layer_tp4_mega.m3_decode_megakernel`。整层 Attention 和 MoE 在一个 kernel 内执行，不是 Python 侧串联。只支持物理 Q=8。`prepack_router_weight_gamma` 在模型加载时将 norm gamma 折入 router weight，与 `router_weight_gamma_prepacked` 参数保持一致。

## 输入与生命周期

固定单请求、TP4、hidden=6144、16 Q heads、1 KV head、head_dim=128、page_size=128、TopK=16、split=8。Q 为 FP8 E4M3 `[8,16,128]`；K/V 为 NVFP4 packed uint8 `[pages,1,128,64]`，每 16 个值一个 FP8 scale；各 cache 分量可按 page 跨步（`stride(0)` 为不小于紧密 page 字节数的 16 字节倍数，K/V 数据为 32 字节倍数，page 内行紧密；见[根目录 README](../../README.zh-CN.md#paged-cache-布局)）；输入 residual 为连续 BF16 `[8,6144]`。Projection/OProj 权重使用现有 MXFP8 布局。

所有张量在本 rank 的 CUDA device 上，调用前选择当前 device。先集体创建 TP4 workspace、准备 metadata 与全部输出，再 warmup 和捕获 Graph。KV cache 和输出可被调用修改，权重保持不可变；输入输出地址在 Graph 生命周期内保持稳定。共享 workspace 的调用必须顺序执行，销毁 Graph 并等待 GPU 使用结束后集体释放通信资源。

其他 GPU 工作可能改变一次 launch 可用的 placement。`mega_v0` Attention 默认要求 canonical
排布；`AttentionConfig(enable_placement=True)` 开启重映射并支持额外形态，详见
[attention 契约](../../attention/README.zh-CN.md)。whole-layer kernel 始终启用重映射，
支持范围更窄。不支持的 placement 会报
`M3_DECODE_CLUSTER_SHAPE_TRAP` / `cudaErrorLaunchFailure`。任一 rank 失败后，
应用必须终止其他 rank 的 collective 执行。

`wait_timeout_s=0` 选择生产编译产物，设备等待超时检查会被编译移除。有限正值
选择独立诊断产物，并将从 CTA 启动开始计时的秒数作为 runtime deadline。
检测到软件等待超时会报告 `M3_DECODE_WAIT_DEADLINE` 并使 launch 失败。
模式选择和预热必须在 capture 前完成；诊断开销独立于生产性能报告。
该功能用于诊断，不能恢复已失败的 CUDA context。

完整输入 shape、dtype、布局及可运行调用可见 [共享 fixture](../../../../../tests/inference/high_tps/msa_v1/common/m3_decode_fixture.py)；软件依赖和构建见 [根 README](../../README.zh-CN.md)。

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_mega --q 8 --output /tmp/m3-decode-check
```
