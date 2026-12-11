# 正确性检查

[English](README.md) | 简体中文

先按根 README 安装依赖并设置 PYTHONPATH。测试目录与 `inference/high_tps/msa_v1` 一一对应；已弃用包的测试位于 `deprecated/` 下。

| 包 | 模块入口 | GPU 数 |
|---|---|---|
| `mega_attention`（含长请求的 context-parallel indexer 模式，并与不带 peer mappings 的 context 对比） | `tests.inference.high_tps.msa_v1.mega_attention.test_mega_attention` | 4 |
| `mega_attention`（每次调用 1..32 个请求，含长请求的 context-parallel indexer 模式，以及与默认模块并存的 long 变体） | `tests.inference.high_tps.msa_v1.mega_attention.test_batch` | 4 |
| `attention`（non-mega，每次调用 1..32 个请求；并在同一 context 上与 `mega` 交替） | `tests.inference.high_tps.msa_v1.attention.test_batch` | 4 |
| `attention`（全部 backend） | `tests.inference.high_tps.msa_v1.attention.test_backends` | 4 |
| `mega_moe`（每次调用 1..64 个请求） | `tests.inference.high_tps.msa_v1.mega_moe.test_reference` | 8 |
| `mega_moe`（kernel 选择，仅 host） | `pytest tests/inference/high_tps/msa_v1/mega_moe/test_dispatch.py` | 0 |
| `mega_moe`（locality-domain kernel 与回退） | `tests.inference.high_tps.msa_v1.mega_moe.test_locality` | 8 |
| `moe`（每次调用 1 或 7..64 个请求） | `tests.inference.high_tps.msa_v1.moe.test_reference` | 8 |
| `moe`（kernel 选择，仅 host） | `pytest tests/inference/high_tps/msa_v1/moe/test_dispatch.py` | 0 |
| `mega_draft` | `tests.inference.high_tps.msa_v1.mega_draft.test_reference` | 4 |
| `mega_dense_mlp`（每次调用 2..64 个请求） | `tests.inference.high_tps.msa_v1.mega_dense_mlp.test_reference` | 8 |
| `mega_dense_mlp`（kernel 选择，仅 host） | `pytest tests/inference/high_tps/msa_v1/mega_dense_mlp/test_dispatch.py` | 0 |
| `mega_draft_batch`（每次调用 1..32 个请求） | `tests.inference.high_tps.msa_v1.mega_draft_batch.test_reference` | 4 |
| `mega_draft_batch`（kernel 选择，仅 host） | `pytest tests/inference/high_tps/msa_v1/mega_draft_batch/test_dispatch.py` | 0 |
| `decode_layer`（Attention DP2 x TP4 + MoE TP8 对照 FP32 整层 golden，每次调用 1..64 个请求） | `tests.inference.high_tps.msa_v1.decode_layer.test_decode_layer` | 8 |

## 已弃用的 TP4 执行路径

下列执行路径入口通过 torchrun 在单节点 TP4 上运行。组合式路径还需要 TP4 MoE 文档列出的可选依赖。

| 路径 | 模块入口 |
|---|---|
| `mega` | `tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_mega` |
| `whole-kernel` 整层入口 | `tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_decode_layer_entry` |
| `attn_mega` | `tests.inference.high_tps.msa_v1.deprecated.attention_mega_v0.test_attn_mega` |
| `moe_mega` | `tests.inference.high_tps.msa_v1.deprecated.moe_tp4.test_moe_mega` |
| `moe_composed` | `tests.inference.high_tps.msa_v1.deprecated.moe_tp4.test_moe_composed` |
| `attn_mega_moe_mega` | `tests.inference.high_tps.msa_v1.deprecated.integration.test_attn_mega_moe_mega` |
| `attn_mega_moe_composed` | `tests.inference.high_tps.msa_v1.deprecated.integration.test_attn_mega_moe_composed` |

```bash
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.integration.test_attn_mega_moe_mega --q 8 --output out/tests/integration
```

使用 MoE `mega` backend 的入口（`moe_mega`、`attn_mega_moe_mega`）只接受 Q=8，其余入口接受 Q=1～8。Attention 和整层单核执行物理 8 行，Q 表示最后 Q 行有效输出。integration 分别测量两种完整串联，不用组件延迟求和代替串联测量。

## 覆盖范围

默认零权重测试使用独立解析参考：MoE 或整层输出应等于 residual；Attention 输出应为输入的 Gemma-RMSNorm。检查有限值、10 次完整操作的 Graph 节点数、重复 replay 和倒序 Q plan 复用。GPU 执行超过 10 秒视为失败，编译时间不计入。

`--nonzero` 使用非零权重并保存各 rank 的输出 `.pt`，用于同输入跨版本比较；有限值检查不等同于独立正确性证明。

`deprecated/moe_tp4/test_reference.py` 以按 msa_v1 量化与舍入规则构建的独立 FP32 参考检查 Q8 `mega` MoE，覆盖均衡与随机路由及多种激活专家数，并检查逐位可重复、改变输入后的 Graph replay、交替 plan、零 scale 和非法用法。

```bash
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.moe_tp4.test_reference
```

`deprecated/moe_tp8/test_reference.py` 对 TP8 attention 布局的 8 卡 Q8 MoE 执行同样的检查。`mega_moe/test_reference.py` 以 FP64 累加的参考检查 DP2 x TP8 mega MoE 的 40 种请求布局（每次调用 1..64 个请求，覆盖全部五个 kernel、非均衡布局与没有请求的组），未命中的行只有在单决策证书成立时才通过；并要求任一组单请求时与 TP8 布局逐位相等。`mega_moe/test_locality.py` 检查摆放后权重上的 locality-domain kernel `b17_64_ld`（同样的参考检查、两种权重摆放下与默认 kernel 逐位相等、在 32、63、64 个请求下各连续 2000 次调用）以及未摆放权重时回退到默认 kernel。`moe/test_reference.py` 以同样的参考检查 non-mega MoE 的 27 种布局（1 或 7..64 个请求，覆盖全部五个 kernel），并要求在相同权重与输入行上与 mega MoE 逐位相等。

`decode_layer/test_decode_layer.py` 在相同的量化权重与 KV cache 字节上，逐层对照 FP32 golden 检查 8 卡 decode layer（non-mega 与 mega Attention）：每个布局的每一半层，kernel 的误差不得超过按文档舍入点实现的 torch 仿真误差的 1.1 倍，且与仿真的距离不得超过该误差的 0.5 倍。

```bash
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.deprecated.moe_tp8.test_reference
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_moe.test_reference
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_moe.test_locality
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.moe.test_reference
```

每个 rank 输出 JSON、tensor dump 和 Graph DOT；脚本失败会返回非零退出码。测试不输出正式 latency。

可用 `--disable-pdl` 检查关闭 PDL 的组合式路径。

## 缓存与转换检查

缓存依赖测试不需要 GPU。QMUL4 转换检查需要一张受支持的 GPU，并将全部
65,536 种四 lane 编码在 127 组有限非负 scale 轮换下的结果与 FP32 参考比较。

```bash
python -m pytest -q tests/inference/high_tps/msa_v1/deprecated/common/test_build_cache.py
python -m tests.inference.high_tps.msa_v1.deprecated.common.check_qmul
```

## Runtime KV 与服务集成契约

Runtime-KV 测试使用独立 FP32 参考核对选页，按既有 FP8 存储容差比较完整输出，
并在最高 1M 的长短长度之间重放同一 Graph，检查没有重新编译。Stride 测试比较
连续布局和带 padding 的 slab view，并检查 cache 写回 canary。

```bash
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.attention_mega_v0.test_runtime_kv
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_strided_cache --q 1 2 3 4 5 6 7 8
torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.moe_tp4.test_weight_refresh --backend mega
```

安装 FlashInfer 后，可用 `--backend composed` 检查该 backend 的权重刷新。
测试原地更新原始权重与 scale、刷新 runner，并将保留的 Graph 与新建 runner 对比。

独立 device 选择测试覆盖同分、量化边界碰撞、内部宽度，以及 512 线程 CTA 中的
named-barrier 参与范围。在源码树外生成可执行文件；B200 使用 `sm_100a`，B300 使用 `sm_103a`：

```bash
nvcc -O3 -std=c++17 -arch=sm_103a \
  -I inference/high_tps/msa_v1/csrc \
  tests/inference/high_tps/msa_v1/common/test_topk_device.cu \
  -o /tmp/msa_topk_test
/tmp/msa_topk_test
```
