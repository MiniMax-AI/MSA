# Decode layer：Attention DP2 x TP4 接 MoE TP8

[English](README.md) | 简体中文

## 功能

`inference.high_tps.msa_v1.decode_layer` 在单个 8 卡 NVLink 节点上执行 MiniMax-M3.1 的一个 sparse
decode 层（每个请求 8 个 query 行），每次调用服务 1～64 个请求：

| 阶段 | Rank | 每次调用 |
| --- | --- | --- |
| Attention | 数据并行组 `g` = rank `4g..4g+3`（TP4）服务本组的 `n_g` 个请求，`n_g` <= 32 | 本组请求的一次 [Attention](../attention/README.zh-CN.md) 调用：non-mega kernel（`backend=None`）或单 kernel 的 `mega` backend |
| MoE | 全部 8 个 rank（TP8），`n_0 + n_1` <= 64 个请求 | 一次 [mega MoE](../mega_moe/README.zh-CN.md) 调用（或 [non-mega MoE](../moe/README.zh-CN.md)，1 或 7～64 个请求）；每组拿回本组请求的行 |

两个及以上请求的调用要求每组至少一个请求；单请求调用只在持有该请求的组上执行 Attention。MoE 零拷贝地
把本组 Attention 输出 `post_attention_norm` / `attention_residual` 作为 hidden / residual，层输出（本组
请求的下一层 hidden 行）即下一层的输入。已弃用的整层 TP4 kernel 仍可通过 `structure="whole-kernel"`
使用（4 卡、单请求，[`deprecated/layer_tp4_mega`](../deprecated/layer_tp4_mega/README.zh-CN.md)）。

## 公开接口

```python
from inference.high_tps.msa_v1.attention import create_attention_runner
from inference.high_tps.msa_v1.decode_layer import create_decode_layer_context, create_decode_layer_runner
from inference.high_tps.msa_v1.mega_moe import create_moe_dp2tp8_runner

context = create_decode_layer_context(group=world8, group_id="decoder")  # 所有进程，相同顺序
runners = [
    create_decode_layer_runner(
        structure="module-pipeline",
        attention=create_attention_runner(weights=attention[l], tp_context=context.attention),  # 或 backend="mega"
        moe=create_moe_dp2tp8_runner(weights=moe[l], tp_context=context.moe),
    )
    for l in range(layers)
]
# 每个请求布局 (n0, n1) 一条 plan 链；没有请求的组上的 rank 不传任何操作数。
n_g = (n0, n1)[context.data_parallel_group]
plans, layer_input = [], step_input
for runner, cache in zip(runners, caches):
    operands = {}
    if n_g:
        operands = dict(layer_input=layer_input, positions=positions, slot_mapping=slot_mapping,
                        cos_sin_cache=rope, cache=cache, buffers=context.attention_buffers(n_g),
                        plan_info=plan_info)
    plan = runner.prepare(requests=(n0, n1), q_len=8, **operands)
    plans.append(plan)
    layer_input = plan.output
for plan in plans:
    hidden = plan.run()  # 本组的 [8 n_g, 6144] 下一层 hidden 行
```

- `create_decode_layer_context(*, group=None, group_id, attention_backend=None,
  moe_backend="mega", max_group_requests=32)` 需在默认 process group 的每个进程上集体调用，创建两个 TP4 process group
  （`context.attention_group` 为本 rank 所在组）、本组的 TP4 Attention context `context.attention`
  （按每次调用 `max_group_requests` 个请求分配）、TP8 MoE context `context.moe` 以及一套 Attention
  buffer（`context.attention_buffers(n)`：`n` 个请求的调用所用的视图）。`attention_backend` 为 `None` 或 `"mega"`
  （两者创建的 context 都同时服务 non-mega 与 `mega` kernel 的 runner），或已弃用的 `"composed"`。
  `moe_backend` 为 `"mega"`（`context.moe` 是 mega MoE context）或 `None`（non-mega MoE context，
  [`moe`](../moe/README.zh-CN.md)）。
  `context.layer_output` 是所有 plan 写入的 MoE 输出；`context.data_parallel_group` 为 `rank // 4`。
  所有 graph 与 GPU 工作结束后，在每个 rank 上调用 `context.close()`。
- `create_decode_layer_runner(structure="module-pipeline", attention=...,
  moe=...)` 接收同一层已创建的 runner：位于 `context.attention` 的 `AttentionRunner` 与位于
  `context.moe` 的 `MoeDp2Tp8Runner`（MoE 类型与 `moe_backend` 一致）。
- `runner.prepare(*, requests, q_len, **attention_inputs)` 绑定一次调用：`requests` = `(n_0, n_1)`，
  `q_len` = 8，以及 `AttentionRunner.prepare` 的关键字操作数（`layer_input`、`positions`、
  `slot_mapping`、`cos_sin_cache`、`cache`、`buffers`、`plan_info`），描述本组的 `n_g` 个请求；没有
  请求的组上的 rank 不传。每个 rank 必须以相同顺序 prepare 相同的布局；任一 rank 上的非法操作数会在
  每个 rank 上抛出 `ValueError`。
- `DecodeLayerPlan.run()` 在当前 stream 上依次发出本组的 Attention 调用（如有）与 MoE 调用，返回
  `plan.output`。`plan.attention` 与 `plan.moe` 是两个已绑定的 plan。
- `create_decode_layer_runner(structure="whole-kernel", weights=DecodeLayerWeights(...),
  tp_context=...)` 保持不变（已弃用；TP4 Attention 权重、已弃用 TP4 MoE 的权重与支持 mega 的 TP4 MoE
  context）。

相对 TP4 module pipeline 的变化：`structure="module-pipeline"` 现在把 TP4 Attention runner 与 TP8 的
`MoeDp2Tp8Runner` 组合，而不再与已弃用的 TP4 MoE runner 组合；`prepare` 接收本次调用的 `requests`，只服务
`q_len = 8`（MoE 的约定）；它拒绝 `attention_config` / `moe_config`，配置由各 runner 自带。原 pipeline
（TP4 Attention + 已弃用 TP4 MoE，单请求）位于
`inference.high_tps.msa_v1.deprecated.layer_tp4_pipeline.ModulePipeline`。

## 数据契约

- 组内请求 `b` 占用每个按行索引操作数的第 `8b..8b+7` 行以及第 `b` 行 page table（见
  [Attention 契约](../attention/README.zh-CN.md)）；`plan_info` 为本组 `n_g` 个请求的
  `create_batch_attention_plan(kv_segment_lens)`（单请求也可用 `create_attention_plan`）。
- 同组 4 个 rank 传入相同的 `layer_input`、positions、slot、page table 与 KV 长度，持有与另一组对应
  rank 相同的 Attention TP 分片，norm gamma 复制，因此其 Attention 输出行逐位相同（MoE 的输入约定）。
  每个 rank 的 cache 存放其自身的 KV head；indexer key 路径（KI cache 及其 scale、两张页表、projection 的
  KI 行及其 scale、`input_norm` 与 `ki_norm`）在四个 rank 上一致，即 `mega` Attention 的 context-parallel
  indexer 模式所依赖的 TP 复制布局（见 [Attention 契约](../attention/README.zh-CN.md)）。
- MoE 权重为每 rank 的 TP8 分片（`shard_tp8_weights`）；router 在 8 个 rank 上复制。
- `plan.output` 是 `context.layer_output` 中本组的前 `8 n_g` 行，被该 context 的下一次 MoE 调用覆盖；
  将其作为下一层的 `layer_input`。`context.attention_buffers` 的 Attention buffer 由该 context 的所有
  plan 共享；需要独立 buffer 的调用方传入自己的 `AttentionBuffers`。

## 运行约束

同一 context 上的所有调用串行执行：每个 rank 在同一条 stream 上以相同顺序发出相同的 plan（eager，或在
所有 plan 集体预热之后 capture 的 CUDA Graph）。两个阶段都不使用 programmatic dependent launch 发射，
因此每次 MoE 调用等待本组的 Attention 调用，每次 Attention 调用等待上一次 MoE 调用。需要 SM100/SM103、
同一节点上 8 个不同且支持 CUDA multicast 与 IPC 对等访问的设备以及 CUDA toolkit；首次使用某个扩展会编译它
（设置 `ALLOW_JIT=1`）。

同一 context 的所有 plan 共享其可写存储：`context.attention_buffers` 的 Attention buffer，
`context.attention` 的 TP4 workspace 与 Attention kernel arena（每种 kernel 类别、每种请求数一块，
供所有层的 runner 共用，内存不随层数增长），以及 `context.moe` 的 MoE 输出与 IPC arena。这是对仓库
“不同 plan 不共享可写 workspace”规则的有意例外，仅在上述串行调用契约下成立；可能并发执行的调用须使用
不同 context。

## 验证与性能测试

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.decode_layer.test_decode_layer
ALLOW_JIT=1 COMPOSED_KV_SPLITS=auto torchrun --standalone --nproc-per-node=8 \
    -m benchmarks.inference.high_tps.msa_v1.decode_layer.benchmark \
    --requests 1 2 4 8 16 32 64 --kv-lens 2048 8192 131072 --backends non-mega mega composed --output layer.json
```

测试在一个 context 上以 non-mega、`mega` 与 `mega` 的 long 变体（`variant="long"`，其层输出与 `mega` 逐位相同）
三种 Attention kind 运行 14 种布局（两组上的每个 Attention 请求数区间、每个 MoE
kernel、没有请求的组；`--quick`：8 种）。层的每一半都以该半层的 golden 输入、在相同的量化权重与 KV
cache 字节上对照 FP32 golden：对 Attention 输出、新写入的 K / V / KI cache 行、residual、
post-attention norm 与 MoE 输出，kernel 的相对 L2 误差不得超过按文档舍入点实现的 torch 仿真（设计误差）
的 1.1 倍，且 kernel 与仿真的距离不得超过设计误差的 0.5 倍；层输出的误差不超过仿真整层误差的 1.1 倍。
测试还检查页选择、cache 其余字节不变、操作数的 indexer key 路径组内一致、组内逐位一致、逐位确定性、
CUDA Graph 回放、原地两层链式调用、
在 non-mega MoE 服务的每种布局上使用 non-mega MoE 的层与使用 mega MoE 的层逐位相等，以及在每个 rank 上拒绝
非法调用。

benchmark 对每种 Attention kind、按请求数与 KV 长度对不同层组成的链计时（冷 L2），并给出同一批调用的
仅 Attention 与仅 MoE 耗时；`composed` 一臂为已弃用的 composed Attention（需要 FlashInfer 与 MSA Q8KV4
包）接同一个 MoE；`mega-long` 一臂按生产规则（`mega_attention.selects_long`）逐格选用 long 模块或默认模块
（`--long-select always`：每格都用 long 模块），结果行记录所选。
