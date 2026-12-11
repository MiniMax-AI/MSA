# M3 Decode Attention

[English](README.md) | 简体中文

统一入口为 `inference.high_tps.msa_v1.attention.create_attention_runner`。其 `backend` 参数在五种 backend 中选择一种，它们使用相同的 MiniMax-M3.1 decode Attention 输入、输出契约：

| `backend` | 执行方式 |
| --- | --- |
| `None`（默认）：non-mega | 每次调用执行一串固定的阶段 kernel，从输入归一化到 post-attention norm，阶段之间用 programmatic dependent launch 衔接；每次调用 1–32 个请求 |
| `"mega"` | 从输入归一化到 post-attention norm 的单 kernel；每次调用 1–32 个请求 |
| `"mega_v0"`（已弃用） | 从输入归一化到 post-attention norm 的单 kernel，可选 cluster 排布模式 |
| `"composed"`（已弃用） | 独立算子，Split-KV Attention、combine 和输出量化分开执行；每次调用 1–32 个请求（多请求基线） |
| `"composed-subgraph"`（已弃用） | 多 kernel 子图，融合 cache 后处理、Cluster8 Attention/输出量化及 TP4/residual/postnorm 尾部 |

已弃用的 backend 保持原样，仅用于对比。

## Mega 与 non-mega

本包提供两类 Attention kernel，由相同的运算组成（输入 RMSNorm 与 MXFP8 量化、QKV/indexer
projection、head norm、RoPE 与 NVFP4 cache 写入、indexer 打分与 TopK 16、稀疏 attention、
输出 projection、TP4 交换、residual 与 post-attention norm）。默认、不带标签的一类
（`backend=None`）每次调用把这些运算作为一串固定的阶段 kernel 执行；`backend="mega"` 在每次
调用的一个 kernel 内执行。两类都支持每次调用 1–32 个请求，使用相同的 weight、cache、buffer、
plan、TP4 context 与校验，满足相同的数值契约，且多次运行逐位确定；两类之间不保证输出逐位相同。
每类为每个请求数区间编译一个 extension，在该区间首次调用时编译：non-mega 的区间为 1–2、3–8、9–12、
13–16、17–24、25–32；`mega`（两个变体相同）为 1–2、3–8、9–12、13–16、17–32。
extension 以其请求数区间（即源码树）而不是精确请求数为键：其共享库含有限、静态的一组 kernel
实例，区间内每个请求数一个，因为 CTA 角色表、non-mega 各阶段 kernel 的 grid 与 arena 布局都是
请求数的编译期函数。在区间内改变请求数不会触发任何编译。`mega` 的 1–2 extension 含两套 kernel
设计，一套服务一个请求、一套服务两个请求，各有自己的 CTA 角色表（单请求的角色表容纳不下两个请求的
输入归一化工作）；两者共用该 extension 的编译与调用契约，context-parallel 规则不同（见下文）。

```python
from inference.high_tps.msa_v1.attention import create_attention_runner, create_attention_tp_context

tp_context = create_attention_tp_context(group_id="decode-attention", max_tokens=8 * 32)
runner = create_attention_runner(weights=attention_weights, tp_context=tp_context)  # non-mega
mega_runner = create_attention_runner(
    weights=attention_weights, tp_context=tp_context, backend="mega"
)
```

底层入口 `create_attention_plan` 保持可用；`mega_v0` 的 MegaAttention kernel 入口 `m3_decode_mega_atten` 位于 `inference.high_tps.msa_v1.deprecated.attention_mega_v0.api`。

`mega_v0` 默认使用 `AttentionConfig(enable_placement=False)`；底层
`m3_decode_mega_atten` 接受同名参数。该模式要求 canonical 硬件 cluster 排布。
并发 GPU 工作可能改变排布；不匹配时会报告 `M3_DECODE_CANONICAL_PLACEMENT_REQUIRED`
和 CUDA launch failure。需要兼容非 canonical 排布时使用 `enable_placement=True`。
launch failure 后须终止整组 TP worker，并重建 CUDA context。whole-layer kernel
保持既有 placement 行为。non-mega 与 `mega` backend 没有 placement 模式。

Placement 和诊断超时模式选择独立编译产物。须在 Graph capture 前选择模式并预热；
切换模式需要新建 runner/plan 并重新捕获 Graph。固定静态模式后，全部合法 KV 长度和
page capacity 复用一个编译产物，每次调用仍只有一个 kernel（`mega`、`mega_v0`）或一串固定的
阶段 kernel（non-mega）。不同模式可串行共享 workspace。

`AttentionPlan.run()` 返回 `(attention_residual, post_attention_norm)`，均为 BF16 `[Q,6144]`。物理输入和输出存储仍为 8 行，末尾 Q 行有效。包括 Q<8 在内，`plan_info` 均须按 8 个物理 query 行创建。Q<8 时须将前 `8-Q` 行的 slot mapping 设为 `-1`，避免填充行修改 cache。调用方负责 token position、slot mapping 与因果长度一致；不能直接传入 Q<8 的紧凑输入存储。

## 一次调用多个请求

non-mega 与 `mega` backend（以及已弃用的 `composed` 基线）一次调用可处理 B = 1–32 个独立请求；
`mega_v0` 和 `composed-subgraph` 只处理一个。每个请求占 8 个物理行，Q 个有效 token 位于末尾：请求 b 占
`layer_input`、`positions`、`slot_mapping`（前 `8-Q` 行为 `-1`）以及所有按行索引的 buffer
（`q`、`qi`、`output`、`kv_block_indexes`、`attention_residual`、`post_attention_norm`，均为
`[8B, ...]`；`output_scale` 按 128x4 布局共 `8192 * ceil(8B / 128)` 字节）的第 `8b .. 8b+7` 行。
各请求共用 paged cache 张量；`kv_indices` 与 `indexer_page_table` 每个请求一行 int32（`[B, S]`）。
`create_batch_attention_plan(kv_segment_lens)` 返回 `BatchPlanInfo`，其中 device int32 `[B]`
长度每次调用都会读取，因此可在 Graph 重放之间原地修改；每个长度须在 `[8, 128 S]` 内。B > 1 时
`plan.run()` 返回 `[B, Q, 6144]` 视图。

TP4 context 用 `create_attention_tp_context(backend=..., max_tokens=8 * B_max)` 创建（`backend`
取值与 runner 相同，默认 `None`）；其上的调用最多处理 `B_max` 个请求。non-mega 与 `mega` context
预留多请求 kernel 所需的 TP4 workspace 区域（`mega` 还包括下文 context-parallel indexer 模式的区域），
并在创建时于每个 rank 初始化一次，因此创建时会编译该 context 的 backend 中服务 B_max 个请求的
extension。non-mega、`mega` 与 `mega_v0` backend 使用
同一套 TP4 通信布局：为其中任一种创建的 context 可服务这三种 backend 的 runner（多请求调用：
non-mega 与 `mega`）。此后两类、不超过 B_max 的任意请求数的调用可按任意顺序共享该 context（包括
同一个 Graph 内），前提是每个 rank 发起相同的调用序列。若两次 Attention 调用之间有以
programmatic dependent launch 方式加入的 kernel，它须在结束前等待其前驱完成，使每次 Attention
调用都在上一次调用结束之后开始。

Context 还持有各 kernel 的 arena：每种 kernel 类别、每种请求数一块，由首个用到它的 plan 清零创建，存放该 kernel
实例的调用 epoch、计数器和单次调用的中间结果。该 context 上的所有 runner 共用这些 arena，因此
arena 内存不随层数（runner 数）增长。同一 context 上的所有 runner 因而共享其可写存储（TP4
workspace 与 arena；在 decode layer 中还包括 Attention buffer）。这是对“不同 plan 不共享可写
workspace”规则的有意例外，仅在上述串行调用契约下成立：每个 rank 在同一 stream 或同一 Graph 中
按相同顺序发起相同调用。不同 context 之间不共享任何存储；可能并发执行的调用须使用不同 context。

`peer_mappings=True` 还会把每个 peer rank 的 workspace 分配映射到本进程（`workspace.peer_ptrs`）。
在 `mega` context 上，这会启用 1–2、3–8、9 与 13–16 个请求的 mega kernel 的 context-parallel
indexer 模式：历史足够长的请求（每次调用一个请求时 4608 个历史页；两个请求时两者合计 12288 页；3–9 与
13–16 个请求时每个请求 2048 页）的 indexer 页由四个 rank 分摊打分，而不是
每个 rank 负责一个 index head；各 rank 通过 TP4 workspace 中的 peer-exchange 区域交换 index query 与
各自的本地 top-15 列表（3–8 与 13–16 个请求）或页分数（1、2 与 9 个请求，以及 long 变体上
10–12 与 17–32 个请求）。更短的请求、默认模块上其他请求数（10–12 与 17–32）的请求
以及没有 peer mappings 的 context 上的请求都走 head-sharded
路径；两条路径的输出逐位相同。该模式依赖 indexer key 路径在四个 rank 上一致（生产中的 TP 复制布局）：
`layer_input`、`input_norm`、projection 的 KI 行及其 scale、`ki_norm`、KI cache 及其 scale 以及两张页表。
decode layer 与 serving 集成创建的 `mega` context 都带 peer mappings。

`create_attention_runner(backend="mega", variant="long")` 选择 `mega` backend 的 long 变体：
即 long 模块，每个 kernel 实例都编入 context-parallel indexer 模式：
9–12 源码树加 `MEGA_ATTENTION_CP4=1` 再构建一次（每请求 2048 个历史页）；17–32 源码树从其 long
源码目录
构建（`csrc/mega_attention/b17_32_long`，17–32 个请求：所有请求数共用一个阈值，每请求 2048
个历史页，由构建宏 `MEGA_ATTENTION_CP4_MIN_PAGES` 给定；交换页分数）；其他源码树的 long 模块就是默认模块。默认模块不变。默认构建在哪些
请求数的实例中编入该模式是针对 B300 的调优选择：编入该模式的实例在运行时于 context-parallel 与
head-sharded 路径之间选择，而 10–12 与 17–32 个请求的默认实例只含 head-sharded 路径，因此要以
context-parallel 方式为这些请求数的长请求打分的宿主，需为每个变体各保留一张图。
两个变体运行在同一个带 peer mappings 的 context 上
（同一套 workspace 布局与 mailbox 协议；long 变体构建的实例使用各自的 arena），输出逐位相同。该变体服务于
"每个变体一张图、按步选择"的宿主，例如 serving 集成的两张 verify graph：
`mega_attention.long_variant_batches(device)` 列出默认实例没有该模式而 long 实例有的请求数（10–12 与 17–32），
`mega_attention.long_rule(device, B)` 给出 long 模块的规则（`cp4_rule(B)`：请求所需的历史页数，按请求或
按整次调用合计），`mega_attention.selects_long(device, B, kv_lens)` 把两者用于一次调用的 KV 长度：
有请求达到规则的调用走 long 模块，其他调用走默认模块。
`tests.inference.high_tps.msa_v1.mega_attention.test_batch` 在同一 context 上覆盖两个变体；
`batch_benchmark.py --backends mega mega-long` 与 decode-layer benchmark 的 `mega-long` 臂为它们计时。

## 输入与生命周期

每个请求要求 Q=1–8、TP4、hidden=6144、16 Q heads、1 KV head、head_dim=128、page_size=128 和 TopK=16。Query buffer 为 FP8 E4M3 `[8,16,128]`；K/V/KI cache 为 NVFP4 packed uint8 `[pages,1,128,64]`，每 16 个值对应一个 FP8 scale。non-mega、`mega` 和 `mega_v0` backend 也接受按 page 跨步的 cache 视图（见[根目录 README](../README.zh-CN.md#paged-cache-布局)）；composed backend 要求紧密张量。`layer_input` 为连续 BF16 `[8,6144]`；Projection/OProj weight 使用 128×4 swizzled MXFP8 scale。`composed` 使用八路 Split-KV；`composed-subgraph` 在 Cluster8 内合并。输出写入调用方提供的 BF16 `[8,6144]` buffer。non-mega 与 `mega` backend 在 `runner.prepare(...)` 中一次性检查这些形状、dtype、stride 和对齐，并要求各输出 buffer 互不重叠、也不与输入重叠。

在 CUDA Graph capture 外创建 weight 和 TP4 context，再用 `runner.prepare(...)` 绑定每个 slot 的 cache、metadata 和预分配 buffer。输出须预分配，并在 capture 前预热；runner 不会在 `plan.run()` 中主动分配或 prepack。`AttentionWeights`、`AttentionCache`、`AttentionBuffers` 和 `ComposedBuffers` 定义所需张量；只有两个多 kernel backend 需要 `ComposedBuffers`。[公开测试](../../../../tests/inference/high_tps/msa_v1/attention/test_backends.py)展示完整分配和调用。

```python
from inference.high_tps.msa_v1.attention import create_attention_runner, create_attention_tp_context

tp_context = create_attention_tp_context(
    backend="composed-subgraph", group_id="decode-attention"
)
runner = create_attention_runner(
    weights=attention_weights, tp_context=tp_context,
    backend="composed-subgraph",
)
plan = runner.prepare(
    q_len=q_len, layer_input=layer_input, positions=positions,
    slot_mapping=slot_mapping, cos_sin_cache=cos_sin_cache,
    cache=attention_cache, buffers=attention_buffers, plan_info=plan_info,
)
attention_residual, post_attention_norm = plan.run()
# Close tp_context collectively after Graphs and outstanding GPU work finish.
```

所有张量必须位于调用前选定的本 rank CUDA device。四个 rank 必须集体创建兼容的 TP4 context。准备 metadata 和输出后，再预热并捕获 Graph。调用会修改 K/V/KI cache 和输出；算子不修改 weight。所有在途调用结束后，non-mega、`mega` 和 `mega_v0` backend 允许原地更新直接读取的权重和 scale；TP 各 rank 必须一致完成更新。替换 storage 时必须重新绑定 plan 并捕获 Graph。Graph 生命周期内输入输出地址保持稳定。共享 workspace 的调用必须顺序执行。销毁 Graph 并等待 GPU 工作结束后，集体调用 `tp_context.close()`。

non-mega、`mega` 和 `mega_v0` backend 使用同一套低延迟 TP4 mailbox 通信（在单 kernel 内，或在 non-mega 串联中的输出 projection 与最终阶段 kernel 内），因此一个 TP4 context 可同时服务三者。各 rank 的 OProj 输出先舍入为 BF16，按 rank 顺序用 FP32 累加，再与 residual 相加、舍入为 BF16，最后执行 FP32 RMSNorm。通信值中的负零会规范化为正零。两者都不提供另一套 NVLS 归约 backend；仍要求 CUDA multicast 和单节点 NVLink 互联的 TP4 组。Context 在 capture 外分配并初始化通信存储。任何 rank 尚有未完成工作时，不得重置或复用该存储；完整 Attention 调用之间必须使用普通完成依赖。

检查归约舍入契约、cache 写入隔离和多次 Graph 重放：

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.attention_mega_v0.test_mailbox --output /path/to/results
```

多 kernel backend 还需要兼容的 MiniMax MSA Q8KV4 Python 包，以及提供 MXFP8 GEMM、量化和 TP4 AllReduce fusion 的 FlashInfer。两者均延迟导入，因此 non-mega、`mega` 和 `mega_v0` backend 运行时不依赖这些包。设置 `AttentionConfig(enable_pdl=True)` 可在 composed backend 支持的 producer launch 上启用 PDL；默认关闭（non-mega 串联始终用 programmatic dependent launch 衔接各阶段 kernel）。`AttentionConfig(wait_timeout_s=...)` 为 non-mega、`mega` 和 `mega_v0` kernel 的跨 CTA 与跨 rank 等待设置上限。等待超时会报告 `attention wait timeout`（non-mega）或 `mega attention wait timeout`（`mega`），含 rank、CTA 与等待位置；`mega_v0` 报告 `M3_DECODE_WAIT_DEADLINE`；随后 trap；该超时仅用于诊断，不能恢复 CUDA context（见 [MegaKernel README](../deprecated/layer_tp4_mega/README.zh-CN.md)）。

构建步骤见[根 README](../../../../README.zh-CN.md)。在四张 GPU 上用自动生成的测试输入运行四种 backend：

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.attention.test_backends --q 8 --kv-len 8192
```

`mega` backend 的正确性套件（逐项输出对照参考实现、确定性、运行时修改 KV 长度的 CUDA Graph 重放、同一 context 上与 `mega_v0` 交替）以及与 `mega_v0` 对比的 CUDA Graph 延迟：

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.mega_attention.test_mega_attention
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m benchmarks.inference.high_tps.msa_v1.attention.benchmark
```

non-mega backend 上 1–32 个请求的调用（每个请求对照参考实现、覆盖每个请求数、混合 KV 长度、同一
context 上所有 extension 交替、按请求修改 KV 长度的 CUDA Graph 重放），并在同一 context 与同一
Graph 中与 `mega` 调用交替；`mega` backend 上的同一套检查；以及冷 L2 CUDA Graph 延迟（non-mega、
`mega` 与自动 split 数的 `composed` 基线，`--backend` 可选其中一部分）：

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.attention.test_batch
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.mega_attention.test_batch
COMPOSED_KV_SPLITS=auto ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 \
    -m benchmarks.inference.high_tps.msa_v1.attention.batch_benchmark \
    --batch 1 2 4 8 16 32 --kv-lens 2048 32768 1048576 --neighbor-mb 256 --output result.json
```

`--neighbor-mb 256` 在每次调用后以 evict-first 策略让 256 MB 数据流过 L2（与 layer 中 MoE 在两次
Attention 调用之间流式读取权重的方式相同），并扣除该数据流自身的时间。真实 layer 串联中的
Attention 耗时由 decode-layer benchmark 测量。
