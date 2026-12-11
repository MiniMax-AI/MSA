# MiniMax-M3.1 high-TPS decode

[English](README.md)

本包提供 MiniMax-M3.1 在单个 NVLink 节点上的模型级 decode 路径：Attention 为数据并行
DP2 x TP4（每个数据并行组内 TP4），MoE 为 TP8。`mega` 前缀表示一个模块的单 kernel 实现；
不带标签的包为 non-mega（多个阶段 kernel 串联）。被取代的实现原样保留在 `deprecated/`
下，仅用于对比。

| 包 | 内容 |
| --- | --- |
| [`attention`](attention/README.zh-CN.md) | 各 Attention backend 共用的公开接口（`create_attention_runner`、weight、cache、buffer、plan、TP4 context），以及 non-mega TP4 decode Attention（默认 `backend=None`：每次调用一串阶段 kernel），每次调用 1–32 个请求：每个请求数区间一个 extension（`csrc/attention/b1_2`、`b3_8`、`b9_12`、`b13_16`、`b17_24`、`b25_32`） |
| `mega_attention` | 单 kernel TP4 decode Attention，backend `mega`，每次调用 1–32 个请求：每个请求数区间一个 extension（`csrc/mega_attention/b1_2` 服务 1–2 个请求、`b3_8` 服务 3–8、`b9_12` 服务 9–12、`b13_16` 服务 13–16、`b17_32` 服务 17–32） |
| [`mega_moe`](mega_moe/README.zh-CN.md) | attention DP2 x TP4 使用的单 kernel q=8 MoE TP8，每次调用 1–64 个请求（每个数据并行组至多 32 个）：每个请求数区间一个 extension（`csrc/mega_moe/b1` 服务 1 个请求、`b2` 服务 2 个（每组一个）、`b3_4` 服务 3–4、`b5_16` 服务 5–16、`b17_64` 服务 17–64），另有 `b17_64` 的可选 locality-domain 变体（`b17_64_ld`，17–64 个请求；routed 权重按 expert 摆放到两个 die） |
| [`mega_draft`](mega_draft/README.zh-CN.md) | 每 rank 一次 launch 的 TP4 DSpark draft backbone（7 行 draft block，5 层） |
| [`mega_dense_mlp`](mega_dense_mlp/README.zh-CN.md) | attention DP2 x TP4 下的单 kernel q=8 dense 层 MLP TP8（第 0–2 层），每次调用 2–64 个请求（每个数据并行组至少 1 个、至多 32 个）：每个请求数区间一个 extension（`csrc/mega_dense_mlp/b2`、`b3_4`、`b5_16`、`b17_32`、`b33_64`） |
| [`mega_draft_batch`](mega_draft_batch/README.zh-CN.md) | TP4 DSpark draft backbone，每次调用 1–32 个请求、每个 rank 一次 launch：每个请求数区间一个 extension（`csrc/mega_draft_batch/b1`、`b2_4`、`b5_16`、`b17_32`） |
| [`moe`](moe/README.zh-CN.md) | attention DP2 x TP4 使用的 non-mega q=8 MoE TP8（每次调用一条 stage kernel 链），每次调用 1 或 7–64 个请求（每个数据并行组至多 32 个），输出与 mega MoE 逐位相同：每个请求数区间一个 extension（`csrc/moe/b1`、`b7_16`、`b17_32`、`b33_63`、`b64`） |
| [`decode_layer`](decode_layer/README.zh-CN.md) | 8 卡整层，每次调用 1–64 个请求：`module-pipeline` 把每个数据并行组的 TP4 Attention（non-mega 或 `mega`）与 MoE TP8（默认 mega，或 non-mega）串联；`whole-kernel` 运行已弃用的整层 TP4 单核 |
| `common` | 各包共用的 TP4 multicast workspace、plan metadata 与 JIT 缓存位置（host extension `_msa_v1_common_cpp`），以及两种 MoE 共用的 host runtime（`moe_runtime`） |
| `deprecated` | `common`（MegaKernel host extension `_msa_v1_m3_decode_cpp`、variant JIT 与共用 kernel 头文件）、`attention_mega_v0`（backend `mega_v0`）、`attention_composed`、`attention_composed_subgraph`、[`moe_tp4`](deprecated/moe_tp4/README.zh-CN.md)、[`moe_tp8`](deprecated/moe_tp8/README.zh-CN.md)、[`layer_tp4_mega`](deprecated/layer_tp4_mega/README.zh-CN.md)、`layer_tp4_pipeline`（原 TP4 module pipeline：TP4 Attention + 已弃用的 TP4 MoE） |

这些 decode 路径每个请求的物理 query 容量为 8，hidden size 6144、sparse topK 16，使用
paged NVFP4 K/V/KI cache。non-mega（默认）与 `mega` backend（以及已弃用的 `composed` 基线）
的一次 Attention 调用可处理 1–32 个独立请求；mega MoE 与 decode layer 每次调用在两个数据并行组上
处理 1–64 个请求（每组至多 32 个），non-mega MoE 每次调用处理 1 或 7–64 个请求。不支持 EP。
buffer shape、权重布局和各 backend 的依赖见 [Attention](attention/README.zh-CN.md)、
[mega MoE](mega_moe/README.zh-CN.md)、[non-mega MoE](moe/README.zh-CN.md) 与
[decode layer](decode_layer/README.zh-CN.md) 契约。

| 整层结构 | GPU 数 | Attention backend | MoE | 每层每 rank 的 CUDA 工作 |
| --- | --- | --- | --- | --- |
| `module-pipeline` | 8 | non-mega（默认） | mega MoE TP8 | 本组 Attention 的阶段 kernel，然后一个 MoE kernel |
| `module-pipeline` | 8 | `mega` | mega MoE TP8 | 两个 kernel |
| `module-pipeline` | 8 | `composed`（已弃用，基线） | mega MoE TP8 | composed Attention 算子，然后一个 MoE kernel |
| `module-pipeline` | 8 | non-mega 或 `mega` | non-mega MoE TP8（`moe_backend=None`） | 本组 Attention 的 kernel，然后 MoE 的阶段 kernel |
| `whole-kernel`（已弃用） | 4 | 整层融合 | 整层融合 | 一个 kernel；单请求，逻辑 Q=1～8 |

`create_decode_layer_context(group=..., group_id=...)` 创建两个 TP4 组、各组的 Attention context 与
TP8 MoE context（默认 `moe_backend="mega"`，`None` 为 non-mega MoE）。`create_decode_layer_runner(structure="module-pipeline", attention=..., moe=...)`
接收同一层已准备好的 runner（位于本组 TP4 context 的 `AttentionRunner` 与 `MoeDp2Tp8Runner`）；
`runner.prepare(requests=(n_0, n_1), q_len=8, ...)` 绑定一次调用，`plan.run()` 返回本组 BF16 的下一层
hidden 行 `[8 n_g, 6144]`；见 [decode layer](decode_layer/README.zh-CN.md) 契约。选择
`structure="whole-kernel"` 时改为传入 `DecodeLayerWeights(attention=..., moe=...)` 和支持 Mega 的
`MoeTpContext`，`plan.run()` 返回 BF16 `next_hidden`。整层单核的层输出由 TP4 workspace 持有；
底层 `deprecated.layer_tp4_mega.m3_decode_megakernel` 的返回值**不是**层输出。
单核路径处理物理 8 行，返回末尾 Q 个有效行的视图。Q<8 时，须将前面的
`slot_mapping` 项设为 `-1`；对应的 `layer_input` 行为填充。全部 8 个
`positions` 值仍须位于所提供 RoPE cache 的有效索引范围。

权重、TP4 通信、metadata、cache 和 Graph 稳定的 buffer 均须在 capture 外准备。
`runner.prepare(...)` 绑定一个 slot；`plan.run()` 只提交选定的 CUDA 工作，
并更新 paged cache。调用方须让权重、plan、buffer 和 TP4 context 存活到 Graph
销毁及 GPU 工作完成，再集体关闭 context。并发 stream 或 Graph 不得共用可写
workspace。

### Paged cache 布局

`AttentionCache`（以及 Mega kernel 的 `k`/`v`/`indexer_k` 参数）每个分量含 `P`
个物理 page。`k`、`v`、`ki` 的每页为 `[128,64]` packed E2M1 字节
（`[P,1,128,64]`；`ki` 也可为 `[P,128,64]`）；`k_scale`、`v_scale`、`ki_scale`
的每页为 `[128,8]` E4M3 字节（`[P,1,128,8]`；`ki_scale` 也可为 `[P,128,8]`）。
page 内各行紧密排列。`stride(0)` 为以字节计的 page stride，可取
`[紧密 page 字节数, 2^40)` 内任意 16 的倍数（紧密 page 字节数：数据 8192，scale
1024）；`k` 与 `v` 还要求 page stride 为 32 的倍数且起始地址 32 字节对齐（packed
FP4 TMA 的要求）。各分量 stride 可不同，因此 cache 可以是更大 per-page slab 的视图（例如一行
18432 字节同时存放 k、k_scale、v、v_scale）。紧密张量仍然有效。non-mega、`mega`、`mega_v0` 与
`whole-kernel` 路径只写入 `slot_mapping` 选中的新行（slot = page·128 + row），
不会改动分量之间的字节。`composed` backend 仍要求紧密张量。
`inference.high_tps.msa_v1.common.paged_cache.validate_paged_cache` 按此契约检查 6 个 cache view。

### CUDA Graph 的容量 plan

non-mega、`mega` 与 `mega_v0` Attention backend 每次调用都从 `plan_info.kv_segment_lens` 读取实际 KV 长度。
以 page table 容量（最高 1048576 tokens）创建 plan，replay 前原地更新设备长度
与 page mapping；不读取超出可见长度的条目。所有合法 KV 长度与 page capacity
在固定 placement/诊断静态模式下复用一个编译产物。
`mega_v0` 默认 `AttentionConfig(enable_placement=False)`，要求 canonical 硬件排布；
需要非 canonical 排布时须开启。non-mega 与 `mega` backend 没有 placement 模式。错误处理与 Graph 模式切换
见 [Attention 契约](attention/README.zh-CN.md)。关闭 wave-balanced 选型。
选页使用原始 FP32 分数精确选择 15 个历史页并保留 local page，同分按 page ID
决定，有效 ID 升序排列，短行后缀填 `-1`。

同一 workspace 上只含一个 non-mega、`mega` 或 `mega_v0` 节点的 Graph 可以连续重放，并在长短
KV 间切换。共享 workspace 的调用必须串行。Q=1–8 沿用八行物理 padding，
padding 对应的 slot 必须为 `-1`。Attention 权重可在所有在途调用结束后原地更新；
替换 storage 必须重新绑定并捕获 Graph。

Whole-layer kernel 保留独立的容量 plan 契约：以 `kv_len = C - 1`（C 为 page
table 容量）创建 plan，并在执行前更新设备长度。其不同容量档位可能改变 TopK
输出顺序。与 `mega_v0` 不同，该路径仍要求同一 workspace 上重复执行某个
Graph 节点前至少经过两个不同的 whole-layer 节点；不支持连续重放单节点 Graph。

依赖支持 QMUL4 指令的 CUDA Toolkit 13.4 或更高版本、PyTorch、TVM-FFI、Jinja2 与仓库中的
CUTLASS submodule。多 kernel Attention 和 MoE 还依赖 FlashInfer；参见
[TP4 MoE README](deprecated/moe_tp4/README.zh-CN.md)。
导入时不会编译 backend：non-mega 与 `mega` Attention backend 在 `runner.prepare(...)` 中编译
extension（每次调用多个请求的 TP4 context 在创建时编译服务其最大调用的 extension），
`mega_v0` 与整层单核在首次调用时编译，每个 MoE kernel（mega 或 non-mega）在第一个使用它的 plan 准备时编译。全新安装时，须在这次 prepare 或调用时设置
`ALLOW_JIT=1`；之后可复用匹配的编译缓存。

[decode layer 测试 fixture](../../../tests/inference/high_tps/msa_v1/decode_layer/fixtures.py)
包含完整张量构造。安装依赖后，在八张 GPU 上运行整层检查，并在四张 GPU 上运行已弃用 whole-kernel 入口检查：

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.decode_layer.test_decode_layer --quick
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_decode_layer_entry --kv-len 8192 --active-experts 20
```
