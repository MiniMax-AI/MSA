# High-TPS 解码包，TP16 与 8 卡实现（稀疏层 stack、DSpark 草稿、Head、逐层模块、Runtime）

## 源码目录

- `tp16/`：bs=1、16 卡的 Q1/Q8 stack、draft 与逐层 kernel。
- `tp8/`：三个独立的 CUDA 源码目录：`ia_moe_q8_dcp8`（DCP8 attention/indexer）、`ia_moe_q8_tp8`（TP8 attention + DCP8 indexer）、`ia_moe_q8_tp7`（TP7 attention + rank 0 indexer，带 lookahead）；三者均使用 TP8 MoE。8 卡 draft 也放在这里，另有三个多请求目录（每次调用 2 .. 64 个请求）：`ia_moe_q8_tp7_batch`（TP7 stack）、`head_verify_q8_tp8_batch`（verify head）与 `dspark_draft_tp8_batch`（草稿），以及 `ia_moe_q8_tp7_paged`（在多请求 stack 分页 pool 上服务单个请求的 TP7 stack）。
- `runtime/`、`head_verify_q8/`、`_build.py`：两种拓扑共用的引擎、verify head 与构建支持。

新增调用使用下面带拓扑的路径。旧包与 `.interface` 导入在 0.1.x 保留为兼容别名，与新路径共享同一模块、类对象，不复制 CUDA 源码。


[English](README.md)

## 功能

`inference.high_tps.msa_v2` 为 M4 模型（batch 1，多请求模块为 2 .. 64 个请求；BF16 层边界；注意力投影、稠密 FFN 与共享专家为 MXFP8，第 4..67 层稀疏层的路由专家为 NVFP4 W4A4）提供解码模块与 runtime，支持两种拓扑：

- **TP16** 使用同一 NVLink fabric 内的 16 张 SM103（GB300）GPU。`tp16/` 模块用于该拓扑，runtime 支持普通单 token 解码和 MTP。
- **8 rank** 使用同一 NVLink 节点内的 8 张 SM103（B300）GPU。`tp8/` 模块用于该拓扑，runtime 支持 MTP。默认采用 DCP8 + TP8，attention K 和 index cache 按 16-token block 分片，MoE 使用 TP8。

两个拓扑共用 `head_verify_q8` 模块，分别使用 `HeadVerifyDecodeTp16Wrapper` 和 `HeadVerifyDecodeTp8Wrapper`。

八个 rank 时，[`ia_moe_q8_tp8`](tp8/ia_moe_q8_tp8/README.zh-CN.md) 提供复制 K cache 的路径：attention 为 TP8，indexer 保持 DCP8，FFN/MoE 保持 TP8。用 `EngineConfig(attention_parallel="tp8")` 选择，默认路径不变。

独立 indexer 方案 [`ia_moe_q8_tp7`](tp8/ia_moe_q8_tp7/README.zh-CN.md) 使用 `attention_parallel="tp7_index1"`：rank 0 做 indexer，rank 1–7 做 attention，八卡共同做 MoE。调度与 lookahead 保持在 Python；中间层消费者直接读取 MoE packet。

多请求模块 [`ia_moe_q8_tp7_batch`](tp8/ia_moe_q8_tp7_batch/README.zh-CN.md)、[`head_verify_q8_tp8_batch`](tp8/head_verify_q8_tp8_batch/README.zh-CN.md) 与 [`dspark_draft_tp8_batch`](tp8/dspark_draft_tp8_batch/README.zh-CN.md) 在同一 8 rank 组上每次调用服务 2 .. 64 个请求（每请求 8 行），请求表与分页缓存位于 device 内存。runtime 不使用它们；单请求的步使用单请求模块，在多请求 stack 的 pool 上使用 [`ia_moe_q8_tp7_paged`](tp8/ia_moe_q8_tp7_paged/README.zh-CN.md)。


每个模块在每个 rank 上每次调用只需一次 `run()`（一次 kernel launch，或一小段固定的依赖 launch 链），跨 rank 的 reduce-scatter / all-gather 在 kernel 内部完成，不依赖 NCCL 集合通信。所服务的模型、两种拓扑的切分、解码步与模块一览定义见 [E2E_DEFINITIONS.zh-CN.md](E2E_DEFINITIONS.zh-CN.md)。

runtime 解码步使用的模块：

- `inference.high_tps.msa_v2.tp16.ia_moe_q8_stack`（16 rank）：一次调用完成 8 个 token 的连续稀疏解码层。对每层先运行 indexer + 注意力半层，再运行 MoE 半层（第 4..67 层为 NVFP4 路由专家；第 0..3 层以 MXFP8 专家形式运行其稠密 FFN）；在层间传递索引前瞻残差环，并把所列层之后的残差流写成捕获行（草稿的特征行）。每个 rank 写出完整的最后一层 `hidden_states`、`residual_out`、`output`、`route_ids` 与 `attn_out`。
- `inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8`（8 rank）：同一个 8 token 层 stack，`run()` 参数与 `ia_moe_q8_stack` 相同（`past` 为 int32 [1] 设备字）。每个 rank 运行每层的 16 个 query 头与 2 个索引头；每层 K 与索引 cache 的第 `b` 块（16 个 token）位于 rank `b % 8` 的本地块槽 `b // 8`；top-128 块选择在各 rank 的块上计算，并在所有 rank 上合并为同一集合；MoE 半层每个 rank 持有 5120 宽中间维中的 640 宽切片。每个 rank 写出完整的最后一层输出。
- `inference.high_tps.msa_v2.tp16.ia_moe_q1_stack`（16 rank）：同一层 stack 的单 token 形态（普通解码步）；张量为 [1, 7168]。
- `inference.high_tps.msa_v2.tp16.dspark_draft`（16 rank）：5 层 DSpark 草稿模型。
  - `commit` 由目标模型的特征行写出草稿的上下文 K / V。
  - `draft` 在一个 anchor token 之后产生 7 个草稿 id：7 个块行、2048 键窗口内的注意力、带 Markov 修正的 lm_head。
  - `run_step` 从验证步的设备字完成 commit + draft，可被 CUDA Graph 捕获。
  - 每个 rank 返回相同的 id。
- `inference.high_tps.msa_v2.tp8.dspark_draft_tp8`（8 rank）：同一草稿模型与同样的调用，运行在 8 个 rank 上（每个 rank 16 个 query 头、2560 个 FFN 通道、25008 个词表行）。
- `inference.high_tps.msa_v2.head_verify_q8`：验证步 head，每种组大小一个类（`HeadVerifyDecodeTp16Wrapper`：每个 rank 持有 200064 行 `lm_head` 中的 12504 行分片；`HeadVerifyDecodeTp8Wrapper`：25008 行分片）。对 8 行做 final Gemma RMSNorm，与本 rank 的分片计算 BF16 logits，把各行 argmax 跨 rank 合并为全局 argmax，并对草稿 token 运行 greedy 接受链（可用设备字覆盖接受长度）。每个 rank 写出完整的 `target_predict`、`accept_len`、`hidden_norm` 与 `top_logit`。
- `inference.high_tps.msa_v2.tp16.head_draft_q1`（16 rank）：单行 head。对设备字 `row_sel` 选中的 `x` 行做 final Gemma RMSNorm，与本 rank 的 lm_head 分片计算 BF16 logits，并把 argmax 跨 rank 合并为全局 argmax。每个 rank 写出完整的 `token`、`hidden_norm` 与 `top_logit`。

逐层模块（16 rank）：

- `inference.high_tps.msa_v2.tp16.indexer_attention`：一个层的稀疏注意力半层，8 个 token。
  - rank 0 为 indexer：16 个索引头；压缩的 NVFP4 索引缓存，每个 16 token 块 4 个质心行，外加 BF16 [32, 128] 的环；精确 top-128 块选择；可选的独立前瞻输入。
  - rank 1..15 运行稀疏注意力：E4M3 K cache 追加、按所选块的注意力、MXFP8 o_proj。
  - 每个 rank 写出完整的 `attn_out` 与 `residual_out`。
- `inference.high_tps.msa_v2.tp16.indexer_attention_q1`：同一半层的单 token 形态，权重契约相同；张量为 [1, 7168]。
- `inference.high_tps.msa_v2.tp16.moe_mxfp8_q8`：稀疏层 MoE 半层的 MXFP8 形态（第 0..3 层的逐层形态，这些层的稠密 FFN 以 MXFP8 专家运行；见 [E2E_DEFINITIONS.zh-CN.md](E2E_DEFINITIONS.zh-CN.md) 1.2 节）：Gemma RMSNorm、BF16 router + 偏置、sigmoid top-4 路由、MXFP8 路由专家与 MXFP8 共享专家（5120 宽中间维中 rank 本地的 320 宽切片）。每个 rank 写出完整的 `hidden_states`、`residual_out`、`output` 与 `route_ids`。
- `inference.high_tps.msa_v2.tp16.moe_mxfp8_q1`：同一 MoE 半层的单 token 形态；张量为 [1, 7168]，`route_ids` 为 [1, 4]。
- `inference.high_tps.msa_v2.tp16.dense_attention_q8` / `dense_attention_q1`：稠密注意力层的注意力半层，8 个 token / 单 token：每个 rank 8 个 query 头与复制的单个 K / V 头，E4M3 K 与 V cache，稠密因果注意力，MXFP8 o_proj。
- `inference.high_tps.msa_v2.tp16.dense_mlp_q8` / `dense_mlp_q1`：稠密层的 MLP 半层，8 个 token / 单 token：Gemma RMSNorm，本 rank 在 14336 宽中间维中 896 宽切片的 MXFP8 gate / up 与 down 投影，SwiGLU。
- `inference.high_tps.msa_v2.tp16.nextn_glue_q8` / `nextn_glue_q1`：NextN 胶合层，8 行 / 单行：各 id 的 embedding 行（位置 0 处为零）、两个 Gemma RMSNorm、本 rank 448 个输出行上的 eh_proj 投影，以及 all-gather。每个 rank 写出完整的 `h`。

Runtime：

- `inference.high_tps.msa_v2.runtime`：`DecodeEngine`，配合 `EngineConfig`、`GenerationConfig`、`AcceptancePolicy` 与 `PreshardedWeights`。
  - `EngineConfig.world_size`（16 或 8）选择进程组。它读取该组的预分片权重，构建 yarn RoPE 表、cache 与设备步控制，并捕获各步 graph。
  - 它以两种模式做 greedy 生成：`mtp`，设备常驻的验证 / 草稿循环（16 rank：`ia_moe_q8_stack` + `HeadVerifyDecodeTp16Wrapper` + `dspark_draft`；8 rank：`ia_moe_q8_dcp8` + `HeadVerifyDecodeTp8Wrapper` + `dspark_draft_tp8`），以及 `plain`（仅 16 rank：`ia_moe_q1_stack` + `head_draft_q1`）。
  - 每组连续步只回读一次输出 id。

runtime 的解码步使用各 stack、草稿与两个 head。逐层稀疏模块是 16 rank stack 的逐层形态：`indexer_attention` / `indexer_attention_q1` 对应每一层的注意力半层，`moe_mxfp8_q8` / `moe_mxfp8_q1` 对应 MXFP8 路由专家层（所服务模型的第 0..3 层）的 MoE 半层；第 4..67 层的 NVFP4 路由专家没有逐层模块。稠密注意力、稠密 MLP 与 NextN 胶合层模块不被 runtime 使用（见 [E2E_DEFINITIONS.zh-CN.md](E2E_DEFINITIONS.zh-CN.md) 3.3 节）。每个模块的输出在所有 rank 上逐位一致。

## 安装与依赖

- PyTorch（带 CUDA 与 NCCL backend），并已初始化 world size 为 16（TP16）或 8（DCP8 + TP8）的默认 `torch.distributed` 进程组。
- 所有模块均要求 CUDA Toolkit 13.4 或更高版本，JIT 编译目标为 `sm_103a`。
- TP16：同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 152 个 SM；每个节点上的 `nvidia-imex` 守护进程健康且节点列表一致。
- DCP8 + TP8：单节点内以 NVLink 互联的 8 张 SM103（B300）GPU，对端内存通过 CUDA IPC 映射（无 IMEX fabric），每张至少 148 个 SM（`ia_moe_q8_dcp8` 与 `HeadVerifyDecodeTp8Wrapper`；`dspark_draft_tp8` 单独只需至少 143 个）。任一 rank 的设备 SM 不足时，它们的 `plan()` 在所有 rank 上一起报错。
- runtime 读取 `safetensors` 文件（`pip install .[runtime]`）。
- 无其他安装步骤：仓库只需能从根目录导入；`import inference.high_tps.msa_v2` 不编译任何内容。扩展在首次 `plan()` 时 JIT 编译；缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

| 模块 | 类 | 方法 | 文档 |
| --- | --- | --- | --- |
| `inference.high_tps.msa_v2.tp16.ia_moe_q8_stack` | `IaMoeStackDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [ia_moe_q8_stack/README.zh-CN.md](tp16/ia_moe_q8_stack/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8` | `IaMoeStackDecodeTp8Wrapper` | `plan(...)` / `run(...)` / `close()` | [ia_moe_q8_dcp8/README.zh-CN.md](tp8/ia_moe_q8_dcp8/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.ia_moe_q1_stack` | `IaMoeStackDecodeQ1Tp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [ia_moe_q1_stack/README.zh-CN.md](tp16/ia_moe_q1_stack/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.dspark_draft` | `DSparkDraftDecodeTp16Wrapper` | `plan(...)` / `reset()` / `commit(...)` / `draft(...)` / `bind_step(...)` / `run_step(...)` / `close()` | [dspark_draft/README.zh-CN.md](tp16/dspark_draft/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp8.dspark_draft_tp8` | `DSparkDraftDecodeTp8Wrapper` | `plan(...)` / `reset()` / `commit(...)` / `draft(...)` / `bind_step(...)` / `run_step(...)` / `close()` | [dspark_draft_tp8/README.zh-CN.md](tp8/dspark_draft_tp8/README.zh-CN.md) |
| `inference.high_tps.msa_v2.head_verify_q8` | `HeadVerifyDecodeTp16Wrapper`（16 rank）、`HeadVerifyDecodeTp8Wrapper`（8 rank） | `plan(...)` / `run(...)` / `close()` | [head_verify_q8/README.zh-CN.md](head_verify_q8/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch` | `IaMoeStackTp7BatchWrapper`（`BatchRequests`） | `plan(...)` / `run(...)` / `close()` | [ia_moe_q8_tp7_batch/README.zh-CN.md](tp8/ia_moe_q8_tp7_batch/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged` | `IaMoeStackTp7PagedWrapper`（`BatchRequests`） | `plan(...)` / `run(...)` / `close()` | [ia_moe_q8_tp7_paged/README.zh-CN.md](tp8/ia_moe_q8_tp7_paged/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch` | `HeadVerifyDecodeTp8BatchWrapper` | `plan(...)` / `run(...)` / `close()` | [head_verify_q8_tp8_batch/README.zh-CN.md](tp8/head_verify_q8_tp8_batch/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch` | `DSparkDraftDecodeTp8BatchWrapper` | `plan(...)` / `reset()` / `commit(...)` / `draft(...)` / `bind_step(...)` / `run_step(...)` / `close()` | [dspark_draft_tp8_batch/README.zh-CN.md](tp8/dspark_draft_tp8_batch/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.head_draft_q1` | `HeadDraftDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [head_draft_q1/README.zh-CN.md](tp16/head_draft_q1/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.indexer_attention` | `IndexerAttentionDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [indexer_attention/README.zh-CN.md](tp16/indexer_attention/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.indexer_attention_q1` | `IndexerAttentionDraftDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [indexer_attention_q1/README.zh-CN.md](tp16/indexer_attention_q1/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.moe_mxfp8_q8` | `MoeMxfp8DecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [moe_mxfp8_q8/README.zh-CN.md](tp16/moe_mxfp8_q8/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.moe_mxfp8_q1` | `MoeMxfp8DraftDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [moe_mxfp8_q1/README.zh-CN.md](tp16/moe_mxfp8_q1/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.dense_attention_q8` | `DenseAttentionDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [dense_attention_q8/README.zh-CN.md](tp16/dense_attention_q8/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.dense_attention_q1` | `DenseAttentionDecodeQ1Tp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [dense_attention_q1/README.zh-CN.md](tp16/dense_attention_q1/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.dense_mlp_q8` | `DenseMlpDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [dense_mlp_q8/README.zh-CN.md](tp16/dense_mlp_q8/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.dense_mlp_q1` | `DenseMlpDecodeQ1Tp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [dense_mlp_q1/README.zh-CN.md](tp16/dense_mlp_q1/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.nextn_glue_q8` | `NextnGlueDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [nextn_glue_q8/README.zh-CN.md](tp16/nextn_glue_q8/README.zh-CN.md) |
| `inference.high_tps.msa_v2.tp16.nextn_glue_q1` | `NextnGlueDraftDecodeTp16Wrapper` | `plan(...)` / `run(...)` / `close()` | [nextn_glue_q1/README.zh-CN.md](tp16/nextn_glue_q1/README.zh-CN.md) |
| `inference.high_tps.msa_v2.runtime` | `DecodeEngine`（`EngineConfig`、`GenerationConfig`、`AcceptancePolicy`、`PreshardedWeights`） | `plan(...)` / `capture()` / `prefill(...)` / `decode(...)` / `generate(...)` / `close()` | [runtime/README.zh-CN.md](runtime/README.zh-CN.md) |

所有模块共享同一生命周期：

- `plan()` 是集合调用：打包权重、交换跨 rank 通信内存并同步 GPU，因此必须在 CUDA Graph 捕获之外调用。
- `run()` 在当前 stream 上发出 launch，不做 host-device 同步。传入预分配输出时不分配任何内存，此时可被 CUDA Graph 捕获。`dspark_draft` 与 `dspark_draft_tp8` 的 `commit()`、`draft()` 与 `run_step()` 遵循同一规则；`bind_step()` 在捕获之外一次性绑定验证步的设备字。
- `close()` 是集合调用且幂等。
- 任何权重变化后（或对带 cache 的模块改变 `cache_capacity` 后），先 `close()` 再重新 `plan()`。

`moe_mxfp8_q8.run()` 紧跟同一层的 `indexer_attention.run()` 在同一 stream 上发出；它的 launch 是注意力 launch 的 programmatic dependent（见 [moe_mxfp8_q8/README.zh-CN.md](tp16/moe_mxfp8_q8/README.zh-CN.md)）。`DecodeEngine.plan()` 与 `capture()` 对每种进程配置（模式、权重、最大上下文）只运行一次；`generate()` 回放已捕获的 graph。

## 数据契约

各模块张量的 dtype、shape 与布局见公开接口表中的模块 README。

层边界为 BF16 [8, 7168]（单 token 形态为 [1, 7168]）。注意力半层的 `attn_out` / `residual_out` 直接作为同 token 数的 MoE（或稠密 MLP）半层的两个位置参数；各 stack 在内部逐层传递这一边界。

固定几何：

- 公共：H = 7168，world = 16（TP16）或 8（DCP8 + TP8）。以下每个 rank 的数值为 16 rank 的数值；8 rank 的数值见最后一项。
- 稀疏注意力：D = 256、V = 192、64 个 RoPE 维、16 token 块、TopK = 128 块、16 个维度 128 的索引头。
- MoE：E = 384、top-4，路由与共享专家 F = 5120（每个 rank 320）；NVFP4 路由专家的尺度块为 16 元素（沿 7168 宽隐藏维 448 块，沿本 rank 的 320 宽切片 20 块），MXFP8 专家与共享专家的尺度组为 32 元素（沿隐藏维 224 组，沿切片 10 组）。
- Head：V = 200064（每个 rank 12504 行）。
- DSpark 草稿：
  - 5 层、7 个块行；
  - 每个 rank 8 个 256 维 query 头与一个复制的 KV 头；
  - FFN 20480（每个 rank 1280），2048 键窗口；
  - 每个 rank 的 `fc` 为 [448, 35840]，`markov_w2` 为 [12504, 256]；
  - 与目标模型共享 embedding 表、lm_head 分片与 RoPE 表。
- 稠密注意力：V = 256，每个 rank 8 个 query 头，一个复制的 K / V 头。
- 稠密 MLP：F = 14336（每个 rank 896）。
- NextN 胶合层：K = 14336（每个 rank 448 个 eh_proj 输出行），读取任意行数的复制 embedding 表。
- 8 rank（DCP8 + TP8）：
  - 稀疏注意力：每个 rank 16 个 query 头与 2 个索引头；K 与索引 cache 的第 `b` 块位于 rank `b % 8` 的本地块槽 `b // 8`；
  - MoE：每个 rank F = 640（沿本 rank 切片 40 个 NVFP4 尺度块、20 个 MXFP8 组）；
  - Head：每个 rank 25008 行；
  - DSpark 草稿：每个 rank 16 个 query 头、FFN 2560，`fc` 为 [896, 35840]，`markov_w2` 为 [25008, 256]。

这些值背后的模型配置见 [E2E_DEFINITIONS.zh-CN.md](E2E_DEFINITIONS.zh-CN.md)。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric）；DCP8 + TP8 形态在 8 x B300（SM103，148 SM，单节点，CUDA IPC）上验证。
- 只编译 `sm_103a`；没有 SM100 / B200 实现，**B200 未验证**。
- world size 为 16 或 8，几何固定如上。8 rank 形态只有 MTP 验证 / 草稿路径（`ia_moe_q8_dcp8`、`HeadVerifyDecodeTp8Wrapper`、`dspark_draft_tp8`）：runtime 在 8 rank 上只运行 `mtp` 模式，单 token stack、单行 head 与逐层模块只有 16 rank 形态。除多请求模块外，不支持其他 batch / token 数：stack 与稀疏、稠密半层有 8 token 与单 token 两种形态，验证 head 只有 8 token 形态，单行 head 只有单行形态，NextN 胶合层有 8 行与单行两种形态。
- runtime 每次只解码一个请求，且只支持 greedy。多请求模块（8 rank，每次调用 2 .. 64 个请求，每请求 8 行）在 8 x B300 上验证，runtime 不调用它们。

## 用法示例

Runtime（每个 GPU 一个进程，在 `torchrun` 下运行，`torch.distributed` 已用 NCCL 初始化；`weights_dir` 为同一组大小的预分片）：

```python
from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig, GenerationConfig, PreshardedWeights

world_size = 16  # 单节点 8 x B300 时为 8（仅 MTP 模式）
cfg = EngineConfig(mode="mtp", max_context=16384, world_size=world_size)
engine = DecodeEngine(cfg, rank, device)
engine.plan(PreshardedWeights(weights_dir, rank, device, cfg.model, draft_dir=draft_dir, world_size=world_size))
engine.capture()
out = engine.generate(prompt_ids, GenerationConfig(max_new_tokens=512, eos_token_ids=(200020,)))
engine.close()
```

逐层模块（16 rank，所有 rank 调用顺序相同）：

```python
# 稀疏层：先 indexer + 注意力半层，再 MoE 半层
attn = indexer_attention.run(x, residual, past=past, past_max=past_max, positions=positions, rope=rope,
                cache=cache if rank else None,
                idx_cache=idx_cache if rank == 0 else None,
                idx_cache_scales=idx_cache_scales if rank == 0 else None,
                idx_tail=idx_tail if rank == 0 else None,
                idx_force_begin=1, idx_force_end=9,
                attn_out=attn_out, residual_out=attn_residual)
moe_out = moe.run(attn.attn_out, attn.residual_out,
                  hidden_states=hidden, residual_out=res_out, output=layer_out, route_ids=ids)
# 下一层读取 x = moe_out.hidden_states，residual = moe_out.residual_out

# 最后一层之后：验证步 head 读取层边界与草稿 token
head_out = head.run(moe_out.hidden_states, moe_out.residual_out, draft_tokens, accept_override,
                    target_predict=predict, accept_len=accept, hidden_norm=hnorm, top_logit=top)
```

完整的每步序列（节点、graph、prefill）见 [E2E_DEFINITIONS.zh-CN.md](E2E_DEFINITIONS.zh-CN.md)；完整的 `plan()` 示例见各模块 README。

## 测试与 Benchmark

测试及其运行方式见 `tests/inference/high_tps/msa_v2/README.zh-CN.md`：

```bash
# 4 节点 x 4 GPU：在每个节点上运行同一命令（node-rank 0..3，节点 0 为 rendezvous 主机）
torchrun --nnodes=4 --nproc-per-node=4 --node-rank=<0..3> \
  --rdzv-backend=c10d --rdzv-endpoint=<node0>:29500 \
  -m pytest tests/inference/high_tps/msa_v2 --high-tps-perf -q -s -p no:cacheprovider
# 一台可见 16 张 GPU 的主机
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2 --high-tps-perf -q -s -p no:cacheprovider
# 单节点 8 GPU：8 rank 测试
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2 -k tp8 --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

Runtime benchmark（作业的 world size 选择进程组；`--weights` 为该组大小的预分片）：

```bash
# 4 节点 x 4 GPU
torchrun --nnodes=4 --nproc-per-node=4 --node-rank=<0..3> \
  --rdzv-backend=c10d --rdzv-endpoint=<node0>:29500 \
  -m benchmarks.inference.high_tps.msa_v2.runtime.benchmark \
  --mode mtp --weights <preshard-dir> --draft <draft-dir> --prompts <prompts.json> \
  --max-new 512 --max-context 16384 [--accept-length 3.3] --out <result.json>
# 单节点 8 GPU
torchrun --standalone --nproc-per-node=8 \
  -m benchmarks.inference.high_tps.msa_v2.runtime.benchmark \
  --mode mtp --weights <8-rank-preshard-dir> --draft <draft-dir> --prompts <prompts.json> \
  --max-new 512 --max-context 16384 [--accept-length 3.3] --out <result.json>
```
