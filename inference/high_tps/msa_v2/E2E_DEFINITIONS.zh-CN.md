# High-TPS 解码步的端到端定义，TP16 与 DCP8 + TP8（`inference.high_tps.msa_v2`）

[English](E2E_DEFINITIONS.md)

本文档规定 `inference.high_tps.msa_v2` 的各模块与 runtime 端到端实现的内容：所服务的模型配置（第 1 节）、各组件的 TP16 切分（第 2 节）、runtime 组成的两种解码步——DSpark MTP 步与普通单 token 步（第 3 节）、模块一览（第 4 节）、kernel 之外的算子与设备可读的步 ABI（第 5 节），以及单节点 8 张 B300 GPU 上 DCP8 注意力 + TP8 MoE 的 8 rank 形态（第 6 节）。第 2 至 5 节描述 16 rank 形态；第 6 节说明 8 rank 形态的不同之处。各模块的张量契约、数值口径与用法见 [README.zh-CN.md](README.zh-CN.md) 链接的模块 README。

记号：`B` 表示舍入到 BF16，`RN` 表示 FP32 舍入，`Norm(z, gamma) = z / sqrt(mean(z^2) + 1e-6) * (1 + gamma)` 为 Gemma RMSNorm。对解码层 `L`，`X_L` 是进入该层的残差流（注意力半层的 `residual_out`），`Y_L = attn_out_L + X_L` 是进入 FFN norm 的残差流（MoE 半层的 `residual_out`），`X_(L+1) = hidden_states_L + Y_L` 是该层之后的残差流。

## 1. 所服务的模型配置

### 1.1 目标模型

| 字段 | 取值 | 实现位置 |
| --- | --- | --- |
| 解码层 | 68 层；每层都是稀疏注意力（indexer + 块稀疏注意力）；第 0..3 层为稠密 FFN，第 4..67 层为 MoE | `ia_moe_q8_stack`、`ia_moe_q1_stack`（一次调用覆盖全部 68 层） |
| 隐藏维 H | 7168（每行 224 个 32 宽 MXFP8 组，或 448 个 16 宽 NVFP4 块） | 所有模块 |
| 注意力头 | 128 个 query 头、1 个 KV 头、头维 256 | rank 0 承担 indexer；rank 1..8 各承担 9 个 query 头，rank 9..15 各 8 个（8 x 9 + 7 x 8 = 128） |
| Value | V = 192 = K[64:256]：value 与 key 共享并去掉旋转部分；只缓存 K | 注意力半层：E4M3 K cache，`wo` 的输入宽度为 `heads x 192` |
| RoPE | 维 [0, 64) 以 NeoX 配对（j, j + 32）旋转，[64, 256) 不旋转；theta 500000；yarn：factor 48、原始上下文 24576、beta_fast 32、beta_slow 1、mscale 1 | `runtime.rope`：FP32 表 [rows, 64] = [cos32 \| sin32]（第 5 节） |
| 归一化 | RMSNorm，eps 1e-6，Gemma 形式（gamma 以 `1 + gamma` 作用） | 所有模块的每个 norm |
| Q / K norm | Q 与 K 的逐头 RMSNorm（gamma [256]）；索引 Q / K 的逐头 norm（gamma [128]） | 注意力半层 |
| 注意力输出门 | 无 | - |
| Indexer | 16 个维度 128 的索引头；16 token 的块；可见块不超过 128 个时全部选中，否则恰好选 128 个；强制窗口：第一个块与最后 9 个可见块（含 token 自身所在块）；其余按块分数选取，分数相同取较小块 id | 注意力半层，rank 0：`idx_force_begin = 1`、`idx_force_end = 9` |
| 索引 K 压缩 | softmax 池化：每个 16 token 块存为 4 个质心行，每行对应 4 个连续 token 的窗口；窗口权重为 `softmax(<k_j, u> / sqrt(128))`，`u` 为该层的压缩 query（BF16 [128]）；质心舍入一次到 BF16 后以 NVFP4（E2M1 码、E4M3 16 元素组尺度）存储；最近 32 个位置的原始旋转索引 K 行保存在一个 BF16 环中 | 注意力半层，rank 0：`idx_cache`、`idx_cache_scales`、`idx_tail`、`idx_compress_query` |
| 块分数 | FP16 值 `F16(clamp(RN(m x c), -65504, 65504))`，`c = RN(RN(128^-0.5) x RN(log2 e))`（与生产 FP16 indexer 的分数相同；8 rank 栈保留 FP32 分数 `RN(m x RN(1 / sqrt(128)))`，见第 6 节），`m` 为 `<q_h, c>` 在该块 4 个质心行 `c` 与 16 个索引头 `h` 上的最大值，`q_h` 为头 `h` 解码后的 NVFP4 索引 Q 行，`c` 为解码后的质心行：每个乘积 `code x scale x code x scale` 精确，128 个乘积以 FP32 累加（顺序不作规定）；无 LSE 项 | 注意力半层，rank 0 |
| 索引前瞻 | 距离 D = 2、起始层 S = 2、来源 `ffn`：第 L >= 2 层的 indexer 读取 `Norm(Y_(L-2), input_gamma_L)` 代替自身的归一化输入；第 0、1 层读取自身输入；注意力始终读取自身输入 | 各 stack 的残差环，D + 1 = 3 个槽（`lookahead_distance = 2`、`lookahead_source = "ffn"`） |
| MoE | E = 384 个路由专家（NVFP4 W4A4，1.4 节）、top-4、1 个共享专家（MXFP8）；路由专家与共享专家的中间维 F 均为 5120 | 各 stack 的 MoE 半层 |
| Router | sigmoid 分数 `p`；选择键 `p + bias`（FP32 偏置 [384]，只进入选择键）；路由权重 `RN(p / 所选四个 p 之和) x 2.0`，FP32 | MoE 半层 |
| 激活 | SwiGLU-OAI：`a = g sigmoid(1.702 g) (u + 1)`，`g = min(gate, 7)`，`u = clamp(up, -7, 7)` | MoE 半层（稠密 FFN 同此，见 1.2 节） |
| 第 0..3 层稠密 FFN | 中间维 20480，SwiGLU-OAI | 以专家 0..3 在 MoE 半层上运行（1.2 节）；展开由 `runtime.weights` 完成 |
| 词表 | V = 200064（每个 rank 12504 行，为 64 的倍数，无填充行） | `head_verify_q8`、`head_draft_q1`、`dspark_draft` |
| Embedding 与 lm_head | 不共享：BF16 embedding 表 [200064, 7168] 与独立的 BF16 lm_head | embedding gather（第 5 节）、各 head |
| 权重格式 | MXFP8（E4M3 载荷 [N, K] + 每 32 个 K 元素一个 UE8M0 尺度）用于 Q / K / O 与索引 Q / K 投影、共享专家以及第 0..3 层的稠密 FFN；第 4..67 层的路由专家为 checkpoint 原有的 NVFP4（E2M1 码，每字节两个，+ 每 16 个 K 元素一个 E4M3 尺度 + 每个专家 gate 与 up 一个、down 一个 FP32 全局尺度）；lm_head、embedding、router 与各 gamma 为 BF16；router 偏置为 FP32 | 每个 `plan()` |
| 激活量化 | 每个 MXFP8 投影的输入按 32 元素组量化（UE8M0 尺度、E4M3 载荷）；每个 token、每个头经 RoPE 的索引 Q 行以全局尺度 1 量化为 NVFP4（每 16 个连续维度一个尺度 `E4M3(RN(amax x RN(1 / 6)))`、E2M1 码、尺度为零的组码全为 0：与质心行同一套编码）；NVFP4 路由专家的输入量化为 NVFP4（一个 FP32 行尺度 `RN(amax x RN(1 / 2688))`、每 16 个值一个 E4M3 尺度、E2M1 码）：MoE 输入行每个 token 在其 7168 个值上用逐 token 行尺度量化一次，激活 `h` 按（token，专家）在本 rank 的 320 宽切片上用 checkpoint 的逐专家静态尺度量化（1.4 节） | 所有模块 |
| 层边界 | BF16 [Q, 7168]，Q = 8（验证）或 Q = 1（普通步） | 所有模块 |
| 请求 | batch 1，greedy 解码 | runtime |

### 1.2 第 0..3 层稠密 FFN 作为 MoE 专家

第 0..3 层的 20480 宽稠密 FFN 通过各 stack 的 MoE 半层运行。中间维切成 4 个 5120 通道的块 `c = 0..3`，块 `c` 即专家 `c`：rank `r` 持有 gate / up 的行 `[5120 c + 320 r, 5120 c + 320 r + 320)` 以及 down 的相同列（除下述尺度加一外，均为 checkpoint 张量的字节切片）。router 权重为零，选择偏置在专家 0..3 上为 1、其余为 0，专家 0..3 的每个 down 尺度字节加一（多乘一个 2 的幂），专家 4..383 与共享专家为零，MoE 的 norm gamma 取该层的 post-attention gamma。

结果等于稠密 FFN 的原因：

- **分解。** 激活对每个中间通道独立作用，因此 `FFN(x) = 对 c 求和 down_c(act(gate_c x, up_c x))`。中间维的每个 32 元素组都落在同一个块、同一个 rank 切片之内（5120 与 320 都是 32 的倍数），因此激活量化看到的组与 20480 宽的整行完全相同。
- **路由。** router 为零时 logit 为 0，每个专家的 `p = sigmoid(0) = 0.5` 精确成立。选择键 `p + bias` 在专家 0..3 上为 1.5、在其余专家上为 0.5，所以 top-4 为 {0, 1, 2, 3}。每个路由权重为 `RN(0.5 / 2.0) x 2.0 = 0.5`，精确成立。
- **尺度。** 尺度字节加一使专家 0..3 的每个反量化 down 权重乘以 2，因而 down 投影的每个 FP32 乘积与部分和都精确加倍。乘 2 与乘 0.5 在 FP32 与 BF16 中精确，且与舍入可交换（不进入溢出与次正规范围时），所以专家 `c` 的加权输出 `0.5 x B(2 s_c)` 与块输出 `B(s_c)` 逐位相等。这要求加一之前每个 down 尺度字节都小于 255；所服务的 checkpoint 满足这一点，分片转换也会检查。
- **其余。** 全零的共享专家贡献恰为零，全零的专家永远不会被选中。

因此该层计算的就是稠密 FFN，舍入点为 MoE 半层 MXFP8 形态的舍入点（见 [moe_mxfp8_q8/README.zh-CN.md](tp16/moe_mxfp8_q8/README.zh-CN.md)）：每个块的输出舍入一次到 BF16，四个块的输出再以 FP32 求和。

### 1.3 DSpark 草稿模型

| 字段 | 取值 | 实现位置 |
| --- | --- | --- |
| 解码层 | 5 层，每层为注意力 + 稠密 FFN | `dspark_draft` |
| 注意力 | 128 个 query 头、1 个 KV 头、头维 256、value 维 256；维 [0, 64) 的 RoPE 取自目标模型的表；逐头 Gemma Q / K norm；块内非因果；滑动窗口 2048：块内各行关注键 `[kv_len - 2048, kv_len)`，`kv_len = P + 7` | ATTN launch |
| FFN | 中间维 20480，SwiGLU-OAI（alpha 1.702、limit 7） | FFN launch |
| 归一化 | Gemma RMSNorm，eps 1e-6（input、post-attention、final、hidden norm） | 每个草稿 launch |
| 草稿块 | 7 个 query 行：anchor token 与 6 个 mask token，位置 `P .. P + 6`；mask token id 为草稿配置中的 `dspark_noise_token_id`（200058） | 第 0 层的 ATTN launch |
| 特征行 | 目标模型第 4、19、35、51、67 层之后的残差流（stack 的捕获行 `aux`），按此顺序拼接为每个 token 35840 个值 | `ia_moe_q8_stack` 写入，COMMIT 读取 |
| 上下文 K / V | `h = Norm(fc(特征行), hidden_norm)`，`fc` 为 BF16 [7168, 35840]；每层 `K = RoPE(Norm(k_proj h, k_norm))`、`V = v_proj h`，以 BF16 存于该 token 的位置 | COMMIT launch |
| Head | 第 `i = 0..6` 行的基础 logits `base_i = B(lm_head h_i)` 取自目标模型的 lm_head 分片；秩 256 的 vanilla Markov 修正，`markov_w1`、`markov_w2` [200064, 256]：`d_(i+1) = argmax B(base_i + B(markov_w2 markov_w1[prev_i]))`，`prev_0` = anchor，`prev_i = d_i`；最大值相同时取最小 id | HEAD launch |
| 与目标模型共享 | embedding 表、lm_head 分片、RoPE 表 | `dspark_draft.plan()` 原地读取 |
| 权重格式 | q / k / v / o 与 gate / up / down 为 MXFP8（输入按 32 元素组量化）；`fc`、各 norm 与 Markov head 为 BF16 | `dspark_draft.plan()` |
| 每步 token | 7 个草稿 token；验证宽度 8（anchor + 7） | 3.1 节 |

### 1.4 第 4..67 层的 NVFP4 路由专家

第 4..67 层的路由专家按 checkpoint 原有的 NVFP4 格式服务：E2M1 码（每字节两个）、归约维上每 16 个元素一个 E4M3 块尺度，以及每个专家 gate 与 up 共用一个 FP32 全局尺度（所服务的 checkpoint 中两者的全局尺度相等）、down 一个全局尺度。进入它们的激活在 kernel 内量化为 NVFP4（W4A4）。在 `B` 与 `RN` 之外：`E4M3(v)` 为就近偶数舍入到 E4M3 值、饱和于 448，`E2M1(v)` 为就近舍入到 E2M1 值（并列时取偶数码）、绝对值饱和于 6，`inv(v) = min(RN(1 / v), FLT_MAX)`，`v = 0` 时为 0。对一个 token（其 BF16 MoE 输入行为 `n = B(Norm(Y_L, norm_weight))`）及其被选专家之一 `e`，rank `r` 持有每个专家中间维的行 `[320 r, 320 r + 320)`：

| 步骤 | 定义 |
| --- | --- |
| 输入量化 | `n` 每个 token 量化一次、由其四个专家共用：行尺度 `s = RN(amax x RN(1 / 2688))`，`amax` 为 7168 个值中最大的 `\|n\|`；每 16 个值一块，块尺度 `SF_b = E4M3(RN(RN(bmax_b x RN(1 / 6)) x inv(s)))`，`bmax_b` 为该块最大的 `\|n\|`（`bmax_b = 0` 时为 0）；码 `E2M1(RN(n x inv(RN(SF_b x s))))`；尺度为 0 的块解码为 0 |
| 权重 | gate 或 up 的元素值为 `code_w x SF_w x RN(1 / gate_up_global[e])`（`code_w` 为 E2M1 码，`SF_w` 为其 E4M3 块尺度），down 的元素值为 `code_w x SF_w x RN(1 / down_global[e])`；倒数因子在点积之后只乘一次（见下） |
| Gate / up | 精确乘积 `(code x SF_b)(code_w x SF_w)` 在 7168 宽隐藏维上以 FP32 累加，然后 `gate = RN(acc_gate x RN(s x RN(1 / gate_up_global[e])))`，`up` 同理；两者都不舍入到 BF16 |
| 激活 | 1.1 节的 SwiGLU-OAI，以 FP32 计算，然后 `h = B(a)` |
| Down | `h` 按（token，专家）在本 rank 的 320 个值上用该专家的静态编码尺度 `gs = down_input_global[e]`（checkpoint 的 `w2.input_global_scale`，1.0 按 16 使用）量化，采用生产配方，`rcp` 为 `rcp.approx.ftz.f32`：每 16 个值 `SF = E4M3(RN(gs x RN(bmax x rcp(6))))`，码 `E2M1(RN(h x rcp(RN(SF x rcp(gs)))))`，共 20 个块尺度；本 rank 在其切片上的 FP32 部分和只乘一次 `RN(RN(1 / gs) x RN(1 / down_global[e]))`；16 个 rank 的部分和以 FP32 求和；`y_e = B(和)` |
| 合并 | `r = B(w_0 y_0 + w_1 y_1 + w_2 y_2 + w_3 y_3)`，以 FP32 按选择顺序累加，路由权重见 1.1 节；MXFP8 共享专家、`hidden_states = B(RN(r + shared))` 及 `output = B(RN(hidden_states + residual_out))` 均与 MXFP8 形态相同 |

完整的舍入规则见 [ia_moe_q8_stack/README.zh-CN.md](tp16/ia_moe_q8_stack/README.zh-CN.md)（"NVFP4 路由专家"）；`tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py` 以精确求和在 torch 中实现这些规则，因此各 stack 与它的差别只来自其 FP32 累加顺序以及该顺序能改变的舍入决定。逐层模块 `moe_mxfp8_q8` / `moe_mxfp8_q1` 只计算 MXFP8 形态（3.3 节）。

## 2. TP16 切分

world size 16，rank `r`。每个 `plan()` 接收已按本 rank 切好的张量；reduce-scatter 与 all-gather 在 kernel 内完成，每次调用结束时每个 rank 都持有完整输出，且在所有 rank 上逐位一致。各 cache 是由 runtime 持有的普通张量。

| 组件 | 每个 rank 的权重 | 每个 rank 的 cache | 输出 |
| --- | --- | --- | --- |
| 稀疏层注意力半层（位于 `ia_moe_q8_stack` / `ia_moe_q1_stack` 内；逐层形态为 `indexer_attention` / `indexer_attention_q1`） | 所有 rank：`input_gamma` BF16 [7168]。rank 0（indexer）：`idx_wq` [2048, 7168]、`idx_wk` [128, 7168]（MXFP8 + 尺度），`idx_q_gamma`、`idx_k_gamma`、`idx_compress_query` BF16 [128]。rank 1..15（rank 1..8 上 `heads` = 9，rank 9..15 上为 8）：`wq` [heads x 256, 7168]、`wk` [256, 7168]（单个 K 头，复制）、`wo` [7168, heads x 192]（MXFP8 + 尺度），`q_gamma`、`k_gamma` BF16 [256] | rank 0：`idx_cache` uint8 [ceil(CAP / 16), 4, 64]、`idx_cache_scales` uint8 [ceil(CAP / 16), 4, 8]、`idx_tail` BF16 [32, 128]；rank 1..15：`cache` uint8 [CAP, 1, 256]（E4M3 K 行） | `attn_out`、`residual_out`（`X_L`）BF16 [Q, 7168] |
| 稀疏层 MoE 半层（位于各 stack 内；MXFP8 路由专家层的逐层形态为 `moe_mxfp8_q8` / `moe_mxfp8_q1`） | 全部 384 个专家在 5120 宽中间维上的切片 `[320 r, 320 r + 320)`。第 4..67 层（NVFP4 路由专家，1.4 节）：`gate_up_fp4` uint8 [384, 640, 3584]（E2M1 码，每字节两个）+ `gate_up_fp4_scales` uint8 [384, 640, 448]（E4M3，每 16 个一个）、`down_fp4` uint8 [384, 7168, 160] + `down_fp4_scales` uint8 [384, 7168, 20]、`gate_up_global`、`down_global` FP32 [384]。第 0..3 层（MXFP8 专家，1.2 节）：`gate_up` uint8 [384, 640, 7168] + 尺度 [384, 640, 224]、`down` [384, 7168, 320] + [384, 7168, 10]。每一层：共享专家的 MXFP8 切片 `sh_gate_up` [640, 7168] + [640, 224]、`sh_down` [7168, 320] + [7168, 10]；复制的 `router` BF16 [384, 7168]、`bias` FP32 [384]、`norm_weight` BF16 [7168]（每个 rank 上 NVFP4 层约 1.50 GB、MXFP8 层约 2.74 GB） | 无 | `hidden_states`、`residual_out`（`Y_L`）、`output` BF16 [Q, 7168]，`route_ids` int32 [Q, 4] |
| `ia_moe_q8_stack`、`ia_moe_q1_stack` | `plan(layers=...)` 为每层接收一个字典，包含上述注意力半层张量与 MoE 半层张量（第 4..67 层为 NVFP4 形态、第 0..3 层为 MXFP8 形态）以及 `idx_lookahead`（第 2..67 层为 1，第 0、1 层为 0），并取 `first_layer = 0`、`lookahead_distance = 2`、`lookahead_source = "ffn"`；稠密层 0..3 传入其 MoE 形态的张量（1.2 节） | 每层一组上述 cache；残差环：3 个 BF16 [Q, 7168] 槽，`Y_L` 写入槽 `L mod 3` | 最后一层的 `hidden_states`、`residual_out`、`output`、`route_ids`、`attn_out`；`ia_moe_q8_stack` 还写出 5 个捕获行 `aux[k]` BF16 [8, 7168]（第 4、19、35、51、67 层之后的残差流） |
| `head_verify_q8`、`head_draft_q1` | `lm_head_shard` BF16 [12504, 7168] = 词表行 `[12504 r, 12504 r + 12504)`；`norm_gamma` BF16 [7168]（final norm），复制 | 无 | 验证 head：`target_predict` int32 [8]、`accept_len` int32 [1]、`hidden_norm` BF16 [8, 7168]、`top_logit` FP32 [8]；草稿 head：`token` int32 [1]、`hidden_norm` BF16 [1, 7168]、`top_logit` FP32 [1] |
| `dspark_draft` | 每层：`qkv` [2560, 7168] = 本 rank 的 8 个 query 头（q_proj 的行 `[2048 r, 2048 r + 2048)`）后接复制的 k_proj 与 v_proj 行，`o` [7168, 2048]（本 rank 各头对应的列），`gate_up` [2560, 7168]（gate 与 up 各自的行 `[1280 r, 1280 r + 1280)`），`down` [7168, 1280]（MXFP8 + 尺度），以及 input、post-attention、Q、K 四个 norm gamma；`fc` BF16 [448, 35840] = 输出行 `[448 r, 448 r + 448)`；`hidden_norm`、`final_norm` BF16 [7168]；`markov_w1` BF16 [200064, 256]，复制；`markov_w2` BF16 [12504, 256] = 行 `[12504 r, 12504 r + 12504)`；embedding 表、目标模型的 `lm_head_shard` 与 RoPE 表与目标模型共享 | 每层 `k_cache`、`v_cache` BF16 [CAP, 256]，在每个 rank 上相同（KV 头是复制的） | `ids` int32 [7] = d1..d7，在每个 rank 上相同 |
| 步控制与 embedding gather | 复制的 embedding 表 [200064, 7168]，原地读取 | 无 | 第 5 节的控制字，在每个 rank 上相同 |

草稿内部，q_proj、gate / up 与 fc 按列并行，o_proj 与 down 按行并行并对部分和做 FP32 跨 rank 求和，`fc` 在 `hidden_norm` 之前做 all-gather，lm_head 与 `markov_w2` 按词表并行，每个草稿 token 做一次 16 rank 的（最大值、最小 id）交换。

容量 CAP 下的 cache 占用：每个稀疏层在每个注意力 rank 上每位置 256 字节，在 rank 0 上每位置 18 字节（按整 16 token 块向上取整）外加 8 KiB 的环；两者各 68 层。草稿在每个 rank 上每位置再加 5 x 1024 字节（仅 MTP 模式）。runtime 分配 `CAP = max_context + 15`，使任意 `past <= CAP - 15` 时每次调用写入的行 `[past, past + 8)` 都在容量之内。

## 3. 解码步

两种步都以 batch 1 在 16 个 rank 上运行，层边界为 BF16。每种步对每个奇偶 `p`（0 或 1）各有一张 CUDA graph：第 `t` 步的输出（下一个 `past`、位置、下一步的输入 token）通过奇偶 `1 - p` 的设备字成为第 `t + 1` 步的输入，因此连续的步按 `p = 0, 1, 0, ...` 回放，无需 host 参与。runtime 以 `burst_steps` 步为一组连续回放，每组只回读一次已输出的 id。

### 3.1 DSpark MTP 步

一步把位置 `past .. past + 7` 上的 8 个 token `[anchor, d1..d7]` 送过全部 68 个目标层做验证，接受一个前缀，并草拟接下来的 7 个 token。

| 顺序 | Graph | 节点 | 模块 | Q | Launch 数 | 语义 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `step[p]` | embedding gather | `runtime.step_control` | 8 | 1 | `x = embed_table[draft_tokens[p]]`，BF16 [8, 7168] |
| 2 | `step[p]` | 第 0..67 层 | `ia_moe_q8_stack` | 8 | 一次调用 | 每层向自己的 cache 追加行 `[past, past + 8)`；捕获行 `aux` 接收第 4、19、35、51、67 层之后的残差流 |
| 3 | `step[p]` | 验证 head | `head_verify_q8` | 8 | 一次调用 | final norm、lm_head、全局 argmax `target_predict`；`accept_override` 为正时 `accept_len = a` 取其值，否则为 1 + 满足 `draft_tokens[p][j] == target_predict[j - 1]` 的前导 `j`（1..7）的个数 |
| 4 | `step[p]` | 步控制 | `runtime.step_control` | - | 1 | `past' = past + a`，位置 `past' + j`，bonus `target_predict[a - 1]` 写入 `draft_tokens[1 - p][0]`，输出 `target_predict[0 .. a - 1]`，遇 EOS 置停止标志 |
| 5 | `loop[p]` | COMMIT | `dspark_draft` | 8 | 1 | 位置 `past .. past + a - 1` 上特征行 `0 .. a - 1` 的上下文 K / V（token `[anchor, d1 .. d_(a-1)]`，其目标层行此时已确定） |
| 6 | `loop[p]` | 5 x (ATTN, FFN) | `dspark_draft` | 7 | 10 | 草稿块 `[bonus, mask x 6]`，位置 `past' .. past' + 6`；注意力覆盖键 `[past' + 7 - 2048, past' + 7)`：最近的上下文行与块自身的 7 行 |
| 7 | `loop[p]` | HEAD | `dspark_draft` | 7 | 1 | lm_head + Markov head，`d1..d7` 写入 `draft_tokens[1 - p][1 .. 7]` |

草稿循环共 12 次 launch（COMMIT、5 x (ATTN, FFN)、HEAD）；它从 `bind_step()` 绑定的设备字读取验证步的 `past_verify`、`accept_len` 与 `draft_tokens`，因此 `loop[p]` 不需要 host 输入。稳态依次回放 `step[p]` 与 `loop[p]`，再回放 `step[1 - p]` 与 `loop[1 - p]`。

每个 rank 的 graph：

| Graph | 内容 |
| --- | --- |
| `step[0]`、`step[1]` | 上表第 1..4 行 |
| `loop[0]`、`loop[1]` | 第 5..7 行（`dspark_draft.run_step(p)`） |
| `chunk[0]`、`chunk[1]` | 第 1..4 行，作用于 8 个 prompt token，`accept_override = 8`，不输出 |

长度为 `n` 的 prompt 的 prefill：`full = (n - 1) // 8` 个整块，加上 `k = n - 8 full` 个 token 的最后一块（1 <= k <= 8）。

- 第 `c < full` 块：`chunk[p]` 作用于 token `t[8c .. 8c + 8)`，`accept_override = 8`，不输出，`past += 8`；随后 `commit(8c, 8)` 写出这 8 个位置的草稿上下文。
- 最后一块：`step[p]` 作用于以 token 0 填充的 `t[8 full .. n)`，`accept_override = k`，只输出 `target_predict[k - 1]`；它是第一个生成的 token 与下一个 anchor，且 `past = n`。随后 `commit(8 full, k)`。
- 一次 `draft(anchor, n)` 填写下一步奇偶的 `draft_tokens[1 .. 7]`；之后由设备常驻循环继续解码。

一次调用在已接受前缀之外写入的行（prompt 的填充行、被拒绝的草稿行）都会在任何 query 读取之前被下一次调用重写：每次验证调用都写入行 `[past, past + 8)`，并重新压缩它补齐的索引块。

吞吐：`TPS = accept length x 1000 / step_ms`，其中 accept length 为每步输出 token 数的均值，`step_ms` 为步时间的中位数（毫秒；一组回放的墙钟时间除以其步数）。

### 3.2 普通步

一个普通步把一个 token 送过 68 层并输出一个 id。

| 顺序 | 节点 | 模块 | Q | 语义 |
| --- | --- | --- | --- | --- |
| 1 | embedding gather | `runtime.step_control` | 1 | `x = embed_table[draft_tokens[p][0]]`，BF16 [1, 7168] |
| 2 | 第 0..67 层 | `ia_moe_q1_stack` | 1 | 位置 `past`；每层向自己的 cache 追加行 `past` |
| 3 | head | `head_draft_q1` | 1 | `row_sel = 1`（常量设备字选中第 0 行），以 final norm gamma 规划；`token` 为全局 argmax |
| 4 | 步控制 | `runtime.step_control` | - | `accept_len = 1`：`past' = past + 1`，预测的 id 写入 `draft_tokens[1 - p][0]` 作为下一个输入，输出一个 id，遇 EOS 置停止标志 |

每个 rank 的 graph：`step[0]`、`step[1]`。prefill 每步送入一个 prompt token：runtime 在每次回放前把第 `i` 个 prompt token 写入 `draft_tokens[p][0]`，除最后一个 prompt token 外都不输出，最后一个 prompt token 的预测即第一个生成的 token。吞吐：`TPS = 1000 / step_ms`。

### 3.3 不在 runtime 解码步中的模块

- `indexer_attention` + `moe_mxfp8_q8` 与 `indexer_attention_q1` + `moe_mxfp8_q1` 是 MXFP8 路由专家稀疏层的逐层形态。对这类层（所服务模型的第 0..3 层，1.2 节），各 stack 计算的结果与这些模块对逐层计算的结果完全相同（stack 测试逐字节比较两者）。第 4..67 层的 NVFP4 路由专家没有逐层模块；其 MoE 半层由 1.4 节与 [ia_moe_q8_stack/README.zh-CN.md](tp16/ia_moe_q8_stack/README.zh-CN.md) 的数值口径规定，`test_ia_moe_q8_stack_nvfp4_tp16.py` / `test_ia_moe_q1_stack_nvfp4_tp16.py` 把它与 torch 参考 `tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py` 比较。runtime 调用的是 stack。
- `dense_attention_q8`、`dense_attention_q1`、`dense_mlp_q8`、`dense_mlp_q1`、`nextn_glue_q8` 与 `nextn_glue_q1` 属于本包，但 runtime 的解码步不使用它们。所服务的模型没有稠密注意力层，也没有 NextN 层；稠密 MLP 模块按 14336 宽的中间维构建（每个 rank 至多 1024 个通道），因此第 0..3 层 20480 宽的 FFN 通过 MoE 半层运行（1.2 节）。

## 4. 模块一览

| 模块 | Q | 计算内容 | runtime 中的用途 | Wrapper | 文档 |
| --- | --- | --- | --- | --- | --- |
| `ia_moe_q8_stack` | 8 | 连续的稀疏层（各含注意力半层 + MoE 半层；第 4..67 层为 NVFP4 路由专家，第 0..3 层为 MXFP8 专家）、前瞻环与捕获行 | MTP 验证（全部 68 层） | `IaMoeStackDecodeTp16Wrapper` | [ia_moe_q8_stack/README.zh-CN.md](tp16/ia_moe_q8_stack/README.zh-CN.md) |
| `ia_moe_q8_dcp8` | 8 | 同样的层，运行在 8 个 rank 上：DCP8 注意力、TP8 MoE（第 6 节） | 8 rank 的 MTP 验证（全部 68 层） | `IaMoeStackDecodeTp8Wrapper` | [ia_moe_q8_dcp8/README.zh-CN.md](tp8/ia_moe_q8_dcp8/README.zh-CN.md) |
| `ia_moe_q1_stack` | 1 | 同上，单 token | 普通步（全部 68 层） | `IaMoeStackDecodeQ1Tp16Wrapper` | [ia_moe_q1_stack/README.zh-CN.md](tp16/ia_moe_q1_stack/README.zh-CN.md) |
| `dspark_draft` | 7（commit：至多 8 行） | DSpark 草稿：COMMIT、5 x (ATTN, FFN)、HEAD | MTP 草稿循环 | `DSparkDraftDecodeTp16Wrapper` | [dspark_draft/README.zh-CN.md](tp16/dspark_draft/README.zh-CN.md) |
| `dspark_draft_tp8` | 7（commit：至多 8 行） | 同一草稿，运行在 8 个 rank 上 | 8 rank 的 MTP 草稿循环 | `DSparkDraftDecodeTp8Wrapper` | [dspark_draft_tp8/README.zh-CN.md](tp8/dspark_draft_tp8/README.zh-CN.md) |
| `head_verify_q8` | 8 | final norm、lm_head、全局 argmax、greedy 接受链 | MTP 验证 | `HeadVerifyDecodeTp16Wrapper`、`HeadVerifyDecodeTp8Wrapper`（8 rank） | [head_verify_q8/README.zh-CN.md](head_verify_q8/README.zh-CN.md) |
| `head_draft_q1` | 1（一个被选中的行） | 第 `row_sel - 1` 行的 final norm、lm_head、全局 argmax | 普通步 | `HeadDraftDecodeTp16Wrapper` | [head_draft_q1/README.zh-CN.md](tp16/head_draft_q1/README.zh-CN.md) |
| `indexer_attention` | 8 | 一个稀疏层的注意力半层 | runtime 的步骤不使用（逐层形态） | `IndexerAttentionDecodeTp16Wrapper` | [indexer_attention/README.zh-CN.md](tp16/indexer_attention/README.zh-CN.md) |
| `indexer_attention_q1` | 1 | 同上，单 token | runtime 的步骤不使用（逐层形态） | `IndexerAttentionDraftDecodeTp16Wrapper` | [indexer_attention_q1/README.zh-CN.md](tp16/indexer_attention_q1/README.zh-CN.md) |
| `moe_mxfp8_q8` | 8 | MXFP8 路由专家稀疏层的 MoE 半层（第 0..3 层） | runtime 的步骤不使用（第 0..3 层的逐层形态） | `MoeMxfp8DecodeTp16Wrapper` | [moe_mxfp8_q8/README.zh-CN.md](tp16/moe_mxfp8_q8/README.zh-CN.md) |
| `moe_mxfp8_q1` | 1 | 同上，单 token | runtime 的步骤不使用（第 0..3 层的逐层形态） | `MoeMxfp8DraftDecodeTp16Wrapper` | [moe_mxfp8_q1/README.zh-CN.md](tp16/moe_mxfp8_q1/README.zh-CN.md) |
| `dense_attention_q8` | 8 | 稠密注意力层的注意力半层 | 不使用 | `DenseAttentionDecodeTp16Wrapper` | [dense_attention_q8/README.zh-CN.md](tp16/dense_attention_q8/README.zh-CN.md) |
| `dense_attention_q1` | 1 | 同上，单 token | 不使用 | `DenseAttentionDecodeQ1Tp16Wrapper` | [dense_attention_q1/README.zh-CN.md](tp16/dense_attention_q1/README.zh-CN.md) |
| `dense_mlp_q8` | 8 | 稠密 MLP 半层（F = 14336） | 不使用 | `DenseMlpDecodeTp16Wrapper` | [dense_mlp_q8/README.zh-CN.md](tp16/dense_mlp_q8/README.zh-CN.md) |
| `dense_mlp_q1` | 1 | 同上，单 token | 不使用 | `DenseMlpDecodeQ1Tp16Wrapper` | [dense_mlp_q1/README.zh-CN.md](tp16/dense_mlp_q1/README.zh-CN.md) |
| `nextn_glue_q8` | 8 | NextN 胶合层：embedding、两个 norm、`eh_proj` | 不使用 | `NextnGlueDecodeTp16Wrapper` | [nextn_glue_q8/README.zh-CN.md](tp16/nextn_glue_q8/README.zh-CN.md) |
| `nextn_glue_q1` | 1 | 同上，单行 | 不使用 | `NextnGlueDraftDecodeTp16Wrapper` | [nextn_glue_q1/README.zh-CN.md](tp16/nextn_glue_q1/README.zh-CN.md) |
| `runtime` | - | 权重、RoPE 表、状态与 cache、步控制、prefill、MTP 步与普通步、graph | 解码引擎 | `DecodeEngine`（`EngineConfig`、`GenerationConfig`、`AcceptancePolicy`、`PreshardedWeights`） | [runtime/README.zh-CN.md](runtime/README.zh-CN.md) |

## 5. kernel 之外的算子与设备可读的步 ABI

kernel 模块之外的算子，全部位于 `runtime`：

- **Embedding gather**：对 8 个验证 id 或 1 个普通步 id 计算 `x[i] = embed_table[tokens[i]]`，从复制的表中拷贝 BF16 行；`[0, 200064)` 之外的 id 得到全零行并置一个粘滞错误位。
- **步控制**：一个整数 kernel。由 `accept_len = a`（取值 `[1, 8]`；普通步中为常量 1）与 `target_predict` 写出 `past_verify[1 - p] = past_verify[p] + a`、位置 `past' + j`、下一个输入 `draft_tokens[1 - p][0] = target_predict[a - 1]`，把输出的 id 追加到输出环（输出模式：不输出、只输出最后一个 id、或输出全部 `a` 个 id），并在某个输出 id 属于 EOS 列表（至多 8 个 id）时置停止标志。只使用设备字；步内没有 host 回读。
- **Prefill**：3.1 节的分块调度（MTP），或每个 prompt token 一步（普通步）。
- **RoPE 表**：FP32 [rows, 64] = `[cos(m f_j) | sin(m f_j)]`，`j = 0..31`，位置 `m = 0 .. rows - 1`，yarn 频率 `f_j = f_inter,j r_j + f_extra,j (1 - r_j)`：`f_extra,j = 500000^(-2j / 64)`，`f_inter,j = f_extra,j / 48`，`r_j = clamp((j - low) / (high - low), 0, 1)`，`low = max(floor(c(32)), 0) = 11`，`high = min(ceil(c(1)), 63) = 21`，`c(b) = 64 ln(24576 / (2 pi b)) / (2 ln 500000)`；mscale 1 使 cos 与 sin 不缩放。频率、乘积 `m f_j` 与 cos / sin 都在 host 上以 FP32 计算一次；kernel 从不计算旋转角。草稿读取同一张表。
- **权重加载**：`PreshardedWeights` 读取每个（层、rank）的预分片文件、每个 rank 的 head 分片（lm_head 行与 final norm gamma），以及一个包含 embedding 表的公共文件（文件布局见 [runtime/README.zh-CN.md](runtime/README.zh-CN.md)）。对第 4..67 层，本 rank 的注意力半层张量、`norm_weight`、`router`、`bias` 与 MXFP8 共享专家来自一个文件，NVFP4 路由专家来自第二个文件；对第 0..3 层，它把第二个文件中的四个稠密 FFN 块展开为 1.2 节的 384 专家 MoE 张量。第 4..67 层的路由专家按 checkpoint 原有的 NVFP4 格式服务（E2M1 码、每 16 个元素一个 E4M3 尺度、每个专家 gate 与 up 共用一个 FP32 全局尺度、down 一个；所服务的 checkpoint 中 gate 与 up 的全局尺度相等）：预分片保存 checkpoint 张量的字节切片（本 rank 的 320 个 gate 行与 320 个 up 行及其尺度、每个 down 行中本 rank 的 160 个码字节与 20 个尺度字节，以及全局尺度），加载器原样提供。草稿张量由 `draft_plan_tensors` 从草稿 checkpoint 按 rank 切片。
- **Cache**：68 层的 K、索引与环 cache 以及草稿的 K / V cache（第 2 节），以 `CAP = max_context + 15` 零初始化；序列重置把 `past` 归零。容量变化需要 `close()` 后重新 `plan()`。
- **采样**：只有 greedy；每个 argmax 在相同值时取最小 id。未实现 temperature、top-p 与请求批处理。

设备可读的步 ABI：

- 对各 stack，`past` 是一个 int32 [1] 设备字（配合 `past_max = CAP - 15`）。一张捕获的 graph 可对所有 `past <= past_max` 回放；`past_max` 约束 cache 行数，并在 plan 与捕获时选定 kernel 镜像。
- `head_verify_q8` 的 `positions`（int64 [Q]）、`draft_tokens`（int32 [8]）与 `accept_override`（int32 [1]）以及 `head_draft_q1` 的 `row_sel`（int32 [1]）都是运行时读取的设备张量；`accept_len` 与 `target_predict` 是设备输出，由步控制与草稿循环直接消费。`dspark_draft.bind_step(past_verify, accept_len, draft_tokens)` 一次性绑定验证步的这些字，`run_step(p)` 因而在设备上读取 commit 行、anchor 与 `P`。
- `accept_override` 为 0 时做 greedy 验证。正值 `k` 让验证步恰好接受 `k` 个 token：runtime 对 prefill 整块使用 8、对最后一块使用 `k`；`GenerationConfig` 中的 `AcceptancePolicy` 可以在 benchmark 中逐步设置它，此时输出流不再是 greedy 流。
- 所有输出都预分配时，`run()` 既不分配也不同步，因此步 graph 中没有 memcpy 或 host 节点；`plan()`（集合调用且同步）、`bind_step()` 与 `close()` 都在捕获之外。

## 6. 8 rank 形态（DCP8 + TP8）

在单节点 8 张 SM103（B300）GPU 上（`EngineConfig(world_size=8)`），runtime 用三个 8 rank 模块运行 3.1 节的 DSpark MTP 步：第 0..67 层为 `ia_moe_q8_dcp8`，验证 head 为 `head_verify_q8` 的 `HeadVerifyDecodeTp8Wrapper`，草稿循环为 `dspark_draft_tp8`。所服务的模型（第 1 节）、步及其 graph（3.1 节）以及 kernel 之外的算子与步 ABI（第 5 节）与 16 rank 形态相同；不同的是切分、跨 rank 交换与 cache 布局。普通步（3.2 节）与逐层模块（3.3 节）没有 8 rank 形态。跨 rank 内存在节点内各 GPU 之间以 CUDA IPC 映射。

### 6.1 切分

world size 8，rank `r`。每个 `plan()` 接收已按本 rank 切好的张量（runtime 从 8 rank 预分片读取，该预分片由 `runtime.preshard` 从 16 rank 预分片转换而来）；交换在 kernel 内完成，每次调用结束时每个 rank 都持有完整输出，且在所有 rank 上逐位一致。

| 组件 | 每个 rank 的权重 | 每个 rank 的 cache | 跨 rank 工作 |
| --- | --- | --- | --- |
| 稀疏层注意力半层（DCP8，位于 `ia_moe_q8_dcp8` 内） | `input_gamma` BF16 [7168]；query 头 `[16 r, 16 r + 16)`：`wq` [4096, 7168]、`wo` [7168, 3072]（这些头对应的列）；K 头，复制：`wk` [256, 7168]；索引头 `2 r`、`2 r + 1`：`idx_wq` [256, 7168]；索引 K 头，复制：`idx_wk` [128, 7168]（MXFP8 + 尺度）；复制的 `q_gamma`、`k_gamma` BF16 [256] 与 `idx_q_gamma`、`idx_k_gamma`、`idx_compress_query` BF16 [128] | K 与索引 cache 的第 `b` 块（16 个位置）位于 rank `b % 8` 的本地块槽 `j = b // 8`，共 `L = ceil(ceil(CAP / 16) / 8)` 个槽：`cache` uint8 [16 L, 1, 256]（槽 `j` 对应 K 行 `[16 j, 16 j + 16)`）、`idx_cache` uint8 [L, 4, 64]、`idx_cache_scales` uint8 [L, 4, 8]；`idx_tail` BF16 [32, 128]，在每个 rank 上相同 | 每个 rank 追加自己所持块中的新行；16 个索引头的索引 Q 行做 all-gather，块选择跨 rank 合并（6.2 节）；128 个头的 Q 行做 all-gather，每个 rank 在自己所持的被选块上对全部 128 个头做注意力，并把每个 16 头组的部分输出与 LSE 发给持有该组的 rank，由它合并；8 个 rank 的 `o_proj` 部分和做 reduce-scatter 与 all-gather |
| 稀疏层 MoE 半层（TP8，位于 `ia_moe_q8_dcp8` 内） | 全部 384 个专家在 5120 宽中间维上的切片 `[640 r, 640 r + 640)`。第 4..67 层（NVFP4 路由专家）：`gate_up_fp4` uint8 [384, 1280, 3584] + `gate_up_fp4_scales` uint8 [384, 1280, 448]、`down_fp4` uint8 [384, 7168, 320] + `down_fp4_scales` uint8 [384, 7168, 40]、`gate_up_global`、`down_global` FP32 [384]。第 0..3 层（1.2 节，切片宽 640，四个块以 4 个专家传入）：`gate_up` uint8 [4, 1280, 7168] + 尺度 [4, 1280, 224]、`down` [4, 7168, 640] + [4, 7168, 20]。每一层：`sh_gate_up` [1280, 7168] + [1280, 224]、`sh_down` [7168, 640] + [7168, 20]；复制的 `router`、`bias`、`norm_weight`（每个 rank 上 NVFP4 层约 2.99 GB） | 无 | 8 个 rank 的专家与共享专家部分和做 reduce-scatter（以 FP32 求和）与 all-gather |
| `head_verify_q8`（`HeadVerifyDecodeTp8Wrapper`） | `lm_head_shard` BF16 [25008, 7168] = 词表行 `[25008 r, 25008 r + 25008)`；`norm_gamma` BF16 [7168]，复制 | 无 | 每行 8 个 rank 的胜者归并为全局 argmax |
| `dspark_draft_tp8` | 每层：`qkv` [4608, 7168] = 本 rank 的 16 个 query 头（q_proj 的行 `[4096 r, 4096 r + 4096)`）后接复制的 k_proj 与 v_proj 行，`o` [7168, 4096]（本 rank 各头对应的列），`gate_up` [5120, 7168]（gate 与 up 各自的行 `[2560 r, 2560 r + 2560)`），`down` [7168, 2560]（MXFP8 + 尺度）；`fc` BF16 [896, 35840] = 输出行 `[896 r, 896 r + 896)`；`markov_w2` BF16 [25008, 256] = 行 `[25008 r, 25008 r + 25008)`；各 norm、`markov_w1` 与共享的目标模型张量同 16 rank | 每层 `k_cache`、`v_cache` BF16 [CAP, 256]，在每个 rank 上相同 | `o_proj` 与 `down` 部分和的 FP32 跨 rank 求和，`fc` 在 `hidden_norm` 之前的 all-gather，每个草稿 token 一次 8 rank 的（最大值、最小 id）交换 |

1.1 至 1.4 节的数值口径按上述切片成立：NVFP4 路由专家层中 `h` 按（token，专家）在本 rank 的 640 个值上用切片的动态行尺度 `s2 = RN(amax x RN(1 / 2688))` 量化（40 个块尺度；8 rank 栈不读 `down_input_global`），FP32 部分和乘以 `RN(s2 x RN(1 / down_global[e]))`，8 个 rank 的部分和以 FP32 求和；8 rank indexer 的块分数为 FP32 值 `RN(m x RN(1 / sqrt(128)))`；中间维的每个 32 元素 MXFP8 组都落在同一个 640 宽的 rank 切片内，因此 1.2 节的稠密 FFN 形态不变。

容量 CAP 下的 cache 占用：每个稀疏层每个 rank `16 L x 256 + L x 288` 字节（约每位置 34 字节）外加 8 KiB 的环，共 68 层；草稿在每个 rank 上每位置再加 5 x 1024 字节。`ia_moe_q8_dcp8` 的跨 rank 内存每个 rank 约 2.4 GB（[ia_moe_q8_dcp8/README.zh-CN.md](tp8/ia_moe_q8_dcp8/README.zh-CN.md)，"Arena"）。

### 6.2 块选择

一个 token 的被选块即 1.1 节规则（强制窗口，其余按块分数，分数相同取较小块 id）在全部 rank 的块上选出的块。rank `r` 用全部 16 个索引头为自己所持的块打分，选出自己最好的非强制块，作为候选发给每个 rank；每个 rank 按（分数降序、块 id 升序）合并 8 份候选列表，因此所有 rank 得到相同的被选集合。每个 rank 的注意力读取被选块中自己所持的那些。

### 6.3 步与模块

| 顺序 | Graph | 节点 | 8 rank 上的模块 |
| --- | --- | --- | --- |
| 1 | `step[p]` | embedding gather | `runtime.step_control` |
| 2 | `step[p]` | 第 0..67 层 | `ia_moe_q8_dcp8`（一次调用） |
| 3 | `step[p]` | 验证 head | `head_verify_q8`（`HeadVerifyDecodeTp8Wrapper`） |
| 4 | `step[p]` | 步控制 | `runtime.step_control` |
| 5 | `loop[p]` | COMMIT | `dspark_draft_tp8` |
| 6 | `loop[p]` | 5 x (ATTN, FFN) | `dspark_draft_tp8` |
| 7 | `loop[p]` | HEAD | `dspark_draft_tp8` |

每行的 token 数、launch 数与语义同 3.1 节。层 stack 的验证调用在两种组大小上相同（`past` 为该步的 `past_verify[p]` 字，`past_max = CAP - 15`），因此 `step[p]`、`loop[p]` 与 `chunk[p]` 三种 graph、prefill 调度与吞吐定义都同 3.1 节。
