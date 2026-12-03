# MiniMax MSA

[English](README.md)

MiniMax Sparse Attention（MSA）为每个 query 选择 TopK block，并在选中的 block 上计算注意力。
M4 在 NVIDIA Blackwell GPU 上使用 MSA v2 进行训练和推理，多卡解码使用 M4 High-TPS。
本仓库也提供 MSA v1 和 M3.1 High-TPS。[算法论文](https://github.com/MiniMax-AI/MSA/blob/d86bfc80135674a338550c348b32e1e6b0f27218/docs/MiniMaxSparseAttention.pdf)

[MSA v2](#msa-v2) · [M4 High-TPS](#m4-high-tps) · [MSA v1](#msa-v1) · [M3.1 High-TPS](#m31-high-tps) · [安装](#系统要求与安装)

## MSA v2

M4 训练通过 `msa_v2` 调用稀疏注意力、block 选择和 KL 反向算子。推理通过 `inference.msa_v2` 调用注意力和 Indexer。

### M4 训练

`msa_v2.attention.backward(..., deterministic=True)` 接受无序历史 TopK block，
最后一个有效 block 为 local block；调用方无需排序。

下面的 BF16 示例包含两条序列，query 长度分别为 17 和 33，KV 长度分别为 65 和 97。
KL 反向使用同一次 Indexer 调用返回的 TopK 和对应的选中集合 LSE。

```python
import torch
from msa_v2 import attention, indexer, kl

cu_q = torch.tensor([0, 17, 50], device="cuda", dtype=torch.int32)
cu_kv = torch.tensor([0, 65, 162], device="cuda", dtype=torch.int32)
lengths = dict(cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv)
bf16 = dict(device="cuda", dtype=torch.bfloat16)
q = torch.randn(50, 128, 256, **bf16)
kv = torch.randn(162, 1, 256, **bf16)
qi = torch.randn(50, 16, 128, **bf16)
ki = torch.randn(162, 1, 128, **bf16)

topk_idx, topk_length, topk_lse, _ = indexer.forward(
    qi, ki, max_seqlen_q=33, max_seqlen_kv=97, sm_scale=128**-0.5, **lengths,
)
out, lse = attention.forward(q, kv, topk_idx, topk_length=topk_length, return_lse=True, **lengths)
dout = torch.randn_like(out)
dq, dkv = attention.backward(q, kv, dout, out, lse, topk_idx, topk_length=topk_length, **lengths)
dqi, dki = kl.backward(q, kv, lse, qi, ki, topk_lse, topk_idx, topk_length, **lengths)
```

若已有 FP16 或 FP32 分数，只需选块，可单独调用 `indexer.topk_select`。它返回 block ID 和有效长度。

| Module | 公开 API |
| --- | --- |
| `msa_v2.indexer` | `prepare_indexer_schedule`、`forward`、`topk_select` |
| `msa_v2.indexer_tree` | `compile_plan`、`allocate_workspace`、`forward` |
| `msa_v2.attention` | `forward`、`backward` |
| `msa_v2.kl` | `backward` |

`msa_v2.indexer.forward(..., use_fp16_score=True)` 可使用 FP16 score workspace；输出契约不变。

训练 Indexer 在传入 `cu_seqlens_ki` 时读取紧凑 KI（每个逻辑 16-token block 四个中心），
省略该参数时读取原始 token 长度的 KI。token 长度与返回的 block ID 保留原坐标。
在 Graph capture 前准备匹配输入布局的 schedule。见 [Indexer 文档](training/msa_v2/indexer/README.zh-CN.md)。

Indexer 按最大 scaled-QK 选块。`topk_lse`（选中集合）为 FP32 `[Tq, Hi]`，
各 head 共享 `logsumexp(head_lse) - log(Hi)`；`index_lse` 保留完整可见集合的
逐 head LSE。KL 使用 `topk_lse`。

`msa_v2.indexer.forward(..., ignore_local_block=True)` 供 compress-then-copy 训练使用：
仅 `topk_lse` 排除 query 当前的 16-token block，仍按上述共享 LSE 契约返回。`topk_idx`、
`topk_length` 和完整 `index_lse` 不变。该选项默认为 False，支持 BF16 Q/K、FP32/FP16
score 和 shared-K fragment，不执行 key 压缩。

`msa_v2.attention.forward(..., return_lse=True, ignore_local_block=True)` 返回
`(out, lse, nonlocal_lse)`。`nonlocal_lse` 为 FP32 `[Tq, Hq]` 逐 head 自然对数 LSE，
在选中集合内排除 query 当前 block；`out`、完整 `lse` 和 attention backward 仍使用原集合。
两个 LSE 输出均不可微。该选项默认为 False，开启时必须同时设置 `return_lse=True`，支持
BF16 varlen 路径（包括 shared-K fragment）和 FP8（E4M3）prefill 路径。关闭时仍按
`return_lse` 返回 `out` 或 `(out, lse)`。`out` 与 `lse` 与关闭时逐位一致；仅当 FP8 行中
其他选中 key 比该行运行最大值低约 44 nat 以上时，两者在 FP32 舍入范围内一致。

`msa_v2.kl.backward(..., ignore_local_block=True)` 在 KL 中排除同一 block，直接消费未修改的
`topk_idx` 与 `topk_length`；indexer 把该 block 排在有效项末尾。`lse` 传 `nonlocal_lse`，
`lsei` 传 nonlocal `topk_lse`。空 nonlocal 集合的 LSE 为 `-inf`，对应行 dQI 为零。该选项
默认为 False，支持 shared-K fragment。KL 默认采用 `method="2-k"`，
`method="1-k"` 采用融合计算。传入 compact KI（`cu_seqlens_ki`）时，两种 method
均支持 `deterministic=True`。临时张量的预算分别为 `2-k` 的 1,000,000,000 字节和
`1-k` 的 1,110,000,000 字节，不含输入和输出。展开 token 的 KI 需要使用
`method="1-k"` 才能开启确定性。
两阶段实现由 interface 内部申请临时 workspace，返回 FP32 dQI/dKI。
用法见 [KL 文档](training/msa_v2/kl/README.zh-CN.md)。

batch=1 Func tree 输入与共享 LSE 契约见
[`training/msa_v2/indexer_tree/README.zh-CN.md`](training/msa_v2/indexer_tree/README.zh-CN.md)。

### MSA v2 推理

MSA v2 推理 attention 使用 128 个 query head 和 1 个 KV head。Q 和 K 的每个 head 有 256 个通道，V 有 192 个通道。

| 公开接口 | 支持范围 |
| --- | --- |
| `BatchAttentionWithPagedKVCacheWrapper` | B200/B300、E4M3 Q，E4M3 或 NVFP4 KV、paged KV、任意 batch 与每请求 qlen（decode、verify、extend、prefill） |
| `BatchPrefillWithRaggedKVCacheWrapper` | B200/B300、E4M3 Q、NVFP4 KV、flat/varlen、可复用 plan/workspace |
| `sparse_attn_fp8_prefill_func` | E4M3 Q 和 KV、variable-length prefill |

Paged attention 每个 step 调用一次 `plan()`，每层调用一次 `run()`。

Q8KV4 的 dtype、scale、workspace 生命周期和 CUDA Graph 用法见
[MSA v2 attention 接口说明](inference/msa_v2/attention/README.zh-CN.md)。

```python
from inference.msa_v2.attention import BatchAttentionWithPagedKVCacheWrapper

wrapper = BatchAttentionWithPagedKVCacheWrapper()
wrapper.plan(cu_seqlens_q, seq_lens, page_table)  # once per step; host cu_seqlens_q
out = wrapper.run(q, paged_kv_cache, topk_indices, topk_length)  # once per layer
```

[推理 Indexer](inference/msa_v2/indexer/README.zh-CN.md) · [训练 benchmark](benchmarks/training/msa_v2/README.zh-CN.md)

## M4 High-TPS

M4 High-TPS 提供解码层栈、DSpark draft 和验证头。解码 runtime 支持在单节点 8 张 NVLink 互联的 B300
或同一 NVLink 域内 16 张 GB300 上运行 MTP。TP16 还支持普通单 token 解码。[High-TPS 模块说明](inference/high_tps/msa_v2/README.zh-CN.md)

没有 checkpoint 时，可运行两个[合成权重测试](inference/high_tps/msa_v2/runtime/README.zh-CN.md#使用合成权重验证-tp16-解码)验证 TP16 解码。

## MSA v1

训练使用 `msa_v1`，推理使用 `inference.msa_v1`，量化格式转换使用 `inference.dequant`。

### MSA v1 训练算子

| 算子 | 主要输入 | 输出 | 支持范围 |
| --- | --- | --- | --- |
| Sparse Attention | BF16 Q/K/V | BF16 O、FP32 LSE；BF16 dQ/dK/dV | Forward / Backward，支持变长序列 |
| Sparse Attention：FP8 forward | FP8 E4M3 Q/K/V | BF16 O、FP32 LSE | 仅 Forward，不支持原生 FP8 Q/K/V 的 Backward |
| Sparse Attention：概率 QAT | BF16 Q/K/V；`sparse_attn_p_mode="fp8"` | BF16 O、FP32 LSE；BF16 dQ/dK/dV | Forward / Backward；对注意力概率执行 FP8 量化感知训练 |
| Indexer（含 TopK） | BF16 Q/K | INT32 TopK indices、FP32 selected LSE | 因果、变长序列的 block 选择 |
| Tree Indexer（含 TopK） | BF16 Q/K、预先构建的 mask plan | INT32 TopK indices、FP32 selected LSE | Batch=1 的树状 / 自定义可见性选择 |
| Sparse KL Backward | BF16 teacher Q/K 与 indexer Q/K、FP32 LSE | BF16 indexer dQ/dK | 通过稀疏 KL 目标计算 indexer 梯度 |

LSE 可按接口选项返回；上表不表示每次调用都返回 LSE。
训练 Attention 的公开配置为 head dimension=128、64 个 Q heads、4 个 KV heads，
block size=128、TopK=16。调用入口见[训练接口](#msa-v1-训练)。

### MSA v1 推理算子

| 算子 | 支持的输入格式 | 输出 | 用途与约束 |
| --- | --- | --- | --- |
| Prefill Attention | BF16 Q/K/V；Q8KV8；Q8KV4 | BF16 O，可选 FP32 LSE | Paged sparse causal attention，支持变长 chunk prefill |
| Decode Attention | BF16 Q/K/V；Q8KV8；Q8KV4 | 默认 BF16 O；Q8KV4 可选 MXFP8 O | Paged sparse decode / MTP；BF16 和 Q8KV8 需安装可选 FlashInfer 依赖 |
| Prefill Indexer（含 TopK） | BF16 Q/K；FP8 E4M3 Q/K | INT32 logical page indices | BF16 和 FP8 均支持 1/2/4 个本地 index heads |
| Decode Indexer（含 TopK） | BF16 Q/K；FP8 E4M3 Q/K；FP8 E4M3 Q + NVFP4 K | INT32 logical page indices | 1/2/4 个本地 index heads，每请求 1–16 个 query |
| NVFP4 → FP8 转换 | Packed E2M1 数据 + E4M3 scale | FP8 E4M3 数据 | Dense 转换或仅转换 TopK 选中的 paged K/V |

各算子的 package 路径见[推理接口](#msa-v1-推理)，shape、scale、分页和
CUDA Graph 契约见[推理算子文档](inference/msa_v1/README.zh-CN.md)及其链接的各算子 README。

### 数据类型说明

- **BF16**：`torch.bfloat16`。
- **FP8 E4M3**：`torch.float8_e4m3fn`；本文的 Q8/K8/V8 表示浮点 FP8，不是 INT8。
- **NVFP4**：打包的 E2M1 数据及其 E4M3 分组 scale，必须按对应接口提供两者。
- **Q8KV8**：Q/K/V 均为 FP8 E4M3；**Q8KV4**：Q 为 FP8 E4M3，K/V 为 NVFP4。
  Indexer 只读取 Q/K，不读取 V。
- 上表列出的是公开输入输出格式。Tensor Core 累加使用 FP32；FP16 中间存储选项
  不代表公开接口接受 FP16 Q/K/V。

所有 varlen 接口都使用真实长度 metadata；TopK 的有效项保持离散无序语义，
最后一个有效 block 为 local block。

### MSA v1 训练

```python
from msa_v1 import attention, indexer, indexer_tree, kl

topk_indices, indexer_lse = indexer.forward(...)
metadata = attention.prepare(...)
out, lse = attention.forward(..., metadata, return_softmax_lse=True)
dq, dk, dv = attention.backward(..., out, lse, metadata)
dqi, dki = kl.backward(..., indexer_lse, metadata)
```

每一层必须使用该层当前的 `topk_indices` 调用 `attention.prepare()`。返回的
`AttentionMetadata` 只在对应的 Attention forward、Attention backward 和 KL backward
之间复用；TopK 更新后必须重新执行 `prepare()`。若 TopK 会在 CUDA Graph replay 之间
变化，Graph 必须捕获 `prepare()`，使其在每次 replay 时重新生成 metadata。

`attention.prepare(..., deterministic=False)` 为默认模式：保留 physical KL CSR row
原有的 atomic reservation 路径，不额外启动有序 fragment-offset kernel。shared-K
fragment 的顺序可能变化，但数学语义不变。

shared-K KL backward 如需确定性，必须在 **prepare 和 backward 两处** 显式启用。
`attention.prepare(..., deterministic=True)` 保证每个 physical KL CSR row 内按全局
Q index 升序排列（包括 shared-K fragment group）；将其 metadata 传给
`kl.backward(..., deterministic=True)`。输入与执行环境相同时，这一组合保证 dQI、dKI
在重新构建 metadata 或 CUDA Graph replay 后仍逐位一致，而不只是在复用同一份
metadata 时一致。调用方无需规范化 CSR 或执行 Python 排序。
`AttentionMetadata.deterministic` 记录 prepare 模式。如果 shared-K metadata
（`fragment_indices is not None`）使用默认 False 构建，确定性 KL backward 会抛出
`ValueError`，提示调用方用 `attention.prepare(..., deterministic=True)` 重新构建。
不含 fragment 的确定性 KL backward 不要求在 prepare 时启用此选项。

以下示例使用当前 TopK、序列/fragment metadata 及 Attention LSE：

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

两种模式均支持 SM100/B200 和 SM103/B300，均不改变 indexer 的 TopK 顺序或最后一个有效
block 为 local block 的约定。

MSA v1 Attention 的 E4M3 概率路径（含 `sparse_attn_p_mode="fp8"` QAT）采用
`E4M3(P × 448)`，归一化和 backward 概率重建补偿该缩放。LSE 保持原始 logits
的自然对数语义，QAT 的逻辑 softmax STE 定义不变。该约定不承诺训练与推理最终输出逐位一致。
QAT/FP8 路径及 decode 使用硬件 exp2，普通 BF16 路径保留原有模拟设置；跨路径对齐缩放及补偿语义，
不要求量化后的 P 逐位一致。

| Module | 公开 API |
| --- | --- |
| `msa_v1.indexer` | `prepare_indexer_schedule`、`forward` |
| `msa_v1.attention` | `prepare`、`forward`、`backward` |
| `msa_v1.indexer_tree` | `compile_plan`、`forward` |
| `msa_v1.kl` | `backward` |

Tree Indexer 的用法见
[`training/msa_v1/indexer_tree/tree_indexer_usage.md`](training/msa_v1/indexer_tree/tree_indexer_usage.md)。

### MSA v1 推理

Cache 数据的最后一个存储维度（dim）须连续。Q8KV4 scale 须页内连续。
详见 [cache 布局要求](inference/msa_v1/README.zh-CN.md#cache-view)。

MSA v1 推理算子统一使用 `plan()` / `run()` 生命周期。`plan()` 接收请求级 metadata，
`run()` 接收逐层数据。进入 CUDA Graph capture 前必须完成 `plan()` 和所需 warmup；
capture 期间应使用预分配输出。Decode indexer 另提供显式 `BatchDecodeIndexerPlan`：
在 capture 外构造和绑定，`update()` 可在 Graph 内更新同一 step 各层共享的长度 metadata。

| 算子 | Package | 输入格式 |
| --- | --- | --- |
| Decode Attention | [`inference.msa_v1.attention.decode.bf16`](inference/msa_v1/attention/decode/bf16/README.zh-CN.md) | BF16 Q/K/V; GQA=8/16 |
| Decode Attention | `inference.msa_v1.attention.decode.q8kv4` | E4M3 Q + NVFP4 K/V |
| Decode Attention | `inference.msa_v1.attention.decode.q8kv8` | E4M3 Q/K/V |
| Prefill Attention | `inference.msa_v1.attention.prefill.bf16` | BF16 Q/K/V |
| Prefill Attention | `inference.msa_v1.attention.prefill.q8kv4` | E4M3 Q + NVFP4 K/V |
| Prefill Attention | `inference.msa_v1.attention.prefill.q8kv8` | E4M3 Q/K/V |
| Decode Indexer | [`inference.msa_v1.indexer.decode.bf16`](inference/msa_v1/indexer/decode/bf16/README.zh-CN.md) | BF16 Q/K; H=1/2/4, Q=1–16 |
| Decode Indexer | `inference.msa_v1.indexer.decode.q8kv4` | E4M3 Q + NVFP4 K |
| Decode Indexer | `inference.msa_v1.indexer.decode.q8kv8` | E4M3 Q/K |
| Prefill Indexer | `inference.msa_v1.indexer.prefill.bf16` | BF16 Q/K |
| Prefill Indexer | `inference.msa_v1.indexer.prefill.q8kv8` | E4M3 Q/K |

Q8KV4 Decode Attention 示例：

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

各算子的 shape、dtype、TopK/page 契约和可选参数见对应目录的 README。

## M3.1 High-TPS

| 功能 | 入口 | 支持范围 |
| --- | --- | --- |
| Attention、MoE 与整层 | [high_tps](inference/high_tps/msa_v1/README.zh-CN.md) | DP2×TP4 使用的 non-mega 与单 kernel TP4 Attention（每组 1–32 个请求）、DP2×TP8 MoE 与 8 卡整层（每次调用 1–64 个请求）；已弃用的 TP4/TP8 路径保留用于对比；按 backend 检查 Q 与拓扑约束 |
| DSpark draft backbone | [mega_draft](inference/high_tps/msa_v1/mega_draft/README.zh-CN.md) | TP4、单请求 7 行，embedding + 5 层 decoder + final norm；不含 draft head |

MSA v1 的 high_tps 与 draft 当前面向 SM100/SM103；各路径的运行验证范围见对应文档。
draft 的已有运行验证覆盖 SM103，SM100 仅做编译验证；本目录不支持 SM107。

## die 感知训练算子

`ops`（源码根目录 `training/ops`）提供 SM100 与 SM103 上 decoder layer 训练 step 中的基础算子。在有两个 locality
domain（die）的 GPU 上，放在 die 条带内存（`ops.common.locality.DieStripedPool`）中的操作数，其工作按 die 排队，
由所在 die 的 SM 优先处理；其他操作数，以及没有两个 locality domain 的 GPU，运行同一组 kernel，不做 locality。

| 算子 | 入口 | 主要输入 | 输出 | 支持范围 |
| --- | --- | --- | --- | --- |
| die 感知 GEMM | [ops.gemm](training/ops/gemm/README.zh-CN.md) | BF16；MXFP8，E8M0 1×32 scale；NVFP4，E4M3 1×16 scale | BF16；FP32 `main_grad` | BF16 dgrad 与 wgrad、MXFP8 前向、NVFP4 路由专家前向与 dgrad（CUDA C++） |
| RMSNorm | [ops.rmsnorm](training/ops/rmsnorm/README.zh-CN.md) | BF16 行、BF16 gamma | BF16 输出、FP32 `rstd`；BF16 dx、dgamma | Forward / Backward，hidden size 为 8 的倍数且不超过 8192，可选 zero-centered gamma（CuTe DSL） |
| 逐元素算子 | [ops.elementwise](training/ops/elementwise/README.zh-CN.md) | FP8 E4M3、BF16；打包的 NVFP4 行 | BF16、FP32 | 加宽 cast、两输入或三输入 BF16 残差加、NVFP4 按行反量化（CuTe DSL） |
| 共享组件 | [ops.common](training/ops/common/README.zh-CN.md) | | | Locality domain、SM 到 domain 映射表、die 条带内存池、按 die 的工作队列、C++/CUDA JIT |

导入名为顶层包 `ops`；不要让其他名为 `ops` 的包出现在 `sys.path` 上。

## 系统要求与安装

| GPU | Architecture | 状态 |
| --- | --- | --- |
| NVIDIA GB200/B200 | SM100 | 支持 |
| NVIDIA GB300/B300 | SM103 | 支持 |

MSA v1/v2 稀疏注意力支持 B200 和 B300。M4 High-TPS 解码要求 SM103，GPU 拓扑见各模块的文档。

CUDA Toolkit（`nvcc`）最低要求为 **13.4**。SM107 上的 MSA v1 Q8KV4 decode attention 要求 **13.5** 或更高版本。

MSA v1 保留以下 CuTe DSL 最低版本要求：

```text
nvidia-cutlass-dsl[cu13]>=4.5.2
```

MSA v2 训练、推理以及 `ops` 中的 CuTe DSL 算子要求 CuTe DSL 4.8.1 及以上；安装 `msa-v2` extra
即可解析该依赖。MSA v1 继续兼容 4.5.2。

安装项目：

```bash
python -m pip install "/path/to/minimax_msa-0.1.0rc1-py3-none-any.whl[msa-v2]"
python -c 'from importlib.metadata import version; print(version("minimax-msa"))'
python -m pip check
```

`minimax-msa` 同时包含训练和推理，发行版本独立于 `msa_v1` / `msa_v2` 算子名称。
首份 wheel 是候选版；这些说明不表示它已经发布到 PyPI。它不替代旧的
`fmha_sm100` 发行包，也不承诺兼容旧包的 import 路径。下文所列现有公开 import 保持不变。

wheel 自带运行时 JIT 源码、模板和固定版本的 CUTLASS 头文件。安装时不编译 kernel；
C++ JIT 路径首次运行仍需要 Linux、带 `nvcc` 的兼容 CUDA Toolkit 和支持 C++20 的
宿主编译器。文件名中的 `py3-none-any` 描述 Python/源码载荷，不表示支持任意操作系统
或 GPU。仅有驱动的 runtime 镜像不足以运行 C++ JIT。安装目录可以只读，编译缓存目录
必须可写。MSA v1 attention 的 AOT 路径在冷缓存首次编译时需要
`FMHA_SM100_ALLOW_JIT=1`；已有的预热 AOT-only 用法保持不变。

开发时使用 editable 安装，先初始化固定版本的依赖：

```bash
git submodule update --init third_party/cutlass
python -m pip install -e ".[test,msa-v2]"
```

升级 DSL 后需要重新构建 AOT 产物，
不得跨 DSL 或 CUDA backend 版本复用编译缓存。本项目默认安装 cu13 backend，
可用以下命令安装并核验实际加载版本：

```bash
python -m pip install "nvidia-cutlass-dsl[cu13]==4.8.1"
python -c 'import cutlass; print(cutlass.__version__, cutlass.CUDA_VERSION)'
```

Q8KV4 C++ 算子使用标准的 `CUDA_HOME`、`CUTLASS_ROOT` 和 `TORCH_EXTENSIONS_DIR`
配置。运行时 JIT 根据输入张量所在设备选择架构。Blackwell 目标为 `sm_100a` 和 `sm_103a`。
MSA v1 Q8KV4 decode attention 还支持 `sm_107a`，要求 GQA=16 和 CUDA Toolkit 13.5 或更高版本。
无输入张量的离线构建可用 `MM_SPARSE_TARGET_ARCH` 指定 `100a`、`103a`，该 decode attention 也可指定 `107a`。
未设置时使用可见 GPU 的架构，无可见 GPU 时默认 `103a`。`TORCH_CUDA_ARCH_LIST` 由编译流程内部设置。
Q8KV4 Decode Attention 和 Decode Indexer 会检测工具链对 QMUL4 的支持，并据此选择 QMUL4 或精确的 FP16 路径。

`ops` 中 `ops.rmsnorm`、`ops.elementwise` 与 `ops.common.die_queue` 要求 CuTe DSL 4.8.1 及以上（`msa-v2` extra），
`ops.gemm` 与 `ops.common` 的 C++ 扩展要求 CUDA Toolkit 13.4 或更高版本。die 本地放置还需要实现 CUDA locality-domain API 的驱动（CUDA 13.4 用户态驱动或更新）；
没有该 API 时算子不做 locality 地运行。

BF16 和 Q8KV8 sparse decode 通过可选的外部 FlashInfer TRTLLM-GEN backend 提供。本仓库不包含
FlashInfer 源码或 cubin；使用 `python -m pip install -e '.[flashinfer]'` 安装
`flashinfer-python==0.6.17`。Q8KV4 decode 使用原生 CUTLASS C++；三种 decode attention
均支持 B200/B300 上的 GQA=8/16 和 BF16 输出，按实际 `Hq/Hkv` 选择实现。
Q8KV4 decode 另保留 SM107 的 GQA=16 支持，需要 CUDA Toolkit 13.5 或更新版本。

Rubin（SM107）保留 BF16/Q8KV8 prefill attention、Q8KV8 prefill indexer 和 Q8KV4 decode attention 路径，
通过输入 tensor 所在设备自动选择；具体依赖和限制见各算子 README。其余算子不据此声明 Rubin 支持。

### 模块命名迁移

[module-renames.json](release/module-renames.json) 中的兼容别名在整个 `0.1.x` 保留。
MSA v1 mega MoE 的 kernel 名称变更见 [mega MoE README](inference/high_tps/msa_v1/mega_moe/README.zh-CN.md)。
CSR builder 已移至 `k2q_csr_builder.py`；在整个 `0.1.x`，仍可从 `prepare_k2q_csr`
导入 `SparseK2qCsrBuilderSm100`，并获得同一个类。

改名会改变 AOT 缓存使用的源码指纹。升级后首次使用需要重新编译，上线前应预热实际模型
路径。使用可写缓存，不要强行复用旧源码指纹的产物。回滚时安装上一已验收 wheel 及其对应
依赖环境。

## 正确性测试

在仓库根目录运行。设置 `FMHA_SM100_ALLOW_JIT=1` 允许首次编译；首次编译不计入 kernel 执行耗时。

MSA v2 训练检查可按算子分别运行：

```bash
python -m pytest tests/training/msa_v2/cute/test_indexer.py --msa-suite=smoke -q -s --log-cli-level=INFO
python -m pytest tests/training/msa_v2/cute/test_indexer_tree.py --msa-suite=smoke -q -s --log-cli-level=INFO
```

Tree smoke 为每类行为选择明确的代表用例，覆盖分支、FP16/FP32 score、确定性执行、
坐标重定位、空可见范围、Attention/KL 集成和 stream/Graph workspace 所有权。
非法输入测试全部保留；`--msa-suite=full` 保留所有参数组合。
V2 训练测试单独记录 JIT 编译时间，仅在编译器内部暂停 30 秒运行计时器，首次和重复
GPU 调用均保留运行超时保护。300 秒 smoke session 门槛仍包含冷编译；冷启动结果
须单独记录。如果所有断言通过但冷编译导致总耗时超限，可在相同 DSL 版本和缓存下
重跑同一命令。数值失败或中止的测试不得计为通过。

MSA v1 与软件包检查：

```bash
export FMHA_SM100_ALLOW_JIT=1
python -m pytest tests/test_package_layout.py tests/test_training_workloads.py -q
python -m pytest tests/training/msa_v1/cute -q -s --msa-v1-suite=smoke
python -m pytest tests/training/msa_v1/cute -q -s --msa-v1-suite=full
python -m pytest tests/inference/msa_v1 -q -s --msa-inference-suite=smoke
python -m pytest tests/inference/msa_v1 -q -s --msa-inference-suite=full
```

共享的反量化测试和 Blackwell 编译检查可单独运行。

```bash
python -m pytest tests/inference/dequant -q
python -m pytest tests/inference/test_blackwell_compile.py -q
```


die 感知训练算子有单独的测试套件；在有两个 locality domain 的 GPU 上加 `--ops-require-domains`，
使放置检查在条件不满足时失败而不是跳过：

```bash
python -m pytest tests/training/ops -q --ops-suite=smoke
python -m pytest tests/training/ops -q --ops-suite=full --ops-require-domains
```

## Benchmark

M4 的 benchmark 见 [MSA v2 训练 benchmark](benchmarks/training/msa_v2/README.zh-CN.md) 和[推理 Indexer 合成用例](datas/inference/README.zh-CN.md#msa-v2-indexer-topk-合成用例)。以下为 MSA v1 的运行示例。

### 数据集与 workload

| 场景 | 数据来源 | Benchmark 范围 |
| --- | --- | --- |
| 训练 | [训练 workload](datas/training/README.zh-CN.md) | 按训练 benchmark 的 `--case-suite` 选择 |
| 推理 Prefill | [推理 workload](datas/inference/README.zh-CN.md)：10,562 个去敏唯一 shape | `--suite full` 固定运行 128 个 case；代表性权重合计 14,805 |
| 推理 Decode / MTP | [固定 workload 配置](benchmarks/inference/msa_v1/decode/cases.py) | `--suite full` 运行 28 个 case：4 个 batch size × 7 个标称序列长度 |

Prefill manifest 保存 query/prefix/KV 长度及调用权重，Attention 与 Indexer 共用这些
shape；tensor 数据和非连续 physical page table 在运行时可复现生成。
Decode 配置使用 batch=8/32/64/128，标称序列长度为
1,000/4,000/5,000/10,000/50,000/100,000/200,000，每个请求包含 8 个 query
（1 个主 token + 7 个 draft token）。以 1701 为基础 seed，在 batch 内生成围绕标称
长度变化的真实 seqlen，并保持平均长度等于标称值；它是一套固定合成 workload。
Indexer 可通过 `--query-length` 选择 Q=1–16，通过 `--num-index-heads` 选择 H=1/2/4。
独立的 `--suite low-latency` 覆盖 batch=1/2/4 × KV length=1,000/4,000/8,000/32,000，
共 12 个 case，单独报告延迟。
这些数据不包含 tensor payload 或原始业务数据。

### 运行示例

在仓库根目录运行，先按上节说明启用首次 JIT 编译。训练快速检查：

```bash
python benchmarks/training/msa_v1/benchmark.py --kernel indexer --case-suite smoke
```

推理 Prefill Indexer：快速检查与完整 128-case benchmark：

```bash
python -m benchmarks.inference.msa_v1.indexer.prefill.bf16.benchmark \
  --suite smoke --out agent/agent_benchmark/prefill_bf16_smoke.json
python -m benchmarks.inference.msa_v1.indexer.prefill.bf16.benchmark \
  --suite full --out agent/agent_benchmark/prefill_bf16_full.json
```

推理 Decode Indexer：完整 28-case benchmark：

```bash
python -m benchmarks.inference.msa_v1.indexer.decode.q8kv8.benchmark \
  --suite full --graph-calls 120 --warmup 5 --replays 20 \
  --out agent/agent_benchmark/decode_q8kv8_full.json
```

以上是 Indexer 的可执行示例；Attention benchmark 位于
[`benchmarks/inference/msa_v1/attention/`](benchmarks/inference/msa_v1/attention/)，
按 decode/prefill 与 dtype 选择对应入口。训练的完整用法见
[训练 benchmark](benchmarks/training/msa_v1/README.zh-CN.md)。

### 计时口径

输入构造、编译、plan 和 warmup 不计入 benchmark 指标。推理计时覆盖 CUDA Graph 内公开
`run()` 的完整 E2E 路径；Indexer 包含评分计算与 TopK。Prefill 通过不相交 tensor
轮换建立超过 2 倍 L2 的复用距离；Decode 默认每张 Graph 调用 120 次，并轮换输入
实现 cold-cache。默认 5 次 warmup、20 次 replay，报告每次调用的 median latency 和 CV。
Prefill 的每张 Graph 调用次数由 tensor slots 决定，不固定为 120。

`smoke` 用于快速检查；比较完整测试集的聚合结果时，使用不带 case 筛选的 `full`。
上述推理 Indexer 入口支持 `--baseline <baseline.json>`，用于比较相同 workload 的
E2E 性能。示例将结果保存至 Git 忽略的 `agent/` 目录；可通过 `--out` 选择输出路径。

## 致谢

感谢 [FlashAttention](https://github.com/Dao-AILab/flash-attention/tree/145b1010051dbfd4bdc41a0ae55d495b08d7a458) 和 [CUTLASS](https://github.com/NVIDIA/cutlass/tree/dc45f979ae336a235da1676b311f35efeb30149a) 团队的开源工作，为 MSA 的实现奠定了基础。

## 第三方许可证

本仓库使用 [MIT 许可证](LICENSE)。第三方来源与许可证声明见 [NOTICE](NOTICE)；
原有源码头部的版权及许可证不变。CUTLASS 子模块位于 `third_party/cutlass`（BSD-3-Clause）。
CuTe 训练和推理公共组件参考 FlashAttention，其 BSD-3-Clause 许可证全文收录于 [NOTICE](NOTICE)。
FlashInfer 派生 C++ 文件保留原 Apache-2.0 声明；上游继承的其他来源署名保留在 NOTICE 中。Python 运行时依赖各自遵循其发行包许可证。
