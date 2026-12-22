# MiniMax MSA

[English](README.md)

MiniMax Sparse Attention（MSA）为每个 query 选择 TopK block，并在选中的 block 上计算注意力。
本仓库提供 MSA v1 和 M3.1 High-TPS。[算法论文](https://github.com/MiniMax-AI/MSA/blob/d86bfc80135674a338550c348b32e1e6b0f27218/docs/MiniMaxSparseAttention.pdf)

[MSA v1](#msa-v1) · [M3.1 High-TPS](#m31-high-tps) · [安装](#系统要求与安装)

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

## 系统要求与安装

| GPU | Architecture | 状态 |
| --- | --- | --- |
| NVIDIA GB200/B200 | SM100 | 支持 |
| NVIDIA GB300/B300 | SM103 | 支持 |
| NVIDIA Rubin | SM107 | 部分 MSA v1 推理路径；见 [SM107 要求](#sm107-rubin) |

CUDA Toolkit（`nvcc`）最低要求为 **13.4**。SM107 上的 MSA v1 Q8KV4 decode attention 要求 **13.5** 或更高版本。

MSA v1 保留以下 CuTe DSL 最低版本要求：

```text
nvidia-cutlass-dsl[cu13]>=4.5.2
```

安装项目：

```bash
python -m pip install "/path/to/minimax_msa-0.1.0rc1-py3-none-any.whl"
python -c 'from importlib.metadata import version; print(version("minimax-msa"))'
python -m pip check
```

`minimax-msa` 同时包含训练和推理，发行版本独立于 `msa_v1` 算子名称。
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
python -m pip install -e ".[test]"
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
无输入张量的离线构建可用 `MM_SPARSE_TARGET_ARCH` 指定 `100a`、`103a`；
Q8KV4 decode attention、Q8KV4 decode indexer 和 NVFP4-to-FP8 转换也可指定 `107a`。
未设置时使用可见 GPU 的架构，无可见 GPU 时默认 `103a`。`TORCH_CUDA_ARCH_LIST` 由编译流程内部设置。
Q8KV4 Decode Attention 和 Decode Indexer 会检测工具链对 QMUL4 的支持，并据此选择 QMUL4 或精确的 FP16 路径。

BF16 和 Q8KV8 sparse decode 通过可选的外部 FlashInfer TRTLLM-GEN backend 提供。本仓库不包含
FlashInfer 源码或 cubin；使用 `python -m pip install -e '.[flashinfer]'` 安装
`flashinfer-python==0.6.17`。Q8KV4 decode 使用原生 CUTLASS C++；三种 decode attention
均支持 B200/B300 上的 GQA=8/16 和 BF16 输出，按实际 `Hq/Hkv` 选择实现。
Q8KV4 decode 另保留 SM107 的 GQA=16 支持，需要 CUDA Toolkit 13.5 或更新版本。

### SM107 (Rubin)

SM107 支持范围限于以下 MSA v1 推理路径，根据输入 tensor 所在设备选择：

- BF16/Q8KV8 prefill attention 和 Q8KV8 prefill indexer。
- GQA=16 的 Q8KV4 decode attention。
- BF16/Q8KV8/Q8KV4 decode indexer、共享 decode plan 和 BF16/E4M3 decode block scores。
- Dense 与选定页的 [NVFP4-to-FP8 转换](inference/dequant/nvfp4_to_fp8/README.zh-CN.md)。

完整 SM107 decode 路径要求 CUDA Toolkit **13.5 或更高版本**（含 `nvcc`）、兼容的
NVIDIA R615 或更新版本 driver，以及 `nvidia-cutlass-dsl[cu13]>=4.8.0`（推荐 4.8.1）。
上文通用 DSL 最低版本 4.5.2 适用于已有 SM100/SM103 路径，不适用于 SM107。
PyTorch 必须使用支持在 SM107 上执行、且 C++ JIT 的 `TORCH_CUDA_ARCH_LIST` 接受
`10.7a` 的 CUDA 构建（上游 PyTorch **2.14 或更高版本**，或具有相同支持的厂商构建）。
仅满足未限定版本的 `torch` 包依赖不足以保证 SM107 支持。单独使用 NVFP4 转换或 Q8KV4
decode indexer 时，CUDA Toolkit 最低要求仍为 13.4；这些 SM107 路径的运行验证使用 13.5。

SM107 上的 NVFP4-to-FP8 转换和 Q8KV4 decode indexer 使用 FP16 反量化 fallback，
在消费前饱和舍入到 E4M3。更换工具链后须重新构建编译产物，并在 CUDA Graph capture
之前预热所需配置。

SM107 支持不包括 BF16 prefill indexer、Q8KV4 prefill attention、GQA=8 的 Q8KV4 decode
attention，以及固定版本 FlashInfer 的 BF16/Q8KV8 sparse decode backend。
这也不表示训练或 High-TPS 算子支持 SM107。各算子的其他 shape、layout 和生命周期约束见其 README。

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

## Benchmark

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
