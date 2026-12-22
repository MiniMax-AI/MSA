# MSA v1 推理算子

[English](README.md)

## 概览

MSA v1 提供 paged sparse attention 和 indexer 的 decode/prefill 接口。所有公开算子
均采用 `plan()` / `run()` 生命周期：`plan()` 接收请求级 metadata，`run()` 接收当前层
的张量并返回结果。

## 公开接口

| 算子 | 包 | 公开 wrapper |
| --- | --- | --- |
| Decode attention | `inference.msa_v1.attention.decode.<dtype>` | `BatchDecodeWithPagedKVCacheWrapper` |
| Prefill attention | `inference.msa_v1.attention.prefill.<dtype>` | `BatchPrefillWithPagedKVCacheWrapper` |
| Decode indexer | `inference.msa_v1.indexer.decode.<variant>` | `BatchDecodeIndexerWithPagedKVCacheWrapper` |
| [Decode block scores（池化 Key）](indexer/decode/README.zh-CN.md) | `inference.msa_v1.indexer.decode.interface` | `BatchDecodeBlockScoreWrapper` |
| Prefill indexer | `inference.msa_v1.indexer.prefill.<variant>` | `BatchPrefillIndexerWithPagedKVCacheWrapper` |

可用数据格式与约束：

- Attention：BF16 decode/prefill、Q8KV4 decode/prefill 和 Q8KV8 decode/prefill。
- Indexer：H=1/2/4 BF16 prefill、H=1/2/4 BF16/Q8KV4/Q8KV8 decode，以及 H=1/2/4 Q8KV8 prefill。
- BF16/Q8KV4/Q8KV8 decode indexer 支持 Q=1–16，输出 `[H,B*Q,16]`；
  `inference.msa_v1.indexer.decode.BatchDecodeIndexerPlan` 支持跨层共享及 Graph 内更新。
- BF16 paged prefill attention 支持 contiguous 和 SGLang-style strided K/V view。
- BF16 paged prefill indexer 支持 1/2/4 个本地 index head，输出为
  `[num_index_heads, total_q, 16]`。
- BF16 prefill `BatchPrefillBlockScoreWrapper` 基于 pooled key 返回 FP32 block 分数，不执行 TopK。
- Q8KV4 与 Q8KV8 decode attention 在 B200/SM100、B300/SM103 上支持 GQA=8/16，
  按实际 `Hq/Hkv` dispatch，输出 BF16；query length 由公开接口指定。
  Q8KV4 使用原生 CUTLASS C++，并保留 CUDA 13.5 或更新版本上的 SM107 GQA=16 支持。
- Q8KV8 prefill attention 支持 GQA group size 1、2、4、8 或 16。

SM107（Rubin）除 GQA=16 的 Q8KV4 decode attention 外，还支持 BF16/Q8KV8 prefill attention、
Q8KV8 prefill indexer、BF16/Q8KV8/Q8KV4 decode indexer、共享 decode plan、BF16/E4M3 decode
block scores，以及 dense/选定页 NVFP4-to-FP8 转换。完整 SM107 decode 路径要求
CUDA Toolkit >=13.5、CuTe DSL >=4.8.0（推荐 4.8.1）及支持 SM107 的 CUDA 版 PyTorch。
BF16 prefill indexer、Q8KV4 prefill attention、GQA=8 的 Q8KV4 decode attention 和固定版本
FlashInfer 的 BF16/Q8KV8 sparse decode backend 仍不支持 SM107。
包括 PyTorch 构建要求在内的详细信息见 [SM107 工具链要求](../../README.zh-CN.md#sm107-rubin)。

具体张量 shape、dtype 和调用示例见各算子目录中的 README。

## 通用数据契约

- 仅支持 paged KV cache；varlen 请求必须提供真实的长度 metadata。
- TopK logical page 可以离散、无序，不能假设连续或排序。
- TopK 有效项位于前缀，无效后缀为 `-1`；最后一个有效项必须是 local page。
- `plan()` 必须在 CUDA Graph capture 外调用。需要 graph capture 的路径应先 warmup，
  并在 capture 时使用预分配输出。
- Wrapper 不会为了绕过输入限制而隐式排序 TopK、复制或重排 K/V。

## 可选依赖与格式转换

NVFP4 到 E4M3 的 dense 转换和仅处理 TopK 选中页的 K/V 转换由 `inference.dequant` 提供。

BF16/Q8KV8 decode attention 使用外部 FlashInfer backend。仓库不分发 FlashInfer 源码或
cubin；通过 `python -m pip install -e '.[flashinfer]'` 安装固定的
`flashinfer-python==0.6.17`。该 adapter 不会隐式执行 FP4 dequant。

## 验证

- Decode correctness：96-case smoke suite 和 256-case full suite。
- Prefill correctness：32-case smoke suite 和 512-case full suite。
- 正确性测试对公开输出和必要辅助输出做全量 reference 比较。
- Decode full benchmark 使用 28 个 RL rollout case；Prefill 使用固定 128 个生产 case。
- Benchmark 报告 CUDA Graph 中公开 `run()` 全路径的 E2E latency。

共享 case、运行命令和测量方法见仓库根目录 [README](../../README.zh-CN.md)、
[inference data manifests](../../datas/inference/README.zh-CN.md)。

BF16 decode indexer 支持 H=1/2/4、Q=1–16；BF16 decode attention 支持 GQA=8/16。输入布局、metadata 和生命周期约束见 [BF16 indexer](indexer/decode/bf16/README.zh-CN.md) 与 [BF16 attention](attention/decode/bf16/README.zh-CN.md)。BF16 attention 与 Q8KV8 使用相同的可选 FlashInfer 0.6.17 依赖。

## Cache view

BF16、Q8KV8、Q8KV4 attention/indexer 的 cache 数据最后一个存储维度（dim）须连续。
对齐与 K/V 匹配要求见对应算子 README。
Q8KV4 scale 须页内紧密排列；仅页间 stride 可变，须覆盖完整一页，且起始地址与 page
stride 须 16 字节对齐。数据与 scale 的 page stride 可以不同。不提供 Q8KV4 prefill indexer。已 capture 的 cache 地址、shape 或 stride 改变时，
须重新 capture CUDA Graph。
