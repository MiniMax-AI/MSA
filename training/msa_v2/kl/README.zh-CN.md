# MSA v2 sparse KL backward

[English](README.md)

`msa_v2.kl.backward` 使用 BF16 teacher Q/K、BF16 indexer Q/K、FP32 自然对数
LSE 和变长稀疏选择，计算 FP32 indexer 梯度。支持 SM100/SM103，teacher
heads/dimension 为 128/256，indexer heads/dimension 为 16/128，block 为
16 tokens，每个 query 最多选择 128 个 blocks。

两种 method 均要求 `nvidia-cutlass-dsl[cu13]>=4.8.1`。

## 用法

```python
from msa_v2 import kl

dqi, dki = kl.backward(
    q, k, lse, qi, ki, lsei, topk_idx, topk_length,
    cu_seqlens_q=cu_q, cu_seqlens_kv=cu_k,
    fragment_indices=fragments,
    method="2-k",
    ignore_local_block=True,
)
```

`q` / `qi` 形状为 `[Nq, 128, 256]` / `[Nq, 16, 128]`，`k` / `ki` 形状为
`[Nk, 1, 256]` / `[Nk, 1, 128]`。LSE 形状分别为 `[Nq, 128]` 和 `[Nq, 16]`。
`topk_idx` / `topk_length` 为 INT32 `[1, Nq, 128]` / `[1, Nq]`；如果选中了
query 当前的 local block，该 block 位于有效项末尾。输入须为同一设备上的连续
CUDA tensor。输出为 FP32 `[Nq, 16, 128]` 和 `[Nk, 1, 128]`。

| 选项 | 契约 |
| --- | --- |
| `method="2-k"`（默认） | 两阶段实现；interface 内部申请临时 workspace。 |
| `method="1-k"` | 原有融合实现。 |
| `deterministic=True` | Compact KI 的两种 method 均支持；在相同设备与软件构建下固定累加顺序。展开 token 的 KI 需要 `method="1-k"`。 |
| `ignore_local_block=True` | 排除 local block；传入对应的 nonlocal teacher/indexer LSE。默认 `False`。 |
| `sm_scale`、`sm_scale_i` | Teacher/indexer score scale；默认各自 head dimension 的平方根倒数。 |
| `loss_coeff` | 梯度乘数；默认 `1.0`。 |

可选的 `fragment_indices` 将 fragment 的 K 起点指向共享前缀，其 K 终点仍为
原 fragment 的终点。空 nonlocal 集合的 LSE 为 `-inf`，梯度为零。未启用确定性模式时，不同调用的累加顺序可能变化。

## Compact KI

向 `kl.backward` 传入 `cu_seqlens_ki`（连续的 CUDA INT32 `[B+1]`），即可
直接使用 Indexer 的 compact KI。此时 KI 和 dKI 的形状为
`[Ncenters, 1, 128]`，每个 center 代表四个原始 tokens。
`cu_seqlens_ki[root]` 指定 fragment 共享前缀的物理 center 起点。
偏移、物理 padding 和共享前缀映射须与 Indexer metadata 一致。
TopK ID 仍表示逻辑 16-token block；`lse`、`lsei` 的形状及原始 token
空间上的归一化定义不变。Padding centers 的梯度为零，无需展开 KI/dKI。
稠密操作数的存储地址须按 16 bytes 对齐；连续的 INT32 TopK metadata
只要求元素对齐。

Compact KI 的两种 method 均支持 `deterministic=False`（默认）及
`deterministic=True`。省略
`cu_seqlens_ki` 时仍使用原有展开 token 路径，包括 `method="1-k"`
及其确定性模式。

## Workspace 与 CUDA Graph

临时 buffer 由单次调用拥有，不存入进程级全局缓存，调用方不需要传入 workspace。
Compact KI 在 `deterministic=True` 下的临时张量预算分别为 `method="2-k"` 的
1,000,000,000 字节和 `method="1-k"` 的 1,110,000,000 字节，不含调用方输入与最终输出。
大规模输入分块处理。逐位重复性适用于同一 GPU 与软件
构建下的普通调用及 CUDA Graph 重放，不承诺不同 method 或设备之间逐位一致。
在 CUDA Graph 外，排队的计算完成后，临时存储可被复用。CUDA Graph 可能为 replay
在私有内存池中保留分配，这与单次调用的存活 workspace 不同。Capture 前先预热
所选配置。

## 验证

```bash
PYTHONPATH=training:. pytest tests/training/msa_v2/cute/test_kl_loss.py tests/training/msa_v2/cute/test_kl_two_stage.py tests/training/msa_v2/cute/test_kl_compact.py --msa-suite full
```
