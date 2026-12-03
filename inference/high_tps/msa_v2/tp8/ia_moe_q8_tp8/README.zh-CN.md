# TP8 Attention Layer Stack

[English](README.md)

`IaMoeStackAttentionTp8Wrapper` 在单节点八张 B300 上运行单请求的八 token verify 步。
Attention 每个 rank 负责 16 个 query head，读取复制的 K cache；indexer 保持 DCP8
分块，FFN/MoE 保持 TP8。

TP8 backend 使用独立的 CUDA 源码与编译缓存。更新它的 kernel 源码不会改变 DCP8
backend 的源码缓存。

需要 CUDA Toolkit 13.4 或更新版本，每张 GPU 至少有 148 个 SM。持久 kernel 运行期间
需要独占参与调用的 GPU。

`plan()`、`run()`、`close()` 的参数与
[`ia_moe_q8_dcp8`](../ia_moe_q8_dcp8/README.zh-CN.md) 相同，attention cache 的形状有区别：

| Cache | 每个 rank 上的形状 |
|---|---|
| `cache` | uint8 `[128 L, 1, 256]`，复制；全局第 `p` 行存于第 `p` 行 |
| `idx_cache` | uint8 `[L, 4, 64]`，DCP8 |
| `idx_cache_scales` | uint8 `[L, 4, 8]`，DCP8 |
| `idx_tail` | BF16 `[32, 128]`，复制 |

其中 `L = ceil(cache_capacity / 128)`。压缩 index block `b` 仍位于 rank `b % 8`
的本地 slot `b // 8`。Attention 的 key 分组、量化和 split 归约顺序沿用 DCP8 的
数值合同，输出形状、权重、lookahead 和捕获行语义保持一致。

```python
from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig

cfg = EngineConfig(world_size=8, attention_parallel="tp8", max_context=131072)
engine = DecodeEngine(cfg, rank, device)
# 使用现有 TP8 权重来源，再调用 plan()、capture() 和 generate()。
```

`attention_parallel="auto"` 保留现有 DCP8 attention 路径。68 层、128K 上下文下，
复制 attention cache 每个 rank 约多用 1.86 GiB；index cache 和权重的分片方式不变。
