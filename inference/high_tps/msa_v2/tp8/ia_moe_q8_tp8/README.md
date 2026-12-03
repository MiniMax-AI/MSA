# TP8 Attention Layer Stack

[简体中文](README.zh-CN.md)

`IaMoeStackAttentionTp8Wrapper` runs a single request's eight-token verify step on
one node of eight B300 GPUs. Attention owns 16 query heads per rank and reads a
replicated K cache. The indexer keeps DCP8 block sharding, and FFN/MoE keeps TP8.

The TP8 backend has its own CUDA sources and compilation cache. Updating its
kernel sources leaves the DCP8 backend's source cache unchanged.

Use CUDA Toolkit 13.4 or newer. Every GPU needs at least 148 SMs. The persistent
kernels require exclusive use of the participating GPUs while a call runs.

The `plan()`, `run()` and `close()` arguments match
[`ia_moe_q8_dcp8`](../ia_moe_q8_dcp8/README.md). The attention cache shape differs:

| Cache | Shape on each rank |
|---|---|
| `cache` | uint8 `[128 L, 1, 256]`, replicated; global row `p` is row `p` |
| `idx_cache` | uint8 `[L, 4, 64]`, DCP8 |
| `idx_cache_scales` | uint8 `[L, 4, 8]`, DCP8 |
| `idx_tail` | BF16 `[32, 128]`, replicated |

Here `L = ceil(cache_capacity / 128)`. Compact index block `b` remains on rank
`b % 8` at local slot `b // 8`. The attention's key groups, quantization and split
reduction order follow the DCP8 numerical contract. Output shapes, weights,
lookahead and capture-row semantics are unchanged.

```python
from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig

cfg = EngineConfig(world_size=8, attention_parallel="tp8", max_context=131072)
engine = DecodeEngine(cfg, rank, device)
# Use the existing TP8 weight source, then plan(), capture() and generate().
```

`attention_parallel="auto"` retains the existing DCP8 attention path. Replicating
the attention cache adds about 1.86 GiB per rank at 128K context over 68 layers.
The index cache and weight sharding do not change.
