# 已弃用：TP8 attention 布局的 q=8 MoE TP8

[English](README.md) | 简体中文

`inference.high_tps.msa_v1.deprecated.moe_tp8` 在单请求的 8 个 token 复制到全部 8 个 rank
（TP8 attention 布局）时执行 q=8 MoE TP8，仅用于对比。它使用
[mega_moe](../../mega_moe/README.zh-CN.md) 的权重（`MoeTp8Weights`、`shard_tp8_weights`）并共享其数值约定，
自身持有 context、runner、plan 与 kernel 加载器（`create_moe_tp8_context(group=..., group_id=...)`、
`create_moe_tp8_runner(weights=..., tp_context=...)`，kernel 源码树 `csrc/deprecated/moe_tp8_mega`）：
每个 rank 都绑定请求的 BF16 `[8, 6144]` hidden 与 residual 行并接收输出。生命周期、测试与延迟见
mega_moe 的 README。
