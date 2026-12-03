# Deprecated: q=8 MoE TP8 for the TP8 attention layout

English | [简体中文](README.zh-CN.md)

`inference.high_tps.msa_v1.deprecated.moe_tp8` runs the q=8 MoE TP8 for one
request with its eight tokens replicated on all eight ranks (TP8 attention
layout); it is kept for comparison. It takes the weights of
[mega_moe](../../mega_moe/README.md) (`MoeTp8Weights`, `shard_tp8_weights`),
whose numerics it shares, and holds its own context, runner, plan and kernel
loader (`create_moe_tp8_context(group=..., group_id=...)`,
`create_moe_tp8_runner(weights=..., tp_context=...)`, kernel tree
`csrc/deprecated/moe_tp8_mega`): every rank binds the request's BF16
`[8, 6144]` hidden and residual rows and receives the output. Lifecycle, tests
and latency are documented in the mega_moe README.
