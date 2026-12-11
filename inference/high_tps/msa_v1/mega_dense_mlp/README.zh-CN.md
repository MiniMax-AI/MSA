# Mega dense MLP：attention DP2 x TP4 下的 q=8 dense 层 MLP TP8

[English](README.md) | 简体中文 | [Mega MoE](../mega_moe/README.zh-CN.md)

`inference.high_tps.msa_v1.mega_dense_mlp` 是 MiniMax-M3.1 第 0–2 个 dense 层 MLP
（SwiGLU-OAI，intermediate 12288，MXFP8 权重）的单 kernel TP8 实现，运行在一个 8 GPU
NVLink 节点上，前接 attention DP2 x TP4，每次调用服务 2–64 个请求、每个请求 8 个 token。
数据并行组 `g`（rank `4g..4g+3`）持有 `n_g` 个请求；一次调用服务布局 `(n_0, n_1)`：

| 项目 | 契约 |
|---|---|
| 每 rank 的 hidden / residual / output | BF16 `[8 n_g, 6144]`，按请求排列，同组 4 个 rank 逐位相同；hidden 为 post-attention norm，residual 为 attention residual |
| 布局 | `n_0, n_1 >= 1`，`n_0 + n_1 <= 64`，每组至多 32 |
| 每次调用 | 每个 rank 一个 cooperative kernel：各组的 MXFP8 行推送到另一组，每个 rank 为全部 token 计算自己的 TP8 部分，每个 token 按 rank 顺序求和后回到本组 |

`select_kernel(n_0, n_1)` 返回布局对应的 kernel；每个 kernel 是独立的 extension
（`csrc/mega_dense_mlp/<kernel>`）：

| Kernel | 每次调用的请求数 | 容量（每组，每次调用） |
|---|---|---|
| `b2` | 2（每组 1 个） | 1, 2 |
| `b3_4` | 3–4 | 3, 4 |
| `b5_16` | 5–16 | 15, 16 |
| `b17_32` | 17–32 | 31, 32 |
| `b33_64` | 33–64 | 32, 64 |

`runner.prepare(..., kernel=...)` 可以选择容量能容纳该布局的其他 kernel。

计算：输入行量化为 MXFP8（每 32 个值一个 UE8M0 scale，E4M3 RNE）；FC1（gate 与 up，
各为本 rank 的 1536 个通道）FP32 累加后舍入为 BF16；SwiGLU-OAI（alpha 1.702，limit 7）
以 FP32 计算，舍入为 BF16 后重新量化为 MXFP8；FC2 FP32 累加得到本 rank 的 BF16 partial。
每个 token 的 8 个 partial 按 rank 顺序以 FP32 求和、只舍入一次为 BF16，再加 residual、
只舍入一次。一个请求的输出不依赖同一次调用中的其他请求，同组 4 个 rank 返回逐位相同的行，
重复调用逐位相同。

## 输入与生命周期

```python
from inference.high_tps.msa_v1.mega_dense_mlp import (
    create_dense_mlp_dp2tp8_context, create_dense_mlp_dp2tp8_runner, shard_tp8_dense_weights)

context = create_dense_mlp_dp2tp8_context(group=cpu_group, group_id="dense")   # 8 个 rank 集体调用
weights = shard_tp8_dense_weights(rank, gate_up_weight=..., gate_up_weight_sf=...,
                                  down_weight=..., down_weight_sf=...)
runner = create_dense_mlp_dp2tp8_runner(weights=weights, tp_context=context)   # 每个 dense 层一个
plan = runner.prepare(q_len=8, requests=(n0, n1), hidden=hidden, residual=residual)
out = plan.run()                                                                # 可 capture
```

| 操作数（每 rank） | dtype | shape |
|---|---|---|
| `fc1_weight` / `fc1_weight_sf` | E4M3 / UE8M0 | `[3072,6144]` / `[3072,192]`（本 rank 的 gate 行，然后是 up 行） |
| `fc2_weight` / `fc2_weight_sf` | E4M3 / UE8M0 | `[6144,1536]` / `[6144,48]` |
| `hidden`、`residual` | BF16 | `[8 n_g, 6144]` |

`shard_tp8_dense_weights` 从完整的 checkpoint 权重切片（gate_up `[24576,6144]`：先是全部
gate 行，再是全部 up 行；down `[6144,12288]`；scale 按行排列）：rank `r` 持有 intermediate
通道 `[1536 r, 1536 r + 1536)`。权重在创建 runner 时绑定，plan 或 graph 使用期间不得修改；
hidden 和 residual 在创建 plan 时绑定，两次调用之间可以原地修改。`plan.output` 是 context
共享输出中本组的行，该 context 任一 plan 的下一次调用会覆盖它。

在每个 rank 上按相同顺序、在 graph capture 之外创建 context、runner 和 plan。同一 context
上的调用串行执行：每个 rank 在同一个 stream 上按相同顺序发起相同的调用。集体调用
`context.close()` 之前，先销毁 graph 并完成所有未完成的工作。需要 SM100/SM103、同一节点上
8 个支持 CUDA IPC peer access 的不同设备以及 CUDA toolkit；首次使用时编译对应 kernel 的
extension（设置 `ALLOW_JIT=1`）。运行验证覆盖 SM103（B300）；SM100 仅完成编译检查。

## 验证

```bash
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_dense_mlp.test_reference
```

测试覆盖每个 kernel 的边界布局和 DP 不均衡布局，对照与 kernel 量化点相同、FP32 累加的
reference。与之不同的每一行，都必须能从 FP64 累加的 reference 出发，翻转若干与边界距离在
kernel FP32 误差界内的舍入决定后逐位复现：至多 2 个该 token 的 FC1 输出或激活，然后每个
不同元素至多 3 个 FC2 partial（`certificate.py`）。测试还要求重复调用逐位相同、组内 rank
逐位相同、输入变化时的连续调用正确，并报告每个布局的 CUDA Graph 单次调用耗时。
