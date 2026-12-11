# Mega MoE：attention DP2 x TP4 的 q=8 MoE TP8

[English](README.md) | 简体中文 | [non-mega MoE](../moe/README.zh-CN.md) | [已弃用的 TP4 MoE](../deprecated/moe_tp4/README.zh-CN.md)

`inference.high_tps.msa_v1.mega_moe` 是单个 8 卡 NVLink 节点上的单 kernel q=8 MoE TP8，
上游为 attention DP2 x TP4，每次调用服务 1～64 个 8 token 请求。数据并行组 `g`
（rank `4g..4g+3`）持有 `n_g` 个请求，一次调用服务布局 `(n_0, n_1)`：

| 项 | 约定 |
|---|---|
| 每 rank 的 hidden / residual / output | BF16 `[8 n_g, 6144]`，按请求排列，同组 4 个 rank 逐位相同 |
| 布局 | `n_0 + n_1` 为 1～64，每组至多 32；两个及以上请求的调用要求每组至少一个请求 |
| 每次调用 | 每个 rank 一个 cooperative kernel：各组的行推给另一组，每个 rank 为全部 token 计算自己的 TP8 份额，每个 token 按 rank 顺序的求和归约回其所在组 |

`select_kernel(n_0, n_1)` 返回布局对应的 kernel；每个 kernel 是独立的扩展
（`csrc/mega_moe/<kernel>`）：

| Kernel | 每次调用的请求数 | 容量（每组，每次调用） | 每 rank 的 IPC arena |
|---|---|---|---|
| `b1` | 1（任一组） | 1，1 | 持有请求的每个组各 16 MiB |
| `b2` | 2（每组一个） | 1，2 | 16 MiB |
| `b3_4` | 3～4 | 4，6 | 32 MiB |
| `b5_16` | 5～16 | 16，32 | 112 MiB |
| `b17_64` | 17～64（每组至多 32） | 32，64 | 232 MiB |

`runner.prepare(..., kernel=...)` 可以改选容量能容纳该布局的其他 kernel（上表中的 kernel 或
`b17_64_ld`）；其他名字抛出 `ValueError`。`select_kernel` 在 5 个请求时从 `b3_4` 换到 `b5_16`、
在 17 个请求时从 `b5_16` 换到 `b17_64`，尽管 `b3_4` 最多容纳 6 个请求、`b5_16` 最多容纳 32 个：
每个 kernel 都能计算其容量容纳的任何布局，这两个切换点是针对 B300 的调优选择（例如
`kernel="b5_16"` 可服务 17～32 个请求、每组至多 16 个的调用）。

原有 kernel 名的对应：`b17_32`、`b33_63` 与 `b64` 对应 `b17_64`；`b17_32_ld`、`b33_63_ld` 与 `b64_ld`
对应 `b17_64_ld`。原有名字抛出 `ValueError`；以原有名字缓存的扩展不会复用，因此每个 kernel 首次使用时
都会编译（上线前预热每个 plan）。

数学与已弃用的 TP4 MoE `mega` backend（`../deprecated/moe_tp4`）一致：FP32 router、sigmoid、按 sigmoid + correction
bias 选 top-4、MXFP8 shared expert、NVFP4 routed experts、SwiGLU alpha 1.702 limit 7、
FP32 累加。每 rank intermediate 为 384（全局 3072）。各 rank 的 BF16 partial 按 rank 顺序
做 FP32 求和、舍入为 BF16 一次，再加 residual 并舍入一次。一个请求的输出不依赖同一调用中的
其他请求，同组 4 个 rank 返回逐位相同的行，重复调用逐位一致。单请求时，对同一 token 的输出与
已弃用的 TP8 attention 布局（`inference.high_tps.msa_v1.deprecated.moe_tp8`，token 复制到全部 8 个
rank）逐位相同。TP8 求和的是 8 个而不是 4 个 BF16 partial，因此 TP8 与 TP4 的输出相差约
4e-3 相对 L2。

## Locality domain

B300 有两个 locality domain（die），各有自己的 HBM 与 L2 分片；普通分配在两者之间交织。
`b17_64_ld` 是 `b17_64` 的变体（17～64 个请求，容量相同，自有 232 MiB arena），算术与输出相同，按 CTA 所在 SM 的 domain
安排 routed 工作：把 expert 0..63 的 routed 权重放在 domain 0、expert 64..127 的放在 domain 1，
大部分权重读取就留在发起读取的 die 上。

```python
from inference.high_tps.msa_v1.mega_moe import locality_domains_supported, place_routed_weights

if locality_domains_supported():
    weights = place_routed_weights(weights)  # 张量不变，routed 权重按 expert 摆放
runner = create_moe_dp2tp8_runner(weights=weights, tp_context=context, locality_domains=True)
```

`locality_domains` 默认关闭。打开后，若每个 rank 的 routed 权重都经 `place_routed_weights` 摆放、
且设备报告两个 locality domain，17～64 个请求的调用运行 locality-domain 变体；否则 runner 记录一次
原因并沿用默认 kernel（之后的调用也一样）。其他请求数始终运行默认 kernel，无论权重是否摆放。
摆放需要支持 locality-domain API 的驱动与 CUDA toolkit（CUDA 13.4 及以上）；其辅助扩展
（`csrc/mega_moe/locality`）与 kernel 一样在首次使用时编译。摆放后的权重保持原有形状、stride
与内容（每个张量一段虚拟地址），像普通张量一样释放。
在摆放后的权重上，1～16 个请求的调用的默认 kernel 比在普通分配上慢（见下文延迟表）：17～64 个
请求的调用占主导时再打开 locality domain，或为较小调用的 runner 另留一份未摆放的 routed 权重。

## 权重

`MoeTp8Weights` 持有一个 rank 的不可变权重，字段名、dtype 与布局同 `MoeWeights`
（`../deprecated/moe_tp4/README.zh-CN.md`），intermediate 为 384：FC1 `[768,6144]` / `[128,768,3072]`
（先 384 行 gate 再 384 行 up），FC2 `[6144,384]` / `[128,6144,192]`。
`shard_tp8_weights(rank, **full_weights)` 从全 intermediate（3072 通道）逻辑权重切出一个
rank 的分片：rank `r` 持有两半 FC1 的通道 `[384r, 384r+384)` 及对应的 FC2 列。
FC2 alpha 不含路由倍率；runner 只施加一次 `routed_scaling_factor`（默认 2.0）。

## 生命周期

初始化单节点 8 rank 的 `torch.distributed` group 并选好各 rank 的 CUDA 设备。所有 rank
按相同顺序、在 graph capture 之外集体创建 context、runner 与 plan：

```python
from inference.high_tps.msa_v1.mega_moe import (
    create_moe_dp2tp8_context,
    create_moe_dp2tp8_runner,
    shard_tp8_weights,
)

weights = shard_tp8_weights(rank, **full_weights)

context = create_moe_dp2tp8_context(group=tp8_group, group_id="decoder-moe")
runner = create_moe_dp2tp8_runner(weights=weights, tp_context=context)
# hidden_rows / residual_rows：本 rank 所在组 g = rank // 4 的 [8 n_g, 6144] 行。
plan = runner.prepare(q_len=8, requests=(n0, n1), hidden=hidden_rows, residual=residual_rows)

output = plan.run()  # 本组的 [8 n_g, 6144] 行
```

`hidden` 与 `residual` 是本组的 `[8 n_g, 6144]` 行（没有请求的组为 `[0, 6144]`，只出现在单请求
调用中）：连续、16 字节对齐、位于权重所在设备的 BF16 CUDA 张量，只读，零拷贝绑定，且组内
4 个 rank 上相同。context 为每个 kernel 每个 rank 持有一块 IPC arena（`b1` 两块，按持有请求的组
各一块），由第一个使用该 kernel 的 plan 创建；context 还持有其所有 plan 共享的输出张量，
`plan.output` 是其中本组的前若干行，每次调用覆盖。不同层、不同布局的 plan 共用一个 context。
capture 前在所有 rank 上预热每个 plan，在调用方的 CUDA Graph 中 capture `plan.run()`，同一
context 的 plan 顺序执行。这些 kernel 为 cooperative launch 并等待对端 rank，因此每个 rank 必须
以相同顺序发出每个 plan 的每次调用。graph 与未完成的 GPU 工作结束前保持权重、plan 与 context
存活，之后集体调用 `context.close()`。需要 SM100/SM103、同一节点上 8 个不同且支持 CUDA IPC 对等
访问的设备以及 CUDA toolkit；首次使用某个 kernel 会编译其扩展（设置 `ALLOW_JIT=1`）。

已弃用的 TP8 attention 布局通过 `inference.high_tps.msa_v1.deprecated.moe_tp8` 的
`create_moe_tp8_context(group=..., group_id=...)` 与
`create_moe_tp8_runner(weights=..., tp_context=...)` 使用同一份权重；该布局下每个 rank
都绑定请求的 `[8, 6144]` 行并接收输出。

## 验证与性能测试

```bash
python -m pytest -q tests/inference/high_tps/msa_v1/mega_moe/test_dispatch.py
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_moe.test_reference
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_moe.test_locality
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.deprecated.moe_tp8.test_reference
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m benchmarks.inference.high_tps.msa_v1.moe.benchmark --locality
```

dispatch 测试检查每组至多 33 个请求的全部布局对应的 kernel（含与不含 locality domain）。参考测试
覆盖五个 kernel 上的 40 种布局（含非均衡布局与没有请求的组），每个请求 4～32 个活跃 expert 的均衡与随机路由，
对照 FP64 累加的独立参考：相对 L2 不超过 2e-3，逐元素 `isclose(rtol=0.02, atol=0.0625)`，
每次调用至多两行例外，且每个例外行都能由该 token 的一个量化决策翻转逐位解释。测试还检查
逐位重复、同组 4 个 rank 一致、跨五个 kernel 的 plan 的一张 CUDA Graph 等于 eager 以及修改输入后回放、
请求独立性、极小路由倍率、零 scale、零输入、任一组单请求时与已弃用 TP8 布局逐位相等，以及
拒绝非法用法。locality 测试（在有两个 locality domain 的设备上）检查摆放后的权重、SM 表、
locality-domain kernel 对照参考以及与默认 kernel 逐位一致（两种 kernel 各自换用另一种权重摆放也逐位
一致）、locality-domain kernel 在 32、63、64 个请求下各连续 2000 次调用，以及未摆放权重时的回退。

8x B300（SM103，默认时钟）上单请求的每次调用延迟（µs），TP4 对比 DP2 x TP8 kernel `b1`：每个
graph 在每 rank 12 组轮换的权重/输入上回放 96 次调用，每次调用后接一个非 PDL 的 16 MiB 拷贝
（单独计时后扣除），取最慢 rank，各变体交错采样，每个值为 31 个样本的四分位均值再取三轮平均。
TP4 为同一节点 4 张卡上已弃用的 `../deprecated/moe_tp4` 的 `mega` backend；DP2 x TP8 使用组 0，
数字包含入口推送与归约到 owner 组。

| 活跃 expert | TP4 | DP2 x TP8 | 加速比 |
|---|---|---|---|
| 10 | 36.2 | 27.1 | 1.34x |
| 20 | 44.6 | 30.7 | 1.45x |
| 28 | 48.5 | 32.9 | 1.47x |
| 32 | 53.0 | 34.8 | 1.52x |
| 28，随机路由 | 48.9 | 33.3 | 1.47x |
| 几何平均 | 45.9 | 31.7 | 1.45x |

三轮的几何平均加速比分别为 1.44x、1.44x、1.47x；未锁频时每个场景在各轮之间约有 ±3% 的波动。
整层 benchmark（`../decode_layer/README.zh-CN.md`）给出每种请求数下的 MoE 耗时。

8x B300（SM103，默认时钟；CUDA Toolkit 13.4、PyTorch 2.14.1、驱动 580.126.09，locality-domain
API 经 CUDA 13.4 兼容库提供）上 1～64 个请求的每次调用延迟（µs，
`benchmarks.inference.high_tps.msa_v1.moe.benchmark --locality`，`--requests` 设为表中的请求数）：
均衡的 DP2 布局，合成路由（每个请求把 32 条路由分散到自己的 18 个 expert），8 套不同的权重轮流调用，
使每次调用都从 HBM 读取权重；每个 CUDA Graph 含 32 次调用，取连续两次回放中的第二次，取最慢 rank，
每个臂取 9 个样本的中位数（全部样本与中位数相差在 0.9% 以内），各臂轮换顺序采样；每个值取三轮的
中位数。“摆放后的权重”两列为
`locality_domains=True` 的 runner 运行在 `place_routed_weights` 摆放的权重上。

| 请求数 | Kernel | 默认权重 | Kernel，摆放后的权重（`locality_domains=True`） | 摆放后的权重 | 加速比 |
|---|---|---|---|---|---|
| 1 | `b1` | 23.8 | `b1` | 25.2 | 0.95x |
| 4 | `b3_4` | 45.9 | `b3_4` | 54.4 | 0.84x |
| 7 | `b5_16` | 61.7 | `b5_16` | 74.0 | 0.83x |
| 8 | `b5_16` | 63.7 | `b5_16` | 75.0 | 0.85x |
| 12 | `b5_16` | 75.7 | `b5_16` | 87.8 | 0.86x |
| 16 | `b5_16` | 82.0 | `b5_16` | 101.4 | 0.81x |
| 20 | `b17_64` | 86.7 | `b17_64_ld` | 86.3 | 1.00x |
| 24 | `b17_64` | 89.9 | `b17_64_ld` | 88.6 | 1.01x |
| 28 | `b17_64` | 90.4 | `b17_64_ld` | 89.4 | 1.01x |
| 32 | `b17_64` | 91.2 | `b17_64_ld` | 90.3 | 1.01x |
| 36 | `b17_64` | 93.1 | `b17_64_ld` | 91.3 | 1.02x |
| 44 | `b17_64` | 94.3 | `b17_64_ld` | 92.6 | 1.02x |
| 52 | `b17_64` | 96.4 | `b17_64_ld` | 94.4 | 1.02x |
| 60 | `b17_64` | 99.4 | `b17_64_ld` | 96.4 | 1.03x |
| 64 | `b17_64` | 100.9 | `b17_64_ld` | 98.0 | 1.03x |

20～64 个请求时 locality-domain kernel 耗时至多少 3%；同样在摆放后的权重上，1～16 个请求的默认
kernel 比在普通分配上多用 6～24% 的时间。
