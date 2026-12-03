# non-mega MoE：attention DP2 x TP4 的 q=8 MoE TP8

[English](README.md) | 简体中文 | [mega MoE](../mega_moe/README.zh-CN.md)

`inference.high_tps.msa_v1.moe` 是单个 8 卡 NVLink 节点上的 non-mega q=8 MoE TP8，上游为
attention DP2 x TP4：约定、算术与输出都与 [mega MoE](../mega_moe/README.zh-CN.md) 相同，只是每次
调用以一条固定的 stage kernel 链（programmatic dependent launch 相连）执行，而不是单个 kernel。
数据并行组 `g`（rank `4g..4g+3`）持有 `n_g` 个 8 token 请求，一次调用服务布局 `(n_0, n_1)`：

| 项 | 约定 |
|---|---|
| 每 rank 的 hidden / residual / output | BF16 `[8 n_g, 6144]`，按请求排列，同组 4 个 rank 逐位相同 |
| 布局 | `n_0 + n_1` 为 1 或 7～64，每组至多 32；两个及以上请求的调用要求每组至少一个请求；不支持 2～6 个请求的调用 |
| 每次调用 | 每个 rank 四个按 stream 顺序执行的 kernel（单请求为五个）：route（各组的行推给另一组、router、top-4 选择、按 expert 分组）、FC1、FC2（shared 与 routed experts）和 combine（按 rank 顺序的 TP8 求和加 residual，归约回各 token 所在组）；route kernel 在之前的工作全部完成后开始，其余 kernel 以 programmatic 方式 launch |

`select_kernel(n_0, n_1)` 返回布局对应的 kernel；每个 kernel 是独立的扩展（`csrc/moe/<kernel>`）：

| Kernel | 每次调用的请求数 | 容量（每组，每次调用） |
|---|---|---|
| `b1` | 1（任一组） | 1，1 |
| `b7_16` | 7～16（每组至多 16） | 16，32 |
| `b17_32` | 17～32（每组至多 16） | 16，32 |
| `b33_63` | 33～63，或至多 63 个请求且某组超过 16 个请求的任何调用 | 32，64 |
| `b64` | 64（每组 32） | 32，64 |

`runner.prepare(..., kernel=...)` 可以改选容量能容纳该布局的其他 kernel。每种支持的布局，在相同
权重与输入行上的输出都与 mega MoE 逐位相同（数学见 [mega MoE README](../mega_moe/README.zh-CN.md)）。

## 用法

权重即 mega MoE 的 `MoeTp8Weights`（`shard_tp8_weights` 切出单 rank 分片）；生命周期与绑定规则
同 mega MoE，只是用本包的名字：

```python
from inference.high_tps.msa_v1.moe import create_moe_dp2tp8_context, create_moe_dp2tp8_runner

context = create_moe_dp2tp8_context(group=tp8_group, group_id="decoder-moe")
runner = create_moe_dp2tp8_runner(weights=weights, tp_context=context)
plan = runner.prepare(q_len=8, requests=(n0, n1), hidden=hidden_rows, residual=residual_rows)
output = plan.run()  # 本组的 [8 n_g, 6144] 行
```

所有 rank 按相同顺序、在 graph capture 之外集体创建 context、runner 与 plan；capture 前预热每个
plan；同一 context 的 plan 顺序执行（每个 rank 以相同顺序发出每次调用）；graph 与 GPU 工作结束后
集体调用 `context.close()`。本包的 context 只服务本包的 runner。首次使用某个 kernel 会编译其扩展
（设置 `ALLOW_JIT=1`）。在 decode layer 中，`create_decode_layer_context(..., moe_backend=None)`
选用本 MoE。

## 验证与性能测试

```bash
python -m pytest -q tests/inference/high_tps/msa_v1/moe/test_dispatch.py
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.moe.test_reference
ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m benchmarks.inference.high_tps.msa_v1.moe.benchmark
```

dispatch 测试检查每组至多 33 个请求的全部布局对应的 kernel。参考测试覆盖五个 kernel 上的 27 种
布局（均衡、非均衡与没有请求的组；均衡与随机路由），对照 mega MoE 测试的 FP64 累加参考与单决策
证明，并检查与 mega MoE 逐位相等、逐位重复、跨五个 kernel 的一张 CUDA Graph、请求独立性、极小
路由倍率、零 scale、零输入，以及拒绝非法用法（含 2～6 个请求的调用）。

8x B300（SM103，默认时钟；CUDA Toolkit 13.4、PyTorch 2.14.1、驱动 580.126.09，locality-domain
API 经 CUDA 13.4 兼容库提供）上的每次调用延迟（µs），benchmark 与方法同
[mega MoE 的延迟表](../mega_moe/README.zh-CN.md#验证与性能测试)（冷权重、CUDA Graph、取最慢 rank、
9 个样本的中位数、各臂轮换顺序，每个值取三轮的中位数）：

| 请求数 | Kernel | Non-mega MoE | Mega MoE（kernel） | Mega / non-mega 耗时比 |
|---|---|---|---|---|
| 1 | `b1` | 25.2 | 23.8（`b1`） | 0.95 |
| 7 | `b7_16` | 69.5 | 61.7（`b5_16`） | 0.89 |
| 8 | `b7_16` | 72.1 | 63.7（`b5_16`） | 0.88 |
| 12 | `b7_16` | 81.8 | 75.7（`b5_16`） | 0.93 |
| 16 | `b7_16` | 90.1 | 82.0（`b5_16`） | 0.91 |
| 20 | `b17_32` | 89.8 | 86.7（`b17_64`） | 0.97 |
| 24 | `b17_32` | 92.1 | 89.9（`b17_64`） | 0.98 |
| 28 | `b17_32` | 93.7 | 90.4（`b17_64`） | 0.96 |
| 32 | `b17_32` | 94.3 | 91.2（`b17_64`） | 0.97 |
| 36 | `b33_63` | 100.5 | 93.1（`b17_64`） | 0.93 |
| 44 | `b33_63` | 102.5 | 94.3（`b17_64`） | 0.92 |
| 52 | `b33_63` | 104.5 | 96.4（`b17_64`） | 0.92 |
| 60 | `b33_63` | 107.0 | 99.4（`b17_64`） | 0.93 |
| 64 | `b64` | 107.3 | 100.9（`b17_64`） | 0.94 |

non-mega MoE 每次调用比 mega MoE 多用 2～13% 的时间。
