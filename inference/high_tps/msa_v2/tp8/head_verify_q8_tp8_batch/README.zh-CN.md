# 批量 TP8 verify 步 head（`inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch` 在单节点 8 张 GPU 上，每次调用为 2 .. 64 个请求（每请求
8 行）计算 M4 verify 步的 head，每个 rank 一条由三次依赖 kernel launch 组成的短链：对本次调用的行做最终
Gemma RMSNorm，计算本 rank 在 200064 行 `lm_head` 中 25008 行分片的 BF16 logits，求每行的 argmax 并在 kernel
内跨 8 个 rank 合并为全局 argmax（值降序，相等时取较小 id），再对每个请求按其草稿 token 运行贪心接受链。无论请求
数多少，分片每次调用只以一次 tensor-core GEMM 读取一遍，覆盖本次调用的所有行。

单请求的步由单请求 head 服务（[`head_verify_q8`](../../head_verify_q8/README.zh-CN.md) 的
`HeadVerifyDecodeTp8Wrapper`）。

## 安装与依赖

- PyTorch（带 CUDA 与 NCCL 后端），以及已初始化、world size 为 8 的默认 `torch.distributed` 进程组。
- CUDA Toolkit 13.4（已验证的版本）；JIT 构建目标为 `sm_103a`（模块 `head_verify_q8_tp8_batch`，编译期常量
  `M3_WORLD=8`、`M3_GRID=148`、`M3_HEAD_BCAP=64`）。
- 单节点内由 NVLink 互连的 8 张 SM103（B300）GPU（对端内存经 CUDA IPC 映射），每张至少 148 个 SM。

## 公开 API

```python
from inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch import (
    MAX_REQUESTS, MIN_REQUESTS, WORLD_SIZE, HeadVerifyDecodeOutputs, HeadVerifyDecodeTp8BatchWrapper, max_requests,
    vocab_shard)

class HeadVerifyDecodeTp8BatchWrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_gamma: torch.Tensor, lm_head_shard: torch.Tensor, max_requests: int | None = None) -> None
    def run(self, hidden, residual, draft_tokens, accept_override, *, num_requests, slots, rows_cap: int | None = None,
            target_predict=None, accept_len=None, hidden_norm=None, top_logit=None) -> HeadVerifyDecodeOutputs
    def close(self) -> None
    device, rank, world_size, max_requests, retained_bytes, arena_bytes   # 属性
```

- 导出的名字：`HeadVerifyDecodeTp8BatchWrapper`；`HeadVerifyDecodeOutputs`（`run()` 返回的具名元组：
  `target_predict`、`accept_len`、`hidden_norm`、`top_logit`）；`MAX_REQUESTS`（64，一次调用最多服务的请求数）、
  `MIN_REQUESTS`（2）、`WORLD_SIZE`（8）；以 `world_size` 为参数（只接受 8）的函数 `max_requests`（64）与
  `vocab_shard`（25008，一个 rank 的 `lm_head` 行数）。
- `plan()` 为集体调用（8 个 rank，`world_size` = 8）并同步 GPU：把本 rank 的 `lm_head` 分片打包成 GEMM 的权重块，
  复制 norm 权重，并映射跨 rank 内存。`max_requests`（R，2 .. 64，默认 64）决定 `run()` 接收的缓冲大小。必须在
  CUDA Graph capture 之外执行。进程组未初始化或在 `close()` 之前再次调用时抛出 `RuntimeError`；`world_size` 不为 8
  或 R 不在 2 .. 64 内时抛出 `ValueError`。随后每个 rank 在第一次集体通信之前检查进程组（8 个 rank，`rank` 为本
  进程的 rank）、本卡 GPU（至少 148 个 SM）与两个张量；一次集体通信汇总结果，任一 rank 失败时所有 rank 都抛出
  `RuntimeError`。权重打包、kernel 驻留与 arena 分配的失败也以同样方式在交换跨 rank 内存之前达成一致。
- 每个 rank 的显存，从 `plan()` 保持到 `close()`：打包成权重块的 `lm_head` 分片（342 MiB）、GEMM 的 split-K
  部分和缓冲（37 MiB）与复制的 norm 权重（`retained_bytes`），以及一块被所有对端映射的 8 MiB arena
  （`arena_bytes`）。
- `run()` 在当前 stream 上发出三次依赖 launch，不做 host-device 同步；四个输出都由调用者提供时不分配内存，可被
  CUDA Graph capture。`num_requests` 与 `slots` 是必需的 device 字。`close()` 为集体调用，可重复调用。
- 等待：GEMM kernel 内的等待超过 30 s 即 trap，launch 以 CUDA 错误失败（CUDA context 随之不可再用），而不是挂起。
  FINISH kernel 的跨 rank 交换没有超时地等待每个对端的记录：某个 rank 不执行它在一次调用中的部分时，其他 rank 的
  FINISH kernel 会一直等待。
- 接口命名：本模块在 FlashInfer 中没有对应接口；名字沿用单请求包 `head_verify_q8`。

## 数据契约

`plan()`：`norm_gamma` BF16 [7168]（按 `1 + gamma` 使用）；`lm_head_shard` BF16 [25008, 7168]，rank `r` 传入
`lm_head.weight` 的行 `[25008 r, 25008 r + 25008)`。

`run()`（R = `max_requests`；调用处理行 `[0, 8 B)`，B 为 device 字 `num_requests`；行 `8 b + j` 属于请求
`slots[b]`，该 id 索引各个按请求组织的张量）：

| 张量 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `hidden`、`residual` | BF16 | [8 R, 7168] | 最后一层的 `hidden_states` 与 `residual_out`，各 rank 相同 |
| `draft_tokens` | int32 | [8 R] 或 [R, 8] | 请求 `rid` 的 `[bonus, d1 .. d7]` 位于 `[8 rid, 8 rid + 8)` |
| `accept_override` | int32 | [R] | 按请求 id：0 = 贪心比较，`k` 属于 `[1, 8]` = 恰好接受 `k` 个 |
| `num_requests` | int32 | [1] | device 字 B，取值 `[2, R]` |
| `slots` | int32 | [R] | `slots[b]` = 行 `[8 b, 8 b + 8)` 的请求 id |
| `rows_cap` | int | | 8 的倍数，满足 `max(16, 8 B) <= rows_cap <= 8 R`：launch 网格（默认 `8 R`） |
| `target_predict`、`top_logit` | int32 / FP32 | [8 R] | 按行输出 |
| `accept_len` | int32 | [R] | 按请求 id 输出 |
| `hidden_norm` | BF16 | [8 R, 7168] | 按行输出 |

数值：`z = RN(FP32(hidden) + FP32(residual))`，`hidden_norm = B(RN(RN(z rs) RN(1 + gamma)))`，其中
`rs = (mean(z^2) + 1e-6)^-1/2`；每个 logit 以 FP32 累加 7168 个乘积，舍入一次到 BF16 后再比较。舍入规则与单请求
head 相同，但 logits 的 FP32 累加顺序不同（K 的切分只取决于几何的 tensor-core GEMM），因此结果与单请求 head 不逐位
相同，近似并列时可能选出不同的 id。每行的结果与同一调用中的其他行无关。所有输出在各 rank 上一致。

## 支持范围

- 已验证：单节点 8 x B300（SM103，148 SM），CUDA IPC，每次调用 2 .. 64 个请求。
- 只编译 `sm_103a`。没有 SM100 / B200 实现，**B200 未验证**。
- world size 为 8，每请求 8 行，V = 200064。

## 测试

单节点 8 GPU 上：

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_head_verify_q8_tp8_batch.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

不使用 `torchrun` 与 `--high-tps-perf` 时，`python -m pytest tests/inference/high_tps/msa_v2/test_head_verify_q8_tp8_batch.py`
只运行无需 GPU 的几何与 plan 检查。
