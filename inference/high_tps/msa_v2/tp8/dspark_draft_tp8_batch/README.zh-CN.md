# 批量 TP8 DSpark 草稿步（`inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch` 在单节点 8 张张量并行 GPU 上为每步 2 .. 64 个贪心请求运行
M4 投机解码步的 DSpark 草稿。一步是调用者 stream 上服务本步全部请求的一条 programmatic dependent launch 链：
把已接受的 verify 行提交进上下文缓存，对每个请求的锚点 token 与六个 mask token 运行五个解码层，再运行 `lm_head`
与七个顺序执行的贪心 markov 步。投影、FFN 与 `lm_head` 以 tensor-core GEMM 覆盖本次调用全部请求的行，因此每份
权重每步只读取一次。

每个请求每层保留 2048 行上下文 K / V 的滑动窗口环。单请求的步由单请求草稿
[`dspark_draft_tp8`](../dspark_draft_tp8/README.zh-CN.md) 服务，其上下文缓存采用另一种布局（按绝对位置存行）。

## 安装与依赖

- PyTorch（带 CUDA 与 NCCL 后端），以及已初始化、world size 为 8 的默认 `torch.distributed` 进程组。
- CUDA Toolkit 13.4（已验证的版本）；JIT 构建目标为 `sm_103a`（模块 `dspark_draft_tp8_batch`，编译期常量
  `DSPARK_TP=8`、`DSPARK_BCAP=64`、`DSPARK_CTX_RING=2048`）。
- 单节点内由 NVLink 互连的 8 张 SM103（B300）GPU（对端内存经 CUDA IPC 映射）。`plan()` 接受 120 .. 160 个 SM 的
  GPU，只验证过 148 个 SM。kernel 为持久 kernel，每个 SM 一个 CTA；草稿步运行时 GPU 上不要有其他 kernel。

## 公开 API

```python
from inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch import (
    CONTEXT_RING, MAX_REQUESTS, MIN_REQUESTS, WORLD_SIZE, DSparkDraftDecodeTp8BatchWrapper, context_ring,
    draft_plan_tensors, ffn_per_rank, max_requests, q_heads_per_rank, vocab_shard)

class DSparkDraftDecodeTp8BatchWrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, weights: Mapping[str, torch.Tensor],
             embed_table: torch.Tensor, lm_head_shard: torch.Tensor, rope: torch.Tensor, aux8: torch.Tensor,
             cache_capacity: int, mask_token_id: int, rms_norm_eps: float = 1e-6, max_requests: int | None = None,
             shared_context: "DSparkDraftDecodeTp8BatchWrapper | None" = None) -> None
    def reset(self, rid: int = 0) -> None
    def commit(self, start: int, rows: int, *, rid: int = 0, slot: int = 0) -> None
    def draft(self, anchor: int, past: int, *, rid: int = 0, slot: int = 0) -> torch.Tensor
    def bind_step(self, past_verify, accept_len, draft_tokens, *, num_requests, slots) -> None
    def run_step(self, parity: int, requests_cap: int | None = None) -> None
    def close(self) -> None
    ids: torch.Tensor                      # int32 [64 x 7]：请求槽 b 的草稿 id 位于 [7 b, 7 b + 7)
    hidden: torch.Tensor                   # 属性，bf16 [64 x 7, 7168]：最近一次调用的最终归一化行
    def context_cache(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]   # bf16 [64 x 2048, 256] 的 K 与 V
    def context_rows(self, layer: int, rid: int, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]
    world_size, max_requests               # 属性：已 plan 的 wrapper 的 8 与 R
```

- 导出的名字：`DSparkDraftDecodeTp8BatchWrapper`；`draft_plan_tensors`（`weights, *, rank, world_size, device`：
  从完整的草稿 checkpoint 张量切出本 rank 的操作数）；常量 `CONTEXT_RING`（2048）、`MAX_REQUESTS`（64，构建的请求
  槽数）、`MIN_REQUESTS`（2）与 `WORLD_SIZE`（8）；以 `world_size` 为参数（只接受 8）的函数 `context_ring`
  （2048）、`max_requests`（64）、`vocab_shard`（25008）、`q_heads_per_rank`（16）与 `ffn_per_rank`（2560）。

- 尺寸：R = `max_requests`（2 .. 64，默认 64）为调用者同时服务的请求数，决定 `aux8` 与各控制字的尺寸。构建有
  64 个请求槽（`MAX_REQUESTS`）：无论 R 取何值，`ids`、`hidden` 与上下文缓存总是覆盖全部 64 个槽。
- `plan()` 为集体调用（8 个 rank，`world_size` = 8），必须在 CUDA Graph capture 之外执行。给定 `shared_context`
  时，本 wrapper 读写另一个已 plan、`cache_capacity` 相同的同类 wrapper 的上下文缓存。`world_size` 不为 8 或 R 不在
  2 .. 64 内时，`plan()` 抛出 `ValueError`。随后每个 rank 在第一次
  集体通信之前检查进程组（8 个 rank，`rank` 为本进程的 rank）、本卡 GPU（120 .. 160 个 SM）、`lm_head_shard`、
  `rope`、`aux8`、`cache_capacity` 与 `shared_context`；一次集体通信汇总结果，任一 rank 失败时所有 rank 都抛出
  `RuntimeError`。操作数绑定的失败也以同样方式在交换跨 rank 内存之前达成一致。`close()` 之前再次调用 `plan()`
  抛出 `RuntimeError`。
- **device 常驻步**：`bind_step()` 一次绑定 verify 步的控制字与请求表（`past_verify` int32 [2, R]、`accept_len`
  int32 [R]、`draft_tokens` int32 [2, R, 8]、`num_requests` int32 [1] = B、`slots` int32 [R] = 槽 -> 请求 id；每个
  都须是位于 plan 所用 device、形状完全一致的连续张量，否则抛出 `TypeError` / `ValueError`）。
  `run_step(p, requests_cap)`（`p` 取 0 或 1；每个 parity 与请求上限各 capture 一次，`2 <= requests_cap <= R`）为
  每个请求提交行 `[past_verify[p][rid], + accept_len[rid])`，并以锚点 `draft_tokens[1 - p][rid][0]` 在
  `past_verify[1 - p][rid]` 处起草；每个请求的 7 个 id 写入其槽在 `ids` 中的行以及
  `draft_tokens[1 - p][rid][1 .. 7]`，槽 `b` 的最终行写入 `hidden` 的行 `[7 b, 7 b + 7)`。
- **host 驱动步**：`commit(start, rows, rid=, slot=)` 与 `draft(anchor, past, rid=, slot=)` 服务一个请求，从
  `reset(rid)` 起按顺序扩展其上下文。一次 draft 是只含这一个请求的调用：无论 `slot` 取何值，其 id 写入 `ids` 的
  行 `[7 slot, 7 slot + 7)`，最终行写入 `hidden` 的行 `[0, 7)`。
- `commit()`、`draft()` 与 `run_step()` 只在当前 stream 上入队，不做 host-device 同步、不分配内存，可被 CUDA
  Graph capture。相邻调用只由 stream 排序：`commit()` 与下一次调用之间不需要 host 同步或 barrier。`reset()` 与 `bind_step()` 只更新 host 状态；`context_rows()` 返回新分配的副本（读取辅助函数，
  不用于 capture）。`close()` 为集体调用，可重复调用。
- 每个 rank 的显存，从 `plan()` 保持到 `close()`：被所有对端映射的 64 MiB arena、约 0.35 GiB 的本地 scratch、
  重排为 stage block 的 GEMM 权重（约 0.96 GiB，另外 wrapper 仍引用 `draft_plan_tensors()` 的操作数张量），以及
  未给定 `shared_context` 时的上下文缓存（640 MiB）。
- 等待：kernel 的每个跨 CTA、跨 rank 等待超过 10 s 即 trap；若某一步的对端未能都在 10 s 内执行其部分（例如某个
  rank 的 host 停顿超过 10 s），该步以 CUDA 错误失败（CUDA context 随之不可再用），而不是挂起。
- 接口命名：本模块在 FlashInfer 中没有对应接口；名字沿用单请求包 `dspark_draft_tp8`。

## 数据契约

操作数与 [`dspark_draft_tp8`](../dspark_draft_tp8/README.zh-CN.md) 相同（`draft_plan_tensors()` 取
`world_size=8`：每 rank 16 个 query head、2560 个 FFN 通道、896 个 fc 输出与 25008 行词表），区别是 `aux8`：
BF16 [5, 8 R, 7168]，为每个请求槽 8 个 verify 行的目标特征行（槽 `b` 在行 `[8 b, 8 b + 8)`）。请求 `rid` 在第 `l` 层
位置 `p` 的上下文行是 `context_cache(l)` 的第 `2048 rid + p mod 2048` 行；无论上下文多长，每个请求的环在五层上
（K 与 V）共占 10 MiB。

数值与单请求草稿一致：MXFP8 W8A8 投影（E4M3 值、每 32 个一个 UE8M0 scale、FP32 累加），BF16 `fc` 与 `lm_head`
GEMM 以 FP32 累加，P @ V 使用 BF16 概率并以 FP32 log-sum-exp 合并，markov 取最大值（相等时取较小 id）。GEMM 的
部分和按一个固定顺序归约，这一顺序与单请求草稿不同，因此结果与其不逐位一致。所有 rank 得到相同的 id、行与缓存。
本模块编译时允许乘加融合。

## 支持范围

- 已验证：单节点 8 x B300（SM103，148 SM），CUDA IPC，每步 2 .. 64 个请求。
- 只编译 `sm_103a`。没有 SM100 / B200 实现，**B200 未验证**。
- world size 为 8，几何与 `dspark_draft_tp8` 相同；只支持贪心起草。

## 测试

单节点 8 GPU 上：

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_dspark_draft_tp8_batch.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

不使用 `torchrun` 与 `--high-tps-perf` 时，`python -m pytest tests/inference/high_tps/msa_v2/test_dspark_draft_tp8_batch.py`
只运行无需 GPU 的 plan 检查。
