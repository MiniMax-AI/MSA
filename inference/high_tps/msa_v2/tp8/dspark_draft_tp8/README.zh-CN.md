# TP8 DSpark 草稿步（`inference.high_tps.msa_v2.tp8.dspark_draft_tp8`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp8.dspark_draft_tp8` 在单节点的 8 张 GPU 上运行 M4 投机解码步的 DSpark 草稿（TP8，单个贪心请求）。一个草稿步是调用者 stream 上由 12 次启动组成的 programmatic dependent launch 链：

- **Commit**：已接受的 verify 行的上下文 K / V。五个目标特征行依次经过 `fc`、`hidden_norm`，再在每层计算 `k_norm(W_k h)` + RoPE 与 `W_v h`，写入草稿的上下文缓存。
- **Backbone**：五个解码层（单 KV 头的滑动窗口注意力、SwiGLU-OAI MLP），作用于锚点 token 与六个 mask token；一层的注意力与 MLP 是同一个 kernel 的两次启动。
- **Head**：`lm_head` 加七个顺序执行的贪心 markov 步，得到 7 个草稿 id。

每个 rank 计算自己的张量并行分片，所有 rank 得到逐位一致的 id、最终行与缓存。同一草稿的 16 rank 形态是 `inference.high_tps.msa_v2.tp16.dspark_draft`。

## 安装与依赖

- PyTorch（带 CUDA 与 NCCL 后端），以及已初始化、world size 为 8 的默认 `torch.distributed` 进程组。
- CUDA Toolkit >= 13.4（默认 cu13）；JIT 构建目标为 `sm_103a`。
- 单节点内由 NVLink 互连的 8 张 SM103（B300）GPU（对端内存经 CUDA IPC 映射），每张至少 143 个 SM（`MIN_SM_COUNT`；B300 为 148）。kernel 每个 SM 一个 CTA。head 把本 rank 25008 行词表的 3126 个 8 行 `lm_head` 组按连续区间分给各 CTA，并把这些行的 `markov_w2` 放在共享内存里、与 4 级 `lm_head` 环并存；这份共享内存规划每个 CTA 最多容纳 22 组（176 行），因此 grid 至少需要 ceil(3126 / 22) = 143 个 CTA。
- 无需单独安装：扩展在第一次 `plan()` 时 JIT 编译，缓存于 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开 API

```python
from inference.high_tps.msa_v2.tp8.dspark_draft_tp8 import MIN_SM_COUNT, WORLD_SIZE, DSparkDraftDecodeTp8Wrapper, draft_plan_tensors

WORLD_SIZE = 8
MIN_SM_COUNT = 143                         # kernel grid 所需的 SM 下限（见“安装与依赖”）

def draft_plan_tensors(weights: Mapping[str, torch.Tensor], *, rank: int, world_size: int,
                       device: torch.device) -> dict[str, torch.Tensor]

class DSparkDraftDecodeTp8Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device, weights: Mapping[str, torch.Tensor],
             embed_table: torch.Tensor, lm_head_shard: torch.Tensor, rope: torch.Tensor, aux8: torch.Tensor,
             cache_capacity: int, mask_token_id: int, rms_norm_eps: float = 1e-6) -> None
    def reset(self) -> None
    def commit(self, start: int, rows: int) -> None
    def draft(self, anchor: int, past: int) -> torch.Tensor
    def bind_step(self, past_verify: torch.Tensor, accept_len: torch.Tensor, draft_tokens: torch.Tensor) -> None
    def run_step(self, parity: int) -> None
    def close(self) -> None
    ids: torch.Tensor                      # int32 [7]：最近一次草稿的 id
    hidden: torch.Tensor                   # 属性，bf16 [7, 7168]：最近一次草稿的最终归一化行
    def context_cache(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]   # bf16 [cache_capacity, 256] 的 K 与 V
```

- `draft_plan_tensors()` 从完整的草稿 checkpoint 张量中切出本 rank 的操作数（名称不带 checkpoint 前缀，例如 `layers.0.decoder_layer.self_attn.q_proj.weight`、`fc.weight`、`markov_head.markov_w2.weight`）；`world_size` 必须为 8。
- `plan()` 是集合调用：8 个 rank 一起调用。在第一次集合通信之前，每个 rank 先检查 `world_size` 与进程组均为 8 个 rank、`rank` 等于本进程在进程组中的 rank、本 GPU 有 143 .. 256 个 SM，以及 `lm_head_shard` 与 `rope` 的形状；随后用一次 all_reduce 汇总各 rank 的结果（会做一次主机同步），只要有 rank 未通过，所有 rank 一起抛出 `RuntimeError` 并给出失败的 rank，不会有 rank 卡在 arena 交换里。之后 `plan()` 绑定操作数，分配上下文缓存与步张量，并交换各 rank 的通信内存（每 rank 一块 32 MiB 的 arena，对端经 CUDA IPC 映射）。必须在 CUDA Graph 捕获之外调用。
- `reset()` 开始一个新请求（只重置主机侧状态；缓存按位置覆盖）。
- **主机驱动的步**：`commit(start, rows)` 由 `aux8` 的第 `0 .. rows - 1` 行写入位置 `[start, start + rows)` 的上下文 K / V。然后 `draft(anchor, past)` 在位置 `past` 起草 `anchor` 之后的 7 个 token；上下文必须已包含 `[0, past)` 行。主机驱动的 commit 从 `reset()` 起按顺序扩展上下文，`draft()` 会检查 `past` 等于已提交的行数。相邻两次主机驱动的 commit 之间需要一次各 rank 的集体同步（运行时在每次主机 commit 前都会重放 verify 步）：commit 经每 rank 一份的缓冲把 `fc` 输出交给其他 rank，领先整整一次 commit 的 rank 会覆盖慢 rank 仍在轮询的字。这些数值是启动参数，因此捕获的图会重放捕获时的数值。块行占用位置 `past .. past + 6`，因此需满足 `past + 7 <= cache_capacity`。
- **设备驻留的步**：`bind_step()` 一次性绑定 verify 步的控制字。`run_step(p)` 可按 parity `p` 各捕获一次：它提交 `[past_verify[p], past_verify[p] + accept_len)` 行，并以锚点 `draft_tokens[1 - p][0]` 在 `past_verify[1 - p]` 起草，7 个 id 写入 `ids` 与 `draft_tokens[1 - p][1 .. 7]`。
- `plan()` 之后的每次调用只在当前 stream 上排队，不做主机-设备同步、不分配内存，均可被 CUDA Graph 捕获。8 个 rank 以相同顺序发出相同调用。
- **独占 GPU 要求**：kernel 为常驻式，每个 SM 一个 CTA，grid = SM 数。草稿步运行期间不得并发其他 kernel。同一步内的启动互为 programmatic dependent；相邻的步由 stream 顺序保证先后。
- `close()` 是集合调用，可重复调用。

## 数据约定

`plan()` 输入（CUDA、连续、16 字节对齐，位于 `device`）：

| 张量 | dtype | shape | 布局 |
| --- | --- | --- | --- |
| `weights` | | | 本 rank 的 `draft_plan_tensors()` 输出：MXFP8 投影为 e4m3 码与每 32 个值一组的 UE8M0 码（`qkv` [4608, 7168]：本 rank 的 16 个查询头，其后是复制的 k、v 行；`o` [7168, 4096]；`gate_up` [5120, 7168]；`down` [7168, 2560]），BF16 norm（Gemma，按 `1 + w` 生效），BF16 `fc` 的第 `[896 r, 896 r + 896)` 行，BF16 `markov_w1`（复制）与 `markov_w2` 的第 `[25008 r, 25008 r + 25008)` 行 |
| `embed_table` | BF16 | [200064, 7168] | 目标模型的 token embedding，各 rank 相同 |
| `lm_head_shard` | BF16 | [25008, 7168] | 目标模型 `lm_head` 的第 `[25008 r, 25008 r + 25008)` 行 |
| `rope` | FP32 | [>= cache_capacity, 64] | 每个绝对位置：先 32 个 cos，再 32 个 sin（目标模型的表） |
| `aux8` | BF16 | [5, 8, 7168] | 8 个 verify 行的目标特征行（第 4、19、35、51、67 层）；一次 commit 读第 `0 .. rows - 1` 行 |

上下文 K / V 缓存每个绝对位置一行，在每个 rank 上复制。

步控制字（`bind_step()`）：`past_verify` int32 [2]，`accept_len` int32 [1]，`draft_tokens` int32 [2, 8]。

数值：
- 解码层投影与上下文 K / V 投影为 MXFP8 W8A8。激活每 32 个值量化一次：UE8M0 尺度取能把该组幅值压到 448 以内的最小 2 的幂，数值按就近偶数舍入并饱和到 E4M3。乘积以 FP32 累加。
- `o_proj` 与 `down` 的 TP8 求和按 rank 顺序以 FP32 相加 8 个 BF16 部分和，再舍入一次到 BF16。
- RMSNorm 统计量在每个 rank 上使用同一固定的归约顺序。
- 注意力在 P @ V 中保留 BF16 概率，并以 FP32 log-sum-exp 合并。
- `fc` 与 `lm_head` 为 FP32 累加的 BF16 GEMM。
- markov 步的值为 `bf16(f32(base) + f32(bf16(markov_w2 . markov_w1[prev])))`。选取最大值，相等时取较小的 id。
- 本模块编译时允许乘加融合。

固定几何：5 层，H = 7168，128 个查询头（每 rank 16 个），一个 256 维 KV 头（旋转部分 64 维），FFN 20480（每 rank 2560），词表 200064（每 rank 25008），markov rank 256，滑动窗口 2048，7 个草稿行，8 个 commit 行，world = 8。

## 支持范围

- 已验证：单节点 8 x B300（SM103，148 SM，CUDA IPC）。
- 仅编译 `sm_103a`。没有 SM100 / B200 实现，**B200 未验证**。
- 固定 world size 8 及上述几何；GPU 需有 143 .. 256 个 SM；只支持贪心起草。

## 使用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp8.dspark_draft_tp8 import DSparkDraftDecodeTp8Wrapper, draft_plan_tensors

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

ops = draft_plan_tensors(checkpoint, rank=rank, world_size=8, device=device)
draft = DSparkDraftDecodeTp8Wrapper()
draft.plan(rank=rank, world_size=8, device=device, weights=ops, embed_table=embed, lm_head_shard=lm_head_shard,
           rope=rope, aux8=aux8, cache_capacity=16384 + 15, mask_token_id=200058)

draft.reset()                      # 新请求
draft.commit(0, 8)                 # 由 aux8 写入上下文第 0 .. 7 行
ids = draft.draft(anchor, 8)       # int32 [7]

draft.bind_step(past_verify, accept_len, draft_tokens)
graphs = []
for p in range(2):                 # 每个 verify parity 一张图
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        draft.run_step(p)
    graphs.append(g)
draft.close()
```

## 测试

单节点 8 GPU 上：

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_dspark_draft_tp8.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```
