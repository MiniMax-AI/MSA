# TP16 DSpark 草稿步（`inference.high_tps.msa_v2.tp16.dspark_draft`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.dspark_draft` 在 16 张 GPU 上运行 M4 投机解码步的 DSpark 草稿（TP16，单个贪心请求）。一个草稿步是调用者 stream 上由 12 次启动组成的 programmatic dependent launch 链：

- **Commit**：已接受的 verify 行的上下文 K / V。五个目标特征行依次经过 `fc`、`hidden_norm`，再在每层计算 `k_norm(W_k h)` + RoPE 与 `W_v h`，写入草稿的上下文缓存。
- **Backbone**：五个解码层（单 KV 头的滑动窗口注意力、SwiGLU-OAI MLP），作用于锚点 token 与六个 mask token。
- **Head**：`lm_head` 加七个顺序执行的贪心 markov 步，得到 7 个草稿 id。

每个 rank 计算自己的张量并行分片，所有 rank 得到逐位一致的 id、最终行与缓存。

## 安装与依赖

- PyTorch（带 CUDA 与 NCCL 后端），以及已初始化、world size 为 16 的默认 `torch.distributed` 进程组。
- CUDA Toolkit >= 13.4（默认 cu13）；JIT 构建目标为 `sm_103a`。
- 位于同一 NVLink fabric（IMEX）域的 16 张 SM103（GB300）GPU；所有节点的 `nvidia-imex` 守护进程状态正常。
- 无需单独安装：扩展在第一次 `plan()` 时 JIT 编译，缓存于 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开 API

```python
from inference.high_tps.msa_v2.tp16.dspark_draft import DSparkDraftDecodeTp16Wrapper, draft_plan_tensors

def draft_plan_tensors(weights: Mapping[str, torch.Tensor], *, rank: int, world_size: int,
                       device: torch.device) -> dict[str, torch.Tensor]

class DSparkDraftDecodeTp16Wrapper:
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

- `draft_plan_tensors()` 从完整的草稿 checkpoint 张量中切出本 rank 的操作数（名称不带 checkpoint 前缀，例如 `layers.0.decoder_layer.self_attn.q_proj.weight`、`fc.weight`、`markov_head.markov_w2.weight`）。
- `plan()` 是集合调用：16 个 rank 一起调用。它绑定操作数，分配上下文缓存与步张量，并交换各 rank 的通信内存（每 rank 一块 32 MiB 的 fabric arena）。必须在 CUDA Graph 捕获之外调用。
- `reset()` 开始一个新请求（只重置主机侧状态；缓存按位置覆盖）。
- **主机驱动的步**：`commit(start, rows)` 由 `aux8` 的第 `0 .. rows - 1` 行写入位置 `[start, start + rows)` 的上下文 K / V。然后 `draft(anchor, past)` 在位置 `past` 起草 `anchor` 之后的 7 个 token；上下文必须已包含 `[0, past)` 行。主机驱动的 commit 从 `reset()` 起按顺序扩展上下文，`draft()` 会检查 `past` 等于已提交的行数。这些数值是启动参数，因此捕获的图会重放捕获时的数值。块行占用位置 `past .. past + 6`，因此需满足 `past + 7 <= cache_capacity`。
- **设备驻留的步**：`bind_step()` 一次性绑定 verify 步的控制字。`run_step(p)` 可按 parity `p` 各捕获一次：它提交 `[past_verify[p], past_verify[p] + accept_len)` 行，并以锚点 `draft_tokens[1 - p][0]` 在 `past_verify[1 - p]` 起草，7 个 id 写入 `ids` 与 `draft_tokens[1 - p][1 .. 7]`。
- 每次调用只在当前 stream 上排队，不做主机-设备同步、不分配内存，均可被 CUDA Graph 捕获。16 个 rank 以相同顺序发出相同调用。
- **独占 GPU 要求**：kernel 为常驻式，每个 SM 一个 CTA，grid = SM 数。草稿步运行期间不得并发其他 kernel。同一步内的启动互为 programmatic dependent；相邻的步由 stream 顺序保证先后。
- `close()` 是集合调用，可重复调用。

## 数据约定

`plan()` 输入（CUDA、连续、16 字节对齐，位于 `device`）：

| 张量 | dtype | shape | 布局 |
| --- | --- | --- | --- |
| `weights` | | | 本 rank 的 `draft_plan_tensors()` 输出：MXFP8 投影为 e4m3 码与每 32 个值一组的 UE8M0 码，BF16 norm（Gemma，按 `1 + w` 生效），BF16 `fc` 的第 `[448 r, 448 r + 448)` 行，BF16 `markov_w1`（复制）与 `markov_w2` 的第 `[12504 r, 12504 r + 12504)` 行 |
| `embed_table` | BF16 | [200064, 7168] | 目标模型的 token embedding，各 rank 相同 |
| `lm_head_shard` | BF16 | [12504, 7168] | 目标模型 `lm_head` 的第 `[12504 r, 12504 r + 12504)` 行 |
| `rope` | FP32 | [>= cache_capacity, 64] | 每个绝对位置：先 32 个 cos，再 32 个 sin（目标模型的表） |
| `aux8` | BF16 | [5, 8, 7168] | 8 个 verify 行的目标特征行（第 4、19、35、51、67 层）；一次 commit 读第 `0 .. rows - 1` 行 |

步控制字（`bind_step()`）：`past_verify` int32 [2]，`accept_len` int32 [1]，`draft_tokens` int32 [2, 8]。

数值：
- 解码层投影与上下文 K / V 投影为 MXFP8 W8A8。激活每 32 个值量化一次：UE8M0 尺度取能把该组幅值压到 448 以内的最小 2 的幂，数值按就近偶数舍入并饱和到 E4M3。乘积以 FP32 累加。
- `o_proj` 与 `down` 的 TP16 求和按 rank 顺序以 FP32 相加 16 个 BF16 部分和，再舍入一次到 BF16。
- RMSNorm 统计量在每个 rank 上使用同一固定的归约顺序。
- 注意力在 P @ V 中保留 BF16 概率，并以 FP32 log-sum-exp 合并。
- `fc` 与 `lm_head` 为 FP32 累加的 BF16 GEMM。
- markov 步的值为 `bf16(f32(base) + f32(bf16(markov_w2 . markov_w1[prev])))`。选取最大值，相等时取较小的 id。
- 本模块编译时允许乘加融合。

固定几何：5 层，H = 7168，128 个查询头（每 rank 8 个），一个 256 维 KV 头（旋转部分 64 维），FFN 20480（每 rank 1280），词表 200064（每 rank 12504），markov rank 256，滑动窗口 2048，7 个草稿行，8 个 commit 行，world = 16。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric）。
- 仅编译 `sm_103a`。没有 SM100 / B200 实现，**B200 未验证**。
- 固定 world size 16 与上述几何；只支持贪心起草。

## 使用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.dspark_draft import DSparkDraftDecodeTp16Wrapper, draft_plan_tensors

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

ops = draft_plan_tensors(checkpoint, rank=rank, world_size=16, device=device)
draft = DSparkDraftDecodeTp16Wrapper()
draft.plan(rank=rank, world_size=16, device=device, weights=ops, embed_table=embed, lm_head_shard=lm_head_shard,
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

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_dspark_draft_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```
