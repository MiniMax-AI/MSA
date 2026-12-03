# verify 步的 DCP8 + TP8 稀疏层栈（`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8` 在一个 8 GPU 节点上，用一次 `run()` 计算 MTP verify 步（每请求 8 行）的若干连续 M4 稀疏层：每层先是 attention 半（每个 rank 的 16 个 query head，K cache 与 index cache 按 16-token 块分片到各 rank，下一层的分布式块选择），再是该层的 TP8 MoE 半，逐层进行，层间带着 index lookahead 的残差环。一层的 MoE 半要么是 NVFP4 routed expert（模型第 4..67 层），要么是 dense FFN 的 MXFP8 MoE 形式（第 0..3 层）；按传给 `plan()` 的张量逐层选择。各层作为一条 programmatic dependent kernel 链在当前 stream 上发射；紧跟 call 首个 index-only kernel 的 attention kernel 按普通 stream 顺序发射（它本来就在入口等待该 kernel）。

一次调用处理一个请求的 8 行。本步的已提交行数是一个 int32 设备字（`past`），由 kernel 读取，所以一次捕获的调用可以服务后续所有步。一层的 K cache 与 index cache 中，块 `b`（16 个 token）在 rank `b % 8` 的本地块槽 `b // 8`。

## 安装与依赖

- PyTorch（CUDA、NCCL 后端）和已初始化的 world size 8 的默认 `torch.distributed` 进程组。
- CUDA Toolkit >= 13.4（默认 cu13）；JIT 构建目标 `sm_103a`。
- 一个节点内 NVLink 互联的 8 张 SM103（B300）GPU（对端内存通过 CUDA IPC 映射），每张至少 148 个 SM（`MIN_SMS`）：两个 kernel 都是 148 个常驻 CTA 的持久 grid。
- 无需单独安装：第一次 `plan()` 时 JIT 编译扩展，缓存在 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开 API

```python
from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import (
    IA_PLAN_TENSORS, MIN_SMS, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS, MOE_PLAN_TENSORS, TOKENS, WORLD_SIZE,
    IaMoeStackDecodeTp8Wrapper, IaMoeStackOutputs, local_blocks)

class IaMoeStackDecodeTp8Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             cache_capacity: int, layers: Sequence[dict], first_layer: int,
             lookahead_distance: int, lookahead_source: str = "attn",
             arena_pool: int | None = None) -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *,
            past: torch.Tensor, past_max: int, positions: torch.Tensor, rope: torch.Tensor,
            ring: Sequence[torch.Tensor], caches: Sequence[dict],
            idx_force_begin: int, idx_force_end: int,
            hidden_states: torch.Tensor, residual_out: torch.Tensor, output: torch.Tensor,
            route_ids: torch.Tensor, attn_out: torch.Tensor,
            aux: Sequence[torch.Tensor] = (), aux_layers: Sequence[int] = ()) -> IaMoeStackOutputs
    def close(self) -> None
    device: torch.device      # 属性
    num_layers: int           # 属性
    cache_capacity: int       # 属性
    arena_pool: int           # 属性：本 rank slab 的 arena 槽数

def local_blocks(cache_capacity: int) -> int  # 一个 rank 的 cache 块槽数：ceil(ceil(cache_capacity / 16) / 8)
```

- `plan()` 在默认 `torch.distributed` 组（`world_size` = 8）上是集合操作并同步 GPU。`layers[i]` 是第 `first_layer + i` 层的 plan 参数：`IA_PLAN_TENSORS` 命名的 attention 半张量（每个 rank：本 rank 16 个 query head、复制的 K head、本 rank 两个 index head、复制的 index K head 与各 norm）、该层的 MoE 张量（`MOE_PLAN_TENSORS` 的 11 个 MXFP8 张量，4 .. 384 个 expert；或 `MOE_NVFP4_PLAN_TENSORS` 的 13 个张量；按出现的 routed expert 张量选形式，两种形式同时出现则拒绝；`MOE_ALL_PLAN_TENSORS` 是两套名字的并集）和 `idx_lookahead`（0 或 1）。序列按层序只读一遍，可在访问时才构造每层张量。`arena_pool` 是本 rank slab 的 arena 槽数（默认 4，见“Arena”）。`plan()` 必须在 CUDA Graph 捕获之外运行。
- `plan()` 在任一 rank 上的失败（设备 SM 数低于 `MIN_SMS`、kernel 无法常驻、分配或对端映射失败、某层张量不合法）会在所有 rank 上抛出，抛出前每个 rank 都已释放自己映射的资源。
- `run()` 在当前 stream 上发射已规划的各层，不做主机同步和分配，可被 CUDA Graph 捕获。8 个 rank 对同一步一起调用。
- `close()` 是幂等的集合操作。

## 数据契约

`run()` 的张量（CUDA、连续、在 `device` 上）：

| 张量 | dtype | 形状 | 语义 |
| --- | --- | --- | --- |
| `x`、`residual` | BF16 | [8, 7168] | 第一层的输入 |
| `past` | int32 | [1] | 本步已提交行数：8 行是位置 `past .. past + 7`；由主机或 step control kernel 在两次回放之间写入 |
| `past_max` | int | | 回放时 `past` 的上界：`past_max + 8 <= cache_capacity` |
| `positions` | int64 | [8] | 8 行的 RoPE 位置 |
| `rope` | FP32 | [rows, 64] | RoPE 表，至少 `past_max + 8` 行 |
| `ring` | BF16 | `lookahead_distance + 1` x [8, 7168] | 残差环，原地读写 |
| `caches[i]` | | | 第 `first_layer + i` 层在本 rank 的原地 cache，共 `L = local_blocks(cache_capacity)` 个块槽：`cache`（uint8 `[16 L, 1, 256]`：每块槽 16 行 K）、`idx_cache`（uint8 `[L, 4, 64]`）、`idx_cache_scales`（uint8 `[L, 4, 8]`）、`idx_tail`（BF16 `[32, 128]`：原始 key 环，各 rank 相同） |
| `hidden_states`、`residual_out`、`output`、`attn_out` | BF16 | [8, 7168] | 输出：末层的 MoE 结果及其 attention 输出；`hidden_states` / `residual_out` 可与 `x` / `residual` 别名 |
| `route_ids` | int32 | [8, 4] | 输出：末层的 expert id |
| `aux[k]` | BF16 | [8, 7168] | 捕获行（仅 lookahead source `ffn`）：第 `aux_layers[k]` 层之后的残差流 |

### Cache

一层的 K cache 与 index cache 是 16-token 块 `b = 0, 1, ...`：块 `b` 在 rank `b % 8` 的本地块槽 `b // 8`（`cache` 的 K 行 `[16 (b // 8), 16 (b // 8) + 16)`，`idx_cache` / `idx_cache_scales` 的第 `b // 8` 行），每个 rank 只写自己的块。每层把 8 行 `[past, past + 8)` 追加到自己的 cache。

lookahead 路由：
- `lookahead_source="attn"`：第 `l` 层把 attention 残差写进 `ring[l % len(ring)]`；开 index lookahead 时，第 `l` 层从 `ring[(l - lookahead_distance) % len(ring)]` 读 index 输入。
- `lookahead_source="ffn"`：第 `l` 层把 MoE `residual_out`（MoE norm 之前的残差）写进 `ring[l % len(ring)]`；末层改写 `residual_out`。第 `l` 层从 `ring[(l - 1) % len(ring)]` 读残差，从 `ring[(l - lookahead_distance) % len(ring)]` 读 index 输入。
- `lookahead_distance` = 0 时环只有一个槽，每层读自己的 `x`。

固定几何：每请求 8 行，H = 7168，每 rank 16 个 query head（维 256）与 2 个 index head（维 128），E = 384，top-4，F = 5120（每 rank 640），world = 8；NVFP4 routed expert 用 16 元素块（每隐藏行 448 块，每 rank 切片 40 块），MXFP8 expert 与 shared expert 用 32 元素组（每隐藏行 224 组，每 rank 切片 20 组）。

### attention 半的 plan 张量（`IA_PLAN_TENSORS`，每个 rank）

| 张量 | dtype | 形状 |
| --- | --- | --- |
| `input_gamma` | BF16 | [7168] |
| `q_gamma`、`k_gamma` | BF16 | [256] |
| `wq`、`wq_scales` | uint8 | [4096, 7168]、[4096, 224]（本 rank 16 head x 256 行，MXFP8） |
| `wk`、`wk_scales` | uint8 | [256, 7168]、[256, 224]（复制的 K head） |
| `wo`、`wo_scales` | uint8 | [7168, 3072]、[7168, 96] |
| `idx_wq`、`idx_wq_scales` | uint8 | [256, 7168]、[256, 224]（本 rank 两个 index head） |
| `idx_wk`、`idx_wk_scales` | uint8 | [128, 7168]、[128, 224]（复制的 index K head） |
| `idx_q_gamma`、`idx_k_gamma`、`idx_compress_query` | BF16 | [128] |

### MoE 半的 plan 张量

MXFP8 形式（`MOE_PLAN_TENSORS`，dense FFN 层）：`norm_weight` BF16 [7168]、`router` BF16 [384, 7168]、`bias` FP32 [384]、`gate_up` / `gate_up_scales` uint8 [E, 1280, 7168] / [E, 1280, 224]、`down` / `down_scales` uint8 [E, 7168, 640] / [E, 7168, 20]（4 <= E <= 384；E < 384 为 dense FFN 形式：router 为零、expert 0 .. E - 1 的 bias 为 1），以及 shared expert `sh_gate_up` / `sh_gate_up_scales` / `sh_down` / `sh_down_scales` uint8 [1280, 7168] / [1280, 224] / [7168, 640] / [7168, 20]；rank `r` 传中间维的切片 `[640 r, 640 r + 640)`。

NVFP4 形式（`MOE_NVFP4_PLAN_TENSORS`，稀疏层）：`norm_weight`、`router`、`bias` 与 MXFP8 shared expert 同上；`gate_up_fp4` / `gate_up_fp4_scales` uint8 [384, 1280, 3584] / [384, 1280, 448]（每 expert 本 rank 切片的 `[gate(640); up(640)]` 行：E2M1 码每字节两个，低 nibble 为偶数 K；每 16 个 K 元素一个 E4M3 块尺度）、`down_fp4` / `down_fp4_scales` uint8 [384, 7168, 320] / [384, 7168, 40]、`gate_up_global` / `down_global` FP32 [384]（每 expert 的全局尺度，正且有限，FP32 倒数有限）。权重元素为 `code x scale x RN(1 / global)`。

## Arena

每个 rank 持有一块 slab（CUDA IPC，被所有对端映射）：`arena_pool` 个 arena 槽，每槽一个 IA arena（351 MB）和一个 MoE arena（240 MB）。一次调用的第 `i` 层使用第 `i mod arena_pool` 槽。默认 pool 为 4 时，槽只在上一次使用的所有读者都完成之后才被复用，且留有整整一层的余量；层数 >= 3 时 `plan()` 拒绝小于 3 的 pool；pool 取 `len(layers)` 时每层独占一槽。每 rank 显存：`arena_pool` x 591 MB（默认 pool 约 2.4 GB）。

## 支持范围

- 已验证：一个节点内 8 x B300（SM103），TP8 + DCP8 拆分。
- 仅为 `sm_103a` 编译；B200 未验证。
- kernel 是每 SM 一个 CTA 的常驻 kernel，并跨 rank 互相等待：`run()` 期间不要在这些 GPU 上并发运行其他任务。
- 固定 world size 8、每步一个请求的 8 行和上述固定几何。

## 用法示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import IaMoeStackDecodeTp8Wrapper, local_blocks

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

stack = IaMoeStackDecodeTp8Wrapper()
stack.plan(rank=rank, world_size=8, device=device, cache_capacity=capacity,
           layers=layer_args, first_layer=0, lookahead_distance=2, lookahead_source="ffn")

L = local_blocks(capacity)
u8 = {"dtype": torch.uint8, "device": device}
caches = [{"cache": torch.zeros(16 * L, 1, 256, **u8), "idx_cache": torch.zeros(L, 4, 64, **u8),
           "idx_cache_scales": torch.zeros(L, 4, 8, **u8),
           "idx_tail": torch.zeros(32, 128, dtype=torch.bfloat16, device=device)} for _ in layer_args]
past = torch.zeros(1, dtype=torch.int32, device=device)  # 本步已提交行数
ring = [torch.zeros(8, 7168, dtype=torch.bfloat16, device=device) for _ in range(3)]
outs = stack.run(x, residual, past=past, past_max=capacity - 8, positions=positions, rope=rope,
                 ring=ring, caches=caches, idx_force_begin=1, idx_force_end=9,
                 hidden_states=x, residual_out=residual, output=output, route_ids=route_ids,
                 attn_out=attn_out)
stack.close()
```

## 测试

本栈对照独立的 torch 参考（同一份量化权重，FP32 / FP64；每次调用的每一层、每个 rank）：index 选择集合精确一致（含分数平局与 forced window 的分布式 top-128、dense 分支、块 / rank / 本地槽边界、最长 1M 的历史），attention 与 MoE 输出在测试写明的容差之内，新写的 cache 行，两种 lookahead 来源，以及一个 rank 上的 `plan()` 失败在所有 rank 上抛出：

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q8_dcp8_tp8.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

基于本栈的 TP8 MTP runtime 端到端（6 个合成层，强制接受长度，graph 回放对照 eager 参考）：

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_runtime_mtp_tp8.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```
