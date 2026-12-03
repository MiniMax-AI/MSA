# TP16 MXFP8 MoE 解码层（`inference.high_tps.msa_v2.tp16.moe_mxfp8_q8`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.moe_mxfp8_q8` 以每 rank 每解码步一次 kernel launch 完成 M4 稀疏层 MoE 半层的 MXFP8 形态（第 0..3 层以此形态运行其稠密 FFN；第 4..67 层的 NVFP4 路由专家由 stack `ia_moe_q8_stack` / `ia_moe_q1_stack` 计算，见 [E2E_DEFINITIONS.zh-CN.md](../../E2E_DEFINITIONS.zh-CN.md) 1.4 节）：8 个 token、TP16、BF16 层边界。每个 rank 运行同一个 152 CTA 的 persistent kernel：8 行输入的残差相加、Gemma RMSNorm 与 MXFP8 量化，带选择偏置的 BF16 router 与 sigmoid top-4 路由，四个被选专家与共享专家在本 rank 于 5120 宽中间维中连续 320 宽切片上的 MXFP8 gate / up 投影、SwiGLU 激活与 down 投影，以及 kernel 内部完成的 TP16 reduce-scatter / all-gather。每个 rank 输出完整的 `hidden_states`、`residual_out`、`output`（BF16 [8, 7168]）与被选的 `route_ids`（int32 [8, 4]）。

`hidden_states`、`output` 与 `route_ids` 在所有 rank 上逐位一致；`residual_out` 逐位确定。

## 安装与依赖

- PyTorch（含 CUDA、NCCL 后端），并已初始化默认 `torch.distributed` 进程组（world size 16）。
- CUDA Toolkit >= 13.4（默认 cu13），JIT 编译目标 `sm_103a`。
- 同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 152 个 SM；四个节点上的 `nvidia-imex` 守护进程健康且节点列表一致。
- 无需单独安装步骤：仓库可从根目录导入即可。首次 `plan()` 时 JIT 编译扩展（与其他 `high_tps` 模块分开编译、分开缓存），缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

```python
from inference.high_tps.msa_v2.tp16.moe_mxfp8_q8 import MoeMxfp8DecodeOutputs, MoeMxfp8DecodeTp16Wrapper

class MoeMxfp8DecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_weight: torch.Tensor, router: torch.Tensor, bias: torch.Tensor,
             gate_up: torch.Tensor, gate_up_scales: torch.Tensor,
             down: torch.Tensor, down_scales: torch.Tensor,
             sh_gate_up: torch.Tensor, sh_gate_up_scales: torch.Tensor,
             sh_down: torch.Tensor, sh_down_scales: torch.Tensor) -> None
    def run(self, attn_out: torch.Tensor, residual: torch.Tensor, *,
            hidden_states: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            output: torch.Tensor | None = None, route_ids: torch.Tensor | None = None,
            programmatic: bool = True) -> MoeMxfp8DecodeOutputs
    def close(self) -> None
    device: torch.device      # 属性
    rank: int                 # 属性
    retained_bytes: int       # 属性：每 rank 保留的权重页 + 克隆的向量（约 2.74 GB）
    arena_bytes: int          # 属性：跨 rank 通信内存（10 MiB）
    page_format: int          # 属性：本模块版本打包的权重页的格式标签（4）
    packer_format: str        # 属性：该页布局的名称（"gu_mode7_panels421_slab1x_down_mode5_panels41_seq_v1"）

class MoeMxfp8DecodeOutputs(NamedTuple):
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor
```

- `plan()` 为集合操作（默认 `torch.distributed` 组的 16 个 rank 同时调用）：校验并打包 router 与本 rank 的专家权重切片，分配并交换跨 rank 通信内存，并同步 GPU；调用后原始权重张量可释放。`plan()` 必须在 CUDA Graph 捕获之外调用；权重变化必须先 `close()` 再重新 `plan()`。同一进程可以同时保持本 wrapper 与其他 `high_tps` wrapper 的 plan 状态（各自拥有自己的通信内存）。plan 回执记录打包权重页的格式标签（`page_format`，并由 `packer_format` 命名该布局）；权重页是模块内部数据，不同模块版本的 kernel 页不可互换（之前两个版本的页在页顺序以及页内尺度字节的位置上都不同），`run()` 会拒绝标签不是本版本（或没有标签）的回执，而不会消费其页面。任何仅以权重字节为键缓存 plan 回执的做法都必须把格式标签纳入键。
- `run()` 在当前 stream 上发起一次 kernel launch，不做 host-device 同步；四个输出全部传入时不分配内存，可被 CUDA Graph 捕获。输出为 `None` 时按需分配（不可捕获）。一次调用的五个 BF16 [8, 7168] 张量（`attn_out`、`residual`、`hidden_states`、`residual_out`、`output`）必须从 16 字节边界开始：所有新分配的 torch 张量都满足，更大缓冲区上的视图只有首元素落在 16 字节边界时才可用；`run()` 会在任何 launch 之前拒绝未对齐的张量。16 个 rank 对同一步一起调用 `run()`（kernel 在 launch 内部等待其对端）。
- `close()` 为集合操作，幂等。

## 数据契约

`plan()` 输入（全部 CUDA、连续、位于 `device`；rank `r` 传入每个路由专家与共享专家中间维的切片 `[320 r, 320 r + 320)`）：

| 张量 | dtype | shape | 布局 |
| --- | --- | --- | --- |
| `norm_weight` | BF16 | [7168] | post-attention RMSNorm 的 Gemma gamma（应用 `1 + gamma`），每个 rank 相同 |
| `router` | BF16 | [384, 7168] | 路由权重，每个 rank 相同 |
| `bias` | FP32 | [384] | 选择偏置（只进入 top-4 的 key，不进入路由权重），每个 rank 相同 |
| `gate_up` | uint8 | [384, 640, 7168] | 每个专家本 rank 切片的 E4M3 行 `[gate(320); up(320)]`，K = 7168 |
| `gate_up_scales` | uint8 | [384, 640, 224] | UE8M0 尺度，每 32 个 K 元素一个 |
| `down` | uint8 | [384, 7168, 320] | 每个专家的 E4M3 down 投影，列 = 本 rank 的切片 |
| `down_scales` | uint8 | [384, 7168, 10] | UE8M0 尺度，每 32 个切片元素一个 |
| `sh_gate_up` | uint8 | [640, 7168] | 共享专家切片的 E4M3 行 `[gate(320); up(320)]` |
| `sh_gate_up_scales` | uint8 | [640, 224] | UE8M0 尺度，每 32 个 K 元素一个 |
| `sh_down` | uint8 | [7168, 320] | 共享专家的 E4M3 down 投影，列 = 本 rank 的切片 |
| `sh_down_scales` | uint8 | [7168, 10] | UE8M0 尺度，每 32 个切片元素一个 |

`run()` 输入 / 输出（全部 CUDA、连续、位于 `device`；五个 BF16 张量 16 字节对齐）：

| 张量 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `attn_out`, `residual` | BF16 | [8, 7168] | 只读（上一半层的 attention 输出与 `residual_out`，每个 rank 相同） |
| `residual_out` | BF16 | [8, 7168] | 输出，`= B(RN(FP32(attn_out) + FP32(residual)))`，逐位确定 |
| `hidden_states` | BF16 | [8, 7168] | 输出，MoE 结果（路由专家 + 共享专家），所有 rank 逐位一致 |
| `output` | BF16 | [8, 7168] | 输出，`= B(RN(FP32(hidden_states) + FP32(residual_out)))`，所有 rank 逐位一致 |
| `route_ids` | int32 | [8, 4] | 输出，token t 的四个专家 id（选择顺序，`[0, 384)` 内两两不同），所有 rank 逐位一致 |

数值口径（`B` = 舍入到 BF16，`RN` = FP32 舍入）：`z = RN(FP32(attn_out) + FP32(residual))`，`residual_out = B(z)`；`z` 的 RMSNorm 统计量以 FP32 累加（每线程四个交错的部分和，再做固定的树形归约），`rs = 1 / sqrt(mean + 1e-6)` 为 FP32 的倒数平方根，归一化行 `B(RN(RN(z rs) RN(1 + gamma)))` 量化一次为 MXFP8（group-32 UE8M0 尺度，零组尺度字节为 0）；同一量化行同时送入路由专家与共享专家，router 消费同一条 BF16 行（由同样的输入以同样的运算顺序重建）。router logits 为精确的 BF16 x BF16 乘积以 FP32 累加；`p = sigmoid(logit)` 为 FP32（库指数函数、IEEE 除法）；top-4 为 `p + bias` 的 argmax，精确并列取较小的专家 id；路由权重 `w = RN(p / 四个被选 p 之和) x 2` 保持 FP32（偏置只进入 key）。每个被选专家的 gate 与 up 投影在完整 hidden 维上以 FP32 累加、各舍入到 BF16 一次；激活 `a = g sigmoid(1.702 g) (u + 1)`（`g = min(gate, 7)`，`u = clamp(up, -7, 7)`）为一条不含 BF16 舍入的 FP32 链，按 FP32 值每 32 元素一组量化为 MXFP8；down 投影在完整的 5120 宽中间维上以 FP32 累加（每个 rank 在其 320 宽切片上的部分和是两条五组 FP32 链的 FP32 之和；16 个 rank 的部分和在拥有该列的 rank 上按固定顺序以 FP32 求和），每个专家舍入到 BF16 一次；`r = B(四个以 FP32 加权的专家输出之和)`。共享专家走同样的路径、在其激活处舍入到 BF16 一次；`hidden_states = B(RN(r + shared))` 对每个元素在拥有它的 rank 上计算一次并以字节分发，因此所有 rank 一致；`output` 亦然。没有任何值被冲零。

固定几何：Q = 8、H = 7168、E = 384、top-4、F = 5120（路由专家与共享专家每 rank 320）、world = 16。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric）。
- 仅编译 `sm_103a`；不提供 SM100 / B200 实现，**B200 未验证**。
- 固定 world size 16 与上述固定几何；不支持其他 batch / token 数、专家数与中间维大小。
- `run()` 以 programmatic stream serialization 启动属性发起其 kernel（`programmatic=True`，默认）。该 launch 在任何 stream 前驱之后都正确：对 `attn_out` / `residual` 的每一次读取都位于 kernel 的某一处 grid 依赖等待之后（kernel 入口处，各归一化 CTA 中暂存某 token 归一化输入行的线程，以及各 router CTA 中暂存 router 原始操作数的线程；读取第一行之前的归一化消费线程；其余所有消费线程，含空闲 CTA 的消费线程；第一次就绪轮询之前的 router 页发起线程；以及共享专家页发起线程），而在等待之前 kernel 只访问本次调用的 `norm_weight` 与 `bias`、`plan()` 打包的权重页和自己的通信内存（epoch 计数器、标记、计数器以及由归一化标记发布的量化 token 行）。紧随同一层的 `indexer_attention.run()` 在同一 stream 上发起时，MoE kernel 因此成为注意力 kernel 的 programmatic 依赖，可以在注意力 kernel 收尾时就驻留；其输出与普通顺序 launch 完全一致，捕获的解码步 graph（[E2E_DEFINITIONS.zh-CN.md](../../E2E_DEFINITIONS.zh-CN.md)）每个稀疏层带一条这样的边。两次 launch 之间的其他工作只会失去重叠，不影响正确性。`programmatic=False` 发起普通 launch（完整 stream 顺序）；当本模块的两次 `run()` 在同一 stream 上直接相邻时使用它（性能测试即如此），因为 kernel 的入口记账只通过完整依赖才与上一次调用有序。

## 调用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.moe_mxfp8_q8 import MoeMxfp8DecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

moe = MoeMxfp8DecodeTp16Wrapper()
moe.plan(rank=rank, world_size=16, device=device,
         norm_weight=norm_weight, router=router, bias=bias,
         gate_up=gate_up, gate_up_scales=gate_up_scales, down=down, down_scales=down_scales,
         sh_gate_up=sh_gate_up, sh_gate_up_scales=sh_gate_up_scales,
         sh_down=sh_down, sh_down_scales=sh_down_scales)

hidden = torch.empty(8, 7168, dtype=torch.bfloat16, device=device)
res_out = torch.empty_like(hidden)
out = torch.empty_like(hidden)
ids = torch.empty(8, 4, dtype=torch.int32, device=device)

# 可捕获进 CUDA Graph：全部输出预分配，run() 不分配、不同步
result = moe.run(attn_out, residual,
                 hidden_states=hidden, residual_out=res_out, output=out, route_ids=ids)
moe.close()
```

## 性能测试

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_moe_mxfp8_q8_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
