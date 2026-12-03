# 单 token TP16 稠密 MLP 解码层（`inference.high_tps.msa_v2.tp16.dense_mlp_q1`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.dense_mlp_q1` 是 `inference.high_tps.msa_v2.tp16.dense_mlp_q8` 的单 token 形态：以每 rank 每解码步一次 kernel launch 完成 M4 稠密层（没有路由专家的层）的 MLP 半层，服务朴素（非投机）的解码行（每步一个 token）。权重契约与数值口径与 8 token 版本完全相同。每个 rank 运行同一个 152 CTA 的 persistent kernel，负责 14336 宽中间维中属于自己的连续 896 宽切片：这一行的残差相加、Gemma RMSNorm 与 MXFP8 量化，该切片的 MXFP8 gate / up 投影、SwiGLU 激活、切片上的 MXFP8 down 投影，以及 kernel 内部完成的 TP16 reduce-scatter / all-gather。每次调用处理一行：输入 `attn_out`、`residual` 为 BF16 [1, 7168]，每个 rank 输出完整的 `hidden_states`、`residual_out` 与 `output`（BF16 [1, 7168]）。

`hidden_states` 与 `output` 在所有 rank 上逐位一致；`residual_out` 逐位确定。

## 安装与依赖

与 `inference.high_tps.msa_v2.tp16.dense_mlp_q8` 相同：

- PyTorch（含 CUDA、NCCL 后端），并已初始化默认 `torch.distributed` 进程组（world size 16）。
- CUDA Toolkit >= 13.4（默认 cu13），JIT 编译目标 `sm_103a`。
- 同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 152 个 SM；四个节点上的 `nvidia-imex` 守护进程健康且节点列表一致。
- 无需单独安装步骤：仓库可从根目录导入即可。首次 `plan()` 时 JIT 编译扩展（与其他 `high_tps` 模块分开编译、分开缓存），缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

```python
from inference.high_tps.msa_v2.tp16.dense_mlp_q1 import DenseMlpDecodeQ1Outputs, DenseMlpDecodeQ1Tp16Wrapper

class DenseMlpDecodeQ1Tp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_weight: torch.Tensor, gate_up: torch.Tensor, gate_up_scales: torch.Tensor,
             down: torch.Tensor, down_scales: torch.Tensor) -> None
    def run(self, attn_out: torch.Tensor, residual: torch.Tensor, *,
            hidden_states: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            output: torch.Tensor | None = None) -> DenseMlpDecodeQ1Outputs
    def close(self) -> None
    device: torch.device      # 属性
    rank: int                 # 属性
    retained_bytes: int       # 属性：每 rank 保留的权重页 + norm 权重（约 20 MB）
    arena_bytes: int          # 属性：跨 rank 通信内存（2 MiB）

class DenseMlpDecodeQ1Outputs(NamedTuple):
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
```

- `plan()` 为集合操作（默认 `torch.distributed` 组的 16 个 rank 同时调用）：校验并打包本 rank 的权重切片，分配并交换跨 rank 通信内存，并同步 GPU；调用后原始权重张量可释放。其张量与 8 token 模块 `plan()` 的张量完全相同。`plan()` 必须在 CUDA Graph 捕获之外调用；权重变化必须先 `close()` 再重新 `plan()`。同一进程可以同时保持本 wrapper 与其他 `high_tps` wrapper 的 plan 状态（各自拥有自己的通信内存）。
- `run()` 在当前 stream 上发起一次 kernel launch，不做 host-device 同步；三个输出全部传入时不分配内存，可被 CUDA Graph 捕获。输出为 `None` 时按需分配（不可捕获）。16 个 rank 对同一步一起调用 `run()`（kernel 在 launch 内部等待其对端）。
- `close()` 为集合操作，幂等。

## 数据契约

`plan()` 输入（全部 CUDA、连续、位于 `device`；rank `r` 传入中间维切片 `[896 r, 896 r + 896)`）：

| 张量 | dtype | shape | 布局 |
| --- | --- | --- | --- |
| `norm_weight` | BF16 | [7168] | post-attention RMSNorm 的 Gemma gamma（应用 `1 + gamma`），每个 rank 相同 |
| `gate_up` | uint8 | [1792, 7168] | 本 rank 切片的 E4M3 行 `[gate(896); up(896)]`，K = 7168 |
| `gate_up_scales` | uint8 | [1792, 224] | UE8M0 尺度，每 32 个 K 元素一个 |
| `down` | uint8 | [7168, 896] | E4M3 down 投影，列 = 本 rank 的切片 |
| `down_scales` | uint8 | [7168, 28] | UE8M0 尺度，每 32 个切片元素一个 |

`run()` 输入 / 输出：

| 张量 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `attn_out`, `residual` | BF16 | [1, 7168] | 只读（上一半层的 attention 输出与 `residual_out`，每个 rank 相同） |
| `residual_out` | BF16 | [1, 7168] | 输出，`= B(RN(FP32(attn_out) + FP32(residual)))`，逐位确定 |
| `hidden_states` | BF16 | [1, 7168] | 输出，MLP 结果，所有 rank 逐位一致 |
| `output` | BF16 | [1, 7168] | 输出，`= B(RN(FP32(hidden_states) + FP32(residual_out)))`，所有 rank 逐位一致 |

数值口径（`B` = 舍入到 BF16，`RN` = FP32 舍入）：`z = RN(FP32(attn_out) + FP32(residual))`，`residual_out = B(z)`；`z` 的 RMSNorm 统计量按 torch 的归约顺序以 FP32 累加，`rs = 1 / sqrt(mean + 1e-6)` 正确舍入到 FP32，归一化行 `B(RN(RN(z rs) RN(1 + gamma)))` 量化为 MXFP8（group-32 UE8M0 尺度，零组尺度字节为 0）。gate 与 up 投影在完整 hidden 维上以 FP32 累加、各舍入到 BF16 一次；激活 `a = B(g sigmoid(1.702 g) (u + 1))`（`g = min(gate, 7)`，`u = clamp(up, -7, 7)`）为一条 FP32 链、一次 BF16 舍入（sigmoid 使用 FP32 库指数函数与 IEEE 除法），再按 32 元素一组量化为 MXFP8。down 投影在本 rank 的 896 宽切片上以 FP32 累加、每 rank 舍入到 BF16 一次；`hidden_states = B(16 个 rank 部分和的 FP32 之和)`，在拥有该列的 rank 上按 rank 升序求和并以字节分发，因此所有 rank 一致；`output` 对每个元素在拥有它的 rank 上计算一次并以同样方式分发。没有任何值被冲零；除 sigmoid 的指数函数外，所有除法与平方根均为 IEEE 舍入。

固定几何：Q = 1、H = 7168、F = 14336（每 rank 896）、world = 16。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric）。
- 仅编译 `sm_103a`；不提供 SM100 / B200 实现，**B200 未验证**。
- 固定 world size 16 与上述固定几何；仅支持单 token（8 个 token 请使用 `inference.high_tps.msa_v2.tp16.dense_mlp_q8`）；不支持其他中间维大小。

## 调用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.dense_mlp_q1 import DenseMlpDecodeQ1Tp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

dense_mlp = DenseMlpDecodeQ1Tp16Wrapper()
dense_mlp.plan(rank=rank, world_size=16, device=device, norm_weight=norm_weight,
               gate_up=gate_up, gate_up_scales=gate_up_scales, down=down, down_scales=down_scales)

hidden = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
res_out = torch.empty_like(hidden)
out = torch.empty_like(hidden)

# 可捕获进 CUDA Graph：全部输出预分配，run() 不分配、不同步
result = dense_mlp.run(attn_out, residual, hidden_states=hidden, residual_out=res_out, output=out)
dense_mlp.close()
```

## 性能测试

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_dense_mlp_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
