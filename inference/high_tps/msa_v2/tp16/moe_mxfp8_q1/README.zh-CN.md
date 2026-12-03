# 单 token TP16 MXFP8 MoE 解码层（`inference.high_tps.msa_v2.tp16.moe_mxfp8_q1`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.moe_mxfp8_q1` 以一次 kernel launch（每 rank 每步）完成 M4 一层 MoE 半层的 MXFP8 形态（第 0..3 层以此形态运行其稠密 FFN；第 4..67 层的 NVFP4 路由专家由 stack `ia_moe_q8_stack` / `ia_moe_q1_stack` 计算，见 [E2E_DEFINITIONS.zh-CN.md](../../E2E_DEFINITIONS.zh-CN.md) 1.4 节），供 MTP / NextN 草稿步（EAGLE 投机解码在 batch 1 下每步一个草稿 token）使用：Gemma RMSNorm、BF16 router + 选择偏置、sigmoid top-4 路由、5120 宽中间维的 MXFP8 路由专家与 MXFP8 共享专家（每个 rank 持有每个专家 gate、up、down 的连续 320 宽切片），以及 kernel 内的 TP16 reduce-scatter / all-gather。每次调用处理一行：输入 `attn_out`、`residual` 为 BF16 [1, 7168]，输出 `hidden_states`、`residual_out`、`output`（BF16 [1, 7168]）与 `route_ids`（int32 [1, 4]）。路由与权重契约与 `inference.high_tps.msa_v2.tp16.moe_mxfp8_q8`（同一层的 8 token 形态）相同。

`hidden_states`、`output` 与 `route_ids` 在所有 rank 上逐位一致；`residual_out` 逐位确定。

## 安装与依赖

- PyTorch（含 CUDA、NCCL 后端），并已初始化默认 `torch.distributed` 进程组（world size 16）。
- CUDA Toolkit >= 13.4（默认 cu13），JIT 编译目标 `sm_103a`。
- 同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 152 个 SM；各节点 `nvidia-imex` 守护进程健康且节点列表一致。
- 无需单独安装步骤：仓库可从根目录导入即可。首次 `plan()` 时 JIT 编译扩展（与其他 `high_tps` 模块分开编译、分开缓存），缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

```python
from inference.high_tps.msa_v2.tp16.moe_mxfp8_q1 import MoeMxfp8DraftDecodeOutputs, MoeMxfp8DraftDecodeTp16Wrapper

class MoeMxfp8DraftDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_weight: torch.Tensor, router: torch.Tensor, bias: torch.Tensor,
             gate_up: torch.Tensor, gate_up_scales: torch.Tensor,
             down: torch.Tensor, down_scales: torch.Tensor,
             sh_gate_up: torch.Tensor, sh_gate_up_scales: torch.Tensor,
             sh_down: torch.Tensor, sh_down_scales: torch.Tensor) -> None
    def run(self, attn_out: torch.Tensor, residual: torch.Tensor, *,
            hidden_states: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            output: torch.Tensor | None = None, route_ids: torch.Tensor | None = None) -> MoeMxfp8DraftDecodeOutputs
    def close(self) -> None
    device: torch.device      # 属性
    rank: int                 # 属性
    retained_bytes: int       # 属性：每 rank 保留的权重页 + 小向量（约 2.74 GB）
    arena_bytes: int          # 属性：跨 rank 通信内存（4 MiB）

class MoeMxfp8DraftDecodeOutputs(NamedTuple):
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor
```

- `plan()` 为集合操作（默认 `torch.distributed` 组的 16 个 rank 同时调用），校验并打包权重、复制 `norm_weight` 与 `bias`、分配并交换跨 rank 通信内存，并同步 GPU；调用后原始权重张量可释放。`plan()` 必须在 CUDA Graph 捕获之外调用；权重变化必须先 `close()` 再重新 `plan()`。同一进程可以同时 `plan()` 本 wrapper 与其他 `high_tps` wrapper（各自独立的通信内存）。
- `run()` 在当前 stream 上发起一次 kernel launch，不做 host-device 同步；四个输出全部传入时不分配内存，可被 CUDA Graph 捕获。输出为 `None` 时按需分配（不可捕获）。16 个 rank 对同一步一起调用 `run()`（kernel 在 launch 内等待其对端）。
- `close()` 为集合操作，幂等。

## 数据契约

`plan()` 输入（全部 CUDA、连续、位于 `device`；rank `r` 传入每个路由专家与共享专家 gate、up、down 在 5120 宽中间维中的连续切片 `[320 r, 320 r + 320)`）：

| 张量 | dtype | shape | 布局 |
| --- | --- | --- | --- |
| `norm_weight` | BF16 | [7168] | Gemma gamma（应用 `1 + gamma`） |
| `router` | BF16 | [384, 7168] | 路由权重 |
| `bias` | FP32 | [384] | 选择偏置（只进入 top-4 的 key，不进入权重） |
| `gate_up` | uint8 | [384, 640, 7168] | E4M3 载荷，行 [gate(320); up(320)]，本 rank 的切片 |
| `gate_up_scales` | uint8 | [384, 640, 224] | UE8M0，每 32 个 K 元素一个尺度 |
| `down` | uint8 | [384, 7168, 320] | E4M3 载荷，覆盖本 rank 的 320 宽切片 |
| `down_scales` | uint8 | [384, 7168, 10] | UE8M0，每 32 个切片元素一个尺度 |
| `sh_gate_up` | uint8 | [640, 7168] | E4M3，行 [gate(320); up(320)]，共享专家的切片 |
| `sh_gate_up_scales` | uint8 | [640, 224] | UE8M0，group32 |
| `sh_down` | uint8 | [7168, 320] | E4M3，共享专家的切片 |
| `sh_down_scales` | uint8 | [7168, 10] | UE8M0，group32 |

载荷字节必须是有限的 E4M3 码（不允许 0x7F 与 0xFF），尺度字节不得为 255；尺度字节 0 配合载荷 0 表示零组。权重在 `plan()` 时被无损地重排为 kernel 页。

`run()` 输入 / 输出：

| 张量 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `attn_out`, `residual` | BF16 | [1, 7168] | 只读（草稿步 attention 输出与其 `residual_out`） |
| `residual_out` | BF16 | [1, 7168] | 输出，`= B(RN(FP32(attn_out) + FP32(residual)))`，逐位确定 |
| `hidden_states` | BF16 | [1, 7168] | 输出，MoE 结果（路由专家 + 共享专家），所有 rank 逐位一致 |
| `output` | BF16 | [1, 7168] | 输出，`= B(RN(FP32(hidden_states) + FP32(residual_out)))`，所有 rank 逐位一致 |
| `route_ids` | int32 | [1, 4] | 输出，该 token 的四个专家 id（选择顺序，`[0, 384)` 内两两不同） |

数值口径（`B` = 舍入到 BF16，`RN` = FP32 舍入）：`z = RN(FP32(attn_out) + FP32(residual))`；RMSNorm 统计量 `mean(z^2)` 以固定结合顺序在 FP32 中累加（不是 torch 归约的 lane 顺序，因此与 torch 参考在 FP32 舍入范围内一致），`rs = (mean + 1e-6)^-1/2` 在 FP32 中形成、与精确值的相对误差在 2^-20 内，归一化行 `n = B(RN(RN(z rs) RN(1 + gamma)))` 只舍入一次到 BF16。router logits 由 BF16 的 `n` 与 BF16 的 router 行在 tensor core 上以 FP32 累加；`p = sigmoid(logit)` 为 FP32（库指数与 IEEE 除法）；四个专家为 `RN(p + bias)` 最大的四个，精确并列时较小 id 胜出；路由权重 `RN(p / S) x 2`（S 为所选四个 `p` 之和，为 0 时取 1）保持 FP32，只乘在每个专家的 down 输出上。专家输入是 `n` 的逐 32 组 MXFP8 量化（UE8M0 尺度 = 使 `|n| / scale <= 448` 的最小二的幂，E4M3 载荷就近舍入；全零组的尺度字节为 0、载荷为 0）；gate 与 up 以 FP32 在完整的 7168 宽 K 上累加精确的 E4M3 x E4M3 乘积与其二的幂尺度，并只舍入一次到 BF16；SwiGLU 激活 `a = g sigmoid(1.702 g) (u + 1)`（`g = min(gate, 7)`，`u = clamp(up, -7, 7)`）在路由专家中保持 FP32，在共享专家中舍入一次到 BF16；down 输入是该激活的逐 32 组 MXFP8 量化（路由专家取 FP32 值，共享专家取 BF16 值）；每个 down 输出在 16 个 rank 的完整 5120 宽中间维上以 FP32 累加，并对每个专家舍入一次到 BF16；`r = B(sum_k w_k v_k)` 以 FP32 计算，`hidden_states = B(RN(r + v_s))`，`output = B(RN(hidden_states + residual_out))`。

固定几何：Q = 1、H = 7168、E = 384、top-4、F = 5120（路由专家与共享专家每 rank 各 320）、world = 16。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric）。
- 仅编译 `sm_103a`；不提供 SM100 / B200 实现，**B200 未验证**。
- 固定 world size 16，固定上表几何；只处理单 token。同一层的 8 token 形态为 `inference.high_tps.msa_v2.tp16.moe_mxfp8_q8`。

## 调用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.moe_mxfp8_q1 import MoeMxfp8DraftDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

moe = MoeMxfp8DraftDecodeTp16Wrapper()
moe.plan(rank=rank, world_size=16, device=device,
         norm_weight=norm_weight, router=router, bias=bias,
         gate_up=gate_up, gate_up_scales=gate_up_scales,
         down=down, down_scales=down_scales,
         sh_gate_up=sh_gate_up, sh_gate_up_scales=sh_gate_up_scales,
         sh_down=sh_down, sh_down_scales=sh_down_scales)

hidden = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
res_out = torch.empty_like(hidden)
out = torch.empty_like(hidden)
ids = torch.empty(1, 4, dtype=torch.int32, device=device)

# 可捕获进 CUDA Graph：全部输出预分配，run() 不分配、不同步
result = moe.run(attn_out, residual,
                 hidden_states=hidden, residual_out=res_out, output=out, route_ids=ids)
moe.close()
```

## 性能测试

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_moe_mxfp8_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
