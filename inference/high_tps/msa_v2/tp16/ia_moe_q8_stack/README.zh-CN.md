# 验证步的 TP16 稀疏层栈（`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack` 在一次 `run()` 调用里完成 8 token 验证步中连续的若干 M4 稀疏层：每层先执行 [`indexer_attention`](../indexer_attention/README.zh-CN.md) 的 indexer（rank 0）或稀疏注意力（rank 1..15），再执行该层的 MoE 半层，逐层进行，并在层间传递 index lookahead 残差环。一层的 MoE 半层或者带 NVFP4 路由专家（所服务模型的第 4..67 层稀疏层：checkpoint 的 E2M1 码与 E4M3 块尺度，激活在运行时量化为 NVFP4；见下文"NVFP4 路由专家"），或者是 [`moe_mxfp8_q8`](../moe_mxfp8_q8/README.zh-CN.md) 的 MXFP8 形态（第 0..3 层，其稠密 FFN 以 MXFP8 专家运行）；形态由传给 `plan()` 的张量逐层决定。所有层在当前 stream 上以一条程序化依赖（programmatic dependent）的 kernel 链发射，后一层的 kernel 可以在前序 kernel 收尾时就开始执行。

对以 MXFP8 MoE 张量规划的层，结果与在相同权重、输入和缓存上逐层调用 `indexer_attention` 与 `moe_mxfp8_q8` 逐位相等：包括最后一层的输出、残差环的每个槽、每个捕获行以及每一层的缓存。带 NVFP4 路由专家的层，其注意力半层即 `indexer_attention` 的计算（专家格式只选择 MoE kernel）；其 MoE 半层没有逐层模块，由下文"NVFP4 路由专家"规定。

## 安装与依赖

- PyTorch（含 CUDA、NCCL 后端），并已初始化默认 `torch.distributed` 进程组（world size 16）。
- CUDA Toolkit >= 13.4（默认 cu13），JIT 编译目标 `sm_103a`。
- 同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 152 个 SM。
- 无需单独安装：首次 `plan()` 时 JIT 编译扩展，缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

```python
from inference.high_tps.msa_v2.tp16.ia_moe_q8_stack import (
    IaMoeStackDecodeTp16Wrapper, IaMoeStackOutputs, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS,
    MOE_PLAN_TENSORS)

class IaMoeStackDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             cache_capacity: int, layers: Sequence[dict], first_layer: int,
             lookahead_distance: int, lookahead_source: str = "attn") -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *,
            past: int | torch.Tensor, past_max: int | None = None,
            positions: torch.Tensor, rope: torch.Tensor,
            ring: Sequence[torch.Tensor], caches: Sequence[dict],
            idx_force_begin: int, idx_force_end: int,
            hidden_states: torch.Tensor, residual_out: torch.Tensor, output: torch.Tensor,
            route_ids: torch.Tensor, attn_out: torch.Tensor,
            aux: Sequence[torch.Tensor] = (), aux_layers: Sequence[int] = ()) -> IaMoeStackOutputs
    def close(self) -> None
    device: torch.device      # 属性
    num_layers: int           # 属性
    cache_capacity: int       # 属性
```

- `plan()` 在默认 `torch.distributed` 进程组上是集合调用，并同步 GPU。`layers[i]` 是第 `first_layer + i` 层的 plan 参数：
  - `input_gamma`；
  - `indexer_attention.plan()` 的 indexer 张量（rank 0）或注意力张量（rank 1..15）；
  - 该层的 MoE 张量：`MOE_PLAN_TENSORS` 中列出的 11 个 MXFP8 张量（即 `moe_mxfp8_q8.plan()` 的张量），或带 NVFP4 路由专家的层所用、`MOE_NVFP4_PLAN_TENSORS` 中列出的 14 个张量（形态由传入的路由专家张量决定：传入 `gate_up_fp4` .. `down_input_global` 中任一者即为 NVFP4，否则为 MXFP8；同时带有两种形态路由专家张量的层被拒绝；`MOE_ALL_PLAN_TENSORS` 是两组名字合在一起的元组）；
  - `idx_lookahead`（0 或 1，只使用 rank 0 的值）。

  该序列按层序只读取一次，因此可以在访问时才构造每层张量，调用方之后可以释放它们。`plan()` 必须在 CUDA Graph 捕获之外执行。
- `run()` 在当前 stream 上发射已规划的各层，既不做主机同步也不分配内存，可被 CUDA Graph 捕获。同一步的 `run()` 必须由 16 个 rank 一起调用。
- `close()` 是集合调用，可重复调用。

## 数据约定

`run()` 的张量（CUDA、连续、位于 `device`）：

| 张量 | dtype | 形状 | 语义 |
| --- | --- | --- | --- |
| `x`、`residual` | BF16 | [8, 7168] | 第一层的输入 |
| `past` | int 或 int32 [1] | | 历史长度；张量形式时由 `past_max` 给出上界 |
| `positions` | int64 | [8] | 8 行的 RoPE 位置 |
| `rope` | FP32 | [rows, 64] | RoPE 表 |
| `ring` | BF16 | `lookahead_distance + 1` 个 [8, 7168] | 残差环，原地读写 |
| `caches[i]` | | | 第 `first_layer + i` 层的原地缓存：rank 1..15 为 `cache`（uint8 `[cache_capacity, 1, 256]`）；rank 0 为 `idx_cache`（uint8 `[ceil(cache_capacity / 16), 4, 64]`）、`idx_cache_scales`（uint8 `[ceil(cache_capacity / 16), 4, 8]`）与 `idx_tail`（BF16 `[32, 128]`） |
| `hidden_states`、`residual_out`、`output`、`attn_out` | BF16 | [8, 7168] | 输出：最后一层的 MoE 结果与注意力输出；`hidden_states` / `residual_out` 可以与 `x` / `residual` 共用存储 |
| `route_ids` | int32 | [8, 4] | 输出：最后一层的专家 id |
| `aux[k]` | BF16 | [8, 7168] | 捕获行（仅 lookahead 来源 `ffn`）：第 `aux_layers[k]` 层之后的残差流 |

每一层把 `[past, past + 8)` 这 8 行追加到自己的缓存中。

lookahead 的取数方式：
- `lookahead_source="attn"`：第 `l` 层把注意力残差写入 `ring[l % len(ring)]`；该层开启 index lookahead 时，从 `ring[(l - lookahead_distance) % len(ring)]` 读取 index 输入。
- `lookahead_source="ffn"`：第 `l` 层把 MoE 的 `residual_out`（MoE norm 之前的残差）写入 `ring[l % len(ring)]`，最后一层改写入 `residual_out`；第 `l` 层从 `ring[(l - 1) % len(ring)]` 读取残差，从 `ring[(l - lookahead_distance) % len(ring)]` 读取 index 输入。
- `lookahead_distance` = 0 时环只有一个槽，每层读自己的 `x`。

数值：注意力半层以及以 MXFP8 张量规划的 MoE 半层，与逐层组合 `indexer_attention` 和 `moe_mxfp8_q8` 完全相同（见两者的数据约定）；以 NVFP4 张量规划的 MoE 半层见下文"NVFP4 路由专家"。

固定几何：Q = 8，H = 7168；rank 0 有 16 个 index 头；注意力头维度 256，rank 1..8 各 9 个头、rank 9..15 各 8 个头；E = 384，top-4，F = 5120，world = 16；NVFP4 路由专家为 16 元素的 NVFP4 块（每个隐藏行 448 块，每个 rank 切片 20 块），MXFP8 专家与共享专家为 32 元素的 MXFP8 组（每个隐藏行 224 组，每个 rank 切片 10 组）。

### NVFP4 路由专家

`layers[i]` 中带有 `gate_up_fp4` 的层以 NVFP4 路由专家规划。其 MoE 半层的 `plan()` 张量（全部 CUDA、连续、位于 `device`；rank `r` 传入每个路由专家与共享专家中间维的切片 `[320 r, 320 r + 320)`）：

| 张量 | dtype | 形状 | 布局 |
| --- | --- | --- | --- |
| `norm_weight`、`router`、`bias` | BF16 / BF16 / FP32 | [7168] / [384, 7168] / [384] | 同 `moe_mxfp8_q8` |
| `gate_up_fp4` | uint8 | [384, 640, 3584] | 每个专家本 rank 切片的行 `[gate(320); up(320)]`，K = 7168：E2M1 码，每字节两个（低 4 位为偶数 K 下标） |
| `gate_up_fp4_scales` | uint8 | [384, 640, 448] | E4M3 块尺度，每 16 个 K 元素一个 |
| `down_fp4` | uint8 | [384, 7168, 160] | 每个专家的 7168 个 down 行，列 = 本 rank 的切片：E2M1 码，每字节两个 |
| `down_fp4_scales` | uint8 | [384, 7168, 20] | E4M3 块尺度，每 16 个切片元素一个 |
| `gate_up_global` | FP32 | [384] | 每个专家 gate 与 up 的全局尺度（所服务的 checkpoint 中 gate 与 up 的尺度相等，因此一个值供两者使用）；须为正且有限，且其 FP32 倒数有限 |
| `down_global` | FP32 | [384] | 每个专家 down 的全局尺度；须为正且有限，且其 FP32 倒数有限 |
| `down_input_global` | FP32 | [384] | 每个专家 down 投影输入的静态编码尺度 `gs`（checkpoint 的 `w2.input_global_scale`）；须为正且有限；值恰为 1.0 的项（老版 checkpoint 转换器的占位值）由 `plan()` 按 16 使用 |
| `sh_gate_up`、`sh_gate_up_scales`、`sh_down`、`sh_down_scales` | uint8 | [640, 7168] / [640, 224] / [7168, 320] / [7168, 10] | MXFP8 共享专家，同 `moe_mxfp8_q8` |

权重元素的值为 `码 x 块尺度 x RN(1 / 全局尺度)`：E2M1 码乘以其 E4M3 块尺度，再乘以该专家全局尺度的正确舍入 FP32 倒数（gate 与 up 用 `g1 = RN(1 / gate_up_global[e])`，down 用 `g2 = RN(1 / down_global[e])`）。全局尺度不为正、不是有限值或其 FP32 倒数溢出时，`plan()` 拒绝并指出张量名与专家下标。

数值口径（`B` = 舍入到 BF16，`RN` = FP32 舍入，`E4M3(v)` = 就近偶数舍入到 E4M3、饱和于 448，`E2M1(v)` = 就近舍入到 E2M1、并列时取偶数码、饱和于 +-6）：残差相加、`residual_out`、RMSNorm、归一化后的 BF16 行 `n`、router、top-4 选择、路由权重 `w_k` 以及 MXFP8 共享专家都与 `moe_mxfp8_q8` 相同。路由专家读取每个 token 一份、由其四个专家共用的 `n` 的 NVFP4 映像：

- 行尺度 `s = RN(amax x RN(1 / 2688))`，`amax` 为 7168 个值中最大的 `|n|`（2688 = 6 x 448，即 E2M1 最大值乘 E4M3 最大值）；`inv_s = min(RN(1 / s), FLT_MAX)`，`s = 0` 时为 0；
- 每 16 个连续值一块，`SF = E4M3(RN(RN(bmax x RN(1 / 6)) x inv_s))`，`bmax` 为该块最大的 `|n|`；`bmax = 0` 时 `SF = 0`；
- 码 `q = E2M1(RN(n x m))`，`m = min(RN(1 / RN(SF x s)), FLT_MAX)`，`RN(SF x s) = 0` 时为 0；尺度为 0 的块解码为 0，全零行得到全零的尺度与码。

对每个被选专家 `e`，gate 与 up 在完整 hidden 维上以 FP32 累加精确乘积 `(q x SF)(code_w x SF_w)`，并只缩放一次：`gate = RN(acc_gate x RN(s x g1))`、`up = RN(acc_up x RN(s x g1))`；两者都不舍入到 BF16。激活 `a = g sigmoid(1.702 g) (u + 1)`（`g = min(gate, 7)`，`u = clamp(up, -7, 7)`）为一条 FP32 链，`h = B(a)`。down 投影前，每个 rank 用该专家的静态尺度 `gs`（`down_input_global[e]`）量化自己的 320 个 `h` 值，采用生产配方，`rcp(v)` 为 `rcp.approx.ftz.f32`：每 16 个值一块，`SF = E4M3(RN(gs x RN(bmax x rcp(6))))`（`bmax` 为该块最大的 `|h|`），码为 `E2M1(RN(h x rcp(RN(SF x rcp(gs)))))`（`SF = 0` 时为 0），共 20 个块尺度；该 rank 在切片上的 FP32 部分和只乘一次 `alpha2 = RN(RN(1 / gs) x g2)`（plan 时计算），16 个 rank 的部分和在拥有该列的 rank 上按固定顺序以 FP32 求和，每个（token，专家）舍入一次到 BF16：`y_e = B(16 个 rank 的 RN(部分和 x alpha2) 之和)`。路由结果 `r = B(w_0 y_0 + w_1 y_1 + w_2 y_2 + w_3 y_3)` 按选择顺序以 FP32 累加；`hidden_states = B(RN(r + shared))` 与 `output = B(RN(hidden_states + residual_out))` 同 `moe_mxfp8_q8`，对每个元素在拥有它的 rank 上计算一次并以字节分发，因此所有 rank 一致。

三个投影的 FP32 累加顺序不作规定。它只影响其下游的舍入决定（`h` 的 BF16 舍入、`h` 的 E4M3 块尺度与 E2M1 码，以及 `y_e`、`r`、`hidden_states` 与 `output` 的 BF16 舍入）；`tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py` 以精确求和实现这些运算，`test_ia_moe_q8_stack_nvfp4_tp16.py` 以它为参考给 stack 的偏差设界。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric）。
- 仅编译 `sm_103a`，B200 未验证。
- kernel 为每 SM 一个 CTA 的 persistent kernel，并在 rank 之间相互等待：`run()` 期间不要在这些 GPU 上并发运行其他工作。
- world size 固定为 16，几何固定为上述取值。

## 使用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.ia_moe_q8_stack import IaMoeStackDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

stack = IaMoeStackDecodeTp16Wrapper()
stack.plan(rank=rank, world_size=16, device=device, cache_capacity=capacity,
           layers=layer_args, first_layer=0, lookahead_distance=2, lookahead_source="ffn")

ring = [torch.zeros(8, 7168, dtype=torch.bfloat16, device=device) for _ in range(3)]
outs = stack.run(x, residual, past=past_dev, past_max=capacity - 8, positions=positions, rope=rope,
                 ring=ring, caches=caches, idx_force_begin=1, idx_force_end=9,
                 hidden_states=x, residual_out=residual, output=output, route_ids=route_ids,
                 attn_out=attn_out)
stack.close()
```

## 测试

MXFP8 路由专家层：将本栈与逐层组合对比，覆盖：
- 覆盖 rank 0 每种 indexer 映像的历史长度；
- 两种 lookahead 来源；
- 逐层 lookahead 组合；
- 捕获行；
- CUDA Graph 重放；
- 张量形式的 `past`。

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q8_stack_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```

带 NVFP4 路由专家的层对照其 MoE 半层的 torch 参考（`tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py`）：单个 NVFP4 层；NVFP4 层与 MXFP8 层在一次调用中混合并带 lookahead 环；所服务模型在 lookahead 来源 `ffn` 下的链（稠密 FFN 形态层后接 NVFP4 层，环承载 MoE 的 `residual_out`）；以及同一已规划栈在不同输入与历史上的连续两次调用；每种情形都以 eager 与 CUDA Graph 重放运行（`residual_out` 与 `route_ids` 精确一致；`hidden_states` / `output` 的偏差在 FP32 累加顺序能改变的舍入决定之内；所有 rank 一致；graph 重放与 eager 调用逐字节一致）：

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q8_stack_nvfp4_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```
