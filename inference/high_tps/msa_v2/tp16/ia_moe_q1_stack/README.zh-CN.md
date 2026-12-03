# 单 token TP16 稀疏层栈（`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack` 在单 token TP16 decode 步里，每个 rank 每步用一次 `run()` 计算连续的若干个稀疏层。第 `first_layer + i` 层先做 `inference.high_tps.msa_v2.tp16.indexer_attention_q1` 的 indexer + attention 半层，再做该层的 MoE 半层：带 NVFP4 路由专家（所服务模型的第 4..67 层稀疏层），或为 `inference.high_tps.msa_v2.tp16.moe_mxfp8_q1` 的 MXFP8 形态（第 0..3 层，其稠密 FFN 以 MXFP8 专家运行），由传给 `plan()` 的张量逐层决定。层与层之间传递 index lookahead 残差环，每层向自己的缓存追加一行。

所有层都以 MXFP8 MoE 张量规划的一次调用，其计算结果与逐层依次调用这两个模块逐位一致，包括最后一层的输出、环里每个槽位和每层的缓存。一次调用的所有 kernel 组成一条 programmatic dependent launch 链，层间数据经跨 rank 记录传递，相邻层因此可以重叠。attention 半层与 MXFP8 MoE 半层的权重契约和数值语义与这两个逐层模块相同；带 NVFP4 路由专家的 MoE 半层的权重契约和数值语义与 `inference.high_tps.msa_v2.tp16.ia_moe_q8_stack`（[`ia_moe_q8_stack/README.zh-CN.md`](../ia_moe_q8_stack/README.zh-CN.md)，"NVFP4 路由专家"）相同，但只处理一行。

## 安装与依赖

与 `inference.high_tps.msa_v2.tp16.indexer_attention_q1` 相同：

- PyTorch（含 CUDA 与 NCCL 后端），以及已初始化、world size 为 16 的默认 `torch.distributed` 进程组。
- CUDA Toolkit >= 13.4（默认 cu13）；JIT 编译目标为 `sm_103a`。
- 同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少提供 152 个 SM。每个节点的 `nvidia-imex` 守护进程须健康，且节点列表一致。
- 无需单独安装，仓库能从根目录被导入即可。扩展在第一次 `plan()` 时 JIT 编译，与其他 `high_tps` 模块分开缓存。缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开 API

```python
from inference.high_tps.msa_v2.tp16.ia_moe_q1_stack import (
    IaMoeStackDecodeQ1Tp16Wrapper, IaMoeStackOutputs, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS,
    MOE_PLAN_TENSORS)

class IaMoeStackDecodeQ1Tp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, cache_capacity: int,
             layers: Sequence[dict], first_layer: int, lookahead_distance: int,
             lookahead_source: str = "attn") -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *, past: int | torch.Tensor, past_max: int | None = None,
            positions: torch.Tensor, rope: torch.Tensor, ring: Sequence[torch.Tensor], caches: Sequence[dict],
            idx_force_begin: int, idx_force_end: int, hidden_states: torch.Tensor, residual_out: torch.Tensor,
            output: torch.Tensor, route_ids: torch.Tensor, attn_out: torch.Tensor) -> IaMoeStackOutputs
    def close(self) -> None
    device: torch.device      # 属性
    num_layers: int           # 属性
    cache_capacity: int       # 属性

class IaMoeStackOutputs(NamedTuple):
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor
    attn_out: torch.Tensor
```

- `plan()` 是集合操作，默认 `torch.distributed` 组的 16 个 rank 须一起调用。
  - 它校验并打包每层的权重，映射每层的跨 rank 通信内存，并同步 GPU。
  - `layers` 按层序只读一次，因此可以是访问时才构造该层参数的惰性序列。
  - `plan()` 须在 CUDA Graph 捕获之外调用；权重变化后须先 `close()` 再重新 `plan()`。
- `run()` 在当前 stream 上发起所有层的 kernel，不做主机与设备同步，也不分配内存，可以被 CUDA Graph 捕获。16 个 rank 须为同一步一起调用 `run()`。
- `close()` 是集合操作，可重复调用。

## 数据契约

`layers[i]` 是第 `first_layer + i` 层的 plan 参数：
- `input_gamma`；
- `indexer_attention_q1` 的 indexer 张量（rank 0）或 attention 张量（rank 1..15），另一角色的张量须为 `None`；
- 该层的 MoE 张量：`moe_mxfp8_q1` 的 11 个 MXFP8 张量（`norm_weight`、`router`、`bias`、`gate_up`、`gate_up_scales`、`down`、`down_scales`、`sh_gate_up`、`sh_gate_up_scales`、`sh_down`、`sh_down_scales`；`MOE_PLAN_TENSORS`），或带 NVFP4 路由专家的层的 14 个张量（`norm_weight`、`router`、`bias`、`gate_up_fp4`、`gate_up_fp4_scales`、`down_fp4`、`down_fp4_scales`、`gate_up_global`、`down_global`、`down_input_global`、`sh_gate_up`、`sh_gate_up_scales`、`sh_down`、`sh_down_scales`；`MOE_NVFP4_PLAN_TENSORS`）；形态由传入的路由专家张量决定（`gate_up_fp4` 等 NVFP4 名字，或 `gate_up` 等 MXFP8 名字；同时带有两种形态的路由专家张量的层被拒绝），`MOE_ALL_PLAN_TENSORS` 是两组名字的并集；
- `idx_lookahead`（0 或 1；为 1 时要求 `lookahead_distance > 0` 且 `first_layer + i - lookahead_distance >= 0`）。

dtype、形状与布局都与这两个逐层模块相同；NVFP4 张量的 dtype、形状与布局见 [`ia_moe_q8_stack/README.zh-CN.md`](../ia_moe_q8_stack/README.zh-CN.md)（"NVFP4 路由专家"），本模块与之相同：`gate_up_fp4` uint8 [384, 640, 3584] 与 `gate_up_fp4_scales` uint8 [384, 640, 448]（本 rank 切片的行 `[gate(320); up(320)]`；每字节两个 E2M1 码，每 16 个 K 元素一个 E4M3 块尺度）、`down_fp4` uint8 [384, 7168, 160] 与 `down_fp4_scales` uint8 [384, 7168, 20]（本 rank 切片上的 down 投影）、`gate_up_global` 与 `down_global` FP32 [384]（每个专家 gate 与 up 共用的全局尺度，以及 down 的全局尺度；须为正且有限）、`down_input_global` FP32 [384]（每个专家 down 投影输入的 checkpoint 静态编码尺度；须为正且有限，1.0 按 16 使用）。

`run()` 的输入与输出：

| 张量 | Rank | dtype | 形状 | 语义 |
| --- | --- | --- | --- | --- |
| `x`、`residual` | 全部 | BF16 | [1, 7168] | 第一层的输入，只读（`hidden_states` / `residual_out` 可与之别名） |
| `past`、`past_max` | 全部 | int 或 int32 张量 | 标量或 [1] | 同 `indexer_attention_q1`；一次调用内所有层共用 |
| `positions`、`rope` | 全部 | int64 / FP32 | [1] / [rows, 64] | 同 `indexer_attention_q1` |
| `ring` | 全部 | BF16 | `lookahead_distance + 1` 个 [1, 7168] | index lookahead 残差环，就地读写 |
| `caches[i]` | 全部 | dict | | 第 `first_layer + i` 层：rank 1..15 为 `cache`，rank 0 为 `idx_cache`、`idx_cache_scales`、`idx_tail`（形状同 `indexer_attention_q1`）；就地写入第 `past` 行 |
| `idx_force_begin`、`idx_force_end` | 全部 | int | 标量 | 每层的强制窗口，同 `indexer_attention_q1` |
| `hidden_states`、`residual_out`、`output`、`route_ids` | 全部 | BF16 / int32 | [1, 7168] / [1, 4] | 输出：最后一层 MoE 的输出 |
| `attn_out` | 全部 | BF16 | [1, 7168] | 输出：最后一层的 attention 输出 |

残差环的读写规则：
- `lookahead_source="attn"`：第 `i` 层把 attention 残差写入 `ring[(first_layer + i) % len(ring)]`；开启 index lookahead 时，从 `ring[(first_layer + i - lookahead_distance) % len(ring)]` 读 index 输入。
- `lookahead_source="ffn"`（index 输入取 FFN norm 之前的残差）：环里存的改为 MoE 的 `residual_out`。
  - 第 `i > 0` 层从 `ring[(first_layer + i - 1) % len(ring)]` 读残差；
  - 它的 MoE 把 `residual_out` 写入 `ring[(first_layer + i) % len(ring)]`，最后一层写入输出 `residual_out`；
  - attention 残差写到一个内部暂存行。
- `lookahead_distance = 0` 时环只有一个槽位，每层读自己的输入。

带 NVFP4 路由专家的 MoE 半层的数值口径（`B` = 舍入到 BF16，`RN` = FP32 舍入）：与 `ia_moe_q8_stack`（"NVFP4 路由专家"）相同，只处理一行。残差相加、RMSNorm、归一化后的 BF16 行 `n`、router、top-4 选择、路由权重与 MXFP8 共享专家都与 `moe_mxfp8_q1` 相同。路由专家读取 `n` 的一份 NVFP4 映像，由其四个专家共用：行尺度 `s = RN(amax x RN(1 / 2688))` 取自全部 7168 个值，每 16 个值一个 E4M3 块尺度，以及 E2M1 码。gate 与 up 在完整的 7168 宽 K 上以 FP32 累加，只乘一次 `RN(s x g1)`（`g1 = RN(1 / gate_up_global[e])`）；两者都不舍入到 BF16。SwiGLU-OAI 激活 `a` 为一条 FP32 链，`h = B(a)`。每个 rank 用该专家的静态尺度 `gs`（`down_input_global[e]`）按 `ia_moe_q8_stack` 的配方量化自己的 320 个 `h` 值；本 rank 的 down 投影 FP32 部分和只乘一次 `alpha2 = RN(RN(1 / gs) x g2)`（`g2 = RN(1 / down_global[e])`），16 个 rank 的部分和以 FP32 求和并按专家舍入一次到 BF16，路由结果 `B(w_0 y_0 + w_1 y_1 + w_2 y_2 + w_3 y_3)` 按选择顺序以 FP32 累加；`hidden_states` 与 `output` 的形成方式同 `moe_mxfp8_q1`。三个投影的 FP32 累加顺序不作规定；`tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py` 以精确求和实现这些运算。

约束：
- kernel 是每个 SM 一个 CTA 的常驻 kernel，在发射内等待其他 rank，因此同一组 GPU 上不能同时运行其他 kernel。
- 同一进程可同时保持本 wrapper 与其他 `high_tps` wrapper 处于已 plan 状态，各自拥有独立的通信内存。

## 支持范围

- 已在 16 x GB300（SM103、TP16、4 节点 x 4 GPU、IMEX fabric）上验证。覆盖：
  - 历史长度 P 从 0 到 262200；
  - 两种 lookahead 来源；
  - 逐层 lookahead 组合；
  - `past` 的设备张量形式；
  - CUDA Graph 重放。
- 只编译 `sm_103a`，没有 SM100 / B200 实现。
- world size 固定为 16；只支持单 token。

## 使用示例

```python
from inference.high_tps.msa_v2.tp16.ia_moe_q1_stack import IaMoeStackDecodeQ1Tp16Wrapper

stack = IaMoeStackDecodeQ1Tp16Wrapper()
stack.plan(rank=rank, world_size=16, device=device, cache_capacity=cap, layers=layer_args,
           first_layer=0, lookahead_distance=2, lookahead_source="ffn")
ring = [torch.zeros(1, 7168, dtype=torch.bfloat16, device=device) for _ in range(3)]
out = stack.run(x, residual, past=past, positions=positions, rope=rope, ring=ring, caches=caches,
                idx_force_begin=1, idx_force_end=9, hidden_states=hidden_states, residual_out=residual_out,
                output=output, route_ids=route_ids, attn_out=attn_out)
stack.close()
```

## 测试

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q1_stack_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```

对 MXFP8 路由专家层，测试在每个 rank 上把一次栈调用与 `indexer_attention_q1`、`moe_mxfp8_q1` 的逐层组合比较。要求每个输出、每个环槽位和每层缓存在 eager 执行与 CUDA Graph 重放下都逐字节一致。

带 NVFP4 路由专家的层：每个用例规划一个最后一层带 NVFP4 路由专家的栈（单个 NVFP4 层；NVFP4 层与 MXFP8 层在一次调用中混合并带 lookahead 环；所服务模型在 lookahead 来源 `ffn` 下的链，即稠密 FFN 形态层后接 NVFP4 层、环承载 MoE 的 `residual_out`；以及同一已规划栈在不同输入与历史上的连续两次调用），并在该层自己的输入上把该层的 MoE 半层与 torch 参考 `tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py` 比较，eager 执行与 CUDA Graph 重放都检查：`residual_out` 与 `route_ids` 精确一致，`hidden_states` / `output` 的偏差在 FP32 累加顺序能改变的舍入决定之内，所有 rank 持有相同的输出，graph 重放与 eager 调用逐字节一致：

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_ia_moe_q1_stack_nvfp4_tp16.py --high-tps-perf -q -s -p no:cacheprovider
```
