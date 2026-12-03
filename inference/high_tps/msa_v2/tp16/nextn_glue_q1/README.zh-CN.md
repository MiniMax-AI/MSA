# 单 token TP16 NextN 胶合层（`inference.high_tps.msa_v2.tp16.nextn_glue_q1`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.nextn_glue_q1` 以每 rank 一次 kernel launch 为 M4 的 NextN（MTP）草稿层计算一行的输入：batch size 1 的 EAGLE 投机解码草稿链把上一个草稿 token 与上一草稿层归一化后的 hidden 行送入下一草稿步。1 行、TP16、BF16 层边界。每个 rank 运行同一个 kernel，负责 `eh_proj` 输出行中属于自己的连续 448 行切片：按 token id 收集 embedding 行（位置为 0 时取零）、对 embedding 行与前一 hidden 行各做 Gemma RMSNorm、把拼接后的归一化行 `[enorm(e) | hnorm(prev_hidden)]` 在完整的 K = 14336 上投影到该切片，并在 kernel 内部对 16 个 BF16 切片做 all-gather。每个 rank 输出完整的 `h`（BF16 [1, 7168]）。验证步的 8 行形态是 `inference.high_tps.msa_v2.tp16.nextn_glue_q8`。

`h` 在所有 rank 上逐位一致。

## 安装与依赖

- PyTorch（含 CUDA、NCCL 后端），并已初始化默认 `torch.distributed` 进程组（world size 16）。
- CUDA Toolkit >= 13.4（默认 cu13），JIT 编译目标 `sm_103a`。
- 同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 128 个 SM（kernel 以 32 个同时驻留的 4 CTA cluster 运行；`plan()` 检查设备能否容纳）；四个节点上的 `nvidia-imex` 守护进程健康且节点列表一致。
- 无需单独安装步骤：仓库可从根目录导入即可。首次 `plan()` 时 JIT 编译扩展（与其他 `high_tps` 模块分开编译、分开缓存），缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

```python
from inference.high_tps.msa_v2.tp16.nextn_glue_q1 import NextnGlueDraftDecodeOutputs, NextnGlueDraftDecodeTp16Wrapper

class NextnGlueDraftDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             embed_table: torch.Tensor, enorm_gamma: torch.Tensor, hnorm_gamma: torch.Tensor,
             eh_proj_shard: torch.Tensor) -> None
    def run(self, tokens: torch.Tensor, prev_hidden: torch.Tensor, positions: torch.Tensor, *,
            h: torch.Tensor | None = None) -> NextnGlueDraftDecodeOutputs
    def close(self) -> None
    device: torch.device      # 属性
    rank: int                 # 属性
    vocab_size: int           # 属性：已 plan 的 embedding 表的行数 V
    retained_bytes: int       # 属性：每 rank 保留的 eh_proj 权重页 + 两个 norm 权重（约 12.9 MB）
    arena_bytes: int          # 属性：跨 rank 通信内存（1 MiB，按 fabric 粒度映射：GB300 上为 2 MiB）

class NextnGlueDraftDecodeOutputs(NamedTuple):
    h: torch.Tensor
```

- `plan()` 为集合操作（默认 `torch.distributed` 组的 16 个 rank 同时调用）：校验并把本 rank 的 `eh_proj` 切片打包为权重页，复制两个 norm 权重，分配并交换跨 rank 通信内存，并同步 GPU；调用后 `enorm_gamma`、`hnorm_gamma` 与 `eh_proj_shard` 可释放。`embed_table` 不被复制：每次 `run()` 原地读取它，在 `close()` 之前必须保持已分配且内容不变。`plan()` 必须在 CUDA Graph 捕获之外调用；权重变化必须先 `close()` 再重新 `plan()`。同一进程可以同时保持本 wrapper 与其他 `high_tps` wrapper 的 plan 状态（各自拥有自己的通信内存）。权重页的布局是本模块的内部细节：每次 `plan()` 都从 `eh_proj_shard` 重新生成，`inference.high_tps.msa_v2.tp16.nextn_glue_q8` 或本模块其他版本生成的权重页不能与本 kernel 互换。
- `run()` 在当前 stream 上发起一次 kernel launch，不做 host-device 同步；传入 `h` 时不分配内存，可被 CUDA Graph 捕获（`h=None` 时分配输出，不可捕获）。`tokens`、`prev_hidden` 与 `positions` 在设备上读取，捕获的 graph 回放时使用其当前值。16 个 rank 对同一步一起调用 `run()`（kernel 在 launch 内部等待其对端），并且每个 rank 对同一个已 plan 的 wrapper 发出相同的调用序列。
- `close()` 为集合操作，幂等。

## 数据契约

`plan()` 输入（全部 CUDA、连续、位于 `device`；rank `r` 传入 `eh_proj.weight` 的行 `[448 r, 448 r + 448)`）：

| 张量 | dtype | shape | 布局 |
| --- | --- | --- | --- |
| `embed_table` | BF16 | [V, 7168] | 复制的 embedding 表，任意 V >= 1，每个 rank 相同；原地读取 |
| `enorm_gamma` | BF16 | [7168] | embedding norm 的 Gemma gamma（应用 `1 + gamma`），每个 rank 相同 |
| `hnorm_gamma` | BF16 | [7168] | 前一 hidden norm 的 Gemma gamma（应用 `1 + gamma`），每个 rank 相同 |
| `eh_proj_shard` | BF16 | [448, 14336] | 切片第 `j` 行即 `eh_proj.weight` 的输出行 `448 r + j`；K 轴为 `[embedding norm（7168）| 前一 hidden norm（7168）]` |

`run()` 输入 / 输出：

| 张量 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `tokens` | int32 | [1] | 只读，待收集 embedding 行的 id（上一个草稿 token）；`0 <= id < V`（设备上不检查），每个 rank 相同 |
| `prev_hidden` | BF16 | [1, 7168] | 只读，上一草稿步归一化后的 hidden 行，每个 rank 相同 |
| `positions` | int64 | [1] | 只读；只使用谓词 `positions[0] == 0`（embedding 行在 norm 之前为零） |
| `h` | BF16 | [1, 7168] | 输出，NextN 层输入，所有 rank 一致 |

数值（`B` = 舍入到 BF16，`RN` = FP32 舍入）：`e = embed_table[tokens[0]]`（BF16 字节原样；`positions[0] == 0` 时为零）；每个 norm 对 FP32 行的统计量 `mean(v^2)` 以 FP32 累加（固定结合顺序），`rs = (mean + 1e-6)^-1/2` 在 FP32 中形成、相对精确值误差在 2^-20 之内，归一化行为 `B(RN(RN(v rs) RN(1 + gamma)))`；`h` 的每个元素以 FP32 累加拼接归一化行与 BF16 权重行的 14336 个乘积（tensor core 的 FP32 累加加部分和的 FP32 折叠），只舍入一次到 BF16；all-gather 原样搬运这些字节。没有值被刷为零。norm 统计量的 FP32 结合顺序与逆平方根可能使归一化行的某个元素、进而 `h` 的某个元素，相对同一公式的 FP32 torch 求值跨过一个 BF16 舍入边界。

固定几何：Q = 1、H = 7168、K = 14336（每 rank 448 个输出行）、world = 16；V 任意。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric）上仓库测试在两种表大小下的全部 fixture 情形。
- 仅编译 `sm_103a`；不提供 SM100 / B200 实现，**B200 未验证**。
- 固定 world size 16 与上述几何；不支持其他行数与分片方式。本模块是单行形态（草稿链）；验证步的 8 行形态是 `inference.high_tps.msa_v2.tp16.nextn_glue_q8`。

## 调用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.nextn_glue_q1 import NextnGlueDraftDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

glue = NextnGlueDraftDecodeTp16Wrapper()
glue.plan(rank=rank, world_size=16, device=device, embed_table=embed_table,
          enorm_gamma=enorm_gamma, hnorm_gamma=hnorm_gamma, eh_proj_shard=eh_proj_shard)

h = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)

# 可被 CUDA Graph 捕获：输出已预分配，run() 既不分配也不同步
result = glue.run(draft_token, draft_hidden_norm, draft_position, h=h)
glue.close()
```

## 性能测试

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_nextn_glue_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
