# TP16 草稿步 Head（`inference.high_tps.msa_v2.tp16.head_draft_q1`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.head_draft_q1` 以每 rank 一次 kernel launch 完成 M4 草稿步的 head：一个被选中的行、TP16、BF16 层边界。每个 rank 运行同一个 kernel，负责 200064 行 `lm_head` 中属于自己的连续 12504 行分片：对 `x` 的第 `row_sel - 1` 行做最终 Gemma RMSNorm、该分片的 BF16 logits、分片内的 argmax，以及在 kernel 内部把 16 个 rank 的胜者归并为全局 argmax（值降序，并列时较小 id 胜出）。每个 rank 输出完整的 `token`（int32 [1]）、`hidden_norm`（BF16 [1, 7168]）与 `top_logit`（FP32 [1]）。

三个输出在所有 rank 上逐位一致。

## 安装与依赖

- PyTorch（含 CUDA、NCCL 后端），并已初始化默认 `torch.distributed` 进程组（world size 16）。
- CUDA Toolkit >= 13.4（默认 cu13），JIT 编译目标 `sm_103a`。
- 同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 152 个 SM；四个节点上的 `nvidia-imex` 守护进程健康且节点列表一致。
- 无需单独安装步骤：仓库可从根目录导入即可。首次 `plan()` 时 JIT 编译扩展（与其他 `high_tps` 模块分开编译、分开缓存），缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

```python
from inference.high_tps.msa_v2.tp16.head_draft_q1 import HeadDraftDecodeOutputs, HeadDraftDecodeTp16Wrapper

class HeadDraftDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_gamma: torch.Tensor, lm_head_shard: torch.Tensor) -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, row_sel: torch.Tensor, *,
            token: torch.Tensor | None = None, hidden_norm: torch.Tensor | None = None,
            top_logit: torch.Tensor | None = None) -> HeadDraftDecodeOutputs
    def close(self) -> None
    device: torch.device      # 属性
    rank: int                 # 属性
    retained_bytes: int       # 属性：每 rank 保留的 lm_head 权重页 + norm 权重（约 179 MB）
    arena_bytes: int          # 属性：跨 rank 通信内存（2 MiB）

class HeadDraftDecodeOutputs(NamedTuple):
    token: torch.Tensor
    hidden_norm: torch.Tensor
    top_logit: torch.Tensor
```

- `plan()` 为集合操作（默认 `torch.distributed` 组的 16 个 rank 同时调用）：校验并把本 rank 的 `lm_head` 分片打包为权重页，复制 norm 权重，分配并交换跨 rank 通信内存，并同步 GPU；调用后原始权重张量可释放。`plan()` 必须在 CUDA Graph 捕获之外调用；权重变化必须先 `close()` 再重新 `plan()`。权重页格式为本模块私有（与 `head_verify_q8` 的权重页不可互换；`plan()` 总是从公开分片重新打包）。同一进程可以同时保持本 wrapper 与其他 `high_tps` wrapper 的 plan 状态（各自拥有自己的通信内存）。
- `run()` 在当前 stream 上发起一次 kernel launch，不做 host-device 同步；三个输出全部传入时不分配内存，可被 CUDA Graph 捕获。输出为 `None` 时按需分配（不可捕获）。`row_sel` 在每次调用时于设备上读取，捕获的 graph 回放时使用其当前值。16 个 rank 对同一步一起调用 `run()`（kernel 在 launch 内部等待其对端）。
- **launch 顺序要求。** 同一 wrapper 的相邻 `run()` 调用必须在其 stream 上完全有序：不得以 programmatic dependent launch（`cudaLaunchAttributeProgrammaticStreamSerialization` / `griddepcontrol`）发起，不得让同一 wrapper 的两次调用在不同 stream 上重叠，也不得在捕获的 graph 中为其 kernel 节点之间添加 programmatic 边。kernel 的 rank 级 argmax 字在每次调用结束时复位，依赖于前一次调用在下一次开始前已经完成。普通的 stream 顺序与普通的 CUDA Graph 边（`torch.cuda.graph` 捕获得到的）满足该要求。
- `close()` 为集合操作，幂等。

## 数据契约

`plan()` 输入（全部 CUDA、连续、位于 `device`；rank `r` 传入 `lm_head.weight` 的行 `[12504 r, 12504 r + 12504)`）：

| 张量 | dtype | shape | 布局 |
| --- | --- | --- | --- |
| `norm_gamma` | BF16 | [7168] | 最终 RMSNorm 的 Gemma gamma（应用 `1 + gamma`），每个 rank 相同 |
| `lm_head_shard` | BF16 | [12504, 7168] | 分片第 `j` 行即词表 id `12504 r + j`；200064 个 id 的词表是 64 的倍数，无需填充即可均分为 16 个分片 |

`run()` 输入 / 输出：

| 张量 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `x` | BF16 | [rows, 7168]，rows >= 1 | 只读，草稿步的候选行（草稿层的输出行），每个 rank 相同 |
| `residual` | BF16 | [1, 7168] | 只读，在归一化前加到被选中的行上（草稿步中为全零行） |
| `row_sel` | int32 | [1] | 只读，设备字：被选中的行为 `x[row_sel - 1]`；超出 `[1, rows]` 的值在设备上被钳位 |
| `token` | int32 | [1] | 输出，全局 argmax id，所有 rank 一致 |
| `hidden_norm` | BF16 | [1, 7168] | 输出，归一化后的被选中行，所有 rank 一致 |
| `top_logit` | FP32 | [1] | 输出，`FP32(B(logit[token]))` |

数值（`B` = 舍入到 BF16，`RN` = FP32 舍入）：`z = RN(FP32(x[row_sel - 1]) + FP32(residual))`；RMSNorm 统计量 `mean(z^2)` 以 FP32 按 `torch.mean` 对单行 7168 元素的归约顺序累加，`rs = (mean + 1e-6)^-1/2` 由 `rsqrt.approx` 估计经一次 FP64 牛顿修正后舍入一次到 FP32（与正确舍入值相差不超过一个 FP32 ulp；相对误差低于 2^-23，在该层 2^-20 的预算之内）；`hidden_norm = B(RN(RN(z rs) RN(1 + gamma)))`。每个 logit 以 FP32 累加归一化行与 BF16 权重行的 7168 个乘积（tensor core 的 FP32 累加以固定链进行，加上固定顺序的 FP32 折叠），只舍入一次到 BF16，并在舍入之后比较：argmax 为最大的 BF16 logit，BF16 logit 相等时（带符号零视为相等）取最小 id，该规则在每一级归并上一致应用，因此结果在每个 rank 上由构造保证相同。词表之外的 id 永远不会胜出。没有值被刷为零。

固定几何：Q = 1（每次调用一个被选中的行）、H = 7168、V = 200064（每 rank 12504）、world = 16。词表大小是 kernel 的编译期常量：分片的均衡流式映射由它导出，因此其他词表需要重新导出映射并重新编译（不会静默出错；编译会停止）。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric）。
- 仅编译 `sm_103a`；不提供 SM100 / B200 实现，**B200 未验证**。
- 固定 world size 16 与上述几何；不支持其他词表大小与分片方式。本模块是草稿形态（一个被选中的行，无草稿 token、无接受链）；8 行的验证步 head 为 `inference.high_tps.msa_v2.head_verify_q8`。
- 同一 wrapper 的相邻调用必须在其 stream 上完全有序（见上文的 launch 顺序要求）。

## 调用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.head_draft_q1 import HeadDraftDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

head = HeadDraftDecodeTp16Wrapper()
head.plan(rank=rank, world_size=16, device=device, norm_gamma=norm_gamma, lm_head_shard=lm_head_shard)

token = torch.empty(1, dtype=torch.int32, device=device)
hnorm = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
top = torch.empty(1, dtype=torch.float32, device=device)
residual = torch.zeros(1, 7168, dtype=torch.bfloat16, device=device)
row_sel = torch.ones(1, dtype=torch.int32, device=device)   # 设备字：选择 x 的第 0 行

# 可被 CUDA Graph 捕获：输出全部预分配，run() 既不分配也不同步
result = head.run(x, residual, row_sel, token=token, hidden_norm=hnorm, top_logit=top)
head.close()
```

## 性能测试

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_head_draft_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
# 仅 CPU：plan() 的无损权重页布局
pytest tests/inference/high_tps/msa_v2/test_head_draft_q1_pack.py -q
```
