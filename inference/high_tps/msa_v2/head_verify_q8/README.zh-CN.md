# 16 或 8 rank 的验证步 Head（`inference.high_tps.msa_v2.head_verify_q8`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.head_verify_q8` 以每 rank 一小段三次依赖 kernel launch 的链完成 M4 验证步的 head：8 行、BF16 层边界，运行在 16 个 rank（`HeadVerifyDecodeTp16Wrapper`）或单节点的 8 个 rank（`HeadVerifyDecodeTp8Wrapper`）上。每个 rank 运行同一条链，负责 200064 行 `lm_head` 中属于自己的连续分片（16 rank 时 12504 行，8 rank 时 25008 行）：8 行的最终 Gemma RMSNorm、该分片的 BF16 logits、分片内每行的 argmax、在 kernel 内部把各 rank 的胜者归并为全局 argmax（值降序，并列时较小 id 胜出），以及对草稿 token 的贪心接受链。每个 rank 输出完整的 `target_predict`（int32 [8]）、`accept_len`（int32 [1]）、`hidden_norm`（BF16 [8, 7168]）与 `top_logit`（FP32 [8]）。

四个输出在所有 rank 上逐位一致。

## 安装与依赖

- PyTorch（含 CUDA、NCCL 后端），并已初始化默认 `torch.distributed` 进程组（world size 16：`HeadVerifyDecodeTp16Wrapper`；8：`HeadVerifyDecodeTp8Wrapper`）。
- CUDA Toolkit >= 13.4（默认 cu13），JIT 编译目标 `sm_103a`。
- 16 rank：同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 152 个 SM；四个节点上的 `nvidia-imex` 守护进程健康且节点列表一致。跨 rank 内存通过 fabric 映射。
- 8 rank：单节点内以 NVLink 互联的 8 张 SM103（B300）GPU，每张至少 148 个 SM（kernel 以 148 个 CTA 的持久 grid 运行）；跨 rank 内存用 CUDA IPC 映射（无 IMEX fabric）。任一 rank 的设备 SM 不足时，`plan()` 在所有 rank 上一起报错。
- 无需单独安装步骤：仓库可从根目录导入即可。每个类在其首次 `plan()` 时 JIT 编译自己的扩展（与其他 `high_tps` 模块分开编译、分开缓存），缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

```python
from inference.high_tps.msa_v2.head_verify_q8 import (
    HeadVerifyDecodeOutputs, HeadVerifyDecodeTp8Wrapper, HeadVerifyDecodeTp16Wrapper, vocab_shard)

def vocab_shard(world_size: int) -> int   # 每 rank 的 lm_head 行数：12504（world_size 16）或 25008（world_size 8）

class HeadVerifyDecodeTp16Wrapper:   # 16 rank；HeadVerifyDecodeTp8Wrapper：8 rank 上的同一组方法与属性
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             norm_gamma: torch.Tensor, lm_head_shard: torch.Tensor) -> None
    def run(self, hidden: torch.Tensor, residual: torch.Tensor,
            draft_tokens: torch.Tensor, accept_override: torch.Tensor, *,
            target_predict: torch.Tensor | None = None, accept_len: torch.Tensor | None = None,
            hidden_norm: torch.Tensor | None = None, top_logit: torch.Tensor | None = None) -> HeadVerifyDecodeOutputs
    def close(self) -> None
    device: torch.device      # 属性
    rank: int                 # 属性
    world_size: int           # 属性：16（HeadVerifyDecodeTp8Wrapper 为 8）
    retained_bytes: int       # 属性：每 rank 保留的 lm_head 权重页 + norm 权重（约 179 MB；8 rank 时约 359 MB）
    arena_bytes: int          # 属性：跨 rank 通信内存（2 MiB）

class HeadVerifyDecodeOutputs(NamedTuple):
    target_predict: torch.Tensor
    accept_len: torch.Tensor
    hidden_norm: torch.Tensor
    top_logit: torch.Tensor
```

- `plan()` 为集合操作（默认 `torch.distributed` 组的所有 rank 同时调用）：`world_size` 必须等于该类的组大小与进程组大小，`rank` 必须等于进程组中的 rank。它校验并把本 rank 的 `lm_head` 分片打包为权重页，复制 norm 权重，分配并交换跨 rank 通信内存，并同步 GPU；调用后原始权重张量可释放。`plan()` 必须在 CUDA Graph 捕获之外调用；权重变化必须先 `close()` 再重新 `plan()`。同一进程可以同时保持本 wrapper 与其他 `high_tps` wrapper 的 plan 状态（各自拥有自己的通信内存）。
- `run()` 在当前 stream 上发起三次依赖的 kernel launch，不做 host-device 同步（第二、第三次 launch 带 programmatic stream-serialization 属性，因此整条链对 stream 与 CUDA Graph 捕获而言是一个工作单元）；四个输出全部传入时不分配内存，可被 CUDA Graph 捕获。输出为 `None` 时按需分配（不可捕获）。`draft_tokens` 与 `accept_override` 在设备上读取，捕获的 graph 回放时使用其当前值。所有 rank 对同一步一起调用 `run()`（kernel 在链内部等待其对端）。
- `close()` 为集合操作，幂等。`plan()` 之前读取属性会报错。

## 数据契约

`plan()` 输入（全部 CUDA、连续、位于 `device`；记 `S = vocab_shard(world_size)`，rank `r` 传入 `lm_head.weight` 的行 `[S r, S r + S)`）：

| 张量 | dtype | shape | 布局 |
| --- | --- | --- | --- |
| `norm_gamma` | BF16 | [7168] | 最终 RMSNorm 的 Gemma gamma（应用 `1 + gamma`），每个 rank 相同 |
| `lm_head_shard` | BF16 | [S, 7168] | 分片第 `j` 行即词表 id `S r + j`；200064 个 id 的词表是 64 的倍数，无需填充即可均分为 16 个 12504 行或 8 个 25008 行的分片 |

`run()` 输入 / 输出：

| 张量 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `hidden`、`residual` | BF16 | [8, 7168] | 只读（最后一层的 `hidden_states` 与 `residual_out`，每个 rank 相同） |
| `draft_tokens` | int32 | [8] | 只读，`[bonus, d1 .. d7]`；id 位于 `[0, 200064)` |
| `accept_override` | int32 | [1] | 只读，设备字：0 = 贪心比较，`k` 属于 `[1, 8]` = 恰好接受 `k` 个 |
| `target_predict` | int32 | [8] | 输出，每行的全局 argmax id，所有 rank 一致 |
| `accept_len` | int32 | [1] | 输出，`accept_override` 为正时取其值，否则为 `1 + ` 满足 `draft_tokens[j] == target_predict[j - 1]` 的前导 `j`（`1..7`）个数 |
| `hidden_norm` | BF16 | [8, 7168] | 输出，归一化后的行，所有 rank 一致 |
| `top_logit` | FP32 | [8] | 输出，`FP32(B(logit[i, target_predict[i]]))` |

一步发出的 token 为 `target_predict[0 .. accept_len - 1]`。

数值（`B` = 舍入到 BF16，`RN` = FP32 舍入），两种组大小相同：`z = RN(FP32(hidden) + FP32(residual))`；RMSNorm 统计量 `mean(z^2)` 以 FP32 累加（固定结合顺序），`rs = (mean + 1e-6)^-1/2` 在 FP32 中形成、相对精确值误差在 2^-20 之内，`hidden_norm = B(RN(RN(z rs) RN(1 + gamma)))`。每个 logit 以 FP32 累加归一化行与 BF16 权重行的 7168 个乘积（tensor core 的 FP32 累加加 FP32 折叠），只舍入一次到 BF16，并在舍入之后比较：argmax 为最大的 BF16 logit，BF16 logit 相等时（带符号零视为相等）取最小 id，该规则在每一级归并上一致应用，因此结果在每个 rank 上由构造保证相同。词表之外的 id 永远不会胜出。没有值被刷为零。

固定几何：Q = 8、H = 7168、V = 200064；world = 16（每 rank 12504 行）或 8（每 rank 25008 行）。

## 支持范围

- 已验证：`HeadVerifyDecodeTp16Wrapper` 在 16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric）上验证；`HeadVerifyDecodeTp8Wrapper` 在 8 x B300（SM103，148 SM，单节点，CUDA IPC）上验证。
- 仅编译 `sm_103a`；不提供 SM100 / B200 实现，**B200 未验证**。
- world size 16 与 8，每种组大小一个类，几何固定如上；不支持其他行数、词表大小与分片方式。本模块是验证形态（8 行、草稿 token、接受链）；单行的草稿步 head 不在其中。

## 调用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.head_verify_q8 import HeadVerifyDecodeTp8Wrapper, HeadVerifyDecodeTp16Wrapper, vocab_shard

dist.init_process_group("nccl")
rank, world_size = dist.get_rank(), dist.get_world_size()   # 16；单节点 8 x B300 时为 8
device = torch.device("cuda", rank % torch.cuda.device_count())

shard = vocab_shard(world_size)
lm_head_shard = lm_head_weight[shard * rank : shard * (rank + 1)].to(device)
head = HeadVerifyDecodeTp16Wrapper() if world_size == 16 else HeadVerifyDecodeTp8Wrapper()
head.plan(rank=rank, world_size=world_size, device=device, norm_gamma=norm_gamma, lm_head_shard=lm_head_shard)

predict = torch.empty(8, dtype=torch.int32, device=device)
accept = torch.empty(1, dtype=torch.int32, device=device)
hnorm = torch.empty(8, 7168, dtype=torch.bfloat16, device=device)
top = torch.empty(8, dtype=torch.float32, device=device)

# 可被 CUDA Graph 捕获：输出全部预分配，run() 既不分配也不同步
result = head.run(hidden, residual, draft_tokens, accept_override,
                  target_predict=predict, accept_len=accept, hidden_norm=hnorm, top_logit=top)
head.close()
```

## 性能测试

16 rank：

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_head_verify_q8_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```

8 rank，在单节点 8 GPU 上（同样的检查，另加 torch argmax 参考与分片边界处的并列）：

```bash
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2/test_head_verify_q8_tp8_perf.py --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```
