# 单 token TP16 Indexer + Attention 解码层（`inference.high_tps.msa_v2.tp16.indexer_attention_q1`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.indexer_attention_q1` 是 `inference.high_tps.msa_v2.tp16.indexer_attention` 的单 token 形态：以每 rank 每步一次 `run()` 调用完成 M4 一层的稀疏注意力半层，供 MTP / NextN 草稿步（EAGLE 投机解码在 batch 1 下每步一个草稿 token）使用。rank 角色、权重契约与数值口径与 8 token 版本完全相同（rank 0：indexer，16 个 index head，NVFP4 索引 KV cache，精确 top-128 块选择并把块 id 直接推送给其余 rank；rank 1..15：Q / K 投影与 RoPE、E4M3 K cache 追加、按所选块的稀疏 attention、MXFP8 o_proj，kernel 内部完成 TP16 reduce-scatter / all-gather），只是每次调用处理一个 token：输入 `x`、`residual` 为 BF16 [1, 7168]，`positions` 为 int64 [1]，每次调用只向各 cache 追加一行 `past`，输出 `attn_out`、`residual_out`（BF16 [1, 7168]）并可选写出 MXFP8 归一化输入 `xq` / `xq_scales`。

`attn_out` 在所有 rank 上逐位一致；`residual_out` 逐位确定。块选择是精确的：任何历史长度下都与逐元素排序的 top-128 一致（强制窗口除外，见数据契约）。

## 安装与依赖

与 `inference.high_tps.msa_v2.tp16.indexer_attention` 相同：

- PyTorch（含 CUDA、NCCL 后端），并已初始化默认 `torch.distributed` 进程组（world size 16）。
- CUDA Toolkit >= 13.4（默认 cu13），JIT 编译目标 `sm_103a`。
- 同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 152 个 SM；各节点 `nvidia-imex` 守护进程健康且节点列表一致。
- 无需单独安装步骤：仓库可从根目录导入即可。首次 `plan()` 时 JIT 编译扩展（与 `indexer_attention` 模块分开编译、分开缓存），缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

```python
from inference.high_tps.msa_v2.tp16.indexer_attention_q1 import (
    IndexerAttentionDraftDecodeOutputs, IndexerAttentionDraftDecodeTp16Wrapper, heads_of_rank)

def heads_of_rank(rank: int) -> int      # rank 0 -> 16（index head）；rank 1..8 -> 9；rank 9..15 -> 8

class IndexerAttentionDraftDecodeTp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             cache_capacity: int, input_gamma: torch.Tensor,
             # rank 1..15（attention）
             q_gamma: torch.Tensor | None = None, k_gamma: torch.Tensor | None = None,
             wq: torch.Tensor | None = None, wq_scales: torch.Tensor | None = None,
             wk: torch.Tensor | None = None, wk_scales: torch.Tensor | None = None,
             wo: torch.Tensor | None = None, wo_scales: torch.Tensor | None = None,
             # rank 0（indexer）
             idx_wq: torch.Tensor | None = None, idx_wq_scales: torch.Tensor | None = None,
             idx_wk: torch.Tensor | None = None, idx_wk_scales: torch.Tensor | None = None,
             idx_q_gamma: torch.Tensor | None = None, idx_k_gamma: torch.Tensor | None = None,
             idx_compress_query: torch.Tensor | None = None, idx_lookahead: int = 0) -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *,
            past: int | torch.Tensor, past_max: int | None = None,
            positions: torch.Tensor, rope: torch.Tensor,
            cache: torch.Tensor | None = None,
            idx_cache: torch.Tensor | None = None, idx_cache_scales: torch.Tensor | None = None,
            idx_tail: torch.Tensor | None = None, x_idx: torch.Tensor | None = None,
            idx_force_begin: int, idx_force_end: int,
            attn_out: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            xq: torch.Tensor | None = None, xq_scales: torch.Tensor | None = None,
            xq_idx: torch.Tensor | None = None, xq_idx_scales: torch.Tensor | None = None,
            ) -> IndexerAttentionDraftDecodeOutputs
    def close(self) -> None
    device: torch.device      # 属性
    heads: int                # 属性：本 rank 的 head 数（rank 0 为 16）
    cache_capacity: int       # 属性
    retained_bytes: int       # 属性：每 rank 保留的权重页 + 小向量
    arena_bytes: int          # 属性：跨 rank 通信内存（10 MiB；rank 0 在 cache_capacity > 262144 时增大）

class IndexerAttentionDraftDecodeOutputs(NamedTuple):
    attn_out: torch.Tensor
    residual_out: torch.Tensor
    xq: torch.Tensor | None
    xq_scales: torch.Tensor | None
    xq_idx: torch.Tensor
    xq_idx_scales: torch.Tensor
```

- `plan()` 为集合操作（默认 `torch.distributed` 组的 16 个 rank 同时调用）：按 rank 角色校验并打包权重、分配并交换跨 rank 通信内存，随后同步 GPU；调用后原始权重张量可释放。角色由 `rank` 决定（0 = indexer），另一角色的关键字参数必须为 `None`。`plan()` 必须在 CUDA Graph 捕获之外调用；权重或 `cache_capacity` 变化必须先 `close()` 再重新 `plan()`。同一进程可以同时 `plan()` 一个 `indexer_attention` 与一个 `indexer_attention_q1` wrapper（各自独立的通信内存）。
- `run()` 在当前 stream 上发起一步所需的 kernel launch，不做 host-device 同步（rank 0：persistent indexer kernel 及其依赖的输出交换 kernel；rank 1..15：一个 persistent attention kernel，自行完成操作数传输与输出交换的接收）；`attn_out`、`residual_out` 传入时不分配内存，可被 CUDA Graph 捕获。输出为 `None` 时按需分配（不可捕获）。`past` 可以是 Python int（按值捕获进 Graph，更换数值需要重新捕获）或 int32 `[1]` CUDA 张量（kernel 在 launch 时读取；此时必须给出其上界 `past_max`，用于主机检查和 indexer 镜像选择；所选镜像随后服务于所有设备值 `past <= past_max`，包括长上下文 plan 下的短历史），因此同一张 Graph 可在前序 kernel 写入任意 `past` 后直接重放。`xq` / `xq_scales` 为可选输出，必须同时传入或同时省略。
- `close()` 为集合操作，幂等。

## 数据契约

`plan()` 输入与 `inference.high_tps.msa_v2.tp16.indexer_attention` 完全相同（全部 CUDA、连续、位于 `device`；`heads = heads_of_rank(rank)`）：

| 张量 | rank | dtype | shape | 布局 |
| --- | --- | --- | --- | --- |
| `input_gamma` | 全部 | BF16 | [7168] | 输入 RMSNorm 的 gamma（应用 `1 + gamma`） |
| `q_gamma`, `k_gamma` | 1..15 | BF16 | [256] | Q / K RMSNorm 的 gamma |
| `wq`, `wq_scales` | 1..15 | uint8 | [heads*256, 7168], [heads*256, 224] | E4M3 权重 + UE8M0 group32 尺度 |
| `wk`, `wk_scales` | 1..15 | uint8 | [256, 7168], [256, 224] | 同上 |
| `wo`, `wo_scales` | 1..15 | uint8 | [7168, heads*192], [7168, heads*6] | 同上 |
| `idx_wq`, `idx_wq_scales` | 0 | uint8 | [2048, 7168], [2048, 224] | 索引 Q 投影 |
| `idx_wk`, `idx_wk_scales` | 0 | uint8 | [128, 7168], [128, 224] | 索引 K 投影 |
| `idx_q_gamma`, `idx_k_gamma` | 0 | BF16 | [128] | 索引 Q / K RMSNorm 的 gamma |
| `idx_compress_query` | 0 | BF16 | [128] | 压缩 query（plan-owned） |
| `idx_lookahead` | 全部 | int | 标量 | 0 = shared input; 1 = separate `x_idx` |

`run()` 输入 / 输出：

| 张量 | rank | dtype | shape | 语义 |
| --- | --- | --- | --- | --- |
| `x`, `residual` | 全部 | BF16 | [1, 7168] | 只读 |
| `past` | 全部 | int 或 int32 张量 | 标量或 [1] | 已缓存 token 数 P，`0 <= past`，`past + 1 <= cache_capacity`；int：按值捕获进 Graph；int32 `[1]` CUDA 张量：launch 时读取，`0 <= *past <= past_max` |
| `past_max` | 全部 | int | 标量 | 张量形式的 `past` 必需：其上界，`past_max + 1 <= cache_capacity`；int 形式时为 `None` |
| `positions` | 全部 | int64 | [1] | 该 token 的 RoPE 表行号，`[0, rope.shape[0])` |
| `rope` | 全部 | FP32 | [rows, 64] | 每行 `[cos(32) \| sin(32)]` |
| `cache` | 1..15 | uint8 | [cache_capacity, 1, 256] | E4M3 K cache，行 `past` 原地写入 |
| `idx_cache` | 0 | uint8 | [ceil(cache_capacity / 16), 4, 64] | 每块四行 NVFP4 centroid |
| `idx_cache_scales` | 0 | uint8 | [ceil(cache_capacity / 16), 4, 8] | UE4M3 group-16 尺度，字节取值在 [0x00, 0x7E] |
| `idx_tail` | 0 | BF16 | [32, 128] | 原地更新的旋转 K 环 |
| `x_idx` | 全部 | BF16 | [1, 7168] | rank 0 在 lookahead 模式下读取 |
| `idx_force_begin`, `idx_force_end` | 全部 | int | 标量 | 强制窗口：begin `>= 0`、end `>= 1`、二者之和 `<= 128` |
| `attn_out` | 全部 | BF16 | [1, 7168] | 输出，所有 rank 逐位一致 |
| `residual_out` | 全部 | BF16 | [1, 7168] | 输出，`= B(RN(FP32(x) + FP32(residual)))`，逐位确定 |
| `xq`, `xq_scales` | 全部 | uint8 | [1, 7168], [1, 224] | 可选输出：MXFP8 归一化输入的 E4M3 载荷与 UE8M0 尺度 |
| `xq_idx` | 全部 | uint8 | [1, 7168] | indexer 辅助输出；attention rank 写零 |
| `xq_idx_scales` | 全部 | uint8 | [1, 224] | indexer 辅助 scales；attention rank 写零 |

草稿步的层输入映射：`x` 为 NextN 层的 `eh_proj` 输出行，`residual` 为全零 BF16 [1, 7168]；此时 `residual_out` 逐位等于 `x`（`transformer_layer(residual=None)` 的语义）。其余 cache 行（包括 `[0, past)` 的历史与 `(past, cache_capacity)` 的未用容量）不被修改。

强制窗口：该 token 可见块数 `C = floor(past / 16) + 1`，强制集合 `F = [0, min(idx_force_begin, C)) ∪ [max(C - idx_force_end, 0), C)`；`C <= 128`（即 `past <= 2047`）时全部块入选，否则精确选出 128 个块（强制块必选，其余按分数），同分取小 id。

数值口径与 `indexer_attention` 模块相同：所有累加为 FP32，仅在层边界处舍入为 BF16；RMSNorm 统计量与 torch 归约顺序一致；索引 Q / K 投影按精确舍入（精确实数点积一次舍入到 FP32，再舍入到 BF16）。每个 head 的旋转后索引 Q 行与 centroid 行一样量化为 NVFP4（每 16 维一个 E4M3 尺度 `E4M3(RN(amax x RN(1 / 6)))`，amax 为该组的最大幅值（对 BF16 行等于 E4M3(RN(amax / 6))），E4M3 饱和于 448；E2M1 码按就近偶数舍入、饱和于 6，尺度为零的组码全为 0；全局尺度 1）；块评分器对解码后的 Q 与 centroid 值做精确乘积并以 FP32 累加（累加顺序不作规定），块分数为 FP16 值 `F16(clamp(RN(m x c), -65504, 65504))`，`c = RN(RN(128^-0.5) x RN(log2 e))`（与生产 FP16 indexer 的分数相同），m 为该块四行 centroid 与 16 个 head 上这些点积的最大值。

固定几何：Q = 1、H = 7168、D = 256、V = 192、RoPE 64 维、块 16 token、TopK 128、world = 16。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric），历史长度 P 覆盖 0 到 196608。
- 仅编译 `sm_103a`；不提供 SM100 / B200 实现，**B200 未验证**。
- 固定 world size 16，固定上表几何；只处理单 token，8 token 请使用 `inference.high_tps.msa_v2.tp16.indexer_attention`。

## 调用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.indexer_attention_q1 import IndexerAttentionDraftDecodeTp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

idx_lookahead = 0
indexer_attention = IndexerAttentionDraftDecodeTp16Wrapper()
if rank == 0:
    indexer_attention.plan(rank=rank, world_size=16, device=device, cache_capacity=cap, input_gamma=g,
            idx_wq=idx_wq, idx_wq_scales=idx_wq_scales, idx_wk=idx_wk, idx_wk_scales=idx_wk_scales,
            idx_q_gamma=idx_q_gamma, idx_k_gamma=idx_k_gamma, idx_compress_query=idx_compress_query, idx_lookahead=idx_lookahead)
else:
    indexer_attention.plan(rank=rank, world_size=16, device=device, cache_capacity=cap, input_gamma=g,
            q_gamma=q_gamma, k_gamma=k_gamma, wq=wq, wq_scales=wq_scales,
            wk=wk, wk_scales=wk_scales, wo=wo, wo_scales=wo_scales)

attn_out = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
attn_residual = torch.empty_like(attn_out)

# 可捕获进 CUDA Graph：输出预分配，run() 不分配、不同步；past 为 int（按值捕获）或 int32 [1] 设备张量（加 past_max）
out = indexer_attention.run(x, residual, past=past, positions=positions, rope=rope,
             cache=cache if rank else None,
             idx_cache=idx_cache if rank == 0 else None,
             idx_cache_scales=idx_cache_scales if rank == 0 else None,
             idx_tail=idx_tail if rank == 0 else None,
             idx_force_begin=1, idx_force_end=9,
             attn_out=attn_out, residual_out=attn_residual)
indexer_attention.close()
```

## 性能测试

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_indexer_attention_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```

## 压缩索引缓存

rank 0 的索引缓存按每个 16-token 块保存四行 NVFP4 centroid：`idx_cache` 为 uint8 `[ceil(cache_capacity / 16), 4, 64]`，`idx_cache_scales` 为 uint8 `[ceil(cache_capacity / 16), 4, 8]`。`plan(idx_compress_query=...)` 接收 BF16 `[128]` 压缩 query，`run(idx_tail=...)` 接收原地更新的 BF16 `[32, 128]` 环形缓存。只有完成整块的调用才更新对应 centroid 行。

`plan(idx_lookahead=0)` 使用共享的注意力输入；`idx_lookahead=1` 时，rank 0 必须向 `run()` 传入与 `x` 同 shape 的 BF16 `x_idx`，作为独立索引器输入。注意力输入保持原契约。`idx_force_end` 至少为 1。返回值增加 `xq_idx` 与 `xq_idx_scales`，注意力 rank 上这两项为零。调用方未提供辅助输出时使用 wrapper 自有的 buffer，由 `close()` 释放；每次调用都会写入全部输出。
