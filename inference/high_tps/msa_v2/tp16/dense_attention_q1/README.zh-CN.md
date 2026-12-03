# 单 token TP16 稠密注意力解码层（`inference.high_tps.msa_v2.tp16.dense_attention_q1`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp16.dense_attention_q1` 是 `inference.high_tps.msa_v2.tp16.dense_attention_q8` 的单 token 形态：以每 rank 每解码步一次 kernel launch 完成 M4 稠密层（没有 indexer 与块选择的层）的注意力半层，服务朴素（非投机）的解码行（每步一个 token）。权重契约与数值口径与 8 token 版本完全相同。每个 rank 运行同一个 152 CTA 的 persistent kernel，负责自己的 8 个 query head（128 个 head 中的 `8 * rank .. 8 * rank + 7`）以及该层唯一的 K / V head（其投影权重与 E4M3 cache 在每个 rank 上都有完整副本）：这一行输入的 RMSNorm 与 MXFP8 量化、MXFP8 Q / K / V 投影、Q / K 的 RMSNorm 与 RoPE、K 与 V cache 追加、对完整历史的稠密因果注意力、MXFP8 输出投影，以及 kernel 内部完成的 TP16 reduce-scatter / all-gather。每次调用处理一个 token：输入 `x`、`residual` 为 BF16 [1, 7168]，`positions` 为 int64 [1]，每次调用只向各 cache 追加一行 `past`，每个 rank 写出完整的 `attn_out` 与 `residual_out`（BF16 [1, 7168]），并可选写出 MXFP8 归一化输入 `xq` / `xq_scales`。

`attn_out` 在所有 rank 上逐位一致；`residual_out` 逐位确定。注意力主体按 `past` 选择两种形态（`past <= 37887` 与 `past >= 37888`），两者数值口径相同。

## 安装与依赖

与 `inference.high_tps.msa_v2.tp16.dense_attention_q8` 相同：

- PyTorch（含 CUDA、NCCL 后端），并已初始化默认 `torch.distributed` 进程组（world size 16）。
- CUDA Toolkit >= 13.4（默认 cu13），JIT 编译目标 `sm_103a`。
- 同一 NVLink fabric（IMEX）域内的 16 张 SM103（GB300）GPU，每张至少 152 个 SM；四个节点上的 `nvidia-imex` 守护进程健康且节点列表一致。
- 无需单独安装步骤：仓库可从根目录导入即可。首次 `plan()` 时 JIT 编译扩展（与其他 `high_tps` 模块分开编译、分开缓存），缓存目录为 `TORCH_EXTENSIONS_DIR` 或 `~/.cache/torch_extensions/minimax_msa/`。

## 公开接口

```python
from inference.high_tps.msa_v2.tp16.dense_attention_q1 import DenseAttentionDecodeQ1Outputs, DenseAttentionDecodeQ1Tp16Wrapper

class DenseAttentionDecodeQ1Tp16Wrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str,
             cache_capacity: int, input_gamma: torch.Tensor,
             q_gamma: torch.Tensor, k_gamma: torch.Tensor,
             wq: torch.Tensor, wq_scales: torch.Tensor,
             wk: torch.Tensor, wk_scales: torch.Tensor,
             wv: torch.Tensor, wv_scales: torch.Tensor,
             wo: torch.Tensor, wo_scales: torch.Tensor) -> None
    def run(self, x: torch.Tensor, residual: torch.Tensor, *,
            past: int | torch.Tensor, past_max: int | None = None,
            positions: torch.Tensor, rope: torch.Tensor,
            k_cache: torch.Tensor, v_cache: torch.Tensor,
            attn_out: torch.Tensor | None = None, residual_out: torch.Tensor | None = None,
            xq: torch.Tensor | None = None, xq_scales: torch.Tensor | None = None,
            ) -> DenseAttentionDecodeQ1Outputs
    def close(self) -> None
    device: torch.device      # 属性
    heads: int                # 属性：每个 rank 负责的 query head 数（8）
    cache_capacity: int       # 属性
    retained_bytes: int       # 属性：每 rank 保留的权重页 + 小向量（约 34 MB）
    arena_bytes: int          # 属性：跨 rank 通信内存（16 MiB）

class DenseAttentionDecodeQ1Outputs(NamedTuple):
    attn_out: torch.Tensor
    residual_out: torch.Tensor
    xq: torch.Tensor | None
    xq_scales: torch.Tensor | None
```

- `plan()` 为集合操作（默认 `torch.distributed` 进程组的 16 个 rank 一起调用）：校验并打包本 rank 的权重，分配并交换跨 rank 通信内存，然后同步 GPU；之后调用方可以释放原始权重张量。每个 rank 传入同样的关键字张量（K / V head 是复制的），它们与 8 token 模块 `plan()` 的张量完全相同。`plan()` 必须在 CUDA Graph 捕获之外运行；权重或 `cache_capacity` 变化后先 `close()` 再重新 `plan()`。同一进程可以同时保持本 wrapper 与其他 `high_tps` wrapper 的 plan 状态（各自拥有自己的通信内存）。
- `run()` 在当前 stream 上恰好发起一次 kernel launch，不做 host-device 同步；传入 `attn_out` 与 `residual_out` 时不分配内存、可被 CUDA Graph 捕获。`None` 输出会被 eager 分配（不可捕获）。`past` 可以是 Python int（按值捕获进 graph，更换数值需要重新捕获）或 int32 `[1]` CUDA 张量（kernel 在 launch 时读取；此时必须给出其上界 `past_max`，用于对 `cache_capacity` 的检查），因此同一张 graph 可在前序 kernel 写入任意 `past` 后直接重放；两种形式下注意力主体（`past <= 37887` / `past >= 37888`，见上）都按本次调用实际的 `past` 选择。`xq` / `xq_scales` 为可选输出，必须同时传入。
- `close()` 为集合操作，幂等。

## 数据契约

`plan()` 输入（均为 CUDA、连续、位于 `device`；每个 rank 形状相同）：

| 张量 | dtype | shape | 布局 |
| --- | --- | --- | --- |
| `input_gamma` | BF16 | [7168] | 输入 RMSNorm gamma（按 `1 + gamma` 使用） |
| `q_gamma`、`k_gamma` | BF16 | [256] | Q / K RMSNorm gamma（所有 head 共用） |
| `wq`、`wq_scales` | uint8 | [2048, 7168]、[2048, 224] | 本 rank 8 个 Q head 的 E4M3 权重 + UE8M0 group32 尺度，head 主序（行 `[256 h, 256 h + 256)` = head `8 * rank + h`） |
| `wk`、`wk_scales` | uint8 | [256, 7168]、[256, 224] | 唯一 K / V head 的 K 投影（每个 rank 相同） |
| `wv`、`wv_scales` | uint8 | [256, 7168]、[256, 224] | 唯一 K / V head 的 V 投影（每个 rank 相同） |
| `wo`、`wo_scales` | uint8 | [7168, 2048]、[7168, 64] | 输出投影中本 rank 8 个 head x 256 个 value 维的列，head 主序 |

`run()` 输入 / 输出：

| 张量 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `x`、`residual` | BF16 | [1, 7168] | 只读（每个 rank 相同） |
| `past` | int 或 int32 张量 | 标量或 [1] | 已缓存 token 数 P，`0 <= past`，`past + 1 <= cache_capacity`；int：按值捕获进 graph；int32 `[1]` CUDA 张量：launch 时读取，`0 <= *past <= past_max` |
| `past_max` | int | 标量 | 张量形式的 `past` 必需：其上界，`past_max + 1 <= cache_capacity`；int 形式时为 `None` |
| `positions` | int64 | [1] | 该 token 的 RoPE 表行号，取值 `[0, rope.shape[0])` |
| `rope` | FP32 | [rows, 64] | 每行 `[cos(32) \| sin(32)]` |
| `k_cache` | uint8 | [cache_capacity, 1, 256] | 本 rank 副本的 E4M3 K cache；第 `past` 行被原地写入 |
| `v_cache` | uint8 | [cache_capacity, 1, 256] | 本 rank 副本的 E4M3 V cache；第 `past` 行被原地写入 |
| `attn_out` | BF16 | [1, 7168] | 输出，所有 rank 逐位一致 |
| `residual_out` | BF16 | [1, 7168] | 输出，`= B(RN(FP32(x) + FP32(residual)))`，逐位确定 |
| `xq`、`xq_scales` | uint8 | [1, 7168]、[1, 224] | 可选输出：MXFP8 归一化输入的 E4M3 载荷与 UE8M0 尺度 |

该 token 关注两个 cache 的 key `[0, past + 1)`，即完整历史加上它自己的 key。其余 cache 行（历史 `[0, past)` 与未用容量 `(past, cache_capacity)`）保持不变。对于没有残差输入的层（第一层），传入 `x` = embedding 行与全零 `residual`，此时 `residual_out` 逐位等于 `x`。

数值口径（`B` = 舍入到 BF16，`RN` = FP32 舍入，`E4M3` = 饱和 E4M3 编码）：`z = RN(FP32(x) + FP32(residual))`，`residual_out = B(z)`；`z` 的 RMSNorm 统计量遵循 torch 的归约顺序，归一化行量化为 MXFP8（`xq`，group-32 UE8M0 尺度，零组尺度字节为 0）。Q / K / V 投影在完整 hidden 维上以 FP32 累加、舍入到 BF16 一次；Q 与 K 做逐 head Gemma RMSNorm（`eps = 1e-6`）与 `[0, 64)` 维的 neox RoPE，V 两者皆无；`Q8 = E4M3(Q)`、`K8 = E4M3(K)`、`V8 = E4M3(V)`（单位尺度），K8 与 V8 在注意力之前追加进 cache。注意力：`S = Q8 . K8` 为 FP32，softmax 在 log2 域使用常数 `RN(log2(e) / 16)`（head 维 256），概率相对于已见 key 的运行最大值编码一次为 `P8 = E4M3(p)`（不重偏置），分母由未舍入的概率以 FP32 累加，`O = P8 . V8` 为 FP32；历史被切成 148 个 key 区间，其 FP32 部分结果（输出、最大值、分母）以 FP32 合并，注意力输出在 MXFP8 量化之前舍入到 BF16 一次。输出投影在完整的 rank 本地收缩维（2048）上以 FP32 累加、每 rank 舍入到 BF16 一次；`attn_out = B(16 个 rank 部分和的 FP32 之和)`，在拥有该列的 rank 上按 rank 升序求和并以字节分发，因此所有 rank 一致。近似 `2^x`（`ex2.approx`）只用于 softmax；其余除法、平方根与倒数均为 IEEE 舍入，没有任何值被冲零。

固定几何：Q = 1、H = 7168、D = 256、V = 256、每 rank 8 个 head、1 个 K / V head、64 个 RoPE 维、world = 16。

## 支持范围

- 已验证：16 x GB300（SM103，TP16，4 节点 x 4 GPU，IMEX fabric），历史长度 P 从 0 到 196608。
- 仅编译 `sm_103a`；不提供 SM100 / B200 实现，**B200 未验证**。
- 固定 world size 16 与上述固定几何；仅支持单 token（8 个 token 请使用 `inference.high_tps.msa_v2.tp16.dense_attention_q8`）。

## 调用示例

```python
import torch
import torch.distributed as dist
from inference.high_tps.msa_v2.tp16.dense_attention_q1 import DenseAttentionDecodeQ1Tp16Wrapper

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank % torch.cuda.device_count())

dense_attention = DenseAttentionDecodeQ1Tp16Wrapper()
dense_attention.plan(rank=rank, world_size=16, device=device, cache_capacity=cap, input_gamma=g,
        q_gamma=q_gamma, k_gamma=k_gamma, wq=wq, wq_scales=wq_scales,
        wk=wk, wk_scales=wk_scales, wv=wv, wv_scales=wv_scales, wo=wo, wo_scales=wo_scales)

attn_out = torch.empty(1, 7168, dtype=torch.bfloat16, device=device)
attn_residual = torch.empty_like(attn_out)

# 可被 CUDA Graph 捕获：输出预分配，run() 不分配、不同步；past 为 int（按值捕获）或 int32 [1] 设备张量（加 past_max）
out = dense_attention.run(x, residual, past=past, positions=positions, rope=rope,
             k_cache=k_cache, v_cache=v_cache,
             attn_out=attn_out, residual_out=attn_residual)
dense_attention.close()
```

## 性能测试

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2/test_dense_attention_q1_tp16_perf.py --high-tps-perf -q -s -p no:cacheprovider
```
