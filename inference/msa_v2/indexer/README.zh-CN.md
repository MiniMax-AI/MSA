# MSA v2 Inference Indexer

[English](README.md)

该目录提供 SM100/SM103 的 MSA v2 inference indexer：paged cache 上的 batch indexer
`BatchIndexerWithPagedKVCacheWrapper`（两种 KV 格式），以及 batch-size-1 的 Q8KV4 runner：

- `q8kv4`：E4M3 query 与 compact NVFP4 key centers/E4M3 scale；另提供 bs=1 的
  `InferenceIndexerRunner`。
- [`q4kv4`](q4kv4/README.zh-CN.md)：batch indexer 的 Q4KV4 kernel；BF16 query 在 `run()`
  内量化为 NVFP4，key centers 为 NVFP4。

Q8KV4 runner 与 batch indexer 各自持有 workspace，进程级缓存只保存编译产物。
launch 调度按设备容量确定，因此各编译 key 均包含设备容量，容量不同的设备分别编译。
msa_v2 的全部 indexer 要求 `nvidia-cutlass-dsl[cu13]>=4.8.1`，在 SM103 上完成验证；
Q4KV4 batch 路径也可在 SM100 上运行。

首次使用某个设备时会查询设备占用；Q4KV4 每次非原地刷新的 `plan()` 向驱动读取当前 stream 所在分区
（green context 的分区或整卡）的 SM 数，不编译任何 kernel。`plan()` 与 runner 的构造必须在 CUDA Graph
capture 之外执行。

## Paged cache 上的 batch indexer

`inference.msa_v2.indexer.BatchIndexerWithPagedKVCacheWrapper` 接收 16 个 index query head，每个 head 有 128 个通道，
共享紧凑分页 NVFP4 索引缓存中的 1 个 index key head。每个请求的 query 行数任意（含 0），
decode、verify 与 prefill chunk 可混在同一 batch，KV 长度最长 1M token。
默认 `kv_format="q8kv4"` 输入 E4M3 index Q；`kv_format="q4kv4"` 输入 BF16 index Q，
支持同样的 query 长度。Q4KV4 的行窗口把每请求不超过 16 个 query 的请求（decode、verify）
与更长的请求（extend、prefill）分开，因此窗口除了按 score 预算切分，也会在这类边界处结束。

- 构造：`BatchIndexerWithPagedKVCacheWrapper(*, kv_format="q8kv4", scale_order="split", use_fp16_score=False,
  init_blocks=1, local_blocks=9, q4_options=None, workspace=None)`。有 `V` 个可见 block 的行总会选中最前
  `init_blocks` 个和最后 `local_blocks` 个 block（即 sglang 的 forced block；默认值取 M4 checkpoint 的
  `sparse_init_block` / `sparse_local_block`），其余名额按分数选。`local_blocks >= 1`
  （覆盖该行自己的 block），forced block 合计最多 128 个。`workspace` 可在同一 stream 串行执行的多个
  wrapper（如不同桶位的 CUDA Graph）之间共享 score 面与 Stage A 缓冲区。
- `plan(cu_seqlens_q, seq_lens, page_table, *, max_kv_len=None, sm_scale=None,
  max_score_bytes=None)` 在 CUDA Graph capture 外调用。`cu_seqlens_q` 是 host 上的
  `[B + 1]` 行偏移（唯一在 host 读取的 metadata），`seq_lens` 是 device 上 `[B]` int32
  的每请求 KV 长度（含当前 query），`page_table` 是 device 上 `[B, max_pages]` int32
  的 128-token page 映射。`max_kv_len`（默认 page table 容量，最多 1M）决定 score 面大小；
  `max_score_bytes`（默认 1 GiB）限制同时驻留的 score 面，更大的 step 按连续的行窗口分批选择。
  以相同的 `cu_seqlens_q`、page table shape、`max_kv_len`、`sm_scale` 和 `max_score_bytes`
  重新 plan 时原地刷新，`seq_lens` 与 page table 变化后已 capture 的 Graph 仍然有效。
  plan（含 `plan_ragged`）会改写上一个 plan 的 run 正在读取的 device 表和 workspace：
  须在这些 run 所在的 stream 上调用，或在它们完成后调用。
- `plan_ragged(batch_size, max_rows, max_q_len, page_table, *, max_kv_len=None,
  sm_scale=None, max_score_bytes=None)` 与 `refresh_ragged(cu_seqlens_q=None, seq_lens=None,
  page_table=None, *, q_lens=None, prefix_lens=None, num_reqs=None)`（以及静态布局的
  `refresh(seq_lens, page_table=None)`）：固定容量的动态 ragged 计划，每请求 query 数（`0 <= q_b <= max_q_len`）
  与有效总行数（`cu_seqlens_q[B] <= max_rows`）均由 device 侧更新且无 host 同步，`refresh` 与
  `refresh_ragged` 均支持 CUDA Graph capture，`wrapper.topk_length` 在 `plan` / `refresh` /
  `refresh_ragged` 后立即可用；`cu_seqlens_q[B]` 之后的填充行输出 `-1` 与 `topk_length = 0`。
- `run(q, k_cache, k_scale)` 每层调用：contiguous 16 字节对齐的 index Q `[total_q, 16, 128]`
  （执行路径完成 eager 预热后，`q` 在每次调用或 CUDA Graph 私有池 capture 中均可使用任意地址；
  capture 中也支持 layout 兼容的新 KV buffer），
  Q8KV4 使用 E4M3，Q4KV4 使用 BF16；packed center
  `k_cache` `[pages, 32, 64]` uint8，以及 split 顺序的 E4M3 scale `[pages, 2, 32, 4]` uint8
  （构造时传 `scale_order="natural"` 则为 `[pages, 32, 8]`），page stride 可为任意 16 字节倍数。
  返回 plan 持有的 `topk_indices` `[1, total_q, 128]`（每行 block 升序，local block 在最后，
  `-1` 填充）与 `topk_length` `[1, total_q]` = `min(可见 block 数, 128)`，下一次 `run` 会覆盖。
  `run` 不做 host 同步或分配。
- `validate_metadata(k_cache=None)` 检查 `seq_lens` 与 page 覆盖（一次 host 同步，capture 外）。
  设置 `MSA_V2_DEBUG_VALIDATE=1`（import 时读取一次，默认关闭）后，`plan`、`refresh` 与
  `refresh_ragged` 在 CUDA Graph capture 之外会执行同样的检查。

Q4KV4 按 sglang Q4K4 的配方量化 BF16 Q：每个 head 每 16 个 channel
使用一个 E4M3 scale，global scale 为 1。量化包含在每次 `run()` 内。
乘积使用 FP32 累加，选择遵循与 Q8KV4 相同的 forced block 和 score 存储规则，不含 LSE。
结果在 score 容差内与独立 Q4 oracle 比较；分数相同或在该容差内近似相同的位置，
不要求与 sglang 的选择集合逐位一致。

```python
from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper

indexer = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")
indexer.plan(cu_seqlens_q, seq_lens, page_table, max_kv_len=max_kv_len)
topk_indices, topk_length = indexer.run(q_bf16, k_cache, k_scale)
```

## 用法

```python
import torch

from inference.msa_v2.indexer.q8kv4 import InferenceIndexerRunner

runner = InferenceIndexerRunner(
    q_len=8,
    kv_len=current_kv_len,
    device=q.device,
    q_capacity=16,
    kv_capacity=max_request_kv_len,
)

topk_idx, topk_length = runner.run(q, k_packed, k_scale)
torch.cuda.synchronize(q.device)
runner.close()  # 所有 launch / Graph 完成之后
```

Compact Q8KV4 的 `run()` 参数为 `(q, k_packed, k_scale)`，可选 `sm_scale`。
每 16 个原始 token 对应四个 key center；每个 logical 128-token page
实际保存 32 行，packed key shape 为 `[pages, 1, 32, 64]`，scale 为
`[pages, 1, 32, 8]`。长度和 TopK ID 仍以原始 token 为单位。Key 必须按 logical
page 顺序连续存放；该单请求接口不接收 page table。

Compact Q8KV4 runner 使用 Zero LSE，不接收 `alpha`、`beta`。每个
block score 为缩放后的 query-center 乘积在其四个 center 和十六个 query head 上的
最大值。block 的首个原始 token 可见时该 block 可见，此时其四个 center 全部参与。
完整 score 和 staging buffer 是实现细节，不是额外公开输出。

该 Runner 以 FP32 计算分数，接受 keyword-only 参数
`use_fp16_score=False`；设为 `True` 时将每个最终 block score 一次舍入为 FP16，
并按存储值选块，同分时仍优先较小 block ID。

## Q8KV4 生命周期

- `q_capacity` / `kv_capacity` 固定 backing storage；容量内 `plan()` 不重新分配。
  对相同有效 shape 重复 planning 是 no-op，capture 内也允许；校验失败时 Runner 变为
  unplanned，须成功重新 plan 后才能 `run()`。改变 shape 前须等待此前工作完成。
- CUDA Graph capture 前，须在 capture stream 上用同一组 tensor 调用一次 `run()`；
  construction/`plan()` 与首次 `run()` 必须在同一 stream 排序或由调用方显式建立依赖。
  之后 tensor 的 storage 和 layout 必须保持不变；改变 shape 后须重新 warm up 和 capture。
- 每个并发 request、stream 或 Graph 使用独立 Runner。Runner 应存活到相关工作和
  Graph 结束，`close()` 本身不执行设备同步。
- `run()` 返回 Runner workspace 的 view，后续调用可能覆盖其内容。

Q8KV4 runner 的约束为 `Hq=16`、`Hkv=1`、head dimension 128、block size 16、TopK 128；`q_len`
为正且不超过 `kv_len`，`kv_len` 上限为 524288。可见 block 少于 128 的 query 行返回全部可见
block（`topk_length` 小于 128，其余为 -1）。

## 验证

紧凑索引缓存的数据契约由[测试说明](../../../tests/inference/msa_v2/indexer/README.zh-CN.md#紧凑索引缓存正确性)
中的公开调用测试校验。

## 升级与预热

本次预处理模块重组会使现有 MSA v2 AOT 缓存失效。升级后，在 CUDA Graph capture
或接入服务流量前，对需要的执行路径完成 eager 预热；首次运行可能触发 kernel 编译。

共享请求 metadata 准备接口见 [MSA v2 请求 metadata](../metadata/README.zh-CN.md)。
