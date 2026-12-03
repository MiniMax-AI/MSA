# 多请求 TP7 层 stack（`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch` 在单节点 8 张 B300 GPU 上计算 M4 MTP verify 步的连续若干层，
每次 `run()` 调用服务 B = 2 .. 64 个请求。每个请求带 8 行，因此一次调用共 N = 8 B 行；行 `[8 b, 8 b + 8)` 属于请求
槽 `b`。

划分方式与单请求 stack [`ia_moe_q8_tp7`](../ia_moe_q8_tp7/README.zh-CN.md) 相同：rank 0 计算每个请求的 16 个 index
head 并持有压缩 index-key 池；rank 1–7 分别持有 19、19、18、18、18、18、18 个 attention head（16 个主 head 加 3 或 2
个尾 head）以及完整的 K 池；八个 rank 共同执行 TP8 MoE。每层的 launch 顺序与 rank 0 的 index 调度（含 lookahead
残差环）与单请求 stack 相同，只有行数与请求元数据不同。

一步的请求元数据位于设备内存（`BatchRequests`）：每个 parity 一张请求表（N、B、每个槽的历史长度 `past` 与常驻请求
id）以及分页池的 block table。kernel 在入口读取它们，因此 capture 好的 CUDA graph 可服务之后所有符合该 plan 的步。

默认（`segmented=True`）plan 加载按请求数分段编译的 kernel 实例（B = 2..4、5..8、9..16、17..32、33..64），每段针对
其范围特化。一次调用在 plan 的权重与缓冲区上 launch 其 B 所在分段的实例，因此每个（分段，parity）capture 一张
graph。`segmented=False` 则对所有 B launch 每个层 kernel 的一个全范围实例
（每个 parity 一张 graph）；它是 validation 的容差参考。

单个请求的步不由本模块服务：在这些 pool 上由 [`ia_moe_q8_tp7_paged`](../ia_moe_q8_tp7_paged/README.zh-CN.md) 服务，
其 plan 引用本 plan 的 MoE 权重页（`moe_pages`）；连续 cache 上由 `ia_moe_q8_tp7` 服务。

## 安装与依赖

- PyTorch（含 CUDA 与 NCCL backend），以及已初始化、world size 为 8 的默认 `torch.distributed` 进程组。
- CUDA Toolkit：在 13.4 上验证；JIT 构建目标为 `sm_103a`。
- 单节点内由 NVLink 互连的 8 张 SM103（B300）GPU（对端内存经 CUDA IPC 映射），每张至少 148 个 SM。
  持久 kernel 运行期间需要独占参与的 GPU。
- 无需单独安装：第一次 `plan()` 时 JIT 编译本模块的扩展，缓存于 `$TORCH_EXTENSIONS_DIR/minimax_msa/`（默认
  `~/.cache/torch_extensions/minimax_msa/`）。分段 plan 构建 plan 扩展 `ia_moe_q8_tp7_batch` 与五个分段 kernel 扩展
  `ia_moe_q8_tp7_batch_b2_4` .. `ia_moe_q8_tp7_batch_b33_64`；`segmented=False` 构建 plan 扩展与全范围 kernel 扩展
  `ia_moe_q8_tp7_batch_full`。
- 每个 rank 的显存：`arena_pool` 个层槽（至多每层一个）组成的 slab，每槽 912 MiB（默认池为 4 时约 3.6 GiB），已 plan
  各层的打包权重；rank 0 另有 34 MiB 的投影 scratch，以及每层一个 index arena（约 19 MiB，外加每个
  `index_key_capacity` 字 4 字节、`max_context` 每 1K token 8 KiB）。这些显存一直保留到 `close()`。

## 公开 API

```python
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import (
    IA_PLAN_TENSORS, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS, MOE_PLAN_TENSORS, SEGMENTS, BatchRequests,
    IaMoeStackOutputs, IaMoeStackTp7BatchWrapper, allocate_paged_caches, index_key_capacity_for, pool_shapes,
    segment_of, table_pitch)

class IaMoeStackTp7BatchWrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, batch_capacity: int,
             max_requests: int, max_context: int, pool_pages: int, index_key_capacity: int,
             layers: Sequence[dict], first_layer: int, lookahead_distance: int, lookahead_source: str = "ffn",
             arena_pool: int | None = None, segmented: bool = True) -> None
    def run(self, x, residual, *, requests: BatchRequests, parity: int, positions, rope, ring, caches,
            idx_force_begin: int, idx_force_end: int, hidden_states, residual_out, output, route_ids, attn_out,
            aux=(), aux_layers=(), segment: int | None = None) -> IaMoeStackOutputs
    def close(self) -> None
    def __enter__(self) -> IaMoeStackTp7BatchWrapper; def __exit__(self, *exc) -> None   # with：结束时 close()
    def make_requests(self) -> BatchRequests   # 按 plan 几何创建的 BatchRequests
    def moe_pages(self, i: int) -> dict        # 已 plan 的第 i 层的 MoE 权重页（只读，供引用）
    device, num_layers, geometry, arena_pool, segmented   # 属性

class BatchRequests:
    def __init__(self, *, device, batch_capacity: int, max_requests: int, max_context: int, pool_pages: int,
                 index_key_capacity: int) -> None
    def write(self, parity: int, slots: Sequence[tuple[int, int]]) -> None     # 槽 b = (req_id, past)
    def write_pages(self, rid: int, pages: Sequence[int]) -> None              # 请求 rid 的 block-table 行
    def validate_requests(self, parity: int, *, allow_shared_history: bool = False) -> None
```

- 公开名字即上面 13 个（包的 `__all__`）：`IaMoeStackTp7BatchWrapper`、`BatchRequests`、`IaMoeStackOutputs`
  （`run()` 的返回值）、plan 张量表 `IA_PLAN_TENSORS`、`MOE_PLAN_TENSORS`（MXFP8 路由专家）、`MOE_NVFP4_PLAN_TENSORS`
  （NVFP4 路由专家）与 `MOE_ALL_PLAN_TENSORS`（两者的名字），分段 `SEGMENTS` / `segment_of`，以及辅助函数
  `allocate_paged_caches`、`index_key_capacity_for`、`pool_shapes`、`table_pitch`。JIT 扩展与 plan 状态字典属于
  wrapper 内部，其属性不是 API 的一部分。
- `plan()` 在默认 `torch.distributed` 组（`world_size` = 8）上集体调用并同步 GPU，必须在 CUDA Graph capture
  之外执行。`batch_capacity`（2 .. 64）限定一次调用的 B；`max_requests` 为常驻请求 id 数（block table 行数）；
  `max_context` 限定 `past`；`pool_pages` 为每个池的页数；`index_key_capacity` 为一次调用的 index-key 工作区
  （`index_key_capacity_for(pasts)`）。`layers[i]` 为第 `first_layer + i` 层的 plan 张量，与 `ia_moe_q8_tp7` 相同，
  MoE router 支持 BF16 或 FP32，shape 为 `[384, 7168]`，MXFP8 层的共享专家可选（四个 `sh_*` 张量全给或全不给）。
- 一层 MoE 的形式：NVFP4 路由专家加 MXFP8 共享专家（稀疏层）；MXFP8 dense-FFN 形式（无共享专家、少于 384 个专家、
  router 为零、该层专家的 bias 为 1、其余为 0）；带共享专家的 MXFP8 路由专家。`plan()` 拒绝不属于 dense-FFN 形式的
  无共享专家 MXFP8 层；分段 plan 拒绝带共享专家的 MXFP8 路由专家：该形式只由 `segmented=False` 服务。
- `segmented=True`（默认）加载各分段的实例（性能路径）；`segmented=False` 加载全范围参考实例。在分段 plan 上，
  `run(segment=...)` 选择本次调用 launch 哪个分段的实例（默认：该 parity 最近一次由 `BatchRequests.write()` 写入的
  B 所在的分段）；为某分段 capture 的 graph 服务该分段的所有请求表。非分段 plan 拒绝 `segment` 参数。
- `plan()` 在加载任何扩展、分配任何显存之前检查每一层的参数（dtype、shape、device 与 MoE 形式，并把 router、bias
  与 NVFP4 全局 scale 读回 host）。一个 plan 含 1 .. 256 层；`arena_pool` 至少为 min(层数, 3)。
- 任一 rank 上 `plan()` 失败时，所有 rank 在释放各自已映射的资源后一起抛出。
- `run()` 在当前 stream 上发出已 plan 的各层，不做 host 同步、不分配内存，可被 CUDA Graph capture；只检查 dtype、
  device 与 shape。8 个 rank 对同一步一起调用。
- `BatchRequests.write()` / `write_pages()` 是两次 replay 之间的 host 写入；`write()` 接受 2 .. `batch_capacity` 个槽。
  `validate_requests()` 用一次 device-to-host 拷贝检查一个 parity 的内容（2 <= B <= `batch_capacity`、请求 id 互不
  相同、位置、页覆盖与归属、index-key 容量），不得在 capture 中调用。
- `close()` 为集体调用，可重复调用，释放 slab；之后 wrapper 回到未 plan 状态。`with wrapper:` 在块结束时关闭它，
  所有 rank 一起执行。
- kernel 等待其他 rank 写入一次调用的记录时没有超时：每个 rank 都必须运行每一次调用，中途停下的 rank 会让其他
  rank 一直等待。

与 `inference/` 中 FlashInfer 约定的差异（保留现有名字，转换方式如下）：

- 序列长度是请求表中的 `past[b]`（本步之前已提交的行数），不是 `seq_lens` 张量：`seq_lens[b] = past[b] + 8`。请求表
  是打包的 int32 字，带两个 parity（`run(parity=)`），使一次 capture 的 graph 能服务之后的步。
- 页映射是 `block_tables` `[max_requests, table_pitch]`，按常驻请求 id `req_id[b]` 索引（每页 512 token）；FlashInfer
  与仓库的分页路径按 batch 项取 `page_table` 行：`page_table[b] = block_tables[req_id[b]]`。
- 内容校验是 `BatchRequests.validate_requests()`（仓库约定的名字为 `validate_metadata()`）。
- `run()` 接受 `idx_force_begin` / `idx_force_end`（index 选择总会保留的一行可见块中最前与最后的块数）、`aux` /
  `aux_layers`（capture 行），分段 plan 上还接受 `segment`；请求数分段（`SEGMENTS`、`segment_of`、
  `plan(segmented=)`）是公开的，因为一张 capture 的 graph 只属于一个分段。

## 数据契约

`run()` 张量（CUDA、contiguous、位于 `device`；`rows_cap = 8 batch_capacity`；kernel 只读写前 N = 8 B 行，其余行
保持不变）：

| 张量 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `x`、`residual` | BF16 | [rows_cap, 7168] | 第一层的输入 |
| `requests` | | | `words[parity]`：int32 [132] 请求表（`n_tokens` = 8 B、`n_requests` = B、两个零字、`past[64]`、`req_id[64]`）；`block_tables`：int32 [max_requests, table_pitch(max_context)] |
| `positions` | int64 | [rows_cap] | 各行的位置：行 `8 b + j` 的位置为 `past_b + j`，与同一 parity 的请求字一致；`requests.positions[parity]` 是 `BatchRequests.write()` 写入、`validate_requests()` 检查的缓冲区 |
| `rope` | FP32 | [>= max_context + 8, 64] | RoPE 表 |
| `ring` | BF16 | `lookahead_distance + 1` x [rows_cap, 7168] | 残差环，原地读写 |
| `caches[i]` | | | 本 rank 第 `first_layer + i` 层的池（`pool_shapes(pool_pages, max_requests)`）：rank 1–7 为 `cache` uint8 [512 pool_pages, 1, 256]；rank 0 为 `pool_ki` uint8 [32 pool_pages, 4, 64]、`pool_ki_scales` uint8 [32 pool_pages, 4, 8]、`idx_tail` BF16 [max_requests, 32, 128] |
| `hidden_states`、`residual_out`、`output`、`attn_out` | BF16 | [rows_cap, 7168] | 最后一层的输出；`hidden_states` / `residual_out` 可与 `x` / `residual` 别名 |
| `route_ids` | int32 | [rows_cap, 4] | 最后一层的专家 id |
| `aux[k]` | BF16 | [rows_cap, 7168] | capture 行（仅 lookahead source 为 `ffn`）：第 `aux_layers[k]` 层之后的残差流 |

每页 512 token（32 个 16 token 块）。常驻请求 `rid` 的第 `i` 页是各个池的物理页 `block_tables[rid, i]`（-1 表示
未分配）；物理页 id 不要求有序或连续。每个请求把自己的 8 行追加到自己的页；一步写入的页必须只属于本次调用中的
一个请求。

router 使用 BF16 激活和门控权重，以 FP32 累加并输出 logits。每个 NVFP4 专家的静态 FC2 输入尺度
`down_input_global[e]` 取自 checkpoint 张量 `experts.{e}.w2.input_global_scale`。准备该向量时，将 checkpoint 中的占位值 1.0 逐元素映射为 16。
MSA 直接使用传入的逐专家向量。若尺度非正、非有限或其 FP32 倒数非有限，`plan()` 会报错。
indexer 将每个块的最大分数以 FP32 乘以 `1/sqrt(128) * log2(e)`，截断至 FP16 有限范围，舍入为 FP16 后进行选择，同分时优先选块 ID 较小者。
attention 以 BF16 保存 split 输出向量，使用 FP32 log-sum-exp（LSE）统计量并以 FP32 合并。

每层保持单请求 stack 的 BF16 层边界、E4M3 K cache、NVFP4 index key、MXFP8 attention 投影与 NVFP4 W4A4
（或 MXFP8）路由专家。validation 逐层在各自的输入上与分步的 FP32 / FP64 参考对比（使用 kernel 自己的块选择与专家
选择）：

- attention：对单位尺度高斯数据的 E4M3 key 与真实 top-k 选择，在各历史长度下，每个请求的 8 行与分步
  exact-softmax 参考的相对 L2 误差不超过 3 %。
- MoE：每行 `hidden_states` / `output` 与分步参考（kernel 的 attention 行、专家选择、norm 统计量与激活）的相对 L2
  误差不超过 2e-3。
- index（rank 0）：attention rank 读到的块选择与 FP16 参考按 kernel 的 Q image 和 index key 选出的块 ID 及顺序完全一致；Q image、原始 key 环的行与已完成块的 index key 与参考逐位一致。

所有输出在八个 rank 上一致，graph replay 与 eager 调用结果相同。

同一张 GPU 内，每个 GEMM 的部分和在求和完成前一直是 FP32；每个实例（分段的与全范围的）都按上述界限与分步
参考对比。全范围实例是 validation 中各分段对照的容差参考，而不是逐位参考：各分段在以下几处的计算不同，因此一个请求的
输出取决于其调用的 B 所在的分段，在不同分段之间不逐位相同（贪心选择的近似并列可能翻转）。

attention：各分段保留全范围 kernel 的 softmax 概率及其列和、其指数指令与参数的 RN(x - M) 形式、其最终除法、其 tile
顺序，以及层输入与 Q / K head 行的 RMS-norm 统计量；任何分段的累加链都不长于全范围 kernel 中同类链的最长者（tile 合并：
一个分段 16 个 tile）。各分段只在下表几处不同，每处都是全范围 kernel 计算的数学等价形式：

| 分段 | 阶段 | 与全范围 kernel 的差别 |
| --- | --- | --- |
| B = 2..4 | Q / K 投影 | main head 每条 7 页的链（56 个 K32 步）拆成两个交替的子累加器，32 + 24 步；tail head 每条 2 页的链为 8 + 8 |
| B = 2..4 | 输出投影 | 两个 K 半段为 10 页（rank 1、2）或 9 页（rank 3..7）与 5 页，各自拆成两个交替的子累加器（40 + 40 或 40 + 32，以及 24 + 16 步）；全范围 kernel 为 8 页与 7 页，各一个累加器 |
| B = 9..16 | 输出投影 | 第一个 K 半段为 9、10 或 11 页（偶数 tile、奇数 tile、第 r 个 rank 上的 tile 7r .. 7r + 6），第 0..7 页在一个累加器、其余在第二个；第二个半段为 6、5 或 4 页 |
| B = 33..64 | 输出投影 | 跳过本 rank 没有的 tail head 的 K32 步（这些乘积恰为零），因此结果相同，只有和恰为零时符号可能不同 |
| B = 5..8 | tile 切分 | 一个 token 选中的 T 个 tile 分成两段：前 min(T, 10) 个与其余（完整选择为 10 + 6）；全范围 kernel 在这些 B 上为 8 + 8；边界只取决于该 token 自己的 T |
| B = 2..4 | tile 与分段合并 | 各 tile 未归一的 PV 值与各 split 段按最大值优先合并（权重由最大值得出，不做逐步重新缩放） |
| B = 5..64 | tile 合并 | 各 tile 未归一的 PV 和在 tile 最大值坐标系中合并，不做逐 tile 的倒数与对数；全范围 kernel 对每个 tile 先归一（RN(O^T rcp.rn(l))），再在 log-sum-exp 坐标系中合并 |

MoE 与 index：

- MoE：dense-FFN 形式，以及部分分段中的共享专家与 router，沿各自 K 顺序的 FP32 tensor core 链累加其 GEMM；
- index：各分段按自己的方式切分投影的 K，B = 5..64 交换 score MMA 的操作数（乘积完全相同），因此 FP32 和的结合顺序
  不同。

固定几何：每请求 8 行，H = 7168，rank 0 上 16 个 128 维 index head，rank 1–7 共 128 个 256 维 query head，
TopK = 128 个 16 token 块，E = 384，top-4，world = 8。

## 支持范围

- 已验证：单节点 8 x B300（SM103，148 SM），CUDA IPC，CUDA Toolkit 13.4；B = 2 .. 64；精度格覆盖 4K 历史（每个 B）、
  128K 边界历史（B = 2、3、5、8、9、16、17、32、33、64）、1M 历史（B = 2、5、16、17、32、33、64），以及一个 1M 历史与
  7、15、31 或 63 个 4K 历史的混合。
- 只编译 `sm_103a`。没有 SM100 / B200 实现，**B200 未验证**。
- 分段 plan 服务 NVFP4 路由专家与 MXFP8 dense-FFN 形式；带共享专家的 MXFP8 路由专家只由 `segmented=False` 服务。
- 一个层槽的 epoch 是它已服务的层调用次数的 32 位计数。在某个层槽服务满 2^32 次调用之前，必须 close 并重新创建
  plan：每个解码步在每个层槽上调用 层数 / 池大小 次，默认 68 层、池为 4 时为 17 次，因此 2^32 次调用在每秒 100 步时
  约为 29 天，每秒 33 步时约为 89 天。
- B = 1 在这些 pool 上由 `ia_moe_q8_tp7_paged` 服务（或由 `ia_moe_q8_tp7` 服务）。`inference.high_tps.msa_v2.runtime` 每次只解码一个请求，不调用本模块；请求调度、
  请求表与 block table 的写入、以及每个（分段，parity）一张 graph 的 capture 由调用者负责。

## 测试与基准

```bash
# host 端布局、ABI 与参考实现测试（无需 GPU）
python -m pytest tests/inference/high_tps/msa_v2 -k 'tp7_batch or dspark_draft_tp8_batch or head_verify_q8_tp8_batch' -q
# 单节点 8 GPU，分段 plan（默认），全部验收格组
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks host,precision,functional,evolution,schedule --host-run --k-scale 1.0 \
  --cells default,cov4k,cov128k,cov1m,mixed1m --out result.json
# 经过每个分段的连续解码步，4K 历史（--steps-tier 131072：128K）
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks steps --steps-tier 4096 --k-scale 1.0 --out steps_4k.json
# 某个 rank 的前序 kernel 晚启动
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks delayed --out delayed.json
# 在同一进程中关闭一个 plan 后重新 plan（单独一个进程：进程中的第一个 plan）
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks replan --out replan.json
# 调用前在 B = 5..32 分段 kernel 的记录中填入过期与外来字节
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks stale --out stale.json
# 在全范围参考实例上做同样的精度与功能检查
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tests.inference.high_tps.msa_v2.tp7_batch_validation \
  --checks precision,functional --k-scale 1.0 --windows 2 --cells default --no-segmented --out reference.json
# 仅 stack 的步时间，4K 历史下 B = 2 .. 64（分段 plan；--grid 128k 或 long-context：更长的历史）
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m benchmarks.inference.high_tps.msa_v2.benchmark_tp7_batch_stack \
  --path batch --grid 4k-all --pair --rounds 3 --eager-check --out step_time.json
```

validation 的各项检查：`replan` 为进程中关闭另一个 plan 之后再建的 plan 与第一个 plan 的结果逐位一致，即使第一个 plan
留在 slab 中的每个字节对新 plan 的前几次调用都像是当前的，`host` 为 host 端的 plan 与参数契约，`precision` 为上述界限，`functional` 为 rank 间一致、
graph replay 与 eager 调用一致、以及一步不写入自身行之外的任何内容，`evolution` 为一个 16 层 stack 在请求加入和离开、B 随之
变化的若干步上运行（单个请求的步由单请求 stack 运行），`steps` 为一层的连续解码步，其 B 经过每个分段，每步都与参考
对比，`stale` 为 B = 5..8、9..16 与 17..32 的 attention kernel 不会从过期或外来字节中取用自校验记录（每次调用前
填充 slot 的 pair buffer 与 PV 记录，或用上一次调用的 epoch 字填充整个 slab，调用结果与干净调用逐位一致），
`schedule` 为重叠的 rank 0 index 调度与其串行形式一致，`delayed` 为某个 rank 的前序 kernel 晚启动时结果不变。
`--k-scale 1.0` 从服务分布抽取 K 历史（上述界限）；`--host-run` 在 `host` 中加跑全范围 plan 与分段 plan 各一次带门限的
调用；`--windows 2` 每个格组至多跑两个窗口。某项检查没有跑到它的格，或检查名、格名未知，都判为失败。

若在第一个计时 cell 之前或任一计时 cell 之后，有其他进程占用某张 GPU，或无法读取 GPU 进程列表，stack 基准报告
`INVALID` 而不是 `PASS`（并以非零状态退出）。

kernel 源码与跨 kernel 协议见 [`csrc/README.zh-CN.md`](csrc/README.zh-CN.md)。
