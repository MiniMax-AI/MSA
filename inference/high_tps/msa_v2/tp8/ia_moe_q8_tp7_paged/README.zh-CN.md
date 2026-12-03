# 分页 pool 上的单请求 TP7 层栈（`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged`）

[English](README.md)

## 功能

`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged` 在单节点 8 张 B300 上，每次 `run()` 为一个请求（8 行）计算 MTP
verify 步的连续 M4 层，读写多请求 stack [`ia_moe_q8_tp7_batch`](../ia_moe_q8_tp7_batch/README.zh-CN.md) 的分页 pool。
两个 stack 读写同一个 K pool、index-key pool 与原始 index-key ring，因此一个请求在相邻两步之间可以由任一 stack 服务。

划分方式与 launch 调度与单请求 stack [`ia_moe_q8_tp7`](../ia_moe_q8_tp7/README.zh-CN.md) 相同：rank 0 计算 16 个
index head；rank 1–7 分别负责 19、19、18、18、18、18、18 个 attention head（16 个主 head 加一个尾 panel）；八卡均执行
TP8 MoE。请求由 `BatchRequests` 的请求表（一个请求：`n_tokens` = 8，`n_requests` = 1）及其 block-table 行给出；kernel
在设备上读取它们，因此 capture 一次的 CUDA graph 可服务之后每一步。

router 使用 BF16 激活和门控权重，以 FP32 累加并输出 logits。每个 NVFP4 专家的静态 FC2 输入尺度
`down_input_global[e]` 取自 checkpoint 张量 `experts.{e}.w2.input_global_scale`。准备该向量时，将 checkpoint 中的占位值 1.0 逐元素映射为 16。
MSA 直接使用传入的逐专家向量。若尺度非正、非有限或其 FP32 倒数非有限，`plan()` 会报错。
indexer 将每个块的最大分数以 FP32 乘以 `1/sqrt(128) * log2(e)`，截断至 FP16 有限范围，舍入为 FP16 后进行选择，同分时优先选块 ID 较小者。
attention 以 BF16 保存 split 输出向量，使用 FP32 log-sum-exp（LSE）统计量并以 FP32 合并。
所有 GEMM 均以 FP32 累加。

每层的 MoE 权重页取自多请求 plan（`plan(moe_from=...)`），引用而不复制；attention 与 index 权重由本 plan 打包。

## 安装与依赖

- PyTorch（含 CUDA 与 NCCL backend），并已初始化 world size 为 8 的默认 `torch.distributed` 进程组。
- CUDA Toolkit 13.4 或更新；JIT 编译目标为 `sm_103a`。
- 单节点 8 张 SM103（B300）GPU，以 NVLink 互联（通过 CUDA IPC 访问 peer 显存），每卡至少 148 个 SM，调用期间独占使用。
  SM100（B200）未验证。
- 无需单独安装：首次 `plan()` 在 `$TORCH_EXTENSIONS_DIR/minimax_msa/` 下 JIT 编译 extension `ia_moe_q8_tp7_paged`。
- 每个 rank 的显存：`arena_pool` 个层槽组成的 slab，每槽约 20 MiB（`slab_bytes`；默认池为 4 时约 79 MiB）；rank 1–7
  上每层的 attention 权重页（两个 panel，每层约 113 MB）；rank 0 上每层的 index 权重页与一个 index arena。被引用的 MoE
  权重页在任一 plan 持有期间保持分配。

## 公开 API

```python
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged import (
    IA_PLAN_TENSORS, MOE_ALL_PLAN_TENSORS, MOE_NVFP4_PLAN_TENSORS, MOE_PLAN_TENSORS, TOKENS, IaMoeStackOutputs,
    IaMoeStackTp7PagedWrapper, request_errors, validate_request, write_request)

class IaMoeStackTp7PagedWrapper:
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, max_context: int,
             pool_pages: int, max_requests: int, layers: Sequence[dict], first_layer: int, lookahead_distance: int,
             lookahead_source: str = "ffn", moe_from: IaMoeStackTp7BatchWrapper | None = None,
             arena_pool: int | None = None) -> None
    def run(self, x, residual, *, requests: BatchRequests, parity: int, positions, rope, ring, caches,
            idx_force_begin: int, idx_force_end: int, hidden_states, residual_out, output, route_ids, attn_out,
            aux=(), aux_layers=()) -> IaMoeStackOutputs
    def validate_request(self, requests: BatchRequests, parity: int) -> None
    def close(self) -> None
    device, num_layers, geometry, arena_pool, slab_bytes   # 属性

def write_request(requests: BatchRequests, parity: int, rid: int, past: int) -> None
def validate_request(requests: BatchRequests, parity: int) -> None
```

- `plan()` 在默认 `torch.distributed` 进程组（`world_size` = 8）上是集合操作并同步 GPU，必须在 CUDA Graph capture 之外
  调用。`max_context` 是 `past` 的上界；`pool_pages` 与 `max_requests` 是 pool 的页数与常驻请求 id 数
  （`ia_moe_q8_tp7_batch.pool_shapes`）。`layers[i]` 为第 `first_layer + i` 层的 attention 半层张量（`IA_PLAN_TENSORS`，
  各 rank 的 TP8 分片）与 `idx_lookahead`。
- `moe_from`：同一设备上、相同层的已 plan 的 `IaMoeStackTp7BatchWrapper`，每层引用其 MoE 权重页。`moe_from=None` 时
  `layers[i]` 还须给出 MoE 张量（`MOE_PLAN_TENSORS`：接受 BF16 或 FP32 router、shared expert 可选的 MXFP8 routed expert；
  `MOE_NVFP4_PLAN_TENSORS`：NVFP4 routed expert），由本 plan 打包。
- 任一 rank 上 `plan()` 失败时，各 rank 先释放已映射的资源，再在每个 rank 上抛出。
- `run()` 在当前 stream 上发出已 plan 的各层，不做 host 同步或分配，可被 CUDA Graph capture；只检查 dtype、device 与
  shape。8 个 rank 须为同一步一起调用。
- `write_request()` 在两次 replay 之间由 host 写入某个 parity 的单请求表；`validate_request()` 以一次 device-to-host 拷贝
  检查其内容（一个请求、位置、页覆盖），不得在 capture 期间调用。wrapper 的 `validate_request()` 先检查 `requests` 是否按本
  plan 的几何创建，与 `run()` 的检查相同。
- `close()` 是集合操作、可重复调用，释放 slab。

## 数据契约

`run()` 的张量（CUDA、contiguous、位于 `device`）：

| 张量 | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `x`、`residual` | BF16 | [8, 7168] | 第一层的输入 |
| `requests` | | | `words[parity]`：请求表（`n_tokens` = 8、`n_requests` = 1、`past[0]`、`req_id[0]`）；`block_tables`：int32 [max_requests, pitch]；须按本 plan 的 `max_context`、`pool_pages` 与 `max_requests` 创建（相同几何的多请求 plan 的 `make_requests()`） |
| `positions` | int64 | [8] | 位置 past .. past + 7（`requests.positions[parity][:8]`） |
| `rope` | FP32 | [≥ max_context + 8, 64] | RoPE 表 |
| `ring` | BF16 | `lookahead_distance + 1` × [8, 7168] | residual ring，原地读写 |
| `caches[i]` | | | 第 `first_layer + i` 层的多请求 stack pool：rank 1–7 `cache` uint8 [512 pool_pages, 1, 256]；rank 0 `pool_ki` uint8 [32 pool_pages, 4, 64]、`pool_ki_scales` uint8 [32 pool_pages, 4, 8]、`idx_tail` BF16 [max_requests, 32, 128] |
| `hidden_states`、`residual_out`、`output`、`attn_out` | BF16 | [8, 7168] | 最后一层的输出 |
| `route_ids` | int32 | [8, 4] | 最后一层的 expert id |
| `aux[k]` | BF16 | [8, 7168] | capture 行（仅 lookahead source 为 `ffn` 时） |

常驻请求 `rid` 的第 `i` 页是每个 pool 的物理页 `block_tables[rid, i]`（每页 512 token，页 id 顺序任意）。一步追加该
请求的行 `[past, past + 8)`：rank 1–7 上它们的 K 行；rank 0 上 ring 行 `rid` 中它们的原始 index key，以及该步补全一个
16-token block 时该 block 的 index key。请求表不恰为一个请求时 kernel 停止（trap）。`past + 8` 以下存在未分配页属于
未定义行为（由 `validate_request` 检查）。

## 验证

```bash
torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v2.tp7_paged_validation \
    --checks precision,equivalence,dense_batch --out result.json
python -m pytest tests/inference/high_tps/msa_v2/test_tp7_paged_layout.py
```

每层在自身输入上对照多请求 stack 的分阶段参考检查，门限沿用单请求 stack：attention 行在 kernel 的 block 选择上与
分阶段 exact-softmax 参考的相对 L2 不超过 3 %（单位尺度高斯数据的 E4M3 key、真实 top-k 选择）；每个
`hidden_states` / `output` 行与分阶段 MoE 参考的相对 L2 不超过 2e-3；router logit 在 BF16 门控权重点积的 FP32
累加误差界内；选中的块 ID 及其顺序须与 FP16 参考完全一致，Q 图像、ring 行与补全 block 的 index key
逐位相等；step 写入行以外的 pool 字节不变。覆盖的层包括 dense-FFN 层 0..3 与稀疏层。等价性检查把相同的 KV 字节放在
两种页布局上，要求输出与写入逐位相等；`dense_batch` 在相同 pool 与输入上比较一个 dense-FFN 层与多请求 stack 的行。

单步时间：`benchmarks/inference/high_tps/msa_v2/benchmark_tp7_batch_stack.py --path paged`。
