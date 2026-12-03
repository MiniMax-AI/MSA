# Inference workloads

[English](README.md)

本目录保存从本地 inference shape dump 归一化得到的 prefill workload。它是 MSA v1/v2
Attention 和 Indexer 测试、benchmark 共用的数据源，不包含 tensor payload。另保存
下文说明的 MSA v2 indexer TopK 合成用例。

## 数据语义

只处理 `batch_type == "prefill"`。原始 `kv_lens` 表示本次 prefill 前的 cached prefix：

```text
final_kv_lens[i] = prefix_lens[i] + query_lens[i]
query_position    = prefix_lens[i] + q_idx
local_page        = floor(query_position / 128)
```

10,937 条原始 prefill 记录归一化为 10,562 个唯一 shape，总调用权重为 14,805。原始
dump 由仓库 `.gitignore` 排除；提交的 manifest 不保存 DP rank、源文件名或源文件 hash。

## 文件与 schema

- `prefill_cases_v1/part-*.jsonl`：按 4,096 行确定性分片的唯一 shape、调用权重和
  shape metrics；加载时按文件名顺序组成一个逻辑 manifest，每个 shard 小于 5 MiB。
- `prefill_cases_v1.meta.json`：schema、分片清单与校验值、规范化规则和汇总计数。
- `prefill_test_cases_v1.json`：`static_all`、`smoke`、`full`、`msa_v1_smoke`、`msa_v1_full`、
  `gemm_topk_e2e`、`cuda_graph` 和 `exhaustive` 测试层。
- `prefill_benchmark_cases_v1.json`：固定 128-case benchmark selection；代表性权重合计
  14,805。

每个 manifest case 包含：

```text
schema_version
case_id
batch_size
query_lens
prefix_lens
final_kv_lens
count
metrics
```

`case_id` 是规范化 shape JSON 的 SHA256 前缀，与输入文件顺序无关。`metrics` 保存
workspace、FLOPs 和 shape 相关的审计指标。

## 测试分层

`prefill_test_cases_v1.json` 定义以下通用 tier：

- `static_all`：全部 10,562 case 的 schema、长度、FLOPs、唯一性和 selection 引用检查。
- `msa_v1_smoke`：32 个确定性真实 case，用于 MSA v1 快速正确性检查。
- `msa_v1_full`：512 个真实 case，用于 MSA v1 全量输出数值正确性检查。
- `smoke`：原有 96 个确定性真实 case，供 MSA v2 等既有路径使用。
- `full`：原有 1,024 个真实 case，供 MSA v2 等既有路径使用。
- `gemm_topk_e2e`：1,024 个 Indexer 端到端 case。
- `cuda_graph`：16 个覆盖不同 batch、workspace 和调度不均衡程度的 case。
- `exhaustive`：全部 10,562 case 的 GPU 结构执行层。

测试根据 `case_id` 生成可复现输入和随机、非连续 physical page table；数据文件不保存
tensor payload。

## Benchmark 选择

MSA v1 的 `full` benchmark 包含 128 个 case，覆盖 representative、hot、batch anchor
和多类 stress shape。加权统计使用其中带 `representative_weight` 的生产代表 case，
其权重总和为 14,805。完整数据集包含 10,562 个 shape，可用于更广泛的覆盖检查。
统计公式如下：

```text
weighted_mean_latency =
    sum(representative_weight[i] * latency[i])
    / sum(representative_weight[i])

aggregate_useful_TFLOPS =
    sum(representative_weight[i] * useful_flops[i])
    / sum(representative_weight[i] * latency_seconds[i])
    / 1e12
```

`useful_flops == 0` 的 case 只报告 latency，不单独计算 TFLOPS。

## FLOPs 口径

对 sequence `i` 的 query row `q_idx`，kernel 只计算 forced tail 前的完整历史 page：

```text
historical_pages(i, q_idx) = floor((prefix_lens[i] + q_idx) / 128)

useful_flops =
    2 * 128 * 128
    * sum_i sum_q_idx historical_pages(i, q_idx)
```

其中第一个 128 是 page token 数，第二个 128 是 head dimension。TopK 不折算为
TFLOPS。

## 生成与检查

```bash
python3 datas/inference/generate_cases.py
python3 datas/inference/generate_cases.py --check
```

测试和 benchmark 统一从 `datas.inference.cases` 读取数据。

此 prefill benchmark 计时 CUDA Graph 中公开 `run()` 的完整 E2E 路径，
不包含 `plan()`，也不使用单个计算阶段的时间代替 E2E。Prefill 使用 disjoint multi-tensor
rotation 建立超过 2 倍 L2 的 reuse distance；5 次 warmup、20 次 replay，每个 case
`CV <= 3%`。

```bash
python3 -m benchmarks.inference.msa_v1.indexer.prefill.q8kv8.benchmark \
  --suite full --num-index-heads 1 --out /path/to/baseline.json

python3 -m benchmarks.inference.msa_v1.indexer.prefill.q8kv8.benchmark \
  --suite full --num-index-heads 4 --verify \
  --baseline /path/to/baseline.json --out /path/to/candidate.json
```

`smoke` 用于快速检查；`full` 使用完整的 128-case benchmark selection。

## MSA v2 评测输入

Attention 验证入口在运行过程中直接准备输入：

```bash
python tests/inference/msa_v2/attention/run_validation.py \
  --dtype q8kv8 --output /path/to/attention.csv
```

Q8KV4/Q8KV8 attention 的正确性和性能分别选择
smoke/full：prefill 正确性 32/512、性能 18/128；decode 正确性 96/256、性能 2/18（full 的 batch 为 32、64、128，标称 KV 长度为 4,000 至 200,000）。
Prefill 保留原始选择，decode 复用 BS/KV 分布并固定 Q=8。`--mode` 选择
`correctness|performance|both`，`--workload` 选择 `prefill|decode|all`；`--quick`
只减少计时采样。
`--cases FILE` 接受 `{"bs": 2, "q": [8, 8], "kv": [8192, 8192]}` 数组，必须指定
单个 mode/workload。Q/KV 保留请求顺序，KV 包含当前 Q；`--limit N` 截取每组前 N 项。
Q/KV 张量默认在 GPU 上生成。Attention 性能用例的 TopK 使用 sink/local 采样器；正确性用例另外覆盖无序历史块。
详见 [attention 评测说明](../../tests/inference/msa_v2/attention/README.zh-CN.md)。

## MSA v2 随机输入（Python）

`msa_v2_inputs.py` 提供 `generate_inputs()`，在 CPU 上按需生成
**实际 tensor**。两种精度共用 Q、长度 metadata 和页映射；Q8KV4 的 KV 从同一份
Q8KV8 E4M3 KV 量化得到。输入为非平凡随机值，FP4 scale 按每 16 个 channel 的
amax/6 舍入到 E4M3，FP4 使用 nearest-even 编码。

```python
from datas.inference.msa_v2_inputs import generate_inputs

shape = {"bs": 2, "q": [7, 16], "kv": [4097, 8192]}

# Default: flat KV. Both precisions are returned together.
attention = generate_inputs(shape, seed=42)
q8kv4_attention = attention["q8kv4"]["tensors"]

# Paged KV with a page table.
paged = generate_inputs(shape, seed=42, layout="paged")
```

每份 case 包含 `operator`、`precision`、`shape`、`seed`、`layout`、`sm_scale`
和 `tensors`。`tensors` 中所有 tensor 均为 CPU contiguous tensor；测试调用方在
运行前将它们搬到目标 device。两种精度共享的 tensor 若需独立修改，应先 `clone()`。
本接口只构造输入，不执行 kernel，也不生成期望输出或保存 `.pt` 文件。

| 布局 | Q | Q8KV8 KV | Q8KV4 KV | Q8KV4 scale |
| --- | --- | --- | --- | --- |
| Flat（默认） | `q: [sum(Q),128,256]` | `kv: [sum(KV),1,256]` | `kv: [sum(KV),1,128]` | `kv_scale: [sum(KV),1,16]` |
| Paged | 同上 | `kv: [P,1,128,256]` | `kv: [P,1,128,128]` | `kv_scale: [P,1,128,16]` |

Q、Q8KV8 KV、scale 为 `torch.float8_e4m3fn`；Q8KV4 packed KV 为 `uint8`。
低 nibble 对应偶数 channel，高 nibble 对应奇数 channel。Attention 的 V 是
反量化 KV 的 `[64:256]`，不另生成 V。

- 每份 case 另含 `topk_indices [1,sum(Q),128]`、`topk_length [1,sum(Q)]`、
  `cu_seqlens_q/ cu_seqlens_k [BS+1]`，均为 int32。每行随机选取不重复、无序的
  历史 16-token block，最后追加当前 local block；有效长度为
  `min(128, local_block + 1)`，剩余位置为 -1。空 Q segment 保留在累积长度中。
- `layout="paged"` 时另含 `page_table` 和 int32 `seq_lens [BS]`。
- `page_table [BS,max_pages]` 为随机、离散且活跃页互不重叠的 int32 映射。
  `P = sum(ceil(KV[i]/128)) + 1`，额外一页仅用于无效 table 后缀；每个请求最后
  一页超出 KV 长度的 token 仍有随机数据，调用方必须遵守长度边界。

保留原始请求顺序和长度；**输入可以生成，不等于某个 backend 已支持该 shape**，
调用方仍须检查公开接口的支持范围。

用 case 中记录的 seed 调用 `generate_inputs()` 可复现同一输入。
相同代码和 PyTorch 环境下可逐字节复现，不修改全局随机状态。
Tensor 生成需要支持 E4M3 的 PyTorch，不需要 CUDA 或 CuTe 编译。CPU 检查命令：

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest \
  tests/inference/test_msa_v2_input_cases.py -q
```

Q8KV8 prefill indexer 的 `--num-index-heads` 支持 1/2/4，输出为 `[H, total_q, 16]`。
有效 FLOPs 为上述单 head 计数乘 H；生产加权吞吐为加权 FLOPs 总和除以加权 E2E
时间总和。`--verify` 在计时外对全部 head/query 执行独立 reference 检查。基线与候选
必须使用相同设备、DSL 版本、计时协议和 cold-cache slot 数。

## MSA v2 indexer TopK 合成用例

`msa_v2_topk_cases_v1.json` 的 26 个用例覆盖 MTP7 decode（每个请求 8 个 query 行）及单请求和多请求
extend/prefill。每个用例指定 batch 大小、query 长度、KV 长度闭区间和种子。加载器从区间内均匀抽取
每个请求的 KV 长度，固定长度区间用于覆盖最长 512K token 的上下文。KV 长度含当前 query。
每一行按右下对齐的因果关系确定可见范围，并强制选择首个 block 和最后 9 个 block。

`full` 运行全部 26 个用例，`smoke` 选取其中 9 个。分数和 index Q/K 张量由确定性的合成逐层参数生成，
多模态场景另在分数面上生成模拟图像区段。两个 benchmark 的 JSON 报告都将数据集标记为 `synthetic-v1`。

```python
from datas.inference.msa_v2_topk_inputs import indexer_inputs, load_topk_cases, score_surface

case = load_topk_cases("smoke")[1]
# TopK 阶段输入：FP32 [rows, kv_block_stride]，forced block 与 >= V 的槽位为 -1e30。
scores, visible_blocks = score_surface(case, layer=32, device="cuda")
# Q4KV4 batch indexer 输入：BF16 Q、分页 NVFP4 K、split scale；每个 case 一份 page table。
inputs = indexer_inputs(case, layer=32, device="cuda")
```

`max_kv_len` 为 case 中最长请求向上取整到 128-token page。相同代码、PyTorch 构建与
device 类型下生成结果可复现。

两个 benchmark 使用这些 case；都在一张 CUDA Graph 中依次执行每个层槽位，副本使每次
replay 读取至少 2 倍 L2，5 次 warmup、20 次计时 replay，CV 超过 3% 的 case 最多重测 3 次：

```bash
# 正式口径：公开 BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4").run() 的逐层 E2E。
python3 -m benchmarks.inference.msa_v2.indexer.q4kv4.benchmark --suite full --verify --out q4kv4.json

# 诊断：单独计时 Q4KV4 forward 的 TopK 阶段（逐层）。
python3 -m benchmarks.inference.msa_v2.indexer.topk.benchmark --suite full --verify --out topk.json
```

E2E benchmark 默认生成第 0、2、8、16、32、48、64 层，`--verify` 在分数容差内将每层完整
选择结果与 indexer oracle 比较。TopK benchmark 生成全部 68 层（按 `--bank-gib` 抽层），
`--verify` 要求每层输出与该层分数面的精确选择完全一致。case 与生成器的 CPU 检查：

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest \
  tests/inference/test_msa_v2_topk_cases.py -q
```
