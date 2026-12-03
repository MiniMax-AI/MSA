# MSA v2 请求 metadata

[English](README.md)

为 MSA v2 attention 和 indexer wrapper 准备 ragged 请求 metadata，支持
SM100/SM103（B200/B300），要求 `nvidia-cutlass-dsl[cu13]>=4.8.1` 及项目的
[安装依赖](../../../README.zh-CN.md)。

```python
import torch
from inference.msa_v2.metadata import prepare_ragged_metadata

q_lens = torch.tensor([2, 0, 3], dtype=torch.int32, device="cuda")
prefix_lens = torch.tensor([100, 200, 300], dtype=torch.int32, device="cuda")
cu_q, seq_lens, prefix = prepare_ragged_metadata(q_lens, prefix_lens=prefix_lens)
# cu_q = [0, 2, 2, 5], seq_lens = [102, 0, 303], prefix = [100, 0, 300]
```

`prepare_ragged_metadata(q_lens, *, seq_lens=None, prefix_lens=None,
num_reqs=None, out_cu_seqlens_q=None, out_seq_lens=None, out_prefix_lens=None)`
返回 `(cu_seqlens_q, seq_lens, prefix_lens)`，不把设备值读回 host。
原有的 `inference.msa_v2.attention` 导出仍可使用。

- `q_lens` 是非空 CUDA 整数向量 `[B]`。`seq_lens`（包含 query 的完整 KV 长度）与
  `prefix_lens` 必须恰好传一个，同为 `[B]` 且位于相同设备。输入接受 int32/int64；
  int64 或非连续输入会发生转换/复制。使用连续 int32 输入可避免这些分配。
- 可选 `num_reqs` 是同设备上的非空整数向量，其首元素给出活动请求槽数，截断到 `[0, B]`。
- 负 query 长度按零处理。非活动槽及零 query 槽输出零 KV/prefix 长度。
  活动槽的 prefix 长度截断到不小于零，或将完整 KV 长度截断到不小于 query 长度。
  累计 offsets 和长度必须能用 int32 表示；输入值也须在 int32 范围内。
- 输出为输入设备上的连续 CUDA int32 tensor，shape 分别为 `[B + 1]`、`[B]`、`[B]`。
  传入的输出 buffer 原地写入，未传入的输出会分配。各输出 buffer 应独立且不与输入重叠。
- CUDA Graph capture 前先 eager 预热，并预分配全部三个输出。调用方在 Graph 生命周期内
  持有 buffer，通过 CUDA event 排序跨 stream 写入及消费。也可使用 wrapper 的
  `refresh_ragged()` 路径及其 plan 持有的 buffer。
- 输入/输出 shape、dtype 或 device 不合法时抛出 `ValueError`；不在 host 检查设备值溢出。

本次预处理模块重组会使现有 MSA v2 AOT 缓存失效。capture 或接入服务流量前，
需要重新预热所需路径。

在仓库根目录运行集成检查：

```bash
pytest tests/inference/msa_v2/attention/test_interface.py -k 'ragged or global_blocks'
pytest tests/inference/msa_v2/indexer/test_interface.py -k 'ragged or q_lens_refresh'
```
