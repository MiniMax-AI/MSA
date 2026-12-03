# 训练 Indexer

[English](README.md)

支持 SM100/SM103 的 MSA v2 训练 Indexer，输入为 BF16 QI 和 BF16 KI（紧凑或原始 token 长度）。
要求 CuTe DSL >= 4.8.1。累加与 LSE 使用 FP32，选块 score 可用 FP16 或 FP32。

## 输入与输出

- `qi`：连续 BF16 `[total_q, 16, 128]`。
- `ki`：连续 BF16。传入 `cu_seqlens_ki` 时，使用 `[total_centers, 1, 128]`；
  每个逻辑 16-token block 存放四个
  相邻中心，每个中心代表四个原 token。尾部不足四个 token 的窗口需要一个中心；
  不同文档间可保留 padding。直接传入中心，不复制回原 token 长度。
  不传 `cu_seqlens_ki` 时，使用 `[total_kv, 1, 128]`，每个原始 token 一行，
  由 `cu_seqlens_kv` 和 `fragment_indices` 寻址。
- `cu_seqlens_q`、`cu_seqlens_kv`：连续 CUDA int32 累积长度，包含末尾边界，
  使用原 token 坐标。
- `cu_seqlens_ki`（可选）：与 `cu_seqlens_kv` 同 shape 的连续 CUDA int32 物理中心偏移。
  首项为零，末项等于 `ki.shape[0]`。fragment `b` 的 K 前缀从
  `cu_seqlens_ki[fragment_indices[b]]` 开始；无共享前缀时从 `[b]` 开始。
  该前缀须包含 `ceil(逻辑前缀长度 / 4)` 个相邻中心。
- `max_seqlen_q`、`max_seqlen_kv` 仍按原 token 计数，KV 最长 1M；
  `sm_scale` 须为有限正值。

`forward` 返回 `(topk_idx, topk_length, topk_lse, idx_lse)`。
TopK ID 仍对应原始 16-token blocks，压缩不减少候选 block 数量。
当前 local block 为最后一个有效选中项。

LSE 按原 token 空间归一化。紧凑模式下，每个中心的指数值乘以其因果可见 token 数（1–4）；
未压缩模式下，每个可见 token 贡献一次。
`idx_lse` 为逐 head LSE；`topk_lse = logsumexp(per_head_selected_lse) - log(16)`，
向 index heads 广播。`ignore_local_block=True` 仅让选中集合的 LSE 排除当前 block，
不改变 indices、lengths 和完整 LSE；空集合返回 `-inf`。用于 KL 时，与非局部 teacher LSE 配对。

`deterministic=True` 固定同设备、同 binary 的 TopK ties 与输出顺序，不改变 score 精度。

独立的 `topk_select` 可直接处理已存储的 FP16 或 FP32 score，无需调用 Indexer GEMM。
FP16 按存储值排序，同分时优先选择较小的 block ID；FP32 保留 FP32 比较精度，
非确定性模式允许在等分候选中选择不同 ID。两条路径均不修改输入 score，
输出索引、长度和 local block 位置遵循与 `forward` 相同的约定。

## 调用

```python
from msa_v2 import indexer

schedule = indexer.prepare_indexer_schedule(
    cu_q,
    cu_kv,
    total_q=qi.shape[0],
    cu_seqlens_ki=cu_ki,
    fragment_indices=fragments,
    use_fp16_score=True,
)
outputs = indexer.forward(
    qi,
    ki_centers,
    cu_seqlens_q=cu_q,
    cu_seqlens_kv=cu_kv,
    cu_seqlens_ki=cu_ki,
    max_seqlen_q=max_q,
    max_seqlen_kv=max_kv,
    sm_scale=128**-0.5,
    fragment_indices=fragments,
    schedule=schedule,
    use_fp16_score=True,
    ignore_local_block=True,
)
```

使用未压缩 KI 时，传入 `ki_tokens`，并在 `prepare_indexer_schedule` 和 `forward` 中
都省略 `cu_seqlens_ki`。接口不会自动压缩或展开 KI；已准备的 schedule 必须匹配输入布局。

两个独立文档长度为 17、67 时，可存放 5、17 个中心：
`cu_kv=[0,17,84]`，`cu_ki=[0,5,22]`。
两个 fragments 共享前缀，分别在 token 33、49 结束时：
`cu_kv=[0,33,49]`，`fragment_indices=[0,0]`，`cu_ki=[0,9,13]`。
两者读取同一中心序列，各自保留对应的因果可见范围。

## Workspace 与 CUDA Graph

紧凑 forward 按每个 query 实际可见的逻辑 KV blocks 存储中间 score 和 block LSE，
每行对齐到 32 个候选；每个候选存一个 score 和一个跨 16 个 index head 合并后的 LSE。
行偏移和全部调度 metadata 均在 GPU 上生成；准备、更新和
forward 不在 host 与 device 之间复制 tensor 数据。

`prepare_indexer_schedule(..., score_capacity=None)` 和
`forward(..., score_capacity=None)` 接受可选非负整数容量，单位为全部 query 合计的
score 元素数，不是字节数，也不包含 head 维。默认 forward 预留
`total_q * align_up(ceil(max_seqlen_kv / 16), 32)` 个元素；block LSE 预留
相同数量的 FP32 元素。实际行布局仍紧凑，未使用容量不属于输出。默认分配可能比原先的精确
分配占用更多显存；调用方若已在 host 知道更紧的上界，可显式传入，无须回读 CUDA metadata。
forward 显式容量必须与 schedule 已设置的容量一致。重新准备 schedule 时保留其显式容量，
除非传入新的容量。未压缩 forward 保留稠密中间布局；独立 TopK 接收二维 score。
显式 `score_capacity` 要求同时提供 `cu_seqlens_ki`。

shape、dtype、device、stride 和 host 参数错误仍立即报告。设备 metadata 非法、compact KI
存储不足、长度上界不一致或 score 容量不足会触发异步 CUDA 设备错误，在后续 CUDA 操作或
同步时报出，不再立即抛出 Python `ValueError`。设备错误会使 CUDA context 失效，须重启
受影响进程。库不会为读取或格式化这些错误而同步。

在 CUDA Graph capture 外准备 schedule 并预热。仅在 metadata 不变时复用；长度、fragment
映射或物理偏移改变时，即使地址不变也须重新准备。存储大小不变时原地更新 buffer；调用方
通过同一 stream 或 event 排序更新和消费。Plan 与 workspace 持有各自 CUDA 存储；并发调用
和 Graph 使用独立可写 workspace。已有 Graph 使用期间不得扩容或重新绑定存储，并须保持
输入、schedule 和 workspace 的生命周期。升级后首次运行会重新编译受影响 kernel，服务上线
或 capture 前须预热。

## 验证

先运行 API、边界与 Graph 检查，再分别验证两种 KI 布局的 smoke 用例：

```bash
python -m pytest tests/training/msa_v2/cute/test_indexer_schedule.py --msa-suite full
python -m pytest tests/training/msa_v2/cute/test_indexer.py --msa-suite full -k "not test_indexer_real_cases"
for ki_layout in token-ki compact-ki; do
    python -m pytest tests/training/msa_v2/cute/test_indexer.py --msa-suite smoke -k "test_indexer_real_cases and $ki_layout"
done
```

完整真实变长矩阵按 KI 布局和 score 精度分别运行。
每组均覆盖全部 1,500 个 workloads 及两种确定性设置：

```bash
for ki_layout in token-ki compact-ki; do
    for score_precision in fp32-score fp16-score; do
        python -m pytest tests/training/msa_v2/cute/test_indexer.py --msa-suite full -k "test_indexer_real_cases and $ki_layout and $score_precision"
    done
done
python -m pytest tests/training/msa_v2/cute/test_topk.py --msa-suite full
```
