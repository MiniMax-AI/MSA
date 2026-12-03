# Indexer 正确性与性能测试

[English](README.md)

## 紧凑索引缓存正确性

Q4KV4 和 Q8KV4 使用 16 个 index query head，每个 head 有 128 个通道，共享 1 个 index key head。
每个 16-token 逻辑块使用四个 center（每个 logical
128-token page 为 32 行），使用 Zero LSE，不接收 `alpha`、`beta`。bs=1 Q8KV4 runner
与 TopK 阶段的公开调用测试：

```bash
python -m pytest -q tests/inference/msa_v2/indexer/q8kv4/test_indexer.py
python -m pytest -q tests/inference/msa_v2/indexer/test_runner_lifecycle_cuda.py
python -m pytest -q tests/inference/msa_v2/indexer/test_topk.py
```

在一张独占的 SM100/SM103 上运行这三项紧凑索引缓存的正确性和生命周期测试（`TP=1`）。
Q8 对 Gaussian/clustered 输入检查所有 score 与选择结果，也以
`use_fp16_score=True` 运行，要求等于 FP32 score 一次舍入。生命周期测试运行 Q8KV4
runner 并检查容量复用、所有权与 PDL 输入等待。TopK 选择测试在合成 score 上检查精确选择，覆盖直至 65536 block
（1M KV token）的全部 bitmap 档位、扁平行表与多请求 launch、1 至 64K 行、可见 block
少于 128 的行、score 行 stride 大于 selector 档位的 launch、奇数 query 长度、大量并列以及不参与竞争的位置为 NaN；并以奇数 `q_len`
和短行运行 Q8KV4 runner。辅助 score 校验不将 workspace 变为公开 API。
性能对比使用相同 DSL 版本，并如实记录实际运行的架构和版本。

`q4kv4/test_indexer_paged.py` 中的 Q4KV4 batch indexer 测试还覆盖 32768 block 的
TopK 档位，KV 直至 524288。FP32 与 FP16 score 存储在完整 score 面上对照 FP32 oracle
（关闭 TF32，`atol=rtol=1e-4`，FP16 存储另加半个 FP16 ulp）；FP16 存储须等于 FP32
score 一次舍入，选择须在存储的 score 上精确。FP16 score 的 batch wrapper 还在该档位
运行 decode、verify 与 prefill 混合 batch。
`q8kv4/test_indexer_paged.py` 对 Q8KV4 跑同一档位（FP32 与 FP16 存储对照 FP32 oracle）。
两种格式下，预热后的 batch wrapper `run` 都必须不分配显存、不做 host 同步，并返回同一组
plan 持有的 buffer。
