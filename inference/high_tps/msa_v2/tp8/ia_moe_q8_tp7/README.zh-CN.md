# TP7 attention + rank 0 独立 indexer

[English](README.md)

单节点 8×B300，bs=1/Q8（SM103，每卡至少 148 SM）。使用
`EngineConfig(world_size=8, attention_parallel="tp7_index1")`。

rank 0 保存完整压缩 KI cache、计算全部 16 个 index head，不保存主模型 attention K cache。
rank 1–7 分别负责 19、19、18、18、18、18、18 个 attention head 和完整 K cache。
八卡均参与 TP8 MoE；TP8 权重只在 plan 阶段收集并重新分片。

router 使用 BF16 激活和门控权重，以 FP32 累加并输出 logits。每个 NVFP4 专家的静态 FC2 输入尺度
`down_input_global[e]` 取自 checkpoint 张量 `experts.{e}.w2.input_global_scale`。准备该向量时，将 checkpoint 中的占位值 1.0 逐元素映射为 16。
MSA 直接使用传入的逐专家向量。若尺度非正、非有限或其 FP32 倒数非有限，`plan()` 会报错。
indexer 将每个块的最大分数以 FP32 乘以 `1/sqrt(128) * log2(e)`，截断至 FP16 有限范围，舍入为 FP16 后进行选择，同分时优先选块 ID 较小者。
attention 以 BF16 保存 split 输出向量，使用 FP32 log-sum-exp（LSE）统计量并以 FP32 合并。

attention 在一个调度中处理两个 head panel。
带 epoch 的选择结果与消费者 ACK 保护缓冲复用。indexer 保留 extended/streaming
长上下文路径，包括 512K 和 1M。

Python `plan/run/close` wrapper 负责调用顺序和 CUDA Graph capture。
lookahead distance ≥2 时，提前计算下一符合条件层的 index，与当前 attention 重叠。
attention 和 indexer 直接消费前一层 MoE 发布的 packet，因此中间层 MoE 不再执行
完整张量物化的 tail；最后一层仍写出完整公开 hidden/output 张量和 capture rows。
每个 rank 返回完整的 BF16 MoE 隐藏状态，以及加上残差后的 BF16 输出。

TP8 和 DCP8 后端继续使用独立的 CUDA 源码目录。
