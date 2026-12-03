# MSA v2 training benchmark

[English](README.md)

该 benchmark 覆盖 Attention FWD、Attention BWD、Indexer、Indexer TopK select 和
KL backward。默认使用真实 `192K / CP16 / 12 chunks per rank` workload。默认 smoke
运行每个 CP rank 一个 case；full 的 32 个 shape strata 权重合计代表 1500 条真实调用。

Attention FWD/BWD 使用合成的 sink/local 输入。每个 query 最多选 128 个 16-token 块，
当前块必选。与最前 16 个或最近 128 个可见 token 相交的块，以 0.9 的概率进入优先候选集。
历史热点块逐步轮换，相邻 query 的目标重合率随可见长度变化（65,536 个可见 token 时为 40%）。
选中的块 ID 升序输出，当前块位于末尾。采样器在同一文档内经过 CP 跳过的行时继续推进，
在文档边界重置。KL 输入仍为每个 query 独立抽取不重复的历史块。

## 使用方式

```bash
python benchmarks/training/msa_v2/benchmark.py --kernel attention-fwd --output attention-fwd.json
python benchmarks/training/msa_v2/benchmark.py --kernel attention-fwd --case-suite full --return-lse
python benchmarks/training/msa_v2/benchmark.py --kernel attention-fwd --case-suite full --return-lse --ignore-local-block
python benchmarks/training/msa_v2/benchmark.py --kernel attention-bwd
python benchmarks/training/msa_v2/benchmark.py --kernel indexer
python benchmarks/training/msa_v2/benchmark.py --kernel topk-select --use-fp16-score
python benchmarks/training/msa_v2/benchmark.py --kernel kl
```

默认 `--case-suite smoke`；`--case-suite full` 运行正式 32-case selection，
`--benchmark-case-id` 运行一个固定 case，`--case-suite all` 运行所有 rank-local case。
`indexer` 和 `topk-select` 可通过 `--use-fp16-score` 启用 FP16 score specialization。
`attention-fwd` 的 `--return-lse` 计入完整 LSE 输出；再加 `--ignore-local-block`
可比较额外 nonlocal LSE 的开销。两者使用相同 workload，结果中的
`runtime_ms_weighted_mean` 为按真实调用分布加权的耗时。
`topk-select` 的 hot-path 计时不包含 K1、schedule preprocess 或 workspace 分配。
旧人工 workload 只能通过显式参数运行，例如：

```bash
python benchmarks/training/msa_v2/benchmark.py \
  --kernel attention-fwd \
  --synthetic-scenario 128k_cp16
```

## 计时与 FLOPs

输入构造、JIT、metadata 分配和 plan 不进入 hot-path CUDA Event 计时。输出同时保留
preprocess/cold-e2e 指标，并使用 `representative_weight` 计算真实分布的 weighted aggregate。

```text
FWD FLOPs = 2 * (Dqk + Dv) * Hq * sparse_elements
BWD FLOPs = 2 * (3 * Dqk + 2 * Dv) * Hq * sparse_elements
Indexer FLOPs = 2 * Di * Hi * causal_elements
KL FLOPs = 2 * (Dqk * Hq + 3 * Di * Hi) * sparse_elements
```

MSA v2 使用 `Dqk=256`、`Dv=192`、`Di=128`、`Hq=128`、`Hi=16`、
`block_size=16`、`topK=128`。

默认只在终端打印摘要。传入 `--output FILE` 会将摘要和各 case 的结果写入指定的 JSON 文件。
