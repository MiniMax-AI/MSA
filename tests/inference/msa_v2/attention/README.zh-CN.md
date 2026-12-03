# MSA v2 Attention 正确性与性能验证

[English](README.md)

`run_validation.py` 是统一入口，支持 Q8KV8/Q8KV4、正确性/性能、smoke/full，
用独立的 FP32 reference 检查 MSA v2 decode、prefill，并分别测量两条路径。
每次运行选择一种精度。

## Case 与模式

Q8KV4/Q8KV8 正确性和性能分别选择用例：

| 用途 | smoke | full |
| --- | ---: | ---: |
| Prefill 正确性 | 32 | 512 |
| Prefill 性能 | 18 | 128 |
| Decode 正确性 | 96 | 256 |
| Decode 性能 | 2 | 18 |

Prefill 直接使用 `datas/inference` 中 v1 的 correctness/benchmark manifest，保留
原始 BS、Q、KV 和请求顺序。Decode 复用 v1 的 BS、KV 分布和 case seed。Decode 性能 full 覆盖 B=32/64/128，标称 KV 长度为
4,000、5,000、10,000、50,000、100,000、200,000。smoke 使用 B=128，标称 KV 长度为 100,000、200,000。单卡 decode 测试
（`TP=1`）固定 Q=8，未纳入 v1 中 Q=1/2/4/16 的正确性用例。各 smoke 是对应 full 的子集。
页映射、local-block-last 和量化输入采用 v2 的契约，不声称与 v1
输入逐位相同。随机 seed 由命令行 seed、canonical seed 和 case ID 共同派生，
避免固定 Q=8 后重复 shape 变成相同输入。旧的混合 128-case、exhaustive 和 training 输出对齐入口已移除。

- `--mode correctness|performance|both`，默认 `performance`。
- `--workload prefill|decode|all`，默认 `all`。
- `--suite smoke|full`，默认 `full`。
- `both` 分别运行正确性和性能的 case。例如 smoke/all 共 128 个正确性 case、
  20 个性能 case；full/all 分别为 768 和 146。
- `--quick` 只减少性能计时采样，不改变数量或正确性检查。
- `--limit N` 截取每个用途/工作负载组的前 N 项，用于调试，不算完整 suite。
- `--cases FILE` 接受 `bs/q/kv` JSON 数组；必须指定单个 `--mode` 和 `--workload`，
  不允许 `both/all`，避免将一份自定义列表冒充两套正式选择。

## 环境与运行

在仅暴露一张 SM100/SM103 GPU、CuTe DSL >=4.8.1/cu13 的环境中，从仓库根目录运行：

```bash
python tests/inference/msa_v2/attention/run_validation.py \
  --dtype q8kv8 --mode correctness --suite smoke \
  --cache-dir /path/to/cache --output /path/to/correctness.csv

python tests/inference/msa_v2/attention/run_validation.py \
  --dtype q8kv8 --mode performance --suite full --quick \
  --cache-dir /path/to/cache --output /path/to/performance.csv
```

`--workload prefill` 或 `decode` 可单独选择；`--mode both` 可一次运行两套。
`--dtype q8kv4|q8kv8` 默认 `q8kv4`。首次运行会 JIT 编译；缓存按源码、设备和
工具链区分。

可用仓库 Dockerfile 构建基础 CUDA 13.4.3/PyTorch 2.10/cu130 环境：

```bash
docker build -f tests/inference/msa_v2/attention/Dockerfile -t msa-attention-bench:cu134 .
```

CuTe DSL 需 >=4.8.1；同次性能比较固定使用同一版本。
容器中挂载仓库、可写缓存和结果目录，并只暴露已分配的 GPU UUID。

性能用例的两种输入后端都使用合成的 sink/local 分布，块 ID 升序。每个请求从实际前缀长度开始采样。
当前块必选；与最前 16 个及最近 128 个 token 相交的块以 0.9 的概率进入优先候选集。
65,536 个可见 token 时，相邻 query 的目标重合率为 40%。输入生成在计时之外。

默认的 `--input-backend cuda` 在 GPU 上生成 Q/KV。正确性用例覆盖无序历史块。
两种后端都保留变长、请求顺序、离散页映射以及当前块位于最后一个有效位置的约束。
相同 seed 在 CPU 和 CUDA 上生成的张量数值可能不同。

## 正确性

对全部 query、head 和输出元素比较，不抽样。独立 reference 按实际 page table
读取 KV，采用 FP32 QK、softmax、PV，关闭 TF32；FP4 按 E2M1×E4M3 scale 反量化并
舍入为接口使用的 E4M3。Reference 不调用被测 kernel，不对概率或输出额外量化。
这与 v1 部分 reference 模拟 FP8 概率/BF16 中间存储的实现不同；沿用的是 case
数量、分层和以下数值容差。

| 比较 | atol | rtol | 其他要求 |
| --- | ---: | ---: | --- |
| Q8KV8 prefill 输出 | 0.03 | 0.1 | 全部有限 |
| Q8KV4 prefill 输出 | 0.03 | 0.03 | 全部有限 |
| Decode 输出 | 0.05 | 0.05 | 全部有限，整体 cosine ≥ 0.999 |
| Q8KV8 prefill LSE | 0.003 | 0.003 | 全部有效行有限 |

每条路径按上表容差与该 reference 比较，保存 RMSE、最大绝对误差和 cosine。
Q8KV8 prefill 先检查默认执行路径，再单独检查返回 LSE 的公开接口；请求 LSE 会改变
dispatch，因此不能仅靠 LSE 接口的输出证明默认路径正确。未公开 LSE 的接口只验证
公开输出，不声称覆盖内部辅助结果。

full 在首轮运行后 clone 输出，再执行两次 eager 和一次 CUDA Graph replay，
每次先毒化输出，检查完整输出与副本逐位相同；LSE 接口也单独重复检查。
正确性不生成 latency。数值失败保存错误并继续剩余 case，最终非零退出；编译或
运行异常立即保存并停止。API/生命周期专项回归保留在 `test_prefill_api_lifetime.py`。

## 同步检查

Q8KV8 decode 和 prefill 回归覆盖 warp 分工之间的同步、split/head-group 变体、空行及
CUDA Graph 回放。除数值正确性外，还应使用 Compute Sanitizer 检查；普通输出
比较不能验证 barrier 的参与方式：

```bash
compute-sanitizer --tool synccheck --error-exitcode 99 \
  python -m pytest -q \
    tests/inference/msa_v2/attention/q8kv8/gqa128/test_decode_cuda_graph.py \
    tests/inference/msa_v2/attention/q8kv8/gqa128/test_paged_prefill.py
```

修改同步逻辑时，在两个受支持的 CuTe DSL 版本及 SM100/SM103 上验证。
基线存在同样报错不能作为检查通过的依据。

## 性能

性能 case 不执行 reference。默认 5 次 warmup、20 次 timed Graph replay，每个
replay 包含 10 次完整公开调用；`--quick` 改为 2/4/5。显式 `--warmup`、`--replays`、
`--calls-per-replay` 优先。输入准备、plan、编译和 capture 排除在延迟外。

报告每次调用的 median；CV>3% 在 CSV 中标为 `UNSTABLE`，原始测量保留在 JSON，
不参与 Best 比较，最终返回退出码 4。Path 1=decode，
Path 2=prefill；decode 不支持的 Q 显式标记，不能用另一条路径替代。
`Our Best TF` 取两条路径中稳定实测的最高吞吐（可能不同于自动 dispatch）。
有效 FLOPs 为 `2×128×(256+192)×有效 causal KV token 数`。

## 输出与退出码

CSV 每行包含 Test、Workload、Case ID、BS/Q/KV、正确性状态及误差、各路径延迟和吞吐。
真实变长 Q/KV 保留完整有序数组。正确性行的计时列留空，性能行的误差列留空；
unsupported/error 在对应路径标明，不填造假的 0。

同名 `.details.json` 保存环境与源码 hash、case 分组/seed、每条路径数值指标、重复
检查、原始计时样本、CV、各阶段墙钟耗时与错误。`.status.json` 约每分钟更新轻量
进度，`.log` 保存编译/运行日志；完整结果在结束或可捕获失败时写出。

退出码：0 完成；1 生成/编译/运行错误；2 所选工作负载的必要路径缺失；
3 正确性失败；4 测量不稳定；124 单次 GPU 执行超过 30 秒。编译不计入 30 秒执行超时。
仅性能完成不表示精度验收通过。默认只打印开始、每分钟进度及最终简报。

CPU 与 GPU 输入契约测试：

```bash
python -m pytest -q tests/inference/test_attention_benchmark_cli.py \
  tests/inference/test_msa_v2_correctness_cli.py tests/inference/test_msa_v2_input_cases.py
python -m pytest -q tests/inference/test_attention_gpu_inputs.py
```
