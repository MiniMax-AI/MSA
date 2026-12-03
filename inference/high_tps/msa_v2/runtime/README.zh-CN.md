# inference.high_tps.msa_v2.runtime

[English](README.md)

M4 checkpoint 在 16 张 SM103（GB300）GPU 上、或单节点 8 张 SM103（B300）GPU 上的解码运行时，每张 GPU 一个进程（`EngineConfig.world_size`，默认 16），支持两种解码模式：

| 模式 | 每一步 | 使用的模块 |
|---|---|---|
| `mtp` | DSpark 投机步：一次 8 token 的 verify 步跑完全部目标层，接受与草稿最长匹配的前缀再加一个目标 token；随后 draft 提交被接受的行，并起草下 7 个 token | 16 rank：`ia_moe_q8_stack`、`head_verify_q8`（`HeadVerifyDecodeTp16Wrapper`）、`dspark_draft`；8 rank：由 `attention_parallel` 选择的层栈、`head_verify_q8`（`HeadVerifyDecodeTp8Wrapper`）、`dspark_draft_tp8` |
| `plain` | 每步一个目标 token（仅 16 rank） | `ia_moe_q1_stack`、`head_draft_q1` |

解码为 greedy。每一步都在 CUDA graph 里。主机只在两次 replay 之间写控制字，每 `burst_steps` 步读回一次产出的 token；所有跨 rank 交换都在 kernel 内部完成。

两种组大小的 MTP verify 步都将设备字 `past_verify[p]` 作为 `past`，将 `max_context` 作为 `past_max`。

八卡 MTP 通过 `EngineConfig.attention_parallel` 选择每层的缓存布局。对按块分片的缓存，16-token 块 `b` 位于 rank `b % 8` 的本地槽 `b // 8`。下表中 `L = EngineConfig.local_blocks`。

| 八卡模式 | Attention K 缓存 | Index K、scale 和原始 key 环形缓冲区 |
| --- | --- | --- |
| `"auto"`（默认）或 `"dcp8"` | 按块分片，每个 rank 为 `[16 L, 1, 256]` | 每个 rank 各持有 K 分片 `[L, 4, 64]`、scale 分片 `[L, 4, 8]` 和完整的环形缓冲区 `[32, 128]` |
| [`"tp8"`](../tp8/ia_moe_q8_tp8/README.zh-CN.md) | 每个 rank 持有完整 K | 与 `"dcp8"` 相同 |
| [`"tp7_index1"`](../tp8/ia_moe_q8_tp7/README.zh-CN.md) | rank 1–7 各持有完整 K | 仅 rank 0 持有完整 index K、scale 和环形缓冲区 |

所有 M4 High-TPS 模块均要求 CUDA Toolkit 13.4 或更高版本，包括 TP16 和全部 8-rank 模式。16 rank 时，rank 0 持有 index 缓存和环形缓冲区，rank 1–15 各持有完整 attention K。

## 用法

在 `torchrun` 下以 `world_size` 个进程运行，并已初始化 NCCL 进程组；`weights_dir` 为同一组大小的预切分：

```python
from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig, GenerationConfig, PreshardedWeights

world_size = 16  # 单节点 8 x B300 时为 8（仅 MTP 模式）
cfg = EngineConfig(mode="mtp", max_context=16384, world_size=world_size)
engine = DecodeEngine(cfg, rank, device)
engine.plan(PreshardedWeights(weights_dir, rank, device, cfg.model, draft_dir=draft_dir, world_size=world_size, index_rank=cfg.index_rank))  # 集合操作
engine.capture()                                                                                                  # 集合操作
out = engine.generate(prompt_ids, GenerationConfig(max_new_tokens=512, eos_token_ids=(200020,)))
out.token_ids, out.accept_lengths
engine.close()                                                                                                    # 集合操作
```

- `EngineConfig`
  - `mode`：`"mtp"` 或 `"plain"`。
  - `max_context`：最大位置，即 prompt 与生成 token 之和。
  - `burst_steps`：两次主机读回之间的解码步数。
  - `model`：一个 `ModelConfig`，默认值即 M4 模型。
  - `world_size`：16（默认）或 8；`"plain"` 配 8 时抛出 `ValueError`。
  - `index_rank`（仅 16 rank，默认 0）：负责每层 index 的进程。进程 `r` 担任逻辑 rank `(r - index_rank) % 16`（0 为 index，1..15 为注意力头）；它的 cache 和各层权重都按逻辑 rank 取，`PreshardedWeights(..., index_rank=)` 读取逻辑 rank 的层文件。
- `GenerationConfig`
  - `max_new_tokens`：计入所有生成的 token，包括 prefill 产出的那一个。
  - `eos_token_ids`：最多 8 个停止 token。
  - `ignore_eos`。
  - `acceptance`（仅 MTP 模式）：一个 `AcceptancePolicy`，其 `accept_length(step)` 固定解码第 `step` 步的 verify 步接受多少行（1 到 8；0 表示保持 greedy 接受）。此时产出的 token 是目标模型对这些行的预测。
- `prefill(prompt)` 返回第一个生成的 token。`decode(gen)` 每次读回产出一个 `Burst`，包含保留的 token 和每步的接受长度。`generate()` 两者都做。
- 一个 engine 只服务一种模式。在同一进程里同时规划两种模式，显存放不下。

## 权重

`PreshardedWeights(weights_dir, rank, device, model, draft_dir=None, world_size=16, index_rank=0)` 读取目标 checkpoint 对某一组的预切分（下表形状为 16 rank；8 rank 时专家切片为 640 列、lm_head 分片为 25008 行，每个 rank 都带自己 16 个头的 attention 张量与自己两个 index 头的 index 张量，稠密 FFN 层以 4 个专家而非 384 个提供）。`python -m inference.high_tps.msa_v2.runtime.preshard --src <16 rank 目录> --dst <8 rank 目录>` 把 16 rank 预切分转换为 8 rank 预切分（rank `2 r`、`2 r + 1` 的专家、共享专家与 dense 切片合并；attention 头按每 rank 16 个重切；index 头每 rank 两个；lm_head 分片拼接）：

| 文件 | 内容 |
|---|---|
| `layerLL/rankRR.safetensors` | `ia.<name>`：第 `LL` 层 attention 半层给 rank `RR` 的 plan 张量（rank 0 为 indexer 张量，rank 1..15 为 attention 张量）；`moe.<name>`（稀疏层）：其 MoE 半层的 `norm_weight`、`router`、`bias` 与 MXFP8 共享专家（`sh_gate_up`、`sh_gate_up_scales`、`sh_down`、`sh_down_scales`） |
| `layerLL/nvmoe_rankRR.safetensors` | 稀疏层（`ModelConfig.dense_ffn_layers` 之外的所有层）：第 `LL` 层给 rank `RR` 的 NVFP4 路由专家，为 checkpoint 张量在中间维 `[320 RR, 320 RR + 320)` 上的字节切片：`moe.gate_up` uint8 [384, 640, 3584]（行 `[gate 切片; up 切片]`）与 `moe.down` uint8 [384, 7168, 160]，每字节两个 E2M1 码；二者的 E4M3 块尺度 `moe.gate_up_scales` uint8 [384, 640, 448] 与 `moe.down_scales` uint8 [384, 7168, 20]，每 16 个元素一个；`moe.gate_up_global` / `moe.down_global` FP32 [384]，每个专家 gate 与 up 的全局尺度、down 的全局尺度（在每个 rank 上复制）。加载器以 `gate_up_fp4`、`gate_up_fp4_scales`、`down_fp4`、`down_fp4_scales`、`gate_up_global`、`down_global` 之名提供。16 rank 时文件还可带 `moe.down_input_global` FP32 [384]（每个专家 down 投影输入的 checkpoint 静态编码尺度 `w2.input_global_scale`），以 `down_input_global` 之名提供；缺少该键时加载器对每个专家使用 16.0，并记录一次告警 |
| `layerLL/dmoe_rankRR.safetensors` | 带稠密 FFN 的层（`ModelConfig.dense_ffn_layers`）：`norm_weight` 以及切成最多 4 个专家形状小块的稠密 FFN（`gate_up`、`gate_up_scales`、`down`、`down_scales`）；加载器把它们当作路由偏置为 1、router 权重为 0 的专家来服务 |
| `head/rankRR.safetensors` | `lm_head_shard`（第 `[12504 RR, 12504 RR + 12504)` 行）、`norm_gamma` |
| `common.safetensors` | `embed_table` |

缺少上表所列的必需 `moe.*` 键时，读取器抛出 `ValueError` 并给出文件路径。若 `nvmoe_rankRR` 包含
`moe.down_input_global`（每个专家一个 FP32 FC2 输入尺度），读取器会一并加载。TP7 的 NVFP4 层需要这个向量。
转换器会检查源分片中的副本是否一致，并将向量复制到每个输出 rank。

张量名和布局遵循上表所列各模块的 `plan()` 约定（NVFP4 张量见 [`ia_moe_q8_stack/README.zh-CN.md`](../tp16/ia_moe_q8_stack/README.zh-CN.md)，"NVFP4 路由专家"）。MTP 模式还需要 DSpark draft checkpoint（`draft_dir`：`config.json`、`model.safetensors.index.json` 及其 safetensors 文件）。任何实现了 `WeightSource` 各方法的对象都可以替代 `PreshardedWeights`。读取 safetensors 文件需要安装 `runtime` extra。

## 约束

- 每个进程运行期间独占其 GPU。
- `plan()`、`capture()`、`close()` 是集合操作。每个 rank 以相同顺序跑相同的请求。
- `prompt + max_new_tokens` 必须放得进 `max_context`。
- 8 rank：单节点内以 NVLink 互联的 8 张 SM103（B300）GPU（之间用 CUDA IPC），每张至少 148 个 SM。
- plain 和 MTP 均要求引擎与预分片读取器的 `world_size` 和 `index_rank` 一致，配置不匹配时会在逐层 plan 之前抛出 `ValueError`。
- 组大小：MTP 模式下，若 `EngineConfig.world_size` 与默认进程组的大小不同，或（对 `PreshardedWeights`）与其 `world_size` 不同，`DecodeEngine.plan()` 在规划任何模块之前抛出 `ValueError`；各模块的 `plan()` 还会再检查一次组大小。

## 验证

### 使用合成权重验证 TP16 解码

两个测试都在内存中生成权重，无需 checkpoint 或 TP16 预分片。普通解码测试使用四层目标模型。MTP 测试使用六层目标模型，同时生成 DSpark 草稿模型的权重。每个测试都将 runtime 输出的 token 与使用相同权重、由主机逐步执行的参考实现逐个比对。

在可以独占 16 张 SM103 GPU 的单机上，从仓库根目录依次运行以下命令。

```bash
torchrun --standalone --nproc-per-node=16 -m pytest \
  tests/inference/high_tps/msa_v2/test_runtime_tp16.py --high-tps-perf -q

torchrun --standalone --nproc-per-node=16 -m pytest \
  tests/inference/high_tps/msa_v2/test_runtime_mtp_tp16.py --high-tps-perf -q
```

多节点运行时，请按[分布式启动说明](../../../../tests/inference/high_tps/msa_v2/README.zh-CN.md)配置 `torchrun`，沿用上面的测试路径和 pytest 参数。

### TP8 与 CPU 测试

```bash
torchrun --standalone --nproc-per-node=8 -m pytest tests/inference/high_tps/msa_v2 -k runtime --high-tps-perf --high-tps-world 8 -q
pytest tests/inference/high_tps/msa_v2/test_runtime_weights.py -q
pytest tests/inference/high_tps/msa_v2/test_runtime_tp8.py tests/inference/high_tps/msa_v2/test_runtime_preshard_tp8.py -q
```

8 rank 组的两个 CPU 测试模块覆盖其配置、cache 布局、预切分读取与转换，以及 MTP 步在模块桩上的 plan 与验证 launch；`test_runtime_mtp_tp8.py` 在单节点 8 GPU 上端到端运行 MTP 模式。

真实权重下的吞吐：`benchmarks/inference/high_tps/msa_v2/runtime/benchmark.py`（作业的 world size 选择进程组）。
