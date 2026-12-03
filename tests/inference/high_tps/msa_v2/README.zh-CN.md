# High-TPS 解码测试（16 与 8 rank）

[English](README.md)

`inference.high_tps.msa_v2` 的测试：覆盖 M4 模型（注意力、稠密 FFN 与共享专家为 MXFP8，稀疏层的路由专家为 NVFP4）的十七个解码模块与解码
runtime，两种拓扑都包括：16 张 GPU 上的 TP16 与单节点 8 张 GPU 上的 DCP8 + TP8。所服务的模型、解码步与模块一览定义见
`inference/high_tps/msa_v2/E2E_DEFINITIONS.zh-CN.md`。16 rank kernel 在 GB300（SM103，16 张 GPU，以 4 节点 x 4 GPU 通过 IMEX fabric 互联）上开发并
验证，8 rank kernel 在单节点 8 张 B300（SM103）上开发并验证；B200 / SM100 未验证。因此分布式测试只在每个 rank 都位于 SM103 设备时运行。

## 测试内容

TP16 测试在 16 rank 的 `torch.distributed` 作业中运行，每张 GPU 一个 pytest 进程，并带有 `high_tps_perf` 标记。8 rank 的 GPU 测试（带同一标记的 `*_tp8*.py`）在单节点 8 rank 作业中运行。`*_pack.py` 测试与 8 rank runtime 的 CPU 测试在单进程中仅用 CPU 运行。

### 模块计时与一致性测试（`*_tp16_perf.py`）

- `test_indexer_attention_tp16_perf.py`：对每个历史长度 `P`（取值
  `{0, 2047, 2048, 4096, 8191, 16384, 20479, 196608}`，cache 容量 `P + 15`），每个 rank 规划 8 组
  相互独立的合成权重，每组配有自己的解码步输入与 KV cache，先逐组以 eager 方式运行并检查输出，
  再测量两项指标（见"输出"）：主指标为一个包含 128 次连续 `run()` 调用、按 `i % 8` 轮转 8 组
  权重与 cache 的 CUDA Graph 的稳态单次调用延迟；次指标为只含一次 `run()` 的 graph 轮转回放的
  单次 launch 耗时。rank 0 为每个 `P` 打印绝对微秒数。
- `test_indexer_attention_q1_tp16_perf.py`：对单 token 的 Indexer + Attention 层
  （`inference.high_tps.msa_v2.tp16.indexer_attention_q1`，[1, 7168] 输入，每次调用向 cache 追加一行）按同一组 `P`
  加上 indexer 的 kernel 镜像边界（4863 / 4864、9727 / 9728、19455 / 19456、65519 / 65520）执行相同流程。
  另有仅 eager 的检查：一次 `run()` 的捕获 launch graph、force 窗口边界、精确并列索引分数的 fixture，以及
  `test_indexer_attention_draft_step_multiwave_image_short_rows`：以 cache 容量 33039（`past_max` 33024，
  多 wave indexer 镜像）做一次 plan，用设备张量形式的 `past` 在 `P` 取 {2048, 4096, 8192, 12288, 16384, 18432,
  19455, 19456, 20480} 时运行（每个 `P` 180 s 期限），其输出必须与同一 `P` 的 int 形式调用逐位一致。
- `test_moe_mxfp8_q1_tp16_perf.py`：对单 token MoE 层（`inference.high_tps.msa_v2.tp16.moe_mxfp8_q1`，
  [1, 7168] 输入）逐 fixture 情形执行相同流程：高斯输入与权重、全零 token 行、gate / up 尺度放大四倍（激活截断生效）、
  token 行缩放 2^-40、每第四个 MXFP8 权重组为零、由选择偏置强制的四个专家、两个逐字节相同专家之间的精确路由并列
  （较小 id 必须胜出），以及输入行中 2^41 的尖峰外加饱和权重码与最小尺度字节；后三种情形的设计路由会与 `route_ids` 核对。
- `test_moe_mxfp8_q8_tp16_perf.py`：对 8 token MoE 层（`inference.high_tps.msa_v2.tp16.moe_mxfp8_q8`，[8, 7168] 输入；8 组权重轮转）
  逐 fixture 情形执行相同流程：高斯输入与权重、全零 token 行（其 `hidden_states` 行必须为零）、gate / up 尺度放大四倍
  （激活截断生效）、token 行缩放 2^-40、每第四个 MXFP8 权重组为零、所有 token 选中同样四个专家、较小专家 id 必须胜出的
  精确路由并列，以及饱和 E4M3 码与最小尺度字节外加 2^41 的输入尖峰；设计情形会按设计检查 `route_ids`，每种情形还会
  检查 `run()` 在任何 launch 之前拒绝其他权重页格式的 plan 回执以及 16 字节未对齐的输出视图。其调用使用普通 launch 形式
  （`programmatic=False`）：这里一次 MoE 调用紧跟另一次 MoE 调用，而模块默认的 launch 形式面向同一层的注意力节点。
- `test_dense_attention_q8_tp16_perf.py`：对稠密注意力层（`inference.high_tps.msa_v2.tp16.dense_attention_q8`，
  [8, 7168] 输入，每个 rank 一份 K cache 与一份 V cache 副本）按 Indexer + Attention 测试的流程执行，
  历史长度为同一组 `P` 外加 37880 / 37881（两种注意力主体的分界）；`xq` / `xq_scales` 也被检查为跨 rank 逐字节一致，
  并且设备可读的 `past` 形式（int32 `[1]` 张量 + `past_max`）在每个历史长度下必须逐字节复现 int 形式的输出与 cache。
- `test_dense_attention_q1_tp16_perf.py`：对单 token 稠密注意力层（`inference.high_tps.msa_v2.tp16.dense_attention_q1`，
  [1, 7168] 输入，每次调用向 K 与 V cache 各追加一行）按 Indexer + Attention 的历史长度外加 37887 / 37888（单 token kernel
  两种注意力主体的分界）执行相同流程；`xq` / `xq_scales` 被检查为跨 rank 逐字节一致，设备可读的 `past` 形式必须在每个历史
  长度下逐字节复现 int 形式的输出与 cache。
- `test_dense_mlp_q8_tp16_perf.py`：对稠密 MLP 层（`inference.high_tps.msa_v2.tp16.dense_mlp_q8`，[8, 7168] 输入）按 8 token MoE 测试的
  流程逐 fixture 情形执行：高斯输入与权重、全零 token 行、gate / up 尺度放大四倍（激活截断生效）、token 行缩放
  2^-40，以及每第四个 MXFP8 权重组为零。
- `test_dense_mlp_q1_tp16_perf.py`：对单 token 稠密 MLP 层（`inference.high_tps.msa_v2.tp16.dense_mlp_q1`，[1, 7168] 输入）按稠密
  MLP 测试的流程在这一行上逐 fixture 情形执行。
- `test_head_verify_q8_tp16_perf.py`：对验证步 head（`inference.high_tps.msa_v2.head_verify_q8`，[8, 7168] 输入外加 8 个草稿 token 与接受覆盖值；
  8 组 lm_head 分片轮转）逐 fixture 情形执行相同流程。各情形在 lm_head 中植入行使每行的 argmax 已知（全部行植入且接受 4 个
  草稿；不接受草稿；接受全部草稿；若干 id 上的精确 logit 并列、较小 id 必须胜出；自然 logits；接受覆盖值 8 与 3；全零行与
  缩放 2^-40 的行），并检查 `target_predict` / `top_logit` 与植入设计一致、`accept_len` 满足基于 kernel 自身 id 的接受规则、
  `hidden_norm` 与 BF16 RMSNorm 参考在一个 BF16 舍入步之内。
- `test_head_draft_q1_tp16_perf.py`：对单行 head（`inference.high_tps.msa_v2.tp16.head_draft_q1`，[8, 7168] 输入行、全零 residual 行与
  int32 设备字 `row_sel`；8 组 lm_head 分片轮转）逐 fixture 情形执行相同流程。各情形在 lm_head 中植入行使每个输入行的
  argmax 已知（全部行植入且 `row_sel = 1 + seed mod 8`、`row_sel = 8`、`row_sel = 1`；较小 id 必须胜出的精确 logit 并列；
  自然 logits；被选中的行全零外加缩放 2^-40 的行），并按被选中行的植入检查 `token` / `top_logit`、按 BF16 RMSNorm 参考在
  一个 BF16 舍入步之内检查 `hidden_norm`；每个情形通过设备字把 `row_sel` 扫过 8 行（eager 调用与改字后回放的捕获
  graph）。另一个测试把一个 plan 状态连续回放 1024 次（1024 次调用的 graph、单次调用的 graph 回放 1024 次），要求输出
  与 eager 调用逐字节一致。
- `test_nextn_glue_q8_tp16_perf.py`：对 NextN 胶合层（`inference.high_tps.msa_v2.tp16.nextn_glue_q8`，int32 [8] id、[8, 7168] hidden 行与
  int64 [8] 位置；8 组 eh_proj 切片轮转，embedding 表与两个 Gemma 权重共享）在两种表大小（200064 与 4096 行）下逐 fixture
  情形执行相同流程：高斯 fixture；表的首 / 末行与重复 id；两行位置为 0；全零 hidden 行与缩放 2^-40 的行；每第 7 / 11 个
  通道上 `1 + gamma` 恰为零。`h` 与同一计算的 FP32 torch 参考比较：每个元素等于参考值或其两个 BF16 相邻值之一，
  或与参考值之差不超过该行 RMS 的 2^-10；打印不一致元素的个数。
- `test_nextn_glue_q1_tp16_perf.py`：对单行 NextN 胶合层（`inference.high_tps.msa_v2.tp16.nextn_glue_q1`，int32 [1] id、
  [1, 7168] hidden 行与 int64 [1] 位置；8 组 eh_proj 切片轮转，embedding 表与两个 Gemma 权重共享）在两种表大小下
  对这一行逐 fixture 情形执行相同流程：高斯 fixture；表末行作为 id；位置为 0 的行；全零 hidden 行；每第 7 / 11 个
  通道上 `1 + gamma` 恰为零。`h` 与同一 FP32 torch 参考按同一带宽比较。

### 权重页布局测试（`*_pack.py`，仅 CPU）

- `test_dense_attention_q1_pack.py`：单 token 稠密注意力的 `plan()` 对 Q / K / V 投影行与输出投影
  施加的无损权重页布局（`common.mxfp8_page_payload_source` / `mxfp8_page_scale_source`）：载荷映射是权重字节的双射，按该映射
  打包再解包逐字节还原每个载荷与尺度字节，每个页字节恰为 kernel 片段公式寻址的元素，各页族的大小与模块一致。
- `test_dense_mlp_q1_pack.py`：单 token 稠密 MLP 的权重页布局（8 个 gate 通道与同样 8 个 up 通道交错的 gate / up tile、
  32 行的 down 页、以其 2 的幂的精确 BF16 位模式存放的尺度字节）：双射、逐字节往返、尺度编码的精确性与单射性、片段公式，
  以及页族大小。
- `test_head_draft_q1_pack.py`：单行 head 的 `plan()` 对 lm_head 分片施加的无损权重页布局
  （`common.head_draft_page_source_blocks`）：块映射是 12504 x 7168 分片 16 字节块的双射，按该映射打包再解包逐字节还原，
  kernel 读取的每个 `ldmatrix.x4` 寄存器（基础 tile 与四行尾部任务）恰为预期行与 K 上的 tensor core A 片段。
- `test_nextn_glue_q8_pack.py`：NextN 胶合层 `plan()` 对 eh_proj 切片施加的无损权重页布局
  （`common.nextn_glue_page_source_index`）：索引映射是 448 x 14336 个元素的双射，按该映射打包再解包逐字节还原，
  kernel 读取的每个 32 字节向量恰为预期行与 K 上的 tensor core A 片段。
- `test_nextn_glue_q1_pack.py`：单行 NextN 胶合层的权重页布局（`common.nextn_glue_draft_page_source_index`；
  16 行 x 448 K 的页）：双射、逐字节往返，以及 kernel 读取的每个 16 字节向量恰为预期行与 K 上的 tensor core A 片段。

### Stack、草稿与 runtime 测试

- `test_ia_moe_q8_stack_tp16.py`：8 token 稀疏层 stack（`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack`）的 MXFP8 路由专家层对照其逐层组合。
  每项检查从相同的输入与 cache 出发把同一组层运行两次：一次对每层依次调用 `indexer_attention` 与 `moe_mxfp8_q8`
  （每个 MoE 使用默认的 programmatic launch，索引前瞻残差环按解码步的方式在层间传递），一次为一次 stack 调用。
  最后一层的输出、每个环槽、每个捕获行 `aux` 以及每层原地更新的 cache 必须在每个 rank 上逐字节一致。两种前瞻来源都被覆盖
  （`attn`：环中传递每层的注意力残差；`ffn`：环中传递每层 MoE 的 `residual_out`，捕获行接收所列层之后的残差流）。历史长度覆盖
  rank 0 indexer 的每种镜像；另有检查覆盖关闭前瞻的形式、逐层前瞻组合、CUDA Graph 回放以及设备张量形式的 `past`。
- `test_ia_moe_q1_stack_tp16.py`：对单 token stack（`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack`）的 MXFP8 路由专家层做同样的对照，参考为每层
  依次调用 `indexer_attention_q1` 与 `moe_mxfp8_q1`：最后一层的输出、每个环槽以及每层原地更新的 cache 在每个 rank 上逐字节一致，历史长度
  覆盖 rank 0 indexer 的每种镜像，另覆盖关闭前瞻的形式、逐层前瞻标志、CUDA Graph 回放以及设备张量形式的 `past`。
- `test_ia_moe_q8_stack_nvfp4_tp16.py` 与 `moe_nvfp4_reference.py`：8 token stack（`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack`）中带 NVFP4
  路由专家的稀疏层。每个情形规划一个最后一层带 NVFP4 路由专家的 stack，把它的各次调用以 eager 与 CUDA Graph 重放（从同一环与 cache 出发）各运行一次，
  并把每次调用最后一层的 MoE 半层与在该层自身输入（stack 的 `attn_out` 与该层的注意力残差）上求值的 torch 参考比较：`residual_out` 与 `route_ids`
  精确一致；`hidden_states` 与 `output` 每个元素与参考之差不超过其加数的 8 个 BF16 末位单位、相差超过一个单位的元素不超过千分之一、每行的相对 L2
  误差不超过 2 x 10^-3；所有 rank 输出相同；graph 重放与 eager 调用逐字节一致。情形包括：单个 NVFP4 层，历史长度 2048 与 65520；MXFP8 与 NVFP4 层
  在一次四层调用中交替、前瞻距离 2，历史长度 2048 与 19456；所服务模型的层链在 runtime 的前瞻来源 `ffn` 下（一个稠密 FFN 形式的层之后接三个
  NVFP4 层，前瞻距离 2，环中传递 MoE 的 `residual_out` 行），历史长度 2048 与 19456；以及同一个已规划的两层 NVFP4 stack 的两次连续调用，输入不同，
  历史长度 2048 与 2053。参考以精确求和再舍入到 FP32 的方式实现文档规定的 NVFP4 运算（按 token 与按专家的量化、FP32 的 gate / up、`h` 的 BF16
  舍入、rank 部分和的 FP32 求和、FP32 的合并），因此 kernel 与它的差别只来自 FP32 累加顺序。
- `test_ia_moe_q1_stack_nvfp4_tp16.py`：对单 token stack（`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack`）做同样的情形与检查；其两次连续调用为历史长度
  2048 与 2049 的两个解码步。
- `test_ia_moe_q8_dcp8_tp8.py` 与 `ia_moe_q8_dcp8_reference.py`、`ia_moe_q8_dcp8_inspection.py`（8 rank）：DCP8 + TP8 稀疏层 stack
  （`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8`）对照独立的 torch 参考（同一份量化权重上的 FP32 / FP64）。两个已规划的 stack（前瞻来源 `attn`：一个
  NVFP4 层与一个四专家 MXFP8 形式的稠密 FFN 层；来源 `ffn`：一个不带前瞻的稠密 FFN 层与两个 NVFP4 层，带捕获行）每个情形运行一次或两次连续的验证步，每
  次调用的每一层都在每个 rank 上以该层自身的输入检查。逐层的选块结果与中间量由一个只含 host 代码的测试扩展（`_ia_moe_q8_dcp8_inspection.cpp`，用模块的
  ABI 头文件构建；一层的 arena 取自模块发射该层时的参数块）从本 rank 的 arena 读出。index 半层：index 输入图像与 MXFP8 规则逐位一致，index 投影行与精
  确投影一致（BF16 差一个单位只允许出现在经证书确认的舍入中点），Q 记录与 kernel 投影行的 NVFP4 编码逐位一致，选块记录与由该 Q 图像和 index cache 算出
  的选块精确一致（带 force 窗口、按（key 降序，块 id 升序）的 top-128，dense 分支则为全部可见块），各 rank 槽表的并集也一致；本步的原始 index K 行与
  owner 压缩出的块逐位一致。attention 半层：注意力输出行与精确 softmax golden 的相对 L2 误差不超过 3%，与 kernel item 数值仿真（每个 rank 的输出投影部
  分和按 reduce-scatter 记录携带的形式舍入为 BF16）的相对 L2 误差不超过 0.3%；本步的 K 行每层至多 8 个元素与 golden 差一个 E4M3 码；随后在 kernel 自身
  的中间量上逐段检查，使只涉及一个 token、一个 head 组的缺陷在出错的那一段报出：Q all-gather 行；每个 item 的 BF16 输出与 log2-sum-exp 对照以 kernel
  的 Q 行与 K 行算出的精确 item；COMBINE 输出图像对照 kernel 各 item 的精确合并；输出投影部分和对照 kernel 的 O 图像与 Wo 的精确乘积（每个元素都须是精
  确值 FP32 带内某个值的舍入）；owner 对 reduce-scatter 记录的求和逐位一致。MoE 半层分两级：kernel 的归一化统计量与 torch 相差不超过 8 个 FP32 ulp、专
  家激活与精确值相差不超过 3 个 BF16 单位，然后 hidden 行（每层的 all-gather 包，最后一层的输出张量）对照以 kernel 自身统计量与激活求值的参考，满足上
  面 NVFP4 stack 测试的门限；`residual_out` 与 `route_ids` 精确一致。其余 cache 行不变。历史长度覆盖 dense 分支（0、2040）、其门槛（2041、2048）、4092
  与 131068 处的 block / rank / 本地 slot 边界，以及 65528、131070（随机分数：128K 处按分数选块）、131072 和 1048572（rank 的槽分两半选择），index
  cache 含并列行与全零两种（每种都在第 128 块处截断一组相等的 key），force 窗口取 (1, 9)、(0, 1)、(3, 5) 与 (64, 64)。最后一个测试只在一个 rank 上让
  `plan()` 失败（rank 3 的张量形状错误），检查所有 rank 一起报错，随后在同一进程组上正常 plan、运行并 close。
- `test_dspark_draft_tp16.py` 与 `dspark_reference.py`：DSpark 草稿（`inference.high_tps.msa_v2.tp16.dspark_draft`）对照草稿模型的独立
  PyTorch 参考（`dspark_reference.py`）：草稿输出与 logits 在固定容差之内，凡参考 top-2 间隔足够安全之处草稿 id 精确一致，
  `commit` + `draft` 调用与设备常驻的 `run_step` 结果一致，16 个 rank 上结果相同且多次运行结果相同。
- `test_runtime_step_control.py`：runtime 的设备步控制（embedding gather 与控制字）在至少 1000 组随机控制字上对照同一规则的
  Python 镜像。
- `test_runtime_weights.py`：预分片读取器（`PreshardedWeights`：稀疏层的 NVFP4 路由专家分片与稠密 FFN 文件、缺键 `moe.*` 文件的拒绝）、第 0..3 层
  稠密 FFN 展开为 MoE 专家、prefill 分块调度、草稿配置与 checkpoint 读取器（`DraftConfig`、`DraftCheckpoint`）、runtime 配置的默认值与校验
  （`ModelConfig`、`EngineConfig`、`GenerationConfig`），以及 RoPE 表。
- `test_runtime_tp16.py` 与 `runtime_reference.py`：在合成的 4 层模型（两个稠密 FFN 层、两个带 NVFP4 路由专家的稀疏层）上，对照 `DecodeEngine`
  普通模式与 host 驱动的解码（分别 plan 的 `ia_moe_q1_stack` 与 `head_draft_q1`），覆盖不满一个 burst 的结尾、停止 token、同一引擎上的第二个请求、
  确定性与 16 rank 一致。
- `test_runtime_mtp_tp16.py` 与 `runtime_reference.py`：在合成的 6 层模型（两个稠密 FFN 层、四个带 NVFP4 路由专家的稀疏层）上，对照 MTP 模式与分别
  plan 的 `ia_moe_q8_stack`、`head_verify_q8` 与 `dspark_draft` 组成的 host 驱动投机解码，覆盖所有 prefill 形态、强制接受长度 1..8、停止 token、
  第二个请求、确定性与 16 rank 一致。

### 8 rank 测试（`*_tp8*.py`）

- `test_ia_moe_q8_dcp8_tp8.py`：8 rank 稀疏层 stack（`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8`）对照 torch 参考，覆盖长上下文稀疏路径（跨 rank 合并的
  块选择）与 MoE 半层：每个 token 选中的索引块集合与参考精确一致，注意力与 MoE 输出在测试写明的容差之内。
- `test_head_verify_q8_tp8_perf.py`：验证 head 的 8 rank 类（`HeadVerifyDecodeTp8Wrapper`，每个 rank 25008 行 lm_head）。16 rank 测试的每个 fixture
  情形都在此运行，另加一个情形：把每行植入在分片顶部附近，并在分片边界处制造 id 并列（一个 rank 的最后一个 id 对下一个 rank 的第一个 id、词表最后两个
  id）。16 rank 测试的检查都适用，并且每个情形还与基于 kernel 自身归一化行计算的 torch argmax 参考比较：kernel 选出的值必须在参考最大值的两个 BF16 单位
  之内，并且只要参考对次大值的间隔超过这一范围，选出的 id 就必须与参考一致。计时指标同 16 rank 测试。
- `test_dspark_draft_tp8.py` 与 `dspark_reference.py`：8 rank 草稿（`inference.high_tps.msa_v2.tp8.dspark_draft_tp8`）对照按 8 路切分的 PyTorch 参考，
  检查项同 `test_dspark_draft_tp16.py`：提交的上下文 K / V、final norm 后的行与 markov 选择对照参考，设备常驻步与 host 驱动的 `commit` + `draft` 逐位
  一致，8 个 rank 上输出逐字节一致，重复草拟结果逐位可复现。
- `test_runtime_mtp_tp8.py` 与 `runtime_reference.py`：`EngineConfig(world_size=8)` 下的 MTP 模式（引擎以按块切分的 cache 规划 `ia_moe_q8_dcp8`、
  `HeadVerifyDecodeTp8Wrapper` 与 `dspark_draft_tp8`），使用 `test_runtime_mtp_tp16.py` 的合成 6 层模型，对照由同样模块另行规划的实例组成的 host 驱动
  投机解码：覆盖所有 prefill 形态、强制接受长度 1..8、停止 token、第二个请求、确定性与 8 rank 一致。
- `test_runtime_tp8.py`（CPU）：8 rank 的配置（`world_size=8`、本地块槽、无普通模式）、两种组的逐层 cache 分配、8 rank 目录上的预切分读取（每个 rank
  都有 index 张量、640 列的稠密 FFN 小块）、两种组的层 stack 查找，以及 MTP 步在层 stack、head 与草稿替身上的 plan 与验证 launch。
- `test_runtime_preshard_tp8.py`（CPU）：在小型合成分片上验证 16 rank 到 8 rank 的预切分转换（注意力头重新组装并按每 rank 16 个切分、每 rank 两个
  索引头、专家 / 共享专家 / 稠密 FFN 切片合并为 640 列、lm_head 分片拼接、复制的张量必须一致），以及一个玩具目录经 `convert` 与 8 rank 预切分读取器的往返。
- `test_head_verify_q8_tp8_batch.py`：批量验证 head（`inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch`，每次调用 2 .. 64 个请求、每请求 8 行），
  使用三组权重（高斯行；在 GEMM tile、跨 CTA 拆分的 tile 与分片边界处植入的精确并列和近似并列；整体负偏移的行）。64 个请求的调用对照基于 kernel 自身
  归一化行的 FP64 参考（选出的值在最大值的两个 BF16 单位之内，间隔明确时 id 必须一致；`top_logit` 在一个 BF16 单位之内；接受规则；norm 范围；所有 rank
  逐字节一致）；每个请求数 B = 2 .. 64（随机请求 id 与顺序，eager 与 CUDA graph）都必须逐位复现各请求在该调用中的行。
- `test_dspark_draft_tp8_batch.py` 与 `dspark_reference.py`：批量草稿（`inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch`，每步最多 64 个请求，
  每个请求 2048 行的上下文环）：单个请求的 host 驱动 commit 与 draft 对照 PyTorch 参考（在环窗口上做 `test_dspark_draft_tp8.py` 的检查）；随后对每个
  B = 2 .. 64，按置换后的请求表运行的设备常驻步必须与每个请求自己的 host 驱动 commit + draft 逐位一致（id、final 行、草稿 token、上下文行）。plan 参数
  检查在 CPU 上运行。
- `test_tp7_batch_*.py`（CPU）：多请求 TP7 stack（`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch`）：请求表与分页布局模型、冻结头文件的 ABI、
  请求数分段、小形状上的注意力 / 索引 / MoE 参考与门限，以及 MoE kernel 的源码级规则。stack 的 8 GPU 检查是 torchrun 入口：`tp7_batch_validation.py`
  （整个 stack）、`tp7_batch_attn_check.py`（单个注意力层，rank 0 用替身）、`tp7_batch_moe_check.py`（单独的 MoE 层）与
  `tp7_batch_indexer_overlap.py`（rank 0 的 index -> MoE 链）；它们仅供测试的 host 与 CUDA 单元放在本目录的 `tp8/ia_moe_q8_tp7_batch/csrc/` 下
  （由 `tp7_batch_test_ext.py` 与 `tp7_batch_moe_ext.py` 构建）。validation 在分段 plan 上检查每个精度 cell 的最后一层：注意力与 MoE
  行对照各自的 golden；rank 0 上，index kernel 的块选择对照 FP64 分数的精确 top-k（每个分数允许一次 FP16 舍入的误差），并检查其 Q image
  与 index key 写入。每个分段副本（`csrc/<kernel>_b<min>_<max>/`）的代码由 `tp7_batch_segment_manifest.json` 固定（去掉注释后
  token 流的 SHA-256；副本经评审修改后用 `python -m tests.inference.high_tps.msa_v2.tp7_batch_segment_manifest --write` 重写），
  注意力布局检查在 kernel 根目录和每个分段副本上都运行。
- `test_tp7_paged_layout.py`（CPU）：分页 pool 上的单请求 TP7 stack（`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged`）：构建入口、
  interface 所镜像的布局常量、单请求表辅助函数，以及与多请求 stack 共用的 router 打包器。8 GPU 检查是 torchrun 入口
  `tp7_paged_validation.py`：dense-FFN 层 0..3 与稀疏层的每层对照多请求 stack 的分阶段 golden（注意力、MoE、FP32 router logit、rank 0
  的 index），相同 KV 字节在两种页布局上逐位相等，以及在相同 pool 上对照多请求 stack 的一个 dense-FFN 层。

### 共同检查

所有 TP16 测试模块都断言所有输出有限且在 16 个 rank 上逐字节一致（对输出字节的 SHA-256 在进程组内
gather 后比较），并断言 MoE 的 `route_ids` 在范围内且每个 token 内两两不同。模块计时测试只在注明之处计算数值参考
（两个 head 测试的植入设计、MoE 测试的设计路由与 NextN 胶合层测试的 FP32 torch 参考）；Indexer + Attention 测试不计算数值参考，因此 index-Q 量化、
块分数与选中的块 id 在本测试集中没有数值参考（单 token 测试的 force 窗口边界与并列分数 fixture 只通过确定性和 16 rank 一致性约束选块）；
MXFP8 stack 测试对照逐层模块，NVFP4 stack 测试对照 torch 参考 `moe_nvfp4_reference.py`，草稿与 runtime 测试对照各自的参考文件。8 rank 的 head、草稿与 runtime
测试以同样方式检查输出在 8 个 rank 上逐字节一致。公开接口与数据契约见各模块的 `README.zh-CN.md`。

输入为合成数据（`common.py`）：高斯 BF16 激活、合法的 E4M3 / E2M1 码、限制在有限范围内的尺度
字节、为位置 `[0, P + 8)`（单 token 模块：`[0, P + 1)`）生成的 RoPE 表。层输入在所有 rank 上相同；权重分片与
cache 按 rank 各异。stack 测试中的 NVFP4 专家使用均匀随机的码字节（全部 16 个 E2M1 码）、[2^-2, 4] 内的 E4M3 块尺度与 [64, 128) 内的每专家全局尺度；
其 norm、router、偏置与共享专家取自 MXFP8 fixture。

## 前置条件

- 16 rank 测试：16 张 GB300（SM103），以 4 节点 x 4 GPU 可见，且都在同一 NVLink fabric 域内。
- 16 rank 测试：四个节点上的 IMEX 守护进程（`nvidia-imex`）均在运行且健康、节点列表一致，IMEX channel 设备对
  测试进程可用。`plan()` 完成 fabric handle 交换与 peer 映射；测试本身只需要进程组。
- 8 rank 测试：单节点内以 NVLink 互联的 8 张 B300（SM103），每张至少 148 个 SM；各模块用 CUDA IPC 映射对端内存，因此不需要 IMEX 守护进程。
- CUDA Toolkit >= 13.4、带 NCCL 的 PyTorch，并且仓库可从根目录导入（`pyproject.toml` 设置了
  `pythonpath`）。首次 `plan()` 会 JIT 编译扩展，首次运行请预留数分钟。
- 模块计时测试要求每个 rank 有足够的显存容纳 8 组权重（单 token MoE 每组约 2.8 GB；Indexer + Attention 远小于 1 GB，
  外加 8 组最大 `P` 的 KV cache 与 RoPE 表，约 1 GB；稠密注意力约 0.3 GB 权重页外加最大 `P` 下约 0.8 GB 的 K / V cache；稠密 MLP 约 0.16 GB 权重页；每个 head 测试约 2.9 GB 的 lm_head 分片与权重页；8 token MoE 约 22 GB 权重页；NextN 胶合层约 3 GB，几乎全部是 200064 行的 embedding 表）。stack 测试为每个堆叠层规划一组 MoE 权重（每个 rank 上 MXFP8 层约 2.74 GB、NVFP4 层约 1.5 GB）；生成 NVFP4 层的 fixture 时会先生成它所取 norm、router、偏置与共享专家的那组 MXFP8 fixture，因此临时多占约 2.7 GB（单层 fixture 峰值约 4.2 GB）。

## 在 4 节点 x 4 GPU 上运行

选定节点 0 为 rendezvous 主机，在每个节点上以各自的 `--node-rank` 运行同一命令：

```bash
cd <repo-root>
torchrun \
  --nnodes=4 --nproc-per-node=4 --node-rank=<0..3> \
  --rdzv-backend=c10d --rdzv-endpoint=<node0-hostname>:29500 \
  --redirects=3 --tee=0:3 --log-dir=/tmp/high_tps_logs \
  -m pytest tests/inference/high_tps/msa_v2 --high-tps-perf -q -s -p no:cacheprovider
```

`--redirects=3 --tee=0:3` 保留每个节点上 local rank 0 的控制台输出（节点 0 的 rank 0 打印计时
表），其余 rank 的输出写入 `--log-dir`。

在一台可见全部 16 张 GPU 的主机上：

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2 --high-tps-perf -q -s -p no:cacheprovider
```

若只运行一个模块，直接给出文件名，例如 `tests/inference/high_tps/msa_v2/test_moe_mxfp8_q8_tp16_perf.py`、
`tests/inference/high_tps/msa_v2/test_ia_moe_q8_stack_tp16.py`、`tests/inference/high_tps/msa_v2/test_ia_moe_q8_stack_nvfp4_tp16.py` 或
`tests/inference/high_tps/msa_v2/test_runtime_tp16.py`。

不需要分布式作业的测试（`*_pack.py` 测试，以及任何不带 `high_tps_perf` 标记的测试）也可以在单进程中运行；此时分布式测试被跳过：

```bash
pytest tests/inference/high_tps/msa_v2 -q -p no:cacheprovider
```

## 在单节点 8 GPU 上运行

8 rank 测试（`*_tp8*.py`：验证 head、DSpark 草稿、DCP8 + TP8 层栈与 runtime 的 8 rank 形态部分）在单节点 8 GPU 上以 `--high-tps-world 8`（或 `MINIMAX_HIGH_TPS_WORLD=8`）运行。
用 `-k tp8` 选中它们：为 16 rank 编写的 head、草稿与 runtime 测试在 8 rank 会话里会跳过，但只有 16 rank 形态的模块的测试不面向这种会话。16 rank 会话里 8 rank 的 GPU 测试被跳过。

```bash
cd <repo-root>
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2 -k tp8 --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

若只运行一个模块，直接给出文件名并使用同样的选项，例如 `tests/inference/high_tps/msa_v2/test_ia_moe_q8_dcp8_tp8.py` 或
`tests/inference/high_tps/msa_v2/test_runtime_mtp_tp8.py`。

## 选项

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--high-tps-perf` | 关 | 显式开启；不给出时所有带 `high_tps_perf` 标记的测试被跳过（`MINIMAX_HIGH_TPS_PERF=1` 等价） |
| `--high-tps-samples N` | 64 | 每个 case 每项指标的计时回放次数（各在 8 次预热回放之后） |
| `--high-tps-launches N` | 128 | 稳态 graph 中连续 `run()` 调用的次数（第 `i` 次调用使用第 `i % 8` 组权重） |
| `--high-tps-world N` | 16 | 会话要求的 torchrun 作业 world size，16 或 8（`MINIMAX_HIGH_TPS_WORLD` 等价） |
| `MINIMAX_HIGH_TPS_SHARED=1` | 关 | GPU 被其他进程分时（独占探针）时只警告不失败；此时计时数字不可信 |

请像上面的命令那样显式给出目录路径，使 pytest 在解析选项之前加载本目录的 `conftest.py`。

## 输出

对模块计时测试的每个 case，rank 0 打印两行，格式如下（`<label>` 标明模块与 case，数字单位为微秒）：

```text
<label>  steady graph (128 calls x 8 sets)  per-call median  <us>  (slowest rank <r>; rank 0 <us>)   |   single-launch median  <us>  (slowest rank)
<label>  per-rank per-call medians (us): <rank 0> <rank 1> ... <rank 15>   [<N> replays; slowest rank min <us> / max <us>]
```

Indexer + Attention 测试对每个 `P` 打印这两行，标签为 `IndexerAttn P=...` 与 `IndexerAttn draft P=...`；稠密注意力测试对每个 `P` 打印，标签为 `DenseAttn P=...`（其单 token 形态为 `DenseAttn single P=...`）；稠密 MLP 测试按 fixture 情形打印，标签为 `DenseMlp case=...`（其单 token 形态为 `DenseMlp single case=...`）；验证 head 测试的标签为 `HeadVerify case=...`；单行 head 测试的标签为 `HeadDraft case=...`；8 token MoE 测试的标签为 `MoeMxfp8 case=...`；单 token MoE 测试的标签为 `MoeMxfp8Draft case=...`；NextN 胶合层测试的标签为 `NextnGlue V=... case=...`；单行 NextN 胶合层测试的标签为 `NextnGlueDraft V=... case=...`。8 rank 验证 head 测试的标签为
`HeadVerify TP8 case=...`，并多打印一行，给出对照其 torch 参考检查的行数。

NVFP4 stack 测试不是计时测试；rank 0 对每个情形的每次调用打印一行
`nvfp4 stack P=... formats=... D=... source=...: rank0 stats (max ulp, frac > 1 ulp, max row rel L2) {...}`（两次调用的情形附加 `call=...`；单 token stack 为
`nvfp4 q1 stack ...`）。

两项指标的定义：

| 指标 | 测量方式 | 报告值 |
| --- | --- | --- |
| 主指标 `per-call median`（steady graph） | 每个 rank 捕获一个 CUDA Graph，其中包含 128 次连续的 `run()` 调用（`--high-tps-launches`），第 `i` 次调用使用第 `i % 8` 组权重（IA 同时轮转该 `P` 的 8 组 KV cache）；整段回放用一对 CUDA event 计时，单次调用延迟 = 回放耗时 / 128 | 每个 rank 对 64 次回放取中位数，报告 16 个 rank 中最大的中位数（8 rank 会话中为 8 个；`slowest rank`） |
| 次指标 `single-launch median` | 每组权重各捕获一个只含一次 `run()` 的 graph，轮转回放，每次回放单独用一对 event 计时 | 同样报告各 rank 中位数的最大值 |

主指标中相邻调用读到的是不同权重（冷 L2），而 graph launch 开销与各 rank 起步偏差只在每次回放
付一次、被 128 次调用摊薄，得到的是一次调用的稳态延迟。次指标每次 launch 都包含 graph launch 开销以及
kernel 内跨 rank 等待所吸收的起步偏差，只用于观察单次 launch 行为，不能与主指标比较。

第二行给出各 rank 的主指标中位数（rank 0..15 顺序，8 rank 会话中为 0..7）以及最慢 rank 上的 min / max。

## 跳过与失败

- 不在会话 world size（16，或带 `--high-tps-world 8` 时为 8）的作业内、没有 CUDA、或设备不是 SM103：session fixture 以相应原因跳过分布式测试。
  为另一种 world size 编写的 head、草稿与 runtime 测试同样跳过。
- session 开始时先做一次 GPU 共享探测（纯 `torch.mm` 4096^3 BF16：32 次连续 matmul 的图的每次时延
  对比单次 launch 的图）。任一 rank 上前者超过后者 1.5 倍即判定有其他 CUDA context 在分时占用 GPU
  （例如上一作业遗留的 worker rank），所有 rank 一起以测得数字失败。分时 GPU 上的计时没有意义：分时会让稳态时延翻倍并出现
  毫秒级停顿，而输出检查仍全部通过。rank 0 会打印一行 `GPU sharing probe: ...`。
- 某个 rank 断言失败会让其余 rank 在 kernel 内等待。因此每个 case 都包在一个截止时间内（含 JIT 与
  plan 共 1200 s）；超时的 rank 以状态码 70 退出，torchrun 随之终止作业。
