# 多请求 TP7 层 stack 的源码

[English](README.md)

[`ia_moe_q8_tp7_batch`](../README.zh-CN.md) 的 CUDA / C++ 源码。使用者不需要本目录的任何内容；这里说明源码如何组织、
扩展如何由它们构建，以及 kernel 之间、rank 之间的协议写在哪里。

router 使用 BF16 激活和门控权重，以 FP32 累加并输出 logits。每个 NVFP4 专家的静态 FC2 输入尺度
`down_input_global[e]` 取自 checkpoint 张量 `experts.{e}.w2.input_global_scale`。准备该向量时，将 checkpoint 中的占位值 1.0 逐元素映射为 16。
MSA 直接使用传入的逐专家向量。若尺度非正、非有限或其 FP32 倒数非有限，`plan()` 会报错。
indexer 将每个块的最大分数以 FP32 乘以 `1/sqrt(128) * log2(e)`，截断至 FP16 有限范围，舍入为 FP16 后进行选择，同分时优先选块 ID 较小者。
attention 以 BF16 保存 split 输出向量，使用 FP32 log-sum-exp（LSE）统计量并以 FP32 合并。

## 源码布局

`csrc/` 按职责分为若干 op 根，每个根都采用仓库的 `api` / `src` / `include/sm103` 划分：

- `common/`：host API（`api/`）、所有 kernel 与 host 共用的 ABI 头文件（`include/sm103/`），以及共用编译单元
  （`src/`）：权重打包与 slab 的 CUDA IPC 由 plan 扩展构建，实例的范围报告 `segment_info.cu` 由每个 kernel 扩展构建。
- `moe/`、`attn/`、`idx/`：kernel 根，每个层 kernel 一个（MoE、TP7 attention、rank 0 index）。它们是全范围实例
  （所有 B = 2 .. 64），也是各分段的容差参考。
- `<kernel>_<segment>/`（`moe_b2_4` .. `moe_b33_64`，`attn_*`、`idx_*` 同理）：每个请求数分段（B = 2..4、5..8、9..16、
  17..32、33..64）一份 kernel 根的拷贝，针对该范围特化。每份拷贝有自己的 `include/sm103/segment.h`，写明所属分段。

实例从 `segment.h` 得知自己的范围（`segments.h` 定义各分段）：分段扩展的 include 路径把该分段的三个分段根列在
`common/` 之前，因此其编译单元找到的是该分段的 `segment.h`；全范围扩展找到的是 `common/include/sm103/segment.h`
（所有 B）。kernel 实例遇到范围之外的调用时 trap。`../segments.py` 是 host 端的分段表。

分段拷贝从其 kernel 根出发，在其范围允许处与根不同：按分段界限折叠的 N 判断、其 B 的工作划分与流水策略，以及 MoE
拷贝自己的计数线 96..127（每份拷贝在其 `moe_expert_major.cuh` 中列出）。拷贝与其根计算不同之处，见
[`../README.zh-CN.md`](../README.zh-CN.md) 的数值说明。在一个 kernel 的全部六个根中逐字相同的文件
只在 `common/` 中保留一份；index kernel 的权重页打包只由 plan 扩展构建，只在 `idx/src/` 中保留一份。根与拷贝共有的
代码块的修复先改根，再把同样的改动应用到持有该代码块的每份拷贝；只属于某份拷贝的代码块在该拷贝中修复；每份拷贝都由
其分段的精度格覆盖。

扩展（`../../_build.py`）：plan 扩展 `ia_moe_q8_tp7_batch`（`common/api` 的 plan 部分、权重打包与 IPC 辅助函数；不含层
kernel）、全范围 kernel 扩展 `ia_moe_q8_tp7_batch_full`（各 kernel 根），以及每个分段一个 kernel 扩展
`ia_moe_q8_tp7_batch_<segment>`（该分段的拷贝）。kernel 扩展在其实例上绑定布局常量、`segment_range`、`kernels_init`
与三个 launch（`common/api/api_kernels.cpp`），并包含范围报告 `common/src/segment_info.cu`。

## C 入口

`common/include/sm103/kernel_entry.h` 声明 host API 与定义它们的编译单元（kernel 实例、打包、IPC 辅助）之间的全部
C 入口，以及 init 返回码（0 就绪，-2 设备 / 属性 / occupancy 查询失败，-4 持久网格无法同时驻留）。每个 kernel 扩展
定义同样的未修饰名字；PyTorch 以 `RTLD_LOCAL` 加载每个扩展，因此一个扩展的名字不会解析到另一个扩展。加载本模块两个
扩展的进程必须保持这种模式。

## 名字前缀

| 前缀 | 含义 |
| --- | --- |
| `m3batch` | batch 布局：请求表、分页 cache 寻址、slab 槽、分段（`batch_layout.h`、`request_table.h`、`slot_layout.h`、`segments.h`） |
| `m3ia` | attention 侧：IA arena、`MegaArgs`（attention 与 index kernel 的参数）、unit 页几何 `unit_geom`（`ia_m3_abi.h`、`ia_unit_layout.h`） |
| `m3moe`、`moeb` | MoE 侧：MoE arena、`MoeArgsMx`、expert-major kernel `moeb`（`moe_m3_abi.h`） |
| `m3idxb` | rank 0 多请求 index kernel：私有 arena、launch blob（`indexer_batch_abi.h`、`indexer_batch_launch.h`） |
| `tp7m` | 多请求 TP7 attention kernel（`attn*/`） |
| `tp7b` | 本模块的 host API 与 C 入口（`common/api`、`kernel_entry.h`） |
| `indexer_batch_`、`indexer_ia_`、`indexer_tc_` | index kernel 的多请求阶段、与单请求 stack 共用的 index 算术，以及其 tensor core 单元 |

## 协议写在哪里

一层的各 kernel（rank 0：index 与 MoE；rank 1..7：attention 与 MoE）与八个 rank 之间经由 slab 中的字同步；规则写在
各自定义的旁边：

| 主题 | 位置 |
| --- | --- |
| 请求表、两个 parity、每个请求的派生量 | `common/include/sm103/request_table.h` |
| 每请求 token 数、分页池与块槽 | `common/include/sm103/batch_layout.h` |
| slab、层槽、控制页字（panel barrier、发布 ticket、ACK） | `common/include/sm103/slot_layout.h` |
| IA arena 计数线与每次调用的到达数 | `common/include/sm103/ia_m3_abi.h`，"counter lines" |
| 按请求数的 epoch 与 use count；PDL 链的 launch 顺序（attention 或 index -> MoE -> 下一层） | `common/include/sm103/ia_m3_abi.h`，"the IA arena"（"Epochs and use counts"、"Launch order"） |
| 选择记录、ACK 与发布（rank 0 -> rank 1..7 -> rank 0） | `common/include/sm103/ia_m3_abi.h`，"Selection records, ACK and publication" |
| 区域格式与 attention owner 几何 | `common/include/sm103/ia_m3_abi.h`，"region formats"、"attention owner geometry" |
| attention kernel 的 launch flag | `common/include/sm103/ia_m3_abi.h`，"IA launch flags" |
| MoE arena 及其计数线（0..31 每次调用、64..95 字数组、96..127 各分段拷贝） | `common/include/sm103/moe_m3_abi.h`；每份 MoE 拷贝的 `include/sm103/moe_expert_major.cuh` 列出其 96..127 行 |
| 下一层的输入：MoE all-gather 包与 NORM 戳 | `common/include/sm103/moe_packet_input.cuh` |
| index kernel：私有 arena 与 claim 字；launch blob 与 work flag | `common/include/sm103/indexer_batch_abi.h`、`common/include/sm103/indexer_batch_launch.h` |
| 分段与实例的范围 | `common/include/sm103/segments.h`、`segment.h`、`../segments.py` |
| 以原始字节跨扩展传递的参数 blob（`MegaArgs`、`MoeArgsMx`、`IndexerBatchLaunch`） | ABI 头文件中它们的 offset `static_assert`；`common/api/api_common.h`（`blob_of`） |
| attention 投影的 tensor core unit 页与表 | `common/include/sm103/ia_unit_layout.h` |

## 开发约定

面向贡献者。`inference/high_tps/msa_v2/tp8` 的多请求解码栈（`ia_moe_q8_tp7_batch`、`dspark_draft_tp8_batch`、
`head_verify_q8_tp8_batch`，下称 K、D、H）相对仓库规则保留以下例外：

- **只支持 SM103。** 源码只编译 `sm_103a`，没有 SM100 实现；B200 未验证。
- **布局。** K 的 C++ 目录即上文所述：op 根 `common/`、kernel 根 `moe/`、`attn/`、`idx/` 与每个请求数分段一份的
  拷贝 `<kernel>_<segment>/`，每个根内为平铺的 `api/`、`src/`、`include/sm103/`。一个 kernel 的六个根中逐字相同的
  文件只在 `common/` 保留一份。
- **格式。** K、D、H 的 `csrc/` 与 `tests/inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc` 只对改动的 hunk
  运行 `.clang-format`。
- **名字。** K 的符号前缀（`m3batch`、`m3ia`、`m3moe`、`moeb`、`m3idxb`、`tp7m`、`tp7b`）与文件名保持不变。测试
  （`tests/inference/high_tps/msa_v2` 下的 `tp7_batch_*`、`test_tp7_batch_*`、`test_dspark_draft_tp8_batch.py`、
  `test_head_verify_q8_tp8_batch.py`）与 benchmark（`benchmarks/inference/high_tps/msa_v2/benchmark_tp7_batch_*`）
  平铺在原目录；综合验证入口为 `tests/inference/high_tps/msa_v2/tp7_batch_validation.py`。
- **代码摆放。** 分段 `idx_b9_16`、`idx_b2_4`、`attn_b33_64` 的性能依赖 CUDA 13.4 对其代码的摆放（源码中已标明）；
  改名或升级编译器后须重新测量。
- **测试钩子。** `MegaArgs::trace`、`MoeArgsMx::trace` 与 `MoeArgsMx::delay_ns` 供测试记录阶段时间戳和延迟前序；
  host API 传 null / 0。dense-FFN MoE kernel 把每次调用的 FP32 激活 h 存入 MoE arena，供测试的分步 MoE 参考读取。
- **共享拷贝。** 以下文件与源包保持逐字相同（不加文件头、不改注释），修复须同步到所有拷贝：
  - `common/include/sm103/indexer_ia_m3_{sync,quant}.cuh` 与 `indexer_ia_layer_numerics*.cuh`：`tp8/ia_moe_q8_tp7`；
  - `common/src/moe_ipc.cu`：`tp8/ia_moe_q8_{tp7,dcp8,tp8}`；
  - `attn*/include/sm103/ia_m3_{ring,quant}.cuh` 与 `moe*/include/sm103/moe_m3_{mma,quant,ring,sync}.cuh` 中与
    `tp16/ia_moe_q8_stack`、`tp8/ia_moe_q8_{dcp8,tp7,tp8}` 相同的文件；
  - D 与 H 彼此相同的 `csrc/src/m3_ipc.cu`。

  `common/src/moe_pack.cu` 与单请求 TP7 打包源码逐字节相同；K 的 `interface.py` 使用
  `tp8/ia_moe_q8_tp7/interface.py` 的私有辅助函数。
