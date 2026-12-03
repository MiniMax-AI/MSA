# High-TPS Decode 路径

[English](README.md)

本目录存放模型级 decode 路径，与可独立调用的通用算子包分开。
支持的硬件和 shape 见各模型文档。

| 包 | 模型与并行拓扑 | 入口 |
| --- | --- | --- |
| [`msa_v1`](msa_v1/README.zh-CN.md) | MiniMax-M3.1、Attention DP2 x TP4 / MoE TP8 | Attention、MoE、decode layer 与 TP4 draft backbone |
| [`msa_v2`](msa_v2/README.zh-CN.md) | M4、TP16（16 x GB300）与 DCP8 + TP8（8 x B300） | 层 stack、DSpark 草稿、head、逐层模块与解码 runtime |

不保留原先平铺的 `inference.high_tps.<module>` 导入路径。
M4 模块改从 `inference.high_tps.msa_v2.<module>` 导入。
