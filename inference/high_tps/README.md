# High-TPS decode paths

[简体中文](README.zh-CN.md)

This directory contains model-level decode paths, separate from reusable
operator packages. See each model's guide for supported hardware and shapes.

| Package | Model and topology | Entry |
| --- | --- | --- |
| [`msa_v1`](msa_v1/README.md) | MiniMax-M3.1, Attention DP2 x TP4 / MoE TP8 | Attention, MoE, decode layer, and TP4 draft backbone |
| [`msa_v2`](msa_v2/README.md) | M4, TP16 (16 x GB300) and DCP8 + TP8 (8 x B300) | Layer stacks, DSpark draft, heads, per-layer modules and the decode runtime |

The former flat `inference.high_tps.<module>` import paths are not retained.
Import M4 modules from `inference.high_tps.msa_v2.<module>`.
