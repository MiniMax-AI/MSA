# High-TPS decode paths

[简体中文](README.zh-CN.md)

This directory contains model-level decode paths, separate from reusable
operator packages. See each model's guide for supported hardware and shapes.

| Package | Model and topology | Entry |
| --- | --- | --- |
| [`msa_v1`](msa_v1/README.md) | MiniMax-M3.1, Attention DP2 x TP4 / MoE TP8 | Attention, MoE, decode layer, and TP4 draft backbone |
