# TP7 attention + dedicated rank-0 indexer

[简体中文](README.zh-CN.md)

bs=1/Q8 on one 8×B300 node (SM103, at least 148 SMs per device).
Select `EngineConfig(world_size=8, attention_parallel="tp7_index1")`.

Rank 0 stores the full compressed KI cache and computes all 16 index heads;
it has no main attention K cache. Ranks 1–7 own 19, 19, 18, 18, 18, 18, 18
attention heads and full K caches. All eight ranks execute the TP8 MoE partition.
Existing TP8 weight shards are gathered and repartitioned once during planning.

The router multiplies BF16 activations by BF16 gate weights and accumulates logits in FP32.
Each NVFP4 expert uses a static FC2 input scale, `down_input_global[e]`, from
`experts.{e}.w2.input_global_scale`. Map each checkpoint placeholder of 1.0 to 16 when preparing this vector.
MSA uses the supplied per-expert vector directly. Planning rejects non-positive or non-finite scales and scales
whose FP32 reciprocals are non-finite.
The indexer scales each block maximum by `1/sqrt(128) * log2(e)` in FP32, clamps it to the finite FP16 range
and rounds to FP16 for ranking. Equal scores favor the lower block ID.
Attention stores split output vectors in BF16 and merges them in FP32 using FP32 log-sum-exp (LSE) statistics.

The attention kernel handles both head panels in a single schedule. Epoch-tagged selection packets
and consumer acknowledgements protect reuse. The indexer retains the long-context
extended/streaming paths, including 512K and 1M.

The Python `plan/run/close` wrapper owns the launch schedule and CUDA Graph
capture. With lookahead distance ≥2, the next eligible layer's index work overlaps
the current attention. Attention and indexer read the preceding MoE's published
packets directly. Intermediate MoE calls therefore omit the materialization tail;
the last call still writes complete public hidden/output tensors and capture rows.
Each rank returns the complete BF16 MoE hidden states and the BF16 output after residual addition.

The TP8 and DCP8 backends retain independent CUDA source trees.
