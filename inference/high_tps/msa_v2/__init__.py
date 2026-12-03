"""High-TPS decode modules of M4 in two topologies: TP16 on 16 SM103 (GB300) GPUs and DCP8 + TP8 on one node of
8 SM103 (B300) GPUs.

Kernel modules (one launch per rank per step, or a short fixed chain of dependent launches) for the M4
decode step (MXFP8 attention projections, dense FFN and shared expert; NVFP4 routed experts in the sparse layers 4..67);
the steps they compose, the sharding of both topologies and the model configuration they implement are defined in
``E2E_DEFINITIONS.md`` next to this file. Modules of the 16-rank group:

* :mod:`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack` -- consecutive sparse layers in one call (the indexer +
  attention half followed by the MoE half of every layer; NVFP4 routed experts in layers 4..67, the dense
  FFN of layers 0..3 as MXFP8 experts), the index-lookahead residual ring and the capture rows, 8 tokens
  per step.
* :mod:`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack` -- the same layer stack for a single token (the plain
  decode step).
* :mod:`inference.high_tps.msa_v2.tp16.dspark_draft` -- the five-layer DSpark draft model (commit of the draft's
  context K / V from the target's feature rows, 7 draft ids per anchor token).
* :mod:`inference.high_tps.msa_v2.tp16.indexer_attention` -- indexer (rank 0) + sparse attention (ranks 1..15),
  8 tokens per step.
* :mod:`inference.high_tps.msa_v2.tp16.indexer_attention_q1` -- the same indexer + attention layer for a single
  token.
* :mod:`inference.high_tps.msa_v2.tp16.moe_mxfp8_q8` -- the MXFP8 form of the MoE half of a sparse layer (router,
  MXFP8 routed experts, MXFP8 shared expert of the 5120-wide intermediate dimension, TP16 reduce-scatter /
  all-gather), 8 tokens per step: the per-layer form of layers 0..3, whose dense FFN runs as MXFP8 experts
  (the stacks compute the NVFP4 routed experts of layers 4..67).
* :mod:`inference.high_tps.msa_v2.tp16.moe_mxfp8_q1` -- the same MoE layer for a single token.
* :mod:`inference.high_tps.msa_v2.tp16.dense_attention_q8` -- the attention half of a dense layer (eight
  query heads and the replicated K / V head on every rank), 8 tokens per step.
* :mod:`inference.high_tps.msa_v2.tp16.dense_mlp_q8` -- the MLP half of a dense layer (the contiguous 896-wide
  slice of the 14336-wide intermediate dimension on every rank), 8 tokens per step.
* :mod:`inference.high_tps.msa_v2.tp16.dense_attention_q1` / :mod:`inference.high_tps.msa_v2.tp16.dense_mlp_q1` -- the same two
  dense halves for a single token (the plain, non-speculative decode row).
* :mod:`inference.high_tps.msa_v2.tp16.head_draft_q1` -- the draft-step head (final norm of the selected row,
  vocab-sharded lm_head, rank-ordered top-1), one row per step.
* :mod:`inference.high_tps.msa_v2.tp16.nextn_glue_q8` -- the NextN glue (embedding gather, the two Gemma norms,
  the eh_proj projection sharded over its output rows and the all-gather of the result), 8 rows per
  step.
* :mod:`inference.high_tps.msa_v2.tp16.nextn_glue_q1` -- the same NextN glue for a single row (the MTP / NextN
  draft chain).

Modules of the 8-rank group (the MTP verify / draft path):

* :mod:`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8` -- the eight-token layer stack with DCP8 attention (16 query
  heads and 2 index heads per rank, the K and index caches sharded over the ranks by 16-token block, the top-128
  block selection merged to the same set on every rank) and the TP8 MoE half (640-wide intermediate slices).
* :mod:`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp8` -- TP8 attention with replicated K, DCP8 indexer and TP8 FFN/MoE.
* :mod:`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7` -- TP7 attention with a dedicated rank-0 indexer,
  lookahead overlap and packet-consuming attention/indexer kernels; TP8 MoE on all eight ranks.
* :mod:`inference.high_tps.msa_v2.tp8.dspark_draft_tp8` -- the DSpark draft model on 8 ranks (arenas mapped through CUDA
  IPC).

Both groups:

* :mod:`inference.high_tps.msa_v2.head_verify_q8` -- the verify-step head (final norm, vocab-sharded lm_head,
  rank-ordered top-1 and the greedy accept chain), 8 rows per step: ``HeadVerifyDecodeTp16Wrapper`` (16 ranks) and
  ``HeadVerifyDecodeTp8Wrapper`` (8 ranks).

The package re-exports twelve modules (``__all__``); the layer stacks, the two drafts and the decode runtime
(:mod:`inference.high_tps.msa_v2.runtime`, ``EngineConfig.world_size`` 16 or 8) are imported from their own subpackages,
e.g. ``from inference.high_tps.msa_v2.tp16.ia_moe_q8_stack import IaMoeStackDecodeTp16Wrapper`` or
``from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import IaMoeStackDecodeTp8Wrapper``.

Nothing is compiled at import time; the extensions are built on the first ``plan()``.
"""

from __future__ import annotations

from inference.high_tps.msa_v2.tp16 import (
    dense_attention_q1,
    dense_attention_q8,
    dense_mlp_q1,
    dense_mlp_q8,
    head_draft_q1,
    indexer_attention,
    indexer_attention_q1,
    moe_mxfp8_q1,
    moe_mxfp8_q8,
    nextn_glue_q1,
    nextn_glue_q8,
)

from inference.high_tps.msa_v2 import head_verify_q8

__all__ = [
    "dense_attention_q1",
    "dense_attention_q8",
    "dense_mlp_q1",
    "dense_mlp_q8",
    "head_draft_q1",
    "head_verify_q8",
    "indexer_attention",
    "indexer_attention_q1",
    "moe_mxfp8_q1",
    "moe_mxfp8_q8",
    "nextn_glue_q1",
    "nextn_glue_q8",
]
