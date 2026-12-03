"""Decode runtime of the M4 checkpoint on 16 SM103 (GB300) GPUs or on one node of 8 SM103 (B300) GPUs, one process
per GPU (``EngineConfig.world_size``, 16 by default).

Two decode modes over the same per-rank weights:

* ``"mtp"`` -- the DSpark speculative step: the draft proposes seven tokens, one eight-token verify step over every
  target layer accepts the longest matching prefix plus one target token, the draft then commits the accepted rows and
  drafts the next seven tokens, all on the device. On 16 ranks the step runs
  :mod:`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack`, ``HeadVerifyDecodeTp16Wrapper`` of
  :mod:`inference.high_tps.msa_v2.head_verify_q8` and :mod:`inference.high_tps.msa_v2.tp16.dspark_draft`; on 8 ranks
  :mod:`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8` (the K and index caches sharded over the ranks by 16-token block),
  ``HeadVerifyDecodeTp8Wrapper`` and :mod:`inference.high_tps.msa_v2.tp8.dspark_draft_tp8`, with the same verify call
  (``past`` = the step's ``past_verify`` word, ``past_max`` = ``max_context``);
* ``"plain"`` -- one target token per step, on 16 ranks only (:mod:`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack` and
  :mod:`inference.high_tps.msa_v2.tp16.head_draft_q1`).

In the MTP mode ``DecodeEngine.plan()`` raises ``ValueError`` before planning any module when
``EngineConfig.world_size`` differs from the size of the default process group or from ``PreshardedWeights.world_size``.

Usage (under ``torchrun`` with ``world_size`` processes, ``torch.distributed`` initialized with NCCL)::

    cfg = EngineConfig(mode="mtp", max_context=16384, world_size=world_size)
    engine = DecodeEngine(cfg, rank, device)
    engine.plan(PreshardedWeights(weights_dir, rank, device, cfg.model, draft_dir=draft_dir, world_size=world_size))
    engine.capture()
    out = engine.generate(prompt_ids, GenerationConfig(max_new_tokens=512, eos_token_ids=(200020,)))
    engine.close()
"""

from __future__ import annotations

from inference.high_tps.msa_v2.runtime.config import AcceptancePolicy, DraftConfig, EngineConfig, GenerationConfig, ModelConfig
from inference.high_tps.msa_v2.runtime.engine import Burst, DecodeEngine, Generation
from inference.high_tps.msa_v2.runtime.weights import PreshardedWeights, WeightSource

__all__ = [
    "AcceptancePolicy",
    "Burst",
    "DecodeEngine",
    "DraftConfig",
    "EngineConfig",
    "Generation",
    "GenerationConfig",
    "ModelConfig",
    "PreshardedWeights",
    "WeightSource",
]
