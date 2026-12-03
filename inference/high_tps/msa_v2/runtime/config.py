"""Configuration of the decode runtime: the model facts, the engine settings and the per-request generation options.

The runtime serves two tensor-parallel groups: 16 ranks (16 GB300 GPUs; the index of every layer on rank 0, the attention
heads on ranks 1..15, a full K cache on every attention rank) and 8 ranks (one 8 x B300 node; every rank holds 16 attention
heads and two index heads, and the K and index caches are sharded over the ranks by 16-token block, block ``b`` at local
block slot ``b // 8`` of rank ``b % 8``). ``EngineConfig.world_size`` selects the group; 16 is the default.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

WORLD_SIZE = 16  # the default tensor-parallel group
WORLD_SIZES = (16, 8)
VERIFY_TOKENS = 8  # rows of one verify step (the eight-token stack and the verify head)
BLOCK_TOKENS = 16  # K rows of one cache block (the unit of the 8-rank cache sharding)
CACHE_SLACK = 15  # rows behind the largest committed position that every cache keeps free
MAX_EOS_IDS = 8  # size of the device list of stop tokens read by the step control kernel

DecodeMode = Literal["mtp", "plain"]


@dataclass(frozen=True)
class ModelConfig:
    """Model facts the runtime depends on. The defaults are the M4 checkpoint.

    Every layer runs sparse attention (on 16 ranks: the indexer on rank 0, attention on ranks 1..15; on 8 ranks: every rank
    runs its attention heads and its share of the index) followed by an MoE block; the
    layers listed in ``dense_ffn_layers`` carry a dense FFN that the weight loader serves as an MoE block (see
    :mod:`inference.high_tps.msa_v2.runtime.weights`). The index lookahead reads, from layer ``lookahead_start`` on,
    the residual stream ``lookahead_distance`` layers earlier as the index input; ``lookahead_source`` selects which
    residual (``"attn"``: the input of the attention half, ``"ffn"``: the input of the MoE half).
    """

    num_layers: int = 68
    vocab_size: int = 200064
    hidden: int = 7168
    rope_dim: int = 64
    rope_theta: float = 500000.0
    # rope scaling (yarn): factor, original_max_position_embeddings, beta_fast, beta_slow, attention_factor
    rope_yarn: tuple[float, float, float, float, float] | None = (48.0, 24576.0, 32.0, 1.0, 1.0)
    rms_norm_eps: float = 1.0e-6
    dense_ffn_layers: tuple[int, ...] = (0, 1, 2, 3)
    lookahead_distance: int = 2
    lookahead_start: int = 2
    lookahead_source: str = "ffn"
    idx_force_begin: int = 1  # leading context blocks every query selects
    idx_force_end: int = 9  # trailing context blocks (including the current one) every query selects

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError("num_layers must be positive")
        if any(not 0 <= layer < self.num_layers for layer in self.dense_ffn_layers):
            raise ValueError("dense_ffn_layers must be target layers")
        if not 0 <= self.lookahead_distance <= 2:
            raise ValueError("lookahead_distance must lie in [0, 2]")
        if self.lookahead_distance and not self.lookahead_distance <= self.lookahead_start < self.num_layers:
            raise ValueError("lookahead_start must satisfy lookahead_distance <= lookahead_start < num_layers")
        if self.lookahead_source not in ("attn", "ffn"):
            raise ValueError("lookahead_source must be 'attn' or 'ffn'")
        if self.idx_force_begin < 0 or self.idx_force_end < 1 or self.idx_force_begin + self.idx_force_end > 128:
            raise ValueError("idx_force_begin >= 0, idx_force_end >= 1 and idx_force_begin + idx_force_end <= 128 are required")

    @property
    def ring_slots(self) -> int:
        """Residual slots of the lookahead ring (one slot when the lookahead is off)."""

        return self.lookahead_distance + 1

    def lookahead_on(self, layer: int) -> bool:
        return self.lookahead_distance > 0 and layer >= self.lookahead_start


@dataclass(frozen=True)
class DraftConfig:
    """Facts of the DSpark draft model read from its ``config.json``."""

    mask_token_id: int
    vocab_size: int
    target_layers: tuple[int, ...]  # target layers whose residual stream feeds the draft
    block_size: int = VERIFY_TOKENS - 1  # draft tokens per step

    @classmethod
    def from_dir(cls, draft_dir: str | Path) -> "DraftConfig":
        cfg = json.loads((Path(draft_dir) / "config.json").read_text())
        text = cfg.get("text_config", {})
        block = int(cfg.get("dspark_block_size", VERIFY_TOKENS - 1))
        if block != VERIFY_TOKENS - 1:
            raise ValueError(f"the verify step checks {VERIFY_TOKENS - 1} draft tokens; the draft block size is {block}")
        return cls(mask_token_id=int(cfg["dspark_noise_token_id"]), vocab_size=int(text.get("vocab_size", 200064)),
                   target_layers=tuple(int(x) for x in cfg["dspark_target_layer_ids"]), block_size=block)


@dataclass(frozen=True)
class EngineConfig:
    """Settings of one decode engine (one process per GPU, ``world_size`` processes).

    ``mode`` ``"mtp"`` runs the DSpark speculative step (the draft proposes seven tokens, one eight-token verify step
    accepts a prefix of them plus one target token); ``"plain"`` runs one target token per step. The two modes are
    separate engines: the weights of both do not fit next to each other. ``world_size`` is the tensor-parallel group
    (16 or 8); the plain mode exists for 16 ranks only.
    """

    mode: DecodeMode = "mtp"
    max_context: int = 16384  # largest committed position (prompt plus generated tokens)
    burst_steps: int = 8  # decode steps between two host readbacks
    model: ModelConfig = field(default_factory=ModelConfig)
    world_size: int = WORLD_SIZE
    attention_parallel: str = "auto"  # on 8 ranks: auto/dcp8 shards K; tp8 replicates K (index remains DCP8)
    index_rank: int = 0  # on 16 ranks: the process serving the index (logical rank 0)

    def __post_init__(self) -> None:
        if self.mode not in ("mtp", "plain"):
            raise ValueError("mode must be 'mtp' or 'plain'")
        if self.max_context < 1:
            raise ValueError("max_context must be positive")
        if self.burst_steps < 1:
            raise ValueError("burst_steps must be positive")
        if self.world_size not in WORLD_SIZES:
            raise ValueError(f"world_size must be one of {WORLD_SIZES}")
        if self.mode == "plain" and self.world_size != 16:
            raise ValueError("the plain mode runs on 16 ranks only")
        if self.attention_parallel not in ("auto", "dcp8", "tp8", "tp7_index1"):
            raise ValueError("attention_parallel must be 'auto', 'dcp8', 'tp8', or 'tp7_index1'")
        if self.world_size != 8 and self.attention_parallel != "auto":
            raise ValueError("attention_parallel overrides apply to the 8-rank group only")
        if not 0 <= self.index_rank < self.world_size:
            raise ValueError(f"index_rank must lie in [0, {self.world_size})")
        if self.index_rank and self.world_size != 16:
            raise ValueError("index_rank applies to the 16-rank group only")

    def role(self, rank: int) -> int:
        """The logical rank of process ``rank``: ``(rank - index_rank) % world_size``. On 16 ranks logical rank 0 serves
        the index and logical ranks 1..15 the attention heads."""

        return (rank - self.index_rank) % self.world_size

    @property
    def cache_capacity(self) -> int:
        """Rows of every per-layer cache: ``max_context`` plus the slack of one verify step."""

        return self.max_context + CACHE_SLACK

    @property
    def cache_shards(self) -> int:
        """Ranks the compact index caches are sharded over by 16-token block.

        1 on 16 ranks (the index caches on rank 0, a full K cache on every other rank); ``world_size`` on 8 ranks (block
        ``b`` lives in local slot ``b // 8`` of rank ``b % 8``). The default attention cache uses the same
        sharding; ``attention_parallel='tp8'`` replicates only that cache.
        """

        return 1 if self.world_size == 16 else self.world_size

    @property
    def local_blocks(self) -> int:
        """16-token block slots of one rank's K / index caches: ``ceil(ceil(cache_capacity / 16) / cache_shards)``."""

        blocks = -(-self.cache_capacity // BLOCK_TOKENS)
        return -(-blocks // self.cache_shards)

    @property
    def attention_cache_rows(self) -> int:
        """Attention cache rows on a rank; compact index caches keep their existing sharding."""
        if self.world_size == 16:
            return self.cache_capacity
        return self.local_blocks * BLOCK_TOKENS * (8 if self.attention_parallel in ("tp8", "tp7_index1") else 1)


class AcceptancePolicy(Protocol):
    """Fixes the number of tokens a verify step accepts.

    ``accept_length(step)`` returns ``k`` in ``[1, 8]`` for decode step ``step`` (0-based): the verify step then
    accepts exactly ``k`` rows and emits the target model's predictions for them, whatever the draft proposed.
    Returning 0 keeps the greedy acceptance of the draft tokens for that step.
    """

    def accept_length(self, step: int) -> int: ...


@dataclass(frozen=True)
class GenerationConfig:
    """Per-request generation options. Decoding is greedy.

    ``max_new_tokens`` counts every generated token, the first one (produced by the prefill) included.
    ``eos_token_ids`` stop the request at the first emitted stop token unless ``ignore_eos``.
    ``acceptance`` (MTP mode only) replaces the greedy acceptance; see :class:`AcceptancePolicy`.
    """

    max_new_tokens: int = 512
    eos_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    acceptance: AcceptancePolicy | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if len(self.eos_token_ids) > MAX_EOS_IDS:
            raise ValueError(f"at most {MAX_EOS_IDS} stop tokens")


__all__ = [
    "AcceptancePolicy",
    "BLOCK_TOKENS",
    "CACHE_SLACK",
    "DecodeMode",
    "DraftConfig",
    "EngineConfig",
    "GenerationConfig",
    "MAX_EOS_IDS",
    "ModelConfig",
    "VERIFY_TOKENS",
    "WORLD_SIZE",
    "WORLD_SIZES",
]
