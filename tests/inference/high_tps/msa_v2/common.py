"""Shared helpers for the decode-layer timing tests (TP16 by default, TP8 where a builder takes ``world_size``).

Provides synthetic inputs that follow the public data contract of
``inference.high_tps.msa_v2`` (shapes, dtypes, valid byte codes; the step inputs take the token
count, 8 for the decode layer and 1 for the draft step), rotated weight sets so that
consecutive ``run()`` calls read cold weights, CUDA-graph capture of ``run()``,
event-based timing of two kinds (a steady-state graph of many rotating calls, and
single-launch replays), and cross-rank identity checks of the outputs. Only ``torch``,
the standard library and the runtime's loader rule for the dense-FFN layers
(``dense_ffn_as_moe``) are used.

The module constants describe the 16-rank group. The builders that also serve the 8-rank group take ``world_size``
and derive the per-rank slices from it (``moe_slice``, ``head_vocab_shard``, ``owner_rows``, ``heads_of_rank``).
"""

from __future__ import annotations

import hashlib
import os
import statistics
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.distributed as dist

# Fixed layer geometry shared by the modules (the draft-step modules use DRAFT_TOKENS).
TOKENS = 8
DRAFT_TOKENS = 1
HIDDEN = 7168
HIDDEN_GROUPS = HIDDEN // 32  # MXFP8 scale groups per hidden row
HEAD_DIM = 256
VALUE_DIM = 192
ROPE_DIM = 64
BLOCK_TOKENS = 16
INDEX_HEADS = 16
INDEX_DIM = 128
INDEX_CACHE_BYTES = INDEX_DIM // 2  # E2M1 pairs per index-K row
INDEX_CACHE_SCALES = INDEX_DIM // 16  # one E4M3 scale per 16 elements
EXPERTS = 384
TOPK_EXPERTS = 4
WORLD_SIZE = 16
WORLD_SIZES = (16, 8)  # the tensor-parallel groups the modules are built for
MOE_INTERMEDIATE = 5120  # routed / shared expert intermediate size (F); one rank holds F / world_size columns
QUERY_HEADS = 128

# Workload selection.
WEIGHT_SETS = 8
GRAPH_LAUNCHES = 128  # run() calls per steady-state graph; call i uses set i % WEIGHT_SETS
WARMUP_REPLAYS = 8
INDEXER_ATTENTION_PAST_VALUES = (0, 2047, 2048, 4096, 8191, 16384, 20479, 196608)
# Dense attention: the same lengths plus the boundary between the two attention bodies (592 key chunks).
DENSE_ATTENTION_PAST_VALUES = tuple(sorted(set(INDEXER_ATTENTION_PAST_VALUES) | {37880, 37881}))
# The single-token dense attention switches its attention body at 37887 / 37888.
DENSE_ATTENTION_Q1_PAST_VALUES = tuple(sorted(set(INDEXER_ATTENTION_PAST_VALUES) | {37887, 37888}))
DENSE_VALUE_DIM = 256
DENSE_HEADS_PER_RANK = 8
# Dense MLP: the intermediate size, this rank's slice of it and the fixture cases of its test.
DENSE_MLP_INTERMEDIATE = 14336
DENSE_MLP_SLICE = DENSE_MLP_INTERMEDIATE // WORLD_SIZE
DENSE_MLP_CASES = (0, 1, 2, 3, 4)
# Verify-step head: the vocabulary, this rank's lm_head shard, the fixture cases, the planted logit. Case 8 plants and
# ties ids at the top of every shard (local ids above 16383 on 8 ranks); the 8-rank tests run it in addition.
HEAD_VOCAB = 200064
HEAD_VOCAB_SHARD = HEAD_VOCAB // WORLD_SIZE
HEAD_CASES = (0, 1, 2, 3, 4, 5, 6, 7)
HEAD_CASES_TP8 = HEAD_CASES + (8,)
HEAD_PLANT_LOGIT = 8.0
HEAD_RMS_EPS = 1.0e-6
# Draft-step head: the candidate rows of x, the fixture cases, the single-state long replay, the packed-page blocks.
HEAD_DRAFT_ROWS = 8
HEAD_DRAFT_CASES = (0, 1, 2, 3, 4, 5)
HEAD_DRAFT_LONG_REPLAY_LAUNCHES = 1024
HEAD_DRAFT_PAGE_BLOCKS = HEAD_VOCAB_SHARD * HIDDEN // 8
# MXFP8 MoE: the per-rank intermediate slice, the fixture cases and the designed experts of cases 5, 6 and 7.
MOE_MXFP8_SLICE = MOE_INTERMEDIATE // WORLD_SIZE  # 320; moe_slice(world_size) for the other groups
MOE_MXFP8_CASES = (0, 1, 2, 3, 4, 5, 6, 7)
MOE_MXFP8_FORCED_EXPERTS = (3, 5, 13, 21)
MOE_MXFP8_TIE_TRIO = (7, 100, 200)
MOE_MXFP8_TIE_PAIR = (300, 301)
MOE_MXFP8_SATURATED_EXPERT = 11
NEXTN_GLUE_VOCABS = (200064, 4096)
NEXTN_GLUE_CASES = tuple((vocab, case) for vocab in NEXTN_GLUE_VOCABS for case in range(5))
NEXTN_GLUE_PROJ_K = 2 * HIDDEN
NEXTN_GLUE_OWNER_ROWS = HIDDEN // WORLD_SIZE
NEXTN_GLUE_RMS_EPS = 1.0e-6
NEXTN_GLUE_BAND_FLOOR = 2.0**-10
IDX_FORCE_BEGIN = 1
IDX_FORCE_END = 9
ROPE_THETA = 5.0e6
STEP_DEADLINE_SECONDS = 1200.0

# Byte-code ranges that keep every synthetic value finite.
E4M3_SCALE_LOW, E4M3_SCALE_HIGH = 0x28, 0x48  # unsigned E4M3 scales in [2^-2, 4]
UE8M0_LOW, UE8M0_HIGH = 118, 126  # power-of-two scales in [2^-9, 2^-1]


@dataclass(frozen=True)
class Tp16Context:
    """Identity of this rank inside the 16-rank job."""

    rank: int
    world_size: int
    local_rank: int
    device: torch.device


def cache_capacity_for(past: int) -> int:
    """Cache rows needed for one decode step at history ``past`` (15 rows of slack)."""

    return past + 15


def check_world_size(world_size: int) -> int:
    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}, got {world_size}")
    return world_size


def heads_of_rank(rank: int, world_size: int = WORLD_SIZE) -> int:
    """Attention heads owned by a rank: on 16 ranks, rank 0 is the indexer and the 128 heads go 9 / 8 to ranks 1..15;
    on 8 ranks every rank holds 16 heads (and two of the sixteen index heads)."""

    if check_world_size(world_size) == 16:
        return 9 if 1 <= rank <= 8 else 8
    return QUERY_HEADS // world_size


def moe_slice(world_size: int = WORLD_SIZE) -> int:
    """Intermediate columns of the routed and shared experts held by one rank (320 on 16 ranks, 640 on 8)."""

    return MOE_INTERMEDIATE // check_world_size(world_size)


def head_vocab_shard(world_size: int = WORLD_SIZE) -> int:
    """lm_head rows of one rank (12504 on 16 ranks, 25008 on 8)."""

    return HEAD_VOCAB // check_world_size(world_size)


def owner_rows(world_size: int = WORLD_SIZE) -> int:
    """Hidden columns owned by one rank in the row-parallel sums (448 on 16 ranks, 896 on 8)."""

    return HIDDEN // check_world_size(world_size)


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _bf16(shape: Sequence[int], gen: torch.Generator, scale: float) -> torch.Tensor:
    values = torch.randn(tuple(shape), generator=gen, device=gen.device)
    return (values * scale).to(torch.bfloat16)


def _f32(shape: Sequence[int], gen: torch.Generator, scale: float) -> torch.Tensor:
    return torch.randn(tuple(shape), generator=gen, device=gen.device) * scale


def _f32_uniform(
    shape: Sequence[int], gen: torch.Generator, low: float, high: float
) -> torch.Tensor:
    values = torch.rand(tuple(shape), generator=gen, device=gen.device)
    return values * (high - low) + low


def _e4m3_bytes(
    shape: Sequence[int], gen: torch.Generator, scale: float
) -> torch.Tensor:
    """E4M3 codes of Gaussian values; conversion from finite floats never yields NaN."""

    values = torch.randn(tuple(shape), generator=gen, device=gen.device) * scale
    return values.to(torch.float8_e4m3fn).view(torch.uint8)


def _byte_range(
    shape: Sequence[int], gen: torch.Generator, low: int, high: int
) -> torch.Tensor:
    return torch.randint(
        low, high + 1, tuple(shape), dtype=torch.uint8, generator=gen, device=gen.device
    )


def _random_bytes(shape: Sequence[int], gen: torch.Generator) -> torch.Tensor:
    """Uniform bytes; every E2M1 nibble is a finite value."""

    return _byte_range(shape, gen, 0, 255)


# --------------------------------------------------------------------------------------
# Indexer + Attention
# --------------------------------------------------------------------------------------


def make_indexer_attention_weights(
    rank: int, device: torch.device, seed: int, *, world_size: int = WORLD_SIZE
) -> dict[str, Any]:
    """Keyword arguments of ``IndexerAttentionDecodeTp16Wrapper.plan`` for this rank.

    The draft-step wrapper (``IndexerAttentionDraftDecodeTp16Wrapper.plan``) takes the same
    weights. On 16 ranks, rank 0 gets the index tensors of all 16 index heads and the other
    ranks their attention heads, all from the generator of ``seed``. On 8 ranks every rank gets
    both its 16 attention heads and the index tensors of its two index heads: the replicated
    tensors (``input_gamma``, the norms, ``wk``, ``idx_wk``, ``idx_compress_query``) come from
    the generator of ``seed`` and are identical on every rank called with the same seed, the
    rank's own heads (``wq``, ``wo``, ``idx_wq`` for index heads ``2 r``, ``2 r + 1``) from a
    rank-dependent generator.
    """

    gen = make_generator(device, seed)
    weights: dict[str, Any] = {"input_gamma": _bf16((HIDDEN,), gen, 0.1)}
    if check_world_size(world_size) == 16:
        if rank == 0:
            weights.update(
                idx_wq=_e4m3_bytes((INDEX_HEADS * INDEX_DIM, HIDDEN), gen, 0.5),
                idx_wq_scales=_byte_range(
                    (INDEX_HEADS * INDEX_DIM, HIDDEN_GROUPS), gen, UE8M0_LOW, UE8M0_HIGH
                ),
                idx_wk=_e4m3_bytes((INDEX_DIM, HIDDEN), gen, 0.5),
                idx_wk_scales=_byte_range(
                    (INDEX_DIM, HIDDEN_GROUPS), gen, UE8M0_LOW, UE8M0_HIGH
                ),
                idx_q_gamma=_bf16((INDEX_DIM,), gen, 0.1),
                idx_k_gamma=_bf16((INDEX_DIM,), gen, 0.1),
                idx_compress_query=_bf16((INDEX_DIM,), gen, 0.35),
            )
            return weights
        heads = heads_of_rank(rank)
        weights.update(
            q_gamma=_bf16((HEAD_DIM,), gen, 0.1),
            k_gamma=_bf16((HEAD_DIM,), gen, 0.1),
            wq=_e4m3_bytes((heads * HEAD_DIM, HIDDEN), gen, 0.5),
            wq_scales=_byte_range(
                (heads * HEAD_DIM, HIDDEN_GROUPS), gen, UE8M0_LOW, UE8M0_HIGH
            ),
            wk=_e4m3_bytes((HEAD_DIM, HIDDEN), gen, 0.5),
            wk_scales=_byte_range((HEAD_DIM, HIDDEN_GROUPS), gen, UE8M0_LOW, UE8M0_HIGH),
            wo=_e4m3_bytes((HIDDEN, heads * VALUE_DIM), gen, 0.5),
            wo_scales=_byte_range(
                (HIDDEN, heads * VALUE_DIM // 32), gen, UE8M0_LOW, UE8M0_HIGH
            ),
        )
        return weights
    local = make_generator(device, seed + 1000 + rank)
    heads, index_heads = heads_of_rank(rank, world_size), INDEX_HEADS // world_size
    weights.update(
        q_gamma=_bf16((HEAD_DIM,), gen, 0.1),
        k_gamma=_bf16((HEAD_DIM,), gen, 0.1),
        wk=_e4m3_bytes((HEAD_DIM, HIDDEN), gen, 0.5),
        wk_scales=_byte_range((HEAD_DIM, HIDDEN_GROUPS), gen, UE8M0_LOW, UE8M0_HIGH),
        idx_wk=_e4m3_bytes((INDEX_DIM, HIDDEN), gen, 0.5),
        idx_wk_scales=_byte_range((INDEX_DIM, HIDDEN_GROUPS), gen, UE8M0_LOW, UE8M0_HIGH),
        idx_q_gamma=_bf16((INDEX_DIM,), gen, 0.1),
        idx_k_gamma=_bf16((INDEX_DIM,), gen, 0.1),
        idx_compress_query=_bf16((INDEX_DIM,), gen, 0.35),
        wq=_e4m3_bytes((heads * HEAD_DIM, HIDDEN), local, 0.5),
        wq_scales=_byte_range((heads * HEAD_DIM, HIDDEN_GROUPS), local, UE8M0_LOW, UE8M0_HIGH),
        wo=_e4m3_bytes((HIDDEN, heads * VALUE_DIM), local, 0.5),
        wo_scales=_byte_range((HIDDEN, heads * VALUE_DIM // 32), local, UE8M0_LOW, UE8M0_HIGH),
        idx_wq=_e4m3_bytes((index_heads * INDEX_DIM, HIDDEN), local, 0.5),
        idx_wq_scales=_byte_range((index_heads * INDEX_DIM, HIDDEN_GROUPS), local, UE8M0_LOW, UE8M0_HIGH),
    )
    return weights


def make_rope_table(rows: int, device: torch.device) -> torch.Tensor:
    """FP32 ``[cos(32) | sin(32)]`` rows for positions ``0..rows-1``."""

    inv_freq = ROPE_THETA ** (
        -torch.arange(0, ROPE_DIM // 2, device=device, dtype=torch.float64)
        * 2.0
        / ROPE_DIM
    )
    angles = torch.arange(rows, device=device, dtype=torch.float64)[:, None] * inv_freq
    return torch.cat([angles.cos(), angles.sin()], dim=1).to(torch.float32)


@dataclass
class IndexerAttentionStepInputs:
    """One decode step of the Indexer + Attention layer (identical on every rank), ``tokens`` rows."""

    past: int
    x: torch.Tensor
    residual: torch.Tensor
    positions: torch.Tensor
    rope: torch.Tensor
    cache: torch.Tensor | None
    idx_cache: torch.Tensor | None
    idx_cache_scales: torch.Tensor | None
    idx_tail: torch.Tensor | None
    attn_out: torch.Tensor
    residual_out: torch.Tensor

    def run_kwargs(self) -> dict[str, Any]:
        return {
            "past": self.past,
            "positions": self.positions,
            "rope": self.rope,
            "cache": self.cache,
            "idx_cache": self.idx_cache,
            "idx_cache_scales": self.idx_cache_scales,
            "idx_tail": self.idx_tail,
            "idx_force_begin": IDX_FORCE_BEGIN,
            "idx_force_end": IDX_FORCE_END,
            "attn_out": self.attn_out,
            "residual_out": self.residual_out,
        }


def make_indexer_attention_step_inputs(
    rank: int, device: torch.device, *, past: int, seed: int, tokens: int = TOKENS
) -> IndexerAttentionStepInputs:
    """Layer inputs shared by all ranks plus this rank's role-specific KV cache.

    ``tokens`` rows of ``x`` / ``residual`` / outputs and RoPE positions ``[past, past + tokens)``;
    the cache capacity is ``cache_capacity_for(past)`` for both token counts.
    """

    capacity = cache_capacity_for(past)
    shared = make_generator(device, seed)
    x = _bf16((tokens, HIDDEN), shared, 1.0)
    residual = _bf16((tokens, HIDDEN), shared, 1.0)
    positions = torch.arange(past, past + tokens, device=device, dtype=torch.int64)
    rope = make_rope_table(past + tokens, device)
    local = make_generator(device, seed + 1000 + rank)
    cache = idx_cache = idx_cache_scales = idx_tail = None
    if rank == 0:
        idx_cache = _random_bytes(((capacity + 15) // 16, 4, INDEX_CACHE_BYTES), local)
        idx_cache_scales = _byte_range(
            ((capacity + 15) // 16, 4, INDEX_CACHE_SCALES), local, E4M3_SCALE_LOW, E4M3_SCALE_HIGH
        )
        idx_tail = _bf16((32, INDEX_DIM), local, 0.35)
    else:
        cache = _e4m3_bytes((capacity, 1, HEAD_DIM), local, 1.0)
    return IndexerAttentionStepInputs(
        past=past,
        x=x,
        residual=residual,
        positions=positions,
        rope=rope,
        cache=cache,
        idx_cache=idx_cache,
        idx_cache_scales=idx_cache_scales,
        idx_tail=idx_tail,
        attn_out=torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device),
        residual_out=torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device),
    )


# --------------------------------------------------------------------------------------
# Dense attention
# --------------------------------------------------------------------------------------


def make_dense_attention_weights(device: torch.device, seed: int, rank: int) -> dict[str, Any]:
    """Keyword arguments of ``DenseAttentionDecodeTp16Wrapper.plan`` for this rank.

    The norm weights and the K / V projections are replicated on every rank (one shared
    K / V head), so they come from a generator seeded by ``seed`` alone; the eight Q heads
    and the output-projection slice are rank-local and use a rank-dependent seed.
    """

    gen = make_generator(device, seed)
    local = make_generator(device, seed + 1000 + rank)
    return {
        "input_gamma": _bf16((HIDDEN,), gen, 0.1),
        "q_gamma": _bf16((HEAD_DIM,), gen, 0.1),
        "k_gamma": _bf16((HEAD_DIM,), gen, 0.1),
        "wk": _e4m3_bytes((HEAD_DIM, HIDDEN), gen, 0.5),
        "wk_scales": _byte_range((HEAD_DIM, HIDDEN_GROUPS), gen, UE8M0_LOW, UE8M0_HIGH),
        "wv": _e4m3_bytes((DENSE_VALUE_DIM, HIDDEN), gen, 0.5),
        "wv_scales": _byte_range((DENSE_VALUE_DIM, HIDDEN_GROUPS), gen, UE8M0_LOW, UE8M0_HIGH),
        "wq": _e4m3_bytes((DENSE_HEADS_PER_RANK * HEAD_DIM, HIDDEN), local, 0.5),
        "wq_scales": _byte_range(
            (DENSE_HEADS_PER_RANK * HEAD_DIM, HIDDEN_GROUPS), local, UE8M0_LOW, UE8M0_HIGH
        ),
        "wo": _e4m3_bytes((HIDDEN, DENSE_HEADS_PER_RANK * DENSE_VALUE_DIM), local, 0.5),
        "wo_scales": _byte_range(
            (HIDDEN, DENSE_HEADS_PER_RANK * DENSE_VALUE_DIM // 32), local, UE8M0_LOW, UE8M0_HIGH
        ),
    }


@dataclass
class DenseAttentionStepInputs:
    """One decode step of the dense attention layer (identical on every rank): ``tokens`` rows."""

    past: int
    x: torch.Tensor
    residual: torch.Tensor
    positions: torch.Tensor
    rope: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    attn_out: torch.Tensor
    residual_out: torch.Tensor
    xq: torch.Tensor
    xq_scales: torch.Tensor

    def run_kwargs(self) -> dict[str, Any]:
        return {
            "past": self.past,
            "positions": self.positions,
            "rope": self.rope,
            "k_cache": self.k_cache,
            "v_cache": self.v_cache,
            "attn_out": self.attn_out,
            "residual_out": self.residual_out,
            "xq": self.xq,
            "xq_scales": self.xq_scales,
        }


def make_dense_attention_step_inputs(
    rank: int, device: torch.device, *, past: int, seed: int, tokens: int = TOKENS
) -> DenseAttentionStepInputs:
    """Layer inputs shared by all ranks plus this rank's K / V cache replicas.

    ``tokens`` rows (8 for the eight-token module, 1 for the single-token module) of ``x`` /
    ``residual`` / outputs, RoPE positions ``[past, past + tokens)`` and caches of
    ``cache_capacity_for(past)`` rows holding valid E4M3 codes.
    """

    capacity = cache_capacity_for(past)
    shared = make_generator(device, seed)
    x = _bf16((tokens, HIDDEN), shared, 1.0)
    residual = _bf16((tokens, HIDDEN), shared, 1.0)
    positions = torch.arange(past, past + tokens, device=device, dtype=torch.int64)
    rope = make_rope_table(past + tokens, device)
    local = make_generator(device, seed + 1000 + rank)
    k_cache = _e4m3_bytes((capacity, 1, HEAD_DIM), local, 1.0)
    v_cache = _e4m3_bytes((capacity, 1, DENSE_VALUE_DIM), local, 1.0)
    return DenseAttentionStepInputs(
        past=past,
        x=x,
        residual=residual,
        positions=positions,
        rope=rope,
        k_cache=k_cache,
        v_cache=v_cache,
        attn_out=torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device),
        residual_out=torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device),
        xq=torch.empty((tokens, HIDDEN), dtype=torch.uint8, device=device),
        xq_scales=torch.empty((tokens, HIDDEN_GROUPS), dtype=torch.uint8, device=device),
    )


# --------------------------------------------------------------------------------------
# Dense MLP
# --------------------------------------------------------------------------------------


def make_dense_mlp_weights(
    device: torch.device, seed: int, rank: int, case: int = 0
) -> dict[str, Any]:
    """Keyword arguments of ``DenseMlpDecodeTp16Wrapper.plan`` for this rank.

    The norm weight is replicated on every rank (seeded by ``seed`` alone); the gate / up
    and down slices are rank-local and use a rank-dependent seed. ``case`` selects a
    fixture variant of the same shapes: 2 multiplies every nonzero gate / up scale by four
    (the activation clamps become active), 4 zeroes every fourth MXFP8 group of both weight
    slices (payload 0 with scale byte 0); the other cases leave the weights unchanged.
    """

    if case not in DENSE_MLP_CASES:
        raise ValueError(f"case must be one of {DENSE_MLP_CASES}, got {case}")
    gen = make_generator(device, seed)
    local = make_generator(device, seed + 1000 + rank)
    gate_up = _e4m3_bytes((2 * DENSE_MLP_SLICE, HIDDEN), local, 0.5)
    gate_up_scales = _byte_range((2 * DENSE_MLP_SLICE, HIDDEN_GROUPS), local, UE8M0_LOW, UE8M0_HIGH)
    down = _e4m3_bytes((HIDDEN, DENSE_MLP_SLICE), local, 0.5)
    down_scales = _byte_range((HIDDEN, DENSE_MLP_SLICE // 32), local, UE8M0_LOW, UE8M0_HIGH)
    if case == 2:
        nonzero = gate_up_scales != 0
        scaled = (gate_up_scales.to(torch.int32) + 2).clamp(max=254).to(torch.uint8)
        gate_up_scales = torch.where(nonzero, scaled, gate_up_scales)
    elif case == 4:
        for payload, scales in ((gate_up, gate_up_scales), (down, down_scales)):
            groups = scales.shape[-1]
            mask = (torch.arange(groups, device=device) % 4) == 0
            scales[..., mask] = 0
            payload.view(*payload.shape[:-1], groups, 32)[..., mask, :] = 0
    return {
        "norm_weight": _bf16((HIDDEN,), gen, 0.1),
        "gate_up": gate_up,
        "gate_up_scales": gate_up_scales,
        "down": down,
        "down_scales": down_scales,
    }


@dataclass
class DenseMlpStepInputs:
    """One decode step of the dense MLP layer (identical on every rank): ``tokens`` rows."""

    attn_out: torch.Tensor
    residual: torch.Tensor
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor

    def run_kwargs(self) -> dict[str, Any]:
        return {
            "hidden_states": self.hidden_states,
            "residual_out": self.residual_out,
            "output": self.output,
        }


def make_dense_mlp_step_inputs(
    device: torch.device, *, seed: int, case: int = 0, tokens: int = TOKENS
) -> DenseMlpStepInputs:
    """Layer inputs shared by all ranks: ``tokens`` rows (8 for the eight-token module, 1 for
    the single-token module). ``case`` 1 zeroes token row 0 of both inputs, ``case`` 3 scales
    token row 0 of both inputs by 2^-40 (the norm statistic of that row is dominated by its
    epsilon); the other cases use the Gaussian rows unchanged."""

    if case not in DENSE_MLP_CASES:
        raise ValueError(f"case must be one of {DENSE_MLP_CASES}, got {case}")
    gen = make_generator(device, seed)
    attn_out = _bf16((tokens, HIDDEN), gen, 1.0)
    residual = _bf16((tokens, HIDDEN), gen, 1.0)
    if case == 1:
        attn_out[0].zero_()
        residual[0].zero_()
    elif case == 3:
        attn_out[0] = (attn_out[0].float() * 2.0**-40).to(torch.bfloat16)
        residual[0] = (residual[0].float() * 2.0**-40).to(torch.bfloat16)
    bf16 = {"dtype": torch.bfloat16, "device": device}
    return DenseMlpStepInputs(
        attn_out=attn_out,
        residual=residual,
        hidden_states=torch.empty((tokens, HIDDEN), **bf16),
        residual_out=torch.empty((tokens, HIDDEN), **bf16),
        output=torch.empty((tokens, HIDDEN), **bf16),
    )


# --------------------------------------------------------------------------------------
# MXFP8 weight pages of the single-token dense modules (CPU mirror of the plan() re-layout)
# --------------------------------------------------------------------------------------

MXFP8_GROUP = 32  # K elements per UE8M0 scale byte
MXFP8_FRAG_BYTES = 512  # one 16-row x 32-K E4M3 tile in m16n8k32 A-fragment order
# (rows, K, rows per page, K per page) of the weight page families of the single-token dense modules.
DENSE_ATTENTION_Q1_QK_PAGES = (
    DENSE_HEADS_PER_RANK * HEAD_DIM + HEAD_DIM + DENSE_VALUE_DIM,  # rows [wq (2048); wk (256); wv (256)]
    HIDDEN,
    16,
    1024,
)
DENSE_ATTENTION_Q1_WO_PAGES = (
    HIDDEN,
    DENSE_HEADS_PER_RANK * DENSE_VALUE_DIM,
    16,
    DENSE_HEADS_PER_RANK * DENSE_VALUE_DIM,
)
DENSE_MLP_Q1_GU_PAGES = (2 * DENSE_MLP_SLICE, HIDDEN, 16, 1792)  # gate / up channels interleaved per tile
DENSE_MLP_Q1_DOWN_PAGES = (HIDDEN, DENSE_MLP_SLICE, 32, DENSE_MLP_SLICE)


def mxfp8_page_bytes(rows_per_page: int, k_per_page: int, *, bf16_scales: bool = False) -> int:
    """Bytes of one page: the fragments of its tiles x groups, then one scale pair (2 or 4 bytes) per
    (tile, group, row pair)."""

    tiles, groups = rows_per_page // 16, k_per_page // MXFP8_GROUP
    return tiles * groups * (MXFP8_FRAG_BYTES + (32 if bf16_scales else 16))


def mxfp8_fragment_byte(rr: torch.Tensor, kk: torch.Tensor) -> torch.Tensor:
    """Byte offset of element (``rr`` in 0..15, ``kk`` in 0..31) inside a 512-byte tile fragment.

    Lane ``(rr & 7) 4 + (kk & 15) / 4``, register ``(kk / 16) 2 + rr / 8``, byte ``kk & 3``: the
    m16n8k32 E4M3 A fragment the kernel loads as 16 bytes per lane.
    """

    lane = (rr & 7) * 4 + ((kk & 15) >> 2)
    reg = (kk >> 4) * 2 + (rr >> 3)
    return lane * 16 + reg * 4 + (kk & 3)


def mxfp8_page_rows(rows: int, rows_per_page: int, *, gate_up: bool = False) -> torch.Tensor:
    """int64 [row_blocks, rows_per_page]: the source row of every page row of every row block.

    Plain pages take ``rows_per_page`` consecutive rows. Gate / up pages (16 rows) take the eight gate
    channels ``8 rb .. 8 rb + 7`` as page rows 0..7 and the same eight up channels (``rows / 2`` further
    down) as page rows 8..15.
    """

    if gate_up:
        if rows_per_page != 16 or rows % 16:
            raise ValueError("gate / up pages hold 16 rows and need rows % 16 == 0")
        rb = torch.arange(rows // 16, dtype=torch.int64).view(-1, 1)
        rr = torch.arange(16, dtype=torch.int64).view(1, -1)
        return torch.where(rr < 8, 8 * rb + rr, rows // 2 + 8 * rb + (rr - 8))
    if rows % rows_per_page:
        raise ValueError("rows must be a multiple of rows_per_page")
    rb = torch.arange(rows // rows_per_page, dtype=torch.int64).view(-1, 1)
    return rb * rows_per_page + torch.arange(rows_per_page, dtype=torch.int64).view(1, -1)


def mxfp8_page_payload_source(
    rows: int, K: int, rows_per_page: int, k_per_page: int, *, gate_up: bool = False
) -> torch.Tensor:
    """int64 [pages, tiles * groups * 32 * 16]: the row-major source byte of every payload byte.

    Page ``rb k_blocks + kb`` holds row block ``rb`` x K block ``kb``; its payload is
    ``[tile][group][lane][16 B]`` with lane ``L`` byte ``e`` = element (tile row ``(L >> 2) + 8 ((e >> 2) & 1)``,
    group K ``4 (L & 3) + 16 (e >> 3) + (e & 3)``), the inverse of ``mxfp8_fragment_byte``.
    """

    page_rows = mxfp8_page_rows(rows, rows_per_page, gate_up=gate_up)
    tiles, groups, k_blocks = rows_per_page // 16, k_per_page // MXFP8_GROUP, K // k_per_page
    lane = torch.arange(32, dtype=torch.int64).view(32, 1)
    byte = torch.arange(16, dtype=torch.int64).view(1, 16)
    reg = byte >> 2
    tile_row = (lane >> 2) + 8 * (reg & 1)  # [32, 16]
    tile_k = 4 * (lane & 3) + 16 * (reg >> 1) + (byte & 3)  # [32, 16]
    tile = torch.arange(tiles, dtype=torch.int64).view(tiles, 1, 1)
    source_row = page_rows[:, 16 * tile + tile_row]  # [row_blocks, tiles, 32, 16]
    kb = torch.arange(k_blocks, dtype=torch.int64).view(k_blocks, 1, 1, 1)
    group = torch.arange(groups, dtype=torch.int64).view(1, groups, 1, 1)
    col = kb * k_per_page + MXFP8_GROUP * group + tile_k  # [k_blocks, groups, 32, 16]
    source = source_row[:, None, :, None, :, :] * K + col[None, :, None, :, :, :]
    return source.reshape(page_rows.shape[0] * k_blocks, tiles * groups * 32 * 16)


def mxfp8_page_scale_source(
    rows: int, K: int, rows_per_page: int, k_per_page: int, *, gate_up: bool = False
) -> torch.Tensor:
    """int64 [pages, tiles * groups * 8, 2]: the source index into the row-major ``[rows, K / 32]`` scale
    bytes of every scale pair: pair ``p`` of (tile, group) holds tile rows ``p`` and ``p + 8`` at that
    global K group."""

    page_rows = mxfp8_page_rows(rows, rows_per_page, gate_up=gate_up)
    tiles, groups, k_blocks = rows_per_page // 16, k_per_page // MXFP8_GROUP, K // k_per_page
    tile = torch.arange(tiles, dtype=torch.int64).view(tiles, 1, 1)
    pair = torch.arange(8, dtype=torch.int64).view(1, 8, 1)
    half = torch.arange(2, dtype=torch.int64).view(1, 1, 2)
    source_row = page_rows[:, 16 * tile + pair + 8 * half]  # [row_blocks, tiles, 8, 2]
    kb = torch.arange(k_blocks, dtype=torch.int64).view(k_blocks, 1)
    group = torch.arange(groups, dtype=torch.int64).view(1, groups)
    global_group = kb * groups + group  # [k_blocks, groups]
    source = source_row[:, None, :, None, :, :] * (K // MXFP8_GROUP) + global_group[None, :, None, :, None, None]
    return source.reshape(page_rows.shape[0] * k_blocks, tiles * groups * 8, 2)


def ue8m0_bf16_bits(scale_bytes: torch.Tensor) -> torch.Tensor:
    """int32 BF16 bit pattern of ``2^(e - 127)`` for every UE8M0 byte ``e``: ``e << 7`` for ``e >= 1`` and
    the subnormal ``2^-127`` (bits 0x0040) for byte 0, so every in-domain byte keeps its exact power of two."""

    e = scale_bytes.to(torch.int32)
    return torch.where(e == 0, torch.full_like(e, 0x0040), e << 7)


def mxfp8_pack_pages(
    payload: torch.Tensor,
    scales: torch.Tensor,
    rows_per_page: int,
    k_per_page: int,
    *,
    gate_up: bool = False,
    bf16_scales: bool = False,
) -> torch.Tensor:
    """uint8 [pages, page_bytes]: the kernel pages of a row-major E4M3 ``payload`` [rows, K] and its UE8M0
    ``scales`` [rows, K / 32] (raw scale bytes, or their BF16 bit patterns as little-endian u16)."""

    rows, K = payload.shape
    payload_source = mxfp8_page_payload_source(rows, K, rows_per_page, k_per_page, gate_up=gate_up)
    scale_source = mxfp8_page_scale_source(rows, K, rows_per_page, k_per_page, gate_up=gate_up)
    fragments = payload.reshape(-1)[payload_source]
    pairs = scales.reshape(-1)[scale_source]
    if bf16_scales:
        bits = ue8m0_bf16_bits(pairs)
        pairs = torch.stack([bits & 0xFF, (bits >> 8) & 0xFF], dim=-1).to(torch.uint8)
    return torch.cat([fragments, pairs.reshape(pairs.shape[0], -1)], dim=1)


def mxfp8_unpack_pages(
    pages: torch.Tensor,
    rows: int,
    K: int,
    rows_per_page: int,
    k_per_page: int,
    *,
    gate_up: bool = False,
    bf16_scales: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of ``mxfp8_pack_pages``: the row-major payload [rows, K] and UE8M0 scales [rows, K / 32]."""

    payload_source = mxfp8_page_payload_source(rows, K, rows_per_page, k_per_page, gate_up=gate_up)
    scale_source = mxfp8_page_scale_source(rows, K, rows_per_page, k_per_page, gate_up=gate_up)
    fragment_bytes = payload_source.shape[1]
    payload = torch.empty(rows * K, dtype=torch.uint8)
    payload[payload_source.reshape(-1)] = pages[:, :fragment_bytes].reshape(-1)
    tail = pages[:, fragment_bytes:]
    if bf16_scales:
        u16 = tail.reshape(pages.shape[0], -1, 2).to(torch.int32)
        bits = u16[..., 0] | (u16[..., 1] << 8)
        tail = torch.where(bits == 0x0040, torch.zeros_like(bits), bits >> 7).to(torch.uint8)
    scales = torch.empty(rows * (K // MXFP8_GROUP), dtype=torch.uint8)
    scales[scale_source.reshape(-1)] = tail.reshape(-1)
    return payload.view(rows, K), scales.view(rows, K // MXFP8_GROUP)


# --------------------------------------------------------------------------------------
# Verify-step head
# --------------------------------------------------------------------------------------


@dataclass
class HeadVerifyStepInputs:
    """One verify step of the head (identical on every rank) and its designed outcome.

    ``planted[i]`` is the global vocabulary id whose lm_head row is planted as the argmax of
    row ``i`` (-1 = the row is not planted); ``tie_ids[i]`` lists further ids that carry a
    byte-identical copy of that row (exact ties; the smaller id must win).
    ``expected_predict[i]`` is the designed argmax (-1 = not designed) and
    ``expected_accept`` the designed accept length (``None`` when a compared row is not
    designed).
    """

    case: int
    hidden: torch.Tensor
    residual: torch.Tensor
    norm_gamma: torch.Tensor
    draft_tokens: torch.Tensor
    accept_override: torch.Tensor
    planted: list[int]
    tie_ids: list[list[int]]
    expected_predict: torch.Tensor
    expected_accept: int | None
    target_predict: torch.Tensor
    accept_len: torch.Tensor
    hidden_norm: torch.Tensor
    top_logit: torch.Tensor

    def run_kwargs(self) -> dict[str, Any]:
        return {
            "target_predict": self.target_predict,
            "accept_len": self.accept_len,
            "hidden_norm": self.hidden_norm,
            "top_logit": self.top_logit,
        }


def head_verify_normalized_rows(step: HeadVerifyStepInputs) -> torch.Tensor:
    """BF16 Gemma RMSNorm of ``hidden + residual`` (the reference of ``hidden_norm``)."""

    z = step.hidden.float() + step.residual.float()
    rs = torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + HEAD_RMS_EPS)
    return (z * rs * (1.0 + step.norm_gamma.float())).to(torch.bfloat16)


def head_verify_chain_accept(draft_tokens: torch.Tensor, target_predict: torch.Tensor, override: int) -> int:
    """The accept rule: the override when positive, else 1 + leading ``draft[j] == predict[j - 1]``."""

    if override > 0:
        return override
    draft, predict = draft_tokens.tolist(), target_predict.tolist()
    accepted = 0
    for j in range(1, TOKENS):
        if draft[j] != predict[j - 1]:
            break
        accepted += 1
    return accepted + 1


def _head_tie_design(case: int, planted: list[int], gen: torch.Generator, world_size: int) -> list[list[int]]:
    """Exact-duplicate ids of the tie cases.

    Case 3: row 0 across two ranks (2 / 11 on 16 ranks, 2 / 6 on 8), row 2 inside rank 5, row 4 across three ranks
    (0 / 7 / 15, or 0 / 7 / 4), row 6 at three consecutive ids of rank 3.
    Case 8 (the top of the shards): every row planted at a local id in the upper part of its shard; row 1 ties the last
    id of rank 0 with the first id of rank 1 (rank 0 wins: the smaller gid, whatever the local ids), rows 3 and 5 tie two
    adjacent ids around the highest local id a 14-bit field holds (16383 / 16384 on 8 ranks; the shard's last two ids
    on 16 ranks), row 7 ties the last id of the last rank with the id before it.
    """

    shard = head_vocab_shard(world_size)
    ties: list[list[int]] = [[] for _ in range(TOKENS)]
    if case not in (3, 8):
        return ties

    def local(rank: int) -> int:
        return int(torch.randint(0, shard - 4, (1,), generator=gen, device=gen.device))

    if case == 3:
        far, other = (11, 15) if world_size == 16 else (6, 4)
        planted[0] = 2 * shard + local(2)
        ties[0] = [far * shard + local(far)]
        base = 5 * shard + local(5)
        planted[2], ties[2] = base, [base + 3]
        planted[4] = local(0)
        ties[4] = [7 * shard + local(7), other * shard + local(other)]
        base = 3 * shard + local(3)
        planted[6], ties[6] = base, [base + 1, base + 2]
        return ties
    top = max(shard // 2, shard - 4096)
    for row in range(TOKENS):
        rank = (3 * row + 1) % world_size
        planted[row] = rank * shard + top + int(torch.randint(0, shard - top - 1, (1,), generator=gen, device=gen.device))
    planted[1], ties[1] = shard - 1, [shard]
    edge = min(shard - 1, 16384)
    planted[3], ties[3] = 7 * shard + edge - 1, [7 * shard + edge]
    planted[5], ties[5] = 2 * shard + edge - 1, [2 * shard + edge]
    planted[7], ties[7] = world_size * shard - 2, [world_size * shard - 1]
    return ties


def make_head_verify_step_inputs(
    device: torch.device, *, seed: int, case: int = 0, world_size: int = WORLD_SIZE
) -> HeadVerifyStepInputs:
    """Shared layer inputs, norm weight, drafts, override and the planted design of ``case``.

    Cases: 0 every row planted, four accepted drafts; 1 no draft accepted; 2 every draft
    accepted; 3 exact logit ties (planted copies at several ids, the smaller id wins);
    4 natural logits (no plants, random drafts); 5 planted, random drafts, override 8;
    6 planted, six accepted drafts, override 3; 7 row 0 all-zero (argmax id 0), row 1 scaled
    by 2^-40 (natural), the other rows planted, one accepted draft; 8 every row planted near the
    top of a shard with ties at the shard edges, two accepted drafts.
    """

    if case not in HEAD_CASES_TP8:
        raise ValueError(f"case must be one of {HEAD_CASES_TP8}, got {case}")
    check_world_size(world_size)
    gen = make_generator(device, seed)
    hidden = _bf16((TOKENS, HIDDEN), gen, 2.0)
    residual = _bf16((TOKENS, HIDDEN), gen, 3.0)
    norm_gamma = _bf16((HIDDEN,), gen, 0.3)
    if case == 7:
        hidden[0].zero_()
        residual[0].zero_()
        hidden[1] = (hidden[1].float() * 2.0**-40).to(torch.bfloat16)
        residual[1] = (residual[1].float() * 2.0**-40).to(torch.bfloat16)
    plant_rows = {0: range(TOKENS), 1: range(TOKENS), 2: range(TOKENS), 3: range(TOKENS), 4: range(0),
                  5: range(TOKENS), 6: range(TOKENS), 7: range(2, TOKENS), 8: range(TOKENS)}[case]
    accepted = {0: 3, 1: 0, 2: 7, 3: 5, 4: None, 5: None, 6: 6, 7: 1, 8: 2}[case]
    override = {5: 8, 6: 3}.get(case, 0)
    planted = [-1] * TOKENS
    for row in plant_rows:
        planted[row] = int(torch.randint(0, HEAD_VOCAB, (1,), generator=gen, device=gen.device))
    tie_ids = _head_tie_design(case, planted, gen, world_size)
    expected = list(planted)
    if case == 7:
        expected[0] = 0
    draft = torch.randint(0, HEAD_VOCAB, (TOKENS,), generator=gen, device=gen.device, dtype=torch.int64)
    if accepted is not None:
        for j in range(1, accepted + 1):
            draft[j] = expected[j - 1]
        if accepted + 1 < TOKENS:
            mismatch = (expected[accepted] + 1) % HEAD_VOCAB if expected[accepted] >= 0 else int(draft[accepted + 1])
            draft[accepted + 1] = mismatch
    expected_accept = override if override > 0 else (
        accepted + 1 if accepted is not None and all(expected[j] >= 0 for j in range(min(accepted + 1, TOKENS - 1))) else None)
    i32 = {"dtype": torch.int32, "device": device}
    return HeadVerifyStepInputs(
        case=case,
        hidden=hidden,
        residual=residual,
        norm_gamma=norm_gamma,
        draft_tokens=draft.to(torch.int32),
        accept_override=torch.full((1,), override, **i32),
        planted=planted,
        tie_ids=tie_ids,
        expected_predict=torch.tensor(expected, dtype=torch.int64),
        expected_accept=expected_accept,
        target_predict=torch.empty((TOKENS,), **i32),
        accept_len=torch.empty((1,), **i32),
        hidden_norm=torch.empty((TOKENS, HIDDEN), dtype=torch.bfloat16, device=device),
        top_logit=torch.empty((TOKENS,), dtype=torch.float32, device=device),
    )


def make_head_verify_weights(
    device: torch.device, seed: int, rank: int, step: HeadVerifyStepInputs, world_size: int = WORLD_SIZE
) -> dict[str, Any]:
    """Keyword arguments of ``HeadVerifyDecodeTp16Wrapper.plan`` for this rank.

    The shard (``head_vocab_shard(world_size)`` rows) is Gaussian with scale ``HIDDEN^-1/2`` from a
    rank-dependent seed; the rows of the ids planted on this rank are replaced by ``B(8 n / |n|^2)``
    of the normalized row ``n`` (logit about 8, well above the natural maximum), identical bytes
    for every id of a tie set. ``norm_gamma`` is the step's shared norm weight.
    """

    rows_per_rank = head_vocab_shard(world_size)
    local = make_generator(device, seed + 1000 + rank)
    shard = _bf16((rows_per_rank, HIDDEN), local, HIDDEN**-0.5)
    rows = head_verify_normalized_rows(step).float()
    lo, hi = rank * rows_per_rank, (rank + 1) * rows_per_rank
    for row in range(TOKENS):
        ids = [step.planted[row], *step.tie_ids[row]] if step.planted[row] >= 0 else []
        for gid in ids:
            if lo <= gid < hi:
                n = rows[row]
                shard[gid - lo] = (HEAD_PLANT_LOGIT * n / n.square().sum()).to(torch.bfloat16)
    return {"norm_gamma": step.norm_gamma, "lm_head_shard": shard}


# --------------------------------------------------------------------------------------
# Draft-step head
# --------------------------------------------------------------------------------------


@dataclass
class HeadDraftStepInputs:
    """One draft step of the head (identical on every rank) and its designed outcome.

    ``x`` holds ``HEAD_DRAFT_ROWS`` candidate rows; the fixture selects row ``selected_row``
    through the device word ``row_sel`` (= ``selected_row + 1``). ``planted[i]`` is the global
    vocabulary id whose lm_head row is planted as the argmax of row ``i`` (-1 = the row is not
    planted); ``tie_ids[i]`` lists further ids that carry a byte-identical copy of that row
    (exact ties; the smaller id must win); ``expected_token[i]`` is the designed argmax of row
    ``i`` (-1 = not designed); ``zero_row`` is the index of the all-zero row (-1 = none).
    """

    case: int
    x: torch.Tensor
    residual: torch.Tensor
    norm_gamma: torch.Tensor
    row_sel: torch.Tensor
    selected_row: int
    planted: list[int]
    tie_ids: list[list[int]]
    expected_token: torch.Tensor
    zero_row: int
    token: torch.Tensor
    hidden_norm: torch.Tensor
    top_logit: torch.Tensor

    def run_kwargs(self) -> dict[str, Any]:
        return {"token": self.token, "hidden_norm": self.hidden_norm, "top_logit": self.top_logit}


def head_draft_normalized_rows(step: HeadDraftStepInputs) -> torch.Tensor:
    """BF16 Gemma RMSNorm of every row of ``x + residual`` (row ``r`` is the reference of ``hidden_norm`` at ``row_sel = r + 1``)."""

    z = step.x.float() + step.residual.float()
    rs = torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + HEAD_RMS_EPS)
    return (z * rs * (1.0 + step.norm_gamma.float())).to(torch.bfloat16)


def make_head_draft_step_inputs(device: torch.device, *, seed: int, case: int = 0) -> HeadDraftStepInputs:
    """Shared candidate rows, the zero residual, the norm weight, the device word and the planted design of ``case``.

    Cases: 0 every row planted, ``row_sel = 1 + seed mod 8``; 1 every row planted, ``row_sel = 8``;
    2 every row planted, ``row_sel = 1``; 3 exact logit ties (planted copies at several ids, the
    smaller id wins), ``row_sel = 1``; 4 natural logits (no plants), ``row_sel = 1 + seed mod 8``;
    5 row 0 all-zero (argmax id 0), row 1 scaled by 2^-40 (natural), the other rows planted,
    ``row_sel = 1``.
    """

    if case not in HEAD_DRAFT_CASES:
        raise ValueError(f"case must be one of {HEAD_DRAFT_CASES}, got {case}")
    rows = HEAD_DRAFT_ROWS
    gen = make_generator(device, seed)
    x = _bf16((rows, HIDDEN), gen, 3.6)
    residual = torch.zeros((1, HIDDEN), dtype=torch.bfloat16, device=device)
    norm_gamma = _bf16((HIDDEN,), gen, 0.3)
    zero_row = -1
    if case == 5:
        x[0].zero_()
        x[1] = (x[1].float() * 2.0**-40).to(torch.bfloat16)
        zero_row = 0
    plant_rows = {0: range(rows), 1: range(rows), 2: range(rows), 3: range(rows), 4: range(0), 5: range(2, rows)}[case]
    selected = {0: seed % rows, 1: rows - 1, 2: 0, 3: 0, 4: seed % rows, 5: 0}[case]
    planted = [-1] * rows
    for row in plant_rows:
        planted[row] = int(torch.randint(0, HEAD_VOCAB, (1,), generator=gen, device=gen.device))
    tie_ids = _head_tie_design(case, planted, gen)
    expected = list(planted)
    if case == 5:
        expected[0] = 0
    i32 = {"dtype": torch.int32, "device": device}
    return HeadDraftStepInputs(
        case=case,
        x=x,
        residual=residual,
        norm_gamma=norm_gamma,
        row_sel=torch.full((1,), selected + 1, **i32),
        selected_row=selected,
        planted=planted,
        tie_ids=tie_ids,
        expected_token=torch.tensor(expected, dtype=torch.int64),
        zero_row=zero_row,
        token=torch.empty((1,), **i32),
        hidden_norm=torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=device),
        top_logit=torch.empty((1,), dtype=torch.float32, device=device),
    )


def make_head_draft_weights(
    device: torch.device, seed: int, rank: int, step: HeadDraftStepInputs
) -> dict[str, Any]:
    """Keyword arguments of ``HeadDraftDecodeTp16Wrapper.plan`` for this rank.

    The shard is Gaussian with scale ``HIDDEN^-1/2`` from a rank-dependent seed; the rows of
    the ids planted on this rank are replaced by ``B(8 n / |n|^2)`` of the normalized candidate
    row ``n`` (logit about 8, well above the natural maximum), identical bytes for every id of
    a tie set, so that every candidate row has a known argmax whichever one ``row_sel``
    selects. ``norm_gamma`` is the step's shared norm weight.
    """

    local = make_generator(device, seed + 1000 + rank)
    shard = _bf16((HEAD_VOCAB_SHARD, HIDDEN), local, HIDDEN**-0.5)
    rows = head_draft_normalized_rows(step).float()
    lo, hi = rank * HEAD_VOCAB_SHARD, (rank + 1) * HEAD_VOCAB_SHARD
    for row in range(HEAD_DRAFT_ROWS):
        ids = [step.planted[row], *step.tie_ids[row]] if step.planted[row] >= 0 else []
        for gid in ids:
            if lo <= gid < hi:
                n = rows[row]
                shard[gid - lo] = (HEAD_PLANT_LOGIT * n / n.square().sum()).to(torch.bfloat16)
    return {"norm_gamma": step.norm_gamma, "lm_head_shard": shard}


def head_draft_page_source_blocks(device: torch.device | str = "cpu") -> torch.Tensor:
    """Source 16-byte block of every 16-byte block of the packed lm_head pages of the draft head.

    ``plan()`` re-lays the BF16 [12504, 7168] shard losslessly into 179,257,344 bytes of stream
    items. The shard is cut into 1563 units of 8 rows and eight K slices of 896 (slice ``w``);
    the image of the unit pair ``u0, u0 + 1`` (a 16-row tile; CTA ``c`` owns the five tiles of
    units ``10 c .. 10 c + 9``) starts at byte ``u0 * 114688`` and holds, per K quarter ``h``
    (14 k16 steps) and group ``p`` (slices ``2 p, 2 p + 1``), one 14336-byte item of two 7168-byte
    member images of 14 steps x 512 bytes; a step holds the four row-major 8x8 BF16 matrices
    ``[rows 0-7 | k 0-7][rows 8-15 | k 0-7][rows 0-7 | k 8-15][rows 8-15 | k 8-15]`` of the
    16 x 16 tile (16-byte matrix rows). The 43 units after unit 1520 are stored as two four-row
    tail tasks of 57344 bytes each: four group items of 14336 bytes whose 16 matrix rows ``m``
    carry vocabulary row ``m % 4`` of the task at K segment ``m // 4`` (224 wide) of every slice.
    Returns int64 ``[11203584]``: for 16-byte block ``b`` of the packed buffer (8 BF16 values),
    the index ``row * 896 + k // 8`` of its source block in the row-major shard.
    """

    kw = {"dtype": torch.int64, "device": device}
    grid, unit_rows, slice_k, slice_steps, slices = 152, 8, 896, 56, 8
    unit_bytes = slices * unit_rows * slice_k * 2  # 114688
    base_units, tail_tasks = grid * 10, 2 * (HEAD_VOCAB_SHARD // unit_rows - grid * 10)  # 1520, 86
    half_steps, groups, slot_bytes, member_bytes = 14, 4, 14336, 7168
    tail_steps, tail_task_bytes = 14, 57344
    blocks_per_row = HIDDEN // 8
    source = torch.empty(HEAD_DRAFT_PAGE_BLOCKS, **kw)
    # base tiles: per CTA 5 tiles x 8 slices x 56 steps x 32 lanes 16-byte records
    cta, idx = torch.meshgrid(torch.arange(grid, **kw), torch.arange(5 * slices * slice_steps * 32, **kw), indexing="ij")
    cta, idx = cta.reshape(-1), idx.reshape(-1)
    lane, rem = idx & 31, idx >> 5
    j, page = rem % slice_steps, rem // slice_steps
    slice_, tile = page % slices, page // slices
    u0 = cta * 10 + 2 * tile
    q, r = lane >> 3, lane & 7
    row = u0 * unit_rows + ((q & 1) << 3) + r
    k0 = slice_ * slice_k + j * 16 + ((q >> 1) << 3)
    dst = (u0 * unit_bytes + ((j // half_steps) * groups + slice_ // 2) * slot_bytes + (slice_ % 2) * member_bytes
           + (j % half_steps) * 512 + q * 128 + r * 16)
    source[dst // 16] = row * blocks_per_row + k0 // 8
    # tail tasks: per task 8 slices x 14 steps x 32 lanes 16-byte records
    task, idx = torch.meshgrid(torch.arange(tail_tasks, **kw), torch.arange(slices * tail_steps * 32, **kw), indexing="ij")
    task, idx = task.reshape(-1), idx.reshape(-1)
    unit, row_half = base_units + (task >> 1), task & 1
    lane, rem = idx & 31, idx >> 5
    j, slice_ = rem % tail_steps, rem // tail_steps
    q, r = lane >> 3, lane & 7
    mma_row = ((q & 1) << 3) + r
    row = unit * unit_rows + row_half * 4 + mma_row % 4
    k0 = slice_ * slice_k + ((mma_row // 4) * tail_steps + j) * 16 + ((q >> 1) << 3)
    dst = (unit * unit_bytes + row_half * tail_task_bytes + (slice_ // 2) * slot_bytes + (slice_ % 2) * member_bytes
           + j * 512 + q * 128 + r * 16)
    source[dst // 16] = row * blocks_per_row + k0 // 8
    return source


def head_draft_pack_pages(lm_head_shard: torch.Tensor) -> torch.Tensor:
    """The packed pages (uint8 [179257344]) of a BF16 [12504, 7168] shard by the documented block map."""

    source = head_draft_page_source_blocks(lm_head_shard.device)
    blocks = lm_head_shard.contiguous().view(torch.int16).view(-1, 8)
    return blocks[source].reshape(-1).view(torch.uint8)


def head_draft_unpack_pages(pages: torch.Tensor) -> torch.Tensor:
    """The BF16 [12504, 7168] shard recovered from its packed pages (uint8 [179257344]): the inverse map."""

    source = head_draft_page_source_blocks(pages.device)
    blocks = pages.contiguous().view(torch.int16).view(-1, 8)
    out = torch.empty_like(blocks)
    out[source] = blocks
    return out.view(torch.bfloat16).view(HEAD_VOCAB_SHARD, HIDDEN)


# --------------------------------------------------------------------------------------
# NextN glue
# --------------------------------------------------------------------------------------


@dataclass
class NextnGlueStepInputs:
    """One NextN glue call (identical on every rank) with its replicated weights, ``tokens`` rows
    (8 for the verify step, 1 for the draft chain).

    ``embed_table`` and the two Gemma weights are replicated model tensors shared by every
    weight set of a case; ``case`` names the fixture variant (see
    ``make_nextn_glue_step_inputs``).
    """

    vocab: int
    case: int
    tokens: torch.Tensor
    prev_hidden: torch.Tensor
    positions: torch.Tensor
    embed_table: torch.Tensor
    enorm_gamma: torch.Tensor
    hnorm_gamma: torch.Tensor
    h: torch.Tensor

    def run_kwargs(self) -> dict[str, Any]:
        return {"h": self.h}


def _bf16_rows(rows: int, gen: torch.Generator, scale: float) -> torch.Tensor:
    """BF16 [rows, HIDDEN] Gaussian table drawn in row chunks (bounded FP32 temporaries)."""

    table = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=gen.device)
    for start in range(0, rows, 4096):
        stop = min(rows, start + 4096)
        table[start:stop] = _bf16((stop - start, HIDDEN), gen, scale)
    return table


def make_nextn_glue_step_inputs(
    device: torch.device, *, seed: int, vocab: int, case: int = 0, tokens: int = TOKENS
) -> NextnGlueStepInputs:
    """Shared call inputs and replicated weights of one fixture ``case`` at table size ``vocab``,
    ``tokens`` rows (8 for the verify step, 1 for the draft chain).

    Case 0: Gaussian table (scale 0.5), hidden rows (scale 1) and Gemma weights (scale 0.1),
    random ids with one repeated pair (several rows), positions >= 1. The other cases edit that
    fixture inside the data contract: 1 ids ``[0, V-1, t, t, t, t, 0, V-1]`` (the first / last
    table rows and repeated ids; one row: ``[V-1]``); 2 ``positions[0] = positions[5] = 0``
    (those embedding rows are zero before the norm; one row: ``positions[0] = 0``); 3
    ``prev_hidden`` row 0 all-zero and row 1 scaled by 2^-40 (the norm statistic of that row is
    dominated by epsilon; one row: the row all-zero); 4 ``enorm_gamma[::7] = -1`` and
    ``hnorm_gamma[::11] = -1`` (``1 + gamma`` is exactly zero on those channels).
    """

    if (vocab, case) not in NEXTN_GLUE_CASES:
        raise ValueError(f"(vocab, case) must be one of {NEXTN_GLUE_CASES}, got {(vocab, case)}")
    if tokens < 1:
        raise ValueError(f"tokens must be positive, got {tokens}")
    gen = make_generator(device, seed)
    embed_table = _bf16_rows(vocab, gen, 0.5)
    enorm_gamma = _bf16((HIDDEN,), gen, 0.1)
    hnorm_gamma = _bf16((HIDDEN,), gen, 0.1)
    prev_hidden = _bf16((tokens, HIDDEN), gen, 1.0)
    ids = torch.randint(0, vocab, (tokens,), generator=gen, device=device, dtype=torch.int32)
    if tokens > 1:
        ids[tokens - 1] = ids[0]
    first = int(torch.randint(1, 1 << 17, (1,), generator=gen, device=device))
    positions = (first + torch.arange(tokens, device=device)).to(torch.int64)
    if case == 1:
        repeated = int(ids[min(2, tokens - 1)])
        pattern = [0, vocab - 1, repeated, repeated, repeated, repeated, 0, vocab - 1]
        ids = torch.tensor(pattern[:tokens] if tokens > 1 else [vocab - 1], dtype=torch.int32, device=device)
    elif case == 2:
        positions[0] = 0
        if tokens > 5:
            positions[5] = 0
    elif case == 3:
        prev_hidden[0].zero_()
        if tokens > 1:
            prev_hidden[1] = (prev_hidden[1].float() * 2.0**-40).to(torch.bfloat16)
    elif case == 4:
        enorm_gamma[::7] = -1.0
        hnorm_gamma[::11] = -1.0
    return NextnGlueStepInputs(
        vocab=vocab,
        case=case,
        tokens=ids,
        prev_hidden=prev_hidden,
        positions=positions,
        embed_table=embed_table,
        enorm_gamma=enorm_gamma,
        hnorm_gamma=hnorm_gamma,
        h=torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device),
    )


def make_nextn_glue_weights(
    device: torch.device, seed: int, rank: int, step: NextnGlueStepInputs
) -> dict[str, Any]:
    """Keyword arguments of ``NextnGlueDecodeTp16Wrapper.plan`` for this rank.

    The eh_proj slice (rows ``[448 rank, 448 rank + 448)`` over K = 14336) is Gaussian with
    scale ``K^-1/2`` from a rank-dependent seed; the table and the two Gemma weights are the
    step's replicated tensors.
    """

    local = make_generator(device, seed + 1000 + rank)
    shard = _bf16((NEXTN_GLUE_OWNER_ROWS, NEXTN_GLUE_PROJ_K), local, NEXTN_GLUE_PROJ_K**-0.5)
    return {
        "embed_table": step.embed_table,
        "enorm_gamma": step.enorm_gamma,
        "hnorm_gamma": step.hnorm_gamma,
        "eh_proj_shard": shard,
    }


def _gemma_norm_bf16(rows: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """``B(FP32(v) (mean(FP32(v)^2) + eps)^-1/2 (1 + FP32(gamma)))`` with an exactly rounded rsqrt."""

    v = rows.float()
    mean = v.square().mean(dim=-1, keepdim=True)
    rs = torch.rsqrt((mean + NEXTN_GLUE_RMS_EPS).double()).float()
    return (v * rs * (1.0 + gamma.float())).to(torch.bfloat16)


def nextn_glue_reference_slice(step: NextnGlueStepInputs, eh_proj_shard: torch.Tensor) -> torch.Tensor:
    """This rank's BF16 [8, 448] slice of ``h``: one FP32 fold over the complete K, one BF16 rounding."""

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        embedded = step.embed_table[step.tokens.long()]
        embedded = torch.where((step.positions == 0)[:, None], torch.zeros_like(embedded), embedded)
        a = _gemma_norm_bf16(embedded, step.enorm_gamma)
        b = _gemma_norm_bf16(step.prev_hidden, step.hnorm_gamma)
        folded = torch.cat((a, b), dim=-1).float() @ eh_proj_shard.float().T
    finally:
        torch.set_float32_matmul_precision(previous)
    return folded.to(torch.bfloat16)


def nextn_glue_reference(step: NextnGlueStepInputs, eh_proj_shard: torch.Tensor) -> torch.Tensor:
    """The complete BF16 [8, 7168] reference of ``h``: the rank slices gathered in rank order (collective)."""

    local = nextn_glue_reference_slice(step, eh_proj_shard).contiguous()
    slices = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(slices, local)
    return torch.cat(slices, dim=-1)


def _bf16_neighbors(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The BF16 values adjacent to each element of the BF16 tensor (toward -inf, toward +inf), as FP32."""

    bits = values.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    sign = bits >> 15
    magnitude = bits & 0x7FFF
    zero = magnitude == 0
    up = torch.where(zero, torch.full_like(bits, 0x0001), (sign << 15) | torch.where(sign == 0, magnitude + 1, magnitude - 1))
    down = torch.where(zero, torch.full_like(bits, 0x8001), (sign << 15) | torch.where(sign == 0, magnitude - 1, magnitude + 1))

    def as_f32(code: torch.Tensor) -> torch.Tensor:
        return ((code + 0x8000) % 0x10000 - 0x8000).to(torch.int16).view(torch.bfloat16).float()

    return as_f32(down), as_f32(up)


def nextn_glue_band_check(reference: torch.Tensor, actual: torch.Tensor) -> dict[str, float | int]:
    """Element statistics of ``actual`` against the BF16 ``reference``.

    An element is inside the band when it equals the reference, is one of its two BF16
    neighbours, or differs by at most ``NEXTN_GLUE_BAND_FLOOR`` times the RMS of its
    reference row (the FP32 fold association and the inverse square root may move an
    element across one BF16 rounding boundary; below the floor a BF16 step is finer than
    those perturbations). Returns the counts; ``outside`` must be zero.
    """

    a, b = actual.float(), reference.float()
    down, up = _bf16_neighbors(reference)
    identical = a == b
    adjacent = identical | (a == down) | (a == up)
    floor = NEXTN_GLUE_BAND_FLOOR * b.square().mean(dim=-1, keepdim=True).sqrt()
    near = (a - b).abs() <= floor
    return {
        "elements": int(a.numel()),
        "nonidentical": int((~identical).sum()),
        "adjacent_only": int((adjacent & ~identical).sum()),
        "near_zero_only": int((near & ~adjacent).sum()),
        "outside": int((~(adjacent | near)).sum()),
        "max_abs_error": float((a - b).abs().max()),
    }


NEXTN_GLUE_PAGE_K = 896  # K columns per eh_proj weight page
NEXTN_GLUE_TILE_ROWS = 32  # output rows per weight page: two 16-row tensor-core subtiles


def nextn_glue_page_source_index(device: torch.device | str = "cpu") -> torch.Tensor:
    """Source element of every BF16 element of the packed eh_proj pages.

    ``plan()`` re-lays the BF16 [448, 14336] slice losslessly into 224 pages of 57344 bytes:
    page ``16 tile + kb`` holds rows ``[32 tile, 32 tile + 32)`` over K ``[896 kb, 896 kb + 896)``
    as ``[subtile 2][k16 step pair 28][lane 32][even step 8 values | odd step 8 values]``; a
    lane's eight values of one k16 step are ``(row g8, k 2t), (g8, 2t+1), (g8+8, 2t),
    (g8+8, 2t+1), (g8, 2t+8), (g8, 2t+9), (g8+8, 2t+8), (g8+8, 2t+9)`` with ``g8 = lane >> 2``
    and ``t = lane & 3`` (rows relative to the subtile, k relative to the step). Returns int64
    ``[448 * 14336]``: for position ``p`` of the packed buffer (counted in BF16 elements), the
    flat row-major index of its source element in the slice.
    """

    rows, k_total, kpp = NEXTN_GLUE_OWNER_ROWS, NEXTN_GLUE_PROJ_K, NEXTN_GLUE_PAGE_K
    tile_rows, sub_rows = NEXTN_GLUE_TILE_ROWS, NEXTN_GLUE_TILE_ROWS // 2
    k_blocks, ksteps = k_total // kpp, kpp // 16
    per_page = ksteps * 32 * 2
    frag = torch.arange(rows // tile_rows * k_blocks * per_page, dtype=torch.int64, device=device)
    page, rem = frag // per_page, frag % per_page
    tile, kb = page // k_blocks, page % k_blocks
    sub, inner = rem // (ksteps * 32), rem % (ksteps * 32)
    ks, lane = inner >> 5, inner & 31
    g8, tig = lane >> 2, lane & 3
    row0 = tile * tile_rows + sub * sub_rows + g8
    k0 = kb * kpp + ks * 16 + tig * 2
    dst = (
        page * (kpp * tile_rows)
        + sub * (kpp * sub_rows)
        + (ks // 2) * (sub_rows * 32)
        + lane * 16
        + (ks & 1) * 8
    )
    row = torch.stack([row0, row0, row0 + 8, row0 + 8, row0, row0, row0 + 8, row0 + 8], dim=1)
    col = k0[:, None] + torch.tensor([0, 1, 0, 1, 8, 9, 8, 9], dtype=torch.int64, device=device)
    source = torch.empty(rows * k_total, dtype=torch.int64, device=device)
    positions = dst[:, None] + torch.arange(8, dtype=torch.int64, device=device)
    source[positions.flatten()] = (row * k_total + col).flatten()
    return source


def nextn_glue_pack_pages(eh_proj_shard: torch.Tensor) -> torch.Tensor:
    """The packed pages (uint8 [12845056]) of a BF16 [448, 14336] slice by the documented index map."""

    source = nextn_glue_page_source_index(eh_proj_shard.device)
    words = eh_proj_shard.contiguous().view(torch.int16).flatten()[source]
    return words.view(torch.uint8)


def nextn_glue_unpack_pages(pages: torch.Tensor) -> torch.Tensor:
    """The BF16 [448, 14336] slice recovered from its packed pages (uint8 [12845056]): the inverse map."""

    source = nextn_glue_page_source_index(pages.device)
    words = pages.contiguous().view(torch.int16).flatten()
    out = torch.empty_like(words)
    out[source] = words
    return out.view(torch.bfloat16).view(NEXTN_GLUE_OWNER_ROWS, NEXTN_GLUE_PROJ_K)


NEXTN_GLUE_DRAFT_PAGE_K = 448  # K columns per eh_proj weight page of the single-token module
NEXTN_GLUE_DRAFT_PAGE_ROWS = 16  # output rows per weight page of the single-token module: one tensor-core tile


def nextn_glue_draft_page_source_index(device: torch.device | str = "cpu") -> torch.Tensor:
    """Source element of every BF16 element of the packed eh_proj pages of the single-token module.

    Its ``plan()`` re-lays the BF16 [448, 14336] slice losslessly into 896 pages of 14336 bytes:
    page ``32 tile + kb`` holds rows ``[16 tile, 16 tile + 16)`` over K ``[448 kb, 448 kb + 448)``
    as ``[k16 step 28][lane 32][8 values]``; a lane's eight values of one k16 step are
    ``(row g8, k 2t), (g8, 2t+1), (g8+8, 2t), (g8+8, 2t+1), (g8, 2t+8), (g8, 2t+9), (g8+8, 2t+8),
    (g8+8, 2t+9)`` with ``g8 = lane >> 2`` and ``t = lane & 3`` (rows relative to the tile, k
    relative to the step). Returns int64 ``[448 * 14336]``: for position ``p`` of the packed
    buffer (counted in BF16 elements), the flat row-major index of its source element in the slice.
    """

    rows, k_total = NEXTN_GLUE_OWNER_ROWS, NEXTN_GLUE_PROJ_K
    kpp, tile_rows = NEXTN_GLUE_DRAFT_PAGE_K, NEXTN_GLUE_DRAFT_PAGE_ROWS
    k_blocks, ksteps = k_total // kpp, kpp // 16
    per_page = ksteps * 32
    frag = torch.arange(rows // tile_rows * k_blocks * per_page, dtype=torch.int64, device=device)
    page, rem = frag // per_page, frag % per_page
    tile, kb = page // k_blocks, page % k_blocks
    ks, lane = rem >> 5, rem & 31
    g8, tig = lane >> 2, lane & 3
    row0 = tile * tile_rows + g8
    k0 = kb * kpp + ks * 16 + tig * 2
    dst = page * (kpp * tile_rows) + (ks * 32 + lane) * 8
    row = torch.stack([row0, row0, row0 + 8, row0 + 8, row0, row0, row0 + 8, row0 + 8], dim=1)
    col = k0[:, None] + torch.tensor([0, 1, 0, 1, 8, 9, 8, 9], dtype=torch.int64, device=device)
    source = torch.empty(rows * k_total, dtype=torch.int64, device=device)
    positions = dst[:, None] + torch.arange(8, dtype=torch.int64, device=device)
    source[positions.flatten()] = (row * k_total + col).flatten()
    return source


def nextn_glue_draft_pack_pages(eh_proj_shard: torch.Tensor) -> torch.Tensor:
    """The packed pages (uint8 [12845056]) of a BF16 [448, 14336] slice for the single-token module."""

    source = nextn_glue_draft_page_source_index(eh_proj_shard.device)
    words = eh_proj_shard.contiguous().view(torch.int16).flatten()[source]
    return words.view(torch.uint8)


def nextn_glue_draft_unpack_pages(pages: torch.Tensor) -> torch.Tensor:
    """The BF16 [448, 14336] slice recovered from the single-token module's packed pages: the inverse map."""

    source = nextn_glue_draft_page_source_index(pages.device)
    words = pages.contiguous().view(torch.int16).flatten()
    out = torch.empty_like(words)
    out[source] = words
    return out.view(torch.bfloat16).view(NEXTN_GLUE_OWNER_ROWS, NEXTN_GLUE_PROJ_K)


# --------------------------------------------------------------------------------------
# MXFP8 MoE (eight tokens)
# --------------------------------------------------------------------------------------


def make_moe_mxfp8_weights(
    device: torch.device, seed: int, rank: int, case: int = 0, *, world_size: int = WORLD_SIZE
) -> dict[str, Any]:
    """Keyword arguments of ``MoeMxfp8DecodeTp16Wrapper.plan`` for this rank.

    The layer norm weight, the router and its bias are replicated on every rank (routing
    must agree across the group), so they come from a generator seeded by ``seed``
    alone; the expert and shared-expert F slices (``moe_slice(world_size)`` columns) are
    rank-local and use a rank-dependent seed. ``case`` selects a fixture variant of the same shapes: 2 multiplies every
    nonzero gate / up scale (routed and shared) by four so that the activation clamps are
    active, 4 zeroes every fourth MXFP8 group of the four weight tensors (payload 0 with
    scale byte 0), 5 raises the bias of four experts so that every token selects them,
    6 raises the bias of three experts and gives two further experts byte-identical router
    rows and equal bias (an exact tie for the fourth slot, which the smaller id must win),
    7 raises the bias of one expert whose gate / up rows carry saturated E4M3 codes in
    their first group and whose down rows carry the smallest scale byte in their first
    group; the other cases leave the weights unchanged.
    """

    if case not in MOE_MXFP8_CASES:
        raise ValueError(f"case must be one of {MOE_MXFP8_CASES}, got {case}")
    gen = make_generator(device, seed)
    local = make_generator(device, seed + 1000 + rank)
    f_slice = moe_slice(world_size)
    slice_groups = f_slice // 32
    router = _bf16((EXPERTS, HIDDEN), gen, 0.02)
    bias = _f32((EXPERTS,), gen, 0.1)
    gate_up = _e4m3_bytes((EXPERTS, 2 * f_slice, HIDDEN), local, 0.5)
    gate_up_scales = _byte_range(
        (EXPERTS, 2 * f_slice, HIDDEN_GROUPS), local, UE8M0_LOW, UE8M0_HIGH
    )
    down = _e4m3_bytes((EXPERTS, HIDDEN, f_slice), local, 0.5)
    down_scales = _byte_range((EXPERTS, HIDDEN, slice_groups), local, UE8M0_LOW, UE8M0_HIGH)
    sh_gate_up = _e4m3_bytes((2 * f_slice, HIDDEN), local, 0.5)
    sh_gate_up_scales = _byte_range(
        (2 * f_slice, HIDDEN_GROUPS), local, UE8M0_LOW, UE8M0_HIGH
    )
    sh_down = _e4m3_bytes((HIDDEN, f_slice), local, 0.5)
    sh_down_scales = _byte_range((HIDDEN, slice_groups), local, UE8M0_LOW, UE8M0_HIGH)
    if case == 2:
        for scales in (gate_up_scales, sh_gate_up_scales):
            nonzero = scales != 0
            scaled = (scales.to(torch.int32) + 2).clamp(max=254).to(torch.uint8)
            scales.copy_(torch.where(nonzero, scaled, scales))
    elif case == 4:
        for payload, scales in (
            (gate_up, gate_up_scales),
            (down, down_scales),
            (sh_gate_up, sh_gate_up_scales),
            (sh_down, sh_down_scales),
        ):
            groups = scales.shape[-1]
            mask = (torch.arange(groups, device=device) % 4) == 0
            scales[..., mask] = 0
            payload.view(*payload.shape[:-1], groups, 32)[..., mask, :] = 0
    elif case == 5:
        bias[list(MOE_MXFP8_FORCED_EXPERTS)] += 10.0
    elif case == 6:
        tie_a, tie_b = MOE_MXFP8_TIE_PAIR
        router[tie_b] = router[tie_a]
        bias[list(MOE_MXFP8_TIE_TRIO)] += 10.0
        bias[tie_a] = bias[tie_b] = 5.0
    elif case == 7:
        expert = MOE_MXFP8_SATURATED_EXPERT
        bias[expert] += 10.0
        codes = torch.where(
            gate_up[expert, :, :32] & 0x80 != 0,
            torch.full_like(gate_up[expert, :, :32], 0xFE),
            torch.full_like(gate_up[expert, :, :32], 0x7E),
        )
        gate_up[expert, :, :32] = codes
        down_scales[expert, :, 0] = 1
    return {
        "norm_weight": _bf16((HIDDEN,), gen, 0.1),
        "router": router,
        "bias": bias,
        "gate_up": gate_up,
        "gate_up_scales": gate_up_scales,
        "down": down,
        "down_scales": down_scales,
        "sh_gate_up": sh_gate_up,
        "sh_gate_up_scales": sh_gate_up_scales,
        "sh_down": sh_down,
        "sh_down_scales": sh_down_scales,
    }


def make_moe_nvfp4_weights(
    device: torch.device, seed: int, rank: int, *, world_size: int = WORLD_SIZE
) -> dict[str, Any]:
    """Plan tensors of a sparse layer with NVFP4 routed experts (``MOE_NVFP4_PLAN_TENSORS`` of the two layer stacks).

    Norm, router, bias and the MXFP8 shared expert are those of ``make_moe_mxfp8_weights`` (same seeds; its routed
    MXFP8 tensors are drawn and dropped, which keeps the shared expert on the same generator stream); the routed codes
    are uniform random bytes (all sixteen E2M1 codes), the E4M3 block scales lie in [2^-2, 4] and the per-expert global
    scales of gate / up and of down (replicated, like the checkpoint's whole-expert scalars) in [64, 128).
    """

    base = make_moe_mxfp8_weights(device, seed, rank, world_size=world_size)
    gen = make_generator(device, seed + 3000)
    local = make_generator(device, seed + 2000 + rank)
    f_slice = moe_slice(world_size)
    slice_rows = 2 * f_slice
    out = {k: base[k] for k in ("norm_weight", "router", "bias", "sh_gate_up", "sh_gate_up_scales", "sh_down",
                                "sh_down_scales")}
    out["gate_up_fp4"] = _random_bytes((EXPERTS, slice_rows, HIDDEN // 2), local)
    out["gate_up_fp4_scales"] = _byte_range((EXPERTS, slice_rows, HIDDEN // 16), local, E4M3_SCALE_LOW, E4M3_SCALE_HIGH)
    out["down_fp4"] = _random_bytes((EXPERTS, HIDDEN, f_slice // 2), local)
    out["down_fp4_scales"] = _byte_range((EXPERTS, HIDDEN, f_slice // 16), local, E4M3_SCALE_LOW,
                                         E4M3_SCALE_HIGH)
    out["gate_up_global"] = 64.0 + 64.0 * torch.rand((EXPERTS,), generator=gen, device=device, dtype=torch.float32)
    out["down_global"] = 64.0 + 64.0 * torch.rand((EXPERTS,), generator=gen, device=device, dtype=torch.float32)
    # Static FC2 input scale (checkpoint w2.input_global_scale) of the TP16 stacks, drawn last so the tensors above
    # keep their streams: mostly the QAT value 16, some legacy 1.0 placeholders (served as 16) and a few other powers
    # of two and a non-power; the 8-rank stacks do not read it.
    pick = torch.randint(0, 16, (EXPERTS,), generator=gen, device=device)
    choices = torch.tensor([16.0] * 11 + [1.0, 1.0, 4.0, 32.0, 24.0], dtype=torch.float32, device=device)
    out["down_input_global"] = choices[pick]
    return out


def make_dense_ffn_moe_weights(
    device: torch.device, seed: int, rank: int, *, world_size: int = WORLD_SIZE
) -> dict[str, Any]:
    """Plan tensors of a layer whose dense FFN is served as an MoE block (the runtime's layers 0..3).

    The norm weight and the first four experts of ``make_moe_mxfp8_weights`` (same seeds) stand for the rank's dense-FFN
    pieces; the runtime's loader rule ``dense_ffn_as_moe`` expands them (experts 0..3 with router 0 and bias 1, every
    other expert and the shared expert zero), so the layer is planned through ``MOE_PLAN_TENSORS``.
    """

    from inference.high_tps.msa_v2.runtime.weights import dense_ffn_as_moe

    moe = make_moe_mxfp8_weights(device, seed, rank, world_size=world_size)
    pieces = {"norm_weight": moe["norm_weight"], "gate_up": moe["gate_up"][:4],
              "gate_up_scales": moe["gate_up_scales"][:4], "down": moe["down"][:4], "down_scales": moe["down_scales"][:4]}
    # the 8-rank stack takes the compact form (the four pieces as the layer's four experts)
    return dense_ffn_as_moe(pieces, HIDDEN, device, compact=world_size == 8)


@dataclass
class MoeMxfp8StepInputs:
    """One step of the MXFP8 MoE layer (identical on every rank), ``tokens`` rows (8 for the decode step, 1 for
    the draft step)."""

    attn_out: torch.Tensor
    residual: torch.Tensor
    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor

    def run_kwargs(self) -> dict[str, Any]:
        return {
            "hidden_states": self.hidden_states,
            "residual_out": self.residual_out,
            "output": self.output,
            "route_ids": self.route_ids,
        }


def make_moe_mxfp8_step_inputs(
    device: torch.device, *, seed: int, case: int = 0, tokens: int = TOKENS
) -> MoeMxfp8StepInputs:
    """Layer inputs shared by all ranks (``tokens`` rows). ``case`` 1 zeroes token row 0 of both
    inputs, ``case`` 3 scales token row 0 of both inputs by 2^-40 (the norm statistic of that
    row is dominated by its epsilon), ``case`` 7 puts a 2^41 spike into one element of token
    row 1 (row 0 when there is one row) so that the MXFP8 groups of its normalized row span
    the exponent range; the other cases use the Gaussian rows unchanged."""

    if case not in MOE_MXFP8_CASES:
        raise ValueError(f"case must be one of {MOE_MXFP8_CASES}, got {case}")
    gen = make_generator(device, seed)
    attn_out = _bf16((tokens, HIDDEN), gen, 1.0)
    residual = _bf16((tokens, HIDDEN), gen, 1.0)
    if case == 1:
        attn_out[0].zero_()
        residual[0].zero_()
    elif case == 3:
        attn_out[0] = (attn_out[0].float() * 2.0**-40).to(torch.bfloat16)
        residual[0] = (residual[0].float() * 2.0**-40).to(torch.bfloat16)
    elif case == 7:
        attn_out[1 if tokens > 1 else 0, 0] = 2.0**41
    bf16 = {"dtype": torch.bfloat16, "device": device}
    return MoeMxfp8StepInputs(
        attn_out=attn_out,
        residual=residual,
        hidden_states=torch.empty((tokens, HIDDEN), **bf16),
        residual_out=torch.empty((tokens, HIDDEN), **bf16),
        output=torch.empty((tokens, HIDDEN), **bf16),
        route_ids=torch.empty((tokens, TOPK_EXPERTS), dtype=torch.int32, device=device),
    )


def moe_mxfp8_designed_route_set(case: int) -> set[int] | None:
    """The expert set every token must select in the designed routing cases, else None."""

    if case == 5:
        return set(MOE_MXFP8_FORCED_EXPERTS)
    if case == 6:
        return set(MOE_MXFP8_TIE_TRIO) | {min(MOE_MXFP8_TIE_PAIR)}
    return None


# --------------------------------------------------------------------------------------
# CUDA graphs and timing
# --------------------------------------------------------------------------------------
#
# Two metrics are measured per case.
#
# Headline (steady-state): one CUDA graph holding ``launches`` (default 128) consecutive
# ``run()`` calls that rotate over the weight sets, call ``i`` using set
# ``i % WEIGHT_SETS``. One CUDA event pair times a whole replay; per-call latency is
# elapsed / launches. Statistics are taken over the replays, and the reported number is
# the median of the slowest rank. Graph-launch cost and cross-rank start skew are paid
# once per replay and amortized over the calls, so this is the latency of one decode
# step in steady state.
#
# Secondary (single launch): one graph per weight set holding a single ``run()`` call,
# replayed round-robin, each replay timed by its own event pair. This includes the launch
# overhead and the start skew that the in-kernel cross-rank waits absorb; it is not
# comparable with the headline.


def _sync_ranks() -> None:
    """Drain this rank's device work, then line up all ranks."""

    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()


def capture_graph(step: Callable[[], None]) -> torch.cuda.CUDAGraph:
    """Run ``step`` once eagerly (all ranks together), then capture it into a graph."""

    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    return graph


def capture_rotating_graph(
    steps: Sequence[Callable[[], None]], launches: int = GRAPH_LAUNCHES
) -> torch.cuda.CUDAGraph:
    """Capture one graph of ``launches`` consecutive calls rotating over ``steps``.

    Call ``i`` of the graph executes ``steps[i % len(steps)]``; with eight weight sets
    consecutive calls therefore read different weights while the launch and skew
    overhead of separate replays is excluded. All calls write the same output buffers,
    which after a replay hold the result of the last call (set
    ``(launches - 1) % len(steps)``). Every step is first run once eagerly, all ranks
    together, so that nothing is initialized lazily during capture; the callers check
    the eager outputs themselves.
    """

    if not steps:
        raise ValueError("steps must not be empty")
    if launches < 1:
        raise ValueError("launches must be positive")
    for step in steps:
        step()
    _sync_ranks()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(launches):
            steps[i % len(steps)]()
    return graph


def time_rotating_graph(
    graph: torch.cuda.CUDAGraph, *, launches: int, warmup: int, samples: int
) -> dict[str, float | int]:
    """Replay a rotating graph ``samples`` times and return per-call statistics.

    Each replay is bracketed by one CUDA event pair and its elapsed time is divided by
    ``launches``. ``median_us`` / ``min_us`` / ``max_us`` are taken over the replays of
    that per-call latency; ``samples`` and ``launches`` are echoed for the report. All
    ranks are lined up before the warm-up and again before the timed loop.
    """

    if launches < 1:
        raise ValueError("launches must be positive")
    if samples < 1:
        raise ValueError("samples must be positive")
    _sync_ranks()
    for _ in range(warmup):
        graph.replay()
    _sync_ranks()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(samples)
    ]
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    per_call = [start.elapsed_time(end) * 1000.0 / launches for start, end in events]
    return {
        "median_us": statistics.median(per_call),
        "min_us": min(per_call),
        "max_us": max(per_call),
        "samples": len(per_call),
        "launches": launches,
    }


@dataclass(frozen=True)
class TimingSummary:
    """Per-launch wall time in microseconds measured with CUDA events."""

    median_us: float
    min_us: float
    max_us: float
    samples: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "median_us": self.median_us,
            "min_us": self.min_us,
            "max_us": self.max_us,
            "samples": self.samples,
        }


def time_graph_replays(
    graphs: Sequence[torch.cuda.CUDAGraph], *, warmup: int, samples: int
) -> TimingSummary:
    """Replay the graphs round-robin and time each launch with a CUDA event pair.

    Rotating over several graphs, each planned with its own weight set, keeps the
    weights of consecutive launches out of the L2 cache. Every launch pays the graph
    launch cost and the cross-rank start skew, so this is the secondary metric.
    """

    for i in range(warmup):
        graphs[i % len(graphs)].replay()
    torch.cuda.synchronize()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(samples)
    ]
    for i, (start, end) in enumerate(events):
        start.record()
        graphs[i % len(graphs)].replay()
        end.record()
    torch.cuda.synchronize()
    micros = [start.elapsed_time(end) * 1000.0 for start, end in events]
    return TimingSummary(
        median_us=statistics.median(micros),
        min_us=min(micros),
        max_us=max(micros),
        samples=len(micros),
    )


def gather_to_rank0(value: Any) -> list[Any] | None:
    """Gather one picklable object per rank; the list on rank 0, ``None`` elsewhere."""

    world_size = dist.get_world_size()
    holder: list[Any] | None = [None] * world_size if dist.get_rank() == 0 else None
    dist.gather_object(value, holder, dst=0)
    return holder


def slowest_rank(per_rank: Sequence[dict[str, float | int]]) -> int:
    """Index of the rank with the largest ``median_us``."""

    return max(range(len(per_rank)), key=lambda rank: per_rank[rank]["median_us"])


def format_timing_report(
    label: str,
    steady_rows: Sequence[dict[str, float | int]],
    launch_rows: Sequence[dict[str, float | int]],
) -> str:
    """Two report lines for one case.

    Line 1 (headline): the steady-state per-call median of the slowest rank, with rank 0
    for reference, followed by the single-launch median of the slowest rank as the
    secondary metric. Line 2: the steady-state per-call medians of all ranks in rank
    order, plus min / max on the slowest rank.
    """

    worst = slowest_rank(steady_rows)
    steady = steady_rows[worst]
    launch_median = launch_rows[slowest_rank(launch_rows)]["median_us"]
    headline = (
        f"{label:<20} steady graph ({steady['launches']} calls x {WEIGHT_SETS} sets)"
        f"  per-call median {steady['median_us']:7.1f} us"
        f"  (slowest rank {worst}; rank 0 {steady_rows[0]['median_us']:.1f} us)"
        f"   |   single-launch median {launch_median:7.1f} us  (slowest rank)"
    )
    medians = "  ".join(f"{row['median_us']:.1f}" for row in steady_rows)
    per_rank = (
        f"{label:<20} per-rank per-call medians (us): {medians}"
        f"   [{steady['samples']} replays; slowest rank min {steady['min_us']:.1f}"
        f" / max {steady['max_us']:.1f} us]"
    )
    return headline + "\n" + per_rank


# --------------------------------------------------------------------------------------
# GPU exclusivity probe
# --------------------------------------------------------------------------------------

GPU_SHARING_RATIO_LIMIT = 1.5


def gpu_sharing_probe(device: torch.device) -> dict[str, float]:
    """Plain-matmul timing probe that detects another CUDA context time-sharing the GPU.

    Returns the single-launch latency of one BF16 ``torch.mm`` (4096^3) graph and the
    per-call latency of 32 such matmuls captured back to back in one graph, plus their
    ratio. On an exclusively owned GPU the two agree within about 10 %. When another process
    keeps kernels resident on the device (for example worker ranks leaked by an earlier job),
    the GPU time-slices between the contexts: the back-to-back value grows two- to threefold
    while the single-launch median stays normal. Collective: all ranks call it together.
    """

    a = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16)
    b = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16)
    c = torch.empty((4096, 4096), device=device, dtype=torch.bfloat16)

    def step() -> None:
        torch.mm(a, b, out=c)

    single = time_graph_replays([capture_graph(step)], warmup=4, samples=16).median_us
    steady = time_rotating_graph(
        capture_rotating_graph([step], launches=32), launches=32, warmup=2, samples=8
    )["median_us"]
    return {"single_us": single, "steady_us": steady, "ratio": steady / single}


# --------------------------------------------------------------------------------------
# Output checks
# --------------------------------------------------------------------------------------


def tensor_digest(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().flatten().tolist()
    return hashlib.sha256(bytes(raw)).hexdigest()


def assert_finite(tensor: torch.Tensor, name: str) -> None:
    if tensor.is_floating_point():
        finite = bool(torch.isfinite(tensor.float()).all())
        assert finite, f"{name} has non-finite values"


def assert_identical_across_ranks(tensor: torch.Tensor, name: str) -> None:
    """Every rank must hold byte-identical ``tensor`` contents."""

    digest = tensor_digest(tensor)
    digests: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(digests, digest)
    distinct = sorted(set(str(d) for d in digests))
    assert len(distinct) == 1, f"{name} differs across ranks: {distinct}"


def assert_route_ids_valid(route_ids: torch.Tensor, tokens: int = TOKENS) -> None:
    """Expert ids lie in ``[0, EXPERTS)`` and are distinct within each token."""

    ids = route_ids.cpu()
    assert ids.shape == (tokens, TOPK_EXPERTS)
    assert bool(((ids >= 0) & (ids < EXPERTS)).all()), "route_ids out of range"
    for token in range(tokens):
        row = ids[token].tolist()
        assert len(set(row)) == TOPK_EXPERTS, f"route_ids repeat an expert: {row}"


# --------------------------------------------------------------------------------------
# Hang protection
# --------------------------------------------------------------------------------------


def _abort(what: str, seconds: float) -> None:
    sys.stderr.write(f"\n[high_tps] {what} exceeded {seconds:.0f} s; aborting rank\n")
    sys.stderr.flush()
    os._exit(70)


@contextmanager
def deadline(seconds: float, what: str) -> Iterator[None]:
    """Kill this rank if ``what`` does not finish in time.

    The kernels wait for their peers inside the launch, so a failure on one rank would
    otherwise leave the other fifteen spinning forever.
    """

    timer = threading.Timer(seconds, _abort, args=(what, seconds))
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
