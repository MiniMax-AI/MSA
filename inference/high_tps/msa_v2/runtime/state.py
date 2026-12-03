"""Device-resident state of one rank of the decode runtime.

Every buffer is allocated once, before the step graphs are captured; the graphs address them in place and the host only
writes the control words between replays. Parity-indexed words (``past_verify[p]``, ``pos_verify[p]``,
``draft_tokens[p]``, ``x[p]``) let two graphs alternate: the step of parity ``p`` reads index ``p`` and its step
control writes index ``1 - p`` for the next step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from inference.high_tps.msa_v2.runtime.config import BLOCK_TOKENS, MAX_EOS_IDS, VERIFY_TOKENS, EngineConfig
from inference.high_tps.msa_v2.runtime.rope import rope_table

INDEX_DIM = 128
INDEX_CENTROIDS = 4  # compressed index rows per 16-token block
INDEX_RING = 32  # raw index-key ring rows (slot = position mod 32)
HEAD_DIM = 256
TOP_EXPERTS = 4
STEP_CHAIN = 1  # draft-position words the step control kernel writes per step (unused by this runtime)


@dataclass
class ControlWords:
    """Integer words of the step (int32 unless stated)."""

    past_verify: torch.Tensor  # [2]  committed rows before the step of parity p
    pos_verify: torch.Tensor  # int64 [2, 8]  positions of the step's rows (past + j)
    draft_tokens: torch.Tensor  # [2, 8]  the step's input tokens: [last accepted token, d1 .. d7]
    target_predict: torch.Tensor  # [8]  the target model's greedy prediction for every row
    accept_len: torch.Tensor  # [1]  accepted rows of the last verify step
    accept_override: torch.Tensor  # [1]  0 = greedy acceptance, k > 0 = accept exactly k rows
    emit_mode: torch.Tensor  # [1]  0 emit nothing, 1 emit the last accepted row, 2 emit every accepted row
    teacher_rows: torch.Tensor  # [1]  rows of the step-control token row taken from chunk_next_tokens
    chunk_tokens: torch.Tensor  # [8]  prompt rows of a prefill chunk
    chunk_next_tokens: torch.Tensor  # [8]  the same rows shifted by one
    glue_tokens: torch.Tensor  # [8]  step-control token row (unused by this runtime)
    row_sel_one: torch.Tensor  # [1] = 1  selects row 0 of the single-token head's input
    accept_one: torch.Tensor  # [1] = 1  the accept length of a single-token step
    eos_ids: torch.Tensor  # [8]  stop tokens, -1 = unused slot
    out_tokens: torch.Tensor  # [1 + burst * 8 + 1]  emitted tokens of the burst: [count, tokens..., trash]
    out_counts: torch.Tensor  # [1 + burst + 1]  tokens per step of the burst: [steps, counts..., trash]
    stop_flag: torch.Tensor  # [1]  set when an emitted token is a stop token
    past_draft: torch.Tensor  # [STEP_CHAIN]  draft-position words of the step control kernel (unused)
    pos_draft: torch.Tensor  # int64 [STEP_CHAIN, 1]


@dataclass
class Activations:
    """BF16 activations ``[rows, hidden]`` (rows = 8 in the MTP mode, 1 in the plain mode) and the head outputs."""

    x: torch.Tensor  # [2, rows, H]  embedded input rows of the step of parity p
    zeros: torch.Tensor  # [rows, H]  residual input of the first layer
    attn_out: torch.Tensor
    hidden: torch.Tensor  # the last layer's MoE hidden_states (the head input)
    residual: torch.Tensor  # the last layer's MoE residual_out (the head residual)
    output: torch.Tensor
    route_ids: torch.Tensor  # int32 [rows, 4]
    hidden_norm: torch.Tensor  # head output: the final-norm rows
    top_logit: torch.Tensor  # fp32 [rows]
    ring: torch.Tensor  # [lookahead_distance + 1, rows, H]  residual history of the index lookahead
    head_x: torch.Tensor  # the head's input rows ([8, H] whose row 0 is `hidden` in the plain mode; `hidden` in the MTP mode)
    aux: torch.Tensor | None = None  # MTP: [len(draft target layers), 8, H]  the residual stream after the draft's target layers


@dataclass
class LayerCaches:
    """In-place caches of one layer.

    On 16 ranks: the K cache (``[CAP, 1, 256]``) on logical ranks 1..15, the compressed index cache
    (``[ceil(CAP / 16), 4, 64]`` and its scales) and the raw-key ring on logical rank 0 (``EngineConfig.role``). On 8 ranks every rank holds all four: 16-token block ``b`` of the K
    and index caches at local block slot ``b // 8`` of rank ``b % 8`` (``[16 L, 1, 256]`` and ``[L, 4, 64]`` with
    ``L = EngineConfig.local_blocks``), the raw-key ring (``[32, 128]``) replicated over the ranks.
    """

    cache: torch.Tensor | None = None  # uint8 [CAP, 1, 256] (16 ranks) / [16 L, 1, 256] (8 ranks)
    idx_cache: torch.Tensor | None = None  # uint8 [ceil(CAP / 16), 4, 64] / [L, 4, 64]
    idx_cache_scales: torch.Tensor | None = None  # uint8 [ceil(CAP / 16), 4, 8] / [L, 4, 8]
    idx_tail: torch.Tensor | None = None  # bf16 [32, 128]

    def as_dict(self) -> dict[str, torch.Tensor | None]:
        return {"cache": self.cache, "idx_cache": self.idx_cache, "idx_cache_scales": self.idx_cache_scales,
                "idx_tail": self.idx_tail}


@dataclass
class DecodeState:
    rank: int
    device: torch.device
    rows: int
    control: ControlWords
    act: Activations
    caches: list[LayerCaches] = field(default_factory=list)
    rope: torch.Tensor | None = None  # fp32 [CAP, rope_dim]


def allocate_state(cfg: EngineConfig, rank: int, device: torch.device, aux_layers: int = 0) -> DecodeState:
    """Allocate every buffer of one rank (outside graph capture). ``aux_layers`` = the draft's target layers (MTP mode)."""

    m = cfg.model
    rows = VERIFY_TOKENS if cfg.mode == "mtp" else 1
    H, cap, burst = m.hidden, cfg.cache_capacity, cfg.burst_steps
    i32 = {"dtype": torch.int32, "device": device}
    bf = {"dtype": torch.bfloat16, "device": device}
    control = ControlWords(
        past_verify=torch.zeros(2, **i32),
        pos_verify=torch.zeros(2, VERIFY_TOKENS, dtype=torch.int64, device=device),
        draft_tokens=torch.zeros(2, VERIFY_TOKENS, **i32),
        target_predict=torch.zeros(VERIFY_TOKENS, **i32),
        accept_len=torch.ones(1, **i32),
        accept_override=torch.zeros(1, **i32),
        emit_mode=torch.full((1,), 2, **i32),
        teacher_rows=torch.zeros(1, **i32),
        chunk_tokens=torch.zeros(VERIFY_TOKENS, **i32),
        chunk_next_tokens=torch.zeros(VERIFY_TOKENS, **i32),
        glue_tokens=torch.zeros(VERIFY_TOKENS, **i32),
        row_sel_one=torch.ones(1, **i32),
        accept_one=torch.ones(1, **i32),
        eos_ids=torch.full((MAX_EOS_IDS,), -1, **i32),
        out_tokens=torch.zeros(1 + burst * VERIFY_TOKENS + 1, **i32),
        out_counts=torch.zeros(1 + burst + 1, **i32),
        stop_flag=torch.zeros(1, **i32),
        past_draft=torch.zeros(STEP_CHAIN, **i32),
        pos_draft=torch.zeros(STEP_CHAIN, 1, dtype=torch.int64, device=device),
    )
    hidden = torch.zeros(rows, H, **bf)
    head_x = hidden
    if cfg.mode == "plain":  # the single-token head reads an eight-row buffer whose row 0 is the live row
        head_x = torch.zeros(VERIFY_TOKENS, H, **bf)
        hidden = head_x[0:1]
    act = Activations(
        x=torch.zeros(2, rows, H, **bf),
        zeros=torch.zeros(rows, H, **bf),
        attn_out=torch.zeros(rows, H, **bf),
        hidden=hidden,
        residual=torch.zeros(rows, H, **bf),
        output=torch.zeros(rows, H, **bf),
        route_ids=torch.zeros(rows, TOP_EXPERTS, **i32),
        hidden_norm=torch.zeros(rows, H, **bf),
        top_logit=torch.zeros(rows, dtype=torch.float32, device=device),
        ring=torch.zeros(m.ring_slots, rows, H, **bf),
        head_x=head_x,
        aux=torch.zeros(aux_layers, rows, H, **bf) if aux_layers else None,
    )
    caches = [allocate_layer_caches(cfg, rank, device) for _ in range(m.num_layers)]
    rope = rope_table(cap, m.rope_dim, m.rope_theta, m.rope_yarn, device)
    return DecodeState(rank=rank, device=device, rows=rows, control=control, act=act, caches=caches, rope=rope)


def allocate_layer_caches(cfg: EngineConfig, rank: int, device: torch.device) -> LayerCaches:
    """The caches of one layer for ``rank`` (see :class:`LayerCaches` for the two layouts)."""

    cap = cfg.cache_capacity
    role = cfg.role(rank)
    bf = {"dtype": torch.bfloat16, "device": device}
    u8 = {"dtype": torch.uint8, "device": device}
    if cfg.attention_parallel == "tp7_index1":
        if rank == 0:
            blocks = (cap + BLOCK_TOKENS - 1) // BLOCK_TOKENS
            return LayerCaches(idx_cache=torch.zeros(blocks, INDEX_CENTROIDS, INDEX_DIM // 2, **u8),
                               idx_cache_scales=torch.zeros(blocks, INDEX_CENTROIDS, INDEX_DIM // 16, **u8),
                               idx_tail=torch.zeros(INDEX_RING, INDEX_DIM, **bf))
        return LayerCaches(cache=torch.zeros(cfg.attention_cache_rows, 1, HEAD_DIM, **u8))
    if cfg.cache_shards == 1:
        blocks = (cap + BLOCK_TOKENS - 1) // BLOCK_TOKENS
        if role == 0:
            return LayerCaches(idx_cache=torch.zeros(blocks, INDEX_CENTROIDS, INDEX_DIM // 2, **u8),
                               idx_cache_scales=torch.zeros(blocks, INDEX_CENTROIDS, INDEX_DIM // 16, **u8),
                               idx_tail=torch.zeros(INDEX_RING, INDEX_DIM, **bf))
        return LayerCaches(cache=torch.zeros(cap, 1, HEAD_DIM, **u8))
    # 8 ranks: the rank's block slots of the K and index caches, the replicated raw-key ring
    local = cfg.local_blocks
    return LayerCaches(cache=torch.zeros(cfg.attention_cache_rows, 1, HEAD_DIM, **u8),
                       idx_cache=torch.zeros(local, INDEX_CENTROIDS, INDEX_DIM // 2, **u8),
                       idx_cache_scales=torch.zeros(local, INDEX_CENTROIDS, INDEX_DIM // 16, **u8),
                       idx_tail=torch.zeros(INDEX_RING, INDEX_DIM, **bf))


def reset_sequence(state: DecodeState) -> None:
    """Host writes before a new request: position 0, empty token ring, zero draft tokens."""

    c = state.control
    c.past_verify.zero_()
    c.pos_verify.copy_(torch.arange(VERIFY_TOKENS, dtype=torch.int64).expand_as(c.pos_verify))
    c.draft_tokens.zero_()
    c.stop_flag.zero_()
    state.act.x.zero_()
    reset_ring(state)


def reset_ring(state: DecodeState) -> None:
    c = state.control
    c.out_tokens[0:1].zero_()
    c.out_counts[0:1].zero_()
    c.stop_flag.zero_()


def write_words(tensor: torch.Tensor, values) -> None:
    """Host write of a small device word (between replays)."""

    tensor.copy_(torch.as_tensor(values, dtype=tensor.dtype).reshape(tensor.shape))


__all__ = ["Activations", "ControlWords", "DecodeState", "LayerCaches", "allocate_layer_caches", "allocate_state",
           "reset_ring", "reset_sequence", "write_words"]
