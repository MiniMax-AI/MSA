"""DSpark draft decode step on the 8 tensor-parallel ranks of one node of 8 SM103 GPUs: the commit of the accepted rows and the
7-token draft as one PDL chain per step.

``draft_plan_tensors`` slices this rank's operands out of the draft checkpoint tensors (16 query heads, 2560 FFN channels, 896
fc outputs and 25008 vocab rows per rank). ``DSparkDraftDecodeTp8Wrapper.plan`` binds them collectively on every rank and maps
the eight ranks' arenas through CUDA IPC.

Each step is either host-driven (``commit`` then ``draft``) or device-resident (``bind_step`` once, then ``run_step``, which
reads the verify step's control words). Every call only enqueues work on the current stream, and every call is CUDA-graph
capturable.
"""

from __future__ import annotations

import logging
from typing import Mapping

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

WORLD_SIZE = 8
NUM_LAYERS = 5
HIDDEN = 7168
HEAD_DIM = 256
ROTARY_DIM = 64
QUERY_HEADS = 128
FFN = 20480
VOCAB = 200064
Q_HEADS_PER_RANK = QUERY_HEADS // WORLD_SIZE  # 16
FFN_PER_RANK = FFN // WORLD_SIZE  # 2560
FC_ROWS_PER_RANK = HIDDEN // WORLD_SIZE  # 896
DRAFT_ROWS = 7  # the anchor and six mask tokens
COMMIT_ROWS = 8  # verify rows of one commit
NUM_FEATURES = 5  # target feature rows of a commit
VOCAB_SHARD = VOCAB // WORLD_SIZE  # 25008
MARKOV_RANK = 256
# The kernels run one CTA per SM. The HEAD gives every CTA a contiguous range of the shard's 3126 eight-row lm_head groups and
# keeps their markov_w2 rows in shared memory next to a 4-stage lm_head ring; that plan holds at most 22 groups (176 rows) per
# CTA, so the grid needs ceil(3126 / 22) = 143 CTAs. The HEAD's per-CTA markov slots hold at most 256 CTAs.
MIN_SM_COUNT = 143
MAX_SM_COUNT = 256
_EXTENSION = "dspark_draft_tp8"

_LAYER_KEY = "layers.{layer}.decoder_layer."


def _codes(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def draft_plan_tensors(
    weights: Mapping[str, torch.Tensor], *, rank: int, world_size: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """This rank's draft operands, keyed as ``plan`` expects them.

    ``weights`` maps the draft checkpoint names (``layers.<l>.decoder_layer.self_attn.q_proj.weight``, ...,
    ``fc.weight``, ``hidden_norm.weight``, ``final_norm.weight``, ``markov_head.markov_w1.weight``,
    ``markov_head.markov_w2.weight``) to their full, unsharded tensors.

    MXFP8 projections are e4m3 codes, and their ``.weight_scale_inv`` companions are UE8M0 codes per 32 values. The norms, fc and
    the markov matrices are converted to BF16. Values may live on any device; the slices are copied to ``device``.
    """

    if world_size != WORLD_SIZE:
        raise ValueError(f"the TP8 draft runs on {WORLD_SIZE} ranks, got world size {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} outside [0, {world_size})")
    device = torch.device(device)
    q0, q1 = rank * Q_HEADS_PER_RANK * HEAD_DIM, (rank + 1) * Q_HEADS_PER_RANK * HEAD_DIM
    f0, f1 = rank * FFN_PER_RANK, (rank + 1) * FFN_PER_RANK

    def bf16(name: str) -> torch.Tensor:
        return weights[name].to(device=device, dtype=torch.bfloat16).contiguous()

    def put(t: torch.Tensor) -> torch.Tensor:
        return t.contiguous().to(device).contiguous()

    ops: dict[str, torch.Tensor] = {}
    for layer in range(NUM_LAYERS):
        p = _LAYER_KEY.format(layer=layer)
        q = _codes(weights[p + "self_attn.q_proj.weight"])
        k = _codes(weights[p + "self_attn.k_proj.weight"])
        v = _codes(weights[p + "self_attn.v_proj.weight"])
        qs = weights[p + "self_attn.q_proj.weight_scale_inv"]
        ks = weights[p + "self_attn.k_proj.weight_scale_inv"]
        vs = weights[p + "self_attn.v_proj.weight_scale_inv"]
        o = _codes(weights[p + "self_attn.o_proj.weight"])
        os_ = weights[p + "self_attn.o_proj.weight_scale_inv"]
        g = _codes(weights[p + "mlp.gate_proj.weight"])
        u = _codes(weights[p + "mlp.up_proj.weight"])
        gs = weights[p + "mlp.gate_proj.weight_scale_inv"]
        us = weights[p + "mlp.up_proj.weight_scale_inv"]
        dn = _codes(weights[p + "mlp.down_proj.weight"])
        dns = weights[p + "mlp.down_proj.weight_scale_inv"]
        ops[f"qkv_{layer}"] = put(torch.cat([q[q0:q1], k, v]))
        ops[f"qkv_sf_{layer}"] = put(torch.cat([qs[q0:q1], ks, vs]))
        ops[f"o_{layer}"] = put(o[:, q0:q1])
        ops[f"o_sf_{layer}"] = put(os_[:, q0 // 32 : q1 // 32])
        ops[f"gate_up_{layer}"] = put(torch.cat([g[f0:f1], u[f0:f1]]))
        ops[f"gate_up_sf_{layer}"] = put(torch.cat([gs[f0:f1], us[f0:f1]]))
        ops[f"down_{layer}"] = put(dn[:, f0:f1])
        ops[f"down_sf_{layer}"] = put(dns[:, f0 // 32 : f1 // 32])
        for name, key in (
            ("input_layernorm", "input_norm"),
            ("post_attention_layernorm", "post_norm"),
            ("self_attn.q_norm", "q_norm"),
            ("self_attn.k_norm", "k_norm"),
        ):
            ops[f"{key}_{layer}"] = bf16(p + name + ".weight")
    ops["fc"] = put(weights["fc.weight"][rank * FC_ROWS_PER_RANK : (rank + 1) * FC_ROWS_PER_RANK].to(torch.bfloat16))
    ops["hidden_norm"] = bf16("hidden_norm.weight")
    ops["final_norm"] = bf16("final_norm.weight")
    ops["markov_w1"] = bf16("markov_head.markov_w1.weight")
    w2 = weights["markov_head.markov_w2.weight"]
    ops["markov_w2"] = put(w2[rank * VOCAB_SHARD : (rank + 1) * VOCAB_SHARD].to(torch.bfloat16))
    return ops


def _plan_problems(
    rank: int, world_size: int, device: torch.device, lm_head_shard: torch.Tensor, rope: torch.Tensor, cache_capacity: int
) -> list[str]:
    """This rank's reasons why ``plan`` cannot run (empty when it can); no collective."""

    problems = []
    if world_size != WORLD_SIZE:
        problems.append(f"world_size is {world_size}; the TP8 draft runs on exactly {WORLD_SIZE} ranks")
    if dist.get_world_size() != WORLD_SIZE:
        problems.append(f"the process group has {dist.get_world_size()} ranks; the TP8 draft needs exactly {WORLD_SIZE}")
    if not 0 <= rank < WORLD_SIZE or dist.get_rank() != rank:
        problems.append(f"rank {rank} is not this process's rank {dist.get_rank()} in [0, {WORLD_SIZE})")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    if not MIN_SM_COUNT <= sm_count <= MAX_SM_COUNT:
        problems.append(
            f"{device} has {sm_count} SMs; the TP8 draft kernels need at least {MIN_SM_COUNT} (one CTA per SM, at most 22 of the "
            f"{VOCAB_SHARD // 8} eight-row lm_head groups of a rank per CTA) and at most {MAX_SM_COUNT}"
        )
    if lm_head_shard.shape[0] != VOCAB_SHARD:
        problems.append(f"lm_head shard has {lm_head_shard.shape[0]} rows, expected {VOCAB_SHARD}")
    if cache_capacity <= 0 or rope.shape[0] < cache_capacity:
        problems.append(f"rope has {rope.shape[0]} rows; it must cover the cache capacity {cache_capacity} (> 0)")
    return problems


def _raise_on_any_rank(problems: list[str], device: torch.device) -> None:
    """One all_reduce of every rank's check result: when any rank failed, every rank raises (none is left waiting in the
    arena exchange)."""

    failed = torch.zeros(dist.get_world_size(), dtype=torch.int32, device=device)
    if problems:
        failed[dist.get_rank()] = 1
    dist.all_reduce(failed)
    bad = [r for r, f in enumerate(failed.tolist()) if f]
    if bad:
        mine = "; ".join(problems) if problems else "this rank passed its checks"
        raise RuntimeError(f"the TP8 DSpark draft plan failed its checks on rank(s) {bad}: {mine}")


class DSparkDraftDecodeTp8Wrapper:
    """The DSpark draft step on the 8 ranks of one node: ``plan`` once (collective on all 8 ranks), then per step either the
    host-driven pair ``commit`` + ``draft`` or the device-resident ``run_step`` bound by ``bind_step``.

    All kernels are persistent with one CTA per SM and grid = SM count (at least ``MIN_SM_COUNT``): run the step on an otherwise
    idle GPU, without concurrent kernels. ``close`` is collective too.
    """

    def __init__(self) -> None:
        self._ext = None
        self._state = None
        self._ops: dict = {}
        self.ids: torch.Tensor | None = None
        self.mask_token_id = 0
        self._length = 0
        self._capacity = 0

    def plan(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        weights: Mapping[str, torch.Tensor],
        embed_table: torch.Tensor,
        lm_head_shard: torch.Tensor,
        rope: torch.Tensor,
        aux8: torch.Tensor,
        cache_capacity: int,
        mask_token_id: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        """Bind the operands and exchange the arenas over CUDA IPC (collective; every rank calls it with its own shard).

        - ``weights``: the output of ``draft_plan_tensors`` for this rank.
        - ``embed_table``: the target's token embedding, bf16 ``[200064, 7168]`` (replicated).
        - ``lm_head_shard``: this rank's lm_head rows, bf16 ``[25008, 7168]`` (rows ``[25008 rank, 25008 rank + 25008)``).
        - ``rope``: f32 ``[>= cache_capacity, 64]``, cos | sin per absolute position (the target's table).
        - ``aux8``: bf16 ``[5, 8, 7168]``, the target feature rows of the verify rows. A commit reads the feature rows of the
          rows it commits from here.

        Before its first collective every rank checks the job (``world_size`` and the process group are 8 ranks, ``rank`` is
        this process's rank), its GPU (``MIN_SM_COUNT`` .. ``MAX_SM_COUNT`` SMs) and the lm_head / rope shapes; one all_reduce
        combines the results (a host synchronization), and every rank raises ``RuntimeError`` when any rank failed.

        The wrapper allocates the context caches (bf16 ``[cache_capacity, 256]`` per layer, K and V) and the step tensors. The
        vocabulary is ``25008 x 8`` ids (the lm_head shard rows times the world size).
        """

        from inference.high_tps.msa_v2._build import load_extension

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before plan() (collective over the 8 ranks)")
        device = torch.device(device)
        _raise_on_any_rank(_plan_problems(rank, world_size, device, lm_head_shard, rope, cache_capacity), device)
        ops = dict(weights)
        for layer in range(NUM_LAYERS):
            ops[f"k_cache_{layer}"] = torch.zeros(cache_capacity, HEAD_DIM, dtype=torch.bfloat16, device=device)
            ops[f"v_cache_{layer}"] = torch.zeros(cache_capacity, HEAD_DIM, dtype=torch.bfloat16, device=device)
        ops["embed"] = embed_table
        ops["lm_head"] = lm_head_shard
        ops["cos_sin"] = rope
        ops["aux"] = aux8
        ops["input_ids"] = torch.zeros(DRAFT_ROWS, dtype=torch.long, device=device)
        ops["positions"] = torch.zeros(DRAFT_ROWS, dtype=torch.long, device=device)
        ops["kv_len"] = torch.zeros(1, dtype=torch.int32, device=device)
        ops["commit_start"] = torch.zeros(1, dtype=torch.long, device=device)
        ops["commit_rows"] = torch.zeros(1, dtype=torch.int32, device=device)
        ops["anchor"] = torch.zeros(1, dtype=torch.long, device=device)
        ops["ids"] = torch.zeros(DRAFT_ROWS, dtype=torch.int32, device=device)
        ops["out"] = torch.zeros(DRAFT_ROWS, HIDDEN, dtype=torch.bfloat16, device=device)
        ops["vocab"] = VOCAB_SHARD * WORLD_SIZE
        self._ext = load_extension(_EXTENSION, device)
        self._ops = ops
        self.mask_token_id = int(mask_token_id)
        self.ids = ops["ids"]
        self._state = self._ext.plan(int(rank), device.index, ops, float(rms_norm_eps))
        self._length = 0
        self._capacity = int(cache_capacity)
        logger.debug("planned the TP8 DSpark draft on rank %d (cache capacity %d)", rank, cache_capacity)

    def reset(self) -> None:
        """Start a new request: the host-driven context length returns to 0 (the caches are overwritten by position)."""

        self._length = 0

    def commit(self, start: int, rows: int) -> None:
        """Write the context K / V of positions ``[start, start + rows)`` from aux rows ``0 .. rows - 1`` (``rows <= 8``).

        Host-driven commits extend the context in order: ``start`` must equal the rows committed since ``reset``. Two
        consecutive host-driven commits need a collective synchronization of the ranks between them (the runtime replays the
        verify step before every host commit): the commit hands its fc outputs to the other ranks in one buffer per rank, so a
        rank that runs a whole commit ahead would overwrite the words a slower rank still polls.
        """

        if start != self._length:
            raise ValueError(f"commit at {start} but the context holds {self._length} rows")
        if not 0 <= rows <= COMMIT_ROWS:
            raise ValueError(f"commit of {rows} rows (at most {COMMIT_ROWS})")
        if start + rows > self._capacity:
            raise ValueError(f"commit rows [{start}, {start + rows}) exceed the cache capacity {self._capacity}")
        self._ext.commit(self._state, int(start), int(rows))
        self._length = start + rows

    def draft(self, anchor: int, past: int) -> torch.Tensor:
        """Draft the 7 tokens after ``anchor`` at position ``past``; the host-driven context must hold ``past`` rows. Returns
        ``ids``, the int32 ``[7]`` device tensor, identical on every rank."""

        if past != self._length:
            raise ValueError(f"draft at {past} but the context holds {self._length} rows")
        if past + DRAFT_ROWS > self._capacity:
            raise ValueError(f"draft rows [{past}, {past + DRAFT_ROWS}) exceed the cache capacity {self._capacity}")
        self._ext.draft(self._state, int(anchor), int(past), self.mask_token_id)
        return self.ids

    def bind_step(self, past_verify: torch.Tensor, accept_len: torch.Tensor, draft_tokens: torch.Tensor) -> None:
        """Bind the verify step's control words for ``run_step``.

        - ``past_verify``: int32 ``[2]``, the context length before verify step parity ``p``.
        - ``accept_len``: int32 ``[1]``, the accepted rows of the last verify step.
        - ``draft_tokens``: int32 ``[2, 8]``. Row ``1 - p`` holds the next verify input; ``run_step`` writes its ids 1 .. 7.
        """

        self._ext.bind_step(self._state, past_verify, accept_len, draft_tokens, self.mask_token_id)

    def run_step(self, parity: int) -> None:
        """One device-resident draft step after the verify step of parity ``parity``.

        It commits rows ``[past_verify[p], + accept_len)``, then drafts at ``past_verify[1 - p]`` with anchor
        ``draft_tokens[1 - p][0]``. The caller keeps ``past_verify[1 - p] + 7 <= cache_capacity``.
        """

        self._ext.run_step(self._state, int(parity))

    @property
    def hidden(self) -> torch.Tensor:
        """The final-normed rows of the last draft, bf16 ``[7, 7168]`` (the lm_head input; identical on every rank)."""

        return self._ops["out"]

    def context_cache(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer ``layer``'s context K and V, bf16 ``[cache_capacity, 256]`` each (row = absolute position)."""

        return self._ops[f"k_cache_{layer}"], self._ops[f"v_cache_{layer}"]

    def close(self) -> None:
        """Release the arena mappings (collective)."""

        if self._state is not None:
            self._ext.close(self._state)
            self._state = None
            self._ops = {}


__all__ = ["MIN_SM_COUNT", "WORLD_SIZE", "DSparkDraftDecodeTp8Wrapper", "draft_plan_tensors"]
