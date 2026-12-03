"""Batched DSpark draft decode step on the 8 tensor-parallel ranks of one node of 8 SM103 GPUs: the commit of the accepted
rows and the 7-token draft of every request of the step as one PDL chain.

``draft_plan_tensors`` slices this rank's operands out of the draft checkpoint tensors (16 query heads, 2560 FFN channels,
896 fc outputs and 25008 vocab rows per rank). ``DSparkDraftDecodeTp8BatchWrapper.plan`` binds them collectively on every
rank and maps the eight ranks' arenas through CUDA IPC. The wrapper serves a request table of up to 64 requests, each with a
sliding-window ring of 2048 context K / V rows per layer; one call runs the projections, the FFN and the lm_head as
tensor-core GEMMs over the rows of every request of the call, so every weight streams once per step. A step of one request
is served by the single-request draft (``inference.high_tps.msa_v2.tp8.dspark_draft_tp8``), whose context caches have
another layout.

Each step is either host-driven (``commit`` then ``draft`` of one request) or device-resident (``bind_step`` once, then
``run_step``, which reads the verify step's request table and control words). ``commit``, ``draft`` and ``run_step`` only
enqueue work on the current stream, allocate nothing and are CUDA-graph capturable; ``reset`` and ``bind_step`` only
update host state; ``context_rows`` allocates its result (a read helper outside capture).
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
DRAFT_ROWS = 7  # the anchor and six mask tokens
COMMIT_ROWS = 8  # verify rows of one commit
NUM_FEATURES = 5  # target feature rows of a commit
VOCAB_SHARD = VOCAB // WORLD_SIZE  # 25008
MARKOV_RANK = 256
MAX_REQUESTS = 64  # request slots of the build (DSPARK_BCAP)
MIN_REQUESTS = 2  # a step of one request is served by the single-request draft
CONTEXT_RING = 2048  # context K / V rows per request and layer (the sliding window, DSPARK_CTX_RING)
# The kernels run one CTA per SM (grid = SM count); the build's schedule tables cover grids of 120 .. 160 CTAs.
_MIN_SM_COUNT = 120
_MAX_SM_COUNT = 160
_EXTENSION = "dspark_draft_tp8_batch"

_LAYER_KEY = "layers.{layer}.decoder_layer."


def _check_world_size(world_size: int) -> int:
    if world_size != WORLD_SIZE:
        raise ValueError(f"the batched draft is built for TP{WORLD_SIZE} on one node, got world size {world_size}")
    return world_size


def q_heads_per_rank(world_size: int) -> int:
    return QUERY_HEADS // _check_world_size(world_size)


def ffn_per_rank(world_size: int) -> int:
    return FFN // _check_world_size(world_size)


def vocab_shard(world_size: int) -> int:
    """lm_head / markov_w2 rows of one rank: rows ``[shard r, shard (r + 1))`` belong to rank ``r``."""

    return VOCAB // _check_world_size(world_size)


def max_requests(world_size: int) -> int:
    """Request slots of the build (64)."""

    _check_world_size(world_size)
    return MAX_REQUESTS


def context_ring(world_size: int) -> int:
    """Context K / V rows per request and layer (2048)."""

    _check_world_size(world_size)
    return CONTEXT_RING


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

    _check_world_size(world_size)
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} outside [0, {world_size})")
    device = torch.device(device)
    q_heads, ffn_rows, shard = q_heads_per_rank(world_size), ffn_per_rank(world_size), vocab_shard(world_size)
    q0, q1 = rank * q_heads * HEAD_DIM, (rank + 1) * q_heads * HEAD_DIM
    f0, f1 = rank * ffn_rows, (rank + 1) * ffn_rows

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
    fc_rows = HIDDEN // world_size
    ops["fc"] = put(weights["fc.weight"][rank * fc_rows : (rank + 1) * fc_rows].to(torch.bfloat16))
    ops["hidden_norm"] = bf16("hidden_norm.weight")
    ops["final_norm"] = bf16("final_norm.weight")
    ops["markov_w1"] = bf16("markov_head.markov_w1.weight")
    w2 = weights["markov_head.markov_w2.weight"]
    ops["markov_w2"] = put(w2[rank * shard : (rank + 1) * shard].to(torch.bfloat16))
    return ops


def _resolve_device(device: torch.device | int | str) -> torch.device:
    resolved = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


def _tensor_problem(
    name: str, t: object, dtype: torch.dtype, shape: tuple[int, ...], device: torch.device, *, min_rows: bool = False
) -> list[str]:
    """``[]`` when ``t`` is a contiguous ``dtype`` tensor of ``shape`` on ``device`` (``min_rows``: at least
    ``shape[0]`` rows), else the problem."""

    if not isinstance(t, torch.Tensor):
        return [f"{name} must be a torch.Tensor, got {type(t).__name__}"]
    rows_ok = t.dim() == len(shape) and (t.shape[0] >= shape[0] if min_rows else t.shape[0] == shape[0])
    if (t.dtype != dtype or not rows_ok or tuple(t.shape[1:]) != shape[1:] or t.device != device
            or not t.is_contiguous()):
        want = f"[{'>= ' if min_rows else ''}{shape[0]}{''.join(f', {d}' for d in shape[1:])}]"
        return [f"{name} must be a contiguous {dtype} tensor of shape {want} on {device}, got {t.dtype} "
                f"{list(t.shape)}{'' if t.is_contiguous() else ' (not contiguous)'} on {t.device}"]
    return []


def _plan_problems(
    rank: int,
    device: torch.device,
    lm_head_shard: torch.Tensor,
    rope: torch.Tensor,
    aux8: torch.Tensor,
    cache_capacity: int,
    max_requests: int,
    shared_context: DSparkDraftDecodeTp8BatchWrapper | None,
) -> list[str]:
    """This rank's reasons why ``plan`` cannot run (empty when it can); no collective."""

    problems = []
    if dist.is_available() and dist.is_initialized():
        if dist.get_world_size() != WORLD_SIZE:
            problems.append(f"the process group has {dist.get_world_size()} ranks; the batched draft needs "
                            f"{WORLD_SIZE}")
        if not 0 <= rank < WORLD_SIZE or dist.get_rank() != rank:
            problems.append(f"rank {rank} is not this process's rank {dist.get_rank()} in [0, {WORLD_SIZE})")
    else:
        problems.append("torch.distributed must be initialized before plan() (collective over the 8 ranks)")
    if device.type != "cuda":
        problems.append(f"device must be a CUDA device, got {device}")
    else:
        try:
            sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        except (AssertionError, RuntimeError) as error:  # raised on this rank alone: report it, do not skip the agreement
            return problems + [f"{device}: {error}"]
        if not _MIN_SM_COUNT <= sm_count <= _MAX_SM_COUNT:
            problems.append(f"{device} has {sm_count} SMs; the batched draft runs one CTA per SM on {_MIN_SM_COUNT} .. "
                            f"{_MAX_SM_COUNT} SMs")
    problems += _tensor_problem("lm_head_shard", lm_head_shard, torch.bfloat16, (VOCAB_SHARD, HIDDEN), device)
    if cache_capacity <= 0:
        problems.append(f"cache_capacity must be positive, got {cache_capacity}")
    problems += _tensor_problem("rope", rope, torch.float32, (max(cache_capacity, 1), ROTARY_DIM), device,
                                min_rows=True)
    problems += _tensor_problem("aux8", aux8, torch.bfloat16, (NUM_FEATURES, COMMIT_ROWS * max_requests, HIDDEN),
                                device)
    if shared_context is not None and (not isinstance(shared_context, DSparkDraftDecodeTp8BatchWrapper)
                                       or shared_context._state is None
                                       or shared_context._capacity != cache_capacity):
        problems.append("shared_context must be a planned DSparkDraftDecodeTp8BatchWrapper of the same cache_capacity")
    return problems


def _raise_on_any_rank(problems: list[str]) -> None:
    """One all_gather_object of every rank's check results: when any rank failed, every rank raises (none is left
    waiting in the arena exchange). Without a process group there is no peer to wait: the rank raises at once."""

    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("the batched DSpark draft plan failed its checks: " + "; ".join(problems))
    gathered: list[list[str] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, problems)
    bad = [(r, p) for r, p in enumerate(gathered) if p]
    if bad:
        raise RuntimeError("the batched DSpark draft plan failed its checks on rank(s) "
                           f"{[r for r, _ in bad]}: " + " | ".join(f"rank {r}: {'; '.join(p)}" for r, p in bad))


def _check_word(t: object, name: str, shape: tuple[int, ...], device: torch.device) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.dtype != torch.int32:
        raise TypeError(f"{name} must have dtype torch.int32, got {t.dtype}")
    if tuple(t.shape) != shape:
        raise ValueError(f"{name} must have shape {list(shape)}, got {list(t.shape)}")
    if t.device != device:
        raise ValueError(f"{name} must live on {device}, got {t.device}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


class DSparkDraftDecodeTp8BatchWrapper:
    """The batched DSpark draft step on 8 ranks: ``plan`` once (collective on all ranks), then per step either the
    host-driven pair ``commit`` + ``draft`` of a request or the device-resident ``run_step`` over the request table bound by
    ``bind_step``.

    All kernels are persistent with one CTA per SM and grid = SM count: run the step on an otherwise idle GPU, without
    concurrent kernels. ``close`` is collective too.
    """

    def __init__(self) -> None:
        self._ext = None
        self._state = None
        self._ops: dict = {}
        self.ids: torch.Tensor | None = None
        self.mask_token_id = 0
        self._length: list[int] = []
        self._capacity = 0
        self._world_size = 0
        self._max_requests = 0
        self._device: torch.device | None = None
        self._hidden: torch.Tensor | None = None

    def plan(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        weights: Mapping[str, torch.Tensor],
        embed_table: torch.Tensor,
        lm_head_shard: torch.Tensor,
        rope: torch.Tensor,
        aux8: torch.Tensor,
        cache_capacity: int,
        mask_token_id: int,
        rms_norm_eps: float = 1e-6,
        max_requests: int | None = None,
        shared_context: DSparkDraftDecodeTp8BatchWrapper | None = None,
    ) -> None:
        """Bind the operands and exchange the arenas (collective; every rank calls it with its own shard).

        - ``weights``: the output of ``draft_plan_tensors`` for this rank.
        - ``embed_table``: the target's token embedding, bf16 ``[200064, 7168]`` (replicated).
        - ``lm_head_shard``: this rank's lm_head rows, bf16 ``[25008, 7168]`` (rows ``[shard rank, shard (rank + 1))``).
        - ``rope``: f32 ``[>= cache_capacity, 64]``, cos | sin per absolute position (the target's table).
        - ``aux8``: bf16 ``[5, 8 R, 7168]``, ``R = max_requests``: the target feature rows of the verify rows of every request
          slot the caller serves (slot ``b`` owns rows ``[8 b, 8 b + 8)``). A commit reads the feature rows of its slot.
        - ``max_requests``: the requests the caller serves at once (2 .. 64; default 64).
        - ``shared_context``: a planned wrapper of this class with the same ``cache_capacity`` whose context caches this
          wrapper reads and writes instead of allocating its own (the caller keeps it planned while this one is in use).

        ``world_size`` and ``max_requests`` are checked first (``ValueError``; every rank passes the same
        values). Before its first collective every rank then checks the job (the process group has 8 ranks, ``rank``
        is this process's rank), its GPU (one CTA per SM on 120 .. 160 SMs), ``lm_head_shard``, ``rope``, ``aux8``,
        ``cache_capacity`` and ``shared_context``; one all_gather_object combines the results (a host synchronization),
        and every rank raises ``RuntimeError`` when any rank failed. The operand binding of the extension is agreed the
        same way before the arena exchange. A planned wrapper refuses a second ``plan()`` until ``close()``.

        The wrapper allocates the context caches unless ``shared_context`` is given (bf16 K and V per layer:
        ``[64 x 2048, 256]``, request ``rid``'s row of position ``p`` at ``2048 rid + p mod 2048``). The vocabulary is
        ``shard x world_size`` ids.
        """

        from inference.high_tps.msa_v2._build import load_extension

        if self._state is not None:
            raise RuntimeError("plan() called twice; call close() before re-planning")
        shard = vocab_shard(world_size)
        R = MAX_REQUESTS  # the build's request slots
        if max_requests is None:
            max_requests = R
        if not MIN_REQUESTS <= max_requests <= R:
            raise ValueError(f"max_requests must lie in [{MIN_REQUESTS}, {R}]; a step of one request is served by "
                             f"inference.high_tps.msa_v2.tp8.dspark_draft_tp8")
        max_requests = int(max_requests)
        device = _resolve_device(device)
        _raise_on_any_rank(_plan_problems(rank, device, lm_head_shard, rope, aux8, cache_capacity, max_requests,
                                          shared_context))
        rows = R * CONTEXT_RING
        ops = dict(weights)
        for layer in range(NUM_LAYERS):
            if shared_context is not None:
                ops[f"k_cache_{layer}"], ops[f"v_cache_{layer}"] = shared_context.context_cache(layer)
            else:
                ops[f"k_cache_{layer}"] = torch.zeros(rows, HEAD_DIM, dtype=torch.bfloat16, device=device)
                ops[f"v_cache_{layer}"] = torch.zeros(rows, HEAD_DIM, dtype=torch.bfloat16, device=device)
        ops["embed"] = embed_table
        ops["lm_head"] = lm_head_shard
        ops["cos_sin"] = rope
        ops["aux"] = aux8
        ops["ids"] = torch.zeros(R * DRAFT_ROWS, dtype=torch.int32, device=device)
        ops["vocab"] = shard * world_size
        self._ext = load_extension(_EXTENSION, device)
        if int(self._ext.MAX_REQUESTS) != R or int(self._ext.CONTEXT_RING) != CONTEXT_RING:
            raise RuntimeError(f"the {_EXTENSION} build serves {self._ext.MAX_REQUESTS} requests with a context ring"
                               f" of {self._ext.CONTEXT_RING} rows; expected {R} / {CONTEXT_RING}")
        self._ops = ops
        self.mask_token_id = int(mask_token_id)
        self.ids = ops["ids"]
        self._state = self._ext.plan(int(rank), device.index, ops, float(rms_norm_eps), max_requests)
        self._hidden = self._ext.hidden(self._state)
        self._length = [0] * R
        self._capacity = int(cache_capacity)
        self._world_size = world_size
        self._max_requests = max_requests
        self._device = device
        logger.debug("planned the batched DSpark draft on rank %d (cache capacity %d, %d request slots)", rank,
                     cache_capacity, R)

    def reset(self, rid: int = 0) -> None:
        """Start a new request in slot ``rid``: its host-driven context length returns to 0 (its rows are overwritten by position)."""

        self._length[self._check_rid(rid)] = 0

    def _check_rid(self, rid: int) -> int:
        if not 0 <= rid < self._max_requests:
            raise ValueError(f"request id {rid} outside [0, {self._max_requests})")
        return int(rid)

    def commit(self, start: int, rows: int, *, rid: int = 0, slot: int = 0) -> None:
        """Write the context K / V of positions ``[start, start + rows)`` of request ``rid`` from aux rows ``0 .. rows - 1`` of
        request slot ``slot`` (``rows <= 8``).

        Host-driven commits extend the context in order: ``start`` must equal the rows committed since ``reset(rid)``.
        """

        rid = self._check_rid(rid)
        if start != self._length[rid]:
            raise ValueError(f"commit at {start} but the context of request {rid} holds {self._length[rid]} rows")
        if not 0 <= rows <= COMMIT_ROWS:
            raise ValueError(f"commit of {rows} rows (at most {COMMIT_ROWS})")
        if start + rows > self._capacity:
            raise ValueError(f"commit rows [{start}, {start + rows}) exceed the cache capacity {self._capacity}")
        self._ext.commit(self._state, rid, int(start), int(rows), self._check_rid(slot))
        self._length[rid] = start + rows

    def draft(self, anchor: int, past: int, *, rid: int = 0, slot: int = 0) -> torch.Tensor:
        """Draft the 7 tokens of request ``rid`` after ``anchor`` at position ``past`` (its host-driven context must hold ``past``
        rows), as the chain of request slot ``slot``. Returns the slot's rows of ``ids``, an int32 ``[7]`` device view, identical
        on every rank.

        The call serves this one request: its final-normed rows are rows ``[0, 7)`` of ``hidden`` whatever ``slot`` is (the
        rows of the call), its ids rows ``[7 slot, 7 slot + 7)`` of ``ids``."""

        rid = self._check_rid(rid)
        if past != self._length[rid]:
            raise ValueError(f"draft at {past} but the context of request {rid} holds {self._length[rid]} rows")
        if past + DRAFT_ROWS > self._capacity:
            raise ValueError(f"draft rows [{past}, {past + DRAFT_ROWS}) exceed the cache capacity {self._capacity}")
        slot = self._check_rid(slot)
        self._ext.draft(self._state, rid, int(anchor), int(past), self.mask_token_id, slot)
        return self.ids[DRAFT_ROWS * slot:DRAFT_ROWS * slot + DRAFT_ROWS]

    def bind_step(self, past_verify: torch.Tensor, accept_len: torch.Tensor, draft_tokens: torch.Tensor, *,
                  num_requests: torch.Tensor, slots: torch.Tensor) -> None:
        """Bind the verify step's control words and the request table for ``run_step`` (``R`` = the wrapper's ``max_requests``).

        - ``past_verify``: int32 ``[2, R]``, the context length of every request before verify step parity ``p``.
        - ``accept_len``: int32 ``[R]``, the accepted rows of every request in the last verify step.
        - ``draft_tokens``: int32 ``[2, R, 8]``. Row ``[1 - p, rid]`` holds the next verify input of request ``rid``;
          ``run_step`` writes its ids 1 .. 7.
        - ``num_requests``: int32 ``[1]``, the requests ``B`` of the step (2 .. R); ``slots``: int32 ``[R]``, slot -> request id.

        Every word must be a contiguous int32 tensor of exactly that shape on the plan's device (``TypeError`` /
        ``ValueError`` otherwise). The step reads them on the device, so a captured step replays with their current values.
        """

        device = self._planned_device()
        R = self._max_requests
        _check_word(past_verify, "past_verify", (2, R), device)
        _check_word(accept_len, "accept_len", (R,), device)
        _check_word(draft_tokens, "draft_tokens", (2, R, COMMIT_ROWS), device)
        _check_word(num_requests, "num_requests", (1,), device)
        _check_word(slots, "slots", (R,), device)
        self._ext.bind_step(self._state, num_requests, slots, past_verify, accept_len, draft_tokens, self.mask_token_id)

    def run_step(self, parity: int, requests_cap: int | None = None) -> None:
        """The device-resident draft step after the verify step of parity ``parity``: one chain for the request slots below
        ``requests_cap`` (2 .. ``max_requests``, default: every slot the wrapper serves); slot ``b < num_requests`` serves
        request ``slots[b]``, the others do nothing.

        Request ``rid`` commits its rows ``[past_verify[p][rid], + accept_len[rid])`` from its slot's aux rows, then drafts at
        ``past_verify[1 - p][rid]`` with anchor ``draft_tokens[1 - p][rid][0]``. The caller keeps ``past_verify[1 - p][rid] + 7 <=
        cache_capacity``. ``parity`` is 0 or 1.
        """

        self._planned_device()
        if parity not in (0, 1):
            raise ValueError(f"parity must be 0 or 1, got {parity}")
        cap = self._max_requests if requests_cap is None else int(requests_cap)
        if not MIN_REQUESTS <= cap <= self._max_requests:
            raise ValueError(f"requests_cap must lie in [{MIN_REQUESTS}, {self._max_requests}]")
        self._ext.run_step(self._state, int(parity), cap)

    def _planned_device(self) -> torch.device:
        if self._state is None or self._device is None:
            raise RuntimeError("the wrapper is not planned (call plan())")
        return self._device

    @property
    def world_size(self) -> int:
        """Ranks of the planned build (8)."""

        return self._world_size

    @property
    def max_requests(self) -> int:
        """Requests the wrapper serves at once."""

        return self._max_requests

    @property
    def hidden(self) -> torch.Tensor:
        """The final-normed rows of the last call (the lm_head input; identical on every rank), bf16 ``[64 x 7, 7168]`` (the
        build's 64 slots): after a device-resident step slot ``b`` at rows ``[7 b, 7 b + 7)``, after a host-driven ``draft``
        its request at rows ``[0, 7)``. ``ids`` (int32 ``[64 x 7]``) holds the draft tokens of slot ``b`` at
        ``[7 b, 7 b + 7)`` in both forms."""

        return self._hidden

    def context_cache(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer ``layer``'s context K and V, bf16 ``[64 x 2048, 256]`` each: request ``rid`` at rows
        ``[2048 rid, 2048 rid + 2048)``, position ``p`` at ``p mod 2048``."""

        return self._ops[f"k_cache_{layer}"], self._ops[f"v_cache_{layer}"]

    def context_rows(self, layer: int, rid: int, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The context K and V rows of positions ``[start, end)`` of request ``rid`` in layer ``layer`` (bf16 ``[end - start, 256]``
        each; at most the ring's 2048 positions, which must still hold them). Allocates the copies it returns."""

        k, v = self.context_cache(layer)
        if end - start > CONTEXT_RING:
            raise ValueError(f"{end - start} positions exceed the ring of {CONTEXT_RING}")
        rows = (torch.arange(start, end, device=k.device) % CONTEXT_RING) + CONTEXT_RING * self._check_rid(rid)
        return k.index_select(0, rows), v.index_select(0, rows)

    def close(self) -> None:
        """Release the arena mappings (collective)."""

        if self._state is not None:
            self._hidden = None
            self._ext.close(self._state)
            self._state = None
            self._device = None
            self._ops = {}


__all__ = ["CONTEXT_RING", "MAX_REQUESTS", "MIN_REQUESTS", "WORLD_SIZE", "DSparkDraftDecodeTp8BatchWrapper", "context_ring",
           "draft_plan_tensors", "ffn_per_rank", "max_requests", "q_heads_per_rank", "vocab_shard"]
