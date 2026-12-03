"""Single-request TP7 layer stack on the paged pools of the multi-request stack.

One call carries the eight MTP verify rows of one request on eight ranks: rank0 runs the index, ranks 1..7 the TP7
attention heads (19 / 19 / 18 x 5 heads, a 16-head main panel and a tail panel each), all eight ranks the TP8 MoE. The
kernels are those of ``inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7`` addressing the pools of
``inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch`` instead of contiguous caches: the request is a request table of
``BatchRequests`` (n_tokens = 8, n_requests = 1, its past and resident request id) and the block-table row of that
request, read by the kernels on the device, so a captured call serves every later step. Both stacks read and write
the same K pool (ranks 1..7), index-key pools and raw index-key rings (rank0).

Each attention split stores BF16 O and FP32 LSE. The merge uses FP32 arithmetic. The router uses one BF16 gate,
and every GEMM accumulates in FP32. This plan adopts the multi-request plan's MoE pages (``moe_from``) and packs
its own attention and index weights.

``plan()`` is collective on the default ``torch.distributed`` group of eight ranks and synchronizes the GPU.
``run()`` issues the layers' work on the current stream without host synchronization or allocation and is
CUDA-Graph capturable.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import NamedTuple

import torch

from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7.interface import (
    HIDDEN,
    IA_PLAN_TENSORS,
    MIN_SMS,
    ROPE_DIM,
    TOP_EXPERTS,
    TOP_K_BLOCKS,
    WORLD_SIZE,
    IaMoeStackOutputs,
    _IA_PLAN_ORDER,
    _agree,
    _check_tensor,
    _index_schedule,
    _repartition,
    _resolve_device,
    heads_of_rank,
)
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch.interface import (
    MOE_ALL_PLAN_TENSORS,
    MOE_NVFP4_PLAN_TENSORS,
    MOE_PLAN_TENSORS,
    PAGE_BLOCKS,
    PAGE_TOKENS,
    REQUEST_TABLE_WORDS,
    WORD_N_REQUESTS,
    WORD_N_TOKENS,
    WORD_PAST,
    WORD_REQ_ID,
    WORD_RESERVED,
    BatchRequests,
    IaMoeStackTp7BatchWrapper,
    _MAX_CONTEXT,
    _MAX_LAYERS,
    _POOL_MIN,
    _validate_layer,
    pool_shapes,
)

logger = logging.getLogger(__name__)

TOKENS = 8  # the rows of one call: one request's MTP verify rows
MAIN_HEADS = 16  # query heads of a rank's main panel (the tail panel holds the rest)


def write_request(requests: BatchRequests, parity: int, rid: int, past: int) -> None:
    """Host write of the one-request table of parity ``parity``: resident request ``rid`` with ``past`` committed rows
    (n_tokens 8, n_requests 1; ``requests.positions[parity][:8]`` = past .. past + 7)."""

    if parity not in (0, 1):
        raise ValueError("parity must be 0 or 1")
    rid, past = int(rid), int(past)
    if not 0 <= rid < requests.max_requests:
        raise ValueError(f"rid must lie in [0, {requests.max_requests})")
    if not 0 <= past <= requests.max_context:
        raise ValueError(f"past must lie in [0, {requests.max_context}]")
    requests.words[parity].copy_(BatchRequests.pack([(rid, past)]))
    pos = torch.zeros(requests.rows_cap, dtype=torch.int64)
    pos[:TOKENS] = torch.arange(past, past + TOKENS, dtype=torch.int64)
    requests.positions[parity].copy_(pos)
    requests.host_requests[parity] = 1


def request_errors(words: Sequence[int], positions: torch.Tensor, tables: torch.Tensor, *, max_context: int,
                   pool_pages: int) -> list[str]:
    """Content checks of a one-request table on host copies of its words, positions (the first eight) and the block
    tables: the list of violations (empty: valid)."""

    errors: list[str] = []
    if int(words[WORD_N_TOKENS]) != TOKENS or int(words[WORD_N_REQUESTS]) != 1:
        return [f"n_tokens = {int(words[WORD_N_TOKENS])}, n_requests = {int(words[WORD_N_REQUESTS])}: the table of a "
                f"call holds one request of {TOKENS} rows"]
    if any(int(words[w]) != 0 for w in WORD_RESERVED):
        errors.append("reserved words are not zero")
    past, rid = int(words[WORD_PAST]), int(words[WORD_REQ_ID])
    if not 0 <= rid < tables.shape[0]:
        return errors + [f"req_id {rid} outside the block tables"]
    if not 0 <= past <= max_context:
        return errors + [f"past {past} outside [0, {max_context}]"]
    if not torch.equal(positions[:TOKENS].long(), torch.arange(past, past + TOKENS, dtype=torch.long)):
        errors.append("positions are not past .. past + 7")
    need = -(-(past + TOKENS) // PAGE_TOKENS)
    pages = [int(p) for p in tables[rid, :need].tolist()]
    if any(not 0 <= p < pool_pages for p in pages):
        errors.append(f"a page below position {past + TOKENS} is unallocated or outside the pool")
    elif len(set(pages)) != len(pages):
        errors.append("the block-table row repeats a page")
    return errors


def _check_requests(requests: BatchRequests, geometry: dict[str, int], device: torch.device) -> None:
    """``requests`` must be made for the plan's geometry (max_context, pool_pages and max_requests equal to the
    plan's, as ``IaMoeStackTp7BatchWrapper.make_requests`` of the multi-request plan of the same geometry gives) on its
    device: the kernels size the index score rows and the RoPE rows by the plan's max_context and do not bound past."""

    if not isinstance(requests, BatchRequests):
        raise TypeError("requests must be a BatchRequests")
    mismatch = [k for k, v in geometry.items() if getattr(requests, k) != v]
    if mismatch or requests.device != device:
        raise ValueError(f"requests were made for another plan ({mismatch or 'device'}); this plan's geometry is "
                         f"{geometry}")


def validate_request(requests: BatchRequests, parity: int) -> None:
    """Content checks of the one-request table of parity ``parity`` (one device-to-host copy; outside capture)."""

    if parity not in (0, 1):
        raise ValueError("parity must be 0 or 1")
    words = requests.words[parity].cpu().tolist()
    errors = request_errors(words, requests.positions[parity].cpu(), requests.block_tables.cpu(),
                            max_context=requests.max_context, pool_pages=requests.pool_pages)
    if errors:
        raise ValueError(f"request table parity {parity}: " + "; ".join(errors))


class _Layer(NamedTuple):
    main: dict  # plan_layer state (rank0: the OWNER arguments of the index kernel)
    tail: dict | None  # ranks 1..7: the tail panel's plan_layer state
    moe: dict
    look: int
    index: dict | None  # rank0's plan_indexer state


def _validate_attention(kw: dict, layer: int, lookahead_distance: int, dev: torch.device) -> None:
    look = kw.get("idx_lookahead", 0)
    if type(look) is not int or look not in (0, 1):
        raise ValueError(f"layer {layer}: idx_lookahead must be 0 or 1")
    if look and lookahead_distance == 0:
        raise ValueError(f"layer {layer}: idx_lookahead = 1 needs lookahead_distance > 0")
    if look and layer - lookahead_distance < 0:
        raise ValueError(f"layer {layer}: the lookahead source layer would be negative")
    for name, (dtype, shape) in IA_PLAN_TENSORS.items():
        if kw.get(name) is None:
            raise ValueError(f"layer {layer}: {name} is required")
        _check_tensor(kw[name], f"layer {layer}: {name}", dtype, shape, dev)


class IaMoeStackTp7PagedWrapper:
    """The target layers ``first_layer .. first_layer + len(layers) - 1`` of one verify step of one request per
    ``run()`` call on eight ranks, on the multi-request stack's pools.

    Layer ``i`` reads ``x`` / ``residual`` (the first layer) or the previous layer's ``hidden_states`` /
    ``residual_out`` and follows the lookahead rule of ``IaMoeStackAttentionTp7Wrapper.run``: the ring slot of every
    layer, the attention residual scratch and the capture rows (``aux``). Every layer appends the request's eight rows
    ``[past, past + 8)`` to its pages: the K rows on ranks 1..7, the raw index keys (and the index keys of a completed
    block) on rank0.

    A plan holds its slab (``arena_pool`` layer slots, ``slab_bytes`` per rank) and the attention / index weight pages
    until ``close()``; adopted MoE pages are referenced (they stay allocated while either plan holds them).
    """

    _extension_name = "ia_moe_q8_tp7_paged"
    # The rank0 index schedule overlaps a layer's index work with the attention it feeds (True); False is its serial
    # form.
    _overlap_indexer = True

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._ext = None
        self._slab = None
        self._layers: list[_Layer] = []
        self._device: torch.device | None = None
        self._rank = -1
        self._geometry: dict[str, int] = {}
        self._first_layer = 0
        self._index_schedule = ()
        self._lookahead_distance = 0
        self._lookahead_source = "ffn"
        self._xres = None
        self._empty_u8 = None
        self._empty_bf16 = None

    def __enter__(self) -> IaMoeStackTp7PagedWrapper:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ plan
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, max_context: int,
             pool_pages: int, max_requests: int, layers: Sequence[dict], first_layer: int, lookahead_distance: int,
             lookahead_source: str = "ffn", moe_from: IaMoeStackTp7BatchWrapper | None = None,
             arena_pool: int | None = None) -> None:
        """Prepare every layer of this rank and map the cross-rank arenas (collective).

        ``max_context`` bounds the past of a call (``rope`` needs ``max_context + 8`` rows; the block-table rows hold
        ``ceil((max_context + 8) / 512)`` pages at least); ``pool_pages`` the pages of every pool and ``max_requests``
        the resident request ids (``pool_shapes``). ``layers[i]`` holds the plan arguments of layer ``first_layer +
        i``: the attention and index tensors (``IA_PLAN_TENSORS``, the TP8 shards of every rank) and ``idx_lookahead``
        (0 or 1). ``moe_from``: a planned ``IaMoeStackTp7BatchWrapper`` of the same layers on this device, whose MoE
        pages every layer adopts; ``None``: ``layers[i]`` also holds the MoE tensors (``MOE_PLAN_TENSORS`` with the
        BF16 or FP32 checkpoint router and an optional shared expert, or ``MOE_NVFP4_PLAN_TENSORS``), packed by this plan. ``layers[i]``
        is read once, in layer order (a lazy sequence holds one layer's arguments at a time). ``arena_pool``: the layer
        slots of the slab (default 4; at least 3 for three or more layers).
        """

        if self._layers:
            raise RuntimeError("plan() was already called; call close() before re-planning")
        if not torch.distributed.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before plan()")
        if world_size != WORLD_SIZE or torch.distributed.get_world_size() != WORLD_SIZE:
            raise ValueError(f"this module runs on {WORLD_SIZE} ranks")
        if rank != torch.distributed.get_rank() or not 0 <= rank < WORLD_SIZE:
            raise ValueError(f"rank must equal torch.distributed.get_rank() and lie in [0, {WORLD_SIZE})")
        for name, value, low, high in (("max_context", max_context, 0, _MAX_CONTEXT),
                                       ("pool_pages", pool_pages, 1, None), ("max_requests", max_requests, 1, None)):
            if type(value) is not int or value < low or (high is not None and value > high):
                raise ValueError(f"{name} must be an int in [{low}, {high if high is not None else 'inf'}], got "
                                 f"{value!r}")
        if not 1 <= len(layers) <= _MAX_LAYERS:
            raise ValueError(f"layers must hold 1 .. {_MAX_LAYERS} layers")
        if type(first_layer) is not int or first_layer < 0:
            raise ValueError("first_layer must be a non-negative int")
        if type(lookahead_distance) is not int or lookahead_distance < 0:
            raise ValueError("lookahead_distance must be a non-negative int")
        if lookahead_source not in ("attn", "ffn"):
            raise ValueError("lookahead_source must be 'attn' or 'ffn'")
        pool_min = min(len(layers), _POOL_MIN)
        if arena_pool is not None and (type(arena_pool) is not int or arena_pool < pool_min):
            raise ValueError(f"arena_pool must be an int >= {pool_min}")
        dev = _resolve_device(device)
        if moe_from is not None:
            if not isinstance(moe_from, IaMoeStackTp7BatchWrapper):
                raise TypeError("moe_from must be a planned IaMoeStackTp7BatchWrapper or None")
            if moe_from.num_layers != len(layers) or moe_from.device != dev:
                raise ValueError(f"moe_from holds {moe_from.num_layers} layers on {moe_from.device}; this plan has "
                                 f"{len(layers)} layers on {dev}")
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _agree(None if sms >= MIN_SMS else f"{dev} has {sms} SMs; the kernels need at least {MIN_SMS}", "plan()")

        from inference.high_tps.msa_v2._build import load_extension

        ext = load_extension(self._extension_name, dev)
        _check_extension_constants(ext)
        pool = int(ext.ARENA_POOL) if arena_pool is None else arena_pool
        with torch.cuda.device(dev):
            slab = ext.slab_create(rank, world_size, dev.index, len(layers), pool)
        planned: list[_Layer] = []
        error: Exception | None = None
        try:
            for i, kw in enumerate(layers):
                layer = first_layer + i
                validation_error = None
                adopted = None
                moe_names: tuple[str, ...] = ()
                try:
                    if moe_from is None:
                        moe_names = _validate_layer(kw, layer, lookahead_distance, dev, False)
                    else:
                        _validate_attention(kw, layer, lookahead_distance, dev)
                        adopted = moe_from.moe_pages(i)
                        if adopted["layer"] != layer:
                            raise ValueError(f"moe_from planned layer {adopted['layer']} in place of layer {layer}")
                except Exception as exc:  # noqa: BLE001 - agreed below
                    validation_error = str(exc)
                _agree(validation_error, f"layer {layer} input validation")
                look = int(kw.get("idx_lookahead", 0))
                packing_error = None
                try:
                    with torch.cuda.device(dev):
                        main, tail, index_wq, index_scales = _repartition(kw, rank)
                        main_state = ext.plan_layer(slab, i, rank, world_size, dev.index, max_context,
                                                    main["input_gamma"], *(main[n] for n in _IA_PLAN_ORDER), look,
                                                    0, MAIN_HEADS if rank else 0)
                        planned.append(_Layer(main_state, None, None, look, None))
                        tail_state = index_state = None
                        if rank:
                            tail_state = ext.plan_layer(slab, i, rank, world_size, dev.index, max_context,
                                                        tail["input_gamma"], *(tail[n] for n in _IA_PLAN_ORDER),
                                                        look, 1, heads_of_rank(rank) - MAIN_HEADS)
                        else:
                            index_state = ext.plan_indexer(slab, i, max_context, kw["input_gamma"], index_wq,
                                                           index_scales, kw["idx_wk"], kw["idx_wk_scales"],
                                                           kw["idx_q_gamma"], kw["idx_k_gamma"],
                                                           kw["idx_compress_query"], look)
                        planned[-1] = _Layer(main_state, tail_state, None, look, index_state)
                        if adopted is not None:
                            moe_state = ext.plan_moe_adopt(slab, i, rank, world_size, dev.index, adopted["tensors"],
                                                           adopted["nvfp4"], adopted["experts"], adopted["shared"])
                        elif any(n in MOE_NVFP4_PLAN_TENSORS and n not in MOE_PLAN_TENSORS for n in moe_names):
                            moe_state = ext.plan_moe_nvfp4(slab, i, rank, world_size, dev.index,
                                                           *(kw[n] for n in moe_names))
                        else:
                            moe_state = ext.plan_moe(slab, i, rank, world_size, dev.index,
                                                     *(kw[n] for n in moe_names))
                        planned[-1] = _Layer(main_state, tail_state, moe_state, look, index_state)
                    del main, tail, index_wq, index_scales
                except Exception as exc:  # noqa: BLE001 - agreed below
                    packing_error = str(exc)
                _agree(packing_error, f"layer {layer} weight planning")
                del kw, adopted  # a lazy ``layers`` then holds one layer's plan arguments at a time
        except Exception as exc:  # noqa: BLE001 - re-raised below after the ranks agree
            error = exc
        try:
            _agree(None if error is None else f"{type(error).__name__}: {error}", "plan()")
        except RuntimeError as agreed:
            self._close_layers(ext, planned)
            ext.slab_close(slab)
            if error is not None:
                raise error
            raise agreed
        self._ext = ext
        self._slab = slab
        self._layers = planned
        self._device = dev
        self._rank = rank
        self._geometry = {"max_context": max_context, "pool_pages": pool_pages, "max_requests": max_requests}
        self._first_layer = first_layer
        self._lookahead_distance = lookahead_distance
        self._lookahead_source = lookahead_source
        self._index_schedule = _index_schedule([entry.look for entry in planned], lookahead_distance,
                                              self._overlap_indexer)
        self._xres = tuple(torch.empty((TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev) for _ in range(2))
        self._empty_u8 = torch.empty(0, dtype=torch.uint8, device=dev)
        self._empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=dev)
        logger.debug("planned inference.high_tps.msa_v2.%s rank %d: layers %d..%d, %s, MoE pages %s",
                     self._extension_name, rank, first_layer, first_layer + len(planned) - 1, self._geometry,
                     "adopted" if moe_from is not None else "packed")

    @staticmethod
    def _close_layers(ext, layers: Sequence[_Layer]) -> None:
        for entry in layers:
            ext.close_ia(entry.main)
            if entry.tail is not None:
                ext.close_ia(entry.tail)
            if entry.moe is not None:
                ext.close_moe(entry.moe)

    # ------------------------------------------------------------------- run
    def _call_args(self, x: torch.Tensor, residual: torch.Tensor, *, requests: BatchRequests, parity: int,
                   positions: torch.Tensor, rope: torch.Tensor, ring: Sequence[torch.Tensor], caches: Sequence[dict],
                   idx_force_begin: int, idx_force_end: int, hidden_states: torch.Tensor,
                   residual_out: torch.Tensor, output: torch.Tensor, route_ids: torch.Tensor, attn_out: torch.Tensor,
                   aux: Sequence[torch.Tensor] = (), aux_layers: Sequence[int] = ()):
        """The checks of ``run`` and the call's argument blobs: (main / tail attention blobs, MoE blobs, the capture
        rows of the last layer)."""

        if not self._layers or self._ext is None or self._device is None:
            raise RuntimeError("run() requires a planned wrapper; call plan() first")
        dev = self._device
        g = self._geometry
        _check_requests(requests, g, dev)
        if parity not in (0, 1):
            raise ValueError("parity must be 0 or 1")
        idx_force_begin, idx_force_end = int(idx_force_begin), int(idx_force_end)
        if idx_force_begin < 0 or idx_force_end < 1 or idx_force_begin + idx_force_end > TOP_K_BLOCKS:
            raise ValueError(f"idx_force_begin >= 0 and idx_force_end >= 1 with idx_force_begin + idx_force_end <= "
                             f"{TOP_K_BLOCKS}")
        act = (TOKENS, HIDDEN)
        for name, t in (("x", x), ("residual", residual), ("hidden_states", hidden_states),
                        ("residual_out", residual_out), ("output", output), ("attn_out", attn_out)):
            _check_tensor(t, name, torch.bfloat16, act, dev)
        _check_tensor(route_ids, "route_ids", torch.int32, (TOKENS, TOP_EXPERTS), dev)
        _check_tensor(positions, "positions", torch.int64, (TOKENS,), dev)
        _check_tensor(rope, "rope", torch.float32, (-1, ROPE_DIM), dev)
        if rope.shape[0] < g["max_context"] + TOKENS:
            raise ValueError(f"rope must hold max_context + {TOKENS} rows, got {rope.shape[0]}")
        slots = self._lookahead_distance + 1
        if len(ring) != slots:
            raise ValueError(f"ring must hold lookahead_distance + 1 = {slots} slots, got {len(ring)}")
        for s, t in enumerate(ring):
            _check_tensor(t, f"ring[{s}]", torch.bfloat16, act, dev)
        if len(caches) != len(self._layers):
            raise ValueError(f"caches must hold one entry per planned layer ({len(self._layers)}), got {len(caches)}")
        shapes = pool_shapes(g["pool_pages"], g["max_requests"])
        for i, c in enumerate(caches):
            if self._rank == 0:
                if c.get("cache") is not None:
                    raise ValueError("rank0 holds no K pool")
                _check_tensor(c.get("pool_ki"), f"caches[{i}].pool_ki", torch.uint8, shapes["pool_ki"], dev)
                _check_tensor(c.get("pool_ki_scales"), f"caches[{i}].pool_ki_scales", torch.uint8,
                              shapes["pool_ki_scales"], dev)
                _check_tensor(c.get("idx_tail"), f"caches[{i}].idx_tail", torch.bfloat16, shapes["idx_tail"], dev)
            else:
                _check_tensor(c.get("cache"), f"caches[{i}].cache", torch.uint8, shapes["cache"], dev)
                if any(c.get(k) is not None for k in ("pool_ki", "pool_ki_scales", "idx_tail")):
                    raise ValueError("attention ranks hold no index-key pools")
        last = len(self._layers) - 1
        ffn = self._lookahead_source == "ffn" and self._lookahead_distance > 0
        if (aux or aux_layers) and (not ffn or len(aux) != len(aux_layers)):
            raise ValueError("aux / aux_layers: one buffer per layer, lookahead source ffn only")
        aux_of = dict(zip(aux_layers, aux))
        for t in aux:
            _check_tensor(t, "aux", torch.bfloat16, act, dev)
        ext = self._ext
        words, tables = requests.words[parity], requests.block_tables
        empty_u8, empty_bf16 = self._empty_u8, self._empty_bf16
        ia_args, tail_args, moe_args = [], [], []
        for i, (entry, c) in enumerate(zip(self._layers, caches)):
            layer = self._first_layer + i
            x_in = x if i == 0 else hidden_states
            if ffn:
                r_in = residual if i == 0 else ring[(layer - 1) % slots]
                res = aux_of.get(layer - 1, self._xres[layer % 2]) if i > 0 else self._xres[layer % 2]
                y_out = ring[layer % slots] if i < last else residual_out
            else:
                r_in = residual if i == 0 else residual_out
                res, y_out = ring[layer % slots], residual_out
            x_idx = ring[(layer - self._lookahead_distance) % slots] if entry.look else x_in

            def arguments(state):
                return ext.ia_args(state, words, tables, x_in, r_in, positions, rope,
                                   c["cache"] if c.get("cache") is not None else empty_u8,
                                   c["pool_ki"] if c.get("pool_ki") is not None else empty_u8,
                                   c["pool_ki_scales"] if c.get("pool_ki_scales") is not None else empty_u8,
                                   c["idx_tail"] if c.get("idx_tail") is not None else empty_bf16,
                                   idx_force_begin, idx_force_end, attn_out, res, x_idx)

            ia_args.append(arguments(entry.main))
            tail_args.append(arguments(entry.tail) if entry.tail is not None else None)
            moe_args.append(ext.moe_args(entry.moe, attn_out, res, hidden_states, y_out, output, route_ids))
        return ia_args, tail_args, moe_args, aux_of.get(self._first_layer + last)

    def run(self, x: torch.Tensor, residual: torch.Tensor, *, requests: BatchRequests, parity: int,
            positions: torch.Tensor, rope: torch.Tensor, ring: Sequence[torch.Tensor], caches: Sequence[dict],
            idx_force_begin: int, idx_force_end: int, hidden_states: torch.Tensor, residual_out: torch.Tensor,
            output: torch.Tensor, route_ids: torch.Tensor, attn_out: torch.Tensor, aux: Sequence[torch.Tensor] = (),
            aux_layers: Sequence[int] = ()) -> IaMoeStackOutputs:
        """Run the planned layers on this rank for the request of ``requests.words[parity]``.

        The table of the parity holds one request (n_tokens 8, n_requests 1: ``write_request``; the kernels stop on
        any other shape) with its past and resident request id; the kernels read the request's block-table row of
        ``requests.block_tables``. ``positions`` (int64 ``[8]``) are the rows' positions past .. past + 7 (the first
        eight of ``requests.positions[parity]``) and ``rope`` (FP32 ``[rows, 64]``) the rotary table with at least
        ``max_context + 8`` rows. Row tensors are BF16 ``[8, 7168]``; ``ring`` holds ``lookahead_distance + 1`` of
        them. ``caches[i]``: the pools of layer ``first_layer + i`` on this rank (``pool_shapes``: ``cache`` on ranks
        1..7; ``pool_ki``, ``pool_ki_scales`` and ``idx_tail`` on rank0), the multi-request stack's tensors.
        ``aux[k]`` (lookahead source ffn only) receives the residual stream after layer ``aux_layers[k]``.
        ``hidden_states`` / ``residual_out`` may alias ``x`` / ``residual``.
        """

        ia_args, tail_args, moe_args, aux_last = self._call_args(
            x, residual, requests=requests, parity=parity, positions=positions, rope=rope, ring=ring, caches=caches,
            idx_force_begin=idx_force_begin, idx_force_end=idx_force_end, hidden_states=hidden_states,
            residual_out=residual_out, output=output, route_ids=route_ids, attn_out=attn_out, aux=aux,
            aux_layers=aux_layers)
        ext, index, last = self._ext, self._device.index, len(self._layers) - 1
        for i in range(last + 1):
            previous = moe_args[i - 1] if i else None
            if self._rank == 0:
                for call, (index_layer, work) in enumerate(self._index_schedule[i]):
                    ext.launch_indexer(self._layers[index_layer].index, ia_args[index_layer], ia_args[i], work,
                                       previous, i > 0 and call == 0)
            else:
                flags = ext.FLAG_HAS_REST | (ext.FLAG_CHAINED if i else 0)
                # With distance zero the attention residual ring has one slot, also read by the preceding MoE:
                # finish that grid before overwriting the slot.
                if i > 0 and self._lookahead_distance == 0:
                    flags |= ext.FLAG_ENTRY_WAIT
                ext.launch_ia(ia_args[i], tail_args[i], flags, i > 0, index, previous)
            ext.launch_moe(moe_args[i], ia_args[i], i < last, index, aux_last if i == last else None)
        return IaMoeStackOutputs(hidden_states, residual_out, output, route_ids, attn_out)

    def validate_request(self, requests: BatchRequests, parity: int) -> None:
        """``validate_request`` of the module for this plan: ``requests`` must be made for the plan's geometry (as
        ``run`` requires), so past is bounded by the plan's max_context (outside capture)."""

        if not self._layers or self._device is None:
            raise RuntimeError("validate_request() requires a planned wrapper; call plan() first")
        _check_requests(requests, self._geometry, self._device)
        validate_request(requests, parity)

    # ----------------------------------------------------------------- close
    def close(self) -> None:
        """Release every layer's plan, unmap the cross-rank arenas and free the slab (collective, idempotent); the
        wrapper is then unplanned and may be planned again."""

        if self._ext is None:
            return
        self._close_layers(self._ext, self._layers)
        self._layers = []
        if self._slab is not None:
            self._ext.slab_close(self._slab)
            self._slab = None
        self._reset()

    # ------------------------------------------------------------ properties
    @property
    def device(self) -> torch.device:
        if self._device is None:
            raise RuntimeError("the wrapper is not planned")
        return self._device

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    @property
    def geometry(self) -> dict[str, int]:
        """The plan's max_context, pool_pages and max_requests."""

        return dict(self._geometry)

    @property
    def arena_pool(self) -> int:
        """Arena slots of the rank's slab; layer ``i`` of a call uses slot ``i`` mod this."""

        if self._slab is None:
            raise RuntimeError("the wrapper is not planned")
        return int(self._slab["pool"])

    @property
    def slab_bytes(self) -> int:
        """Bytes of the rank's slab (the plan's workspace: every layer slot's arenas)."""

        if self._slab is None:
            raise RuntimeError("the wrapper is not planned")
        return int(self._slab["bytes"])


def _check_extension_constants(ext) -> None:
    expected = {"WORLD_SIZE": WORLD_SIZE, "TOKENS": TOKENS, "PAGE_TOKENS": PAGE_TOKENS, "PAGE_BLOCKS": PAGE_BLOCKS,
                "REQUEST_TABLE_WORDS": REQUEST_TABLE_WORDS, "WORD_PAST": WORD_PAST, "WORD_REQ_ID": WORD_REQ_ID,
                "MAX_CONTEXT": _MAX_CONTEXT}
    differ = {k: (v, int(getattr(ext, k))) for k, v in expected.items() if int(getattr(ext, k)) != v}
    if differ:
        raise RuntimeError(f"the extension's layout constants differ from this module's: {differ}")


__all__ = ["IA_PLAN_TENSORS", "MOE_ALL_PLAN_TENSORS", "MOE_NVFP4_PLAN_TENSORS", "MOE_PLAN_TENSORS", "TOKENS",
           "IaMoeStackOutputs", "IaMoeStackTp7PagedWrapper", "request_errors", "validate_request", "write_request"]
