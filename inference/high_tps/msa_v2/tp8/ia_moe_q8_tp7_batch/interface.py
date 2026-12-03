"""Multi-request TP7 layer stack: B = 2 .. 64 requests of eight MTP verify rows per call on eight ranks.

Rank0 runs the index of every request, ranks 1..7 the TP7 attention heads (a full K cache each), all eight ranks the
TP8 MoE. A call carries N = 8 B rows: rows ``[8 b, 8 b + 8)`` belong to request slot ``b`` at positions
``past_b .. past_b + 7``. The step's requests are device words (``BatchRequests``): the request table (N, B, past and
the resident request id of every slot) and the block tables over paged K / index-key pools; the kernels read them at
entry, so a captured call serves every later step whose table fits the plan.

``plan()`` is collective on the default ``torch.distributed`` group of eight ranks and synchronizes the GPU.
``run()`` issues the layers' work on the current stream without host synchronization or allocation and is
CUDA-Graph capturable. The per-layer launch order and the rank0 index schedule are those of the single-request stack
(``inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7``); only the row count and the request metadata differ.

A plan builds its slab, arenas and packed weights with the module's plan extension, which holds no layer kernel. By
default it loads the kernel instances of the request-count segments (``segments.py``: B = 2..4, 5..8, 9..16, 17..32,
33..64, one extension with one instance of every layer kernel per segment, specialized for its range); a call launches
the instances of the segment of its B on the plan's slab, arenas and weights, so a graph is captured per (segment,
parity). This is the performance path. ``segmented=False`` loads the whole-range instances of every layer kernel for
all B instead (one extension): the tolerance reference of the validation, not specialized per segment.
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
    MOE_ALL_PLAN_TENSORS,
    MOE_NVFP4_PLAN_TENSORS,
    MOE_PLAN_TENSORS,
    TOP_EXPERTS,
    TOP_K_BLOCKS,
    WORLD_SIZE,
    IaMoeStackOutputs,
    _agree,
    _check_tensor,
    _index_schedule,
    _repartition,
    _resolve_device,
    heads_of_rank,
)
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch.segments import (
    SEGMENTS,
    segment_of,
)

logger = logging.getLogger(__name__)

# Layout constants (batch_layout.h, request_table.h). plan() checks WORLD_SIZE, TOKENS_PER_REQUEST, MAX_REQUESTS,
# TOKEN_CAPACITY, PAGE_TOKENS, PAGE_BLOCKS, REQUEST_TABLE_WORDS, WORD_PAST and WORD_REQ_ID against the extension; the
# others mirror the headers and plan() does not check them.
TOKENS_PER_REQUEST = 8
MAX_REQUESTS = 64  # request slots of one call
TOKEN_CAPACITY = TOKENS_PER_REQUEST * MAX_REQUESTS
MIN_REQUESTS = 2  # one request is served by the single-request stack
BLOCK_TOKENS = 16
PAGE_BLOCKS = 32
PAGE_TOKENS = PAGE_BLOCKS * BLOCK_TOKENS  # 512
HEAD_DIM = 256
INDEX_DIM = 128
INDEX_CENTROIDS = 4
INDEX_CODE_BYTES = INDEX_DIM // 2
INDEX_SCALE_BYTES = INDEX_DIM // 16
INDEX_RING = 32
MAIN_HEADS = 16
TAIL_MAX_HEADS = 4
REQUEST_TABLE_WORDS = 4 + 2 * MAX_REQUESTS  # 132
WORD_N_TOKENS, WORD_N_REQUESTS, WORD_PAST, WORD_REQ_ID = 0, 1, 4, 4 + MAX_REQUESTS
WORD_RESERVED = (2, 3)  # two zero words
ROPE_DIM = 64  # FP32 entries of a rope row
SCORE_STRIDE_ALIGN = 8
NUM_EXPERTS = 384  # routed experts of a layer
# Bounds of the plan arguments that the extension refuses as well (plan() checks them before it loads the extensions
# and asserts them equal to the extension's after the load): the layers of one plan and the fewest layer slots of a plan
# with three or more layers (slot_layout.h kMaxLayers, kPoolMin), the request ids and the past the kernels hold in
# 32-bit fields (api_indexer.cpp).
_MAX_LAYERS = 256
_POOL_MIN = 3
_MAX_REQUEST_IDS = 2**31 - 1
_MAX_CONTEXT = 2**31 - 1 - 1024
# The work codes of the single-request stack's index schedule (_index_schedule: 1 index, 2 owner, 3 both); the index
# kernel's launch blob carries them (indexer_batch_launch.h kIndexWork / kOwnerWork).
INDEX_WORK, OWNER_WORK = 1, 2
_SHARED_EXPERT = ("sh_gate_up", "sh_gate_up_scales", "sh_down", "sh_down_scales")
_MOE_NVFP4_ONLY = tuple(n for n in MOE_NVFP4_PLAN_TENSORS if n not in MOE_PLAN_TENSORS)
_MOE_MXFP8_ONLY = tuple(n for n in MOE_PLAN_TENSORS if n not in MOE_NVFP4_PLAN_TENSORS)
# The routed-expert set of an MXFP8 layer: MOE_PLAN_TENSORS without the shared expert, whose four tensors are given
# all together (a layer with a shared expert) or not at all (a layer without one, such as the served model's dense-FFN
# layers, whose shared expert is zero).
_MOE_MXFP8_REQUIRED = tuple(n for n in MOE_PLAN_TENSORS if n not in _SHARED_EXPERT)


def table_pitch(max_context: int) -> int:
    """Block-table entries (pages) per request for histories up to ``max_context`` rows plus one step."""

    return -(-(int(max_context) + TOKENS_PER_REQUEST) // PAGE_TOKENS)


def score_stride(past: int) -> int:
    blocks = -(-(int(past) + TOKENS_PER_REQUEST) // BLOCK_TOKENS)
    return -(-blocks // SCORE_STRIDE_ALIGN) * SCORE_STRIDE_ALIGN


def index_key_words(past: int) -> int:
    """u32 entries of a request in the index kernel's key region: its eight score rows."""

    return TOKENS_PER_REQUEST * score_stride(past)


def index_key_capacity_for(pasts: Sequence[int]) -> int:
    """The ``index_key_capacity`` a call of requests with these histories needs."""

    return sum(index_key_words(p) for p in pasts)


def pool_shapes(pool_pages: int, max_requests: int) -> dict[str, tuple[int, ...]]:
    """Per-layer pool shapes: ranks 1..7 ``cache`` (E4M3 K rows), rank0 ``pool_ki`` / ``pool_ki_scales`` (four index
    centroids per block) and ``idx_tail`` (one raw index-key ring per resident request)."""

    s = int(pool_pages)
    return {"cache": (PAGE_TOKENS * s, 1, HEAD_DIM),
            "pool_ki": (PAGE_BLOCKS * s, INDEX_CENTROIDS, INDEX_CODE_BYTES),
            "pool_ki_scales": (PAGE_BLOCKS * s, INDEX_CENTROIDS, INDEX_SCALE_BYTES),
            "idx_tail": (int(max_requests), INDEX_RING, INDEX_DIM)}


def allocate_paged_caches(rank: int, device: torch.device, *, layers: int, pool_pages: int,
                          max_requests: int) -> list[dict[str, torch.Tensor | None]]:
    """Zeroed per-layer pools of ``rank``: rank0 the index-key pools and rings, ranks 1..7 the K pool."""

    shapes = pool_shapes(pool_pages, max_requests)
    u8 = {"dtype": torch.uint8, "device": device}
    out = []
    for _ in range(int(layers)):
        if rank == 0:
            out.append({"cache": None, "pool_ki": torch.zeros(shapes["pool_ki"], **u8),
                        "pool_ki_scales": torch.zeros(shapes["pool_ki_scales"], **u8),
                        "idx_tail": torch.zeros(shapes["idx_tail"], dtype=torch.bfloat16, device=device)})
        else:
            out.append({"cache": torch.zeros(shapes["cache"], **u8), "pool_ki": None, "pool_ki_scales": None,
                        "idx_tail": None})
    return out


def _positive_int(value, name: str, low: int = 1) -> int:
    if type(value) is not int or value < low:
        raise ValueError(f"{name} must be an int >= {low}, got {value!r}")
    return value


class BatchRequests:
    """The request metadata of a step on one rank, in device memory.

    ``words`` int32 ``[2, 132]``: one request table per parity (``n_tokens`` = 8 B, ``n_requests`` = B, two reserved
    words, ``past[64]``, ``req_id[64]``); a graph captured for parity ``p`` reads ``words[p]``. ``positions`` int64
    ``[2, 8 batch_capacity]``: the rows' positions of each parity (row 8 b + j at past_b + j). ``block_tables`` int32
    ``[max_requests, table_pitch(max_context)]``: page ``i`` of resident request ``rid`` is physical page
    ``block_tables[rid, i]`` of every pool (-1: unallocated; page ids need no order). The host writes them between
    replays (``write``, ``write_pages``); ``validate_requests`` checks a parity's contents with one device-to-host copy
    and is never called during capture.
    """

    def __init__(self, *, device: torch.device | int | str, batch_capacity: int, max_requests: int, max_context: int,
                 pool_pages: int, index_key_capacity: int) -> None:
        # The kernels read the words on a CUDA device; a CPU instance holds them on the host (building and checking
        # tables without a GPU).
        resolved = torch.device(device) if not isinstance(device, int) else torch.device("cuda", device)
        self.device = _resolve_device(resolved) if resolved.type == "cuda" else resolved
        self.batch_capacity = _positive_int(batch_capacity, "batch_capacity", MIN_REQUESTS)
        if self.batch_capacity > MAX_REQUESTS:
            raise ValueError(f"batch_capacity must be at most {MAX_REQUESTS}")
        self.max_requests = _positive_int(max_requests, "max_requests", self.batch_capacity)
        self.max_context = _positive_int(max_context, "max_context", 0)
        self.pool_pages = _positive_int(pool_pages, "pool_pages")
        self.index_key_capacity = _positive_int(index_key_capacity, "index_key_capacity", 0)
        self.table_pitch = table_pitch(self.max_context)
        self.words = torch.zeros((2, REQUEST_TABLE_WORDS), dtype=torch.int32, device=self.device)
        self.positions = torch.zeros((2, self.rows_cap), dtype=torch.int64, device=self.device)
        self.block_tables = torch.full((self.max_requests, self.table_pitch), -1, dtype=torch.int32, device=self.device)
        # B of the table each parity holds, as the host wrote it (write); None: not written by the host
        self.host_requests: list[int | None] = [None, None]

    @property
    def rows_cap(self) -> int:
        return TOKENS_PER_REQUEST * self.batch_capacity

    @staticmethod
    def pack(slots: Sequence[tuple[int, int]]) -> torch.Tensor:
        """The int32 [132] table of the request slots ``(req_id, past)`` (host)."""

        w = torch.zeros(REQUEST_TABLE_WORDS, dtype=torch.int32)
        b = len(slots)
        w[WORD_N_TOKENS], w[WORD_N_REQUESTS] = TOKENS_PER_REQUEST * b, b
        if b:
            w[WORD_PAST:WORD_PAST + b] = torch.tensor([p for _, p in slots], dtype=torch.int32)
            w[WORD_REQ_ID:WORD_REQ_ID + b] = torch.tensor([r for r, _ in slots], dtype=torch.int32)
        return w

    def write(self, parity: int, slots: Sequence[tuple[int, int]]) -> None:
        """Host write of parity ``parity``: request slot ``b`` = ``slots[b]`` = ``(req_id, past)``."""

        if parity not in (0, 1):
            raise ValueError("parity must be 0 or 1")
        slots = [(int(r), int(p)) for r, p in slots]
        if not MIN_REQUESTS <= len(slots) <= self.batch_capacity:
            raise ValueError(f"{MIN_REQUESTS} .. {self.batch_capacity} request slots, got {len(slots)}")
        rids = [r for r, _ in slots]
        if len(set(rids)) != len(rids) or not all(0 <= r < self.max_requests for r in rids):
            raise ValueError(f"req_id values must be distinct and in [0, {self.max_requests})")
        if not all(0 <= p <= self.max_context for _, p in slots):
            raise ValueError(f"past must lie in [0, {self.max_context}]")
        pos = torch.zeros(self.rows_cap, dtype=torch.int64)
        past = torch.tensor([p for _, p in slots], dtype=torch.int64)
        pos[:TOKENS_PER_REQUEST * len(slots)] = (past[:, None] + torch.arange(TOKENS_PER_REQUEST)).reshape(-1)
        self.words[parity].copy_(self.pack(slots))
        self.host_requests[parity] = len(slots)
        self.positions[parity].copy_(pos)

    def write_pages(self, rid: int, pages: Sequence[int]) -> None:
        """Host write of the block-table row of resident request ``rid`` (entries after ``pages`` become -1)."""

        if not 0 <= int(rid) < self.max_requests:
            raise ValueError(f"rid must lie in [0, {self.max_requests})")
        pages = [int(p) for p in pages]
        if len(pages) > self.table_pitch or not all(-1 <= p < self.pool_pages for p in pages):
            raise ValueError(f"at most {self.table_pitch} page ids in [-1, {self.pool_pages})")
        row = torch.full((self.table_pitch,), -1, dtype=torch.int32)
        row[:len(pages)] = torch.tensor(pages, dtype=torch.int32)
        self.block_tables[int(rid)].copy_(row)

    def validate_requests(self, parity: int, *, allow_shared_history: bool = False) -> None:
        """Content checks of parity ``parity`` (one device-to-host copy; outside capture): 2 <= B <= batch_capacity,
        N = 8 B, distinct in-range request ids, 0 <= past <= max_context, the rows' positions, every page a position
        below past + 8 needs allocated, the pages the step writes owned by one request of the batch (and, unless
        ``allow_shared_history``, every page of the batch), and the key words within ``index_key_capacity``."""

        if parity not in (0, 1):
            raise ValueError("parity must be 0 or 1")
        flat = torch.cat([self.words[parity].long(), self.positions[parity], self.block_tables.flatten().long()]).cpu()
        words = flat[:REQUEST_TABLE_WORDS].tolist()
        positions = flat[REQUEST_TABLE_WORDS:REQUEST_TABLE_WORDS + self.rows_cap]
        tables = flat[REQUEST_TABLE_WORDS + self.rows_cap:].view(self.max_requests, self.table_pitch)
        errors = request_errors(words, positions, tables, batch_capacity=self.batch_capacity,
                                max_context=self.max_context, pool_pages=self.pool_pages,
                                index_key_capacity=self.index_key_capacity,
                                allow_shared_history=allow_shared_history)
        if errors:
            raise ValueError(f"request table parity {parity}: " + "; ".join(errors[:16]))


def request_errors(words: Sequence[int], positions: torch.Tensor, tables: torch.Tensor, *, batch_capacity: int,
                   max_context: int, pool_pages: int, index_key_capacity: int,
                   allow_shared_history: bool = False) -> list[str]:
    """The content checks of ``BatchRequests.validate_requests`` on host copies of one parity's words, positions and
    block tables: the list of violations (empty: the table is valid)."""

    errors: list[str] = []
    n, b = int(words[WORD_N_TOKENS]), int(words[WORD_N_REQUESTS])
    if not MIN_REQUESTS <= b <= batch_capacity:
        errors.append(f"B = {b} outside {MIN_REQUESTS} .. {batch_capacity}")
        return errors
    if n != TOKENS_PER_REQUEST * b:
        errors.append(f"n_tokens = {n} != 8 B = {TOKENS_PER_REQUEST * b}")
    if any(words[w] != 0 for w in WORD_RESERVED):
        errors.append("reserved words are not zero")
    pasts = [int(words[WORD_PAST + i]) for i in range(b)]
    rids = [int(words[WORD_REQ_ID + i]) for i in range(b)]
    rows = tables.shape[0]
    if len(set(rids)) != b:
        errors.append("req_id values are not distinct")
    holders: dict[int, set[int]] = {}  # page -> request slots whose context holds it
    written: dict[int, set[int]] = {}  # request slot -> the pages its step writes
    keys = 0
    for slot, (rid, past) in enumerate(zip(rids, pasts)):
        if not 0 <= rid < rows:
            errors.append(f"slot {slot}: req_id {rid} outside the block tables")
            continue
        if not 0 <= past <= max_context:
            errors.append(f"slot {slot}: past {past} outside [0, {max_context}]")
            continue
        want = torch.arange(past, past + TOKENS_PER_REQUEST, dtype=positions.dtype)
        if not torch.equal(positions[TOKENS_PER_REQUEST * slot:TOKENS_PER_REQUEST * (slot + 1)], want):
            errors.append(f"slot {slot}: positions are not past .. past + 7")
        keys += index_key_words(past)
        need = -(-(past + TOKENS_PER_REQUEST) // PAGE_TOKENS)
        pages = [int(p) for p in tables[rid, :need].tolist()]
        if any(not 0 <= p < pool_pages for p in pages):
            errors.append(f"slot {slot}: a page below position {past + TOKENS_PER_REQUEST} is unallocated or outside "
                          f"the pool")
            continue
        if len(set(pages)) != len(pages):
            errors.append(f"slot {slot}: its block-table row repeats a page")
        for p in pages:
            holders.setdefault(p, set()).add(slot)
        written[slot] = {pages[(past + j) // PAGE_TOKENS] for j in range(TOKENS_PER_REQUEST)}
    for slot, pages in written.items():
        for p in sorted(pages):
            if holders[p] != {slot}:
                others = sorted(holders[p] - {slot})
                errors.append(f"slot {slot}: the page {p} it writes is also a page of slots {others}")
    if not allow_shared_history:
        shared = sorted(p for p, s in holders.items() if len(s) > 1)
        if shared:
            errors.append(f"pages {shared[:8]} are pages of more than one request slot")
    if keys > index_key_capacity:
        errors.append(f"the call needs {keys} index key words, index_key_capacity is {index_key_capacity}")
    return errors


class _Layer(NamedTuple):
    attn: dict  # plan_attn state (ranks 1..7: main and tail panels; rank0: the OWNER arguments)
    moe: dict
    look: int
    index: dict | None  # rank0's plan_indexer state
    moe_form: tuple[bool, int, bool] = (False, 0, False)  # (NVFP4 routed experts, experts, MXFP8 shared expert)


class IaMoeStackTp7BatchWrapper:
    """The sparse target layers ``first_layer .. first_layer + len(layers) - 1`` of one verify step of B = 2 .. 64
    requests per ``run()`` call on eight ranks.

    Layer ``i`` reads ``x`` / ``residual`` (the first layer) or the previous layer's ``hidden_states`` /
    ``residual_out`` and follows the single-request stack's lookahead rule: the ring slot of every layer, the
    attention residual scratch and the capture rows (``aux``) are those of ``IaMoeStackAttentionTp7Wrapper.run``. Every
    tensor of rows holds ``rows_cap`` = 8 ``batch_capacity`` rows; the kernels read and write the first N = 8 B rows
    and leave the rows after them untouched. Every request appends its eight rows to its own pages: ranks 1..7 hold
    every page of the K pool, rank0 the index-key pools and the raw index-key rings.

    A plan holds its slab (``arena_pool`` layer slots of 912 MiB each, about 3.6 GiB per rank with the default pool of
    four) until ``close()``; ``with`` closes the wrapper when the block ends (``close()`` is collective: every rank
    leaves the block together).
    """

    _extension_name = "ia_moe_q8_tp7_batch"  # the plan extension
    _full_extension_name = "ia_moe_q8_tp7_batch_full"  # the whole-range kernel instances (segmented=False)
    # The rank0 index schedule of the single-request stack overlaps a layer's index work with the attention it feeds
    # (True); False is its serial form.
    _overlap_indexer = True

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._ext = None
        self._kernel_exts: list = []
        self._segmented: bool | None = None
        self._slab = None
        self._layers: list[_Layer] = []
        self._device: torch.device | None = None
        self._rank = -1
        self._geometry: dict[str, int] = {}
        self._first_layer = 0
        self._index_schedule = ()
        self._lookahead_distance = 0
        self._lookahead_source = "ffn"
        self._proj_scratch = None
        self._xres = None
        self._empty_u8 = None
        self._empty_bf16 = None

    def __enter__(self) -> IaMoeStackTp7BatchWrapper:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ plan
    def plan(self, *, rank: int, world_size: int, device: torch.device | int | str, batch_capacity: int,
             max_requests: int, max_context: int, pool_pages: int, index_key_capacity: int, layers: Sequence[dict],
             first_layer: int, lookahead_distance: int, lookahead_source: str = "ffn",
             arena_pool: int | None = None, segmented: bool = True) -> None:
        """Prepare every layer of this rank and map the cross-rank arenas (collective).

        ``batch_capacity`` (2 .. 64) bounds B of a call (row tensors hold 8 ``batch_capacity`` rows);
        ``max_requests`` the resident request ids (rows of the block tables and the raw index-key rings);
        ``max_context`` the past of a request (``rope`` needs ``max_context`` + 8 rows); ``pool_pages`` the pages of
        every pool; ``index_key_capacity`` the index key words of a call (``index_key_capacity_for``). ``arena_pool``
        and ``layers`` as for the single-request stack, with one difference: an MXFP8 layer's shared expert is
        optional (all four ``sh_*`` tensors, or none for the dense-FFN form: fewer than 384 experts, a zero router and
        bias 1 on the layer's experts). ``segmented`` (default): launch the kernel instances of the call's
        request-count segment (``segments.SEGMENTS``); the segments' extensions share this plan's slab and weights and
        serve NVFP4 routed experts and the MXFP8 dense-FFN form. ``segmented=False``: the whole-range reference
        instances, which also serve MXFP8 routed experts with a shared expert.
        """

        if self._layers:
            raise RuntimeError("plan() was already called; call close() before re-planning")
        if not torch.distributed.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before plan()")
        if world_size != WORLD_SIZE or torch.distributed.get_world_size() != WORLD_SIZE:
            raise ValueError(f"this module runs on {WORLD_SIZE} ranks")
        if rank != torch.distributed.get_rank() or not 0 <= rank < WORLD_SIZE:
            raise ValueError(f"rank must equal torch.distributed.get_rank() and lie in [0, {WORLD_SIZE})")
        batch_capacity = _positive_int(batch_capacity, "batch_capacity", MIN_REQUESTS)
        if batch_capacity > MAX_REQUESTS:
            raise ValueError(f"batch_capacity must be at most {MAX_REQUESTS}")
        max_requests = _positive_int(max_requests, "max_requests", batch_capacity)
        if max_requests > _MAX_REQUEST_IDS:
            raise ValueError(f"max_requests must be at most {_MAX_REQUEST_IDS}")
        max_context = _positive_int(max_context, "max_context", 0)
        if max_context > _MAX_CONTEXT:
            raise ValueError(f"max_context must be at most {_MAX_CONTEXT}")
        pool_pages = _positive_int(pool_pages, "pool_pages")
        index_key_capacity = _positive_int(index_key_capacity, "index_key_capacity", 0)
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
            raise ValueError(f"arena_pool must be an int >= {pool_min} (a layer slot is reused only after every kernel "
                             f"of its previous use has completed)")
        dev = _resolve_device(device)
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _agree(None if sms >= MIN_SMS else f"{dev} has {sms} SMs; the kernels need at least {MIN_SMS}", "plan()")
        # Every layer's arguments are checked before any extension is loaded or any memory is allocated.
        validation_error = None
        moe_names: list[tuple[str, ...]] = []
        try:
            for i, kw in enumerate(layers):
                moe_names.append(_validate_layer(kw, first_layer + i, lookahead_distance, dev, segmented))
        except Exception as exc:  # noqa: BLE001 - agreed below
            validation_error = str(exc)
        _agree(validation_error, "plan() input validation")

        from inference.high_tps.msa_v2._build import load_extension

        ext = load_extension(self._extension_name, dev)
        _check_extension_constants(ext)
        work = (int(ext.INDEX_WORK), int(ext.OWNER_WORK))
        if work != (INDEX_WORK, OWNER_WORK):
            raise RuntimeError(f"the extension's index work codes {work} differ from the schedule's "
                               f"{(INDEX_WORK, OWNER_WORK)}")
        bounds = (int(ext.MAX_LAYERS), int(ext.POOL_MIN), int(ext.MAX_REQUEST_IDS), int(ext.MAX_CONTEXT))
        if bounds != (_MAX_LAYERS, _POOL_MIN, _MAX_REQUEST_IDS, _MAX_CONTEXT):
            raise RuntimeError(f"the extension's plan bounds {bounds} differ from this module's "
                               f"{(_MAX_LAYERS, _POOL_MIN, _MAX_REQUEST_IDS, _MAX_CONTEXT)}")
        kernel_exts = ([load_extension(s.extension, dev) for s in SEGMENTS] if segmented
                       else [load_extension(self._full_extension_name, dev)])
        init_error = None
        try:
            for s, kext in zip(SEGMENTS if segmented else (None,), kernel_exts):
                _check_extension_constants(kext)
                want = (s.index, s.b_min, s.b_max) if s is not None else (-1, 1, MAX_REQUESTS)
                if tuple(kext.segment_range()) != want:
                    raise RuntimeError(f"kernel instances of {kext.__name__} serve {tuple(kext.segment_range())}, "
                                       f"expected {want}")
                init_error = kext.kernels_init(dev.index) or init_error
        except Exception as exc:  # noqa: BLE001 - agreed below
            init_error = str(exc)
        _agree(init_error or None, "kernel instances")
        # rank0: the index projection's partial-sum scratch, one allocation for every layer (ia_m3_abi.h).
        proj_scratch = (torch.empty(int(ext.PROJ_PARTIAL_SCRATCH_BYTES), dtype=torch.uint8, device=dev)
                        if rank == 0 else None)
        pool = int(ext.ARENA_POOL) if arena_pool is None else arena_pool
        with torch.cuda.device(dev):
            slab = ext.slab_create(rank, world_size, dev.index, len(layers), pool)
        planned: list[_Layer] = []
        error: Exception | None = None
        try:
            for i, kw in enumerate(layers):
                layer = first_layer + i
                look = int(kw.get("idx_lookahead", 0))
                packing_error = None
                try:
                    with torch.cuda.device(dev):
                        main, tail, index_wq, index_scales = _repartition(kw, rank)
                        slot = ext.slab_slot(slab, i)
                        attn = ext.plan_attn(slot, rank, world_size, dev.index, max_context, look,
                                             heads_of_rank(rank) - MAIN_HEADS if rank else 0,
                                             {n: main[n] for n in IA_PLAN_TENSORS},
                                             {n: tail[n] for n in IA_PLAN_TENSORS} if rank else None)
                        planned.append(_Layer(attn, None, look, None))
                        index = None
                        if rank == 0:
                            index = ext.plan_indexer(slot, dev.index, max_requests, max_context, index_key_capacity,
                                                     {"input_gamma": kw["input_gamma"], "wq": index_wq,
                                                      "wq_scales": index_scales, "wk": kw["idx_wk"],
                                                      "wk_scales": kw["idx_wk_scales"], "q_gamma": kw["idx_q_gamma"],
                                                      "k_gamma": kw["idx_k_gamma"],
                                                      "compress_query": kw["idx_compress_query"]}, look,
                                                     proj_scratch)
                            planned[-1] = _Layer(attn, None, look, index)
                        nvfp4 = any(kw.get(n) is not None for n in _MOE_NVFP4_ONLY)
                        plan_moe = ext.plan_moe_nvfp4 if nvfp4 else ext.plan_moe
                        moe = plan_moe(slot["moe"], slot["ia_main"][rank], rank, world_size, dev.index,
                                       *(kw[n] for n in moe_names[i]))
                        form = ((True, NUM_EXPERTS, False) if nvfp4 else
                                (False, int(kw["gate_up"].shape[0]), _SHARED_EXPERT[0] in moe_names[i]))
                        planned[-1] = _Layer(attn, moe, look, index, form)
                    del main, tail, index_wq, index_scales
                except Exception as exc:
                    packing_error = str(exc)
                _agree(packing_error, f"layer {layer} weight planning")
                del kw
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
        self._kernel_exts = kernel_exts
        self._segmented = bool(segmented)
        self._proj_scratch = proj_scratch
        self._slab = slab
        self._layers = planned
        self._device = dev
        self._rank = rank
        self._geometry = {"batch_capacity": batch_capacity, "max_requests": max_requests, "max_context": max_context,
                          "pool_pages": pool_pages, "index_key_capacity": index_key_capacity}
        self._first_layer = first_layer
        self._lookahead_distance = lookahead_distance
        self._lookahead_source = lookahead_source
        self._index_schedule = _index_schedule([entry.look for entry in planned], lookahead_distance,
                                              self._overlap_indexer)
        rows = TOKENS_PER_REQUEST * batch_capacity
        self._xres = tuple(torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=dev) for _ in range(2))
        self._empty_u8 = torch.empty(0, dtype=torch.uint8, device=dev)
        self._empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=dev)
        logger.debug("planned inference.high_tps.msa_v2.%s rank %d: layers %d..%d, %s", self._extension_name, rank,
                     first_layer, first_layer + len(planned) - 1, self._geometry)

    @staticmethod
    def _close_layers(ext, layers: Sequence[_Layer]) -> None:
        for entry in layers:
            ext.close_attn(entry.attn)
            if entry.moe is not None:
                ext.close_moe(entry.moe)
            if entry.index is not None:
                ext.close_indexer(entry.index)

    # ------------------------------------------------------------------- run
    def _call_args(self, x: torch.Tensor, residual: torch.Tensor, *, requests: BatchRequests, parity: int,
                   positions: torch.Tensor, rope: torch.Tensor, ring: Sequence[torch.Tensor], caches: Sequence[dict],
                   idx_force_begin: int, idx_force_end: int, hidden_states: torch.Tensor,
                   residual_out: torch.Tensor, output: torch.Tensor, route_ids: torch.Tensor, attn_out: torch.Tensor,
                   aux: Sequence[torch.Tensor] = (), aux_layers: Sequence[int] = (), segment: int | None = None):
        """The checks of ``run`` and the call's argument blobs: (the extension of the kernel instances to launch, the
        main / tail attention blobs, the MoE blobs, the capture rows of the last layer)."""

        if not self._layers or self._ext is None or self._device is None:
            raise RuntimeError("run() requires a planned wrapper; call plan() first")
        dev = self._device
        g = self._geometry
        if not isinstance(requests, BatchRequests):
            raise TypeError("requests must be a BatchRequests")
        mismatch = [k for k, v in g.items() if getattr(requests, k) != v]
        if mismatch or requests.device != dev:
            raise ValueError(f"requests were made for another plan ({mismatch or 'device'})")
        if parity not in (0, 1):
            raise ValueError("parity must be 0 or 1")
        idx_force_begin, idx_force_end = int(idx_force_begin), int(idx_force_end)
        if idx_force_begin < 0 or idx_force_end < 1 or idx_force_begin + idx_force_end > TOP_K_BLOCKS:
            raise ValueError(f"idx_force_begin >= 0 and idx_force_end >= 1 with idx_force_begin + idx_force_end <= "
                             f"{TOP_K_BLOCKS}")
        rows = TOKENS_PER_REQUEST * g["batch_capacity"]
        act = (rows, HIDDEN)
        for name, t in (("x", x), ("residual", residual), ("hidden_states", hidden_states),
                        ("residual_out", residual_out), ("output", output), ("attn_out", attn_out)):
            _check_tensor(t, name, torch.bfloat16, act, dev)
        _check_tensor(route_ids, "route_ids", torch.int32, (rows, TOP_EXPERTS), dev)
        _check_tensor(positions, "positions", torch.int64, (rows,), dev)
        _check_tensor(rope, "rope", torch.float32, (-1, ROPE_DIM), dev)
        if rope.shape[0] < g["max_context"] + TOKENS_PER_REQUEST:
            raise ValueError(f"rope must hold max_context + {TOKENS_PER_REQUEST} rows, got {rope.shape[0]}")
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
        if self._segmented:
            if segment is None:
                if requests.host_requests[parity] is None:
                    raise ValueError("segment: the table of this parity was not written by the host; pass segment")
                segment = segment_of(requests.host_requests[parity])
            if type(segment) is not int or not 0 <= segment < len(SEGMENTS):
                raise ValueError(f"segment must be an int in [0, {len(SEGMENTS)})")
            kext = self._kernel_exts[segment]
        else:
            if segment is not None:
                raise ValueError("segment applies to a segmented plan only")
            kext = self._kernel_exts[0]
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
            main, tail = ext.attn_args(
                entry.attn, words, tables, x_in, r_in, positions, rope,
                c["cache"] if c.get("cache") is not None else empty_u8,
                c["pool_ki"] if c.get("pool_ki") is not None else empty_u8,
                c["pool_ki_scales"] if c.get("pool_ki_scales") is not None else empty_u8,
                c["idx_tail"] if c.get("idx_tail") is not None else empty_bf16,
                idx_force_begin, idx_force_end, attn_out, res, x_idx)
            ia_args.append(main)
            tail_args.append(tail)
            moe_args.append(ext.moe_args(entry.moe, words, attn_out, res, hidden_states, y_out, output, route_ids))
        return kext, ia_args, tail_args, moe_args, aux_of.get(self._first_layer + last)

    def run(self, x: torch.Tensor, residual: torch.Tensor, *, requests: BatchRequests, parity: int,
            positions: torch.Tensor, rope: torch.Tensor, ring: Sequence[torch.Tensor], caches: Sequence[dict],
            idx_force_begin: int, idx_force_end: int, hidden_states: torch.Tensor, residual_out: torch.Tensor,
            output: torch.Tensor, route_ids: torch.Tensor, attn_out: torch.Tensor, aux: Sequence[torch.Tensor] = (),
            aux_layers: Sequence[int] = (), segment: int | None = None) -> IaMoeStackOutputs:
        """Run the planned layers on this rank for the requests of ``requests.words[parity]``.

        ``positions`` (int64 ``[rows_cap]``) are the rows' positions (row 8 b + j at past_b + j, consistent with
        ``requests.words[parity]``; ``requests.positions[parity]`` is the buffer ``BatchRequests.write`` fills) and
        ``rope`` (FP32 ``[rows, 64]``) the rotary table with at least ``max_context + 8`` rows. ``ring`` holds
        ``lookahead_distance + 1`` BF16 ``[rows_cap, 7168]`` residual slots; ``caches[i]`` the pools of layer
        ``first_layer + i`` on this rank (``pool_shapes``: ``cache`` on ranks 1..7; ``pool_ki``, ``pool_ki_scales`` and
        ``idx_tail`` on rank0). ``aux[k]`` (lookahead source ffn only) receives the residual stream after layer
        ``aux_layers[k]``. ``hidden_states`` / ``residual_out`` may alias ``x`` / ``residual``.

        ``segment`` (segmented plans only): the request-count segment whose kernel instances the call launches, the
        segment of the table's B (default: the segment of the B the host last wrote into ``requests`` for
        ``parity``); a graph captured for a segment serves the tables of that segment.
        """

        kext, ia_args, tail_args, moe_args, aux_last = self._call_args(
            x, residual, requests=requests, parity=parity, positions=positions, rope=rope, ring=ring, caches=caches,
            idx_force_begin=idx_force_begin, idx_force_end=idx_force_end, hidden_states=hidden_states,
            residual_out=residual_out, output=output, route_ids=route_ids, attn_out=attn_out, aux=aux,
            aux_layers=aux_layers, segment=segment)
        ext, index, last = self._ext, self._device.index, len(self._layers) - 1
        for i in range(last + 1):
            previous = moe_args[i - 1] if i else None
            if self._rank == 0:
                for call, (index_layer, work) in enumerate(self._index_schedule[i]):
                    kext.launch_indexer_args(ext.indexer_args(self._layers[index_layer].index, ia_args[index_layer],
                                                              ia_args[i], work, previous, i > 0 and call == 0), index)
            else:
                flags = ext.FLAG_HAS_REST | (ext.FLAG_CHAINED if i else 0)
                if i > 0 and self._lookahead_distance == 0:
                    flags |= ext.FLAG_ENTRY_WAIT
                kext.launch_ia(ia_args[i], tail_args[i], flags, i > 0, index, previous)
            kext.launch_moe(moe_args[i], i < last, index, aux_last if i == last else None)
        return IaMoeStackOutputs(hidden_states, residual_out, output, route_ids, attn_out)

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
        """The plan's batch_capacity, max_requests, max_context, pool_pages and index_key_capacity."""

        return dict(self._geometry)

    @property
    def arena_pool(self) -> int:
        if self._slab is None:
            raise RuntimeError("the wrapper is not planned")
        return int(self._slab["pool"])

    @property
    def segmented(self) -> bool:
        if self._segmented is None:
            raise RuntimeError("the wrapper is not planned")
        return self._segmented

    def make_requests(self) -> BatchRequests:
        """A ``BatchRequests`` of this plan's geometry on its device."""

        return BatchRequests(device=self.device, **self._geometry)

    def moe_pages(self, i: int) -> dict:
        """The MoE pages of planned layer ``i`` (read-only; the single-request stack on these pools adopts them):
        ``layer`` (its absolute layer id), ``tensors`` (router_pages holding the BF16 gate's K pages, gu_pages,
        down_pages, norm_weight, bias and, with NVFP4 experts, sh_gu_pages, sh_down_pages, g1, alpha2,
        down_input_global), ``nvfp4``,
        ``experts`` and ``shared`` (an MXFP8 layer whose shared expert is slot ``experts`` of its pages)."""

        if not 0 <= i < len(self._layers):
            raise IndexError(f"layer {i} outside the plan's {len(self._layers)} layers")
        entry = self._layers[i]
        nvfp4, experts, shared = entry.moe_form
        return {"layer": self._first_layer + i, "tensors": dict(entry.moe["tensors"]), "nvfp4": nvfp4,
                "experts": experts, "shared": shared}


def _check_extension_constants(ext) -> None:
    expected = {"WORLD_SIZE": WORLD_SIZE, "TOKENS_PER_REQUEST": TOKENS_PER_REQUEST, "MAX_REQUESTS": MAX_REQUESTS,
                "TOKEN_CAPACITY": TOKEN_CAPACITY, "PAGE_TOKENS": PAGE_TOKENS, "PAGE_BLOCKS": PAGE_BLOCKS,
                "REQUEST_TABLE_WORDS": REQUEST_TABLE_WORDS, "WORD_PAST": WORD_PAST, "WORD_REQ_ID": WORD_REQ_ID}
    differ = {k: (v, int(getattr(ext, k))) for k, v in expected.items() if int(getattr(ext, k)) != v}
    if differ:
        raise RuntimeError(f"the extension's layout constants differ from this module's: {differ}")


def _validate_layer(kw: dict, layer: int, lookahead_distance: int, dev: torch.device,
                    segmented: bool) -> tuple[str, ...]:
    """Check one layer's plan arguments (the checks the extension makes as well, before it is loaded); returns the
    MoE tensor names its plan takes, in order. Reads the MoE router, bias and global scales to the host."""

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
    fp4_given = [n for n in _MOE_NVFP4_ONLY if kw.get(n) is not None]
    mx_given = [n for n in _MOE_MXFP8_ONLY if kw.get(n) is not None]
    if fp4_given and mx_given:
        raise ValueError(f"layer {layer}: MXFP8 expert tensors {mx_given} and NVFP4 expert tensors {fp4_given} are "
                         f"mutually exclusive")
    if fp4_given:
        names = tuple(MOE_NVFP4_PLAN_TENSORS)
        form = "NVFP4"
    else:
        shared = [n for n in _SHARED_EXPERT if kw.get(n) is not None]
        if shared and len(shared) != len(_SHARED_EXPERT):
            raise ValueError(f"layer {layer}: the shared expert's tensors are given all together or not at all, got "
                             f"{shared}")
        names = _MOE_MXFP8_REQUIRED + (_SHARED_EXPERT if shared else ())
        form = "MXFP8"
    for name in names:
        dtype, shape = (MOE_NVFP4_PLAN_TENSORS if fp4_given else MOE_PLAN_TENSORS)[name]
        if kw.get(name) is None:
            raise ValueError(f"layer {layer}: {name} is required for a layer with {form} routed experts")
        if name == "router" and isinstance(kw[name], torch.Tensor) and kw[name].dtype == torch.float32:
            dtype = torch.float32
        _check_tensor(kw[name], f"layer {layer}: {name}", dtype, shape, dev)
    if not fp4_given:
        experts = {n: int(kw[n].shape[0]) for n in ("gate_up", "gate_up_scales", "down", "down_scales")}
        if len(set(experts.values())) != 1 or not TOP_EXPERTS <= kw["gate_up"].shape[0] <= NUM_EXPERTS:
            raise ValueError(f"layer {layer}: the MXFP8 expert tensors must carry one expert count in "
                             f"[{TOP_EXPERTS}, {NUM_EXPERTS}], got {experts}")
        if not shared and kw["gate_up"].shape[0] == NUM_EXPERTS:
            raise ValueError(f"layer {layer}: an MXFP8 layer without a shared expert is the dense-FFN form, which has "
                             f"fewer than {NUM_EXPERTS} experts")
        if shared and segmented:
            raise ValueError(f"layer {layer}: MXFP8 routed experts with a shared expert run on the whole-range "
                             f"instances only (plan(segmented=False))")
        e = int(kw["gate_up"].shape[0])
        bias = kw["bias"]
        if e < NUM_EXPERTS and (bool(kw["router"].ne(0).any()) or not bool(bias[:e].eq(1).all())
                                or not bool(bias[e:].eq(0).all())):
            raise ValueError(f"layer {layer}: a layer with fewer than {NUM_EXPERTS} routed experts is the dense-FFN "
                             f"form: router zero, bias 1 on experts 0 .. E - 1 and 0 elsewhere")
    else:
        for name in ("gate_up_global", "down_global", "down_input_global"):
            g = kw[name]
            bad = ((g <= 0) | ~torch.isfinite(g) | ~torch.isfinite(torch.reciprocal(g))).nonzero().flatten()
            if bad.numel():
                e = int(bad[0])
                raise ValueError(f"layer {layer}: {name}[{e}] = {float(g[e])}: every NVFP4 global scale must be "
                                 f"positive and finite with a finite FP32 reciprocal")
    return names


__all__ = [
    "IA_PLAN_TENSORS",
    "MOE_ALL_PLAN_TENSORS",
    "MOE_NVFP4_PLAN_TENSORS",
    "MOE_PLAN_TENSORS",
    "SEGMENTS",
    "BatchRequests",
    "IaMoeStackOutputs",
    "IaMoeStackTp7BatchWrapper",
    "allocate_paged_caches",
    "index_key_capacity_for",
    "pool_shapes",
    "segment_of",
    "table_pitch",
]
