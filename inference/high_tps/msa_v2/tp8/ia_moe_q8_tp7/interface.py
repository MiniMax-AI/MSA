"""Single-request TP7 attention, dedicated rank0 indexer and the TP8 MoE partition.

plan() accepts the existing eight-rank weight shards and repartitions only
attention and indexer weights once. run() uses seven full attention caches and
one full compressed index cache. No per-call host synchronization or allocation.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Sequence

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Fixed geometry of the layer; the extension validates the same numbers.
WORLD_SIZE = 8
TOKENS = 8  # the MTP verify rows of one request: the rows of one step
HIDDEN = 7168
HIDDEN_GROUPS = HIDDEN // 32
HEAD_DIM = 256
VALUE_DIM = 192
ROPE_DIM = 64
TOP_K_BLOCKS = 128
BLOCK_TOKENS = 16
HEADS = 128 // WORLD_SIZE  # query heads per rank
INDEX_HEADS = 16
INDEX_HEADS_PER_RANK = INDEX_HEADS // WORLD_SIZE
INDEX_DIM = 128
INDEX_CENTROIDS = 4
INDEX_RING = 32
INDEX_CACHE_BYTES = INDEX_DIM // 2
INDEX_CACHE_SCALE_BYTES = INDEX_DIM // 16
EXPERTS = 384
TOP_EXPERTS = 4
F_SLICE = 5120 // WORLD_SIZE
F_SLICE_GROUPS = F_SLICE // 32
GATE_UP_ROWS = 2 * F_SLICE
# The persistent grid of both kernels: one CTA per SM, all co-resident (B300: 148 SMs).
MIN_SMS = 148

# MoE tensors of a layer with MXFP8 experts: the MoE form of the dense-FFN layers. ``gate_up`` .. ``down_scales`` carry
# E experts, 4 <= E <= 384 (their first dimension; the dense-FFN layers pass their four pieces), the router and bias
# all 384 slots.
MOE_PLAN_TENSORS: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {
    "norm_weight": (torch.bfloat16, (HIDDEN,)),
    "router": (torch.bfloat16, (EXPERTS, HIDDEN)),
    "bias": (torch.float32, (EXPERTS,)),
    "gate_up": (torch.uint8, (-1, GATE_UP_ROWS, HIDDEN)),
    "gate_up_scales": (torch.uint8, (-1, GATE_UP_ROWS, HIDDEN_GROUPS)),
    "down": (torch.uint8, (-1, HIDDEN, F_SLICE)),
    "down_scales": (torch.uint8, (-1, HIDDEN, F_SLICE_GROUPS)),
    "sh_gate_up": (torch.uint8, (GATE_UP_ROWS, HIDDEN)),
    "sh_gate_up_scales": (torch.uint8, (GATE_UP_ROWS, HIDDEN_GROUPS)),
    "sh_down": (torch.uint8, (HIDDEN, F_SLICE)),
    "sh_down_scales": (torch.uint8, (HIDDEN, F_SLICE_GROUPS)),
}

# MoE tensors of a sparse layer with NVFP4 routed experts (the checkpoint's format): ``gate_up_fp4`` / ``down_fp4`` hold
# two E2M1 codes per byte (low nibble = even index), ``gate_up_fp4_scales`` / ``down_fp4_scales`` one E4M3 block scale
# per 16 values, ``gate_up_global`` / ``down_global`` the per-expert FP32 encode scales of the gate / up projection and
# of the down projection; norm, router, bias and the MXFP8 shared expert are those of ``MOE_PLAN_TENSORS``.
MOE_NVFP4_PLAN_TENSORS: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {
    "norm_weight": (torch.bfloat16, (HIDDEN,)),
    "router": (torch.bfloat16, (EXPERTS, HIDDEN)),
    "bias": (torch.float32, (EXPERTS,)),
    "gate_up_fp4": (torch.uint8, (EXPERTS, GATE_UP_ROWS, HIDDEN // 2)),
    "gate_up_fp4_scales": (torch.uint8, (EXPERTS, GATE_UP_ROWS, HIDDEN // 16)),
    "down_fp4": (torch.uint8, (EXPERTS, HIDDEN, F_SLICE // 2)),
    "down_fp4_scales": (torch.uint8, (EXPERTS, HIDDEN, F_SLICE // 16)),
    "gate_up_global": (torch.float32, (EXPERTS,)),
    "down_global": (torch.float32, (EXPERTS,)),
    "down_input_global": (torch.float32, (EXPERTS,)),
    "sh_gate_up": (torch.uint8, (GATE_UP_ROWS, HIDDEN)),
    "sh_gate_up_scales": (torch.uint8, (GATE_UP_ROWS, HIDDEN_GROUPS)),
    "sh_down": (torch.uint8, (HIDDEN, F_SLICE)),
    "sh_down_scales": (torch.uint8, (HIDDEN, F_SLICE_GROUPS)),
}
# The union of both name sets, in order: a caller serving both kinds of layer passes each layer the names it has.
MOE_ALL_PLAN_TENSORS = tuple(dict.fromkeys((*MOE_PLAN_TENSORS, *MOE_NVFP4_PLAN_TENSORS)))
# The routed-expert tensors peculiar to each form: a layer carrying any of the NVFP4 ones has NVFP4 routed experts, and
# a layer may not carry routed-expert tensors of both forms.
_MOE_NVFP4_ONLY = tuple(n for n in MOE_NVFP4_PLAN_TENSORS if n not in MOE_PLAN_TENSORS)
_MOE_MXFP8_ONLY = tuple(n for n in MOE_PLAN_TENSORS if n not in MOE_NVFP4_PLAN_TENSORS)

# The attention-half tensors of a layer on every rank: the rank's 16 query heads, the replicated K head and the norms,
# and the index half (the rank's two index heads, the replicated index K head, their norms and the compression query).
IA_PLAN_TENSORS: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {
    "input_gamma": (torch.bfloat16, (HIDDEN,)),
    "q_gamma": (torch.bfloat16, (HEAD_DIM,)),
    "k_gamma": (torch.bfloat16, (HEAD_DIM,)),
    "wq": (torch.uint8, (HEADS * HEAD_DIM, HIDDEN)),
    "wq_scales": (torch.uint8, (HEADS * HEAD_DIM, HIDDEN_GROUPS)),
    "wk": (torch.uint8, (HEAD_DIM, HIDDEN)),
    "wk_scales": (torch.uint8, (HEAD_DIM, HIDDEN_GROUPS)),
    "wo": (torch.uint8, (HIDDEN, HEADS * VALUE_DIM)),
    "wo_scales": (torch.uint8, (HIDDEN, HEADS * VALUE_DIM // 32)),
    "idx_wq": (torch.uint8, (INDEX_HEADS_PER_RANK * INDEX_DIM, HIDDEN)),
    "idx_wq_scales": (torch.uint8, (INDEX_HEADS_PER_RANK * INDEX_DIM, HIDDEN_GROUPS)),
    "idx_wk": (torch.uint8, (INDEX_DIM, HIDDEN)),
    "idx_wk_scales": (torch.uint8, (INDEX_DIM, HIDDEN_GROUPS)),
    "idx_q_gamma": (torch.bfloat16, (INDEX_DIM,)),
    "idx_k_gamma": (torch.bfloat16, (INDEX_DIM,)),
    "idx_compress_query": (torch.bfloat16, (INDEX_DIM,)),
}
_IA_PLAN_ORDER = tuple(n for n in IA_PLAN_TENSORS if n != "input_gamma")


def local_blocks(cache_capacity: int) -> int:
    """16-token block slots of one rank's K / index caches for ``cache_capacity`` rows:
    ``ceil(ceil(cache_capacity / 16) / 8)``."""

    blocks = -(-int(cache_capacity) // BLOCK_TOKENS)
    return -(-blocks // WORLD_SIZE)


def _check_tensor(value, name: str, dtype: torch.dtype, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {value.dtype}")
    got = tuple(value.shape)
    if len(got) != len(shape) or any(w != -1 and g != w for g, w in zip(got, shape)):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {got}")
    if value.device != device:
        raise ValueError(f"{name} must live on {device}, got {value.device}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return value


def _resolve_device(device: torch.device | int | str) -> torch.device:
    resolved = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if resolved.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {resolved}")
    if resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


def _agree(error: str | None, what: str) -> None:
    """Collective on the default group: raise on every rank when any rank reports an error."""

    errors: list[str | None] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(errors, error)
    for r, e in enumerate(errors):
        if e is not None:
            raise RuntimeError(f"{what} failed on rank {r}: {e}")


class IaMoeStackOutputs(NamedTuple):
    """Outputs of one call: the last layer's MoE outputs and IA intermediates (the MoE inputs of that layer)."""

    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor
    attn_out: torch.Tensor




def heads_of_rank(rank: int) -> int:
    if not 0 <= rank < 8:
        raise ValueError("rank must be in [0, 8)")
    return 0 if rank == 0 else (19 if rank <= 2 else 18)


def head_base_of_rank(rank: int) -> int:
    return 0 if rank == 0 else sum(heads_of_rank(r) for r in range(1, rank))


def _gather_weight(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    output = torch.empty((8, *tensor.shape), device=tensor.device, dtype=tensor.dtype)
    dist.all_gather(list(output.unbind(0)), tensor.contiguous())
    if dim == 0:
        return output.flatten(0, 1)
    return output.permute(1, 0, 2).reshape(tensor.shape[0], -1).contiguous()


def _padded_slice(tensor, start, count, capacity, dim, fill):
    shape = list(tensor.shape)
    shape[dim] = capacity
    result = torch.full(shape, fill, dtype=tensor.dtype, device=tensor.device)
    result.narrow(dim, 0, count).copy_(tensor.narrow(dim, start, count))
    return result


def _repartition(kw, rank):
    full = {name: _gather_weight(kw[name], dim) for name, dim in [
        ("wq", 0), ("wq_scales", 0), ("wo", 1), ("wo_scales", 1),
        ("idx_wq", 0), ("idx_wq_scales", 0)]}
    main, tail = dict(kw), dict(kw)
    if rank:
        start = head_base_of_rank(rank)
        heads = heads_of_rank(rank)
        for dst, offset, count in [(main, start, 16), (tail, start + 16, heads - 16)]:
            for name, width, dim, fill in [("wq", 256, 0, 0), ("wq_scales", 256, 0, 127),
                                           ("wo", 192, 1, 0), ("wo_scales", 6, 1, 127)]:
                dst[name] = _padded_slice(full[name], offset * width, count * width, 16 * width, dim, fill)
    return main, tail, full["idx_wq"], full["idx_wq_scales"]

def _index_schedule(looks: Sequence[int], distance: int, overlap: bool = True):
    """Per-layer (index layer, work flags) on rank0; owner is the current layer.

    A next-layer carrier at distance>=2 is complete after the previous MoE.
    Distance1 remains serial because its carrier is produced in this layer.
    """
    prefetched = False
    schedule = []
    for i in range(len(looks)):
        advance = overlap and distance >= 2 and i + 1 < len(looks) and bool(looks[i + 1])
        calls = []
        if advance:
            if not prefetched:
                calls.append((i, 1))
            calls.append((i + 1, 3))
        else:
            calls.append((i, 2 if prefetched else 3))
        schedule.append(tuple(calls))
        prefetched = advance
    return tuple(schedule)


class IaMoeStackAttentionTp7Wrapper:
    """The sparse target layers ``first_layer .. first_layer + len(layers) - 1`` of one verify step per ``run()`` call
    on eight ranks.

    Layer ``i`` reads ``x`` / ``residual`` (the first layer) or the previous layer's ``hidden_states`` /
    ``residual_out``, writes its attention residual into the ring slot ``ring[(first_layer + i) % len(ring)]`` and, when
    its index lookahead is on, reads its index input from ``ring[(first_layer + i - lookahead_distance) % len(ring)]``
    (the attention residual of the layer ``lookahead_distance`` earlier; with ``lookahead_distance`` = 0 the ring has
    one slot and every layer reads its own ``x``). With ``lookahead_source="ffn"`` the ring carries each layer's MoE
    ``residual_out`` instead (the residual before the MoE norm, which the index of the layer ``lookahead_distance``
    later reads), each layer reads its residual from the previous layer's ring slot, and the attention residual stays
    internal. Every layer appends eight rows ``[past, past + 8)``: rank0 owns the full compressed
    index cache, and ranks1..7 each own a full attention cache. After the call the output tensors hold the last layer's values.

    ``plan()`` is collective on the default ``torch.distributed`` group of eight ranks and synchronizes the GPU; a
    failure on any rank is raised on every rank. ``run()`` issues the layers' work on the current stream without host
    synchronization or allocation and is CUDA-Graph capturable.
    """

    _extension_name = "ia_moe_q8_tp7"
    _replicated_attention = True
    _overlap_indexer = True

    def __init__(self) -> None:
        self._ext = None
        self._slab = None
        self._layers: list[tuple[dict, dict, int, dict | None, dict | None]] = []
        self._device: torch.device | None = None
        self._rank = -1
        self._cache_capacity = 0
        self._arena_pool = 0
        self._first_layer = 0
        self._index_schedule = ()
        self._lookahead_distance = 0
        self._lookahead_source = "attn"
        self._xres = None

    # ------------------------------------------------------------------ plan
    def plan(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        cache_capacity: int,
        layers: Sequence[dict],
        first_layer: int,
        lookahead_distance: int,
        lookahead_source: str = "attn",
        arena_pool: int | None = None,
    ) -> None:
        """Prepare every layer of this rank and map the cross-rank arenas (collective).

        Requires ``world_size`` = 8 (the default process group) and a device of at least ``MIN_SMS`` SMs: both
        kernels run a persistent grid of one co-resident CTA per SM.

        ``arena_pool`` is the number of arena slots (an IA arena and a MoE arena each) of the rank's slab; layer ``i``
        of a call uses slot ``i`` mod the pool (the default, 4, leaves a layer of margin before a slot is reused; the
        extension refuses pools below 3 for three or more layers). A pool of ``len(layers)`` gives every layer its own
        slot.

        ``layers[i]`` holds the plan arguments of layer ``first_layer + i``: the IA tensors (``IA_PLAN_TENSORS``: the
        attention and index halves of every rank), the MoE tensors of a sparse layer (``MOE_NVFP4_PLAN_TENSORS``) or of
        a dense-FFN layer in its MoE form (``MOE_PLAN_TENSORS``, 4 .. 384 MXFP8 experts), and ``idx_lookahead`` (0 or
        1); the routed-expert tensors present select the expert format (NVFP4 when any of ``gate_up_fp4`` ..
        ``down_global`` is given, MXFP8 otherwise; a layer carrying routed-expert tensors of both forms is rejected).
        ``layers[i]`` is read once, in layer order, so ``layers`` may be a lazy sequence that makes each layer's
        arguments on access.
        """

        if self._layers:
            raise RuntimeError("plan() was already called; call close() before re-planning")
        if not torch.distributed.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before plan()")
        if world_size != WORLD_SIZE or torch.distributed.get_world_size() != WORLD_SIZE:
            raise ValueError(f"this module runs on {WORLD_SIZE} ranks: world_size is {world_size} and the default "
                             f"process group has {torch.distributed.get_world_size()} ranks")
        if rank != torch.distributed.get_rank() or not 0 <= rank < WORLD_SIZE:
            raise ValueError(f"rank must equal torch.distributed.get_rank() and lie in [0, {WORLD_SIZE})")
        if int(cache_capacity) < TOKENS:
            raise ValueError(f"cache_capacity must be at least {TOKENS}, got {cache_capacity}")
        if not layers:
            raise ValueError("layers must hold at least one layer")
        if type(first_layer) is not int or first_layer < 0:
            raise ValueError("first_layer must be a non-negative int")
        if type(lookahead_distance) is not int or lookahead_distance < 0:
            raise ValueError("lookahead_distance must be a non-negative int")
        if lookahead_source not in ("attn", "ffn"):
            raise ValueError("lookahead_source must be 'attn' (pre_attn_norm) or 'ffn' (pre_ffn_norm)")
        if arena_pool is not None and (type(arena_pool) is not int or arena_pool < 1):
            raise ValueError("arena_pool must be a positive int")
        dev = _resolve_device(device)
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _agree(None if sms >= MIN_SMS else f"{dev} has {sms} SMs; the kernels need at least {MIN_SMS}", "plan()")

        from inference.high_tps.msa_v2._build import load_extension

        ext = load_extension(self._extension_name, dev)
        if int(ext.TOKENS) != TOKENS or int(ext.WORLD_SIZE) != WORLD_SIZE:
            raise RuntimeError("the extension's token count or world size differs from this module's constants")
        if bool(ext.ATTENTION_REPLICATED_CACHE) != self._replicated_attention:
            raise RuntimeError("the extension's attention cache placement differs from this wrapper")
        pool = int(ext.ARENA_POOL) if arena_pool is None else arena_pool
        with torch.cuda.device(dev):
            slab = ext.slab_create(rank, world_size, dev.index, len(layers), pool)
        # Each rank plans its layers alone (no collective); the ranks then agree on the outcome, so a failure on one
        # rank releases every rank's slab together.
        planned = []
        error: Exception | None = None
        try:
            for i, kw in enumerate(layers):
                layer = first_layer + i
                validation_error = None
                try:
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
                        raise ValueError(f"layer {layer}: MXFP8 expert tensors {mx_given} and NVFP4 expert tensors "
                                         f"{fp4_given} are mutually exclusive")
                    nvfp4 = bool(fp4_given)
                    moe_tensors = MOE_NVFP4_PLAN_TENSORS if nvfp4 else MOE_PLAN_TENSORS
                    form = "NVFP4" if nvfp4 else "MXFP8"
                    for name, (dtype, shape) in moe_tensors.items():
                        if kw.get(name) is None:
                            raise ValueError(f"layer {layer}: {name} is required for a layer with {form} routed experts")
                        _check_tensor(kw[name], f"layer {layer}: {name}", dtype, shape, dev)
                    if not nvfp4:
                        experts = {n: int(kw[n].shape[0]) for n in ("gate_up", "gate_up_scales", "down", "down_scales")}
                        if len(set(experts.values())) != 1 or not TOP_EXPERTS <= kw["gate_up"].shape[0] <= EXPERTS:
                            raise ValueError(f"layer {layer}: the MXFP8 expert tensors must carry one expert count in "
                                             f"[{TOP_EXPERTS}, {EXPERTS}], got {experts}")
                except Exception as exc:
                    validation_error = str(exc)
                _agree(validation_error, f"layer {layer} input validation")
                packing_error = None
                try:
                    with torch.cuda.device(dev):
                        main, tail, index_wq, index_scales = _repartition(kw, rank)
                        ia_state = ext.plan_layer(slab, i, rank, world_size, dev.index, int(cache_capacity),
                            main["input_gamma"], *(main[n] for n in _IA_PLAN_ORDER), look, 0, 16 if rank else 0)
                        planned.append((ia_state, None, look, None, None))
                        tail_state = None
                        index_state = None
                        if rank:
                            tail_state = ext.plan_layer(slab, i, rank, world_size, dev.index, int(cache_capacity),
                                tail["input_gamma"], *(tail[n] for n in _IA_PLAN_ORDER), look, 1, heads_of_rank(rank) - 16)
                        else:
                            index_state = ext.plan_indexer(slab, i, int(cache_capacity), kw["input_gamma"],
                                index_wq, index_scales, kw["idx_wk"], kw["idx_wk_scales"], kw["idx_q_gamma"],
                                kw["idx_k_gamma"], kw["idx_compress_query"], look)
                        planned[-1] = (ia_state, None, look, tail_state, index_state)
                        plan_moe = ext.plan_moe_nvfp4 if nvfp4 else ext.plan_moe
                        moe_state = plan_moe(slab, i, rank, world_size, dev.index, *(kw[n] for n in moe_tensors))
                    planned[-1] = (ia_state, moe_state, look, tail_state, index_state)
                    del main, tail, index_wq, index_scales
                except Exception as exc:
                    packing_error = str(exc)
                _agree(packing_error, f"layer {layer} weight planning")
                del kw  # a lazy ``layers`` then holds one layer's plan arguments at a time
        except Exception as exc:  # noqa: BLE001 - re-raised below after the ranks agree
            error = exc
        try:
            _agree(None if error is None else f"{type(error).__name__}: {error}", "plan()")
        except RuntimeError as agreed:
            for ia_state, moe_state, _, tail_state, index_state in planned:
                ext.close_ia(ia_state)
                if tail_state is not None:
                    ext.close_ia(tail_state)
                if moe_state is not None:
                    ext.close_moe(moe_state)
            ext.slab_close(slab)
            if error is not None:
                raise error
            raise agreed
        self._ext = ext
        self._slab = slab
        self._layers = planned
        self._device = dev
        self._rank = rank
        self._cache_capacity = int(cache_capacity)
        self._arena_pool = int(slab["pool"])
        self._first_layer = first_layer
        self._lookahead_distance = lookahead_distance
        self._lookahead_source = lookahead_source
        self._index_schedule = _index_schedule([entry[2] for entry in planned], lookahead_distance,
                                              self._overlap_indexer)
        # lookahead source ffn: the attention residual X_l of the eight rows goes to one of two scratch slots (layer parity)
        self._xres = tuple(torch.empty((TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev) for _ in range(2))
        self._empty_u8 = torch.empty(0, dtype=torch.uint8, device=dev)
        self._empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=dev)
        logger.debug("planned inference.high_tps.msa_v2.%s rank %d: layers %d..%d, cache_capacity=%d",
                     self._extension_name, rank, first_layer, first_layer + len(planned) - 1, self._cache_capacity)

    # ------------------------------------------------------------------- run
    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        *,
        past: torch.Tensor,
        past_max: int,
        positions: torch.Tensor,
        rope: torch.Tensor,
        ring: Sequence[torch.Tensor],
        caches: Sequence[dict],
        idx_force_begin: int,
        idx_force_end: int,
        hidden_states: torch.Tensor,
        residual_out: torch.Tensor,
        output: torch.Tensor,
        route_ids: torch.Tensor,
        attn_out: torch.Tensor,
        aux: Sequence[torch.Tensor] = (),
        aux_layers: Sequence[int] = (),
    ) -> IaMoeStackOutputs:
        """Run the planned layers on this rank for the eight rows at positions ``past .. past + 7``.

        ``past`` is an int32 ``[1]`` CUDA word holding the committed rows (written by the host or the step control
        kernel between replays: the kernels read it, so a captured call serves every later step); ``past_max`` bounds
        it (``past_max + 8 <= cache_capacity``). ``positions`` (int64 ``[8]``) are the rows' positions and ``rope``
        (FP32 ``[rows, 64]``) the rotary table, with at least ``past_max + 8`` rows.

        ``aux[k]`` (BF16 [8, 7168], lookahead source ffn only) receives the residual stream after layer ``aux_layers[k]`` (the
        DSpark capture rows): the attention residual X_(l+1) of the next layer, or a copy of the last layer's MoE ``output``.

        ``ring`` holds ``lookahead_distance + 1`` BF16 ``[8, 7168]`` residual slots (read and written in place);
        ``caches[i]`` the in-place caches of layer ``first_layer + i`` on this rank, with ``L = local_blocks(cache_capacity)``
        block slots: ``cache`` (uint8 [16 L, 1, 256]: 16 K rows per block slot), ``idx_cache`` (uint8 [L, 4, 64]),
        ``idx_cache_scales`` (uint8 [L, 4, 8]) and ``idx_tail`` (bf16 [32, 128]: the raw-key ring, the same on every
        rank). ``hidden_states`` / ``residual_out`` may alias ``x`` / ``residual`` (the step's hand-over buffers).
        """

        if not self._layers or self._ext is None or self._device is None:
            raise RuntimeError("run() requires a planned wrapper; call plan() first")
        dev = self._device
        _check_tensor(past, "past", torch.int32, (1,), dev)
        if type(past_max) is not int or past_max < 0 or past_max + TOKENS > self._cache_capacity:
            raise ValueError(f"past_max must be an int with 0 <= past_max and past_max + {TOKENS} <= cache_capacity "
                             f"({self._cache_capacity}), got {past_max}")
        idx_force_begin, idx_force_end = int(idx_force_begin), int(idx_force_end)
        if idx_force_begin < 0 or idx_force_end < 1 or idx_force_begin + idx_force_end > TOP_K_BLOCKS:
            raise ValueError(f"idx_force_begin >= 0 and idx_force_end >= 1 with idx_force_begin + idx_force_end <= {TOP_K_BLOCKS}")
        act = (TOKENS, HIDDEN)
        for name, t in (("x", x), ("residual", residual), ("hidden_states", hidden_states), ("residual_out", residual_out),
                        ("output", output), ("attn_out", attn_out)):
            _check_tensor(t, name, torch.bfloat16, act, dev)
        _check_tensor(route_ids, "route_ids", torch.int32, (TOKENS, TOP_EXPERTS), dev)
        _check_tensor(positions, "positions", torch.int64, (TOKENS,), dev)
        _check_tensor(rope, "rope", torch.float32, (-1, ROPE_DIM), dev)
        if rope.shape[0] < past_max + TOKENS:
            raise ValueError(f"rope must hold past_max + {TOKENS} = {past_max + TOKENS} rows, got {rope.shape[0]}")
        slots = self._lookahead_distance + 1
        if len(ring) != slots:
            raise ValueError(f"ring must hold lookahead_distance + 1 = {slots} slots, got {len(ring)}")
        for s, t in enumerate(ring):
            _check_tensor(t, f"ring[{s}]", torch.bfloat16, act, dev)
        if len(caches) != len(self._layers):
            raise ValueError(f"caches must hold one entry per planned layer ({len(self._layers)}), got {len(caches)}")
        L = local_blocks(self._cache_capacity)
        attention_rows = L * BLOCK_TOKENS * (WORLD_SIZE if self._replicated_attention else 1)
        for i, c in enumerate(caches):
            if self._rank == 0:
                if c.get("cache") is not None:
                    raise ValueError("rank0 must not hold main-model attention cache")
                full_blocks = -(-self._cache_capacity // BLOCK_TOKENS)
                _check_tensor(c.get("idx_cache"), f"caches[{i}].idx_cache", torch.uint8, (full_blocks, 4, 64), dev)
                _check_tensor(c.get("idx_cache_scales"), f"caches[{i}].idx_cache_scales", torch.uint8, (full_blocks, 4, 8), dev)
                _check_tensor(c.get("idx_tail"), f"caches[{i}].idx_tail", torch.bfloat16, (32, 128), dev)
            else:
                _check_tensor(c.get("cache"), f"caches[{i}].cache", torch.uint8, (attention_rows, 1, HEAD_DIM), dev)
                if any(c.get(key) is not None for key in ("idx_cache", "idx_cache_scales", "idx_tail")):
                    raise ValueError("attention ranks must not hold index cache")
        last = len(self._layers) - 1
        # Lookahead source ffn (pre_ffn_norm, M4): the carrier of layer l is Y_(l-D) = the MoE residual_out of layer l - D,
        # so every MoE writes Y_l into ring[l % slots] (the call's last MoE: residual_out) and the attention residual X_l goes to
        # a scratch slot.
        ffn = self._lookahead_source == "ffn" and self._lookahead_distance > 0
        if (aux or aux_layers) and (not ffn or len(aux) != len(aux_layers)):
            raise ValueError("aux / aux_layers: one buffer per layer, lookahead source ffn only")
        aux_of = dict(zip(aux_layers, aux))
        for t in aux:
            _check_tensor(t, "aux", torch.bfloat16, act, dev)
        ia_args, tail_args, moe_args = [], [], []
        for i, ((ia_state, moe_state, look, tail_state, index_state), c) in enumerate(zip(self._layers, caches)):
            layer = self._first_layer + i
            x_in = x if i == 0 else hidden_states
            if ffn:
                r_in = residual if i == 0 else ring[(layer - 1) % slots]
                res = aux_of.get(layer - 1, self._xres[layer % 2]) if i > 0 else self._xres[layer % 2]
                y_out = ring[layer % slots] if i < last else residual_out
                out = output
            else:
                r_in = residual if i == 0 else residual_out
                res, y_out, out = ring[layer % slots], residual_out, output
            x_idx = ring[(layer - self._lookahead_distance) % slots] if look else x_in
            def arguments(state):
                return self._ext.ia_args(state, past, past_max, x_in, r_in, positions, rope,
                    c["cache"] if c.get("cache") is not None else self._empty_u8,
                    c["idx_cache"] if c.get("idx_cache") is not None else self._empty_u8,
                    c["idx_cache_scales"] if c.get("idx_cache_scales") is not None else self._empty_u8,
                    c["idx_tail"] if c.get("idx_tail") is not None else self._empty_bf16,
                    idx_force_begin, idx_force_end, attn_out, res, x_idx)
            ia_args.append(arguments(ia_state))
            tail_args.append(arguments(tail_state) if tail_state is not None else None)
            moe_args.append(self._ext.moe_args(moe_state, attn_out, res, hidden_states, y_out, out, route_ids))
        dev = dev.index
        # The last layer's capture row = its MoE output: that MoE kernel (no chained successor, every rank runs its
        # TAIL) stores each output row slice into the capture buffer as well, so no copy follows the call's last kernel.
        aux_last = aux_of.get(self._first_layer + last)
        # The consumers read the previous MoE's published packets directly.
        # Only the final MoE materializes the public hidden/output tensors.
        # Rank0 retains lookahead indexing and attention-result OWNER work.
        ext = self._ext
        for i in range(last + 1):
            previous = moe_args[i - 1] if i else None
            if self._rank == 0:
                for call, (index_layer, work) in enumerate(self._index_schedule[i]):
                    ext.launch_indexer(self._layers[index_layer][4], ia_args[index_layer], ia_args[i],
                                       work, previous, i > 0 and call == 0)
            else:
                flags = ext.FLAG_HAS_REST | (ext.FLAG_CHAINED if i else 0)
                # With distance zero the attention residual ring has one slot,
                # also read by the preceding MoE. Finish that grid before
                # overwriting the slot. Packet transport remains in use.
                if i > 0 and self._lookahead_distance == 0:
                    flags |= ext.FLAG_ENTRY_WAIT
                ext.launch_ia(ia_args[i], tail_args[i], flags, i > 0, dev, previous)
            ext.launch_moe(moe_args[i], ia_args[i], i < last, dev, aux_last if i == last else None)
        return IaMoeStackOutputs(hidden_states, residual_out, output, route_ids, attn_out)

    # ----------------------------------------------------------------- close
    def close(self) -> None:
        """Unmap every layer's cross-rank arenas (collective, idempotent)."""

        if self._ext is None:
            return
        for ia_state, moe_state, _, tail_state, index_state in self._layers:
            self._ext.close_ia(ia_state)
            if tail_state is not None:
                self._ext.close_ia(tail_state)
            self._ext.close_moe(moe_state)
        self._layers = []
        if self._slab is not None:
            self._ext.slab_close(self._slab)
            self._slab = None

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
    def cache_capacity(self) -> int:
        return self._cache_capacity

    @property
    def arena_pool(self) -> int:
        """Arena slots of the rank's slab; layer ``i`` of a call uses slot ``i`` mod this."""

        return self._arena_pool


__all__ = ["IA_PLAN_TENSORS", "MIN_SMS", "MOE_ALL_PLAN_TENSORS", "MOE_NVFP4_PLAN_TENSORS", "MOE_PLAN_TENSORS", "TOKENS",
           "WORLD_SIZE", "IaMoeStackAttentionTp7Wrapper", "IaMoeStackOutputs", "local_blocks"]
