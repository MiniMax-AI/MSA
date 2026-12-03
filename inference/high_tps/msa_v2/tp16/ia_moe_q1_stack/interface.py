"""The consecutive sparse target layers of the single-token TP16 decode step as one module call: for every layer the
indexer (logical rank 0) or attention (logical ranks 1..15) half of ``indexer_attention_q1`` followed by the layer's MoE
half, layer after layer, with the index-lookahead residual ring carried between the layers. A layer's MoE half has
NVFP4 routed experts (``MOE_NVFP4_PLAN_TENSORS``: layers 4..67 of the served model) or is the MXFP8 MoE of
``moe_mxfp8_q1`` (``MOE_PLAN_TENSORS``: layers 0..3, whose dense FFN runs as MXFP8 experts); the tensors passed to
``plan()`` select the form per layer. The kernels of all layers form one programmatic dependent launch chain per
call."""

from __future__ import annotations

import logging
from typing import NamedTuple, Sequence

import torch

logger = logging.getLogger(__name__)

# Fixed geometry of the layer; the extension validates the same numbers.
WORLD_SIZE = 16
TOKENS = 1
HIDDEN = 7168
HIDDEN_GROUPS = HIDDEN // 32
HEAD_DIM = 256
VALUE_DIM = 192
ROPE_DIM = 64
TOP_K_BLOCKS = 128
INDEX_HEADS = 16
INDEX_DIM = 128
INDEX_CACHE_BYTES = INDEX_DIM // 2
INDEX_CACHE_SCALE_BYTES = INDEX_DIM // 16
EXPERTS = 384
TOP_EXPERTS = 4
F_SLICE = 5120 // WORLD_SIZE
F_SLICE_GROUPS = F_SLICE // 32
GATE_UP_ROWS = 2 * F_SLICE
# LaunchFlag bits of ia_m3_abi.h / moe_m3_abi.h: launched as a programmatic dependent (dependency wait at entry) /
# the next kernel of the call is a programmatic dependent (released at entry).
PDL_WAIT = 1
PDL_TRIGGER = 2
# MoE LaunchFlag bit (moe_m3_abi.h): no TAIL, the next attention kernel reads the all-gather records itself.
MOE_NO_TAIL = 4
# MoE LaunchFlag bit: its NORM / router CTAs take attn_out from the layer's IA receive records and the attention
# residual after its writer's release arrival (run_moe in_state = this layer's IA state), not after the IA grid's
# completion.
MOE_IN_READY = 8
# Rank-0 kernel roles (IaFlag of ia_m3_abi.h): no index part / no rest NORM / the rest layer's output exchange at the
# end; attention ranks: the layer's ids were published during the previous layer.
IA_NO_IDX = 1
IA_NO_REST = 2
IA_EXCH_REST = 4
IA_IDS_EARLY = 8
# Rank 0: the kernel computing the next layer's lookahead index writes its ids locally only; the MoE that follows pushes
# them to the attention ranks (run_moe ids_state), so the indexer grid does not end with remote stores.
IA_IDS_DEFERRED = 16
# Rank 0, lookahead source ffn: the pipelined index input x_idx is Y_(l-1), written by the predecessor MoE that may still
# run; the kernel stages it after that MoE's NORM stamp (x_rec_moe = the predecessor MoE state).
IA_IDX_AFTER_Y = 32

# MoE tensors of a layer with MXFP8 experts (those of ``moe_mxfp8_q1.plan()``): the MoE form of the dense-FFN layers.
MOE_PLAN_TENSORS: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {
    "norm_weight": (torch.bfloat16, (HIDDEN,)),
    "router": (torch.bfloat16, (EXPERTS, HIDDEN)),
    "bias": (torch.float32, (EXPERTS,)),
    "gate_up": (torch.uint8, (EXPERTS, GATE_UP_ROWS, HIDDEN)),
    "gate_up_scales": (torch.uint8, (EXPERTS, GATE_UP_ROWS, HIDDEN_GROUPS)),
    "down": (torch.uint8, (EXPERTS, HIDDEN, F_SLICE)),
    "down_scales": (torch.uint8, (EXPERTS, HIDDEN, F_SLICE_GROUPS)),
    "sh_gate_up": (torch.uint8, (GATE_UP_ROWS, HIDDEN)),
    "sh_gate_up_scales": (torch.uint8, (GATE_UP_ROWS, HIDDEN_GROUPS)),
    "sh_down": (torch.uint8, (HIDDEN, F_SLICE)),
    "sh_down_scales": (torch.uint8, (HIDDEN, F_SLICE_GROUPS)),
}
# MoE tensors of a sparse layer with NVFP4 routed experts (the checkpoint's format): ``gate_up_fp4`` / ``down_fp4`` hold
# two E2M1 codes per byte (low nibble = even index), ``gate_up_fp4_scales`` / ``down_fp4_scales`` one E4M3 block scale
# per 16 values, ``gate_up_global`` / ``down_global`` the per-expert FP32 encode scales of the gate / up projection and
# of the down projection, and ``down_input_global`` the per-expert FC2 activation encode scale.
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
# The routed-expert tensors that belong to one form only: those present in a layer's arguments select its form.
_MOE_NVFP4_ONLY = tuple(n for n in MOE_NVFP4_PLAN_TENSORS if n not in MOE_PLAN_TENSORS)
_MOE_MXFP8_ONLY = tuple(n for n in MOE_PLAN_TENSORS if n not in MOE_NVFP4_PLAN_TENSORS)
_IA_ATTENTION = ("q_gamma", "k_gamma", "wq", "wq_scales", "wk", "wk_scales", "wo", "wo_scales")
_IA_INDEXER = ("idx_wq", "idx_wq_scales", "idx_wk", "idx_wk_scales", "idx_q_gamma", "idx_k_gamma", "idx_compress_query")


def heads_of_rank(rank: int) -> int:
    """Attention heads served by an attention rank (16 index heads on rank 0); ``rank`` is a logical rank."""

    if rank == 0:
        return INDEX_HEADS
    return 9 if 1 <= rank <= 8 else 8


def _check_tensor(value: torch.Tensor, name: str, dtype: torch.dtype, shape: tuple[int, ...],
                  device: torch.device) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {value.dtype}")
    if tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(value.shape)}")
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


class IaMoeStackOutputs(NamedTuple):
    """Outputs of one call: the last layer's MoE outputs and its attention output (the MoE input of that layer)."""

    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor
    attn_out: torch.Tensor


class IaMoeStackDecodeQ1Tp16Wrapper:
    """The sparse target layers ``first_layer .. first_layer + len(layers) - 1`` of one single-token decode step per
    ``run()`` call.

    Layer ``i`` reads ``x`` / ``residual`` (the first layer) or the previous layer's ``hidden_states`` /
    ``residual_out``, writes its attention residual into the ring slot ``ring[(first_layer + i) % len(ring)]`` and,
    when its index lookahead is on, reads its index input from
    ``ring[(first_layer + i - lookahead_distance) % len(ring)]`` (the attention residual of the layer
    ``lookahead_distance`` earlier; with ``lookahead_distance`` = 0 the ring has one slot and every layer reads its own
    ``x``). With ``lookahead_source="ffn"`` (the index input is the residual in front of the FFN norm) the ring carries
    the MoE ``residual_out`` instead: layer ``i`` > 0 reads its residual from
    ``ring[(first_layer + i - 1) % len(ring)]``, its MoE writes its ``residual_out`` into
    ``ring[(first_layer + i) % len(ring)]`` (the last layer into ``residual_out``) and the attention residual goes to a
    private scratch row. Every layer appends row ``past`` to its own caches. After the call the output tensors hold
    the last layer's values.

    For the layers planned with MXFP8 MoE tensors (``MOE_PLAN_TENSORS``) the call computes exactly what calling
    ``indexer_attention_q1`` followed by ``moe_mxfp8_q1`` layer by layer computes. A layer with NVFP4 routed experts
    (``MOE_NVFP4_PLAN_TENSORS``) runs the same attention half, norm, router and MXFP8 shared expert. Each routed expert
    quantizes its Down input with its positive, finite ``down_input_global`` scale (legacy 1.0 entries map to 16.0).

    ``plan()`` is collective on the default ``torch.distributed`` group and synchronizes the GPU; ``run()`` issues the
    layers' work on the current stream without host synchronization or allocation and is CUDA-Graph capturable.
    """

    def __init__(self) -> None:
        self._ext = None
        self._layers: list[tuple[dict, dict, int]] = []
        self._device: torch.device | None = None
        self._role = -1
        self._cache_capacity = 0
        self._first_layer = 0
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
        index_rank: int = 0,
    ) -> None:
        """Prepare every layer of this rank and map the cross-rank arenas (collective).

        ``rank`` is this process's rank in the default group; its logical rank is ``(rank - index_rank) % 16``, so the
        process ``index_rank`` serves the indexer (logical rank 0) and logical ranks 1..15 serve the attention heads
        (``heads_of_rank``). Every per-rank tensor of ``layers`` is that of the logical rank: the indexer or attention
        tensors, the attention head slice and the MoE slice ``[320 l, 320 l + 320)`` of logical rank ``l``.

        ``layers[i]`` holds the plan arguments of layer ``first_layer + i``: ``input_gamma``, the IA tensors of
        ``indexer_attention_q1`` (indexer tensors on logical rank 0, attention tensors on logical ranks 1..15), the MoE
        tensors of a sparse layer (``MOE_NVFP4_PLAN_TENSORS``) or of a dense-FFN layer in its MoE form
        (``MOE_PLAN_TENSORS``, the tensors of ``moe_mxfp8_q1``), and ``idx_lookahead`` (0 or 1); the routed-expert
        tensors present select the expert format (``gate_up_fp4`` and the other NVFP4 names: NVFP4; ``gate_up`` and the
        other MXFP8 names: MXFP8; a layer carrying routed-expert tensors of both forms is rejected). ``layers[i]`` is
        read once, in layer order, so ``layers`` may be a lazy sequence that makes each layer's arguments on access.
        """

        if self._layers:
            raise RuntimeError("plan() was already called; call close() before re-planning")
        if not torch.distributed.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before plan()")
        if world_size != WORLD_SIZE or torch.distributed.get_world_size() != WORLD_SIZE:
            raise ValueError(f"world_size must be {WORLD_SIZE} and match the default process group")
        if rank != torch.distributed.get_rank() or not 0 <= rank < WORLD_SIZE:
            raise ValueError("rank must equal torch.distributed.get_rank() and lie in [0, 16)")
        if type(index_rank) is not int or not 0 <= index_rank < WORLD_SIZE:
            raise ValueError(f"index_rank must be an int in [0, {WORLD_SIZE})")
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
        dev = _resolve_device(device)
        role = (rank - index_rank) % WORLD_SIZE
        heads = heads_of_rank(role)
        own_names, other_names = (_IA_INDEXER, _IA_ATTENTION) if role == 0 else (_IA_ATTENTION, _IA_INDEXER)

        from inference.high_tps.msa_v2._build import load_extension

        ext = load_extension("ia_moe_q1_stack", dev)
        planned = []
        try:
            for i, kw in enumerate(layers):
                layer = first_layer + i
                look = kw.get("idx_lookahead", 0)
                if type(look) is not int or look not in (0, 1):
                    raise ValueError(f"layer {layer}: idx_lookahead must be 0 or 1")
                if look and lookahead_distance == 0:
                    raise ValueError(f"layer {layer}: idx_lookahead = 1 needs lookahead_distance > 0")
                if look and layer - lookahead_distance < 0:
                    raise ValueError(f"layer {layer}: the lookahead source layer would be negative")
                for name in other_names:
                    if kw.get(name) is not None:
                        raise ValueError(f"layer {layer}: {name} must be None on logical rank {role}")
                for name in own_names:
                    if kw.get(name) is None:
                        raise ValueError(f"layer {layer}: {name} is required on logical rank {role}")
                _check_tensor(kw.get("input_gamma"), "input_gamma", torch.bfloat16, (HIDDEN,), dev)
                if role == 0:
                    _check_tensor(kw["idx_wq"], "idx_wq", torch.uint8, (INDEX_HEADS * INDEX_DIM, HIDDEN), dev)
                    _check_tensor(kw["idx_wq_scales"], "idx_wq_scales", torch.uint8, (INDEX_HEADS * INDEX_DIM, HIDDEN_GROUPS), dev)
                    _check_tensor(kw["idx_wk"], "idx_wk", torch.uint8, (INDEX_DIM, HIDDEN), dev)
                    _check_tensor(kw["idx_wk_scales"], "idx_wk_scales", torch.uint8, (INDEX_DIM, HIDDEN_GROUPS), dev)
                    for name in ("idx_q_gamma", "idx_k_gamma", "idx_compress_query"):
                        _check_tensor(kw[name], name, torch.bfloat16, (INDEX_DIM,), dev)
                else:
                    _check_tensor(kw["q_gamma"], "q_gamma", torch.bfloat16, (HEAD_DIM,), dev)
                    _check_tensor(kw["k_gamma"], "k_gamma", torch.bfloat16, (HEAD_DIM,), dev)
                    _check_tensor(kw["wq"], "wq", torch.uint8, (heads * HEAD_DIM, HIDDEN), dev)
                    _check_tensor(kw["wq_scales"], "wq_scales", torch.uint8, (heads * HEAD_DIM, HIDDEN_GROUPS), dev)
                    _check_tensor(kw["wk"], "wk", torch.uint8, (HEAD_DIM, HIDDEN), dev)
                    _check_tensor(kw["wk_scales"], "wk_scales", torch.uint8, (HEAD_DIM, HIDDEN_GROUPS), dev)
                    _check_tensor(kw["wo"], "wo", torch.uint8, (HIDDEN, heads * VALUE_DIM), dev)
                    _check_tensor(kw["wo_scales"], "wo_scales", torch.uint8, (HIDDEN, heads * VALUE_DIM // 32), dev)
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
                with torch.cuda.device(dev):
                    if role == 0:
                        ia_state = ext.plan_indexer(role, world_size, index_rank, dev.index, int(cache_capacity),
                                                    kw["input_gamma"], *(kw[n] for n in _IA_INDEXER), look)
                    else:
                        ia_state = ext.plan_attention(role, world_size, index_rank, dev.index, int(cache_capacity),
                                                      kw["input_gamma"], *(kw[n] for n in _IA_ATTENTION))
                    plan_moe = ext.plan_moe_nvfp4 if nvfp4 else ext.plan_moe
                    moe_state = plan_moe(role, world_size, index_rank, dev.index, *(kw[n] for n in moe_tensors))
                planned.append((ia_state, moe_state, look))
                del kw  # a lazy ``layers`` then holds one layer's plan arguments at a time
        except Exception:
            for ia_state, moe_state, _ in planned:
                ext.close_ia(ia_state)
                ext.close_moe(moe_state)
            raise
        self._ext = ext
        self._layers = planned
        self._device = dev
        self._role = role
        self._cache_capacity = int(cache_capacity)
        self._first_layer = first_layer
        self._lookahead_distance = lookahead_distance
        self._lookahead_source = lookahead_source
        # lookahead source ffn: the attention residual X_l goes to one of two scratch rows (layer parity), the ring carries Y_l
        self._xres = tuple(torch.empty((TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev) for _ in range(2))
        logger.debug("planned inference.high_tps.msa_v2.tp16.ia_moe_q1_stack rank %d (logical %d): layers %d..%d, "
                     "cache_capacity=%d", rank, role, first_layer, first_layer + len(planned) - 1, self._cache_capacity)

    # ------------------------------------------------------------------- run
    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        *,
        past: int | torch.Tensor,
        past_max: int | None = None,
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
    ) -> IaMoeStackOutputs:
        """Run the planned layers (one token) on this rank.

        ``ring`` holds ``lookahead_distance + 1`` BF16 ``[1, 7168]`` residual slots (read and written in place);
        ``caches[i]`` the in-place caches of layer ``first_layer + i``: ``cache`` on logical ranks 1..15,
        ``idx_cache`` / ``idx_cache_scales`` / ``idx_tail`` on logical rank 0. ``hidden_states`` / ``residual_out`` may
        alias ``x`` / ``residual``. ``past`` is a Python int or an int32 ``[1]`` CUDA tensor (then ``past_max`` is
        required).
        """

        if not self._layers or self._ext is None or self._device is None:
            raise RuntimeError("run() requires a planned wrapper; call plan() first")
        dev = self._device
        if isinstance(past, torch.Tensor):
            if past_max is None:
                raise ValueError("past_max is required when past is a device tensor")
            _check_tensor(past, "past", torch.int32, (1,), dev)
            past_bound = int(past_max)
        else:
            if past_max is not None:
                raise ValueError("past_max applies only to the device-tensor form of past")
            past = past_bound = int(past)
        if past_bound < 0 or past_bound + TOKENS > self._cache_capacity:
            raise ValueError(f"past (past_max in the tensor form) must satisfy 0 <= past and past + {TOKENS} <= "
                             f"cache_capacity ({self._cache_capacity}), got {past_bound}")
        idx_force_begin, idx_force_end = int(idx_force_begin), int(idx_force_end)
        if idx_force_begin < 0 or idx_force_end < 1 or idx_force_begin + idx_force_end > TOP_K_BLOCKS:
            raise ValueError(f"idx_force_begin >= 0 and idx_force_end >= 1 with idx_force_begin + idx_force_end <= {TOP_K_BLOCKS}")
        act = (TOKENS, HIDDEN)
        for name, t in (("x", x), ("residual", residual), ("hidden_states", hidden_states), ("residual_out", residual_out),
                        ("output", output), ("attn_out", attn_out)):
            _check_tensor(t, name, torch.bfloat16, act, dev)
        _check_tensor(route_ids, "route_ids", torch.int32, (TOKENS, TOP_EXPERTS), dev)
        _check_tensor(positions, "positions", torch.int64, (TOKENS,), dev)
        if not isinstance(rope, torch.Tensor) or rope.dtype != torch.float32 or rope.dim() != 2 or rope.shape[1] != ROPE_DIM:
            raise ValueError(f"rope must be an FP32 [rows, {ROPE_DIM}] tensor")
        if rope.device != dev or not rope.is_contiguous():
            raise ValueError(f"rope must be contiguous on {dev}")
        slots = self._lookahead_distance + 1
        if len(ring) != slots:
            raise ValueError(f"ring must hold lookahead_distance + 1 = {slots} slots, got {len(ring)}")
        for s, t in enumerate(ring):
            _check_tensor(t, f"ring[{s}]", torch.bfloat16, act, dev)
        if len(caches) != len(self._layers):
            raise ValueError(f"caches must hold one entry per planned layer ({len(self._layers)}), got {len(caches)}")
        cap = self._cache_capacity
        nbc = (cap + 15) // 16
        for i, c in enumerate(caches):
            if self._role == 0:
                _check_tensor(c.get("idx_cache"), f"caches[{i}].idx_cache", torch.uint8, (nbc, 4, INDEX_CACHE_BYTES), dev)
                _check_tensor(c.get("idx_cache_scales"), f"caches[{i}].idx_cache_scales", torch.uint8,
                              (nbc, 4, INDEX_CACHE_SCALE_BYTES), dev)
                _check_tensor(c.get("idx_tail"), f"caches[{i}].idx_tail", torch.bfloat16, (32, INDEX_DIM), dev)
            else:
                _check_tensor(c.get("cache"), f"caches[{i}].cache", torch.uint8, (cap, 1, HEAD_DIM), dev)
        n = len(self._layers)
        dist = self._lookahead_distance
        # Pipelined rank-0 indexer (D >= 2): rank 0's kernel of layer l computes the index of lookahead layer l + 1.
        # ffn: every MoE writes Y_l into ring[l % slots] (the last MoE: residual_out), X_l goes to a scratch row; the
        # pipelined index input Y_(l-1) is staged after the predecessor MoE's NORM stamp (IA_IDX_AFTER_Y).
        ffn = self._lookahead_source == "ffn" and dist > 0
        pipe = self._role == 0 and dist >= 2

        def ia(state, cache, x_r, r_r, res_r, x_i, flags, rest_state=None, ia_flags=0, pf_state=None, x_rec_moe=None,
               pf2_state=None):
            self._ext.run_ia(state, past, past_max, x_r, r_r, positions, rope, cache.get("cache"), cache.get("idx_cache"),
                             cache.get("idx_cache_scales"), idx_force_begin, idx_force_end, attn_out, res_r,
                             cache.get("idx_tail"), x_i, flags, rest_state, ia_flags, pf_state, x_rec_moe, pf2_state)

        # IA state whose projection pages / cold lines the MoE of layer i L2-prefetches (the next IA kernel's).
        def next_proj_state(i):
            if i + 1 >= n:
                return None
            if self._role != 0:
                return self._layers[i + 1][0]
            if pipe and self._layers[i + 1][2] == 1:
                return self._layers[i + 2][0] if i + 2 < n and self._layers[i + 2][2] == 1 else None
            return self._layers[i + 1][0]

        def first_defers(j):
            # Rank 0: the first indexer kernel of layer j (> 0) runs a lookahead index pre-wait (defer_wait): that of
            # layer j + 1 when layer j is pipelined (none for a rest-only kernel), else that of layer j.
            if pipe and self._layers[j][2] == 1:
                return j + 1 < n and self._layers[j + 1][2] == 1
            return self._layers[j][2] == 1

        for i, ((ia_state, moe_state, look), c) in enumerate(zip(self._layers, caches)):
            layer = self._first_layer + i
            x_in = x if i == 0 else hidden_states
            if ffn:
                r_in = residual if i == 0 else ring[(layer - 1) % slots]
                res = self._xres[layer % 2]
                y_out = ring[layer % slots] if i + 1 < n else residual_out
            else:
                r_in = residual if i == 0 else residual_out
                res = ring[layer % slots]
                y_out = residual_out
            x_idx = ring[(layer - dist) % slots] if look else x_in
            # One launch chain per call: the first kernel follows the stream, every later one is the programmatic
            # dependent of its predecessor; the last MoE releases nothing (the edges into / out of the call stay full).
            pdl = PDL_WAIT if i else 0
            ids_state = None
            if self._role != 0:
                early = dist >= 2 and i > 0 and look
                # x of layers > 0 from the previous MoE's all-gather records (MOE_NO_TAIL); PDL_TRIGGER: release
                # this layer's MoE after PROJ/QKFIN.
                ia(ia_state, c, x_in, r_in, res, x_idx, pdl | PDL_TRIGGER, None, IA_IDS_EARLY if early else 0,
                   moe_state, self._layers[i - 1][1] if i > 0 else None)
            else:
                nxt = pipe and i + 1 < n and self._layers[i + 1][2] == 1
                if nxt:
                    n_state, n_cache = self._layers[i + 1][0], caches[i + 1]
                    n_x_idx = ring[(layer + 1 - dist) % slots]
                    ids_state = n_state
                # pf2: none (the next MoE warms the index PROJ pages); xr: a lookahead layer's x, read only by its
                # publish NORM, from the previous MoE's all-gather records (MOE_NO_TAIL below).
                pf2 = None
                xr = self._layers[i - 1][1] if i > 0 and look else None
                if not (pipe and i > 0 and look):
                    if nxt:
                        # Its dependent computes the next lookahead index pre-wait: release it at entry.
                        ia(ia_state, c, x_in, r_in, res, x_idx, pdl | PDL_TRIGGER, None, 0, None, xr)
                        ia(n_state, n_cache, x_in, r_in, res, n_x_idx, PDL_WAIT, ia_state,
                           IA_NO_REST | IA_EXCH_REST | IA_IDS_DEFERRED, moe_state, None, pf2)
                    else:
                        # ffn, D = 1: x_idx = Y_(l-1) of the predecessor MoE (xr), staged after its NORM stamp.
                        after_y = IA_IDX_AFTER_Y if ffn and dist == 1 and i > 0 and look else 0
                        ia(ia_state, c, x_in, r_in, res, x_idx, pdl, None, IA_EXCH_REST | after_y, moe_state, xr, pf2)
                elif nxt:
                    # ffn, D = 2: n_x_idx = Y_(l-1) is the output of the predecessor MoE (xr).
                    ia(n_state, n_cache, x_in, r_in, res, n_x_idx, PDL_WAIT, ia_state,
                       IA_EXCH_REST | IA_IDS_DEFERRED | (IA_IDX_AFTER_Y if ffn and dist == 2 else 0), moe_state, xr, pf2)
                else:
                    ia(ia_state, c, x_in, r_in, res, x_idx, PDL_WAIT, None, IA_NO_IDX | IA_EXCH_REST, moe_state, xr,
                       pf2)
            # Rank 0: release the next indexer kernel after the expert work when it runs its index pre-wait; attention
            # ranks: the OWNER CTAs release the next attention kernel after their all-gather push; the last MoE: none.
            trig = PDL_TRIGGER if i + 1 < n and (self._role != 0 or first_defers(i + 1)) else 0
            # No TAIL when the next x reader takes the all-gather records itself (attention kernels; rank 0: the
            # publish NORM of a lookahead layer); the call's last MoE writes hidden_states / output.
            if i + 1 < n and (self._role != 0 or self._layers[i + 1][2] == 1):
                trig |= MOE_NO_TAIL
            # ffn, interior layers: this MoE writes only Y_l (ring[l % slots], no IA input of this layer) before its
            # own griddepcontrol.wait; its OWNER / TAIL (hidden_states, output) and other CTAs still wait at entry.
            in_ready = ffn and 0 < i < n - 1
            self._ext.run_moe(moe_state, attn_out, res, hidden_states, y_out, output, route_ids,
                              PDL_WAIT | trig | (MOE_IN_READY if in_ready else 0), next_proj_state(i), past, ids_state,
                              ia_state if in_ready else None)
        return IaMoeStackOutputs(hidden_states, residual_out, output, route_ids, attn_out)

    # ----------------------------------------------------------------- close
    def close(self) -> None:
        """Unmap every layer's cross-rank arenas (collective, idempotent)."""

        if self._ext is None:
            return
        for ia_state, moe_state, _ in self._layers:
            self._ext.close_ia(ia_state)
            self._ext.close_moe(moe_state)
        self._layers = []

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


__all__ = ["IaMoeStackOutputs", "IaMoeStackDecodeQ1Tp16Wrapper", "MOE_ALL_PLAN_TENSORS", "MOE_NVFP4_PLAN_TENSORS",
           "MOE_PLAN_TENSORS"]
