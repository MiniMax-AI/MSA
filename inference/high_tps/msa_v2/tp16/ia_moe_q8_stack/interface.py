"""The consecutive sparse target layers of the eight-token TP16 verify step (the MTP verify step) as one module call: for
every layer the indexer (logical rank 0) or attention (logical ranks 1..15) half of ``indexer_attention`` followed by
the layer's MoE half, layer after layer, with the index-lookahead residual ring carried between the layers. A layer's
MoE half has NVFP4 routed experts (``MOE_NVFP4_PLAN_TENSORS``: layers 4..67 of the served model) or is the MXFP8 MoE of
``moe_mxfp8_q8`` (``MOE_PLAN_TENSORS``: layers 0..3, whose dense FFN runs as MXFP8 experts); the tensors passed to
``plan()`` select the form per layer."""

from __future__ import annotations

import logging
from typing import NamedTuple, Sequence

import torch

logger = logging.getLogger(__name__)

# Fixed geometry of the layer; the extension validates the same numbers.
WORLD_SIZE = 16
TOKENS = 8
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

# MoE tensors of a layer with MXFP8 experts (those of ``moe_mxfp8_q8.plan()``): the MoE form of the dense-FFN layers.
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
# The routed-expert tensors peculiar to each form: a layer carrying any of the NVFP4 ones has NVFP4 routed experts, and
# a layer may not carry routed-expert tensors of both forms.
_MOE_NVFP4_ONLY = tuple(n for n in MOE_NVFP4_PLAN_TENSORS if n not in MOE_PLAN_TENSORS)
_MOE_MXFP8_ONLY = tuple(n for n in MOE_PLAN_TENSORS if n not in MOE_NVFP4_PLAN_TENSORS)


def heads_of_rank(rank: int) -> int:
    """Attention heads served by an attention rank (16 index heads on rank 0); ``rank`` is a logical rank."""

    if rank == 0:
        return INDEX_HEADS
    return 9 if 1 <= rank <= 8 else 8


def _check_tensor(
    value: torch.Tensor,
    name: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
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


# Rank-0 IA kernel work split (m3ia::kIa*): index of a layer, rest of a layer, both of one layer, rest NORM row.
_IA_IDX, _IA_REST, _IA_SAME_LAYER, _IA_REST_NORM = 1, 2, 4, 8
_IA_SAME = _IA_IDX | _IA_REST | _IA_SAME_LAYER
# m3ia::kIaTopkInMoe: a pipelined rank-0 IA kernel leaves its index's TOPK to the MoE kernel that follows.
_IA_TOPK_IN_MOE = 32

_IA_ATTENTION = ("q_gamma", "k_gamma", "wq", "wq_scales", "wk", "wk_scales", "wo", "wo_scales")
_IA_INDEXER = ("idx_wq", "idx_wq_scales", "idx_wk", "idx_wk_scales", "idx_q_gamma", "idx_k_gamma", "idx_compress_query")


class IaMoeStackOutputs(NamedTuple):
    """Outputs of one call: the last layer's MoE outputs and IA intermediates (the MoE inputs of that layer)."""

    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor
    route_ids: torch.Tensor
    attn_out: torch.Tensor


class IaMoeStackDecodeTp16Wrapper:
    """The sparse target layers ``first_layer .. first_layer + len(layers) - 1`` of one verify step per ``run()`` call.

    Layer ``i`` reads ``x`` / ``residual`` (the first layer) or the previous layer's ``hidden_states`` /
    ``residual_out``, writes its attention residual into the ring slot ``ring[(first_layer + i) % len(ring)]`` and, when
    its index lookahead is on, reads its index input from ``ring[(first_layer + i - lookahead_distance) % len(ring)]``
    (the attention residual of the layer ``lookahead_distance`` earlier; with ``lookahead_distance`` = 0 the ring has
    one slot and every layer reads its own ``x``). With ``lookahead_source="ffn"`` the ring carries each layer's MoE
    ``residual_out`` instead (the residual before the MoE norm, which the indexer of the layer ``lookahead_distance``
    later reads), each layer reads its residual from the previous layer's ring slot, and the attention residual stays
    internal. Every layer appends eight rows ``[past, past + 8)`` to its own caches. After the call the output tensors
    hold the last layer's values.

    For the layers planned with MXFP8 MoE tensors (``MOE_PLAN_TENSORS``) the call computes exactly what calling
    ``indexer_attention`` followed by ``moe_mxfp8_q8`` layer by layer computes. A layer with NVFP4 routed experts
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
        ``indexer_attention`` (indexer tensors on logical rank 0, attention tensors on logical ranks 1..15), the MoE
        tensors of a sparse layer (``MOE_NVFP4_PLAN_TENSORS``) or of a dense-FFN layer in its MoE form
        (``MOE_PLAN_TENSORS``, the tensors of ``moe_mxfp8_q8``), and ``idx_lookahead`` (0 or 1); the routed-expert
        tensors present select the expert format (NVFP4 when any of ``gate_up_fp4`` .. ``down_input_global`` is given, MXFP8
        otherwise; a layer carrying routed-expert tensors of both forms is rejected). ``layers[i]`` is read once, in
        layer order, so ``layers`` may be a lazy sequence that makes each layer's arguments on access.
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

        ext = load_extension("ia_moe_q8_stack", dev)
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
        # lookahead source ffn: the attention residual X_l of the eight rows goes to one of two scratch slots (layer parity)
        self._xres = tuple(torch.empty((TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev) for _ in range(2))
        logger.debug("planned inference.high_tps.msa_v2.tp16.ia_moe_q8_stack rank %d (logical %d): layers %d..%d, "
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
        aux: Sequence[torch.Tensor] = (),
        aux_layers: Sequence[int] = (),
    ) -> IaMoeStackOutputs:
        """Run the planned layers (eight tokens) on this rank.

        ``aux[k]`` (BF16 [8, 7168], lookahead source ffn only) receives the residual stream after layer ``aux_layers[k]`` (the
        DSpark capture rows): the attention residual X_(l+1) of the next layer, or a copy of the last layer's MoE ``output``.

        ``ring`` holds ``lookahead_distance + 1`` BF16 ``[8, 7168]`` residual slots (read and written in place);
        ``caches[i]`` the in-place caches of layer ``first_layer + i``: ``cache`` on logical ranks 1..15,
        ``idx_cache`` / ``idx_cache_scales`` / ``idx_tail`` on logical rank 0. ``hidden_states`` / ``residual_out`` may
        alias ``x`` / ``residual`` (the step's hand-over buffers). ``past`` is a Python int or an int32 ``[1]`` CUDA
        tensor (then ``past_max`` is required).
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
        last = len(self._layers) - 1
        # Pipelined indexer: a lookahead layer's index input is the attention residual of the layer
        # lookahead_distance (>= 2) earlier, final before the previous layer's IA kernel starts, so rank 0
        # computes the index of every such layer (but the first) in the previous layer's IA kernel.
        looks = [look for _, _, look in self._layers]
        # Lookahead source ffn (pre_ffn_norm, M4): the carrier of layer l is Y_(l-D) = the MoE residual_out of layer l - D,
        # so every MoE writes Y_l into ring[l % slots] (the call's last MoE: residual_out) and the attention residual X_l goes to
        # a scratch slot. The pipelined rank-0 index of layer l + 1 (computed in layer l's IA kernel before its wait) reads
        # Y_(l+1-D); with D = 2 that is Y_(l-1) of the still-running predecessor MoE, so the kernel gets that MoE's arguments
        # and acquires its per-token NORM stamps (published after the residual_out row is stored) before loading the row.
        ffn = self._lookahead_source == "ffn" and self._lookahead_distance > 0
        if (aux or aux_layers) and (not ffn or len(aux) != len(aux_layers)):
            raise ValueError("aux / aux_layers: one buffer per layer, lookahead source ffn only")
        aux_of = dict(zip(aux_layers, aux))
        for t in aux:
            _check_tensor(t, "aux", torch.bfloat16, act, dev)
        pipe = [bool(looks[i]) and i > 0 and self._lookahead_distance >= 2 for i in range(last + 1)]
        ia_args, moe_args = [], []
        for i, ((ia_state, moe_state, look), c) in enumerate(zip(self._layers, caches)):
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
            ia_args.append(self._ext.ia_args(ia_state, past, past_max, x_in, r_in, positions, rope, c.get("cache"),
                                             c.get("idx_cache"), c.get("idx_cache_scales"), idx_force_begin,
                                             idx_force_end, attn_out, res, c.get("idx_tail"), x_idx, pipe[i]))
            moe_args.append(self._ext.moe_args(moe_state, attn_out, res, hidden_states, y_out, out, route_ids))
        dev = dev.index
        # The last layer's capture row = its MoE output: that MoE kernel (no chained successor, every rank runs its
        # TAIL) stores each output row slice into the capture buffer as well, so no copy follows the call's last kernel.
        aux_last = aux_of.get(self._first_layer + last)
        # Launch chain of the call: every kernel after the first is a programmatic dependent of its
        # predecessor; the last MoE kernel triggers nothing outside the module.
        if self._role != 0:
            for i in range(last + 1):
                # The first argument blob only names the next layer's QK pages (L2 warm at OPROJ end).
                # Chained layers decode the previous MoE's all-gather packets in their NORM (that MoE ran no TAIL).
                self._ext.launch_ia(ia_args[min(i + 1, last)], ia_args[i], _IA_SAME, i > 0, dev,
                                    moe_args[i - 1] if i > 0 else None, moe_args[i])
                self._ext.launch_moe(moe_args[i], ia_args[i], i < last, dev, ia_args[i], 0,
                                     aux_last if i == last else None)
            return IaMoeStackOutputs(hidden_states, residual_out, output, route_ids, attn_out)
        # Rank 0: layer i's IA kernel computes layer i + 1's index (its TopK ids reach the attention ranks one
        # layer early, before griddepcontrol.wait) next to layer i's own rest (residual NORM row, OWNER, GATHER).
        # A layer whose index is not computed by its predecessor gets an index-only kernel first when its
        # successor is pipelined. The TOPK of such a pipelined index runs in layer i's MoE kernel (eight CTAs
        # free early), so layer i's IA kernel ends without it.
        for i in range(last + 1):
            chain = i > 0
            rest_norm = _IA_REST_NORM if looks[i] else 0
            topk_in_moe = i < last and pipe[i + 1]
            if topk_in_moe:
                if not pipe[i]:
                    self._ext.launch_ia(ia_args[i], ia_args[i], _IA_IDX, chain, dev, None, None)
                    chain = True
                y_src = moe_args[i - 1] if ffn and i > 0 and self._lookahead_distance == 2 else None
                self._ext.launch_ia(ia_args[i + 1], ia_args[i], _IA_IDX | _IA_REST | rest_norm | _IA_TOPK_IN_MOE,
                                    chain, dev, y_src, None)
            elif pipe[i]:
                self._ext.launch_ia(ia_args[i], ia_args[i], _IA_REST | rest_norm, chain, dev, None, None)
            else:
                self._ext.launch_ia(ia_args[i], ia_args[i], _IA_SAME, chain, dev, None, None)
            self._ext.launch_moe(moe_args[i], ia_args[i], i < last, dev, ia_args[i + 1] if topk_in_moe else ia_args[i],
                                 1 if topk_in_moe else 0, aux_last if i == last else None)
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


__all__ = ["IaMoeStackOutputs", "IaMoeStackDecodeTp16Wrapper", "MOE_ALL_PLAN_TENSORS", "MOE_NVFP4_PLAN_TENSORS",
           "MOE_PLAN_TENSORS"]
