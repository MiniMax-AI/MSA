"""The sparse-layer stack of the single-token TP16 decode step (``ia_moe_q1_stack``) against its layer-by-layer
composition on 16 SM103 GPUs.

Every check runs the same layers twice from identical inputs and caches: once as ``indexer_attention_q1`` followed by
``moe_mxfp8_q1`` for every layer (the reference composition, the index-lookahead residual ring carried as the step
program carries it) and once as one stack call, and requires the last layer's outputs, every ring slot and every
layer's in-place caches to be byte-identical on every rank. The history lengths cover every rank-0 indexer image
(quarter / half / single / multi wave, inline and extended score rows) and the dense / sparse boundary at their own
small cache capacities; further checks cover the lookahead-off form, per-layer lookahead flags, CUDA-graph replay and
the device-tensor form of ``past``. The composition, mixed-flag and device-``past`` checks also run with the residual
in front of the FFN norm as the lookahead source (``lookahead_source="ffn"``).
"""

from __future__ import annotations

import hashlib

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    HIDDEN,
    IDX_FORCE_BEGIN,
    IDX_FORCE_END,
    STEP_DEADLINE_SECONDS,
    Tp16Context,
    WORLD_SIZE,
    _bf16,
    cache_capacity_for,
    deadline,
    make_generator,
    make_indexer_attention_step_inputs,
    make_indexer_attention_weights,
    make_moe_mxfp8_weights,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

TOKENS = 1
STEP_SEED = 9301
RING_SEED = 9401
IA_WEIGHT_SEED = 9501
MOE_WEIGHT_SEED = 9601
FIRST_LAYER = 4
LAYERS = 4
LOOKAHEAD = 2  # D = 2: every sparse target layer reads the residual of layer i - 2
# Dense (0), first sparse (2048), the quarter / half / single / multi-wave image boundaries (4863 / 4864, 9728, 19456),
# the four-CTA selection (65520), the long history (196608) and the first extended score row (262200).
PAST_VALUES = (0, 2048, 4863, 4864, 9728, 19456, 65520, 196608, 262200)
DEVICE_PAST_MAX = 196608
DEVICE_PAST_VALUES = (2048, 4096, 65520, 196608)
_CACHES = ("cache", "idx_cache", "idx_cache_scales", "idx_tail")
_OUTPUTS = ("hidden_states", "residual_out", "output", "route_ids", "attn_out")


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


class _StackBuffers:
    """Inputs, per-layer caches, the residual ring and the output buffers of one stack call on this rank."""

    def __init__(self, steps, ring, device: torch.device) -> None:
        bf16 = {"dtype": torch.bfloat16, "device": device}
        u8 = {"dtype": torch.uint8, "device": device}
        first = steps[0]
        self.past = first.past
        self.x = first.x
        self.residual = first.residual
        self.positions = first.positions
        self.rope = first.rope
        self.caches = [{n: (None if getattr(s, n) is None else getattr(s, n).clone()) for n in _CACHES} for s in steps]
        self.ring = [t.clone() for t in ring]
        self.hidden_states = torch.empty((TOKENS, HIDDEN), **bf16)
        self.residual_out = torch.empty((TOKENS, HIDDEN), **bf16)
        self.output = torch.zeros((TOKENS, HIDDEN), **bf16)
        self.xres = torch.empty((TOKENS, HIDDEN), **bf16)  # ffn: the attention residual scratch
        self.route_ids = torch.empty((TOKENS, 4), dtype=torch.int32, device=device)
        self.attn_out = torch.empty((TOKENS, HIDDEN), **bf16)
        self.xq = torch.empty((TOKENS, HIDDEN), **u8)
        self.xq_scales = torch.empty((TOKENS, HIDDEN // 32), **u8)
        self.xq_idx = torch.empty((TOKENS, HIDDEN), **u8)
        self.xq_idx_scales = torch.empty((TOKENS, HIDDEN // 32), **u8)

    def digests(self) -> dict[str, str]:
        d = {name: _digest(getattr(self, name)) for name in _OUTPUTS}
        for s, t in enumerate(self.ring):
            d[f"ring[{s}]"] = _digest(t)
        for i, c in enumerate(self.caches):
            for name, t in c.items():
                if t is not None:
                    d[f"layer{FIRST_LAYER + i}.{name}"] = _digest(t)
        return d


def _assert_equal_everywhere(ref: dict[str, str], got: dict[str, str], tag: str) -> None:
    """Collective verdict: every rank judges every compared tensor of every rank (one assertion per rank and tensor)."""

    local = (sorted(ref), sorted(name for name in ref if ref[name] != got.get(name)))
    rows: list[tuple[list[str], list[str]] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(rows, local)
    failures = "; ".join(f"rank {rank}: {bad}" for rank, (_, bad) in enumerate(rows) if bad)
    for rank, (names, bad) in enumerate(rows):
        assert names, f"{tag}: rank {rank} compared nothing"
        for name in names:
            assert name not in bad, f"{tag}: stack outputs differ from the layer-by-layer composition: {failures}"


def _reference_call(refs, buf: _StackBuffers, lookahead: int, past=None, past_max=None, source: str = "attn",
                    aux_layers=()) -> None:
    slots = lookahead + 1
    ffn = source == "ffn" and lookahead > 0
    n = len(refs)
    aux_of = dict(zip(aux_layers, getattr(buf, "aux", ())))
    for i, ((ia, moe, look), caches) in enumerate(zip(refs, buf.caches)):
        layer = FIRST_LAYER + i
        x_in = buf.x if i == 0 else buf.hidden_states
        if ffn:  # pre_ffn_norm: the ring carries the MoE residual_out Y_l, the attention residual goes to a scratch row
            r_in = buf.residual if i == 0 else buf.ring[(layer - 1) % slots]
            res = buf.xres
            y_out = buf.ring[layer % slots] if i + 1 < n else buf.residual_out
        else:
            r_in = buf.residual if i == 0 else buf.residual_out
            res = buf.ring[layer % slots]
            y_out = buf.residual_out
        ia.run(x_in, r_in, attn_out=buf.attn_out, residual_out=res, past=buf.past if past is None else past, past_max=past_max,
               positions=buf.positions, rope=buf.rope, cache=caches["cache"], idx_cache=caches["idx_cache"],
               idx_cache_scales=caches["idx_cache_scales"], idx_tail=caches["idx_tail"],
               x_idx=buf.ring[(layer - lookahead) % slots] if look else x_in,
               idx_force_begin=IDX_FORCE_BEGIN, idx_force_end=IDX_FORCE_END,
               xq=buf.xq, xq_scales=buf.xq_scales, xq_idx=buf.xq_idx, xq_idx_scales=buf.xq_idx_scales)
        moe.run(buf.attn_out, res, hidden_states=buf.hidden_states, residual_out=y_out, output=buf.output,
                route_ids=buf.route_ids)
        if layer in aux_of:  # DSpark capture row: the residual stream after this layer = its MoE output
            aux_of[layer].copy_(buf.output)


def _stack_call(stack, buf: _StackBuffers, past=None, past_max=None, aux_layers=()) -> None:
    stack.run(buf.x, buf.residual, past=buf.past if past is None else past, past_max=past_max, positions=buf.positions,
              rope=buf.rope, ring=buf.ring, caches=buf.caches, idx_force_begin=IDX_FORCE_BEGIN, idx_force_end=IDX_FORCE_END,
              hidden_states=buf.hidden_states, residual_out=buf.residual_out, output=buf.output, route_ids=buf.route_ids,
              attn_out=buf.attn_out, **({"aux": buf.aux, "aux_layers": aux_layers} if aux_layers else {}))


def _plan(tp16: Tp16Context, capacity: int, lookahead: int, layers: int, flags=None, source: str = "attn"):
    """The reference modules of every layer and the stack planned on the same weights (``flags``: per-layer
    idx_lookahead, default every layer on when ``lookahead`` > 0)."""

    from inference.high_tps.msa_v2.tp16.ia_moe_q1_stack import IaMoeStackDecodeQ1Tp16Wrapper
    from inference.high_tps.msa_v2.tp16.indexer_attention_q1 import IndexerAttentionDraftDecodeTp16Wrapper
    from inference.high_tps.msa_v2.tp16.moe_mxfp8_q1 import MoeMxfp8DraftDecodeTp16Wrapper

    common = {"rank": tp16.rank, "world_size": WORLD_SIZE, "device": tp16.device}
    refs, stack_layers = [], []
    for i in range(layers):
        look = (1 if lookahead else 0) if flags is None else flags[i]
        ia_w = make_indexer_attention_weights(tp16.rank, tp16.device, seed=IA_WEIGHT_SEED + 100 * i + tp16.rank)
        moe_w = make_moe_mxfp8_weights(tp16.device, seed=MOE_WEIGHT_SEED + 100 * i, rank=tp16.rank)
        ia = IndexerAttentionDraftDecodeTp16Wrapper()
        ia.plan(cache_capacity=capacity, **common, **ia_w, **({"idx_lookahead": look} if tp16.rank == 0 else {}))
        moe = MoeMxfp8DraftDecodeTp16Wrapper()
        moe.plan(**common, **moe_w)
        refs.append((ia, moe, look))
        stack_layers.append({**ia_w, **moe_w, "idx_lookahead": look if tp16.rank == 0 else 0})
    stack = IaMoeStackDecodeQ1Tp16Wrapper()
    stack.plan(cache_capacity=capacity, **common, layers=stack_layers, first_layer=FIRST_LAYER, lookahead_distance=lookahead,
               **({"lookahead_source": source} if source != "attn" else {}))
    del stack_layers
    return refs, stack


def _buffers(tp16: Tp16Context, past: int, lookahead: int, layers: int, seed_offset: int = 0):
    steps = [make_indexer_attention_step_inputs(tp16.rank, tp16.device, past=past, seed=STEP_SEED + 97 * i + seed_offset + past,
                                                tokens=TOKENS) for i in range(layers)]
    ring = [_bf16((TOKENS, HIDDEN), make_generator(tp16.device, RING_SEED + s + seed_offset), 1.0) for s in range(lookahead + 1)]
    return _StackBuffers(steps, ring, tp16.device), _StackBuffers(steps, ring, tp16.device)


def _close(refs, stack) -> None:
    stack.close()
    for ia, moe, _ in refs:
        ia.close()
        moe.close()
    torch.cuda.synchronize()


def _compare_case(tp16: Tp16Context, past: int, lookahead: int, layers: int, flags=None, source: str = "attn") -> None:
    refs, stack = _plan(tp16, cache_capacity_for(past), lookahead, layers, flags, source)
    label = f"P={past} D={lookahead} layers={layers} flags={flags} source={source}"
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"IaMoe q1 stack {label}"):
            ref, got = _buffers(tp16, past, lookahead, layers)
            torch.cuda.synchronize()
            dist.barrier()
            _reference_call(refs, ref, lookahead, source=source)
            torch.cuda.synchronize()
            dist.barrier()
            _stack_call(stack, got)
            torch.cuda.synchronize()
            dist.barrier()
            _assert_equal_everywhere(ref.digests(), got.digests(), f"{label} eager")
            # The ring and the hand-over buffers advance with every call: replaying the reference keeps the two in step.
            _reference_call(refs, ref, lookahead, source=source)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _stack_call(stack, got)
            graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            _assert_equal_everywhere(ref.digests(), got.digests(), f"{label} graph replay")
    finally:
        _close(refs, stack)


@pytest.mark.parametrize("past", PAST_VALUES, ids=lambda past: f"P{past}")
def test_ia_moe_q1_stack_matches_composition(tp16: Tp16Context, past: int) -> None:
    _compare_case(tp16, past, LOOKAHEAD, LAYERS)


@pytest.mark.parametrize("past", (2048, 65520), ids=lambda past: f"P{past}")
def test_ia_moe_q1_stack_lookahead_off(tp16: Tp16Context, past: int) -> None:
    _compare_case(tp16, past, 0, 2)


@pytest.mark.parametrize("past", (2048, 65520, 196608), ids=lambda past: f"P{past}")
def test_ia_moe_q1_stack_mixed_lookahead(tp16: Tp16Context, past: int) -> None:
    """Per-layer index lookahead flags in every neighbour pattern (on after off, off after on, two off in a row, the
    first and the last layer of the call on / off)."""

    _compare_case(tp16, past, LOOKAHEAD, 7, (1, 0, 1, 1, 0, 0, 1))
    _compare_case(tp16, past, LOOKAHEAD, 3, (0, 1, 0))


def test_ia_moe_q1_stack_device_past(tp16: Tp16Context) -> None:
    """One plan at the long-history capacity, ``past`` read from an int32 [1] device tensor, one graph replayed for
    every value."""

    refs, stack = _plan(tp16, cache_capacity_for(DEVICE_PAST_MAX), LOOKAHEAD, LAYERS)
    try:
        with deadline(STEP_DEADLINE_SECONDS, "IaMoe q1 stack device past"):
            ref, got = _buffers(tp16, DEVICE_PAST_MAX, LOOKAHEAD, LAYERS, seed_offset=3)
            past_dev = torch.zeros((1,), dtype=torch.int32, device=tp16.device)
            positions = torch.zeros((TOKENS,), dtype=torch.int64, device=tp16.device)
            ref.positions = got.positions = positions
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _stack_call(stack, got, past_dev, DEVICE_PAST_MAX)
            for past in DEVICE_PAST_VALUES:
                past_dev.fill_(past)
                positions.fill_(past)
                torch.cuda.synchronize()
                dist.barrier()
                _reference_call(refs, ref, LOOKAHEAD, past_dev, DEVICE_PAST_MAX)
                graph.replay()
                torch.cuda.synchronize()
                dist.barrier()
                _assert_equal_everywhere(ref.digests(), got.digests(), f"device past={past}")
    finally:
        _close(refs, stack)


# -- the pre_ffn_norm lookahead source (lookahead_source="ffn"): the ring carries the MoE residual_out ------------
FFN_PAST_VALUES = (0, 2048, 4864, 19456, 196608, 262200)


@pytest.mark.parametrize("past", FFN_PAST_VALUES, ids=lambda past: f"P{past}")
def test_ia_moe_q1_stack_ffn_matches_composition(tp16: Tp16Context, past: int) -> None:
    _compare_case(tp16, past, LOOKAHEAD, LAYERS, source="ffn")


@pytest.mark.parametrize("past", (65520,), ids=lambda past: f"P{past}")
def test_ia_moe_q1_stack_ffn_mixed_lookahead(tp16: Tp16Context, past: int) -> None:
    """The model's start pattern (layers 0, 1 off) and every neighbour pattern under the ffn source."""

    _compare_case(tp16, past, LOOKAHEAD, 5, (0, 0, 1, 1, 1), source="ffn")
    _compare_case(tp16, past, LOOKAHEAD, 7, (1, 0, 1, 1, 0, 0, 1), source="ffn")


def test_ia_moe_q1_stack_ffn_device_past(tp16: Tp16Context) -> None:
    refs, stack = _plan(tp16, cache_capacity_for(DEVICE_PAST_MAX), LOOKAHEAD, LAYERS, source="ffn")
    try:
        with deadline(STEP_DEADLINE_SECONDS, "IaMoe q1 stack ffn device past"):
            ref, got = _buffers(tp16, DEVICE_PAST_MAX, LOOKAHEAD, LAYERS, seed_offset=5)
            past_dev = torch.zeros((1,), dtype=torch.int32, device=tp16.device)
            positions = torch.zeros((TOKENS,), dtype=torch.int64, device=tp16.device)
            ref.positions = got.positions = positions
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _stack_call(stack, got, past_dev, DEVICE_PAST_MAX)
            for past in DEVICE_PAST_VALUES:
                past_dev.fill_(past)
                positions.fill_(past)
                torch.cuda.synchronize()
                dist.barrier()
                _reference_call(refs, ref, LOOKAHEAD, past_dev, DEVICE_PAST_MAX, source="ffn")
                graph.replay()
                torch.cuda.synchronize()
                dist.barrier()
                _assert_equal_everywhere(ref.digests(), got.digests(), f"ffn device past={past}")
    finally:
        _close(refs, stack)
