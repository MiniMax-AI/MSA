"""The sparse-layer stack of the eight-token TP16 verify step (``ia_moe_q8_stack``) against its layer-by-layer
composition on 16 SM103 GPUs.

Every check runs the same layers twice from identical inputs and caches: once as ``indexer_attention`` followed by
``moe_mxfp8_q8`` for every layer (the reference composition, each MoE under its default programmatic launch, the
index-lookahead residual ring carried between the layers as the decode step carries it) and once as one stack call.
The last layer's outputs, every ring slot, every capture row and every layer's in-place caches must be byte-identical
on every rank.

Both lookahead sources are covered. With ``attn`` the ring carries each layer's attention residual; with ``ffn`` it
carries each layer's MoE ``residual_out`` (the residual the following layers' indexers read), the attention residual
goes to a scratch row, and the capture rows ``aux`` receive the residual stream after the listed layers. The history
lengths cover every rank-0 indexer image; further checks cover the lookahead-off form, per-layer lookahead patterns,
CUDA-graph replay and the device-tensor form of ``past``.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    HIDDEN,
    IDX_FORCE_BEGIN,
    IDX_FORCE_END,
    STEP_DEADLINE_SECONDS,
    TOKENS,
    Tp16Context,
    WORLD_SIZE,
    _bf16,
    cache_capacity_for,
    deadline,
    make_generator,
    make_indexer_attention_step_inputs,
    make_indexer_attention_weights,
    make_moe_mxfp8_weights,
    tensor_digest,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 8301
RING_SEED = 8401
IA_WEIGHT_SEED = 7401
MOE_WEIGHT_SEED = 7501
FIRST_LAYER = 4
LAYERS = 4
LOOKAHEAD = 2  # every lookahead layer reads the residual of the layer two earlier
# Dense history (0, 2040), the first sparse history (2048), the quarter / half / single-wave image boundaries (4864,
# 9728, 19456), the four-CTA selection (65520) and the multi-wave image (196608).
PAST_VALUES = (0, 2040, 2048, 4864, 9728, 19456, 65520, 196608)
FFN_PAST_VALUES = (0, 2048, 4864, 19456, 196608)
DEVICE_PAST_MAX = 196608
DEVICE_PAST_VALUES = (2048, 65520, 196608)
# Capture rows: the next layer's attention residual (twice) and the last layer's MoE output (once).
AUX_LAYERS = (FIRST_LAYER, FIRST_LAYER + 2, FIRST_LAYER + 3)
_CACHES = ("cache", "idx_cache", "idx_cache_scales", "idx_tail")
_OUTPUTS = ("hidden_states", "residual_out", "output", "route_ids", "attn_out")

# Digests compared on this rank (each one is a byte-identity check of one tensor), reported after the module.
_checked = [0]


@pytest.fixture(scope="module", autouse=True)
def _report_check_count(tp16: Tp16Context):
    yield
    if tp16.rank == 0:
        print(f"ia_moe_q8_stack: {_checked[0]} tensor comparisons on rank 0")


class _StackBuffers:
    """Inputs, per-layer caches, the residual ring, the capture rows and the output buffers of one stack call."""

    def __init__(self, steps, ring, aux_count: int, device: torch.device) -> None:
        bf16 = {"dtype": torch.bfloat16, "device": device}
        first = steps[0]
        self.x = first.x
        self.residual = first.residual
        self.positions = first.positions
        self.rope = first.rope
        self.past = first.past
        self.caches = []
        for s in steps:
            self.caches.append({n: (None if getattr(s, n) is None else getattr(s, n).clone()) for n in _CACHES})
        self.ring = [t.clone() for t in ring]
        self.aux = [torch.zeros((TOKENS, HIDDEN), **bf16) for _ in range(aux_count)]
        self.hidden_states = torch.empty((TOKENS, HIDDEN), **bf16)
        self.residual_out = torch.empty((TOKENS, HIDDEN), **bf16)
        self.output = torch.zeros((TOKENS, HIDDEN), **bf16)
        self.route_ids = torch.empty((TOKENS, 4), dtype=torch.int32, device=device)
        self.attn_out = torch.empty((TOKENS, HIDDEN), **bf16)
        self.xres = torch.empty((TOKENS, HIDDEN), **bf16)  # ffn source: the attention residual scratch row
        self.xq = torch.empty((TOKENS, HIDDEN), dtype=torch.uint8, device=device)
        self.xq_scales = torch.empty((TOKENS, HIDDEN // 32), dtype=torch.uint8, device=device)
        self.xq_idx = torch.empty((TOKENS, HIDDEN), dtype=torch.uint8, device=device)
        self.xq_idx_scales = torch.empty((TOKENS, HIDDEN // 32), dtype=torch.uint8, device=device)

    def digests(self) -> dict[str, str]:
        d = {name: tensor_digest(getattr(self, name)) for name in _OUTPUTS}
        for s, t in enumerate(self.ring):
            d[f"ring[{s}]"] = tensor_digest(t)
        for k, t in enumerate(self.aux):
            d[f"aux[{k}]"] = tensor_digest(t)
        for i, c in enumerate(self.caches):
            for name, t in c.items():
                if t is not None:
                    d[f"layer{FIRST_LAYER + i}.{name}"] = tensor_digest(t)
        return d


def _assert_equal_everywhere(ref: dict[str, str], got: dict[str, str], tag: str) -> None:
    """Collective verdict: every rank judges the same gathered mismatch lists."""

    _checked[0] += len(ref)
    local = sorted(name for name in ref if ref[name] != got.get(name))
    rows: list[list[str] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(rows, local)
    failures = [f"rank {rank}: {row}" for rank, row in enumerate(rows) if row]
    assert not failures, f"{tag}: stack outputs differ from the IA + MoE composition: " + "; ".join(failures)


def _reference_call(refs, buf: _StackBuffers, lookahead: int, source: str, aux_layers=(), past=None,
                    past_max=None) -> None:
    slots = lookahead + 1
    ffn = source == "ffn" and lookahead > 0
    aux_of = dict(zip(aux_layers, buf.aux))
    for i, ((ia, moe, look), caches) in enumerate(zip(refs, buf.caches)):
        layer = FIRST_LAYER + i
        x_in = buf.x if i == 0 else buf.hidden_states
        if ffn:
            r_in = buf.residual if i == 0 else buf.ring[(layer - 1) % slots]
            res = buf.xres
            y_out = buf.ring[layer % slots] if i + 1 < len(refs) else buf.residual_out
        else:
            r_in = buf.residual if i == 0 else buf.residual_out
            res = buf.ring[layer % slots]
            y_out = buf.residual_out
        ia.run(x_in, r_in, attn_out=buf.attn_out, residual_out=res, past=buf.past if past is None else past,
               past_max=past_max, positions=buf.positions, rope=buf.rope, cache=caches["cache"],
               idx_cache=caches["idx_cache"], idx_cache_scales=caches["idx_cache_scales"], idx_tail=caches["idx_tail"],
               x_idx=buf.ring[(layer - lookahead) % slots] if look else x_in,
               idx_force_begin=IDX_FORCE_BEGIN, idx_force_end=IDX_FORCE_END,
               xq=buf.xq, xq_scales=buf.xq_scales, xq_idx=buf.xq_idx, xq_idx_scales=buf.xq_idx_scales)
        moe.run(buf.attn_out, res, hidden_states=buf.hidden_states, residual_out=y_out, output=buf.output,
                route_ids=buf.route_ids)
        if layer in aux_of:  # the residual stream after this layer = its MoE output
            aux_of[layer].copy_(buf.output)


def _stack_call(stack, buf: _StackBuffers, aux_layers=(), past=None, past_max=None) -> None:
    stack.run(buf.x, buf.residual, past=buf.past if past is None else past, past_max=past_max, positions=buf.positions,
              rope=buf.rope, ring=buf.ring, caches=buf.caches, idx_force_begin=IDX_FORCE_BEGIN,
              idx_force_end=IDX_FORCE_END, hidden_states=buf.hidden_states, residual_out=buf.residual_out,
              output=buf.output, route_ids=buf.route_ids, attn_out=buf.attn_out,
              **({"aux": buf.aux, "aux_layers": aux_layers} if aux_layers else {}))


def _plan(tp16: Tp16Context, capacity: int, lookahead: int, layers: int, flags, source: str):
    """The reference modules of every layer and the stack planned on the same weights (``flags``: per-layer
    idx_lookahead, default every layer on when ``lookahead`` > 0)."""

    from inference.high_tps.msa_v2.tp16.ia_moe_q8_stack import IaMoeStackDecodeTp16Wrapper
    from inference.high_tps.msa_v2.tp16.indexer_attention import IndexerAttentionDecodeTp16Wrapper
    from inference.high_tps.msa_v2.tp16.moe_mxfp8_q8 import MoeMxfp8DecodeTp16Wrapper

    refs, stack_layers = [], []
    for i in range(layers):
        look = (1 if lookahead else 0) if flags is None else flags[i]
        ia_w = make_indexer_attention_weights(tp16.rank, tp16.device, seed=IA_WEIGHT_SEED + 100 * i + tp16.rank)
        moe_w = make_moe_mxfp8_weights(tp16.device, seed=MOE_WEIGHT_SEED + 100 * i, rank=tp16.rank)
        ia = IndexerAttentionDecodeTp16Wrapper()
        ia.plan(rank=tp16.rank, world_size=WORLD_SIZE, device=tp16.device, cache_capacity=capacity, **ia_w,
                **({"idx_lookahead": look} if tp16.rank == 0 else {}))
        moe = MoeMxfp8DecodeTp16Wrapper()
        moe.plan(rank=tp16.rank, world_size=WORLD_SIZE, device=tp16.device, **moe_w)
        refs.append((ia, moe, look))
        stack_layers.append({**ia_w, **moe_w, "idx_lookahead": look if tp16.rank == 0 else 0})
    stack = IaMoeStackDecodeTp16Wrapper()
    stack.plan(rank=tp16.rank, world_size=WORLD_SIZE, device=tp16.device, cache_capacity=capacity, layers=stack_layers,
               first_layer=FIRST_LAYER, lookahead_distance=lookahead, lookahead_source=source)
    del stack_layers
    return refs, stack


def _buffers(tp16: Tp16Context, past: int, lookahead: int, layers: int, aux_count: int, seed_offset: int = 0):
    steps = [make_indexer_attention_step_inputs(tp16.rank, tp16.device, past=past,
                                                seed=STEP_SEED + 97 * i + seed_offset + past, tokens=TOKENS)
             for i in range(layers)]
    ring = [_bf16((TOKENS, HIDDEN), make_generator(tp16.device, RING_SEED + s + seed_offset), 1.0)
            for s in range(lookahead + 1)]
    return (_StackBuffers(steps, ring, aux_count, tp16.device),
            _StackBuffers(steps, ring, aux_count, tp16.device))


def _close(refs, stack) -> None:
    stack.close()
    for ia, moe, _ in refs:
        ia.close()
        moe.close()
    torch.cuda.synchronize()


def _compare_case(tp16: Tp16Context, past: int, lookahead: int, layers: int, flags=None, source: str = "attn",
                  aux_layers=()) -> None:
    capacity = cache_capacity_for(past)
    refs, stack = _plan(tp16, capacity, lookahead, layers, flags, source)
    label = f"P={past} D={lookahead} layers={layers} flags={flags} source={source} aux={tuple(aux_layers)}"
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"ia_moe_q8_stack {label}"):
            ref, got = _buffers(tp16, past, lookahead, layers, len(aux_layers))
            torch.cuda.synchronize()
            dist.barrier()
            _reference_call(refs, ref, lookahead, source, aux_layers)
            torch.cuda.synchronize()
            dist.barrier()
            _stack_call(stack, got, aux_layers)
            torch.cuda.synchronize()
            dist.barrier()
            _assert_equal_everywhere(ref.digests(), got.digests(), f"{label} eager")
            # The ring and the hand-over buffers advance with every call: replaying the reference keeps both in step.
            _reference_call(refs, ref, lookahead, source, aux_layers)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _stack_call(stack, got, aux_layers)
            graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            _assert_equal_everywhere(ref.digests(), got.digests(), f"{label} graph replay")
    finally:
        _close(refs, stack)


def _device_past_case(tp16: Tp16Context, source: str, aux_layers=()) -> None:
    """One plan at the long-history capacity, ``past`` read from an int32 [1] device tensor."""

    refs, stack = _plan(tp16, cache_capacity_for(DEVICE_PAST_MAX), LOOKAHEAD, LAYERS, None, source)
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"ia_moe_q8_stack device past source={source}"):
            ref, got = _buffers(tp16, DEVICE_PAST_MAX, LOOKAHEAD, LAYERS, len(aux_layers), seed_offset=3)
            past_dev = torch.zeros((1,), dtype=torch.int32, device=tp16.device)
            for past in DEVICE_PAST_VALUES:
                positions = torch.arange(past, past + TOKENS, dtype=torch.int64, device=tp16.device)
                ref.positions = got.positions = positions
                past_dev.fill_(past)
                torch.cuda.synchronize()
                dist.barrier()
                _reference_call(refs, ref, LOOKAHEAD, source, aux_layers, past_dev, DEVICE_PAST_MAX)
                _stack_call(stack, got, aux_layers, past_dev, DEVICE_PAST_MAX)
                torch.cuda.synchronize()
                dist.barrier()
                _assert_equal_everywhere(ref.digests(), got.digests(), f"device past={past} source={source}")
    finally:
        _close(refs, stack)


@pytest.mark.parametrize("past", PAST_VALUES, ids=lambda past: f"P{past}")
def test_ia_moe_q8_stack_matches_composition(tp16: Tp16Context, past: int) -> None:
    _compare_case(tp16, past, LOOKAHEAD, LAYERS)


@pytest.mark.parametrize("past", (2048, 65520), ids=lambda past: f"P{past}")
def test_ia_moe_q8_stack_lookahead_off(tp16: Tp16Context, past: int) -> None:
    _compare_case(tp16, past, 0, 2)


@pytest.mark.parametrize("past", (2048, 65520, 196608), ids=lambda past: f"P{past}")
def test_ia_moe_q8_stack_mixed_lookahead(tp16: Tp16Context, past: int) -> None:
    """Per-layer index lookahead flags in every neighbour pattern (on after off, off after on, two off in a row, the
    first and the last layer of the call on / off)."""

    _compare_case(tp16, past, LOOKAHEAD, 7, (1, 0, 1, 1, 0, 0, 1))
    _compare_case(tp16, past, LOOKAHEAD, 3, (0, 1, 0))


def test_ia_moe_q8_stack_device_past(tp16: Tp16Context) -> None:
    _device_past_case(tp16, "attn")


@pytest.mark.parametrize("past", FFN_PAST_VALUES, ids=lambda past: f"P{past}")
def test_ia_moe_q8_stack_ffn_matches_composition(tp16: Tp16Context, past: int) -> None:
    _compare_case(tp16, past, LOOKAHEAD, LAYERS, source="ffn", aux_layers=AUX_LAYERS)


@pytest.mark.parametrize("past", (65520,), ids=lambda past: f"P{past}")
def test_ia_moe_q8_stack_ffn_mixed_lookahead(tp16: Tp16Context, past: int) -> None:
    """The start pattern of a model whose first two sparse layers index without lookahead, and every neighbour pattern,
    under the ffn source."""

    _compare_case(tp16, past, LOOKAHEAD, 5, (0, 0, 1, 1, 1), source="ffn", aux_layers=(FIRST_LAYER + 1, FIRST_LAYER + 4))
    _compare_case(tp16, past, LOOKAHEAD, 7, (1, 0, 1, 1, 0, 0, 1), source="ffn")


def test_ia_moe_q8_stack_ffn_device_past(tp16: Tp16Context) -> None:
    _device_past_case(tp16, "ffn", AUX_LAYERS)
