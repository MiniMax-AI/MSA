"""Sparse layers with NVFP4 routed experts in the eight-token TP16 verify stack (``ia_moe_q8_stack``) on 16 SM103 GPUs.

Each case plans a stack whose last layer has NVFP4 routed experts (earlier layers are NVFP4, MXFP8 with 384 random
experts, or the dense-FFN form of the runtime's layers 0..3), runs its calls once eagerly and once as CUDA-graph
replays from the same ring and caches, and checks the last layer's MoE half of every call against the torch reference
(``moe_nvfp4_reference``) evaluated on that layer's own inputs (the stack's ``attn_out`` and the layer's attention
residual: the ring slot holding it under the lookahead source ``attn``, the capture row ``aux`` receiving it under
``ffn``):

* ``residual_out`` and the routing ids are exact;
* ``hidden_states`` / ``output`` agree to the rounding decisions an FP32 accumulation order can move: at most a few
  BF16 units in the last place of the addends per element, rarely more than one, and a relative L2 error far below
  the NVFP4 quantization error itself;
* every rank holds the same outputs, and the graph replay is byte-identical to the eager call.

The cases: one NVFP4 layer; MXFP8 and NVFP4 layers alternating with the lookahead ring (source ``attn``); the served
model's chain under the runtime's lookahead source ``ffn`` with distance 2, a dense-FFN-form layer followed by NVFP4
layers (the ring carries the MoE ``residual_out``; rank 0's pipelined index of a layer reads the predecessor NVFP4
MoE's row under its NORM stamps; the attention ranks decode the interior NVFP4 MoEs' all-gather records in the next
layer's NORM); two consecutive calls of one planned NVFP4 stack with different inputs and histories; and that chain
planned with the indexer on another process (``index_rank``), whose outputs are byte-identical.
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
    make_dense_ffn_moe_weights,
    make_generator,
    make_indexer_attention_step_inputs,
    make_indexer_attention_weights,
    make_moe_mxfp8_weights,
    make_moe_nvfp4_weights,
    tensor_digest,
)
from tests.inference.high_tps.msa_v2.moe_nvfp4_reference import moe_half_reference

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 9301
RING_SEED = 9401
IA_WEIGHT_SEED = 9501
MOE_WEIGHT_SEED = 9601
FIRST_LAYER = 4
MAX_ULPS = 8  # BF16 units in the last place (of the addends) per element of hidden_states / output
MAX_FRAC = 1.0e-3  # fraction of elements more than one unit apart
MAX_REL = 2.0e-3  # relative L2 error of hidden_states / output per row
# Processes serving the indexer in the index-rank case; 5 sits on the second node of 4 x 4 GPUs.
INDEX_RANKS = (0, 5)
# Expert forms of a stacked layer: NVFP4 routed experts, MXFP8 with 384 random experts, or the dense-FFN form of the
# runtime's layers 0..3 (four MXFP8 experts, zero router and shared expert).
_MAKERS = {"nvfp4": make_moe_nvfp4_weights, "mxfp8": make_moe_mxfp8_weights, "dense": make_dense_ffn_moe_weights}
_OUTPUTS = ("hidden_states", "residual_out", "output", "route_ids", "attn_out")
_CACHES = ("cache", "idx_cache", "idx_cache_scales", "idx_tail")


def _ulps(got: torch.Tensor, ref: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """|got - ref| in BF16 units in the last place of max(|got|, |ref|, |scale|) (``scale``: the magnitude of the
    addends of a sum, whose rounding error a cancelling sum keeps)."""

    g, r = got.to(torch.float32), ref.to(torch.float32)
    mag = torch.maximum(torch.maximum(g.abs(), r.abs()), scale.to(torch.float32).abs()).clamp_min(2.0 ** -126)
    ulp = torch.exp2(torch.floor(torch.log2(mag)) - 7)
    return (g - r).abs() / ulp


def _plan(tp16: Tp16Context, formats: tuple[str, ...], lookahead: int, source: str, capacity: int,
          index_rank: int = 0):
    """The stack over ``formats`` (one expert form per layer, the last one NVFP4) and the last layer's MoE weights;
    every per-rank tensor is that of this process's logical rank ``(rank - index_rank) % 16``."""

    from inference.high_tps.msa_v2.tp16.ia_moe_q8_stack import IaMoeStackDecodeTp16Wrapper

    dev = tp16.device
    role = (tp16.rank - index_rank) % WORLD_SIZE
    layers = []
    for i, fmt in enumerate(formats):
        ia_w = make_indexer_attention_weights(role, dev, seed=IA_WEIGHT_SEED + 100 * i + role)
        moe_w = _MAKERS[fmt](dev, seed=MOE_WEIGHT_SEED + 100 * i, rank=role)
        layers.append({**ia_w, **moe_w, "idx_lookahead": (1 if lookahead else 0) if role == 0 else 0})
    stack = IaMoeStackDecodeTp16Wrapper()
    stack.plan(rank=tp16.rank, world_size=WORLD_SIZE, device=dev, cache_capacity=capacity, layers=layers,
               first_layer=FIRST_LAYER, lookahead_distance=lookahead, lookahead_source=source, index_rank=index_rank)
    return stack, moe_w


def _call_inputs(dev: torch.device, past: int) -> dict:
    """``x`` / ``residual`` rows and the positions of one call at history ``past``."""

    gen = make_generator(dev, STEP_SEED + past)
    return {"x": _bf16((TOKENS, HIDDEN), gen, 1.0), "residual": _bf16((TOKENS, HIDDEN), gen, 1.0), "past": past,
            "positions": torch.arange(past, past + TOKENS, dtype=torch.int64, device=dev)}


def _outputs(dev: torch.device, capture: bool) -> tuple[dict, torch.Tensor | None]:
    """Fresh output buffers of one call and, under the lookahead source ``ffn``, the capture row of the last layer's
    attention residual."""

    bf16 = {"dtype": torch.bfloat16, "device": dev}
    out = {n: torch.empty((TOKENS, HIDDEN), **bf16) for n in ("hidden_states", "residual_out", "output", "attn_out")}
    out["route_ids"] = torch.empty((TOKENS, 4), dtype=torch.int32, device=dev)
    return out, (torch.empty((TOKENS, HIDDEN), **bf16) if capture else None)


def _run_case(tp16: Tp16Context, formats: tuple[str, ...], lookahead: int, source: str, pasts: tuple[int, ...]) -> None:
    """One planned stack, one call per history in ``pasts`` (consecutive calls on the same ring and caches), run once
    eagerly and once as graph replays from the same initial state; every call's last layer is checked."""

    precision = torch.get_float32_matmul_precision()
    dev = tp16.device
    n, slots = len(formats), lookahead + 1
    ffn = source == "ffn" and lookahead > 0
    assert formats[-1] == "nvfp4" and (not ffn or n >= 2)
    top = max(pasts)
    stack, weights = _plan(tp16, formats, lookahead, source, cache_capacity_for(top))
    label = f"P={pasts[0] if len(pasts) == 1 else pasts} formats={formats} D={lookahead} source={source}"
    try:
        # the reference's router and shared-expert matmuls run in FP32, not TF32
        torch.set_float32_matmul_precision("highest")
        with deadline(STEP_DEADLINE_SECONDS, f"ia_moe_q8_stack nvfp4 {label}"):
            steps = [make_indexer_attention_step_inputs(tp16.rank, dev, past=top, seed=STEP_SEED + 97 * i + top,
                                                        tokens=TOKENS) for i in range(n)]
            rope = steps[0].rope
            caches = [{k: getattr(s, k) for k in _CACHES} for s in steps]
            ring = [_bf16((TOKENS, HIDDEN), make_generator(dev, RING_SEED + s), 1.0) for s in range(slots)]
            calls = [_call_inputs(dev, past) for past in pasts]

            def state():
                return ([t.clone() for t in ring],
                        [{k: (None if v is None else v.clone()) for k, v in c.items()} for c in caches])

            def run(call, ring_now, caches_now, out, aux):
                # ffn: the attention residual of the last layer goes to the capture row of the layer before it.
                capture = {"aux": [aux], "aux_layers": (FIRST_LAYER + n - 2,)} if aux is not None else {}
                stack.run(call["x"], call["residual"], past=call["past"], positions=call["positions"], rope=rope,
                          ring=ring_now, caches=caches_now, idx_force_begin=IDX_FORCE_BEGIN,
                          idx_force_end=IDX_FORCE_END, **out, **capture)

            def residual_of(ring_now, aux):  # the last layer's attention residual after a call
                return aux if ffn else ring_now[(FIRST_LAYER + n - 1) % slots]

            torch.cuda.synchronize()
            dist.barrier()
            ring_e, caches_e = state()
            outs_e, res_e = [], []
            for call in calls:
                out, aux = _outputs(dev, ffn)
                run(call, ring_e, caches_e, out, aux)
                torch.cuda.synchronize()
                outs_e.append(out)
                res_e.append(residual_of(ring_e, aux).clone())
            dist.barrier()

            # One graph per call on a second copy of the ring and caches, replayed in call order from the initial state
            # (capture records the kernels without running them, so the copy still holds that state).
            ring_g, caches_g = state()
            graphs, outs_g, auxs_g = [], [], []
            for call in calls:
                out, aux = _outputs(dev, ffn)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run(call, ring_g, caches_g, out, aux)
                graphs.append(graph)
                outs_g.append(out)
                auxs_g.append(aux)
            res_g = []
            for graph, aux in zip(graphs, auxs_g):
                graph.replay()
                torch.cuda.synchronize()
                res_g.append(residual_of(ring_g, aux).clone())
            dist.barrier()

            for k in range(len(calls)):
                eager, replay = outs_e[k], outs_g[k]
                ref = moe_half_reference(eager["attn_out"], res_e[k], weights, fc2_static=True)
                torch.cuda.synchronize()
                tag = label if len(calls) == 1 else f"{label} call={k}"
                local = []
                for name in _OUTPUTS:
                    if tensor_digest(replay[name]) != tensor_digest(eager[name]):
                        local.append(f"graph replay differs: {name}")
                if tensor_digest(res_g[k]) != tensor_digest(res_e[k]):
                    local.append("graph replay differs: attention residual")
                if not torch.equal(eager["residual_out"], ref["residual_out"]):
                    local.append("residual_out differs from z = attn_out + residual")
                if not torch.equal(eager["route_ids"], ref["route_ids"]):
                    bad = (eager["route_ids"] != ref["route_ids"]).any(-1).nonzero().flatten().tolist()
                    local.append(f"route_ids differ on tokens {bad}")
                stats = {}
                for name in ("hidden_states", "output"):
                    # hidden = BF16(routed + shared) and output = BF16(hidden + residual_out): a cancelling sum keeps
                    # the rounding differences of its addends
                    a, b = (("routed", "shared") if name == "hidden_states" else ("hidden_states", "residual_out"))
                    u = _ulps(eager[name], ref[name], torch.maximum(ref[a].float().abs(), ref[b].float().abs()))
                    g, r = eager[name].to(torch.float32), ref[name].to(torch.float32)
                    rel = ((g - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)).max().item()
                    stats[name] = (u.max().item(), (u > 1).float().mean().item(), rel)
                    if u.max().item() > MAX_ULPS or (u > 1).float().mean().item() > MAX_FRAC or rel > MAX_REL:
                        local.append(f"{name}: max {u.max().item():.1f} ulp, {100 * (u > 1).float().mean().item():.3f}%"
                                     f" > 1 ulp, row rel L2 {rel:.2e}")
                digests = [None] * dist.get_world_size()
                dist.all_gather_object(digests, (tensor_digest(eager["hidden_states"]), tensor_digest(eager["output"])))
                if len(set(digests)) != 1:
                    local.append("ranks hold different outputs")
                rows = [None] * dist.get_world_size()
                dist.all_gather_object(rows, (local, stats))
                if tp16.rank == 0:
                    print(f"nvfp4 stack {tag}: rank0 stats (max ulp, frac > 1 ulp, max row rel L2) {rows[0][1]}")
                failures = [f"rank {r}: {row[0]}" for r, row in enumerate(rows) if row[0]]
                assert not failures, f"{tag}: " + "; ".join(failures)
    finally:
        stack.close()
        torch.cuda.synchronize()
        torch.set_float32_matmul_precision(precision)


@pytest.mark.parametrize("past", (2048, 65520), ids=lambda past: f"P{past}")
def test_nvfp4_single_layer(tp16: Tp16Context, past: int) -> None:
    _run_case(tp16, ("nvfp4",), 0, "attn", (past,))


@pytest.mark.parametrize("past", (2048, 19456), ids=lambda past: f"P{past}")
def test_nvfp4_after_mxfp8_layers(tp16: Tp16Context, past: int) -> None:
    """MXFP8 and NVFP4 layers alternating in one call, the ring carrying the lookahead residual."""

    _run_case(tp16, ("mxfp8", "nvfp4", "mxfp8", "nvfp4"), 2, "attn", (past,))


@pytest.mark.parametrize("past", (2048, 19456), ids=lambda past: f"P{past}")
def test_nvfp4_ffn_chain(tp16: Tp16Context, past: int) -> None:
    """The served model's chain under the runtime's lookahead source: a dense-FFN-form layer followed by three NVFP4
    layers, lookahead distance 2 over the ring of MoE ``residual_out`` rows."""

    _run_case(tp16, ("dense", "nvfp4", "nvfp4", "nvfp4"), 2, "ffn", (past,))


def test_nvfp4_consecutive_calls(tp16: Tp16Context) -> None:
    """Two calls of one planned two-layer NVFP4 stack with different inputs at histories 2048 and 2053 (five rows
    accepted between the verify steps), under the runtime's lookahead source."""

    _run_case(tp16, ("nvfp4", "nvfp4"), 2, "ffn", (2048, 2053))


def _eager_digests(tp16: Tp16Context, formats: tuple[str, ...], lookahead: int, source: str, past: int,
                   index_rank: int) -> dict[str, str]:
    """Digests of the outputs, the ring and every layer's caches after one eager call of the stack planned with
    ``index_rank``; a process's weights, inputs and caches are those of its logical rank."""

    dev = tp16.device
    role = (tp16.rank - index_rank) % WORLD_SIZE
    n, slots = len(formats), lookahead + 1
    ffn = source == "ffn" and lookahead > 0
    stack, _ = _plan(tp16, formats, lookahead, source, cache_capacity_for(past), index_rank=index_rank)
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"ia_moe_q8_stack index_rank={index_rank}"):
            steps = [make_indexer_attention_step_inputs(role, dev, past=past, seed=STEP_SEED + 97 * i + past,
                                                        tokens=TOKENS) for i in range(n)]
            caches = [{k: getattr(st, k) for k in _CACHES} for st in steps]
            ring = [_bf16((TOKENS, HIDDEN), make_generator(dev, RING_SEED + k), 1.0) for k in range(slots)]
            call = _call_inputs(dev, past)
            out, aux = _outputs(dev, ffn)
            capture = {"aux": [aux], "aux_layers": (FIRST_LAYER + n - 2,)} if aux is not None else {}
            torch.cuda.synchronize()
            dist.barrier()
            stack.run(call["x"], call["residual"], past=call["past"], positions=call["positions"], rope=steps[0].rope,
                      ring=ring, caches=caches, idx_force_begin=IDX_FORCE_BEGIN, idx_force_end=IDX_FORCE_END,
                      **out, **capture)
            torch.cuda.synchronize()
            dist.barrier()
            digests = {name: tensor_digest(out[name]) for name in _OUTPUTS}
            digests.update({f"ring[{k}]": tensor_digest(t) for k, t in enumerate(ring)})
            digests.update({f"layer {FIRST_LAYER + i} {k}": tensor_digest(v)
                            for i, c in enumerate(caches) for k, v in c.items() if v is not None})
            return digests
    finally:
        stack.close()
        torch.cuda.synchronize()


def test_nvfp4_index_rank(tp16: Tp16Context) -> None:
    """The served model's chain planned with the indexer on each process of ``INDEX_RANKS``: every logical rank holds
    byte-identical outputs, ring and caches, so a process's role follows its logical rank alone."""

    formats, lookahead, source, past = ("dense", "nvfp4", "nvfp4", "nvfp4"), 2, "ffn", 2048
    runs = []
    for index_rank in INDEX_RANKS:
        local = _eager_digests(tp16, formats, lookahead, source, past, index_rank)
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local)
        # by logical rank: logical rank l ran on process (l + index_rank) % 16
        runs.append([gathered[(l + index_rank) % WORLD_SIZE] for l in range(WORLD_SIZE)])
    base = runs[0]
    failures = [f"index_rank {r}, logical rank {l}: {name}"
                for r, run in zip(INDEX_RANKS[1:], runs[1:]) for l in range(WORLD_SIZE)
                for name in sorted(set(base[l]) | set(run[l])) if base[l].get(name) != run[l].get(name)]
    assert not failures, f"outputs differ from index_rank {INDEX_RANKS[0]}: " + "; ".join(failures[:20])
