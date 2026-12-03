"""The eight-rank DCP8 + TP8 sparse-layer stack (``ia_moe_q8_dcp8``) against an independent torch reference on 8 SM103
GPUs.

Two stacks are planned once per module (one per lookahead source); every case runs one or two consecutive verify steps
of one of them on synthetic inputs, and every layer of every call is checked on every rank against
``ia_moe_q8_dcp8_reference`` (FP32 / FP64 torch on the same quantized weights, no module call) evaluated on that layer's
own inputs. The module returns only the last layer's outputs; the per-layer selection, intermediates and outputs are
read from this rank's arenas of the layers' pool slots through ``ia_moe_q8_dcp8_inspection`` (a host-only test extension
over the production ABI headers; the arena of a layer is the one named by the argument blob the module launched it
with). Each layer has its own pool slot (``arena_pool`` = the layer count), so after a call every slot holds its
layer's records.

Per layer and rank:

* index half (the block selection of the layer), in two steps, because the FP32 accumulation order of the index
  projection is the kernel's own: (1) the index input image equals the MXFP8 rule on the host-side input row
  bitwise (the ring row ``lookahead_distance`` layers back, or the FP32 sum ``x + r`` of the layer's own inputs without
  lookahead); the kernel's index projection rows equal the BF16 rounding of the exact FP64 projection of that image,
  or differ by one BF16 unit at a rounding midpoint within the FP32 accumulation band (a certified flip); the index Q
  records of the rank's two heads equal the NVFP4 codec of norm + RoPE of the kernel's projection rows bitwise (the
  whole Q bank identical on all ranks); (2) the selection of every token is computed from the exact FP64 scores of
  that Q image against the layer's index cache after the call (top-128 under (key descending, block id ascending)
  with the forced window, or every visible block in the dense branch) and the kernel's selection records must equal
  it exactly: the per-rank counts, the visible-block count, this rank's ascending local slots and the epoch tags, and
  the union of all ranks' slot lists equals the reference set. The step's raw index K rows in the ring and the
  owner's compressed block (when the step completes one) are bitwise against the torch emulation; every other index
  cache row is untouched;
* attention half, end to end: the layer's attention output row (the all-gather records of every owner, epoch-tagged;
  for the last layer also the ``attn_out`` tensor) within a relative L2 error of 3% of the exact-softmax golden and
  0.3% of the emulation of the kernel's DCP8 item numerics, both on the reference selection; the step's K rows in the
  block-sharded caches equal the golden's E4M3 rows except at most 8 elements per layer one E4M3 code apart; every
  other K row untouched; the attention residual (``ring`` under the source ``attn``, the capture rows under ``ffn``)
  equals ``BF16(x + r)`` exactly. The emulation rounds every rank's output projection partial to BF16, as the
  module's reduce-scatter records carry it before the row owner's FP32 sum and its one BF16 rounding: without that
  rounding the emulation sat 0.26-0.28% off the kernel at every history (P = 0 included); with it, 0-0.17%, the
  rest being E4M3 / MXFP8 rounding flips that a one-unit difference upstream (the golden's own Q / K rows) can move;
* attention half, stage by stage, each stage on the kernel's own values of its inputs, so that a defect confined to
  one item (one token, one split of eight blocks, one head group) is caught where it happens: the Q all-gather rows
  (identical on all ranks; the rank's heads at most 16 elements per layer off the golden's, each one E4M3 step or
  both subnormal); every item of the rank's heads (the PV records of every token, global split slot and head: BF16
  output and log2-sum-exp, epoch-tagged) against the exact item on the kernel's Q rows and K rows, every element
  certified (the BF16 rounding of a value within 2^-18 of the element's mass of the exact output; a row may take one
  or two of its probabilities on the other side of an E4M3 rounding boundary within 2^-16 of p) and the
  log2-sum-exp within 2^-16 relative; the COMBINE output image (MXFP8 codes and scales) against the exact merge of
  the kernel's items, certified the same way; the rank's output projection partial (the reduce-scatter records)
  against the exact product of the kernel's O image with Wo, certified; and the owner's slice of the row bitwise the
  BF16 rounding of the FP32 sum, in rank order, of the eight partials it received;
* MoE half (NVFP4 routed experts, or the MXFP8 form of a dense FFN with four experts), in two levels as the module's
  precision gate: (1) the kernel's norm statistic within 8 FP32 ulps of torch's, and its routed and shared expert
  activations of the rank's slice within 3 BF16 units of max(|h|, |gate|, |up|) of the exact ones (their FP32
  accumulation order may move a BF16 rounding of gate / up / h); (2) the hidden row (the all-gather packets of every
  owner; for the last layer the ``hidden_states`` tensor, which the packets must equal) against the reference evaluated
  on the kernel's own statistic and activations, within 8 BF16 units in the last place of its addends per element, at
  most one element in a thousand more than one unit apart and a relative L2 error of 2 x 10^-3 per row (the addends
  of an element: the weighted expert rows, their sum and the shared row);
  ``residual_out`` (the ring under ``ffn``, the tensor for the last layer) and the last layer's ``route_ids`` exact;
  the last layer's ``output`` within the same gate.

The next layer's reference inputs are the kernel's values of the previous layer (each checked above), so every layer is
compared on exactly its own inputs. The cases cover the dense branch (every token sees at most 128 blocks) and the
histories that cross it, the distributed top-128 selection at 4K, 64K, 128K and 1M (the last one with the selection of a
rank's slots split in two halves), exact score ties (index caches of a few distinct rows, and an all-zero cache) decided
by the block id (every such case must cut a group of equal keys at the 128th block), several forced windows, the block /
rank / local slot boundaries of the block-sharded caches (16-token blocks on rank ``b % 8`` at local slot ``b // 8``),
both lookahead sources and two consecutive steps on the same caches. A last test fails ``plan()`` on one rank only and
checks that every rank raises together.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    E4M3_SCALE_HIGH,
    E4M3_SCALE_LOW,
    HIDDEN,
    TOKENS,
    Tp16Context,
    _bf16,
    _byte_range,
    _e4m3_bytes,
    _random_bytes,
    deadline,
    make_dense_ffn_moe_weights,
    make_generator,
    make_indexer_attention_weights,
    make_moe_nvfp4_weights,
    make_rope_table,
)
from tests.inference.high_tps.msa_v2.conftest import require_world
from tests.inference.high_tps.msa_v2.ia_moe_q8_dcp8_inspection import ArgumentRecorder, LayerArenas, extension
from tests.inference.high_tps.msa_v2.ia_moe_q8_dcp8_reference import (
    BLOCK_TOKENS,
    HEADS,
    TAIL_ROWS,
    attention_items,
    attention_rows,
    combine_items,
    compress_block,
    force_plan,
    gemma_norm,
    index_head_rows,
    moe_reference,
    mx_codes,
    mx_dequant,
    mx_image,
    norm_factor,
    nvfp4_decode,
    nvfp4_encode,
    select_blocks,
    selection_keys,
    selection_records,
    split_blocks,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

WORLD = 8
# One plan per stack serves every history of the cases: up to 1M rows (past_max + 8 <= cache_capacity).
CACHE_CAPACITY = 1048576 + 128
PAST_MAX = CACHE_CAPACITY - TOKENS
LOOKAHEAD = 2
INDEX_HEADS_PER_RANK = 2
INDEX_DIM = 128
PLAN_DEADLINE_SECONDS = 1200.0  # first plan of a session: the module's JIT build
KERNEL_DEADLINE_SECONDS = 30.0  # one call: a persistent kernel that does not finish in 30 s is deadlocked
CASE_DEADLINE_SECONDS = 300.0  # one case with its reference checks

# Precision gates of the module's contract.
ATTN_MAX_REL = 0.03  # attention row vs the exact-softmax golden (relative L2 over the layer's [8, 7168] rows)
ATTN_MAX_REL_ITEMS = 0.003  # attention row vs the emulation of the kernel's DCP8 item numerics (measured <= 0.17%)
K_ROW_MAX_DIFFS = 8  # step K rows: elements per layer that may sit one E4M3 code off the golden (projection order)
Q_ROW_MAX_DIFFS = 16  # query rows of a rank's heads (32768 elements): elements per layer off the golden (same)
MOE_MAX_ULPS = 8.0  # BF16 units in the last place (of the addends) per element of the hidden / output rows
MOE_MAX_FRAC = 1.0e-3  # fraction of elements more than one unit apart
MOE_MAX_REL = 2.0e-3  # relative L2 error of the hidden / output rows per row
MOE_RS_MAX_ULPS = 8.0  # FP32 ulps between the kernel's MoE norm statistic and torch's (summation order)
MOE_ACT_MAX_ULPS = 3.0  # BF16 ulps of max(|h|, |gate|, |up|) between the kernel's expert activations and the exact ones
PROJ_BAND = 2.0 ** -16  # index projection: FP32 accumulation band (relative to the row's absolute product mass)
ITEM_BAND = 2.0 ** -18  # attention items / COMBINE / OPROJ: FP32 band of a certified BF16 rounding (relative to mass)
P_BAND = 2.0 ** -16  # attention items: FP32 band of a certified E4M3 rounding of a probability (relative to p)
LSE_TOL = 2.0 ** -16  # attention items: log2-sum-exp tolerance relative to max(1, |lse|)
P_FLIP_SEARCH = 6  # attention items: at most this many near-boundary probabilities of a row are searched in pairs

IA_WEIGHT_SEED = 6101
MOE_WEIGHT_SEED = 6201
STEP_SEED = 6301
CACHE_SEED = 6401
TIE_ROWS_PER_KEY = 6  # tied index caches: on average six visible blocks share each distinct compressed row
FAILURE_RANK = 3  # the rank whose plan argument is wrong in the plan failure test
ITEM_CTAS = 136  # attention item CTAs per round: a rank with more items runs a second item round
SPLIT_BLOCKS = 8  # selected blocks per attention item (one local split of a token)
FAILURE_CAPACITY = 4096 + 128
FAILURE_PAST = 2048

_MAKERS = {"nvfp4": make_moe_nvfp4_weights, "dense": make_dense_ffn_moe_weights}
_checked = [0]  # checks summed over the ranks, reported after the module


@dataclass(frozen=True)
class StackSpec:
    """A planned stack: the lookahead source, the call's first layer and per layer its MoE form and index lookahead."""

    source: str
    first_layer: int
    forms: tuple[str, ...]
    looks: tuple[int, ...]
    aux_layers: tuple[int, ...] = ()


@dataclass(frozen=True)
class Case:
    """Consecutive verify steps at histories ``pasts`` on the same ring and caches, with the index cache content
    ``index`` (``random``, ``ties``: few distinct compressed rows, ``zero``) and the forced window ``force``."""

    pasts: tuple[int, ...]
    index: str
    force: tuple[int, int]

    @property
    def label(self) -> str:
        return f"P{'-'.join(map(str, self.pasts))}-{self.index}-f{self.force[0]}e{self.force[1]}"


# Lookahead source attn: an NVFP4 layer followed by the dense-FFN form; both layers index with lookahead (the first
# from the call's index-only kernel, the second inside the first layer's attention kernel).
ATTN_STACK = StackSpec(source="attn", first_layer=2, forms=("nvfp4", "dense"), looks=(1, 1))
# Lookahead source ffn, the served model's start: a dense-FFN layer without lookahead, then NVFP4 layers whose index
# reads the MoE residual two layers back (the last one the residual its own call wrote); capture rows after the first
# and the last layer.
FFN_STACK = StackSpec(source="ffn", first_layer=2, forms=("dense", "nvfp4", "nvfp4"), looks=(0, 1, 1),
                      aux_layers=(2, 4))

ATTN_CASES = (
    Case((0,), "random", (1, 9)),  # the first step: one visible block
    Case((2040,), "random", (1, 9)),  # the last history of the dense branch (P + 8 <= 128 blocks)
    Case((2041,), "ties", (1, 9)),  # tokens 0..6 dense, token 7 sees 129 blocks
    Case((2048,), "ties", (0, 1)),  # every token sees 129 blocks; the smallest forced window
    Case((4092, 4097), "ties", (0, 1)),  # rows cross block 255 -> 256 (rank 7 -> 0, local slot 31 -> 32), then +5 rows
    Case((65528,), "zero", (1, 9)),  # every score equal; the step completes block 4095 with its last row
    Case((131068,), "ties", (1, 9)),  # the 128K boundary: block 8191 -> 8192 (local slot 1023 -> 1024)
    Case((131072,), "random", (64, 64)),  # a forced window of 128 blocks: nothing is selected by score
    Case((131070,), "random", (1, 9)),  # 128K random scores: 118 blocks selected by score over the eight ranks
    Case((1048572,), "ties", (1, 9)),  # 1M: 8192 local slots per rank, the selection split in two halves
)
FFN_CASES = (
    Case((2040,), "random", (1, 9)),
    Case((2048,), "ties", (1, 9)),
    Case((4092, 4100), "random", (3, 5)),
    Case((131068,), "ties", (1, 9)),
    Case((1048572,), "zero", (1, 9)),
)


class _Checks:
    """The checks of one case on this rank; the verdict is collective (every rank judges the gathered failures)."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.count = 0
        self.failures: list[str] = []
        self.stats: dict[str, object] = {}
        self.tie_cuts = 0  # tokens whose top-128 cut fell inside a group of equal keys (the block id decides)

    def note(self, key: str, value: object) -> None:
        """A measured value printed with the verdict (rank 0)."""

        self.stats[key] = value

    def check(self, ok: bool, what: str) -> None:
        self.count += 1
        if not ok:
            self.failures.append(what)

    def verdict(self) -> int:
        rows: list[tuple[int, list[str]] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(rows, (self.count, self.failures))
        total = sum(row[0] for row in rows)
        _checked[0] += total
        failures = [f"rank {r}: {f}" for r, row in enumerate(rows) for f in row[1]]
        if dist.get_rank() == 0 and self.stats:
            print(f"{self.label}: rank 0 measures {self.stats}")
        assert not failures, f"{self.label}: {len(failures)} of {total} checks failed: " + "; ".join(failures[:24])
        return total


def _same_on_all_ranks(t: torch.Tensor) -> bool:
    gathered = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, t.contiguous())
    return all(torch.equal(gathered[0], g) for g in gathered[1:])


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    gathered = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, t.contiguous())
    return gathered


def _ulps(got: torch.Tensor, ref: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """|got - ref| in BF16 units in the last place of max(|got|, |ref|, |scale|)."""

    g, r = got.float(), ref.float()
    mag = torch.maximum(torch.maximum(g.abs(), r.abs()), scale.float().abs()).clamp_min(2.0 ** -126)
    return (g - r).abs() / torch.exp2(torch.floor(torch.log2(mag)) - 7)


# ------------------------------------------------------------------------------ the module's interface (one place)
@dataclass
class _Planned:
    spec: StackSpec
    stack: object
    recorder: ArgumentRecorder
    weights: list[tuple[dict, dict]]
    rope: torch.Tensor
    past: torch.Tensor  # the int32 [1] device word of the committed rows


def _plan_stack(ctx: Tp16Context, spec: StackSpec) -> _Planned:
    """Plan the stack of ``spec`` on synthetic weights (every layer its own arena pool slot) and route its argument
    blobs through a recorder."""

    from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import IaMoeStackDecodeTp8Wrapper

    dev = ctx.device
    weights, layers = [], []
    for i, (form, look) in enumerate(zip(spec.forms, spec.looks)):
        layer = spec.first_layer + i
        ia_w = make_indexer_attention_weights(ctx.rank, dev, seed=IA_WEIGHT_SEED + 100 * layer, world_size=WORLD)
        moe_w = _MAKERS[form](dev, seed=MOE_WEIGHT_SEED + 100 * layer, rank=ctx.rank, world_size=WORLD)
        weights.append((ia_w, moe_w))
        layers.append({**ia_w, **moe_w, "idx_lookahead": look})
    stack = IaMoeStackDecodeTp8Wrapper()
    stack.plan(rank=ctx.rank, world_size=WORLD, device=dev, cache_capacity=CACHE_CAPACITY, layers=layers,
               first_layer=spec.first_layer, lookahead_distance=LOOKAHEAD, lookahead_source=spec.source,
               arena_pool=len(layers))
    recorder = ArgumentRecorder(stack._ext)
    stack._ext = recorder
    past = torch.zeros((1,), dtype=torch.int32, device=dev)
    return _Planned(spec, stack, recorder, weights, make_rope_table(PAST_MAX + TOKENS, dev), past)


def _local_blocks() -> int:
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import local_blocks

    return local_blocks(CACHE_CAPACITY)


def _run_stack(planned: _Planned, x: torch.Tensor, residual: torch.Tensor, past: int, ring: list, caches: list,
               out: dict, force: tuple[int, int]) -> None:
    """One call of the planned stack at history ``past`` (outputs into ``out``, capture rows ``out["aux"]``)."""

    planned.past.fill_(past)
    positions = torch.arange(past, past + TOKENS, dtype=torch.int64, device=x.device)
    aux = {"aux": out["aux"], "aux_layers": planned.spec.aux_layers} if planned.spec.aux_layers else {}
    planned.recorder.clear()
    planned.stack.run(x, residual, past=planned.past, past_max=PAST_MAX, positions=positions, rope=planned.rope,
                      ring=ring, caches=caches, idx_force_begin=force[0], idx_force_end=force[1],
                      hidden_states=out["hidden_states"], residual_out=out["residual_out"], output=out["output"],
                      route_ids=out["route_ids"], attn_out=out["attn_out"], **aux)


# --------------------------------------------------------------------------------------------------- the inputs
def _make_caches(ctx: Tp16Context, layers: int, index: str, past: int) -> list[dict]:
    """Every layer's block-sharded caches on this rank: random E4M3 K rows, the index cache content ``index`` (the
    global block ``b`` lives at local slot ``b // 8`` of rank ``b % 8``; ``ties``: as many distinct compressed rows as
    a sixth of the blocks visible at history ``past``) and a random raw-key ring (identical on every rank, as the
    replicated index K head writes it)."""

    dev, blocks = ctx.device, _local_blocks()
    caches = []
    for i in range(layers):
        local = make_generator(dev, CACHE_SEED + 100 * i + 1000 + ctx.rank)
        shared = make_generator(dev, CACHE_SEED + 100 * i)
        if index == "random":
            codes = _random_bytes((blocks, 4, INDEX_DIM // 2), local)
            scales = _byte_range((blocks, 4, INDEX_DIM // 16), local, E4M3_SCALE_LOW, E4M3_SCALE_HIGH)
        elif index == "ties":
            kinds = max(8, ((past + TOKENS + BLOCK_TOKENS - 1) // BLOCK_TOKENS) // TIE_ROWS_PER_KEY)
            pool_codes = _random_bytes((kinds, 4, INDEX_DIM // 2), shared)
            pool_scales = _byte_range((kinds, 4, INDEX_DIM // 16), shared, E4M3_SCALE_LOW, E4M3_SCALE_HIGH)
            kind = torch.randint(0, kinds, (blocks, WORLD), generator=shared, device=dev)[:, ctx.rank]
            codes, scales = pool_codes[kind].contiguous(), pool_scales[kind].contiguous()
        else:
            codes = torch.zeros((blocks, 4, INDEX_DIM // 2), dtype=torch.uint8, device=dev)
            scales = torch.zeros((blocks, 4, INDEX_DIM // 16), dtype=torch.uint8, device=dev)
        caches.append({
            "cache": _e4m3_bytes((blocks * BLOCK_TOKENS, 1, 256), local, 1.0),
            "idx_cache": codes,
            "idx_cache_scales": scales,
            "idx_tail": _bf16((TAIL_ROWS, INDEX_DIM), shared, 0.35),
        })
    return caches


def _outputs(dev: torch.device, aux: int) -> dict:
    bf16 = {"dtype": torch.bfloat16, "device": dev}
    out = {n: torch.zeros((TOKENS, HIDDEN), **bf16) for n in ("hidden_states", "residual_out", "output", "attn_out")}
    out["route_ids"] = torch.zeros((TOKENS, 4), dtype=torch.int32, device=dev)
    out["aux"] = [torch.zeros((TOKENS, HIDDEN), **bf16) for _ in range(aux)]
    return out


def _clone_caches(caches: list[dict]) -> list[dict]:
    return [{k: v.clone() for k, v in c.items()} for c in caches]


# ---------------------------------------------------------------------------------------------------- the checks
def _global_blocks(local: torch.Tensor, blocks: int, *shape: int) -> torch.Tensor:
    """The block-sharded cache of every rank as one global tensor of ``shape`` (block-major: local slot ``j`` of rank
    ``r`` holds the global block ``8 j + r``)."""

    parts = _gather(local)
    return torch.stack([p.reshape(blocks, -1) for p in parts], 1).reshape(*shape)


def _check_index(ck: _Checks, ctx: Tp16Context, arenas: LayerArenas, epoch: int, ia_w: dict, x_idx: torch.Tensor,
                 past: int, rope: torch.Tensor, before: dict, after: dict, force: tuple[int, int], tag: str):
    """The index half of one layer (module docstring); returns the reference selection (ascending global block ids)
    of every token."""

    rank, blocks = ctx.rank, _local_blocks()
    # (1) the index input image and the projection rows
    codes, scales = arenas.index_image()
    ref_codes, ref_scales = mx_image(gemma_norm(x_idx, ia_w["input_gamma"]))
    for t in range(TOKENS):
        ck.check(torch.equal(codes[t], ref_codes[t]) and torch.equal(scales[t], ref_scales[t]),
                 f"{tag} token {t}: index input image differs from the MXFP8 rule on the input row")
    xq = mx_dequant(ref_codes, ref_scales).double()
    w = mx_dequant(torch.cat([ia_w["idx_wq"], ia_w["idx_wk"]]),
                   torch.cat([ia_w["idx_wq_scales"], ia_w["idx_wk_scales"]]))
    exact = xq @ w.double().T
    ref_proj = exact.float().to(torch.bfloat16)
    proj = arenas.index_projection()
    mass = xq.abs() @ w.double().abs().T
    for t in range(TOKENS):
        miss = proj[t] != ref_proj[t]
        ok = True
        if bool(miss.any()):
            got, ref = proj[t][miss].double(), ref_proj[t][miss].double()
            band = ((exact[t][miss] - (got + ref) / 2).abs() / (mass[t][miss] * PROJ_BAND)).max().item()
            ok = bool(((got - ref).abs() <= ref.abs() * 2.0 ** -7).all()) and band <= 1.0
        ck.check(ok, f"{tag} token {t}: index projection misses {int(miss.sum())} not certified")
    q_cols = INDEX_HEADS_PER_RANK * INDEX_DIM
    ck.check(_same_on_all_ranks(proj[:, q_cols:]), f"{tag}: index K projection rows differ across ranks")
    # the Q records of this rank's heads, from the kernel's projection rows
    cos, sin = rope[past:past + TOKENS, :32], rope[past:past + TOKENS, 32:]
    q_rows = proj[:, :q_cols].float().view(TOKENS, INDEX_HEADS_PER_RANK, INDEX_DIM).permute(1, 0, 2)
    q_rows = q_rows.reshape(-1, INDEX_DIM)  # (head, token) order
    q_ref = index_head_rows(q_rows, ia_w["idx_q_gamma"], cos.repeat(INDEX_HEADS_PER_RANK, 1),
                            sin.repeat(INDEX_HEADS_PER_RANK, 1))
    q_codes_ref, q_scales_ref = nvfp4_encode(q_ref)
    bank_codes, bank_scales, bank_tags = arenas.index_q_records(epoch)
    ck.check(bool((bank_tags == epoch).all()), f"{tag}: index Q records do not all carry epoch {epoch}")
    for h in range(INDEX_HEADS_PER_RANK):
        for t in range(TOKENS):
            m = t * 16 + INDEX_HEADS_PER_RANK * rank + h
            ck.check(torch.equal(bank_codes[m], q_codes_ref[h * TOKENS + t])
                     and torch.equal(bank_scales[m], q_scales_ref[h * TOKENS + t]),
                     f"{tag} token {t} head {h}: index Q image differs from the codec of the projection row")
    ck.check(_same_on_all_ranks(torch.cat([bank_codes, bank_scales], 1)), f"{tag}: index Q banks differ across ranks")
    # the raw-key ring rows of the step and the owner's compression of a completed block
    k_rows = index_head_rows(proj[:, q_cols:].float(), ia_w["idx_k_gamma"], cos, sin).to(torch.bfloat16)
    tail, tail0 = after["idx_tail"], before["idx_tail"]
    written = {(past + t) % TAIL_ROWS for t in range(TOKENS)}
    for t in range(TOKENS):
        ck.check(torch.equal(tail[(past + t) % TAIL_ROWS], k_rows[t]), f"{tag} token {t}: raw index K row differs")
    keep = torch.tensor([r not in written for r in range(TAIL_ROWS)], device=tail.device)
    ck.check(torch.equal(tail[keep], tail0[keep]), f"{tag}: raw index K rows outside the step changed")
    changed = torch.zeros(blocks, dtype=torch.bool, device=tail.device)
    if past % BLOCK_TOKENS >= BLOCK_TOKENS - TOKENS:
        b = past // BLOCK_TOKENS
        ring_rows = torch.stack([tail[(BLOCK_TOKENS * b + k) % TAIL_ROWS] for k in range(BLOCK_TOKENS)]).float()
        c_codes, c_scales = compress_block(ring_rows, ia_w["idx_compress_query"].float())
        if b % WORLD == rank:
            changed[b // WORLD] = True
            ck.check(torch.equal(after["idx_cache"][b // WORLD], c_codes)
                     and torch.equal(after["idx_cache_scales"][b // WORLD], c_scales),
                     f"{tag}: compressed index block {b} differs from the emulation")
    ck.check(torch.equal(after["idx_cache"][~changed], before["idx_cache"][~changed])
             and torch.equal(after["idx_cache_scales"][~changed], before["idx_cache_scales"][~changed]),
             f"{tag}: index cache slots other than the completed block changed")
    # (2) the selection: exact scores of the Q image against the index cache after the call
    visible_all = (past + TOKENS + BLOCK_TOKENS - 1) // BLOCK_TOKENS
    keys = selection_keys(nvfp4_decode(bank_codes, bank_scales),
                          _global_blocks(after["idx_cache"], blocks, blocks * WORLD, 4, INDEX_DIM // 2),
                          _global_blocks(after["idx_cache_scales"], blocks, blocks * WORLD, 4, INDEX_DIM // 16),
                          visible_all)
    records = arenas.selection_records()
    n_rec, n_slots = records.shape[1], int(arenas.ia["sel_rec_slots"])
    lists, mine, split_ties = [], [], 0
    for t in range(TOKENS):
        visible = (past + t) // BLOCK_TOKENS + 1
        ids = select_blocks(keys[t], visible, *force)
        lists.append(ids)
        nb, ne, needed = force_plan(visible, *force)
        if visible > 128 and needed > 0:  # the cut falls inside a group of equal keys: the block ids decide
            cut = torch.sort(keys[t][nb:ne], descending=True).values[needed - 1]
            chosen = ids[(ids >= nb) & (ids < ne)]
            split_ties += int(int((keys[t][nb:ne] == cut).sum()) > int((keys[t][chosen] == cut).sum()))
        want = selection_records(ids.cpu(), rank, visible, epoch, n_rec, n_slots).to(records.device)
        ck.check(torch.equal(records[t], want), f"{tag} token {t}: selection records differ from the reference "
                 f"(counts / visible blocks / local slots / tags)")
        nloc = int(records[t, 0, 2]) & 0xFF
        slots = records[t, 1:, :3].contiguous().view(torch.int16).reshape(-1).long() & 0xFFFF
        mine.append((slots[:nloc] * WORLD + rank).tolist())
    ck.note(f"{tag} tokens whose top-128 cut splits a group of equal keys", split_ties)
    ck.tie_cuts += split_ties
    gathered: list[list[list[int]] | None] = [None] * WORLD
    dist.all_gather_object(gathered, mine)
    for t in range(TOKENS):
        union = sorted(b for r in range(WORLD) for b in gathered[r][t])
        ck.check(union == lists[t].tolist(), f"{tag} token {t}: the ranks' selected blocks differ from the reference "
                 f"top-128 ({len(union)} vs {lists[t].numel()} blocks)")
    # the attention items of every rank (a (token, split) block of SPLIT_BLOCKS selected blocks times the eight head
    # groups): the ranks whose items need a second round, and of those the ones whose second round takes their own head
    # group's items (at most one per block)
    items = [sum(WORLD * -(-int((lists[t] % WORLD == r).sum()) // SPLIT_BLOCKS) for t in range(TOKENS))
             for r in range(WORLD)]
    second = [r for r in range(WORLD) if items[r] > ITEM_CTAS]
    ck.note(f"{tag} ranks with a second item round (own-group)",
            (len(second), sum(items[r] - ITEM_CTAS <= items[r] // WORLD for r in second)))
    return lists


def _bf16_certified(got: torch.Tensor, exact: torch.Tensor, mass: torch.Tensor, band: float) -> torch.Tensor:
    """Per element: the kernel's BF16 value ``got`` is the BF16 rounding of a value within ``band`` x ``mass`` of the
    exact one (the kernel's FP32 accumulation order), i.e. lies between the roundings of exact -/+ band x mass."""

    d = band * mass
    g = got.float()
    return (g >= (exact - d).float().to(torch.bfloat16).float()) & (g <= (exact + d).float().to(torch.bfloat16).float())


def _band_needed(got: torch.Tensor, exact: torch.Tensor, mass: torch.Tensor) -> float:
    """The largest distance, in units of the element's mass, from the exact value to the rounding interval of the
    kernel's BF16 value (0 where the exact value rounds to it): the accumulation band the kernel actually used."""

    g = got.float().double()
    a = g.abs().clamp_min(2.0 ** -126)
    top = torch.exp2(torch.floor(torch.log2(a)))
    half = top * 2.0 ** -8  # half a unit; toward zero half of that at a power of two
    below = torch.where(a == top, half / 2, half)
    lo = torch.where(g >= 0, g - below, g - half)
    hi = torch.where(g >= 0, g + half, g + below)
    gap = torch.maximum(lo - exact, exact - hi).clamp_min(0.0)
    return float(gap.div(mass.clamp_min(1e-300)).max())


def _uncertified(got: torch.Tensor, exact: torch.Tensor, mass: torch.Tensor, ok: torch.Tensor) -> str:
    """The first element that ``_bf16_certified`` rejects: index, kernel and exact values, the distance of the exact
    value from the kernel's value in units of its mass."""

    bad = (~ok).nonzero()
    if bad.numel() == 0:
        return ""
    i = tuple(bad[0].tolist())
    g, e, m = float(got[i]), float(exact[i]), float(mass[i])
    return f"; first {i}: kernel {g!r}, exact {e!r}, |exact - kernel| / mass {abs(e - g) / m:.2e}"


def _certify_item_rows(got: torch.Tensor, it: dict) -> tuple[torch.Tensor, int, float]:
    """The rows (split slot, head) [S, 16] of a token's items that are certified: every element of the kernel's BF16
    output ``got`` [S, 16, 192] certified (``ITEM_BAND``) against the exact item output, as computed or with one or two
    of the row's probabilities on the other side of an E4M3 rounding boundary within ``P_BAND`` of p (the kernel's FP32
    scores and exp2 may round a probability the other way). Returns the row mask, the number of rows certified that
    way and the band the certified rows needed."""

    ok = _bf16_certified(got, it["out"], it["mass"], ITEM_BAND).all(-1)
    needed = _band_needed(got[ok], it["out"][ok], it["mass"][ok]) if bool(ok.any()) else 0.0
    p, pq = it["p"], it["pq"]
    dn = (p * (1.0 - P_BAND)).to(torch.float8_e4m3fn).float()
    up = (p * (1.0 + P_BAND)).to(torch.float8_e4m3fn).float()
    alt = torch.where(dn != pq, dn, up)
    flipped = 0
    for s, h in (~ok).nonzero().tolist():
        keys = (alt[s, h] != pq[s, h]).nonzero()[:, 0].tolist()
        trials = [[k] for k in keys]
        if len(keys) <= P_FLIP_SEARCH:
            trials += [[a, b] for i, a in enumerate(keys) for b in keys[i + 1:]]
        for trial in trials:
            d = (alt[s, h, trial] - pq[s, h, trial]).double()
            v = it["v"][s, trial]
            out = (it["o"][s, h] + (d[:, None] * v).sum(0)) / it["l"][s, h]
            mass = it["mass"][s, h] + (d.abs()[:, None] * v.abs()).sum(0) / it["l"][s, h]
            if bool(_bf16_certified(got[s, h], out, mass, ITEM_BAND).all()):
                ok[s, h] = True
                flipped += 1
                needed = max(needed, _band_needed(got[s, h], out, mass))
                break
    return ok, flipped, needed


def _certify_o_image(codes: torch.Tensor, scales: torch.Tensor, exact: torch.Tensor,
                     mass: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The kernel's MXFP8 image of a token's head outputs (codes [3072], scale bytes [96]) against the exact COMBINE
    of the kernel's items (``exact`` / ``mass`` [3072]), with the kernel's FP32 merge allowed to move each value by
    ``ITEM_BAND`` x mass before its BF16 rounding: per group the scale lies between those of the smallest and the
    largest group maximum so reachable, and per element the decoded code between the E4M3 roundings (under the
    kernel's scale) of the lowest and the highest BF16 value so reachable. Returns the element and group masks and the
    number of codes that differ from the image of the BF16 rounding of the exact values."""

    d = ITEM_BAND * mass
    lo = (exact - d).float().to(torch.bfloat16).float()[None]
    hi = (exact + d).float().to(torch.bfloat16).float()[None]
    ref_codes, _ = mx_image(exact.float().to(torch.bfloat16).float()[None])
    a_hi = torch.maximum(lo.abs(), hi.abs())
    a_lo = torch.where(lo * hi <= 0, torch.zeros_like(lo), torch.minimum(lo.abs(), hi.abs()))
    s = scales[None]
    group_ok = ((s >= mx_image(a_lo)[1]) & (s <= mx_image(a_hi)[1]))[0]
    value = mx_dequant(codes[None], s)
    code_ok = ((value >= mx_dequant(mx_codes(lo, s), s)) & (value <= mx_dequant(mx_codes(hi, s), s)))[0]
    return code_ok, group_ok, int((codes != ref_codes[0]).sum())


def _check_attention_stages(ck: _Checks, ctx: Tp16Context, arenas: LayerArenas, epoch: int, ia_w: dict, past: int,
                            k_global: torch.Tensor, lists, qn: torch.Tensor, rows: torch.Tensor, tag: str) -> None:
    """The attention half stage by stage, each stage on the kernel's own values of its inputs: the Q all-gather rows,
    the items (PV records) of this rank's heads, the COMBINE output image, the rank's output projection partial (the
    reduce-scatter records) and the row owner's sum (module docstring)."""

    rank = ctx.rank
    # the Q rows every item reads: this rank's heads against the golden's E4M3 rows (projection order)
    q_codes, q_tags = arenas.query_rows()
    ck.check(bool((q_tags == epoch).all()), f"{tag}: attention Q all-gather records without epoch {epoch}")
    ck.check(_same_on_all_ranks(q_codes), f"{tag}: attention Q all-gather rows differ across ranks")
    q_mine = q_codes[:, HEADS * rank:HEADS * (rank + 1)].contiguous()
    q = q_mine.view(torch.float8_e4m3fn).float()
    q_diffs = int((q_mine != qn.to(torch.float8_e4m3fn).view(torch.uint8)).sum())
    # one E4M3 step apart, or both in the subnormal range (steps of 2^-9, where one BF16 unit of a RoPE input of
    # magnitude ~1 is several steps)
    big = torch.maximum(q.abs(), qn.abs())
    step = torch.exp2(torch.floor(torch.log2(big.clamp_min(2.0 ** -6))) - 3)
    q_ok = ((q - qn).abs() <= step) | (big < 2.0 ** -6)
    first = (~q_ok).nonzero()[:1].tolist()
    ck.check(bool(q_ok.all()) and q_diffs <= Q_ROW_MAX_DIFFS,
             f"{tag}: query rows {q_diffs} elements off the golden (> {Q_ROW_MAX_DIFFS}) or {int((~q_ok).sum())} "
             f"more than one E4M3 step, first {first}: {[(float(q[tuple(i)]), float(qn[tuple(i)])) for i in first]}")
    # the items of this rank's heads (every owner's), from the kernel's Q rows and K rows
    values, lse_words, item_tags = arenas.item_records()
    image, image_scales, scale_words, o_tags = arenas.o_image()
    stats = {"item flips": 0, "probability flips": 0, "image flips": 0, "lse max": 0.0, "item band": 0.0}
    exact_o, mass_o = [], []
    for t in range(TOKENS):
        splits = split_blocks(lists[t])
        n = splits.shape[0]
        it = attention_items(q[t], k_global, splits, past + t)
        got, lse = values[t, :n].float(), lse_words[t, :n]
        ck.check(bool((item_tags[t, :n] == epoch).all()) and bool((lse == lse[..., :1]).all()),
                 f"{tag} token {t}: PV records without epoch {epoch} or with differing log2-sum-exp words")
        lse_err = ((lse[..., 0].double() - it["lse"]).abs() / it["lse"].abs().clamp_min(1.0)).max().item()
        stats["lse max"] = max(stats["lse max"], lse_err)
        ck.check(lse_err <= LSE_TOL, f"{tag} token {t}: item log2-sum-exp {lse_err:.2e} off (> {LSE_TOL:.2e})")
        rows_ok, flipped, needed = _certify_item_rows(got, it)
        stats["item band"] = max(stats["item band"], needed)
        stats["item flips"] += int((got != it["out"].float().to(torch.bfloat16).float()).sum())
        stats["probability flips"] += flipped
        bad = (~rows_ok).nonzero().tolist()
        ck.check(not bad, f"{tag} token {t}: {len(bad)} item rows (slot, head) not certified, first {bad[:4]}")
        v, mass = combine_items(got, lse[..., 0])
        exact_o.append(v.reshape(-1))
        mass_o.append(mass.reshape(-1))
    # the COMBINE output image, from the kernel's items
    ck.check(bool((o_tags == epoch).all()) and bool((scale_words == scale_words[..., :1]).all()),
             f"{tag}: O image records without epoch {epoch} or with differing scale words")
    xo = mx_dequant(image, image_scales).double()  # the kernel's O image, decoded
    for t in range(TOKENS):
        code_ok, group_ok, flips = _certify_o_image(image[t], image_scales[t], exact_o[t], mass_o[t])
        stats["image flips"] += flips
        ck.check(bool(code_ok.all()) and bool(group_ok.all()),
                 f"{tag} token {t}: O image {int((~code_ok).sum())} codes / {int((~group_ok).sum())} scales not "
                 f"certified{_uncertified(xo[t], exact_o[t], mass_o[t], code_ok)}")
    # the rank's output projection partial, from the kernel's O image: the reduce-scatter records of every owner
    wo = mx_dequant(ia_w["wo"], ia_w["wo_scales"]).double()
    exact, mass = xo @ wo.T, xo.abs() @ wo.abs().T
    rs, rs_tags, rs_pad = arenas.rs_records(epoch)
    ck.check(bool((rs_tags == epoch).all()) and bool((rs_pad == 0).all()),
             f"{tag}: reduce-scatter records without epoch {epoch} or with nonzero padding")
    part = torch.cat([o[rank] for o in _gather(rs)], -1)  # [tokens, 7168]
    part_ok = _bf16_certified(part, exact, mass, ITEM_BAND)
    stats["partial flips"] = int((part.float() != exact.float().to(torch.bfloat16).float()).sum())
    ck.check(bool(part_ok.all()), f"{tag}: {int((~part_ok).sum())} output projection partial elements not certified"
             f"{_uncertified(part, exact, mass, part_ok)}")
    # the owner's sum: the eight sources' BF16 partials in rank order from 0 in FP32, one BF16 rounding
    acc = torch.zeros(rs.shape[1:], dtype=torch.float32, device=rs.device)
    for src in range(WORLD):
        acc = acc + rs[src].float()
    cols = rows.shape[1] // WORLD
    ck.check(torch.equal(acc.to(torch.bfloat16), rows[:, cols * rank:cols * (rank + 1)]),
             f"{tag}: attention row slice of owner {rank} != BF16 of the FP32 sum of the reduce-scatter records")
    bands = (stats["item band"], _band_needed(part, exact, mass))
    ck.note(f"{tag} attention stages (Q diffs, item flips, P flips, lse rel, image flips, partial flips; bands needed)",
            (q_diffs, stats["item flips"], stats["probability flips"], float(f"{stats['lse max']:.2e}"),
             stats["image flips"], stats["partial flips"], tuple(float(f"{b:.1e}") for b in bands)))


def _check_attention(ck: _Checks, ctx: Tp16Context, arenas: LayerArenas, epoch: int, ia_w: dict, x_in, r_in,
                     past: int, rope: torch.Tensor, before: dict, after: dict, lists, attn_out,
                     tag: str) -> torch.Tensor:
    """The attention half of one layer (module docstring); returns the kernel's attention row."""

    rank, blocks = ctx.rank, _local_blocks()
    rows, tags, pad = arenas.attention_rows(epoch)
    ck.check(bool((tags == epoch).all()) and bool((pad == 0).all()),
             f"{tag}: attention all-gather records without epoch {epoch} or with nonzero padding")
    if attn_out is not None:
        ck.check(torch.equal(rows, attn_out), f"{tag}: attn_out differs from the attention all-gather records")
    ck.check(_same_on_all_ranks(rows), f"{tag}: attention rows differ across ranks")
    k_global = _global_blocks(after["cache"], blocks, blocks * WORLD * BLOCK_TOKENS, 256)  # row = position
    gold, gold_items, qn, kn = attention_rows(ia_w, x_in, r_in, past, rope, k_global, lists)
    _check_attention_stages(ck, ctx, arenas, epoch, ia_w, past, k_global, lists, qn, rows, tag)
    got = rows.float()
    rel = float((got - gold).norm() / gold.norm().clamp_min(1e-30))
    rel_items = float((got - gold_items).norm() / gold_items.norm().clamp_min(1e-30))
    ck.check(bool(torch.isfinite(got).all()), f"{tag}: attention rows not finite")
    ck.check(rel <= ATTN_MAX_REL, f"{tag}: attention rel L2 {rel:.4f} vs the exact golden > {ATTN_MAX_REL}")
    ck.check(rel_items <= ATTN_MAX_REL_ITEMS,
             f"{tag}: attention rel L2 {rel_items:.4f} vs the item emulation > {ATTN_MAX_REL_ITEMS}")
    # the step's K rows: one E4M3 code apart = adjacent codes of the same sign
    k_got = k_global[past:past + TOKENS].to(torch.int16)
    k_ref = kn.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int16)
    index_of = lambda b: torch.where(b >> 7 == 1, -(b & 0x7F), b & 0x7F)  # noqa: E731
    dist_codes = (index_of(k_got) - index_of(k_ref)).abs()
    diffs = int((k_got != k_ref).sum())
    for t in range(TOKENS):
        ck.check(int(dist_codes[t].max()) <= 1, f"{tag} token {t}: step K row more than one E4M3 code off the golden")
    ck.note(f"{tag} attention rel L2 (exact, items), K row diffs", (round(rel, 5), round(rel_items, 5), diffs))
    ck.check(diffs <= K_ROW_MAX_DIFFS, f"{tag}: {diffs} step K row elements off the golden (> {K_ROW_MAX_DIFFS})")
    own = torch.zeros(blocks * BLOCK_TOKENS, dtype=torch.bool, device=x_in.device)
    for p in range(past, past + TOKENS):
        b = p // BLOCK_TOKENS
        if b % WORLD == rank:
            own[(b // WORLD) * BLOCK_TOKENS + p % BLOCK_TOKENS] = True
    ck.check(torch.equal(after["cache"][~own], before["cache"][~own]), f"{tag}: K cache rows outside the step changed")
    return rows


def _moe_gate(ck: _Checks, name: str, got: torch.Tensor, ref: dict, scale: torch.Tensor, tag: str) -> None:
    u = _ulps(got, ref[name], scale)
    g, r = got.float(), ref[name].float()
    rel = (g - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)
    frac = float((u > 1).float().mean())
    ck.note(f"{tag} {name}", (round(float(u.max()), 2), round(frac, 6), float(f"{float(rel.max()):.3e}")))
    ck.check(bool(torch.isfinite(g).all()) and float(u.max()) <= MOE_MAX_ULPS and frac <= MOE_MAX_FRAC,
             f"{tag} {name}: max {float(u.max()):.1f} ulp, {100 * frac:.3f}% of the elements > 1 ulp")
    for t in range(TOKENS):
        ck.check(float(rel[t]) <= MOE_MAX_REL, f"{tag} {name} token {t}: rel L2 {float(rel[t]):.2e} > {MOE_MAX_REL}")


def _check_moe(ck: _Checks, arenas: LayerArenas, moe_w: dict, attn_rows: torch.Tensor, x_res: torch.Tensor, last: bool,
               out: dict, tag: str) -> torch.Tensor:
    """The MoE half of one layer in two levels (module docstring); returns the kernel's hidden row."""

    epoch = arenas.moe_epoch()
    hidden, generation, header = arenas.hidden_rows(epoch)
    ck.check(bool((generation == ((epoch + 1) >> 1) & 1).all()) and bool((header == epoch).all()),
             f"{tag}: MoE all-gather packets without the generation / epoch of the call")
    rs, rs_tags = arenas.norm_factors()
    h, h_tags = arenas.routed_activations()
    a_s = arenas.shared_activation()
    ck.check(bool((rs_tags == epoch).all()) and bool((h_tags == epoch).all()),
             f"{tag}: MoE norm factors / routed activation records without the epoch of the call")
    # level 1: the kernel's norm statistic and activations against the exact values
    rs_ref = norm_factor(attn_rows, x_res)
    rs_ulps = float(((rs - rs_ref).abs() / torch.exp2(torch.floor(torch.log2(rs_ref.abs())) - 23)).max())
    ck.check(rs_ulps <= MOE_RS_MAX_ULPS, f"{tag}: MoE norm statistic {rs_ulps:.1f} FP32 ulp off (> {MOE_RS_MAX_ULPS})")
    ref0 = moe_reference(attn_rows, x_res, moe_w, {"rs": rs})
    act_ulps = []
    for t in range(TOKENS):
        uh = float(_ulps(h[t], ref0["h_exact"][t], ref0["h_scale"][t]).max())
        ua = float(_ulps(a_s[t], ref0["a_s_exact"][t], ref0["a_s_scale"][t]).max())
        act_ulps.append(max(uh, ua))
        ck.check(uh <= MOE_ACT_MAX_ULPS and ua <= MOE_ACT_MAX_ULPS,
                 f"{tag} token {t}: MoE activations {uh:.1f} (routed) / {ua:.1f} (shared) ulp off "
                 f"(> {MOE_ACT_MAX_ULPS})")
    # level 2: the outputs against the reference on the kernel's own norm statistic and activations
    ref = moe_reference(attn_rows, x_res, moe_w, {"rs": rs, "h": h, "a_s": a_s})
    ck.note(f"{tag} MoE level 1 (rs FP32 ulp, max activation ulp)", (round(rs_ulps, 2), round(max(act_ulps), 2)))
    if last:
        ck.check(torch.equal(hidden, out["hidden_states"]), f"{tag}: hidden_states differs from the all-gather packets")
        ck.check(torch.equal(out["residual_out"], ref["residual_out"]), f"{tag}: residual_out != BF16(attn_out + X)")
        for t in range(TOKENS):
            ck.check(torch.equal(out["route_ids"][t], ref["route_ids"][t]),
                     f"{tag} token {t}: route_ids {out['route_ids'][t].tolist()} vs {ref['route_ids'][t].tolist()}")
    # hidden = BF16(BF16(sum_k w_k y_k) + shared) and output = BF16(hidden + residual_out), y_k the BF16 rows of the
    # experts: a cancelling sum keeps the rounding differences of its terms, so every element is measured in units of
    # the largest term of its sums (the four weighted expert rows of the dense-FFN form cancel deeply)
    addends = ref["addends"]
    _moe_gate(ck, "hidden_states", hidden, ref, addends, tag)
    if last:
        _moe_gate(ck, "output", out["output"], ref, torch.maximum(addends, ref["residual_out"].float().abs()), tag)
    ck.check(_same_on_all_ranks(hidden), f"{tag}: hidden rows differ across ranks")
    return hidden


def _check_call(ck: _Checks, ctx: Tp16Context, planned: _Planned, x, residual, past: int, ring0: list, ring: list,
                before: list, after: list, out: dict, force: tuple[int, int], tag: str) -> None:
    """Every layer of one completed call, in layer order, each on the kernel's values of its inputs."""

    spec = planned.spec
    slots, n = LOOKAHEAD + 1, len(spec.forms)
    model = [t.clone() for t in ring0]  # the ring as each layer's index reads it
    aux_of = dict(zip(spec.aux_layers, out["aux"]))
    x_in, r_in = x, residual
    for i in range(n):
        layer, last = spec.first_layer + i, i == n - 1
        ia_w, moe_w = planned.weights[i]
        arenas = LayerArenas(planned.recorder.ia[i], planned.recorder.moe[i])
        epoch = arenas.ia_epoch()
        lt = f"{tag} layer {layer}"
        ck.check(arenas.moe_epoch() == epoch, f"{lt}: the IA and MoE arenas of the slot carry different epochs")
        x_idx = model[(layer - LOOKAHEAD) % slots].float() if spec.looks[i] else x_in.float() + r_in.float()
        lists = _check_index(ck, ctx, arenas, epoch, ia_w, x_idx, past, planned.rope, before[i], after[i], force, lt)
        attn = _check_attention(ck, ctx, arenas, epoch, ia_w, x_in, r_in, past, planned.rope, before[i], after[i],
                                lists, out["attn_out"] if last else None, lt)
        x_res = (x_in.float() + r_in.float()).to(torch.bfloat16)  # the layer's attention residual X
        if spec.source == "attn":
            ck.check(torch.equal(ring[layer % slots], x_res), f"{lt}: ring slot != the attention residual BF16(x + r)")
            model[layer % slots] = x_res
        elif layer - 1 in aux_of:
            ck.check(torch.equal(aux_of[layer - 1], x_res), f"{lt}: capture row != the attention residual BF16(x + r)")
        hidden = _check_moe(ck, arenas, moe_w, attn, x_res, last, out, lt)
        y = (attn.float() + x_res.float()).to(torch.bfloat16)  # the MoE residual_out BF16(attn_out + X)
        if spec.source == "ffn" and not last:
            ck.check(torch.equal(ring[layer % slots], y), f"{lt}: ring slot != the MoE residual_out BF16(attn_out + X)")
            model[layer % slots] = ring[layer % slots]
            y = ring[layer % slots]
        if last and layer in aux_of:
            ck.check(torch.equal(aux_of[layer], out["output"]), f"{lt}: the last capture row != output")
        x_in, r_in = hidden, y


def _run_case(ctx: Tp16Context, planned: _Planned, case: Case) -> None:
    label = f"ia_moe_q8_dcp8 {planned.spec.source} {case.label}"
    dev = ctx.device
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")  # the references' FP32 matmuls without TF32
    try:
        with deadline(CASE_DEADLINE_SECONDS, label):
            started = time.time()
            ck = _Checks(label)
            ring = [_bf16((TOKENS, HIDDEN), make_generator(dev, STEP_SEED + 10 + s), 1.0) for s in range(LOOKAHEAD + 1)]
            caches = _make_caches(ctx, len(planned.spec.forms), case.index, max(case.pasts))
            call_ms = []
            for k, past in enumerate(case.pasts):
                gen = make_generator(dev, STEP_SEED + past)
                x, residual = _bf16((TOKENS, HIDDEN), gen, 1.0), _bf16((TOKENS, HIDDEN), gen, 1.0)
                out = _outputs(dev, len(planned.spec.aux_layers))
                ring0, before = [t.clone() for t in ring], _clone_caches(caches)
                torch.cuda.synchronize()
                dist.barrier()
                with deadline(KERNEL_DEADLINE_SECONDS, f"{label} call {k}"):
                    t0 = time.time()
                    _run_stack(planned, x, residual, past, ring, caches, out, case.force)
                    torch.cuda.synchronize()
                    call_ms.append(1e3 * (time.time() - t0))
                dist.barrier()
                _check_call(ck, ctx, planned, x, residual, past, ring0, ring, before, caches, out, case.force,
                            f"P={past}")
            if case.index in ("ties", "zero"):
                ck.check(ck.tie_cuts > 0, f"{label}: no token's top-128 cut fell inside a group of equal keys, so the "
                         f"tie rule (block id ascending) was not exercised")
            total = ck.verdict()
            if ctx.rank == 0:
                print(f"{label}: {total} checks on {WORLD} ranks passed; calls {[round(t, 1) for t in call_ms]} ms, "
                      f"case {time.time() - started:.1f} s")
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.cuda.synchronize()


@pytest.fixture(scope="module", autouse=True)
def _report_check_count(tp16: Tp16Context):
    yield
    if tp16.rank == 0 and _checked[0]:
        print(f"ia_moe_q8_dcp8: {_checked[0]} checks on {WORLD} ranks")


def _planned_fixture(ctx: Tp16Context, spec: StackSpec):
    require_world(ctx, WORLD)
    started = time.time()
    with deadline(PLAN_DEADLINE_SECONDS, f"plan the ia_moe_q8_dcp8 {spec.source} stack"):
        extension()
        planned = _plan_stack(ctx, spec)
        torch.cuda.synchronize()
        dist.barrier()
    if ctx.rank == 0:
        print(f"ia_moe_q8_dcp8 {spec.source} stack planned ({len(spec.forms)} layers) in {time.time() - started:.1f} s")
    return planned


@pytest.fixture(scope="module")
def attn_stack(tp16: Tp16Context):
    planned = _planned_fixture(tp16, ATTN_STACK)
    yield planned
    planned.stack.close()
    torch.cuda.synchronize()


@pytest.fixture(scope="module")
def ffn_stack(tp16: Tp16Context):
    planned = _planned_fixture(tp16, FFN_STACK)
    yield planned
    planned.stack.close()
    torch.cuda.synchronize()


@pytest.mark.parametrize("case", ATTN_CASES, ids=lambda case: case.label)
def test_ia_moe_q8_dcp8_attn_source_matches_reference(tp16: Tp16Context, attn_stack, case: Case) -> None:
    _run_case(tp16, attn_stack, case)


@pytest.mark.parametrize("case", FFN_CASES, ids=lambda case: case.label)
def test_ia_moe_q8_dcp8_ffn_source_matches_reference(tp16: Tp16Context, ffn_stack, case: Case) -> None:
    _run_case(tp16, ffn_stack, case)


def test_ia_moe_q8_dcp8_plan_fails_on_every_rank(tp16: Tp16Context) -> None:
    """A plan argument that is wrong on one rank only (a misshapen ``input_gamma`` on rank 3) fails ``plan()`` on every
    rank together: that rank raises its own argument error, every other rank a ``RuntimeError`` naming it, and no rank
    is left waiting in a collective. The same process group then plans the correct arguments, runs one call and
    closes."""

    from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import IaMoeStackDecodeTp8Wrapper, local_blocks

    require_world(tp16, WORLD)
    dev, rank = tp16.device, tp16.rank
    ck = _Checks("ia_moe_q8_dcp8 plan failure on one rank")
    layer = {**make_indexer_attention_weights(rank, dev, seed=IA_WEIGHT_SEED + 9000, world_size=WORLD),
             **make_dense_ffn_moe_weights(dev, seed=MOE_WEIGHT_SEED + 9000, rank=rank, world_size=WORLD),
             "idx_lookahead": 0}
    plan = {"rank": rank, "world_size": WORLD, "device": dev, "cache_capacity": FAILURE_CAPACITY, "first_layer": 0,
            "lookahead_distance": 0}
    with deadline(PLAN_DEADLINE_SECONDS, ck.label):
        bad = dict(layer)
        if rank == FAILURE_RANK:
            bad["input_gamma"] = layer["input_gamma"][:-1].clone()
        stack = IaMoeStackDecodeTp8Wrapper()
        raised: Exception | None = None
        try:
            stack.plan(layers=[bad], **plan)
        except Exception as exc:  # noqa: BLE001 - the error kind is the check
            raised = exc
        if rank == FAILURE_RANK:
            ck.check(isinstance(raised, (ValueError, TypeError)), f"the faulty rank raised {raised!r}")
        else:
            ck.check(isinstance(raised, RuntimeError) and f"failed on rank {FAILURE_RANK}" in str(raised),
                     f"a healthy rank raised {raised!r}")
        ck.check(stack.num_layers == 0, "a failed plan() left planned layers")
        dist.barrier()
        stack = IaMoeStackDecodeTp8Wrapper()
        stack.plan(layers=[layer], **plan)
        blocks, past_max = local_blocks(FAILURE_CAPACITY), FAILURE_CAPACITY - TOKENS
        gen = make_generator(dev, STEP_SEED + 9000)
        local = make_generator(dev, STEP_SEED + 9000 + 1000 + rank)
        caches = [{"cache": _e4m3_bytes((blocks * BLOCK_TOKENS, 1, 256), local, 1.0),
                   "idx_cache": _random_bytes((blocks, 4, INDEX_DIM // 2), local),
                   "idx_cache_scales": _byte_range((blocks, 4, INDEX_DIM // 16), local, E4M3_SCALE_LOW,
                                                   E4M3_SCALE_HIGH),
                   "idx_tail": _bf16((TAIL_ROWS, INDEX_DIM), gen, 0.35)}]
        x, residual = _bf16((TOKENS, HIDDEN), gen, 1.0), _bf16((TOKENS, HIDDEN), gen, 1.0)
        out = _outputs(dev, 0)
        past = torch.full((1,), FAILURE_PAST, dtype=torch.int32, device=dev)
        torch.cuda.synchronize()
        dist.barrier()
        with deadline(KERNEL_DEADLINE_SECONDS, f"{ck.label}: the call after the failed plan"):
            stack.run(x, residual, past=past, past_max=past_max,
                      positions=torch.arange(FAILURE_PAST, FAILURE_PAST + TOKENS, dtype=torch.int64, device=dev),
                      rope=make_rope_table(past_max + TOKENS, dev), ring=[_bf16((TOKENS, HIDDEN), gen, 1.0)],
                      caches=caches, idx_force_begin=1, idx_force_end=9, hidden_states=out["hidden_states"],
                      residual_out=out["residual_out"], output=out["output"], route_ids=out["route_ids"],
                      attn_out=out["attn_out"])
            torch.cuda.synchronize()
        dist.barrier()
        for name in ("hidden_states", "output", "attn_out"):
            ck.check(bool(torch.isfinite(out[name].float()).all()) and bool(out[name].float().abs().sum() > 0),
                     f"{name} of the call after the failed plan is not finite or zero")
            ck.check(_same_on_all_ranks(out[name]), f"{name} differs across ranks")
        stack.close()
        torch.cuda.synchronize()
    ck.verdict()
