"""Eight-GPU checks of the multi-request TP7 stack (one process per GPU of one node).

    torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v2.tp7_batch_validation \\
        --checks host,precision,functional,evolution,schedule,delayed --out result.json

Checks (every decision that changes the number of kernel calls is collective; every call runs under a 30 s deadline):

replan      a segmented plan of one sparse layer (the process's first plan: replan runs before every other check), the
            calls of REPLAN_CELLS (B = 5, 9, 17 of 4K histories: the first three calls of its slot), every byte of its
            slab filled as the first calls of a fresh plan would take it for current (headers and control pages zero,
            every arena data word 1, the B = 5..32 attention kernels' self-validating records of epoch 1 in every
            slot), the plan closed and planned again in the same process: the second plan's calls bitwise equal to
            the first plan's (per-request hashes of every output row and written K row); reported, whether the second
            slab lies at the first one's address and its nonzero bytes before its first call. --replan-control runs
            the negative control instead: the same fill, then the first plan's calls again without closing it, which
            must differ from its first calls (the fill is taken for current).
host        the host side alone: the slab (zero start; every rank's slot parts reachable through this process's
            mapping at the frozen offsets; the memory returned at close), BatchRequests on the device, the plan of a
            two-layer stack (a dense-FFN and a sparse layer: unit weight tables, MoE pages, the index plan) and its
            argument blobs, then its segmented plan (B = 8 selects the instances of segment b5_8). With --host-run,
            one B = 8 call of each plan: outputs equal on the eight ranks, the sparse layer within the precision gates
            below on its own inputs. The whole-range and the segment instances are separate builds whose rounding
            may differ; their outputs are not compared with each other.
precision   per context cell (--cells: the groups and labels of tp7_batch_reference.cell_groups, each on its group's
            windows of single layers and two-layer chains), the window's last layer on its own inputs against the
            batch golden: attention rows of every request against the staged exact-softmax golden on the kernel's
            selection (tp7_batch_attn_reference.attention_gate: within ATTN_MAX_REL on the service distribution -- K
            history E4M3(randn x 1.0), --k-scale 1.0, the real top-k selection, every history length -- and within
            max(ATTN_MAX_REL, 1.1 x the item numerics' distance to the golden) on a stress distribution: another
            --k-scale or --ki-mode, with the requests beyond ATTN_MAX_REL reported; the pure FP64 distance reported),
            hidden / output rows within MOE_MAX_REL of the staged MoE golden on the kernel's attention rows and expert
            choice;
            the index gate of the layer on rank0 (tp7_batch_indexer_check.check_index_call on the layer's index arena
            and pools): the attention ranks must decode the exact IDs selected by the rounded FP16 keys, including
            the forced window and lowest-ID tie breaking. The Q image, raw-key ring rows and completed block's index
            keys must match the reference bit for bit; other index-key bytes stay unchanged, and histogram and
            group-maximum rows are cleared. The FP64 projection margin and exact top-4 expert choice are diagnostics.
functional  per cell: every output equal on the eight ranks, graph replay == eager, three consecutive replays equal,
            the page and row guards; the arena header words of every window layer's slot on every rank around the
            eager call (tp7_batch_attn_reference.check_header on the main arena with the slot's MoE epoch / use-count
            words, and on ranks 1..7 the tail arena: every CTA's epoch and the use count of B advance by one, no
            counter set but B's changes, every word of set B equals its per-call delta x the use count), so the
            counters of the instances the plan launches (the segment copies on a segmented plan) carry no residue;
            on a subset of cells the outputs after poisoning the pools' unread bytes and the slab's token regions
            equal the unpoisoned outputs.
evolution   B = 1 -> 5 -> 1 -> 40 -> 2 on a 16-layer stack with one dense-FFN layer: the B = 1 steps run on the
            single-request stack over the contiguous page run of the request (the pools are shared), requests join with
            a prefix written straight into their pages and leave; every step equal on the eight ranks, the multi-request
            steps' last layer against the golden (its MoE rows gated; its attention rows reported only: the window
            keeps BF16(x + r) of the layer before, not the x and r the attention reads).
steps       consecutive decode steps on one sparse layer of a segmented plan (--steps-tier: histories near 4K or
            128K): B = DECODE_STEPS (every segment copy runs, writes rows and reads rows another copy wrote: request 0
            stays, about half of the other residents stay, joiners get a prefix, leavers free their pages, every
            member accepts 1 .. 8 rows per step); every step's layer on its own inputs against the batch golden as in
            precision (attention enforced at every step), the page and row guards, outputs equal on the eight ranks.
stale       the self-validating records of the segment copies attn_b5_8, attn_b9_16 and attn_b17_32 against stale and
            foreign bytes, on one sparse layer of a segmented plan (STALE_CELLS: B = 5..8 of 4K histories and one
            128K-edge cell, B = 9, 12, 16, 17, 18, 24, 32 of 4K histories): before a call the attention ranks fill the
            slot's panel region (the OPROJ pair buffer) and the PV record regions of the main and tail IA arena with
            one class of tp7_batch_stale_records (the copy's own records of the previous epoch, of an epoch that
            repeats the call's tag, with the call's epoch but another tag or another checked word; FP32, NaN and
            bf16-pair words; the other copies' records of the call's epoch), or every rank poisons its slab with each
            arena's last epoch word; every output row and written K row equal to a clean call's (per-request hashes),
            no fill carrying a record the copy would take for current, every CTA's epoch words advanced by one.
schedule    the serial and the lookahead index schedules (pool 3 and 6, six layers, B = 8) bitwise equal over five
            steps, eager and graph.
delayed     a regression check of the layer kernels behind a late predecessor: the MoE's NORM rows and its OWNER
            all-gather publish held back (MoeArgsMx::delay_ns, a test field of the call's MoE blobs) by 20 us on
            rank 0, by 20 us on attention rank 3, by 5 us on every rank; per cell and arm one eager call and 20 graph
            replays, each bitwise equal (every output, eight ranks) to the undelayed eager call of the cell (the
            report lists the differing runs of every rank). Per cell one more eager call with 1 ms on rank 0 and the
            MoE phase stamps on (MoeArgsMx::trace) shows that the field takes effect: on rank 0 every stamped CTA of
            every layer's MoE spans at least 1 ms from its entry stamp to the end of its NORM, and the outputs equal
            the undelayed call's. Plans: arena pool 3 and 4 (pool 3 = kPoolMin: a slot is reused three layers later,
            the shortest distance the launch order allows; pool 4 the default) x windows 0..7 (the dense-FFN layers
            first) and 4..19, B = 2, 4, 5, 8, 9, 16, 17, 32, 33 in that order on one plan (two B of each segment
            b2_4 .. b17_32 with their crossings; 33: the b33_64 control); and lookahead distance 0 (the chained
            attention waits at entry, kIaEntryWait) on window 4..7 at B = 2, 5, 9, 17. Every MoE CTA of a rank is
            held back by the same time, so the check exposes records of another rank that arrive late; it does not
            expose a missing entry wait or late wait of the attention (a rank's next attention lands its CTAs only as
            that rank's MoE CTAs exit).

precision / functional / evolution / steps / schedule / delayed run on segmented plans (the performance path) unless
--no-segmented; stale always does. An unknown check name or cell, or a selection that runs no cell, fails the run; the result lists the
cells every check ran.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import random
import struct
import time
from pathlib import Path

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.runtime.config import ModelConfig
from inference.high_tps.msa_v2.runtime.rope import rope_table
from inference.high_tps.msa_v2.runtime.weights import StackLayerArgs
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import interface as tp7
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as tp7_batch
from tests.inference.high_tps.msa_v2 import tp7_batch_attn_reference as A
from tests.inference.high_tps.msa_v2 import tp7_batch_fixtures as F
from tests.inference.high_tps.msa_v2 import tp7_batch_reference as R
from tests.inference.high_tps.msa_v2 import tp7_batch_stale_records as S
from tests.inference.high_tps.msa_v2.runtime_reference import SyntheticWeights
from tests.inference.high_tps.msa_v2.tp7_batch_moe_reference import MoeArgsMx
from tests.inference.high_tps.msa_v2.tp7_batch_test_ext import EXTENSION, load_stack_test_extension

CHECKS = ("replan", "host", "precision", "functional", "evolution", "steps", "stale", "schedule", "delayed")
# The steps check: B per decode step (segments b5_8, b33_64, b9_16, b2_4, b5_8, b2_4, b2_4, b5_8, b2_4, b17_32, b9_16,
# b2_4, b33_64, b2_4; request 0 is in every step, so every copy reads rows another copy wrote), the history tiers.
DECODE_STEPS = (5, 40, 12, 2, 8, 2, 2, 8, 2, 17, 12, 2, 64, 3)
DECODE_TIERS = (4096, 131072)
DECODE_LAYER = 35  # a sparse layer
WORLD = 8
DEADLINE = 30.0  # one call: a persistent kernel that does not finish in 30 s is deadlocked
PLAN_DEADLINE = 1800.0  # a plan (the first one of a process builds the extension)
ITEM_FORM = "segment_bf16"  # the item arithmetic of the emulation (--item-emulation)
FLOOR_GATE = False  # every request also within 1.1 x its item floor (--floor-gate)
HIDDEN = tp7_batch.HIDDEN
MOE_HEADER_BYTES = A.MOE_EPOCH_B_OFF + A.MAX_B * A.EPOCH_WORDS_BYTES  # the MoE arena's counter sets + epoch words


class _TestStack(tp7_batch.IaMoeStackTp7BatchWrapper):
    """The wrapper on the test extension (the stack's entries plus the test entries: arena views, poisoning)."""

    _extension_name = EXTENSION

    def plan(self, *, device, **kwargs) -> None:
        load_stack_test_extension(device)  # what load_extension(EXTENSION) then returns
        super().plan(device=device, **kwargs)


class _Window:
    """Layers ``first .. first + count - 1`` of a full layer sequence (absolute layer ids inside)."""

    def __init__(self, layers, first: int, count: int) -> None:
        self.layers, self.first, self.count = layers, first, count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> dict:
        if not 0 <= i < self.count:
            raise IndexError(i)
        return self.layers[self.first + i]


def _gather_equal(t: torch.Tensor) -> bool:
    parts = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(parts, t.contiguous())
    return all(torch.equal(parts[0], p) for p in parts[1:])


def _collect(failures: list[str]) -> list[list[str]]:
    rows: list = [None] * WORLD
    dist.all_gather_object(rows, failures)
    return rows


class Stack:
    """A planned multi-request stack of layers ``first .. first + count - 1`` with its pools and row tensors."""

    def __init__(self, ctx: Ctx, model: ModelConfig, first: int, count: int, *, batch_capacity: int,
                 max_requests: int, max_context: int, pool_pages: int, index_key_capacity: int,
                 arena_pool: int | None = None, overlap: bool = True, dense_shared: bool = False,
                 segmented: bool = False) -> None:
        self.ctx, self.model, self.first, self.count = ctx, model, first, count
        self.segmented = segmented
        dev = ctx.device
        # the MoE half's FP32 router gate (the BF16 form stays available as .base for the single-request stack)
        self.weights = F.Tp7MoeWeights(SyntheticWeights(model, ctx.rank, dev, world_size=WORLD))
        full = F.BatchLayers(StackLayerArgs(self.weights, model, tp7_batch.MOE_ALL_PLAN_TENSORS), model, 0.0, dense_shared)
        self.stack = _TestStack()
        self.stack._overlap_indexer = overlap
        with ctx.wd.bounded(PLAN_DEADLINE, "plan"):
            self.stack.plan(rank=ctx.rank, world_size=WORLD, device=dev, batch_capacity=batch_capacity,
                            max_requests=max_requests, max_context=max_context, pool_pages=pool_pages,
                            index_key_capacity=index_key_capacity, layers=_Window(full, first, count),
                            first_layer=first, lookahead_distance=model.lookahead_distance,
                            lookahead_source=model.lookahead_source, arena_pool=arena_pool, segmented=segmented)
        self.ext = self.stack._ext
        self.requests = self.stack.make_requests()
        self.caches = tp7_batch.allocate_paged_caches(ctx.rank, dev, layers=count, pool_pages=pool_pages,
                                               max_requests=max_requests)
        self.rope = rope_table(max_context + 64, model.rope_dim, model.rope_theta, model.rope_yarn, dev)
        rows = tp7_batch.TOKENS_PER_REQUEST * batch_capacity
        bf = {"dtype": torch.bfloat16, "device": dev}
        self.x, self.residual = torch.zeros(rows, HIDDEN, **bf), torch.zeros(rows, HIDDEN, **bf)
        self.ring = [torch.zeros(rows, HIDDEN, **bf) for _ in range(model.ring_slots)]
        self.out = {k: torch.zeros(rows, HIDDEN, **bf) for k in ("hidden_states", "residual_out", "output", "attn_out")}
        self.out["route_ids"] = torch.zeros(rows, tp7_batch.TOP_EXPERTS, dtype=torch.int32, device=dev)
        self.aux = [torch.zeros(rows, HIDDEN, **bf)]

    def load(self, batch: F.PagedBatch, *, seed: int, ki_mode: str = "real", k_scale: float = F.K_SCALE,
             parities=(0, 1), fill: bool = True) -> None:
        """Write the batch's tables (both parities), its prefix into the pools (K history E4M3(randn x k_scale)) and
        seeded input rows."""
        for p in parities:
            F.write_batch(self.requests, p, batch)
            self.requests.validate_requests(p)
        if fill:
            F.fill_paged_prefix(self.caches, self.ctx.rank, batch, rope=self.rope, ki_mode=ki_mode, k_scale=k_scale,
                                index_weights=lambda i: self.weights.ia(self.first + i), seed=seed)
        g = torch.Generator(device=self.ctx.device).manual_seed(seed + 17)
        for t in (self.x, self.residual, *self.ring):
            t.copy_((torch.randn(t.shape, generator=g, device=self.ctx.device) * 0.2).bfloat16())

    def _call_kwargs(self, parity: int) -> dict:
        # the capture row of the layer before the last (lookahead source ffn at a nonzero distance only: the plan takes
        # no aux otherwise)
        ffn = self.model.lookahead_source == "ffn" and self.model.lookahead_distance > 0
        aux_layers = (self.first + self.count - 2,) if self.count > 1 and ffn else ()
        return dict(requests=self.requests, parity=parity, positions=self.requests.positions[parity], rope=self.rope,
                    ring=self.ring, caches=self.caches, idx_force_begin=self.model.idx_force_begin,
                    idx_force_end=self.model.idx_force_end, aux=self.aux[:len(aux_layers)], aux_layers=aux_layers,
                    **self.out)

    def call(self, parity: int = 0) -> None:
        self.stack.run(self.x, self.residual, **self._call_kwargs(parity))

    def blobs(self, parity: int = 0):
        """(kernel extension, main / tail attention blobs, MoE blobs, capture rows) of a call (no launch)."""
        return self.stack._call_args(self.x, self.residual, **self._call_kwargs(parity))

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.out.items()}

    def slot(self, i: int) -> dict:
        return self.ext.slab_slot(self.stack._slab, i)

    def selection_lists(self, i: int, n_tokens: int) -> list[torch.Tensor]:
        """The block selection of every token of layer ``i`` (attention ranks: decoded from this rank's records)."""
        rec_bytes = n_tokens * int(self.ext.SEL_REC_PER_TOKEN) * 16
        addr = self.slot(i)["ia_main"][self.ctx.rank] + int(self.ext.SEL_REC_OFFSET)
        view = self.ext.address_view(addr, rec_bytes, self.ctx.device.index)
        return R.decode_selection_records(view.view(torch.int32).view(n_tokens, -1, 4).clone())

    def close(self) -> None:
        self.stack.close()


class Ctx:
    def __init__(self) -> None:
        self.rank = int(os.environ["LOCAL_RANK"])
        self.device = torch.device("cuda", self.rank)
        torch.cuda.set_device(self.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        dist.init_process_group("nccl", device_id=self.device)
        if dist.get_world_size() != WORLD:
            raise SystemExit("the stack runs on eight ranks")
        self.wd = F.Watchdog()
        self.attention_ranks = dist.new_group(list(range(1, WORLD)))  # collective: every rank creates it


def _call(ctx: Ctx, fn, label: str) -> None:
    """Run ``fn`` (one call of a stack) under the call deadline."""
    with ctx.wd.bounded(DEADLINE, label):
        fn()


def _headers(st: Stack) -> list[dict] | None:
    """The header words of every window layer's slot on this rank (main arena with the slot's MoE epoch / use-count
    words; ranks 1..7 also the tail arena), read once every rank's queued work is complete (collective: the peers'
    kernels arrive on this rank's counters). None when a slot serves more than one layer of the window (pool <
    window): one call then advances that slot more than once."""

    torch.cuda.synchronize()
    dist.barrier()
    if st.count > int(st.stack._slab["pool"]):
        return None
    r, dev = st.ctx.rank, st.ctx.device.index
    out = []
    for i in range(st.count):
        s = st.slot(i)
        h = {"main": A.header_words(st.ext.address_view(int(s["ia_main"][r]), A.HEADER_WORDS_BYTES, dev),
                                    st.ext.address_view(int(s["moe"][r]), MOE_HEADER_BYTES, dev))}
        if r:
            h["tail"] = A.header_words(st.ext.address_view(int(s["ia_tail"][r]), A.HEADER_WORDS_BYTES, dev))
        out.append(h)
    return out


def _header_failures(st: Stack, before: list[dict] | None, after: list[dict] | None, n_requests: int,
                     label: str) -> list[str]:
    """check_header of one call of ``n_requests`` requests on every window layer's arenas (this rank)."""

    if before is None or after is None:
        return []
    out: list[str] = []
    for i, (h0, h1) in enumerate(zip(before, after)):
        for arena in h0:
            out += A.check_header(h0[arena], h1[arena], n_requests,
                                  f"{label} layer {st.first + i} {arena} arena").failures
    return out


# ============================================================================================ host
def check_host(ctx: Ctx, args) -> dict:
    dev = ctx.device
    failures: list[str] = []
    ext = load_stack_test_extension(dev)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free0 = torch.cuda.mem_get_info(dev)[0]
    slab = ext.slab_create(ctx.rank, WORLD, dev.index, 5, 4)
    if slab["pool"] != 4 or slab["bytes"] != 4 * int(ext.SLOT_BYTES):
        failures.append(f"slab pool / bytes {slab['pool']} / {slab['bytes']}")
    own = ext.address_view(slab["base"], slab["bytes"], dev.index)
    chunk = 1 << 28  # count in pieces: no slab-sized temporary
    if any(int(torch.count_nonzero(own[i:i + chunk])) for i in range(0, own.numel(), chunk)):
        failures.append("the slab does not start zeroed")
    slots = [ext.slab_slot(slab, i) for i in range(5)]
    if slots[4] != slots[0] or len({s["ia_main"][ctx.rank] for s in slots}) != 4:
        failures.append("layer l does not map onto slot l mod pool")
    s0 = slots[1]
    parts = {"ia_tail": 350670848, "moe": 701341696, "control": 956542976}  # slot_layout.h (frozen)
    for r in range(WORLD):
        for key, off in parts.items():
            if s0[key][r] - s0["ia_main"][r] != off:
                failures.append(f"rank {r} slot part {key} at {s0[key][r] - s0['ia_main'][r]}, frozen {off}")
    probe = 4096 - 4  # an unused word of the control page
    for s in slots[:4]:
        ext.address_view(s["control"][ctx.rank] + probe, 4, dev.index).view(torch.int32).fill_(ctx.rank + 1)
    torch.cuda.synchronize()
    dist.barrier()
    for s in slots[:4]:
        for r in range(WORLD):
            got = int(ext.address_view(s["control"][r] + probe, 4, dev.index).view(torch.int32))
            if got != r + 1:
                failures.append(f"slot {s['slot']}: rank {r}'s control word reads {got} through the mapping")
    dist.barrier()
    for s in slots[:4]:
        ext.address_view(s["control"][ctx.rank] + probe, 4, dev.index).zero_()
    torch.cuda.synchronize()
    dist.barrier()
    del own
    ext.slab_close(slab)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free1 = torch.cuda.mem_get_info(dev)[0]
    if free0 - free1 > 256 << 20:
        failures.append(f"{(free0 - free1) >> 20} MiB not returned at slab_close")
    # BatchRequests on the device
    req = tp7_batch.BatchRequests(device=dev, batch_capacity=8, max_requests=16, max_context=8192, pool_pages=64,
                           index_key_capacity=1 << 20)
    b = F.make_batch([4087, 600, 509], seed=9, max_requests=16, max_context=8192, pool_pages=64)
    F.write_batch(req, 1, b)
    req.validate_requests(1)
    if not torch.equal(req.words[1].cpu(), b.table().words()):
        failures.append("device request table differs from the host packing")
    # the plan of a two-layer stack (a dense-FFN and a sparse layer) and its blobs; with --host-run one call
    model = ModelConfig()
    pasts = F.make_pasts(4096, 8, seed=11)
    batch = F.make_batch(pasts, seed=12)
    st = _host_stack(ctx, model, batch, 2, segmented=False)
    st.load(batch, seed=13, k_scale=args.k_scale)
    layer = st.stack._layers[1]
    t = layer.attn["tensors"]
    if ctx.rank:
        sizes = tuple(int(t[k].numel()) for k in ("qk_main_pages", "qk_tail_pages", "wo_pages"))
        if sizes != tuple(st.ext.IA_UNIT_TABLE_BYTES) or not all(bool(t[k].ne(0).any()) for k in
                                                                  ("qk_main_pages", "qk_tail_pages", "wo_pages")):
            failures.append(f"unit weight tables {sizes}")
    else:
        if layer.index is None or layer.index["arena_bytes"] <= 0:
            failures.append("rank0 has no index plan")
    failures += _check_blobs(ctx, st)
    # an attention rank carries 1 .. 3 tail heads: plan_attn refuses 4 in its argument checks, before the slot or any
    # allocation is touched
    try:
        st.ext.plan_attn({}, 1, WORLD, dev.index, 0, 0, 4, {}, {})
        failures.append("plan_attn accepted four tail heads")
    except RuntimeError as exc:
        if "tail heads" not in str(exc):
            failures.append(f"four tail heads refused for another reason: {exc}")
    report = {"failures": _collect(failures)}
    if args.host_run:
        report["run"] = _host_call(ctx, model, st, batch, args.k_scale, segmented=False)
    moe_state = st.stack._layers[1].moe
    st.close()
    # a closed plan state is refused by the entries that take it
    closed: list[str] = []
    try:
        st.ext.moe_args(moe_state, st.requests.words[0], st.out["attn_out"], st.out["residual_out"],
                        st.out["hidden_states"], st.out["residual_out"], st.out["output"], st.out["route_ids"])
        closed.append("a closed MoE plan state was accepted")
    except RuntimeError as exc:
        if "already closed" not in str(exc):
            closed.append(f"a closed MoE plan state refused for another reason: {exc}")
    report["closed_failures"] = _collect(closed)
    # the segmented plan: every segment's extension loads, reports its range and initializes its instances; a call of
    # B = 8 launches the instances of segment 1
    seg = _host_stack(ctx, model, batch, 2, segmented=True)
    seg.load(batch, seed=13, k_scale=args.k_scale)
    kext = seg.blobs()[0]
    seg_failures = [] if kext is seg.stack._kernel_exts[tp7_batch.segment_of(8)] else ["B = 8 does not select segment 1"]
    # a segment's MoE instances do not serve MXFP8 routed experts with a shared expert: the dense-FFN layer's blob
    # with a shared expert's pages is refused by the segment's launch entry before any launch
    blob = MoeArgsMx.from_buffer_copy(seg.blobs()[3][0])
    blob.sh_gu_pages = blob.sh_down_pages = 4096  # never dereferenced: the entry refuses the form first
    try:
        kext.launch_moe(bytes(blob), False, dev.index)
        seg_failures.append("a segment launched MXFP8 routed experts with a shared expert")
    except RuntimeError as exc:
        if f"request-count segment {tp7_batch.segment_of(8)}" not in str(exc):
            seg_failures.append(f"MXFP8 routed experts with a shared expert refused for another reason: {exc}")
    report["segmented_failures"] = _collect(seg_failures)
    if args.host_run:
        report["segmented_run"] = _host_call(ctx, model, seg, batch, args.k_scale, segmented=True)
    seg.close()
    ok = not any(any(report[k]) for k in ("failures", "segmented_failures", "closed_failures"))
    report["status"] = "PASS" if ok and all(report[k]["ok"] for k in ("run", "segmented_run") if k in report) else "FAIL"
    return report


def _host_stack(ctx: Ctx, model: ModelConfig, batch: F.PagedBatch, count: int, *, segmented: bool) -> Stack:
    """Layers 3 .. 3 + count - 1 (the dense-FFN layer 3, the sparse layer 4) planned for the host check's batch."""
    return Stack(ctx, model, 3, count, batch_capacity=len(batch.pasts), max_requests=batch.max_requests,
                 max_context=batch.max_context, pool_pages=batch.pool_pages,
                 index_key_capacity=tp7_batch.index_key_capacity_for(batch.pasts), segmented=segmented)


def _host_call(ctx: Ctx, model: ModelConfig, st: Stack, batch: F.PagedBatch, k_scale: float, *,
               segmented: bool) -> dict:
    """One call of the host check's two-layer stack: it completes, its outputs are equal on the eight ranks and its
    sparse layer passes the precision gates on its own inputs (the outputs of the dense-FFN layer run alone on a
    one-layer plan of the same instances, as the precision check does)."""
    n = tp7_batch.TOKENS_PER_REQUEST * len(batch.pasts)
    before = {k: (v.clone() if v is not None else None) for k, v in st.caches[-1].items()}
    _call(ctx, st.call, f"host run (segmented {segmented})")
    rec = {"ranks_equal": F.agree_all(all(_gather_equal(v[:n]) for v in st.out.values()))}
    pre = _host_stack(ctx, model, batch, 1, segmented=segmented)
    pre.load(batch, seed=13, k_scale=k_scale)
    _call(ctx, pre.call, f"host run of the first layer alone (segmented {segmented})")
    inputs = (pre.out["hidden_states"][:n].clone(), pre.out["residual_out"][:n].clone())
    failures = [] if F.agree_all(torch.equal(pre.out["output"][:n], st.aux[0][:n])) else [
        "the first layer, run alone, gives another BF16(x + r) than the capture row"]
    pre.close()
    gate = _gate_last_layer(ctx, st, batch, before, k_scale=k_scale, shape="topk", inputs=inputs)
    rec["failures"] = _collect(failures + gate.failures)
    rec["precision"] = gate.stats
    rec["ok"] = rec["ranks_equal"] and not any(rec["failures"])
    return rec


def _check_blobs(ctx: Ctx, st: Stack) -> list[str]:
    """The argument blobs of a call: MegaArgs of ABI revision 2 (ranks 1..7: the K pool's tensor maps encoded),
    rank0's index launch blob (indexer_batch_launch.h: IndexerBatchArgs first, with the plan's PROJ scratch at its
    offsets 56 / 64)."""
    out = []
    layout = dict(st.ext.MEGA_ARGS_LAYOUT)
    _, mains, tails, _, _ = st.blobs()
    for i, blob in enumerate(mains):
        if len(blob) != layout["size"]:
            out.append(f"layer {i}: MegaArgs blob of {len(blob)} bytes")
            continue
        valid = int.from_bytes(blob[layout["k_tmap_valid"]:layout["k_tmap_valid"] + 4], "little")
        rows = int.from_bytes(blob[layout["k_pool_rows"]:layout["k_pool_rows"] + 8], "little")
        want = (layout["k_tmap_encoded"], st.caches[i]["cache"].shape[0]) if ctx.rank else (0, 0)
        if (valid, rows) != want:
            out.append(f"layer {i}: k_tmap_valid / k_pool_rows {valid:#x} / {rows}, expected {want[0]:#x} / {want[1]}")
        if ctx.rank and tails[i] is not None and tails[i][layout["k_tmap"]:] != blob[layout["k_tmap"]:]:
            out.append(f"layer {i}: the tail panel's tensor maps differ from the main panel's")
    if ctx.rank == 0:
        index = st.stack._layers[-1].index
        b = st.ext.indexer_args(index, mains[-1], mains[-1], int(st.ext.INDEX_WORK | st.ext.OWNER_WORK))
        scratch = int.from_bytes(b[56:64], "little")
        size = int.from_bytes(b[64:72], "little")
        if len(b) != int(st.ext.INDEXER_LAUNCH_BYTES) or scratch == 0 or size < int(st.ext.PROJ_PARTIAL_SCRATCH_BYTES):
            out.append(f"index launch blob {len(b)} bytes (expected {int(st.ext.INDEXER_LAUNCH_BYTES)}), PROJ scratch "
                       f"{scratch:#x} / {size} bytes")
    return out


# ============================================================================================ precision / functional
def _moe_substitutes(st: Stack, i: int, n: int, shared: bool) -> tuple[dict, torch.Tensor]:
    """The kernel's own norm statistic rs, routed activations h and (with a shared expert) shared activation a_s of
    layer ``i`` of the last call, read from this rank's MoE arena of the layer (the single-request stack's MoE check
    evaluates its reference with them), and the route records' expert ids."""
    from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as M

    lay = {k: int(v) for k, v in dict(st.ext.MOE_ARENA).items()}
    base = int(st.slot(i)["moe"][st.ctx.rank])
    dev = st.ctx.device.index

    def read(off: int, nbytes: int) -> torch.Tensor:
        return st.ext.address_view(base + off, nbytes, dev).clone()

    rs, _, _ = M.decode_norm_rs(read(lay["norm_rs"], n * lay["norm_rs_tok"]).view(n, -1))
    ids, _, _ = M.decode_route(read(lay["route"], n * M.ROUTE_TOK_BYTES).view(n, -1))
    stride = lay["act_routed_stride"]
    h, _ = M.decode_h_records(read(lay["act_routed"], n * 4 * stride).view(n, 4, stride))
    sub = {"rs": rs, "h": h}
    if shared:
        sub["a_s"] = M.decode_act(read(lay["act"], n * M.F_SLICE * 2).view(n, -1))
    return sub, ids


# The E4M3 codes of the attention inputs: the kernel's query and step K codes against the golden's. The projection's
# split sums kept in FP32 leave a code off only where FP32 and FP64 sums round differently: about 5e-5 of the codes on
# average, up to 6.1e-4 of one call's codes, because the flips come in clusters (one RMS norm near a rounding boundary
# moves a whole row, and every attention rank computes the same K row); split sums rounded to BF16 before they are
# complete move about 5e-2 of them.
CODE_FLIP_MAX = 2e-3  # the largest fraction of the call's query or step K codes that may differ from the golden's
Q8_ON_CHIP = ("b9_16",)  # segment copies that keep their main heads' query rows on chip (no Q8 records of them)


O_REC_OFFSET = 106311680  # kORec of the IA arena (ia_m3_abi.h, static_assert there)
O_REC_TOKEN_BYTES = 96 * 4 * 16  # kORecTok: O records [96 groups][4] of a token


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:20]


def _per_request(t: torch.Tensor, b_n: int) -> list[str]:
    return [_sha(t[8 * b:8 * b + 8]) for b in range(b_n)]


def _row_hashes(st: Stack, batch: F.PagedBatch, n: int) -> dict[str, list[str]]:
    """SHA-256 per request of every output row block of the last call and of the K pool rows it wrote in every layer
    of the window (this rank): {kind: [hash per request]}."""
    b_n = len(batch.pasts)
    out = {k: _per_request(v[:n], b_n) for k, v in st.out.items() if v.dim() and v.shape[0] >= n}
    rows = R.step_writes(batch.tables.table, batch.slots).k_rows.to(st.ctx.device)
    for i in range(st.count):
        cache = st.caches[i].get("cache")
        if cache is not None:
            out[f"k_rows_layer{i}"] = _per_request(cache.reshape(-1, A.HEAD_DIM)[rows], b_n)
    return out


def _call_hashes(ctx: Ctx, st: Stack, batch: F.PagedBatch, n: int) -> dict:
    """Report only (--hashes; collective): the row hashes of the last call (_row_hashes) and the SHA-256 per request
    of the last layer's O records (main and tail IA arena) and reduce-scatter records (inbox1) on the attention ranks;
    {rank: {kind: [hash per request]}}."""
    b_n = len(batch.pasts)
    out = _row_hashes(st, batch, n)
    if ctx.rank:
        s, dev = st.slot(st.count - 1), ctx.device.index
        for arena in ("ia_main", "ia_tail"):
            v = st.ext.address_view(int(s[arena][ctx.rank]) + O_REC_OFFSET, n * O_REC_TOKEN_BYTES, dev)
            out[f"o_records_{arena}"] = _per_request(v.view(n, -1), b_n)
        v = st.ext.address_view(int(s["ia_main"][ctx.rank]) + A.INBOX1_OFF, n * A.INBOX1_TOKEN_BYTES, dev)
        out["rs_records"] = _per_request(v.view(n, -1), b_n)
    gathered: list = [None] * WORLD
    dist.all_gather_object(gathered, out)
    return {str(r): h for r, h in enumerate(gathered)}


def _q8_offset(ext) -> int:
    """kQAg of the IA arena (ia_m3_abi.h): kSelRec less the PV input region and the Q8 record region (kNCap 512)."""
    q_ag = 128 * 32 * 16 * 512
    return int(ext.SEL_REC_OFFSET) - S.PV_IN_BYTES - q_ag


def _kernel_codes(st: Stack, i: int, batch: F.PagedBatch, n: int, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's E4M3 query rows [N, heads, 256] of this rank's heads (the Q8 records of the main arena's 16 heads
    and the tail arena's other heads, records of arena head 16 rank + h) and the step's K rows [N, 256] (the pool
    rows the call wrote) of layer ``i``."""
    r, dev, s = st.ctx.rank, st.ctx.device.index, st.slot(i)
    off, tok = _q8_offset(st.ext), 128 * 32 * 16

    def image(base: int) -> torch.Tensor:
        v = st.ext.address_view(int(base) + off, n * tok, dev).clone()
        return v.view(n, 128, 32, 16)[..., :8].reshape(n, 128, 256)

    h0 = 16 * r
    q = torch.cat([image(s["ia_main"][r])[:, h0:h0 + 16], image(s["ia_tail"][r])[:, h0:h0 + heads - 16]], 1)
    rows = R.step_writes(batch.tables.table, batch.slots).k_rows.to(st.ctx.device)
    k = st.caches[i]["cache"].reshape(-1, A.HEAD_DIM)[rows]
    return q.contiguous().view(torch.float8_e4m3fn), k.contiguous().view(torch.float8_e4m3fn)


def _code_counts(st: Stack, i: int, batch: F.PagedBatch, n: int, g: A.RankGolden) -> torch.Tensor:
    """int64 [4] of this attention rank: the query codes compared (the main heads' only where the plan's instance
    writes their records), those differing from the golden's, the step K codes, those differing."""
    kq, kk = _kernel_codes(st, i, batch, n, tp7.heads_of_rank(st.ctx.rank))
    gq, gk = g.q.to(torch.float8_e4m3fn), g.step_k.to(torch.float8_e4m3fn)
    seg = tp7_batch.SEGMENTS[tp7_batch.segment_of(len(batch.pasts))].name if st.segmented else None
    if seg in Q8_ON_CHIP:
        kq, gq = kq[:, 16:], gq[:, 16:]
    return torch.tensor([kq.numel(), int((kq.view(torch.uint8) != gq.view(torch.uint8)).sum()), kk.numel(),
                         int((kk.view(torch.uint8) != gk.view(torch.uint8)).sum())], dtype=torch.int64,
                        device=st.ctx.device)


def _gate_last_layer(ctx: Ctx, st: Stack, batch: F.PagedBatch, before: dict, *, k_scale: float, shape: str,
                     inputs: tuple[torch.Tensor, torch.Tensor] | None = None) -> R.PrecisionReport:
    """The window's last layer on its own inputs (every layer gated on the kernel's values of its inputs, as the
    single-request stack's check does): attention rows against the exact-softmax golden on the kernel's selection
    (``before``: this rank's pools of the layer as the call read them), under the absolute or the relative gate of the
    call's distribution (``tp7_batch_attn_reference.gate_mode``: K history scale ``k_scale``, selection ``shape``,
    history lengths); that selection and the index kernel's other outputs against the index reference (``_index_gate``);
    MoE rows against the MoE golden on the kernel's attention rows, expert choice, norm statistic and activations.
    ``inputs``: the kernel's (hidden_states, residual_out) of the layer before the last (a window of more layers);
    without them only BF16(x + r) of that layer is known (the capture row), which is not what the attention reads (x
    and r separately), so the attention gate is then reported, not enforced."""
    i = st.count - 1
    layer = st.first + i
    n = tp7_batch.TOKENS_PER_REQUEST * len(batch.pasts)
    rep = R.PrecisionReport(layer)
    attn_enforced = True
    if st.count > 1 and inputs is not None:
        x_in, r_in = inputs
    elif st.count > 1:
        x_in, r_in = st.aux[0][:n], torch.zeros_like(st.aux[0][:n])
        attn_enforced = False
    else:
        x_in, r_in = st.x[:n], st.residual[:n]
    res = (x_in.float() + r_in.float()).bfloat16()
    ia = st.weights.ia(layer)
    golden_weights = dict(ia)
    full = {k: _gather_weight(ia[k], d) for k, d in (("wq", 0), ("wq_scales", 0), ("wo", 1), ("wo_scales", 1))}
    if ctx.rank:
        h0, nh = tp7.head_base_of_rank(ctx.rank), tp7.heads_of_rank(ctx.rank)
        for k, width, d in (("wq", 256, 0), ("wq_scales", 256, 0), ("wo", 192, 1), ("wo_scales", 6, 1)):
            golden_weights[k] = full[k].narrow(d, h0 * width, nh * width).contiguous()
    del full
    policy, source = _policy(st.ext, n)
    flat = torch.full((n, 128), -1, dtype=torch.long, device=ctx.device)
    if ctx.rank:
        lists = st.selection_lists(i, n)
        g = A.rank_golden(golden_weights, tp7.heads_of_rank(ctx.rank), x_in, r_in, batch.slots, before["cache"],
                          batch.tables.table, st.rope, lists, policy)
        parts = (g.staged.float(), g.pure.double(), g.emulated.float())
        for t, ids in enumerate(lists):
            flat[t, :ids.numel()] = ids.to(ctx.device)
        codes = _code_counts(st, i, batch, n, g)
        del g
    else:
        zeros = torch.zeros((n, HIDDEN), dtype=torch.float32, device=ctx.device)
        parts = (zeros, zeros.double(), zeros)
        codes = torch.zeros(4, dtype=torch.int64, device=ctx.device)
    dist.all_reduce(codes)
    q_n, q_off, k_n, k_off = codes.tolist()
    rep.stats["codes"] = {"q8": q_n, "q8_off_golden": q_off, "k8": k_n, "k8_off_golden": k_off}
    if attn_enforced and (q_off > CODE_FLIP_MAX * q_n or k_off > CODE_FLIP_MAX * k_n):
        rep.failures.append(f"E4M3 codes off the golden: query {q_off} / {q_n}, step K {k_off} / {k_n} "
                            f"(at most {CODE_FLIP_MAX:g} of each)")
    if ctx.rank and not _gather_equal_group(flat, ctx.attention_ranks):
        rep.failures.append("the selection records differ across the attention ranks")
    if st.stack._layers[i].look:  # the index reads the ring slot of the layer lookahead_distance back
        x_idx = st.ring[(layer - st.model.lookahead_distance) % len(st.ring)][:n]
    else:
        x_idx = x_in.float() + r_in.float() if attn_enforced else None
    index_failures, rep.stats["index"] = _index_gate(ctx, st, batch, i, flat, before, x_idx)
    rep.failures += index_failures
    golden = A.combine_ranks(A.gather_partials(parts[0], ctx.rank), "staged")
    pure = A.combine_ranks(A.gather_partials(parts[1], ctx.rank), "pure")
    emulated = A.combine_ranks(A.gather_partials(parts[2], ctx.rank), "staged")
    del parts
    mode = A.gate_mode(k_scale=k_scale, shape=shape)
    gate = A.attention_gate(st.out["attn_out"], golden, len(batch.pasts), pure=pure, emulated=emulated, mode=mode,
                            floor_gate=FLOOR_GATE)
    if attn_enforced:
        rep.failures += gate.failures
    else:
        rep.stats["attn_gate_report_only"] = gate.failures[:16]
    rep.stats.update(gate.stats)
    rep.stats["attn_inputs"] = ("the kernel's x, r of the layer" if attn_enforced
                                else "BF16(x + r) of the capture row (report only)")
    rep.stats.update(k_scale=k_scale, selection=shape, policy={
        "segments": policy.segments, "tail_ksplits": policy.tail_ksplits,
        "oproj_group_tokens": policy.oproj_group_tokens, "item_form": policy.item_form, "source": source})
    del golden, pure, emulated
    moe_w = {k: v for k, v in st.weights.moe(layer).items()
             if not (layer in st.model.dense_ffn_layers and k in F.SHARED_EXPERT)}
    kind = "mxfp8" if layer in st.model.dense_ffn_layers else "nvfp4"
    from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as M

    sub, record_ids = _moe_substitutes(st, i, n, M.has_shared(moe_w))
    if not torch.equal(record_ids.to(st.out["route_ids"].device).long(), st.out["route_ids"][:n].long()):
        rep.failures.append("the MoE arena's route records differ from route_ids")
    g = R.moe_golden_rows(st.out["attn_out"][:n], res, moe_w, kind, st.out["route_ids"][:n],
                          reduce=_all_reduce_sum, substitutes=sub)
    R.moe_gate(rep, st.out, g, n)
    if kind == "nvfp4":
        _router_logit_gate(rep, st, i, n, res, moe_w, sub["rs"])
    else:
        # A dense-FFN layer has no router (zero weights, experts 0..3 at 0.5 by bias); the dense-FFN body does not
        # evaluate the zero router, so there are no router partial records to read. Its routing is covered by the
        # route-record check above (route records == route_ids == 0..3).
        rep.stats["router_logit_gate"] = "n/a: dense-FFN layer (no router; route records checked)"
    if not torch.equal(st.out["residual_out"][:n], g["residual_out"]):
        rep.failures.append("residual_out differs from BF16(attn_out + residual)")
    return rep


def _index_gate(ctx: Ctx, st: Stack, batch: F.PagedBatch, i: int, flat: torch.Tensor, before: dict,
                x_idx: torch.Tensor | None) -> tuple[list[str], dict]:
    """Rank0's index kernel of layer ``i`` on the call (collective: the attention ranks' selection ``flat``, equal on
    them, goes to rank0): ``tp7_batch_indexer_check.check_index_call`` on the kernel's projection rows and Q images
    (the layer's index arena), the selection, the pools before (``before``) and after the call and the histogram and
    group-maximum rows; the projection is reported against the index input rows ``x_idx`` when they are known. Returns
    rank0's failures and statistics (none on the attention ranks)."""
    dist.broadcast(flat, src=1)
    if ctx.rank:
        return [], {}
    from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_check as IC

    t = st.stack._layers[i].index["tensors"]
    v = IC.arena_views(t["arena"], len(batch.pasts), st.stack.geometry["max_context"])
    after = st.caches[i]
    call = IC.IndexCall(
        pasts=list(batch.pasts), rids=list(batch.req_ids), x_idx=x_idx,
        weights={"idx_wq": t["wq"], "idx_wq_scales": t["wq_scales"], "idx_wk": t["wk"], "idx_wk_scales": t["wk_scales"],
                 "input_gamma": t["input_gamma"], "idx_q_gamma": t["q_gamma"], "idx_k_gamma": t["k_gamma"],
                 "idx_compress_query": t["compress_query"]},
        rope=st.rope, block_table=batch.tables.table.cpu(), ring_before=before["idx_tail"],
        ki_codes_before=before["pool_ki"], ki_scales_before=before["pool_ki_scales"],
        force_begin=st.model.idx_force_begin, force_end=st.model.idx_force_end, epoch=None)
    views = IC.IndexViews(qk=v["qk"], q_images=v["q_images"], ids=flat.to(torch.int32), records=None,
                          ring_after=after["idx_tail"], ki_codes_after=after["pool_ki"],
                          ki_scales_after=after["pool_ki_scales"], hist_rows=v["hist_rows"], group_rows=v["group_rows"],
                          xq_codes=v["xq_codes"], xq_scales=v["xq_scales"])
    r = IC.check_index_call(call, views)
    stats = {"tokens": r.tokens, "selections_equal_exact": r.exact_selections,
             "projection": {"source": r.source, "certified": r.certified, "other": r.other,
                            "q_codes_off_exact": r.q_codes_off_exact, "q_scales_off_exact": r.q_scales_off_exact,
                            "selections_off_exact": r.selections_off_exact, "certified_rows": r.certified_rows,
                            "other_rows": r.other_rows, "xq_codes_off_rows": r.xq_codes_off_rows}}
    return [f"index: {f}" for f in r.failures], stats


def _router_logit_gate(rep: R.PrecisionReport, st: Stack, i: int, n: int, res: torch.Tensor, moe_w: dict,
                       rs: torch.Tensor) -> None:
    """Sum the layer's four split logits in order and compare with the exact dot product of its normalized
    BF16 activations and BF16 gate weights, using the FP32 accumulation bound."""
    from types import SimpleNamespace

    from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as M

    lay = {k: int(v) for k, v in dict(st.ext.MOE_ARENA).items()}
    base = int(st.slot(i)["moe"][st.ctx.rank])
    raw = st.ext.address_view(base + lay["router_part"], n * M.ROUTER_SPLITS * M.EXPERTS * 8, st.ctx.device.index)
    part = M.decode_router_partials(raw.clone().view(n, -1))
    golden = M.router_golden(st.out["attn_out"][:n], res, moe_w, rs)
    gate = M.router_logit_gate(golden, SimpleNamespace(router_partials=part))
    rep.failures += [f"router: {f}" for f in gate.failures]
    rep.stats.update({f"router_{k}" if not k.startswith("router") else k: v for k, v in gate.stats.items()})


def _policy(ext, n_tokens: int) -> tuple[A.Policy, str]:
    """The attention kernel's numerics policy at N (its policy_dump when the extension exports one, else the default
    policy table): the item partition of the item-numerics emulation, in the item form of --item-emulation."""
    dump = getattr(ext, "policy_dump", None)
    if dump is not None:
        try:
            return A.policy_from_dump(dump(n_tokens), item_form=ITEM_FORM), "extension"
        except (TypeError, ValueError, KeyError):
            pass
    return A.policy_for(n_tokens, item_form=ITEM_FORM), "policy table mirror"


def _all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(t)
    return t


def _gather_weight(value: torch.Tensor, dim: int) -> torch.Tensor:
    parts = [torch.empty_like(value) for _ in range(WORLD)]
    dist.all_gather(parts, value.contiguous())
    return torch.cat(parts, dim=dim)


def _gather_equal_group(t: torch.Tensor, group) -> bool:
    size = dist.get_world_size(group)
    parts = [torch.empty_like(t) for _ in range(size)]
    dist.all_gather(parts, t.contiguous(), group=group)
    return all(torch.equal(parts[0], p) for p in parts[1:])


def _selection_shape(ki_mode: str) -> str:
    """The selection distribution of the precision cells: the real index keys give the real top-k selection (the
    attention gate's defining one); random or tied keys give another."""
    return "topk" if ki_mode == "real" else f"ki_{ki_mode}"


def _windows(model: ModelConfig, group: R.CellGroup, limit: int | None) -> list[tuple[int, int]]:
    out = [(layer, 1) for layer in group.single_layers if layer < model.num_layers]
    out += [(a, b - a + 1) for a, b in group.chain_windows if b < model.num_layers]
    return out[:limit] if limit else out


def precision_plan(model: ModelConfig, names: str, limit: int | None) -> list[tuple[tuple[int, int], list]]:
    """[((first layer, layers), [(label, pasts)])]: every window of the selected cells' groups (``names``: comma list
    of tp7_batch_reference.cell_groups names and labels; at most ``limit`` windows per group) with the cells it gates,
    in group order (one plan per window)."""

    plan: dict[tuple[int, int], list] = {}
    for group, cells in R.select_cells(names):
        for window in _windows(model, group, limit):
            plan.setdefault(window, []).extend(cells)
    return list(plan.items())


def check_precision_functional(ctx: Ctx, args) -> dict:
    model = ModelConfig()
    poison_cells = {"B8@4K", "B9@128Kedge", "1Mx1+4Kx7"}
    report = {"cells": []}
    want = set(args.checks.split(","))
    for (first, count), cells in precision_plan(model, args.cells, args.windows):
        cap = max(len(p) for _, p in cells)
        pasts_all = [p for _, ps in cells for p in ps]
        max_context = max(pasts_all)
        pool_pages = max(sum(F.pages_of(p) for p in ps) for _, ps in cells) + 3
        st = Stack(ctx, model, first, count, batch_capacity=cap, max_requests=2 * cap + 3, max_context=max_context,
                   pool_pages=pool_pages,
                   index_key_capacity=max(tp7_batch.index_key_capacity_for(ps) for _, ps in cells),
                   segmented=args.segmented)
        # windows of more layers: the same layers but the last, planned alone, give the kernel's own inputs of the
        # last layer (hidden_states and residual_out of the layer before; the window keeps only their BF16 sum)
        pre = (Stack(ctx, model, first, count - 1, batch_capacity=cap, max_requests=2 * cap + 3, max_context=max_context,
                     pool_pages=pool_pages,
                     index_key_capacity=max(tp7_batch.index_key_capacity_for(ps) for _, ps in cells),
                     segmented=args.segmented) if count > 1 else None)
        for label, pasts in cells:
            seed = 7000 + 131 * first + sum(map(ord, label))
            batch = F.make_batch(pasts, seed=seed, max_requests=2 * cap + 3, max_context=max_context,
                                 pool_pages=pool_pages)
            st.load(batch, seed=seed, ki_mode=args.ki_mode, k_scale=args.k_scale)
            n = tp7_batch.TOKENS_PER_REQUEST * len(pasts)
            rec = {"window": [first, first + count - 1], "cell": label, "B": len(pasts)}
            pools_before = [{k: (v.clone() if v is not None else None) for k, v in c.items()} for c in st.caches]
            rows_before = {k: v.clone() for k, v in st.out.items()}
            headers_before = _headers(st) if "functional" in want else None
            _call(ctx, st.call, f"{label} eager")
            eager = st.snapshot()
            if args.hashes:
                rec["hashes"] = _call_hashes(ctx, st, batch, n)
            headers_after = _headers(st) if "functional" in want else None
            inputs, pre_failures = None, []
            if pre is not None and "precision" in want:
                pre.load(batch, seed=seed, ki_mode=args.ki_mode, k_scale=args.k_scale)
                _call(ctx, pre.call, f"{label} window but the last layer")
                inputs = (pre.out["hidden_states"][:n].clone(), pre.out["residual_out"][:n].clone())
                if not F.agree_all(torch.equal(pre.out["output"][:n], st.aux[0][:n])):
                    pre_failures.append("the layers but the last, run alone, give another BF16(x + r) than the "
                                        "window's capture row")
            failures: list[str] = []
            for i in range(st.count):
                failures += R.page_guard(pools_before[i], st.caches[i],
                                         R.step_writes(batch.tables.table, batch.slots))
            failures += R.rows_guard(rows_before, st.out, n)
            failures += _header_failures(st, headers_before, headers_after, len(pasts), f"{label} eager")
            if "precision" in want:
                rep = _gate_last_layer(ctx, st, batch, pools_before[-1], k_scale=args.k_scale,
                                       shape=_selection_shape(args.ki_mode), inputs=inputs)
                failures += pre_failures + rep.failures
                rec["precision"] = rep.stats
            if "functional" in want:
                rec["ranks_equal"] = F.agree_all(all(_gather_equal(v[:n]) for v in eager.values()))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    st.call()
                runs = []
                for _ in range(3):
                    with ctx.wd.bounded(DEADLINE, f"{label} replay"):
                        graph.replay()
                    runs.append(st.snapshot())
                rec["graph_equals_eager"] = F.agree_all(all(torch.equal(eager[k], runs[0][k]) for k in eager))
                rec["replays_equal"] = F.agree_all(all(torch.equal(runs[0][k], r[k]) for r in runs[1:] for k in eager))
                del graph
                if label in poison_cells:
                    # Collective, in this order on every rank: the previous call complete everywhere (the peers'
                    # kernels write into this rank's arenas), the fills (this rank's pools, then its slab), the
                    # stream synchronized, a barrier before any rank starts the next call (moe_slab_poison
                    # synchronizes the stream, which also covers the pool fills queued before it, and barriers).
                    torch.cuda.synchronize()
                    dist.barrier()
                    F.poison_paged_pools(st.caches, ctx.rank, batch)
                    st.ext.moe_slab_poison(st.stack._slab["base"], st.stack._slab["pool"], 0x7FC07FC0,
                                           ctx.device.index)
                    with ctx.wd.bounded(DEADLINE, f"{label} poisoned"):
                        st.call()
                    rec["poison_unchanged"] = F.agree_all(all(torch.equal(eager[k], st.out[k]) for k in eager))
            rec["failures"] = _collect(failures)
            rec["ok"] = not any(rec["failures"]) and all(rec.get(k, True) for k in (
                "ranks_equal", "graph_equals_eager", "replays_equal", "poison_unchanged"))
            report["cells"].append(rec)
            if ctx.rank == 0:
                print(f"RESULT cell {label} window {first}..{first + count - 1} ok={rec['ok']}", flush=True)
        st.close()
        if pre is not None:
            pre.close()
    report["cells_run"] = [[c["cell"], *c["window"]] for c in report["cells"]]
    report["status"] = "PASS" if report["cells"] and all(c["ok"] for c in report["cells"]) else "FAIL"
    return report


# ============================================================================================ evolution
def check_evolution(ctx: Ctx, args) -> dict:
    model = ModelConfig(num_layers=16, dense_ffn_layers=(0,))
    rng = random.Random(6001)
    sequence = (1, 5, 1, 40, 2)
    tier = 4096
    max_context = tier + 8 * len(sequence) + 64
    max_requests = 64
    # Resident request 0 owns a contiguous page run long enough for the single-request stack's cache layout.
    cap1 = max_context + 15
    local = tp7.local_blocks(cap1)
    run_pages = -(-(local * 16 * WORLD) // tp7_batch.PAGE_TOKENS)
    pool_pages = run_pages + max(sequence) * F.pages_of(max_context) + 8
    st = Stack(ctx, model, 0, model.num_layers, batch_capacity=max(sequence), max_requests=max_requests,
               max_context=max_context, pool_pages=pool_pages,
               index_key_capacity=max(sequence) * tp7_batch.index_key_words(max_context), segmented=args.segmented)
    single = tp7.IaMoeStackAttentionTp7Wrapper()
    with ctx.wd.bounded(PLAN_DEADLINE, "plan single"):
        single.plan(rank=ctx.rank, world_size=WORLD, device=ctx.device, cache_capacity=cap1,
                layers=F.BatchLayers(StackLayerArgs(F.Tp7MoeWeights(st.weights.base, checkpoint_router=False), model,
                                                    tp7_batch.MOE_ALL_PLAN_TENSORS), model, 0.0, dense_shared=True),
                first_layer=0, lookahead_distance=model.lookahead_distance, lookahead_source=model.lookahead_source)
    tables = F.BlockTables(max_requests, max_context, pool_pages)
    tables.table[0, :run_pages] = torch.arange(run_pages, dtype=torch.int32)
    free = list(range(run_pages, pool_pages))
    rng.shuffle(free)
    past = {0: F.make_pasts(tier, 1, seed=1)[0]}
    joined: set[int] = set()
    report = {"steps": []}
    for step, b in enumerate(sequence):
        others = [r for r in past if r != 0]
        while len(others) < b - 1:  # requests join with a prefix written straight into their pages
            rid = 1 + max([0] + list(past))
            past[rid] = F.make_pasts(tier, 1, seed=100 + rid)[0]
            need = F.pages_of(max_context)
            tables.table[rid, :need] = torch.tensor(free[:need], dtype=torch.int32)
            free = free[need:]
            others.append(rid)
        members = [0] + rng.sample(others, b - 1) if b > 1 else [0]
        for rid in others:  # requests leave; their pages return to the pool
            if rid not in members:
                del past[rid]
                row = tables.table[rid]
                free += row[row >= 0].tolist()
                row.fill_(-1)
                joined.discard(rid)
        batch = F.PagedBatch([past[r] for r in members], members, tables, max_requests, max_context)
        fresh = [r for r in members if r not in joined]
        if fresh:
            sub = F.PagedBatch([past[r] for r in fresh], fresh, tables, max_requests, max_context)
            F.fill_paged_prefix(st.caches, ctx.rank, sub, rope=st.rope, index_weights=st.weights.ia, seed=900 + step,
                                k_scale=args.k_scale)
            joined.update(fresh)
        rec = {"step": step, "B": b, "path": "single" if b == 1 else "batch"}
        failures: list[str] = []
        if b == 1:
            views = []
            for c in st.caches:
                if ctx.rank:
                    views.append({"cache": c["cache"].narrow(0, 0, local * 16 * WORLD), "idx_cache": None,
                                  "idx_cache_scales": None, "idx_tail": None})
                else:
                    blocks = -(-cap1 // 16)
                    views.append({"cache": None, "idx_cache": c["pool_ki"].narrow(0, 0, blocks),
                                  "idx_cache_scales": c["pool_ki_scales"].narrow(0, 0, blocks),
                                  "idx_tail": c["idx_tail"][0]})
            p = past[0]
            word = torch.tensor([p], dtype=torch.int32, device=ctx.device)
            pos = torch.arange(p, p + 8, dtype=torch.int64, device=ctx.device)
            rows = {k: v[:8] for k, v in st.out.items()}
            with ctx.wd.bounded(DEADLINE, f"evolution step {step} single"):
                single.run(st.x[:8], st.residual[:8], past=word, past_max=cap1 - 8, positions=pos, rope=st.rope,
                       ring=[r[:8] for r in st.ring], caches=views, idx_force_begin=model.idx_force_begin,
                       idx_force_end=model.idx_force_end, **rows)
        else:
            for parity in (0, 1):
                F.write_batch(st.requests, parity, batch)
                st.requests.validate_requests(parity)
            before = {k: (v.clone() if v is not None else None) for k, v in st.caches[-1].items()}
            _call(ctx, st.call, f"evolution step {step}")
            # the history: the prefix (K history of --k-scale, the real index keys) and the rows the earlier steps'
            # kernels wrote, the real top-k selection
            rep = _gate_last_layer(ctx, st, batch, before, k_scale=args.k_scale, shape=_selection_shape("real"))
            del before
            failures += rep.failures
            rec["precision"] = rep.stats
        n = 8 * b
        rec["ranks_equal"] = F.agree_all(all(_gather_equal(v[:n]) for v in st.out.values()))
        rec["failures"] = _collect(failures)
        rec["ok"] = rec["ranks_equal"] and not any(rec["failures"])
        report["steps"].append(rec)
        for rid in members:  # accept 1 .. 8 rows of every request
            past[rid] += rng.randint(1, 8)
    st.close()
    single.close()
    report["cells_run"] = [f"step {s['step']} B={s['B']}" for s in report["steps"]]
    report["status"] = "PASS" if report["steps"] and all(s["ok"] for s in report["steps"]) else "FAIL"
    return report


# ============================================================================================ decode steps
def check_steps(ctx: Ctx, args) -> dict:
    """DECODE_STEPS on one sparse layer (DECODE_LAYER) of a segmented plan at history tier ``args.steps_tier``: the
    rows a step's kernel writes are the next steps' history (the copy of another segment reads them)."""

    model = ModelConfig()
    tier, layer = args.steps_tier, DECODE_LAYER
    rng = random.Random(6101)
    max_context = tier + 8 * len(DECODE_STEPS) + 64
    max_requests = 2 * F.MAX_REQUESTS + 3
    per_req = F.pages_of(max_context)
    pool_pages = max_requests * per_req + 3
    st = Stack(ctx, model, layer, 1, batch_capacity=max(DECODE_STEPS), max_requests=max_requests,
               max_context=max_context, pool_pages=pool_pages,
               index_key_capacity=max(DECODE_STEPS) * tp7_batch.index_key_words(max_context), segmented=args.segmented)
    tables = F.BlockTables(max_requests, max_context, pool_pages)
    free = list(range(pool_pages))
    rng.shuffle(free)
    past: dict[int, int] = {}
    joined: set[int] = set()
    report = {"steps": [], "tier": tier, "layer": layer}
    for step, b in enumerate(DECODE_STEPS):
        others = sorted(r for r in past if r != 0)
        stay = rng.sample(others, min(len(others), b // 2))
        unused = [r for r in range(1, max_requests) if r not in past]
        members = [0] + stay + rng.sample(unused, b - 1 - len(stay))
        for rid in [r for r in past if r not in members]:  # leavers return their pages
            row = tables.table[rid]
            free += row[row >= 0].tolist()
            row.fill_(-1)
            del past[rid]
            joined.discard(rid)
        for rid in members:  # joiners: a history at the tier and their pages
            if rid not in past:
                past[rid] = F.make_pasts(tier, 1, seed=100 + 131 * step + rid, forced=False)[0]
                tables.table[rid, :per_req] = torch.tensor(free[:per_req], dtype=torch.int32)
                free = free[per_req:]
        batch = F.PagedBatch([past[r] for r in members], members, tables, max_requests, max_context)
        fresh = [r for r in members if r not in joined]
        if fresh:
            sub = F.PagedBatch([past[r] for r in fresh], fresh, tables, max_requests, max_context)
            F.fill_paged_prefix(st.caches, ctx.rank, sub, rope=st.rope, index_weights=lambda i: st.weights.ia(layer + i),
                                seed=900 + step, k_scale=args.k_scale)
            joined.update(fresh)
        for parity in (0, 1):
            F.write_batch(st.requests, parity, batch)
            st.requests.validate_requests(parity)
        g = torch.Generator(device=ctx.device).manual_seed(7100 + step)
        for t in (st.x, st.residual, *st.ring):
            t.copy_((torch.randn(t.shape, generator=g, device=ctx.device) * 0.2).bfloat16())
        n = tp7_batch.TOKENS_PER_REQUEST * b
        before = {k: (v.clone() if v is not None else None) for k, v in st.caches[0].items()}
        rows_before = {k: v.clone() for k, v in st.out.items()}
        _call(ctx, st.call, f"steps step {step} B={b}")
        failures = R.page_guard(before, st.caches[0], R.step_writes(batch.tables.table, batch.slots))
        failures += R.rows_guard(rows_before, st.out, n)
        rep = _gate_last_layer(ctx, st, batch, before, k_scale=args.k_scale, shape=_selection_shape("real"))
        del before, rows_before
        failures += rep.failures
        rec = {"step": step, "B": b, "segment": tp7_batch.segment_of(b), "precision": rep.stats,
               "ranks_equal": F.agree_all(all(_gather_equal(v[:n]) for v in st.out.values()))}
        rec["failures"] = _collect(failures)
        rec["ok"] = rec["ranks_equal"] and not any(rec["failures"])
        report["steps"].append(rec)
        if ctx.rank == 0:
            p = rep.stats
            print(f"RESULT steps step {step} B={b} ok={rec['ok']} gate={p.get('gate_mode')} "
                  f"attn_rel_l2_max={p.get('attn_rel_l2_max', -1):.4f} moe={p.get('hidden_states_rel_l2_max', -1):.2e}",
                  flush=True)
        for rid in members:  # accept 1 .. 8 rows of every request
            past[rid] += rng.randint(1, 8)
    st.close()
    report["cells_run"] = [f"step {s['step']} B={s['B']}" for s in report["steps"]]
    report["status"] = "PASS" if report["steps"] and all(s["ok"] for s in report["steps"]) else "FAIL"
    return report


# ============================================================================================ re-plan
# The re-plan check's calls, in this order on one sparse layer (DECODE_LAYER) of a segmented plan: the first three calls
# of a fresh slot (epochs 1, 2, 3), attn_b5_8 first.
REPLAN_CELLS = ("B5@4K", "B9@4K", "B17@4K")


def _replan_calls(ctx: Ctx, st: Stack, cells, cfg: dict) -> list[dict]:
    """One call per cell on ``st``, each after loading the cell's batch: the row hashes of every call."""
    out = []
    for label, pasts in cells:
        seed = 7300 + sum(map(ord, label))
        batch = F.make_batch(pasts, seed=seed, **cfg)
        st.load(batch, seed=seed)
        _call(ctx, st.call, f"re-plan {label}")
        out.append(_row_hashes(st, batch, tp7_batch.TOKENS_PER_REQUEST * len(pasts)))
    return out


def _fill_fresh_looking(ctx: Ctx, st: Stack) -> None:
    """Every byte of this rank's slab as the first call of a fresh plan would take it for current (collective, after
    the plan's last call): the headers and the control pages zero (a fresh slot's counters and epoch words), every
    data word of the arenas 1 (the epoch of a slot's first call: every ABI record format's tag of that call;
    moe_slab_poison keeps the zeroed headers), and the self-validating records of attn_b9_16, attn_b17_32 and attn_b5_8
    of epoch 1 at their positions in every slot's panel and PV record regions (attn_b5_8's last: the PV records the
    first call reads)."""

    slab, r, dev = st.stack._slab, ctx.rank, ctx.device.index
    torch.cuda.synchronize()
    dist.barrier()
    own = st.ext.address_view(slab["base"], slab["bytes"], dev)
    chunk = 1 << 28
    for i in range(0, own.numel(), chunk):
        own[i:i + chunk].zero_()
    st.ext.moe_slab_poison(slab["base"], slab["pool"], 1, dev)  # synchronizes and barriers
    for i in range(int(slab["pool"])):
        views = _record_views(st, st.ext.slab_slot(slab, i))
        for seg in ("b9_16", "b17_32", "b5_8"):
            S.own(seg, *views, 1, 1)
    torch.cuda.synchronize()
    dist.barrier()


def check_replan(ctx: Ctx, args) -> dict:
    """A plan (the process's first when the check runs first), REPLAN_CELLS' calls, every byte of its slab filled as a
    fresh plan's first calls would take it for current (_fill_fresh_looking), the plan closed, the same plan again in
    the process on the same devices: its calls bitwise equal to the first plan's (per-request hashes of every output
    row and written K row). Reported: whether the second slab has the first one's address on every rank and its nonzero
    bytes before its first call."""

    model = ModelConfig()
    cells = [c for _, cs in R.select_cells(",".join(REPLAN_CELLS)) for c in cs]
    order = {label: i for i, label in enumerate(REPLAN_CELLS)}
    cells.sort(key=lambda c: order[c[0]])
    cap = max(len(p) for _, p in cells)
    cfg = {"max_requests": 2 * cap + 3, "max_context": max(max(p) for _, p in cells),
           "pool_pages": max(sum(F.pages_of(x) for x in p) for _, p in cells) + 3}

    def stack() -> Stack:
        return Stack(ctx, model, DECODE_LAYER, 1, batch_capacity=cap, max_requests=cfg["max_requests"],
                     max_context=cfg["max_context"], pool_pages=cfg["pool_pages"],
                     index_key_capacity=max(tp7_batch.index_key_capacity_for(p) for _, p in cells), segmented=True)

    first = stack()
    base0 = int(first.stack._slab["base"])
    hashes0 = _replan_calls(ctx, first, cells, cfg)
    _fill_fresh_looking(ctx, first)
    if args.replan_control:
        # the negative control: the same calls on the filled slab of the first plan, not closed and planned again
        control = _replan_calls(ctx, first, cells, cfg)
        first.close()
        seen = [label for (label, _), h0, h1 in zip(cells, hashes0, control) if h0 != h1]
        report = {"control": True, "cells_run": [c[0] for c in cells], "cells_differing": _collect(seen)}
        report["status"] = "PASS" if any(report["cells_differing"]) else "FAIL"
        if ctx.rank == 0:
            print(f"RESULT replan control {report['status']} (the fill is taken for current: calls differ)", flush=True)
        return report
    first.close()
    torch.cuda.synchronize()
    second = stack()
    slab = second.stack._slab
    own = second.ext.address_view(slab["base"], slab["bytes"], ctx.device.index)
    chunk = 1 << 28
    nonzero = sum(int(torch.count_nonzero(own[i:i + chunk])) for i in range(0, own.numel(), chunk))
    del own
    same = F.agree_all(int(slab["base"]) == base0)
    hashes1 = _replan_calls(ctx, second, cells, cfg)
    second.close()
    failures = []
    for (label, pasts), h0, h1 in zip(cells, hashes0, hashes1):
        for kind, hashes in h0.items():
            bad = [b for b, (x, y) in enumerate(zip(hashes, h1[kind])) if x != y]
            if bad:
                failures.append(f"{label}: {kind} of the second plan differs from the first plan's in requests {bad}")
    report = {"cells_run": [c[0] for c in cells], "same_slab_address": same,
              "second_slab_nonzero_bytes": _collect([str(nonzero)]), "failures": _collect(failures)}
    report["status"] = "PASS" if not any(report["failures"]) else "FAIL"
    if ctx.rank == 0:
        print(f"RESULT replan {report['status']} same_slab_address={same}", flush=True)
    return report


# ============================================================================================ stale records
# The stale check's cells (one segmented plan of DECODE_LAYER): attn_b5_8 at B = 5..8 of 4K histories and at the 128K
# edge, attn_b9_16 at B = 9 (G = 2: its segment records), 12 and 16, attn_b17_32 at B = 17 and 18 (the wide split) and
# 24 and 32 (the pair tags of two token groups).
STALE_CELLS = ("B5@4K", "B6@4K", "B7@4K", "B8@4K", "B8@128Kedge", "B9@4K", "B12@4K", "B16@4K", "B17@4K", "B18@4K",
               "B24@4K", "B32@4K")


def _slot_epochs(st: Stack) -> tuple[list[int], list[int]]:
    """This attention rank's main and tail arena epoch words (one per CTA) of the window's last layer's slot."""
    s, r, dev = st.slot(st.count - 1), st.ctx.rank, st.ctx.device.index

    def words(arena: str) -> list[int]:
        v = st.ext.address_view(int(s[arena][r]) + A.EPOCH_ATTN_OFF, 4 * A.GRID, dev)
        return [w & 0xFFFFFFFF for w in v.view(torch.int32).tolist()]

    return words("ia_main"), words("ia_tail")


def _record_views(st: Stack, s: dict):
    """Record views (tp7_batch_stale_records.views) of this rank's panel region and of the PV record regions of the
    main and the tail IA arena of slot ``s`` (a slab_slot)."""
    r, dev = st.ctx.rank, st.ctx.device.index
    off = int(st.ext.SEL_REC_OFFSET) - S.PV_IN_BYTES
    return S.views(st.ext.address_view(int(s["panel"]), S.PANEL_BYTES, dev),
                   *(st.ext.address_view(int(s[a][r]) + off, S.PV_IN_BYTES, dev) for a in ("ia_main", "ia_tail")))


def check_stale(ctx: Ctx, args) -> dict:
    """Per STALE_CELLS cell, a clean call, then one call after each fill class of tp7_batch_stale_records (the
    attention ranks' panel and PV record regions of the slot) and after the slab poison with the last call's epoch
    words, each with every output row and written K row equal to the clean call's (per-request hashes)."""

    model = ModelConfig()
    cells = [c for _, cs in R.select_cells(",".join(STALE_CELLS)) for c in cs]
    cap = max(len(p) for _, p in cells)
    max_context = max(max(p) for _, p in cells)
    max_requests = 2 * cap + 3
    pool_pages = max(sum(F.pages_of(x) for x in p) for _, p in cells) + 3
    st = Stack(ctx, model, DECODE_LAYER, 1, batch_capacity=cap, max_requests=max_requests, max_context=max_context,
               pool_pages=pool_pages, index_key_capacity=max(tp7_batch.index_key_capacity_for(p) for _, p in cells),
               segmented=True)
    report = {"cells": [], "layer": DECODE_LAYER, "classes": list(S.CLASSES)}
    for label, pasts in cells:
        seg = tp7_batch.SEGMENTS[tp7_batch.segment_of(len(pasts))].name
        seed = 7000 + 131 * DECODE_LAYER + sum(map(ord, label))
        batch = F.make_batch(pasts, seed=seed, max_requests=max_requests, max_context=max_context,
                             pool_pages=pool_pages)
        st.load(batch, seed=seed)
        n = tp7_batch.TOKENS_PER_REQUEST * len(pasts)
        _call(ctx, st.call, f"{label} clean")
        clean = _row_hashes(st, batch, n)
        failures: list[str] = []
        for cls in S.CLASSES:
            # Collective, in this order on every rank: the previous call complete everywhere (the peers' kernels write
            # into this rank's arenas), this rank's fills, the stream synchronized, a barrier before any rank starts
            # the call (moe_slab_poison synchronizes and barriers itself).
            torch.cuda.synchronize()
            dist.barrier()
            epochs = (0, 0)
            if ctx.rank:
                main, tail = _slot_epochs(st)
                if len(set(main)) != 1 or len(set(tail)) != 1:
                    failures.append(f"{cls}: the CTAs' epoch words differ before the call")
                epochs = ((main[0] + 1) & 0xFFFFFFFF, (tail[0] + 1) & 0xFFFFFFFF)
            if cls == S.SLAB_LAST_EPOCH:
                st.ext.moe_slab_poison(st.stack._slab["base"], st.stack._slab["pool"], -1, ctx.device.index)
            else:
                if ctx.rank:
                    views = _record_views(st, st.slot(st.count - 1))
                    S.fill(cls, seg, *views, *epochs)
                    failures += [f"{cls}: invalid fill, {f}" for f in S.forged(seg, *views, *epochs)]
                torch.cuda.synchronize()
                dist.barrier()
            _call(ctx, st.call, f"{label} {cls}")
            got = _row_hashes(st, batch, n)
            for kind, hashes in clean.items():
                bad = [b for b, (h0, h1) in enumerate(zip(hashes, got[kind])) if h0 != h1]
                if bad:
                    failures.append(f"{cls}: {kind} differs from the clean call in requests {bad}")
            if ctx.rank:
                torch.cuda.synchronize()
                main, tail = _slot_epochs(st)
                if set(main) != {epochs[0]} or set(tail) != {epochs[1]}:
                    failures.append(f"{cls}: the call's epochs are not the fill's {epochs}")
        rec = {"cell": label, "B": len(pasts), "segment": seg, "failures": _collect(failures)}
        rec["ok"] = not any(rec["failures"])
        report["cells"].append(rec)
        if ctx.rank == 0:
            print(f"RESULT stale {label} {seg} ok={rec['ok']}", flush=True)
    st.close()
    report["cells_run"] = [c["cell"] for c in report["cells"]]
    report["status"] = "PASS" if report["cells"] and all(c["ok"] for c in report["cells"]) else "FAIL"
    return report


# ============================================================================================ schedule
SCHEDULE_CONFIGS = ((3, False), (6, False), (6, True))  # (arena pool, lookahead overlap of the index schedule)
SCHEDULE_CALLS = 5


def _schedule_stack(ctx: Ctx, model: ModelConfig, batch: F.PagedBatch, max_context: int, pool: int, overlap: bool,
                    segmented: bool) -> Stack:
    return Stack(ctx, model, 0, model.num_layers, batch_capacity=len(batch.pasts), max_requests=batch.max_requests,
                 max_context=max_context, pool_pages=batch.pool_pages,
                 index_key_capacity=tp7_batch.index_key_capacity_for([max_context] * len(batch.pasts)), arena_pool=pool,
                 overlap=overlap, segmented=segmented)


def _state_differences(a: Stack, b: Stack, n: int) -> list[str]:
    out = [k for k in a.out if not torch.equal(a.out[k][:n], b.out[k][:n])]
    out += [f"ring / aux slot {j}" for j, (x, y) in enumerate(zip(a.ring + a.aux, b.ring + b.aux))
            if not torch.equal(x[:n], y[:n])]
    out += [f"layer {li} pool {k}" for li, (ca, cb) in enumerate(zip(a.caches, b.caches))
            for k, t in ca.items() if t is not None and not torch.equal(t, cb[k])]
    return out


def check_schedule(ctx: Ctx, args) -> dict:
    """Five consecutive calls (each appending eight rows per request; every request's pages allocated for all five
    calls up front, every table validated) of six dense-FFN layers, B = 8 at 4K, on three stacks: arena pool 3 with the
    serial index schedule, pool 6 serial, pool 6 with the lookahead overlap. After every call each stack equals the
    first bitwise (outputs, ring / aux rows, every layer's pools), and the first equals a freshly planned stack given
    its state from just before the call (a first call: no slot of its slab used before). Calls 0 and 1 eager, calls
    2 .. 4 replays of graphs captured after call 1 (the tables move in place)."""
    model = ModelConfig(num_layers=6, dense_ffn_layers=tuple(range(6)), lookahead_distance=2, lookahead_start=2)
    pasts = F.make_pasts(4096, 8, seed=21)
    headroom = tp7_batch.TOKENS_PER_REQUEST * (SCHEDULE_CALLS - 1)
    max_context = max(pasts) + headroom + 64
    batch = F.make_batch(pasts, seed=22, max_context=max_context, headroom=headroom)
    n = tp7_batch.TOKENS_PER_REQUEST * len(pasts)
    stacks = []
    for pool, overlap in SCHEDULE_CONFIGS:
        st = _schedule_stack(ctx, model, batch, max_context, pool, overlap, args.segmented)
        st.load(batch, seed=23)
        stacks.append(st)
    names = [f"pool {p} {'overlap' if o else 'serial'}" for p, o in SCHEDULE_CONFIGS]
    failures: list[str] = []
    graphs = None
    for call in range(SCHEDULE_CALLS):
        step = F.PagedBatch([p + tp7_batch.TOKENS_PER_REQUEST * call for p in pasts], batch.req_ids, batch.tables,
                            batch.max_requests, max_context)
        before = {"caches": [{k: (v.clone() if v is not None else None) for k, v in c.items()} for c in
                             stacks[0].caches],
                  "rows": [t.clone() for t in stacks[0].ring + stacks[0].aux]}
        for st in stacks:
            for parity in (0, 1):
                F.write_batch(st.requests, parity, step)
                st.requests.validate_requests(parity)
        for i, st in enumerate(stacks):
            if graphs is None:
                _call(ctx, st.call, f"schedule call {call} {names[i]}")
            else:
                with ctx.wd.bounded(DEADLINE, f"schedule replay {call} {names[i]}"):
                    graphs[i].replay()
        for name, st in zip(names[1:], stacks[1:]):
            failures += [f"call {call}: {d} of {name} differs from {names[0]}" for d in _state_differences(stacks[0], st,
                                                                                                         n)]
        # the fresh twin: a new plan (pool 6 serial) given the first stack's state from before the call
        twin = _schedule_stack(ctx, model, batch, max_context, 6, False, args.segmented)
        twin.load(batch, seed=23, fill=False)
        for parity in (0, 1):
            F.write_batch(twin.requests, parity, step)
            twin.requests.validate_requests(parity)
        for c, src in zip(twin.caches, before["caches"]):
            for k, v in c.items():
                if v is not None:
                    v.copy_(src[k])
        for t, src in zip(twin.ring + twin.aux, before["rows"]):
            t.copy_(src)
        del before
        _call(ctx, twin.call, f"schedule call {call} fresh stack")
        failures += [f"call {call}: {d} of {names[0]} differs from a fresh stack" for d in
                     _state_differences(stacks[0], twin, n)]
        twin.close()
        if not all(_gather_equal(v[:n]) for v in stacks[0].out.values()):
            failures.append(f"call {call}: outputs differ across ranks")
        if call == 1:
            graphs = []
            for st in stacks:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    st.call()
                graphs.append(g)
    for st in stacks:
        st.close()
    rows = _collect(failures)
    return {"status": "PASS" if not any(rows) else "FAIL", "failures": rows, "calls": SCHEDULE_CALLS,
            "configs": names, "fresh_stack": "pool 6 serial, planned anew per call",
            "cells_run": [f"B{len(pasts)}@4K call {c}" for c in range(SCHEDULE_CALLS)]}


# ============================================================================================ delayed predecessor
# MoeArgsMx in a call's MoE blob: the size and the offsets of the test fields delay_ns (int32) and trace (uint64_t *,
# [kGrid][32] %globaltimer stamps) by the layout test's mirror, whose field order that test pins to moe_m3_abi.h
MOE_ARGS_BYTES = ctypes.sizeof(MoeArgsMx)
DELAY_OFF, TRACE_OFF = MoeArgsMx.delay_ns.offset, MoeArgsMx.trace.offset
DELAY_NS, DELAY_ALL_NS, DELAY_VICTIM, DELAY_REPLAYS = 20000, 5000, 3, 20
# the probe call: rank 0's MoE held back by 1 ms (above any wait of an undelayed NORM); trace rows of 32 stamps for
# the MoE grid (kGrid = 148 CTAs), stamp 0 at the body's entry before the delay, stamp 1 after its NORM
DELAY_PROBE_NS, TRACE_ROWS, TRACE_STAMPS = 1_000_000, 148, 32
DELAY_BATCHES = (2, 4, 5, 8, 9, 16, 17, 32, 33)
LOOKAHEAD0_BATCHES = (2, 5, 9, 17)
# plan -> (arena pool, first layer, layers, lookahead distance)
DELAY_PLANS = {"pool3_w0": (3, 0, 8, 2), "pool3_w4": (3, 4, 16, 2), "pool4_w0": (4, 0, 8, 2), "pool4_w4": (4, 4, 16, 2),
               "lookahead0_w4": (4, 4, 4, 0)}


class _Patched:
    """``obj.name`` replaced by ``value`` inside the block."""

    def __init__(self, obj, name: str, value) -> None:
        self.obj, self.name, self.value = obj, name, value

    def __enter__(self) -> None:
        self.old = getattr(self.obj, self.name)
        setattr(self.obj, self.name, self.value)

    def __exit__(self, *exc) -> bool:
        setattr(self.obj, self.name, self.old)
        return False


def _delayed_call_args(stack, ns: int, traces: torch.Tensor | None = None):
    """The stack's argument blobs of a call with every layer's MoE NORM held back by ``ns`` nanoseconds; with
    ``traces`` ([layers][TRACE_ROWS x TRACE_STAMPS] int64), the MoE of window layer i stamps into row i."""

    orig = stack._call_args

    def call_args(*args, **kwargs):
        kext, ia, tail, moe, aux = orig(*args, **kwargs)
        if traces is not None and len(moe) > traces.shape[0]:
            raise RuntimeError(f"{len(moe)} MoE blobs, {traces.shape[0]} trace rows")
        out = []
        for i, blob in enumerate(moe):
            if len(blob) != MOE_ARGS_BYTES:
                raise RuntimeError(f"MoE blob of {len(blob)} B, expected sizeof(MoeArgsMx) = {MOE_ARGS_BYTES} B "
                                   "(moe_m3_abi.h)")
            b = bytearray(blob)
            b[DELAY_OFF:DELAY_OFF + 4] = struct.pack("<i", ns)
            if traces is not None:
                b[TRACE_OFF:TRACE_OFF + 8] = struct.pack("<Q", traces[i].data_ptr())
            out.append(bytes(b))
        return kext, ia, tail, out, aux

    return call_args


def _delay_effect(traces: torch.Tensor, layers: int) -> tuple[bool, float]:
    """Whether every stamped CTA of each of the first ``layers`` MoE calls spans at least DELAY_PROBE_NS from its entry
    stamp to its NORM stamp (and every call stamped a CTA); the smallest span in microseconds."""

    t = traces[:layers].view(layers, TRACE_ROWS, TRACE_STAMPS)[:, :, :2].cpu()
    stamped = (t[:, :, 0] != 0) & (t[:, :, 1] != 0)
    if layers == 0 or not bool(stamped.any(dim=1).all()):
        return False, 0.0
    span = (t[:, :, 1] - t[:, :, 0])[stamped]
    return bool((span >= DELAY_PROBE_NS).all()), round(float(span.min()) / 1000.0, 1)


def check_delayed(ctx: Ctx, args) -> dict:
    plans = [p for p in (args.delay_plans.split(",") if args.delay_plans else DELAY_PLANS)]
    only = {int(b) for b in args.delay_batches.split(",") if b} if args.delay_batches else None
    arms = (("delay_rank0", DELAY_NS if ctx.rank == 0 else 0),
            ("delay_attn", DELAY_NS if ctx.rank == DELAY_VICTIM else 0), ("delay_all", DELAY_ALL_NS))
    report: dict = {"cells": [], "replays": args.delay_replays,
                    "arms_ns": {"delay_rank0": DELAY_NS, f"delay_attn (rank {DELAY_VICTIM})": DELAY_NS,
                                "delay_all": DELAY_ALL_NS}}
    for plan in plans:
        pool, first, count, lookahead = DELAY_PLANS[plan]
        model = ModelConfig() if lookahead == 2 else ModelConfig(lookahead_distance=lookahead)
        bs = [b for b in (LOOKAHEAD0_BATCHES if lookahead == 0 else DELAY_BATCHES) if only is None or b in only]
        if not bs:
            continue
        cells = [(b, F.make_pasts(4096, b, seed=1701 + b)) for b in bs]
        cap = max(bs)
        max_context = max(max(p) for _, p in cells)
        pool_pages = max(sum(F.pages_of(x) for x in p) for _, p in cells) + 3
        st = Stack(ctx, model, first, count, batch_capacity=cap, max_requests=2 * cap + 3, max_context=max_context,
                   pool_pages=pool_pages,
                   index_key_capacity=max(tp7_batch.index_key_capacity_for(p) for _, p in cells), arena_pool=pool,
                   segmented=args.segmented)
        for b, pasts in cells:
            label = f"{plan} B{b}"
            seed = 9300 + 37 * b + first
            batch = F.make_batch(pasts, seed=seed, max_requests=2 * cap + 3, max_context=max_context,
                                 pool_pages=pool_pages)
            st.load(batch, seed=seed)
            n = tp7_batch.TOKENS_PER_REQUEST * b
            # every run starts from the rows st.load wrote: a layer writes ring[layer % slots] (its residual), which a
            # later index of the window reads (the lookahead source)
            ring0 = [t.clone() for t in st.ring]

            def clear() -> None:
                for v in st.out.values():
                    v.zero_()
                for t, t0 in zip(st.ring, ring0):
                    t.copy_(t0)

            clear()
            _call(ctx, st.call, f"{label} undelayed")
            ref = {k: v[:n].clone() for k, v in st.out.items()}
            rec = {"plan": plan, "pool": pool, "window": [first, first + count - 1], "lookahead": lookahead, "B": b,
                   "ranks_equal": F.agree_all(all(_gather_equal(v) for v in ref.values()))}

            def same() -> bool:
                return all(torch.equal(ref[k], st.out[k][:n]) for k in ref)

            for name, ns in arms:
                bad = []
                with _Patched(st.stack, "_call_args", _delayed_call_args(st.stack, ns)):
                    clear()
                    _call(ctx, st.call, f"{label} {name} eager")
                    if not same():
                        bad.append("eager")
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        st.call()
                    for r in range(args.delay_replays):
                        clear()
                        with ctx.wd.bounded(DEADLINE, f"{label} {name} replay {r}"):
                            graph.replay()
                        if not same():
                            bad.append(f"replay {r}")
                    del graph
                rec[name] = F.agree_all(not bad)
                rows = _collect(bad[:8])  # every rank's differing runs (collective: every rank, every arm)
                if not rec[name]:
                    rec[f"{name}_differs"] = rows
            # the probe: the field takes effect (rank 0's stamps), outputs still equal the undelayed call's
            traces = torch.zeros(count, TRACE_ROWS * TRACE_STAMPS, dtype=torch.int64, device=ctx.device)
            with _Patched(st.stack, "_call_args",
                          _delayed_call_args(st.stack, DELAY_PROBE_NS if ctx.rank == 0 else 0, traces)):
                clear()
                _call(ctx, st.call, f"{label} delay probe")
                torch.cuda.synchronize(ctx.device)
            took, min_us = _delay_effect(traces, count) if ctx.rank == 0 else (True, 0.0)
            rec["delay_effect"] = F.agree_all(took and same())
            if ctx.rank == 0:
                rec["delay_effect_min_span_us"] = min_us
            del traces
            rec["ok"] = all(rec[k] for k in ("ranks_equal", *(a for a, _ in arms), "delay_effect"))
            report["cells"].append(rec)
            if ctx.rank == 0:
                print(f"RESULT delayed {label} ok={rec['ok']} " + " ".join(f"{a}={rec[a]}" for a, _ in arms)
                      + f" delay_effect={rec['delay_effect']} (min span {min_us} us)", flush=True)
        st.close()
    report["cells_run"] = [f"{c['plan']} B{c['B']}" for c in report["cells"]]
    report["status"] = "PASS" if report["cells"] and all(c["ok"] for c in report["cells"]) else "FAIL"
    return report


# ============================================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checks", default="host", help=f"comma list of {', '.join(CHECKS)}")
    ap.add_argument("--cells", default="default",
                    help="precision / functional: comma list of cell groups "
                         f"({', '.join(R.ACCEPTANCE_GROUPS)}) and cell labels (default: the default group)")
    ap.add_argument("--windows", type=int, default=0, help="at most this many windows per cell group (0: all)")
    ap.add_argument("--ki-mode", choices=F.KI_MODES, default="real")
    ap.add_argument("--k-scale", type=float, default=1.0,
                    help="K history scale of the precision / evolution prefixes (1.0: the service distribution, the "
                         "absolute attention gate; any other: a stress distribution, the relative gate)")
    ap.add_argument("--segmented", action=argparse.BooleanOptionalAction, default=True,
                    help="precision / functional / evolution / steps / schedule / delayed on segmented plans (the "
                         "performance path; default); --no-segmented: on the whole-range reference instances")
    ap.add_argument("--steps-tier", type=int, choices=DECODE_TIERS, default=DECODE_TIERS[0],
                    help="steps: the history tier of the requests (4096 or 131072)")
    ap.add_argument("--delay-plans", default="", help="delayed: comma list of plans (default: all of DELAY_PLANS)")
    ap.add_argument("--delay-batches", default="", help="delayed: only these B of each plan (default: all)")
    ap.add_argument("--delay-replays", type=int, default=DELAY_REPLAYS, help="delayed: graph replays per arm")
    ap.add_argument("--host-run", action="store_true",
                    help="host: also run one call of the whole-range and of the segmented plan, each gated")
    ap.add_argument("--replan-control", action="store_true",
                    help="replan: the negative control instead (the same fill, then the first plan's calls again "
                         "without closing it: they must differ from its first calls)")
    ap.add_argument("--hashes", action="store_true",
                    help="precision / functional (report only): SHA-256 per request of the eager call's outputs, its "
                         "K pool rows and the last layer's O and reduce-scatter records, for cross-build comparison")
    ap.add_argument("--item-emulation", choices=A.ITEM_FORMS, default="segment_bf16",
                    help="round the emulated attention output at each segment (default), at each tile and segment "
                         "(bf16), or retain FP32 (fp32)")
    ap.add_argument("--floor-gate", action="store_true",
                    help="precision: every request also within 1.1 x its item floor (the emulation's distance to the "
                         "golden) at any K scale, on top of the distribution's gate")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    global ITEM_FORM, FLOOR_GATE
    ITEM_FORM, FLOOR_GATE = args.item_emulation, args.floor_gate
    checks = [c for c in args.checks.split(",") if c]
    unknown = [c for c in checks if c not in CHECKS]
    if not checks or unknown:
        ap.error(f"--checks: unknown {unknown} or empty list; known: {', '.join(CHECKS)}")
    if {"precision", "functional"} & set(checks):
        try:
            R.select_cells(args.cells)
        except ValueError as exc:
            ap.error(f"--cells: {exc}")
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    ctx = Ctx()
    result = {"checks": checks, "torch": torch.__version__, "device": torch.cuda.get_device_name(ctx.device),
              "k_scale": args.k_scale, "ki_mode": args.ki_mode, "segmented": args.segmented,
              "item_emulation": args.item_emulation, "floor_gate": args.floor_gate,
              "cells_selected": args.cells}
    t0 = time.time()
    if "replan" in checks:
        result["replan"] = check_replan(ctx, args)
    if "host" in checks:
        result["host"] = check_host(ctx, args)
    if {"precision", "functional"} & set(checks):
        result["cells"] = check_precision_functional(ctx, args)
    if "evolution" in checks:
        result["evolution"] = check_evolution(ctx, args)
    if "steps" in checks:
        result["steps"] = check_steps(ctx, args)
    if "stale" in checks:
        result["stale"] = check_stale(ctx, args)
    if "schedule" in checks:
        result["schedule"] = check_schedule(ctx, args)
    if "delayed" in checks:
        result["delayed"] = check_delayed(ctx, args)
    states = [v["status"] for k, v in result.items() if isinstance(v, dict) and "status" in v]
    ran = [k for k in ("replan", "host", "cells", "evolution", "steps", "stale", "schedule", "delayed") if k in result]
    result["status"] = "PASS" if ran and len(states) == len(ran) and all(x == "PASS" for x in states) else "FAIL"
    result["seconds"] = round(time.time() - t0, 1)
    if ctx.rank == 0:
        args.out.write_text(json.dumps(result, indent=1, default=str) + "\n")
        print(f"RESULT {result['status']} {','.join(checks)} -> {args.out}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
