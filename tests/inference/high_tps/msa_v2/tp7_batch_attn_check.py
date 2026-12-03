"""Eight-GPU single-layer checks of the multi-request TP7 attention kernel (ranks 1..7) with the rank0 stand-in.

    torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v2.tp7_batch_attn_check \\
        --checks standin,cells,shapes,evolution --out result.json

One attention layer is planned on the multi-request module's test extension (slab, ``plan_attn``, ``attn_args``,
``launch_ia``); ranks 1..7 run the attention kernel, rank0 the stand-in (``tp7_batch_attn_stub``: it publishes the
host's block selection, takes the ACKs and runs rank0's OWNER over the seven ranks' reduce-scatter records). No index
or MoE kernel runs. A rank's ``attn_out`` then holds its own 896 rows of every token (the MoE kernel would gather the
rest); every rank's inbox2 holds the eight owners' all-gather (AG) records of the call, which give the full rows.

Gates of a call (collective; every call under a 30 s deadline):
precision   every request's attention rows (the AG rows) against the exact-softmax golden on the published selection
            (``tp7_batch_attn_reference``, staged form), relative L2: <= ATTN_MAX_REL (3%) on the service
            distribution (K history E4M3(randn x 1.0), topk selection, 4K / 128K / 1M / mixed histories);
            <= max(3%, 1.1 x item floor) on the stress distributions (K x 0.2, the other selection shapes), the floor
            being the distance of the item-numerics emulation (the kernel's policy) on the same inputs. Reported per
            cell: the requests beyond 3%, the item floor, the ratio kernel / floor, the distance to the pure FP64
            golden.
functional  the AG rows equal on the eight ranks and equal to the owners' ``attn_out`` slices, ``attn_out`` untouched
            outside the rank's slice; ``residual_out`` = BF16(x + r) on every rank; the selection records the attention
            ranks hold equal the published ones (tag = slot epoch); the step's K rows equal on ranks 1..7 (their
            distance to the golden reported); no pool byte outside the step's rows and no row >= N changed; the
            arena header of every rank (``check_header``: epoch and use-count advance, only set B touched, every word
            of set B = per-call delta x use count; the ABI arrival model reported) and the control page (panel barrier
            +148 on every rank, publication ticket +148 and ACK = slot epoch on rank0); graph == eager, three replays
            equal with equal counter deltas; on the poison cells the outputs after a collective poisoning (fill,
            stream sync, barrier) equal the eager ones.
Checks:
standin     the stand-in alone (no attention kernel): ranks 1..7 write synthetic RS records and ACKs into
            rank0's slot, rank0's call publishes, sums and gathers; selection records, rank0's rows, the AG records on
            every rank, the residual rows, rank0's header words, graph == eager, B changes, the ACK wait.
cells       B in {2, 8, 9, 16, 17, 32, 33, 64} x {4K, 128K}, 2 x 1M, 1M + 7 x 4K (selection shape topk).
shapes      B8@4K and B33@128K with the uniform, clustered, overlap and disjoint selection shapes.
evolution   one slot over B = 5, 40, 2 | 8, 2, 2, 8 | 2, 17, 2, 64, 3 (B = 1 steps run on the single-request stack and
            are not here) at the history tier --evolution-tier (4K by default, or 128K): requests join (prefix written
            into their pages), stay (their history includes the rows the kernel wrote) and leave; every step gated.
Exit code 0 PASS, 1 FAIL. The checks measure no time (a host launch skew between the ranks only delays a call
inside its 30 s deadline); a timing item added here must align the ranks' launches or time consecutive graph
replays.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.runtime.config import ModelConfig
from inference.high_tps.msa_v2.runtime.rope import rope_table
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import interface as tp7
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as tp7_batch
from tests.inference.high_tps.msa_v2 import tp7_batch_attn_reference as A
from tests.inference.high_tps.msa_v2 import tp7_batch_fixtures as F
from tests.inference.high_tps.msa_v2.runtime_reference import SyntheticWeights
from tests.inference.high_tps.msa_v2.tp7_batch_attn_stub import Rank0Stub, load_attn_stub
from tests.inference.high_tps.msa_v2.tp7_batch_test_ext import load_stack_test_extension

WORLD = 8
DEADLINE = 30.0  # one call: a persistent kernel that does not finish in 30 s is deadlocked
PLAN_DEADLINE = 1800.0  # the first load builds the extensions
HIDDEN = A.HIDDEN
POISON_WORD = 0x7FC07FC0
ITEM_FORM = "segment_bf16"  # the item arithmetic of the emulation (--item-emulation)
FLOOR_GATE = False  # every request also within 1.1 x its item floor (--floor-gate)
CONTROL_BYTES = 4096
MOE_HEADER_BYTES = A.MOE_EPOCH_B_OFF + A.MAX_B * A.EPOCH_WORDS_BYTES


class Ctx:
    def __init__(self) -> None:
        self.rank = int(os.environ["LOCAL_RANK"])
        self.device = torch.device("cuda", self.rank)
        torch.cuda.set_device(self.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        dist.init_process_group("nccl", device_id=self.device)
        if dist.get_world_size() != WORLD:
            raise SystemExit("the layer runs on eight ranks")
        self.wd = F.Watchdog()
        self.cpu = dist.new_group(backend="gloo")  # host-only barriers while kernels are in flight (collective)

    def gather_obj(self, obj) -> list:
        rows: list = [None] * WORLD
        dist.all_gather_object(rows, obj)
        return rows

    def all_equal(self, t: torch.Tensor) -> bool:
        """Collective: ``t`` bitwise equal on the eight ranks (compared as integer words: NaN codes count by bits)."""

        parts = all_gather(bit_view(t))
        return all(torch.equal(parts[0], p) for p in parts[1:])

    def cpu_barrier(self) -> None:
        dist.barrier(group=self.cpu)


# Element types the NCCL process group gathers and broadcasts (int16 among others is not one of them).
NCCL_DTYPES = (torch.uint8, torch.int8, torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32,
               torch.float64)


def bit_view(t: torch.Tensor) -> torch.Tensor:
    """The bytes of ``t`` as integer words for a bitwise collective comparison: int32 when the last dimension's bytes
    are a multiple of 4, else uint8 (contiguous; the same bytes)."""

    b = t.contiguous().view(torch.uint8) if t.dim() else t.contiguous().reshape(1).view(torch.uint8)
    return b.view(torch.int32) if b.shape[-1] % 4 == 0 else b


def check_nccl_dtype(t: torch.Tensor) -> torch.Tensor:
    """``t`` contiguous, its element type one the NCCL process group supports (raises otherwise, on the CPU too)."""

    if t.dtype not in NCCL_DTYPES:
        raise TypeError(f"{t.dtype} is not an NCCL collective type; use bit_view")
    return t.contiguous()


def all_gather(t: torch.Tensor, group=None) -> list[torch.Tensor]:
    """Collective: every rank's ``t`` (the same shape and type on every rank), in rank order."""

    t = check_nccl_dtype(t)
    parts = [torch.empty_like(t) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, t, group=group)
    return parts


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality (NaN codes compare by their bits)."""

    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype in (torch.bfloat16, torch.float16):
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    return torch.equal(a, b)


# ============================================================================================ the layer
class Layer:
    """One planned attention layer (slot 0 of a slab of ``arena_pool`` slots) with its pools, rows and the stand-in."""

    def __init__(self, ctx: Ctx, *, model: ModelConfig, layer: int, batch_capacity: int, max_requests: int,
                 max_context: int, pool_pages: int, arena_pool: int = 3, plan_attention: bool = True,
                 k_scale: float = 1.0) -> None:
        self.ctx, self.model, self.layer, self.k_scale = ctx, model, layer, float(k_scale)
        dev, rank = ctx.device, ctx.rank
        with ctx.wd.bounded(PLAN_DEADLINE, "extensions"):
            self.ext = load_stack_test_extension(dev)
            load_attn_stub()  # collective build order; rank0 uses it
        self.attn = None
        if plan_attention:
            err = self.ext.kernels_init(dev.index)
            if not F.agree_all(not err):
                raise RuntimeError(f"kernels_init failed on some rank: {err}")
        self.slab = self.ext.slab_create(rank, WORLD, dev.index, 1, arena_pool)
        self.slot = self.ext.slab_slot(self.slab, 0)
        self.heads = tp7.heads_of_rank(rank)
        self.golden_weights = None
        if plan_attention:
            weights = SyntheticWeights(model, rank, dev, world_size=WORLD)
            kw = weights.ia(layer)
            main, tail, _, _ = tp7._repartition(kw, rank)  # collective
            full = {k: _gather_weight(kw[k], d) for k, d in (("wq", 0), ("wq_scales", 0), ("wo", 1),
                                                               ("wo_scales", 1))}
            self.golden_weights = dict(kw)
            if rank:
                h0 = tp7.head_base_of_rank(rank)
                for k, width, d in (("wq", 256, 0), ("wq_scales", 256, 0), ("wo", 192, 1), ("wo_scales", 6, 1)):
                    self.golden_weights[k] = full[k].narrow(d, h0 * width, self.heads * width).contiguous()
            del full
            self.attn = self.ext.plan_attn(self.slot, rank, WORLD, dev.index, max_context, 0,
                                           self.heads - A.MAIN_HEADS if rank else 0,
                                           {n: main[n] for n in tp7.IA_PLAN_TENSORS},
                                           {n: tail[n] for n in tp7.IA_PLAN_TENSORS} if rank else None)
            del main, tail, kw
        self.requests = make_requests(dev, Geometry(batch_capacity, max_requests, max_context, pool_pages))
        self.cache = (torch.zeros(tp7_batch.pool_shapes(pool_pages, max_requests)["cache"], dtype=torch.uint8,
                                  device=dev) if rank else None)
        self.rope = rope_table(max_context + 64, model.rope_dim, model.rope_theta, model.rope_yarn, dev)
        rows = A.TOKENS * batch_capacity
        bf = {"dtype": torch.bfloat16, "device": dev}
        self.x, self.residual = torch.zeros(rows, HIDDEN, **bf), torch.zeros(rows, HIDDEN, **bf)
        self.attn_out, self.residual_out = torch.zeros(rows, HIDDEN, **bf), torch.zeros(rows, HIDDEN, **bf)
        self.stub = Rank0Stub(dev) if rank == 0 else None
        self.empty_u8 = torch.empty(0, dtype=torch.uint8, device=dev)
        self.empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=dev)
        self.blobs: dict[int, tuple] = {}
        self.batch: F.PagedBatch | None = None
        self.shape = "topk"
        self.lists: list[torch.Tensor] = []

    # ---------------------------------------------------------------- inputs
    def load(self, batch: F.PagedBatch, *, seed: int, shape: str = "topk", fill: bool = True,
             fresh: list[int] | None = None) -> None:
        """The batch's tables (both parities), its prefix (ranks 1..7; ``fresh``: only these resident ids), seeded
        rows, the selection (identical on every rank) and the call's argument blobs."""

        self.lists = host_load(self.requests, batch, self.model, shape, seed)
        if fill and self.ctx.rank:
            sub = batch if fresh is None else F.PagedBatch([batch.pasts[batch.req_ids.index(r)] for r in fresh], fresh,
                                                           batch.tables, batch.max_requests, batch.max_context)
            fill_k_prefix(self.cache, sub, seed=seed, scale=self.k_scale)
        g = torch.Generator(device=self.ctx.device).manual_seed(seed + 17)
        for t in (self.x, self.residual):
            t.copy_((torch.randn(t.shape, generator=g, device=self.ctx.device) * 0.2).bfloat16())
        if self.stub is not None:
            self.stub.set_selection(self.lists, batch.pasts)
        self.batch = batch
        self.shape = shape
        self.blobs = {}
        if self.ctx.rank and self.attn is not None:
            for p in (0, 1):
                self.blobs[p] = self.ext.attn_args(
                    self.attn, self.requests.words[p], self.requests.block_tables, self.x, self.residual,
                    self.requests.positions[p], self.rope, self.cache, self.empty_u8, self.empty_u8, self.empty_bf16,
                    self.model.idx_force_begin, self.model.idx_force_end, self.attn_out, self.residual_out, self.x)

    @property
    def n(self) -> int:
        return A.TOKENS * len(self.batch.pasts)

    # ---------------------------------------------------------------- one call (rank0: the stand-in)
    def call(self, parity: int = 0) -> None:
        if self.ctx.rank == 0:
            self.stub.launch(self.slot, self.requests.words[parity], self.x, self.residual, self.residual_out,
                             self.attn_out)
        else:
            main, tail = self.blobs[parity]
            self.ext.launch_ia(main, tail, self.ext.FLAG_HAS_REST, False, self.ctx.device.index, None)

    # ---------------------------------------------------------------- views
    def view(self, addr: int, nbytes: int) -> torch.Tensor:
        return self.ext.address_view(int(addr), int(nbytes), self.ctx.device.index)

    def headers(self) -> dict:
        r = self.ctx.rank
        out = {"main": A.header_words(self.view(self.slot["ia_main"][r], A.HEADER_WORDS_BYTES),
                                      self.view(self.slot["moe"][r], MOE_HEADER_BYTES))}
        if r:
            out["tail"] = A.header_words(self.view(self.slot["ia_tail"][r], A.HEADER_WORDS_BYTES))
        ctrl = self.view(self.slot["control"][r], CONTROL_BYTES).view(torch.int32).to("cpu", torch.int64) & 0xFFFFFFFF
        out["control"] = ctrl
        return out

    def ag_rows(self, epoch: int) -> tuple[torch.Tensor, int]:
        n = self.n
        v = self.view(self.slot["ia_main"][self.ctx.rank] + A.INBOX2_OFF, n * A.INBOX2_TOKEN_BYTES)
        return A.decode_ag_rows(v, epoch, n)

    def selection_words(self) -> torch.Tensor:
        """int32 [N, 23, 4]: this attention rank's selection records."""
        n = self.n
        v = self.view(self.slot["ia_main"][self.ctx.rank] + A.SEL_REC_OFF, n * A.SEL_REC_TOKEN_BYTES)
        return v.view(torch.int32).view(n, A.SEL_REC_PER_TOKEN, 4).clone()

    def step_k_rows(self) -> torch.Tensor:
        """uint8 [N, 256]: the K pool rows of the step's positions (ranks 1..7)."""
        rows = []
        for rid, past in self.batch.slots:
            for j in range(A.TOKENS):
                rows.append(F.k_row(self.batch.tables.table, rid, past + j))
        return self.cache.view(-1, A.HEAD_DIM)[torch.tensor(rows, device=self.ctx.device)].clone()

    def outputs(self, epoch: int) -> dict:
        n, r = self.n, self.ctx.rank
        out = {"slice": self.attn_out[:n, r * A.OWNER_ROWS:(r + 1) * A.OWNER_ROWS].clone(),
               "residual_out": self.residual_out[:n].clone()}
        out["ag"], out["ag_bad_tags"] = self.ag_rows(epoch)
        out["ag"] = out["ag"].clone()
        if r:
            out["k_rows"] = self.step_k_rows()
            out["sel"] = self.selection_words()
        return out

    def poison(self) -> None:
        """Collective: every rank's previous call complete, then the pools' unread bytes, this rank's attn_out slice
        rows < N (the call rewrites them) and the slab's token regions; stream sync and barrier (moe_slab_poison)."""

        torch.cuda.synchronize()
        dist.barrier()
        if self.ctx.rank:
            F.poison_paged_pools([{"cache": self.cache}], self.ctx.rank, self.batch)
        n, r = self.n, self.ctx.rank
        self.attn_out[:n, r * A.OWNER_ROWS:(r + 1) * A.OWNER_ROWS].view(torch.int16).fill_(0x7FA5)
        self.ext.moe_slab_poison(self.slab["base"], self.slab["pool"], POISON_WORD, self.ctx.device.index)

    def close(self) -> None:
        torch.cuda.synchronize()
        dist.barrier()
        if self.attn is not None:
            self.ext.close_attn(self.attn)
        self.ext.slab_close(self.slab)


# ============================================================================================ host side (shared)
class Geometry(NamedTuple):
    """The plan geometry of a check: rows, resident ids, history bound, pool pages."""

    batch_capacity: int
    max_requests: int
    max_context: int
    pool_pages: int

    @property
    def index_key_capacity(self) -> int:
        """The key words of the largest call the geometry admits (batch_capacity requests at max_context): the request
        table's validation bound; the stand-in replaces the index kernel, so nothing is allocated for it."""

        return self.batch_capacity * tp7_batch.index_key_words(self.max_context)


def make_requests(device, geom: Geometry) -> tp7_batch.BatchRequests:
    return tp7_batch.BatchRequests(device=device, batch_capacity=geom.batch_capacity, max_requests=geom.max_requests,
                            max_context=geom.max_context, pool_pages=geom.pool_pages,
                            index_key_capacity=geom.index_key_capacity)


def host_load(requests: tp7_batch.BatchRequests, batch: F.PagedBatch, model: ModelConfig, shape: str,
              seed: int) -> list[torch.Tensor]:
    """The host part of a call's inputs (identical on every rank; runs on the CPU too): the batch's block-table rows
    and both parities' request tables written and validated, the selection drawn and checked against the index
    kernel's output format, and its records encoded."""

    for p in (0, 1):
        F.write_batch(requests, p, batch)
        requests.validate_requests(p)
    lists = A.make_selections(batch.pasts, shape, seed=seed, force_begin=model.idx_force_begin,
                              force_end=model.idx_force_end)
    errors = A.check_selections(lists, batch.pasts, model.idx_force_begin, model.idx_force_end)
    if errors:
        raise ValueError(f"selection generator: {errors[:4]}")
    A.encode_selection_records(lists, batch.pasts)  # the stand-in's encoding (raises on a malformed selection)
    return lists


STUBSELF_SEQUENCE = (9, 2, 9, 64)


def standin_plan() -> tuple[Geometry, list[tuple[int, int, F.PagedBatch]]]:
    """(geometry, [(call, B, batch)]) of the stand-in self-check."""

    max_context = 4096 + 64
    max_requests = 2 * F.MAX_REQUESTS + 3
    geom = Geometry(max(STUBSELF_SEQUENCE), max_requests, max_context,
                    max(STUBSELF_SEQUENCE) * F.pages_of(max_context) + 3)
    calls = []
    for call, b in enumerate(STUBSELF_SEQUENCE):
        pasts = F.make_pasts(4096, b, seed=300 + call)
        calls.append((call, b, F.make_batch(pasts, seed=400 + call, max_requests=max_requests, max_context=max_context,
                                            pool_pages=geom.pool_pages)))
    return geom, calls


def cells_plan(which: str, keep: str = "") -> tuple[Geometry | None, list[tuple[str, list[int], str, int]]]:
    """(geometry, [(label, pasts, shape, seed)]) of the cells / shapes checks (``keep``: comma list of labels)."""

    all_cells = cells()
    if which == "cells":
        plan = [(lbl, p, "topk") for lbl, p in all_cells]
    else:
        plan = [(f"{lbl}/{s}", p, s) for lbl, p in all_cells if lbl in SHAPE_CELLS for s in A.SHAPES if s != "topk"]
    if keep:
        names = {n for n in keep.split(",") if n}
        plan = [c for c in plan if c[0] in names or c[0].split("/")[0] in names]
    if not plan:
        return None, []
    geom = Geometry(max(len(p) for _, p, _ in plan), 2 * F.MAX_REQUESTS + 3, max(max(p) for _, p, _ in plan),
                    max(sum(F.pages_of(x) for x in p) for _, p, _ in plan) + 3)
    return geom, [(lbl, p, s, 9000 + 131 * i + sum(map(ord, lbl))) for i, (lbl, p, s) in enumerate(plan)]


def cell_batch(geom: Geometry, pasts: list[int], seed: int) -> F.PagedBatch:
    return F.make_batch(pasts, seed=seed, max_requests=geom.max_requests, max_context=geom.max_context,
                        pool_pages=geom.pool_pages)


class EvolutionSchedule:
    """The B sequences on one slot: request 0 stays, about half of the other residents stay, new ids fill the rest
    (a fresh history and pages), leavers return their pages. Every step accepts 1 .. 8 rows of each member."""

    def __init__(self, tier: int | None = None) -> None:
        tier = EVOLUTION_TIERS[0] if tier is None else tier
        if tier not in EVOLUTION_TIERS:
            raise ValueError(f"evolution tier {tier}: one of {EVOLUTION_TIERS}")
        self.tier = tier
        self.steps = [b for seq in EVOLUTION for b in seq]
        max_context = self.tier + 8 * len(self.steps) + 64
        max_requests = 2 * F.MAX_REQUESTS + 3
        self.per_req = F.pages_of(max_context)
        self.geom = Geometry(max(self.steps), max_requests, max_context, max_requests * self.per_req + 3)
        self.rng = random.Random(6001)
        self.tables = F.BlockTables(max_requests, max_context, self.geom.pool_pages)
        self.free = list(range(self.geom.pool_pages))
        self.rng.shuffle(self.free)
        self.past: dict[int, int] = {}
        self.joined: set[int] = set()

    def step(self, step: int) -> tuple[int, F.PagedBatch, list[int], list[int]]:
        """(B, batch, fresh ids (prefix to write), leavers (block-table rows to clear)) of step ``step``."""

        b = self.steps[step]
        others = sorted(r for r in self.past if r != 0)
        stay = self.rng.sample(others, min(len(others), b // 2))
        unused = [r for r in range(1, self.geom.max_requests) if r not in self.past]
        members = [0] + stay + self.rng.sample(unused, b - 1 - len(stay))
        leavers = [r for r in self.past if r not in members]
        for rid in leavers:
            row = self.tables.table[rid]
            self.free += row[row >= 0].tolist()
            row.fill_(-1)
            del self.past[rid]
            self.joined.discard(rid)
        for rid in members:
            if rid not in self.past:
                self.past[rid] = F.make_pasts(self.tier, 1, seed=100 + step * 131 + rid, forced=False)[0]
                self.tables.table[rid, :self.per_req] = torch.tensor(self.free[:self.per_req], dtype=torch.int32)
                self.free = self.free[self.per_req:]
        batch = F.PagedBatch([self.past[r] for r in members], members, self.tables, self.geom.max_requests,
                             self.geom.max_context)
        fresh = [r for r in members if r not in self.joined]
        self.joined.update(fresh)
        return b, batch, fresh, leavers

    def accept(self, batch: F.PagedBatch) -> None:
        for rid in batch.req_ids:
            self.past[rid] += self.rng.randint(1, 8)


def host_dry_run(checks: list[str], keep: str = "", evolution_tier: int | None = None) -> dict:
    """The host side of every call of ``checks`` on the CPU (no GPU, no process group): geometry, batches, block
    tables, request-table validation, selections and their records. Returns {check: {"calls": n, "errors": [...]}}."""

    model = ModelConfig()
    out = {}
    for check in checks:
        errors: list[str] = []
        calls = 0
        if check == "standin":
            geom, plan = standin_plan()
            req = make_requests("cpu", geom)
            items = [(f"call {c}", batch, "topk", 500 + c, []) for c, _, batch in plan]
        elif check in ("cells", "shapes"):
            geom, plan = cells_plan(check, keep)
            req = make_requests("cpu", geom) if geom else None
            items = [(lbl, cell_batch(geom, p, seed), s, seed, []) for lbl, p, s, seed in plan]
        elif check == "evolution":
            sched = EvolutionSchedule(evolution_tier)
            req = make_requests("cpu", sched.geom)
            items = []
        else:
            raise ValueError(f"unknown check {check}")
        if check == "evolution":
            for step in range(len(sched.steps)):
                b, batch, _, leavers = sched.step(step)
                for rid in leavers:
                    req.write_pages(rid, [])
                try:
                    host_load(req, batch, model, "topk", 700 + step)
                except ValueError as exc:
                    errors.append(f"step {step} B={b}: {exc}")
                calls += 1
                sched.accept(batch)
        else:
            for label, batch, shape, seed, _ in items:
                try:
                    host_load(req, batch, model, shape, seed)
                except ValueError as exc:
                    errors.append(f"{label}: {exc}")
                calls += 1
        out[check] = {"calls": calls, "errors": errors}
    return out


def fill_k_prefix(cache: torch.Tensor, batch: F.PagedBatch, *, seed: int, scale: float) -> None:
    """The K rows of every page of the batch's requests = E4M3(randn x scale), seeds by (seed, request id) alone: the
    ranks 1..7 part of ``tp7_batch_fixtures.fill_paged_prefix`` (layer 0) with the history scale as a parameter
    (that fixture's 0.2; the single-request test that defines ATTN_MAX_REL, test_ia_moe_q8_dcp8_tp8, uses 1.0)."""

    pool = cache.view(-1, A.PAGE_TOKENS, A.HEAD_DIM)
    for b, (rid, _) in enumerate(batch.slots):
        pages = torch.tensor(batch.pages(b), dtype=torch.long, device=cache.device)
        g = torch.Generator(device=cache.device).manual_seed(seed + 7919 * rid)
        rows = torch.randn((len(pages), A.PAGE_TOKENS, A.HEAD_DIM), generator=g, device=cache.device) * scale
        pool[pages] = rows.to(torch.float8_e4m3fn).view(torch.uint8)


def _gather_weight(value: torch.Tensor, dim: int) -> torch.Tensor:
    return torch.cat(all_gather(value), dim=dim)


def _bounded_call(ctx: Ctx, fn, label: str) -> str:
    """Run one call under the deadline; 'ok' or the error (agreed over the ranks; a hang ends the process, 124)."""

    err = None
    try:
        with ctx.wd.bounded(DEADLINE, label):
            fn()
    except RuntimeError as exc:
        err = str(exc)[:300]
    errs = ctx.gather_obj(err)
    return "ok" if not any(errs) else f"error: {[e for e in errs if e][:2]}"


# ============================================================================================ per-call checks
def _call_checks(ctx: Ctx, L: Layer, before: dict, after: dict, out: dict, label: str) -> tuple[list[str], dict]:
    """Functional checks of one call on this rank: header words, control page, records, rows (local)."""

    fails: list[str] = []
    stats: dict = {}
    b, n, r = len(L.batch.pasts), L.n, ctx.rank
    rep = A.check_header(before["main"], after["main"], b, f"{label} main")
    fails += rep.failures
    epoch = int(after["main"].epoch[0])
    deltas = {"main": rep.delta}
    if r:
        rt = A.check_header(before["tail"], after["tail"], b, f"{label} tail")
        fails += rt.failures
        deltas["tail"] = rt.delta
        if int(after["tail"].epoch[0]) != epoch:
            fails.append(f"{label}: tail arena epoch {int(after['tail'].epoch[0])} != main {epoch}")
    else:  # the stand-in's own arrivals: X-ready 2 N, nothing else in set B
        x_ready = {(A.CNT_X_READY + i, 0): 2 * n for i in range(4)}
        fails += A.model_mismatch(rep.delta, x_ready, f"{label} rank0 main")
    dc = after["control"] - before["control"]
    if int(dc[A.CTRL_PANEL_BARRIER // 4]) != A.GRID:
        fails.append(f"{label}: panel barrier +{int(dc[A.CTRL_PANEL_BARRIER // 4])}, expected +148")
    if r == 0:
        if int(dc[A.CTRL_PUB_TICKET // 4]) != A.GRID:
            fails.append(f"{label}: publication ticket +{int(dc[A.CTRL_PUB_TICKET // 4])}, expected +148")
        acks = after["control"][A.CTRL_ACK // 4 + 1: A.CTRL_ACK // 4 + WORLD].tolist()
        if any(a != epoch for a in acks):
            fails.append(f"{label}: ACKs {acks} != slot epoch {epoch}")
        st = L.stub.status_words()
        stats["stub"] = st
        if st["pub_mismatch"] or st["epoch"] != epoch or st["pub"] != epoch:
            fails.append(f"{label}: stand-in status {st} (slot epoch {epoch})")
    if out["ag_bad_tags"]:
        fails.append(f"{label}: {out['ag_bad_tags']} AG records without the call's tag {epoch}")
    want_res = (L.x[:n].float() + L.residual[:n].float()).bfloat16()
    if not _bits_equal(out["residual_out"], want_res):
        fails.append(f"{label}: residual_out != BF16(x + residual)")
    if r:
        enc = A.encode_selection_records(L.lists, L.batch.pasts).to(ctx.device)
        sel = out["sel"]
        if not torch.equal(sel[..., :3], enc) or not bool((sel[..., 3] == A._i32(epoch)).all()):
            fails.append(f"{label}: the selection records read back differ from the published ones")
    stats["epoch"] = epoch
    return fails, {"stats": stats, "deltas": deltas}


def _cross_rank(ctx: Ctx, L: Layer, out: dict, label: str) -> list[str]:
    """Collective: AG rows equal on the eight ranks and equal to the owners' slices; K rows equal on ranks 1..7."""

    fails = []
    n = L.n
    if not ctx.all_equal(out["ag"]):
        fails.append(f"{label}: the AG rows differ across the ranks")
    assembled = torch.cat([p.view(torch.bfloat16) for p in all_gather(bit_view(out["slice"]))], 1)
    if not _bits_equal(assembled, out["ag"]):
        bad = (assembled.view(torch.int16) != out["ag"].view(torch.int16)).nonzero()[:4].tolist()
        fails.append(f"{label}: AG rows != the owners' attn_out slices at {bad}")
    k = out.get("k_rows", torch.zeros((n, A.HEAD_DIM), dtype=torch.uint8, device=ctx.device))
    parts = all_gather(bit_view(k))
    if not all(torch.equal(parts[1], p) for p in parts[2:]):
        fails.append(f"{label}: the step's K rows differ across ranks 1..7")
    return fails


def _golden(ctx: Ctx, L: Layer, policy: A.Policy, emulate: bool) -> dict:
    """Collective: the staged / pure / emulated goldens of the call's attention rows from the ranks' partials."""

    n = L.n
    dev = ctx.device
    if ctx.rank:
        g = A.rank_golden(L.golden_weights, L.heads, L.x, L.residual, L.batch.slots, L.cache, L.batch.tables.table,
                          L.rope, L.lists, policy if emulate else None)
        parts = (g.staged.float(), g.pure.double(),
                 g.emulated.float() if g.emulated is not None else torch.zeros((n, HIDDEN), device=dev))
        step_k = g.step_k
    else:
        parts = (torch.zeros((n, HIDDEN), device=dev), torch.zeros((n, HIDDEN), dtype=torch.float64, device=dev),
                 torch.zeros((n, HIDDEN), device=dev))
        step_k = None
    out = {"staged": A.combine_ranks(A.gather_partials(parts[0], ctx.rank), "staged"),
           "pure": A.combine_ranks(A.gather_partials(parts[1], ctx.rank), "pure")}
    emu = A.gather_partials(parts[2], ctx.rank)
    out["emulated"] = A.combine_ranks(emu, "staged") if emulate else None
    out["step_k"] = step_k
    return out


def _policy(L: Layer, n: int) -> tuple[A.Policy, str]:
    dump = getattr(L.ext, "policy_dump", None)
    if dump is not None:
        try:
            return A.policy_from_dump(dump(n), item_form=ITEM_FORM), "extension"
        except (TypeError, ValueError, KeyError):
            pass
    return A.policy_for(n, item_form=ITEM_FORM), "policy table mirror"


def run_call_set(ctx: Ctx, L: Layer, label: str, *, poison: bool, emulate: bool, graph: bool = True) -> dict:
    """One gated call (eager), then (graph) three replays and (poison) a poisoned call; collective."""

    rec: dict = {"cell": label, "B": len(L.batch.pasts)}
    n, r = L.n, ctx.rank
    pool_before = L.cache.clone() if r else None
    rows_before = {"attn_out": L.attn_out.clone(), "residual_out": L.residual_out.clone()}
    h0 = L.headers()
    outcome = _bounded_call(ctx, L.call, f"{label} eager")
    if outcome != "ok":
        rec.update(ok=False, failures=[[outcome]])
        return rec
    h1 = L.headers()
    epoch = int(h1["main"].epoch[0])
    out = L.outputs(epoch)
    fails, info = _call_checks(ctx, L, h0, h1, out, f"{label} eager")
    fails += _cross_rank(ctx, L, out, f"{label} eager")
    # rows and pools
    keep = L.attn_out.clone()
    keep[:n, r * A.OWNER_ROWS:(r + 1) * A.OWNER_ROWS] = rows_before["attn_out"][:n, r * A.OWNER_ROWS:(r + 1)
                                                                                 * A.OWNER_ROWS]
    if not _bits_equal(keep, rows_before["attn_out"]):
        fails.append(f"{label}: attn_out changed outside the rank's slice of rows < N")
    if not _bits_equal(L.residual_out[n:], rows_before["residual_out"][n:]):
        fails.append(f"{label}: residual_out rows >= N changed")
    if r:
        from tests.inference.high_tps.msa_v2.tp7_batch_reference import page_guard, step_writes

        fails += page_guard({"cache": pool_before}, {"cache": L.cache}, step_writes(L.batch.tables.table, L.batch.slots))
    del pool_before
    # precision: the absolute 3% on the service distribution, max(3%, 1.1 x item floor) on the stress distributions
    mode = A.gate_mode(k_scale=L.k_scale, shape=L.shape)
    emulate = emulate or mode == A.GATE_RELATIVE or FLOOR_GATE  # the relative and the floor gate need the item floor
    policy, source = _policy(L, n)
    rec["policy"] = {"segments": policy.segments, "tail_ksplits": policy.tail_ksplits,
                     "oproj_group_tokens": policy.oproj_group_tokens, "source": source}
    gold = _golden(ctx, L, policy, emulate)
    gate = A.attention_gate(out["ag"], gold["staged"], len(L.batch.pasts), pure=gold["pure"], emulated=gold["emulated"],
                            mode=mode, floor_gate=FLOOR_GATE)
    fails += [f"{label}: {f}" for f in gate.failures]
    rec["precision"] = gate.stats
    mine: dict = dict(info["stats"])  # this rank's reports (gathered below)
    if r:
        golden_k = gold["step_k"].to(torch.float8_e4m3fn).view(torch.uint8)
        mine["k_rows_codes_off_golden"] = int((out["k_rows"] != golden_k).sum())
        mine["counter_model_main"] = A.model_mismatch(info["deltas"]["main"], A.counter_model(n, policy, "main"),
                                                      f"{label} main")
        mine["counter_model_tail"] = A.model_mismatch(info["deltas"]["tail"],
                                                      A.counter_model(n, policy, "tail", L.heads - A.MAIN_HEADS),
                                                      f"{label} tail")
    # graph == eager, replays
    if graph:
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            L.call()
        for k in range(3):
            hb = L.headers()
            o = _bounded_call(ctx, cg.replay, f"{label} replay {k}")
            if o != "ok":
                fails.append(f"{label} replay {k}: {o}")
                break
            ha = L.headers()
            e = int(ha["main"].epoch[0])
            ro = L.outputs(e)
            f2, i2 = _call_checks(ctx, L, hb, ha, ro, f"{label} replay {k}")
            fails += f2
            for key in ("slice", "ag", "residual_out", "k_rows"):
                if key in out and not _bits_equal(out[key], ro[key]):
                    fails.append(f"{label} replay {k}: {key} != eager")
            for arena, d in info["deltas"].items():
                if not torch.equal(d, i2["deltas"][arena]):
                    fails.append(f"{label} replay {k}: {arena} counter deltas differ from the eager call's")
            # Every rank's read-back of this call precedes rank0's next publication into the peers' selection
            # records: the next replay's stand-in publishes as soon as the ACKs of this call are in.
            ctx.cpu_barrier()
        del cg
    # poisoning
    if poison:
        L.poison()
        hb = L.headers()
        o = _bounded_call(ctx, L.call, f"{label} poisoned")
        if o != "ok":
            fails.append(f"{label} poisoned: {o}")
        else:
            ha = L.headers()
            po = L.outputs(int(ha["main"].epoch[0]))
            f3, _ = _call_checks(ctx, L, hb, ha, po, f"{label} poisoned")
            fails += f3
            for key in ("slice", "ag", "residual_out", "k_rows"):
                if key in out and not _bits_equal(out[key], po[key]):
                    fails.append(f"{label} poisoned: {key} != the unpoisoned call")
    rows = ctx.gather_obj(fails)
    rec["per_rank"] = ctx.gather_obj(mine)
    rec["failures"] = rows
    rec["ok"] = not any(rows)
    if r == 0:
        p = rec.get("precision", {})
        print(f"RESULT cell {label} ok={rec['ok']} gate={p.get('gate_mode')} attn_rel_l2_max="
              f"{p.get('attn_rel_l2_max', -1):.4f} floor_max={p.get('contract_floor_max', -1):.4f} "
              f"ratio_max={p.get('ratio_to_floor_max', -1):.3f}", flush=True)
    return rec


# ============================================================================================ coverage
CHECKS = ("standin", "cells", "shapes", "evolution")
CELL_BATCHES = (2, 8, 9, 16, 17, 32, 33, 64)
POISON_CELLS = {"B8@4K", "B9@128K", "B64@4K", "1Mx1+4Kx7"}
SHAPE_CELLS = ("B8@4K", "B33@128K")
EVOLUTION = ((5, 40, 2), (8, 2, 2, 8), (2, 17, 2, 64, 3))
EVOLUTION_TIERS = (4096, 131072)  # the history tiers of the evolution check (the first: the default)


def cells(seed: int = 1701) -> list[tuple[str, list[int]]]:
    out = []
    for b in CELL_BATCHES:
        out.append((f"B{b}@4K", F.make_pasts(4096, b, seed=seed + b)))
        out.append((f"B{b}@128K", F.make_pasts(131072, b, seed=seed + 100 + b)))
    out.append(("2x1M", F.make_pasts(1 << 20, 2, seed=seed + 201, forced=False)))
    out.append(("1Mx1+4Kx7", F.mixed_pasts([(1, 1 << 20), (7, 4096)], seed=seed + 202)))
    return out


def check_cells(ctx: Ctx, args, which: str) -> dict:
    geom, plan = cells_plan(which, args.cells)
    if not plan:
        return {"status": "FAIL", "cells": [], "failures": [f"no {which} cell selected by --cells {args.cells!r}"]}
    L = Layer(ctx, model=ModelConfig(), layer=args.layer, batch_capacity=geom.batch_capacity,
              max_requests=geom.max_requests, max_context=geom.max_context, pool_pages=geom.pool_pages,
              k_scale=args.k_scale)
    report = {"cells": []}
    for label, pasts, shape, seed in plan:
        L.load(cell_batch(geom, pasts, seed), seed=seed, shape=shape)
        torch.cuda.synchronize()
        dist.barrier()
        report["cells"].append(run_call_set(ctx, L, label, poison=label.split("/")[0] in POISON_CELLS and
                                            which == "cells", emulate=not args.no_emulate))
    L.close()
    report["cells_run"] = [c["cell"] for c in report["cells"]]
    report["status"] = "PASS" if report["cells"] and all(c["ok"] for c in report["cells"]) else "FAIL"
    return report


def check_evolution(ctx: Ctx, args) -> dict:
    """One slot over the B sequences (EvolutionSchedule): residents keep their pages and their history (the rows the
    kernel wrote become the next step's history); joiners get a prefix, leavers free their pages."""

    sched = EvolutionSchedule(args.evolution_tier)
    g = sched.geom
    L = Layer(ctx, model=ModelConfig(), layer=args.layer, batch_capacity=g.batch_capacity,
              max_requests=g.max_requests, max_context=g.max_context, pool_pages=g.pool_pages, k_scale=args.k_scale)
    report = {"steps": []}
    for step in range(len(sched.steps)):
        b, batch, fresh, leavers = sched.step(step)
        for rid in leavers:
            L.requests.write_pages(rid, [])
        L.load(batch, seed=700 + step, fresh=fresh)
        torch.cuda.synchronize()
        dist.barrier()
        rec = run_call_set(ctx, L, f"evolution step {step} B={b}", poison=step in (2, 7),
                           emulate=not args.no_emulate, graph=step % 3 == 0)
        rec["step"] = step
        report["steps"].append(rec)
        sched.accept(batch)
    L.close()
    report["status"] = "PASS" if report["steps"] and all(s["ok"] for s in report["steps"]) else "FAIL"
    return report


# ============================================================================================ stand-in self-check
def _synthetic_rs(epoch_seed: int, src: int, n: int) -> torch.Tensor:
    """Deterministic BF16 partial of source ``src``: [N, 896] (identical on every rank)."""

    g = torch.Generator().manual_seed(1_000_003 * epoch_seed + 7919 * src)
    return (torch.randn((n, A.OWNER_ROWS), generator=g) * 0.05).bfloat16()


def check_standin(ctx: Ctx, args) -> dict:
    """The stand-in without the attention kernel: ranks 1..7 play the attention ranks' side of the protocol."""

    r = ctx.rank
    geom, plan = standin_plan()
    L = Layer(ctx, model=ModelConfig(), layer=args.layer, batch_capacity=geom.batch_capacity,
              max_requests=geom.max_requests, max_context=geom.max_context, pool_pages=geom.pool_pages,
              plan_attention=False)
    report: dict = {"calls": []}
    inbox1 = L.view(L.slot["ia_main"][0] + A.INBOX1_OFF, A.INBOX1_TOKEN_BYTES * 512)  # rank0's (all ranks' mapping)
    control0 = L.view(L.slot["control"][0], CONTROL_BYTES)
    graph = None
    for call, b, batch in plan:
        L.load(batch, seed=500 + call, fill=False)
        n = L.n
        epoch = call + 1
        fails: list[str] = []
        rows_before = {"attn_out": L.attn_out.clone(), "residual_out": L.residual_out.clone()}
        torch.cuda.synchronize()
        dist.barrier()
        h0 = L.headers()
        # The attention ranks' side: the RS records of this call into rank0's inbox1 (complete before the launch) and
        # the ACK of the slot's previous call (ACK = epoch - 1); one call takes the ACKs only after rank0 started.
        if r:
            rec = A.encode_rs_records(_synthetic_rs(call, r, n), epoch).to(ctx.device)
            dst = inbox1.view(torch.int32).view(512, 2, WORLD, A.OWNER_CHUNKS, A.RS_REC_PER_CHUNK, 4)
            dst[:n, epoch & 1, r].copy_(rec)
        late_ack = call == 1  # this call: the ACKs arrive only after the stand-in has started
        if r and not late_ack:
            control0.view(torch.int32)[A.CTRL_ACK // 4 + r].fill_(epoch - 1)
        torch.cuda.synchronize()
        dist.barrier()
        use_graph = call == 2 and graph is not None
        with ctx.wd.bounded(DEADLINE, f"standin call {call}"):
            if r == 0:
                graph.replay() if use_graph else L.call()
            ctx.cpu_barrier()  # rank0's call is in flight
            if r and late_ack:
                time.sleep(0.2)
                sel = L.selection_words()
                if bool((sel[..., 3] == A._i32(epoch)).any()):
                    fails.append(f"call {call}: records of the call published before the ACKs")
                control0.view(torch.int32)[A.CTRL_ACK // 4 + r].fill_(epoch - 1)
                torch.cuda.synchronize()
            ctx.cpu_barrier()
            torch.cuda.synchronize()
        dist.barrier()
        h1 = L.headers()
        # Only rank0 runs a kernel here (the stand-in advances rank0's slot words); ranks 1..7 play the attention side
        # from the host, so their own header words stay as they were: the stand-in writes only their record regions.
        e = int(h1["main"].epoch[0])
        want_e = epoch if r == 0 else 0
        if e != want_e:
            fails.append(f"call {call}: rank {r} slot epoch {e}, expected {want_e}")
        if r and not all(torch.equal(getattr(h0["main"], k), getattr(h1["main"], k)) for k in ("counters", "epoch", "use")):
            fails.append(f"call {call}: rank {r}'s main arena header changed without a kernel on the rank")
        out = L.outputs(epoch)
        main = A.check_header(h0["main"], h1["main"], b, f"call {call} main")
        if r == 0:
            fails += main.failures
            fails += A.model_mismatch(main.delta, {(A.CNT_X_READY + i, 0): 2 * n for i in range(4)},
                                      f"call {call} rank0")
            dc = h1["control"] - h0["control"]
            if int(dc[A.CTRL_PANEL_BARRIER // 4]) != A.GRID or int(dc[A.CTRL_PUB_TICKET // 4]) != A.GRID:
                fails.append(f"call {call}: control page deltas {int(dc[0])} / {int(dc[A.CTRL_PUB_TICKET // 4])}")
            st = L.stub.status_words()
            if st["pub_mismatch"] or st["epoch"] != epoch or st["pub"] != epoch:
                fails.append(f"call {call}: stand-in status {st}")
            want = torch.zeros((n, A.OWNER_ROWS), dtype=torch.float32)
            for s in range(1, WORLD):
                want = want + _synthetic_rs(call, s, n).float()
            if not _bits_equal(out["slice"].cpu(), want.bfloat16()):
                fails.append(f"call {call}: rank0's rows != the FP32 source-order sum of the RS records")
            want_res = (L.x[:n].float() + L.residual[:n].float()).bfloat16()
            if not _bits_equal(out["residual_out"], want_res):
                fails.append(f"call {call}: rank0 residual_out != BF16(x + residual)")
            if not _bits_equal(L.residual_out[n:], rows_before["residual_out"][n:]):
                fails.append(f"call {call}: residual_out rows >= N changed")
            keep = L.attn_out.clone()
            keep[:n, :A.OWNER_ROWS] = rows_before["attn_out"][:n, :A.OWNER_ROWS]
            if not _bits_equal(keep, rows_before["attn_out"]):
                fails.append(f"call {call}: attn_out changed outside rank0's slice of rows < N")
        else:
            enc = A.encode_selection_records(L.lists, L.batch.pasts).to(ctx.device)
            if not torch.equal(out["sel"][..., :3], enc) or not bool((out["sel"][..., 3] == A._i32(epoch)).all()):
                fails.append(f"call {call}: selection records on rank {r} differ from the encoding / tag")
        # every rank: rank0's AG records (owner 0 columns) equal rank0's rows
        ag = out["ag"][:, :A.OWNER_ROWS]
        slice0 = out["slice"] if r == 0 else torch.empty_like(out["slice"])
        dist.broadcast(check_nccl_dtype(slice0), 0)
        if not _bits_equal(ag, slice0):
            fails.append(f"call {call}: rank {r}'s AG records of owner 0 differ from rank0's rows")
        rec_bad = int((L.view(L.slot["ia_main"][r] + A.INBOX2_OFF, n * A.INBOX2_TOKEN_BYTES).view(torch.int32)
                       .view(n, 2, WORLD, A.AG_REC_PER_TOKEN, 4)[:, epoch & 1, 0, :, 3] != A._i32(epoch)).sum())
        if rec_bad:
            fails.append(f"call {call}: {rec_bad} owner-0 AG records without the tag")
        torch.cuda.synchronize()
        dist.barrier()
        if call == 0 and r == 0:  # capture the stand-in's call for a later replay (graph == eager below)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                L.call()
        if call == 0 and not F.agree_all(graph is not None if r == 0 else True):
            fails.append("graph capture failed on rank0")
        rows = ctx.gather_obj(fails)
        report["calls"].append({"call": call, "B": b, "graph": use_graph, "failures": rows, "ok": not any(rows)})
        if r == 0:
            print(f"RESULT standin call {call} B={b} ok={not any(rows)}", flush=True)
    # the graph replay (call 2) published B = 9 rows of the captured table: same as an eager call of that table
    L.close()
    report["status"] = "PASS" if report["calls"] and all(c["ok"] for c in report["calls"]) else "FAIL"
    return report


# ============================================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checks", default="standin", help="comma list of standin, cells, shapes, evolution")
    ap.add_argument("--cells", default="", help="comma list of cell labels (default: all)")
    ap.add_argument("--layer", type=int, default=3, help="the synthetic layer whose weights the layer uses")
    ap.add_argument("--no-emulate", action="store_true",
                    help="skip the item-numerics emulation on absolute-gate cells (relative-gate cells always run it)")
    ap.add_argument("--k-scale", type=float, default=1.0,
                    help="K history = E4M3(randn x scale): 1.0 as test_ia_moe_q8_dcp8_tp8 (ATTN_MAX_REL), 0.2 as the "
                         "batch fixtures")
    ap.add_argument("--evolution-tier", type=int, choices=EVOLUTION_TIERS, default=EVOLUTION_TIERS[0],
                    help="evolution: the history tier of the requests (4096 or 131072)")
    ap.add_argument("--item-emulation", choices=A.ITEM_FORMS, default="segment_bf16",
                    help="the item arithmetic of the emulation behind the relative gate's floor (segment_bf16: round segment outputs; "
                         "fp32: FP32 partials; bf16: round both tiles and segments)")
    ap.add_argument("--floor-gate", action="store_true",
                    help="precision: every request also within 1.1 x its item floor (the emulation's distance to the "
                         "golden) at any K scale, on top of the distribution's gate")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="the host side of every call of the checks on the CPU (no GPU, no torchrun), then exit")
    args = ap.parse_args()
    global ITEM_FORM, FLOOR_GATE
    ITEM_FORM, FLOOR_GATE = args.item_emulation, args.floor_gate
    checks = [c for c in args.checks.split(",") if c]
    unknown = [c for c in checks if c not in CHECKS]
    if not checks or unknown:
        ap.error(f"--checks: unknown {unknown} or empty list; known: {', '.join(CHECKS)}")
    labels = {lbl for lbl, _ in cells()} | {f"{lbl}/{s}" for lbl in SHAPE_CELLS for s in A.SHAPES if s != "topk"}
    wrong = [c for c in args.cells.split(",") if c and c not in labels]
    if wrong:
        ap.error(f"--cells: unknown cell labels {wrong}")
    if args.dry_run:
        rep = host_dry_run(checks, args.cells, args.evolution_tier)
        for k, v in rep.items():
            print(f"RESULT dry-run {k} calls={v['calls']} errors={len(v['errors'])} {v['errors'][:2]}", flush=True)
        return 1 if any(v["errors"] for v in rep.values()) else 0
    if args.out is None or args.out.exists():
        raise SystemExit(f"--out must name a new file, got {args.out}")
    ctx = Ctx()
    result = {"checks": checks, "torch": torch.__version__, "device": torch.cuda.get_device_name(ctx.device),
              "k_scale": args.k_scale, "layer": args.layer, "evolution_tier": args.evolution_tier,
              "item_emulation": args.item_emulation, "floor_gate": args.floor_gate}
    t0 = time.time()
    for c in checks:
        if c == "standin":
            result[c] = check_standin(ctx, args)
        elif c in ("cells", "shapes"):
            result[c] = check_cells(ctx, args, c)
        elif c == "evolution":
            result[c] = check_evolution(ctx, args)
        else:
            raise SystemExit(f"unknown check {c}")
        if ctx.rank == 0:
            print(f"RESULT check {c} {result[c]['status']} ({time.time() - t0:.0f} s)", flush=True)
    states = [result[c]["status"] for c in checks]
    result["status"] = "PASS" if states and all(s == "PASS" for s in states) else "FAIL"
    result["seconds"] = round(time.time() - t0, 1)
    if ctx.rank == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1, default=str) + "\n")
        print(f"RESULT {result['status']} {','.join(checks)} -> {args.out}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
