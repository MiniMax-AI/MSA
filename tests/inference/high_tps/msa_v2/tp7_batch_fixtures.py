"""Fixtures of the TP7 multi-request (bs 2..64) decode tests and benchmarks.

The request table, block table and page-pool addressing follow the batched TP7 layout: a page holds 32 blocks of 16
tokens (512 tokens); rank0's index pool and the attention pools of ranks 1..7 use the same page numbers with different
page bytes; one block table serves all eight ranks and every layer. Everything here is plain Python / PyTorch, so the
layout model can be checked on the CPU; the GPU helpers only fill tensors and take collective decisions.

- ``RequestTable``: the 132-word device table (n_tokens, n_requests, two reserved words, past[64], req_id[64]) and the
  per-request quantities every kernel derives from it at entry.
- ``BlockTables``: block tables over a page pool, as a random permutation of pages or as contiguous page runs.
- Pool addressing (``block_slot``, ``k_row``, ``ki_row``, ``ring_row``) and the contiguous-run view onto the
  single-request cache layout (``contiguous_views``).
- ``make_pasts``: histories at a context tier, with every residue mod 16 and forced compression / page-crossing cases.
- ``mixed_pasts`` / ``make_batch`` / ``write_batch``: mixed-length batches (every residue mod 16) with their resident
  ids and block tables, written into a ``BatchRequests``.
- ``Bias0Layers`` / ``BatchLayers``: the layer plan arguments with the routed layers' router bias zeroed (independent
  routing); ``BatchLayers`` also drops the zero shared expert of the dense-FFN layers (those layers have none).
- ``fill_single_prefix``: a legal random prefix in the single-request caches (no prefill).
- ``fill_paged_prefix`` / ``poison_paged_pools``: a legal random prefix written straight into the paged pools of a
  batch (no prefill), and the NaN poisoning of every pool byte the step must not read.
- ``agree_min`` / ``Watchdog``: collective decisions and the per-replay hang deadline.
"""

from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

TOKENS_PER_REQUEST = 8  # the MTP verify rows of one request
MAX_REQUESTS = 64  # kMaxB of the arena layout
TOKEN_CAPACITY = TOKENS_PER_REQUEST * MAX_REQUESTS  # kNCap
BLOCK_TOKENS = 16
PAGE_BLOCKS = 32  # blocks per page: one SCORE tile of 128 index-key rows
PAGE_TOKENS = PAGE_BLOCKS * BLOCK_TOKENS  # 512
INDEX_RING = 32  # raw-key ring rows per request (slot = position mod 32)
TOP_K_BLOCKS = 128
LONG_MIN_BLOCKS = 8192  # a request is long when every one of its tokens sees more than this many blocks
HEAD_DIM = 256
INDEX_CENTROIDS = 4
INDEX_CODE_BYTES = 64
INDEX_SCALE_BYTES = 8
K_PAGE_BYTES = PAGE_TOKENS * HEAD_DIM  # 131072
KI_PAGE_BYTES = PAGE_BLOCKS * INDEX_CENTROIDS * INDEX_CODE_BYTES  # 8192
KI_SCALE_PAGE_BYTES = PAGE_BLOCKS * INDEX_CENTROIDS * INDEX_SCALE_BYTES  # 1024
SCORE_TILE_ROWS = 128

# The device request table: int32 words.
RT_N_TOKENS, RT_N_REQUESTS, RT_RESERVED = 0, 1, 2
RT_PAST = 4
RT_REQ_ID = RT_PAST + MAX_REQUESTS
RT_WORDS = RT_REQ_ID + MAX_REQUESTS  # 132 words = 528 bytes


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def round_up(a: int, b: int) -> int:
    return ceil_div(a, b) * b


# --------------------------------------------------------------------------------------------- request table
@dataclass(frozen=True)
class RequestInfo:
    """What a kernel derives from slot ``b`` of the table at entry."""

    past: int
    req_id: int
    first_row: int  # 8 b
    ctx: int  # past + 8
    blocks: int  # ceil(ctx / 16)
    long: bool
    score_stride: int  # round_up(blocks, 8)
    selections: tuple[int, ...]  # selected blocks of token j: min(128, (past + j + 16) // 16)


class RequestTable:
    """The batch of one step: slot ``b`` = request ``req_ids[b]`` with ``pasts[b]`` committed rows; its eight rows
    ``[8 b, 8 b + 8)`` sit at positions ``past .. past + 7``."""

    def __init__(self, pasts: Sequence[int], req_ids: Sequence[int]) -> None:
        if not 1 <= len(pasts) <= MAX_REQUESTS:
            raise ValueError(f"1 <= B <= {MAX_REQUESTS} requests, got {len(pasts)}")
        if len(req_ids) != len(pasts):
            raise ValueError("one req_id per request")
        if len(set(req_ids)) != len(req_ids):
            raise ValueError("req_id values must be distinct")
        if any(p < 0 for p in pasts) or any(r < 0 for r in req_ids):
            raise ValueError("past and req_id must be non-negative")
        self.pasts, self.req_ids = [int(p) for p in pasts], [int(r) for r in req_ids]

    @property
    def n_requests(self) -> int:
        return len(self.pasts)

    @property
    def n_tokens(self) -> int:
        return TOKENS_PER_REQUEST * self.n_requests

    def words(self) -> torch.Tensor:
        w = torch.zeros(RT_WORDS, dtype=torch.int32)
        w[RT_N_TOKENS], w[RT_N_REQUESTS] = self.n_tokens, self.n_requests
        w[RT_PAST:RT_PAST + self.n_requests] = torch.tensor(self.pasts, dtype=torch.int32)
        w[RT_REQ_ID:RT_REQ_ID + self.n_requests] = torch.tensor(self.req_ids, dtype=torch.int32)
        return w

    @classmethod
    def from_words(cls, words: torch.Tensor) -> "RequestTable":
        w = words.to("cpu", torch.int64).tolist()
        b = w[RT_N_REQUESTS]
        if w[RT_N_TOKENS] != TOKENS_PER_REQUEST * b:
            raise ValueError("n_tokens must equal 8 * n_requests")
        return cls(w[RT_PAST:RT_PAST + b], w[RT_REQ_ID:RT_REQ_ID + b])

    def info(self, b: int) -> RequestInfo:
        past = self.pasts[b]
        blocks = ceil_div(past + TOKENS_PER_REQUEST, BLOCK_TOKENS)
        return RequestInfo(past=past, req_id=self.req_ids[b], first_row=TOKENS_PER_REQUEST * b,
                           ctx=past + TOKENS_PER_REQUEST, blocks=blocks,
                           long=(past + BLOCK_TOKENS) // BLOCK_TOKENS > LONG_MIN_BLOCKS,
                           score_stride=round_up(blocks, 8),
                           selections=tuple(min(TOP_K_BLOCKS, (past + j + BLOCK_TOKENS) // BLOCK_TOKENS)
                                            for j in range(TOKENS_PER_REQUEST)))

    def positions(self) -> torch.Tensor:
        """int64 [N]: positions[8 b + j] = past_b + j."""
        p = torch.tensor(self.pasts, dtype=torch.int64)
        return (p[:, None] + torch.arange(TOKENS_PER_REQUEST, dtype=torch.int64)[None]).reshape(-1)

    def score_work_prefix(self) -> list[int]:
        """Exclusive prefix of the per-request SCORE work items: ceil(4 * blocks / 128)."""
        out, acc = [], 0
        for b in range(self.n_requests):
            out.append(acc)
            acc += ceil_div(INDEX_CENTROIDS * self.info(b).blocks, SCORE_TILE_ROWS)
        return out + [acc]


# --------------------------------------------------------------------------------------------- block tables / pools
def table_pitch(max_context: int) -> int:
    """Pages per block-table row: ceil((max_context + 8) / 512)."""
    return ceil_div(max_context + TOKENS_PER_REQUEST, PAGE_TOKENS)


class BlockTables:
    """int32 [R, pitch] block tables over a pool of ``pool_pages`` pages; -1 = page not allocated."""

    def __init__(self, max_requests: int, max_context: int, pool_pages: int) -> None:
        self.pitch = table_pitch(max_context)
        self.pool_pages = int(pool_pages)
        self.table = torch.full((max_requests, self.pitch), -1, dtype=torch.int32)

    def pages_needed(self, ctx: int) -> int:
        return ceil_div(ctx, PAGE_TOKENS)

    def allocate(self, rows: dict[int, int], mode: str = "permuted", seed: int = 0, first_page: int = 0) -> None:
        """Give every request ``rid`` of ``rows`` (rid -> context it must hold) its pages: ``permuted`` = a random
        permutation of the pool (physical page ids unordered), ``contiguous`` = ascending runs from ``first_page``."""
        need = {rid: self.pages_needed(ctx) for rid, ctx in rows.items()}
        if any(n > self.pitch for n in need.values()):
            raise ValueError("a request needs more pages than the table pitch")
        total = sum(need.values())
        if total > self.pool_pages - (first_page if mode == "contiguous" else 0):
            raise ValueError(f"{total} pages needed, the pool holds {self.pool_pages}")
        if mode == "permuted":
            g = torch.Generator().manual_seed(seed)
            free = torch.randperm(self.pool_pages, generator=g).to(torch.int32)
        elif mode == "contiguous":
            free = torch.arange(first_page, self.pool_pages, dtype=torch.int32)
        else:
            raise ValueError("mode must be permuted or contiguous")
        at = 0
        for rid in sorted(need):
            n = need[rid]
            self.table[rid].fill_(-1)
            self.table[rid, :n] = free[at:at + n]
            at += n

    def check(self, rt: RequestTable) -> list[str]:
        """The validate_requests() content checks of one table (host model)."""
        errors = []
        if not 2 <= rt.n_requests <= MAX_REQUESTS:
            errors.append(f"B={rt.n_requests} outside 2..{MAX_REQUESTS}")
        for b in range(rt.n_requests):
            i = rt.info(b)
            if not 0 <= i.req_id < self.table.shape[0]:
                errors.append(f"slot {b}: req_id {i.req_id} outside the table")
                continue
            have = self.table[i.req_id]
            if bool((have[:self.pages_needed(i.ctx)] < 0).any()):
                errors.append(f"slot {b}: a page below position {i.ctx} is not allocated")
        return errors


def block_slot(table: torch.Tensor, rid: int, block: int) -> int:
    """Pool block slot of logical block ``block`` of request ``rid``: bt[rid][block / 32] * 32 + block % 32."""
    page = int(table[rid, block // PAGE_BLOCKS])
    if page < 0:
        raise IndexError(f"request {rid}: block {block} has no page")
    return page * PAGE_BLOCKS + block % PAGE_BLOCKS


def k_row(table: torch.Tensor, rid: int, pos: int) -> int:
    """Row of the attention pool (ranks 1..7, uint8 [512 S, 1, 256]) holding position ``pos``."""
    return block_slot(table, rid, pos // BLOCK_TOKENS) * BLOCK_TOKENS + pos % BLOCK_TOKENS


def ki_row(table: torch.Tensor, rid: int, block: int, centroid: int) -> int:
    """Row of rank0's index pool (uint8 [32 S, 4, 64] viewed as [128 S, 64]) of a completed block's centroid."""
    return block_slot(table, rid, block) * INDEX_CENTROIDS + centroid


def ring_row(rid: int, pos: int) -> tuple[int, int]:
    """(request, slot) of the raw-key ring row of position ``pos``: idx_tail[rid][pos & 31]."""
    return rid, pos & (INDEX_RING - 1)


def pool_shapes(pages: int) -> dict[str, tuple[int, ...]]:
    return {"k": (PAGE_TOKENS * pages, 1, HEAD_DIM),
            "ki": (PAGE_BLOCKS * pages, INDEX_CENTROIDS, INDEX_CODE_BYTES),
            "ki_scales": (PAGE_BLOCKS * pages, INDEX_CENTROIDS, INDEX_SCALE_BYTES)}


def contiguous_views(pool_k: torch.Tensor, pool_ki: torch.Tensor, pool_ki_scales: torch.Tensor, first_page: int,
                     capacity_rows: int, blocks: int) -> dict[str, torch.Tensor]:
    """The single-request cache views of a request whose pages are the ascending run from ``first_page``: K rows
    ``first_page * 512 + pos`` and KI rows ``first_page * 32 + block`` (a plain offset of the contiguous layout)."""
    return {"cache": pool_k.narrow(0, first_page * PAGE_TOKENS, capacity_rows),
            "idx_cache": pool_ki.narrow(0, first_page * PAGE_BLOCKS, blocks),
            "idx_cache_scales": pool_ki_scales.narrow(0, first_page * PAGE_BLOCKS, blocks)}


def appended_rows(past: int) -> dict[str, object]:
    """What one step of a request writes: the eight K rows past .. past + 7 (at most two pages) and, when the step
    completes a block (past % 16 >= 8), that block's index rows."""
    pages = sorted({(past + j) // PAGE_TOKENS for j in range(TOKENS_PER_REQUEST)})
    done = (past % BLOCK_TOKENS) >= TOKENS_PER_REQUEST
    return {"positions": list(range(past, past + TOKENS_PER_REQUEST)), "pages": pages,
            "completed_block": (past + TOKENS_PER_REQUEST) // BLOCK_TOKENS - 1 if done else None}


# --------------------------------------------------------------------------------------------- histories
FORCED_RESIDUES_16 = (7, 8, 15)  # compression boundaries
FORCED_RESIDUES_512 = (505, 506, 511)  # the step's rows straddle two pages


def make_pasts(tier: int, n: int, seed: int, forced: bool = True) -> list[int]:
    """Histories at context tier ``tier``: past_b = tier - 8 - u_b with u_b in [0, 511] (every residue mod 16 appears
    once n >= 16); with ``forced`` the first slots take past % 16 in {7, 8, 15} and past % 512 in [505, 511]."""
    if tier < PAGE_TOKENS + TOKENS_PER_REQUEST:
        raise ValueError(f"tier must be at least {PAGE_TOKENS + TOKENS_PER_REQUEST}")
    rng = random.Random(seed)
    us = list(range(PAGE_TOKENS))
    rng.shuffle(us)
    pasts = [tier - TOKENS_PER_REQUEST - us[i % PAGE_TOKENS] for i in range(n)]
    if forced:
        base = tier - TOKENS_PER_REQUEST - PAGE_TOKENS
        fixes = [base - base % BLOCK_TOKENS + r for r in FORCED_RESIDUES_16]
        fixes += [base - base % PAGE_TOKENS + r for r in FORCED_RESIDUES_512]
        for i, p in enumerate(fixes[:n]):
            pasts[i] = p
    return pasts


def accept_lengths(n: int, seed: int) -> list[int]:
    """Per request, the rows accepted this step (1..8): exercises rejected rows and rewritten completed blocks."""
    rng = random.Random(seed)
    return [rng.randint(1, TOKENS_PER_REQUEST) for _ in range(n)]


# --------------------------------------------------------------------------------------------- weights
class Bias0Layers:
    """``StackLayerArgs`` of a stack with the routed (NVFP4) layers' router bias multiplied by ``bias_scale``
    (0: independent routing); dense-FFN layers keep their selection bias. Lazy, one layer at a time."""

    def __init__(self, layers, model, bias_scale: float = 0.0) -> None:
        self.layers, self.model, self.bias_scale = layers, model, float(bias_scale)

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, i: int) -> dict:
        d = self.layers[i]
        if i not in self.model.dense_ffn_layers and self.bias_scale != 1.0 and d.get("bias") is not None:
            d = dict(d)
            d["bias"] = d["bias"] * self.bias_scale
        return d


SHARED_EXPERT = ("sh_gate_up", "sh_gate_up_scales", "sh_down", "sh_down_scales")

# Draw representable FP32 checkpoint weights that round back to the shared BF16 fixture.
FP32_GATE_SEED = 7301
FP32_GATE_REL = 2.0 ** -10


def fp32_router_gate(router: torch.Tensor, layer: int) -> torch.Tensor:
    """The FP32 gate whose BF16 rounding is the BF16 ``router`` (see FP32_GATE_SEED)."""

    if router.dtype == torch.float32:
        return router
    if router.dtype != torch.bfloat16:
        raise ValueError(f"router dtype {router.dtype}")
    g = torch.Generator(device=router.device).manual_seed(FP32_GATE_SEED + int(layer))
    d = (torch.rand(router.shape, generator=g, device=router.device, dtype=torch.float32) * 2.0 - 1.0) * FP32_GATE_REL
    gate = router.float() * (1.0 + d)
    if not torch.equal(gate.to(torch.bfloat16), router):
        raise AssertionError("fp32_router_gate: BF16_RN(G) differs from the BF16 router")
    return gate


class Tp7MoeWeights:
    """TP7 synthetic weights with a static FC2 scale and an optional FP32 checkpoint router."""

    def __init__(self, base, *, checkpoint_router: bool = True) -> None:
        self.base = base
        self.checkpoint_router = checkpoint_router

    def __getattr__(self, name):
        return getattr(self.base, name)

    def moe(self, layer: int) -> dict:
        d = dict(self.base.moe(layer))
        if self.checkpoint_router:
            d["router"] = fp32_router_gate(d["router"], layer)
        if "down_global" in d:
            d["down_input_global"] = torch.full_like(d["down_global"], 16.0)
        return d


class BatchLayers(Bias0Layers):
    """``Bias0Layers`` for the multi-request stack: the dense-FFN layers (MXFP8 form) come without the shared expert
    their loader adds as zeros, so the MoE kernel runs no shared units there; ``dense_shared=True`` keeps it (the
    single-request stack's form, for equivalence checks)."""

    def __init__(self, layers, model, bias_scale: float = 0.0, dense_shared: bool = False) -> None:
        super().__init__(layers, model, bias_scale)
        self.dense_shared = bool(dense_shared)

    def __getitem__(self, i: int) -> dict:
        d = super().__getitem__(i)
        if i in self.model.dense_ffn_layers and not self.dense_shared:
            d = {k: v for k, v in d.items() if k not in SHARED_EXPERT}
        return d


def distinct_experts(route_ids: torch.Tensor) -> int:
    """D of a layer: the number of distinct experts selected by its rows."""
    return int(torch.unique(route_ids.flatten()).numel())


# --------------------------------------------------------------------------------------------- caches
PREFIX_SEED = 5101


def fill_single_prefix(caches: Sequence, rank: int, device: torch.device, local_blocks: int,
                       seed: int = PREFIX_SEED) -> None:
    """A legal random prefix in the single-request stack's caches of every layer, without prefill: E4M3 keys on the
    attention ranks, random index codes with E4M3 scales and a BF16 raw-key ring on rank0 (the same construction as
    the single-request stack's validation)."""
    from tests.inference.high_tps.msa_v2.common import (E4M3_SCALE_HIGH, E4M3_SCALE_LOW, _bf16, _byte_range,
                                                        _e4m3_bytes, _random_bytes, make_generator)

    blocks = local_blocks * 8
    for layer, cache in enumerate(caches):
        s = seed + 100000 * layer
        if cache.cache is not None:
            cache.cache.copy_(_e4m3_bytes(cache.cache.shape, make_generator(device, s), 1.0))
        if cache.idx_cache is not None:
            full = _random_bytes((blocks, 4, 64), make_generator(device, s + 1))
            scales = _byte_range((blocks, 4, 8), make_generator(device, s + 2), E4M3_SCALE_LOW, E4M3_SCALE_HIGH)
            cache.idx_cache.copy_(full[:cache.idx_cache.shape[0]])
            cache.idx_cache_scales.copy_(scales[:cache.idx_cache_scales.shape[0]])
            cache.idx_tail.copy_(_bf16(cache.idx_tail.shape, make_generator(device, s + 3), 0.35))


# --------------------------------------------------------------------------------------------- paged batches
def mixed_pasts(groups: Sequence[tuple[int, int]], seed: int, forced: bool = True) -> list[int]:
    """Histories of a mixed batch: ``groups`` = (count, tier) in slot order, each group drawn by ``make_pasts`` at its
    tier (past mod 16 random; ``forced`` adds the compression and page-crossing cases to the first group of at least
    six requests)."""
    out, forced_done = [], not forced
    for g, (count, tier) in enumerate(groups):
        use = not forced_done and count >= 6
        out += make_pasts(tier, count, seed=seed + 7919 * g, forced=use)
        forced_done = forced_done or use
    return out


def pages_of(past: int) -> int:
    """Pages a request with ``past`` committed rows needs for its step: ceil((past + 8) / 512)."""
    return ceil_div(past + TOKENS_PER_REQUEST, PAGE_TOKENS)


@dataclass
class PagedBatch:
    """One step's batch: slot ``b`` = resident request ``req_ids[b]`` with ``pasts[b]`` rows, over ``tables``."""

    pasts: list[int]
    req_ids: list[int]
    tables: BlockTables
    max_requests: int
    max_context: int

    @property
    def slots(self) -> list[tuple[int, int]]:
        return list(zip(self.req_ids, self.pasts))

    @property
    def pool_pages(self) -> int:
        return self.tables.pool_pages

    def table(self) -> RequestTable:
        return RequestTable(self.pasts, self.req_ids)

    def pages(self, b: int) -> list[int]:
        """Physical pages of slot ``b`` in logical order."""
        return [int(p) for p in self.tables.table[self.req_ids[b], :pages_of(self.pasts[b])].tolist()]


def make_batch(pasts: Sequence[int], *, seed: int, max_requests: int | None = None, max_context: int | None = None,
               pool_pages: int | None = None, mode: str = "permuted", first_page: int = 0,
               spare_pages: int = 3, headroom: int = 0) -> PagedBatch:
    """A batch of ``pasts``: distinct resident ids drawn at random below ``max_requests`` (slot order differs from id
    order) and block tables over a pool of ``pool_pages`` pages (default: the pages the batch needs plus
    ``spare_pages``), as a random permutation of the pool or as contiguous runs from ``first_page``. ``headroom``: every
    request's pages also cover that many rows past its step (later calls that append to the same requests)."""
    pasts = [int(p) for p in pasts]
    n = len(pasts)
    max_requests = max_requests or max(2 * n, n + 3)
    max_context = max_context if max_context is not None else max(pasts)
    need = sum(pages_of(p + headroom) for p in pasts)
    pool_pages = pool_pages or need + first_page + spare_pages
    rng = random.Random(seed)
    req_ids = rng.sample(range(max_requests), n)
    tables = BlockTables(max_requests, max_context, pool_pages)
    tables.allocate({rid: past + TOKENS_PER_REQUEST + headroom for rid, past in zip(req_ids, pasts)}, mode=mode,
                    seed=seed, first_page=first_page)
    return PagedBatch(pasts, req_ids, tables, max_requests, max_context)


def write_batch(requests, parity: int, batch: PagedBatch) -> None:
    """Host writes of a batch into a ``BatchRequests`` (block-table rows of its requests, then the parity's table)."""
    for rid in batch.req_ids:
        requests.write_pages(rid, batch.tables.table[rid][batch.tables.table[rid] >= 0].tolist())
    requests.write(parity, batch.slots)


E4M3_NAN = 0x7F
BF16_NAN_BITS = 0x7FC0


def _compress_blocks(keys: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``ia_moe_q8_dcp8_reference.compress_block`` over a batch of blocks: keys [nb, 16, 128] (BF16-valued FP32) ->
    (codes [nb, 4, 64], scales [nb, 4, 8]); the same operation order per block."""
    from tests.inference.high_tps.msa_v2 import ia_moe_q8_dcp8_reference as ref

    sm = torch.tensor(ref.INDEX_SCORE_SCALE_BITS, dtype=torch.int32).view(torch.float32).to(keys.device)
    k = keys.view(-1, INDEX_CENTROIDS, 4, 128)  # [block, window, row, dim]
    prod = (k * query).view(-1, INDEX_CENTROIDS, 4, 4, 32)  # lane l holds dims l + 32 i
    x = ((prod[..., 0, :] + prod[..., 1, :]) + prod[..., 2, :]) + prod[..., 3, :]
    for w in (16, 8, 4, 2, 1):
        x = x[..., :w] + x[..., w:2 * w]
    t = x[..., 0] * sm
    e = torch.exp(t - t.amax(-1, keepdim=True))
    z = ((e[..., 0] + e[..., 1]) + e[..., 2]) + e[..., 3]
    wt = e / z[..., None]
    c = ((wt[..., 0, None] * k[:, :, 0] + wt[..., 1, None] * k[:, :, 1]) + wt[..., 2, None] * k[:, :, 2]) \
        + wt[..., 3, None] * k[:, :, 3]
    codes, scales = ref.nvfp4_encode(ref.bf16_round(c).reshape(-1, 128))
    return codes.view(-1, INDEX_CENTROIDS, INDEX_CODE_BYTES), scales.view(-1, INDEX_CENTROIDS, INDEX_SCALE_BYTES)


def index_key_rows(z: torch.Tensor, k_gamma: torch.Tensor, rope: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Index K rows as the index kernel stores them: Gemma RMSNorm with ``k_gamma`` and RoPE (``rope`` rows [cos | sin]
    at ``positions``) of synthetic projections ``z`` [..., 128]; BF16-valued FP32."""
    from tests.inference.high_tps.msa_v2 import ia_moe_q8_dcp8_reference as ref

    cs = rope[positions.reshape(-1)].view(*positions.shape, 64)
    return ref.rope_rows(ref.gemma_norm(z, k_gamma.float()), cs[..., :32], cs[..., 32:])


KI_MODES = ("real", "random", "zero")


K_SCALE = 0.2  # the K history scale of the timing cells; the attention gate's defining distribution is 1.0


def fill_paged_prefix(caches: Sequence[dict], rank: int, batch: PagedBatch, *, rope: torch.Tensor | None = None,
                      index_weights=None, seed: int = PREFIX_SEED, ki_mode: str = "real", k_scale: float = K_SCALE,
                      chunk_blocks: int = 4096) -> None:
    """A legal random prefix of every request of ``batch`` written straight into the paged pools (no prefill).

    Ranks 1..7 (every rank alike): the K rows of every page of the request = E4M3(randn x ``k_scale``) (0.2 in the
    timing cells; 1.0, the distribution of test_ia_moe_q8_dcp8_tp8 that defines ATTN_MAX_REL, in the precision
    cells). Rank0: the index keys
    of the completed blocks and the raw-key ring rows of the request's current partial block, consistent with each other
    (``ki_mode`` real: keys = RoPE(Gemma(z, idx_k_gamma)) compressed with the layer's idx_compress_query; random:
    uniform codes, scales 0x30..0x3f, a random BF16 ring; zero: every key equal, the tie path). ``index_weights(layer)``
    gives rank0's IA plan tensors of a layer (real mode). Seeds depend on (seed, layer, request id) only."""
    if ki_mode not in KI_MODES:
        raise ValueError(f"ki_mode must be one of {KI_MODES}")
    for layer, c in enumerate(caches):
        for b, (rid, past) in enumerate(batch.slots):
            pages = torch.tensor(batch.pages(b), dtype=torch.long)
            dev = (c["cache"] if rank else c["pool_ki"]).device
            g = torch.Generator(device=dev).manual_seed(seed + 1_000_003 * layer + 7919 * rid)
            if rank:
                pool = c["cache"].view(-1, PAGE_TOKENS, HEAD_DIM)
                rows = torch.randn((len(pages), PAGE_TOKENS, HEAD_DIM), generator=g, device=dev) * k_scale
                pool[pages.to(dev)] = rows.to(torch.float8_e4m3fn).view(torch.uint8)
                continue
            codes = c["pool_ki"].view(-1, PAGE_BLOCKS, INDEX_CENTROIDS, INDEX_CODE_BYTES)
            scales = c["pool_ki_scales"].view(-1, PAGE_BLOCKS, INDEX_CENTROIDS, INDEX_SCALE_BYTES)
            ring = c["idx_tail"][rid]
            done = past // BLOCK_TOKENS  # completed blocks before the step
            part = torch.arange(done * BLOCK_TOKENS, past, device=dev)  # positions of the partial block
            if ki_mode == "zero":
                codes[pages.to(dev)] = 0
                scales[pages.to(dev)] = 0
                ring.zero_()
                continue
            if ki_mode == "random":
                codes[pages.to(dev)] = torch.randint(0, 256, codes[pages.to(dev)].shape, generator=g, device=dev,
                                                     dtype=torch.uint8)
                scales[pages.to(dev)] = torch.randint(0x30, 0x40, scales[pages.to(dev)].shape, generator=g,
                                                      device=dev, dtype=torch.uint8)
                ring.copy_((torch.randn(ring.shape, generator=g, device=dev) * 0.5).bfloat16())
                continue
            w = index_weights(layer)
            k_gamma, query = w["idx_k_gamma"].to(dev), w["idx_compress_query"].to(dev).float()
            flat_codes = codes.view(-1, INDEX_CENTROIDS, INDEX_CODE_BYTES)
            flat_scales = scales.view(-1, INDEX_CENTROIDS, INDEX_SCALE_BYTES)
            for lo in range(0, done, chunk_blocks):
                hi = min(done, lo + chunk_blocks)
                blk = torch.arange(lo, hi, device=dev)
                pos = blk[:, None] * BLOCK_TOKENS + torch.arange(BLOCK_TOKENS, device=dev)
                keys = index_key_rows(torch.randn((hi - lo, BLOCK_TOKENS, 128), generator=g, device=dev), k_gamma,
                                      rope, pos)
                cc, ss = _compress_blocks(keys, query)
                slot = pages.to(dev)[blk // PAGE_BLOCKS] * PAGE_BLOCKS + blk % PAGE_BLOCKS
                flat_codes[slot] = cc
                flat_scales[slot] = ss
            if part.numel():
                keys = index_key_rows(torch.randn((part.numel(), 128), generator=g, device=dev), k_gamma, rope, part)
                ring[part % INDEX_RING] = keys.bfloat16()


def poison_paged_pools(caches: Sequence[dict], rank: int, batch: PagedBatch) -> None:
    """NaN codes in every pool byte the step must not read: the pages of no request of the batch, the K rows from
    past + 8 on (in the request's last page), the index keys of each request's blocks from its partial block on, and
    the ring rows outside the request's partial block (rings of resident ids outside the batch entirely).

    The fills are this rank's own stream work. Between two calls every rank poisons together: the previous call
    complete on every rank first, then the fills, a stream synchronization and a barrier before any rank starts the
    next call (the slab's ``moe_slab_poison`` ends with that synchronization and barrier)."""
    used: set[int] = set()
    for b in range(len(batch.pasts)):
        used.update(batch.pages(b))
    ring_nan = torch.tensor(BF16_NAN_BITS, dtype=torch.int16).view(torch.bfloat16).item()
    for c in caches:
        pool = c["cache"] if rank else c["pool_ki"]
        pages_total = pool.shape[0] // (PAGE_TOKENS if rank else PAGE_BLOCKS)
        free = torch.tensor(sorted(set(range(pages_total)) - used), dtype=torch.long, device=pool.device)
        if rank:
            k = c["cache"].view(-1, PAGE_TOKENS, HEAD_DIM)
            if free.numel():
                k[free] = E4M3_NAN
            for b, (rid, past) in enumerate(batch.slots):
                tail = (past + TOKENS_PER_REQUEST) % PAGE_TOKENS
                if tail:
                    k[batch.pages(b)[-1], tail:] = E4M3_NAN
            continue
        codes = c["pool_ki"].view(-1, PAGE_BLOCKS, INDEX_CENTROIDS, INDEX_CODE_BYTES)
        scales = c["pool_ki_scales"].view(-1, PAGE_BLOCKS, INDEX_CENTROIDS, INDEX_SCALE_BYTES)
        if free.numel():
            codes[free] = E4M3_NAN
            scales[free] = E4M3_NAN
        ring = c["idx_tail"]
        in_batch = set(batch.req_ids)
        others = torch.tensor([r for r in range(ring.shape[0]) if r not in in_batch], dtype=torch.long,
                              device=ring.device)
        if others.numel():
            ring[others] = ring_nan
        for b, (rid, past) in enumerate(batch.slots):
            pages = batch.pages(b)
            first = past // BLOCK_TOKENS  # the partial block
            for lp in range(first // PAGE_BLOCKS, len(pages)):
                lo = max(first - lp * PAGE_BLOCKS, 0)
                codes[pages[lp], lo:] = E4M3_NAN
                scales[pages[lp], lo:] = E4M3_NAN
            keep = torch.zeros(INDEX_RING, dtype=torch.bool)
            for pos in range(past - past % BLOCK_TOKENS, past):
                keep[pos & (INDEX_RING - 1)] = True
            ring[rid, (~keep).to(ring.device)] = ring_nan


# --------------------------------------------------------------------------------------------- collectives / watchdog
def agree_min(value: int) -> int:
    """MIN over the default group (every decision that changes the number of kernel calls is taken this way; a
    rank-local decision can deadlock the persistent eight-rank kernels). Without a process group: the local value."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return int(value)
    dev = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")
    t = torch.tensor([int(value)], dtype=torch.int64, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())


def agree_all(flag: bool) -> bool:
    return bool(agree_min(1 if flag else 0))


class Watchdog:
    """A per-process deadline: ``with wd.bounded(30): ...`` ends the process with exit code 124 when the block does
    not finish in time (a kernel run past 30 s counts as a deadlock)."""

    def __init__(self, poll: float = 0.05) -> None:
        self._deadline: float | None = None
        self._label = ""
        threading.Thread(target=self._run, args=(poll,), daemon=True).start()

    def _run(self, poll: float) -> None:
        while True:
            d = self._deadline
            if d is not None and time.monotonic() > d:
                print(f"WATCHDOG deadline exceeded: {self._label}", flush=True)
                os._exit(124)
            time.sleep(poll)

    class _Bound:
        def __init__(self, wd: "Watchdog", seconds: float, label: str) -> None:
            self.wd, self.seconds, self.label = wd, seconds, label

        def __enter__(self):
            self.wd._label, self.wd._deadline = self.label, time.monotonic() + self.seconds
            return self

        def __exit__(self, *exc):
            if torch.cuda.is_available() and exc[0] is None:
                torch.cuda.synchronize()
            self.wd._deadline = None
            return False

    def bounded(self, seconds: float = 30.0, label: str = "") -> "Watchdog._Bound":
        return Watchdog._Bound(self, seconds, label)


def geomean(xs: Iterable[float]) -> float:
    import math

    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs))
