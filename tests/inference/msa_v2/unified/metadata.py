"""Request and row metadata of one unified TP1 step, laid out like sglang.

Contract: ``B`` requests, host ``cu_seqlens_q [B + 1]`` (the only host-read
metadata), device ``seq_lens [B]`` holding each request's KV length including
its current query tokens, and a device ``page_table [B, max_pages]`` mapping
logical 128-token page ``j`` of request ``b`` to a physical page of a pool
shared by every request. Row ``r`` of request ``b`` (``i = r - cu_q[b]``) sits
at the bottom-right causal position ``seq_lens[b] - q_b + i``.

Page tables are drawn on the host from a dedicated CPU generator, so a step is
fully determined by its lengths, page mode and seed. Pools are sized like a
whole cache (``pool_factor`` times the live pages, at least
``min_pool_pages``); page-table columns past a request's live pages point at a
scratch page that no correct kernel reads.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

PAGE_SIZE = 128
BLOCK_SIZE = 16
BLOCKS_PER_PAGE = PAGE_SIZE // BLOCK_SIZE
TOPK_CAPACITY = 128
MAX_KV_LEN = 1 << 20
PAGE_MODES = ("permuted", "shared_prefix", "gapped", "contiguous")
DEFAULT_POOL_FACTOR = 2
DEFAULT_MIN_POOL_PAGES = 8192
DEFAULT_SHARED_PREFIX_PAGES = 4


@dataclass(frozen=True)
class RowMetadata:
    """Per-row device int32 arrays ``[R]`` of the unified contract.

    ``visible_blocks = position // 16 + 1`` (a block is visible once its first
    token is) and ``local_valid = position % 16 + 1`` (live tokens of the local
    block ``position // 16``); ``kv_len = position + 1``.
    """

    request: torch.Tensor
    position: torch.Tensor
    kv_len: torch.Tensor
    local_valid: torch.Tensor
    visible_blocks: torch.Tensor


def _as_host_offsets(cu_seqlens_q) -> torch.Tensor:
    offsets = torch.as_tensor(cu_seqlens_q, dtype=torch.int64)
    if offsets.device.type != "cpu" or offsets.ndim != 1 or offsets.numel() < 2:
        raise ValueError("cu_seqlens_q must be a host [B + 1] sequence")
    return offsets


def row_metadata(cu_seqlens_q, seq_lens: torch.Tensor) -> RowMetadata:
    """Compute every row array on ``seq_lens.device`` without reading it back.

    ``cu_seqlens_q`` is the host copy (tensor or sequence); ``seq_lens`` stays
    on the device, so this is also the reference for a prepare kernel.
    """

    offsets = _as_host_offsets(cu_seqlens_q)
    rows = int(offsets[-1])
    device = seq_lens.device
    q_lens = offsets.diff().to(device)
    request = torch.repeat_interleave(
        torch.arange(q_lens.numel(), device=device), q_lens, output_size=rows
    )
    start = offsets[:-1].to(device)
    position = (
        seq_lens.long()[request]
        - q_lens[request]
        + torch.arange(rows, device=device)
        - start[request]
    )
    return RowMetadata(
        request=request.to(torch.int32),
        position=position.to(torch.int32),
        kv_len=(position + 1).to(torch.int32),
        local_valid=(position % BLOCK_SIZE + 1).to(torch.int32),
        visible_blocks=(position // BLOCK_SIZE + 1).to(torch.int32),
    )


def _pages(tokens: int) -> int:
    return (tokens + PAGE_SIZE - 1) // PAGE_SIZE


def _cumulative(lengths: Sequence[int]) -> list[int]:
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return offsets


@dataclass
class StepMetadata:
    """One step's request metadata plus the host page allocator behind it.

    ``q_lens``/``kv_lens`` are host mirrors for test-side generators and
    oracles; kernels under test receive only ``cu_seqlens_q`` and
    ``cu_seqlens_k_host`` on the host.
    """

    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    cu_seqlens_q: torch.Tensor
    cu_seqlens_q_device: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cu_seqlens_k_host: torch.Tensor
    seq_lens: torch.Tensor
    page_table: torch.Tensor
    rows: RowMetadata
    num_pages: int
    scratch_page: int
    page_mode: str
    seed: int
    _host_table: torch.Tensor = field(repr=False)
    _free_pages: list[int] = field(repr=False)

    @property
    def batch_size(self) -> int:
        return len(self.q_lens)

    @property
    def total_q(self) -> int:
        return int(self.cu_seqlens_q[-1])

    @property
    def max_pages(self) -> int:
        return int(self.page_table.shape[1])

    @property
    def max_kv_len(self) -> int:
        """Capacity in tokens: the page-table width times the page size."""

        return self.max_pages * PAGE_SIZE

    @property
    def total_kv(self) -> int:
        return sum(self.kv_lens)

    @property
    def live_page_ids(self) -> torch.Tensor:
        """Distinct physical pages that hold live tokens (host int64)."""

        ids = [
            self._host_table[b, : _pages(kv)] for b, kv in enumerate(self.kv_lens)
        ]
        return torch.unique(torch.cat(ids).long())

    def host_page_table(self) -> torch.Tensor:
        return self._host_table.clone()

    def grow(self, kv_lens: Sequence[int]) -> torch.Tensor:
        """Advance every request to new KV lengths in place; return the new pages.

        Query lengths and the page-table width (the plan signature) stay fixed.
        Pages crossed by the growth come from the free list and are written
        into the same device page table, so captured graphs see them; callers
        fill them through the caches' ``fill_pages``.
        """

        kv_lens = tuple(int(k) for k in kv_lens)
        new_pages = []
        if len(kv_lens) != self.batch_size:
            raise ValueError("grow() needs one KV length per request")
        for b, (q_len, old, new) in enumerate(zip(self.q_lens, self.kv_lens, kv_lens)):
            if new < max(q_len, 1) or new > self.max_kv_len:
                raise ValueError(f"request {b}: KV length {new} outside [q, capacity]")
            for page in range(_pages(old), _pages(new)):
                if not self._free_pages:
                    raise RuntimeError("page pool exhausted")
                self._host_table[b, page] = self._free_pages.pop(0)
                new_pages.append(int(self._host_table[b, page]))
        self.kv_lens = kv_lens
        self.page_table.copy_(self._host_table)
        self.seq_lens.copy_(torch.tensor(kv_lens, dtype=torch.int32))
        self.cu_seqlens_k_host.copy_(torch.tensor(_cumulative(kv_lens), dtype=torch.int32))
        self.cu_seqlens_k.copy_(self.cu_seqlens_k_host)
        rows = row_metadata(self.cu_seqlens_q, self.seq_lens)
        for name in ("request", "position", "kv_len", "local_valid", "visible_blocks"):
            getattr(self.rows, name).copy_(getattr(rows, name))
        return torch.tensor(new_pages, dtype=torch.int64)


def _assign_pages(
    page_counts: Sequence[int],
    *,
    page_mode: str,
    shared_prefix_pages: int,
    pool_factor: float,
    min_pool_pages: int,
    generator: torch.Generator,
) -> tuple[list[list[int]], int, int, list[int]]:
    """Return per-request physical pages, pool size, scratch page, free list."""

    shared = 0
    duplicate_first = False
    if page_mode == "shared_prefix":
        sharers = [n for n in page_counts if n > 1]
        if len(sharers) > 1:
            # Shared pages are complete prefix pages of every sharing request.
            shared = min(shared_prefix_pages, min(n - 1 for n in sharers))
        elif len(page_counts) == 1 and page_counts[0] >= 3:
            # One request: logical page 1 reuses logical page 0's physical page.
            duplicate_first = True
    unique = sum(page_counts) - shared * (sum(n > 1 for n in page_counts) - 1)
    unique -= int(duplicate_first)
    pool = max(math.ceil(pool_factor * unique), unique + 1, min_pool_pages)
    if page_mode == "contiguous":
        order = list(range(pool))
    elif page_mode == "gapped":
        chosen = torch.randperm(pool, generator=generator)[: unique + 1].sort().values
        rest = torch.ones(pool, dtype=torch.bool)
        rest[chosen] = False
        order = chosen.tolist() + torch.nonzero(rest).flatten().tolist()
    else:
        order = torch.randperm(pool, generator=generator).tolist()
    cursor = 0
    common: list[int] = []
    assigned = []
    for count in page_counts:
        if shared and count > 1:
            if not common:
                common = order[cursor : cursor + shared]
                cursor += shared
            private = order[cursor : cursor + count - shared]
            cursor += count - shared
            assigned.append(common + private)
        elif duplicate_first:
            pages = order[cursor : cursor + count - 1]
            cursor += count - 1
            assigned.append(pages[:1] + pages[:1] + pages[1:])
        else:
            assigned.append(order[cursor : cursor + count])
            cursor += count
    scratch = order[cursor]
    return assigned, pool, scratch, order[cursor + 1 :]


def make_step(
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
    *,
    device: torch.device | str = "cuda",
    page_mode: str = "permuted",
    pool_factor: float = DEFAULT_POOL_FACTOR,
    min_pool_pages: int = DEFAULT_MIN_POOL_PAGES,
    max_kv_len: int | None = None,
    shared_prefix_pages: int = DEFAULT_SHARED_PREFIX_PAGES,
    seed: int = 0,
) -> StepMetadata:
    """Build one step's request metadata.

    ``page_mode``: ``permuted`` (disjoint pages at random pool positions),
    ``shared_prefix`` (requests share their first complete pages; a single
    request maps logical page 1 to page 0's physical page), ``gapped``
    (ascending physical pages with holes) or ``contiguous`` (consecutive
    pages, request by request from page 0: the layout today's flat and bs=1
    entries assume). ``max_kv_len`` sets the capacity, i.e. the page-table
    width, and defaults to the longest request.
    """

    q_lens = tuple(int(q) for q in q_lens)
    kv_lens = tuple(int(k) for k in kv_lens)
    if not q_lens or len(q_lens) != len(kv_lens):
        raise ValueError("need one query and one KV length per request")
    if any(k < 1 or k > MAX_KV_LEN or not 0 <= q <= k for q, k in zip(q_lens, kv_lens)):
        raise ValueError(f"each request needs 0 <= q <= kv and 1 <= kv <= {MAX_KV_LEN}")
    if page_mode not in PAGE_MODES:
        raise ValueError(f"page_mode must be one of {PAGE_MODES}")
    capacity = max(kv_lens) if max_kv_len is None else int(max_kv_len)
    if capacity < max(kv_lens) or capacity > MAX_KV_LEN:
        raise ValueError("max_kv_len must cover every request and stay <= 1M")
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    counts = [_pages(k) for k in kv_lens]
    assigned, pool, scratch, free = _assign_pages(
        counts,
        page_mode=page_mode,
        shared_prefix_pages=shared_prefix_pages,
        pool_factor=pool_factor,
        min_pool_pages=min_pool_pages,
        generator=generator,
    )
    table = torch.full((len(q_lens), _pages(capacity)), scratch, dtype=torch.int32)
    for b, pages in enumerate(assigned):
        table[b, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
    cu_q = torch.tensor(_cumulative(q_lens), dtype=torch.int32)
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    return StepMetadata(
        q_lens=q_lens,
        kv_lens=kv_lens,
        cu_seqlens_q=cu_q,
        cu_seqlens_q_device=cu_q.to(device),
        cu_seqlens_k=torch.tensor(_cumulative(kv_lens), dtype=torch.int32, device=device),
        cu_seqlens_k_host=torch.tensor(_cumulative(kv_lens), dtype=torch.int32),
        seq_lens=seq_lens,
        page_table=table.to(device),
        rows=row_metadata(cu_q, seq_lens),
        num_pages=pool,
        scratch_page=scratch,
        page_mode=page_mode,
        seed=seed,
        _host_table=table,
        _free_pages=free,
    )


__all__ = [
    "BLOCK_SIZE",
    "BLOCKS_PER_PAGE",
    "MAX_KV_LEN",
    "PAGE_MODES",
    "PAGE_SIZE",
    "RowMetadata",
    "StepMetadata",
    "TOPK_CAPACITY",
    "make_step",
    "row_metadata",
]
