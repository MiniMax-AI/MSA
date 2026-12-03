"""Independent TP1 decode inputs and FP32 reference used by wrapper tests."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from inference.msa_v2.common.device_limits import DeviceLimits, device_limits

HEAD_DIM = 256
HEAD_DIM_V = 192
VALUE_OFFSET = HEAD_DIM - HEAD_DIM_V
PAGE_SIZE = 128
SPARSE_BLOCK_SIZE = 16
BLOCKS_PER_PAGE = PAGE_SIZE // SPARSE_BLOCK_SIZE
TOPK_CAPACITY = 128


@dataclass(frozen=True)
class Tp1Inputs:
    q: torch.Tensor
    paged_kv: torch.Tensor
    topk_indices: torch.Tensor
    topk_length: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    q_len_per_req: int
    sm_scale: float


def expected_variant(
    batch_size: int, q_len_per_req: int, limits: DeviceLimits | None = None
) -> int:
    """Return the decode variant code of the frozen scheduling policy without
    consulting the production policy.

    ``limits`` is the occupancy record of the plan's device and defaults to
    the current CUDA device's.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if q_len_per_req not in (8, 16):
        raise ValueError("q_len_per_req must be 8 or 16")
    if limits is None:
        limits = device_limits(torch.device("cuda"))
    # The widest (KV splits, head groups) whose clusters of ``splits`` CTAs
    # the device keeps resident at once, within the tier's row cap; head
    # groups add 16 per extra group to the key.
    rows = batch_size * q_len_per_req
    for splits, groups, max_rows in ((4, 4, 8), (4, 2, rows), (2, 2, 32), (2, 1, 74)):
        if rows <= max_rows and rows * groups <= limits.clusters[splits]:
            return splits + 16 * (groups - 1)
    sm_count = limits.sm_count
    # More than one wave of unsplit rows: the multi-row variant of this
    # device's SM count and of the smaller row order (1024 or 2048 rows) that
    # holds the plan (key row order + SMs).
    if rows > sm_count:
        for order_rows in (1024, 2048):
            if rows <= order_rows:
                return order_rows + sm_count
    return 1


def _unordered_history(
    local_block: int, count: int, row: int, offset: int = 0
) -> list[int]:
    """Build unique causal history and deliberately avoid sorted order."""

    if count == 0:
        return []
    # count <= local_block keeps consecutive picks distinct, and an offset
    # below local_block keeps every pick strictly before the local block.
    offset %= local_block
    history = [(index * local_block + offset) // count for index in range(count)]
    assert len(set(history)) == count
    assert all(block < local_block for block in history)
    if count > 1:
        # A nonzero cyclic rotation of a strictly increasing sequence has a
        # descent. This is deterministic and does not privilege sorted TopK.
        shift = 1 + row % (count - 1)
        history = history[shift:] + history[:shift]
        assert history != sorted(history)
    return history


def make_tp1_inputs(
    q_len_per_req: int,
    *,
    device: torch.device,
    batch_size: int = 3,
    sm_scale: float = 1.0 / 16.0,
    compact: bool = False,
) -> Tp1Inputs:
    """Create ragged decode inputs with permuted/shared physical pages."""

    if q_len_per_req not in (8, 16):
        raise ValueError("q_len_per_req must be 8 or 16")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    total_q = batch_size * q_len_per_req
    if compact:
        # Bound the large-batch CUDA Graph matrix while retaining ragged page
        # counts and both partial- and full-local-block query positions.
        seq_lens = tuple(
            384 + 128 * (batch_idx % 3) + (8 if batch_idx % 2 else 0)
            for batch_idx in range(batch_size)
        )
        live_pattern = (0, 1, 8, 9, 16, 17, 2, 4)
    else:
        seq_lens = tuple(
            4096 + 256 * batch_idx + (8 if batch_idx % 2 else 0)
            for batch_idx in range(batch_size)
        )
        # B=1/q8 alone contains empty, singleton, capacity-1 and capacity rows.
        # Longer batches add the split-step boundaries used by the kernels.
        live_pattern = (0, 1, 127, 128, 8, 9, 16, 17, 64)
    seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    max_pages = (int(seq_lens_cpu.max()) + PAGE_SIZE - 1) // PAGE_SIZE
    physical_pages = batch_size * max_pages
    page_generator = torch.Generator(device="cpu").manual_seed(
        901 + 17 * batch_size + q_len_per_req
    )
    physical_order = torch.randperm(physical_pages, generator=page_generator)
    shared_pages = min(4, max_pages)
    common = physical_order[:shared_pages]
    cursor = shared_pages
    page_rows = []
    for _ in range(batch_size):
        private_count = max_pages - shared_pages
        private = physical_order[cursor : cursor + private_count]
        cursor += private_count
        page_rows.append(torch.cat((common, private)))
    page_table_cpu = torch.stack(page_rows).to(torch.int32)

    topk_cpu = torch.full(
        (1, total_q, TOPK_CAPACITY),
        -1,
        dtype=torch.int32,
    )
    topk_length_cpu = torch.empty((1, total_q), dtype=torch.int32)
    for batch_idx in range(batch_size):
        seq_len = int(seq_lens_cpu[batch_idx])
        for q_idx in range(q_len_per_req):
            row = batch_idx * q_len_per_req + q_idx
            query_position = seq_len - q_len_per_req + q_idx
            local_block = query_position // SPARSE_BLOCK_SIZE
            live = live_pattern[row % len(live_pattern)]
            topk_length_cpu[0, row] = live
            if live == 0:
                continue
            history = _unordered_history(local_block, live - 1, row)
            selected = history + [local_block]
            topk_cpu[0, row, :live] = torch.tensor(selected, dtype=torch.int32)

    generator = torch.Generator(device="cpu").manual_seed(1701 + q_len_per_req)
    q_cpu = torch.randn(
        (total_q, 128, HEAD_DIM),
        generator=generator,
        dtype=torch.float32,
    ).mul_(0.25)
    kv_cpu = torch.randn(
        (physical_pages, 1, PAGE_SIZE, HEAD_DIM),
        generator=generator,
        dtype=torch.float32,
    ).mul_(0.25)

    # Force multiple non-identity lazy-rebase corrections in the longest row.
    stress_row = int(topk_length_cpu[0].argmax())
    stress_live = int(topk_length_cpu[0, stress_row])
    stress_batch = stress_row // q_len_per_req
    stress_steps = (stress_live + 7) // 8
    q_cpu[stress_row, :, :4] = 16.0
    for slot in range(stress_live):
        logical_block = int(topk_cpu[0, stress_row, slot])
        logical_page, block_in_page = divmod(logical_block, BLOCKS_PER_PAGE)
        physical_page = int(page_table_cpu[stress_batch, logical_page])
        block_start = block_in_page * SPARSE_BLOCK_SIZE
        source_step = slot // 8
        execution_step = 0 if source_step == stress_steps - 1 else source_step + 1
        key_level = float(1 + 4 * execution_step)
        kv_cpu[
            physical_page,
            0,
            block_start : block_start + SPARSE_BLOCK_SIZE,
            :4,
        ] = key_level

    return Tp1Inputs(
        q=q_cpu.to(device=device, dtype=torch.float8_e4m3fn),
        paged_kv=kv_cpu.to(device=device, dtype=torch.float8_e4m3fn),
        topk_indices=topk_cpu.to(device),
        topk_length=topk_length_cpu.to(device),
        page_table=page_table_cpu.to(device),
        seq_lens=seq_lens_cpu.to(device),
        q_len_per_req=q_len_per_req,
        sm_scale=sm_scale,
    )


def make_tp1_layer(
    inputs: Tp1Inputs,
    layer: int,
    *,
    page_table: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    extra_pages: int = 0,
) -> Tp1Inputs:
    """Derive another layer of one decode step with its own TopK, Q and KV.

    Request metadata defaults to the base step's. Each TopK row keeps a live
    count taken from the base rows rotated by ``layer`` and selects a
    different unique, unordered causal history with the local block last.
    ``extra_pages`` appends unreferenced physical pages, so layers may also
    differ in KV capacity.
    """

    page_table = inputs.page_table if page_table is None else page_table
    seq_lens = inputs.seq_lens if seq_lens is None else seq_lens
    q_len_per_req = inputs.q_len_per_req
    total_q = inputs.q.shape[0]
    seq_lens_cpu = seq_lens.cpu().tolist()
    base_lengths = inputs.topk_length.cpu()[0].tolist()
    topk_cpu = torch.full((1, total_q, TOPK_CAPACITY), -1, dtype=torch.int32)
    topk_length_cpu = torch.empty((1, total_q), dtype=torch.int32)
    for row in range(total_q):
        batch_idx = row // q_len_per_req
        query_position = seq_lens_cpu[batch_idx] - q_len_per_req + row % q_len_per_req
        local_block = query_position // SPARSE_BLOCK_SIZE
        live = min(base_lengths[(row + layer) % total_q], local_block + 1)
        topk_length_cpu[0, row] = live
        if live == 0:
            continue
        history = _unordered_history(local_block, live - 1, row + layer, layer)
        topk_cpu[0, row, :live] = torch.tensor(
            history + [local_block], dtype=torch.int32
        )

    device = inputs.q.device
    generator = torch.Generator(device=device).manual_seed(4099 + 131 * layer)
    q = torch.randn(tuple(inputs.q.shape), generator=generator, device=device)
    kv = torch.randn(
        (inputs.paged_kv.shape[0] + extra_pages, *inputs.paged_kv.shape[1:]),
        generator=generator,
        device=device,
    )
    return Tp1Inputs(
        q=q.mul_(0.25).to(torch.float8_e4m3fn),
        paged_kv=kv.mul_(0.25).to(torch.float8_e4m3fn),
        topk_indices=topk_cpu.to(device),
        topk_length=topk_length_cpu.to(device),
        page_table=page_table,
        seq_lens=seq_lens,
        q_len_per_req=q_len_per_req,
        sm_scale=inputs.sm_scale,
    )


def assert_topk_contract(inputs: Tp1Inputs) -> None:
    """Check unique unordered history and local-last for every live row."""

    total_q = inputs.q.shape[0]
    for row in range(total_q):
        batch_idx = row // inputs.q_len_per_req
        query_position = (
            int(inputs.seq_lens[batch_idx])
            - inputs.q_len_per_req
            + row % inputs.q_len_per_req
        )
        local_block = query_position // SPARSE_BLOCK_SIZE
        live = int(inputs.topk_length[0, row])
        selected = inputs.topk_indices[0, row, :live].cpu().tolist()
        assert len(selected) == len(set(selected))
        if not selected:
            continue
        assert selected[-1] == local_block
        assert all(block < local_block for block in selected[:-1])
        if len(selected) > 2:
            assert selected[:-1] != sorted(selected[:-1])


def tp1_decode_reference(inputs: Tp1Inputs) -> torch.Tensor:
    """Compute the logical-page contract without using planned metadata."""

    total_q = inputs.q.shape[0]
    out = torch.zeros(
        (total_q, 128, HEAD_DIM_V),
        dtype=torch.float32,
        device=inputs.q.device,
    )
    previous_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        for row in range(total_q):
            live = int(inputs.topk_length[0, row])
            if live == 0:
                continue
            batch_idx = row // inputs.q_len_per_req
            query_position = (
                int(inputs.seq_lens[batch_idx])
                - inputs.q_len_per_req
                + row % inputs.q_len_per_req
            )
            token_chunks = []
            for slot in range(live):
                logical_block = int(inputs.topk_indices[0, row, slot])
                logical_page, block_in_page = divmod(logical_block, BLOCKS_PER_PAGE)
                physical_page = int(inputs.page_table[batch_idx, logical_page])
                start = block_in_page * SPARSE_BLOCK_SIZE
                block = inputs.paged_kv[
                    physical_page,
                    0,
                    start : start + SPARSE_BLOCK_SIZE,
                ]
                if slot + 1 == live:
                    valid = query_position % SPARSE_BLOCK_SIZE + 1
                    block = block[:valid]
                token_chunks.append(block)
            kv = torch.cat(token_chunks, dim=0).float()
            q = inputs.q[row].float()
            scores = torch.einsum("hd,nd->hn", q, kv) * inputs.sm_scale
            probability = torch.softmax(scores, dim=-1)
            out[row] = probability @ kv[:, VALUE_OFFSET:]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_cuda_tf32
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32
    return out.to(torch.bfloat16)


def assert_tp1_decode_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Apply the frozen TP1 full-output error contract."""

    actual_f = actual.float()
    expected_f = expected.float()
    assert torch.isfinite(actual_f).all()
    error = (actual_f - expected_f).abs()
    torch.testing.assert_close(actual_f, expected_f, atol=0.125, rtol=0.0625)
    assert float(error.mean()) <= 0.004
    assert float((error > 0.015625).float().mean()) <= 0.0125


@dataclass(frozen=True)
class Tp1RowInputs:
    """One decode-family launch over rows of requests with any query counts."""

    q: torch.Tensor
    kv_pool: torch.Tensor
    topk_indices: torch.Tensor
    topk_length: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    sm_scale: float


# Live TopK counts cycled over the rows (clipped to each row's visible
# blocks): empty, single local block, step boundaries and full capacity.
_ROW_LIVE_PATTERN = (0, 1, 2, 7, 8, 9, 17, 64, 127, 128, TOPK_CAPACITY + 1)


def make_tp1_row_inputs(
    q_lens: list[int],
    seq_lens: list[int],
    *,
    device: torch.device,
    seed: int = 0,
    page_stride: int = PAGE_SIZE * HEAD_DIM,
    kv_offset: int = 0,
    shared_pages: int = 2,
    full_topk: bool = False,
    stale_nan: bool = False,
    sm_scale: float = 1.0 / 16.0,
) -> Tp1RowInputs:
    """Requests of any query count (0 allowed) and KV length (>= its queries).

    Physical pages are a random permutation of a pool twice the live size,
    the first ``shared_pages`` logical pages of every request alias the same
    physical pages (complete prefix pages only: a last page is never shared),
    and unused page-table columns hold poison. The page pool
    is a ``[pages, 128, 256]`` view of a byte buffer with ``page_stride``
    bytes per page starting at ``kv_offset`` (a component view when the
    stride exceeds one page); every byte of the buffer, padding included, is
    random. Each row selects ``min(visible blocks, 128)`` blocks with
    ``full_topk``, otherwise a count cycled from ``_ROW_LIVE_PATTERN``: unique
    unordered history, the local block last, poison in the padding.
    ``stale_nan`` keeps physical page 0 out of the live set and fills every
    byte the launch must not use with the E4M3 NaN byte: pages outside the
    live set, the other components of every page row, and the tokens past
    each request's KV length on its last page. Any such byte that reaches
    the output (a stale-page gather, or 0 x NaN in PV) turns it non-finite.
    """

    assert len(q_lens) == len(seq_lens) and q_lens
    assert all(0 <= q <= kv and kv >= 1 for q, kv in zip(q_lens, seq_lens))
    generator = torch.Generator(device="cpu").manual_seed(7919 + seed)
    batch = len(q_lens)
    pages_per_request = [(kv + PAGE_SIZE - 1) // PAGE_SIZE for kv in seq_lens]
    max_pages = max(pages_per_request)
    shared = max(min(shared_pages, min(pages_per_request) - 1), 0)
    live_pages = shared + sum(pages - shared for pages in pages_per_request)
    pool_pages = 2 * live_pages + 1
    physical = torch.randperm(pool_pages, generator=generator).to(torch.int32)
    if stale_nan:
        physical = physical[physical != 0]
    page_table = torch.full((batch, max_pages), -(2**30), dtype=torch.int32)
    cursor = shared
    for request, pages in enumerate(pages_per_request):
        page_table[request, :shared] = physical[:shared]
        private = pages - shared
        page_table[request, shared:pages] = physical[cursor : cursor + private]
        cursor += private

    cu_q = [0]
    for q in q_lens:
        cu_q.append(cu_q[-1] + q)
    total_rows = cu_q[-1]
    topk = torch.empty((1, total_rows, TOPK_CAPACITY), dtype=torch.int32)
    poison = torch.where(
        torch.arange(TOPK_CAPACITY) % 2 == 0,
        torch.tensor(1_000_000, dtype=torch.int32),
        torch.tensor(-1_000_000, dtype=torch.int32),
    )
    topk[0] = poison
    topk_length = torch.empty((1, total_rows), dtype=torch.int32)
    for request, (q_len, kv_len) in enumerate(zip(q_lens, seq_lens)):
        for i in range(q_len):
            row = cu_q[request] + i
            position = kv_len - q_len + i
            visible = position // SPARSE_BLOCK_SIZE + 1
            cap = min(visible, TOPK_CAPACITY)
            live = cap if full_topk else min(
                _ROW_LIVE_PATTERN[(row + seed) % len(_ROW_LIVE_PATTERN)], cap
            )
            topk_length[0, row] = live
            if live == 0:
                continue
            history = torch.randperm(visible - 1, generator=generator)[: live - 1]
            topk[0, row, : live - 1] = history.to(torch.int32)
            topk[0, row, live - 1] = visible - 1

    assert page_stride >= PAGE_SIZE * HEAD_DIM and page_stride % 16 == 0
    assert kv_offset % 16 == 0 and kv_offset + PAGE_SIZE * HEAD_DIM <= page_stride
    device_generator = torch.Generator(device=device).manual_seed(104729 + seed)
    storage = (
        torch.randn(
            (pool_pages * page_stride,), generator=device_generator, device=device
        )
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    if stale_nan:
        nan_byte = 0x7F
        page_rows = storage.view(torch.uint8).view(pool_pages, page_stride)
        live_mask = torch.zeros(pool_pages, dtype=torch.bool)
        live_mask[page_table[page_table >= 0].long()] = True
        page_rows[(~live_mask).to(device)] = nan_byte
        page_rows[:, :kv_offset] = nan_byte
        page_rows[:, kv_offset + PAGE_SIZE * HEAD_DIM :] = nan_byte
        for request, kv_len in enumerate(seq_lens):
            tail = kv_len % PAGE_SIZE
            if tail:
                last_page = int(page_table[request, (kv_len - 1) // PAGE_SIZE])
                begin = kv_offset + tail * HEAD_DIM
                page_rows[last_page, begin : kv_offset + PAGE_SIZE * HEAD_DIM] = nan_byte
    kv_pool = torch.as_strided(
        storage,
        (pool_pages, PAGE_SIZE, HEAD_DIM),
        (page_stride, HEAD_DIM, 1),
        storage_offset=kv_offset,
    )
    q = torch.randn(
        (total_rows, 128, HEAD_DIM), generator=device_generator, device=device
    ).mul_(0.25)
    # Every third row sees 16x larger scores, forcing lazy-rebase corrections.
    q[::3] *= 16.0
    return Tp1RowInputs(
        q=q.to(torch.float8_e4m3fn),
        kv_pool=kv_pool,
        topk_indices=topk.to(device),
        topk_length=topk_length.to(device),
        page_table=page_table.to(device),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32),
        sm_scale=sm_scale,
    )


def tp1_row_reference(inputs: Tp1RowInputs, rows_per_chunk: int = 64) -> torch.Tensor:
    """FP32 reference of every row from logical TopK, page table and lengths."""

    total_rows = inputs.q.shape[0]
    device = inputs.q.device
    cu_q = inputs.cu_seqlens_q.tolist()
    seq_lens = inputs.seq_lens.cpu().tolist()
    row_request = []
    row_position = []
    for request in range(len(seq_lens)):
        q_len = cu_q[request + 1] - cu_q[request]
        for i in range(q_len):
            row_request.append(request)
            row_position.append(seq_lens[request] - q_len + i)
    row_request = torch.tensor(row_request, dtype=torch.int64, device=device)
    local_valid = (
        torch.tensor(row_position, dtype=torch.int64, device=device)
        % SPARSE_BLOCK_SIZE
        + 1
    )
    lengths = inputs.topk_length[0].to(torch.int64)
    slots = torch.arange(TOPK_CAPACITY, device=device)
    tokens_in_block = torch.arange(SPARSE_BLOCK_SIZE, device=device)
    pool_bytes = inputs.kv_pool.view(torch.uint8)
    out = torch.zeros((total_rows, 128, HEAD_DIM_V), dtype=torch.float32, device=device)
    previous_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for begin in range(0, total_rows, rows_per_chunk):
            end = min(begin + rows_per_chunk, total_rows)
            live = slots[None, :] < lengths[begin:end, None]
            blocks = torch.where(
                live, inputs.topk_indices[0, begin:end].to(torch.int64), 0
            )
            tokens = blocks[:, :, None] * SPARSE_BLOCK_SIZE + tokens_in_block
            pages = inputs.page_table.to(torch.int64)[
                row_request[begin:end, None, None], tokens // PAGE_SIZE
            ]
            kv = (
                pool_bytes[pages, tokens % PAGE_SIZE]
                .view(torch.float8_e4m3fn)
                .float()
                .reshape(end - begin, TOPK_CAPACITY * SPARSE_BLOCK_SIZE, HEAD_DIM)
            )
            last = slots[None, :] == (lengths[begin:end, None] - 1)
            valid = live[:, :, None] & (
                ~last[:, :, None]
                | (tokens_in_block[None, None, :] < local_valid[begin:end, None, None])
            )
            valid = valid.reshape(end - begin, 1, -1)
            # Invisible tokens take no part (their bytes may be stale NaN).
            kv = kv.masked_fill(~valid.transpose(1, 2), 0.0)
            scores = torch.bmm(
                inputs.q[begin:end].float(), kv.transpose(1, 2)
            ) * inputs.sm_scale
            scores = scores.masked_fill(~valid, float("-inf"))
            probability = torch.softmax(scores, dim=-1).nan_to_num_(0.0)
            out[begin:end] = torch.bmm(probability, kv[:, :, VALUE_OFFSET:])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_cuda_tf32
    return out.to(torch.bfloat16)
