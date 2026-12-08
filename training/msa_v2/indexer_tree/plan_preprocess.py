"""Device-side validation and sparse metadata construction for Func plans."""

import cutlass
import cutlass.cute as cute
from cutlass.utils import SmemAllocator
from cuda.bindings import driver as cuda

BLOCK_SIZE = 16
K_TILE = 128
# Compact KI: one MMA tile reads 128 centers covering 512 tokens.
COMPACT_K_TILE = 512
Q_TILE = 16
MAX_K_LEN = 1 << 20


def _tile_masks(k_tile: int) -> tuple[int, int]:
    """Blocks per K tile and the int32 bit pattern of a fully visible tile."""
    blocks = k_tile // BLOCK_SIZE
    full = (1 << blocks) - 1
    return blocks, full - (1 << 32) if full >= 1 << 31 else full


class TreePlanValidate:
    threads = 128

    @cute.jit
    def __call__(
        self,
        m_func: cute.Tensor,
        m_local: cute.Tensor | None,
        m_positions: cute.Tensor,
        m_visible: cute.Tensor,
        m_counts: cute.Tensor,
        m_summary: cute.Tensor,
        m_cu_q: cute.Tensor,
        m_cu_k: cute.Tensor,
        m_batches: cute.Tensor,
        m_queries: cute.Tensor,
        k_len: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            m_func,
            m_local,
            m_positions,
            m_visible,
            m_counts,
            m_summary,
            m_cu_q,
            m_cu_k,
            m_batches,
            m_queries,
            k_len,
        ).launch(
            grid=(cute.ceil_div(m_visible.shape[0], self.threads), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        m_func: cute.Tensor,
        m_local: cute.Tensor | None,
        m_positions: cute.Tensor,
        m_visible: cute.Tensor,
        m_counts: cute.Tensor,
        m_summary: cute.Tensor,
        m_cu_q: cute.Tensor,
        m_cu_k: cute.Tensor,
        m_batches: cute.Tensor,
        m_queries: cute.Tensor,
        k_len: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        q = bid * self.threads + tid
        q_len = m_visible.shape[0]
        if q < q_len:
            position = k_len - q_len + q
            if cutlass.const_expr(m_local is not None):
                position = m_local[q]
            m_positions[q] = position
            error = cutlass.Int32(0)
            if position < 0 or position >= k_len:
                error = 1
            union_end = cutlass.Int32(0)
            previous = cutlass.Int32(0)
            total = cutlass.Int32(0)
            has_local = cutlass.Boolean(False)
            for interval in cutlass.range((m_func.shape[0] + 1) // 2):
                begin = cutlass.Int32(0)
                if interval > 0:
                    begin = m_func[(2 * interval - 1, q)]
                end = m_func[(2 * interval, q)]
                if begin < 0 or end < 0 or begin > k_len or end > k_len:
                    if error == 0:
                        error = 2
                if begin > end and error == 0:
                    error = 3
                if end > begin:
                    if begin < previous and error == 0:
                        error = 4
                    if begin % BLOCK_SIZE != 0 and error == 0:
                        error = 5
                    if end % BLOCK_SIZE != 0 and end != position + 1 and error == 0:
                        error = 6
                    if end > position + 1 and error == 0:
                        error = 7
                    total += max(end - max(begin, union_end), 0)
                    union_end = max(union_end, end)
                    previous = begin
                    has_local = has_local or (begin <= position and end == position + 1)
            m_visible[q] = total
            m_counts[q] = cute.ceil_div(total, BLOCK_SIZE)
            if not has_local and error == 0:
                error = 8
            cute.arch.atomic_max(m_summary.iterator, error)
            cute.arch.atomic_max(
                m_summary.iterator + 1, cute.ceil_div(total, BLOCK_SIZE)
            )
        if q < m_queries.shape[0]:
            m_batches[q] = 0
            m_queries[q] = q * Q_TILE
        if q == 0:
            m_cu_q[0], m_cu_q[1] = 0, q_len
            m_cu_k[0], m_cu_k[1] = 0, k_len


class TreePlanBlocks:
    threads = 256

    def __init__(self, k_tile: int = K_TILE):
        self.k_tile = k_tile
        self.blocks_per_tile, _ = _tile_masks(k_tile)

    @cute.jit
    def __call__(
        self,
        m_func: cute.Tensor,
        m_masks: cute.Tensor,
        m_candidates: cute.Tensor | None,
        m_bases: cute.Tensor | None,
        stream: cuda.CUstream,
    ):
        width = m_masks.shape[1]
        if cutlass.const_expr(m_candidates is not None):
            width = max(width, m_candidates.shape[1])
        self.kernel(m_func, m_masks, m_candidates, m_bases, width).launch(
            grid=(
                cute.ceil_div(cutlass.Int64(m_masks.shape[0]) * width, self.threads).to(
                    cutlass.Int32
                ),
                1,
                1,
            ),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        m_func: cute.Tensor,
        m_masks: cute.Tensor,
        m_candidates: cute.Tensor | None,
        m_bases: cute.Tensor | None,
        width: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        flat = cutlass.Int64(bid) * self.threads + tid
        q = (flat // width).to(cutlass.Int32)
        slot = (flat % width).to(cutlass.Int32)
        if q < m_masks.shape[0]:
            mask = cutlass.Int32(0)
            candidate = cutlass.Int32(-1)
            rank = cutlass.Int32(0)
            # Visible blocks before tile `slot`: its first compact candidate slot.
            base = cutlass.Int32(0)
            union_end = cutlass.Int32(0)
            for interval in cutlass.range((m_func.shape[0] + 1) // 2):
                begin = cutlass.Int32(0)
                if interval > 0:
                    begin = m_func[(2 * interval - 1, q)]
                end = m_func[(2 * interval, q)]
                if end > begin:
                    bpt = self.blocks_per_tile
                    lo = min(max(begin // BLOCK_SIZE - slot * bpt, 0), bpt)
                    hi = min(max(cute.ceil_div(end, BLOCK_SIZE) - slot * bpt, 0), bpt)
                    # 64-bit shifts: a 512-token tile has 32 blocks.
                    bits = ((cutlass.Int64(1) << cutlass.Int64(hi)) - 1) ^ (
                        (cutlass.Int64(1) << cutlass.Int64(lo)) - 1
                    )
                    mask |= bits.to(cutlass.Int32)
                    if cutlass.const_expr(m_candidates is not None):
                        first = max(begin // BLOCK_SIZE, union_end)
                        last = cute.ceil_div(end, BLOCK_SIZE)
                        count = max(last - first, 0)
                        if slot >= rank and slot < rank + count:
                            candidate = first + slot - rank
                        rank += count
                        base += max(min(last, slot * self.blocks_per_tile) - first, 0)
                        union_end = max(union_end, last)
            if slot < m_masks.shape[1]:
                m_masks[(q, slot)] = mask
            if cutlass.const_expr(m_candidates is not None):
                if slot < m_candidates.shape[1]:
                    m_candidates[(q, slot)] = candidate
            if cutlass.const_expr(m_bases is not None):
                if slot < m_bases.shape[1]:
                    m_bases[(q, slot)] = base


class TreePlanSchedule:
    def __init__(self, k_tile: int = K_TILE):
        self.k_tile = k_tile
        _, self.full_mask = _tile_masks(k_tile)

    @cute.jit
    def __call__(
        self,
        m_masks: cute.Tensor,
        m_positions: cute.Tensor,
        m_indices: cute.Tensor,
        m_counts: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(m_masks, m_positions, m_indices, m_counts).launch(
            grid=(m_indices.shape[0], 1, 1), block=(32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        m_masks: cute.Tensor,
        m_positions: cute.Tensor,
        m_indices: cute.Tensor,
        m_counts: cute.Tensor,
    ):
        lane, _, _ = cute.arch.thread_idx()
        cluster, _, _ = cute.arch.block_idx()
        # Like FlexAttention's _dense_to_ordered, retain active IDs in ascending
        # order. Full/partial lists share the existing full-prefix plan ABI.
        s_partial = SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout(MAX_K_LEN // K_TILE), byte_alignment=16
        )
        full_count = cutlass.Int32(0)
        partial_count = cutlass.Int32(0)
        for base in cutlass.range(0, m_masks.shape[1], 32):
            tile = base + lane
            full = cutlass.Boolean(True)
            any_visible = cutlass.Boolean(False)
            if tile < m_masks.shape[1]:
                for row in cutlass.range_constexpr(Q_TILE):
                    q = cluster * Q_TILE + row
                    if q < m_masks.shape[0]:
                        mask = m_masks[(q, tile)]
                        full = (
                            full
                            and mask == self.full_mask
                            and (tile + 1) * self.k_tile <= m_positions[q] + 1
                        )
                        any_visible = any_visible or mask != 0
            else:
                full = False
            is_partial = any_visible and not full
            full_bits = cute.arch.vote_ballot_sync(full).to(cutlass.Uint32)
            partial_bits = cute.arch.vote_ballot_sync(is_partial).to(cutlass.Uint32)
            lower = (cutlass.Uint32(1) << lane) - 1
            if full:
                m_indices[(cluster, full_count + cute.arch.popc(full_bits & lower))] = (
                    tile
                )
            if is_partial:
                s_partial[partial_count + cute.arch.popc(partial_bits & lower)] = tile
            full_count += cute.arch.popc(full_bits).to(cutlass.Int32)
            partial_count += cute.arch.popc(partial_bits).to(cutlass.Int32)
        cute.arch.sync_threads()
        for slot in cutlass.range(lane, m_masks.shape[1] - full_count, 32):
            value = cutlass.Int32(0)
            if slot < partial_count:
                value = s_partial[slot]
            m_indices[(cluster, full_count + slot)] = value
        if lane == 0:
            m_counts[(cluster, 0)] = full_count
            m_counts[(cluster, 1)] = full_count + partial_count
