"""Deterministic CSR and dKI path of the compact two-stage KL route (CuTe DSL).

Stage one (probabilities, BF16 hi/lo deltas, dQI, CSR row counts) is the
per-query CLC kernel; its dQI stores, deltas and counts are fixed by the
input. Everything that needs grid-wide order is a separate launch with a
per-task grid (no grid is derived from the SM count, no CTA waits on another):

  0. CsrChunkSums / CsrScanOffsets: reduce-then-scan of the CSR row counts
     (SCAN_ROWS rows per CTA, the second pass adds the chunk totals before
     it in chunk order) -> row offsets and fill cursors.
  0b. CsrFillEntries: one warp per query places its entries at the row
     offset plus the rank the main kernel's count returned (arrival-ordered;
     fixed by step 1).
  1. SortCsrRowsDet reorders every CSR row by the logical key
     (query, first slot of the entry) and writes each position's row key. Each slot belongs to exactly one entry,
     so keys are unique and the order is fixed by the input. Rows with at most
     SORT_SMALL entries use a register/shared bitonic network; longer rows use a
     per-row query bitmap with a popcount prefix (exact ranks, O(n + Q/32));
     a duplicate (query, row) pair switches that row to a bounded ping-pong
     merge sort using the existing input/output CSR allocations.
  2. SparseKlDkiReduceDet: grouped mma.sync reduction over the sorted rows.
     The entry range is split into reduce_blocks(nq) tasks of ceil(S / tasks)
     entries; this partition is a function of S and the tile size only. One
     warp per CTA; running warps take over pending tasks through CLC
     try_cancel. A row inside one task is written once (red.add onto the
     zero-filled dKI); a row piece at a task boundary goes to the fixed
     (task, first|last) partial slot without atomics.
  3. CombineSplitRowsDet sums the task partial slots of every crossing row
     in task order and stores the result; one combining CTA (4 warps x 2
     centers) owns each crossing row and keeps 8 slots of loads in flight.

No kernel waits on another CTA, so there is no residency or progress
assumption beyond stream order between launches.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
import cuda.bindings.driver as cuda

from msa_v2._common.aot_cache import compile_or_load

from .sparse_kl_compact_prepare_sm100 import (
    CAP,
    DI,
    CompactDeltaLoaderSm100,
    _inline_ptx,
    cp_async16,
    cp_commit,
    fence_proxy_async_smem,
    ldg_i32,
    ldmatrix_a_trans,
    lds_i32_,
    mma16816,
    stg_i32,
    sts_i32_,
)

SORT_THREADS = 256
SORT_SMALL = SORT_THREADS  # one key/payload pair per sorting thread
SORT_ROWS = 8  # CSR (center) rows per sort CTA
SORT_BATCH = 16  # independent loads in flight per thread on long rows
SORT_WIN_WORDS = 2048  # query bitmap window: 65536 queries (8 KB)
SORT_WIN_Q = SORT_WIN_WORDS * 32
PART_FLOATS = 8 * DI  # one partial slot: 8 centers (block pair) x 128 dims
SCAN_THREADS = 256
SCAN_PER = 16
SCAN_ROWS = SCAN_THREADS * SCAN_PER  # CSR rows per scan CTA
SCAN_MAX_CHUNKS = 256  # chunk totals summed by one warp (8 loads per lane)
FILL_WARPS = 8  # queries (one per warp) per fill CTA
RED_MIN_BLOCKS_PER_SM = 15  # Compiler occupancy hint; the grid follows task count.
RED_CTA_ENTRIES = CAP  # nominal entries per reduce task: one query's TopK slots


def scan_chunks(rows):
    return (rows + SCAN_ROWS - 1) // SCAN_ROWS


def reduce_blocks(query_count):
    """Reduce / combine grid: proportional to the tile's entry capacity."""
    return max(1, (query_count * CAP + RED_CTA_ENTRIES - 1) // RED_CTA_ENTRIES)


def popc(x):
    return _inline_ptx(
        "popc.b32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x]
    )


def bfind(x):
    return _inline_ptx(
        "bfind.u32 {$w0}, {$r0};", write_only_types=[Int32], read_only_args=[x]
    )


def atom_or_s(addr, v):
    return _inline_ptx(
        "atom.shared.or.b32 {$w0}, [{$r0}], {$r1};",
        write_only_types=[Int32],
        read_only_args=[addr, v],
    )


def ldg_merge_i32(addr):
    # Merge passes read addresses written by preceding passes of this CTA.
    # Bypass L1 explicitly; bar.sync between passes orders the global stores.
    return _inline_ptx(
        "ld.global.cg.b32 {$w0}, [{$r0}];",
        write_only_types=[Int32],
        read_only_args=[addr],
    )


def stg_v2_f32(addr, a, b):
    _inline_ptx(
        "st.global.v2.f32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b]
    )


def ldg_v4_f32(addr):
    return _inline_ptx(
        "ld.global.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[addr],
    )


def stg_v4_f32(addr, a, b, c, d):
    _inline_ptx(
        "st.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, a, b, c, d],
    )


def stg_v4_i32(addr, a, b, c, d):
    _inline_ptx(
        "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, a, b, c, d],
    )


def ldg_v4_i32(addr):
    return _inline_ptx(
        "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32] * 4,
        read_only_args=[addr],
    )


# Unordered (non-deterministic) CSR record: (query * CAP, pair code, row, 0),
# one 16-byte store / load per entry instead of three scattered 4-byte ones.
PACKED_RECORD_BYTES = 16


@cute.jit
def first_slot(code):
    # entry code: (even slot + 1) | (odd slot + 1) << 8; at least one present
    s = (code & 255) - 1
    if s < 0:
        s = ((code >> 8) & 255) - 1
    return s


class CsrChunkSums:
    """Scan pass 1: total count of every SCAN_ROWS chunk of CSR rows.

    Counts live at a 16-byte stride (scratch[4 * row]); chunk totals are
    stored right after them (scratch[4 * rows + chunk]).
    """

    @cute.jit
    def __call__(self, mScratch: cute.Tensor, mOff: cute.Tensor, stream: cuda.CUstream):
        @cute.struct
        class ScanSmem:
            wsum: cute.struct.Align[cute.struct.MemRange[Int32, SCAN_THREADS // 32], 16]

        self.smem_t = ScanSmem
        nk = mOff.shape[0] - 1
        self.kernel(mScratch, mOff).launch(
            grid=((nk + SCAN_ROWS - 1) // SCAN_ROWS, 1, 1),
            block=[SCAN_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mScratch: cute.Tensor, mOff: cute.Tensor):
        bid, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.smem_t)
        a_wsum = storage.wsum.data_ptr().toint()
        nk = mOff.shape[0] - 1
        a_cnt = mScratch.iterator.toint()
        r0 = bid * SCAN_ROWS
        vals = cute.make_rmem_tensor(cute.make_layout(SCAN_PER), Int32)
        for j in cutlass.range_constexpr(SCAN_PER):
            r = r0 + j * SCAN_THREADS + tidx
            vals[j] = Int32(0)
            if r < nk:
                vals[j] = ldg_i32(a_cnt + Int64(r) * 16)
        total = Int32(0)
        for j in cutlass.range_constexpr(SCAN_PER):
            total = total + vals[j]
        for d in cutlass.range_constexpr(5):
            total = total + cute.arch.shuffle_sync_bfly(total, 1 << d)
        if lane == 0:
            sts_i32_(a_wsum + warp * 4, total)
        cute.arch.barrier()
        if tidx == 0:
            chunk_total = Int32(0)
            for w in cutlass.range_constexpr(SCAN_THREADS // 32):
                chunk_total = chunk_total + lds_i32_(a_wsum + w * 4)
            stg_i32(a_cnt + Int64(nk) * 16 + bid * 4, chunk_total)


class CsrScanOffsets:
    """Scan pass 2: exclusive row offsets (mOff[0..rows]) and fill cursors.

    The carry of chunk b is the sum of chunk totals 0..b-1 (written by pass
    1 in the previous launch); no CTA waits on another.
    """

    @cute.jit
    def __call__(
        self,
        mScratch: cute.Tensor,
        mOff: cute.Tensor,
        mCur: cute.Tensor,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class ScanSmem:
            vals: cute.struct.Align[
                cute.struct.MemRange[Int32, SCAN_ROWS + SCAN_ROWS // 32], 16
            ]
            wsum: cute.struct.Align[cute.struct.MemRange[Int32, SCAN_THREADS // 32], 16]
            carry: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

        self.smem_t = ScanSmem
        nk = mOff.shape[0] - 1
        self.kernel(mScratch, mOff, mCur).launch(
            grid=((nk + SCAN_ROWS - 1) // SCAN_ROWS, 1, 1),
            block=[SCAN_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mScratch: cute.Tensor, mOff: cute.Tensor, mCur: cute.Tensor):
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.smem_t)
        a_vals = storage.vals.data_ptr().toint()
        a_wsum = storage.wsum.data_ptr().toint()
        a_carry = storage.carry.data_ptr().toint()
        nk = mOff.shape[0] - 1
        a_cnt = mScratch.iterator.toint()
        a_part = a_cnt + Int64(nk) * 16
        a_off = mOff.iterator.toint()
        a_cur = mCur.iterator.toint()
        r0 = bid * SCAN_ROWS
        # coalesced loads into a padded (conflict-free) shared copy
        vals = cute.make_rmem_tensor(cute.make_layout(SCAN_PER), Int32)
        for j in cutlass.range_constexpr(SCAN_PER):
            r = r0 + j * SCAN_THREADS + tidx
            vals[j] = Int32(0)
            if r < nk:
                vals[j] = ldg_i32(a_cnt + Int64(r) * 16)
        for j in cutlass.range_constexpr(SCAN_PER):
            i = j * SCAN_THREADS + tidx
            sts_i32_(a_vals + (i + (i >> 5)) * 4, vals[j])
        if warp == 0:
            # SCAN_MAX_CHUNKS = 8 * 32 chunk totals at most (host-checked)
            carry_parts = cute.make_rmem_tensor(cute.make_layout(8), Int32)
            for u in cutlass.range_constexpr(8):
                k = lane + 32 * u
                carry_parts[u] = Int32(0)
                if k < bid:
                    carry_parts[u] = ldg_i32(a_part + Int64(k) * 4)
            carry_lane = Int32(0)
            for u in cutlass.range_constexpr(8):
                carry_lane = carry_lane + carry_parts[u]
            for d in cutlass.range_constexpr(5):
                carry_lane = carry_lane + cute.arch.shuffle_sync_bfly(carry_lane, 1 << d)
            if lane == 0:
                sts_i32_(a_carry, carry_lane)
        cute.arch.barrier()
        # thread-contiguous runs of SCAN_PER rows, block-wide exclusive scan
        loc = Int32(0)
        for j in cutlass.range_constexpr(SCAN_PER):
            i = tidx * SCAN_PER + j
            loc = loc + lds_i32_(a_vals + (i + (i >> 5)) * 4)
        incl = loc
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d, mask_and_clamp=0)
            if lane >= (1 << d):
                incl = incl + up
        if lane == 31:
            sts_i32_(a_wsum + warp * 4, incl)
        cute.arch.barrier()
        carry = lds_i32_(a_carry)
        before = carry
        total = Int32(0)
        for w in cutlass.range_constexpr(SCAN_THREADS // 32):
            wt = lds_i32_(a_wsum + w * 4)
            total = total + wt
            if w < warp:
                before = before + wt
        run = before + incl - loc
        for j in cutlass.range_constexpr(SCAN_PER):
            i = tidx * SCAN_PER + j
            address = a_vals + (i + (i >> 5)) * 4
            count = lds_i32_(address)
            sts_i32_(address, run)
            run = run + count
        cute.arch.barrier()
        for j in cutlass.range_constexpr(SCAN_PER):
            i = j * SCAN_THREADS + tidx
            if r0 + i < nk:
                offset = lds_i32_(a_vals + (i + (i >> 5)) * 4)
                stg_i32(a_off + Int64(r0 + i) * 4, offset)
                stg_i32(a_cur + Int64(r0 + i) * 16, offset)
        if bid == nblk - 1:
            if tidx == 0:
                stg_i32(a_off + Int64(nk) * 4, carry + total)


class CsrFillEntries:
    """Append every entry to its CSR row (one warp per query) at the row
    offset plus the rank its count returned in the main kernel, so hot rows
    (sink blocks) need no fill atomics.

    Positions inside a row follow the count's atomic arrival; SortCsrRowsDet
    makes the row order a function of the input. ``packed`` (unordered mode)
    stores each entry as one PACKED_RECORD_BYTES record in ``mList``.
    """

    def __init__(self, packed=False):
        self.packed = packed

    @cute.jit
    def __call__(
        self,
        mPair: cute.Tensor,
        mTopk: cute.Tensor,
        mMeta: cute.Tensor,
        mOff: cute.Tensor,
        mRank: cute.Tensor,
        mList: cute.Tensor,
        mSlots: cute.Tensor,
        mLrow: Optional[cute.Tensor],
        center_begin: Int32,
        stream: cuda.CUstream,
    ):
        nq = mTopk.shape[0]
        self.kernel(mPair, mTopk, mMeta, mOff, mRank, mList, mSlots, mLrow, center_begin).launch(
            grid=((nq + FILL_WARPS - 1) // FILL_WARPS, 1, 1),
            block=[FILL_WARPS * 32, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mPair: cute.Tensor,
        mTopk: cute.Tensor,
        mMeta: cute.Tensor,
        mOff: cute.Tensor,
        mRank: cute.Tensor,
        mList: cute.Tensor,
        mSlots: cute.Tensor,
        mLrow: Optional[cute.Tensor],
        center_begin: Int32,
    ):
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        nq = mTopk.shape[0]
        nk = mOff.shape[0] - 1
        q = bid * FILL_WARPS + warp
        if q < nq:
            a_pair = mPair.iterator.toint()
            a_off = mOff.iterator.toint()
            a_rank = mRank.iterator.toint()
            a_list = mList.iterator.toint()
            a_slots = mSlots.iterator.toint()
            center_base = mMeta[q, 4]
            # all loads of the lane's slots are issued before any store
            codes = []
            rows = []
            for ss in cutlass.range_constexpr(CAP // 32):
                s = lane + ss * 32
                code = ldg_i32(a_pair + (Int64(q) * CAP + s) * 4)
                raw = mTopk[q, s]
                pair_row = Int32(-1)
                if code != 0:
                    pair_row = center_base + (raw - (raw & 1)) * 4 - center_begin
                    if pair_row >= nk:
                        pair_row = Int32(-1)
                codes.append(code)
                rows.append(pair_row)
            positions = []
            for ss in cutlass.range_constexpr(CAP // 32):
                p = Int32(0)
                if rows[ss] >= 0:
                    p = ldg_i32(a_off + Int64(rows[ss]) * 4) + ldg_i32(
                        a_rank + (Int64(q) * CAP + lane + ss * 32) * 4
                    )
                positions.append(p)
            for ss in cutlass.range_constexpr(CAP // 32):
                if rows[ss] >= 0:
                    p = positions[ss]
                    if cutlass.const_expr(self.packed):
                        stg_v4_i32(
                            a_list + Int64(p) * PACKED_RECORD_BYTES,
                            q * CAP,
                            codes[ss],
                            rows[ss],
                            Int32(0),
                        )
                    else:
                        stg_i32(a_list + Int64(p) * 4, q * CAP)
                        stg_i32(a_slots + Int64(p) * 4, codes[ss])
                        if cutlass.const_expr(mLrow is not None):
                            stg_i32(mLrow.iterator.toint() + Int64(p) * 4, rows[ss])


class SortCsrRowsDet:
    """Sort each CSR row by (query, first slot) into (mList2, mSlots2) and
    write the row key of each of its positions into mLrow."""

    @cute.jit
    def __call__(
        self,
        mOff: cute.Tensor,
        mList: cute.Tensor,
        mLrow: cute.Tensor,
        mSlots: cute.Tensor,
        mList2: cute.Tensor,
        mSlots2: cute.Tensor,
        nq: Int32,
        nblk: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SortSmem:
            bits: cute.struct.Align[cute.struct.MemRange[Int32, SORT_WIN_WORDS], 16]
            pref: cute.struct.Align[cute.struct.MemRange[Int32, SORT_WIN_WORDS], 16]
            keys: cute.struct.Align[cute.struct.MemRange[Int32, SORT_SMALL], 16]
            codes: cute.struct.Align[cute.struct.MemRange[Int32, SORT_SMALL], 16]
            offs: cute.struct.Align[cute.struct.MemRange[Int32, SORT_ROWS + 4], 16]
            misc: cute.struct.Align[cute.struct.MemRange[Int32, 16], 16]

        self.smem_t = SortSmem
        self.kernel(mOff, mList, mLrow, mSlots, mList2, mSlots2, nq).launch(
            grid=(nblk, 1, 1), block=[SORT_THREADS, 1, 1], stream=stream
        )

    @cute.jit
    def sort_short(
        self,
        a_list,
        a_slots,
        a_list2,
        a_slots2,
        a_keys,
        a_codes,
        o,
        n,
        tidx,
        warp,
    ):
        # The logical key is unique even for duplicate TopK block IDs. The
        # low seven bits hold the originating even/odd slot and the remaining
        # bits hold q * 128, so the entry can be reconstructed from the key.
        key = Int32(2147483647)
        code = Int32(0)
        if tidx < n:
            code = ldg_i32(a_slots + Int64(o + tidx) * 4)
            key = ldg_i32(a_list + Int64(o + tidx) * 4) + first_slot(code)
        # Each warp sorts its 32 registers. Wider levels exchange through
        # shared memory only for distances >= 32. Both barriers are needed:
        # no writer may replace shared values until all peer reads finish.
        for level in cutlass.range_constexpr(8):
            if n > (1 << level):
                for step in cutlass.range_constexpr(level + 1):
                    distance = 1 << (level - step)
                    peer_key = Int32(0)
                    peer_code = Int32(0)
                    if cutlass.const_expr(distance < 32):
                        peer_key = cute.arch.shuffle_sync_bfly(key, distance)
                        peer_code = cute.arch.shuffle_sync_bfly(code, distance)
                    else:
                        sts_i32_(a_keys + tidx * 4, key)
                        sts_i32_(a_codes + tidx * 4, code)
                        cute.arch.barrier()
                        peer_key = lds_i32_(a_keys + (tidx ^ distance) * 4)
                        peer_code = lds_i32_(a_codes + (tidx ^ distance) * 4)
                        cute.arch.barrier()
                    keep_min = ((tidx & distance) == 0) == (
                        (tidx & (1 << (level + 1))) == 0
                    )
                    if (keep_min and peer_key < key) or (
                        not keep_min and peer_key > key
                    ):
                        key = peer_key
                        code = peer_code
        if tidx < n:
            stg_i32(a_list2 + Int64(o + tidx) * 4, key & Int32(-128))
            stg_i32(a_slots2 + Int64(o + tidx) * 4, code)
        cute.arch.barrier()

    @cute.jit
    def rank_slow(
        self,
        a_list,
        a_slots,
        a_list2,
        a_slots2,
        o,
        n,
        tidx,
        a_keys,
        a_codes,
        warp,
    ):
        # Each row has one owning CTA. Sort register-sized runs into the
        # output arrays, then merge adjacent runs by ranking each unique key
        # against the other run. A full CTA barrier separates global passes;
        # all threads read one array pair and write the other array pair.
        # Existing input arrays are dead to downstream compute and serve as
        # the alternate buffer, so this fallback creates no device allocation.
        for start in cutlass.range(0, n, SORT_SMALL, unroll=1):
            run_count = cutlass.min(Int32(SORT_SMALL), n - start)
            self.sort_short(
                a_list,
                a_slots,
                a_list2,
                a_slots2,
                a_keys,
                a_codes,
                o + start,
                run_count,
                tidx,
                warp,
            )
        width = Int32(SORT_SMALL)
        parity = Int32(0)  # zero: current data is in the required output arrays
        while width < n:
            src_list = a_list2
            src_slots = a_slots2
            dst_list = a_list
            dst_slots = a_slots
            if parity != 0:
                src_list = a_list
                src_slots = a_slots
                dst_list = a_list2
                dst_slots = a_slots2
            for i in cutlass.range(tidx, n, SORT_THREADS, unroll=1):
                li = ldg_merge_i32(src_list + Int64(o + i) * 4)
                ci = ldg_merge_i32(src_slots + Int64(o + i) * 4)
                key = li + first_slot(ci)
                run_begin = (i // (2 * width)) * (2 * width)
                run_middle = cutlass.min(run_begin + width, n)
                run_end = cutlass.min(run_begin + 2 * width, n)
                own_begin = run_begin
                other_begin = run_middle
                other_end = run_end
                if i >= run_middle:
                    own_begin = run_middle
                    other_begin = run_begin
                    other_end = run_middle
                lo = other_begin
                hi = other_end
                while lo < hi:
                    mid = (lo + hi) // 2
                    peer_list = ldg_merge_i32(src_list + Int64(o + mid) * 4)
                    peer_code = ldg_merge_i32(src_slots + Int64(o + mid) * 4)
                    peer_key = peer_list + first_slot(peer_code)
                    if peer_key < key:
                        lo = mid + 1
                    else:
                        hi = mid
                rank = run_begin + (i - own_begin) + (lo - other_begin)
                stg_i32(dst_list + Int64(o + rank) * 4, li)
                stg_i32(dst_slots + Int64(o + rank) * 4, ci)
            cute.arch.barrier()
            parity = parity ^ 1
            width = width * 2
        if parity != 0:
            for i in cutlass.range(tidx, n, SORT_THREADS, unroll=1):
                li = ldg_merge_i32(a_list + Int64(o + i) * 4)
                ci = ldg_merge_i32(a_slots + Int64(o + i) * 4)
                stg_i32(a_list2 + Int64(o + i) * 4, li)
                stg_i32(a_slots2 + Int64(o + i) * 4, ci)
            cute.arch.barrier()

    @cute.jit
    def rank_bitmap(
        self,
        a_list,
        a_slots,
        a_list2,
        a_slots2,
        a_bits,
        a_pref,
        a_misc,
        o,
        n,
        nq,
        tidx,
        warp,
        lane,
    ):
        # long row: exact rank = queries below in a per-row query bitmap
        # (popcount prefix), one 65536-query window at a time
        nwin = (nq + SORT_WIN_Q - 1) // SORT_WIN_Q
        base = Int32(0)
        dup = Int32(0)
        qv = cute.make_rmem_tensor(cute.make_layout(SORT_BATCH), Int32)
        lv = cute.make_rmem_tensor(cute.make_layout(SORT_BATCH), Int32)
        cv = cute.make_rmem_tensor(cute.make_layout(SORT_BATCH), Int32)
        for wi in cutlass.range(nwin, unroll=1):
            w0 = wi * SORT_WIN_Q
            words = cutlass.min(Int32(SORT_WIN_WORDS), (nq - w0 + 31) // 32)
            for k in cutlass.range(tidx, words, SORT_THREADS, unroll=1):
                sts_i32_(a_bits + k * 4, Int32(0))
            if tidx == 0:
                sts_i32_(a_misc, Int32(0))
            cute.arch.barrier()
            for i0 in cutlass.range(tidx, n, SORT_THREADS * SORT_BATCH, unroll=1):
                for u in cutlass.range_constexpr(SORT_BATCH):
                    qv[u] = Int32(-1)
                    if i0 + u * SORT_THREADS < n:
                        qv[u] = (
                            ldg_i32(a_list + Int64(o + i0 + u * SORT_THREADS) * 4) >> 7
                        )
                for u in cutlass.range_constexpr(SORT_BATCH):
                    d = qv[u] - w0
                    if qv[u] >= 0 and d >= 0 and d < SORT_WIN_Q:
                        bit = Int32(1) << (d & 31)
                        old = atom_or_s(a_bits + (d >> 5) * 4, bit)
                        if (old & bit) != 0:
                            atom_or_s(a_misc, Int32(1))
            cute.arch.barrier()
            per = (words + SORT_THREADS - 1) // SORT_THREADS
            k0 = tidx * per
            loc = Int32(0)
            for k in cutlass.range(per, unroll=1):
                if k0 + k < words:
                    loc = loc + popc(lds_i32_(a_bits + (k0 + k) * 4))
            incl = loc
            for dd in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, 1 << dd, mask_and_clamp=0)
                if lane >= (1 << dd):
                    incl = incl + up
            if lane == 31:
                sts_i32_(a_misc + 16 + warp * 4, incl)
            cute.arch.barrier()
            before = Int32(0)
            total = Int32(0)
            for wv2 in cutlass.range_constexpr(SORT_THREADS // 32):
                wt = lds_i32_(a_misc + 16 + wv2 * 4)
                total = total + wt
                if wv2 < warp:
                    before = before + wt
            run = before + incl - loc
            for k in cutlass.range(per, unroll=1):
                if k0 + k < words:
                    sts_i32_(a_pref + (k0 + k) * 4, run)
                    run = run + popc(lds_i32_(a_bits + (k0 + k) * 4))
            cute.arch.barrier()
            if lds_i32_(a_misc) != 0:
                dup = Int32(1)
            if dup == 0:
                for i0 in cutlass.range(tidx, n, SORT_THREADS * SORT_BATCH, unroll=1):
                    for u in cutlass.range_constexpr(SORT_BATCH):
                        lv[u] = Int32(-1)
                        cv[u] = Int32(0)
                        if i0 + u * SORT_THREADS < n:
                            lv[u] = ldg_i32(
                                a_list + Int64(o + i0 + u * SORT_THREADS) * 4
                            )
                            cv[u] = ldg_i32(
                                a_slots + Int64(o + i0 + u * SORT_THREADS) * 4
                            )
                    for u in cutlass.range_constexpr(SORT_BATCH):
                        d = (lv[u] >> 7) - w0
                        if lv[u] >= 0 and d >= 0 and d < SORT_WIN_Q:
                            wd = d >> 5
                            below = (Int32(1) << (d & 31)) - 1
                            rank = (
                                base
                                + lds_i32_(a_pref + wd * 4)
                                + popc(lds_i32_(a_bits + wd * 4) & below)
                            )
                            stg_i32(a_list2 + Int64(o + rank) * 4, lv[u])
                            stg_i32(a_slots2 + Int64(o + rank) * 4, cv[u])
            base = base + total
            # the next window (or row) rewrites bits / misc
            cute.arch.barrier()
        if dup != 0:
            self.rank_slow(
                a_list,
                a_slots,
                a_list2,
                a_slots2,
                o,
                n,
                tidx,
                a_bits,
                a_pref,
                warp,
            )

    @cute.kernel
    def kernel(
        self,
        mOff: cute.Tensor,
        mList: cute.Tensor,
        mLrow: cute.Tensor,
        mSlots: cute.Tensor,
        mList2: cute.Tensor,
        mSlots2: cute.Tensor,
        nq: Int32,
    ):
        bid, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.smem_t)
        a_bits = storage.bits.data_ptr().toint()
        a_pref = storage.pref.data_ptr().toint()
        a_keys = storage.keys.data_ptr().toint()
        a_codes = storage.codes.data_ptr().toint()
        a_offs = storage.offs.data_ptr().toint()
        a_misc = storage.misc.data_ptr().toint()
        a_off = mOff.iterator.toint()
        a_list = mList.iterator.toint()
        a_slots = mSlots.iterator.toint()
        a_list2 = mList2.iterator.toint()
        a_slots2 = mSlots2.iterator.toint()
        a_lrow = mLrow.iterator.toint()
        nk = mOff.shape[0] - 1
        r0 = bid * SORT_ROWS
        nr = cutlass.min(Int32(SORT_ROWS), nk - r0)
        if tidx <= nr:
            sts_i32_(a_offs + tidx * 4, ldg_i32(a_off + Int64(r0 + tidx) * 4))
        cute.arch.barrier()
        for j in cutlass.range(nr, unroll=1):
            o = lds_i32_(a_offs + j * 4)
            n = lds_i32_(a_offs + (j + 1) * 4) - o
            # row key of every position of this row (the fill leaves it out)
            for i in cutlass.range(tidx, n, SORT_THREADS, unroll=1):
                stg_i32(a_lrow + Int64(o + i) * 4, r0 + j)
            if n == 1:
                if tidx == 0:
                    stg_i32(a_list2 + Int64(o) * 4, ldg_i32(a_list + Int64(o) * 4))
                    stg_i32(a_slots2 + Int64(o) * 4, ldg_i32(a_slots + Int64(o) * 4))
            if n >= 2 and n <= SORT_SMALL:
                self.sort_short(
                    a_list,
                    a_slots,
                    a_list2,
                    a_slots2,
                    a_keys,
                    a_codes,
                    o,
                    n,
                    tidx,
                    warp,
                )
            if n > SORT_SMALL:
                self.rank_bitmap(
                    a_list,
                    a_slots,
                    a_list2,
                    a_slots2,
                    a_bits,
                    a_pref,
                    a_misc,
                    o,
                    n,
                    nq,
                    tidx,
                    warp,
                    lane,
                )


class SparseKlDkiReduceDet(CompactDeltaLoaderSm100):
    """Route reduction over sorted rows with a per-task partition.

    Task t owns entries [t * P, (t + 1) * P), P = ceil(S / T) for the T =
    reduce_blocks tasks of the grid (the partition is a function of S and
    the tile size only). One warp per CTA; a running warp takes over the
    tasks of not-yet-launched CTAs through CLC try_cancel and keeps its
    cp.async stream running across task boundaries. A row inside one task is
    written once (red.add onto the zero-filled dKI); a row piece at a task
    boundary goes to the fixed (task, first|last) partial slot that
    CombineSplitRowsDet sums in task order.
    """

    @cute.jit
    def __call__(
        self,
        mOff: cute.Tensor,
        mList: cute.Tensor,
        mLrow: cute.Tensor,
        mSlots: cute.Tensor,
        mDelta: cute.Tensor,
        mQIF: cute.Tensor,
        mDKI: cute.Tensor,
        mPart: cute.Tensor,
        mPflag: cute.Tensor,
        nblk: Int32,
        grad_scale: Float32,
        stream: cuda.CUstream,
    ):
        layout_qi = sm100_utils.make_smem_layout(
            tcgen05.OperandMajorMode.K, (16, 64), BFloat16, 2 * self.stages
        )
        tma_qi, tensor_qi = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mQIF,
            cute.select(layout_qi, mode=[0, 1]), (16, 64),
        )

        @cute.struct
        class DkiSmem:
            qi: cute.struct.Align[
                cute.struct.MemRange[BFloat16, self.stages * 2048], 1024
            ]
            delta: cute.struct.Align[
                cute.struct.MemRange[Int32, self.stages * 512 // 4], 128
            ]
            qi_bar: cute.struct.MemRange[Int64, self.stages]
            clc_resp: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            clc_bar: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]

        self.smem_t = DkiSmem
        self.kernel(
            mOff, mList, mLrow, mSlots, mDelta, mQIF, mDKI, mPart, mPflag,
            grad_scale, tma_qi, tensor_qi, layout_qi,
        ).launch(
            grid=(nblk, 1, 1),
            block=[32, 1, 1],
            stream=stream,
            min_blocks_per_mp=RED_MIN_BLOCKS_PER_SM,
        )

    @cute.jit
    def flush_part_global(self, acc, half, a_slot, gq, tq, scale_out):
        # same lane/dimension pairing as flush(), plain global stores
        center = tq + 4 * half
        for row_tile in cutlass.range_constexpr(8):
            value_low = acc[4 * row_tile] + acc[4 * row_tile + 1]
            value_high = acc[4 * row_tile + 2] + acc[4 * row_tile + 3]
            send = value_low
            if (gq & 1) == 0:
                send = value_high
            received = cute.arch.shuffle_sync_bfly(send, 4)
            if (gq & 1) == 0:
                stg_v2_f32(
                    a_slot + (center * DI + 16 * row_tile + gq) * 4,
                    value_low * scale_out,
                    received * scale_out,
                )
            else:
                stg_v2_f32(
                    a_slot + (center * DI + 16 * row_tile + gq + 7) * 4,
                    received * scale_out,
                    value_high * scale_out,
                )
            for component in cutlass.range_constexpr(4):
                acc[4 * row_tile + component] = Float32(0.0)

    @cute.jit
    def flush_piece(
        self,
        acc_even,
        acc_odd,
        touched_even,
        touched_odd,
        row,
        task,
        first_row,
        last_row,
        first_cont,
        last_cont,
        a_dki,
        a_part,
        a_pflag,
        center_rows,
        gq,
        tq,
        lane,
        scale_out,
    ):
        split = Int32(0)
        if row == first_row and first_cont != 0:
            split = Int32(1)
        if row == last_row and last_cont != 0:
            split = Int32(1)
        if split != 0:
            # piece of a task-crossing row: the task's first-row slot, or its
            # last-row slot for a row that starts inside the task
            slot = task * 2 + 1
            if row == first_row:
                slot = task * 2
            a_slot = a_part + Int64(slot) * (PART_FLOATS * 4)
            if touched_even != 0:
                self.flush_part_global(acc_even, 0, a_slot, gq, tq, scale_out)
            if touched_odd != 0:
                self.flush_part_global(acc_odd, 1, a_slot, gq, tq, scale_out)
            if lane == 0:
                stg_i32(a_pflag + Int64(slot) * 4, touched_even | (touched_odd << 1))
        else:
            # sole writer of this row: one red.add onto the zero-filled dKI
            if touched_even != 0:
                self.flush(acc_even, row, a_dki, center_rows, gq, tq, scale_out)
            if touched_odd != 0:
                self.flush(acc_odd, row + 4, a_dki, center_rows, gq, tq, scale_out)

    @cute.jit
    def task_info(self, a_lrow, task, selection_count, task_count, lane):
        # ceil partition (same as CombineSplitRowsDet); whether the task's
        # first / last row continues from the previous / into the next task
        per_task = (selection_count + task_count - 1) // task_count
        begin = cutlass.min(selection_count, task * per_task)
        end = cutlass.min(selection_count, begin + per_task)
        probe = Int32(-1)
        if begin < end:
            if lane == 0 and begin > 0:
                probe = ldg_i32(a_lrow + Int64(begin - 1) * 4)
            if lane == 1:
                probe = ldg_i32(a_lrow + Int64(begin) * 4)
            if lane == 2:
                probe = ldg_i32(a_lrow + Int64(end - 1) * 4)
            if lane == 3 and end < selection_count:
                probe = ldg_i32(a_lrow + Int64(end) * 4)
        before = cute.arch.shuffle_sync(probe, 0)
        first_row = cute.arch.shuffle_sync(probe, 1)
        last_row = cute.arch.shuffle_sync(probe, 2)
        after = cute.arch.shuffle_sync(probe, 3)
        first_cont = Int32(0)
        if before == first_row:
            first_cont = Int32(1)
        last_cont = Int32(0)
        if after == last_row:
            last_cont = Int32(1)
        return begin, end, first_row, last_row, first_cont, last_cont

    @cute.jit
    def window(self, a_list, a_lrow, a_slots, begin, end, lane):
        # up to 32 (selection, row, pair code) entries of [begin, end)
        entry = Int32(0)
        row = Int32(0)
        code = Int32(0)
        if begin + lane < end:
            entry = ldg_i32(a_list + Int64(begin + lane) * 4)
            row = ldg_i32(a_lrow + Int64(begin + lane) * 4)
            code = ldg_i32(a_slots + Int64(begin + lane) * 4)
        return entry, row, code, cutlass.min(end - begin, Int32(32))

    @cute.jit
    def issue_operands(
        self, tma_qi, tensor_qi, shared_qi, qi_bar, stage,
        a_delta_shared, a_dl, entry, code, lane,
    ):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(qi_bar + stage, 4096)
        for chunk in cutlass.range_constexpr(2):
            source = cute.local_tile(tensor_qi, (16, 64), (entry >> 7, chunk))
            target = shared_qi[(None, None, stage * 2 + chunk)]
            part_s, part_g = cpasync.tma_partition(
                tma_qi, 0, cute.make_layout(1),
                cute.group_modes(target, 0, 2), cute.group_modes(source, 0, 2),
            )
            cute.copy(tma_qi, part_g, part_s, tma_bar_ptr=qi_bar + stage)
        slot = (code & 255) - 1
        if lane >= 16:
            slot = (code >> 8 & 255) - 1
        if slot >= 0:
            cp_async16(
                a_delta_shared + stage * 512 + lane * 16,
                a_dl + (Int64(entry) + slot) * 256 + (lane & 15) * 16,
            )

    @cute.kernel
    def kernel(
        self,
        mOff: cute.Tensor,
        mList: cute.Tensor,
        mLrow: cute.Tensor,
        mSlots: cute.Tensor,
        mDelta: cute.Tensor,
        mQIF: cute.Tensor,
        mDKI: cute.Tensor,
        mPart: cute.Tensor,
        mPflag: cute.Tensor,
        grad_scale: Float32,
        tma_qi: cute.CopyAtom,
        tensor_qi: cute.Tensor,
        layout_qi: cute.ComposedLayout,
    ):
        block_index, _, _ = cute.arch.block_idx()
        task_count, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        csr_rows = mOff.shape[0] - 1
        center_rows = mDKI.shape[0]
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.smem_t)
        a_qi_shared = storage.qi.data_ptr().toint()
        a_delta_shared = storage.delta.data_ptr().toint()
        shared_qi = storage.qi.get_tensor(layout_qi.outer, swizzle=layout_qi.inner)
        qi_bar = storage.qi_bar.data_ptr()
        clc_bar = storage.clc_bar.data_ptr()
        clc_resp = storage.clc_resp.data_ptr()
        a_list = mList.iterator.toint()
        a_lrow = mLrow.iterator.toint()
        a_slots = mSlots.iterator.toint()
        a_dl = mDelta.iterator.toint()
        a_dki = mDKI.iterator.toint()
        a_part = mPart.iterator.toint()
        a_pflag = mPflag.iterator.toint()
        scale_out = grad_scale
        gq = lane >> 2
        tq = lane & 3
        if lane == 0:
            cute.arch.mbarrier_init(clc_bar, 1)
            for stage in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(qi_bar + stage, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        cpasync.prefetch_descriptor(tma_qi)
        # request k + 1 is issued as soon as response k succeeded, so exactly
        # one request is in flight until the first failure (the CTA never
        # exits with a pending request)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(clc_bar, 16)
            cute.arch.issue_clc_query(clc_bar, clc_resp, multicast=False)
        selection_count = ldg_i32(mOff.iterator.toint() + Int64(csr_rows) * 4)
        # metadata windows of at most 32 entries: A (being consumed) and B
        # (next), each with its task's split-row information;
        # (frontier, frontier_end) is the rest of B's task
        task_b = block_index
        begin, end, first_b, last_b, fcont_b, lcont_b = self.task_info(
            a_lrow, task_b, selection_count, task_count, lane
        )
        entry_b, row_b, code_b, count_b = self.window(
            a_list, a_lrow, a_slots, begin, end, lane
        )
        frontier = begin + count_b
        frontier_end = end
        alive = Int32(1)
        responses = Int32(0)
        entry_a = Int32(0)
        row_a = Int32(0)
        code_a = Int32(0)
        count_a = Int32(0)
        task_a = Int32(0)
        first_a = Int32(0)
        last_a = Int32(0)
        fcont_a = Int32(0)
        lcont_a = Int32(0)
        ends_a = Int32(0)
        acc_even = cute.make_rmem_tensor(cute.make_layout(32), Float32)
        acc_odd = cute.make_rmem_tensor(cute.make_layout(32), Float32)
        for accumulator_index in cutlass.range_constexpr(32):
            acc_even[accumulator_index] = Float32(0.0)
            acc_odd[accumulator_index] = Float32(0.0)
        touched_even = Int32(0)
        touched_odd = Int32(0)
        active_row = Int32(-1)
        # global cp.async stream counters: issued, consumed, and the stream
        # index of window A's first entry (stage = stream index % stages)
        issued = Int32(0)
        consumed = Int32(0)
        base_a = Int32(0)
        # the first iteration only moves the own task's first window into A
        while count_a > 0 or count_b > 0 or alive != 0:
            for local in cutlass.range(count_a, unroll=1):
                # keep stages - 1 entries ahead, from windows A and B only
                for _ahead in cutlass.range_constexpr(self.stages - 1):
                    relative = issued - base_a
                    if issued < consumed + self.stages and relative < count_a + count_b:
                        # window B is only touched once A is exhausted
                        prefetch_entry = Int32(0)
                        prefetch_code = Int32(0)
                        if relative < count_a:
                            prefetch_entry = cute.arch.shuffle_sync(entry_a, relative)
                            prefetch_code = cute.arch.shuffle_sync(code_a, relative)
                        else:
                            prefetch_entry = cute.arch.shuffle_sync(
                                entry_b, relative - count_a
                            )
                            prefetch_code = cute.arch.shuffle_sync(
                                code_b, relative - count_a
                            )
                        self.issue_operands(
                            tma_qi, tensor_qi, shared_qi, qi_bar,
                            issued % self.stages, a_delta_shared, a_dl,
                            prefetch_entry, prefetch_code, lane,
                        )
                        cp_commit()
                        issued = issued + 1
                row = cute.arch.shuffle_sync(row_a, local)
                code = cute.arch.shuffle_sync(code_a, local)
                if row != active_row:
                    if active_row >= 0:
                        self.flush_piece(
                            acc_even,
                            acc_odd,
                            touched_even,
                            touched_odd,
                            active_row,
                            task_a,
                            first_a,
                            last_a,
                            fcont_a,
                            lcont_a,
                            a_dki,
                            a_part,
                            a_pflag,
                            center_rows,
                            gq,
                            tq,
                            lane,
                            scale_out,
                        )
                    touched_even = Int32(0)
                    touched_odd = Int32(0)
                    active_row = row
                # groups committed after this entry's group
                pending = issued - consumed - 1
                if pending >= 2:
                    _inline_ptx("cp.async.wait_group 2;")
                elif pending == 1:
                    _inline_ptx("cp.async.wait_group 1;")
                else:
                    _inline_ptx("cp.async.wait_group 0;")
                cute.arch.sync_warp()
                stage = consumed % self.stages
                cute.arch.mbarrier_wait(qi_bar + stage, (consumed // self.stages) & 1)
                stage_base = a_qi_shared + stage * 4096
                delta_address = a_delta_shared + stage * 512 + gq * 32 + tq * 4
                half_swizzle = (gq >> 2) * 16
                has_even = code & 255
                has_odd = code >> 8
                even_low = Int32(0)
                even_high = Int32(0)
                odd_low = Int32(0)
                odd_high = Int32(0)
                if has_even != 0:
                    touched_even = Int32(1)
                    even_low = lds_i32_(delta_address + half_swizzle)
                    even_high = lds_i32_(delta_address + (half_swizzle ^ 16))
                if has_odd != 0:
                    touched_odd = Int32(1)
                    odd_low = lds_i32_(delta_address + 256 + half_swizzle)
                    odd_high = lds_i32_(delta_address + 256 + (half_swizzle ^ 16))
                for row_tile in cutlass.range_constexpr(8):
                    head = (lane & 7) + 8 * (lane >> 4)
                    dim = 16 * row_tile + 8 * ((lane >> 3) & 1)
                    raw_offset = head * 128 + (dim & 63) * 2 + (dim >> 6) * 2048
                    swizzled_offset = raw_offset ^ ((head & 7) << 4)
                    fragment = ldmatrix_a_trans(stage_base + swizzled_offset)
                    operand_a = [fragment[0], fragment[1], fragment[2], fragment[3]]
                    if has_even != 0:
                        result_even = mma16816(
                            [
                                acc_even[4 * row_tile],
                                acc_even[4 * row_tile + 1],
                                acc_even[4 * row_tile + 2],
                                acc_even[4 * row_tile + 3],
                            ],
                            operand_a,
                            even_low,
                            even_high,
                        )
                        for component in cutlass.range_constexpr(4):
                            acc_even[4 * row_tile + component] = result_even[component]
                    if has_odd != 0:
                        result_odd = mma16816(
                            [
                                acc_odd[4 * row_tile],
                                acc_odd[4 * row_tile + 1],
                                acc_odd[4 * row_tile + 2],
                                acc_odd[4 * row_tile + 3],
                            ],
                            operand_a,
                            odd_low,
                            odd_high,
                        )
                        for component in cutlass.range_constexpr(4):
                            acc_odd[4 * row_tile + component] = result_odd[component]
                # every lane has read the stage before it is refilled
                cute.arch.sync_warp()
                consumed = consumed + 1
            # the task's last row ends with its last window
            if count_a > 0 and ends_a != 0:
                if active_row >= 0:
                    self.flush_piece(
                        acc_even,
                        acc_odd,
                        touched_even,
                        touched_odd,
                        active_row,
                        task_a,
                        first_a,
                        last_a,
                        fcont_a,
                        lcont_a,
                        a_dki,
                        a_part,
                        a_pflag,
                        center_rows,
                        gq,
                        tq,
                        lane,
                        scale_out,
                    )
                touched_even = Int32(0)
                touched_odd = Int32(0)
                active_row = Int32(-1)
            # B becomes the current window
            base_a = base_a + count_a
            entry_a = entry_b
            row_a = row_b
            code_a = code_b
            count_a = count_b
            task_a = task_b
            first_a = first_b
            last_a = last_b
            fcont_a = fcont_b
            lcont_a = lcont_b
            ends_a = Int32(0)
            if frontier >= frontier_end:
                ends_a = Int32(1)
            # the next window continues A's task or comes from the next
            # non-empty task
            count_b = Int32(0)
            if frontier < frontier_end:
                entry_b, row_b, code_b, count_b = self.window(
                    a_list, a_lrow, a_slots, frontier, frontier_end, lane
                )
                frontier = frontier + count_b
            while alive != 0 and count_b == 0:
                cute.arch.mbarrier_wait(clc_bar, responses & 1)
                cta, _cy, _cz, ok = cute.arch.clc_response(clc_resp)
                ok = cute.arch.make_warp_uniform(ok)
                responses = responses + 1
                if ok != 0:
                    # the generic read of this response precedes the next
                    # async write into the same buffer
                    fence_proxy_async_smem()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(clc_bar, 16)
                        cute.arch.issue_clc_query(clc_bar, clc_resp, multicast=False)
                    task_b = cute.arch.make_warp_uniform(cta)
                    begin, end, first_b, last_b, fcont_b, lcont_b = self.task_info(
                        a_lrow, task_b, selection_count, task_count, lane
                    )
                    entry_b, row_b, code_b, count_b = self.window(
                        a_list, a_lrow, a_slots, begin, end, lane
                    )
                    frontier = begin + count_b
                    frontier_end = end
                else:
                    alive = Int32(0)
        _inline_ptx("cp.async.wait_group 0;")


COMBINE_BATCH = 4  # partial slots with loads in flight per combine step
COMBINE_TASKS = 4  # reduce tasks tested per combine CTA (lanes of warp 0)


class SparseKlDkiReducePaired(SparseKlDkiReduceDet):
    """Paired-block reduction with atomic flushes for unordered execution.

    The CSR list, row and code arguments are one packed record array (see
    CsrFillEntries(packed=True)).
    """

    @cute.jit
    def task_info(self, a_lrow, task, selection_count, task_count, lane):
        # same partition and probes as the base class, rows read from records
        per_task = (selection_count + task_count - 1) // task_count
        begin = cutlass.min(selection_count, task * per_task)
        end = cutlass.min(selection_count, begin + per_task)
        probe = Int32(-1)
        if begin < end:
            if lane == 0 and begin > 0:
                probe = ldg_i32(a_lrow + Int64(begin - 1) * PACKED_RECORD_BYTES + 8)
            if lane == 1:
                probe = ldg_i32(a_lrow + Int64(begin) * PACKED_RECORD_BYTES + 8)
            if lane == 2:
                probe = ldg_i32(a_lrow + Int64(end - 1) * PACKED_RECORD_BYTES + 8)
            if lane == 3 and end < selection_count:
                probe = ldg_i32(a_lrow + Int64(end) * PACKED_RECORD_BYTES + 8)
        before = cute.arch.shuffle_sync(probe, 0)
        first_row = cute.arch.shuffle_sync(probe, 1)
        last_row = cute.arch.shuffle_sync(probe, 2)
        after = cute.arch.shuffle_sync(probe, 3)
        first_cont = Int32(0)
        if before == first_row:
            first_cont = Int32(1)
        last_cont = Int32(0)
        if after == last_row:
            last_cont = Int32(1)
        return begin, end, first_row, last_row, first_cont, last_cont

    @cute.jit
    def window(self, a_list, a_lrow, a_slots, begin, end, lane):
        # up to 32 (selection, row, pair code) records of [begin, end)
        entry = Int32(0)
        row = Int32(0)
        code = Int32(0)
        if begin + lane < end:
            record = ldg_v4_i32(a_list + Int64(begin + lane) * PACKED_RECORD_BYTES)
            entry = record[0]
            code = record[1]
            row = record[2]
        return entry, row, code, cutlass.min(end - begin, Int32(32))

    @cute.jit
    def flush_piece(
        self,
        acc_even,
        acc_odd,
        touched_even,
        touched_odd,
        row,
        task,
        first_row,
        last_row,
        first_cont,
        last_cont,
        a_dki,
        a_part,
        a_pflag,
        center_rows,
        gq,
        tq,
        lane,
        scale_out,
    ):
        # Stream order zeroes dKI before this launch. Splits can finish in
        # any order in this mode; each task deposits its own contribution.
        if touched_even != 0:
            self.flush(acc_even, row, a_dki, center_rows, gq, tq, scale_out)
        if touched_odd != 0:
            self.flush(acc_odd, row + 4, a_dki, center_rows, gq, tq, scale_out)


class CombineSplitRowsDet:
    """Sum the partial slots of every task-crossing CSR row in task order.

    One CTA per COMBINE_TASKS reduce tasks (the "warps" below are reduce
    tasks): warp 0 tests all of them at once and the CTA then combines every
    crossing row one of them starts. Warp k owns centers 2k
    and 2k + 1 (two float4 per lane per slot) and keeps COMBINE_BATCH slots
    of loads in flight, then adds them in task order, so hot rows spanning
    many reduce tasks do not serialize one L2 round trip per slot and the
    summation order stays fixed.
    """

    @cute.jit
    def __call__(
        self,
        mOff: cute.Tensor,
        mLrow: cute.Tensor,
        mPart: cute.Tensor,
        mPflag: cute.Tensor,
        mDKI: cute.Tensor,
        nblk_reduce: Int32,
        accumulate: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class CombineSmem:
            # per tested task: starts-a-crossing-row flag, its row, row begin
            info: cute.struct.Align[cute.struct.MemRange[Int32, 3 * COMBINE_TASKS], 16]

        self.smem_t = CombineSmem
        # same partition as SparseKlDkiReduceDet: one unit per reduce task
        total_warps = nblk_reduce
        self.kernel(mOff, mLrow, mPart, mPflag, mDKI, total_warps, accumulate).launch(
            grid=((total_warps + COMBINE_TASKS - 1) // COMBINE_TASKS, 1, 1),
            block=[128, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mOff: cute.Tensor,
        mLrow: cute.Tensor,
        mPart: cute.Tensor,
        mPflag: cute.Tensor,
        mDKI: cute.Tensor,
        total_warps: Int32,
        accumulate: Int32,
    ):
        group, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.smem_t)
        a_info = storage.info.data_ptr().toint()
        a_off = mOff.iterator.toint()
        a_lrow = mLrow.iterator.toint()
        a_part = mPart.iterator.toint()
        a_pflag = mPflag.iterator.toint()
        a_dki = mDKI.iterator.toint()
        csr_rows = mOff.shape[0] - 1
        center_rows = mDKI.shape[0]
        selection_count = ldg_i32(a_off + Int64(csr_rows) * 4)
        per_warp = (selection_count + total_warps - 1) // total_warps
        if warp == 0:
            # lane i tests task group * COMBINE_TASKS + i
            tested = group * COMBINE_TASKS + lane
            starts = Int32(0)
            tested_row = Int32(0)
            tested_begin = Int32(0)
            if lane < COMBINE_TASKS and tested < total_warps:
                tb = tested * per_warp
                te = cutlass.min(selection_count, tb + per_warp)
                if tb < te:
                    tested_row = ldg_i32(a_lrow + Int64(te - 1) * 4)
                    tested_begin = ldg_i32(a_off + Int64(tested_row) * 4)
                    tested_end = ldg_i32(a_off + Int64(tested_row + 1) * 4)
                    # the task holds the first entry of a row that continues
                    if tested_end > te and tested_begin >= tb:
                        starts = Int32(1)
            if lane < COMBINE_TASKS:
                sts_i32_(a_info + lane * 4, starts)
                sts_i32_(a_info + (COMBINE_TASKS + lane) * 4, tested_row)
                sts_i32_(a_info + (2 * COMBINE_TASKS + lane) * 4, tested_begin)
        cute.arch.barrier()
        for k in cutlass.range(COMBINE_TASKS, unroll=1):
            if lds_i32_(a_info + k * 4) != 0:
                w = group * COMBINE_TASKS + k
                b = w * per_warp
                e = cutlass.min(selection_count, b + per_warp)
                last_row = lds_i32_(a_info + (COMBINE_TASKS + k) * 4)
                row_begin = lds_i32_(a_info + (2 * COMBINE_TASKS + k) * 4)
                row_end = ldg_i32(a_off + Int64(last_row + 1) * 4)
                # this warp holds the first entry of a row that continues past it
                if row_end > e and row_begin >= b:
                    last_warp = (row_end - 1) // per_warp
                    slot0 = Int32(1)
                    if row_begin == b:
                        slot0 = Int32(0)
                    half = warp >> 1  # centers 2*warp, 2*warp+1 lie in this half
                    acc = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    for x in cutlass.range_constexpr(8):
                        acc[x] = Float32(0.0)
                    vals = cute.make_rmem_tensor(
                        cute.make_layout(8 * COMBINE_BATCH), Float32
                    )
                    flags = Int32(0)
                    warps_in_row = last_warp - w + 1
                    for c0 in cutlass.range(0, warps_in_row, 32, unroll=1):
                        lane_flag = Int32(0)
                        if c0 + lane < warps_in_row:
                            lane_slot = (w + c0 + lane) * 2
                            if c0 + lane == 0:
                                lane_slot = w * 2 + slot0
                            lane_flag = ldg_i32(a_pflag + Int64(lane_slot) * 4)
                        flags = flags | lane_flag
                        count = cutlass.min(Int32(32), warps_in_row - c0)
                        for j0 in cutlass.range(0, count, COMBINE_BATCH, unroll=1):
                            # issue every load of the batch, then add in order
                            for u in cutlass.range_constexpr(COMBINE_BATCH):
                                f = cute.arch.shuffle_sync(lane_flag, (j0 + u) & 31)
                                for x in cutlass.range_constexpr(8):
                                    vals[8 * u + x] = Float32(0.0)
                                if j0 + u < count and ((f >> half) & 1) != 0:
                                    slot_index = (w + c0 + j0 + u) * 2
                                    if c0 + j0 + u == 0:
                                        slot_index = w * 2 + slot0
                                    a_slot = (
                                        a_part
                                        + (
                                            Int64(slot_index) * PART_FLOATS
                                            + (2 * warp) * DI
                                            + lane * 4
                                        )
                                        * 4
                                    )
                                    v0 = ldg_v4_f32(a_slot)
                                    v1 = ldg_v4_f32(a_slot + DI * 4)
                                    for c in cutlass.range_constexpr(4):
                                        vals[8 * u + c] = v0[c]
                                        vals[8 * u + 4 + c] = v1[c]
                            for u in cutlass.range_constexpr(COMBINE_BATCH):
                                f = cute.arch.shuffle_sync(lane_flag, (j0 + u) & 31)
                                if j0 + u < count and ((f >> half) & 1) != 0:
                                    for x in cutlass.range_constexpr(8):
                                        acc[x] = acc[x] + vals[8 * u + x]
                    for dd in cutlass.range_constexpr(5):
                        flags = flags | cute.arch.shuffle_sync_bfly(flags, 1 << dd)
                    if ((flags >> half) & 1) != 0:
                        for cc in cutlass.range_constexpr(2):
                            center = 2 * warp + cc
                            if last_row + center < center_rows:
                                out_addr = (
                                    a_dki + (Int64(last_row + center) * DI + lane * 4) * 4
                                )
                                if accumulate != 0:
                                    previous = ldg_v4_f32(out_addr)
                                    for component in cutlass.range_constexpr(4):
                                        acc[4 * cc + component] = (
                                            previous[component] + acc[4 * cc + component]
                                        )
                                stg_v4_f32(
                                    out_addr,
                                    acc[4 * cc],
                                    acc[4 * cc + 1],
                                    acc[4 * cc + 2],
                                    acc[4 * cc + 3],
                                )


_DET_COMPILE_CACHE = {}


def compile_det_kernels(device, deterministic=True):
    """Compile paired CSR / dKI helpers once per static execution mode."""
    import torch
    from cutlass import BFloat16

    capability = torch.cuda.get_device_capability(device)
    key = ("compact_kl_paired_dki", capability, deterministic)
    if key in _DET_COMPILE_CACHE:
        return _DET_COMPILE_CACHE[key]
    (
        rows1,
        selections,
        delta_rows,
        index_heads,
        centers,
        parts,
        flags,
        scratch,
        cursors,
        queries,
        records,
    ) = (cute.sym_int() for _ in range(11))
    # unordered mode: list / slot / row outputs are one packed record array
    outputs = selections if deterministic else records

    def fake(dtype, shape, alignment=16):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=alignment,
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        scan_sums = compile_or_load(
            ("compact_csr_combine_scan_sums", capability),
            lambda: cute.compile(
                CsrChunkSums(),
                fake(Int32, (scratch,), 4),
                fake(Int32, (rows1,), 4),
                stream,
                options="--enable-tvm-ffi",
            ),
            log_prefix="kl_deterministic",
        )
        scan_offsets = compile_or_load(
            ("compact_csr_combine_scan_offsets", capability),
            lambda: cute.compile(
                CsrScanOffsets(),
                fake(Int32, (scratch,), 4),
                fake(Int32, (rows1,), 4),
                fake(Int32, (cursors,), 4),
                stream,
                options="--enable-tvm-ffi",
            ),
            log_prefix="kl_deterministic",
        )
        fill_rows = compile_or_load(
            ("compact_csr_combine_fill_rows", *key[1:]),
            lambda: cute.compile(
                CsrFillEntries(packed=not deterministic),
                fake(Int32, (selections,), 4),
                fake(Int32, (queries, CAP), 4),
                fake(Int32, (queries, 8), 16),
                fake(Int32, (rows1,), 4),
                fake(Int32, (selections,), 4),
                fake(Int32, (outputs,), 16 if not deterministic else 4),
                fake(Int32, (outputs,), 4),
                fake(Int32, (outputs,), 4) if not deterministic else None,
                Int32(0),
                stream,
                options="--enable-tvm-ffi",
            ),
            log_prefix="kl_deterministic",
        )
        sort_rows = None
        if deterministic:
            sort_rows = compile_or_load(
                ("compact_csr_combine_sort_rows", *key[1:]),
                lambda: cute.compile(
                    SortCsrRowsDet(),
                    fake(Int32, (rows1,), 4),
                    fake(Int32, (selections,), 4),
                    fake(Int32, (selections,), 4),
                    fake(Int32, (selections,), 4),
                    fake(Int32, (selections,), 4),
                    fake(Int32, (selections,), 4),
                    Int32(1),
                    Int32(1),
                    stream,
                    options="--enable-tvm-ffi",
                ),
                log_prefix="kl_deterministic",
            )

        reduce_rows = compile_or_load(
            ("compact_csr_combine_reduce_rows", *key[1:]),
            lambda: cute.compile(
                SparseKlDkiReduceDet() if deterministic else SparseKlDkiReducePaired(),
                fake(Int32, (rows1,), 4),
                fake(Int32, (selections,), 4),
                fake(Int32, (selections,), 4),
                fake(Int32, (selections,), 4),
                fake(BFloat16, (delta_rows, 16)),
                fake(BFloat16, (index_heads, 128)),
                fake(Float32, (centers, 128)),
                fake(Float32, (parts,), 16),
                fake(Int32, (flags,), 4),
                Int32(1),
                Float32(1.0),
                stream,
                options="--enable-tvm-ffi",
            ),
            log_prefix="kl_deterministic",
        )
        combine_rows = None
        if deterministic:
            combine_rows = compile_or_load(
                ("compact_csr_combine_combine_rows", *key[1:]),
                lambda: cute.compile(
                    CombineSplitRowsDet(),
                    fake(Int32, (rows1,), 4),
                    fake(Int32, (selections,), 4),
                    fake(Float32, (parts,), 16),
                    fake(Int32, (flags,), 4),
                    fake(Float32, (centers, 128)),
                    Int32(1),
                    Int32(0),
                    stream,
                    options="--enable-tvm-ffi",
                ),
                log_prefix="kl_deterministic",
            )

    _DET_COMPILE_CACHE[key] = (
        scan_sums,
        scan_offsets,
        fill_rows,
        sort_rows,
        reduce_rows,
        combine_rows,
    )
    return _DET_COMPILE_CACHE[key]
