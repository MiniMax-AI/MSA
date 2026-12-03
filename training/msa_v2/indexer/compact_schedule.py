"""Device-only metadata preparation for compact Indexer inputs."""

from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
import cuda.bindings.driver as cuda


TASK_WORDS = 8
SPLIT_WORK_UNITS = 256
MIN_SPLIT_TILES = 128
MAX_PARTIALS = 2 * SPLIT_WORK_UNITS
RING_MEAN_TILES = 256
SCAN_THREADS = 256


@dsl_user_op
def metadata_error(*, loc=None, ip=None):
    """Fail asynchronously without copying a status word to the host."""
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def upper_bound(mValues: cute.Tensor, value: cutlass.Int64):
    lo = cutlass.Int32(0)
    hi = cutlass.Int32(cute.size(mValues))
    while lo < hi:
        mid = (lo + hi) // 2
        if mValues[mid] <= value:
            lo = mid + 1
        else:
            hi = mid
    return lo


class CompactSchedule:
    """Build bounded work tables, stable ordering and compact score offsets."""

    def __init__(self, q_per_topk_cta: int):
        self.q_per_topk_cta = q_per_topk_cta

    @cute.jit
    def __call__(
        self,
        mCuQ: cute.Tensor,
        mCuK: cute.Tensor,
        mCuKi: cute.Tensor,
        mRoots: Optional[cute.Tensor],
        mTasks: cute.Tensor,
        mMerge: cute.Tensor,
        mRowLengths: cute.Tensor,
        mRowOffsets: cute.Tensor,
        mTopkBatch: cute.Tensor,
        mTopkQuery: cute.Tensor,
        buckets: tuple,
        buffers: tuple,
        scan_buffers: tuple,
        stream: cuda.CUstream = None,
    ):
        (
            base,
            counts,
            count_prefix,
            tiles,
            tile_prefix,
            chunks,
            chunk_prefix,
            partials,
            partial_prefix,
            splits,
            split_prefix,
            alternate,
            ranks,
            histogram,
            histogram_prefix,
            aligned_rows,
        ) = buffers
        self.scan(counts, count_prefix, scan_buffers, stream)
        self.base_tasks(mCuQ, mCuK, mCuKi, mRoots, count_prefix, base, tiles).launch(
            grid=(cute.ceil_div(cute.size(tiles), SCAN_THREADS), 1, 1),
            block=(SCAN_THREADS, 1, 1),
            stream=stream,
        )
        self.scan(tiles, tile_prefix, scan_buffers, stream)
        self.split_counts(
            tiles, tile_prefix, count_prefix, chunks, partials, splits
        ).launch(
            grid=(cute.ceil_div(cute.size(tiles), SCAN_THREADS), 1, 1),
            block=(SCAN_THREADS, 1, 1),
            stream=stream,
        )
        self.scan(chunks, chunk_prefix, scan_buffers, stream)
        self.scan(partials, partial_prefix, scan_buffers, stream)
        self.scan(splits, split_prefix, scan_buffers, stream)
        work_capacity = cute.size(mTasks) // TASK_WORDS - 1
        self.clear_tables(mTasks, mMerge).launch(
            grid=(
                cute.ceil_div(cute.size(mTasks) + cute.size(mMerge), SCAN_THREADS),
                1,
                1,
            ),
            block=(SCAN_THREADS, 1, 1),
            stream=stream,
        )
        self.expand(
            base,
            tiles,
            chunks,
            chunk_prefix,
            partial_prefix,
            split_prefix,
            tile_prefix,
            mCuKi,
            mTasks,
            mMerge,
        ).launch(
            grid=(cute.ceil_div(cute.size(tiles), SCAN_THREADS), 1, 1),
            block=(SCAN_THREADS, 1, 1),
            stream=stream,
        )
        # Four stable byte passes retain fragment/query/chunk order on ties.
        for byte in cutlass.range_constexpr(4):
            source = mTasks if byte % 2 == 0 else alternate
            target = alternate if byte % 2 == 0 else mTasks
            self.radix_rank(source, ranks, histogram, work_capacity, byte * 8).launch(
                grid=(cute.ceil_div(work_capacity, SCAN_THREADS), 1, 1),
                block=(SCAN_THREADS, 1, 1),
                stream=stream,
            )
            self.scan(histogram, histogram_prefix, scan_buffers, stream)
            self.radix_scatter(
                source,
                target,
                ranks,
                histogram,
                histogram_prefix,
                work_capacity,
                byte * 8,
            ).launch(
                grid=(cute.ceil_div(work_capacity, SCAN_THREADS), 1, 1),
                block=(SCAN_THREADS, 1, 1),
                stream=stream,
            )
        self.rows(mCuQ, mCuK, mRoots, mRowLengths, aligned_rows).launch(
            grid=(cute.ceil_div(cute.size(mRowLengths), SCAN_THREADS), 1, 1),
            block=(SCAN_THREADS, 1, 1),
            stream=stream,
        )
        offsets = cute.make_tensor(mRowOffsets.iterator + 1, aligned_rows.layout)
        self.scan(aligned_rows, offsets, scan_buffers, stream)
        self.topk_buckets(mCuQ, mRowLengths, mTopkBatch, mTopkQuery, buckets).launch(
            grid=(cute.ceil_div(cute.size(mTopkBatch), SCAN_THREADS), 1, 1),
            block=(SCAN_THREADS, 1, 1),
            stream=stream,
        )

    @cute.jit
    def validate_only(
        self, q, k, ki, roots, counts, offsets, stream: cuda.CUstream = None
    ):
        self.validate(q, k, ki, roots, counts, offsets).launch(
            grid=(cute.ceil_div(cute.size(counts), SCAN_THREADS), 1, 1),
            block=(SCAN_THREADS, 1, 1),
            stream=stream,
        )

    @cute.jit
    def scan(self, values, output, buffers, stream):
        """Inclusive int64 scan; fixed-depth hierarchy covers int32 extents."""
        sums1, prefix1, sums2, prefix2, sums3, prefix3, last = buffers
        n1 = cute.ceil_div(cute.size(values), SCAN_THREADS)
        n2 = cute.ceil_div(n1, SCAN_THREADS)
        n3 = cute.ceil_div(n2, SCAN_THREADS)
        a = cute.make_tensor(sums1.iterator, cute.make_layout(n1))
        b = cute.make_tensor(prefix1.iterator, cute.make_layout(n1))
        c = cute.make_tensor(sums2.iterator, cute.make_layout(n2))
        d = cute.make_tensor(prefix2.iterator, cute.make_layout(n2))
        e = cute.make_tensor(sums3.iterator, cute.make_layout(n3))
        f = cute.make_tensor(prefix3.iterator, cute.make_layout(n3))
        self.scan_blocks(values, output, a).launch(
            grid=(n1, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream
        )
        if n1 > 1:
            self.scan_blocks(a, b, c).launch(
                grid=(n2, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream
            )
            if n2 > 1:
                self.scan_blocks(c, d, e).launch(
                    grid=(n3, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream
                )
                if n3 > 1:
                    self.scan_blocks(e, f, last).launch(
                        grid=(1, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream
                    )
                    self.scan_add(d, f).launch(
                        grid=(n3, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream
                    )
                self.scan_add(b, d).launch(
                    grid=(n2, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream
                )
            self.scan_add(output, b).launch(
                grid=(n1, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream
            )

    @cute.kernel
    def scan_blocks(
        self, values: cute.Tensor, output: cute.Tensor, totals: cute.Tensor
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        lane = tid % 32
        warp = tid // 32
        smem = utils.SmemAllocator()
        sWarp = smem.allocate_tensor(cutlass.Int64, cute.make_layout(8), 8)
        value = cutlass.Int64(0)
        if idx < cute.size(values):
            value = values[idx]
        for step in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(value, offset=1 << step, mask_and_clamp=0)
            if lane >= (1 << step):
                value += other
        if lane == 31:
            sWarp[warp] = value
        cute.arch.sync_threads()
        before = cutlass.Int64(0)
        for w in cutlass.range(0, warp, 1):
            before += sWarp[w]
        value += before
        if idx < cute.size(values):
            output[idx] = value
        if tid == SCAN_THREADS - 1:
            totals[bid] = value

    @cute.kernel
    def scan_add(self, values: cute.Tensor, prefixes: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        if bid > 0 and idx < cute.size(values):
            values[idx] += prefixes[bid - 1]

    @cute.kernel
    def validate(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        ki: cute.Tensor,
        roots: Optional[cute.Tensor],
        counts: cute.Tensor,
        offsets: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        b = bid * SCAN_THREADS + tid
        if b == 0:
            offsets[0] = cutlass.Int64(0)
            if (
                q[0] != 0
                or k[0] != 0
                or ki[0] != 0
                or q[cute.size(q) - 1] != cute.size(offsets) - 1
            ):
                metadata_error()
        if b < cute.size(counts):
            root = b
            if cutlass.const_expr(roots is not None):
                root = roots[b]
            valid_root = root >= 0 and root <= b
            valid_offsets = (
                q[b] >= 0
                and q[b + 1] >= q[b]
                and k[b] >= 0
                and k[b + 1] >= k[b]
                and ki[b] >= 0
                and ki[b + 1] >= ki[b]
            )
            if not valid_root or not valid_offsets:
                metadata_error()
            else:
                seq_k = cutlass.Int64(k[b + 1]) - k[root]
                if cutlass.Int64(ki[b + 1]) - ki[root] < cute.ceil_div(seq_k, 4):
                    metadata_error()
                counts[b] = cute.ceil_div(cutlass.Int64(q[b + 1]) - q[b], 16)

    @cute.kernel
    def base_tasks(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        ki: cute.Tensor,
        roots: Optional[cute.Tensor],
        prefixes: cute.Tensor,
        records: cute.Tensor,
        tiles: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        if idx < cute.size(tiles):
            tiles[idx] = cutlass.Int64(0)
            if idx < prefixes[cute.size(prefixes) - 1]:
                b = upper_bound(prefixes, cutlass.Int64(idx))
                before = cutlass.Int64(0)
                if b > 0:
                    before = prefixes[b - 1]
                qb = cutlass.Int32((idx - before) * 16)
                root = b
                if cutlass.const_expr(roots is not None):
                    root = roots[b]
                sq = q[b + 1] - q[b]
                sk = k[b + 1] - k[root]
                visible = max(0, min(sk, sk - sq + min(sq, qb + 16)))
                nt = cute.ceil_div(cutlass.Int64(visible), 512)
                tiles[idx] = nt
                for word in cutlass.range_constexpr(TASK_WORDS):
                    value = (
                        q[b],
                        ki[root],
                        sq,
                        sk,
                        qb,
                        cutlass.Int32(nt),
                        cutlass.Int32(0),
                        cutlass.Int32(-1),
                    )[word]
                    records[idx * TASK_WORDS + word] = value

    @cute.kernel
    def split_counts(
        self,
        tiles: cute.Tensor,
        total: cute.Tensor,
        q_prefix: cute.Tensor,
        chunks: cute.Tensor,
        partials: cute.Tensor,
        splits: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        if idx < cute.size(tiles):
            cap = max(
                cutlass.Int64(MIN_SPLIT_TILES),
                cute.ceil_div(total[cute.size(total) - 1], SPLIT_WORK_UNITS),
            )
            count = cutlass.Int64(0)
            if idx < q_prefix[cute.size(q_prefix) - 1]:
                count = max(cutlass.Int64(1), (tiles[idx] + cap - 1) // cap)
            chunks[idx] = count
            partials[idx] = cutlass.Int64(0)
            splits[idx] = cutlass.Int64(0)
            if count > 1:
                partials[idx] = count
                splits[idx] = cutlass.Int64(1)

    @cute.kernel
    def clear_tables(self, tasks: cute.Tensor, merge: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        if idx < cute.size(tasks):
            value = cutlass.Int32(0)
            if idx % TASK_WORDS == 4 or idx % TASK_WORDS == 7:
                value = cutlass.Int32(-1)
            tasks[idx] = value
        elif idx < cute.size(tasks) + cute.size(merge):
            merge[idx - cute.size(tasks)] = cutlass.Int32(0)

    @cute.kernel
    def expand(
        self,
        base: cute.Tensor,
        tiles: cute.Tensor,
        chunks: cute.Tensor,
        chunk_prefix: cute.Tensor,
        partial_prefix: cute.Tensor,
        split_prefix: cute.Tensor,
        tile_prefix: cute.Tensor,
        ki: cute.Tensor,
        tasks: cute.Tensor,
        merge: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        last = cute.size(chunks) - 1
        if idx == 0:
            count = chunk_prefix[last]
            if (
                count > cute.size(tasks) // TASK_WORDS - 1
                or partial_prefix[last] > MAX_PARTIALS
                or split_prefix[last] > SPLIT_WORK_UNITS
            ):
                metadata_error()
            h = cute.size(tasks) - TASK_WORDS
            tasks[h] = cutlass.Int32(count)
            tasks[h + 1] = cutlass.Int32(partial_prefix[last])
            tasks[h + 2] = cutlass.Int32(split_prefix[last])
            tasks[h + 3] = cutlass.Int32(tile_prefix[last] < RING_MEAN_TILES * count)
            tasks[h + 4] = ki[cute.size(ki) - 1]
        if idx < cute.size(chunks):
            count = cutlass.Int32(chunks[idx])
            if count > 0:
                first = cutlass.Int32(chunk_prefix[idx]) - count
                partial = cutlass.Int32(partial_prefix[idx]) - count
                nt = cutlass.Int32(tiles[idx])
                begin = cutlass.Int32(0)
                for c in cutlass.range(count):
                    size = nt // count + cutlass.Int32(c < nt % count)
                    target = (first + c) * TASK_WORDS
                    for word in cutlass.range_constexpr(5):
                        tasks[target + word] = base[idx * TASK_WORDS + word]
                    tasks[target + 5] = size
                    tasks[target + 6] = begin
                    slot = cutlass.Int32(-1)
                    if count > 1:
                        slot = partial + c
                    tasks[target + 7] = slot
                    begin += size
                if count > 1:
                    row = (cutlass.Int32(split_prefix[idx]) - 1) * 4
                    qb = base[idx * TASK_WORDS + 4]
                    merge[row] = base[idx * TASK_WORDS] + qb
                    merge[row + 1] = min(16, base[idx * TASK_WORDS + 2] - qb)
                    merge[row + 2] = partial
                    merge[row + 3] = count

    @cute.kernel
    def radix_rank(
        self,
        records: cute.Tensor,
        ranks: cute.Tensor,
        histogram: cute.Tensor,
        count: cutlass.Int32,
        shift: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        blocks = cute.ceil_div(count, SCAN_THREADS)
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        sHist = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8 * 256), 4)
        for w in cutlass.range_constexpr(8):
            sHist[w * 256 + tid] = cutlass.Int32(0)
        cute.arch.sync_threads()
        digit = cutlass.Int32(-1)
        if idx < count:
            key = ~cutlass.Uint32(records[idx * TASK_WORDS + 5])
            digit = cutlass.Int32((key >> shift) & 255)
        rank = cutlass.Int32(0)
        population = cutlass.Int32(0)
        for l in cutlass.range_constexpr(32):
            other = cute.arch.shuffle_sync(digit, l)
            if digit == other:
                population += 1
                if lane > l:
                    rank += 1
        if idx < count and rank == 0:
            sHist[warp * 256 + digit] = population
        cute.arch.sync_threads()
        if idx < count:
            for w in cutlass.range(warp):
                rank += sHist[w * 256 + digit]
            ranks[idx] = rank
        total = cutlass.Int64(0)
        for w in cutlass.range_constexpr(8):
            total += sHist[w * 256 + tid]
        histogram[tid * blocks + bid] = total

    @cute.kernel
    def radix_scatter(
        self,
        source: cute.Tensor,
        target: cute.Tensor,
        ranks: cute.Tensor,
        histogram: cute.Tensor,
        prefix: cute.Tensor,
        count: cutlass.Int32,
        shift: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        if idx < count:
            key = ~cutlass.Uint32(source[idx * TASK_WORDS + 5])
            digit = cutlass.Int32((key >> shift) & 255)
            pos = digit * cute.ceil_div(count, SCAN_THREADS) + bid
            dst = prefix[pos] - histogram[pos] + ranks[idx]
            for word in cutlass.range_constexpr(TASK_WORDS):
                target[dst * TASK_WORDS + word] = source[idx * TASK_WORDS + word]

    @cute.kernel
    def rows(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        roots: Optional[cute.Tensor],
        lengths: cute.Tensor,
        aligned: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        if idx < cute.size(lengths):
            b = upper_bound(q, cutlass.Int64(idx)) - 1
            root = b
            if cutlass.const_expr(roots is not None):
                root = roots[b]
            sk = k[b + 1] - k[root]
            visible = max(0, min(sk, sk - (q[b + 1] - idx) + 1))
            length = cute.ceil_div(cutlass.Int64(visible), 16)
            lengths[idx] = cutlass.Int32(length)
            aligned[idx] = cute.ceil_div(length, 32) * 32

    @cute.kernel
    def topk_buckets(
        self,
        q: cute.Tensor,
        lengths: cute.Tensor,
        batch: cute.Tensor,
        query: cute.Tensor,
        buckets: tuple,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        idx = bid * SCAN_THREADS + tid
        if idx < cute.size(batch):
            b = cutlass.Int32(-1)
            qb = cutlass.Int32(0)
            # The generic builder only initializes the current logical extent,
            # while a reused allocation can still contain an older, larger plan.
            active_slots = (
                cutlass.Int64(q[cute.size(q) - 1])
                + cutlass.Int64(cute.size(q) - 1) * (self.q_per_topk_cta - 1)
            ) // self.q_per_topk_cta
            if idx < active_slots:
                b = batch[idx]
                qb = query[idx]
            family = cutlass.Int32(-1)
            if b >= 0:
                logical_q = qb
                if cutlass.const_expr(self.q_per_topk_cta == 4):
                    logical_q = cute.ceil_div(q[b + 1] - q[b], 4) * 4 - 4 - qb
                end = min(q[b] + logical_q + self.q_per_topk_cta, q[b + 1])
                family = cutlass.Int32(lengths[end - 1] > 512)
            for f in cutlass.range_constexpr(2):
                value = cutlass.Int32(-1)
                if family == f:
                    value = b
                buckets[2 * f][idx] = value
                buckets[2 * f + 1][idx] = qb


class CompactScheduleCheck:
    """Validate host-known bounds before any GEMM or TopK consumes a plan."""

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        ki: cute.Tensor,
        roots: Optional[cute.Tensor],
        offsets: cute.Tensor,
        rows: cutlass.Int32,
        max_q: cutlass.Int32,
        max_k: cutlass.Int32,
        capacity: cutlass.Int64,
        stream: cuda.CUstream = None,
    ):
        self.kernel(q, k, ki, roots, offsets, rows, max_q, max_k, capacity).launch(
            grid=(cute.ceil_div(cute.size(q) - 1, SCAN_THREADS), 1, 1),
            block=(SCAN_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        ki: cute.Tensor,
        roots: Optional[cute.Tensor],
        offsets: cute.Tensor,
        rows: cutlass.Int32,
        max_q: cutlass.Int32,
        max_k: cutlass.Int32,
        capacity: cutlass.Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        b = bid * SCAN_THREADS + tid
        if b == 0:
            if (
                ki[cute.size(ki) - 1] != rows
                or offsets[cute.size(offsets) - 1] > capacity
            ):
                metadata_error()
        if b < cute.size(q) - 1:
            root = b
            if cutlass.const_expr(roots is not None):
                root = roots[b]
            if q[b + 1] - q[b] > max_q or k[b + 1] - k[root] > max_k:
                metadata_error()
