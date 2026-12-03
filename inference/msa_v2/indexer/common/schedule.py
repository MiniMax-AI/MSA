"""Device schedule of the Q8KV4 indexer score GEMM for many requests.

The host lists the query tasks of a plan from ``cu_seqlens_q`` alone: one
skeleton row per (request, query panel) of each score family the plan launches.
This single-CTA kernel, launched by ``plan`` (and by every in-place refresh),
reads the device ``seq_lens`` and ``page_table`` and writes everything the
score GEMM needs at launch time:

* a task table: per task the causal K tile count, the score-row end (the
  sentinel bound) and the operand bases. With ``skip_full_rows`` (persistent
  families only) a task whose last stored query sees at most
  ``SKIP_FULL_MAX_VISIBLE`` tokens (every row of it has at most TopK visible
  blocks, which the selector takes without reading a score) gets no K tiles,
  and such tasks are moved, in order, behind every task with tiles: the
  persistent ranges never reach them, and the score GEMM writes only the
  sentinel over their rows' score range;
* per-CTA work entries of the tiled and cluster schedules: task, K tile
  range, sentinel tail and, for paged operands, the CTA's first physical
  pages, so a CTA reads its whole assignment in one round trip. ``uniform``
  families split every task's score range into the same number of K
  partitions and order the tasks longest first (LPT); ``balanced`` families
  (decode) deal the plan's total K tiles over a fixed grid in proportion to
  each task's tiles (``BALANCED_EXACT``: with the smallest chunk that fits
  the grid); ``segmented`` families split the concatenated tiles evenly over
  the grid, CTAs crossing task boundaries;
* per-CTA ranges of the persistent schedules over the concatenated
  (task, K tile) sequence;
* the page list of the paged K dequant stage (extend requests);
* ``cu_seqlens_k`` and the per-row visible block counts of the TopK selector.

All schedule outputs depend only on lengths and page mappings, never on
cache contents, and the score GEMM's scores do not depend on the schedule.
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cuda.bindings.driver as cuda

from inference.msa_v2.indexer.common.topk import (
    _warp_scan_inclusive,
    _warp_sum_s32,
)

# Host skeleton row of one query task.
SKEL_WORDS = 8
SKEL_REQUEST = 0  # request index b
SKEL_Q_START = 1  # global row of the request's query 0 (Q and TopK rows)
SKEL_SCORE_START = 2  # score-surface row of the request's query 0
SKEL_Q_BEGIN = 3  # request-local first query of the task
SKEL_Q_END = 4  # request-local end of the queries the task stores
SKEL_SEQ_Q = 5  # queries of the request (bottom-right causal alignment)
SKEL_K_SLOT = 6  # E4M3 workspace slot of the request (K dequant), else -1

# Task table row written by the schedule.
TASK_WORDS = 16
TASK_Q_START = 0
TASK_SCORE_START = 1
TASK_Q_BEGIN = 2
TASK_Q_END = 3
TASK_SEQ_Q = 4
TASK_SEQ_K = 5
TASK_TILES = 6  # causal K tiles of the task's last stored query
TASK_TILE_PREFIX = 7  # K tiles of all earlier tasks (persistent)
TASK_ROW_END = 8  # score blocks [0, row_end) every row of the task writes
TASK_K_BASE = 9  # E4M3 workspace center row of the request's center 0
TASK_PAGE_ROW = 10  # page-table element offset of the request's row
TASK_CTA_PREFIX = 11  # CTAs of all earlier tasks (balanced)
TASK_RANK = 12  # launch slot of the task (uniform, longest first)
TASK_CTAS = 13  # CTAs dealt to the task (balanced)

# Per-CTA work entry of the tiled and cluster schedules, indexed by
# blockIdx.x * gridDim.y + blockIdx.y.
WORK_WORDS = 32
WORK_VALID = 0
WORK_Q_START = 1
WORK_SCORE_START = 2
WORK_Q_BEGIN = 3
WORK_Q_END = 4
WORK_SEQ_Q = 5
WORK_SEQ_K = 6
WORK_TILE_BEGIN = 7  # first K tile of this CTA
WORK_COMPUTE_TILES = 8  # K tiles this CTA computes from WORK_TILE_BEGIN
WORK_PAD_END = 9  # end block of this CTA's sentinel tail
WORK_TASK_TILES = 10  # K tiles of the whole task (cluster mailboxes)
WORK_K_BASE = 11
WORK_PAGE_ROW = 12
# Fused-dequant tile group the CTA's math threads have started (kernel-side
# shared-memory progress word; the schedule writes 0).
WORK_GROUP = 13
# Segment count of a ``SEGMENTED`` CTA (its first entry only).
WORK_SEGMENTS = 14
WORK_PAGES = 16  # first WORK_INLINE_PAGES physical pages of the CTA's tiles
WORK_INLINE_PAGES = 16
# Work entries per CTA of a ``SEGMENTED`` family: CTA c's entries are
# c * SEGMENT_MAX_ENTRIES + s, one per task segment s it computes.
SEGMENT_MAX_ENTRIES = 4
# A segmented family deals single segments (``BALANCED_EXACT``) unless that
# deal's largest CTA share exceeds the even share by more than this many tiles.
SEGMENT_MIN_GAIN_TILES = 2

# Per-CTA (or per CTA pair) range of a persistent schedule.
PERSIST_WORDS = 4
PERSIST_W_BEGIN = 0
PERSIST_W_END = 1
PERSIST_FIRST_TASK = 2


class ScheduleMode:
    """Work decomposition of one score family (a runtime scalar of the kernel)."""

    NONE = 0
    UNIFORM = 1
    BALANCED = 2
    PERSISTENT = 3
    # BALANCED with the smallest chunk whose CTA counts fit ``target`` CTAs
    # (the grid): no CTA past the resident ones, every task's CTAs as even as
    # whole tiles allow.
    BALANCED_EXACT = 4
    # Even split of the concatenated (task, K tile) sequence over the grid:
    # a CTA computes up to SEGMENT_MAX_ENTRIES task segments, one after the
    # other (``BALANCED_EXACT`` single segments when some CTA would cross
    # more tasks).
    SEGMENTED = 5


PAGE_SIZE = 128
BLOCK_SIZE = 16
CENTERS_PER_BLOCK = 4
CENTERS_PER_PAGE = PAGE_SIZE // BLOCK_SIZE * CENTERS_PER_BLOCK
# Score rows are stored in 32-block granules (the score GEMM tile of 128 centers).
SCORE_ROW_ALIGN = 32
# K dequant converts whole 256-center tiles (eight pages) of each request, the
# widest K tile of any schedule; workspace slots are sized in this granule.
K_DEQUANT_PAGE_ALIGN = 8
# ``skip_full_rows``: tasks whose last stored query sees at most this many
# tokens (TopK = 128 visible blocks of 16 tokens) compute no K tiles.
SKIP_FULL_MAX_VISIBLE = 128 * BLOCK_SIZE


class IndexerScheduleSm100:
    """One CTA that turns lengths and page tables into score work tables.

    ``paged`` resolves the inline physical pages of fused-dequant CTAs and
    builds the K dequant page list; contiguous plans address K by logical
    center and skip both.
    """

    def __init__(self, *, paged: bool):
        self.paged = paged
        self.threads = 1024
        self.warps = self.threads // 32

    @cute.jit
    def __call__(
        self,
        mSeqLens: cute.Tensor,
        mPageTable: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mDecodeSkel: cute.Tensor,
        mDecodeSegs: cute.Tensor,
        mDecodeTasks: cute.Tensor,
        mDecodeWork: cute.Tensor,
        mExtendSkel: cute.Tensor,
        mExtendSegs: cute.Tensor,
        mExtendTasks: cute.Tensor,
        mExtendWork: cute.Tensor,
        mPersistWork: cute.Tensor,
        mKDequantReqs: cute.Tensor,
        mKDequantPages: cute.Tensor,
        mKDequantCount: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mRowVisible: cute.Tensor,
        row_begin: cutlass.Int32,
        num_rows: cutlass.Int32,
        batch: cutlass.Int32,
        page_row_stride: cutlass.Int32,
        row_stride_blocks: cutlass.Int32,
        ext_cap_pages: cutlass.Int32,
        k_dequant_requests: cutlass.Int32,
        d_tasks: cutlass.Int32,
        d_segs: cutlass.Int32,
        d_mode: cutlass.Int32,
        d_qpc: cutlass.Int32,
        d_tile_centers: cutlass.Int32,
        d_splits: cutlass.Int32,
        d_ctas: cutlass.Int32,
        d_target: cutlass.Int32,
        e_tasks: cutlass.Int32,
        e_segs: cutlass.Int32,
        e_mode: cutlass.Int32,
        e_qpc: cutlass.Int32,
        e_tile_centers: cutlass.Int32,
        e_splits: cutlass.Int32,
        e_ctas: cutlass.Int32,
        e_target: cutlass.Int32,
        skip_full_rows: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        self.kernel(
            mSeqLens,
            mPageTable,
            mCuSeqlensK,
            mDecodeSkel,
            mDecodeSegs,
            mDecodeTasks,
            mDecodeWork,
            mExtendSkel,
            mExtendSegs,
            mExtendTasks,
            mExtendWork,
            mPersistWork,
            mKDequantReqs,
            mKDequantPages,
            mKDequantCount,
            mCuSeqlensQ,
            mRowVisible,
            row_begin,
            num_rows,
            batch,
            page_row_stride,
            row_stride_blocks,
            ext_cap_pages,
            k_dequant_requests,
            d_tasks,
            d_segs,
            d_mode,
            d_qpc,
            d_tile_centers,
            d_splits,
            d_ctas,
            d_target,
            e_tasks,
            e_segs,
            e_mode,
            e_qpc,
            e_tile_centers,
            e_splits,
            e_ctas,
            e_target,
            skip_full_rows,
        ).launch(
            grid=(1, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _block_scan(
        self,
        value: cutlass.Int32,
        sScan: cute.Tensor,
        tid: cutlass.Int32,
    ) -> tuple[cutlass.Int32, cutlass.Int32]:
        """Return (exclusive prefix, total) of ``value`` over the CTA."""

        lane = tid % cutlass.Int32(32)
        warp = tid // cutlass.Int32(32)
        inclusive = _warp_scan_inclusive(value, lane, 32)
        if lane == cutlass.Int32(31):
            sScan[warp] = inclusive
        cute.arch.barrier()
        warp_total = sScan[lane]
        lower = cutlass.Int32(0)
        if lane < warp:
            lower = warp_total
        total = _warp_sum_s32(warp_total)
        prior = _warp_sum_s32(lower)
        # The scan buffer is rewritten by the next scan only after every
        # thread has read it.
        cute.arch.barrier()
        return prior + inclusive - value, total

    @cute.jit
    def _upper_bound(
        self,
        mTasks: cute.Tensor,
        word: cutlass.Constexpr[int],
        lo: cutlass.Int32,
        hi: cutlass.Int32,
        value: cutlass.Int32,
    ) -> cutlass.Int32:
        """First task in [lo, hi) whose ``word`` exceeds ``value`` (sorted)."""

        first = lo
        last = hi
        while first < last:
            mid = (first + last) // cutlass.Int32(2)
            if mTasks[mid * TASK_WORDS + word] <= value:
                first = mid + cutlass.Int32(1)
            else:
                last = mid
        return first

    @cute.jit
    def _lower_bound(
        self,
        mTasks: cute.Tensor,
        word: cutlass.Constexpr[int],
        lo: cutlass.Int32,
        hi: cutlass.Int32,
        value: cutlass.Int32,
    ) -> cutlass.Int32:
        """First task in [lo, hi) whose ``word`` is at least ``value`` (sorted)."""

        first = lo
        last = hi
        while first < last:
            mid = (first + last) // cutlass.Int32(2)
            if mTasks[mid * TASK_WORDS + word] < value:
                first = mid + cutlass.Int32(1)
            else:
                last = mid
        return first

    @cute.jit
    def _resolve_skel(
        self,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mSkel: cute.Tensor,
        task: cutlass.Int32,
        row_begin: cutlass.Int32,
        num_rows: cutlass.Int32,
    ):
        skel = task * cutlass.Int32(SKEL_WORDS)
        request = mSkel[skel + SKEL_REQUEST]
        q_start = mSkel[skel + SKEL_Q_START]
        score_start = mSkel[skel + SKEL_SCORE_START]
        q_begin = mSkel[skel + SKEL_Q_BEGIN]
        q_end = mSkel[skel + SKEL_Q_END]
        seq_q = mSkel[skel + SKEL_SEQ_Q]
        k_slot = mSkel[skel + SKEL_K_SLOT]
        seq_k = mSeqLens[request]
        if seq_q < cutlass.Int32(0):
            q_start = mCuSeqlensQ[request]
            seq_q = mCuSeqlensQ[request + cutlass.Int32(1)] - q_start
            score_start = q_start - row_begin
            win_lo = row_begin - q_start
            if win_lo < cutlass.Int32(0):
                win_lo = cutlass.Int32(0)
            if win_lo > seq_q:
                win_lo = seq_q
            win_hi = row_begin + num_rows - q_start
            if win_hi < cutlass.Int32(0):
                win_hi = cutlass.Int32(0)
            if win_hi > seq_q:
                win_hi = seq_q
            q_begin = win_lo + q_begin
            q_end = win_hi
        if q_end <= q_begin:
            q_start = cutlass.Int32(0)
            score_start = cutlass.Int32(0)
            q_begin = cutlass.Int32(0)
            q_end = cutlass.Int32(0)
            seq_q = cutlass.Int32(0)
            seq_k = cutlass.Int32(0)
        return request, q_start, score_start, q_begin, q_end, seq_q, k_slot, seq_k

    @cute.jit
    def _task_tiles(
        self,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mSkel: cute.Tensor,
        task: cutlass.Int32,
        row_begin: cutlass.Int32,
        num_rows: cutlass.Int32,
        qpc: cutlass.Int32,
        tile_centers: cutlass.Int32,
        skip_full_rows: cutlass.Int32,
    ) -> cutlass.Int32:
        """K tiles of skeleton task ``task``: the causal tiles of its last
        stored query (bottom-right causal), or none with ``skip_full_rows``
        when that query sees at most ``SKIP_FULL_MAX_VISIBLE`` tokens."""
        _, _, _, q_begin, q_end, seq_q, _, seq_k = self._resolve_skel(
            mSeqLens, mCuSeqlensQ, mSkel, task, row_begin, num_rows
        )
        last_q = q_begin + qpc
        if last_q > q_end:
            last_q = q_end
        visible = seq_k - seq_q + last_q
        if visible < cutlass.Int32(0):
            visible = cutlass.Int32(0)
        if visible > seq_k:
            visible = seq_k
        visible_centers = (
            (visible + cutlass.Int32(BLOCK_SIZE - 1)) // cutlass.Int32(BLOCK_SIZE)
        ) * cutlass.Int32(CENTERS_PER_BLOCK)
        tiles = (visible_centers + tile_centers - cutlass.Int32(1)) // tile_centers
        if skip_full_rows != cutlass.Int32(0):
            if visible <= cutlass.Int32(SKIP_FULL_MAX_VISIBLE):
                tiles = cutlass.Int32(0)
        return tiles

    @cute.jit
    def _write_task(
        self,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mSkel: cute.Tensor,
        mTasks: cute.Tensor,
        row_begin: cutlass.Int32,
        num_rows: cutlass.Int32,
        task: cutlass.Int32,
        dest: cutlass.Int32,
        tiles: cutlass.Int32,
        page_row_stride: cutlass.Int32,
        row_stride_blocks: cutlass.Int32,
        ext_cap_pages: cutlass.Int32,
    ) -> None:
        """Task-table row ``dest`` of skeleton task ``task`` with ``tiles`` K tiles."""
        request, q_start, score_start, q_begin, q_end, seq_q, k_slot, seq_k = (
            self._resolve_skel(mSeqLens, mCuSeqlensQ, mSkel, task, row_begin, num_rows)
        )
        # Every row writes its score blocks up to the request's own
        # 32-block-aligned row length (the bs=1 stride).
        row_end = (
            (seq_k + cutlass.Int32(BLOCK_SIZE - 1)) // cutlass.Int32(BLOCK_SIZE)
            + cutlass.Int32(SCORE_ROW_ALIGN - 1)
        ) // cutlass.Int32(SCORE_ROW_ALIGN) * cutlass.Int32(SCORE_ROW_ALIGN)
        if row_end > row_stride_blocks:
            row_end = row_stride_blocks
        k_base = cutlass.Int32(0)
        if k_slot >= cutlass.Int32(0):
            k_base = k_slot * ext_cap_pages * cutlass.Int32(CENTERS_PER_PAGE)
        row = dest * cutlass.Int32(TASK_WORDS)
        mTasks[row + TASK_Q_START] = q_start
        mTasks[row + TASK_SCORE_START] = score_start
        mTasks[row + TASK_Q_BEGIN] = q_begin
        mTasks[row + TASK_Q_END] = q_end
        mTasks[row + TASK_SEQ_Q] = seq_q
        mTasks[row + TASK_SEQ_K] = seq_k
        mTasks[row + TASK_TILES] = tiles
        mTasks[row + TASK_ROW_END] = row_end
        mTasks[row + TASK_K_BASE] = k_base
        mTasks[row + TASK_PAGE_ROW] = request * page_row_stride

    @cute.jit
    def _task_table(
        self,
        tid: cutlass.Int32,
        sScan: cute.Tensor,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mSkel: cute.Tensor,
        mTasks: cute.Tensor,
        row_begin: cutlass.Int32,
        num_rows: cutlass.Int32,
        tasks: cutlass.Int32,
        qpc: cutlass.Int32,
        tile_centers: cutlass.Int32,
        page_row_stride: cutlass.Int32,
        row_stride_blocks: cutlass.Int32,
        ext_cap_pages: cutlass.Int32,
        skip_full_rows: cutlass.Int32,
    ) -> None:
        """One task-table row per skeleton task, in skeleton order; with
        ``skip_full_rows`` the tasks with K tiles keep their order at the front
        and the tasks without (see ``_task_tiles``) follow them in theirs, so
        the tile prefix of every task without tiles is the plan's total."""
        if skip_full_rows == cutlass.Int32(0):
            for task in cutlass.range(tid, tasks, self.threads, unroll=1):
                tiles = self._task_tiles(
                    mSeqLens, mCuSeqlensQ, mSkel, task, row_begin, num_rows,
                    qpc, tile_centers, skip_full_rows,
                )
                self._write_task(
                    mSeqLens, mCuSeqlensQ, mSkel, mTasks, row_begin, num_rows,
                    task, task, tiles, page_row_stride, row_stride_blocks, ext_cap_pages,
                )
        else:
            num_chunks = (tasks + cutlass.Int32(self.threads - 1)) // cutlass.Int32(
                self.threads
            )
            # Pass 1: the number of tasks with K tiles (where the others start).
            live_total = cutlass.Int32(0)
            for chunk in cutlass.range(num_chunks, unroll=1):
                task = chunk * cutlass.Int32(self.threads) + tid
                live = cutlass.Int32(0)
                if task < tasks:
                    tiles = self._task_tiles(
                        mSeqLens, mCuSeqlensQ, mSkel, task, row_begin, num_rows,
                        qpc, tile_centers, skip_full_rows,
                    )
                    if tiles > cutlass.Int32(0):
                        live = cutlass.Int32(1)
                _, chunk_live = self._block_scan(live, sScan, tid)
                live_total = live_total + chunk_live
            # Pass 2: stable compaction of both groups.
            live_carry = cutlass.Int32(0)
            for chunk in cutlass.range(num_chunks, unroll=1):
                task = chunk * cutlass.Int32(self.threads) + tid
                live = cutlass.Int32(0)
                tiles = cutlass.Int32(0)
                if task < tasks:
                    tiles = self._task_tiles(
                        mSeqLens, mCuSeqlensQ, mSkel, task, row_begin, num_rows,
                        qpc, tile_centers, skip_full_rows,
                    )
                    if tiles > cutlass.Int32(0):
                        live = cutlass.Int32(1)
                live_before, chunk_live = self._block_scan(live, sScan, tid)
                if task < tasks:
                    dest = live_carry + live_before
                    if live == cutlass.Int32(0):
                        # Tasks without tiles before this one: every earlier
                        # task minus the earlier tasks with tiles.
                        dest = live_total + task - live_carry - live_before
                    self._write_task(
                        mSeqLens, mCuSeqlensQ, mSkel, mTasks, row_begin, num_rows,
                        task, dest, tiles, page_row_stride, row_stride_blocks, ext_cap_pages,
                    )
                live_carry = live_carry + chunk_live

    @cute.jit
    def _tile_prefix(
        self,
        tid: cutlass.Int32,
        sScan: cute.Tensor,
        mTasks: cute.Tensor,
        tasks: cutlass.Int32,
        word: cutlass.Constexpr[int],
        prefix_word: cutlass.Constexpr[int],
    ) -> cutlass.Int32:
        """Exclusive prefix of ``word`` over the tasks; returns the total."""

        carry = cutlass.Int32(0)
        num_chunks = (tasks + cutlass.Int32(self.threads - 1)) // cutlass.Int32(
            self.threads
        )
        for chunk in cutlass.range(num_chunks, unroll=1):
            task = chunk * cutlass.Int32(self.threads) + tid
            value = cutlass.Int32(0)
            if task < tasks:
                value = mTasks[task * TASK_WORDS + word]
            exclusive, total = self._block_scan(value, sScan, tid)
            if task < tasks:
                mTasks[task * TASK_WORDS + prefix_word] = carry + exclusive
            carry = carry + total
        cute.arch.barrier()
        return carry

    @cute.jit
    def _write_work(
        self,
        mWork: cute.Tensor,
        mTasks: cute.Tensor,
        mPageTable: cute.Tensor,
        entry: cutlass.Int32,
        task: cutlass.Int32,
        tile_begin: cutlass.Int32,
        compute_tiles: cutlass.Int32,
        pad_end: cutlass.Int32,
        tile_centers: cutlass.Int32,
    ) -> None:
        row = task * cutlass.Int32(TASK_WORDS)
        base = entry * cutlass.Int32(WORK_WORDS)
        seq_k = mTasks[row + TASK_SEQ_K]
        page_row = mTasks[row + TASK_PAGE_ROW]
        mWork[base + WORK_VALID] = cutlass.Int32(1)
        mWork[base + WORK_Q_START] = mTasks[row + TASK_Q_START]
        mWork[base + WORK_SCORE_START] = mTasks[row + TASK_SCORE_START]
        mWork[base + WORK_Q_BEGIN] = mTasks[row + TASK_Q_BEGIN]
        mWork[base + WORK_Q_END] = mTasks[row + TASK_Q_END]
        mWork[base + WORK_SEQ_Q] = mTasks[row + TASK_SEQ_Q]
        mWork[base + WORK_SEQ_K] = seq_k
        mWork[base + WORK_TILE_BEGIN] = tile_begin
        mWork[base + WORK_COMPUTE_TILES] = compute_tiles
        mWork[base + WORK_PAD_END] = pad_end
        mWork[base + WORK_TASK_TILES] = mTasks[row + TASK_TILES]
        mWork[base + WORK_K_BASE] = mTasks[row + TASK_K_BASE]
        mWork[base + WORK_PAGE_ROW] = page_row
        mWork[base + WORK_GROUP] = cutlass.Int32(0)
        if cutlass.const_expr(self.paged):
            # Physical pages of the CTA's first tiles; pages past the
            # request's KV (or past its computed tiles) are never read.
            live_pages = (seq_k + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(
                PAGE_SIZE
            )
            pages_per_tile = tile_centers // cutlass.Int32(CENTERS_PER_PAGE)
            first_page = tile_begin * pages_per_tile
            page_end = (tile_begin + compute_tiles) * pages_per_tile
            if page_end > live_pages:
                page_end = live_pages
            for k in cutlass.range_constexpr(WORK_INLINE_PAGES):
                page = cutlass.Int32(0)
                logical = first_page + cutlass.Int32(k)
                if logical < page_end:
                    page = mPageTable[page_row + logical]
                mWork[base + WORK_PAGES + k] = page

    @cute.jit
    def _clear_work(self, mWork: cute.Tensor, entry: cutlass.Int32) -> None:
        mWork[entry * cutlass.Int32(WORK_WORDS) + WORK_VALID] = cutlass.Int32(0)

    @cute.jit
    def _uniform_work(
        self,
        tid: cutlass.Int32,
        mTasks: cute.Tensor,
        mSegs: cute.Tensor,
        mWork: cute.Tensor,
        mPageTable: cute.Tensor,
        tasks: cutlass.Int32,
        segs: cutlass.Int32,
        splits: cutlass.Int32,
        tile_centers: cutlass.Int32,
    ) -> None:
        """Every task's score range in ``splits`` partitions, longest task first.

        Tasks of one request are listed with non-decreasing tile counts, so
        the launch slot of a task (tile count descending, ties to the later
        task) is a sum of per-request binary searches. A single request
        launches its deepest panels first.
        """
        for task in cutlass.range(tid, tasks, self.threads, unroll=1):
            tiles = mTasks[task * TASK_WORDS + TASK_TILES]
            rank = cutlass.Int32(0)
            for seg in cutlass.range(segs, unroll=1):
                seg_lo = mSegs[seg]
                seg_hi = mSegs[seg + cutlass.Int32(1)]
                above = self._upper_bound(mTasks, TASK_TILES, seg_lo, seg_hi, tiles)
                rank = rank + seg_hi - above
                if seg_lo > task:
                    equal = self._lower_bound(
                        mTasks, TASK_TILES, seg_lo, seg_hi, tiles
                    )
                    rank = rank + above - equal
                elif seg_hi > task:
                    rank = rank + above - task - cutlass.Int32(1)
            mTasks[task * TASK_WORDS + TASK_RANK] = rank
        cute.arch.barrier()
        blocks_per_tile = tile_centers // cutlass.Int32(CENTERS_PER_BLOCK)
        for item in cutlass.range(tid, tasks * splits, self.threads, unroll=1):
            task = item // splits
            split = item - task * splits
            row = task * cutlass.Int32(TASK_WORDS)
            tiles = mTasks[row + TASK_TILES]
            row_end = mTasks[row + TASK_ROW_END]
            # Spread the remainder over the leading partitions of the
            # task's whole score range, as the bs=1 split of the stride.
            score_tiles = (row_end + blocks_per_tile - cutlass.Int32(1)) // blocks_per_tile
            per_split = score_tiles // splits
            extra = score_tiles - per_split * splits
            lead = split
            if lead > extra:
                lead = extra
            tile_begin = split * per_split + lead
            tile_end = tile_begin + per_split
            if split < extra:
                tile_end = tile_end + cutlass.Int32(1)
            compute_end = tile_end
            if compute_end > tiles:
                compute_end = tiles
            compute = cutlass.Int32(0)
            if compute_end > tile_begin:
                compute = compute_end - tile_begin
            pad_end = tile_end * blocks_per_tile
            if pad_end > row_end:
                pad_end = row_end
            entry = mTasks[row + TASK_RANK] * splits + split
            if mTasks[row + TASK_Q_END] > mTasks[row + TASK_Q_BEGIN]:
                self._write_work(
                    mWork,
                    mTasks,
                    mPageTable,
                    entry,
                    task,
                    tile_begin,
                    compute,
                    pad_end,
                    tile_centers,
                )
            else:
                self._clear_work(mWork, entry)

    @cute.jit
    def _balanced_work(
        self,
        tid: cutlass.Int32,
        sScan: cute.Tensor,
        mTasks: cute.Tensor,
        mWork: cute.Tensor,
        mPageTable: cute.Tensor,
        tasks: cutlass.Int32,
        ctas: cutlass.Int32,
        target: cutlass.Int32,
        tile_centers: cutlass.Int32,
        exact: cutlass.Constexpr[bool],
        entry_stride: cutlass.Constexpr[int] = 1,
    ) -> None:
        """Deal the plan's K tiles over ``target`` CTAs, task by task.

        Each task takes ceil(tiles / chunk) CTAs for chunk = ceil(total /
        target), so at most target + tasks CTAs (the launch grid) hold work;
        a task's tiles are split evenly over its CTAs and its last CTA writes
        the sentinel tail. CTAs past the dealt ones exit at once.

        ``exact`` (at most ``target`` tasks): chunk is instead the smallest
        whose CTA counts sum to at most ``target`` (the grid), found by
        bisection between ceil(total / target) and ceil(total / (target -
        tasks)), which always fits; the largest CTA share is then the least
        any one-task-per-CTA deal over ``target`` CTAs can reach.

        CTA c's entry is c * ``entry_stride`` (a ``SEGMENTED`` family's
        fallback, which also records the single segment).
        """
        total = self._tile_prefix(tid, sScan, mTasks, tasks, TASK_TILES, TASK_TILE_PREFIX)
        chunk = (total + target - cutlass.Int32(1)) // target
        if chunk < cutlass.Int32(1):
            chunk = cutlass.Int32(1)
        if cutlass.const_expr(exact):
            chunk = self._exact_chunk(tid, sScan, mTasks, tasks, target, total)
        for task in cutlass.range(tid, tasks, self.threads, unroll=1):
            tiles = mTasks[task * TASK_WORDS + TASK_TILES]
            mTasks[task * TASK_WORDS + TASK_CTAS] = (
                tiles + chunk - cutlass.Int32(1)
            ) // chunk
        cute.arch.barrier()
        dealt = self._tile_prefix(
            tid, sScan, mTasks, tasks, TASK_CTAS, TASK_CTA_PREFIX
        )
        blocks_per_tile = tile_centers // cutlass.Int32(CENTERS_PER_BLOCK)
        for cta in cutlass.range(tid, ctas, self.threads, unroll=1):
            if cta < dealt:
                task = (
                    self._upper_bound(mTasks, TASK_CTA_PREFIX, cutlass.Int32(0), tasks, cta)
                    - cutlass.Int32(1)
                )
                row = task * cutlass.Int32(TASK_WORDS)
                tiles = mTasks[row + TASK_TILES]
                parts = mTasks[row + TASK_CTAS]
                part = cta - mTasks[row + TASK_CTA_PREFIX]
                per_part = tiles // parts
                extra = tiles - per_part * parts
                lead = part
                if lead > extra:
                    lead = extra
                tile_begin = part * per_part + lead
                compute = per_part
                if part < extra:
                    compute = compute + cutlass.Int32(1)
                pad_end = (tile_begin + compute) * blocks_per_tile
                if part == parts - cutlass.Int32(1):
                    pad_end = mTasks[row + TASK_ROW_END]
                self._write_work(
                    mWork,
                    mTasks,
                    mPageTable,
                    cta * cutlass.Int32(entry_stride),
                    task,
                    tile_begin,
                    compute,
                    pad_end,
                    tile_centers,
                )
                if cutlass.const_expr(entry_stride > 1):
                    mWork[cta * cutlass.Int32(entry_stride * WORK_WORDS) + WORK_SEGMENTS] = (
                        cutlass.Int32(1)
                    )
            else:
                self._clear_work(mWork, cta * cutlass.Int32(entry_stride))
                if cutlass.const_expr(entry_stride > 1):
                    mWork[cta * cutlass.Int32(entry_stride * WORK_WORDS) + WORK_SEGMENTS] = (
                        cutlass.Int32(0)
                    )

    @cute.jit
    def _exact_chunk(
        self,
        tid: cutlass.Int32,
        sScan: cute.Tensor,
        mTasks: cute.Tensor,
        tasks: cutlass.Int32,
        target: cutlass.Int32,
        total: cutlass.Int32,
    ) -> cutlass.Int32:
        """Smallest chunk whose per-task CTA counts ceil(tiles / chunk) sum to
        at most ``target`` (bisection between ceil(total / target) and
        ceil(total / (target - tasks)), which always fits)."""
        lo = (total + target - cutlass.Int32(1)) // target
        if lo < cutlass.Int32(1):
            lo = cutlass.Int32(1)
        hi = total
        if target > tasks:
            hi = (total + target - tasks - cutlass.Int32(1)) // (target - tasks)
        if hi < lo:
            hi = lo
        while lo < hi:
            mid = (lo + hi) // cutlass.Int32(2)
            need = cutlass.Int32(0)
            num_chunks = (tasks + cutlass.Int32(self.threads - 1)) // cutlass.Int32(
                self.threads
            )
            for part in cutlass.range(num_chunks, unroll=1):
                task = part * cutlass.Int32(self.threads) + tid
                ctas_of_task = cutlass.Int32(0)
                if task < tasks:
                    ctas_of_task = (
                        mTasks[task * TASK_WORDS + TASK_TILES] + mid - cutlass.Int32(1)
                    ) // mid
                _, part_total = self._block_scan(ctas_of_task, sScan, tid)
                need = need + part_total
            if need <= target:
                hi = mid
            else:
                lo = mid + cutlass.Int32(1)
        return lo

    @cute.jit
    def _segmented_work(
        self,
        tid: cutlass.Int32,
        sScan: cute.Tensor,
        mTasks: cute.Tensor,
        mWork: cute.Tensor,
        mPageTable: cute.Tensor,
        tasks: cutlass.Int32,
        ctas: cutlass.Int32,
        tile_centers: cutlass.Int32,
    ) -> None:
        """Split the plan's concatenated (task, K tile) sequence evenly over ``ctas`` CTAs.

        CTA c computes the tiles [c * base + min(c, rem), ...) of the
        sequence (base = total // ctas, the first rem = total % ctas CTAs one
        more), as one segment per task it crosses: entry c *
        SEGMENT_MAX_ENTRIES + s is segment s, a balanced entry of its task
        (tile range; the task's sentinel tail when the segment ends the
        task), and WORK_SEGMENTS of entry c * SEGMENT_MAX_ENTRIES the
        segment count (0: nothing to compute). If some CTA would cross more
        than SEGMENT_MAX_ENTRIES tasks, every CTA instead takes the single
        ``BALANCED_EXACT`` entry of its index (at most ``ctas`` tasks). The
        same single entries are dealt when the exact deal's largest share is
        within SEGMENT_MIN_GAIN_TILES of the even share: a CTA's second
        segment (Q panel, partial tile groups) would cost about as much.
        """
        total = self._tile_prefix(tid, sScan, mTasks, tasks, TASK_TILES, TASK_TILE_PREFIX)
        base = total // ctas
        rem = total - base * ctas
        blocks_per_tile = tile_centers // cutlass.Int32(CENTERS_PER_BLOCK)
        share = base
        if rem > cutlass.Int32(0):
            share = share + cutlass.Int32(1)
        overflow_total = cutlass.Int32(0)
        num_chunks = (ctas + cutlass.Int32(self.threads - 1)) // cutlass.Int32(self.threads)
        if self._exact_chunk(tid, sScan, mTasks, tasks, ctas, total) <= share + cutlass.Int32(
            SEGMENT_MIN_GAIN_TILES
        ):
            overflow_total = cutlass.Int32(1)
            num_chunks = cutlass.Int32(0)
        for part in cutlass.range(num_chunks, unroll=1):
            cta = part * cutlass.Int32(self.threads) + tid
            overflow = cutlass.Int32(0)
            if cta < ctas:
                lead = cta
                if lead > rem:
                    lead = rem
                begin = cta * base + lead
                left = base
                if cta < rem:
                    left = left + cutlass.Int32(1)
                segs = cutlass.Int32(0)
                if left > cutlass.Int32(0):
                    task = (
                        self._upper_bound(
                            mTasks, TASK_TILE_PREFIX, cutlass.Int32(0), tasks, begin
                        )
                        - cutlass.Int32(1)
                    )
                    offset = begin - mTasks[task * TASK_WORDS + TASK_TILE_PREFIX]
                    while left > cutlass.Int32(0) and segs < cutlass.Int32(SEGMENT_MAX_ENTRIES):
                        row = task * cutlass.Int32(TASK_WORDS)
                        tiles = mTasks[row + TASK_TILES]
                        compute = tiles - offset
                        if compute > left:
                            compute = left
                        if compute > cutlass.Int32(0):
                            pad_end = (offset + compute) * blocks_per_tile
                            if offset + compute == tiles:
                                pad_end = mTasks[row + TASK_ROW_END]
                            self._write_work(
                                mWork,
                                mTasks,
                                mPageTable,
                                cta * cutlass.Int32(SEGMENT_MAX_ENTRIES) + segs,
                                task,
                                offset,
                                compute,
                                pad_end,
                                tile_centers,
                            )
                            segs = segs + cutlass.Int32(1)
                            left = left - compute
                        task = task + cutlass.Int32(1)
                        offset = cutlass.Int32(0)
                    if left > cutlass.Int32(0):
                        overflow = cutlass.Int32(1)
                first_entry = cta * cutlass.Int32(SEGMENT_MAX_ENTRIES * WORK_WORDS)
                if segs == cutlass.Int32(0):
                    mWork[first_entry + WORK_VALID] = cutlass.Int32(0)
                mWork[first_entry + WORK_SEGMENTS] = segs
            _, chunk_overflow = self._block_scan(overflow, sScan, tid)
            overflow_total = overflow_total + chunk_overflow
        if overflow_total > cutlass.Int32(0):
            cute.arch.barrier()
            self._balanced_work(
                tid, sScan, mTasks, mWork, mPageTable, tasks, ctas, ctas,
                tile_centers, True, SEGMENT_MAX_ENTRIES,
            )

    @cute.jit
    def _persistent_work(
        self,
        tid: cutlass.Int32,
        sScan: cute.Tensor,
        mTasks: cute.Tensor,
        mPersistWork: cute.Tensor,
        tasks: cutlass.Int32,
        ctas: cutlass.Int32,
    ) -> None:
        """Balanced contiguous ranges of the (task, K tile) sequence."""

        total = self._tile_prefix(tid, sScan, mTasks, tasks, TASK_TILES, TASK_TILE_PREFIX)
        per_cta = total // ctas
        extra = total - per_cta * ctas
        for cta in cutlass.range(tid, ctas, self.threads, unroll=1):
            lead = cta
            if lead > extra:
                lead = extra
            w_begin = cta * per_cta + lead
            w_end = w_begin + per_cta
            if cta < extra:
                w_end = w_end + cutlass.Int32(1)
            first_task = cutlass.Int32(0)
            if w_begin < w_end:
                first_task = (
                    self._upper_bound(
                        mTasks, TASK_TILE_PREFIX, cutlass.Int32(0), tasks, w_begin
                    )
                    - cutlass.Int32(1)
                )
            base = cta * cutlass.Int32(PERSIST_WORDS)
            mPersistWork[base + PERSIST_W_BEGIN] = w_begin
            mPersistWork[base + PERSIST_W_END] = w_end
            mPersistWork[base + PERSIST_FIRST_TASK] = first_task

    @cute.jit
    def _family(
        self,
        tid: cutlass.Int32,
        sScan: cute.Tensor,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mPageTable: cute.Tensor,
        mSkel: cute.Tensor,
        mSegs: cute.Tensor,
        mTasks: cute.Tensor,
        mWork: cute.Tensor,
        mPersistWork: cute.Tensor,
        row_begin: cutlass.Int32,
        num_rows: cutlass.Int32,
        page_row_stride: cutlass.Int32,
        row_stride_blocks: cutlass.Int32,
        ext_cap_pages: cutlass.Int32,
        tasks: cutlass.Int32,
        segs: cutlass.Int32,
        mode: cutlass.Int32,
        qpc: cutlass.Int32,
        tile_centers: cutlass.Int32,
        splits: cutlass.Int32,
        ctas: cutlass.Int32,
        target: cutlass.Int32,
        skip_full_rows: cutlass.Int32,
    ) -> None:
        if mode != cutlass.Int32(ScheduleMode.NONE):
            # Only the persistent schedules (contiguous ranges over the tile
            # prefix) run tasks without tiles: they never reach them.
            skip = cutlass.Int32(0)
            if mode == cutlass.Int32(ScheduleMode.PERSISTENT):
                skip = skip_full_rows
            self._task_table(
                tid,
                sScan,
                mSeqLens,
                mCuSeqlensQ,
                mSkel,
                mTasks,
                row_begin,
                num_rows,
                tasks,
                qpc,
                tile_centers,
                page_row_stride,
                row_stride_blocks,
                ext_cap_pages,
                skip,
            )
            cute.arch.barrier()
            if mode == cutlass.Int32(ScheduleMode.UNIFORM):
                self._uniform_work(
                    tid, mTasks, mSegs, mWork, mPageTable, tasks, segs, splits,
                    tile_centers,
                )
            elif mode == cutlass.Int32(ScheduleMode.BALANCED):
                self._balanced_work(
                    tid, sScan, mTasks, mWork, mPageTable, tasks, ctas, target,
                    tile_centers, False,
                )
            elif mode == cutlass.Int32(ScheduleMode.BALANCED_EXACT):
                self._balanced_work(
                    tid, sScan, mTasks, mWork, mPageTable, tasks, ctas, target,
                    tile_centers, True,
                )
            elif mode == cutlass.Int32(ScheduleMode.SEGMENTED):
                self._segmented_work(
                    tid, sScan, mTasks, mWork, mPageTable, tasks, ctas, tile_centers,
                )
            else:
                self._persistent_work(tid, sScan, mTasks, mPersistWork, tasks, ctas)
            cute.arch.barrier()

    @cute.kernel
    def kernel(
        self,
        mSeqLens: cute.Tensor,
        mPageTable: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mDecodeSkel: cute.Tensor,
        mDecodeSegs: cute.Tensor,
        mDecodeTasks: cute.Tensor,
        mDecodeWork: cute.Tensor,
        mExtendSkel: cute.Tensor,
        mExtendSegs: cute.Tensor,
        mExtendTasks: cute.Tensor,
        mExtendWork: cute.Tensor,
        mPersistWork: cute.Tensor,
        mKDequantReqs: cute.Tensor,
        mKDequantPages: cute.Tensor,
        mKDequantCount: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mRowVisible: cute.Tensor,
        row_begin: cutlass.Int32,
        num_rows: cutlass.Int32,
        batch: cutlass.Int32,
        page_row_stride: cutlass.Int32,
        row_stride_blocks: cutlass.Int32,
        ext_cap_pages: cutlass.Int32,
        k_dequant_requests: cutlass.Int32,
        d_tasks: cutlass.Int32,
        d_segs: cutlass.Int32,
        d_mode: cutlass.Int32,
        d_qpc: cutlass.Int32,
        d_tile_centers: cutlass.Int32,
        d_splits: cutlass.Int32,
        d_ctas: cutlass.Int32,
        d_target: cutlass.Int32,
        e_tasks: cutlass.Int32,
        e_segs: cutlass.Int32,
        e_mode: cutlass.Int32,
        e_qpc: cutlass.Int32,
        e_tile_centers: cutlass.Int32,
        e_splits: cutlass.Int32,
        e_ctas: cutlass.Int32,
        e_target: cutlass.Int32,
        skip_full_rows: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        smem = utils.SmemAllocator()
        sScan = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.warps,)),
            byte_alignment=16,
        )

        # cu_seqlens_k of the TopK selector: prefix of seq_lens.
        carry = cutlass.Int32(0)
        num_chunks = (batch + cutlass.Int32(self.threads - 1)) // cutlass.Int32(
            self.threads
        )
        if tid == cutlass.Int32(0):
            mCuSeqlensK[0] = cutlass.Int32(0)
        for chunk in cutlass.range(num_chunks, unroll=1):
            request = chunk * cutlass.Int32(self.threads) + tid
            value = cutlass.Int32(0)
            if request < batch:
                value = mSeqLens[request]
            exclusive, total = self._block_scan(value, sScan, tid)
            if request < batch:
                mCuSeqlensK[request + cutlass.Int32(1)] = carry + exclusive + value
            carry = carry + total

        # Visible blocks of every planned row (bottom-right causal), row r of
        # the plan's window at slot r - row_begin; ghost rows past cu_seqlens_q[batch]
        # have zero visible blocks so K2 writes an empty selection without reading scores.
        total_live_q = mCuSeqlensQ[batch]
        for slot in cutlass.range(tid, num_rows, self.threads, unroll=1):
            row = row_begin + slot
            if row < total_live_q:
                first = cutlass.Int32(0)
                last = batch
                while last - first > cutlass.Int32(1):
                    mid = (first + last) // cutlass.Int32(2)
                    if mCuSeqlensQ[mid] <= row:
                        first = mid
                    else:
                        last = mid
                q_begin = mCuSeqlensQ[first]
                q_len = mCuSeqlensQ[first + cutlass.Int32(1)] - q_begin
                position = mSeqLens[first] - q_len + row - q_begin
                mRowVisible[slot] = (
                    position // cutlass.Int32(BLOCK_SIZE) + cutlass.Int32(1)
                )
            else:
                mRowVisible[slot] = cutlass.Int32(0)

        self._family(
            tid, sScan, mSeqLens, mCuSeqlensQ, mPageTable, mDecodeSkel, mDecodeSegs,
            mDecodeTasks, mDecodeWork, mPersistWork, row_begin, num_rows, page_row_stride,
            row_stride_blocks, ext_cap_pages, d_tasks, d_segs, d_mode, d_qpc,
            d_tile_centers, d_splits, d_ctas, d_target, skip_full_rows,
        )
        self._family(
            tid, sScan, mSeqLens, mCuSeqlensQ, mPageTable, mExtendSkel, mExtendSegs,
            mExtendTasks, mExtendWork, mPersistWork, row_begin, num_rows, page_row_stride,
            row_stride_blocks, ext_cap_pages, e_tasks, e_segs, e_mode, e_qpc,
            e_tile_centers, e_splits, e_ctas, e_target, skip_full_rows,
        )

        if cutlass.const_expr(self.paged):
            # K dequant page list of the requests whose score launch reads
            # E4M3 tiles: every page of the request's K tiles (rounded to the
            # widest tile, K_DEQUANT_PAGE_ALIGN pages), past its KV as zero
            # pages (-1), so the TMA tiles read no stale workspace rows.
            pages_per_tile = cutlass.Int32(K_DEQUANT_PAGE_ALIGN)
            list_base = cutlass.Int32(0)
            for slot in cutlass.range(k_dequant_requests, unroll=1):
                request = mKDequantReqs[slot * cutlass.Int32(2)]
                k_slot = mKDequantReqs[slot * cutlass.Int32(2) + cutlass.Int32(1)]
                seq_k = cutlass.Int32(0)
                if mCuSeqlensQ[request + cutlass.Int32(1)] > mCuSeqlensQ[request]:
                    seq_k = mSeqLens[request]
                live = (seq_k + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE)
                pages = (
                    (live + pages_per_tile - cutlass.Int32(1)) // pages_per_tile
                ) * pages_per_tile
                page_row = request * page_row_stride
                for page in cutlass.range(tid, pages, self.threads, unroll=1):
                    src = cutlass.Int32(-1)
                    if page < live:
                        src = mPageTable[page_row + page]
                    item = (list_base + page) * cutlass.Int32(2)
                    mKDequantPages[item] = src
                    mKDequantPages[item + cutlass.Int32(1)] = (
                        k_slot * ext_cap_pages + page
                    )
                list_base = list_base + pages
            if tid == cutlass.Int32(0):
                mKDequantCount[0] = list_base


__all__ = [
    "IndexerScheduleSm100",
    "SEGMENT_MAX_ENTRIES",
    "K_DEQUANT_PAGE_ALIGN",
    "SKIP_FULL_MAX_VISIBLE",
    "ScheduleMode",
]
