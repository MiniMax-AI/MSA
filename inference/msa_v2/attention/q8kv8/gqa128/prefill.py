"""TP1 Q8KV8 sparse-attention prefill kernel for SM100/SM103.

Q, K, V, and the probability MMA operand use E4M3; QK/PV and online-softmax
state use FP32. The variable-length GQA-128 kernel has Dqk=256, Dv=192, BF16
output, and optional FP32 LSE.

Flat KV ``[total_k, 1, 256]`` takes ``cu_seqlens_q``/``cu_seqlens_k``. Paged KV
is a ``[pages, 128, 256]`` view with any page stride that is a multiple of 16
bytes, addressed through a per-request page table; every query row carries
plan-owned metadata (owning request, live tokens of its local block, visible
blocks), so rows of any mix of requests are scheduled without a cu_seqlens
search.
"""

import copy
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import Boolean, Float32, Int32, Int64
import cuda.bindings.driver as cuda

from inference.msa_v2.attention.common.barrier import WarpRoleBarrier
from inference.msa_v2.common import copy_utils
from inference.msa_v2.common.cute_dsl_utils import ParamsBase
from inference.msa_v2.common.mask import mask_r2p_lambda
from inference.msa_v2.common.named_barrier import NamedBarrierFwdSm100
from inference.msa_v2.common.tile_scheduler import (
    SM100_TMEM_CAPACITY_COLUMNS,
    SchedulingMode,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
    WorkTileInfo,
    make_sm100_thread_cooperative_group as make_thread_cooperative_group,
)
from inference.msa_v2.common.utils import (
    cvt_fp8x4_e4m3_f32,
    fabs_f32,
    fmax,
    mx_e8m0_exp_and_inv,
    rcp_approx_ftz_f32,
    round_bf16_f32x2,
    st_global_b32,
)


# Fixed TMA L2 eviction hint (createpolicy encoding of evict_first): the Q
# tile (read once per row) and the BF16 output (written once) are streaming
# data, so they are the first lines L2 gives up and leave its capacity to the
# gathered KV blocks, which several rows can read. The KV blocks keep the
# default policy: no line is held in L2 beyond normal replacement.
_L2_EVICT_FIRST = 0x12F0000000000000


@dsl_user_op
def _opaque_i32(val: Int32, *, loc=None, ip=None) -> Int32:
    """``val`` through a volatile move: code that depends on the result stays
    where it is written (it is not hoisted out of its branch or loop)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _tmem_st_fill(taddr: Int32, value: Int32, n: int, *, loc=None, ip=None) -> None:
    """tcgen05.st.32x32b.x{n}: each of the warp's 32 TMEM lanes gets ``value``
    in the n consecutive columns starting at ``taddr``."""
    fill = Int32(value).ir_value(loc=loc, ip=ip)
    operands = ", ".join("$" + str(i + 1) for i in range(n))
    llvm.inline_asm(
        None,
        [Int32(taddr).ir_value(loc=loc, ip=ip)] + [fill] * n,
        "tcgen05.st.sync.aligned.32x32b.x"
        + str(n)
        + ".b32 [$0], {"
        + operands
        + "};",
        ",".join(["r"] * (n + 1)),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class _ReverseRowScheduler:
    """Static persistent walk over flat query rows, last row first.

    Rank r is row ``total_q - 1 - r``: rows of one request run from its last
    query (the longest TopK list) backwards, and the owning request is looked
    up per row by the caller, so the walk needs no cu_seqlens search. CTA c
    owns work tiles c, c + grid, ... (the tile count every role walks); the
    mode maps its round k tile to a rank:

    - ``MODE_REVERSE``: rank = tile (balanced grid, ranks in grid order).
    - ``MODE_SNAKE``: every SM gets a CTA and full rounds alternate direction,
      the last full one backward, so a CTA that drew a long row in one round
      draws a short one in the next; the partial round (CTAs [0, extra))
      takes the shortest ranks on the CTAs the last full round left lightest.
    - ``MODE_SPLIT``: every SM gets a CTA; the CTAs [0, extra) that own one
      more tile walk the shortest ranks and the others the longest ones, each
      group as a snake, so the extra row lands on short rows.

    The host picks the launch grid and the balanced mode from the row count
    and the SM count only. The snake and split placements only pay off when
    row lengths vary with position (every row's TopK covering its visible
    blocks); every CTA reads that from the plan's row metadata once at entry
    (see ``_effective_walk``). Otherwise rows are uniform and the walk is the
    reverse one over the balanced grid (the minimum number of rounds, the
    fewest CTAs); the launched CTAs past it own no tiles.
    """

    MODE_REVERSE = 0
    MODE_SNAKE = 1
    MODE_SPLIT = 2

    @dataclass
    class Params(ParamsBase):
        total_q: Int32
        mode: Int32
        # Tiles every CTA owns, and the number of CTAs (the first ones) that
        # own one more.
        rows_low: Int32
        extra: Int32

    def __init__(
        self,
        params: Params,
        tile_idx: Int32,
        round_idx: Int32,
        mode: Int32,
        grid: Int32,
        *,
        loc=None,
        ip=None,
    ):
        self.params = params
        self._tile_idx = tile_idx
        self._round_idx = round_idx
        self._mode = mode
        self._grid = grid
        self._loc = loc
        self._ip = ip

    @staticmethod
    def create(
        params: Params, walk: Tuple, *, loc=None, ip=None
    ) -> "_ReverseRowScheduler":
        # walk = (first tile, tile stride, mode) of this CTA (_effective_walk).
        tile_idx, grid, mode = walk
        return _ReverseRowScheduler(
            params, tile_idx, Int32(0), mode, grid, loc=loc, ip=ip
        )

    @staticmethod
    def make_params(total_q: Int32) -> "_ReverseRowScheduler.Params":
        """Balanced placement mode and its row split, from the row count only."""
        sm_count = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
        # 0/1: more rows than SMs (every SM gets a CTA).
        balanced = cutlass.min(total_q // Int32(sm_count + 1), Int32(1))
        rows_per_sm = total_q // Int32(sm_count)
        # 0/1: two or three rows per SM take the split placement.
        split = balanced * (
            cutlass.min(rows_per_sm // Int32(2), Int32(1))
            - cutlass.min(rows_per_sm // Int32(4), Int32(1))
        )
        mode = balanced * Int32(_ReverseRowScheduler.MODE_SNAKE) + split
        num_rounds = cutlass.max(cute.ceil_div(total_q, sm_count), Int32(1))
        # Keep the minimum number of persistent rounds while minimizing the
        # partially occupied tail of the CTA walk (reverse mode); every SM
        # otherwise.
        reverse_grid = cute.ceil_div(total_q, num_rounds)
        grid = balanced * Int32(sm_count) + (Int32(1) - balanced) * reverse_grid
        rows_low = total_q // cutlass.max(grid, Int32(1))
        return _ReverseRowScheduler.Params(
            total_q=total_q,
            mode=mode,
            rows_low=rows_low,
            extra=total_q - rows_low * grid,
        )

    @staticmethod
    def get_grid_shape(params: Params) -> Tuple[Int32, Int32, Int32]:
        # rows_low * grid + extra == total_q with extra < grid in every mode.
        sm_count = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
        num_rounds = cutlass.max(cute.ceil_div(params.total_q, sm_count), Int32(1))
        reverse_grid = cute.ceil_div(params.total_q, num_rounds)
        balanced = cutlass.min(params.mode, Int32(1))
        grid = balanced * Int32(sm_count) + (Int32(1) - balanced) * reverse_grid
        return (grid, Int32(1), Int32(1))

    @cute.jit
    def _rank(self) -> Int32:
        params = self.params
        tile = self._tile_idx
        round_idx = self._round_idx
        grid = self._grid
        cta = tile - round_idx * grid
        rank = tile
        if self._mode == Int32(_ReverseRowScheduler.MODE_SNAKE):
            if round_idx < params.rows_low:
                # Full rounds alternate direction, the last one backward.
                backward = Int32(1) - (
                    (params.rows_low - Int32(1) - round_idx) & Int32(1)
                )
                rank = tile + backward * (grid - Int32(1) - Int32(2) * cta)
        elif self._mode == Int32(_ReverseRowScheduler.MODE_SPLIT):
            # Even rounds walk forward, odd rounds backward.
            backward = round_idx & Int32(1)
            if cta >= params.extra:
                long_ctas = grid - params.extra
                long_cta = cta - params.extra
                rank = (
                    round_idx * long_ctas
                    + long_cta
                    + backward * (long_ctas - Int32(1) - Int32(2) * long_cta)
                )
            else:
                rank = (
                    (grid - params.extra) * params.rows_low
                    + round_idx * params.extra
                    + cta
                    + backward * (params.extra - Int32(1) - Int32(2) * cta)
                )
        return rank

    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        row = self.params.total_q - Int32(1) - self._rank()
        return WorkTileInfo(
            (row, Int32(0), Int32(0), Int32(0)),
            self._tile_idx < self.params.total_q,
        )

    def initial_work_tile_info(self, *, loc=None, ip=None) -> WorkTileInfo:
        return self.get_current_work(loc=loc, ip=ip)

    def advance_to_next_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        self._tile_idx += self._grid
        self._round_idx += Int32(1)
        return self.get_current_work(loc=loc, ip=ip)

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in [
            self.params,
            self._tile_idx,
            self._round_idx,
            self._mode,
            self._grid,
        ]:
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        obj_list = []
        for obj, n_items in zip(
            [
                self.params,
                self._tile_idx,
                self._round_idx,
                self._mode,
                self._grid,
            ],
            self._values_pos,
        ):
            obj_list.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return _ReverseRowScheduler(*obj_list, loc=self._loc)


class SparseAttentionForwardSm100Fp8:
    """Sparse FP8 prefill schedule for flat or physical-block KV on SM100/SM103."""

    def __init__(
        self,
        head_dim: int,
        head_dim_v: Optional[int] = None,
        qhead_per_kvhead: int = 128,
        n_block_size: int = 128,
        sparse_block_size: int = 16,
        single_sequence_direct_map: bool = False,
        use_tmem_load_reduce: bool = False,
        paged_kv: bool = False,
        dynamic_rows: bool = True,
        emit_mxfp8: bool = False,
        mxfp8_scale_layout: str = "col_major",
    ):
        head_dim_v = 192 if head_dim_v is None else head_dim_v
        assert (
            head_dim == 256 and head_dim_v == 192
        ), "SM100 dedicated kernel requires head_dim=256 and head_dim_v=192"
        assert n_block_size == 128, "Q8KV8 prefill requires tile_n=128"
        assert (
            sparse_block_size == 16
        ), "SM100 FP8 forward requires sparse_block_size=16"
        assert (
            n_block_size % sparse_block_size == 0
        ), "sparse kv block must divide physical tile_n"
        qk_acc_dtype = cutlass.Float32
        pv_acc_dtype = cutlass.Float32
        mma_tiler = (128, n_block_size, head_dim)
        self.qk_acc_dtype = qk_acc_dtype
        self.pv_acc_dtype = pv_acc_dtype
        assert (
            qhead_per_kvhead == 128
        ), "SM100 sparse forward kernel requires qhead_per_kvhead=128"
        self.qhead_per_kvhead = qhead_per_kvhead
        self.n_block_size = n_block_size
        self.sparse_block_size = sparse_block_size
        self.gather_blocks_per_tile = n_block_size // sparse_block_size
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v
        self.mma_tiler = mma_tiler
        self.cluster_shape_mn = (1, 1)
        self.tmem_warp_shape_mn = (4, 1)
        self.v_major_mode = cute.nvgpu.OperandMajorMode.MN
        # Scheduler tile->row map. True selects the direct map that reads
        # cu_seqlens_q[0:2] and fixes batch 0 for every tile; it is only valid
        # for one sequence. False searches cu_seqlens_q for each tile's batch.
        self.single_sequence_direct_map = single_sequence_direct_map
        # Paged KV also selects the per-row metadata schedule (rows in any
        # request order, no cu_seqlens); flat KV keeps the cu_seqlens schedule.
        self.paged_kv = paged_kv
        assert not (
            paged_kv and single_sequence_direct_map
        ), "paged KV rows carry their own request; the direct map is flat-only"
        # Paged KV pages hold 128 tokens: logical block b of a request lives at
        # block b % blocks_per_page of page page_table[request, b / blocks_per_page].
        self.page_size = 128
        self.blocks_per_page = self.page_size // sparse_block_size
        self.page_block_shift = self.blocks_per_page.bit_length() - 1
        self.softmax_tmem_load_repetition = 64
        self.tmem_load_reduce_repetition = 64
        self.use_tmem_load_reduce = use_tmem_load_reduce
        self.epilog_tmem_load_repetition = 16
        # Stream the in-place P tile to PV in two chunks. The explicit split is
        # expressed in PV-K elements (64 elements); the first-chunk handoff uses an
        # AsyncUmma pipe, while the S-stage release remains the tail-ready and
        # full-stage ownership handoff.
        self.pv_stream_split_k = 64
        # Lazy softmax rebase: the running max only
        # moves when a tile max exceeds it by this log2 margin. The bias base
        # is 8.6 (slightly under log2(448)=8.807): the extra ~0.2 bit
        # of headroom also absorbs the lag-1 relay staleness.
        self.rebase_log2_margin = 4.6
        self.p_log2_bias = 8.6 - self.rebase_log2_margin
        self.softmax_stats_warps = 4
        # Always 16 warps - two 4-warp softmax groups own S stage 0/1
        # (even/odd steps), correction 8-11, loaders 12-13, page 14, MMA 15.
        self.softmax_warp_ids = (0, 1, 2, 3, 4, 5, 6, 7)
        self.correction_warp_ids = (8, 9, 10, 11)
        # SM103 plans take their rows dynamically: the grid has one CTA per
        # row, every CTA starts on the row of its own block index and claims
        # the rows of CTAs that have not started yet through cluster launch
        # control, so rows of any cost mix balance over the SMs that actually
        # run the grid (SMs do not all run a row at the same speed). Paged
        # plans always do; flat launches do with dynamic_rows (the host picks
        # the static walk for a one-wave launch, where every CTA owns a single
        # row and there is nothing to balance). SM100 keeps the static walk.
        self.use_clc = use_tmem_load_reduce and (paged_kv or dynamic_rows)
        # MXFP8 O (E4M3 + UE8M0 per 32 columns of a head, in DeepGEMM col_major
        # or FlashInfer 128x4 layout) comes from the dynamic build's epilog only.
        assert not emit_mxfp8 or (paged_kv and self.use_clc), "emit_mxfp8 requires paged KV on SM103"
        assert mxfp8_scale_layout in ("col_major", "swizzled_128x4"), (
            f"unsupported mxfp8_scale_layout={mxfp8_scale_layout!r}"
        )
        self.emit_mxfp8 = emit_mxfp8
        self.mxfp8_scale_layout = mxfp8_scale_layout
        self.clc_response_bytes = 16
        # The pager claims the next row only once it holds a free prefetch
        # slot, so the ring depth is also the claim lookahead: with two slots
        # a row is claimed when the loader starts the row before it, which
        # still covers the pager's metadata round trips (the KV ring keeps
        # the loader stages ahead of the MMA) without parking rows on a busy
        # CTA at the end of the grid.
        self.topk_prefetch_stages = 2 if self.use_clc else 4
        # A row is claimed once the loader has at most this many KV stages of
        # its current row left to issue: with the KV ring keeping the loader
        # ahead of the MMA, that covers the claim and the pager's two
        # dependent metadata round trips, and leaves less claimed work parked
        # on a CTA when the grid runs out of rows.
        self.clc_claim_lead_stages = 4
        self.tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS
        self.threads_per_warp = 32
        self.tmem_s_offset = 0
        # The TMEM map is fixed: S stages 0-127/128-255 (stats cols 0-1 and P
        # cols 32-63 alias in place), O 256-447, and packed-E4M3 Q 448-511.
        self.tmem_o_offset = 256
        self.tmem_q_offset = 448
        self.sparse_meta_stages = 16
        self.sparse_work_stages = 16
        # Pager work record: step count, global Q row and, for paged KV, the
        # flag that the frontier block reaches past the request's KV length;
        # the dynamic flat build instead carries the row's request KV start
        # and whether the row belongs to a request (its O/LSE are written).
        self.work_record_entries = 3 if paged_kv else (4 if self.use_clc else 2)
        self.sparse_mask_chunks = n_block_size // 32

    def _setup_attributes(self):
        # The page warp reads one int4 of top-k entries per lane and the
        # metadata ring holds one complete 16-step row per tile, so the top-k
        # capacity is pinned to 32 lanes x 4 entries.
        assert (
            self.topk_capacity == self.sparse_meta_stages * self.gather_blocks_per_tile
        ), "SM100 FP8 forward requires topk_capacity=128"
        warp_base = self.correction_warp_ids[-1] + 1
        # MMA issues from the last warp; the two warps before the pager are
        # cooperative KV TMA loaders.
        self.mma_warp_id = warp_base + 3
        self.load_warp_ids = (warp_base, warp_base + 1)
        # The remaining warp of the range is the pager.
        self.empty_warp_id = (warp_base + 2,)
        self.load_warp_id = self.load_warp_ids[0]
        self.page_warp_id = self.empty_warp_id[0]
        self.threads_per_cta = self.threads_per_warp * (warp_base + 4)
        # Epilogue: each correction warp stages its rows of a panel in sO
        # and bulk-stores them itself.
        # Rank 0 alone arms each aggregate Q/KV TMA barrier. Its transaction
        # count is signed, so rank 1 may issue K before that arm; the pending
        # arrival remains the completion gate.
        # Relay01 needs no per-step empty credits: one rendezvous after
        # both softmax groups finish the work tile. SoftmaxStatsW0 is otherwise
        # unused by this FP8 kernel.
        self.relay_tile_barrier = WarpRoleBarrier(
            barrier_id=int(NamedBarrierFwdSm100.SoftmaxStatsW0),
            num_threads=self.threads_per_warp * len(self.softmax_warp_ids),
        )
        self.tmem_alloc_barrier = WarpRoleBarrier(
            barrier_id=int(NamedBarrierFwdSm100.TmemPtr),
            num_threads=self.threads_per_warp
            * (1 + len(self.softmax_warp_ids) + len(self.correction_warp_ids)),
        )
        # Per-SMSP register budget: 192+192+80+48 = 512 exactly. The
        # panelized rotating epilogue lives in the correction warps; giving
        # them 80 registers removes their shared spills while the softmax
        # groups stay comfortably above their live range, at unchanged
        # occupancy and total register pool.
        self.num_regs_softmax = 192
        self.num_regs_correction = 80
        self.num_regs_other = 48
        # BF16 O panels the epilogue keeps in registers while it drains the
        # O accumulator; the rest are staged through sO first. Every panel
        # is staged and stored during the drain (see merge_epilog).
        self.epilog_parked_panels = 0
        if self.use_clc:
            # Every row of the dynamic build starts with a PV that waits for
            # the previous row's O drain. The correction warps get 112
            # registers for that drain; the softmax rows still fit in 176
            # (128 score registers plus the exp/pack temporaries).
            # 176 + 176 + 112 + 48 = 512 per SMSP.
            self.num_regs_softmax = 176
            self.num_regs_correction = 112
            # The dynamic build's epilog (merge_epilog_borrow) stages every
            # panel without a buffer-reuse wait and parks none; the static
            # epilog keeps no parked panel either.
            # With 112 registers the drain takes a whole 32-column panel per
            # tcgen05.ld: six ping-pong loads instead of twelve.
            self.epilog_tmem_load_repetition = 32
        self.k_tile = 64
        self.mma_tiler_qk = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            self.k_tile,
        )
        self.kv_chunks_per_stage = self.head_dim // self.k_tile
        self.mma_tiler_pv = (
            self.mma_tiler[0],
            self.head_dim_v,
            self.mma_tiler[1],
        )
        self.block_tiler_pv = self.mma_tiler_pv
        self.iterations_pv = self.head_dim_v // self.mma_tiler_pv[1]
        # One SW64 swizzle atom is 8 rows of 64 B, so the block-contiguous KV
        # stage is built from 8-token groups: each TMA box moves one 8-token
        # half of a 16-token sparse block and the QK/PV B-descriptor strides
        # are whole atoms.
        self.half_block_tokens = 8
        # The full 128x256 FP8 Q tile is one legal 32 KiB TMA box. Keeping it
        # in one stage removes the second TMA issue and readiness handshake;
        # all eight K32 QK phases still read the same SMEM image.
        self.q_load_tiler = (
            self.mma_tiler_qk[0],
            self.mma_tiler_qk[1],
            self.head_dim,
        )
        self.q_data_stages = 1
        self.q_stage = 1
        # FP8 K and V share one physical SMEM tile and one TMA pipeline; five
        # 32 KiB unified-KV stages fit beside the 24 KiB three-buffer sO
        # staging of the six epilogue panel stores.
        self.kv_stage = 5
        self.qk_acc_stage = 2
        # Per-stream stats pipeline depth (2 keeps softmax ahead of correction).
        self.s_corr_stage = 2
        self.mma_corr_stage = 1

    @cute.jit
    def _get_k_start_and_seqlen(
        self,
        mCuSeqlensK: cute.Tensor,
        batch_idx: Int32,
    ) -> Tuple[Int32, Int32]:
        k_start = mCuSeqlensK[batch_idx]
        return k_start, mCuSeqlensK[batch_idx + Int32(1)] - k_start

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        softmax_scale: Float32,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowRequest: Optional[cute.Tensor] = None,
        mRowLocalValid: Optional[cute.Tensor] = None,
        mRowVisibleBlocks: Optional[cute.Tensor] = None,
        mPageTable: Optional[cute.Tensor] = None,
        mOScale: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,
    ):
        """Launch on flat KV (cu_seqlens) or paged KV (per-row metadata).

        Flat KV: ``mKV`` is ``[total_k, 1, 256]`` and the request layout comes
        from ``mCuSeqlensQ``/``mCuSeqlensK`` ``[B + 1]``. Paged KV: ``mKV`` is
        ``[pages, 128, 256]`` with strides ``(page_stride, 256, 1)``; row ``r``
        belongs to request ``mRowRequest[r]``, its local block holds
        ``mRowLocalValid[r]`` live tokens and it sees ``mRowVisibleBlocks[r]``
        logical blocks, mapped through ``mPageTable`` ``[B, max_pages]``.
        """
        q_tensor, k_tensor, o_tensor = mQ, mKV, mO
        lse_tensor = mLSE
        cum_seqlen_q = mCuSeqlensQ
        cum_seqlen_k = mCuSeqlensK

        q_rank = len(mQ.shape)
        k_rank = len(mKV.shape)
        if cutlass.const_expr(q_rank == 3):
            d = mQ.shape[2]
        else:
            raise RuntimeError(
                f"SM100 hd256 forward varlen expects q rank 3, got rank {q_rank}"
            )

        if cutlass.const_expr(k_rank != 3):
            raise RuntimeError(f"Q8KV8 prefill expects kv rank 3, got rank {k_rank}")
        if cutlass.const_expr(self.paged_kv):
            if cutlass.const_expr(
                mRowRequest is None
                or mRowLocalValid is None
                or mRowVisibleBlocks is None
                or mPageTable is None
                or mCuSeqlensQ is not None
                or mCuSeqlensK is not None
            ):
                raise RuntimeError(
                    "paged KV takes row metadata and a page table, not cu_seqlens"
                )
            if cutlass.const_expr(
                mKV.shape[1] != self.page_size or mKV.shape[2] != self.head_dim
            ):
                raise RuntimeError("paged KV must be a [pages, 128, 256] view")
            # One KV head; the batch mode of the Q/O views has stride 0.
            h_k = 1
            b = mPageTable.shape[0]
        else:
            if cutlass.const_expr(
                mCuSeqlensQ is None
                or mCuSeqlensK is None
                or mRowRequest is not None
                or mRowLocalValid is not None
                or mRowVisibleBlocks is not None
                or mPageTable is not None
            ):
                raise RuntimeError("flat KV takes cu_seqlens_q/cu_seqlens_k only")
            h_k = mKV.shape[1]
            b = mCuSeqlensQ.shape[0] - 1

        scale_softmax = softmax_scale
        scale_softmax_log2 = softmax_scale * math.log2(math.exp(1.0))
        scale_output = 1.0
        h_r = self.qhead_per_kvhead
        # Host wrapper validates Hq == Hkv * 128. This kernel addresses KV
        # with a one-head token stride, so it requires Hkv == 1.
        if cutlass.const_expr(h_k != 1):
            raise RuntimeError("SM100 FP8 block-contiguous forward requires Hkv=1")
        d64 = cute.assume(Int64(d), divby=128)
        d_v = mO.shape[2]
        d_v64 = cute.assume(Int64(d_v), divby=16)
        h_r64 = Int64(h_r)
        h_k64 = Int64(h_k)
        s_q_total = q_tensor.shape[0]
        s_k_total = k_tensor.shape[0]

        # Q is [total_q, Hkv * 128, 256].  Reinterpret it as
        # (q_head_in_group, d, ((global_q, h_k), b)) so the MMA M dimension is
        # the 128 Q heads belonging to one KV head and one query token.
        q_layout = cute.make_layout(
            (h_r, d, ((s_q_total, h_k), b)),
            stride=(d64, 1, ((d64 * h_r64 * h_k64, d64 * h_r64), 0)),
        )
        q = cute.make_tensor(q_tensor.iterator, q_layout)
        # Flat shared-KV input contract: [total_k, Hkv, D]. V is the Dv suffix;
        # unified FP8 loads use K and reinterpret its SMEM bytes as this view.
        # These views only fix operand dtypes and major modes; every KV load
        # goes through the block gather below (paged KV: one row per page).
        k_layout = cute.make_layout(
            (s_k_total, d, (h_k, b)),
            stride=(d64 * h_k64, 1, (d64, 0)),
        )
        k = cute.make_tensor(k_tensor.iterator, k_layout)
        v_storage_dim = self.head_dim_v
        v_dim_offset = self.head_dim - self.head_dim_v
        v_iterator = k_tensor.iterator + Int64(v_dim_offset)
        v_layout = cute.make_layout(
            (v_storage_dim, s_k_total, (h_k, b)),
            stride=(1, d64 * h_k64, (d64, 0)),
        )
        v = cute.make_tensor(v_iterator, v_layout)
        # O has the same logical heads as Q, but the V/O dimension may be
        # smaller than the QK storage dimension.
        o_layout = cute.make_layout(
            (h_r, d_v, ((s_q_total, h_k), b)),
            stride=(d_v64, 1, ((d_v64 * h_r64 * h_k64, d_v64 * h_r64), 0)),
        )
        o = cute.make_tensor(o_tensor.iterator, o_layout)
        if cutlass.const_expr(lse_tensor is not None):
            lse_layout = cute.make_layout(
                (h_r, ((s_q_total, h_k), b)),
                stride=(1, ((h_r64 * h_k64, h_r64), 0)),
            )
            lse = cute.make_tensor(lse_tensor.iterator, lse_layout)
        else:
            lse = None

        # setup static attributes before smem/grid/tma computation
        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.o_dtype = o.element_type
        self.topk_capacity = mQ2KIndices.shape[2]
        # msa_v2 uses head-major sparse metadata:
        # topK indices [Hkv, total_q, 128], lengths [Hkv, total_q].
        if cutlass.const_expr(self.q_dtype != cutlass.Float8E4M3FN):
            raise TypeError(f"FP8 forward requires Float8E4M3FN, got {self.q_dtype}")
        self.scheduling_mode = SchedulingMode.STATIC
        # Keep tuned FP8 tiles resident so per-query scheduling is amortized
        # across the long varlen workload.
        self.use_static_persistent = True
        # The page warp publishes the step count through the top-k ring and
        # (step count, actual LPT global-Q row) through the work-stage ring;
        # reordered block ids live in sSparseKvMeta.
        self.topk_prefetch_entries = 1
        # The page warp builds each tile's block order into a per-prefetch-
        # stage sSparseKvMeta ring behind the 4-deep prefetch pipeline; the
        # load warp only consumes SMEM and never touches the index tensor.
        self.kv_meta_ring_stages = self.topk_prefetch_stages
        if cutlass.const_expr(d != self.head_dim):
            raise RuntimeError("Q8KV8 prefill requires QK head_dim=256")
        if cutlass.const_expr(d_v != self.head_dim_v):
            raise RuntimeError(
                "Q8KV8 prefill O head_dim_v does not match kernel config"
            )

        # Ring safety of either schedule: there is no CTA-wide barrier after
        # each work advance (no per-tile all-role alignment). The only
        # cross-tile shared buffers (sSparseMaskMeta / sSparseMaskedSteps)
        # live in a 16-tile work_stage ring. The page warp writes them at most
        # topk_prefetch_stages tiles ahead of the load warp, whose own run-ahead
        # over softmax is clamped to ~2 tiles by the Q/KV(5)/mma_s(1) stage
        # backpressure chain.
        if cutlass.const_expr(self.use_clc):
            # One CTA per row in reverse row order (rank r is row
            # total_q - 1 - r, each request's longer rows first); CTAs that
            # get an SM claim the ranks of CTAs still waiting to launch.
            self.tile_sched_params = _ReverseRowScheduler.make_params(Int32(s_q_total))
            grid = (Int32(s_q_total), Int32(1), Int32(1))
        elif cutlass.const_expr(self.paged_kv):
            # Rows of any request mix: the reverse flat walk runs each
            # request's longer (later) rows first whatever the request order
            # and prefix lengths are.
            # The launch grid and the balanced placement come from the row
            # count and the SM count; whether rows vary in length, and with
            # it the walk every CTA takes, is read on the device from the
            # plan's row metadata (_effective_walk).
            self.tile_sched_params = _ReverseRowScheduler.make_params(Int32(s_q_total))
            grid = _ReverseRowScheduler.get_grid_shape(self.tile_sched_params)
        else:
            tile_sched_args = TileSchedulerArguments(
                Int32(1),
                Int32(h_k),
                Int32(b),
                Int32(1),
                Int32(s_k_total),
                Int32(d),
                Int32(d_v),
                total_q=Int32(s_q_total),
                tile_shape_mn=self.mma_tiler[:2],
                mCuSeqlensQ=cum_seqlen_q,
                qhead_per_kvhead_packgqa=self.qhead_per_kvhead,
                element_size=self.k_dtype.width // 8,
                is_persistent=self.use_static_persistent,
                # Later rows of a request carry longer top-k lists; schedule
                # them first.
                lpt=True,
                cluster_shape_mn=self.cluster_shape_mn,
                use_global_q_direct=True,
                use_single_sequence_direct=self.single_sequence_direct_map,
                # This operator's flat-Q persistent walk can jump across many
                # ragged requests at once; use the exact upper-bound cursor path.
                use_logarithmic_batch_cursor=True,
                # Minimize tile-count imbalance without adding a persistent round.
                balance_persistent_grid=True,
                clc_sync_after_work=False,
            )
            self.tile_sched_params = SingleTileVarlenScheduler.to_underlying_arguments(
                tile_sched_args, scheduling_mode=self.scheduling_mode
            )
            grid = SingleTileVarlenScheduler.get_grid_shape(self.tile_sched_params)

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != cute.nvgpu.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != cute.nvgpu.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        # check type consistency
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        if cutlass.const_expr(self.emit_mxfp8):
            if cutlass.const_expr(
                self.o_dtype != cutlass.Float8E4M3FN or mOScale is None
            ):
                raise TypeError("emit_mxfp8 takes an E4M3 O and a UE8M0 scale tensor")
        elif cutlass.const_expr(self.o_dtype != cutlass.BFloat16 or mOScale is not None):
            raise TypeError(f"O dtype must be BF16, got {self.o_dtype}")
        self._setup_attributes()
        # Packed E4M3 P occupies a quarter of the FP32 score columns.
        self.tile_p_like_fp32 = (
            self.mma_tiler_qk[1] // Float32.width * self.q_dtype.width
        )

        cta_group = tcgen05.CtaGroup.ONE
        # QK reads Q from TMEM so its single SMEM stage can be released as
        # soon as one S2T copy is issued.  A matching SMEM-source atom is used
        # only to derive the Q TMA layout and partition.
        q_source = tcgen05.OperandSource.TMEM
        q_source_ldq = tcgen05.OperandSource.SMEM
        # The intermediate tensor P is k-major; it lives in TMEM.
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = cute.nvgpu.OperandMajorMode.K
        tiled_mma_qk = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.k_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.qk_acc_dtype,
            cta_group,
            self.mma_tiler_qk[:2],
            q_source,
        )
        tiled_mma_qk_ldq = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.k_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.qk_acc_dtype,
            cta_group,
            self.mma_tiler_qk[:2],
            q_source_ldq,
        )
        tiled_mma_pv = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.v_dtype,
            p_major_mode,
            self.v_major_mode,
            self.pv_acc_dtype,
            cta_group,
            self.mma_tiler_pv[:2],
            p_source,
        )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma_qk.thr_id.shape,),
        )

        self.epi_tile = self.block_tiler_pv[:2]
        # Six 32-column epilogue panels rotated through three 8 KiB sO
        # buffers (24 KiB, which still fits beside the five KV stages): a
        # panel only waits for the bulk store issued three panels earlier,
        # so the staging train does not stall behind fresh store drains.
        self.o_tma_tile = (self.block_tiler_pv[0], 32)
        # Each correction warp bulk-stores the 32 rows it owns (its TMEM lane
        # quarter) of a panel itself, so a panel store waits for no other
        # warp: no cross-warp barrier in the epilogue.
        self.o_tma_warp_tile = (self.o_tma_tile[0] // len(self.correction_warp_ids), 32)
        self.o_tma_stages = 3

        sQ_layout = sm100_utils.make_smem_layout_a(
            tiled_mma_qk_ldq,
            self.q_load_tiler,
            self.q_dtype,
            self.q_data_stages,
        )
        # Block-contiguous unified KV stage: the four K64 chunks of one
        # 16-token sparse block sit 512 B apart, so a whole block is 4 KiB of
        # contiguous SMEM and one 4-KiB TMA box (8 TMA issues per 128-token
        # stage). The QK B-descriptor stays legal (SW64, LBO=512, SBO=2048).
        # Swizzle donor only: the canonical per-K64-chunk layout supplies the
        # SW64 functional; the physical arrangement below replaces its outer.
        sK_layout_canon = sm100_utils.make_smem_layout_b(
            tiled_mma_qk,
            self.mma_tiler_qk,
            self.k_dtype,
            1,
        )
        # Hand-built MMA B view over the block-contiguous stage, mirroring
        # the canonical (((8,16),32), 1, MMA_K, stage) profile with K-first
        # strides: K64 chunks 512 B apart (LBO=512), 8-token groups 2048 B
        # apart (SBO=2048), so one QK descriptor per stage stays legal and
        # kphase k addresses dims [32k, 32k+32).
        sK_layout = cute.make_composed_layout(
            sK_layout_canon.inner,
            0,
            cute.make_layout(
                (
                    (
                        (
                            self.half_block_tokens,
                            self.n_block_size // self.half_block_tokens,
                        ),
                        32,
                    ),
                    1,
                    (self.k_tile // 32, self.kv_chunks_per_stage),
                    self.kv_stage,
                ),
                stride=(
                    ((self.k_tile, self.half_block_tokens * self.head_dim), 1),
                    0,
                    (32, self.half_block_tokens * self.k_tile),
                    self.n_block_size * self.head_dim,
                ),
            ),
        )
        # Rank-3 sparse TMA view in SMEM-linear mode order (64-B segment,
        # nested (8,2)-token rows, K64 chunks); the rest modes enumerate
        # (stage, block). Handing the TMA builder a global tensor pre-split
        # into the same mode order removes its stride-monotonicity
        # coalescing limit: the nested token tile keeps both 8-token halves
        # inside one box, so a whole 16-token x 256-D, 4-KiB block is ONE
        # hardware copy (eight issues per 32-KiB stage instead of sixteen).
        sK_sparse_load_layout = cute.make_composed_layout(
            sK_layout.inner,
            0,
            cute.make_layout(
                (
                    self.k_tile,
                    (
                        self.half_block_tokens,
                        self.sparse_block_size // self.half_block_tokens,
                    ),
                    self.kv_chunks_per_stage,
                    (
                        self.kv_stage,
                        self.gather_blocks_per_tile,
                    ),
                ),
                stride=(
                    1,
                    (self.k_tile, self.half_block_tokens * self.head_dim),
                    self.half_block_tokens * self.k_tile,
                    (
                        self.n_block_size * self.head_dim,
                        self.sparse_block_size * self.head_dim,
                    ),
                ),
            ),
        )
        tP_layout = sm100_utils.make_smem_layout_a(
            tiled_mma_pv,
            self.mma_tiler_pv,
            self.q_dtype,
            self.qk_acc_stage,
        )
        tP_layout_one_stage = cute.select(tP_layout, mode=[0, 1, 2])
        sV_layout = sm100_utils.make_smem_layout_b(
            tiled_mma_pv,
            self.mma_tiler_pv,
            self.v_dtype,
            self.kv_stage,
        )
        # The tensor base is shifted by one SW64 chunk in the kernel,
        # so this N=192 view covers D=[64, 256).
        sV_layout = cute.make_composed_layout(
            sK_layout.inner,
            0,
            cute.make_layout(
                (
                    (
                        (self.k_tile, self.head_dim_v // self.k_tile),
                        (self.half_block_tokens, 32 // self.half_block_tokens),
                    ),
                    1,
                    self.n_block_size // 32,
                    self.kv_stage,
                ),
                stride=(
                    (
                        (1, self.half_block_tokens * self.k_tile),
                        (self.k_tile, self.half_block_tokens * self.head_dim),
                    ),
                    0,
                    32 * self.head_dim,
                    self.n_block_size * self.head_dim,
                ),
            ),
        )
        # TMA load for Q
        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)

        sQ_layout_one_stage = cute.select(sQ_layout, mode=[0, 1, 2])
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q,
            sQ_layout_one_stage,
            self.q_load_tiler,
            tiled_mma_qk_ldq,
            self.cluster_layout_vmnk.shape,
        )

        # Sparse TMA load for K and V. They are the same input tensor; one
        # 128-token stage of the unified 256-D KV is one transaction.
        sK_layout_one_stage = cute.select(sK_layout, mode=[0, 1, 2])
        if cutlass.const_expr(self.paged_kv):
            # Rank-3 KV view for the block gather whose token mode is
            # (token in page, page): pages are read in place at the view's
            # own page stride, so block ID page * 8 + block_in_page is token
            # 16 * block_in_page of that page, and a page ID past the view is
            # zero-filled by the TMA instead of read.
            page_stride = cute.assume(mKV.stride[0], divby=16)
            k_gather = cute.make_tensor(
                k_tensor.iterator,
                cute.make_layout(
                    (
                        self.k_tile,
                        (self.page_size, mKV.shape[0]),
                        self.kv_chunks_per_stage,
                    ),
                    stride=(1, (Int64(self.head_dim), page_stride), self.k_tile),
                ),
            )
        else:
            # Rank-3 KV view for the block gather: (64-B segment, token, K64
            # chunk).  The token mode is flat so a block may start at any token
            # (a sequence's KV start is an arbitrary offset), and its extent is
            # the whole tensor so the TMA zero-fills the tokens of a partial tail
            # block that lie past the end instead of reading beyond it.
            k_gather = cute.make_tensor(
                k_tensor.iterator,
                cute.make_layout(
                    (self.k_tile, s_k_total, self.kv_chunks_per_stage),
                    stride=(1, Int64(self.head_dim), self.k_tile),
                ),
            )
        # The nested (8, 2) token tile stays inside the box, so each dynamic
        # block ID issues one full 16-token x 256-D, 4-KiB transaction.
        block_token_tile = cute.make_layout(
            (
                self.half_block_tokens,
                self.sparse_block_size // self.half_block_tokens,
            ),
            stride=(1, self.half_block_tokens),
        )
        tma_atom_K_sparse, tma_tensor_K_sparse = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_load_op,
            k_gather,
            sK_sparse_load_layout,
            (
                self.k_tile,
                block_token_tile,
                self.kv_chunks_per_stage,
            ),
        )
        # Epilogue: swizzled sO staging layout + rotating TMA bulk stores
        # (per-thread strided STGs would waste most of every sector).
        sO_layout = sm100_utils.make_smem_layout_epi(
            self.o_dtype,
            self.o_layout,
            self.o_tma_tile,
            self.o_tma_stages,
        )
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()
        # One warp's 32-row slab of a panel buffer: whole SW atoms, so the
        # slab keeps the buffer's swizzle phase.
        sO_warp_layout = sm100_utils.make_smem_layout_epi(
            self.o_dtype,
            self.o_layout,
            self.o_tma_warp_tile,
            1,
        )
        tma_atom_O, tma_tensor_O = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op,
            o,
            cute.select(sO_warp_layout, mode=[0, 1]),
            self.o_tma_warp_tile,
        )
        q_copy_size = cute.size_in_bytes(self.q_dtype, sQ_layout_one_stage)
        k_copy_size = cute.size_in_bytes(self.k_dtype, sK_layout_one_stage)
        self.tma_copy_q_bytes = q_copy_size * cute.size(tiled_mma_qk.thr_id.shape)
        self.tma_copy_k_bytes = k_copy_size * cute.size(tiled_mma_qk.thr_id.shape)
        self.k_smem_alloc_bytes = max(
            cute.cosize(sK_layout.outer) * self.k_dtype.width // 8,
            cute.cosize(sK_sparse_load_layout.outer) * self.k_dtype.width // 8,
        )
        self.v_smem_alloc_bytes = cute.cosize(sV_layout.outer) * self.v_dtype.width // 8
        self.kv_smem_alloc_bytes = max(
            self.k_smem_alloc_bytes,
            self.v_smem_alloc_bytes,
        )

        @cute.struct
        class SharedStorage:
            # TMA G2S load barriers: LOAD warp (producer) -> MMA warp (consumer)
            load_q_mbar_ptr: cute.struct.MemRange[
                Int64, self.q_stage * 2
            ]  # load_q_{producer,consumer}
            load_kv_mbar_ptr: cute.struct.MemRange[
                Int64, self.kv_stage * 2
            ]  # load_kv_{producer,consumer}
            # Two 1-stage MMA->softmax pipes (one per S stage), 2 barriers each.
            mma_s_mbar_ptr: cute.struct.MemRange[Int64, self.qk_acc_stage * 2]
            # Softmax -> Correction signaling barriers (row_max/row_sum vec ready)
            s_corr_mbar_ptr: cute.struct.MemRange[
                Int64, self.s_corr_stage * 2
            ]  # s_corr_{producer,consumer}
            topk_prefetch_mbar_ptr: cute.struct.MemRange[
                Int64, self.topk_prefetch_stages * 2
            ]
            sTopkPrefetchMeta: cute.struct.MemRange[
                Int32, self.topk_prefetch_stages * self.topk_prefetch_entries
            ]
            sum_mbar_ptr: cute.struct.MemRange[Int64, 2]
            # second softmax group's stats pipe, the two max-relay
            # channels (WG0->WG1 same-trip, WG1->WG0 lag-1), the relayed
            # running-max exchange buffer [wg][row], and the final-merge
            # stats (m_g, sum_g) per group written at unit end.
            s_corr1_mbar_ptr: cute.struct.MemRange[Int64, self.s_corr_stage * 2]
            relay_mbar_ptr: cute.struct.MemRange[Int64, 2 * 2]
            sMaxRelay: cute.struct.MemRange[Float32, 2 * 128]
            sFinalStats: cute.struct.MemRange[Float32, 2 * 128 * 2]
            # Per-group correction deltas, double-buffered by the matching
            # stats-pipeline handle index.
            sCorrDelta: cute.struct.MemRange[Float32, 2 * self.s_corr_stage * 128]
            # MMA -> Correction ownership barriers for O_partial tokens (online rescale/finalize)
            mma_corr_mbar_ptr: cute.struct.MemRange[
                Int64, self.mma_corr_stage * 2
            ]  # mma_corr_{producer,consumer}
            # Tmem holding buffer
            tmem_holding_buf: Int32
            # Reordered block ids of one tile per prefetch stage: the page warp
            # writes them, the load warp consumes them step by step.
            sSparseKvMeta: cute.struct.Align[
                cute.struct.MemRange[
                    Int32,
                    self.kv_meta_ring_stages
                    * self.sparse_meta_stages
                    * self.gather_blocks_per_tile,
                ],
                16,
            ]
            # Pager-published persistent-work records. Entry 0 is the sparse
            # step count and entry 1 is the actual LPT-mapped global Q row;
            # paged KV adds entry 2, the frontier-tail clear flag.
            sSparseMaskedSteps: cute.struct.MemRange[
                Int32, self.sparse_work_stages * self.work_record_entries
            ]
            # One designated (logical step-zero) sparse score mask per work
            # tile. The pager precomputes one 32-column bitmask per chunk.
            sSparseMaskMeta: cute.struct.MemRange[
                Uint32,
                self.sparse_work_stages * self.sparse_mask_chunks,
            ]
            # Softmax WG -> MMA explicit P-ready: two one-stage pipes. Each slot
            # reserves full+empty storage even though one-way mode intentionally
            # leaves empty unused, keeping the standard pipeline state machinery.
            p_ready_mbar_ptr: cute.struct.MemRange[Int64, 4]

        self.shared_storage = SharedStorage

        # Row claims of the dynamic paged schedule: the launch-control
        # response and its barrier (allocated only by that build).
        @cute.struct
        class ClcStorage:
            clc_mbar_ptr: cute.struct.MemRange[Int64, 1]
            # Loader -> pager: one arrival per row, near its end.
            claim_mbar_ptr: cute.struct.MemRange[Int64, 1]
            # Pager -> loader: one arrival per claim with the claimed row's
            # global Q row (-1 once the grid has none left), so the loader
            # starts that row's Q load without waiting for its KV metadata.
            claimed_mbar_ptr: cute.struct.MemRange[Int64, 1]
            # Correction warps -> correction leader: one arrival per warp once
            # the O stores staged in a borrowed KV stage have read it.
            borrow_mbar_ptr: cute.struct.MemRange[Int64, 1]
            sClaimedRow: cute.struct.MemRange[Int32, 2]
            clc_response: cute.struct.Align[
                cute.struct.MemRange[Int32, self.clc_response_bytes // 4],
                16,
            ]

        self.clc_storage = ClcStorage

        grid = cute.round_up(grid, self.cluster_shape_mnk)
        # Enqueue the kernel on the caller's stream.
        self.kernel(
            tiled_mma_qk,
            tiled_mma_pv,
            tma_atom_Q,
            tma_tensor_Q,
            tma_atom_K_sparse,
            tma_tensor_K_sparse,
            tma_atom_O,
            tma_tensor_O,
            mQ2KIndices,
            mTopkLength,
            o,
            cum_seqlen_q,
            cum_seqlen_k,
            mRowRequest,
            mRowLocalValid,
            mRowVisibleBlocks,
            mPageTable,
            lse,
            mOScale,
            scale_softmax_log2,
            scale_softmax,
            scale_output,
            self.cluster_layout_vmnk,
            sQ_layout,
            sK_layout,
            tP_layout_one_stage,
            sV_layout,
            sK_sparse_load_layout,
            sO_layout,
            self.tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=None,
            stream=stream,
            min_blocks_per_mp=1,
            # Programmatic dependent launch: CTA-local setup (barrier init,
            # TMEM allocation, descriptor prefetch) overlaps the predecessor;
            # every global read waits at griddepcontrol_wait.
            use_pdl=True,
        )

    @cute.jit
    def _load_topk_row(
        self,
        mQ2KIndices: cute.Tensor,
        head_kv_coord: Int32,
        global_q: Int32,
    ) -> cute.Tensor:
        # Each lane owns one aligned int4. Loading that vector directly makes
        # the 512-byte top-k row a single coalesced warp transaction pattern,
        # instead of four scalar, 16-byte-strided instruction waves. Issued
        # by the pager ahead of the row-length load and the prefetch-slot
        # acquire, so both global round trips overlap.
        lane_idx = cute.arch.lane_idx()
        entries_per_lane: cutlass.Constexpr[int] = self.gather_blocks_per_tile // 2
        topk_g2r_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            Int32,
            num_bits_per_copy=128,
        )
        topk_g2r = cute.make_tiled_copy_tv(
            topk_g2r_atom,
            cute.make_layout(self.threads_per_warp),
            cute.make_layout(entries_per_lane),
        )
        topk_thr = topk_g2r.get_slice(lane_idx)
        gTopkRow = mQ2KIndices[head_kv_coord, global_q, None]
        tTgTopk = topk_thr.partition_S(gTopkRow)
        rKvBlockCopy = cute.make_fragment_like(tTgTopk)
        cute.copy(topk_g2r, tTgTopk, rKvBlockCopy)
        return rKvBlockCopy

    def _topk_row_copy(self):
        # One aligned int4 of the 512-byte top-k row per lane (see
        # _load_topk_row).
        entries_per_lane: cutlass.Constexpr[int] = self.gather_blocks_per_tile // 2
        topk_g2r_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            Int32,
            num_bits_per_copy=128,
        )
        return cute.make_tiled_copy_tv(
            topk_g2r_atom,
            cute.make_layout(self.threads_per_warp),
            cute.make_layout(entries_per_lane),
        )

    @cute.jit
    def _make_topk_row_fragment(self, mQ2KIndices: cute.Tensor) -> cute.Tensor:
        topk_thr = self._topk_row_copy().get_slice(cute.arch.lane_idx())
        return cute.make_fragment_like(
            topk_thr.partition_S(mQ2KIndices[Int32(0), Int32(0), None])
        )

    @cute.jit
    def _load_topk_row_into(
        self,
        mQ2KIndices: cute.Tensor,
        head_kv_coord: Int32,
        global_q: Int32,
        rKvBlockCopy: cute.Tensor,
    ) -> None:
        topk_g2r = self._topk_row_copy()
        topk_thr = topk_g2r.get_slice(cute.arch.lane_idx())
        tTgTopk = topk_thr.partition_S(mQ2KIndices[head_kv_coord, global_q, None])
        cute.copy(topk_g2r, tTgTopk, rKvBlockCopy)

    @cute.jit
    def _pager_first_row_loads(
        self,
        warp_idx: Int32,
        total_q: Int32,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mRowRequest: cute.Tensor,
        mRowLocalValid: cute.Tensor,
        mRowVisibleBlocks: cute.Tensor,
        mPageTable: cute.Tensor,
        q_prefetch_args: Tuple,
    ) -> Tuple:
        # The dynamic schedule's first row is the CTA's own, known at entry:
        # the pager issues its TopK and metadata loads before the barrier and
        # TMEM setup, so that DRAM round trip runs under the setup instead of
        # after it. Its own PDL wait comes first (every role still waits at
        # the common site below).
        rKvBlockCopy = self._make_topk_row_fragment(mQ2KIndices)
        topk_len = Int32(0)
        batch_coord = Int32(0)
        local_valid_tokens = Int32(0)
        visible_blocks = Int32(0)
        head_page = Int32(-1)
        row_req_window = Int32(-1)
        if warp_idx == self.page_warp_id:
            cute.arch.griddepcontrol_wait()
            lane_idx = cute.arch.lane_idx()
            global_q = total_q - Int32(1) - Int32(cute.arch.block_idx()[0])
            self._load_topk_row_into(mQ2KIndices, Int32(0), global_q, rKvBlockCopy)
            # Raw length: the capacity clamp (_get_topk_len) is applied where
            # the pager first uses it, so no instruction here waits on these
            # loads and the warp reaches the CTA barrier while they fly.
            topk_len = mTopkLength[Int32(0), global_q]
            batch_coord = mRowRequest[global_q]
            local_valid_tokens = mRowLocalValid[global_q]
            visible_blocks = mRowVisibleBlocks[global_q]
            # Speculative page-table head, loaded beside the TopK: lane c
            # holds column c of the last request's page-table row (the rows
            # of the reverse walk start there; a single-request plan has no
            # other). A row of that request whose live TopK blocks all sit in
            # the first warp-width columns then translates them with shuffles
            # instead of a dependent page-table round trip; any other row
            # reads the table as before (_build_sparse_kv_meta).
            head_request = Int32(mPageTable.shape[0]) - Int32(1)
            # Lanes past a narrow table re-read its last column; only lanes
            # below the table width are ever shuffled from.
            if Int32(mPageTable.shape[1]) > Int32(0):
                head_page = mPageTable[
                    head_request,
                    cutlass.min(lane_idx, Int32(mPageTable.shape[1]) - Int32(1)),
                ]
            # Requests of the rows global_q .. global_q + 31 (clamped to the
            # last row): the frontier-tail test reads one of them.
            row_req_window = mRowRequest[
                cutlass.min(global_q + lane_idx, total_q - Int32(1))
            ]
            # The page-table round trip of this row can only start once the
            # TopK and metadata above have returned. Pull the head of every
            # request's page-table row (one request per thread, up to a warp
            # of requests) toward L2 now, under that round trip: the leading
            # pages of a request then resolve from L2 instead of DRAM.
            # Prefetches are hints; every value is still read below.
            if cute.arch.lane_idx() < cutlass.min(
                Int32(mPageTable.shape[0]), Int32(self.threads_per_warp)
            ):
                head = mPageTable.iterator + Int64(cute.arch.lane_idx()) * Int64(
                    mPageTable.stride[0]
                )
                cute.arch.prefetch(head.llvm_ptr, cache_level="L2")
            (
                tma_atom_Q,
                mQ_qdl,
                thr_mma_qk,
                sQ,
                cluster_layout_vmnk,
                block_in_cluster_coord_vmnk,
                placement_mode,
            ) = q_prefetch_args
            # One-wave plans only (the reverse walk: every CTA owns exactly
            # one row): there the row's Q latency is on the CTA's critical
            # path, so its Q tile starts toward L2 here (a TMA prefetch, a
            # hint only), right behind the TopK loads and ahead of the CTA
            # setup: its DRAM traffic runs under the TopK round trip and the
            # setup, and the loader's Q copy after the CTA barrier reads L2.
            # A multi-wave plan keeps rows streaming through each CTA, so
            # there the prefetch would only delay the pager's setup.
            if placement_mode == Int32(_ReverseRowScheduler.MODE_REVERSE):
                q_cta_layout_pf = cute.make_layout(
                    cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
                )
                gQ_pf = cute.flat_divide(
                    mQ_qdl, cute.select(self.q_load_tiler, mode=[0, 2])
                )
                tSgQ_pf = thr_mma_qk.partition_A(gQ_pf)
                _, tQgQ_pf = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_Q,
                    block_in_cluster_coord_vmnk[2],
                    q_cta_layout_pf,
                    cute.group_modes(sQ, 0, 3),
                    cute.group_modes(tSgQ_pf, 0, 3),
                )
                cute.prefetch(
                    tma_atom_Q,
                    tQgQ_pf[None, Int32(0), None, ((global_q, Int32(0)), Int32(0))][
                        None, 0
                    ],
                )
        return (
            rKvBlockCopy,
            topk_len,
            batch_coord,
            local_valid_tokens,
            visible_blocks,
            head_page,
            row_req_window,
        )

    @cute.jit
    def _build_sparse_kv_meta(
        self,
        sSparseKvMeta: cute.Tensor,
        sSparseMaskMeta: cute.Tensor,
        rKvBlockCopy: cute.Tensor,
        topk_len: Int32,
        q_local: Int32,
        seqlen_q: Int32,
        seqlen_k: Int32,
        n_block_steps: Int32,
        local_valid_tokens: Int32,
        logical_limit: Int32,
        mPageTable: Optional[cute.Tensor],
        request: Int32,
        mRowRequest: Optional[cute.Tensor] = None,
        tail_index: Optional[Int32] = None,
        head_page: Optional[Int32] = None,
        row_req_window: Optional[Int32] = None,
    ) -> Int32:
        # Returns the request of row tail_index when the row metadata is
        # given (0 otherwise): that load needs only the row metadata, so it
        # joins the page-table round trip instead of preceding it.
        tail_request = Int32(0)
        # Only the last live TopK block can be partial. Rotate a partial
        # final step to step zero, whose score mask also clears padding slots.
        # A full final step keeps its order; step zero then has an all-ones mask.
        # Paged KV uses request-local visibility, independent of physical order:
        # the row's local block holds local_valid_tokens live tokens and its
        # logical blocks [0, logical_limit) are mapped by the page table.
        # Padding and unmapped slots keep a negative block ID, whose TMA box
        # lies outside the cache view and lands as zeros, so no page outside
        # the row's TopK is read and stale bytes there cannot reach P x V.
        lane_idx = cute.arch.lane_idx()
        half = lane_idx % Int32(2)
        source_step = lane_idx // Int32(2)
        if cutlass.const_expr(not self.paged_kv):
            # Flat KV uses bottom-right causal alignment within each request.
            causal_limit = q_local + seqlen_k - seqlen_q + Int32(1)
            attention_limit = cutlass.min(seqlen_k, causal_limit)

        entries_per_lane: cutlass.Constexpr[int] = self.gather_blocks_per_tile // 2
        # The pager loaded this lane's int4 of the top-k row (_load_topk_row).
        rKvBlock = cute.make_tensor(
            rKvBlockCopy.iterator,
            cute.make_layout((entries_per_lane,)),
        )
        # topk_length is the only authority on how many slots are live; the
        # slots past it may hold anything, so force them to the padding id.
        # Paged TopK holds request-local logical blocks: translate each live
        # one through the page table; entries outside the row's visible blocks
        # or on an unmapped page become padding.
        if cutlass.const_expr(self.paged_kv):
            rInRange = cute.make_rmem_tensor((entries_per_lane,), Int32)
            rColumn = cute.make_rmem_tensor((entries_per_lane,), Int32)
            rPage = cute.make_rmem_tensor((entries_per_lane,), Int32)
            # The page column depends only on the entry, so the four page
            # loads issue together instead of serializing behind per-entry
            # branches; an out-of-range entry reads column 0 of its own row.
            for entry_iter in cutlass.range_constexpr(entries_per_lane):
                logical = rKvBlock[entry_iter]
                in_range = Int32(1) if logical >= Int32(0) else Int32(0)
                in_range = in_range if logical < logical_limit else Int32(0)
                rInRange[entry_iter] = in_range
                rColumn[entry_iter] = (
                    (logical >> Int32(self.page_block_shift))
                    if in_range != Int32(0)
                    else Int32(0)
                )
            if cutlass.const_expr(head_page is not None):
                # The speculative head (_pager_first_row_loads) covers the
                # row when it belongs to the head's request and every lane's
                # columns fall in the loaded warp-width prefix; one vote makes
                # the choice warp-uniform. Same page values either way.
                head_cols = cutlass.min(
                    Int32(mPageTable.shape[1]), Int32(self.threads_per_warp)
                )
                covered = (
                    Int32(1)
                    if request == Int32(mPageTable.shape[0]) - Int32(1)
                    else Int32(0)
                )
                for entry_iter in cutlass.range_constexpr(entries_per_lane):
                    covered = covered if rColumn[entry_iter] < head_cols else Int32(0)
                all_covered = cute.arch.vote_ballot_sync(covered != Int32(0)) == Uint32(
                    0xFFFFFFFF
                )
                if all_covered:
                    for entry_iter in cutlass.range_constexpr(entries_per_lane):
                        rPage[entry_iter] = cute.arch.shuffle_sync(
                            head_page, offset=rColumn[entry_iter]
                        )
                else:
                    for entry_iter in cutlass.range_constexpr(entries_per_lane):
                        rPage[entry_iter] = mPageTable[request, rColumn[entry_iter]]
            else:
                for entry_iter in cutlass.range_constexpr(entries_per_lane):
                    rPage[entry_iter] = mPageTable[request, rColumn[entry_iter]]
            if cutlass.const_expr(mRowRequest is not None):
                if cutlass.const_expr(row_req_window is not None):
                    # The tail row is at most a block past this row: take its
                    # request from the window loaded with the row metadata.
                    window_offset = tail_index - q_local
                    if (window_offset >= Int32(0)) & (
                        window_offset < Int32(self.threads_per_warp)
                    ):
                        tail_request = cute.arch.shuffle_sync(
                            row_req_window, offset=window_offset
                        )
                    else:
                        tail_request = mRowRequest[tail_index]
                else:
                    tail_request = mRowRequest[tail_index]
        for entry_iter in cutlass.range_constexpr(entries_per_lane):
            source_entry = lane_idx * Int32(entries_per_lane) + Int32(entry_iter)
            kv_block = rKvBlock[entry_iter]
            if cutlass.const_expr(self.paged_kv):
                page = rPage[entry_iter]
                mapped = rInRange[entry_iter] if page >= Int32(0) else Int32(0)
                kv_block = (
                    (page << Int32(self.page_block_shift))
                    + (kv_block & Int32(self.blocks_per_page - 1))
                    if mapped != Int32(0)
                    else Int32(-1)
                )
            if source_entry >= topk_len:
                kv_block = Int32(-1)
            rKvBlock[entry_iter] = kv_block
        final_step = n_block_steps - Int32(1)
        # Owner lane/slot of the last valid entry (entry 0 for an empty row,
        # whose padding id classifies the row as fully masked).
        last_entry = cutlass.max(topk_len - Int32(1), Int32(0))
        last_lane = last_entry // Int32(entries_per_lane)
        last_lane_entry = last_entry - last_lane * Int32(entries_per_lane)
        if cutlass.const_expr(self.paged_kv):
            # A select chain keeps the four-entry fragment in registers (a
            # dynamic index would stage it through local memory).
            local_last_block = rKvBlock[0]
            for entry_iter in cutlass.range_constexpr(1, entries_per_lane):
                local_last_block = (
                    rKvBlock[entry_iter]
                    if last_lane_entry == Int32(entry_iter)
                    else local_last_block
                )
        else:
            local_last_block = rKvBlock[last_lane_entry]
        last_block = cute.arch.shuffle_sync(local_last_block, offset=last_lane)
        if cutlass.const_expr(self.paged_kv):
            final_is_full = (
                ((topk_len & Int32(self.gather_blocks_per_tile - 1)) == Int32(0))
                & (last_block >= Int32(0))
                & (local_valid_tokens == Int32(self.sparse_block_size))
            )
        else:
            final_is_full = (
                ((topk_len & Int32(self.gather_blocks_per_tile - 1)) == Int32(0))
                & (last_block >= Int32(0))
                & (
                    (last_block + Int32(1)) * Int32(self.sparse_block_size)
                    <= attention_limit
                )
            )
        # When the final step is full the row is not rotated, so step zero
        # holds the first eight (fully visible) blocks and receives an
        # all-ones mask computed the same way.
        mask_source_step = final_step if not final_is_full else Int32(0)

        # Two lanes own the eight blocks of the designated masked step.  Each
        # lane directly produces its two 32-token masks.
        if source_step == mask_source_step:
            for pair in cutlass.range_constexpr(0, entries_per_lane, 2):
                kv_block_0 = rKvBlock[pair]
                kv_block_1 = rKvBlock[pair + 1]
                if cutlass.const_expr(self.paged_kv):
                    # Page order has no causal meaning. Only the last live slot
                    # uses logical visibility from the original request metadata.
                    source_entry_0 = lane_idx * Int32(entries_per_lane) + Int32(pair)
                    valid_count_0 = (
                        local_valid_tokens
                        if source_entry_0 == topk_len - Int32(1)
                        else Int32(self.sparse_block_size)
                    )
                    valid_count_1 = (
                        local_valid_tokens
                        if source_entry_0 + Int32(1) == topk_len - Int32(1)
                        else Int32(self.sparse_block_size)
                    )
                else:
                    block_start_0 = kv_block_0 * Int32(self.sparse_block_size)
                    block_start_1 = kv_block_1 * Int32(self.sparse_block_size)
                    valid_count_0 = cutlass.max(
                        Int32(0),
                        cutlass.min(
                            attention_limit - block_start_0,
                            Int32(self.sparse_block_size),
                        ),
                    )
                    valid_count_1 = cutlass.max(
                        Int32(0),
                        cutlass.min(
                            attention_limit - block_start_1,
                            Int32(self.sparse_block_size),
                        ),
                    )
                valid_count_0 = valid_count_0 if kv_block_0 >= Int32(0) else Int32(0)
                valid_count_1 = valid_count_1 if kv_block_1 >= Int32(0) else Int32(0)
                chunk_mask = ((Uint32(1) << Uint32(valid_count_0)) - Uint32(1)) | (
                    ((Uint32(1) << Uint32(valid_count_1)) - Uint32(1))
                    << Uint32(self.sparse_block_size)
                )
                sSparseMaskMeta[
                    half * Int32(entries_per_lane // 2) + Int32(pair // 2)
                ] = chunk_mask

        # Invalid/dead ids (padding) issue a harmless TMA; their score lanes
        # are cleared by the mask above.  Sanitizing here removes the validity
        # compare from every live KV stage issue: flat padding reads block
        # zero of the request's own KV. Paged padding keeps its negative ID.
        if cutlass.const_expr(not self.paged_kv):
            for entry_iter in cutlass.range_constexpr(entries_per_lane):
                kv_block = rKvBlock[entry_iter]
                block_start = kv_block * Int32(self.sparse_block_size)
                valid = (kv_block >= Int32(0)) & (block_start < seqlen_k)
                rKvBlock[entry_iter] = kv_block if valid else Int32(0)

        should_store = source_step < n_block_steps
        reorder_step = source_step
        if not final_is_full:
            reorder_step = (
                Int32(0) if source_step == final_step else source_step + Int32(1)
            )

        if should_store:
            target_base = reorder_step * Int32(
                self.gather_blocks_per_tile
            ) + half * Int32(entries_per_lane)
            target_base_aligned = cute.assume(target_base, divby=entries_per_lane)
            dst_ptr = cute.make_ptr(
                Int32,
                sSparseKvMeta.iterator.toint()
                + Int64(target_base_aligned) * Int64(Int32.width // 8),
                mem_space=sSparseKvMeta.iterator.memspace,
                assumed_align=16,
            )
            dst_vec = cute.make_tensor(
                dst_ptr,
                cute.make_layout((entries_per_lane,), stride=(1,)),
            )
            r2s_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                Int32,
                num_bits_per_copy=128,
            )
            cute.copy(r2s_atom, rKvBlock, dst_vec)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()
        return tail_request

    @cute.jit
    def _get_topk_len(
        self,
        mTopkLength: cute.Tensor,
        head_kv_coord: Int32,
        global_q: Int32,
    ) -> Int32:
        # Clamp to the row capacity so corrupt metadata cannot index the
        # top-k meta staging past its end.
        return cutlass.min(
            mTopkLength[head_kv_coord, global_q], Int32(self.topk_capacity)
        )

    @cute.jit
    def _get_n_block_steps(self, topk_len: Int32) -> Int32:
        sparse_per_tile = Int32(self.gather_blocks_per_tile)
        loop_steps = (topk_len + sparse_per_tile - Int32(1)) // sparse_per_tile
        return cutlass.max(loop_steps, Int32(1))

    @cute.jit
    def _load_sparse_k_stage_blocks(
        self,
        tma_atom_K_sparse: cute.CopyAtom,
        tKgK: cute.Tensor,
        tKsK: cute.Tensor,
        sSparseKvMeta: cute.Tensor,
        step: Int32,
        stage_index: Int32,
        tma_bar_ptr,
        load_warp_rank: Int32,
    ) -> None:
        # One 4-KiB TMA box per 16-token block (the block-contiguous SW64
        # stage layout makes a whole block one contiguous SMEM window):
        # a 128-token stage is 8 TMA issues instead of 16. The 8 block ids
        # arrive with one coalesced per-lane LDS; each block then reads its
        # id via SHFL.IDX instead of a serial broadcast-LDS chain.
        lane_idx = cute.arch.lane_idx()
        meta_lane = Int32(0)
        # The metadata ring holds one complete 16-step row, so the slot is the
        # plain step-major index with no wrap.
        if lane_idx < Int32(self.gather_blocks_per_tile):
            meta_lane = sSparseKvMeta[
                step * Int32(self.gather_blocks_per_tile) + lane_idx
            ]
        blocks_per_loader = self.gather_blocks_per_tile // len(self.load_warp_ids)
        for local_segment in cutlass.range_constexpr(blocks_per_loader):
            tma_segment = local_segment + load_warp_rank * Int32(blocks_per_loader)
            kv_block = cute.arch.shuffle_sync(meta_lane, offset=Int32(tma_segment))
            tma_kv_block = cute.arch.make_warp_uniform(kv_block)
            cute.copy(
                tma_atom_K_sparse,
                tKgK[None, 0, tma_kv_block, 0],
                tKsK[None, (stage_index, Int32(tma_segment))],
                tma_bar_ptr=tma_bar_ptr,
            )

    @cute.jit
    def _effective_walk(
        self,
        tile_sched_params,
        mRowVisibleBlocks: Optional[cute.Tensor],
    ):
        """(first tile, tile stride, placement mode) of this CTA.

        Flat KV and paged plans with at most one row per SM walk the launch
        grid. A balanced paged launch has one CTA per SM: short KV (the
        plan's last row sees no more blocks than the TopK holds, so every
        row's TopK covers its visible blocks and row lengths grow with
        position) keeps every CTA and the host's snake/split placement;
        uniform rows walk in reverse over the balanced grid (fewest CTAs for
        the minimum number of rounds), and the CTAs past it own no tiles.
        Plan-owned metadata, same answer in every role and CTA.
        """
        cta = cute.arch.block_idx()[0]
        grid = cute.arch.grid_dim()[0]
        mode = Int32(_ReverseRowScheduler.MODE_REVERSE)
        tile = cta
        if cutlass.const_expr(self.paged_kv):
            total_q = tile_sched_params.total_q
            if tile_sched_params.mode != Int32(_ReverseRowScheduler.MODE_REVERSE):
                last_visible = mRowVisibleBlocks[total_q - Int32(1)]
                if last_visible <= Int32(self.topk_capacity):
                    mode = tile_sched_params.mode
                else:
                    num_rounds = (total_q + grid - Int32(1)) // grid
                    grid = (total_q + num_rounds - Int32(1)) // num_rounds
                    if cta >= grid:
                        tile = total_q
        return tile, grid, mode

    @cute.jit
    def make_tile_scheduler(
        self,
        tile_sched_params,
        walk: Tuple,
    ):
        if cutlass.const_expr(self.paged_kv):
            return _ReverseRowScheduler.create(tile_sched_params, walk)
        return SingleTileVarlenScheduler.create(tile_sched_params)

    @cute.kernel
    def kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_Q: cute.CopyAtom,
        mQ_qdl: cute.Tensor,
        tma_atom_K_sparse: cute.CopyAtom,
        mKSparse_kdl: cute.Tensor,
        tma_atom_O: cute.CopyAtom,
        mO_tma_qdl: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mO_qdl: cute.Tensor,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        mRowRequest: Optional[cute.Tensor],
        mRowLocalValid: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mPageTable: Optional[cute.Tensor],
        mLSE: Optional[cute.Tensor],
        mOScale: Optional[cute.Tensor],
        scale_softmax_log2: Float32,
        scale_softmax: Float32,
        scale_output: Float32,
        cluster_layout_vmnk: cute.Layout,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        tP_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sK_sparse_load_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
        tile_sched_params,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        mma_tile_coord_v = Int32(0)
        cta_rank_in_cluster = Int32(0)
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        # Shared storage is address arithmetic only: the barrier storage, the
        # CLC storage and the Q stage are carved first (same order, same
        # addresses as the rest of the carve-out below), so the pager's
        # entry-time Q prefetch can partition the row's Q tile right behind
        # its TopK loads.
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        clc_storage = None
        if cutlass.const_expr(self.use_clc):
            clc_storage = smem.allocate(self.clc_storage)
        sQ = smem.allocate_tensor(
            element_type=self.q_dtype,
            layout=sQ_layout.outer,
            swizzle=sQ_layout.inner,
            byte_alignment=128,
        )
        pager_first_row = None
        if cutlass.const_expr(self.use_clc and not self.paged_kv):
            pager_first_row = self._pager_first_row_loads_flat(
                warp_idx, tile_sched_params.total_q, mQ2KIndices, mTopkLength
            )
        elif cutlass.const_expr(self.use_clc):
            pager_first_row = self._pager_first_row_loads(
                warp_idx,
                tile_sched_params.total_q,
                mQ2KIndices,
                mTopkLength,
                mRowRequest,
                mRowLocalValid,
                mRowVisibleBlocks,
                mPageTable,
                (
                    tma_atom_Q,
                    mQ_qdl,
                    tiled_mma_qk.get_slice(mma_tile_coord_v),
                    sQ,
                    cluster_layout_vmnk,
                    block_in_cluster_coord_vmnk,
                    tile_sched_params.mode,
                ),
            )
        if cutlass.const_expr(self.use_clc):
            # Dynamic rows: every role follows the pager's work records.
            walk = (
                Int32(0),
                Int32(1),
                Int32(_ReverseRowScheduler.MODE_REVERSE),
            )
        else:
            # Plan-owned row metadata only: legal ahead of the PDL wait.
            walk = self._effective_walk(tile_sched_params, mRowVisibleBlocks)
        walk_tile, walk_stride, _ = walk

        #
        # Prefetch tma desc
        #
        if warp_idx == self.load_warp_id:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_Q)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_K_sparse)
            # K and V share one descriptor, so the third prefetch goes to the
            # O store.
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_O)

        # Alloc
        # TMEM allocation touches neither global memory nor the pipeline
        # barriers: the allocator (MMA) warp issues it right here, so its
        # latency runs under the CTA setup below instead of after the CTA
        # barrier. Every role still retrieves the address only behind
        # tmem_alloc_barrier.
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            # Synchronize explicitly through tmem_alloc_barrier below: DSL
            # argument reconstruction replaces custom barriers with NamedBarrier.
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=False,
        )
        tmem.allocate(self.tmem_alloc_cols)
        clc_mbar = None
        clc_response = None
        claim_mbar = None
        claimed_mbar = None
        borrow_mbar = None
        sClaimedRow = None
        if cutlass.const_expr(self.use_clc):
            clc_mbar = clc_storage.clc_mbar_ptr.data_ptr()
            clc_response = clc_storage.clc_response.data_ptr()
            claim_mbar = clc_storage.claim_mbar_ptr.data_ptr()
            claimed_mbar = clc_storage.claimed_mbar_ptr.data_ptr()
            borrow_mbar = clc_storage.borrow_mbar_ptr.data_ptr()
            sClaimedRow = clc_storage.sClaimedRow.get_tensor(cute.make_layout(2))
            # One arrival (the pager's expect-tx) per claim; the response
            # bytes complete the transaction. The claim barrier takes one
            # loader arrival per row.
            if warp_idx == self.page_warp_id:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(clc_mbar, 1)
                    cute.arch.mbarrier_init(claim_mbar, 1)
                    cute.arch.mbarrier_init(claimed_mbar, 1)
                    cute.arch.mbarrier_init(
                        borrow_mbar, len(self.correction_warp_ids)
                    )
                cute.arch.mbarrier_init_fence()

        # Q uses this pipe only for SMEM ownership. Its TMA transaction is
        # counted by the first KV-full barrier below, so acquire waits for
        # empty and release remains tcgen-linked without a separate Q-full
        # arm/wait handshake.
        load_q_pipeline = pipeline.PipelineAsyncUmma.create(
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        load_q_producer, load_q_consumer = load_q_pipeline.make_participants()
        load_k_pipeline = pipeline.PipelineTmaUmma.create(
            num_stages=self.kv_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_k_bytes,
            barrier_storage=storage.load_kv_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        _, load_k_consumer = load_k_pipeline.make_participants()
        # S stage s is statically owned by softmax group s. Each pipe is
        # a plain two-party 1-stage ring (MMA producer, one 128-thread
        # warpgroup consumer) - sequential parity on both sides, no shared-
        # buffer phase coupling. "S released" doubles as the
        # implicit P-written signal (release happens after the P store),
        # which orders PV(i) against QK(i+2) on the same stage.
        mma_s0_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                self.softmax_stats_warps
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_s_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        mma_s0_producer, mma_s0_consumer = mma_s0_pipe.make_participants()
        mma_s1_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                self.softmax_stats_warps
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_s_mbar_ptr.data_ptr() + 2,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        mma_s1_producer, mma_s1_consumer = mma_s1_pipe.make_participants()
        s_corr_pipe = pipeline.PipelineAsync.create(
            num_stages=self.s_corr_stage,
            # Stats pipe of softmax group 0 (its owned steps 0,2,4,...).
            # Group 1 publishes through s_corr1 below; correction alternates.
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s_corr_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        s_corr_producer, s_corr_consumer = s_corr_pipe.make_participants()
        topk_consumer_threads = self.threads_per_warp * len(self.load_warp_ids)
        topk_prefetch_producer, topk_prefetch_consumer = pipeline.PipelineAsync.create(
            num_stages=self.topk_prefetch_stages,
            producer_group=make_thread_cooperative_group(self.threads_per_warp),
            consumer_group=make_thread_cooperative_group(topk_consumer_threads),
            barrier_storage=storage.topk_prefetch_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        sum_producer, sum_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            # Both softmax groups publish their final (m_g, sum_g) into
            # sFinalStats; correction merges and normalizes once per unit.
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.sum_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        # Softmax group 1's stats pipe (its owned steps 1,3,5,...).
        s_corr1_pipe = pipeline.PipelineAsync.create(
            num_stages=self.s_corr_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s_corr1_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        s_corr1_producer, s_corr1_consumer = s_corr1_pipe.make_participants()
        # Max-relay channels over sMaxRelay[wg][row] (1-deep each).
        # relay01: WG0 publishes its running max for trip t; WG1 reads it
        # the same trip before deciding its own rebase. relay10: WG1
        # publishes at trips 0..T-2; WG0 reads it at trips 1..T-1 (lag 1).
        # The lazy-rebase margin makes the lag numerically safe: each
        # group's own tile is bounded against the max it actually used.
        relay01_pipe = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            barrier_storage=storage.relay_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        relay01_producer, relay01_consumer = relay01_pipe.make_participants()
        relay10_pipe = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            barrier_storage=storage.relay_mbar_ptr.data_ptr() + 2,
            defer_sync=True,
        )
        relay10_producer, relay10_consumer = relay10_pipe.make_participants()
        mma_corr_producer, mma_corr_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_corr_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                len(self.correction_warp_ids)
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_corr_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        # Keep CUTLASS's proven full-barrier phase/index machinery. One-way
        # mode commits/advances only the full side and waits/advances only
        # the consumer side: no empty acquire/release and therefore no
        # midpoint tcgen05.commit.
        p_ready_stages = 1
        p_ready0_pipe = pipeline.PipelineAsyncUmma.create(
            num_stages=p_ready_stages,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            barrier_storage=storage.p_ready_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        p_ready0_producer, p_ready0_consumer = p_ready0_pipe.make_participants()
        p_ready1_pipe = pipeline.PipelineAsyncUmma.create(
            num_stages=p_ready_stages,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            barrier_storage=(storage.p_ready_mbar_ptr.data_ptr() + 2 * p_ready_stages),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        p_ready1_producer, p_ready1_consumer = p_ready1_pipe.make_participants()
        # Tensor memory dealloc barrier init
        # Publish pipeline barrier initialization before participating warps proceed.
        pipeline.pipeline_init_arrive(
            cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True
        )

        sK_storage = smem.allocate(self.kv_smem_alloc_bytes, byte_alignment=128)
        sV_storage = sK_storage
        sK = cute.make_tensor(
            cute.recast_ptr(sK_storage, sK_layout.inner, dtype=self.k_dtype),
            sK_layout.outer,
        )
        # V is the D=[64, 256) suffix: skip the first K64 chunk, which is one
        # whole SW64 atom in the block-contiguous stage.
        sV_offset = self.half_block_tokens * (self.head_dim - self.head_dim_v)
        # 24 KiB three-buffer swizzled BF16 O staging for the coalesced TMA stores.
        sO = smem.allocate_tensor(
            element_type=self.o_dtype,
            layout=sO_layout.outer,
            swizzle=sO_layout.inner,
            byte_alignment=128,
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                sV_storage + sV_offset,
                sV_layout.inner,
                dtype=self.v_dtype,
            ),
            sV_layout.outer,
        )
        sK_sparse_load = cute.make_tensor(
            cute.recast_ptr(
                sK_storage, sK_sparse_load_layout.inner, dtype=self.k_dtype
            ),
            sK_sparse_load_layout.outer,
        )
        sSparseKvMeta = storage.sSparseKvMeta.get_tensor(
            cute.make_layout(
                (
                    self.kv_meta_ring_stages,
                    self.sparse_meta_stages * self.gather_blocks_per_tile,
                ),
                stride=(self.sparse_meta_stages * self.gather_blocks_per_tile, 1),
            )
        )
        sSparseMaskedSteps = storage.sSparseMaskedSteps.get_tensor(
            cute.make_layout(
                (self.sparse_work_stages, self.work_record_entries),
                stride=(self.work_record_entries, 1),
            )
        )
        sSparseMaskMeta = storage.sSparseMaskMeta.get_tensor(
            cute.make_layout(
                (
                    self.sparse_work_stages,
                    self.sparse_mask_chunks,
                ),
                stride=(self.sparse_mask_chunks, 1),
            )
        )
        sTopkPrefetchMeta = storage.sTopkPrefetchMeta.get_tensor(
            cute.make_layout(
                (self.topk_prefetch_stages, self.topk_prefetch_entries),
                stride=(self.topk_prefetch_entries, 1),
            )
        )
        # [wg][row]: each softmax group's latest published running max.
        sMaxRelay = storage.sMaxRelay.get_tensor(
            cute.make_layout((2, 128), stride=(128, 1))
        )
        # [wg][row][(m_g, sum_g)]: unit-end stats for the final merge.
        sFinalStats = storage.sFinalStats.get_tensor(
            cute.make_layout((2, 128, 2), stride=(256, 2, 1))
        )
        sCorrDelta = storage.sCorrDelta.get_tensor(
            cute.make_layout(
                (2, self.s_corr_stage, 128),
                stride=(self.s_corr_stage * 128, 128, 1),
            )
        )
        thr_mma_qk = tiled_mma_qk.get_slice(mma_tile_coord_v)  # default 1sm
        thr_mma_pv = tiled_mma_pv.get_slice(mma_tile_coord_v)  # default 1sm
        tSrK = thr_mma_qk.make_fragment_B(sK)
        tOrV = thr_mma_pv.make_fragment_B(sV)
        qk_acc_shape = thr_mma_qk.partition_shape_C(
            (self.mma_tiler_qk[0], self.mma_tiler_qk[1])
        )
        tStS = thr_mma_qk.make_fragment_C(cute.append(qk_acc_shape, self.qk_acc_stage))
        pv_acc_shape = thr_mma_pv.partition_shape_C(
            (self.mma_tiler_pv[0], self.mma_tiler_pv[1])
        )
        tOtO = thr_mma_pv.make_fragment_C(pv_acc_shape)
        tOtO_layout = cute.append(
            tOtO.layout,
            cute.make_layout(
                self.iterations_pv,
                stride=self.mma_tiler_pv[1] // self.tmem_warp_shape_mn[1],
            ),
        )
        tStS = cute.make_tensor(tStS.iterator + self.tmem_s_offset, tStS.layout)
        tOtO_staged = cute.make_tensor(tOtO.iterator + self.tmem_o_offset, tOtO_layout)
        # Packed E4M3 Q occupies the unused final 64 TMEM columns.  The MMA
        # fragment reads this image directly; the companion native-coordinate
        # tensor is the destination of one 128x256-bit S2T copy per work tile.
        q_tmem_iterator = tStS.iterator + self.tmem_q_offset
        tQt = cute.make_tensor(q_tmem_iterator, sQ_layout.outer)
        tSrQ_frag = thr_mma_qk.make_fragment_A(tQt)
        tSrQ = cute.make_tensor(
            cute.recast_ptr(q_tmem_iterator, dtype=self.q_dtype),
            tSrQ_frag.layout,
        )
        tQt_e4m3 = cute.make_tensor(
            cute.recast_ptr(q_tmem_iterator, dtype=self.q_dtype),
            cute.make_layout(
                (self.mma_tiler_qk[0], self.head_dim),
                stride=(262144, 1),
            ),
        )
        # Logical (M,K) view of the swizzled Q SMEM stage for the S2T source.
        sQ_mk = cute.make_tensor(
            sQ.iterator,
            cute.make_layout(
                (self.mma_tiler_qk[0], (32, 4, self.head_dim // 128)),
                stride=(128, (1, 32, 16384)),
            ),
        )

        # ///////////////////////////////////////////////////////////////////////////////
        #  EMPTY
        # ///////////////////////////////////////////////////////////////////////////////
        # Every warp first drops to the base budget so the softmax and
        # correction roles can grow into the released registers.
        if warp_idx >= self.empty_warp_id[0] and warp_idx <= self.empty_warp_id[-1]:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
        if (
            warp_idx >= self.softmax_warp_ids[0]
            and warp_idx <= self.correction_warp_ids[-1]
        ):
            cute.arch.setmaxregister_decrease(self.num_regs_other)
        if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
        cute.arch.barrier()

        # Cluster wait
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        # The MMA warp allocated TMEM at entry (see the shared storage
        # allocation); holding its columns, it releases the dependent grid:
        # that grid's own griddepcontrol_wait still orders it behind this
        # whole grid, so the early release only hides its launch latency.
        if warp_idx == self.mma_warp_id:
            cute.arch.griddepcontrol_launch_dependents()
        # PDL ordering: the prerequisite grid must be complete before any
        # role reads cu_seqlens, TopK, Q or KV, or writes O.
        cute.arch.griddepcontrol_wait()

        # Every role walks the same persistent tile stream and stops at the
        # same bound: the rows cu_seqlens_q covers (a Q buffer longer than
        # the sequences yields no extra tiles), which the scheduler also
        # applies to the pager and loader tiles. Per-row metadata covers
        # exactly the Q rows.
        if cutlass.const_expr(self.paged_kv or self.use_clc):
            # Dynamic flat rows map to requests in the pager; rows outside
            # every request run as empty rows whose O/LSE are not written.
            valid_q_tiles = tile_sched_params.total_q
        elif cutlass.const_expr(self.single_sequence_direct_map):
            valid_q_tiles = cum_seqlen_q[1] - cum_seqlen_q[0]
        else:
            valid_q_tiles = cutlass.min(
                tile_sched_params.total_q,
                cum_seqlen_q[tile_sched_params.num_batch],
            )

        # ///////////////////////////////////////////////////////////////////////////////
        #  TOPK METADATA PREFETCH
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.page_warp_id:
            if cutlass.const_expr(self.use_clc):
                if cutlass.const_expr(self.paged_kv):
                    pager_row_args = (
                        mQ2KIndices,
                        mTopkLength,
                        mRowRequest,
                        mRowLocalValid,
                        mRowVisibleBlocks,
                        mPageTable,
                    )
                else:
                    pager_row_args = (
                        mQ2KIndices,
                        mTopkLength,
                        cum_seqlen_q,
                        cum_seqlen_k,
                    )
                self.pager_clc_loop(
                    pager_row_args,
                    valid_q_tiles,
                    (
                        sSparseKvMeta,
                        sSparseMaskMeta,
                        sSparseMaskedSteps,
                        sTopkPrefetchMeta,
                    ),
                    topk_prefetch_producer,
                    (clc_mbar, clc_response, claim_mbar, claimed_mbar, sClaimedRow),
                    pager_first_row,
                    tile_sched_params.mode,
                )
            else:
                tile_sched = self.make_tile_scheduler(tile_sched_params, walk)
                work_tile = tile_sched.initial_work_tile_info()
                sparse_work_stage = Int32(0)
                while work_tile.is_valid_tile:
                    curr_block_coord = work_tile.tile_idx
                    q_local = curr_block_coord[0]
                    head_kv_coord = curr_block_coord[1]
                    batch_coord = curr_block_coord[2]
                    if cutlass.const_expr(self.paged_kv):
                        # The row walk yields global rows; each row names its
                        # request and its own causal extent.
                        global_q = q_local
                        seqlen_q = Int32(0)
                        seqlen_k = Int32(0)
                    else:
                        # The direct scheduler yields local q rows of the owning
                        # sequence.
                        cuseqlen_q = cum_seqlen_q[batch_coord]
                        seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                        _, seqlen_k = self._get_k_start_and_seqlen(
                            cum_seqlen_k, batch_coord
                        )
                        global_q = cuseqlen_q + q_local
                    rKvBlockCopy = self._load_topk_row(
                        mQ2KIndices, head_kv_coord, global_q
                    )
                    topk_len = self._get_topk_len(mTopkLength, head_kv_coord, global_q)
                    if cutlass.const_expr(self.paged_kv):
                        batch_coord = mRowRequest[global_q]
                        local_valid_tokens = mRowLocalValid[global_q]
                        logical_limit = cutlass.min(
                            mRowVisibleBlocks[global_q],
                            Int32(mPageTable.shape[1]) * Int32(self.blocks_per_page),
                        )
                        # Rows of a request hold consecutive positions, so the
                        # tokens behind this row in its local block were written
                        # iff the request has the row that far ahead; otherwise
                        # they lie past its KV length and softmax clears them.
                        tail_row = (
                            global_q
                            + Int32(self.sparse_block_size)
                            - local_valid_tokens
                        )
                        tail_request = mRowRequest[
                            cutlass.min(tail_row, valid_q_tiles - Int32(1))
                        ]
                        tail_unwritten = (tail_row >= valid_q_tiles) | (
                            tail_request != batch_coord
                        )
                        clear_tail = (
                            Int32(1)
                            if tail_unwritten
                            & (local_valid_tokens < Int32(self.sparse_block_size))
                            else Int32(0)
                        )
                    else:
                        local_valid_tokens = Int32(self.sparse_block_size)
                        logical_limit = Int32(0)
                    tidx, _, _ = cute.arch.thread_idx()
                    lane_idx = tidx % Int32(self.threads_per_warp)
                    topk_handle = topk_prefetch_producer.acquire_and_advance()
                    # The block-order and mask build runs on this otherwise idle
                    # warp, up to 4 tiles ahead of the load warp behind the
                    # prefetch ring, so the load warp never touches mQ2KIndices.
                    n_block_steps = self._get_n_block_steps(topk_len)
                    sKvMetaStage = sSparseKvMeta[topk_handle.index, None]
                    sSparseMaskMetaWork = sSparseMaskMeta[sparse_work_stage, None]
                    self._build_sparse_kv_meta(
                        sKvMetaStage,
                        sSparseMaskMetaWork,
                        rKvBlockCopy,
                        topk_len,
                        q_local,
                        seqlen_q,
                        seqlen_k,
                        n_block_steps,
                        local_valid_tokens,
                        logical_limit,
                        mPageTable,
                        batch_coord,
                    )
                    if lane_idx == Int32(0):
                        sTopkPrefetchMeta[
                            topk_handle.index,
                            Int32(0),
                        ] = n_block_steps
                        sSparseMaskedSteps[sparse_work_stage, Int32(0)] = n_block_steps
                        sSparseMaskedSteps[sparse_work_stage, Int32(1)] = global_q
                        if cutlass.const_expr(self.paged_kv):
                            sSparseMaskedSteps[sparse_work_stage, Int32(2)] = clear_tail
                    cute.arch.fence_view_async_shared()
                    topk_handle.commit()
                    work_tile = tile_sched.advance_to_next_work()
                    sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                        self.sparse_work_stages - 1
                    )
                topk_prefetch_producer.tail()

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
            if cutlass.const_expr(self.use_clc):
                self.load_loop_clc(
                    warp_idx,
                    valid_q_tiles,
                    thr_mma_qk,
                    tma_atom_Q,
                    tma_atom_K_sparse,
                    mQ_qdl,
                    mKSparse_kdl,
                    sQ,
                    sK_sparse_load,
                    sSparseKvMeta,
                    sSparseMaskedSteps,
                    sTopkPrefetchMeta,
                    topk_prefetch_consumer,
                    load_q_producer,
                    load_q_pipeline,
                    load_k_pipeline,
                    block_in_cluster_coord_vmnk,
                    cluster_layout_vmnk,
                    claim_mbar,
                    claimed_mbar,
                    sClaimedRow,
                )
            else:
                self.load_loop(
                    warp_idx,
                    self.make_tile_scheduler(tile_sched_params, walk),
                    thr_mma_qk,
                    tma_atom_Q,
                    tma_atom_K_sparse,
                    mQ_qdl,
                    mKSparse_kdl,
                    cum_seqlen_q,
                    cum_seqlen_k,
                    sQ,
                    sK_sparse_load,
                    sSparseKvMeta,
                    sSparseMaskedSteps,
                    sTopkPrefetchMeta,
                    topk_prefetch_consumer,
                    load_q_producer,
                    load_k_pipeline,
                    block_in_cluster_coord_vmnk,
                    cluster_layout_vmnk,
                )

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            self.tmem_alloc_barrier.arrive_and_wait()
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)

            s2t_atom_q = cute.make_copy_atom(
                tcgen05.Cp128x256bOp(tcgen05.CtaGroup.ONE),
                self.q_dtype,
            )
            tiled_s2t_q = tcgen05.make_s2t_copy(s2t_atom_q, tQt_e4m3)
            thr_s2t_q = tiled_s2t_q.get_slice(0)
            tQs_s2t_raw = thr_s2t_q.partition_S(sQ_mk)
            tQs_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_s2t_q, tQs_s2t_raw)
            tQt_s2t = thr_s2t_q.partition_D(tQt_e4m3)
            tSrQ_smem = None
            tiled_mma_qk_ldq = None
            if cutlass.const_expr(self.use_clc):
                # A hoisted next-row QK0 reads Q straight from its SMEM stage:
                # the S2T copy into the TMEM Q image (which the current row's
                # QKs still own when QK0 is issued) is deferred past PVend,
                # off the tensor-pipe path ahead of QK0 and the last PV.
                tiled_mma_qk_ldq = sm100_utils.make_trivial_tiled_mma(
                    self.q_dtype,
                    self.k_dtype,
                    self.q_major_mode,
                    self.k_major_mode,
                    self.qk_acc_dtype,
                    tcgen05.CtaGroup.ONE,
                    self.mma_tiler_qk[:2],
                    tcgen05.OperandSource.SMEM,
                )
                tSrQ_smem = tiled_mma_qk_ldq.get_slice(0).make_fragment_A(sQ)

            flat_tile_idx = walk_tile
            flat_tile_stride = walk_stride
            sparse_work_stage = Int32(0)
            load_k_releaser = load_k_consumer.clone()
            # Hold one acquired handle per stage-ownership pipe across
            # persistent work tiles (virgin credits consumed here). An
            # acquire on pipe s is also the readiness signal for the P tile
            # in stage s (the owning group releases after its P store).
            qk_s0_handle = mma_s0_producer.acquire_and_advance()
            qk_s1_handle = mma_s1_producer.acquire_and_advance()

            q_phases_per_stage = self.head_dim // 32 // self.q_data_stages
            # Software-pipelined tile boundary: when a tile's last step
            # used S stage 1 (even step count), stage 0 is already free, so
            # the next tile's QK0 is issued BEFORE this tile's final PV and
            # the tensor pipe computes the next scores while the last
            # softmax step drains. qk0_issued carries that across tiles.
            qk0_issued = Int32(0)
            if cutlass.const_expr(self.use_clc):
                # Rows arrive in the pager's order. A zero step count in the
                # work record behind a KV stage ends this CTA's rows (the
                # loader completes that stage without bytes); the loop runs
                # one extra pass for it that only hands the stage back.
                n_block_steps = Int32(1)
                # TMEM S stage parity of the current row (see softmax_role):
                # step i uses stage (i & 1) ^ s_flip; the softmax groups and
                # their pipes keep owning the even / odd steps.
                s_flip = Int32(0)
                # The CTA's own row always exists: its Q has its own full
                # barrier, so it is staged into TMEM (and its SMEM slot
                # returned) while the row's KV is still in flight.
                q_first_handle = load_q_consumer.wait_and_advance()
                cute.copy(tiled_s2t_q, tQs_s2t, tQt_s2t)
                q_first_handle.release()
                q_staged = Int32(1)
                q_copy_pending = Int32(0)
                while n_block_steps != Int32(0):
                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                    if qk0_issued == Int32(0):
                        tStS_qk0 = tStS[None, None, None, s_flip]
                        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                        qk0_kv_handle = load_k_consumer.wait_and_advance()
                        if cute.arch.make_warp_uniform(
                            sSparseMaskedSteps[sparse_work_stage, Int32(0)]
                        ) != Int32(0):
                            tSrK_qk0 = tSrK[None, None, None, qk0_kv_handle.index]
                            cute.arch.fence_view_async_shared()
                            if q_staged == Int32(0):
                                # QK0 reads Q from SMEM and is published to
                                # group 0 before the S2T copy is issued (a
                                # commit covers every earlier tcgen05 op), so
                                # S0 does not wait for the copy.
                                tiled_mma_qk_ldq.set(tcgen05.Field.ACCUMULATE, False)
                                for q_flat_phase in cutlass.range_constexpr(
                                    q_phases_per_stage
                                ):
                                    cute.gemm(
                                        tiled_mma_qk_ldq,
                                        tStS_qk0,
                                        tSrQ_smem[None, None, q_flat_phase, 0],
                                        tSrK_qk0[None, None, q_flat_phase],
                                        tStS_qk0,
                                    )
                                    tiled_mma_qk_ldq.set(
                                        tcgen05.Field.ACCUMULATE, True
                                    )
                                qk_s0_handle.commit()
                                q_releaser = load_q_consumer.clone()
                                cute.copy(tiled_s2t_q, tQs_s2t, tQt_s2t)
                                q_releaser.release()
                                load_q_consumer.advance()
                            else:
                                for q_flat_phase in cutlass.range_constexpr(
                                    q_phases_per_stage
                                ):
                                    cute.gemm(
                                        tiled_mma_qk,
                                        tStS_qk0,
                                        tSrQ[None, None, q_flat_phase, 0],
                                        tSrK_qk0[None, None, q_flat_phase],
                                        tStS_qk0,
                                    )
                                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                                qk_s0_handle.commit()
                            q_staged = Int32(0)
                    n_block_steps = cute.arch.make_warp_uniform(
                        sSparseMaskedSteps[sparse_work_stage, Int32(0)]
                    )
                    for _step in cutlass.range(1, n_block_steps, 1, unroll=1):
                        # QK(i) into stage (i & 1) ^ s_flip via the pipe of
                        # group (i & 1), whose held handle (acquired at step
                        # i-1, or pre-loop) proves the stage free.
                        stage_par = _step % 2
                        tStS_slice = tStS[None, None, None, stage_par ^ s_flip]
                        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                        full_kv_handle = load_k_consumer.wait_and_advance()
                        tSrK_trans_slice = tSrK[None, None, None, full_kv_handle.index]
                        # 8 flat K32 phases cover the 256-wide stage.
                        for kphase_idx in cutlass.range_constexpr(8):
                            qk_q_operand = tSrQ[
                                None,
                                None,
                                kphase_idx % q_phases_per_stage,
                                kphase_idx // q_phases_per_stage,
                            ]
                            cute.gemm(
                                tiled_mma_qk,
                                tStS_slice,
                                qk_q_operand,
                                tSrK_trans_slice[None, None, kphase_idx],
                                tStS_slice,
                            )
                            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                        if stage_par == 0:
                            qk_s0_handle.commit()
                        else:
                            qk_s1_handle.commit()

                        # PV(i-1): re-acquire stage (i-1 & 1)'s pipe - the
                        # owning group's release doubles as "P written".
                        p_stage = (_step - 1) % 2
                        o_handle = mma_corr_producer.acquire_and_advance()
                        if p_stage == 0:
                            p_ready0_consumer.wait_and_advance()
                        else:
                            p_ready1_consumer.wait_and_advance()
                        pv_whether_acc = tiled_mma_pv.get(tcgen05.Field.ACCUMULATE)
                        tStS_slice = tStS[None, None, None, p_stage ^ s_flip]
                        p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
                        tP = cute.make_tensor(p_iterator, tP_layout.outer)
                        tOrP = thr_mma_pv.make_fragment_A(tP)
                        tOrP_slice = cute.make_tensor(
                            cute.recast_ptr(p_iterator, dtype=self.q_dtype),
                            tOrP.layout,
                        )
                        v_handle = load_k_releaser.current_handle()
                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                        tOtO_slice = tOtO_staged[None, None, None, 0]
                        tOrV_slice = tOrV[None, None, None, v_handle.index]
                        num_kphases = cute.size(tOrV_slice, mode=[2])
                        # Keep the configured boundary structural. A
                        # cutlass.range induction variable is a
                        # dynamic DSL value even when the loop is
                        # fully unrolled, so it cannot guard a
                        # const_expr barrier transition.
                        split_kphases = self.pv_stream_split_k // 32
                        for kphase_idx in cutlass.range(
                            split_kphases, unroll_full=True
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        stream_tail_kphase = split_kphases
                        if p_stage == 0:
                            qk_s0_handle = mma_s0_producer.acquire_and_advance()
                        else:
                            qk_s1_handle = mma_s1_producer.acquire_and_advance()
                        for kphase_idx in cutlass.range(
                            stream_tail_kphase,
                            num_kphases,
                            1,
                            unroll_full=True,
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        v_handle.release()
                        load_k_releaser.advance()
                        # Besides publishing O to correction, this tail
                        # tcgen05.commit orders every PV read of in-place
                        # P before the next same-thread QK reuses S/P.
                        o_handle.commit()

                    next_sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                        self.sparse_work_stages - 1
                    )
                    # The next row's step zero takes the stage this row's
                    # last step does not use: the parity flips after an odd
                    # step count. An odd step count also ends on group 0's own
                    # step, so a hoisted QK0's publish to group 0 waits for
                    # the PVend re-acquire of group 0's pipe below
                    # (qk0_issued == 2).
                    qk0_issued = Int32(0)
                    # Hoist the next row's QK0 only when its first KV stage has
                    # already landed (see the static walk below). One
                    # warp-wide probe of one barrier: the result is uniform.
                    qk0_kv_ready = Boolean(False)
                    if n_block_steps != Int32(0):
                        qk0_kv_ready = cute.arch.make_warp_uniform(
                            Int32(load_k_consumer.try_wait())
                        ) != Int32(0)
                    if qk0_kv_ready:
                        # That stage was last used by the step before this
                        # row's last one (or by the previous row's last
                        # step): its PV is issued and its group released it.
                        tStS_qk0 = tStS[
                            None,
                            None,
                            None,
                            cute.arch.make_warp_uniform(
                                s_flip ^ (n_block_steps & Int32(1))
                            ),
                        ]
                        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                        qk0_kv_handle = load_k_consumer.wait_and_advance(qk0_kv_ready)
                        if cute.arch.make_warp_uniform(
                            sSparseMaskedSteps[next_sparse_work_stage, Int32(0)]
                        ) != Int32(0):
                            tSrK_qk0 = tSrK[None, None, None, qk0_kv_handle.index]
                            cute.arch.fence_view_async_shared()
                            tiled_mma_qk_ldq.set(tcgen05.Field.ACCUMULATE, False)
                            for q_flat_phase in cutlass.range_constexpr(
                                q_phases_per_stage
                            ):
                                cute.gemm(
                                    tiled_mma_qk_ldq,
                                    tStS_qk0,
                                    tSrQ_smem[None, None, q_flat_phase, 0],
                                    tSrK_qk0[None, None, q_flat_phase],
                                    tStS_qk0,
                                )
                                tiled_mma_qk_ldq.set(tcgen05.Field.ACCUMULATE, True)
                            q_copy_pending = Int32(1)
                            if (n_block_steps & Int32(1)) == Int32(0):
                                qk_s0_handle.commit()
                            else:
                                qk0_issued = Int32(2)
                        if qk0_issued == Int32(0):
                            qk0_issued = Int32(1)
                    if n_block_steps != Int32(0):
                        # PVend: last step's stage; re-acquire keeps the
                        # "both handles held between tiles" invariant.
                        p_stage = (n_block_steps - Int32(1)) % 2
                        o_handle = mma_corr_producer.acquire_and_advance()
                        if p_stage == 0:
                            p_ready0_consumer.wait_and_advance()
                        else:
                            p_ready1_consumer.wait_and_advance()
                        if qk0_issued == Int32(2):
                            # Odd step count: group 0 owns this last step and
                            # the hoisted next-row QK0. Take its release of
                            # this step's stage and publish QK0 before this
                            # PV is issued, so the S0 commit covers QK0 only
                            # (not this PV's first half).
                            qk_s0_handle = mma_s0_producer.acquire_and_advance()
                            qk_s0_handle.commit()
                        pv_whether_acc = tiled_mma_pv.get(tcgen05.Field.ACCUMULATE)
                        tStS_slice = tStS[None, None, None, p_stage ^ s_flip]
                        p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
                        tP = cute.make_tensor(p_iterator, tP_layout.outer)
                        tOrP = thr_mma_pv.make_fragment_A(tP)
                        tOrP_slice = cute.make_tensor(
                            cute.recast_ptr(p_iterator, dtype=self.q_dtype),
                            tOrP.layout,
                        )
                        v_handle = load_k_releaser.current_handle()
                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                        tOtO_slice = tOtO_staged[None, None, None, 0]
                        tOrV_slice = tOrV[None, None, None, v_handle.index]
                        num_kphases = cute.size(tOrV_slice, mode=[2])
                        split_kphases = self.pv_stream_split_k // 32
                        for kphase_idx in cutlass.range(
                            split_kphases, unroll_full=True
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        stream_tail_kphase = split_kphases
                        if p_stage == 0:
                            if qk0_issued != Int32(2):
                                qk_s0_handle = mma_s0_producer.acquire_and_advance()
                        else:
                            qk_s1_handle = mma_s1_producer.acquire_and_advance()
                        for kphase_idx in cutlass.range(
                            stream_tail_kphase,
                            num_kphases,
                            1,
                            unroll_full=True,
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        # The row's last KV stage is not released here: the
                        # correction warps stage half of this row's O in it
                        # once PVend completes and hand it back to the loader
                        # after those stores have read it (merge_epilog_borrow).
                        load_k_releaser.advance()
                        # Same execution-order edge for PVend -> next
                        # persistent work tile's QK0 (when not issued early).
                        o_handle.commit()
                        if q_copy_pending != Int32(0):
                            # The hoisted QK0 read Q from SMEM: stage it into
                            # the TMEM image now (after every QK of this row
                            # and ahead of the next row's QK1), then return
                            # the SMEM slot once the copy and QK0 retire.
                            q_releaser = load_q_consumer.clone()
                            cute.copy(tiled_s2t_q, tQs_s2t, tQt_s2t)
                            q_releaser.release()
                            load_q_consumer.advance()
                            q_copy_pending = Int32(0)
                    else:
                        # The end record's stage: every earlier stage was
                        # released by its PV or its row's epilog, so it is
                        # the releaser's next.
                        end_handle = load_k_releaser.current_handle()
                        end_handle.release()
                        load_k_releaser.advance()
                    sparse_work_stage = next_sparse_work_stage
                    s_flip = cute.arch.make_warp_uniform(
                        s_flip ^ (n_block_steps & Int32(1))
                    )
            else:
                while flat_tile_idx < valid_q_tiles:
                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                    if qk0_issued == Int32(0):
                        # QK0 into stage 0 (held h0 proves the stage is free
                        # and group 0's previous P was consumed in order).
                        tStS_qk0 = tStS[None, None, None, 0]
                        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                        qk0_kv_handle = load_k_consumer.wait_and_advance()
                        # The combined first-stage readiness credit unlocks both the
                        # full Q tile and all eight K32 QK phases. Stage Q into its
                        # disjoint TMEM image, then immediately return the SMEM slot
                        # so the loader can fetch the following tile during this
                        # tile's complete attention train. Every QK of the previous
                        # tile was issued earlier, so the in-order tensor pipe reads
                        # the old Q image before this copy replaces it.
                        q_releaser = load_q_consumer.clone()
                        cute.copy(tiled_s2t_q, tQs_s2t, tQt_s2t)
                        q_releaser.release()
                        load_q_consumer.advance()
                        tSrK_qk0 = tSrK[None, None, None, qk0_kv_handle.index]
                        cute.arch.fence_view_async_shared()
                        for q_flat_phase in cutlass.range_constexpr(q_phases_per_stage):
                            cute.gemm(
                                tiled_mma_qk,
                                tStS_qk0,
                                tSrQ[None, None, q_flat_phase, 0],
                                tSrK_qk0[None, None, q_flat_phase],
                                tStS_qk0,
                            )
                            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                        qk_s0_handle.commit()
                    n_block_steps = sSparseMaskedSteps[sparse_work_stage, Int32(0)]

                    for _step in cutlass.range(1, n_block_steps, 1, unroll=1):
                        # QK(i) into stage (i & 1) via that pipe's held
                        # handle (acquired at step i-1, or pre-loop).
                        stage_par = _step % 2
                        tStS_slice = tStS[None, None, None, stage_par]
                        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                        full_kv_handle = load_k_consumer.wait_and_advance()
                        tSrK_trans_slice = tSrK[None, None, None, full_kv_handle.index]
                        # 8 flat K32 phases cover the 256-wide stage.
                        for kphase_idx in cutlass.range_constexpr(8):
                            qk_q_operand = tSrQ[
                                None,
                                None,
                                kphase_idx % q_phases_per_stage,
                                kphase_idx // q_phases_per_stage,
                            ]
                            cute.gemm(
                                tiled_mma_qk,
                                tStS_slice,
                                qk_q_operand,
                                tSrK_trans_slice[None, None, kphase_idx],
                                tStS_slice,
                            )
                            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                        if stage_par == 0:
                            qk_s0_handle.commit()
                        else:
                            qk_s1_handle.commit()

                        # PV(i-1): re-acquire stage (i-1 & 1)'s pipe - the
                        # owning group's release doubles as "P written".
                        p_stage = (_step - 1) % 2
                        o_handle = mma_corr_producer.acquire_and_advance()
                        if p_stage == 0:
                            p_ready0_consumer.wait_and_advance()
                        else:
                            p_ready1_consumer.wait_and_advance()
                        pv_whether_acc = tiled_mma_pv.get(tcgen05.Field.ACCUMULATE)
                        tStS_slice = tStS[None, None, None, p_stage]
                        p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
                        tP = cute.make_tensor(p_iterator, tP_layout.outer)
                        tOrP = thr_mma_pv.make_fragment_A(tP)
                        tOrP_slice = cute.make_tensor(
                            cute.recast_ptr(p_iterator, dtype=self.q_dtype),
                            tOrP.layout,
                        )
                        v_handle = load_k_releaser.current_handle()
                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                        tOtO_slice = tOtO_staged[None, None, None, 0]
                        tOrV_slice = tOrV[None, None, None, v_handle.index]
                        num_kphases = cute.size(tOrV_slice, mode=[2])
                        # Keep the configured boundary structural. A
                        # cutlass.range induction variable is a
                        # dynamic DSL value even when the loop is
                        # fully unrolled, so it cannot guard a
                        # const_expr barrier transition.
                        split_kphases = self.pv_stream_split_k // 32
                        for kphase_idx in cutlass.range(
                            split_kphases, unroll_full=True
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        stream_tail_kphase = split_kphases
                        if p_stage == 0:
                            qk_s0_handle = mma_s0_producer.acquire_and_advance()
                        else:
                            qk_s1_handle = mma_s1_producer.acquire_and_advance()
                        for kphase_idx in cutlass.range(
                            stream_tail_kphase,
                            num_kphases,
                            1,
                            unroll_full=True,
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        v_handle.release()
                        load_k_releaser.advance()
                        # Besides publishing O to correction, this tail
                        # tcgen05.commit orders every PV read of in-place
                        # P before the next same-thread QK reuses S/P.
                        o_handle.commit()

                    next_tile_idx = flat_tile_idx + flat_tile_stride
                    next_sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                        self.sparse_work_stages - 1
                    )
                    qk0_issued = Int32(0)
                    if next_tile_idx < valid_q_tiles:
                        # Only hoist QK0 when the next tile's first KV/Q stage has
                        # already landed: waiting for it here would hold back this
                        # tile's final PV (and its epilogue) behind a late gather.
                        # Either order produces identical S/O values.
                        qk0_kv_ready = Boolean(False)
                        if (n_block_steps & Int32(1)) == Int32(0):
                            qk0_kv_ready = load_k_consumer.try_wait()
                        if qk0_kv_ready:
                            # QK0 into stage 0 (held h0 proves the stage is free
                            # and group 0's previous P was consumed in order).
                            tStS_qk0 = tStS[None, None, None, 0]
                            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                            qk0_kv_handle = load_k_consumer.wait_and_advance(
                                qk0_kv_ready
                            )
                            # The combined first-stage readiness credit unlocks both the
                            # full Q tile and all eight K32 QK phases. Stage Q into its
                            # disjoint TMEM image, then immediately return the SMEM slot
                            # so the loader can fetch the following tile during this
                            # tile's complete attention train. Every QK of the previous
                            # tile was issued earlier, so the in-order tensor pipe reads
                            # the old Q image before this copy replaces it.
                            q_releaser = load_q_consumer.clone()
                            cute.copy(tiled_s2t_q, tQs_s2t, tQt_s2t)
                            q_releaser.release()
                            load_q_consumer.advance()
                            tSrK_qk0 = tSrK[None, None, None, qk0_kv_handle.index]
                            cute.arch.fence_view_async_shared()
                            for q_flat_phase in cutlass.range_constexpr(
                                q_phases_per_stage
                            ):
                                cute.gemm(
                                    tiled_mma_qk,
                                    tStS_qk0,
                                    tSrQ[None, None, q_flat_phase, 0],
                                    tSrK_qk0[None, None, q_flat_phase],
                                    tStS_qk0,
                                )
                                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                            qk_s0_handle.commit()
                            qk0_issued = Int32(1)

                    # PVend: last step's stage; re-acquire keeps the
                    # "both handles held between tiles" invariant.
                    p_stage = (n_block_steps - Int32(1)) % 2
                    o_handle = mma_corr_producer.acquire_and_advance()
                    if p_stage == 0:
                        p_ready0_consumer.wait_and_advance()
                    else:
                        p_ready1_consumer.wait_and_advance()
                    pv_whether_acc = tiled_mma_pv.get(tcgen05.Field.ACCUMULATE)
                    tStS_slice = tStS[None, None, None, p_stage]
                    p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
                    tP = cute.make_tensor(p_iterator, tP_layout.outer)
                    tOrP = thr_mma_pv.make_fragment_A(tP)
                    tOrP_slice = cute.make_tensor(
                        cute.recast_ptr(p_iterator, dtype=self.q_dtype),
                        tOrP.layout,
                    )
                    v_handle = load_k_releaser.current_handle()
                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                    tOtO_slice = tOtO_staged[None, None, None, 0]
                    tOrV_slice = tOrV[None, None, None, v_handle.index]
                    num_kphases = cute.size(tOrV_slice, mode=[2])
                    split_kphases = self.pv_stream_split_k // 32
                    for kphase_idx in cutlass.range(split_kphases, unroll_full=True):
                        kphase_coord = (None, None, kphase_idx)
                        cute.gemm(
                            tiled_mma_pv,
                            tOtO_slice,
                            tOrP_slice[kphase_coord],
                            tOrV_slice[kphase_coord],
                            tOtO_slice,
                        )
                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                    stream_tail_kphase = split_kphases
                    if p_stage == 0:
                        qk_s0_handle = mma_s0_producer.acquire_and_advance()
                    else:
                        qk_s1_handle = mma_s1_producer.acquire_and_advance()
                    for kphase_idx in cutlass.range(
                        stream_tail_kphase,
                        num_kphases,
                        1,
                        unroll_full=True,
                    ):
                        kphase_coord = (None, None, kphase_idx)
                        cute.gemm(
                            tiled_mma_pv,
                            tOtO_slice,
                            tOrP_slice[kphase_coord],
                            tOrV_slice[kphase_coord],
                            tOtO_slice,
                        )
                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                    v_handle.release()
                    load_k_releaser.advance()
                    # Same execution-order edge for PVend -> next
                    # persistent work tile's QK0 (when not issued early).
                    o_handle.commit()
                    flat_tile_idx = next_tile_idx
                    sparse_work_stage = next_sparse_work_stage
            # End of persistent scheduler loop
            # Publish the two held stages so each softmax group can drain
            # one trailing wait before its pipeline tail.
            qk_s0_handle.commit()
            qk_s1_handle.commit()
            mma_s0_producer.tail()
            mma_s1_producer.tail()
            mma_corr_producer.tail()
            tmem.relinquish_alloc_permit()
            self.tmem_alloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        if (
            warp_idx >= self.softmax_warp_ids[0]
            and warp_idx <= self.softmax_warp_ids[-1]
        ):
            # increase register after decreasing
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            self.tmem_alloc_barrier.arrive_and_wait()
            softmax_sched_args = (
                (walk_tile, walk_stride),
                valid_q_tiles,
                tmem,
                thr_mma_qk,
            )
            # Two flat ifs (no else) - group wg owns S stage wg. The
            # rebase margin is expressed in raw-score units.
            margin_score = Float32(self.rebase_log2_margin) / scale_softmax_log2
            softmax_value_args = (scale_softmax_log2, margin_score)
            softmax_tensor_args = (
                tStS,
                sSparseMaskMeta,
                sSparseMaskedSteps,
                sMaxRelay,
                sFinalStats,
                sCorrDelta,
                sK_storage,
            )
            # Both groups run ONE instantiation of the role and of its
            # unrolled softmax step: the group index is a runtime value that
            # selects the S stage, the shared-memory slots and the group's
            # barrier pairs by address.
            self.softmax_role(
                softmax_value_args,
                softmax_tensor_args,
                (
                    (mma_s0_pipe, mma_s1_pipe),
                    (s_corr_pipe, s_corr1_pipe),
                    (relay01_pipe, relay10_pipe),
                    sum_producer,
                    (p_ready0_pipe, p_ready1_pipe),
                ),
                softmax_sched_args,
            )
        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction
        # ///////////////////////////////////////////////////////////////////////////////
        if (
            warp_idx >= self.correction_warp_ids[0]
            and warp_idx <= self.correction_warp_ids[-1]
        ):
            cute.arch.setmaxregister_increase(self.num_regs_correction)
            self.tmem_alloc_barrier.arrive_and_wait()
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            flat_tile_idx = walk_tile
            flat_tile_stride = walk_stride
            sparse_work_stage = Int32(0)

            if cutlass.const_expr(self.use_clc):
                live = Int32(1)
                # KV stage of the current row's step zero (the loader fills
                # stages in step order, each row starting where the previous
                # one ended) and the parity of the borrow barrier.
                kv_stage_index = Int32(0)
                borrow_phase = Int32(0)
                kv_stage_bytes: cutlass.Constexpr[int] = (
                    self.kv_smem_alloc_bytes // self.kv_stage
                )
                while live != Int32(0):
                    # This acquire is the visibility edge from pager -> load ->
                    # MMA -> softmax. Consume the pager record only afterwards;
                    # a zero step count (behind group 0's end-of-schedule stats
                    # flush) ends this CTA's rows.
                    first_stats_handle = s_corr_consumer.wait_and_advance()
                    cute.arch.fence_view_async_shared()
                    n_block_steps = cute.arch.make_warp_uniform(
                        sSparseMaskedSteps[sparse_work_stage, Int32(0)]
                    )
                    global_q = cute.arch.make_warp_uniform(
                        sSparseMaskedSteps[sparse_work_stage, Int32(1)]
                    )
                    row_store = Int32(1)
                    if cutlass.const_expr(not self.paged_kv):
                        row_store = cute.arch.make_warp_uniform(
                            sSparseMaskedSteps[sparse_work_stage, Int32(3)]
                        )
                    head_kv_coord = Int32(0)
                    first_stats_handle.release()
                    if n_block_steps == Int32(0):
                        live = Int32(0)
                    else:
                        # (bM, bN, loopM, loopN, loopL)
                        cO_qdl = cute.flat_divide(
                            cute.make_identity_tensor(mO_qdl.shape),
                            cute.select(self.block_tiler_pv, mode=[0, 1]),
                        )

                        cO_staged = cO_qdl[
                            None,
                            None,
                            Int32(0),
                            None,
                            ((global_q, head_kv_coord), Int32(0)),
                        ]
                        # Steps alternate between two independent stats pipes.
                        # Consume them in odd/even pairs so the stage is a compile-
                        # time property at each call site instead of a per-step
                        # remainder plus dynamic branch.  The even member is absent
                        # only for the final pair when the step count is even.
                        correction_pairs = n_block_steps // Int32(2)
                        for pair in cutlass.range(0, correction_pairs, 1, unroll=1):
                            mma_corr_consumer, s_corr1_consumer = self.correction_step(
                                1,
                                (s_corr1_consumer, sCorrDelta),
                                (
                                    mma_corr_consumer,
                                    tOtO_staged,
                                    cO_staged,
                                ),
                                scale_softmax_log2,
                            )
                            even_step = pair * Int32(2) + Int32(2)
                            if even_step < n_block_steps:
                                mma_corr_consumer, s_corr_consumer = (
                                    self.correction_step(
                                        0,
                                        (s_corr_consumer, sCorrDelta),
                                        (
                                            mma_corr_consumer,
                                            tOtO_staged,
                                            cO_staged,
                                        ),
                                        scale_softmax_log2,
                                    )
                                )
                        # The row's last KV stage: PVend leaves it to this
                        # epilog, which stages half of O there.
                        last_kv_stage = (
                            kv_stage_index + n_block_steps - Int32(1)
                        ) % Int32(self.kv_stage)
                        kv_stage_index = (kv_stage_index + n_block_steps) % Int32(
                            self.kv_stage
                        )
                        sB_base = cute.make_ptr(
                            cutlass.Uint8,
                            sK_storage.toint() + last_kv_stage * Int32(kv_stage_bytes),
                            mem_space=sK_storage.memspace,
                            assumed_align=128,
                        )
                        sB = cute.make_tensor(
                            cute.recast_ptr(sB_base, sO_layout.inner, dtype=self.o_dtype),
                            sO_layout.outer,
                        )
                        # Shared-O final merge: normalize once, emit LSE.
                        mma_corr_consumer, sum_consumer = self.merge_epilog_borrow(
                            (scale_output, scale_softmax, scale_softmax_log2),
                            (sum_consumer, sFinalStats),
                            (
                                mma_corr_consumer,
                                sO,
                                tma_atom_O,
                                mO_tma_qdl,
                                tOtO_staged,
                                tiled_mma_pv,
                                mOScale,
                            ),
                            (mLSE, global_q, head_kv_coord, warp_idx),
                            (
                                sB,
                                load_k_pipeline.sync_object_empty.get_barrier(
                                    last_kv_stage
                                ),
                                borrow_mbar,
                                borrow_phase,
                                row_store,
                            ),
                        )
                        borrow_phase = borrow_phase ^ Int32(1)
                        sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                            self.sparse_work_stages - 1
                        )
                # Group 0's flush was the end record; drain group 1's.
                tail_stats1 = s_corr1_consumer.wait_and_advance()
                tail_stats1.release()
            else:
                while flat_tile_idx < valid_q_tiles:
                    # This acquire is the visibility edge from pager -> load ->
                    # MMA -> softmax. Consume the pager record only afterwards.
                    first_stats_handle = s_corr_consumer.wait_and_advance()
                    cute.arch.fence_view_async_shared()
                    n_block_steps = sSparseMaskedSteps[sparse_work_stage, Int32(0)]
                    global_q = sSparseMaskedSteps[sparse_work_stage, Int32(1)]
                    head_kv_coord = Int32(0)
                    first_stats_handle.release()

                    # (bM, bN, loopM, loopN, loopL)
                    cO_qdl = cute.flat_divide(
                        cute.make_identity_tensor(mO_qdl.shape),
                        cute.select(self.block_tiler_pv, mode=[0, 1]),
                    )

                    cO_staged = cO_qdl[
                        None,
                        None,
                        Int32(0),
                        None,
                        ((global_q, head_kv_coord), Int32(0)),
                    ]
                    # Steps alternate between two independent stats pipes.
                    # Consume them in odd/even pairs so the stage is a compile-
                    # time property at each call site instead of a per-step
                    # remainder plus dynamic branch.  The even member is absent
                    # only for the final pair when the step count is even.
                    correction_pairs = n_block_steps // Int32(2)
                    for pair in cutlass.range(0, correction_pairs, 1, unroll=1):
                        mma_corr_consumer, s_corr1_consumer = self.correction_step(
                            1,
                            (s_corr1_consumer, sCorrDelta),
                            (
                                mma_corr_consumer,
                                tOtO_staged,
                                cO_staged,
                            ),
                            scale_softmax_log2,
                        )
                        even_step = pair * Int32(2) + Int32(2)
                        if even_step < n_block_steps:
                            mma_corr_consumer, s_corr_consumer = self.correction_step(
                                0,
                                (s_corr_consumer, sCorrDelta),
                                (
                                    mma_corr_consumer,
                                    tOtO_staged,
                                    cO_staged,
                                ),
                                scale_softmax_log2,
                            )
                    # Shared-O final merge: normalize once, emit LSE.
                    mma_corr_consumer, sum_consumer = self.merge_epilog(
                        (scale_output, scale_softmax, scale_softmax_log2),
                        (sum_consumer, sFinalStats),
                        (
                            mma_corr_consumer,
                            sO,
                            tma_atom_O,
                            mO_tma_qdl,
                            tOtO_staged,
                            tiled_mma_pv,
                        ),
                        (mLSE, global_q, head_kv_coord, warp_idx),
                    )
                    flat_tile_idx += flat_tile_stride
                    sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                        self.sparse_work_stages - 1
                    )
                # Drain each softmax group's end-of-schedule stats flush
                # (their pre-acquired ring slots, committed at role tail).
                tail_stats0 = s_corr_consumer.wait_and_advance()
                tail_stats0.release()
                tail_stats1 = s_corr1_consumer.wait_and_advance()
                tail_stats1.release()
            # The last unit's O drain retired every TMEM load of this role
            # (merge_epilog waits on them before releasing O), so the TMEM
            # dealloc barrier is joined first and the free overlaps the store
            # drain below.
            # NOTE: tmem.free() is delayed until all warp roles finish using TMEM.
            self.tmem_alloc_barrier.arrive()
            # Drain the last unit's deferred TMA O stores: the CTA must
            # not exit while a bulk store still reads sO. Only the SMEM reads
            # must finish here: grid completion makes the global writes
            # visible to the next kernel's griddepcontrol_wait.
            # Every correction warp drains the stores it issued.
            cute.arch.cp_async_bulk_wait_group(0, read=True)

        return

    @cute.jit
    def _clc_claim(self, clc_mbar, clc_response, clc_phase: Int32):
        # One lane arms the barrier for the response and asks the launch
        # controller for a CTA of this grid that has not started; the whole
        # warp waits and decodes the response.
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(clc_mbar, self.clc_response_bytes)
            cute.arch.issue_clc_query(clc_mbar, clc_response, multicast=False)
        cute.arch.mbarrier_wait(clc_mbar, clc_phase)
        claimed_cta, _, _, claimed = cute.arch.clc_response(clc_response)
        claimed_cta = cute.arch.make_warp_uniform(claimed_cta)
        claimed = cute.arch.make_warp_uniform(claimed)
        # The next claim rewrites the response through the async proxy.
        cute.arch.fence_proxy("async.shared", space="cta")
        return claimed, claimed_cta, clc_phase ^ Int32(1)

    @cute.jit
    def _pager_first_row_loads_flat(
        self,
        warp_idx: Int32,
        total_q: Int32,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
    ) -> Tuple:
        # Flat counterpart of _pager_first_row_loads: the CTA's own row's TopK
        # and length loads issue at entry, under the CTA setup. Its request is
        # resolved from cu_seqlens in the pager loop.
        rKvBlockCopy = self._make_topk_row_fragment(mQ2KIndices)
        topk_len = Int32(0)
        if warp_idx == self.page_warp_id:
            cute.arch.griddepcontrol_wait()
            global_q = total_q - Int32(1) - Int32(cute.arch.block_idx()[0])
            self._load_topk_row_into(mQ2KIndices, Int32(0), global_q, rKvBlockCopy)
            topk_len = mTopkLength[Int32(0), global_q]
        return (rKvBlockCopy, topk_len)

    @cute.jit
    def _flat_row_request(
        self, mCuSeqlensQ: cute.Tensor, row: Int32, hint: Int32
    ) -> Int32:
        """Largest request j <= hint with cu_seqlens_q[j] <= row, -1 if none.

        A pager's rows only move backwards, so its next row belongs to the
        request of the previous one or an earlier one: the warp scans 32-entry
        windows of cu_seqlens_q downwards from that request (one window, from
        L1, almost always)."""
        lane_idx = cute.arch.lane_idx()
        found = Int32(-1)
        hi = hint
        while hi >= Int32(0):
            base = cutlass.max(hi - Int32(self.threads_per_warp - 1), Int32(0))
            j = base + lane_idx
            ok = (j <= hi) & (mCuSeqlensQ[cutlass.min(j, hi)] <= row)
            # The ballot is returned as Int32 and bfind on a signed value is
            # bfind.s32, which yields -1 once lane 31 is set: scan it unsigned.
            mask = Uint32(cute.arch.vote_ballot_sync(ok))
            if mask != Uint32(0):
                found = base + Int32(cute.arch.bfind(mask))
                hi = Int32(-1)
            else:
                hi = base - Int32(1)
        return cute.arch.make_warp_uniform(found)

    @cute.jit
    def pager_clc_loop(
        self,
        row_args: Tuple,
        total_q: Int32,
        smem_args: Tuple,
        topk_prefetch_producer,
        clc_args: Tuple,
        first_row_args: Tuple,
        placement_mode: Int32,
    ):
        # Dynamic row stream: the CTA's own rank first, then ranks of CTAs that
        # have not launched, claimed one at a time once a prefetch slot is
        # free. Each row's work record carries its global Q row; a zero step
        # count ends the stream for every role. A row's TopK and metadata
        # loads issue as soon as its rank is known: the first row's at kernel
        # entry (_pager_first_row_loads / _pager_first_row_loads_flat), every
        # other row's right after its claim.
        # Paged rows take their request, causal extent and page translation
        # from the plan's per-row metadata. Flat rows resolve their request,
        # causal extent and KV start from cu_seqlens; a flat row outside every
        # request (a Q buffer longer than the sequences) runs as an empty row
        # whose O/LSE the epilog does not write.
        if cutlass.const_expr(self.paged_kv):
            (
                mQ2KIndices,
                mTopkLength,
                mRowRequest,
                mRowLocalValid,
                mRowVisibleBlocks,
                mPageTable,
            ) = row_args
            (
                rKvBlockCopy,
                topk_len,
                batch_coord,
                local_valid_tokens,
                visible_blocks,
                head_page,
                row_req_window,
            ) = first_row_args
        else:
            mQ2KIndices, mTopkLength, mCuSeqlensQ, mCuSeqlensK = row_args
            rKvBlockCopy, topk_len = first_row_args
        (
            sSparseKvMeta,
            sSparseMaskMeta,
            sSparseMaskedSteps,
            sTopkPrefetchMeta,
        ) = smem_args
        clc_mbar, clc_response, claim_mbar, claimed_mbar, sClaimedRow = clc_args
        lane_idx = cute.arch.lane_idx()
        head_kv_coord = Int32(0)
        global_q = total_q - Int32(1) - Int32(cute.arch.block_idx()[0])
        # Reverse placement assigns exactly one row to each CTA when the
        # grid is no larger than the SM count. Processing each CTA's own row
        # covers the grid without a launch-control work-stealing round trip.
        claim_rows = Int32(0)
        if placement_mode != Int32(_ReverseRowScheduler.MODE_REVERSE):
            claim_rows = Int32(1)
        clc_phase = Int32(0)
        claim_phase = Int32(0)
        claim_count = Int32(0)
        sparse_work_stage = Int32(0)
        if cutlass.const_expr(not self.paged_kv):
            # The request of the previous flat row: the scan start of the next.
            request = Int32(mCuSeqlensQ.shape[0]) - Int32(2)
        has_row = Int32(1)
        topk_handle = topk_prefetch_producer.acquire_and_advance()
        while has_row != Int32(0):
            if cutlass.const_expr(self.paged_kv):
                # Capacity clamp of the row's TopK length (idempotent for
                # claimed rows, whose loads already clamp).
                topk_len = cutlass.min(topk_len, Int32(self.topk_capacity))
                logical_limit = cutlass.min(
                    visible_blocks,
                    Int32(mPageTable.shape[1]) * Int32(self.blocks_per_page),
                )
                # Rows of a request hold consecutive positions, so the tokens
                # behind this row in its local block were written iff the
                # request has the row that far ahead; otherwise they lie past
                # its KV length and softmax clears them. The tail row's
                # request is loaded with the page-table entries
                # (_build_sparse_kv_meta).
                tail_row = (
                    global_q + Int32(self.sparse_block_size) - local_valid_tokens
                )
                n_block_steps = self._get_n_block_steps(topk_len)
                tail_request = self._build_sparse_kv_meta(
                    sSparseKvMeta[topk_handle.index, None],
                    sSparseMaskMeta[sparse_work_stage, None],
                    rKvBlockCopy,
                    topk_len,
                    global_q,
                    Int32(0),
                    Int32(0),
                    n_block_steps,
                    local_valid_tokens,
                    logical_limit,
                    mPageTable,
                    batch_coord,
                    mRowRequest,
                    cutlass.min(tail_row, total_q - Int32(1)),
                    head_page,
                    row_req_window,
                )
                tail_unwritten = (tail_row >= total_q) | (tail_request != batch_coord)
                clear_tail = (
                    Int32(1)
                    if tail_unwritten
                    & (local_valid_tokens < Int32(self.sparse_block_size))
                    else Int32(0)
                )
            else:
                request = self._flat_row_request(mCuSeqlensQ, global_q, request)
                req = cutlass.max(request, Int32(0))
                q_start = mCuSeqlensQ[req]
                q_end = mCuSeqlensQ[req + Int32(1)]
                k_start = mCuSeqlensK[req]
                k_end = mCuSeqlensK[req + Int32(1)]
                row_live = (
                    Int32(1)
                    if (request >= Int32(0)) & (global_q < q_end)
                    else Int32(0)
                )
                topk_len = (
                    cutlass.min(topk_len, Int32(self.topk_capacity))
                    if row_live != Int32(0)
                    else Int32(0)
                )
                n_block_steps = self._get_n_block_steps(topk_len)
                self._build_sparse_kv_meta(
                    sSparseKvMeta[topk_handle.index, None],
                    sSparseMaskMeta[sparse_work_stage, None],
                    rKvBlockCopy,
                    topk_len,
                    global_q - q_start,
                    q_end - q_start,
                    k_end - k_start,
                    n_block_steps,
                    Int32(self.sparse_block_size),
                    Int32(0),
                    None,
                    req,
                )
            # Work record: step count, global Q row, then the paged
            # frontier-tail flag, or the flat request's KV start and whether
            # the row's O/LSE are written.
            if lane_idx == Int32(0):
                sTopkPrefetchMeta[topk_handle.index, Int32(0)] = n_block_steps
                sSparseMaskedSteps[sparse_work_stage, Int32(0)] = n_block_steps
                sSparseMaskedSteps[sparse_work_stage, Int32(1)] = global_q
                if cutlass.const_expr(self.paged_kv):
                    sSparseMaskedSteps[sparse_work_stage, Int32(2)] = clear_tail
                else:
                    sSparseMaskedSteps[sparse_work_stage, Int32(2)] = (
                        k_start if row_live != Int32(0) else Int32(0)
                    )
                    sSparseMaskedSteps[sparse_work_stage, Int32(3)] = row_live
            cute.arch.fence_view_async_shared()
            topk_handle.commit()
            sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                self.sparse_work_stages - 1
            )
            # The next row is claimed only once a prefetch slot is free and
            # the loader is near the end of the row just published, so a busy
            # CTA does not park rows that an idle one could run.
            topk_handle = topk_prefetch_producer.acquire_and_advance()
            claimed = Int32(0)
            claimed_cta = Int32(0)
            if claim_rows != Int32(0):
                cute.arch.mbarrier_wait(claim_mbar, claim_phase)
                claim_phase = claim_phase ^ Int32(1)
                claimed, claimed_cta, clc_phase = self._clc_claim(
                    clc_mbar, clc_response, clc_phase
                )
            # Hand the claimed row to the loader first: its Q load then runs
            # under this row's TopK, metadata and page-table round trips.
            if lane_idx == Int32(0):
                sClaimedRow[claim_count & Int32(1)] = (
                    total_q - Int32(1) - claimed_cta
                    if claimed != Int32(0)
                    else Int32(-1)
                )
                cute.arch.mbarrier_arrive(claimed_mbar)
            claim_count = claim_count + Int32(1)
            if claimed != Int32(0):
                global_q = total_q - Int32(1) - claimed_cta
                self._load_topk_row_into(
                    mQ2KIndices, head_kv_coord, global_q, rKvBlockCopy
                )
                topk_len = self._get_topk_len(mTopkLength, head_kv_coord, global_q)
                if cutlass.const_expr(self.paged_kv):
                    batch_coord = mRowRequest[global_q]
                    local_valid_tokens = mRowLocalValid[global_q]
                    visible_blocks = mRowVisibleBlocks[global_q]
                    row_req_window = mRowRequest[
                        cutlass.min(global_q + lane_idx, total_q - Int32(1))
                    ]
            else:
                has_row = Int32(0)
        # End of this CTA's rows: the held slot carries a zero step count.
        if lane_idx == Int32(0):
            sTopkPrefetchMeta[topk_handle.index, Int32(0)] = Int32(0)
            sSparseMaskedSteps[sparse_work_stage, Int32(0)] = Int32(0)
        cute.arch.fence_view_async_shared()
        topk_handle.commit()
        topk_prefetch_producer.tail()

    @cute.jit
    def load_loop_clc(
        self,
        warp_idx: Int32,
        total_q: Int32,
        thr_mma_qk,
        tma_atom_Q,
        tma_atom_K_sparse,
        mQ_qdl,
        mKSparse_kdl,
        sQ,
        sK_sparse_load,
        sSparseKvMeta,
        sSparseMaskedSteps,
        sTopkPrefetchMeta,
        topk_prefetch_consumer,
        load_q_producer,
        load_q_pipeline,
        load_k_pipeline,
        block_in_cluster_coord_vmnk,
        cluster_layout_vmnk,
        claim_mbar,
        claimed_mbar,
        sClaimedRow,
    ):
        # The dynamic row stream of the paged plan: rows come from the pager's
        # records (global Q row in the work ring) and a zero step count ends
        # the stream. The first row is the CTA's own, so its Q load is issued
        # ahead of the pager's first record as in the static walk.
        cute.arch.setmaxregister_decrease(self.num_regs_other)
        load_warp_rank = warp_idx - Int32(self.load_warp_ids[0])
        load_k_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.kv_stage,
        )
        q_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        gQ_qdl = cute.flat_divide(mQ_qdl, cute.select(self.q_load_tiler, mode=[0, 2]))
        tSgQ_qdl = thr_mma_qk.partition_A(gQ_qdl)
        tQsQ, tQgQ_qdl = cute.nvgpu.cpasync.tma_partition(
            tma_atom_Q,
            block_in_cluster_coord_vmnk[2],
            q_cta_layout,
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(tSgQ_qdl, 0, 3),
        )
        kv_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        # Paged physical block IDs address the cache view itself, so one
        # partition serves every row; flat rows re-base it on their request's
        # KV start (work record entry 2) below.
        gather_block_token_tile = cute.make_layout(
            (
                self.half_block_tokens,
                self.sparse_block_size // self.half_block_tokens,
            ),
            stride=(1, self.half_block_tokens),
        )
        gK = cute.flat_divide(
            mKSparse_kdl,
            (
                self.k_tile,
                gather_block_token_tile,
                self.kv_chunks_per_stage,
            ),
        )
        tKsK, tKgK = cute.nvgpu.cpasync.tma_partition(
            tma_atom_K_sparse,
            block_in_cluster_coord_vmnk[1],
            kv_cta_layout,
            cute.group_modes(sK_sparse_load, 0, 3),
            cute.group_modes(gK, 0, 3),
        )
        head_kv_coord = Int32(0)
        sparse_work_stage = Int32(0)
        global_q = total_q - Int32(1) - Int32(cute.arch.block_idx()[0])
        first_row = Int32(1)
        claimed_phase = Int32(0)
        claimed_count = Int32(0)
        n_block_steps = Int32(1)
        while n_block_steps != Int32(0):
            full_kv_stage, full_kv_barrier, load_k_producer_state = (
                self._reserve_q_kv_issue_stage(
                    load_k_pipeline,
                    load_k_producer_state,
                )
            )
            if warp_idx == self.load_warp_id:
                if first_row == Int32(0):
                    # Every later row's Q starts as soon as the pager has
                    # claimed it (one arrival per claim, -1 when none is left),
                    # ahead of its KV metadata.
                    cute.arch.mbarrier_wait(claimed_mbar, claimed_phase)
                    claimed_phase = claimed_phase ^ Int32(1)
                    global_q = cute.arch.make_warp_uniform(
                        sClaimedRow[claimed_count & Int32(1)]
                    )
                    claimed_count = claimed_count + Int32(1)
                if global_q >= Int32(0):
                    tQgQ = tQgQ_qdl[
                        None,
                        Int32(0),
                        None,
                        ((global_q, head_kv_coord), Int32(0)),
                    ]
                    k128_q_handle = load_q_producer.acquire_and_advance()
                    if first_row != Int32(0):
                        # The CTA's own row: Q completes on the Q pipe's own
                        # full barrier, so the MMA warp stages it into TMEM
                        # as soon as it lands instead of behind the first KV
                        # stage. Later rows count Q on their first KV stage.
                        q_full_barrier = load_q_pipeline.sync_object_full.get_barrier(
                            k128_q_handle.index
                        )
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                q_full_barrier, self.tma_copy_q_bytes
                            )
                        cute.copy(
                            tma_atom_Q,
                            tQgQ[None, 0],
                            tQsQ[None, k128_q_handle.index],
                            tma_bar_ptr=q_full_barrier,
                            cache_policy=Int64(_L2_EVICT_FIRST),
                        )
                    else:
                        cute.copy(
                            tma_atom_Q,
                            tQgQ[None, 0],
                            tQsQ[None, k128_q_handle.index],
                            tma_bar_ptr=full_kv_barrier,
                            cache_policy=Int64(_L2_EVICT_FIRST),
                        )
            topk_handle = topk_prefetch_consumer.wait_and_advance()
            cute.arch.fence_view_async_shared()
            sTopkPrefetchStage = sTopkPrefetchMeta[topk_handle.index, None]
            # A zero step count ends the rows: the reserved stage then
            # completes without bytes and the MMA warp reads the end record
            # behind it.
            n_block_steps = cute.arch.make_warp_uniform(sTopkPrefetchStage[Int32(0)])
            if cutlass.const_expr(not self.paged_kv):
                kv_start = cute.arch.make_warp_uniform(
                    sSparseMaskedSteps[sparse_work_stage, Int32(2)]
                )
                gK_row = cute.flat_divide(
                    cute.domain_offset((Int32(0), kv_start, Int32(0)), mKSparse_kdl),
                    (
                        self.k_tile,
                        gather_block_token_tile,
                        self.kv_chunks_per_stage,
                    ),
                )
                tKsK_row, tKgK_row = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_K_sparse,
                    block_in_cluster_coord_vmnk[1],
                    kv_cta_layout,
                    cute.group_modes(sK_sparse_load, 0, 3),
                    cute.group_modes(gK_row, 0, 3),
                )
            else:
                tKsK_row, tKgK_row = tKsK, tKgK
            # Arm the first stage for the Q and KV bytes after the acquire of
            # the pager's record, which releases the record to every role
            # that waits on the stage.
            stage_bytes = (
                Int32(self.tma_copy_k_bytes + self.tma_copy_q_bytes)
                if n_block_steps != Int32(0)
                else Int32(0)
            )
            if first_row != Int32(0):
                # The first row's Q completes on the Q pipe (see above).
                stage_bytes = Int32(self.tma_copy_k_bytes)
            if load_warp_rank == Int32(0):
                load_k_pipeline.sync_object_full.arrive_and_expect_tx(
                    full_kv_stage,
                    stage_bytes,
                )
            sKvMetaTile = sSparseKvMeta[topk_handle.index, None]
            # The pager claims the next row once this row has at most the
            # claim lead of stages left to issue (one arrival per row).
            claim_step = cutlass.max(
                n_block_steps - Int32(self.clc_claim_lead_stages), Int32(0)
            )
            if n_block_steps != Int32(0):
                self._load_sparse_k_stage_blocks(
                    tma_atom_K_sparse,
                    tKgK_row,
                    tKsK_row,
                    sKvMetaTile,
                    Int32(0),
                    full_kv_stage,
                    full_kv_barrier,
                    load_warp_rank,
                )
                if load_warp_rank == Int32(0):
                    if claim_step == Int32(0):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(claim_mbar)
            for step in cutlass.range(1, n_block_steps, 1, unroll=1):
                full_kv_stage, full_kv_barrier, load_k_producer_state = (
                    self._acquire_kv_issue_stage(
                        load_k_pipeline,
                        load_k_producer_state,
                        load_warp_rank,
                    )
                )
                self._load_sparse_k_stage_blocks(
                    tma_atom_K_sparse,
                    tKgK_row,
                    tKsK_row,
                    sKvMetaTile,
                    step,
                    full_kv_stage,
                    full_kv_barrier,
                    load_warp_rank,
                )
                if load_warp_rank == Int32(0):
                    if step == claim_step:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(claim_mbar)
            topk_handle.release()
            sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                self.sparse_work_stages - 1
            )
            first_row = Int32(0)
        for _ in cutlass.range_constexpr(self.kv_stage):
            load_k_pipeline.sync_object_empty.wait(
                load_k_producer_state.index,
                load_k_producer_state.phase,
            )
            load_k_producer_state.advance()
        if warp_idx == self.load_warp_id:
            load_q_producer.tail()

    @cute.jit
    def _acquire_kv_issue_stage(
        self,
        load_k_pipeline,
        load_k_producer_state,
        load_warp_rank: Int32,
    ):
        load_k_pipeline.sync_object_empty.wait(
            load_k_producer_state.index,
            load_k_producer_state.phase,
        )
        if load_warp_rank == Int32(0):
            load_k_pipeline.sync_object_full.arrive(
                load_k_producer_state.index,
                load_k_pipeline.producer_mask,
            )
        stage_index = load_k_producer_state.index
        tma_bar_ptr = load_k_pipeline.sync_object_full.get_barrier(stage_index)
        load_k_producer_state.advance()
        return stage_index, tma_bar_ptr, load_k_producer_state

    @cute.jit
    def _reserve_q_kv_issue_stage(
        self,
        load_k_pipeline,
        load_k_producer_state,
    ):
        # The first sparse stage also carries the one full-Q TMA. Only the
        # SMEM ownership is taken here; the transaction barrier is armed by
        # the loader after it has acquired the pager's work record.
        load_k_pipeline.sync_object_empty.wait(
            load_k_producer_state.index,
            load_k_producer_state.phase,
        )
        stage_index = load_k_producer_state.index
        tma_bar_ptr = load_k_pipeline.sync_object_full.get_barrier(stage_index)
        load_k_producer_state.advance()
        return stage_index, tma_bar_ptr, load_k_producer_state

    @cute.jit
    def load_loop(
        self,
        warp_idx: Int32,
        tile_sched,
        thr_mma_qk,
        tma_atom_Q,
        tma_atom_K_sparse,
        mQ_qdl,
        mKSparse_kdl,
        cum_seqlen_q,
        cum_seqlen_k,
        sQ,
        sK_sparse_load,
        sSparseKvMeta,
        sSparseMaskedSteps,
        sTopkPrefetchMeta,
        topk_prefetch_consumer,
        load_q_producer,
        load_k_pipeline,
        block_in_cluster_coord_vmnk,
        cluster_layout_vmnk,
    ):
        cute.arch.setmaxregister_decrease(self.num_regs_other)
        load_warp_rank = warp_idx - Int32(self.load_warp_ids[0])
        load_k_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.kv_stage,
        )
        # Partition the Q TMA view once; only its row coordinate varies from
        # tile to tile.  The KV view is re-based per tile on the sequence's
        # KV start (see below).
        q_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        gQ_qdl = cute.flat_divide(mQ_qdl, cute.select(self.q_load_tiler, mode=[0, 2]))
        tSgQ_qdl = thr_mma_qk.partition_A(gQ_qdl)
        tQsQ, tQgQ_qdl = cute.nvgpu.cpasync.tma_partition(
            tma_atom_Q,
            block_in_cluster_coord_vmnk[2],
            q_cta_layout,
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(tSgQ_qdl, 0, 3),
        )
        kv_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        work_tile = tile_sched.initial_work_tile_info()
        sparse_work_stage = Int32(0)
        while work_tile.is_valid_tile:
            curr_block_coord = work_tile.tile_idx
            q_local = curr_block_coord[0]
            head_kv_coord = curr_block_coord[1]
            batch_coord = curr_block_coord[2]
            if cutlass.const_expr(self.paged_kv):
                # Physical block IDs address the cache view itself.
                global_q = q_local
                mK_cur = mKSparse_kdl
            else:
                cuseqlen_q = cum_seqlen_q[batch_coord]
                global_q = cuseqlen_q + q_local
                cuseqlen_k, _ = self._get_k_start_and_seqlen(cum_seqlen_k, batch_coord)
                # Flat block IDs use the request's KV start.
                mK_cur = cute.domain_offset(
                    (Int32(0), cuseqlen_k, Int32(0)), mKSparse_kdl
                )
            # Nested (8, 2) token tile: one 16-token block per TMA box while
            # the flat token mode still lets a block start at any sequence
            # offset with zero-fill past the tensor end.
            gather_block_token_tile = cute.make_layout(
                (
                    self.half_block_tokens,
                    self.sparse_block_size // self.half_block_tokens,
                ),
                stride=(1, self.half_block_tokens),
            )
            gK = cute.flat_divide(
                mK_cur,
                (
                    self.k_tile,
                    gather_block_token_tile,
                    self.kv_chunks_per_stage,
                ),
            )
            tKsK, tKgK = cute.nvgpu.cpasync.tma_partition(
                tma_atom_K_sparse,
                block_in_cluster_coord_vmnk[1],
                kv_cta_layout,
                cute.group_modes(sK_sparse_load, 0, 3),
                cute.group_modes(gK, 0, 3),
            )
            # Reserve the first KV stage before Q so its full barrier can
            # cover both operands. Q issues before the pager metadata wait;
            # its bytes may land before the barrier is armed, which is legal
            # because the phase cannot complete before the arrive below.
            full_kv_stage, full_kv_barrier, load_k_producer_state = (
                self._reserve_q_kv_issue_stage(
                    load_k_pipeline,
                    load_k_producer_state,
                )
            )
            if warp_idx == self.load_warp_id:
                # ((atom_v, rest_v), RestK)
                tQgQ = tQgQ_qdl[
                    None,
                    Int32(0),
                    None,
                    ((global_q, head_kv_coord), Int32(0)),
                ]
                k128_q_handle = load_q_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_Q,
                    tQgQ[None, 0],
                    tQsQ[None, k128_q_handle.index],
                    tma_bar_ptr=full_kv_barrier,
                    cache_policy=Int64(_L2_EVICT_FIRST),
                )
            topk_handle = topk_prefetch_consumer.wait_and_advance()
            cute.arch.fence_view_async_shared()
            # Arm the first stage for the Q and KV bytes only now: this
            # generic arrive follows the acquire of the pager's record, so
            # the record is released to every role that waits on the stage.
            if load_warp_rank == Int32(0):
                load_k_pipeline.sync_object_full.arrive_and_expect_tx(
                    full_kv_stage,
                    self.tma_copy_k_bytes + self.tma_copy_q_bytes,
                )
            sTopkPrefetchStage = sTopkPrefetchMeta[topk_handle.index, None]
            n_block_steps = sTopkPrefetchStage[Int32(0)]
            # Reordered kv-block ids for THIS tile: the pager path holds
            # them in the topk-stage ring slot (page warp built them up to
            # 4 tiles ahead).
            sKvMetaTile = sSparseKvMeta[topk_handle.index, None]
            self._load_sparse_k_stage_blocks(
                tma_atom_K_sparse,
                tKgK,
                tKsK,
                sKvMetaTile,
                Int32(0),
                full_kv_stage,
                full_kv_barrier,
                load_warp_rank,
            )
            for step in cutlass.range(1, n_block_steps, 1, unroll=1):
                full_kv_stage, full_kv_barrier, load_k_producer_state = (
                    self._acquire_kv_issue_stage(
                        load_k_pipeline,
                        load_k_producer_state,
                        load_warp_rank,
                    )
                )
                self._load_sparse_k_stage_blocks(
                    tma_atom_K_sparse,
                    tKgK,
                    tKsK,
                    sKvMetaTile,
                    step,
                    full_kv_stage,
                    full_kv_barrier,
                    load_warp_rank,
                )
            topk_handle.release()

            work_tile = tile_sched.advance_to_next_work()
            sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                self.sparse_work_stages - 1
            )
            # End of persistent scheduler loop
        for _ in cutlass.range_constexpr(self.kv_stage):
            load_k_pipeline.sync_object_empty.wait(
                load_k_producer_state.index,
                load_k_producer_state.phase,
            )
            load_k_producer_state.advance()
        if warp_idx == self.load_warp_id:
            load_q_producer.tail()

    @cute.jit
    def correction_step(
        self,
        stage_par: cutlass.Constexpr[int],
        stats_args: Tuple,
        o_args: Tuple,
        scale_softmax_log2: Float32,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineConsumer]:
        # Per-step correction: read this step's chain-max delta and rescale
        # the shared O only when the lazy chain actually moved (vote-guarded
        # - a no-op almost every step by construction).
        (s_corr_consumer_s, sCorrDelta) = stats_args
        (mma_o_consumer, tOtO_staged, cO_staged) = o_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))

        stats_handle = s_corr_consumer_s.wait_and_advance()
        cute.arch.fence_view_async_shared()
        stat_delta = sCorrDelta[stage_par, stats_handle.index, thread_idx]
        stats_handle.release()
        stats_equal = stat_delta == Float32(0.0)
        # Lazy rebase makes delta == 0 the common case. Decide that
        # before issuing EX2; only a warp containing a real excursion
        # computes per-row scales.  Mixed warps still compute scale=1
        # for their identity rows, so their RMW stays exact.
        warp_all_equal = cute.arch.vote_ballot_sync(stats_equal) == Uint32(0xFFFFFFFF)
        scale = Float32(1.0)
        if not warp_all_equal:
            scale = cute.math.exp2(
                scale_softmax_log2 * stat_delta,
                fastmath=True,
            )
        o_handle = mma_o_consumer.wait_and_advance()
        # The single-stage mma_corr pipe fixes the PV(i)-vs-rescale(i) order
        # (bit-exact O). exp2(0) == 1.0 exactly, so skipping the identity RMW
        # on the common zero-delta path is bit-exact.
        if not warp_all_equal:
            self.rescale_o_rmw(scale, thread_idx, tOtO_staged, cO_staged, self.epi_tile)
        o_handle.release()
        return mma_o_consumer, s_corr_consumer_s

    @cute.jit
    def merge_epilog(
        self,
        value_args: Tuple,
        sum_args: Tuple,
        o_args: Tuple,
        lse_args: Tuple,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineConsumer]:
        # Unit-end epilog: merge the two groups' final (m_g, sum_g),
        # normalize the shared O once, cast to the output dtype, store, and
        # emit LSE. The chain is monotone, so O's final reference equals
        # max(m0, m1); total = sum0*exp2(scale*(m0-m)) + sum1*exp2(scale*(m1-m)).
        # The empty unit degenerates to total == 0 -> exact O = 0 / LSE = -inf
        # (O itself is finite zeros: masked P is exactly 0).
        (
            scale_output,
            scale_softmax,
            scale_softmax_log2,
        ) = value_args
        (sum_consumer, sFinalStats) = sum_args
        (
            mma_o_consumer,
            sO,
            tma_atom_O,
            mO_tma_qdl,
            tOtO_staged,
            tiled_mma_pv,
        ) = o_args
        (mLSE, global_q, head_kv_coord, warp_idx) = lse_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
        # sO reuse guard, deferred from the previous unit (the
        # epilogue's sO-reuse wait lands one unit later, so the TMA store
        # drains while the next unit computes). First unit: no outstanding
        # bulk group, the wait returns immediately. Only the SMEM reads of
        # those stores must be complete before sO is restaged.
        # Each warp restages only the slabs its own stores read.
        cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.sync_warp()
        sum_handle = sum_consumer.wait_and_advance()
        cute.arch.fence_view_async_shared()
        m0 = sFinalStats[0, thread_idx, 0]
        s0 = sFinalStats[0, thread_idx, 1]
        m1 = sFinalStats[1, thread_idx, 0]
        s1 = sFinalStats[1, thread_idx, 1]
        sum_handle.release()
        row_max = cute.arch.fmax(m0, m1)
        w0 = cute.math.exp2(scale_softmax_log2 * (m0 - row_max), fastmath=True)
        w1 = cute.math.exp2(scale_softmax_log2 * (m1 - row_max), fastmath=True)
        total = w0 * s0 + w1 * s1
        total_zero_or_nan = total == 0.0 or total != total
        scale = scale_output / total if not total_zero_or_nan else 0.0
        o_handle = mma_o_consumer.wait_and_advance()
        corr_tile_size: cutlass.Constexpr[int] = self.epilog_tmem_load_repetition
        half_corr_tiles: cutlass.Constexpr[int] = self.mma_tiler_pv[1] // corr_tile_size
        epi_subtile = (self.o_tma_tile[0], corr_tile_size)
        thr_mma_pv = tiled_mma_pv.get_slice(0)
        cO_full = cute.make_identity_tensor(self.o_tma_tile)
        tOcO_full = thr_mma_pv.partition_C(cO_full)
        tOcO_epi = cute.logical_divide(tOcO_full, cute.make_layout(epi_subtile))
        tmem_copy_atom = sm100_utils.get_tmem_load_op(
            self.mma_tiler_pv,
            self.o_layout,
            self.o_dtype,
            self.pv_acc_dtype,
            epi_subtile,
            use_2cta_instrs=False,
        )
        tOtO_first = tOtO_staged[(None, None), 0, 0, 0]
        tOtO_first_epi = cute.logical_divide(tOtO_first, cute.make_layout(epi_subtile))
        tiled_tmem_load = tcgen05.make_tmem_copy(
            tmem_copy_atom, tOtO_first_epi[(None, None), 0]
        )
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        tOcO = thr_tmem_load.partition_D(tOcO_epi[(None, None), None])
        # Each correction warp stages its own 32-row slab in the swizzled
        # sO tile, then issues coalesced TMA bulk stores for that slab.
        # Per-thread strided STGs would waste most of every sector.
        row_idx = tOcO[None, 0, 0, 0][0][0]
        # make_smem_layout_epi yields (M, N, stage=o_tma_stages); stage-slice per panel
        # for the row writes, full tensor for the TMA partition.
        elems_16b: cutlass.Constexpr[int] = 128 // self.o_dtype.width
        groups_per_tile: cutlass.Constexpr[int] = corr_tile_size // elems_16b
        chunks_per_panel: cutlass.Constexpr[int] = self.o_tma_tile[1] // corr_tile_size
        panel_count: cutlass.Constexpr[int] = self.head_dim_v // self.o_tma_tile[1]
        # This warp's rows: its TMEM lane quarter of the 128 head rows.
        warp_slab = warp_idx - Int32(self.correction_warp_ids[0])
        gO_tiles = cute.local_tile(
            mO_tma_qdl[None, None, ((global_q, head_kv_coord), Int32(0))],
            self.o_tma_warp_tile,
            (warp_slab, None),
        )
        sO_warp = cute.flat_divide(sO, self.o_tma_warp_tile)[
            None, None, warp_slab, 0, None
        ]
        store_o, _, _ = copy_utils.tma_get_copy_fn(
            tma_atom_O,
            0,
            cute.make_layout(1),
            sO_warp,
            gO_tiles,
        )
        # Ping-pong O TMEM drain over the epilogue chunks: chunk i+1's
        # tcgen05.ld is in flight while chunk i is scaled and cast once to BF16.
        # The first panels are staged and stored on the way; the last
        # ``parked_panels`` panels stay in registers as BF16, so the O stage is
        # released as soon as the last chunk's load retires, ahead of their
        # buffer-reuse waits and staging barriers: the next unit's PV0 waits
        # only for the TMEM drain, not for the store train.
        num_chunks: cutlass.Constexpr[int] = chunks_per_panel * panel_count
        parked_panels: cutlass.Constexpr[int] = self.epilog_parked_panels
        first_parked_panel: cutlass.Constexpr[int] = panel_count - parked_panels
        first_parked_chunk: cutlass.Constexpr[int] = (
            first_parked_panel * chunks_per_panel
        )
        frg_shape = tOcO[None, 0, 0, 0].shape
        tOrO_frg_a = cute.make_rmem_tensor(frg_shape, self.pv_acc_dtype)
        tOrO_frg_b = cute.make_rmem_tensor(frg_shape, self.pv_acc_dtype)
        tOrO_parked = [
            cute.make_rmem_tensor(frg_shape, self.o_dtype)
            for _ in range(parked_panels * chunks_per_panel)
        ]
        tOtO_iter0 = tOtO_staged[(None, None), 0, 0, 0]
        tOtO_iter0_epi = cute.logical_divide(tOtO_iter0, cute.make_layout(epi_subtile))
        tOtO_t2r0 = thr_tmem_load.partition_S(tOtO_iter0_epi[(None, None), None])
        cute.copy(tiled_tmem_load, tOtO_t2r0[None, 0, 0, 0], tOrO_frg_a)
        for panel in cutlass.range_constexpr(panel_count):
            buffer: cutlass.Constexpr[int] = panel % self.o_tma_stages
            parked: cutlass.Constexpr[bool] = panel >= first_parked_panel
            sO_mn = sO[None, None, buffer]
            sO_row = sO_mn[row_idx, None]
            sO_row_vec = cute.tiled_divide(sO_row, (elems_16b,))
            for c in cutlass.range_constexpr(chunks_per_panel):
                source_i: cutlass.Constexpr[int] = panel * chunks_per_panel + c
                tOrO_frg = tOrO_frg_a if source_i % 2 == 0 else tOrO_frg_b
                nxt_frg = tOrO_frg_b if source_i % 2 == 0 else tOrO_frg_a
                if cutlass.const_expr(source_i + 1 < num_chunks):
                    nxt_pv: cutlass.Constexpr[int] = (source_i + 1) // half_corr_tiles
                    nxt_inner: cutlass.Constexpr[int] = (
                        source_i + 1 - nxt_pv * half_corr_tiles
                    )
                    tOtO_iter_n = tOtO_staged[(None, None), 0, 0, nxt_pv]
                    tOtO_iter_n_epi = cute.logical_divide(
                        tOtO_iter_n, cute.make_layout(epi_subtile)
                    )
                    tOtO_t2r_n = thr_tmem_load.partition_S(
                        tOtO_iter_n_epi[(None, None), None]
                    )
                    cute.copy(
                        tiled_tmem_load, tOtO_t2r_n[None, 0, 0, nxt_inner], nxt_frg
                    )
                else:
                    # Every O load of this unit has been issued: retire them
                    # and hand the O stage back to the MMA warp.
                    cute.arch.fence_view_async_tmem_load()
                    o_handle.release()
                for j in cutlass.range(0, cute.size(tOrO_frg), 2, unroll_full=True):
                    tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                        (tOrO_frg[j], tOrO_frg[j + 1]),
                        (scale, scale),
                    )
                if cutlass.const_expr(parked):
                    tOrO_parked[source_i - first_parked_chunk].store(
                        tOrO_frg.load().to(self.o_dtype)
                    )
                else:
                    tOrO = cute.make_rmem_tensor(tOrO_frg.layout, self.o_dtype)
                    tOrO.store(tOrO_frg.load().to(self.o_dtype))
                    tOrO_flat = cute.make_tensor(
                        tOrO.iterator, cute.make_layout((corr_tile_size,))
                    )
                    tOrO_vec = cute.tiled_divide(tOrO_flat, (elems_16b,))
                    for g in cutlass.range_constexpr(groups_per_tile):
                        cute.autovec_copy(
                            tOrO_vec[None, g],
                            sO_row_vec[None, Int32(c * groups_per_tile + g)],
                        )
            if cutlass.const_expr(not parked):
                cute.arch.fence_view_async_shared()
                # This warp staged its 32 rows of the panel; it stores them.
                cute.arch.sync_warp()
                store_o(
                    src_idx=Int32(buffer),
                    dst_idx=Int32(panel),
                )
                cute.arch.cp_async_bulk_commit_group()
                if cutlass.const_expr(
                    panel + 1 >= self.o_tma_stages and panel + 1 < first_parked_panel
                ):
                    # Rotating sO: the next panel restages the buffer used
                    # three panels ago, so only that oldest bulk store of this
                    # warp must have read its slab; the two newest stay in
                    # flight.
                    cute.arch.cp_async_bulk_wait_group(self.o_tma_stages - 1, read=True)
                    cute.arch.sync_warp()
        # Parked panels, after the O release: same rotating-buffer guard (the
        # oldest of the three in-flight stores must have read the slab this
        # panel restages). The last three stores keep the deferred guard at the
        # next unit's epilog entry (plus the end-of-schedule drain), so their
        # store latency overlaps the next unit instead of stalling correction.
        for panel in cutlass.range_constexpr(first_parked_panel, panel_count):
            buffer: cutlass.Constexpr[int] = panel % self.o_tma_stages
            cute.arch.cp_async_bulk_wait_group(self.o_tma_stages - 1, read=True)
            cute.arch.sync_warp()
            sO_mn = sO[None, None, buffer]
            sO_row = sO_mn[row_idx, None]
            sO_row_vec = cute.tiled_divide(sO_row, (elems_16b,))
            for c in cutlass.range_constexpr(chunks_per_panel):
                parked_i: cutlass.Constexpr[int] = (
                    panel - first_parked_panel
                ) * chunks_per_panel + c
                tOrO_flat = cute.make_tensor(
                    tOrO_parked[parked_i].iterator,
                    cute.make_layout((corr_tile_size,)),
                )
                tOrO_vec = cute.tiled_divide(tOrO_flat, (elems_16b,))
                for g in cutlass.range_constexpr(groups_per_tile):
                    cute.autovec_copy(
                        tOrO_vec[None, g],
                        sO_row_vec[None, Int32(c * groups_per_tile + g)],
                    )
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            store_o(
                src_idx=Int32(buffer),
                dst_idx=Int32(panel),
            )
            cute.arch.cp_async_bulk_commit_group()
        if cutlass.const_expr(mLSE is not None):
            # P carried a 2^p_log2_bias factor (not the baseline 448):
            # subtract its natural log from ln(total).
            p_bias_log_e = Float32(self.p_log2_bias * math.log(2.0))
            lse_value = (
                scale_softmax * row_max
                + cute.math.log(total, fastmath=True)
                - p_bias_log_e
                if not total_zero_or_nan
                else -Float32.inf
            )
            if cute.elem_less(thread_idx, Int32(128)):
                mLSE[thread_idx, ((global_q, head_kv_coord), Int32(0))] = lse_value
        return (mma_o_consumer, sum_consumer)

    @cute.jit
    def merge_epilog_borrow(
        self,
        value_args: Tuple,
        sum_args: Tuple,
        o_args: Tuple,
        lse_args: Tuple,
        borrow_args: Tuple,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineConsumer]:
        # Unit-end epilog of the dynamic build: merge_epilog's merge,
        # normalization and TMA stores, with six panel buffers instead of
        # three. PVend leaves the row's last KV stage to this epilog; once the
        # O stage is complete that KV stage is dead, so panels 0-2 are staged
        # there and panels 3-5 in sO. No panel waits for a buffer to drain:
        # nothing but the TMEM loads, the casts and two store bursts sits
        # between PVend and the O release, and after it only the wait for the
        # first burst to read the borrowed stage, which then goes back to the
        # loader.
        (
            scale_output,
            scale_softmax,
            scale_softmax_log2,
        ) = value_args
        (sum_consumer, sFinalStats) = sum_args
        (
            mma_o_consumer,
            sO,
            tma_atom_O,
            mO_tma_qdl,
            tOtO_staged,
            tiled_mma_pv,
            mOScale,
        ) = o_args
        (mLSE, global_q, head_kv_coord, warp_idx) = lse_args
        # row_store == 0: the row lies outside every request (dynamic flat
        # build); it runs as an empty row and writes neither O nor LSE. Both
        # store groups are still committed (empty) so the waits match.
        (sB, kv_empty_mbar, borrow_mbar, borrow_phase, row_store) = borrow_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
        # sO reuse guard, deferred from the previous unit: its sO stores must
        # have read their slabs before this unit restages them.
        cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.sync_warp()
        sum_handle = sum_consumer.wait_and_advance()
        cute.arch.fence_view_async_shared()
        m0 = sFinalStats[0, thread_idx, 0]
        s0 = sFinalStats[0, thread_idx, 1]
        m1 = sFinalStats[1, thread_idx, 0]
        s1 = sFinalStats[1, thread_idx, 1]
        sum_handle.release()
        row_max = cute.arch.fmax(m0, m1)
        w0 = cute.math.exp2(scale_softmax_log2 * (m0 - row_max), fastmath=True)
        w1 = cute.math.exp2(scale_softmax_log2 * (m1 - row_max), fastmath=True)
        total = w0 * s0 + w1 * s1
        total_zero_or_nan = total == 0.0 or total != total
        scale = scale_output / total if not total_zero_or_nan else 0.0
        # PVend complete: O is final and the borrowed KV stage is dead.
        o_handle = mma_o_consumer.wait_and_advance()
        corr_tile_size: cutlass.Constexpr[int] = self.epilog_tmem_load_repetition
        half_corr_tiles: cutlass.Constexpr[int] = self.mma_tiler_pv[1] // corr_tile_size
        epi_subtile = (self.o_tma_tile[0], corr_tile_size)
        thr_mma_pv = tiled_mma_pv.get_slice(0)
        cO_full = cute.make_identity_tensor(self.o_tma_tile)
        tOcO_full = thr_mma_pv.partition_C(cO_full)
        tOcO_epi = cute.logical_divide(tOcO_full, cute.make_layout(epi_subtile))
        tmem_copy_atom = sm100_utils.get_tmem_load_op(
            self.mma_tiler_pv,
            self.o_layout,
            self.o_dtype,
            self.pv_acc_dtype,
            epi_subtile,
            use_2cta_instrs=False,
        )
        tOtO_first = tOtO_staged[(None, None), 0, 0, 0]
        tOtO_first_epi = cute.logical_divide(tOtO_first, cute.make_layout(epi_subtile))
        tiled_tmem_load = tcgen05.make_tmem_copy(
            tmem_copy_atom, tOtO_first_epi[(None, None), 0]
        )
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        tOcO = thr_tmem_load.partition_D(tOcO_epi[(None, None), None])
        row_idx = tOcO[None, 0, 0, 0][0][0]
        elems_16b: cutlass.Constexpr[int] = 128 // self.o_dtype.width
        groups_per_tile: cutlass.Constexpr[int] = corr_tile_size // elems_16b
        chunks_per_panel: cutlass.Constexpr[int] = self.o_tma_tile[1] // corr_tile_size
        panel_count: cutlass.Constexpr[int] = self.head_dim_v // self.o_tma_tile[1]
        # Panels [0, borrowed_panels) go to the borrowed stage, the rest to sO.
        borrowed_panels: cutlass.Constexpr[int] = self.o_tma_stages
        assert panel_count == 2 * borrowed_panels
        warp_slab = warp_idx - Int32(self.correction_warp_ids[0])
        gO_tiles = cute.local_tile(
            mO_tma_qdl[None, None, ((global_q, head_kv_coord), Int32(0))],
            self.o_tma_warp_tile,
            (warp_slab, None),
        )
        sO_warp = cute.flat_divide(sO, self.o_tma_warp_tile)[
            None, None, warp_slab, 0, None
        ]
        sB_warp = cute.flat_divide(sB, self.o_tma_warp_tile)[
            None, None, warp_slab, 0, None
        ]
        store_o, _, _ = copy_utils.tma_get_copy_fn(
            tma_atom_O,
            0,
            cute.make_layout(1),
            sO_warp,
            gO_tiles,
        )
        store_b, _, _ = copy_utils.tma_get_copy_fn(
            tma_atom_O,
            0,
            cute.make_layout(1),
            sB_warp,
            gO_tiles,
        )
        num_chunks: cutlass.Constexpr[int] = chunks_per_panel * panel_count
        if cutlass.const_expr(self.emit_mxfp8):
            assert (
                corr_tile_size == 32
                and chunks_per_panel == 1
                and panel_count == 6
                and self.block_tiler_pv[0] == 128
            )
            # UE8M0 bytes of this head row's six groups: panels 0-3 in sc_lo, 4-5 in sc_hi.
            sc_lo = Int32(0)
            sc_hi = Int32(0)
            rcp_448 = rcp_approx_ftz_f32(Float32(448.0))
        frg_shape = tOcO[None, 0, 0, 0].shape
        tOrO_frg_a = cute.make_rmem_tensor(frg_shape, self.pv_acc_dtype)
        tOrO_frg_b = cute.make_rmem_tensor(frg_shape, self.pv_acc_dtype)
        tOtO_iter0 = tOtO_staged[(None, None), 0, 0, 0]
        tOtO_iter0_epi = cute.logical_divide(tOtO_iter0, cute.make_layout(epi_subtile))
        tOtO_t2r0 = thr_tmem_load.partition_S(tOtO_iter0_epi[(None, None), None])
        cute.copy(tiled_tmem_load, tOtO_t2r0[None, 0, 0, 0], tOrO_frg_a)
        # Ping-pong O TMEM drain: chunk i+1's tcgen05.ld is in flight while
        # chunk i is scaled, cast once to BF16 and staged.
        for panel in cutlass.range_constexpr(panel_count):
            in_borrowed: cutlass.Constexpr[bool] = panel < borrowed_panels
            buffer: cutlass.Constexpr[int] = panel % self.o_tma_stages
            if cutlass.const_expr(in_borrowed):
                s_row = sB[None, None, buffer][row_idx, None]
            else:
                s_row = sO[None, None, buffer][row_idx, None]
            s_row_vec = cute.tiled_divide(s_row, (elems_16b,))
            for c in cutlass.range_constexpr(chunks_per_panel):
                source_i: cutlass.Constexpr[int] = panel * chunks_per_panel + c
                tOrO_frg = tOrO_frg_a if source_i % 2 == 0 else tOrO_frg_b
                nxt_frg = tOrO_frg_b if source_i % 2 == 0 else tOrO_frg_a
                if cutlass.const_expr(source_i + 1 < num_chunks):
                    nxt_pv: cutlass.Constexpr[int] = (source_i + 1) // half_corr_tiles
                    nxt_inner: cutlass.Constexpr[int] = (
                        source_i + 1 - nxt_pv * half_corr_tiles
                    )
                    tOtO_iter_n = tOtO_staged[(None, None), 0, 0, nxt_pv]
                    tOtO_iter_n_epi = cute.logical_divide(
                        tOtO_iter_n, cute.make_layout(epi_subtile)
                    )
                    tOtO_t2r_n = thr_tmem_load.partition_S(
                        tOtO_iter_n_epi[(None, None), None]
                    )
                    cute.copy(
                        tiled_tmem_load, tOtO_t2r_n[None, 0, 0, nxt_inner], nxt_frg
                    )
                else:
                    # Every O load of this unit has been issued: retire them
                    # and hand the O stage back to the MMA warp.
                    cute.arch.fence_view_async_tmem_load()
                    o_handle.release()
                for j in cutlass.range(0, cute.size(tOrO_frg), 2, unroll_full=True):
                    tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                        (tOrO_frg[j], tOrO_frg[j + 1]),
                        (scale, scale),
                    )
                if cutlass.const_expr(not self.emit_mxfp8):
                    tOrO = cute.make_rmem_tensor(tOrO_frg.layout, self.o_dtype)
                    tOrO.store(tOrO_frg.load().to(self.o_dtype))
                    tOrO_flat = cute.make_tensor(
                        tOrO.iterator, cute.make_layout((corr_tile_size,))
                    )
                else:
                    tOrQ8 = cute.make_rmem_tensor((8,), Int32)
                    exp_b = self._quantize_mxfp8_group(tOrO_frg, rcp_448, tOrQ8)
                    if cutlass.const_expr(panel < 4):
                        sc_lo = sc_lo | (exp_b << Int32(8 * panel))
                    else:
                        sc_hi = sc_hi | (exp_b << Int32(8 * (panel - 4)))
                    tOrO_flat = cute.make_tensor(
                        cute.recast_ptr(tOrQ8.iterator, dtype=self.o_dtype),
                        cute.make_layout((corr_tile_size,)),
                    )
                tOrO_vec = cute.tiled_divide(tOrO_flat, (elems_16b,))
                for g in cutlass.range_constexpr(groups_per_tile):
                    cute.autovec_copy(
                        tOrO_vec[None, g],
                        s_row_vec[None, Int32(c * groups_per_tile + g)],
                    )
            if cutlass.const_expr(panel + 1 == borrowed_panels):
                # This warp staged its 32 rows of the borrowed panels.
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                if row_store != Int32(0):
                    for p in cutlass.range_constexpr(borrowed_panels):
                        store_b(
                            src_idx=Int32(p),
                            dst_idx=Int32(p),
                        )
                cute.arch.cp_async_bulk_commit_group()
            if cutlass.const_expr(panel + 1 == panel_count):
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                if row_store != Int32(0):
                    for p in cutlass.range_constexpr(borrowed_panels, panel_count):
                        store_o(
                            src_idx=Int32(p % self.o_tma_stages),
                            dst_idx=Int32(p),
                        )
                cute.arch.cp_async_bulk_commit_group()
        if cutlass.const_expr(self.emit_mxfp8):
            self._store_mxfp8_scales(
                mOScale, global_q, row_idx, row_store, sc_lo, sc_hi
            )
        # Hand the borrowed KV stage back to the loader once every warp's
        # first burst has read it (the older of this warp's two groups; the
        # sO burst keeps the deferred guard at the next unit's entry).
        cute.arch.cp_async_bulk_wait_group(1, read=True)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(borrow_mbar)
        if warp_idx == Int32(self.correction_warp_ids[0]):
            cute.arch.mbarrier_wait(borrow_mbar, borrow_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(kv_empty_mbar)
        if cutlass.const_expr(mLSE is not None):
            # P carried a 2^p_log2_bias factor (not the baseline 448):
            # subtract its natural log from ln(total).
            p_bias_log_e = Float32(self.p_log2_bias * math.log(2.0))
            lse_value = (
                scale_softmax * row_max
                + cute.math.log(total, fastmath=True)
                - p_bias_log_e
                if not total_zero_or_nan
                else -Float32.inf
            )
            if cute.elem_less(thread_idx, Int32(128)) & (row_store != Int32(0)):
                mLSE[thread_idx, ((global_q, head_kv_coord), Int32(0))] = lse_value
        return (mma_o_consumer, sum_consumer)

    @cute.jit
    def _quantize_mxfp8_group(
        self,
        tOrO_frg: cute.Tensor,
        rcp_448: Float32,
        tOrQ8: cute.Tensor,
    ) -> Int32:
        # One 32-column chunk is one MX group of this head row: round to BF16
        # (bit-identical to BF16 O), group amax, UE8M0 scale, E4M3 payload.
        amax = Float32(0.0)
        for j in cutlass.range_constexpr(0, 32, 2):
            v0, v1 = round_bf16_f32x2(tOrO_frg[j], tOrO_frg[j + 1])
            tOrO_frg[j] = v0
            tOrO_frg[j + 1] = v1
            amax = fmax(amax, fabs_f32(v0), fabs_f32(v1))
        exp_b, inv_s = mx_e8m0_exp_and_inv(amax, rcp_448)
        for q4 in cutlass.range_constexpr(8):
            v0, v1 = cute.arch.mul_packed_f32x2(
                (tOrO_frg[q4 * 4], tOrO_frg[q4 * 4 + 1]), (inv_s, inv_s)
            )
            v2, v3 = cute.arch.mul_packed_f32x2(
                (tOrO_frg[q4 * 4 + 2], tOrO_frg[q4 * 4 + 3]), (inv_s, inv_s)
            )
            tOrQ8[q4] = cvt_fp8x4_e4m3_f32(v0, v1, v2, v3)
        return exp_b

    @cute.jit
    def _store_mxfp8_scales(
        self,
        mOScale: cute.Tensor,
        global_q: Int32,
        row_idx: Int32,
        row_store: Int32,
        sc_lo: Int32,
        sc_hi: Int32,
    ):
        # A head pair's 12 scale bytes (6 per head) are three aligned 32-bit
        # words: the even head stores quads 3h and 3h+1, the odd head 3h+2.
        nxt_lo = cute.arch.shuffle_sync_down(sc_lo, 1)
        q64 = Int64(global_q)
        k4 = (Int64(row_idx) * Int64(6) + Int64(3)) >> Int64(2)
        if cutlass.const_expr(self.mxfp8_scale_layout == "swizzled_128x4"):
            # FlashInfer 128x4: (q // 128 * 192 + k // 4) * 512
            # + (q % 32) * 16 + ((q % 128) // 32) * 4 + k % 4.
            q_off = (
                ((q64 >> Int64(7)) * Int64(192 * 512))
                + ((q64 & Int64(31)) << Int64(4))
                + (((q64 & Int64(127)) >> Int64(5)) << Int64(2))
            )
            k4_stride = Int64(512)
            s_addr = Int64(mOScale.iterator.toint()) + q_off + (k4 << Int64(9))
        else:
            # DeepGEMM MN-major int32: each column starts one physical pitch apart.
            aligned_mn = Int64(mOScale.stride[1])
            k4_stride = aligned_mn << Int64(2)
            s_addr = Int64(mOScale.iterator.toint()) + (k4 * aligned_mn + q64) * Int64(4)
        if row_store != Int32(0):
            if (row_idx & Int32(1)) == Int32(0):
                st_global_b32(s_addr, sc_lo)
                st_global_b32(
                    s_addr + k4_stride,
                    (sc_hi & Int32(0xFFFF)) | (nxt_lo << Int32(16)),
                )
            else:
                st_global_b32(
                    s_addr,
                    ((sc_lo >> Int32(16)) & Int32(0xFFFF)) | (sc_hi << Int32(16)),
                )

    @cute.jit
    def _consume_relay(
        self,
        relay_in_consumer: pipeline.PipelineConsumer,
        sMaxRelay: cute.Tensor,
        wg: Int32,
    ) -> Tuple[Float32, pipeline.PipelineConsumer]:
        # Consume the other group's latest published running max.
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        relay_in_consumer.wait_and_advance()
        cute.arch.fence_view_async_shared()
        relayed = sMaxRelay[Int32(1) - wg, thread_idx]
        return relayed, relay_in_consumer

    @cute.jit
    def _clear_frontier_tail(
        self,
        sKV_storage,
        kv_stage_index: Int32,
        sSparseMaskMeta: cute.Tensor,
        thread_idx: Int32,
    ) -> None:
        # Paged KV: the frontier (local) block of the masked step extends
        # past the request's KV length into cache slots nobody wrote (the
        # pager flags those rows). Its score mask already clears those lanes,
        # but P = 0 still multiplies their V rows in the PV MMA, so a stale
        # non-finite byte would poison the row. QK of step zero has completed
        # (its S is visible here), so clear the whole 256-byte rows of the
        # frontier block's invisible tokens before this group publishes P to
        # PV. Every other masked lane of the step is padding, which the TMA
        # already zero-filled.
        tokens = self.sparse_block_size
        frontier_slot = Int32(-1)
        frontier_mask = Uint32(0)
        full_mask = Uint32((1 << tokens) - 1)
        for slot in cutlass.range_constexpr(self.gather_blocks_per_tile):
            block_mask = (
                sSparseMaskMeta[slot // 2] >> Uint32(tokens * (slot % 2))
            ) & full_mask
            partial = (block_mask != Uint32(0)) & (block_mask != full_mask)
            frontier_slot = Int32(slot) if partial else frontier_slot
            frontier_mask = block_mask if partial else frontier_mask
        if frontier_slot >= Int32(0):
            # 128 threads = 16 token rows x 8 pairs of 16-byte pieces. SW64
            # permutes 16-byte pieces only within a 64-byte row, and every
            # piece of each row is cleared, so unswizzled offsets suffice.
            if cutlass.const_expr(self.use_clc):
                # The per-thread offsets are derived here, on this rare path,
                # rather than hoisted to the role entry and kept live across
                # its register reallocation.
                thread_idx = _opaque_i32(thread_idx)
            token = thread_idx // Int32(8)
            if ((frontier_mask >> Uint32(token)) & Uint32(1)) == Uint32(0):
                row_offset = (
                    kv_stage_index * Int32(self.n_block_size * self.head_dim)
                    + frontier_slot * Int32(tokens * self.head_dim)
                    + (token // Int32(self.half_block_tokens))
                    * Int32(self.half_block_tokens * self.head_dim)
                    + (token % Int32(self.half_block_tokens)) * Int32(self.k_tile)
                )
                zeros = cute.make_rmem_tensor((4,), Int32)
                zeros.fill(Int32(0))
                zero_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    Int32,
                    num_bits_per_copy=128,
                )
                for piece in cutlass.range_constexpr(2):
                    # Piece p of this thread: K64 chunk (p // 4), 16 bytes (p % 4).
                    p = (thread_idx % Int32(8)) * Int32(2) + Int32(piece)
                    offset = (
                        row_offset
                        + (p // Int32(4)) * Int32(self.half_block_tokens * self.k_tile)
                        + (p % Int32(4)) * Int32(16)
                    )
                    dst = cute.make_tensor(
                        cute.make_ptr(
                            Int32,
                            sKV_storage.toint() + offset,
                            mem_space=sKV_storage.memspace,
                            assumed_align=16,
                        ),
                        cute.make_layout((4,)),
                    )
                    cute.copy(zero_atom, zeros, dst)
            # The PV MMA reads the cleared rows through the async proxy.
            cute.arch.fence_view_async_shared()

    @cute.jit
    def _group_pipe(self, pipes: Tuple, wg: Int32):
        # The pipe of softmax group wg, addressed at runtime: a shallow copy
        # of group 0's pipe whose barrier arrays start wg strides further, the
        # stride being the distance to group 1's arrays. Copies never run a
        # constructor, so no barrier is re-initialized; both groups then run
        # the same instructions on their own barriers.
        pipe0, pipe1 = pipes
        group_pipe = copy.copy(pipe0)
        for field in ("sync_object_full", "sync_object_empty"):
            sync0 = getattr(pipe0, field)
            base0 = sync0.barrier_storage
            stride = getattr(pipe1, field).barrier_storage.toint() - base0.toint()
            group_base = cute.make_ptr(
                Int64,
                base0.toint() + wg * stride,
                mem_space=base0.memspace,
                assumed_align=8,
            )
            group_sync = copy.copy(sync0)
            object.__setattr__(group_sync, "barrier_storage", group_base)
            if hasattr(sync0, "mbarrier_base"):
                object.__setattr__(group_sync, "mbarrier_base", group_base)
            object.__setattr__(group_pipe, field, group_sync)
        return group_pipe

    @cute.jit
    def softmax_role(
        self,
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        sched_args: Tuple,
    ) -> None:
        # Softmax group body, one instantiation for both groups: group wg
        # (warps 4wg..4wg+3, a runtime value) owns S stage wg and the steps
        # with (step & 1) == wg. The global max chain is coupled through the
        # relay channels with exact chain adjacency: group 1 reads group 0's
        # same-trip publish, group 0 reads group 1's previous-trip publish,
        # so every step's stats carry (new(i-1), new(i)).
        (
            scale_softmax_log2,
            margin_score,
        ) = value_args
        (
            tStS,
            sSparseMaskMeta,
            sSparseMaskedSteps,
            sMaxRelay,
            sFinalStats,
            sCorrDelta,
            sKV_storage,
        ) = tensor_args
        (
            mma_s_pipes,
            s_corr_pipes,
            relay_pipes,
            sum_producer,
            p_ready_pipes,
        ) = pipeline_args
        (
            (walk_tile, walk_stride),
            valid_q_tiles,
            tmem,
            thr_mma_qk,
        ) = sched_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg = (warp_idx - Int32(self.softmax_warp_ids[0])) // Int32(
            self.softmax_stats_warps
        )
        relay01_pipe, relay10_pipe = relay_pipes
        _, mma_s_consumer = self._group_pipe(mma_s_pipes, wg).make_participants()
        s_corr_producer, _ = self._group_pipe(s_corr_pipes, wg).make_participants()
        # Group 0 publishes relay01 and reads relay10; group 1 the reverse.
        relay_out_producer, _ = self._group_pipe(relay_pipes, wg).make_participants()
        _, relay_in_consumer = self._group_pipe(
            (relay10_pipe, relay01_pipe), wg
        ).make_participants()
        p_ready_producer, _ = self._group_pipe(p_ready_pipes, wg).make_participants()
        tmem.retrieve_ptr(self.qk_acc_dtype)
        flat_tile_idx = walk_tile
        flat_tile_stride = walk_stride
        sparse_work_stage = Int32(0)
        # The stats-ring acquire never sits on the critical chain - one
        # slot is always pre-acquired; each step commits the held slot at its
        # stats point and re-acquires AFTER the exp train.
        stats_handle = s_corr_producer.acquire_and_advance()
        # KV stage of the current tile's step zero: the loader fills stages
        # in step order, every tile starting where the previous one ended.
        kv_stage_index = Int32(0)
        cS = cute.make_identity_tensor((self.mma_tiler_qk[0], self.mma_tiler_qk[1]))
        tScS = thr_mma_qk.partition_C(cS)

        if cutlass.const_expr(self.use_clc):
            live = Int32(1)
            # TMEM S stage parity of the current row: step i of a row uses
            # stage (i & 1) ^ s_flip, so this group's stage is wg ^ s_flip.
            # A row with an odd step count ends on the stage its successor
            # would start on; the parity flips so the MMA warp can issue the
            # next row's QK0 into the other stage before that last PV.
            s_flip = Int32(0)
            while live != Int32(0):
                sSparseMaskMetaWork = sSparseMaskMeta[sparse_work_stage, None]
                s_stage = cute.arch.make_warp_uniform(wg ^ s_flip)

                running = Float32(-3.4028234663852886e38)
                row_sum = Float32(0.0)
                relayed = Float32(-3.4028234663852886e38)

                # The pager's work record (step count; zero ends this CTA's
                # rows) becomes visible through S0 for group 0 and through
                # group 0's first relay for group 1.
                n_block_steps = Int32(1)
                trips = Int32(1)
                first_trip = Int32(0)
                if wg == Int32(0):
                    # Wait for S0 without consuming it: the masked step runs
                    # as this group's trip zero below, whose own wait on the
                    # same phase returns at once.
                    s_handle = mma_s_consumer.wait()
                    cute.arch.fence_view_async_shared()
                    n_block_steps = cute.arch.make_warp_uniform(
                        sSparseMaskedSteps[sparse_work_stage, Int32(0)]
                    )
                    if n_block_steps == Int32(0):
                        # End record (the MMA's end-of-schedule S0 publish):
                        # return the stage and wake group 1 on its relay.
                        s_handle.release()
                        mma_s_consumer.advance()
                        relay_out_producer.commit()
                        relay_out_producer.advance()
                        live = Int32(0)
                    else:
                        trips = (n_block_steps + Int32(1)) // Int32(2)
                        if cutlass.const_expr(self.paged_kv):
                            if (
                                sSparseMaskedSteps[sparse_work_stage, Int32(2)]
                                != Int32(0)
                            ):
                                self._clear_frontier_tail(
                                    sKV_storage,
                                    kv_stage_index,
                                    sSparseMaskMetaWork,
                                    thread_idx,
                                )
                        kv_stage_index = (kv_stage_index + n_block_steps) % Int32(
                            self.kv_stage
                        )
                        step0_live = Int32(0)
                        for chunk in cutlass.range_constexpr(self.sparse_mask_chunks):
                            step0_live = step0_live + Int32(
                                cute.arch.popc(sSparseMaskMetaWork[Int32(chunk)])
                            )
                        step0_live = cute.arch.make_warp_uniform(step0_live)
                        if step0_live == Int32(0):
                            # A fully masked step zero (an empty row, or a row
                            # whose final step has no live entry) takes the
                            # masked-step core: it stores zero P words and runs
                            # no exp train. The full-step train would evaluate
                            # exp2(-inf * scale + 3.4e38 * scale), which is NaN
                            # once the reference term overflows (scale > ln 2).
                            mma_s_consumer.advance()
                            (
                                running,
                                row_sum,
                                mma_s_consumer,
                                relay_out_producer,
                                p_ready_producer,
                            ) = self._softmax_step_with_handle(
                                wg,
                                s_stage,
                                (
                                    running,
                                    running,
                                    row_sum,
                                    scale_softmax_log2,
                                    margin_score,
                                    Int32(1),
                                ),
                                (
                                    tStS,
                                    tScS,
                                    sSparseMaskMetaWork,
                                    sMaxRelay,
                                    sCorrDelta,
                                ),
                                (
                                    mma_s_consumer,
                                    stats_handle,
                                    relay_out_producer,
                                    p_ready_producer,
                                    s_handle,
                                ),
                                True,
                            )
                            stats_handle = s_corr_producer.acquire_and_advance()
                            first_trip = Int32(1)
                        else:
                            # Mask step zero's scores in place: its trip then
                            # runs the full-step code (load-reduce max, exp
                            # train) like every other step.
                            self._mask_scores_suffix(
                                tStS,
                                tScS,
                                sSparseMaskMetaWork,
                                s_stage,
                                thread_idx,
                                warp_idx,
                            )
                else:
                    relayed, relay_in_consumer = self._consume_relay(
                        relay_in_consumer, sMaxRelay, wg
                    )
                    cute.arch.fence_view_async_shared()
                    n_block_steps = cute.arch.make_warp_uniform(
                        sSparseMaskedSteps[sparse_work_stage, Int32(0)]
                    )
                    trips = (n_block_steps + Int32(1)) // Int32(2)
                    if n_block_steps == Int32(0):
                        live = Int32(0)

                if live != Int32(0):
                    # Group 1 runs its first trip (step 1) in the same loop body as
                    # the others; that trip's relay was consumed above, with the
                    # pager record. Group 0's trip zero is its masked step,
                    # run by the same step instantiation as every other step.
                    for t in cutlass.range(first_trip, trips, 1, unroll=1):
                        if t > Int32(0):
                            relayed, relay_in_consumer = self._consume_relay(
                                relay_in_consumer, sMaxRelay, wg
                            )
                        if wg != Int32(0):
                            if t + Int32(1) == trips:
                                # That was this unit's last relay01 read (trip zero's
                                # was consumed with the pager record): release group
                                # 0's next-unit relay01 write (see unit end).
                                self.relay_tile_barrier.arrive()
                        g_base = cute.arch.fmax(running, relayed)
                        # Group 1 owns the odd steps; its last trip has none when
                        # the step count is even. Group 0 publishes every step,
                        # group 1 all but its last.
                        if t * Int32(2) + wg < n_block_steps:
                            do_pub = Int32(1)
                            if wg != Int32(0):
                                if t + Int32(1) == trips:
                                    do_pub = Int32(0)
                            (
                                running,
                                row_sum,
                                mma_s_consumer,
                                relay_out_producer,
                                p_ready_producer,
                            ) = self.softmax_step(
                                wg,
                                s_stage,
                                (
                                    g_base,
                                    running,
                                    row_sum,
                                    scale_softmax_log2,
                                    margin_score,
                                    do_pub,
                                ),
                                (
                                    tStS,
                                    tScS,
                                    sSparseMaskMetaWork,
                                    sMaxRelay,
                                    sCorrDelta,
                                ),
                                (
                                    mma_s_consumer,
                                    stats_handle,
                                    relay_out_producer,
                                    p_ready_producer,
                                ),
                                False,
                            )
                            stats_handle = s_corr_producer.acquire_and_advance()

                    # Unit end: publish this group's final (m_g, sum_g).
                    sum_handle = sum_producer.acquire_and_advance()
                    sFinalStats[wg, thread_idx, 0] = running
                    sFinalStats[wg, thread_idx, 1] = row_sum
                    cute.arch.fence_view_async_shared()
                    sum_handle.commit()
                    # Group 1 arrives right after its last relay01 read of the unit,
                    # ahead of its final step; group 0 waits here so its first
                    # relay01 write of the next unit cannot overwrite that payload,
                    # but its next-unit step zero does not wait for group 1's
                    # final step to finish.
                    if wg == Int32(0):
                        self.relay_tile_barrier.arrive_and_wait()
                    sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                        self.sparse_work_stages - 1
                    )
                    s_flip = cute.arch.make_warp_uniform(
                        s_flip ^ (n_block_steps & Int32(1))
                    )
        else:
            while flat_tile_idx < valid_q_tiles:
                sSparseMaskMetaWork = sSparseMaskMeta[sparse_work_stage, None]

                running = Float32(-3.4028234663852886e38)
                row_sum = Float32(0.0)
                relayed = Float32(-3.4028234663852886e38)

                # The pager publishes the step count in the 16-slot work ring.
                # It becomes visible through QK0->S0 for WG0 and through WG0's
                # first relay for WG1.
                n_block_steps = Int32(1)
                trips = Int32(1)
                first_trip = Int32(0)
                if wg == Int32(0):
                    # Wait exactly once for S0. Step zero always runs the
                    # masked softmax step (uniform code path for every row; no
                    # content-dependent dispatch).
                    s_handle = mma_s_consumer.wait_and_advance()
                    cute.arch.fence_view_async_shared()
                    n_block_steps = sSparseMaskedSteps[sparse_work_stage, Int32(0)]
                    trips = (n_block_steps + Int32(1)) // Int32(2)
                    if cutlass.const_expr(self.paged_kv):
                        if sSparseMaskedSteps[sparse_work_stage, Int32(2)] != Int32(0):
                            self._clear_frontier_tail(
                                sKV_storage,
                                kv_stage_index,
                                sSparseMaskMetaWork,
                                thread_idx,
                            )
                        kv_stage_index = (kv_stage_index + n_block_steps) % Int32(
                            self.kv_stage
                        )
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self._softmax_step_with_handle(
                        wg,
                        wg,
                        (
                            running,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            Int32(1),
                        ),
                        (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                            s_handle,
                        ),
                        True,
                    )
                    stats_handle = s_corr_producer.acquire_and_advance()
                    first_trip = Int32(1)
                else:
                    # Chain prev for step 1 = group 0's step-0 publish. The
                    # relay's release-acquire also makes the pager's work
                    # record visible here (through group 0's S(0) wait).
                    relayed, relay_in_consumer = self._consume_relay(
                        relay_in_consumer, sMaxRelay, wg
                    )
                    cute.arch.fence_view_async_shared()
                    n_block_steps = sSparseMaskedSteps[sparse_work_stage, Int32(0)]
                    trips = (n_block_steps + Int32(1)) // Int32(2)

                # Group 1 runs its first trip (step 1) in the same loop body as
                # the others; that trip's relay was consumed above, with the
                # pager record. Group 0's trip zero is its masked step.
                for t in cutlass.range(first_trip, trips, 1, unroll=1):
                    if t > Int32(0):
                        relayed, relay_in_consumer = self._consume_relay(
                            relay_in_consumer, sMaxRelay, wg
                        )
                    if wg != Int32(0):
                        if t + Int32(1) == trips:
                            # That was this unit's last relay01 read (trip zero's
                            # was consumed with the pager record): release group
                            # 0's next-unit relay01 write (see unit end).
                            self.relay_tile_barrier.arrive()
                    g_base = cute.arch.fmax(running, relayed)
                    # Group 1 owns the odd steps; its last trip has none when
                    # the step count is even. Group 0 publishes every step,
                    # group 1 all but its last.
                    if t * Int32(2) + wg < n_block_steps:
                        do_pub = Int32(1)
                        if wg != Int32(0):
                            if t + Int32(1) == trips:
                                do_pub = Int32(0)
                        (
                            running,
                            row_sum,
                            mma_s_consumer,
                            relay_out_producer,
                            p_ready_producer,
                        ) = self.softmax_step(
                            wg,
                            wg,
                            (
                                g_base,
                                running,
                                row_sum,
                                scale_softmax_log2,
                                margin_score,
                                do_pub,
                            ),
                            (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                            (
                                mma_s_consumer,
                                stats_handle,
                                relay_out_producer,
                                p_ready_producer,
                            ),
                            False,
                        )
                        stats_handle = s_corr_producer.acquire_and_advance()

                # Unit end: publish this group's final (m_g, sum_g).
                sum_handle = sum_producer.acquire_and_advance()
                sFinalStats[wg, thread_idx, 0] = running
                sFinalStats[wg, thread_idx, 1] = row_sum
                cute.arch.fence_view_async_shared()
                sum_handle.commit()
                # Group 1 arrives right after its last relay01 read of the unit,
                # ahead of its final step; group 0 waits here so its first
                # relay01 write of the next unit cannot overwrite that payload,
                # but its next-unit step zero does not wait for group 1's
                # final step to finish.
                if wg == Int32(0):
                    self.relay_tile_barrier.arrive_and_wait()
                flat_tile_idx += flat_tile_stride
                sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                    self.sparse_work_stages - 1
                )
        # End-of-schedule: the MMA published one extra stage per pipe, and
        # this role holds one pre-acquired stats slot - flush it so the
        # correction role can drain and both tails balance.
        stats_handle.commit()
        if cutlass.const_expr(self.use_clc):
            # Group 0 took the MMA's end-of-schedule S0 publish as its end
            # record; group 1 drains the S1 one.
            if wg != Int32(0):
                tail_s_handle = mma_s_consumer.wait_and_advance()
                tail_s_handle.release()
        else:
            tail_s_handle = mma_s_consumer.wait_and_advance()
            tail_s_handle.release()
        s_corr_producer.tail()
        self.tmem_alloc_barrier.arrive()

    @cute.jit
    def _mask_scores_suffix(
        self,
        tStS: cute.Tensor,
        tScS: cute.Tensor,
        sSparseMaskMeta: cute.Tensor,
        s_stage: Int32,
        thread_idx: Int32,
        warp_idx: Int32,
    ) -> None:
        # Step zero's live columns form a prefix whenever every live entry of
        # the step is mapped: the pager rotates the final step there, so its
        # full blocks come first, then the local block (live tokens first),
        # then padding. Then the mask is "columns >= live are -inf", written
        # with plain TMEM stores over the dead suffix only: no load, no
        # select, and the step's load-reduce max and exp train see exactly
        # the scores the load-select-store round trip would leave. Any other
        # mask takes that round trip. The mask is per row, so every branch
        # here is uniform over the CTA.
        live = Int32(0)
        for chunk in cutlass.range_constexpr(self.sparse_mask_chunks):
            live = live + Int32(cute.arch.popc(sSparseMaskMeta[Int32(chunk)]))
        is_prefix = Int32(1)
        for chunk in cutlass.range_constexpr(self.sparse_mask_chunks):
            chunk_live = cutlass.min(
                cutlass.max(live - Int32(chunk * 32), Int32(0)), Int32(32)
            )
            # (1 << 32) is out of range: a full chunk takes the all-ones word.
            low_bits = (Uint32(1) << Uint32(chunk_live & Int32(31))) - Uint32(1)
            expected = low_bits if chunk_live < Int32(32) else Uint32(0xFFFFFFFF)
            is_prefix = (
                is_prefix if sSparseMaskMeta[Int32(chunk)] == expected else Int32(0)
            )
        if is_prefix != Int32(0):
            if live < Int32(self.mma_tiler_qk[1]):
                tStS_slice = tStS[(None, None), 0, 0, s_stage]
                # This warp's TMEM lane quarter (bits 16+) of the S stage.
                taddr_base = tStS_slice.iterator.toint() + (
                    (warp_idx % Int32(4)) * Int32(32 << 16)
                )
                neg_inf = Int32(-8388608)  # 0xFF800000: FP32 -inf
                col = live
                # Align the first dead column up to 16 with naturally aligned
                # stores, then fill whole 16-column groups.
                for width in cutlass.range_constexpr(4):
                    if (col & Int32(1 << width)) != Int32(0):
                        _tmem_st_fill(taddr_base + col, neg_inf, 1 << width)
                        col = col + Int32(1 << width)
                full_groups = (Int32(self.mma_tiler_qk[1]) - col) // Int32(16)
                for group in cutlass.range(full_groups, unroll=1):
                    _tmem_st_fill(taddr_base + col + group * Int32(16), neg_inf, 16)
                cute.arch.fence_view_async_tmem_store()
        else:
            self._mask_scores_in_tmem(
                tStS, tScS, sSparseMaskMeta, s_stage, thread_idx
            )

    @cute.jit
    def _mask_scores_in_tmem(
        self,
        tStS: cute.Tensor,
        tScS: cute.Tensor,
        sSparseMaskMeta: cute.Tensor,
        s_stage: Int32,
        thread_idx: Int32,
    ) -> None:
        # Step zero's score mask applied to its S stage itself: masked
        # columns become -inf in TMEM, so the step's load-reduce max is the
        # masked row max and its exp train yields exact zeros there.
        tStS_slice = tStS[(None, None), 0, 0, s_stage]
        tScS_slice = tScS[(None, None), 0, 0]
        # A full TopK puts the local block in the last slot of step zero, so
        # only the last 32-column mask chunk can hold cleared columns (none
        # when the final step is full); such a step round-trips that chunk
        # alone. Any other mask takes the whole tile. The mask words are the
        # same for every row of the tile: both tests are warp-uniform.
        lead_live = Int32(1)
        for chunk in cutlass.range_constexpr(self.sparse_mask_chunks - 1):
            lead_live = (
                lead_live
                if sSparseMaskMeta[Int32(chunk)] == Uint32(0xFFFFFFFF)
                else Int32(0)
            )
        lead_live = cute.arch.make_warp_uniform(lead_live)
        last_chunk: cutlass.Constexpr[int] = self.sparse_mask_chunks - 1
        if lead_live != Int32(0):
            last_dirty = cute.arch.make_warp_uniform(
                Int32(0)
                if sSparseMaskMeta[Int32(last_chunk)] == Uint32(0xFFFFFFFF)
                else Int32(1)
            )
            if last_dirty != Int32(0):
                chunk_cols: cutlass.Constexpr[int] = 32
                chunk_layout = cute.composition(
                    tStS_slice.layout,
                    cute.make_layout((tStS_slice.shape[0], chunk_cols)),
                )
                c_chunk_layout = cute.composition(
                    tScS_slice.layout,
                    cute.make_layout((tScS_slice.shape[0], chunk_cols)),
                )
                tS_chunk = cute.make_tensor(
                    tStS_slice.iterator + last_chunk * chunk_cols, chunk_layout
                )
                cS_chunk = cute.make_tensor(tScS_slice.iterator, c_chunk_layout)
                chunk_load_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(chunk_cols)),
                    self.qk_acc_dtype,
                )
                chunk_tiled_load = tcgen05.make_tmem_copy(chunk_load_atom, tS_chunk)
                chunk_thr_load = chunk_tiled_load.get_slice(thread_idx)
                chunk_store_atom = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(chunk_cols)),
                    self.qk_acc_dtype,
                )
                chunk_tiled_store = tcgen05.make_tmem_copy(chunk_store_atom, tS_chunk)
                chunk_thr_store = chunk_tiled_store.get_slice(thread_idx)
                rS_chunk = cute.make_rmem_tensor(
                    chunk_thr_load.partition_D(cS_chunk).shape, self.qk_acc_dtype
                )
                cute.copy(
                    chunk_tiled_load, chunk_thr_load.partition_S(tS_chunk), rS_chunk
                )
                cute.arch.fence_view_async_tmem_load()
                mask_r2p_lambda(
                    rS_chunk,
                    lambda _c: sSparseMaskMeta[Int32(last_chunk)],
                    rank1=True,
                )
                cute.copy(
                    chunk_tiled_store, rS_chunk, chunk_thr_store.partition_D(tS_chunk)
                )
                cute.arch.fence_view_async_tmem_store()
        else:
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(
                    tcgen05.Repetition(self.softmax_tmem_load_repetition)
                ),
                self.qk_acc_dtype,
            )
            tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS_slice)
            thr_load = tmem_tiled_load.get_slice(thread_idx)
            tmem_store_atom = cute.make_copy_atom(
                tcgen05.St32x32bOp(
                    tcgen05.Repetition(self.softmax_tmem_load_repetition)
                ),
                self.qk_acc_dtype,
            )
            tmem_tiled_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_slice)
            thr_store = tmem_tiled_store.get_slice(thread_idx)
            tTMEM_LOADtS = thr_load.partition_S(tStS_slice)
            tTMEM_LOADcS = thr_load.partition_D(tScS_slice)
            tTMEM_STOREtS = thr_store.partition_D(tStS_slice)
            rS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
            cute.copy(tmem_tiled_load, tTMEM_LOADtS, rS)
            cute.arch.fence_view_async_tmem_load()
            mask_r2p_lambda(
                rS,
                lambda chunk: sSparseMaskMeta[Int32(chunk)],
                rank1=True,
            )
            cute.copy(tmem_tiled_store, rS, tTMEM_STOREtS)
            cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def store_p_range(
        self,
        thread_idx: Int32,
        tStS_slice: cute.Tensor,
        tScS_slice: cute.Tensor,
        p_iterator,
        p_rmem_word_iterator,
        start_col: cutlass.Constexpr[int],
        num_cols: cutlass.Constexpr[int],
    ) -> None:
        # Store a contiguous packed-E4M3 P range in TMEM-column units.
        p_range_layout = cute.composition(
            tStS_slice.layout,
            cute.make_layout((tStS_slice.shape[0], num_cols)),
        )
        tP_range = cute.make_tensor(
            p_iterator + start_col,
            p_range_layout,
        )
        c_range_layout = cute.composition(
            tScS_slice.layout,
            cute.make_layout((tScS_slice.shape[0], num_cols)),
        )
        cP_range = cute.make_tensor(tScS_slice.iterator, c_range_layout)
        # Match the TMEM store atom to the contiguous packed-P range.
        store_rep = num_cols
        store_atom = cute.make_copy_atom(
            tcgen05.St32x32bOp(tcgen05.Repetition(store_rep)),
            self.qk_acc_dtype,
        )
        tiled_store = tcgen05.make_tmem_copy(store_atom, tP_range)
        thr_store = tiled_store.get_slice(thread_idx)
        tP_dst = thr_store.partition_D(tP_range)
        cP_src = thr_store.partition_S(cP_range)
        rP_src = cute.make_tensor(
            p_rmem_word_iterator + start_col,
            cP_src.shape,
        )
        cute.copy(tiled_store, rP_src, tP_dst)

    @cute.jit
    def softmax_step(
        self,
        wg: Int32,
        s_stage: Int32,
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        apply_score_mask: cutlass.Constexpr[bool],
    ) -> Tuple[
        Float32,
        Float32,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
    ]:
        # Normal steps acquire their score stage inside this unconditional
        # helper. Step zero can acquire once in the role, inspect pager
        # metadata, then call the same core as the masked step.
        (
            mma_s_consumer,
            stats_handle,
            relay_out_producer,
            p_ready_producer,
        ) = pipeline_args
        s_handle = mma_s_consumer.wait_and_advance()
        return self._softmax_step_with_handle(
            wg,
            s_stage,
            value_args,
            tensor_args,
            (
                mma_s_consumer,
                stats_handle,
                relay_out_producer,
                p_ready_producer,
                s_handle,
            ),
            apply_score_mask,
        )

    @cute.jit
    def _softmax_step_with_handle(
        self,
        wg: Int32,
        s_stage: Int32,
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        apply_score_mask: cutlass.Constexpr[bool],
    ) -> Tuple[
        Float32,
        Float32,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
    ]:
        # One owned step of a softmax group (its scores in TMEM S stage
        # s_stage; group-owned pipes and shared slots by wg). Lazy-rebase online
        # softmax over the coupled global max chain: g_base is the previous
        # step's published max (own running or the other group's relay, maxed
        # in the role); the max only moves when this tile exceeds g_base by
        # the rebase margin, so the correction group's O rescale is a no-op
        # almost every step. P is quantized with the shrunk e4m3 bias
        # (log2(448) - margin) so a stale max never overflows. Stats
        # (g_base - new_max) goes to this group's shared stats ring; the
        # group's own row_sum is rescaled from its own previous reference.
        # S is released after the P store (implicit P-ready).
        (
            g_base,
            own_running,
            row_sum,
            scale_softmax_log2,
            margin_score,
            do_publish,
        ) = value_args
        (
            tStS,
            tScS,
            sSparseMaskMeta,
            sMaxRelay,
            sCorrDelta,
        ) = tensor_args
        (
            mma_s_consumer,
            stats_handle,
            relay_out_producer,
            p_ready_producer,
            s_handle,
        ) = pipeline_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        tStS_slice = tStS[(None, None), 0, 0, s_stage]
        tScS_slice = tScS[(None, None), 0, 0]
        if cutlass.const_expr(self.use_tmem_load_reduce and not apply_score_mask):
            # Full score tiles need both the 128 values and their row max.
            # LdRed returns one maximum per 32-column chunk alongside the
            # ordinary TMEM load, deleting the four serial max scans below.
            tmem_load_reduce_atom = cute.make_copy_atom(
                tcgen05.LdRed32x32bOp(
                    tcgen05.Repetition(self.tmem_load_reduce_repetition)
                ),
                self.qk_acc_dtype,
            )
            tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_reduce_atom, tStS_slice)
            thr_load = tmem_tiled_load.get_slice(thread_idx)
            tTMEM_LOADtS = thr_load.partition_S(tStS_slice)
            tTMEM_LOADcS = thr_load.partition_D(tScS_slice)
            tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
            # Derive the reduction-result profile from the tiled copy;
            # this is the SM103 CUTLASS/TRT-LLM Rep64 convention.
            tTMEM_LOADrMax = cute.make_rmem_tensor(
                cute.make_layout(
                    (
                        1,
                        tTMEM_LOADcS.shape[1],
                        tTMEM_LOADcS.shape[2],
                    )
                ),
                self.qk_acc_dtype,
            )
            cute.copy(
                tmem_tiled_load,
                tTMEM_LOADtS,
                (tTMEM_LOADrS, tTMEM_LOADrMax),
            )
        else:
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(
                    tcgen05.Repetition(self.softmax_tmem_load_repetition)
                ),
                self.qk_acc_dtype,
            )
            tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS_slice)
            thr_load = tmem_tiled_load.get_slice(thread_idx)
            tTMEM_LOADtS = thr_load.partition_S(tStS_slice)
            tTMEM_LOADcS = thr_load.partition_D(tScS_slice)
            tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
            cute.copy(tmem_tiled_load, tTMEM_LOADtS, tTMEM_LOADrS)
        cute.arch.fence_view_async_tmem_load()
        if cutlass.const_expr(apply_score_mask):
            # The page warp rotated the only partially visible step to step
            # zero, so the masked step reads the tile's single 4-chunk mask.
            mask_r2p_lambda(
                tTMEM_LOADrS,
                lambda chunk: sSparseMaskMeta[Int32(chunk)],
                rank1=True,
            )
        if cutlass.const_expr(self.use_tmem_load_reduce and not apply_score_mask):
            tile_max = cute.arch.fmax(tTMEM_LOADrMax[0, 0, 0], tTMEM_LOADrMax[0, 0, 1])
        else:
            max_frg_tile = cute.size(tTMEM_LOADrS) // 4
            tTMEM_LOADrS_max = cute.logical_divide(
                tTMEM_LOADrS,
                cute.make_layout(max_frg_tile),
            )
            # The register reduction uses Blackwell's three-source
            # max to halve the serial comparison train.  Keep four
            # independent chains so the compiler can issue them in
            # parallel, then merge with one binary and one ternary max.
            tile_max_0 = fmax(tTMEM_LOADrS_max[0, 0], tTMEM_LOADrS_max[1, 0])
            tile_max_1 = fmax(tTMEM_LOADrS_max[0, 1], tTMEM_LOADrS_max[1, 1])
            tile_max_2 = fmax(tTMEM_LOADrS_max[0, 2], tTMEM_LOADrS_max[1, 2])
            tile_max_3 = fmax(tTMEM_LOADrS_max[0, 3], tTMEM_LOADrS_max[1, 3])
            for j in cutlass.range_constexpr(
                2, cute.size(tTMEM_LOADrS_max, mode=[0]), 2
            ):
                tile_max_0 = fmax(
                    tile_max_0,
                    tTMEM_LOADrS_max[j, 0],
                    tTMEM_LOADrS_max[j + 1, 0],
                )
                tile_max_1 = fmax(
                    tile_max_1,
                    tTMEM_LOADrS_max[j, 1],
                    tTMEM_LOADrS_max[j + 1, 1],
                )
                tile_max_2 = fmax(
                    tile_max_2,
                    tTMEM_LOADrS_max[j, 2],
                    tTMEM_LOADrS_max[j + 1, 2],
                )
                tile_max_3 = fmax(
                    tile_max_3,
                    tTMEM_LOADrS_max[j, 3],
                    tTMEM_LOADrS_max[j + 1, 3],
                )
            tile_max_0 = fmax(tile_max_0, tile_max_1)
            tile_max = fmax(tile_max_0, tile_max_2, tile_max_3)
        # Lazy rebase: the chain only moves on a real excursion.
        new_max = tile_max if tile_max > g_base + margin_score else g_base

        # Publish the correction delta through a two-deep shared ring, plus
        # the optional running-max publication. Both are generic SMEM words
        # read only by generic loads of other warps after their mbarrier
        # acquire, so the release semantics of the mbarrier arrivals below
        # order them; no async-proxy fence sits on the critical path.
        sCorrDelta[wg, stats_handle.index, thread_idx] = g_base - new_max
        if do_publish != 0:
            sMaxRelay[wg, thread_idx] = new_max
        stats_handle.commit()
        if do_publish != 0:
            relay_out_producer.commit()
            relay_out_producer.advance()

        scale = scale_softmax_log2
        max_offset = Float32(self.p_log2_bias)
        minus_row_max_scale = (0.0 - new_max) * scale + max_offset
        ex2_frg_tile = 32
        ex2_frg_cnt = cute.size(tTMEM_LOADrS) // ex2_frg_tile
        tTMEM_LOADrS_ex2 = cute.logical_divide(
            tTMEM_LOADrS, cute.make_layout(ex2_frg_tile)
        )
        # The reference protocol acquires a full+empty slot. The one-way
        # protocol only publishes full events, so it has no producer-side
        # acquire and removes the midpoint tcgen05.commit entirely.
        stream_p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
        # Fold the denominator while each exp2 fragment is hot. Four packed
        # chains keep the reduction depth while each 32-score fragment dies
        # as soon as it has been packed.
        exp_args = (
            tTMEM_LOADrS_ex2,
            ex2_frg_tile,
            ex2_frg_cnt,
            scale,
            minus_row_max_scale,
            thread_idx,
            tStS_slice,
            tScS_slice,
            stream_p_iterator,
            sSparseMaskMeta,
        )
        # Defined ahead of the staged branch below (each branch rebinds them).
        local_row_sum_0 = (Float32(0.0), Float32(0.0))
        local_row_sum_1 = (Float32(0.0), Float32(0.0))
        local_row_sum_2 = (Float32(0.0), Float32(0.0))
        local_row_sum_3 = (Float32(0.0), Float32(0.0))
        if cutlass.const_expr(apply_score_mask):
            # The masked step's 32-column chunks are its score-mask chunks. A
            # chunk with an empty mask holds only padding or invisible slots:
            # every score is -inf, every exp2 exactly 0, its packed E4M3 words
            # zero, and it adds nothing to the row sum. The live slots of a
            # masked step are a prefix (padding follows the last live entry),
            # so the train runs straight-line over the chunks up to the last
            # one with a live column and only stores zero words past it; a
            # chunk without live columns before that point still runs the
            # train (exact zeros either way). Four live chunks take the
            # unchanged fused train. One warp-uniform dispatch per tile.
            live_chunks = Int32(0)
            for chunk in cutlass.range_constexpr(self.sparse_mask_chunks):
                live_chunks = (
                    Int32(chunk + 1)
                    if sSparseMaskMeta[Int32(chunk)] != Uint32(0)
                    else live_chunks
                )
            if live_chunks == Int32(4):
                (
                    local_row_sum_0,
                    local_row_sum_1,
                    local_row_sum_2,
                    local_row_sum_3,
                    p_ready_producer,
                ) = self._exp_store_p_prefix(exp_args, p_ready_producer, 4)
            elif live_chunks == Int32(3):
                (
                    local_row_sum_0,
                    local_row_sum_1,
                    local_row_sum_2,
                    local_row_sum_3,
                    p_ready_producer,
                ) = self._exp_store_p_prefix(exp_args, p_ready_producer, 3)
            elif live_chunks == Int32(2):
                (
                    local_row_sum_0,
                    local_row_sum_1,
                    local_row_sum_2,
                    local_row_sum_3,
                    p_ready_producer,
                ) = self._exp_store_p_prefix(exp_args, p_ready_producer, 2)
            elif live_chunks == Int32(1):
                (
                    local_row_sum_0,
                    local_row_sum_1,
                    local_row_sum_2,
                    local_row_sum_3,
                    p_ready_producer,
                ) = self._exp_store_p_prefix(exp_args, p_ready_producer, 1)
            else:
                (
                    local_row_sum_0,
                    local_row_sum_1,
                    local_row_sum_2,
                    local_row_sum_3,
                    p_ready_producer,
                ) = self._exp_store_p_prefix(exp_args, p_ready_producer, 0)
        else:
            (
                local_row_sum_0,
                local_row_sum_1,
                local_row_sum_2,
                local_row_sum_3,
                p_ready_producer,
            ) = self._exp_store_p(exp_args, p_ready_producer)
        # The second half's stores must land before S (and P) is released.
        cute.arch.fence_view_async_tmem_store()
        # Full S ownership remains protected until the second half lands.
        s_handle.release()
        # Own row_sum rescale from the group's own previous reference.
        own_corr = cute.math.exp2(
            scale_softmax_log2 * (own_running - new_max), fastmath=True
        )
        row_sum *= own_corr
        local_row_sum_0 = cute.arch.add_packed_f32x2(local_row_sum_0, local_row_sum_1)
        local_row_sum_2 = cute.arch.add_packed_f32x2(local_row_sum_2, local_row_sum_3)
        local_row_sum_0 = cute.arch.add_packed_f32x2(local_row_sum_0, local_row_sum_2)
        row_sum += local_row_sum_0[0] + local_row_sum_0[1]
        return (
            new_max,
            row_sum,
            mma_s_consumer,
            relay_out_producer,
            p_ready_producer,
        )

    @cute.jit
    def _exp_store_p_prefix(
        self,
        exp_args: Tuple,
        p_ready_producer: pipeline.PipelineProducer,
        live_chunks: cutlass.Constexpr[int],
    ) -> Tuple:
        # The fused exp train of _exp_store_p over the first live_chunks
        # 32-column chunks; the chunks past them hold no live column, so they
        # store zero E4M3 words and add nothing to the row sum. Straight-line
        # code for every live_chunks (no per-chunk branch).
        (
            tTMEM_LOADrS_ex2,
            ex2_frg_tile,
            ex2_frg_cnt,
            scale,
            minus_row_max_scale,
            thread_idx,
            tStS_slice,
            tScS_slice,
            stream_p_iterator,
            sSparseMaskMeta,
        ) = exp_args
        assert ex2_frg_tile == self.n_block_size // self.sparse_mask_chunks
        local_row_sum_0 = (Float32(0.0), Float32(0.0))
        local_row_sum_1 = (Float32(0.0), Float32(0.0))
        local_row_sum_2 = (Float32(0.0), Float32(0.0))
        local_row_sum_3 = (Float32(0.0), Float32(0.0))
        for j in cutlass.range_constexpr(ex2_frg_cnt):
            # Recast before the fused loop so each eight-score group can be
            # reduced, packed, and retired before the next one is transformed.
            p_word = cute.recast_tensor(tTMEM_LOADrS_ex2[None, j], Int32)
            if cutlass.const_expr(j < live_chunks):
                for k in cutlass.range_constexpr(0, ex2_frg_tile, 8):
                    for kk in cutlass.range_constexpr(0, 8, 2):
                        idx = k + kk
                        (
                            tTMEM_LOADrS_ex2[idx, j],
                            tTMEM_LOADrS_ex2[idx + 1, j],
                        ) = cute.arch.fma_packed_f32x2(
                            (
                                tTMEM_LOADrS_ex2[idx, j],
                                tTMEM_LOADrS_ex2[idx + 1, j],
                            ),
                            (scale, scale),
                            (minus_row_max_scale, minus_row_max_scale),
                        )
                        tTMEM_LOADrS_ex2[idx, j] = cute.math.exp2(
                            tTMEM_LOADrS_ex2[idx, j], fastmath=True
                        )
                        tTMEM_LOADrS_ex2[idx + 1, j] = cute.math.exp2(
                            tTMEM_LOADrS_ex2[idx + 1, j], fastmath=True
                        )
                    local_row_sum_0 = cute.arch.add_packed_f32x2(
                        local_row_sum_0,
                        (tTMEM_LOADrS_ex2[k + 0, j], tTMEM_LOADrS_ex2[k + 1, j]),
                    )
                    local_row_sum_1 = cute.arch.add_packed_f32x2(
                        local_row_sum_1,
                        (tTMEM_LOADrS_ex2[k + 2, j], tTMEM_LOADrS_ex2[k + 3, j]),
                    )
                    local_row_sum_2 = cute.arch.add_packed_f32x2(
                        local_row_sum_2,
                        (tTMEM_LOADrS_ex2[k + 4, j], tTMEM_LOADrS_ex2[k + 5, j]),
                    )
                    local_row_sum_3 = cute.arch.add_packed_f32x2(
                        local_row_sum_3,
                        (tTMEM_LOADrS_ex2[k + 6, j], tTMEM_LOADrS_ex2[k + 7, j]),
                    )
                    word = k // 4
                    p_word[word] = cvt_fp8x4_e4m3_f32(
                        tTMEM_LOADrS_ex2[k + 0, j],
                        tTMEM_LOADrS_ex2[k + 1, j],
                        tTMEM_LOADrS_ex2[k + 2, j],
                        tTMEM_LOADrS_ex2[k + 3, j],
                    )
                    p_word[word + 1] = cvt_fp8x4_e4m3_f32(
                        tTMEM_LOADrS_ex2[k + 4, j],
                        tTMEM_LOADrS_ex2[k + 5, j],
                        tTMEM_LOADrS_ex2[k + 6, j],
                        tTMEM_LOADrS_ex2[k + 7, j],
                    )
            else:
                for w in cutlass.range_constexpr(ex2_frg_tile // 4):
                    p_word[w] = Int32(0)
            # Same streamed P stores and K64 midpoint handoff as _exp_store_p.
            if cutlass.const_expr(j == self.pv_stream_split_k // ex2_frg_tile):
                cute.arch.fence_view_async_tmem_store()
                p_ready_producer.commit()
                p_ready_producer.advance()
            self.store_p_range(
                thread_idx,
                tStS_slice,
                tScS_slice,
                stream_p_iterator + j * (ex2_frg_tile // 4),
                tTMEM_LOADrS_ex2[None, j].iterator,
                0,
                ex2_frg_tile // 4,
            )
        return (
            local_row_sum_0,
            local_row_sum_1,
            local_row_sum_2,
            local_row_sum_3,
            p_ready_producer,
        )

    @cute.jit
    def _exp_store_p(
        self,
        exp_args: Tuple,
        p_ready_producer: pipeline.PipelineProducer,
    ) -> Tuple:
        # exp2, row-sum folding, E4M3 packing and the streamed TMEM P stores
        # of one score tile (see _softmax_step_with_handle).
        (
            tTMEM_LOADrS_ex2,
            ex2_frg_tile,
            ex2_frg_cnt,
            scale,
            minus_row_max_scale,
            thread_idx,
            tStS_slice,
            tScS_slice,
            stream_p_iterator,
            sSparseMaskMeta,
        ) = exp_args
        local_row_sum_0 = (0.0, 0.0)
        local_row_sum_1 = (0.0, 0.0)
        local_row_sum_2 = (0.0, 0.0)
        local_row_sum_3 = (0.0, 0.0)
        for j in cutlass.range_constexpr(ex2_frg_cnt):
            # Recast before the fused loop so each eight-score group can be
            # reduced, packed, and retired before the next one is transformed.
            p_word = cute.recast_tensor(tTMEM_LOADrS_ex2[None, j], Int32)
            for k in cutlass.range_constexpr(0, ex2_frg_tile, 8):
                for kk in cutlass.range_constexpr(0, 8, 2):
                    idx = k + kk
                    (
                        tTMEM_LOADrS_ex2[idx, j],
                        tTMEM_LOADrS_ex2[idx + 1, j],
                    ) = cute.arch.fma_packed_f32x2(
                        (
                            tTMEM_LOADrS_ex2[idx, j],
                            tTMEM_LOADrS_ex2[idx + 1, j],
                        ),
                        (scale, scale),
                        (minus_row_max_scale, minus_row_max_scale),
                    )
                    tTMEM_LOADrS_ex2[idx, j] = cute.math.exp2(
                        tTMEM_LOADrS_ex2[idx, j], fastmath=True
                    )
                    tTMEM_LOADrS_ex2[idx + 1, j] = cute.math.exp2(
                        tTMEM_LOADrS_ex2[idx + 1, j], fastmath=True
                    )
                local_row_sum_0 = cute.arch.add_packed_f32x2(
                    local_row_sum_0,
                    (tTMEM_LOADrS_ex2[k + 0, j], tTMEM_LOADrS_ex2[k + 1, j]),
                )
                local_row_sum_1 = cute.arch.add_packed_f32x2(
                    local_row_sum_1,
                    (tTMEM_LOADrS_ex2[k + 2, j], tTMEM_LOADrS_ex2[k + 3, j]),
                )
                local_row_sum_2 = cute.arch.add_packed_f32x2(
                    local_row_sum_2,
                    (tTMEM_LOADrS_ex2[k + 4, j], tTMEM_LOADrS_ex2[k + 5, j]),
                )
                local_row_sum_3 = cute.arch.add_packed_f32x2(
                    local_row_sum_3,
                    (tTMEM_LOADrS_ex2[k + 6, j], tTMEM_LOADrS_ex2[k + 7, j]),
                )
                word = k // 4
                p_word[word] = cvt_fp8x4_e4m3_f32(
                    tTMEM_LOADrS_ex2[k + 0, j],
                    tTMEM_LOADrS_ex2[k + 1, j],
                    tTMEM_LOADrS_ex2[k + 2, j],
                    tTMEM_LOADrS_ex2[k + 3, j],
                )
                p_word[word + 1] = cvt_fp8x4_e4m3_f32(
                    tTMEM_LOADrS_ex2[k + 4, j],
                    tTMEM_LOADrS_ex2[k + 5, j],
                    tTMEM_LOADrS_ex2[k + 6, j],
                    tTMEM_LOADrS_ex2[k + 7, j],
                )
            # One score fragment is exactly K32 = eight packed TMEM columns,
            # stored as soon as it is packed. The K64 midpoint drain
            # (wait::st, then P-ready) sits after the NEXT fragment's exp
            # train, so the first half's stores retire behind that work
            # instead of stalling the warp; the next fragment's store is
            # issued after the commit and retires behind the last exp train.
            if cutlass.const_expr(j == self.pv_stream_split_k // ex2_frg_tile):
                cute.arch.fence_view_async_tmem_store()
                p_ready_producer.commit()
                p_ready_producer.advance()
            self.store_p_range(
                thread_idx,
                tStS_slice,
                tScS_slice,
                stream_p_iterator + j * (ex2_frg_tile // 4),
                tTMEM_LOADrS_ex2[None, j].iterator,
                0,
                ex2_frg_tile // 4,
            )
        return (
            local_row_sum_0,
            local_row_sum_1,
            local_row_sum_2,
            local_row_sum_3,
            p_ready_producer,
        )

    @cute.jit
    def rescale_o_rmw(
        self,
        scale: Float32,
        thread_idx,
        tOtO_staged: cute.Tensor,
        cO_staged: cute.Tensor,
        epi_tile: cute.Tile,
    ) -> None:
        for iter in cutlass.range(self.iterations_pv, unroll_full=True):
            tOtO = tOtO_staged[(None, None), 0, 0, iter]
            cO = cO_staged[None, None, iter]
            tOtO_epi = cute.zipped_divide(tOtO, epi_tile)
            cO_epi = cute.zipped_divide(cO, epi_tile)
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(16)),
                self.pv_acc_dtype,
            )
            tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_atom, tOtO_epi)
            thr_load = tmem_tiled_load.get_slice(thread_idx)
            tmem_store_atom = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(16)),
                self.pv_acc_dtype,
            )
            tmem_store_atom = tcgen05.make_tmem_copy(tmem_store_atom, tOtO_epi)
            thr_store = tmem_store_atom.get_slice(thread_idx)
            tTMEM_LOADtO = thr_load.partition_S(tOtO_epi)
            tTMEM_LOADcO = thr_load.partition_D(cO_epi)
            tTMEM_STOREtO = thr_store.partition_D(tOtO_epi)
            iter_num = cute.size(tTMEM_LOADtO, mode=[1])
            tTMrO = cute.make_rmem_tensor(
                tTMEM_LOADcO[None, 0, 0].shape,
                self.pv_acc_dtype,
            )
            for i in cutlass.range(0, iter_num, unroll_full=True):
                cute.copy(
                    tmem_tiled_load,
                    tTMEM_LOADtO[None, i, 0],
                    tTMrO,
                )
                for j in cutlass.range(
                    0, cute.size(tTMrO, mode=[0]), 2, unroll_full=True
                ):
                    tTMrO[j], tTMrO[j + 1] = cute.arch.mul_packed_f32x2(
                        (tTMrO[j], tTMrO[j + 1]),
                        (scale, scale),
                    )
                cute.copy(
                    tmem_store_atom,
                    tTMrO,
                    tTMEM_STOREtO[None, i, 0],
                )
        cute.arch.fence_view_async_tmem_store()
