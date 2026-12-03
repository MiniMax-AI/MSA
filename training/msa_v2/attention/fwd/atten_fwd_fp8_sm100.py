"""TP1 Q8KV8 sparse-attention prefill kernel for SM100/SM103.

Q, K, V, and the probability MMA operand use E4M3; QK/PV and online-softmax
state use FP32. The variable-length GQA-128 kernel has Dqk=256, Dv=192, BF16
output, optional FP32 LSE, and an optional FP32 nonlocal LSE that excludes
each query's current causal block.
"""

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
from cutlass.cute.typing import Float32, Int32, Int64
import cuda.bindings.driver as cuda

from msa_v2._common import copy_utils
from msa_v2._common.barrier import named_barrier_sync_unaligned
from msa_v2._common.mask import mask_r2p_lambda
from msa_v2._common.named_barrier import NamedBarrierFwdSm100
from msa_v2._common.tile_scheduler import (
    SM100_TMEM_CAPACITY_COLUMNS,
    ClcState,
    SchedulingMode,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
    make_sm100_thread_cooperative_group as make_thread_cooperative_group,
)
from msa_v2._common.utils import (
    cvt_fp8x4_e4m3_f32,
    fmax,
    fmax_reduce,
    lse_from_stats,
    merge_stats,
)

CLC_RESPONSE_WORDS = 4
NONLOCAL_P_REUSE_MAX_LOG2 = 64.0
# A step's nonlocal columns keep the shared P reference while their max is
# within NONLOCAL_P_REUSE_MAX_LOG2 of it; farther behind, FP32 P could flush
# them, so they switch to their own max placed at NONLOCAL_DOMINATED_P_LOG2.
# Their original P is below 2^-60 and E4M3 rounds everything below 2^-10 to
# zero, so the packed P (and O) are unchanged while the FP32 nonlocal sum
# stays exact. The 2^-60 bound follows from NONLOCAL_P_REUSE_MAX_LOG2 = 64
# and the P bias; changing either must keep it below the E4M3 flush point.
NONLOCAL_DOMINATED_P_LOG2 = -11.0

# Pager work-record fields in sSparseMaskedSteps: (step count, global Q row)
# plus, for the nonlocal LSE, the current block's step (-1 when it is not
# selected) and the count of leading nonlocal segments in that step.
WORK_STEP_COUNT = 0
WORK_GLOBAL_Q = 1
WORK_LOCAL_STEP = 2
WORK_NONLOCAL_SEGMENTS = 3

# Per-group fields in sFinalStats: (m_g, sum_g) plus the nonlocal (ref, sum).
STATS_MAX = 0
STATS_SUM = 1
STATS_NL_REF = 2
STATS_NL_SUM = 3

PREFETCH_STEP_COUNT = 0
PREFETCH_GLOBAL_Q = 1
PREFETCH_KV_START = 2


@dataclass
class ClcPrefetchState(ClcState):
    """Keep CLC responses alive while asynchronous warp roles catch up."""

    response_ptr: cute.Pointer
    valid_q_tiles: Int32

    def prefetch_next_work(self, *, loc=None, ip=None):
        self._pipeline.producer_acquire(self._producer_state, loc=loc, ip=ip)
        barrier = self._pipeline.producer_get_barrier(
            self._producer_state, loc=loc, ip=ip
        )
        response_offset = cute.assume(
            self._producer_state.index * Int32(CLC_RESPONSE_WORDS),
            divby=CLC_RESPONSE_WORDS,
        )
        response = self.response_ptr + response_offset
        self.issue_query(barrier, response)
        self._producer_state.advance(loc=loc, ip=ip)

    @cute.jit
    def issue_query(self, barrier: cute.Pointer, response: cute.Pointer):
        with cute.arch.elect_one():
            cute.arch.issue_clc_query(barrier, response)

    def initial_work_tile_info(self):
        work = self._hw_scheduler.initial_work_tile_info()
        return self.bounded_work(work)

    def bounded_work(self, work):
        return utils.WorkTileInfo(
            work.tile_idx,
            work.is_valid_tile & (work.tile_idx[0] < self.valid_q_tiles),
        )

    def advance_to_next_work(self):
        self.consumer_wait()
        work = self.get_current_work()
        self.consumer_release()
        return work

    def get_current_work(self):
        response_offset = cute.assume(
            self._consumer_state.index * Int32(CLC_RESPONSE_WORDS),
            divby=CLC_RESPONSE_WORDS,
        )
        response = self.response_ptr + response_offset
        work = self._hw_scheduler.work_tile_info_from_clc_response(response)
        return self.bounded_work(work)


class SparseAttentionForwardSm100Fp8:
    """Block-contiguous FP8 sparse-attention prefill kernel for SM100/SM103."""

    def __init__(
        self,
        head_dim: int,
        head_dim_v: Optional[int] = None,
        qhead_per_kvhead: int = 128,
        n_block_size: int = 128,
        sparse_block_size: int = 16,
        single_sequence_direct_map: bool = False,
        use_tmem_load_reduce: bool = False,
    ):
        head_dim_v = 192 if head_dim_v is None else head_dim_v
        assert head_dim == 256 and head_dim_v == 192, (
            "SM100 dedicated kernel requires head_dim=256 and head_dim_v=192"
        )
        assert n_block_size == 128, "SM100 pro forward requires tile_n=128"
        assert sparse_block_size == 16, (
            "SM100 FP8 forward requires sparse_block_size=16"
        )
        assert n_block_size % sparse_block_size == 0, (
            "sparse kv block must divide physical tile_n"
        )
        qk_acc_dtype = cutlass.Float32
        pv_acc_dtype = cutlass.Float32
        mma_tiler = (128, n_block_size, head_dim)
        self.qk_acc_dtype = qk_acc_dtype
        self.pv_acc_dtype = pv_acc_dtype
        assert qhead_per_kvhead == 128, (
            "SM100 sparse forward kernel requires qhead_per_kvhead=128"
        )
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
        # for one sequence without a fragment map. False keeps the per-tile
        # batch search over cu_seqlens_q. The rest of the kernel is identical.
        self.single_sequence_direct_map = single_sequence_direct_map
        self.softmax_tmem_load_repetition = 64
        self.tmem_load_reduce_repetition = 64
        self.use_tmem_load_reduce = use_tmem_load_reduce
        self.epilog_tmem_load_repetition = 16
        # Stream the in-place P tile to PV in two chunks. The explicit split is
        # expressed in PV-K elements (64 elements); the first-chunk handoff uses an
        # AsyncUmma pipe, while the S-stage release remains the tail-ready and
        # full-stage ownership handoff.
        self.pv_stream_split_k = 64
        self.pv_stream_ready_events = 1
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
        self.topk_prefetch_stages = 4
        # Match metadata lookahead without tying the pager to tile completion.
        self.sched_stages = self.topk_prefetch_stages
        self.tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS
        self.threads_per_warp = 32
        self.tmem_s_offset = 0
        # The TMEM map is fixed: S stages 0-127/128-255 (stats cols 0-1 and P
        # cols 32-63 alias in place), O 256-447, 448-511 unused.
        self.tmem_o_offset = 256
        self.sparse_meta_stages = 16
        self.sparse_work_stages = 16
        self.sparse_mask_chunks = n_block_size // 32

    def _setup_attributes(self):
        # The page warp reads one int4 of top-k entries per lane and the
        # metadata ring holds one complete 16-step row per tile, so the top-k
        # capacity is pinned to 32 lanes x 4 entries.
        assert (
            self.topk_capacity
            == self.sparse_meta_stages * self.gather_blocks_per_tile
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
        # Epilogue: all 4 correction warps stage sO, then one warp
        # issues a single coalesced TMA bulk store.
        self.epilog_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierFwdSm100.StoreEpilogue),
            num_threads=self.threads_per_warp * 4,
        )
        # Rank 0 alone arms each aggregate Q/KV TMA barrier. Its transaction
        # count is signed, so rank 1 may issue K before that arm; the pending
        # arrival remains the completion gate.
        # Relay01 needs no per-step empty credits: one rendezvous after
        # both softmax groups finish the work tile. SoftmaxStatsW0 is otherwise
        # unused by this FP8 kernel. Each softmax group runs its own inlined
        # copy of softmax_role, so the rendezvous uses the unaligned sync.
        self.relay_tile_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierFwdSm100.SoftmaxStatsW0),
            num_threads=self.threads_per_warp * len(self.softmax_warp_ids),
        )
        # The MMA, softmax and correction roles sync this barrier at their own
        # PCs, so they call named_barrier_sync_unaligned instead of
        # tmem.wait_for_alloc() (an aligned bar.sync); the end-of-kernel arrives
        # plus the allocator warp's single sync stay aligned.
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierFwdSm100.TmemPtr),
            num_threads=self.threads_per_warp
            * (1 + len(self.softmax_warp_ids) + len(self.correction_warp_ids)),
        )
        # Per-SMSP register budget: 208+208+48+48 = 512 exactly. The softmax
        # groups are hot on every step, whereas correction skips its O RMW on
        # the common zero-delta path, so the dynamic register pool is biased
        # toward the score/exp/P-pack critical path at unchanged occupancy.
        self.num_regs_softmax = 208
        self.num_regs_correction = 48
        self.num_regs_other = 48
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
        # FP8 K and V share one physical SMEM tile and one TMA pipeline. Four
        # KV stages leave room for the sO staging tile of the coalesced TMA
        # epilogue.
        self.kv_stage = 4
        self.qk_acc_stage = 2
        # Per-stream stats pipeline depth (2 keeps softmax ahead of correction).
        self.s_corr_stage = 2
        self.mma_corr_stage = 1

    @cute.jit
    def _get_k_start_and_seqlen(
        self,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        batch_idx: Int32,
    ) -> Tuple[Int32, Int32]:
        k_start_idx = (
            batch_idx
            if cutlass.const_expr(mFragmentIndices is None)
            else mFragmentIndices[batch_idx]
        )
        k_start = mCuSeqlensK[k_start_idx]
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
        mNonlocalLSE: Optional[cute.Tensor],
        softmax_scale: Float32,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,
    ):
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

        if cutlass.const_expr(k_rank == 3):
            h_k = mKV.shape[1]
        else:
            raise RuntimeError(f"pro flat KV expects kv rank 3, got rank {k_rank}")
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
        nonlocal_lse = None
        if cutlass.const_expr(mNonlocalLSE is not None):
            if cutlass.const_expr(lse_tensor is None):
                raise RuntimeError("nonlocal LSE requires the full LSE output")
            nonlocal_lse = cute.make_tensor(mNonlocalLSE.iterator, lse_layout)
        self.has_nonlocal_lse = mNonlocalLSE is not None
        # Field layouts: WORK_* and STATS_* at module level; the nonlocal LSE
        # adds the last two fields of each.
        self.work_record_entries = 4 if self.has_nonlocal_lse else 2
        self.final_stats_entries = 4 if self.has_nonlocal_lse else 2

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
        self.scheduling_mode = SchedulingMode.CLC
        # The page warp publishes the step count through the top-k ring and
        # (step count, actual LPT global-Q row) through the work-stage ring;
        # reordered block ids live in sSparseKvMeta.
        self.topk_prefetch_entries = 3
        # The page warp builds each tile's block order into a per-prefetch-
        # stage sSparseKvMeta ring behind the 4-deep prefetch pipeline; the
        # load warp only consumes SMEM and never touches the index tensor.
        self.kv_meta_ring_stages = self.topk_prefetch_stages
        if cutlass.const_expr(d != self.head_dim):
            raise RuntimeError("SM100 pro forward requires QK head_dim=256")
        if cutlass.const_expr(d_v != self.head_dim_v):
            raise RuntimeError(
                "SM100 pro forward O head_dim_v does not match kernel config"
            )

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
            is_persistent=True,
            # Later rows carry longer top-k lists; schedule them first.
            lpt=True,
            cluster_shape_mn=self.cluster_shape_mn,
            use_global_q_direct=True,
            use_single_sequence_direct=self.single_sequence_direct_map,
            # Pipeline credits protect the CLC response until every role
            # consumes it; no CTA-wide barrier is needed between tiles.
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
        if cutlass.const_expr(self.o_dtype != cutlass.BFloat16):
            raise TypeError(f"O dtype must be BF16, got {self.o_dtype}")
        self._setup_attributes()
        # Packed E4M3 P occupies a quarter of the FP32 score columns.
        self.tile_p_like_fp32 = (
            self.mma_tiler_qk[1] // Float32.width * self.q_dtype.width
        )

        cta_group = tcgen05.CtaGroup.ONE
        q_source = tcgen05.OperandSource.SMEM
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
        self.o_tma_tile = (self.block_tiler_pv[0], self.head_dim_v)

        sQ_layout = sm100_utils.make_smem_layout_a(
            tiled_mma_qk,
            self.q_load_tiler,
            self.q_dtype,
            self.q_data_stages,
        )
        # Block-contiguous unified KV stage: the four K64 chunks of one
        # 16-token sparse block sit 512 B apart, so a whole block is 4 KiB of
        # contiguous SMEM and each 8-token half block is one 2-KiB TMA box
        # (16 TMA issues per 128-token stage instead of 32). The QK
        # B-descriptor stays legal (SW64, LBO=512, SBO=2048).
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
        # 8-token rows, K64 chunks); the rest modes enumerate (stage, half
        # block, block). Handing the TMA builder a global tensor pre-split
        # into the same mode order removes its stride-monotonicity
        # coalescing limit: one 2-KiB half block is ONE hardware copy.
        sK_sparse_load_layout = cute.make_composed_layout(
            sK_layout.inner,
            0,
            cute.make_layout(
                (
                    self.k_tile,
                    self.half_block_tokens,
                    self.kv_chunks_per_stage,
                    (
                        self.kv_stage,
                        self.sparse_block_size // self.half_block_tokens,
                        self.gather_blocks_per_tile,
                    ),
                ),
                stride=(
                    1,
                    self.k_tile,
                    self.half_block_tokens * self.k_tile,
                    (
                        self.n_block_size * self.head_dim,
                        self.half_block_tokens * self.head_dim,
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
            tiled_mma_qk,
            self.cluster_layout_vmnk.shape,
        )

        # Sparse TMA load for K and V. They are the same input tensor; one
        # 128-token stage of the unified 256-D KV is one transaction.
        sK_layout_one_stage = cute.select(sK_layout, mode=[0, 1, 2])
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
        tma_atom_K_sparse, tma_tensor_K_sparse = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_load_op,
            k_gather,
            sK_sparse_load_layout,
            (
                self.k_tile,
                self.half_block_tokens,
                self.kv_chunks_per_stage,
            ),
        )
        # Epilogue: swizzled sO staging layout + one-shot TMA bulk store
        # (per-thread strided STGs would waste most of every sector).
        sO_layout = sm100_utils.make_smem_layout_epi(
            self.o_dtype,
            self.o_layout,
            self.o_tma_tile,
            1,
        )
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_O, tma_tensor_O = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op,
            o,
            cute.select(sO_layout, mode=[0, 1]),
            self.o_tma_tile,
        )
        q_copy_size = cute.size_in_bytes(self.q_dtype, sQ_layout_one_stage)
        k_copy_size = cute.size_in_bytes(self.k_dtype, sK_layout_one_stage)
        self.tma_copy_q_bytes = q_copy_size * cute.size(tiled_mma_qk.thr_id.shape)
        self.tma_copy_k_bytes = k_copy_size * cute.size(tiled_mma_qk.thr_id.shape)
        self.k_smem_alloc_bytes = max(
            cute.cosize(sK_layout.outer) * self.k_dtype.width // 8,
            cute.cosize(sK_sparse_load_layout.outer) * self.k_dtype.width // 8,
        )
        self.v_smem_alloc_bytes = (
            cute.cosize(sV_layout.outer) * self.v_dtype.width // 8
        )
        self.kv_smem_alloc_bytes = max(
            self.k_smem_alloc_bytes,
            self.v_smem_alloc_bytes,
        )

        @cute.struct
        class SharedStorage:
            clc_mbar_ptr: cute.struct.Align[
                cute.struct.MemRange[Int64, self.sched_stages * 2], 16
            ]
            clc_response: cute.struct.Align[
                cute.struct.MemRange[Int32, self.sched_stages * CLC_RESPONSE_WORDS], 16
            ]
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
            sFinalStats: cute.struct.MemRange[
                Float32, 2 * 128 * self.final_stats_entries
            ]
            # Per-group correction deltas, double-buffered by the matching
            # stats-pipeline handle index.
            sCorrDelta: cute.struct.MemRange[
                Float32, 2 * self.s_corr_stage * 128
            ]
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
            # Pager-published persistent-work records (WORK_* fields). Entry 1
            # is the actual LPT-mapped global Q row.
            sSparseMaskedSteps: cute.struct.MemRange[
                Int32, self.sparse_work_stages * self.work_record_entries
            ]
            # One designated (logical step-zero) sparse score mask per work
            # tile. The pager precomputes one 32-column bitmask per chunk.
            sSparseMaskMeta: cute.struct.MemRange[
                Uint32,
                self.sparse_work_stages
                * self.sparse_mask_chunks,
            ]
            # Softmax WG -> MMA explicit P-ready. Each slot reserves full+empty
            # storage even though one-way mode intentionally leaves empty
            # unused, keeping the standard pipeline state machinery.
            p_ready_mbar_ptr: cute.struct.MemRange[
                Int64, 4 * self.pv_stream_ready_events
            ]

        self.shared_storage = SharedStorage

        grid = cute.round_up(grid, self.cluster_shape_mnk)
        # Launch the kernel synchronously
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
            mFragmentIndices,
            lse,
            nonlocal_lse,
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
        )

    @cute.jit
    def _build_sparse_kv_meta(
        self,
        sSparseKvMeta: cute.Tensor,
        sSparseMaskMeta: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        topk_len: Int32,
        q_local: Int32,
        seqlen_q: Int32,
        seqlen_k: Int32,
        head_kv_coord: Int32,
        global_q: Int32,
        n_block_steps: Int32,
    ) -> Tuple[Int32, Int32]:
        # Build the tile's per-step block order and its step-zero score mask
        # from one read of the top-k row. Returns the physical step of the
        # current causal block and how many leading segments of that step
        # stay in the nonlocal LSE (step -1 when it is not the last valid
        # entry or the nonlocal LSE is off).
        # Step zero is always the masked softmax step for every row: there is
        # no per-row mask flag and no masked-vs-unmasked dispatch.  Under the
        # top-k contract only the last valid block (the local block) can be
        # partially visible, so only the final logical step can need a mask:
        # it is full iff it has eight entries and its last block ends inside
        # the attention window.  A non-full final step is rotated to step
        # zero; a full one keeps the order and step zero receives the
        # (all-ones) mask computed from its own blocks.  The page warp also
        # materializes that mask and sanitizes dead block ids, so the load
        # warp performs eight LDS+SHFL coordinates and sixteen half-block
        # TMA issues per step.
        lane_idx = cute.arch.lane_idx()
        half = lane_idx % Int32(2)
        source_step = lane_idx // Int32(2)
        # Bottom-right causal window: the row sees the KV prefix that ends at
        # its own aligned position.
        causal_limit = q_local + seqlen_k - seqlen_q + Int32(1)
        attention_limit = cutlass.min(seqlen_k, causal_limit)

        entries_per_lane: cutlass.Constexpr[int] = (
            self.gather_blocks_per_tile // 2
        )
        # Each lane owns one aligned int4. Loading that vector directly makes
        # the 512-byte top-k row a single coalesced warp transaction pattern,
        # instead of four scalar, 16-byte-strided instruction waves.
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
        rKvBlock = cute.make_tensor(
            rKvBlockCopy.iterator,
            cute.make_layout((entries_per_lane,)),
        )
        # topk_length is the only authority on how many slots are live; the
        # slots past it may hold anything, so force them to the padding id.
        for entry_iter in cutlass.range_constexpr(entries_per_lane):
            source_entry = lane_idx * Int32(entries_per_lane) + Int32(entry_iter)
            kv_block = rKvBlock[entry_iter]
            if source_entry >= topk_len:
                kv_block = Int32(-1)
            rKvBlock[entry_iter] = kv_block
        final_step = n_block_steps - Int32(1)
        # Owner lane/slot of the last valid entry (entry 0 for an empty row,
        # whose padding id classifies the row as fully masked).
        last_entry = cutlass.max(topk_len - Int32(1), Int32(0))
        last_lane = last_entry // Int32(entries_per_lane)
        last_lane_entry = last_entry - last_lane * Int32(entries_per_lane)
        local_last_block = rKvBlock[last_lane_entry]
        last_block = cute.arch.shuffle_sync(local_last_block, offset=last_lane)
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
        # The current block, when selected, is the last valid entry; the
        # segments before it in its step are that step's nonlocal prefix.
        local_step = Int32(-1)
        nonlocal_segments = Int32(0)
        if cutlass.const_expr(self.has_nonlocal_lse):
            current_block = (causal_limit - Int32(1)) // Int32(self.sparse_block_size)
            if (topk_len > Int32(0)) & (last_block == current_block):
                if final_is_full:
                    # A full final step keeps its order, so the current block
                    # is its last segment. This is the only split an unmasked
                    # step can carry (see _unmasked_step_splits).
                    local_step = final_step
                    nonlocal_segments = Int32(self.gather_blocks_per_tile - 1)
                else:
                    # A partial final step is rotated to the masked step zero,
                    # whose split may fall on any segment.
                    local_step = Int32(0)
                    nonlocal_segments = last_entry - final_step * Int32(
                        self.gather_blocks_per_tile
                    )

        # Two lanes own the eight blocks of the designated masked step.  Each
        # lane directly produces its two 32-token masks.
        if source_step == mask_source_step:
            for pair in cutlass.range_constexpr(0, entries_per_lane, 2):
                kv_block_0 = rKvBlock[pair]
                kv_block_1 = rKvBlock[pair + 1]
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
                valid_count_0 = (
                    valid_count_0 if kv_block_0 >= Int32(0) else Int32(0)
                )
                valid_count_1 = (
                    valid_count_1 if kv_block_1 >= Int32(0) else Int32(0)
                )
                chunk_mask = (
                    (Uint32(1) << Uint32(valid_count_0)) - Uint32(1)
                ) | (
                    ((Uint32(1) << Uint32(valid_count_1)) - Uint32(1))
                    << Uint32(self.sparse_block_size)
                )
                sSparseMaskMeta[
                    half * Int32(entries_per_lane // 2)
                    + Int32(pair // 2)
                ] = chunk_mask

        # Invalid/dead ids (padding) issue a harmless block-zero TMA; their
        # score lanes are cleared by the mask above.  Sanitizing here removes
        # the validity compare from every live KV stage issue.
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
            target_base = (
                reorder_step * Int32(self.gather_blocks_per_tile)
                + half * Int32(entries_per_lane)
            )
            target_base_aligned = cute.assume(
                target_base, divby=entries_per_lane
            )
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
        return local_step, nonlocal_segments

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
        # Two 2-KiB TMA boxes per 16-token block (the block-contiguous SW64
        # stage layout makes a whole block one contiguous SMEM window):
        # a 128-token stage is 16 TMA issues instead of 32. The 8 block ids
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
        halves_per_block = self.sparse_block_size // self.half_block_tokens
        blocks_per_loader = self.gather_blocks_per_tile // len(self.load_warp_ids)
        for local_segment in cutlass.range_constexpr(blocks_per_loader):
            tma_segment = (
                local_segment + load_warp_rank * Int32(blocks_per_loader)
            )
            kv_block = cute.arch.shuffle_sync(
                meta_lane, offset=Int32(tma_segment)
            )
            tma_kv_block = cute.arch.make_warp_uniform(kv_block)
            for half in cutlass.range_constexpr(halves_per_block):
                cute.copy(
                    tma_atom_K_sparse,
                    tKgK[
                        None,
                        0,
                        tma_kv_block * Int32(halves_per_block) + Int32(half),
                        0,
                    ],
                    tKsK[None, (stage_index, Int32(half), Int32(tma_segment))],
                    tma_bar_ptr=tma_bar_ptr,
                )

    @cute.jit
    def make_tile_scheduler(
        self,
        tile_sched_params,
        hw_scheduler,
        clc_pipeline,
        clc_response_ptr,
    ):
        if cutlass.const_expr(self.single_sequence_direct_map):
            valid_q_tiles = (
                tile_sched_params.mCuSeqlensQ[1] - tile_sched_params.mCuSeqlensQ[0]
            )
        else:
            valid_q_tiles = cutlass.min(
                tile_sched_params.total_q,
                tile_sched_params.mCuSeqlensQ[tile_sched_params.num_batch],
            )
        clc = ClcPrefetchState(
            _hw_scheduler=hw_scheduler,
            _pipeline=clc_pipeline,
            _consumer_state=pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.sched_stages
            ),
            _producer_state=pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.sched_stages
            ),
            response_ptr=clc_response_ptr,
            valid_q_tiles=valid_q_tiles,
        )
        return clc

    @cute.jit
    def query_sequence(
        self,
        logical_q: Int32,
        cu_seqlens_q: cute.Tensor,
        num_batch: Int32,
        batch_idx: Int32,
        q_begin: Int32,
        q_end: Int32,
    ):
        # A CLC assignment may move either way. Reuse the owner only when
        # the new row is inside its cached interval; otherwise search the
        # appropriate side of cu_seqlens, including empty sequences.
        if logical_q < q_begin or logical_q >= q_end:
            lower = Int32(0)
            upper = num_batch
            if logical_q < q_begin:
                upper = batch_idx
            else:
                lower = batch_idx + Int32(1)
            while lower < upper:
                middle = lower + (upper - lower) // Int32(2)
                if cu_seqlens_q[middle + Int32(1)] <= logical_q:
                    lower = middle + Int32(1)
                else:
                    upper = middle
            batch_idx = lower
            q_begin = cu_seqlens_q[batch_idx]
            q_end = cu_seqlens_q[batch_idx + Int32(1)]
        return batch_idx, q_begin, q_end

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
        cum_seqlen_q: cute.Tensor,
        cum_seqlen_k: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mLSE: Optional[cute.Tensor],
        mNonlocalLSE: Optional[cute.Tensor],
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
        tile_sched_params: SingleTileVarlenScheduler.Params,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        #
        # Prefetch tma desc
        #
        if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_Q)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_K_sparse)
            # K and V share one descriptor, so the third prefetch goes to the
            # O store.
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_O)

        mma_tile_coord_v = Int32(0)
        cta_rank_in_cluster = Int32(0)
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )

        # Alloc
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        clc_response_ptr = storage.clc_response.data_ptr()
        hw_scheduler = utils.ClcDynamicPersistentTileScheduler.create(
            SingleTileVarlenScheduler.clc_problem_shape(tile_sched_params),
            cute.arch.block_idx(),
            cute.arch.grid_dim(),
            clc_response_ptr,
        )
        clc_pipeline = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=storage.clc_mbar_ptr.data_ptr(),
            num_stages=self.sched_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.threads_per_cta
            ),
            tx_count=16,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Q uses this pipe only for SMEM ownership. Its TMA transaction is
        # counted by the first KV-full barrier below, so acquire waits for
        # empty and release remains tcgen-linked without a separate Q-full
        # arm/wait handshake.
        load_q_producer, load_q_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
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
        mma_s0_producer, mma_s0_consumer = pipeline.PipelineUmmaAsync.create(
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
        ).make_participants()
        mma_s1_producer, mma_s1_consumer = pipeline.PipelineUmmaAsync.create(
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
        ).make_participants()
        s_corr_producer, s_corr_consumer = pipeline.PipelineAsync.create(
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
        ).make_participants()
        topk_consumer_threads = self.threads_per_warp * len(self.load_warp_ids)
        topk_prefetch_producer, topk_prefetch_consumer = (
            pipeline.PipelineAsync.create(
                num_stages=self.topk_prefetch_stages,
                producer_group=make_thread_cooperative_group(self.threads_per_warp),
                consumer_group=make_thread_cooperative_group(topk_consumer_threads),
                barrier_storage=storage.topk_prefetch_mbar_ptr.data_ptr(),
                defer_sync=True,
            ).make_participants()
        )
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
        s_corr1_producer, s_corr1_consumer = pipeline.PipelineAsync.create(
            num_stages=self.s_corr_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s_corr1_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        # Max-relay channels over sMaxRelay[wg][row] (1-deep each).
        # relay01: WG0 publishes its running max for trip t; WG1 reads it
        # the same trip before deciding its own rebase. relay10: WG1
        # publishes at trips 0..T-2; WG0 reads it at trips 1..T-1 (lag 1).
        # The lazy-rebase margin makes the lag numerically safe: each
        # group's own tile is bounded against the max it actually used.
        relay01_producer, relay01_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            barrier_storage=storage.relay_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        relay10_producer, relay10_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            barrier_storage=storage.relay_mbar_ptr.data_ptr() + 2,
            defer_sync=True,
        ).make_participants()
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
        p_ready_stages = self.pv_stream_ready_events
        p_ready0_producer, p_ready0_consumer = (
            pipeline.PipelineAsyncUmma.create(
                num_stages=p_ready_stages,
                producer_group=make_thread_cooperative_group(
                    self.threads_per_warp * self.softmax_stats_warps
                ),
                consumer_group=make_thread_cooperative_group(
                    len([self.mma_warp_id])
                ),
                barrier_storage=storage.p_ready_mbar_ptr.data_ptr(),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            ).make_participants()
        )
        p_ready1_producer, p_ready1_consumer = (
            pipeline.PipelineAsyncUmma.create(
                num_stages=p_ready_stages,
                producer_group=make_thread_cooperative_group(
                    self.threads_per_warp * self.softmax_stats_warps
                ),
                consumer_group=make_thread_cooperative_group(
                    len([self.mma_warp_id])
                ),
                barrier_storage=(
                    storage.p_ready_mbar_ptr.data_ptr()
                    + 2 * p_ready_stages
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            ).make_participants()
        )
        # Tensor memory dealloc barrier init
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=False,
        )
        # Publish pipeline barrier initialization before participating warps proceed.
        pipeline.pipeline_init_arrive(
            cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True
        )

        sQ = smem.allocate_tensor(
            element_type=self.q_dtype,
            layout=sQ_layout.outer,
            swizzle=sQ_layout.inner,
            byte_alignment=128,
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
        # 48KB swizzled BF16 O staging tile for the coalesced TMA store.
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
        # [wg][row][(m_g, sum_g[, nonlocal ref, nonlocal sum])]: unit-end
        # stats for the final merge.
        sFinalStats = storage.sFinalStats.get_tensor(
            cute.make_layout(
                (2, 128, self.final_stats_entries),
                stride=(128 * self.final_stats_entries, self.final_stats_entries, 1),
            )
        )
        sCorrDelta = storage.sCorrDelta.get_tensor(
            cute.make_layout(
                (2, self.s_corr_stage, 128),
                stride=(self.s_corr_stage * 128, 128, 1),
            )
        )
        thr_mma_qk = tiled_mma_qk.get_slice(mma_tile_coord_v)  # default 1sm
        thr_mma_pv = tiled_mma_pv.get_slice(mma_tile_coord_v)  # default 1sm
        tSrQ = thr_mma_qk.make_fragment_A(sQ)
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

        # ///////////////////////////////////////////////////////////////////////////////
        #  TOPK METADATA PREFETCH
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.page_warp_id:
            tile_sched = self.make_tile_scheduler(
                tile_sched_params, hw_scheduler, clc_pipeline, clc_response_ptr
            )
            work_tile = tile_sched.initial_work_tile_info()
            sparse_work_stage = Int32(0)
            batch_coord = Int32(0)
            q_begin = cum_seqlen_q[0]
            q_end = cum_seqlen_q[1]
            while work_tile.is_valid_tile:
                tile_sched.prefetch_next_work()
                logical_q = work_tile.tile_idx[0]
                if cutlass.const_expr(not self.single_sequence_direct_map):
                    batch_coord, q_begin, q_end = self.query_sequence(
                        logical_q,
                        cum_seqlen_q,
                        tile_sched_params.num_batch,
                        batch_coord,
                        q_begin,
                        q_end,
                    )
                    q_local = q_end - Int32(1) - logical_q
                else:
                    q_local = q_end - q_begin - Int32(1) - logical_q
                head_kv_coord = Int32(0)
                cuseqlen_q = q_begin
                seqlen_q = q_end - q_begin
                kv_start, seqlen_k = self._get_k_start_and_seqlen(
                    cum_seqlen_k, mFragmentIndices, batch_coord
                )
                global_q = cuseqlen_q + q_local
                topk_len = self._get_topk_len(mTopkLength, head_kv_coord, global_q)
                tidx, _, _ = cute.arch.thread_idx()
                lane_idx = tidx % Int32(self.threads_per_warp)
                topk_handle = topk_prefetch_producer.acquire_and_advance()
                # The block-order and mask build runs on this otherwise idle
                # warp, up to 4 tiles ahead of the load warp behind the
                # prefetch ring, so the load warp never touches mQ2KIndices.
                n_block_steps = self._get_n_block_steps(topk_len)
                sKvMetaStage = sSparseKvMeta[topk_handle.index, None]
                sSparseMaskMetaWork = sSparseMaskMeta[
                    sparse_work_stage, None
                ]
                local_step, nonlocal_segments = self._build_sparse_kv_meta(
                    sKvMetaStage,
                    sSparseMaskMetaWork,
                    mQ2KIndices,
                    topk_len,
                    q_local,
                    seqlen_q,
                    seqlen_k,
                    head_kv_coord,
                    global_q,
                    n_block_steps,
                )
                if lane_idx == Int32(0):
                    sTopkPrefetchMeta[
                        topk_handle.index,
                        Int32(PREFETCH_STEP_COUNT),
                    ] = n_block_steps
                    sTopkPrefetchMeta[topk_handle.index, Int32(PREFETCH_GLOBAL_Q)] = (
                        global_q
                    )
                    sTopkPrefetchMeta[topk_handle.index, Int32(PREFETCH_KV_START)] = (
                        kv_start
                    )
                    sSparseMaskedSteps[
                        sparse_work_stage, Int32(WORK_STEP_COUNT)
                    ] = n_block_steps
                    sSparseMaskedSteps[
                        sparse_work_stage, Int32(WORK_GLOBAL_Q)
                    ] = global_q
                    if cutlass.const_expr(self.has_nonlocal_lse):
                        sSparseMaskedSteps[
                            sparse_work_stage, Int32(WORK_LOCAL_STEP)
                        ] = local_step
                        sSparseMaskedSteps[
                            sparse_work_stage, Int32(WORK_NONLOCAL_SEGMENTS)
                        ] = nonlocal_segments
                cute.arch.fence_view_async_shared()
                topk_handle.commit()
                work_tile = tile_sched.advance_to_next_work()
                sparse_work_stage = (
                    sparse_work_stage + Int32(1)
                ) & Int32(self.sparse_work_stages - 1)
            tile_sched.producer_tail()
            topk_prefetch_producer.tail()

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
            self.load_loop(
                warp_idx,
                self.make_tile_scheduler(
                    tile_sched_params,
                    hw_scheduler,
                    clc_pipeline,
                    clc_response_ptr,
                ),
                thr_mma_qk,
                tma_atom_Q,
                tma_atom_K_sparse,
                mQ_qdl,
                mKSparse_kdl,
                sQ,
                sK_sparse_load,
                sSparseKvMeta,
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
            tmem.allocate(self.tmem_alloc_cols)
            named_barrier_sync_unaligned(
                self.tmem_alloc_barrier.barrier_id,
                self.tmem_alloc_barrier.num_threads,
            )
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)

            tile_sched = self.make_tile_scheduler(
                tile_sched_params,
                hw_scheduler,
                clc_pipeline,
                clc_response_ptr,
            )
            work_tile = tile_sched.initial_work_tile_info()
            sparse_work_stage = Int32(0)
            load_k_releaser = load_k_consumer.clone()
            # Hold one acquired handle per stage-ownership pipe across
            # persistent work tiles (virgin credits consumed here). An
            # acquire on pipe s is also the readiness signal for the P tile
            # in stage s (the owning group releases after its P store).
            qk_s0_handle = mma_s0_producer.acquire_and_advance()
            qk_s1_handle = mma_s1_producer.acquire_and_advance()

            while work_tile.is_valid_tile:
                load_q_releaser = load_q_consumer.clone()
                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                # QK0 into stage 0 (held h0 proves the stage is free
                # and group 0's previous P was consumed in order).
                tStS_slice = tStS[None, None, None, 0]
                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                full_kv_handle = load_k_consumer.wait_and_advance()
                # The combined first-stage readiness credit unlocks both the
                # full Q tile and all eight K32 QK phases. Keeping pipeline
                # state out of a runtime branch is required for reliable
                # CuTe 4.5.2 phase lowering.
                tSrK_trans_slice = tSrK[
                    None, None, None, full_kv_handle.index
                ]
                cute.arch.fence_view_async_shared()
                n_block_steps = sSparseMaskedSteps[
                    sparse_work_stage, Int32(WORK_STEP_COUNT)
                ]
                q_phases_per_stage = (
                    self.head_dim // 32 // self.q_data_stages
                )
                for q_data_stage in cutlass.range_constexpr(
                    self.q_data_stages
                ):
                    # The first KV-full wait above covers both the Q and the KV
                    # transaction bytes; the Q pipe only tracks SMEM ownership,
                    # so advance it without a full-side wait.
                    load_q_consumer.advance()
                    for q_flat_phase in cutlass.range_constexpr(
                        q_phases_per_stage
                    ):
                        kphase_idx = (
                            q_data_stage * q_phases_per_stage + q_flat_phase
                        )
                        qk_q_operand = tSrQ[
                            None,
                            None,
                            q_flat_phase,
                            q_data_stage,
                        ]
                        cute.gemm(
                            tiled_mma_qk,
                            tStS_slice,
                            qk_q_operand,
                            tSrK_trans_slice[None, None, kphase_idx],
                            tStS_slice,
                        )
                        tiled_mma_qk.set(
                            tcgen05.Field.ACCUMULATE, True
                        )
                qk_s0_handle.commit()

                for _step in cutlass.range(1, n_block_steps, 1, unroll=1):
                    # QK(i) into stage (i & 1) via that pipe's held
                    # handle (acquired at step i-1, or pre-loop).
                    stage_par = _step % 2
                    tStS_slice = tStS[None, None, None, stage_par]
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                    full_kv_handle = load_k_consumer.wait_and_advance()
                    tSrK_trans_slice = tSrK[
                        None, None, None, full_kv_handle.index
                    ]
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

                    # Q is dead immediately after the final QK train.
                    # PipelineTmaUmma release is transaction-linked to
                    # that tcgen05 train, so the next tile may load Q
                    # while the two trailing PV trains drain safely.
                    if _step + Int32(1) == n_block_steps:
                        for _iter in cutlass.range(
                            self.q_stage, unroll=1
                        ):
                            load_q_releaser.release()
                            load_q_releaser.advance()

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
                    for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                        v_handle = load_k_releaser.current_handle()
                        tiled_mma_pv.set(
                            tcgen05.Field.ACCUMULATE, pv_whether_acc
                        )
                        tOtO_slice = tOtO_staged[None, None, None, iter_pv]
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
                            tiled_mma_pv.set(
                                tcgen05.Field.ACCUMULATE, True
                            )
                        stream_tail_kphase = split_kphases
                        if p_stage == 0:
                            qk_s0_handle = (
                                mma_s0_producer.acquire_and_advance()
                            )
                        else:
                            qk_s1_handle = (
                                mma_s1_producer.acquire_and_advance()
                            )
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
                            tiled_mma_pv.set(
                                tcgen05.Field.ACCUMULATE, True
                            )
                        v_handle.release()
                        load_k_releaser.advance()
                    # Besides publishing O to correction, this tail
                    # tcgen05.commit orders every PV read of in-place
                    # P before the next same-thread QK reuses S/P.
                    o_handle.commit()

                # The dynamic steady loop is empty for a one-step
                # tile, so release its Q stages here instead.
                if n_block_steps == Int32(1):
                    for _iter in cutlass.range(
                        self.q_stage, unroll=1
                    ):
                        load_q_releaser.release()
                        load_q_releaser.advance()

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
                for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                    v_handle = load_k_releaser.current_handle()
                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                    tOtO_slice = tOtO_staged[None, None, None, iter_pv]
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
                        tiled_mma_pv.set(
                            tcgen05.Field.ACCUMULATE, True
                        )
                    stream_tail_kphase = split_kphases
                    if p_stage == 0:
                        qk_s0_handle = (
                            mma_s0_producer.acquire_and_advance()
                        )
                    else:
                        qk_s1_handle = (
                            mma_s1_producer.acquire_and_advance()
                        )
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
                        tiled_mma_pv.set(
                            tcgen05.Field.ACCUMULATE, True
                        )
                    v_handle.release()
                    load_k_releaser.advance()
                # Same execution-order edge for PVend -> next
                # persistent work tile's QK0.
                o_handle.commit()
                work_tile = tile_sched.advance_to_next_work()
                sparse_work_stage = (
                    sparse_work_stage + Int32(1)
                ) & Int32(self.sparse_work_stages - 1)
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
            named_barrier_sync_unaligned(
                self.tmem_alloc_barrier.barrier_id,
                self.tmem_alloc_barrier.num_threads,
            )
            softmax_sched_args = (
                tile_sched_params,
                hw_scheduler,
                clc_pipeline,
                clc_response_ptr,
                tmem,
                thr_mma_qk,
            )
            # Two flat ifs (no else) - group wg owns S stage wg. The
            # rebase margin is expressed in raw-score units.
            margin_score = Float32(self.rebase_log2_margin) / scale_softmax_log2
            # Score-unit reference offset of P for dominated nonlocal columns.
            dominated_ref_offset = (
                Float32(self.p_log2_bias) - Float32(NONLOCAL_DOMINATED_P_LOG2)
            ) / scale_softmax_log2
            softmax_value_args = (
                scale_softmax_log2,
                margin_score,
                dominated_ref_offset,
            )
            softmax_tensor_args = (
                tStS,
                sSparseMaskMeta,
                sSparseMaskedSteps,
                sMaxRelay,
                sFinalStats,
                sCorrDelta,
            )
            if warp_idx < Int32(self.softmax_warp_ids[self.softmax_stats_warps]):
                self.softmax_role(
                    0,
                    softmax_value_args,
                    softmax_tensor_args,
                    (
                        mma_s0_consumer,
                        s_corr_producer,
                        relay01_producer,
                        relay10_consumer,
                        sum_producer,
                        p_ready0_producer,
                    ),
                    softmax_sched_args,
                )
            if warp_idx >= Int32(self.softmax_warp_ids[self.softmax_stats_warps]):
                self.softmax_role(
                    1,
                    softmax_value_args,
                    softmax_tensor_args,
                    (
                        mma_s1_consumer,
                        s_corr1_producer,
                        relay10_producer,
                        relay01_consumer,
                        sum_producer,
                        p_ready1_producer,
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
            named_barrier_sync_unaligned(
                self.tmem_alloc_barrier.barrier_id,
                self.tmem_alloc_barrier.num_threads,
            )
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            tile_sched = self.make_tile_scheduler(
                tile_sched_params,
                hw_scheduler,
                clc_pipeline,
                clc_response_ptr,
            )
            work_tile = tile_sched.initial_work_tile_info()
            sparse_work_stage = Int32(0)

            while work_tile.is_valid_tile:
                # This acquire is the visibility edge from pager -> load ->
                # MMA -> softmax. Consume the pager record only afterwards.
                first_stats_handle = s_corr_consumer.wait_and_advance()
                cute.arch.fence_view_async_shared()
                n_block_steps = sSparseMaskedSteps[
                    sparse_work_stage, Int32(WORK_STEP_COUNT)
                ]
                global_q = sSparseMaskedSteps[
                    sparse_work_stage, Int32(WORK_GLOBAL_Q)
                ]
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
                    mma_corr_consumer, s_corr1_consumer = (
                        self.correction_step(
                            1,
                            (s_corr1_consumer, sCorrDelta),
                            (
                                mma_corr_consumer,
                                tOtO_staged,
                                cO_staged,
                            ),
                            scale_softmax_log2,
                        )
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
                    (mLSE, mNonlocalLSE, global_q, head_kv_coord, warp_idx),
                )
                work_tile = tile_sched.advance_to_next_work()
                sparse_work_stage = (
                    sparse_work_stage + Int32(1)
                ) & Int32(self.sparse_work_stages - 1)
            # Drain each softmax group's end-of-schedule stats flush
            # (their pre-acquired ring slots, committed at role tail).
            tail_stats0 = s_corr_consumer.wait_and_advance()
            tail_stats0.release()
            tail_stats1 = s_corr1_consumer.wait_and_advance()
            tail_stats1.release()
            # Drain the last unit's deferred TMA O store: the CTA must
            # not exit while the bulk store still reads sO.
            if warp_idx == Int32(self.correction_warp_ids[0]):
                cute.arch.cp_async_bulk_wait_group(0)
            # NOTE: tmem.free() is delayed until all warp roles finish using TMEM.
            self.tmem_alloc_barrier.arrive()

        return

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
        sQ,
        sK_sparse_load,
        sSparseKvMeta,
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
        gQ_qdl = cute.flat_divide(
            mQ_qdl, cute.select(self.q_load_tiler, mode=[0, 2])
        )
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
        while work_tile.is_valid_tile:
            topk_handle = topk_prefetch_consumer.wait_and_advance()
            cute.arch.fence_view_async_shared()
            sTopkPrefetchStage = sTopkPrefetchMeta[topk_handle.index, None]
            n_block_steps = sTopkPrefetchStage[Int32(PREFETCH_STEP_COUNT)]
            global_q = sTopkPrefetchStage[Int32(PREFETCH_GLOBAL_Q)]
            cuseqlen_k = sTopkPrefetchStage[Int32(PREFETCH_KV_START)]
            head_kv_coord = Int32(0)
            # Block ids are relative to this sequence's KV start; the flat
            # token mode of the gather view accepts any offset.
            mK_cur = cute.domain_offset(
                (Int32(0), cuseqlen_k, Int32(0)), mKSparse_kdl
            )
            gK = cute.flat_divide(
                mK_cur,
                (
                    self.k_tile,
                    self.half_block_tokens,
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
            # cover both operands. Pager metadata also carries their row
            # coordinates, so neither loader repeats the sequence search.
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
                for q_subtile in cutlass.range(
                    self.q_data_stages, unroll=1
                ):
                    k128_q_handle = load_q_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_Q,
                        tQgQ[None, q_subtile],
                        tQsQ[None, k128_q_handle.index],
                        tma_bar_ptr=full_kv_barrier,
                    )
            # Arm the first stage for the Q and KV bytes only now: this
            # generic arrive follows the acquire of the pager's record, so
            # the record is released to every role that waits on the stage.
            if load_warp_rank == Int32(0):
                load_k_pipeline.sync_object_full.arrive_and_expect_tx(
                    full_kv_stage,
                    self.tma_copy_k_bytes + self.tma_copy_q_bytes,
                )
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
        warp_all_equal = cute.arch.vote_ballot_sync(stats_equal) == Uint32(
            0xFFFFFFFF
        )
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
            self.rescale_o_rmw(
                scale, thread_idx, tOtO_staged, cO_staged, self.epi_tile
            )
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
        (mLSE, mNonlocalLSE, global_q, head_kv_coord, warp_idx) = lse_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
        # sO reuse guard, deferred from the previous unit (the
        # epilogue's sO-reuse wait lands one unit later, so the TMA store
        # drains while the next unit computes). First unit: no outstanding
        # bulk group, the wait returns immediately.
        if warp_idx == Int32(self.correction_warp_ids[0]):
            cute.arch.cp_async_bulk_wait_group(0)
        self.epilog_barrier.arrive_and_wait()
        sum_handle = sum_consumer.wait_and_advance()
        cute.arch.fence_view_async_shared()
        m0 = sFinalStats[0, thread_idx, STATS_MAX]
        s0 = sFinalStats[0, thread_idx, STATS_SUM]
        m1 = sFinalStats[1, thread_idx, STATS_MAX]
        s1 = sFinalStats[1, thread_idx, STATS_SUM]
        if cutlass.const_expr(mNonlocalLSE is not None):
            nonlocal_ref_0 = sFinalStats[0, thread_idx, STATS_NL_REF]
            nonlocal_sum_0 = sFinalStats[0, thread_idx, STATS_NL_SUM]
            nonlocal_ref_1 = sFinalStats[1, thread_idx, STATS_NL_REF]
            nonlocal_sum_1 = sFinalStats[1, thread_idx, STATS_NL_SUM]
        sum_handle.release()
        row_max, total = merge_stats(
            m0, s0, m1, s1, scale_softmax_log2
        )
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
        # Epilogue: one thread stages one row into the swizzled
        # sO tile (16B vector writes), then one warp issues a single
        # coalesced TMA bulk store - per-thread strided STGs would waste
        # most of every sector.
        row_idx = tOcO[None, 0, 0, 0][0][0]
        # make_smem_layout_epi yields (M, N, stage=1); stage-slice for the
        # row writes, full tensor for the TMA partition.
        sO_mn = sO[None, None, 0]
        sO_row = sO_mn[row_idx, None]
        elems_16b: cutlass.Constexpr[int] = 128 // self.o_dtype.width
        sO_row_vec = cute.tiled_divide(sO_row, (elems_16b,))
        groups_per_tile: cutlass.Constexpr[int] = corr_tile_size // elems_16b
        for i in cutlass.range_constexpr(self.o_tma_tile[1] // corr_tile_size):
            source_i: cutlass.Constexpr[int] = i
            iter_pv: cutlass.Constexpr[int] = source_i // half_corr_tiles
            inner_i: cutlass.Constexpr[int] = source_i - iter_pv * half_corr_tiles
            tOtO_iter = tOtO_staged[(None, None), 0, 0, iter_pv]
            tOtO_iter_epi = cute.logical_divide(
                tOtO_iter, cute.make_layout(epi_subtile)
            )
            tOtO_t2r = thr_tmem_load.partition_S(tOtO_iter_epi[(None, None), None])
            tOrO_frg = cute.make_rmem_tensor(
                tOcO[None, 0, 0, i].shape, self.pv_acc_dtype
            )
            cute.copy(tiled_tmem_load, tOtO_t2r[None, 0, 0, inner_i], tOrO_frg)
            for j in cutlass.range(0, cute.size(tOrO_frg), 2, unroll_full=True):
                tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                    (tOrO_frg[j], tOrO_frg[j + 1]),
                    (scale, scale),
                )
            tOrO = cute.make_rmem_tensor(tOrO_frg.layout, self.o_dtype)
            tOrO.store(tOrO_frg.load().to(self.o_dtype))
            tOrO_flat = cute.make_tensor(
                tOrO.iterator, cute.make_layout((corr_tile_size,))
            )
            tOrO_vec = cute.tiled_divide(tOrO_flat, (elems_16b,))
            for g in cutlass.range_constexpr(groups_per_tile):
                cute.autovec_copy(
                    tOrO_vec[None, g],
                    sO_row_vec[None, Int32(i * groups_per_tile + g)],
                )
        cute.arch.fence_view_async_shared()
        o_handle.release()
        # All four correction warps staged their rows; one warp stores.
        self.epilog_barrier.arrive_and_wait()
        if warp_idx == Int32(self.correction_warp_ids[0]):
            gO_tiles = cute.local_tile(
                mO_tma_qdl[None, None, ((global_q, head_kv_coord), Int32(0))],
                self.o_tma_tile,
                (None, 0),
            )
            store_o, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_O,
                0,
                cute.make_layout(1),
                sO,
                gO_tiles,
            )
            store_o(src_idx=Int32(0), dst_idx=Int32(0))
            cute.arch.cp_async_bulk_commit_group()
        # No inline wait: the sO-reuse guard at the next unit's epilog entry
        # (plus one end-of-schedule drain) covers the store, so its latency
        # overlaps the next unit instead of stalling correction here.
        if cutlass.const_expr(mLSE is not None):
            self._emit_lse(
                mLSE,
                row_max,
                total,
                scale_softmax,
                thread_idx,
                ((global_q, head_kv_coord), Int32(0)),
            )
        if cutlass.const_expr(mNonlocalLSE is not None):
            # A nonempty nonlocal set always keeps a term near its reference,
            # so only an empty set reaches zero and yields -inf.
            nonlocal_max, nonlocal_total = merge_stats(
                nonlocal_ref_0,
                nonlocal_sum_0,
                nonlocal_ref_1,
                nonlocal_sum_1,
                scale_softmax_log2,
            )
            self._emit_lse(
                mNonlocalLSE,
                nonlocal_max,
                nonlocal_total,
                scale_softmax,
                thread_idx,
                ((global_q, head_kv_coord), Int32(0)),
            )
        return (mma_o_consumer, sum_consumer)

    @cute.jit
    def _emit_lse(
        self,
        mLSE: cute.Tensor,
        stat_max: Float32,
        stat_total: Float32,
        scale_softmax: Float32,
        thread_idx: Int32,
        q_head_coord: Tuple,
    ) -> None:
        """Write one row's natural-log LSE. P carried a 2^p_log2_bias factor
        (not the baseline 448): subtract its natural log from ln(total)."""
        p_bias_log_e = Float32(self.p_log2_bias * math.log(2.0))
        lse_value = lse_from_stats(
            stat_max, stat_total, scale_softmax, p_bias_log_e
        )
        if cute.elem_less(thread_idx, Int32(128)):
            mLSE[thread_idx, q_head_coord] = lse_value

    @cute.jit
    def _consume_relay(
        self,
        relay_in_consumer: pipeline.PipelineConsumer,
        sMaxRelay: cute.Tensor,
        other_wg: cutlass.Constexpr[int],
    ) -> Tuple[Float32, pipeline.PipelineConsumer]:
        # Consume the other group's latest published running max.
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        relay_in_consumer.wait_and_advance()
        cute.arch.fence_view_async_shared()
        relayed = sMaxRelay[other_wg, thread_idx]
        return relayed, relay_in_consumer

    @cute.jit
    def softmax_role(
        self,
        wg: cutlass.Constexpr[int],
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        sched_args: Tuple,
    ) -> None:
        # Softmax group body: group wg owns S stage wg and the steps with
        # (step & 1) == wg. The global max chain is coupled through the relay
        # channels with exact chain adjacency: group 1 reads group 0's
        # same-trip publish, group 0 reads group 1's previous-trip publish,
        # so every step's stats carry (new(i-1), new(i)).
        (
            scale_softmax_log2,
            margin_score,
            dominated_ref_offset,
        ) = value_args
        (
            tStS,
            sSparseMaskMeta,
            sSparseMaskedSteps,
            sMaxRelay,
            sFinalStats,
            sCorrDelta,
        ) = tensor_args
        (
            mma_s_consumer,
            s_corr_producer,
            relay_out_producer,
            relay_in_consumer,
            sum_producer,
            p_ready_producer,
        ) = pipeline_args
        (
            tile_sched_params,
            hw_scheduler,
            clc_pipeline,
            clc_response_ptr,
            tmem,
            thr_mma_qk,
        ) = sched_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        tmem.retrieve_ptr(self.qk_acc_dtype)
        tile_sched = self.make_tile_scheduler(
            tile_sched_params,
            hw_scheduler,
            clc_pipeline,
            clc_response_ptr,
        )
        work_tile = tile_sched.initial_work_tile_info()
        sparse_work_stage = Int32(0)
        # The stats-ring acquire never sits on the critical chain - one
        # slot is always pre-acquired; each step commits the held slot at its
        # stats point and re-acquires AFTER the exp train.
        stats_handle = s_corr_producer.acquire_and_advance()

        while work_tile.is_valid_tile:
            sSparseMaskMetaWork = sSparseMaskMeta[sparse_work_stage, None]

            running = Float32(-3.4028234663852886e38)
            row_sum = 0.0
            # Real-typed priors for names the trip loop carries: under
            # one wg instantiation these are otherwise assigned only in
            # the OTHER wg's const-dead arm, whose leaked names would
            # make them None-typed loop yield args (DSL 4.5.2).
            relayed = Float32(-3.4028234663852886e38)
            g_base = Float32(-3.4028234663852886e38)
            # Nonlocal (ref, sum) per group, kept apart from the full stats so
            # a dominant current block cannot cancel or flush the remainder.
            nonlocal_ref = Float32(-3.4028234663852886e38)
            nonlocal_sum = Float32(0.0)

            # The pager publishes the step count in the 16-slot work ring.
            # It becomes visible through QK0->S0 for WG0 and through WG0's
            # first relay for WG1.
            n_block_steps = Int32(1)
            trips = Int32(1)
            cS = cute.make_identity_tensor(
                (self.mma_tiler_qk[0], self.mma_tiler_qk[1])
            )
            tScS = thr_mma_qk.partition_C(cS)

            if cutlass.const_expr(wg == 0):
                # Wait exactly once for S0. Step zero always runs the
                # masked softmax step (uniform code path for every row; no
                # content-dependent dispatch).
                s_handle = mma_s_consumer.wait_and_advance()
                cute.arch.fence_view_async_shared()
                n_block_steps = sSparseMaskedSteps[
                    sparse_work_stage, Int32(WORK_STEP_COUNT)
                ]
                local_step, nonlocal_segments = self._nonlocal_work_meta(
                    sSparseMaskedSteps, sparse_work_stage
                )
                trips = (n_block_steps + Int32(1)) // Int32(2)
                (
                    running,
                    row_sum,
                    mma_s_consumer,
                    relay_out_producer,
                    p_ready_producer,
                    nonlocal_ref,
                    nonlocal_sum,
                ) = self._softmax_step_with_handle(
                    0,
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
                    (
                        nonlocal_ref,
                        nonlocal_sum,
                        self._nonlocal_end(Int32(0), local_step, nonlocal_segments),
                        dominated_ref_offset,
                    ),
                    True,
                )
                stats_handle = s_corr_producer.acquire_and_advance()
            else:
                # Chain prev for step 1 = group 0's step-0 publish. The
                # relay's release-acquire also makes the pager's work
                # record visible here (through group 0's S(0) wait).
                relayed, relay_in_consumer = self._consume_relay(
                    relay_in_consumer, sMaxRelay, 0
                )
                cute.arch.fence_view_async_shared()
                n_block_steps = sSparseMaskedSteps[
                    sparse_work_stage, Int32(WORK_STEP_COUNT)
                ]
                local_step, nonlocal_segments = self._nonlocal_work_meta(
                    sSparseMaskedSteps, sparse_work_stage
                )
                trips = (n_block_steps + Int32(1)) // Int32(2)
                if n_block_steps > Int32(1):
                    g_base = cute.arch.fmax(running, relayed)
                    do_pub = Int32(1) if Int32(1) < trips else Int32(0)
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                        nonlocal_ref,
                        nonlocal_sum,
                    ) = self.softmax_step(
                        1,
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
                        (
                            nonlocal_ref,
                            nonlocal_sum,
                            self._nonlocal_end(Int32(1), local_step, nonlocal_segments),
                            dominated_ref_offset,
                        ),
                        False,
                    )
                    stats_handle = s_corr_producer.acquire_and_advance()

            for t in cutlass.range(1, trips, 1, unroll=1):
                relayed, relay_in_consumer = self._consume_relay(
                    relay_in_consumer, sMaxRelay, 1 - wg
                )
                g_base = cute.arch.fmax(running, relayed)
                if cutlass.const_expr(wg == 0):
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                        nonlocal_ref,
                        nonlocal_sum,
                    ) = self.softmax_step(
                        0,
                        (
                            g_base,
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
                        ),
                        (
                            nonlocal_ref,
                            nonlocal_sum,
                            self._nonlocal_end(
                                Int32(2) * t, local_step, nonlocal_segments
                            ),
                            dominated_ref_offset,
                        ),
                        False,
                    )
                    stats_handle = s_corr_producer.acquire_and_advance()
                else:
                    # Group 1 owns the odd steps; its last trip has none
                    # when the step count is even.
                    if 2 * t + 1 < n_block_steps:
                        do_pub = (
                            Int32(1) if t + Int32(1) < trips else Int32(0)
                        )
                        (
                            running,
                            row_sum,
                            mma_s_consumer,
                            relay_out_producer,
                            p_ready_producer,
                            nonlocal_ref,
                            nonlocal_sum,
                        ) = self.softmax_step(
                            1,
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
                            (
                                nonlocal_ref,
                                nonlocal_sum,
                                self._nonlocal_end(
                                    Int32(2) * t + Int32(1), local_step, nonlocal_segments
                                ),
                                dominated_ref_offset,
                            ),
                            False,
                        )
                        stats_handle = s_corr_producer.acquire_and_advance()

            # Unit end: publish this group's final (m_g, sum_g) and the
            # nonlocal (ref, sum).
            sum_handle = sum_producer.acquire_and_advance()
            sFinalStats[wg, thread_idx, STATS_MAX] = running
            sFinalStats[wg, thread_idx, STATS_SUM] = row_sum
            if cutlass.const_expr(self.has_nonlocal_lse):
                sFinalStats[wg, thread_idx, STATS_NL_REF] = nonlocal_ref
                sFinalStats[wg, thread_idx, STATS_NL_SUM] = nonlocal_sum
            cute.arch.fence_view_async_shared()
            sum_handle.commit()
            # WG1 has consumed the tile-final relay01 payload before
            # publishing final stats. This aggregate acknowledgement
            # protects WG0's first relay01 write in the next work tile.
            named_barrier_sync_unaligned(
                self.relay_tile_barrier.barrier_id,
                self.relay_tile_barrier.num_threads,
            )
            work_tile = tile_sched.advance_to_next_work()
            sparse_work_stage = (sparse_work_stage + Int32(1)) & Int32(
                self.sparse_work_stages - 1
            )
        # End-of-schedule: the MMA published one extra stage per pipe, and
        # this role holds one pre-acquired stats slot - flush it so the
        # correction role can drain and both tails balance.
        stats_handle.commit()
        tail_s_handle = mma_s_consumer.wait_and_advance()
        tail_s_handle.release()
        s_corr_producer.tail()
        self.tmem_alloc_barrier.arrive()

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
        wg: cutlass.Constexpr[int],
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        nonlocal_args: Tuple,
        apply_score_mask: cutlass.Constexpr[bool],
    ) -> Tuple[
        Float32,
        Float32,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        Float32,
        Float32,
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
            value_args,
            tensor_args,
            (
                mma_s_consumer,
                stats_handle,
                relay_out_producer,
                p_ready_producer,
                s_handle,
            ),
            nonlocal_args,
            apply_score_mask,
        )

    @cute.jit
    def _softmax_step_with_handle(
        self,
        wg: cutlass.Constexpr[int],
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        nonlocal_args: Tuple,
        apply_score_mask: cutlass.Constexpr[bool],
    ) -> Tuple[
        Float32,
        Float32,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        Float32,
        Float32,
    ]:
        # One owned step of a softmax group (stage = wg). Lazy-rebase online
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
        (
            nonlocal_ref,
            nonlocal_sum,
            nonlocal_end,
            dominated_ref_offset,
        ) = nonlocal_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        tStS_slice = tStS[(None, None), 0, 0, wg]
        tScS_slice = tScS[(None, None), 0, 0]
        tTMEM_LOADrMax = None
        if cutlass.const_expr(self.use_tmem_load_reduce and not apply_score_mask):
            # Full score tiles need both the 128 values and their row max.
            # LdRed returns one maximum per repetition chunk alongside the
            # ordinary TMEM load, deleting the serial max scans below. The
            # nonlocal LSE uses the 16-column repetition so its segment
            # maxima come from the same loads.
            tmem_load_reduce_atom = cute.make_copy_atom(
                tcgen05.LdRed32x32bOp(
                    tcgen05.Repetition(
                        self.sparse_block_size
                        if self.has_nonlocal_lse
                        else self.tmem_load_reduce_repetition
                    )
                ),
                self.qk_acc_dtype,
            )
            tmem_tiled_load = tcgen05.make_tmem_copy(
                tmem_load_reduce_atom, tStS_slice
            )
            thr_load = tmem_tiled_load.get_slice(thread_idx)
            tTMEM_LOADtS = thr_load.partition_S(tStS_slice)
            tTMEM_LOADcS = thr_load.partition_D(tScS_slice)
            tTMEM_LOADrS = cute.make_rmem_tensor(
                tTMEM_LOADcS.shape, self.qk_acc_dtype
            )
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
            tTMEM_LOADrS = cute.make_rmem_tensor(
                tTMEM_LOADcS.shape, self.qk_acc_dtype
            )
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
        tile_max, step_nonlocal_max = self._step_maxima(
            tTMEM_LOADrS, tTMEM_LOADrMax, nonlocal_end, apply_score_mask
        )
        # Lazy rebase: the chain only moves on a real excursion.
        new_max = tile_max if tile_max > g_base + margin_score else g_base

        # Publish the correction delta through a two-deep shared ring. Combine
        # it with the optional running-max publication under one visibility
        # fence before either barrier arrival.
        sCorrDelta[wg, stats_handle.index, thread_idx] = g_base - new_max
        if do_publish != 0:
            sMaxRelay[wg, thread_idx] = new_max
        cute.arch.fence_view_async_shared()
        stats_handle.commit()
        if do_publish != 0:
            relay_out_producer.commit()
            relay_out_producer.advance()

        scale = scale_softmax_log2
        max_offset = Float32(self.p_log2_bias)
        minus_row_max_scale = (0.0 - new_max) * scale + max_offset
        minus_nonlocal_ref_scale = minus_row_max_scale
        nonlocal_prefix_sum = Float32(0.0)
        if cutlass.const_expr(self.has_nonlocal_lse):
            # Columns of the leading nonlocal_end segments use their own
            # reference; the current block keeps the shared one. Rows of a
            # tile share one query token, so nonlocal_end is warp-uniform.
            (
                step_nonlocal_ref,
                minus_nonlocal_ref_scale,
                nonlocal_dominated,
            ) = self._nonlocal_step_refs(
                step_nonlocal_max,
                new_max,
                scale,
                minus_row_max_scale,
                dominated_ref_offset,
            )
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
        local_row_sum_0 = (0.0, 0.0)
        local_row_sum_1 = (0.0, 0.0)
        local_row_sum_2 = (0.0, 0.0)
        local_row_sum_3 = (0.0, 0.0)
        for j in cutlass.range_constexpr(ex2_frg_cnt):
            # Recast before the fused loop so each eight-score group can be
            # reduced, packed, and retired before the next one is transformed.
            p_word = cute.recast_tensor(tTMEM_LOADrS_ex2[None, j], Int32)
            for k in cutlass.range_constexpr(0, ex2_frg_tile, 8):
                group_bias = self._segment_p_bias(
                    j * ex2_frg_tile + k,
                    nonlocal_end,
                    minus_nonlocal_ref_scale,
                    minus_row_max_scale,
                    apply_score_mask,
                )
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
                        (group_bias, group_bias),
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
                nonlocal_prefix_sum = self._fold_nonlocal_prefix(
                    j * ex2_frg_tile + k + 8,
                    nonlocal_end,
                    nonlocal_prefix_sum,
                    (
                        local_row_sum_0,
                        local_row_sum_1,
                        local_row_sum_2,
                        local_row_sum_3,
                    ),
                    apply_score_mask,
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
            # One score fragment is exactly K32 = eight packed TMEM columns.
            # Waiting here permits the next fragment to reuse the same score
            # registers while preserving the K64 midpoint-ready protocol.
            self.store_p_range(
                thread_idx,
                tStS_slice,
                tScS_slice,
                stream_p_iterator + j * (ex2_frg_tile // 4),
                tTMEM_LOADrS_ex2[None, j].iterator,
                0,
                ex2_frg_tile // 4,
            )
            cute.arch.fence_view_async_tmem_store()
            if cutlass.const_expr(
                j + 1 == self.pv_stream_split_k // 32
            ):
                p_ready_producer.commit()
                p_ready_producer.advance()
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
        step_sum = local_row_sum_0[0] + local_row_sum_0[1]
        if cutlass.const_expr(self.has_nonlocal_lse):
            # The prefix fold covers the split boundary; a fully nonlocal
            # step's sum is the step sum itself.
            nonlocal_step_sum = (
                nonlocal_prefix_sum
                if nonlocal_end < Int32(self.gather_blocks_per_tile)
                else step_sum
            )
            # A dominated row keeps only the current block at the running
            # reference; its nonlocal part (below 2^-60 there) is dropped from
            # the full sum. Undominated rows add the original step sum.
            row_sum += (
                step_sum - nonlocal_step_sum if nonlocal_dominated else step_sum
            )
            nonlocal_ref, nonlocal_sum = self._nonlocal_step_merge(
                nonlocal_ref,
                nonlocal_sum,
                step_nonlocal_ref,
                nonlocal_step_sum,
                own_corr,
                own_running,
                new_max,
                scale,
            )
        else:
            row_sum += step_sum
        return (
            new_max,
            row_sum,
            mma_s_consumer,
            relay_out_producer,
            p_ready_producer,
            nonlocal_ref,
            nonlocal_sum,
        )

    @cute.jit
    def _nonlocal_work_meta(
        self,
        sSparseMaskedSteps: cute.Tensor,
        sparse_work_stage,
    ) -> Tuple[Int32, Int32]:
        """Published (local_step, nonlocal_segments) of the work tile.

        local_step is the physical softmax step holding the query's current
        causal block (-1 when it is not selected or the nonlocal LSE is off);
        nonlocal_segments counts the leading nonlocal 16-column segments of
        that step. Every other step's nonlocal set is its whole tile.
        """
        local_step = Int32(-1)
        nonlocal_segments = Int32(0)
        if cutlass.const_expr(self.has_nonlocal_lse):
            local_step = sSparseMaskedSteps[
                sparse_work_stage, Int32(WORK_LOCAL_STEP)
            ]
            nonlocal_segments = sSparseMaskedSteps[
                sparse_work_stage, Int32(WORK_NONLOCAL_SEGMENTS)
            ]
        return local_step, nonlocal_segments

    @cute.jit
    def _nonlocal_end(
        self,
        step: Int32,
        local_step: Int32,
        nonlocal_segments: Int32,
    ) -> Int32:
        """Leading nonlocal segment count of one softmax step.

        The step holding the current block keeps only its prefix; every other
        step is entirely nonlocal.
        """
        return (
            nonlocal_segments
            if step == local_step
            else Int32(self.gather_blocks_per_tile)
        )

    @cute.jit
    def _unmasked_step_splits(self, nonlocal_end: Int32) -> cutlass.Boolean:
        """Whether an unmasked step holds the current block.

        The pager leaves the current block in an unmasked step only as the
        last segment of a full final step, so there nonlocal_end is either the
        whole tile or one segment short of it, and the unmasked fast paths
        take segments 0-6 as the nonlocal prefix. Any other split happens on
        the masked step zero, which measures every segment.
        """
        return nonlocal_end < Int32(self.gather_blocks_per_tile)

    @cute.jit
    def _segment_p_bias(
        self,
        column: cutlass.Constexpr[int],
        nonlocal_end: Int32,
        nonlocal_bias: Float32,
        shared_bias: Float32,
        apply_score_mask: cutlass.Constexpr[bool],
    ) -> Float32:
        """exp2 bias of the 16-column segment holding ``column``.

        Segments before the step's nonlocal/local split take the nonlocal
        reference. Unmasked steps split at the last segment or not at all
        (_unmasked_step_splits), so only that segment needs a runtime pick.
        """
        bias = shared_bias
        if cutlass.const_expr(self.has_nonlocal_lse):
            segment: cutlass.Constexpr[int] = column // self.sparse_block_size
            bias = nonlocal_bias
            if cutlass.const_expr(
                apply_score_mask or segment == self.gather_blocks_per_tile - 1
            ):
                bias = nonlocal_bias if Int32(segment) < nonlocal_end else shared_bias
        return bias

    @cute.jit
    def _fold_nonlocal_prefix(
        self,
        column_end: cutlass.Constexpr[int],
        nonlocal_end: Int32,
        nonlocal_prefix_sum: Float32,
        local_row_sums: Tuple,
        apply_score_mask: cutlass.Constexpr[bool],
    ) -> Float32:
        """Capture the running row sum at the step's nonlocal/local split.

        ``column_end`` is the first column after the group just summed. A
        masked step can split at any segment boundary; an unmasked step only
        before its last segment, where the capture doubles as the prefix of
        every earlier segment.
        """
        boundary: cutlass.Constexpr[int] = column_end // self.sparse_block_size
        if cutlass.const_expr(
            self.has_nonlocal_lse
            and column_end % self.sparse_block_size == 0
            and (apply_score_mask or boundary == self.gather_blocks_per_tile - 1)
        ):
            row_sum_0, row_sum_1, row_sum_2, row_sum_3 = local_row_sums
            prefix_0 = cute.arch.add_packed_f32x2(row_sum_0, row_sum_1)
            prefix_2 = cute.arch.add_packed_f32x2(row_sum_2, row_sum_3)
            prefix_0 = cute.arch.add_packed_f32x2(prefix_0, prefix_2)
            if cutlass.const_expr(apply_score_mask):
                nonlocal_prefix_sum = (
                    prefix_0[0] + prefix_0[1]
                    if Int32(boundary) == nonlocal_end
                    else nonlocal_prefix_sum
                )
            else:
                nonlocal_prefix_sum = prefix_0[0] + prefix_0[1]
        return nonlocal_prefix_sum

    @cute.jit
    def _step_maxima(
        self,
        tTMEM_LOADrS: cute.Tensor,
        tTMEM_LOADrMax,
        nonlocal_end: Int32,
        apply_score_mask: cutlass.Constexpr[bool],
    ) -> Tuple[Float32, Float32]:
        """Max of the step's scores and of its leading nonlocal_end segments.

        The nonlocal prefix max is -inf when the step has no nonlocal column.
        """
        tile_max = -Float32.inf
        step_nonlocal_max = -Float32.inf
        if cutlass.const_expr(
            self.use_tmem_load_reduce
            and not apply_score_mask
            and self.has_nonlocal_lse
        ):
            # One reduced max per 16-column segment: the leading seven cover
            # the nonlocal prefix of a step holding the current block.
            seg_max = cute.make_tensor(
                tTMEM_LOADrMax.iterator,
                cute.make_layout(self.gather_blocks_per_tile),
            )
            prefix_max = fmax(seg_max[0], seg_max[1], seg_max[2])
            prefix_max = fmax(prefix_max, seg_max[3], seg_max[4])
            prefix_max = fmax(prefix_max, seg_max[5], seg_max[6])
            tile_max = fmax(prefix_max, seg_max[7])
            step_nonlocal_max = (
                prefix_max if self._unmasked_step_splits(nonlocal_end) else tile_max
            )
        elif cutlass.const_expr(
            self.use_tmem_load_reduce and not apply_score_mask
        ):
            tile_max = cute.arch.fmax(
                tTMEM_LOADrMax[0, 0, 0], tTMEM_LOADrMax[0, 0, 1]
            )
        elif cutlass.const_expr(self.has_nonlocal_lse and apply_score_mask):
            # Per-segment maxima give both the tile max and the max of the
            # nonlocal prefix (segments before the current block).
            tTMEM_LOADrS_seg = cute.logical_divide(
                tTMEM_LOADrS, cute.make_layout(self.sparse_block_size)
            )
            for seg in cutlass.range_constexpr(self.gather_blocks_per_tile):
                segment_max = fmax_reduce(
                    tTMEM_LOADrS_seg[None, seg].load(), arch=100
                )
                tile_max = fmax(tile_max, segment_max)
                step_nonlocal_max = (
                    tile_max
                    if Int32(seg) < nonlocal_end
                    else step_nonlocal_max
                )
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
            tile_max_0 = fmax(
                tTMEM_LOADrS_max[0, 0], tTMEM_LOADrS_max[1, 0]
            )
            tile_max_1 = fmax(
                tTMEM_LOADrS_max[0, 1], tTMEM_LOADrS_max[1, 1]
            )
            tile_max_2 = fmax(
                tTMEM_LOADrS_max[0, 2], tTMEM_LOADrS_max[1, 2]
            )
            tile_max_3 = fmax(
                tTMEM_LOADrS_max[0, 3], tTMEM_LOADrS_max[1, 3]
            )
            for j in cutlass.range_constexpr(
                2, cute.size(tTMEM_LOADrS_max, mode=[0]), 2
            ):
                if cutlass.const_expr(
                    self.has_nonlocal_lse and j == self.sparse_block_size
                ):
                    # Chain 3 has covered segment 6 only: keep it for the
                    # nonlocal prefix max (segments 0-6) of a step holding
                    # the current block.
                    prefix_max_3 = tile_max_3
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
            if cutlass.const_expr(
                self.has_nonlocal_lse and not apply_score_mask
            ):
                prefix_max = fmax(tile_max_0, tile_max_2, prefix_max_3)
                step_nonlocal_max = (
                    prefix_max
                    if self._unmasked_step_splits(nonlocal_end)
                    else tile_max
                )
        return tile_max, step_nonlocal_max

    @cute.jit
    def _nonlocal_step_refs(
        self,
        step_nonlocal_max: Float32,
        new_max: Float32,
        scale: Float32,
        minus_row_max_scale: Float32,
        dominated_ref_offset: Float32,
    ) -> Tuple[Float32, Float32, cutlass.Boolean]:
        """Normalization reference for the step's nonlocal columns.

        Columns sharing P's reference stay exact; a step whose nonlocal part
        trails the running max by more than NONLOCAL_P_REUSE_MAX_LOG2 switches
        to its own max placed at NONLOCAL_DOMINATED_P_LOG2. An empty nonlocal
        step must not move the reference: it would rescale later nonlocal
        terms against the current block's max.
        """
        step_has_nonlocal = step_nonlocal_max != -Float32.inf
        nonlocal_dominated = step_has_nonlocal & (
            (new_max - step_nonlocal_max) * scale
            > Float32(NONLOCAL_P_REUSE_MAX_LOG2)
        )
        step_nonlocal_ref = (
            step_nonlocal_max + dominated_ref_offset
            if nonlocal_dominated
            else new_max
        )
        step_nonlocal_ref = (
            step_nonlocal_ref
            if step_has_nonlocal
            else Float32(-3.4028234663852886e38)
        )
        minus_nonlocal_ref_scale = (
            Float32(NONLOCAL_DOMINATED_P_LOG2) - step_nonlocal_max * scale
            if nonlocal_dominated
            else minus_row_max_scale
        )
        return step_nonlocal_ref, minus_nonlocal_ref_scale, nonlocal_dominated

    @cute.jit
    def _nonlocal_step_merge(
        self,
        nonlocal_ref: Float32,
        nonlocal_sum: Float32,
        step_ref: Float32,
        step_sum: Float32,
        own_corr: Float32,
        own_running: Float32,
        new_max: Float32,
        scale: Float32,
    ) -> Tuple[Float32, Float32]:
        """Merge the step's nonlocal (ref, sum) into the running pair.

        The larger reference keeps unit weight, so one exp2 rescales the
        other. In the common case the pair tracks the running max and the
        factor is own_corr, which keeps rows without a current block bitwise
        equal to the full LSE.
        """
        old_ref_wins = nonlocal_ref >= step_ref
        merge_corr = own_corr
        if (nonlocal_ref != own_running) | (step_ref != new_max):
            ref_gap = scale * (nonlocal_ref - step_ref)
            merge_corr = cute.math.exp2(
                cute.arch.fmin(ref_gap, 0.0 - ref_gap), fastmath=True
            )
        nonlocal_sum = (
            nonlocal_sum if old_ref_wins else nonlocal_sum * merge_corr
        )
        nonlocal_sum += (
            step_sum * merge_corr if old_ref_wins else step_sum
        )
        nonlocal_ref = nonlocal_ref if old_ref_wins else step_ref
        return nonlocal_ref, nonlocal_sum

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
