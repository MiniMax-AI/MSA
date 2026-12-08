"""SM100/SM103 CuTe DSL kernel for MSA indexer scores and LSE statistics."""

import enum
import math
from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cute_math
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import (
    ClcDynamicPersistentTileScheduler,
    ClcDynamicPersistentTileSchedulerParams,
)
import cuda.bindings.driver as cuda


@dsl_user_op
def fmax3_f32(
    a: cutlass.Float32,
    b: cutlass.Float32,
    c: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Three-input FP32 maximum (PTX ``max.f32 d, a, b, c`` on SM100+)."""

    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "max.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def fmin3_f32(
    a: cutlass.Float32,
    b: cutlass.Float32,
    c: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Three-input FP32 minimum (PTX ``min.f32 d, a, b, c`` on SM100+)."""

    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "min.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def st_shared_v4_f32(
    smem_addr: cutlass.Int32,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """One 128-bit shared-memory store of four FP32 values."""

    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            *[cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_v2_f32(
    smem_addr: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> tuple[cutlass.Float32, cutlass.Float32]:
    """One 64-bit shared-memory load of two FP32 values."""

    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


def _tree_fmax(values):
    """Trace-time balanced maximum tree using three-input FP32 maxima."""

    values = list(values)
    while len(values) > 1:
        merged = []
        for i in range(0, len(values), 3):
            group = values[i : i + 3]
            if len(group) == 3:
                merged.append(fmax3_f32(group[0], group[1], group[2]))
            elif len(group) == 2:
                merged.append(cute.arch.fmax(group[0], group[1]))
            else:
                merged.append(group[0])
        values = merged
    return values[0]


def _merge_lse_pair(m_a, l_a, m_b, l_b):
    """Merge two (max, sum) log2 partition pairs with one exponential."""

    m = cute.arch.fmax(m_a, m_b)
    diff = m_a - m_b
    scale = cute_math.exp2(-cute.arch.fmax(diff, -diff), fastmath=True)
    a_major = diff >= cutlass.Float32(0.0)
    l = cutlass.Float32(
        cutlass.select_(a_major, l_a + l_b * scale, l_b + l_a * scale)
    )
    return m, l


@dsl_user_op
def fmax3_abs_f32(
    a: cutlass.Float32,
    b: cutlass.Float32,
    c: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """max(|a|, |b|, |c|); ptxas folds the absolute values into FMNMX3."""

    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .f32 a0, a1, a2;\n\tabs.f32 a0, $1;\n\tabs.f32 a1, $2;\n\t"
            "abs.f32 a2, $3;\n\tmax.f32 $0, a0, a1, a2;\n\t}",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _tree_fmax_abs(values):
    """Trace-time maximum of absolute values (three-input FP32 maxima)."""

    values = list(values)
    zero = cutlass.Float32(0.0)
    while len(values) > 1:
        merged = []
        for i in range(0, len(values), 3):
            group = values[i : i + 3]
            while len(group) < 3:
                group.append(zero)
            merged.append(fmax3_abs_f32(group[0], group[1], group[2]))
        values = merged
    return values[0]


def _tree_fmin(values):
    """Trace-time balanced minimum tree using three-input FP32 minima."""

    values = list(values)
    while len(values) > 1:
        merged = []
        for i in range(0, len(values), 3):
            group = values[i : i + 3]
            if len(group) == 3:
                merged.append(fmin3_f32(group[0], group[1], group[2]))
            elif len(group) == 2:
                merged.append(cute.arch.fmin(group[0], group[1]))
            else:
                merged.append(group[0])
        values = merged
    return values[0]


@dsl_user_op
def atom_add_shared_u32(
    smem_addr: cutlass.Int32, value: cutlass.Int32, *, loc=None, ip=None
) -> cutlass.Int32:
    """Relaxed CTA-scope shared-memory atomic add; returns the old value."""

    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(value).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_s32(
    smem_addr: cutlass.Int32, value: cutlass.Int32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.volatile.shared.s32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atom_exch_shared_s32(
    smem_addr: cutlass.Int32, value: cutlass.Int32, *, loc=None, ip=None
) -> cutlass.Int32:
    """Relaxed CTA-scope shared-memory atomic exchange; returns the old value."""

    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(value).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.exch.b32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def nanosleep_u32(ns: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        f"nanosleep.u32 {ns};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_v2_f32(
    smem_addr: cutlass.Int32,
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class NamedBarrierIndexerSm100(enum.IntEnum):
    LseReady = enum.auto()
    LseConsumed = enum.auto()
    TmemPtr = enum.auto()
    Final = enum.auto()


class MsaIndexerGemmSm100:
    """Compute maximum QK block scores and LSE statistics for true varlen input."""

    # Task slots of the barrier-free row-LSE merge ring.
    C4_MERGE_SLOTS = 4
    # Int32 words per compressed work-item record; the final record is metadata.
    C4_TASK_WORDS = 8
    # Compressed work ring (c4_ring): the scheduler warp of each CTA consumes
    # the CLC responses, loads each assigned item's record once and publishes
    # it to this shared-memory ring, from which every role takes its next
    # item. Without the ring every role consumes the CLC responses directly.
    C4_RING_SLOTS = 4
    C4_RING_WORDS = 16
    # The leader claims the next item once its K-load warp has fewer than
    # this many published tiles left to issue: late enough that CLC hands
    # items to the clusters that finish first (list-scheduling balance),
    # early enough that the claim latency hides behind the 4 K + 4 TMEM
    # stages still queued for the math warps.
    C4_CLAIM_BACKLOG_TILES = 4
    # Ring items are short (a few tiles each), so the ring scheduler claims
    # further ahead to keep the claim latency off the K-load warp's path.
    C4_RING_CLAIM_BACKLOG_TILES = 8
    # Absolute-unit fast path bound on |raw logit * sm_scale * log2(e)|.
    C4_ABS_RANGE = 100.0
    # Math warpgroups of the compressed round-robin assignment (3 or 4).
    C4_RR_MATH_WGS = 4
    # Prefetch the next part's accumulators while reducing the current one.
    C4_PREFETCH = False
    # Compute fast-path exponentials before the part's range check.
    C4_SPECULATE = False
    # Unrolled fast path for tiles fully visible to every row of the warp.
    C4_FAST_TILES = True
    # Partially visible parts with in-range logits also take the
    # absolute-unit path (causal copies folded into the exponent).
    C4_MASKED_ABS = True
    # Fast tiles load each 4-center block with tcgen05.ld.red (max), which
    # returns the block maxima with the values (SM103 only, ring mode).
    C4_LDRED = True

    def __init__(
        self,
        *,
        q_heads: int = 16,
        kv_heads: int = 1,
        head_dim: int = 128,
        block_size: int = 16,
        q_stages: int = 1,
        k_stages: int = 4,
        acc_stages: int = 4,
        causal: bool = True,
        use_pdl: bool = False,
        use_tmem_load_reduce: bool = False,
        use_fp16_score: bool = False,
        compression_centers: int = 0,
        c4_split: bool = False,
        c4_ring: bool = True,
        tree_mode: bool = False,
    ):
        if (q_heads, kv_heads, head_dim, block_size) != (16, 1, 128, 16):
            raise ValueError("K1 requires Hq=16, Hkv=1, D=128, block_size=16")
        if (k_stages, acc_stages) != (4, 4) or q_stages not in (1, 2):
            raise ValueError("K1 requires q/k/acc stages = 1|2/4/4")
        if not causal:
            raise NotImplementedError("K1 currently requires causal=True")
        if compression_centers not in (0, 4):
            raise ValueError("compression_centers must be 0 or 4")

        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        # Compressed tasks are 4x shorter, so double-buffer Q to prefetch the
        # next task's 16 queries while the current task is still computing.
        self.q_stages = 2 if compression_centers == 4 else q_stages
        self.k_stages = k_stages
        self.acc_stages = acc_stages
        self.causal = causal
        self.use_pdl = use_pdl
        # Compact KI stores four centers per logical block16. One MMA N tile
        # reads 128 adjacent centers covering 512 tokens / 32 logical blocks.
        # The uncompressed mode is shared with the separate tree indexer.
        self.compression_centers = compression_centers
        self.compressed = compression_centers == 4
        # The tree indexer schedules its own planned tiles: compressed tree
        # kernels keep the round-robin compact-center epilogue but none of the
        # prepared compact task records, ring or claim gate.
        self.tree_mode = tree_mode
        if tree_mode and self.compressed:
            c4_split = False
            c4_ring = False
        self.c4_tasks = self.compressed and not tree_mode
        self.centers_per_block = 4
        # The compressed reduction folds four centers per block in registers.
        self.use_tmem_load_reduce = use_tmem_load_reduce and not self.compressed
        self.use_fp16_score = use_fp16_score

        self.io_dtype = cutlass.BFloat16
        self.acc_dtype = cutlass.Float32
        self.score_dtype = cutlass.Float16 if use_fp16_score else cutlass.Float32
        self.cta_group_size = 2
        self.q_per_cta = 8
        self.q_per_cluster = self.cta_group_size * self.q_per_cta
        self.n_block_size = 128
        self.blocks_per_n = self.n_block_size // self.block_size
        # K tokens and logical blocks covered by one N tile of the MMA.
        self.tile_tokens = self.n_block_size * (
            self.compression_centers if self.compressed else 1
        )
        self.tile_blocks = self.tile_tokens // self.block_size
        self.cluster_shape_mnk = (self.cta_group_size, 1, 1)
        self.mma_tiler_mnk = (
            self.q_per_cluster * self.q_heads,
            self.n_block_size,
            self.head_dim,
        )
        self.mma_inst_shape_mnk = (
            self.mma_tiler_mnk[0],
            self.n_block_size,
            16,
        )

        self.num_math_wgs = 3
        self.math_wg0_warp_ids = (0, 1, 2, 3)
        self.math_wg1_warp_ids = (4, 5, 6, 7)
        self.math_wg2_warp_ids = (8, 9, 10, 11)
        self.q_load_warp_id = 12
        self.k_load_warp_id = 13
        self.mma_warp_id = 14
        self.empty_warp_ids = (15,)
        self.num_regs_math = 160
        self.num_regs_other = 32
        # Accumulator columns reduced per register pass of the compressed path.
        self.c4_part_centers = self.n_block_size
        # Compressed tile assignment (a finite strategy chosen from length
        # metadata): split -> each of four warpgroups reduces one 32-center
        # quarter of every tile, which keeps short tasks balanced; otherwise
        # three warpgroups take whole tiles round-robin, reduced as two
        # 64-center halves, which minimizes per-tile overhead on long tasks.
        self.c4_split = bool(c4_split) and self.compressed
        if self.compressed:
            self.c4_part_centers = 64
        # Round-robin with four warpgroups: whole tiles reduced as four
        # 32-center parts (four math warps per scheduler).
        self.c4_rr4 = self.compressed and not self.c4_split and self.C4_RR_MATH_WGS == 4
        if self.c4_rr4:
            self.num_math_wgs = 4
            self.q_load_warp_id = 16
            self.k_load_warp_id = 17
            self.mma_warp_id = 18
            self.empty_warp_ids = (19,)
            self.num_regs_math = 112
            self.c4_part_centers = 32
        # TMEM prefetch of the next 32-center part (round-robin, 4 parts).
        self.c4_prefetch = self.c4_rr4 and self.C4_PREFETCH
        self.c4_speculate = self.compressed and self.C4_SPECULATE
        # Warp-uniform fully visible tiles take an unrolled fast path.
        self.c4_fast_tiles = (
            self.compressed and not self.c4_split and self.C4_FAST_TILES
        )
        # tcgen05.ld.red exists on SM103 only (use_tmem_load_reduce marks it).
        self.c4_ldred = self.C4_LDRED and use_tmem_load_reduce
        # Round-robin tiles rotate globally across tasks; row-LSE partials
        # merge without a per-task barrier (last arriving warp merges).
        # Tree tasks span a whole query cluster's planned tiles, so their row
        # partials merge through the per-task barrier instead.
        self.c4_async_merge = self.compressed and not self.c4_split and not tree_mode
        if self.c4_split:
            self.num_math_wgs = 4
            self.q_load_warp_id = 16
            self.k_load_warp_id = 17
            self.mma_warp_id = 18
            self.empty_warp_ids = (19,)
            self.num_regs_math = 112
            self.c4_part_centers = 32
        # Round-robin compressed tiles fold head maxima through a per-warp
        # shared-memory transpose instead of shuffle halving.
        self.c4_fold_smem = self.compressed and not self.c4_split
        # Ring work distribution (short items) or direct CLC consumption by
        # every role (long items); both claim items dynamically through CLC.
        self.c4_ring = self.compressed and bool(c4_ring)
        # The reducing loads pay off for short ring items and for the tree's
        # fully visible tiles; direct-CLC long items keep one 32-column load
        # per part.
        self.c4_ldred = self.c4_ldred and (self.c4_ring or tree_mode)
        self.clc_scheduler_warp_id = self.empty_warp_ids[0]
        self.math_threads = cute.arch.WARP_SIZE * len(self.math_wg0_warp_ids)
        self.num_math_warps = self.num_math_wgs * len(self.math_wg0_warp_ids)
        self.threads_per_cta = cute.arch.WARP_SIZE * (
            self.num_math_warps + 3 + len(self.empty_warp_ids)
        )
        self.tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")
        self.neg_inf = -1.0e30
        self.log2_e = math.log2(math.e)

    @cute.jit
    def _score_row_base(self, score_row_layout, q_global: cutlass.Int32):
        if cutlass.const_expr(isinstance(score_row_layout, cutlass.Int64)):
            return score_row_layout
        elif cutlass.const_expr(isinstance(score_row_layout, cute.Tensor)):
            # Padded query lanes still execute reduction setup; stores remain
            # predicated. Clamp both the negative CLC sentinel and tail lanes.
            q_safe = max(
                cutlass.Int32(0),
                min(q_global, cutlass.Int32(cute.size(score_row_layout) - 1)),
            )
            return score_row_layout[q_safe]
        else:
            return cutlass.Int64(q_global) * cutlass.Int64(score_row_layout)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        mIdxLse: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        sm_scale: cutlass.Float32,
        batch: cutlass.Int32,
        total_q: cutlass.Int32,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor] = None,
        mChunkInfo: Optional[cute.Tensor] = None,
        mPartials: Optional[cute.Tensor] = None,
        mTaskInfo: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,
        tree: Optional[tuple] = None,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        op = tcgen05.MmaF16BF16Op(
            self.io_dtype,
            self.acc_dtype,
            self.mma_inst_shape_mnk,
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)

        q_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler_mnk,
            self.io_dtype,
            self.q_stages,
        )
        k_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler_mnk,
            self.io_dtype,
            self.k_stages,
        )

        cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)
        cta_layout_vmnk = cute.tiled_divide(cta_layout_mnk, (tiled_mma.thr_id,))

        tma_load_op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        q_tma_atom, q_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mQ,
            cute.select(q_smem_layout, mode=[0, 1, 2]),
            self.mma_tiler_mnk,
            tiled_mma,
            cta_layout_vmnk.shape,
        )
        k_tma_atom, k_tma_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            mK,
            cute.select(k_smem_layout, mode=[0, 1, 2]),
            self.mma_tiler_mnk,
            tiled_mma,
            cta_layout_vmnk.shape,
        )

        @cute.struct
        class SharedStorage:
            # compute-sanitizer racecheck attributes the TMEM column operand of
            # tcgen05.ld.red to the CTA shared window; keeping its first 2 KB
            # (512 columns x 4 B) unused keeps barrier hazards meaningful.
            tmem_alias_guard: cute.struct.MemRange[
                cutlass.Int64, 256 if self.c4_ldred else 1
            ]
            q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.q_stages * 2]
            k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.k_stages * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            clc_mbar_ptr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 16]
            clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            task_ring: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Int32, self.C4_RING_SLOTS * self.C4_RING_WORDS
                ],
                16,
            ]
            ring_full_mbar: cute.struct.MemRange[cutlass.Int64, self.C4_RING_SLOTS]
            ring_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.C4_RING_SLOTS]
            # Cumulative K tiles issued by the K-load warp (ring scheduling).
            k_issued: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32
            partial_l: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float32,
                    self._partial_floats(),
                ],
                128,
            ]
            fold_buf: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self._fold_floats()],
                128,
            ]
            merge_buf: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self._merge_floats()],
                128,
            ]
            merge_ctl: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, 2 * self.C4_MERGE_SLOTS * 4],
                16,
            ]
            merge_free_mbar: cute.struct.MemRange[
                cutlass.Int64, self.C4_MERGE_SLOTS * 4
            ]
            merge_full_mbar: cute.struct.MemRange[
                cutlass.Int64, self.C4_MERGE_SLOTS * 4
            ]

        self.shared_storage = SharedStorage
        sm_scale_log2e = sm_scale * cutlass.Float32(self.log2_e)
        if cutlass.const_expr(mScoreRowOffsets is None):
            score_row_layout = cutlass.Int32(cute.size(mTopkScore, mode=[1]))
        else:
            score_row_layout = mScoreRowOffsets
        mTopkScoreFlat = cute.make_tensor(
            mTopkScore.iterator,
            cute.make_layout(cute.size(mTopkScore)),
        )
        mBlockLseLog2Flat = cute.make_tensor(
            mBlockLseLog2.iterator,
            cute.make_layout(cute.size(mBlockLseLog2)),
        )
        mIdxLseFlat = cute.make_tensor(
            mIdxLse.iterator,
            cute.make_layout(cute.size(mIdxLse)),
        )
        if cutlass.const_expr(self.c4_tasks):
            # One cluster per prepared work item (16-query task or split-K
            # chunk); CLC hands not-yet-launched items to finished clusters.
            num_task_slots = cute.size(mTaskInfo, mode=[0]) // cutlass.Int32(
                self.C4_TASK_WORDS
            ) - 1
        else:
            num_task_slots = (
                total_q + batch * cutlass.Int32(self.q_per_cluster - 1)
            ) // cutlass.Int32(self.q_per_cluster)
        clc_params = ClcDynamicPersistentTileSchedulerParams(
            problem_shape_ntile_mnl=(
                num_task_slots * self.cta_group_size,
                1,
                1,
            ),
            cluster_shape_mnk=self.cluster_shape_mnk,
        )

        self.kernel(
            tiled_mma,
            q_tma_atom,
            q_tma_tensor,
            k_tma_atom,
            k_tma_tensor,
            cta_layout_vmnk,
            q_smem_layout,
            k_smem_layout,
            clc_params,
            mTopkScoreFlat,
            mBlockLseLog2Flat,
            mIdxLseFlat,
            mCuSeqlensQ,
            mCuSeqlensK,
            mTaskBatchIdx,
            mTaskQClusterBegin,
            mFragmentIndices,
            sm_scale_log2e,
            score_row_layout,
            mChunkInfo=mChunkInfo,
            mPartials=mPartials,
            mTaskInfo=mTaskInfo,
            tree=tree,
        ).launch(
            grid=(num_task_slots * self.cta_group_size, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

    def _partial_floats(self) -> int:
        """Row-LSE partials; compressed kernels double-buffer them by task
        parity so the next task never waits for warpgroup 0's read."""

        if self.c4_async_merge:
            return 4
        buffers = 2 if self.compressed else 1
        return buffers * self.num_math_wgs * self.math_threads * 2

    # Per-warp fold buffer: [query in warp][head][block] with a padded head
    # stride (FP32 words) that keeps 128-bit stores and 64-bit loads free of
    # bank conflicts.
    C4_FOLD_HEAD_STRIDE = 36
    C4_FOLD_Q_STRIDE = 16 * 36

    def _merge_floats(self) -> int:
        if not self.c4_async_merge:
            return 4
        return self.C4_MERGE_SLOTS * self.num_math_wgs * self.math_threads * 2

    def _fold_floats(self) -> int:
        if not self.c4_fold_smem:
            return 4
        return self.num_math_warps * 2 * self.C4_FOLD_Q_STRIDE

    @cute.jit
    def _get_seq_lengths(
        self,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        batch_idx: cutlass.Int32,
        q_start: cutlass.Int32,
        k_start: cutlass.Int32,
    ) -> tuple[cutlass.Int32, cutlass.Int32]:
        seq_q = mCuSeqlensQ[batch_idx + cutlass.Int32(1)] - q_start
        seq_k = mCuSeqlensK[batch_idx + cutlass.Int32(1)] - k_start
        return seq_q, seq_k

    @cute.jit
    def _task_seq_global(
        self,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        batch_idx: cutlass.Int32,
    ) -> tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32, cutlass.Int32]:
        q_start = mCuSeqlensQ[batch_idx]
        k_start_idx = (
            batch_idx
            if cutlass.const_expr(mFragmentIndices is None)
            else mFragmentIndices[batch_idx]
        )
        k_start = mCuSeqlensK[k_start_idx]
        seq_q, seq_k = self._get_seq_lengths(
            mCuSeqlensQ,
            mCuSeqlensK,
            batch_idx,
            q_start,
            k_start,
        )
        return q_start, k_start, seq_q, seq_k

    @cute.jit
    def _get_num_k_tiles(
        self,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
    ) -> cutlass.Int32:
        q_cluster_end = q_cluster_begin + cutlass.Int32(self.q_per_cluster)
        if q_cluster_end > seq_q:
            q_cluster_end = seq_q
        visible_k = seq_k - seq_q + q_cluster_end
        if visible_k < cutlass.Int32(0):
            visible_k = cutlass.Int32(0)
        if visible_k > seq_k:
            visible_k = seq_k
        return cute.ceil_div(visible_k, self.tile_tokens)

    @cute.jit
    def _clc_task_metadata(
        self,
        work_tile,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        tree: Optional[tuple] = None,
    ) -> tuple[
        cutlass.Boolean,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
    ]:
        task_idx = work_tile.tile_idx[0] // cutlass.Int32(self.cta_group_size)
        if cutlass.const_expr(self.compressed and tree is None):
            q_start, k_start, seq_q, seq_k, q_cluster_begin, num_k_tiles = (
                self._c4_task_record(work_tile, (0, 1, 2, 3, 4, 5))
            )
            return (
                q_cluster_begin >= cutlass.Int32(0),
                q_cluster_begin,
                q_start,
                k_start,
                seq_q,
                seq_k,
                num_k_tiles,
            )
        lane_idx = cute.arch.lane_idx()
        batch_idx = cutlass.Int32(-1)
        q_cluster_begin = cutlass.Int32(0)
        if lane_idx == cutlass.Int32(0):
            batch_idx = mTaskBatchIdx[task_idx]
            q_cluster_begin = mTaskQClusterBegin[task_idx]
        batch_idx = cute.arch.shuffle_sync(batch_idx, 0)
        q_cluster_begin = cute.arch.shuffle_sync(q_cluster_begin, 0)

        task_valid = batch_idx >= cutlass.Int32(0)
        q_start = cutlass.Int32(0)
        k_start = cutlass.Int32(0)
        seq_q = cutlass.Int32(0)
        seq_k = cutlass.Int32(0)
        num_k_tiles = cutlass.Int32(0)
        if task_valid:
            q_start, k_start, seq_q, seq_k = self._task_seq_global(
                mCuSeqlensQ, mCuSeqlensK, mFragmentIndices, batch_idx
            )
            num_k_tiles = self._get_num_k_tiles(
                seq_q,
                seq_k,
                q_cluster_begin,
            )
        if cutlass.const_expr(tree is not None):
            if task_valid:
                num_k_tiles = tree[0][(q_cluster_begin // self.q_per_cluster, 1)]
        if cutlass.const_expr(self._c4_chunk_info is not None):
            if task_valid:
                num_k_tiles = self._c4_chunk_info[
                    task_idx * cutlass.Int32(3) + cutlass.Int32(1)
                ]
        return (
            task_valid,
            q_cluster_begin,
            q_start,
            k_start,
            seq_q,
            seq_k,
            num_k_tiles,
        )

    def _c4_task_record(self, work_tile, fields):
        """Selected words of a compressed work item: ring work tiles hold the
        shared-memory offset of the item's record (read at the item's start,
        registers are not carried across items), CLC work tiles index the
        record table (a few KB of length metadata, L2-resident)."""

        if cutlass.const_expr(self._ring_mode):
            sRing = self._c4_ring[0]
            base = work_tile.tile_idx[0]
            return [sRing[base + cutlass.Int32(field)] for field in fields]
        task_idx = work_tile.tile_idx[0] // cutlass.Int32(self.cta_group_size)
        base = task_idx * cutlass.Int32(self.C4_TASK_WORDS)
        return [self._c4_task_info[base + cutlass.Int32(f)] for f in fields]

    @cute.jit
    def _c4_chunk_extra(self, work_tile) -> tuple[cutlass.Int32, cutlass.Int32]:
        """First K tile and partial slot (-1: unsplit) of a split-K chunk."""

        tile_begin = cutlass.Int32(0)
        partial_slot = cutlass.Int32(-1)
        if cutlass.const_expr(self.c4_tasks):
            tile_begin, partial_slot = self._c4_task_record(work_tile, (6, 7))
        elif cutlass.const_expr(self._c4_chunk_info is not None):
            task_idx = work_tile.tile_idx[0] // cutlass.Int32(self.cta_group_size)
            tile_begin = self._c4_chunk_info[task_idx * cutlass.Int32(3)]
            partial_slot = self._c4_chunk_info[
                task_idx * cutlass.Int32(3) + cutlass.Int32(2)
            ]
        return tile_begin, partial_slot

    @cute.jit
    def _first_work(self, hw_scheduler):
        """First work tile of a role: CLC block coordinates or ring item 0."""

        if cutlass.const_expr(self._ring_mode):
            work_tile = self._c4_ring_take(cutlass.Int32(0))
        else:
            work_tile = hw_scheduler.initial_work_tile_info()
        return work_tile

    @cute.jit
    def _next_work(self, hw_scheduler, clc_pipe, consumer_state, work_seq):
        """Next work tile of a role: ring item work_seq, or the next CLC
        response (callers advance consumer_state in their loop body)."""

        if cutlass.const_expr(self._ring_mode):
            work_tile = self._c4_ring_take(work_seq)
        else:
            clc_pipe.consumer_wait(consumer_state)
            work_tile = hw_scheduler.get_current_work()
            clc_pipe.consumer_release(consumer_state)
        return work_tile

    @cute.jit
    def _c4_ring_take(self, work_seq):
        """Wait for the role's work_seq-th ring item and free the previous
        one, whose record fields were read at that item's start. Every role
        takes every item in order, so an item counter replaces a pipeline
        state; the returned work tile holds the slot's record offset."""

        sRing, full_mbar, empty_mbar = self._c4_ring
        slot = work_seq % cutlass.Int32(self.C4_RING_SLOTS)
        phase = (work_seq // cutlass.Int32(self.C4_RING_SLOTS)) & cutlass.Int32(1)
        base = slot * cutlass.Int32(self.C4_RING_WORDS)
        cute.arch.mbarrier_wait(full_mbar + slot, phase)
        valid = sRing[base + cutlass.Int32(self.C4_TASK_WORDS)] != cutlass.Int32(0)
        if work_seq > cutlass.Int32(0):
            # Every lane has read the previous record before one lane frees it.
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(
                    empty_mbar
                    + (work_seq - cutlass.Int32(1)) % cutlass.Int32(self.C4_RING_SLOTS)
                )
        return utils.WorkTileInfo((base,), valid)

    @cute.jit
    def _c4_claim_gate(self, published_tiles: cutlass.Int32) -> None:
        """Wait until the K-load warp has fewer than C4_CLAIM_BACKLOG_TILES of
        the published tiles left to issue (polled by one lane)."""

        lane_idx = cute.arch.lane_idx()
        bound = self.C4_CLAIM_BACKLOG_TILES
        if cutlass.const_expr(self._ring_mode):
            bound = self.C4_RING_CLAIM_BACKLOG_TILES
        backlog = published_tiles
        while backlog >= cutlass.Int32(bound):
            k_issued = cutlass.Int32(0)
            if lane_idx == cutlass.Int32(0):
                k_issued = atom_add_shared_u32(self._c4_k_issued, cutlass.Int32(0))
            backlog = published_tiles - cute.arch.shuffle_sync(k_issued, 0)
            if backlog >= cutlass.Int32(bound):
                nanosleep_u32(256)

    @cute.jit
    def _c4_ring_scheduler(
        self,
        hw_scheduler,
        clc_pipe,
        is_leader_cta: cutlass.Boolean,
        mTaskInfo: cute.Tensor,
    ) -> None:
        """Turn CLC-assigned item indices into ring records for all roles.

        Only the leader CTA's scheduler queries CLC; both CTAs receive the
        multicast response and publish the same record to their own ring.
        Roles free an item's slot when they take the next item. Publishing
        waits for a free slot; the next claim waits until the K-load warp
        has nearly issued every published tile (C4_CLAIM_BACKLOG_TILES).
        """

        sRing, full_mbar, empty_mbar = self._c4_ring
        lane_idx = cute.arch.lane_idx()
        clc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            1,
        )
        clc_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            1,
        )
        ring_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.C4_RING_SLOTS,
        )
        published_tiles = cutlass.Int32(0)
        work_tile = hw_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            task_idx = work_tile.tile_idx[0] // cutlass.Int32(self.cta_group_size)
            record = task_idx * cutlass.Int32(self.C4_TASK_WORDS)
            num_k_tiles = mTaskInfo[record + cutlass.Int32(5)]
            cute.arch.mbarrier_wait(empty_mbar + ring_state.index, ring_state.phase)
            if lane_idx == cutlass.Int32(0):
                base = ring_state.index * cutlass.Int32(self.C4_RING_WORDS)
                for word in cutlass.range_constexpr(self.C4_TASK_WORDS):
                    sRing[base + cutlass.Int32(word)] = mTaskInfo[
                        record + cutlass.Int32(word)
                    ]
                sRing[base + cutlass.Int32(self.C4_TASK_WORDS)] = cutlass.Int32(1)
                cute.arch.mbarrier_arrive(full_mbar + ring_state.index)
            ring_state.advance()
            published_tiles = published_tiles + num_k_tiles
            if is_leader_cta:
                self._c4_claim_gate(published_tiles)
                clc_pipe.producer_acquire(clc_producer_state)
                mbarrier_addr = clc_pipe.producer_get_barrier(clc_producer_state)
                hw_scheduler.advance_to_next_work(mbarrier_addr)
                clc_producer_state.advance()
            clc_pipe.consumer_wait(clc_consumer_state)
            work_tile = hw_scheduler.get_current_work()
            clc_pipe.consumer_release(clc_consumer_state)
            clc_consumer_state.advance()
        # End marker: every role leaves its work loop.
        cute.arch.mbarrier_wait(empty_mbar + ring_state.index, ring_state.phase)
        if lane_idx == cutlass.Int32(0):
            base = ring_state.index * cutlass.Int32(self.C4_RING_WORDS)
            sRing[base + cutlass.Int32(self.C4_TASK_WORDS)] = cutlass.Int32(0)
            cute.arch.mbarrier_arrive(full_mbar + ring_state.index)
        if is_leader_cta:
            clc_pipe.producer_tail(clc_producer_state)

    @cute.jit
    def _clc_scheduler(
        self,
        hw_scheduler,
        clc_pipe,
        is_leader_cta: cutlass.Boolean,
    ) -> None:
        consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            1,
        )
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            1,
        )
        published_tiles = cutlass.Int32(0)
        work_tile = hw_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            if is_leader_cta:
                if cutlass.const_expr(self.c4_tasks):
                    # Direct mode: claim like the ring scheduler, once the
                    # K-load warp has nearly issued the assigned items.
                    task_idx = work_tile.tile_idx[0] // cutlass.Int32(
                        self.cta_group_size
                    )
                    published_tiles = published_tiles + self._c4_task_info[
                        task_idx * cutlass.Int32(self.C4_TASK_WORDS)
                        + cutlass.Int32(5)
                    ]
                    self._c4_claim_gate(published_tiles)
                clc_pipe.producer_acquire(producer_state)
                mbarrier_addr = clc_pipe.producer_get_barrier(producer_state)
                hw_scheduler.advance_to_next_work(mbarrier_addr)
                producer_state.advance()
            clc_pipe.consumer_wait(consumer_state)
            work_tile = hw_scheduler.get_current_work()
            clc_pipe.consumer_release(consumer_state)
            consumer_state.advance()
        if is_leader_cta:
            clc_pipe.producer_tail(producer_state)

    @cute.jit
    def _q_producer_clc(
        self,
        hw_scheduler,
        clc_pipe,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        sQ: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        q_mcast_mask: cutlass.Int16,
        q_pipe,
        tree: Optional[tuple] = None,
    ) -> None:
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.q_stages,
        )
        clc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            1,
        )
        work_seq = cutlass.Int32(0)
        work_tile = self._first_work(hw_scheduler)
        while work_tile.is_valid_tile:
            (
                task_valid,
                q_cluster_begin,
                q_start,
                _,
                _,
                _,
                num_k_tiles,
            ) = self._clc_task_metadata(
                work_tile,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTaskBatchIdx,
                mTaskQClusterBegin,
                mFragmentIndices,
                tree=tree,
            )
            if task_valid and num_k_tiles > cutlass.Int32(0):
                q_row_base = (q_start + q_cluster_begin) * cutlass.Int32(self.q_heads)
                mQ_task = cute.domain_offset((q_row_base, 0), mQ)
                gQ = cute.local_tile(
                    mQ_task,
                    cute.slice_(self.mma_tiler_mnk, (None, 0, None)),
                    (None, None),
                )
                thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
                tCgQ = thr_mma.partition_A(gQ)
                tQsQ, tQgQ = cpasync.tma_partition(
                    tma_atom_q,
                    cta_in_cluster_coord_vmnk[2],
                    cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])),
                    cute.group_modes(sQ, 0, 3),
                    cute.group_modes(tCgQ, 0, 3),
                )
                q_pipe.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_q,
                    tQgQ[(None, 0, 0)],
                    tQsQ[(None, producer_state.index)],
                    tma_bar_ptr=q_pipe.producer_get_barrier(producer_state),
                    mcast_mask=q_mcast_mask,
                )
                producer_state.advance()
            # Loop-carried state must be advanced in the loop body itself.
            work_seq = work_seq + cutlass.Int32(1)
            work_tile = self._next_work(
                hw_scheduler, clc_pipe, clc_consumer_state, work_seq
            )
            if cutlass.const_expr(not self._ring_mode):
                clc_consumer_state.advance()
        q_pipe.producer_tail(producer_state)

    @cute.jit
    def _k_producer_clc(
        self,
        hw_scheduler,
        clc_pipe,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        tiled_mma: cute.TiledMma,
        tma_atom_k: cute.CopyAtom,
        mK: cute.Tensor,
        sK: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        k_mcast_mask: cutlass.Int16,
        k_pipe,
        tree: Optional[tuple] = None,
    ) -> None:
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.k_stages,
        )
        clc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            1,
        )
        work_seq = cutlass.Int32(0)
        work_tile = self._first_work(hw_scheduler)
        while work_tile.is_valid_tile:
            (
                task_valid,
                q_cluster_begin,
                _,
                k_start,
                _,
                _,
                num_k_tiles,
            ) = self._clc_task_metadata(
                work_tile,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTaskBatchIdx,
                mTaskQClusterBegin,
                mFragmentIndices,
                tree=tree,
            )
            if task_valid and num_k_tiles > cutlass.Int32(0):
                mK_task = cute.domain_offset((k_start, 0), mK)
                gK = cute.local_tile(
                    mK_task,
                    cute.slice_(self.mma_tiler_mnk, (0, None, None)),
                    (None, None),
                )
                thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
                tCgK = thr_mma.partition_B(gK)
                tKsK, tKgK = cpasync.tma_partition(
                    tma_atom_k,
                    cta_in_cluster_coord_vmnk[1],
                    cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                    cute.group_modes(sK, 0, 3),
                    cute.group_modes(tCgK, 0, 3),
                )
                for k_tile_idx in cutlass.range(num_k_tiles, unroll=1):
                    physical_k_tile = k_tile_idx
                    if cutlass.const_expr(tree is not None):
                        physical_k_tile = tree[1][
                            (q_cluster_begin // self.q_per_cluster, k_tile_idx)
                        ]
                    k_pipe.producer_acquire(producer_state)
                    cute.copy(
                        tma_atom_k,
                        tKgK[(None, physical_k_tile, 0)],
                        tKsK[(None, producer_state.index)],
                        tma_bar_ptr=k_pipe.producer_get_barrier(producer_state),
                        mcast_mask=k_mcast_mask,
                    )
                    producer_state.advance()
            # Loop-carried state must be advanced in the loop body itself.
            work_seq = work_seq + cutlass.Int32(1)
            work_tile = self._next_work(
                hw_scheduler, clc_pipe, clc_consumer_state, work_seq
            )
            if cutlass.const_expr(not self._ring_mode):
                clc_consumer_state.advance()
        k_pipe.producer_tail(producer_state)

    @cute.jit
    def _k_load_c4_task(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_k: cute.CopyAtom,
        mK: cute.Tensor,
        center_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        sK: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        k_mcast_mask: cutlass.Int16,
        k_pipe,
        producer_state,
    ):
        """Issue one task's contiguous compact center tiles."""

        mK_task = cute.domain_offset((center_begin, 0), mK)
        gK = cute.local_tile(
            mK_task,
            cute.slice_(self.mma_tiler_mnk, (0, None, None)),
            (None, None),
        )
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgK = thr_mma.partition_B(gK)
        tKsK, tKgK = cpasync.tma_partition(
            tma_atom_k,
            cta_in_cluster_coord_vmnk[1],
            cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
            cute.group_modes(sK, 0, 3),
            cute.group_modes(tCgK, 0, 3),
        )
        for k_tile_idx in cutlass.range(num_k_tiles, unroll=1):
            k_pipe.producer_acquire(producer_state)
            cute.copy(
                tma_atom_k,
                tKgK[(None, k_tile_idx, 0)],
                tKsK[(None, producer_state.index)],
                tma_bar_ptr=k_pipe.producer_get_barrier(producer_state),
                mcast_mask=k_mcast_mask,
            )
            producer_state.advance()
            if cutlass.const_expr(self.compressed):
                # Progress for the scheduler's claim gate: one lane publishes
                # it atomically (the scheduler polls it atomically).
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    atom_exch_shared_s32(self._c4_k_issued, producer_state.count)
        return producer_state

    @cute.jit
    def _k_producer_c4_clc(
        self,
        hw_scheduler,
        clc_pipe,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        tiled_mma: cute.TiledMma,
        tma_atom_r0: cute.CopyAtom,
        mK_r0: cute.Tensor,
        sK: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        k_mcast_mask: cutlass.Int16,
        k_pipe,
    ) -> None:
        """Load adjacent compact centers; task records hold physical KI offsets."""

        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.k_stages,
        )
        clc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            1,
        )
        work_seq = cutlass.Int32(0)
        work_tile = self._first_work(hw_scheduler)
        while work_tile.is_valid_tile:
            (
                task_valid,
                _,
                _,
                k_start,
                _,
                _,
                num_k_tiles,
            ) = self._clc_task_metadata(
                work_tile,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTaskBatchIdx,
                mTaskQClusterBegin,
                mFragmentIndices,
            )
            if task_valid and num_k_tiles > cutlass.Int32(0):
                chunk_tile_begin, _ = self._c4_chunk_extra(work_tile)
                center_begin = k_start + chunk_tile_begin * cutlass.Int32(
                    self.n_block_size
                )
                producer_state = self._k_load_c4_task(
                    tiled_mma,
                    tma_atom_r0,
                    mK_r0,
                    center_begin,
                    num_k_tiles,
                    sK,
                    cta_layout_vmnk,
                    cta_in_cluster_coord_vmnk,
                    mma_tile_coord_v,
                    k_mcast_mask,
                    k_pipe,
                    producer_state,
                )
            # Loop-carried state must be advanced in the loop body itself.
            work_seq = work_seq + cutlass.Int32(1)
            work_tile = self._next_work(
                hw_scheduler, clc_pipe, clc_consumer_state, work_seq
            )
            if cutlass.const_expr(not self._ring_mode):
                clc_consumer_state.advance()
        k_pipe.producer_tail(producer_state)

    @cute.jit
    def _mma_producer_clc(
        self,
        hw_scheduler,
        clc_pipe,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        q_pipe,
        k_pipe,
        acc_pipe,
        tiled_mma: cute.TiledMma,
        tCrQ: cute.Tensor,
        tCrK: cute.Tensor,
        tCtAcc_staged: cute.Tensor,
        is_leader_cta: cutlass.Boolean,
        tree: Optional[tuple] = None,
    ) -> None:
        q_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            self.q_stages,
        )
        k_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            self.k_stages,
        )
        acc_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.acc_stages,
        )
        num_k_blocks = cute.size(tCrQ, mode=[2])
        clc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            1,
        )
        work_seq = cutlass.Int32(0)
        work_tile = self._first_work(hw_scheduler)
        while work_tile.is_valid_tile:
            (
                task_valid,
                _,
                _,
                _,
                _,
                _,
                num_k_tiles,
            ) = self._clc_task_metadata(
                work_tile,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTaskBatchIdx,
                mTaskQClusterBegin,
                mFragmentIndices,
                tree=tree,
            )
            if is_leader_cta and task_valid and num_k_tiles > cutlass.Int32(0):
                q_pipe.consumer_wait(q_consumer_state)
                for _ in cutlass.range(num_k_tiles, unroll=1):
                    k_pipe.consumer_wait(k_consumer_state)
                    acc_pipe.producer_acquire(acc_producer_state)
                    tCtAcc = tCtAcc_staged[(None, None, None, acc_producer_state.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrQ[(None, None, k_block_idx, q_consumer_state.index)],
                            tCrK[(None, None, k_block_idx, k_consumer_state.index)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    k_pipe.consumer_release(k_consumer_state)
                    k_consumer_state.advance()
                    acc_pipe.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                q_pipe.consumer_release(q_consumer_state)
                q_consumer_state.advance()
            # Loop-carried state must be advanced in the loop body itself.
            work_seq = work_seq + cutlass.Int32(1)
            work_tile = self._next_work(
                hw_scheduler, clc_pipe, clc_consumer_state, work_seq
            )
            if cutlass.const_expr(not self._ring_mode):
                clc_consumer_state.advance()
        if is_leader_cta:
            acc_pipe.producer_tail(acc_producer_state)

    @cute.jit
    def _math_wg_clc(
        self,
        math_wg,
        math_tid: cutlass.Int32,
        hw_scheduler,
        clc_pipe,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tmem_load_reduce_atom: cute.CopyAtom,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        tTR_rBlockMax: cute.Tensor,
        row_m: cutlass.Int32,
        sPartialL: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        mIdxLse: cute.Tensor,
        score_row_layout,
        tree: Optional[tuple] = None,
    ) -> None:
        acc_tile_offset = cutlass.Int32(0)
        task_parity = cutlass.Int32(0)
        clc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            1,
        )
        work_tile = self._first_work(hw_scheduler)
        while work_tile.is_valid_tile:
            (
                _,
                q_cluster_begin,
                q_start,
                _,
                seq_q,
                seq_k,
                num_k_tiles,
            ) = self._clc_task_metadata(
                work_tile,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTaskBatchIdx,
                mTaskQClusterBegin,
                mFragmentIndices,
                tree=tree,
            )
            chunk_tile_begin, chunk_partial_slot = self._c4_chunk_extra(work_tile)
            self._math_wg(
                math_wg,
                math_tid,
                q_start,
                seq_q,
                seq_k,
                q_cluster_begin,
                num_k_tiles,
                acc_tile_offset,
                sm_scale_log2e,
                acc_pipe,
                tmem_tiled_copy,
                tmem_load_reduce_atom,
                tTR_tAcc_staged,
                tTR_rAcc,
                tTR_rBlockMax,
                row_m,
                sPartialL,
                mTopkScore,
                mBlockLseLog2,
                mIdxLse,
                score_row_layout,
                task_parity,
                tile_base=chunk_tile_begin,
                partial_slot=chunk_partial_slot,
                tree=tree,
            )
            acc_tile_offset = acc_tile_offset + num_k_tiles
            task_parity = task_parity + cutlass.Int32(1)
            # task_parity counts this role's items: it is the ring position.
            work_tile = self._next_work(
                hw_scheduler, clc_pipe, clc_consumer_state, task_parity
            )
            if cutlass.const_expr(not self._ring_mode):
                clc_consumer_state.advance()

    @cute.jit
    def _store_block_lse(
        self,
        mBlockLseLog2: cute.Tensor,
        score_row_layout,
        q_start: cutlass.Int32,
        q_local: cutlass.Int32,
        k_tile_idx: cutlass.Int32,
        block_in_tile: int,
        block_lse_log2: cutlass.Float32,
        compact_block_id: Optional[cutlass.Int32] = None,
    ):
        q_global = q_start + q_local
        block_id = k_tile_idx * cutlass.Int32(self.blocks_per_n) + cutlass.Int32(
            block_in_tile
        )
        if cutlass.const_expr(compact_block_id is not None):
            block_id = compact_block_id
        block_offset = self._score_row_base(
            score_row_layout, q_global
        ) + cutlass.Int64(block_id)
        mBlockLseLog2[block_offset] = block_lse_log2

    @cute.jit
    def _head_sum_fold(
        self,
        block_sums,
        block_maxes,
        q_head: cutlass.Int32,
        subgroup_mask: cutlass.Uint32,
    ):
        """Sum per-head block masses over the 16 head lanes of one query.

        ``block_sums[b]`` must already be relative to ``block_maxes[b]``, which
        is uniform over the head lanes. Recursive halving over adjacent block
        pairs leaves head lane ``h`` with block ``head_block`` summed over all
        heads; only lanes with ``head_stores`` own a distinct block.
        """
        num_blocks = len(block_sums)
        all_offsets = (8, 4, 2, 1)
        num_levels = int(math.log2(num_blocks))
        fold_offsets = all_offsets[:num_levels]
        fold_upper = [
            (q_head & cutlass.Int32(offset)) != cutlass.Int32(0)
            for offset in fold_offsets
        ]
        pending = [[] for _ in range(num_levels + 1)]
        for block in cutlass.range_constexpr(num_blocks):
            pending[0].append((block_sums[block], block_maxes[block]))
            for level in cutlass.range_constexpr(num_levels):
                if cutlass.const_expr(len(pending[level]) == 2):
                    (low_s, low_m), (high_s, high_m) = pending[level]
                    pending[level] = []
                    upper = fold_upper[level]
                    send = cutlass.Float32(cutlass.select_(upper, low_s, high_s))
                    keep = cutlass.Float32(cutlass.select_(upper, high_s, low_s))
                    keep_m = cutlass.Float32(cutlass.select_(upper, high_m, low_m))
                    other = cute.arch.shuffle_sync_bfly(
                        send, fold_offsets[level], mask=subgroup_mask
                    )
                    pending[level + 1].append((keep + other, keep_m))
        head_sum, head_max = pending[num_levels][0]
        for offset in all_offsets[num_levels:]:
            head_sum = head_sum + cute.arch.shuffle_sync_bfly(
                head_sum, offset, mask=subgroup_mask
            )
        head_block = cutlass.Int32(0)
        for level in cutlass.range_constexpr(num_levels):
            offset = all_offsets[level]
            head_block = head_block | (
                ((q_head >> cutlass.Int32(int(math.log2(offset)))) & cutlass.Int32(1))
                << cutlass.Int32(level)
            )
        residual_bits = 0
        for offset in all_offsets[num_levels:]:
            residual_bits |= offset
        head_stores = (q_head & cutlass.Int32(residual_bits)) == cutlass.Int32(0)
        return head_sum, head_max, head_block, head_stores

    @cute.jit
    def _reduce_full_block(
        self,
        block_base: cutlass.Constexpr[int],
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        block_max_raw = tTR_rAcc[block_base]
        for token_in_block in cutlass.range_constexpr(1, self.block_size):
            block_max_raw = cute.arch.fmax(
                block_max_raw,
                tTR_rAcc[block_base + token_in_block],
            )
        block_max = block_max_raw * sm_scale_log2e
        block_l_0 = cutlass.Float32(0.0)
        block_l_1 = cutlass.Float32(0.0)
        for token_group in cutlass.range_constexpr(self.block_size // 2):
            token_idx = block_base + token_group * 2
            block_l_0 = block_l_0 + cute_math.exp2(
                tTR_rAcc[token_idx] * sm_scale_log2e - block_max,
                fastmath=True,
            )
            block_l_1 = block_l_1 + cute_math.exp2(
                tTR_rAcc[token_idx + 1] * sm_scale_log2e - block_max,
                fastmath=True,
            )
        return block_max, block_l_0 + block_l_1

    @cute.jit
    def _commit_block(
        self,
        block_in_tile: cutlass.Constexpr[int],
        q_start: cutlass.Int32,
        q_local: cutlass.Int32,
        q_head: cutlass.Int32,
        k_tile_idx: cutlass.Int32,
        block_max: cutlass.Float32,
        block_l: cutlass.Float32,
        mBlockLseLog2: cute.Tensor,
        score_row_layout,
        partial_l: cutlass.Float32,
        partial_m: cutlass.Float32,
        compact_block_id: Optional[cutlass.Int32] = None,
    ) -> tuple[cutlass.Float32, cutlass.Float32, cutlass.Float32]:
        block_score = block_max
        subgroup_mask = cutlass.Uint32(0xFFFF)
        if (q_local & cutlass.Int32(1)) != cutlass.Int32(0):
            subgroup_mask = cutlass.Uint32(0xFFFF0000)
        for offset in (8, 4, 2, 1):
            other = cute.arch.shuffle_sync_bfly(block_score, offset, mask=subgroup_mask)
            block_score = cute.arch.fmax(block_score, other)

        # Merge the 16 head partition functions of this block into one value.
        head_mass = block_l * cute_math.exp2(block_max - block_score, fastmath=True)
        for offset in (8, 4, 2, 1):
            head_mass = head_mass + cute.arch.shuffle_sync_bfly(
                head_mass, offset, mask=subgroup_mask
            )
        if q_head == cutlass.Int32(block_in_tile):
            self._store_block_lse(
                mBlockLseLog2,
                score_row_layout,
                q_start,
                q_local,
                k_tile_idx,
                block_in_tile,
                block_score + cute_math.log2(head_mass, fastmath=True),
                compact_block_id,
            )

        merged_m = cute.arch.fmax(partial_m, block_max)
        partial_l = partial_l * cute_math.exp2(partial_m - merged_m, fastmath=True) + (
            block_l * cute_math.exp2(block_max - merged_m, fastmath=True)
        )
        partial_m = merged_m
        return partial_l, partial_m, block_score

    @cute.jit
    def _reduce_full_acc_tile(
        self,
        use_tmem_load_reduce: cutlass.Constexpr[bool],
        use_credux: cutlass.Constexpr[bool],
        q_start: cutlass.Int32,
        q_local: cutlass.Int32,
        q_head: cutlass.Int32,
        k_tile_idx: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
        tTR_rBlockMax: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        score_row_layout,
        partial_l: cutlass.Float32,
        partial_m: cutlass.Float32,
        compact_slot_base: Optional[cutlass.Int32] = None,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        """Reduce one fully visible K tile.

        With ``compact_slot_base``, every block of the tile is visible, so block
        ``b`` is stored at compact column ``compact_slot_base + b``.
        """
        rBlockL0 = cute.make_rmem_tensor((self.blocks_per_n,), self.acc_dtype)
        rBlockL1 = cute.make_rmem_tensor((self.blocks_per_n,), self.acc_dtype)

        for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
            block_base = block_in_tile * self.block_size
            if cutlass.const_expr(not use_tmem_load_reduce):
                tTR_rBlockMax[(0, block_in_tile)] = tTR_rAcc[block_base]
            rBlockL0[block_in_tile] = cutlass.Float32(0.0)
            rBlockL1[block_in_tile] = cutlass.Float32(0.0)

        if cutlass.const_expr(not use_tmem_load_reduce):
            for token_in_block in cutlass.range_constexpr(1, self.block_size):
                for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
                    block_base = block_in_tile * self.block_size
                    tTR_rBlockMax[(0, block_in_tile)] = cute.arch.fmax(
                        tTR_rBlockMax[(0, block_in_tile)],
                        tTR_rAcc[block_base + token_in_block],
                    )

        tile_max_raw = tTR_rBlockMax[(0, 0)]
        for block_in_tile in cutlass.range_constexpr(1, self.blocks_per_n):
            tile_max_raw = cute.arch.fmax(
                tile_max_raw, tTR_rBlockMax[(0, block_in_tile)]
            )
        tile_max = tile_max_raw * sm_scale_log2e

        for token_group in cutlass.range_constexpr(self.block_size // 2):
            for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
                token_idx = block_in_tile * self.block_size + token_group * 2
                block_max = tTR_rBlockMax[(0, block_in_tile)] * sm_scale_log2e
                exp_arg_0, exp_arg_1 = cute.arch.fma_packed_f32x2(
                    (tTR_rAcc[token_idx], tTR_rAcc[token_idx + 1]),
                    (sm_scale_log2e, sm_scale_log2e),
                    (-block_max, -block_max),
                )
                exp_0 = cute_math.exp2(exp_arg_0, fastmath=True)
                exp_1 = cute_math.exp2(exp_arg_1, fastmath=True)
                rBlockL0[block_in_tile], rBlockL1[block_in_tile] = (
                    cute.arch.fma_packed_f32x2(
                        (exp_0, exp_1),
                        (cutlass.Float32(1.0), cutlass.Float32(1.0)),
                        (
                            rBlockL0[block_in_tile],
                            rBlockL1[block_in_tile],
                        ),
                    )
                )
        tile_l_0 = cutlass.Float32(0.0)
        tile_l_1 = cutlass.Float32(0.0)
        for block_group in cutlass.range_constexpr(self.blocks_per_n // 2):
            block_idx = block_group * 2
            block_l_0 = rBlockL0[block_idx] + rBlockL1[block_idx]
            block_l_1 = rBlockL0[block_idx + 1] + rBlockL1[block_idx + 1]
            rBlockL0[block_idx] = block_l_0
            rBlockL0[block_idx + 1] = block_l_1
            tile_l_0 += block_l_0 * cute_math.exp2(
                tTR_rBlockMax[(0, block_idx)] * sm_scale_log2e - tile_max, fastmath=True
            )
            tile_l_1 += block_l_1 * cute_math.exp2(
                tTR_rBlockMax[(0, block_idx + 1)] * sm_scale_log2e - tile_max,
                fastmath=True,
            )
        tile_l = tile_l_0 + tile_l_1

        q_global = q_start + q_local
        block_id_base = k_tile_idx * cutlass.Int32(self.blocks_per_n)
        if cutlass.const_expr(compact_slot_base is not None):
            block_id_base = compact_slot_base
        for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
            rBlockL1[block_in_tile] = tTR_rBlockMax[(0, block_in_tile)]

        subgroup_mask = cutlass.Uint32(0xFFFF)
        if (q_local & cutlass.Int32(1)) != cutlass.Int32(0):
            subgroup_mask = cutlass.Uint32(0xFFFF0000)
        if cutlass.const_expr(use_credux):
            q_parity = cutlass.Float32(q_local & cutlass.Int32(1))
            for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
                score = rBlockL1[block_in_tile]
                even_score = score + q_parity * cutlass.Float32(self.neg_inf)
                odd_score = score + (cutlass.Float32(1.0) - q_parity) * cutlass.Float32(
                    self.neg_inf
                )
                even_score = cute.arch.warp_redux_sync(even_score, "fmax")
                odd_score = cute.arch.warp_redux_sync(odd_score, "fmax")
                rBlockL1[block_in_tile] = even_score + q_parity * (
                    odd_score - even_score
                )
        else:
            for offset in (8, 4, 2, 1):
                for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
                    other = cute.arch.shuffle_sync_bfly(
                        rBlockL1[block_in_tile],
                        offset,
                        mask=subgroup_mask,
                    )
                    rBlockL1[block_in_tile] = cute.arch.fmax(
                        rBlockL1[block_in_tile], other
                    )

        # Merge the 16 head partition functions of each block into one value.
        head_masses = []
        head_maxes = []
        for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
            head_masses.append(
                rBlockL0[block_in_tile]
                * cute_math.exp2(
                    (tTR_rBlockMax[(0, block_in_tile)] - rBlockL1[block_in_tile])
                    * sm_scale_log2e,
                    fastmath=True,
                )
            )
            head_maxes.append(rBlockL1[block_in_tile] * sm_scale_log2e)
        head_mass, head_max, head_block, head_stores = self._head_sum_fold(
            head_masses, head_maxes, q_head, subgroup_mask
        )
        if head_stores:
            mBlockLseLog2[
                self._score_row_base(score_row_layout, q_global)
                + cutlass.Int64(block_id_base + head_block)
            ] = head_max + cute_math.log2(head_mass, fastmath=True)

        selected_score = cutlass.Float32(self.neg_inf)
        for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
            if q_head == cutlass.Int32(block_in_tile):
                selected_score = rBlockL1[block_in_tile]
        if q_head < cutlass.Int32(self.blocks_per_n):
            topk_offset = (
                self._score_row_base(score_row_layout, q_global)
                + cutlass.Int64(block_id_base)
                + cutlass.Int64(q_head)
            )
            mTopkScore[topk_offset] = (selected_score * sm_scale_log2e).to(
                self.score_dtype
            )

        merged_m = cute.arch.fmax(partial_m, tile_max)
        partial_l = partial_l * cute_math.exp2(partial_m - merged_m, fastmath=True) + (
            tile_l * cute_math.exp2(tile_max - merged_m, fastmath=True)
        )
        partial_m = merged_m
        return partial_l, partial_m

    @cute.jit
    def _c4_general_blocks(
        self,
        part_begin: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
        rM: cute.Tensor,
        rL: cute.Tensor,
        partial_l: cutlass.Float32,
        partial_m: cutlass.Float32,
        tree_part=None,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        """Per-block stabilized LSE with causal copy multiplicities.

        Register center j stands for tokens part_begin + 4 * j + [0, 4); only
        min(max(row_visible_k - (part_begin + 4 * j), 0), 4) of those copies
        are causally visible. Invisible centers already hold -1e30 and blocks
        without a visible token are neither written nor accumulated.
        """

        cpb = self.centers_per_block
        for block_in_part in cutlass.range_constexpr(self.c4_part_centers // cpb):
            if self._c4_block_visible(
                part_begin, row_visible_k, cutlass.Int32(block_in_part), tree_part
            ):
                center = block_in_part * cpb
                block_max = (
                    fmax3_f32(
                        tTR_rAcc[center],
                        tTR_rAcc[center + 1],
                        cute.arch.fmax(tTR_rAcc[center + 2], tTR_rAcc[center + 3]),
                    )
                    * sm_scale_log2e
                )
                block_l = cutlass.Float32(0.0)
                for center_in_block in cutlass.range_constexpr(cpb):
                    copies = row_visible_k - (
                        part_begin + cutlass.Int32((center + center_in_block) * cpb)
                    )
                    copies = cutlass.max(
                        cutlass.min(copies, cutlass.Int32(cpb)), cutlass.Int32(0)
                    )
                    block_l = block_l + cutlass.Float32(copies) * cute_math.exp2(
                        tTR_rAcc[center + center_in_block] * sm_scale_log2e - block_max,
                        fastmath=True,
                    )
                rM[block_in_part] = block_max
                rL[block_in_part] = block_l
                merged_m = cute.arch.fmax(partial_m, block_max)
                partial_l = partial_l * cute_math.exp2(
                    partial_m - merged_m, fastmath=True
                ) + block_l * cute_math.exp2(block_max - merged_m, fastmath=True)
                partial_m = merged_m
        return partial_l, partial_m

    @cute.jit
    def _c4_fast_values_abs(
        self,
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
    ):
        """Absolute-unit block LSEs (log2) and their part sum, unstored.

        Computed before the part's range/visibility check so the
        exponentials do not wait on it; only committed on the fast path.
        """

        cpb = self.centers_per_block
        num_blocks = self.c4_part_centers // cpb
        copies_log2 = cutlass.Float32(math.log2(cpb))
        lse_values = []
        pair_l = []
        acc_l_0 = cutlass.Float32(0.0)
        acc_l_1 = cutlass.Float32(0.0)
        for block_in_part in cutlass.range_constexpr(num_blocks):
            center = block_in_part * cpb
            arg_0, arg_1 = cute.arch.fma_packed_f32x2(
                (tTR_rAcc[center], tTR_rAcc[center + 1]),
                (sm_scale_log2e, sm_scale_log2e),
                (copies_log2, copies_log2),
            )
            arg_2, arg_3 = cute.arch.fma_packed_f32x2(
                (tTR_rAcc[center + 2], tTR_rAcc[center + 3]),
                (sm_scale_log2e, sm_scale_log2e),
                (copies_log2, copies_log2),
            )
            exp_0 = cute_math.exp2(arg_0, fastmath=True)
            exp_1 = cute_math.exp2(arg_1, fastmath=True)
            exp_2 = cute_math.exp2(arg_2, fastmath=True)
            exp_3 = cute_math.exp2(arg_3, fastmath=True)
            sum_02, sum_13 = cute.arch.fma_packed_f32x2(
                (exp_0, exp_1),
                (cutlass.Float32(1.0), cutlass.Float32(1.0)),
                (exp_2, exp_3),
            )
            block_l = sum_02 + sum_13
            lse_values.append(cute_math.log2(block_l, fastmath=True))
            pair_l.append(block_l)
            if cutlass.const_expr(len(pair_l) == 2):
                acc_l_0, acc_l_1 = cute.arch.fma_packed_f32x2(
                    (pair_l[0], pair_l[1]),
                    (cutlass.Float32(1.0), cutlass.Float32(1.0)),
                    (acc_l_0, acc_l_1),
                )
                pair_l = []
        if cutlass.const_expr(len(pair_l) == 1):
            acc_l_0 = acc_l_0 + pair_l[0]
        return lse_values, acc_l_0 + acc_l_1

    @cute.jit
    def _c4_fast_tile_part(
        self,
        part_c: cutlass.Constexpr[int],
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
        head_lse_args: tuple,
        abs_l: cutlass.Float32,
        abs_hi_raw: cutlass.Float32,
        redo_mask: cutlass.Int32,
        fold_addr: cutlass.Int32,
        loaded_maxes=None,
    ):
        """One part of a fully visible tile: block maxima to the fold buffer
        and the absolute-unit block LSEs, without a branch between them.

        The exponentials do not wait for the logit range check: an
        out-of-range part only withholds its row-sum contribution and sets
        its redo bit; the stabilized redo then rewrites its block LSEs.
        """

        cpb = self.centers_per_block
        num_blocks = self.c4_part_centers // cpb
        block_maxes = []
        if cutlass.const_expr(loaded_maxes is not None):
            block_maxes = loaded_maxes
        else:
            for block_in_part in cutlass.range_constexpr(num_blocks):
                center = block_in_part * cpb
                block_maxes.append(
                    fmax3_f32(
                        tTR_rAcc[center],
                        tTR_rAcc[center + 1],
                        cute.arch.fmax(tTR_rAcc[center + 2], tTR_rAcc[center + 3]),
                    )
                )
        for j in cutlass.range_constexpr(num_blocks // 4):
            st_shared_v4_f32(
                fold_addr + cutlass.Int32(16 * j),
                block_maxes[4 * j],
                block_maxes[4 * j + 1],
                block_maxes[4 * j + 2],
                block_maxes[4 * j + 3],
            )
        in_range = _tree_fmax_abs(block_maxes) <= abs_hi_raw
        rL = cute.make_rmem_tensor((num_blocks,), cutlass.Float32)
        part_l = self._c4_fast_blocks_abs(
            sm_scale_log2e,
            tTR_rAcc,
            rL,
            cutlass.Float32(0.0),
        )
        # The head merge needs all 16 head lanes of a query on one path, so
        # one out-of-range head sends the whole query's part to the redo.
        (
            block_begin,
            row_visible_k,
            head_block,
            head_stores,
            fold_upper,
            subgroup_mask,
            row_score_base,
            mBlockLseLog2,
        ) = head_lse_args
        in_range = (
            cute.arch.vote_ballot_sync(in_range) & subgroup_mask
        ) == subgroup_mask
        self._c4_head_lse(
            None,
            rL,
            block_begin + cutlass.Int32(part_c * num_blocks),
            cutlass.Int32(0),
            row_visible_k,
            head_block,
            head_stores and in_range,
            fold_upper,
            subgroup_mask,
            row_score_base,
            mBlockLseLog2,
        )
        abs_l = abs_l + cutlass.Float32(
            cutlass.select_(in_range, part_l, cutlass.Float32(0.0))
        )
        redo_mask = redo_mask | cutlass.Int32(
            cutlass.select_(in_range, cutlass.Int32(0), cutlass.Int32(1 << part_c))
        )
        return abs_l, redo_mask

    @cute.jit
    def _c4_fast_blocks_abs(
        self,
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
        rL: cute.Tensor,
        abs_l: cutlass.Float32,
    ) -> cutlass.Float32:
        """Fully visible blocks whose logits lie within +-C4_ABS_RANGE (log2).

        Exponentials are taken in absolute log2 units with the four visible
        copies folded into the argument (2^(s + 2) = 4 * 2^s), so each block
        LSE is a single log2 and the row sum needs no rescaling. Blocks are
        summed in pairs with packed FP32 adds.
        """

        cpb = self.centers_per_block
        num_blocks = self.c4_part_centers // cpb
        copies_log2 = cutlass.Float32(math.log2(cpb))
        one = cutlass.Float32(1.0)
        acc_l_0 = cutlass.Float32(0.0)
        acc_l_1 = cutlass.Float32(0.0)
        for pair in cutlass.range_constexpr(num_blocks // 2):
            exps = []
            for half in cutlass.range_constexpr(2):
                center = (2 * pair + half) * cpb
                for k in cutlass.range_constexpr(2):
                    arg_a, arg_b = cute.arch.fma_packed_f32x2(
                        (tTR_rAcc[center + 2 * k], tTR_rAcc[center + 2 * k + 1]),
                        (sm_scale_log2e, sm_scale_log2e),
                        (copies_log2, copies_log2),
                    )
                    exps.append(cute_math.exp2(arg_a, fastmath=True))
                    exps.append(cute_math.exp2(arg_b, fastmath=True))
            # exps[0:4] block 2p, exps[4:8] block 2p + 1.
            s01_0, s01_1 = cute.arch.fma_packed_f32x2(
                (exps[0], exps[4]), (one, one), (exps[1], exps[5])
            )
            s23_0, s23_1 = cute.arch.fma_packed_f32x2(
                (exps[2], exps[6]), (one, one), (exps[3], exps[7])
            )
            block_l_0, block_l_1 = cute.arch.fma_packed_f32x2(
                (s01_0, s01_1), (one, one), (s23_0, s23_1)
            )
            rL[2 * pair] = block_l_0
            rL[2 * pair + 1] = block_l_1
            acc_l_0, acc_l_1 = cute.arch.fma_packed_f32x2(
                (block_l_0, block_l_1), (one, one), (acc_l_0, acc_l_1)
            )
        return abs_l + (acc_l_0 + acc_l_1)

    @cute.jit
    def _c4_masked_blocks_abs(
        self,
        part_visible: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
        rL: cute.Tensor,
        abs_l: cutlass.Float32,
    ) -> cutlass.Float32:
        """Partially visible part whose visible logits lie within range.

        The absolute-unit sums of _c4_fast_blocks_abs with causal copy
        counts: invisible centers already hold -1e30 (their exponentials
        flush to zero) and the boundary center takes log2 of its visible
        copies instead of log2(4). Blocks without a visible token are
        neither written nor accumulated (their sums are exactly zero).
        """

        cpb = self.centers_per_block
        num_blocks = self.c4_part_centers // cpb
        one = cutlass.Float32(1.0)
        copies_log2 = cutlass.Float32(math.log2(cpb))
        boundary = part_visible >> cutlass.Int32(2)
        boundary_copies = part_visible & cutlass.Int32(cpb - 1)
        boundary_log2 = cutlass.Float32(
            cutlass.select_(
                boundary_copies == cutlass.Int32(1),
                cutlass.Float32(0.0),
                cutlass.select_(
                    boundary_copies == cutlass.Int32(2),
                    cutlass.Float32(1.0),
                    cutlass.Float32(math.log2(3.0)),
                ),
            )
        )
        weights = [
            cutlass.Float32(
                cutlass.select_(
                    boundary == cutlass.Int32(center), boundary_log2, copies_log2
                )
            )
            for center in range(self.c4_part_centers)
        ]
        acc_l_0 = cutlass.Float32(0.0)
        acc_l_1 = cutlass.Float32(0.0)
        for pair in cutlass.range_constexpr(num_blocks // 2):
            exps = []
            for half in cutlass.range_constexpr(2):
                center = (2 * pair + half) * cpb
                for k in cutlass.range_constexpr(2):
                    arg_a, arg_b = cute.arch.fma_packed_f32x2(
                        (tTR_rAcc[center + 2 * k], tTR_rAcc[center + 2 * k + 1]),
                        (sm_scale_log2e, sm_scale_log2e),
                        (weights[center + 2 * k], weights[center + 2 * k + 1]),
                    )
                    exps.append(cute_math.exp2(arg_a, fastmath=True))
                    exps.append(cute_math.exp2(arg_b, fastmath=True))
            s01_0, s01_1 = cute.arch.fma_packed_f32x2(
                (exps[0], exps[4]), (one, one), (exps[1], exps[5])
            )
            s23_0, s23_1 = cute.arch.fma_packed_f32x2(
                (exps[2], exps[6]), (one, one), (exps[3], exps[7])
            )
            block_l_0, block_l_1 = cute.arch.fma_packed_f32x2(
                (s01_0, s01_1), (one, one), (s23_0, s23_1)
            )
            if cutlass.Int32(2 * pair * self.block_size) < part_visible:
                rL[2 * pair] = block_l_0
            if cutlass.Int32((2 * pair + 1) * self.block_size) < part_visible:
                rL[2 * pair + 1] = block_l_1
            acc_l_0, acc_l_1 = cute.arch.fma_packed_f32x2(
                (block_l_0, block_l_1), (one, one), (acc_l_0, acc_l_1)
            )
        return abs_l + (acc_l_0 + acc_l_1)

    @cute.jit
    def _c4_head_fold(
        self,
        low: cutlass.Float32,
        high: cutlass.Float32,
        offset: cutlass.Constexpr[int],
        upper: cutlass.Boolean,
        subgroup_mask: cutlass.Uint32,
    ) -> cutlass.Float32:
        """One recursive-halving exchange: keep one block, send the other."""

        send = cutlass.Float32(cutlass.select_(upper, low, high))
        keep = cutlass.Float32(cutlass.select_(upper, high, low))
        other = cute.arch.shuffle_sync_bfly(send, offset, mask=subgroup_mask)
        return cute.arch.fmax(keep, other)

    @cute.jit
    def _c4_block_maxes(
        self,
        part_begin: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        tTR_rAcc: cute.Tensor,
    ):
        """Mask invisible centers and form the raw block maxima of one part.

        Returns whether the part is fully visible, the raw span maximum and
        minimum of the block maxima, and the block maxima themselves.
        """

        cpb = self.centers_per_block
        num_blocks = self.c4_part_centers // cpb
        part_tokens = num_blocks * self.block_size
        part_full = part_begin + cutlass.Int32(part_tokens) <= row_visible_k
        # One select per center against the row's visible tokens in this part
        # (a per-center conditional store compiles into a select cascade).
        part_visible = row_visible_k - part_begin
        neg_inf = cutlass.Float32(self.neg_inf)
        if not part_full:
            for center in cutlass.range_constexpr(self.c4_part_centers):
                tTR_rAcc[center] = cutlass.Float32(
                    cutlass.select_(
                        cutlass.Int32(center * cpb) < part_visible,
                        tTR_rAcc[center],
                        neg_inf,
                    )
                )
        block_maxes = []
        for block_in_part in cutlass.range_constexpr(num_blocks):
            center = block_in_part * cpb
            block_maxes.append(
                fmax3_f32(
                    tTR_rAcc[center],
                    tTR_rAcc[center + 1],
                    cute.arch.fmax(tTR_rAcc[center + 2], tTR_rAcc[center + 3]),
                )
            )
        if cutlass.const_expr(self.compressed):
            # The absolute fast path needs only max |block max|.
            span_abs_raw = _tree_fmax_abs(block_maxes)
            return part_full, span_abs_raw, -span_abs_raw, block_maxes
        span_max_raw = _tree_fmax(block_maxes)
        span_min_raw = _tree_fmin(block_maxes)
        return part_full, span_max_raw, span_min_raw, block_maxes

    @cute.jit
    def _c4_store_slot(
        self,
        row_score_base: cutlass.Int64,
        block_begin: cutlass.Int32,
        block_in_part: cutlass.Int32,
        tree_part,
    ) -> cutlass.Int64:
        """Compact score / LSE slot of one block of a part. Tree parts pack
        their visible blocks densely from ``store_base`` in block order."""

        if cutlass.const_expr(tree_part is None):
            return row_score_base + cutlass.Int64(block_begin + block_in_part)
        part_mask, store_base = tree_part
        lower = (cutlass.Uint32(1) << cutlass.Uint32(block_in_part)) - cutlass.Uint32(1)
        return store_base + cutlass.Int64(
            cute.arch.popc(cutlass.Uint32(part_mask) & lower).to(cutlass.Int32)
        )

    @cute.jit
    def _c4_block_visible(
        self,
        part_begin: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        block_in_part: cutlass.Int32,
        tree_part,
    ) -> cutlass.Boolean:
        visible = part_begin + block_in_part * cutlass.Int32(self.block_size) < row_visible_k
        if cutlass.const_expr(tree_part is not None):
            visible = visible and (
                (tree_part[0] >> block_in_part) & cutlass.Int32(1)
            ) != cutlass.Int32(0)
        return visible

    @cute.jit
    def _c4_head_scores(
        self,
        block_maxes,
        part_begin: cutlass.Int32,
        block_begin: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        head_block: cutlass.Int32,
        head_stores: cutlass.Boolean,
        fold_upper,
        subgroup_mask: cutlass.Uint32,
        row_score_base: cutlass.Int64,
        sm_scale_log2e: cutlass.Float32,
        mTopkScore: cute.Tensor,
    ) -> None:
        """Fold block maxima over the 16 head lanes of each query and store.

        Recursive halving over adjacent block pairs: head lane h ends with the
        head maximum of block head_block of this part (remaining head bits
        are folded by plain butterflies).
        """

        num_blocks = len(block_maxes)
        all_offsets = (8, 4, 2, 1)
        num_levels = int(math.log2(num_blocks))
        fold_offsets = all_offsets[:num_levels]
        pending = [[], [], [], [], []][: num_levels + 1]
        for block_in_part in cutlass.range_constexpr(num_blocks):
            pending[0].append(block_maxes[block_in_part])
            for level in cutlass.range_constexpr(num_levels):
                if cutlass.const_expr(len(pending[level]) == 2):
                    low, high = pending[level]
                    pending[level] = []
                    pending[level + 1].append(
                        self._c4_head_fold(
                            low,
                            high,
                            fold_offsets[level],
                            fold_upper[level],
                            subgroup_mask,
                        )
                    )
        head_score = pending[num_levels][0]
        for offset in all_offsets[num_levels:]:
            head_score = cute.arch.fmax(
                head_score,
                cute.arch.shuffle_sync_bfly(head_score, offset, mask=subgroup_mask),
            )
        if head_stores and (
            part_begin + head_block * cutlass.Int32(self.block_size) < row_visible_k
        ):
            mTopkScore[row_score_base + cutlass.Int64(block_begin + head_block)] = (
                head_score * sm_scale_log2e
            ).to(self.score_dtype)

    @cute.jit
    def _c4_head_lse(
        self,
        rM: Optional[cute.Tensor],
        rL: cute.Tensor,
        block_begin: cutlass.Int32,
        part_begin: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        head_block: cutlass.Int32,
        head_stores: cutlass.Boolean,
        fold_upper,
        subgroup_mask: cutlass.Uint32,
        row_score_base: cutlass.Int64,
        mBlockLseLog2: cute.Tensor,
        tree_part=None,
    ) -> None:
        """Merge per-head block partition functions over the 16 head lanes.

        Same recursive halving as _c4_head_scores. With ``rM`` the lanes carry
        stabilized (max, sum) pairs and each exchange costs one exponential;
        without it ``rL`` holds absolute-unit sums (reference 0) that merge by
        plain addition. Blocks without a visible token hold a zero sum on
        every head lane and are not stored.
        """

        num_blocks = cute.size(rL)
        all_offsets = (8, 4, 2, 1)
        num_levels = int(math.log2(num_blocks))
        fold_offsets = all_offsets[:num_levels]
        pending = [[] for _ in range(num_levels + 1)]
        zero = cutlass.Float32(0.0)
        for block_in_part in cutlass.range_constexpr(num_blocks):
            m = zero
            if cutlass.const_expr(rM is not None):
                m = rM[block_in_part]
            pending[0].append((m, rL[block_in_part]))
            for level in cutlass.range_constexpr(num_levels):
                if cutlass.const_expr(len(pending[level]) == 2):
                    (low_m, low_l), (high_m, high_l) = pending[level]
                    pending[level] = []
                    upper = fold_upper[level]
                    send_l = cutlass.Float32(cutlass.select_(upper, low_l, high_l))
                    keep_l = cutlass.Float32(cutlass.select_(upper, high_l, low_l))
                    other_l = cute.arch.shuffle_sync_bfly(
                        send_l, fold_offsets[level], mask=subgroup_mask
                    )
                    if cutlass.const_expr(rM is None):
                        pending[level + 1].append((zero, keep_l + other_l))
                    else:
                        send_m = cutlass.Float32(cutlass.select_(upper, low_m, high_m))
                        keep_m = cutlass.Float32(cutlass.select_(upper, high_m, low_m))
                        other_m = cute.arch.shuffle_sync_bfly(
                            send_m, fold_offsets[level], mask=subgroup_mask
                        )
                        pending[level + 1].append(
                            _merge_lse_pair(keep_m, keep_l, other_m, other_l)
                        )
        head_m, head_l = pending[num_levels][0]
        for offset in all_offsets[num_levels:]:
            other_l = cute.arch.shuffle_sync_bfly(head_l, offset, mask=subgroup_mask)
            if cutlass.const_expr(rM is None):
                head_l = head_l + other_l
            else:
                other_m = cute.arch.shuffle_sync_bfly(head_m, offset, mask=subgroup_mask)
                head_m, head_l = _merge_lse_pair(head_m, head_l, other_m, other_l)
        if head_stores and self._c4_block_visible(
            part_begin, row_visible_k, head_block, tree_part
        ):
            mBlockLseLog2[
                self._c4_store_slot(row_score_base, block_begin, head_block, tree_part)
            ] = head_m + cute_math.log2(head_l, fastmath=True)

    @cute.jit
    def _c4_fold_scores_smem(
        self,
        fold_read_addr: cutlass.Int32,
        q_valid: cutlass.Boolean,
        tile_begin: cutlass.Int32,
        tile_block_begin: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        row_score_base: cutlass.Int64,
        sm_scale_log2e: cutlass.Float32,
        mTopkScore: cute.Tensor,
        tree_tile=None,
    ) -> None:
        """Head maxima of two adjacent blocks of this lane's query.

        Lane L serves query L // 16 (its own row's query) and blocks
        2 * (L % 16) + {0, 1} of the tile, reading the 16 head maxima each
        thread stored for those blocks. With ``tree_tile`` only blocks in the
        row's tile mask are stored, densely from the tile's first slot.
        """

        cute.arch.sync_warp()
        xs = []
        ys = []
        for h in cutlass.range_constexpr(self.q_heads):
            x, y = ld_shared_v2_f32(
                fold_read_addr + cutlass.Int32(4 * h * self.C4_FOLD_HEAD_STRIDE)
            )
            xs.append(x)
            ys.append(y)
        cute.arch.sync_warp()
        max_x = _tree_fmax(xs)
        max_y = _tree_fmax(ys)
        block_pair = cute.arch.lane_idx() & cutlass.Int32(15)
        b0 = block_pair * cutlass.Int32(2)
        if q_valid:
            token0 = tile_begin + b0 * cutlass.Int32(self.block_size)
            visible_x = token0 < row_visible_k
            visible_y = token0 + cutlass.Int32(self.block_size) < row_visible_k
            score_off = row_score_base + cutlass.Int64(tile_block_begin + b0)
            next_off = score_off + cutlass.Int64(1)
            if cutlass.const_expr(tree_tile is not None):
                tile_mask = cutlass.Uint32(tree_tile[0])
                bit_x = (tile_mask >> cutlass.Uint32(b0)) & cutlass.Uint32(1)
                bit_y = (tile_mask >> cutlass.Uint32(b0 + 1)) & cutlass.Uint32(1)
                visible_x = visible_x and bit_x != cutlass.Uint32(0)
                visible_y = visible_y and bit_y != cutlass.Uint32(0)
                lower = (cutlass.Uint32(1) << cutlass.Uint32(b0)) - cutlass.Uint32(1)
                score_off = row_score_base + cutlass.Int64(
                    tile_block_begin
                    + cute.arch.popc(tile_mask & lower).to(cutlass.Int32)
                )
                next_off = score_off + cutlass.Int64(bit_x.to(cutlass.Int32))
            if visible_x:
                mTopkScore[score_off] = (max_x * sm_scale_log2e).to(self.score_dtype)
            if visible_y:
                mTopkScore[next_off] = (max_y * sm_scale_log2e).to(self.score_dtype)

    @cute.jit
    def _reduce_c4_part(
        self,
        part_begin: cutlass.Int32,
        block_begin: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        q_head: cutlass.Int32,
        head_block: cutlass.Int32,
        head_stores: cutlass.Boolean,
        fold_upper,
        subgroup_mask: cutlass.Uint32,
        row_score_base: cutlass.Int64,
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        partial_l: cutlass.Float32,
        partial_m: cutlass.Float32,
        abs_l: cutlass.Float32,
        abs_hi_raw: cutlass.Float32,
        fold_addr: cutlass.Int32 = 0,
        tree_part=None,
    ) -> tuple[cutlass.Float32, cutlass.Float32, cutlass.Float32]:
        """Reduce one register part (c4_part_centers centers) for one row.

        ``tree_part`` = (8-bit visible-block mask of the part, compact slot of
        its first visible block) restricts the part to a tree plan's blocks.

        Block maxima come first; the head-score folds are issued inside each
        LSE branch so their shuffle latency overlaps the exponentials. The
        fast branch shares the span maximum (four copies per center); the
        general branch stabilizes per block with causal copy counts.
        """

        part_full, span_max_raw, span_min_raw, block_maxes = self._c4_block_maxes(
            part_begin, row_visible_k, tTR_rAcc
        )
        if cutlass.const_expr(tree_part is not None):
            # Blocks outside the tree mask behave like causally invisible ones.
            neg_inf = cutlass.Float32(self.neg_inf)
            cpb = self.centers_per_block
            for block_in_part in cutlass.range_constexpr(len(block_maxes)):
                hidden = (
                    (tree_part[0] >> cutlass.Int32(block_in_part)) & cutlass.Int32(1)
                ) == cutlass.Int32(0)
                for c in cutlass.range_constexpr(cpb):
                    center = block_in_part * cpb + c
                    tTR_rAcc[center] = cutlass.Float32(
                        cutlass.select_(hidden, neg_inf, tTR_rAcc[center])
                    )
                block_maxes[block_in_part] = cutlass.Float32(
                    cutlass.select_(hidden, neg_inf, block_maxes[block_in_part])
                )
            part_full = part_full and tree_part[0] == cutlass.Int32(
                (1 << len(block_maxes)) - 1
            )
        # Per-head block partition functions as (log2 max, sum) pairs; the
        # absolute-unit paths use reference 0. Blocks without a visible token
        # keep a zero sum and are never stored after the head merge.
        rM = cute.make_rmem_tensor((len(block_maxes),), cutlass.Float32)
        rL = cute.make_rmem_tensor((len(block_maxes),), cutlass.Float32)
        for block_in_part in cutlass.range_constexpr(len(block_maxes)):
            rM[block_in_part] = cutlass.Float32(0.0)
            rL[block_in_part] = cutlass.Float32(0.0)
        if cutlass.const_expr(self.c4_fold_smem):
            for j in cutlass.range_constexpr(len(block_maxes) // 4):
                st_shared_v4_f32(
                    fold_addr + cutlass.Int32(16 * j),
                    block_maxes[4 * j],
                    block_maxes[4 * j + 1],
                    block_maxes[4 * j + 2],
                    block_maxes[4 * j + 3],
                )
        spec_lse = []
        spec_l = cutlass.Float32(0.0)
        if cutlass.const_expr(self.c4_speculate):
            spec_lse, spec_l = self._c4_fast_values_abs(sm_scale_log2e, tTR_rAcc)
        if part_full and (span_max_raw <= abs_hi_raw):
            if cutlass.const_expr(not self.c4_fold_smem):
                self._c4_head_scores(
                    block_maxes,
                    part_begin,
                    block_begin,
                    row_visible_k,
                    head_block,
                    head_stores,
                    fold_upper,
                    subgroup_mask,
                    row_score_base,
                    sm_scale_log2e,
                    mTopkScore,
                )
            if cutlass.const_expr(self.c4_speculate):
                for block_in_part in cutlass.range_constexpr(len(spec_lse)):
                    rM[block_in_part] = spec_lse[block_in_part]
                    rL[block_in_part] = cutlass.Float32(1.0)
                abs_l = abs_l + spec_l
            else:
                abs_l = self._c4_fast_blocks_abs(
                    sm_scale_log2e,
                    tTR_rAcc,
                    rL,
                    abs_l,
                )
        else:
            if cutlass.const_expr(not self.c4_fold_smem):
                self._c4_head_scores(
                    block_maxes,
                    part_begin,
                    block_begin,
                    row_visible_k,
                    head_block,
                    head_stores,
                    fold_upper,
                    subgroup_mask,
                    row_score_base,
                    sm_scale_log2e,
                    mTopkScore,
                )
            use_masked = cutlass.Boolean(False)
            part_visible = row_visible_k - part_begin
            if cutlass.const_expr(self.C4_MASKED_ABS and self.compressed):
                # A partially visible part (invisible centers already hold
                # -1e30) keeps the absolute-unit path when the block maxima
                # of its visible blocks lie in range; a fully visible part
                # reaches here only out of range, where this check fails.
                visible_abs = _tree_fmax_abs(
                    [
                        cutlass.Float32(
                            cutlass.select_(
                                self._c4_block_visible(
                                    part_begin,
                                    row_visible_k,
                                    cutlass.Int32(block_in_part),
                                    tree_part,
                                ),
                                block_maxes[block_in_part],
                                cutlass.Float32(0.0),
                            )
                        )
                        for block_in_part in range(len(block_maxes))
                    ]
                )
                use_masked = visible_abs <= abs_hi_raw
            if use_masked:
                abs_l = self._c4_masked_blocks_abs(
                    part_visible,
                    sm_scale_log2e,
                    tTR_rAcc,
                    rL,
                    abs_l,
                )
            else:
                partial_l, partial_m = self._c4_general_blocks(
                    part_begin,
                    row_visible_k,
                    sm_scale_log2e,
                    tTR_rAcc,
                    rM,
                    rL,
                    partial_l,
                    partial_m,
                    tree_part,
                )
        self._c4_head_lse(
            rM,
            rL,
            block_begin,
            part_begin,
            row_visible_k,
            head_block,
            head_stores,
            fold_upper,
            subgroup_mask,
            row_score_base,
            mBlockLseLog2,
            tree_part,
        )
        return partial_l, partial_m, abs_l

    @cute.jit
    def _math_wg_tiles_c4(
        self,
        math_wg,
        q_valid: cutlass.Boolean,
        q_start: cutlass.Int32,
        q_local: cutlass.Int32,
        q_head: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        acc_tile_offset: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_atom: cute.CopyAtom,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        score_row_layout,
        tile_base: cutlass.Int32 = 0,
        tree: Optional[tuple] = None,
        num_full_k_tiles: cutlass.Int32 = 0,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        """Compressed-center tiles: every warpgroup reduces its part of each.

        With ``tree`` the slots walk the cluster's planned physical tiles; the
        leading ``num_full_k_tiles`` are fully visible to every query of the
        cluster (fast path) and the rest apply the (query, tile) block mask,
        storing visible blocks densely from the tile's compact slot base.

        Each 128-center tile is split into num_math_wgs parts of
        c4_part_centers centers; warpgroup w loads only part w, so only that
        many accumulators are live in registers, and the TMEM stage is
        released once every warpgroup has loaded its part.
        """

        subgroup_mask = cutlass.Uint32(0xFFFF)
        if (q_local & cutlass.Int32(1)) != cutlass.Int32(0):
            subgroup_mask = cutlass.Uint32(0xFFFF0000)
        part_blocks = self.c4_part_centers // self.centers_per_block
        num_levels = int(math.log2(part_blocks))
        all_offsets = (8, 4, 2, 1)
        fold_upper = [
            (q_head & cutlass.Int32(offset)) != cutlass.Int32(0)
            for offset in all_offsets[:num_levels]
        ]
        # Level l of the fold keeps the block whose index bit l equals the
        # lane's head bit at that level's offset.
        head_block = cutlass.Int32(0)
        for level in cutlass.range_constexpr(num_levels):
            offset = all_offsets[level]
            head_block = head_block | (
                ((q_head >> cutlass.Int32(int(math.log2(offset)))) & cutlass.Int32(1))
                << cutlass.Int32(level)
            )
        residual_bits = 0
        for offset in all_offsets[num_levels:]:
            residual_bits |= offset
        head_stores = (q_head & cutlass.Int32(residual_bits)) == cutlass.Int32(0)
        row_score_base = self._score_row_base(score_row_layout, q_start + q_local)
        num_parts = self.n_block_size // self.c4_part_centers
        chunks_per_part = cute.size(tTR_tAcc_staged, mode=[1]) // num_parts
        # Split: warpgroup w reduces part w of every tile, so tasks of any
        # length keep all warpgroups equally busy. Round-robin: warpgroup w
        # reduces every part of tiles w, w + W, ...
        first_tile = cutlass.Int32(0)
        tile_step = 1
        parts_per_wg = 1
        if cutlass.const_expr(not self.c4_split):
            first_tile = cutlass.Int32(math_wg)
            if cutlass.const_expr(self.c4_async_merge):
                # Global round-robin: warpgroup w takes the task's tiles whose
                # global accumulator index is congruent to w.
                first_tile = (
                    cutlass.Int32(math_wg + self.num_math_wgs)
                    - acc_tile_offset % cutlass.Int32(self.num_math_wgs)
                ) % cutlass.Int32(self.num_math_wgs)
            tile_step = self.num_math_wgs
            parts_per_wg = num_parts

        fold_write_addr = cutlass.Int32(0)
        fold_read_addr = cutlass.Int32(0)
        if cutlass.const_expr(self.c4_fold_smem):
            warp_in_math = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = cute.arch.lane_idx()
            warp_base = self._c4_fold_base + warp_in_math * cutlass.Int32(
                4 * 2 * self.C4_FOLD_Q_STRIDE
            )
            fold_write_addr = warp_base + cutlass.Int32(4) * (
                (lane >> cutlass.Int32(4)) * cutlass.Int32(self.C4_FOLD_Q_STRIDE)
                + (lane & cutlass.Int32(15)) * cutlass.Int32(self.C4_FOLD_HEAD_STRIDE)
            )
            fold_read_addr = warp_base + cutlass.Int32(4) * (
                (lane >> cutlass.Int32(4)) * cutlass.Int32(self.C4_FOLD_Q_STRIDE)
                + (lane & cutlass.Int32(15)) * cutlass.Int32(2)
            )

        if cutlass.const_expr(self.c4_prefetch):
            # The unrolled prefetch pipeline below replaces the part loop.
            parts_per_wg = 0
        partial_l = cutlass.Float32(0.0)
        partial_m = cutlass.Float32(self.neg_inf)
        # Fully visible parts whose raw logits stay within +-abs_hi_raw take
        # the absolute-unit path; abs_l accumulates their sum at reference 0.
        abs_l = cutlass.Float32(0.0)
        abs_hi_raw = cutlass.Float32(self.C4_ABS_RANGE) / sm_scale_log2e
        for k_tile_idx in cutlass.range(first_tile, num_k_tiles, tile_step, unroll=1):
            absolute_tile_idx = acc_tile_offset + k_tile_idx
            tile_consumer_state = pipeline.PipelineState(
                self.acc_stages,
                absolute_tile_idx,
                absolute_tile_idx % cutlass.Int32(self.acc_stages),
                (absolute_tile_idx // cutlass.Int32(self.acc_stages))
                & cutlass.Int32(1),
            )
            acc_pipe.consumer_wait(tile_consumer_state)
            tTR_tAcc = tTR_tAcc_staged[
                (None, None, None, None, tile_consumer_state.index)
            ]
            # Physical tile, its first score slot and the row's block mask.
            tile_abs = k_tile_idx + tile_base
            tile_store_block = tile_abs * cutlass.Int32(self.tile_blocks)
            tree_tile = None
            if cutlass.const_expr(tree is not None):
                tile_abs = tree[1][(q_local // self.q_per_cluster, k_tile_idx)]
                tile_store_block = tile_abs * cutlass.Int32(self.tile_blocks)
                tile_mask = cutlass.Int32(0)
                if q_valid:
                    tile_mask = tree[2][(q_local, tile_abs)]
                    if cutlass.const_expr(len(tree) > 4 and tree[4] is not None):
                        tile_store_block = cutlass.Int32(tree[4][(q_local, tile_abs)])
                tree_tile = (tile_mask, tile_store_block)
            if cutlass.const_expr(self.c4_prefetch):
                # Double-buffered 32-center parts: part p + 1's TMEM load is
                # in flight while part p is reduced; the stage is released as
                # soon as the last part has landed in registers.
                cute.copy_atom_call(
                    tmem_atom,
                    tTR_tAcc[(None, 0, 0, 0)],
                    tTR_rAcc[(None, 0, 0, 0)],
                )
                cute.arch.fence_view_async_tmem_load()
                for part_c in cutlass.range_constexpr(num_parts):
                    if cutlass.const_expr(part_c + 1 < num_parts):
                        cute.copy_atom_call(
                            tmem_atom,
                            tTR_tAcc[(None, part_c + 1, 0, 0)],
                            tTR_rAcc[(None, (part_c + 1) % 2, 0, 0)],
                        )
                    partial_l, partial_m, abs_l = self._c4_part_if_visible(
                        q_valid,
                        k_tile_idx + tile_base,
                        cutlass.Int32(part_c),
                        row_visible_k,
                        q_head,
                        head_block,
                        head_stores,
                        fold_upper,
                        subgroup_mask,
                        row_score_base,
                        sm_scale_log2e,
                        tTR_rAcc[(None, part_c % 2, 0, 0)],
                        mTopkScore,
                        mBlockLseLog2,
                        partial_l,
                        partial_m,
                        abs_l,
                        abs_hi_raw,
                        fold_write_addr
                        + cutlass.Int32(
                            part_c
                            * 4
                            * (self.c4_part_centers // self.centers_per_block)
                        ),
                    )
                    if cutlass.const_expr(part_c + 1 < num_parts):
                        cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(part_c + 2 == num_parts):
                            with cute.arch.elect_one():
                                acc_pipe.consumer_release(tile_consumer_state)
            slow_parts = cutlass.Int32(parts_per_wg)
            # Parts the slow loop reduces for this row (all, or the fast
            # path's out-of-range parts).
            slow_part_mask = cutlass.Int32(-1)
            if cutlass.const_expr(self.c4_fast_tiles):
                # Tiles every row of the warp sees completely take an unrolled
                # fast path; the decision is warp-uniform because tcgen05.ld is
                # warp-collective.
                tile_full = (tile_abs + cutlass.Int32(1)) * cutlass.Int32(
                    self.tile_tokens
                ) <= row_visible_k
                if cutlass.const_expr(tree is not None):
                    tile_full = k_tile_idx < num_full_k_tiles
                if not q_valid:
                    tile_full = cutlass.Boolean(False)
                warp_full = cute.arch.vote_ballot_sync(tile_full) == cutlass.Uint32(
                    0xFFFFFFFF
                )
                if warp_full:
                    redo_mask = cutlass.Int32(0)
                    for part_c in cutlass.range_constexpr(num_parts):
                        part_acc = tTR_rAcc
                        loaded_maxes = None
                        if cutlass.const_expr(self._c4_red is not None):
                            red_atom, red_tAcc_staged, red_rAcc, red_rMax = (
                                self._c4_red
                            )
                            red_tAcc = red_tAcc_staged[
                                (None, None, None, None, tile_consumer_state.index)
                            ]
                            part_blocks = self.c4_part_centers // self.centers_per_block
                            for j in cutlass.range_constexpr(part_blocks):
                                cute.copy_atom_call(
                                    red_atom,
                                    red_tAcc[(None, part_c * part_blocks + j, 0, 0)],
                                    (red_rAcc[(None, j, 0, 0)], red_rMax[(None, j)]),
                                )
                            part_acc = red_rAcc
                            loaded_maxes = [
                                red_rMax[(0, j)] for j in range(part_blocks)
                            ]
                        else:
                            cute.copy_atom_call(
                                tmem_atom,
                                tTR_tAcc[(None, part_c, 0, 0)],
                                tTR_rAcc[(None, 0, 0, 0)],
                            )
                        cute.arch.fence_view_async_tmem_load()
                        abs_l, redo_mask = self._c4_fast_tile_part(
                            part_c,
                            sm_scale_log2e,
                            part_acc,
                            (
                                tile_store_block,
                                row_visible_k,
                                head_block,
                                head_stores,
                                fold_upper,
                                subgroup_mask,
                                row_score_base,
                                mBlockLseLog2,
                            ),
                            abs_l,
                            abs_hi_raw,
                            redo_mask,
                            fold_write_addr
                            + cutlass.Int32(
                                part_c
                                * 4
                                * (self.c4_part_centers // self.centers_per_block)
                            ),
                            loaded_maxes,
                        )
                    # Rare: parts whose logits exceed the absolute range are
                    # reduced again by the slow part loop (stabilized path).
                    slow_part_mask = redo_mask
                    if cute.arch.vote_ballot_sync(
                        redo_mask != cutlass.Int32(0)
                    ) == cutlass.Uint32(0):
                        with cute.arch.elect_one():
                            acc_pipe.consumer_release(tile_consumer_state)
                        slow_parts = cutlass.Int32(0)
            for part_idx in cutlass.range(slow_parts, unroll=1):
                part = part_idx
                if cutlass.const_expr(self.c4_split):
                    part = cutlass.Int32(math_wg)
                for chunk in cutlass.range_constexpr(chunks_per_part):
                    cute.copy_atom_call(
                        tmem_atom,
                        tTR_tAcc[(None, part * chunks_per_part + chunk, 0, 0)],
                        tTR_rAcc[(None, chunk, 0, 0)],
                    )
                cute.arch.fence_view_async_tmem_load()
                if part_idx == cutlass.Int32(parts_per_wg - 1):
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(tile_consumer_state)
                partial_l, partial_m, abs_l = self._c4_part_if_visible(
                    q_valid,
                    tile_abs,
                    part,
                    row_visible_k,
                    q_head,
                    head_block,
                    head_stores,
                    fold_upper,
                    subgroup_mask,
                    row_score_base,
                    sm_scale_log2e,
                    tTR_rAcc,
                    mTopkScore,
                    mBlockLseLog2,
                    partial_l,
                    partial_m,
                    abs_l,
                    abs_hi_raw,
                    fold_write_addr
                    + part
                    * cutlass.Int32(
                        4 * (self.c4_part_centers // self.centers_per_block)
                    ),
                    slow_part_mask,
                    tree_tile,
                )
            if cutlass.const_expr(self.c4_fold_smem):
                self._c4_fold_scores_smem(
                    fold_read_addr,
                    q_valid,
                    tile_abs * cutlass.Int32(self.tile_tokens),
                    tile_store_block,
                    row_visible_k,
                    row_score_base,
                    sm_scale_log2e,
                    mTopkScore,
                    tree_tile,
                )
        # Merge the absolute-unit sum (reference 0) into the stabilized pair.
        if abs_l > cutlass.Float32(0.0):
            merged_m = cute.arch.fmax(partial_m, cutlass.Float32(0.0))
            partial_l = partial_l * cute_math.exp2(
                partial_m - merged_m, fastmath=True
            ) + abs_l * cute_math.exp2(-merged_m, fastmath=True)
            partial_m = merged_m
        return partial_l, partial_m

    @cute.jit
    def _c4_part_if_visible(
        self,
        q_valid: cutlass.Boolean,
        k_tile_idx: cutlass.Int32,
        part: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        q_head: cutlass.Int32,
        head_block: cutlass.Int32,
        head_stores: cutlass.Boolean,
        fold_upper,
        subgroup_mask: cutlass.Uint32,
        row_score_base: cutlass.Int64,
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        partial_l: cutlass.Float32,
        partial_m: cutlass.Float32,
        abs_l: cutlass.Float32,
        abs_hi_raw: cutlass.Float32,
        fold_addr: cutlass.Int32 = 0,
        part_mask: cutlass.Int32 = -1,
        tree_tile=None,
    ) -> tuple[cutlass.Float32, cutlass.Float32, cutlass.Float32]:
        """Reduce one loaded part unless the row sees none of its tokens
        (or the part is not in this row's part_mask).

        ``tree_tile`` = (row block mask of the tile, its first score slot):
        the part keeps its 8 mask bits and stores its visible blocks densely
        after the tile's visible blocks that precede it.
        """

        num_parts = self.n_block_size // self.c4_part_centers
        part_tokens = self.tile_tokens // num_parts
        part_blocks = self.c4_part_centers // self.centers_per_block
        part_begin = k_tile_idx * cutlass.Int32(
            self.tile_tokens
        ) + part * cutlass.Int32(part_tokens)
        block_begin = k_tile_idx * cutlass.Int32(
            self.tile_blocks
        ) + part * cutlass.Int32(part_blocks)
        tree_part = None
        part_bits = cutlass.Int32(1)
        if cutlass.const_expr(tree_tile is not None):
            tile_mask, tile_store_block = tree_tile
            shift = cutlass.Uint32(part * cutlass.Int32(part_blocks))
            part_bits = cutlass.Int32(
                cutlass.Uint32(tile_mask) >> shift
            ) & cutlass.Int32((1 << part_blocks) - 1)
            lower = (cutlass.Uint32(1) << shift) - cutlass.Uint32(1)
            store_base = row_score_base + cutlass.Int64(
                tile_store_block
                + cute.arch.popc(cutlass.Uint32(tile_mask) & lower).to(cutlass.Int32)
            )
            tree_part = (part_bits, store_base)
        if (
            q_valid
            and part_begin < row_visible_k
            and ((part_mask >> part) & cutlass.Int32(1)) != cutlass.Int32(0)
            and part_bits != cutlass.Int32(0)
        ):
            partial_l, partial_m, abs_l = self._reduce_c4_part(
                part_begin,
                block_begin,
                row_visible_k,
                q_head,
                head_block,
                head_stores,
                fold_upper,
                subgroup_mask,
                row_score_base,
                sm_scale_log2e,
                tTR_rAcc,
                mTopkScore,
                mBlockLseLog2,
                partial_l,
                partial_m,
                abs_l,
                abs_hi_raw,
                fold_addr,
                tree_part,
            )
        return partial_l, partial_m, abs_l

    @cute.jit
    def _reduce_acc_tile(
        self,
        is_masked: cutlass.Constexpr[bool],
        use_tmem_load_reduce: cutlass.Constexpr[bool],
        use_credux: cutlass.Constexpr[bool],
        q_start: cutlass.Int32,
        q_local: cutlass.Int32,
        q_head: cutlass.Int32,
        k_tile_idx: cutlass.Int32,
        tile_begin: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
        tTR_rBlockMax: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        score_row_layout,
        partial_l: cutlass.Float32,
        partial_m: cutlass.Float32,
        block_mask: cutlass.Uint32 = 255,
        compact_slot_base: Optional[cutlass.Int32] = None,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        """Reduce one K tile.

        With ``compact_slot_base``, visible blocks are stored densely in ascending
        block order: block ``b`` goes to column
        ``compact_slot_base + popc(block_mask & ((1 << b) - 1))``.
        """
        if cutlass.const_expr(not is_masked):
            return self._reduce_full_acc_tile(
                use_tmem_load_reduce,
                use_credux,
                q_start,
                q_local,
                q_head,
                k_tile_idx,
                sm_scale_log2e,
                tTR_rAcc,
                tTR_rBlockMax,
                mTopkScore,
                mBlockLseLog2,
                score_row_layout,
                partial_l,
                partial_m,
                compact_slot_base,
            )

        selected_score = cutlass.Float32(self.neg_inf)

        for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
            block_base = block_in_tile * self.block_size
            block_token_begin = tile_begin + cutlass.Int32(block_base)
            block_token_end = block_token_begin + cutlass.Int32(self.block_size)
            block_max = cutlass.Float32(self.neg_inf)
            block_l = cutlass.Float32(0.0)
            block_score = cutlass.Float32(self.neg_inf)
            if (
                block_token_begin < row_visible_k
                and ((block_mask >> block_in_tile) & 1) != 0
            ):
                block_max_raw = cutlass.Float32(self.neg_inf)
                if block_token_end <= row_visible_k:
                    block_max, block_l = self._reduce_full_block(
                        block_base,
                        sm_scale_log2e,
                        tTR_rAcc,
                    )
                else:
                    block_l_0 = cutlass.Float32(0.0)
                    block_l_1 = cutlass.Float32(0.0)
                    for token_in_block in cutlass.range_constexpr(self.block_size):
                        token_pos = block_token_begin + cutlass.Int32(token_in_block)
                        if token_pos < row_visible_k:
                            block_max_raw = cute.arch.fmax(
                                block_max_raw,
                                tTR_rAcc[block_base + token_in_block],
                            )
                    block_max = block_max_raw * sm_scale_log2e
                    for token_group in cutlass.range_constexpr(self.block_size // 2):
                        token_idx = block_base + token_group * 2
                        token_pos = tile_begin + cutlass.Int32(token_idx)
                        if token_pos < row_visible_k:
                            block_l_0 = block_l_0 + cute_math.exp2(
                                tTR_rAcc[token_idx] * sm_scale_log2e - block_max,
                                fastmath=True,
                            )
                        if token_pos + cutlass.Int32(1) < row_visible_k:
                            block_l_1 = block_l_1 + cute_math.exp2(
                                tTR_rAcc[token_idx + 1] * sm_scale_log2e - block_max,
                                fastmath=True,
                            )
                    block_l = block_l_0 + block_l_1

                compact_block_id = None
                if cutlass.const_expr(compact_slot_base is not None):
                    compact_block_id = compact_slot_base + cute.arch.popc(
                        block_mask & cutlass.Uint32((1 << block_in_tile) - 1)
                    ).to(cutlass.Int32)
                partial_l, partial_m, block_score = self._commit_block(
                    block_in_tile,
                    q_start,
                    q_local,
                    q_head,
                    k_tile_idx,
                    block_max,
                    block_l,
                    mBlockLseLog2,
                    score_row_layout,
                    partial_l,
                    partial_m,
                    compact_block_id,
                )
                if q_head == cutlass.Int32(block_in_tile):
                    selected_score = block_score

        selected_block_begin = tile_begin + q_head * cutlass.Int32(self.block_size)
        if (
            q_head < cutlass.Int32(self.blocks_per_n)
            and selected_block_begin < row_visible_k
            and ((block_mask >> q_head) & 1) != 0
        ):
            q_global = q_start + q_local
            block_id = k_tile_idx * cutlass.Int32(self.blocks_per_n) + q_head
            if cutlass.const_expr(compact_slot_base is not None):
                lower = (cutlass.Uint32(1) << cutlass.Uint32(q_head)) - cutlass.Uint32(
                    1
                )
                block_id = compact_slot_base + cute.arch.popc(block_mask & lower).to(
                    cutlass.Int32
                )
            topk_offset = self._score_row_base(
                score_row_layout, q_global
            ) + cutlass.Int64(block_id)
            mTopkScore[topk_offset] = selected_score.to(self.score_dtype)
        return partial_l, partial_m

    @cute.jit
    def _math_wg_tiles(
        self,
        check_q_bounds: cutlass.Constexpr[bool],
        math_wg,
        q_valid: cutlass.Boolean,
        q_start: cutlass.Int32,
        q_local: cutlass.Int32,
        q_head: cutlass.Int32,
        row_visible_k: cutlass.Int32,
        num_full_k_tiles: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        acc_tile_offset: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tmem_load_reduce_atom: cute.CopyAtom,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        tTR_rBlockMax: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        score_row_layout,
        tree: Optional[tuple] = None,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        if cutlass.const_expr(tree is not None):
            return self._tree_math_tiles(
                math_wg,
                q_valid,
                q_start,
                q_local,
                q_head,
                row_visible_k,
                num_full_k_tiles,
                num_k_tiles,
                acc_tile_offset,
                sm_scale_log2e,
                acc_pipe,
                tmem_tiled_copy,
                tmem_load_reduce_atom,
                tTR_tAcc_staged,
                tTR_rAcc,
                tTR_rBlockMax,
                mTopkScore,
                mBlockLseLog2,
                score_row_layout,
                tree,
            )

        partial_l = cutlass.Float32(0.0)
        partial_m = cutlass.Float32(self.neg_inf)

        for k_tile_idx in cutlass.range(
            math_wg, num_full_k_tiles, self.num_math_wgs, unroll=1
        ):
            absolute_tile_idx = acc_tile_offset + k_tile_idx
            tile_consumer_state = pipeline.PipelineState(
                self.acc_stages,
                absolute_tile_idx,
                absolute_tile_idx % cutlass.Int32(self.acc_stages),
                (absolute_tile_idx // cutlass.Int32(self.acc_stages))
                & cutlass.Int32(1),
            )
            acc_pipe.consumer_wait(tile_consumer_state)
            acc_stage = tile_consumer_state.index
            tTR_tAcc = tTR_tAcc_staged[(None, None, None, None, acc_stage)]
            if cutlass.const_expr(self.use_tmem_load_reduce):
                for block_in_tile in cutlass.range_constexpr(self.blocks_per_n):
                    cute.copy_atom_call(
                        tmem_load_reduce_atom,
                        tTR_tAcc[(None, block_in_tile, 0, 0)],
                        (
                            tTR_rAcc[(None, block_in_tile, 0, 0)],
                            tTR_rBlockMax[(None, block_in_tile)],
                        ),
                    )
            else:
                cute.copy(tmem_tiled_copy, tTR_tAcc, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                acc_pipe.consumer_release(tile_consumer_state)

            tile_begin = k_tile_idx * cutlass.Int32(self.tile_tokens)
            if cutlass.const_expr(check_q_bounds):
                if q_valid:
                    partial_l, partial_m = self._reduce_acc_tile(
                        False,
                        self.use_tmem_load_reduce,
                        False,
                        q_start,
                        q_local,
                        q_head,
                        k_tile_idx,
                        tile_begin,
                        row_visible_k,
                        sm_scale_log2e,
                        tTR_rAcc,
                        tTR_rBlockMax,
                        mTopkScore,
                        mBlockLseLog2,
                        score_row_layout,
                        partial_l,
                        partial_m,
                    )
            else:
                partial_l, partial_m = self._reduce_acc_tile(
                    False,
                    self.use_tmem_load_reduce,
                    True,
                    q_start,
                    q_local,
                    q_head,
                    k_tile_idx,
                    tile_begin,
                    row_visible_k,
                    sm_scale_log2e,
                    tTR_rAcc,
                    tTR_rBlockMax,
                    mTopkScore,
                    mBlockLseLog2,
                    score_row_layout,
                    partial_l,
                    partial_m,
                )
        boundary_tile_idx = num_full_k_tiles + cutlass.Int32(math_wg)
        if boundary_tile_idx < num_k_tiles:
            absolute_tile_idx = acc_tile_offset + boundary_tile_idx
            boundary_consumer_state = pipeline.PipelineState(
                self.acc_stages,
                absolute_tile_idx,
                absolute_tile_idx % cutlass.Int32(self.acc_stages),
                (absolute_tile_idx // cutlass.Int32(self.acc_stages))
                & cutlass.Int32(1),
            )
            acc_pipe.consumer_wait(boundary_consumer_state)
            acc_stage = boundary_consumer_state.index
            cute.copy(
                tmem_tiled_copy,
                tTR_tAcc_staged[(None, None, None, None, acc_stage)],
                tTR_rAcc,
            )
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                acc_pipe.consumer_release(boundary_consumer_state)

            tile_begin = boundary_tile_idx * cutlass.Int32(self.tile_tokens)
            tile_end = tile_begin + cutlass.Int32(self.tile_tokens)
            if cutlass.const_expr(check_q_bounds):
                if q_valid:
                    if tile_end <= row_visible_k:
                        partial_l, partial_m = self._reduce_acc_tile(
                            False,
                            False,
                            False,
                            q_start,
                            q_local,
                            q_head,
                            boundary_tile_idx,
                            tile_begin,
                            row_visible_k,
                            sm_scale_log2e,
                            tTR_rAcc,
                            tTR_rBlockMax,
                            mTopkScore,
                            mBlockLseLog2,
                            score_row_layout,
                            partial_l,
                            partial_m,
                        )
                    elif tile_begin < row_visible_k:
                        partial_l, partial_m = self._reduce_acc_tile(
                            True,
                            False,
                            False,
                            q_start,
                            q_local,
                            q_head,
                            boundary_tile_idx,
                            tile_begin,
                            row_visible_k,
                            sm_scale_log2e,
                            tTR_rAcc,
                            tTR_rBlockMax,
                            mTopkScore,
                            mBlockLseLog2,
                            score_row_layout,
                            partial_l,
                            partial_m,
                        )
            else:
                if tile_end <= row_visible_k:
                    partial_l, partial_m = self._reduce_acc_tile(
                        False,
                        False,
                        False,
                        q_start,
                        q_local,
                        q_head,
                        boundary_tile_idx,
                        tile_begin,
                        row_visible_k,
                        sm_scale_log2e,
                        tTR_rAcc,
                        tTR_rBlockMax,
                        mTopkScore,
                        mBlockLseLog2,
                        score_row_layout,
                        partial_l,
                        partial_m,
                    )
                elif tile_begin < row_visible_k:
                    partial_l, partial_m = self._reduce_acc_tile(
                        True,
                        False,
                        False,
                        q_start,
                        q_local,
                        q_head,
                        boundary_tile_idx,
                        tile_begin,
                        row_visible_k,
                        sm_scale_log2e,
                        tTR_rAcc,
                        tTR_rBlockMax,
                        mTopkScore,
                        mBlockLseLog2,
                        score_row_layout,
                        partial_l,
                        partial_m,
                    )
        return partial_l, partial_m

    @cute.jit
    def _c4_async_task_merge(
        self,
        task_seq: cutlass.Int32,
        math_wg,
        math_tid: cutlass.Int32,
        partial_l: cutlass.Float32,
        partial_m: cutlass.Float32,
        q_valid: cutlass.Boolean,
        idx_lse_offset: cutlass.Int64,
        mIdxLse: cute.Tensor,
        merge_wg: cutlass.Int32,
        partial_slot: cutlass.Int32 = -1,
        tile_residue: cutlass.Int32 = 0,
    ) -> None:
        """Publish this warpgroup's row partials; one designated warp merges.

        Rows 32 r .. 32 r + 31 are reduced by warp r of every warpgroup. Each
        such warp stores its (l, m) into the task's ring slot and arrives on
        the slot's full barrier. Warp r of merge_wg (the warpgroup holding
        the task's last tile, normally the last to finish) waits for the
        slot, merges the partials into idx_lse and arrives on the slot's
        free barrier, which use k + 1 of the slot waits for. Other warps
        never wait at task end unless the ring wraps.

        Partials are stored by tile_residue, the task-relative tile class
        (k mod num_math_wgs) the warpgroup reduced, so the merge order and
        rounding do not depend on which tiles the cluster ran before.
        """

        merge_base, merge_full_mbar, merge_free_mbar = self._c4_merge_base
        mPartials = self._c4_partials
        num_slots = self.C4_MERGE_SLOTS
        slot = task_seq % cutlass.Int32(num_slots)
        use_parity = (task_seq // cutlass.Int32(num_slots)) & cutlass.Int32(1)
        row_group = math_tid // cutlass.Int32(cute.arch.WARP_SIZE)
        barrier_idx = slot * cutlass.Int32(4) + row_group
        full_mbar = merge_full_mbar + barrier_idx
        free_mbar = merge_free_mbar + barrier_idx
        # Use k of a slot waits for the merge of use k - 1 (use 0 passes).
        cute.arch.mbarrier_wait(free_mbar, use_parity ^ cutlass.Int32(1))
        slot_rows = slot * cutlass.Int32(self.num_math_wgs * self.math_threads)
        st_shared_v2_f32(
            merge_base
            + cutlass.Int32(8)
            * (
                slot_rows
                + tile_residue * cutlass.Int32(self.math_threads)
                + math_tid
            ),
            partial_l,
            partial_m,
        )
        cute.arch.mbarrier_arrive(full_mbar)
        if cutlass.Int32(math_wg) == merge_wg:
            cute.arch.mbarrier_wait(full_mbar, use_parity)
            rL = []
            rM = []
            for wg in cutlass.range_constexpr(self.num_math_wgs):
                l_w, m_w = ld_shared_v2_f32(
                    merge_base
                    + cutlass.Int32(8)
                    * (slot_rows + cutlass.Int32(wg * self.math_threads) + math_tid)
                )
                rL.append(l_w)
                rM.append(m_w)
            merged_m = rM[0]
            for wg in cutlass.range_constexpr(1, self.num_math_wgs):
                merged_m = cute.arch.fmax(merged_m, rM[wg])
            merged_l = cutlass.Float32(0.0)
            for wg in cutlass.range_constexpr(self.num_math_wgs):
                merged_l = merged_l + rL[wg] * cute_math.exp2(
                    rM[wg] - merged_m, fastmath=True
                )
            cute.arch.mbarrier_arrive(free_mbar)
            if cutlass.const_expr(mPartials is not None):
                if partial_slot >= cutlass.Int32(0):
                    # Split-K chunk: publish (l, m) for the separate merge.
                    cta_rank = cute.arch.make_warp_uniform(
                        cute.arch.block_idx_in_cluster()
                    )
                    row = (
                        partial_slot * cutlass.Int32(self.q_per_cluster * self.q_heads)
                        + cta_rank * cutlass.Int32(self.math_threads)
                        + math_tid
                    )
                    mPartials[row * cutlass.Int32(2)] = merged_l
                    mPartials[row * cutlass.Int32(2) + cutlass.Int32(1)] = merged_m
            if q_valid and partial_slot < cutlass.Int32(0):
                idx_lse = cutlass.Float32(float("-inf"))
                if merged_l > cutlass.Float32(0.0):
                    idx_lse = (
                        merged_m + cute_math.log2(merged_l, fastmath=True)
                    ) * cutlass.Float32(0.6931471805599453)
                mIdxLse[idx_lse_offset] = idx_lse

    @cute.jit
    def _math_wg(
        self,
        math_wg,
        math_tid: cutlass.Int32,
        q_start: cutlass.Int32,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        acc_tile_offset: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tmem_load_reduce_atom: cute.CopyAtom,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        tTR_rBlockMax: cute.Tensor,
        row_m: cutlass.Int32,
        sPartialL: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        mIdxLse: cute.Tensor,
        score_row_layout,
        task_parity: cutlass.Int32,
        tile_base: cutlass.Int32 = 0,
        partial_slot: cutlass.Int32 = -1,
        tree: Optional[tuple] = None,
    ) -> None:
        q_in_cluster = row_m // cutlass.Int32(self.q_heads)
        q_head = row_m - q_in_cluster * cutlass.Int32(self.q_heads)
        q_local = q_cluster_begin + q_in_cluster
        # Padded CLC records use a negative query start and own no output.
        q_valid = q_local >= cutlass.Int32(0) and q_local < seq_q
        q_k_pos = seq_k - seq_q + q_local
        row_visible_k = q_k_pos + cutlass.Int32(1)
        if row_visible_k < cutlass.Int32(0):
            row_visible_k = cutlass.Int32(0)
        if row_visible_k > seq_k:
            row_visible_k = seq_k
        if cutlass.const_expr(tree is not None):
            if q_valid:
                row_visible_k = tree[3][q_local] + cutlass.Int32(1)

        cluster_first_visible_k = seq_k - seq_q + q_cluster_begin + cutlass.Int32(1)
        if cluster_first_visible_k < cutlass.Int32(0):
            cluster_first_visible_k = cutlass.Int32(0)
        if cluster_first_visible_k > seq_k:
            cluster_first_visible_k = seq_k
        num_full_k_tiles = cluster_first_visible_k // cutlass.Int32(self.tile_tokens)
        if num_full_k_tiles < cutlass.Int32(0):
            num_full_k_tiles = cutlass.Int32(0)
        if num_full_k_tiles > num_k_tiles:
            num_full_k_tiles = num_k_tiles

        if cutlass.const_expr(tree is not None):
            num_full_k_tiles = tree[0][(q_cluster_begin // self.q_per_cluster, 0)]

        check_q_bounds = q_cluster_begin + cutlass.Int32(self.q_per_cluster) > seq_q
        partial_l = cutlass.Float32(0.0)
        partial_m = cutlass.Float32(self.neg_inf)
        if cutlass.const_expr(self.compressed):
            # One instantiation: invalid rows are skipped per tile half.
            partial_l, partial_m = self._math_wg_tiles_c4(
                math_wg,
                q_valid,
                q_start,
                q_local,
                q_head,
                row_visible_k,
                num_k_tiles,
                acc_tile_offset,
                sm_scale_log2e,
                acc_pipe,
                tmem_load_reduce_atom,
                tTR_tAcc_staged,
                tTR_rAcc,
                mTopkScore,
                mBlockLseLog2,
                score_row_layout,
                tile_base,
                tree=tree,
                num_full_k_tiles=num_full_k_tiles,
            )
        elif check_q_bounds:
            partial_l, partial_m = self._math_wg_tiles(
                True,
                math_wg,
                q_valid,
                q_start,
                q_local,
                q_head,
                row_visible_k,
                num_full_k_tiles,
                num_k_tiles,
                acc_tile_offset,
                sm_scale_log2e,
                acc_pipe,
                tmem_tiled_copy,
                tmem_load_reduce_atom,
                tTR_tAcc_staged,
                tTR_rAcc,
                tTR_rBlockMax,
                mTopkScore,
                mBlockLseLog2,
                score_row_layout,
                tree=tree,
            )
        else:
            partial_l, partial_m = self._math_wg_tiles(
                False,
                math_wg,
                q_valid,
                q_start,
                q_local,
                q_head,
                row_visible_k,
                num_full_k_tiles,
                num_k_tiles,
                acc_tile_offset,
                sm_scale_log2e,
                acc_pipe,
                tmem_tiled_copy,
                tmem_load_reduce_atom,
                tTR_tAcc_staged,
                tTR_rAcc,
                tTR_rBlockMax,
                mTopkScore,
                mBlockLseLog2,
                score_row_layout,
                tree=tree,
            )

        if cutlass.const_expr(self.c4_async_merge):
            self._c4_async_task_merge(
                task_parity,
                math_wg,
                math_tid,
                partial_l,
                partial_m,
                q_valid,
                cutlass.Int64(q_start + q_local) * cutlass.Int64(self.q_heads)
                + cutlass.Int64(q_head),
                mIdxLse,
                # The warpgroup of the task's last tile (global round-robin).
                (
                    acc_tile_offset
                    + cutlass.max(num_k_tiles, cutlass.Int32(1))
                    - cutlass.Int32(1)
                )
                % cutlass.Int32(self.num_math_wgs),
                partial_slot,
                # Task-relative tile class of this warpgroup's tiles.
                (
                    cutlass.Int32(math_wg + self.num_math_wgs)
                    - acc_tile_offset % cutlass.Int32(self.num_math_wgs)
                )
                % cutlass.Int32(self.num_math_wgs),
            )
        else:
            self._math_wg_task_merge(
                math_wg,
                math_tid,
                partial_l,
                partial_m,
                q_valid,
                q_start,
                q_local,
                q_head,
                sPartialL,
                mIdxLse,
                task_parity,
            )

    @cute.jit
    def _math_wg_task_merge(
        self,
        math_wg,
        math_tid: cutlass.Int32,
        partial_l: cutlass.Float32,
        partial_m: cutlass.Float32,
        q_valid: cutlass.Boolean,
        q_start: cutlass.Int32,
        q_local: cutlass.Int32,
        q_head: cutlass.Int32,
        sPartialL: cute.Tensor,
        mIdxLse: cute.Tensor,
        task_parity: cutlass.Int32,
    ) -> None:
        if cutlass.const_expr(self.compressed):
            sPartialL = cute.make_tensor(
                sPartialL.iterator
                + (task_parity & cutlass.Int32(1))
                * cutlass.Int32(self.num_math_wgs * self.math_threads * 2),
                sPartialL.layout,
            )
        sPartialL[(math_wg, math_tid, 0)] = partial_l
        sPartialL[(math_wg, math_tid, 1)] = partial_m
        lse_ready_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierIndexerSm100.LseReady),
            num_threads=self.num_math_wgs * self.math_threads,
        )
        lse_consumed_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierIndexerSm100.LseConsumed),
            num_threads=self.num_math_wgs * self.math_threads,
        )
        # bar.sync is warp-aligned: reconverge after the per-row branches.
        cute.arch.sync_warp()
        lse_ready_barrier.arrive_and_wait()

        if math_wg == 0:
            rL = cute.make_rmem_tensor((self.num_math_wgs,), self.acc_dtype)
            rM = cute.make_rmem_tensor((self.num_math_wgs,), self.acc_dtype)
            for wg in cutlass.range_constexpr(self.num_math_wgs):
                rL[wg] = sPartialL[(wg, math_tid, 0)]
                rM[wg] = sPartialL[(wg, math_tid, 1)]
            if cutlass.const_expr(not self.compressed):
                cute.arch.sync_warp()
                lse_consumed_barrier.arrive()

            if q_valid:
                q_global = q_start + q_local
                merged_m = rM[0]
                for wg in cutlass.range_constexpr(1, self.num_math_wgs):
                    merged_m = cute.arch.fmax(merged_m, rM[wg])
                merged_l = cutlass.Float32(0.0)
                for wg in cutlass.range_constexpr(self.num_math_wgs):
                    merged_l = merged_l + rL[wg] * cute_math.exp2(
                        rM[wg] - merged_m, fastmath=True
                    )
                idx_lse = cutlass.Float32(float("-inf"))
                if merged_l > cutlass.Float32(0.0):
                    idx_lse = (
                        merged_m + cute_math.log2(merged_l, fastmath=True)
                    ) * cutlass.Float32(0.6931471805599453)
                idx_lse_offset = cutlass.Int64(q_global) * cutlass.Int64(
                    self.q_heads
                ) + cutlass.Int64(q_head)
                mIdxLse[idx_lse_offset] = idx_lse
        else:
            if cutlass.const_expr(not self.compressed):
                cute.arch.sync_warp()
                lse_consumed_barrier.arrive_and_wait()

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        q_tma_atom: cute.CopyAtom,
        q_tma_tensor: cute.Tensor,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        clc_params: ClcDynamicPersistentTileSchedulerParams,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        mIdxLse: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        sm_scale_log2e: cutlass.Float32,
        score_row_layout,
        mChunkInfo: Optional[cute.Tensor] = None,
        mPartials: Optional[cute.Tensor] = None,
        mTaskInfo: Optional[cute.Tensor] = None,
        tree: Optional[tuple] = None,
    ):
        # Both device-selected strategies reuse the same shared allocation.
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sQ = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=q_smem_layout.outer,
            byte_alignment=128,
            swizzle=q_smem_layout.inner,
        )
        sK = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=k_smem_layout.outer,
            byte_alignment=128,
            swizzle=k_smem_layout.inner,
        )
        if cutlass.const_expr(self.c4_tasks):
            # Every CTA in a cluster makes the same decision before barriers.
            # Live tasks occupy a prefix; CLC may still hand a live cluster a
            # padded slot, whose record is explicitly invalid and has no tiles.
            metadata = cute.size(mTaskInfo) - self.C4_TASK_WORDS
            task = cute.arch.block_idx()[0] // self.cta_group_size
            if task < mTaskInfo[metadata]:
                if mTaskInfo[metadata + 3] != 0:
                    self._device_body(
                        tiled_mma,
                        q_tma_atom,
                        q_tma_tensor,
                        k_tma_atom,
                        k_tma_tensor,
                        cta_layout_vmnk,
                        q_smem_layout,
                        k_smem_layout,
                        clc_params,
                        mTopkScore,
                        mBlockLseLog2,
                        mIdxLse,
                        mCuSeqlensQ,
                        mCuSeqlensK,
                        mTaskBatchIdx,
                        mTaskQClusterBegin,
                        mFragmentIndices,
                        sm_scale_log2e,
                        score_row_layout,
                        mChunkInfo,
                        mPartials,
                        mTaskInfo,
                        tree,
                        storage,
                        sQ,
                        sK,
                        True,
                    )
                else:
                    self._device_body(
                        tiled_mma,
                        q_tma_atom,
                        q_tma_tensor,
                        k_tma_atom,
                        k_tma_tensor,
                        cta_layout_vmnk,
                        q_smem_layout,
                        k_smem_layout,
                        clc_params,
                        mTopkScore,
                        mBlockLseLog2,
                        mIdxLse,
                        mCuSeqlensQ,
                        mCuSeqlensK,
                        mTaskBatchIdx,
                        mTaskQClusterBegin,
                        mFragmentIndices,
                        sm_scale_log2e,
                        score_row_layout,
                        mChunkInfo,
                        mPartials,
                        mTaskInfo,
                        tree,
                        storage,
                        sQ,
                        sK,
                        False,
                    )
        else:
            self._device_body(
                tiled_mma,
                q_tma_atom,
                q_tma_tensor,
                k_tma_atom,
                k_tma_tensor,
                cta_layout_vmnk,
                q_smem_layout,
                k_smem_layout,
                clc_params,
                mTopkScore,
                mBlockLseLog2,
                mIdxLse,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTaskBatchIdx,
                mTaskQClusterBegin,
                mFragmentIndices,
                sm_scale_log2e,
                score_row_layout,
                mChunkInfo,
                mPartials,
                mTaskInfo,
                tree,
                storage,
                sQ,
                sK,
                False,
            )

    @cute.jit
    def _device_body(
        self,
        tiled_mma: cute.TiledMma,
        q_tma_atom: cute.CopyAtom,
        q_tma_tensor: cute.Tensor,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        clc_params: ClcDynamicPersistentTileSchedulerParams,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        mIdxLse: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        sm_scale_log2e: cutlass.Float32,
        score_row_layout,
        mChunkInfo: Optional[cute.Tensor],
        mPartials: Optional[cute.Tensor],
        mTaskInfo: Optional[cute.Tensor],
        tree: Optional[tuple],
        storage,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        ring_mode: cutlass.Constexpr[bool],
    ):
        self._ring_mode = ring_mode
        tidx, _, _ = cute.arch.thread_idx()
        # Split-K chunk table (tile_begin, tile_count, partial_slot) per slot.
        self._c4_chunk_info = mChunkInfo
        self._c4_partials = mPartials
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_in_cluster_coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
        mma_tile_coord_v = cta_rank
        is_leader_cta = cta_rank == 0

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if warp_idx == self.q_load_warp_id:
            cpasync.prefetch_descriptor(q_tma_atom)
        if warp_idx == self.k_load_warp_id:
            cpasync.prefetch_descriptor(k_tma_atom)

        self._c4_fold_base = None
        self._c4_merge_base = None
        if cutlass.const_expr(self.c4_async_merge):
            sMerge = storage.merge_buf.get_tensor(
                cute.make_layout(self._merge_floats())
            )
            # Counters start at zero; slot s first serves task s. Ordered for
            # every role by the CTA-wide TMEM-allocation barrier.
            merge_free_mbar = storage.merge_free_mbar.data_ptr()
            merge_full_mbar = storage.merge_full_mbar.data_ptr()
            if tidx < cutlass.Int32(self.C4_MERGE_SLOTS * 4):
                # free: the merging warp's 32 lanes; full: one lane of the
                # row group's warp in every math warpgroup.
                cute.arch.mbarrier_init(merge_free_mbar + tidx, cute.arch.WARP_SIZE)
                cute.arch.mbarrier_init(
                    merge_full_mbar + tidx, self.num_math_wgs * cute.arch.WARP_SIZE
                )
            cute.arch.mbarrier_init_fence()
            self._c4_merge_base = (
                cutlass.Int32(sMerge.iterator.toint()),
                merge_full_mbar,
                merge_free_mbar,
            )
        if cutlass.const_expr(self.c4_fold_smem):
            sFold = storage.fold_buf.get_tensor(cute.make_layout(self._fold_floats()))
            self._c4_fold_base = cutlass.Int32(sFold.iterator.toint())
        self._c4_ring = None
        self._c4_task_info = mTaskInfo
        if cutlass.const_expr(self._ring_mode):
            # Compressed work items carry prepared physical-offset records.
            # Ordered for every role by the cluster/TMEM-allocation barriers.
            sRing = storage.task_ring.get_tensor(
                cute.make_layout(self.C4_RING_SLOTS * self.C4_RING_WORDS)
            )
            ring_full_mbar = storage.ring_full_mbar.data_ptr()
            ring_empty_mbar = storage.ring_empty_mbar.data_ptr()
            if tidx < cutlass.Int32(self.C4_RING_SLOTS):
                # full: the scheduler warp's publishing lane; empty: one lane
                # of every math, load and MMA warp.
                cute.arch.mbarrier_init(ring_full_mbar + tidx, 1)
                cute.arch.mbarrier_init(
                    ring_empty_mbar + tidx, self.num_math_warps + 3
                )
            cute.arch.mbarrier_init_fence()
            self._c4_ring = (sRing, ring_full_mbar, ring_empty_mbar)
        if cutlass.const_expr(self.compressed):
            sKIssued = storage.k_issued.get_tensor(cute.make_layout(4))
            self._c4_k_issued = cutlass.Int32(sKIssued.iterator.toint())
            if tidx == cutlass.Int32(0):
                st_shared_s32(self._c4_k_issued, cutlass.Int32(0))
        hw_scheduler = ClcDynamicPersistentTileScheduler.create(
            clc_params,
            cute.arch.block_idx(),
            cute.arch.grid_dim(),
            storage.clc_response.data_ptr(),
        )
        clc_pipe = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=storage.clc_mbar_ptr.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            # Compressed: only the scheduler warps read CLC responses.
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                (cute.arch.WARP_SIZE if self._ring_mode else self.threads_per_cta)
                * self.cta_group_size,
            ),
            tx_count=16,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        sPartialL = storage.partial_l.get_tensor(
            cute.make_layout(
                (self.num_math_wgs, self.math_threads, 2),
                stride=(self.math_threads * 2, 2, 1),
            )
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierIndexerSm100.TmemPtr),
            num_threads=self.threads_per_cta,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buffer,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar,
        )

        tma_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mma_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        q_tma_bytes = (
            cute.size_in_bytes(
                self.io_dtype, cute.select(q_smem_layout, mode=[0, 1, 2])
            )
            * self.cta_group_size
        )
        k_tma_bytes = (
            cute.size_in_bytes(
                self.io_dtype, cute.select(k_smem_layout, mode=[0, 1, 2])
            )
            * self.cta_group_size
        )
        q_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stages,
            producer_group=tma_group,
            consumer_group=mma_group,
            tx_count=q_tma_bytes,
            barrier_storage=storage.q_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        k_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.k_stages,
            producer_group=tma_group,
            consumer_group=mma_group,
            tx_count=k_tma_bytes,
            barrier_storage=storage.k_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        # Compressed tiles are shared by all math warpgroups (one part each).
        acc_consumer_warps = len(self.math_wg0_warp_ids) * (
            self.num_math_wgs if self.c4_split else 1
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=self.acc_stages,
            producer_group=mma_group,
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.cta_group_size * acc_consumer_warps,
            ),
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)
        mQ = q_tma_tensor
        mK = k_tma_tensor
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        q_mcast_mask = cpasync.create_tma_multicast_mask(
            cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=2
        )
        k_mcast_mask = cpasync.create_tma_multicast_mask(
            cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=1
        )

        tCrQ = tiled_mma.make_fragment_A(sQ)
        tCrK = tiled_mma.make_fragment_B(sK)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler_mnk[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))

        pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)
        tmem.allocate(self.tmem_alloc_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
        tCtAcc_staged = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

        tmem_repeat = (
            tcgen05.Repetition.x16
            if cutlass.const_expr(self.use_tmem_load_reduce)
            else tcgen05.Repetition.x32
        )
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tmem_repeat), self.acc_dtype)
        if cutlass.const_expr(self.use_tmem_load_reduce):
            tmem_load_reduce_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition.x16,
                    redOp=tcgen05.TmemLoadRedOp.MAX,
                ),
                self.acc_dtype,
            )
        else:
            tmem_load_reduce_atom = tmem_atom
        tmem_tiled_copy = tcgen05.make_tmem_copy(
            tmem_atom, tCtAcc_staged[(None, None, None, 0)]
        )
        math_tid = tidx % cutlass.Int32(self.math_threads)
        tmem_thr_copy = tmem_tiled_copy.get_slice(math_tid)
        tTR_tAcc_staged = tmem_thr_copy.partition_S(tCtAcc_staged)
        tCcC = thr_mma.partition_C(cute.make_identity_tensor(self.mma_tiler_mnk[:2]))
        tTR_cC = tmem_thr_copy.partition_D(tCcC)
        tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, self.acc_dtype)
        tTR_rBlockMax = cute.make_rmem_tensor(
            cute.make_layout((1, self.blocks_per_n), stride=(0, 1)),
            self.acc_dtype,
        )
        self._c4_red = None
        if cutlass.const_expr(
            self.c4_fast_tiles and self.c4_ldred and (self._ring_mode or self.tree_mode)
        ):
            red_plain_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x4), self.acc_dtype
            )
            red_thr_copy = tcgen05.make_tmem_copy(
                red_plain_atom, tCtAcc_staged[(None, None, None, 0)]
            ).get_slice(math_tid)
            red_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition.x4,
                    redOp=tcgen05.TmemLoadRedOp.MAX,
                ),
                self.acc_dtype,
            )
            self._c4_red = (
                red_atom,
                red_thr_copy.partition_S(tCtAcc_staged),
                cute.make_rmem_tensor(
                    red_thr_copy.partition_D(tCcC).shape, self.acc_dtype
                ),
                cute.make_rmem_tensor(
                    cute.make_layout((1, self.tile_blocks), stride=(0, 1)),
                    self.acc_dtype,
                ),
            )
        row_m = tTR_cC[0][0]

        # One instantiation of the math role for all warpgroups: every math
        # warp then reaches the per-task LSE named barriers at the same PC.
        first_math_last_warp = self.num_math_warps - 1
        first_math_rank = warp_idx // len(self.math_wg0_warp_ids)
        if warp_idx <= first_math_last_warp:
            cute.arch.setmaxregister_increase(self.num_regs_math)
            self._math_wg_clc(
                first_math_rank,
                math_tid,
                hw_scheduler,
                clc_pipe,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTaskBatchIdx,
                mTaskQClusterBegin,
                mFragmentIndices,
                sm_scale_log2e,
                acc_pipe,
                tmem_tiled_copy,
                tmem_load_reduce_atom,
                tTR_tAcc_staged,
                tTR_rAcc,
                tTR_rBlockMax,
                row_m,
                sPartialL,
                mTopkScore,
                mBlockLseLog2,
                mIdxLse,
                score_row_layout,
                tree=tree,
            )
        elif warp_idx <= self.math_wg1_warp_ids[-1]:
            cute.arch.setmaxregister_increase(self.num_regs_math)
            if cutlass.const_expr(tree is not None):
                self._math_wg_clc(
                    1,
                    math_tid,
                    hw_scheduler,
                    clc_pipe,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mTaskBatchIdx,
                    mTaskQClusterBegin,
                    mFragmentIndices,
                    sm_scale_log2e,
                    acc_pipe,
                    tmem_tiled_copy,
                    tmem_load_reduce_atom,
                    tTR_tAcc_staged,
                    tTR_rAcc,
                    tTR_rBlockMax,
                    row_m,
                    sPartialL,
                    mTopkScore,
                    mBlockLseLog2,
                    mIdxLse,
                    score_row_layout,
                    tree=tree,
                )
        elif warp_idx <= self.math_wg2_warp_ids[-1]:
            cute.arch.setmaxregister_increase(self.num_regs_math)
            if cutlass.const_expr(tree is not None):
                self._math_wg_clc(
                    2,
                    math_tid,
                    hw_scheduler,
                    clc_pipe,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mTaskBatchIdx,
                    mTaskQClusterBegin,
                    mFragmentIndices,
                    sm_scale_log2e,
                    acc_pipe,
                    tmem_tiled_copy,
                    tmem_load_reduce_atom,
                    tTR_tAcc_staged,
                    tTR_rAcc,
                    tTR_rBlockMax,
                    row_m,
                    sPartialL,
                    mTopkScore,
                    mBlockLseLog2,
                    mIdxLse,
                    score_row_layout,
                    tree=tree,
                )
        elif warp_idx == self.q_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            self._q_producer_clc(
                hw_scheduler,
                clc_pipe,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTaskBatchIdx,
                mTaskQClusterBegin,
                mFragmentIndices,
                tiled_mma,
                q_tma_atom,
                mQ,
                sQ,
                cta_layout_vmnk,
                cta_in_cluster_coord_vmnk,
                mma_tile_coord_v,
                q_mcast_mask,
                q_pipe,
                tree=tree,
            )
        elif warp_idx == self.k_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            if cutlass.const_expr(self.c4_tasks):
                self._k_producer_c4_clc(
                    hw_scheduler,
                    clc_pipe,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mTaskBatchIdx,
                    mTaskQClusterBegin,
                    mFragmentIndices,
                    tiled_mma,
                    k_tma_atom,
                    mK,
                    sK,
                    cta_layout_vmnk,
                    cta_in_cluster_coord_vmnk,
                    mma_tile_coord_v,
                    k_mcast_mask,
                    k_pipe,
                )
            else:
                self._k_producer_clc(
                    hw_scheduler,
                    clc_pipe,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mTaskBatchIdx,
                    mTaskQClusterBegin,
                    mFragmentIndices,
                    tiled_mma,
                    k_tma_atom,
                    mK,
                    sK,
                    cta_layout_vmnk,
                    cta_in_cluster_coord_vmnk,
                    mma_tile_coord_v,
                    k_mcast_mask,
                    k_pipe,
                    tree=tree,
                )
        elif warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            self._mma_producer_clc(
                hw_scheduler,
                clc_pipe,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTaskBatchIdx,
                mTaskQClusterBegin,
                mFragmentIndices,
                q_pipe,
                k_pipe,
                acc_pipe,
                tiled_mma,
                tCrQ,
                tCrK,
                tCtAcc_staged,
                is_leader_cta,
                tree=tree,
            )
        elif warp_idx == self.clc_scheduler_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            if cutlass.const_expr(self._ring_mode):
                self._c4_ring_scheduler(
                    hw_scheduler, clc_pipe, is_leader_cta, mTaskInfo
                )
            else:
                self._clc_scheduler(hw_scheduler, clc_pipe, is_leader_cta)

        tmem.relinquish_alloc_permit()
        pipeline.sync(barrier_id=int(NamedBarrierIndexerSm100.Final))
        tmem.free(tmem_ptr)


class MsaIndexerC4LseMergeSm100:
    """Merge split-K row partials (l, m) of compressed K1 tasks into idx_lse.

    One CTA per split task; thread r owns row r = 16 * query + head of the
    task's 16-query tile and combines its chunks' log2-domain partials.
    """

    rows_per_task = 256

    @cute.jit
    def __call__(
        self,
        mPartials: cute.Tensor,
        mMergeTable: cute.Tensor,
        mIdxLse: cute.Tensor,
        num_split_tasks: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        mIdxLseFlat = cute.make_tensor(
            mIdxLse.iterator, cute.make_layout(cute.size(mIdxLse))
        )
        self.kernel(mPartials, mMergeTable, mIdxLseFlat).launch(
            grid=(num_split_tasks, 1, 1),
            block=(self.rows_per_task, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mPartials: cute.Tensor,
        mMergeTable: cute.Tensor,
        mIdxLse: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        q_begin = mMergeTable[bidx * cutlass.Int32(4)]
        num_q = mMergeTable[bidx * cutlass.Int32(4) + cutlass.Int32(1)]
        slot_begin = mMergeTable[bidx * cutlass.Int32(4) + cutlass.Int32(2)]
        num_chunks = mMergeTable[bidx * cutlass.Int32(4) + cutlass.Int32(3)]
        q_off = tidx // cutlass.Int32(16)
        head = tidx % cutlass.Int32(16)
        if q_off < num_q:
            merged_m = cutlass.Float32(-1.0e30)
            for j in cutlass.range(num_chunks, unroll=1):
                row = (slot_begin + j) * cutlass.Int32(self.rows_per_task) + tidx
                merged_m = cute.arch.fmax(
                    merged_m, mPartials[row * cutlass.Int32(2) + cutlass.Int32(1)]
                )
            merged_l = cutlass.Float32(0.0)
            for j in cutlass.range(num_chunks, unroll=1):
                row = (slot_begin + j) * cutlass.Int32(self.rows_per_task) + tidx
                merged_l = merged_l + mPartials[
                    row * cutlass.Int32(2)
                ] * cute_math.exp2(
                    mPartials[row * cutlass.Int32(2) + cutlass.Int32(1)] - merged_m,
                    fastmath=True,
                )
            idx_lse = cutlass.Float32(float("-inf"))
            if merged_l > cutlass.Float32(0.0):
                idx_lse = (
                    merged_m + cute_math.log2(merged_l, fastmath=True)
                ) * cutlass.Float32(0.6931471805599453)
            mIdxLse[
                (cutlass.Int64(q_begin + q_off)) * cutlass.Int64(16)
                + cutlass.Int64(head)
            ] = idx_lse


__all__ = ["MsaIndexerGemmSm100", "MsaIndexerC4LseMergeSm100"]
