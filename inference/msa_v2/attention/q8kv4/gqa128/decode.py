"""TP1 paged Q8KV4 sparse decode on SM100/SM103.

Q uses E4M3; KV stores two E2M1 values per byte, even channel first,
with one E4M3 scale per 16 channels. Dequantization uses packed FP4/FP8 multiplication on CUDA 13.4 targets,
with a FP16 fallback; both round with saturation to E4M3. V is the KV channel slice 64:256.
One kernel class covers the fixed split caps 1 (persistent), 2, 4 and 8;
the (4, 2), (8, 2) and (8, 4) variants also run each row as two or four
head-band clusters. The public attention plan selects the variant.

Every query row is an independent 128-head problem: plan-owned row
metadata maps the row to its request (page-table row) and gives the live
token count of its local block, so one launch serves any mix of query
lengths and KV lengths. The packed cache [pages, 128, 128] and its scales
[pages, 128, 16] are read in place through their own page strides.
"""

import copy
from dataclasses import replace
import enum
import math
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Uint32, Uint8
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
import cuda.bindings.driver as cuda

from inference.msa_v2.attention.common.dsmem import arrive_cluster_barrier
from inference.msa_v2.common.copy_utils import tma_get_copy_fn
from inference.msa_v2.common.mask import mask_r2p_lambda
from inference.msa_v2.common.tile_scheduler import (
    SM100_TMEM_CAPACITY_COLUMNS,
    make_sm100_thread_cooperative_group as make_thread_cooperative_group,
)
from inference.msa_v2.common.utils import cvt_fp8x4_e4m3_f32, fmax

RAW_KV_L2_EVICT_FIRST = 0x12F0000000000000
RAW_SCALE_L2_EVICT_LAST = 0x14F0000000000000
# createpolicy.fractional.L2::evict_first (fraction 1.0) for streamed Q/O rows.
STREAM_L2_EVICT_FIRST = 0x12F0000000000000


def _rebase_mbarrier_array(mbar, delta):
    """Copy of an initialized MbarrierArray whose base sits ``delta`` slots away.

    The copy never re-initializes: it addresses barriers that the owning
    pipeline's ``create`` already initialized.
    """
    rebased = mbar.recast_to_new_op_type(mbar.op_type)
    rebased.barrier_storage = mbar.barrier_storage + delta
    rebased.mbarrier_base = mbar.mbarrier_base + delta
    return rebased


def _rebase_participant(participant, delta):
    """Participant of the same pipeline type over barriers ``delta`` slots away.

    The two softmax groups own identically configured pipelines at fixed
    barrier offsets, so one group-indexed participant (runtime ``delta``)
    lets both groups run a single copy of the softmax body.
    The cursor starts from ``participant``'s (initial) state.
    """
    if isinstance(participant, pipeline.PipelineProducer):
        cls, prefix = pipeline.PipelineProducer, "_PipelineProducer__"
    else:
        cls, prefix = pipeline.PipelineConsumer, "_PipelineConsumer__"
    pipe = getattr(participant, prefix + "pipeline")
    rebased_pipe = copy.copy(pipe)
    object.__setattr__(
        rebased_pipe,
        "sync_object_full",
        _rebase_mbarrier_array(pipe.sync_object_full, delta),
    )
    object.__setattr__(
        rebased_pipe,
        "sync_object_empty",
        _rebase_mbarrier_array(pipe.sync_object_empty, delta),
    )
    return cls(
        rebased_pipe,
        getattr(participant, prefix + "state").clone(),
        getattr(participant, prefix + "group"),
    )


@cute.jit
def decode_split_tile(
    tile_idx: Int32, num_splits: cutlass.Constexpr
) -> Tuple[Int32, Int32]:
    """Decode the supported fixed split caps without integer division."""
    global_q = tile_idx
    split_idx = Int32(0)
    if cutlass.const_expr(num_splits == 2):
        global_q = tile_idx >> Int32(1)
        split_idx = tile_idx & Int32(1)
    elif cutlass.const_expr(num_splits == 4):
        global_q = tile_idx >> Int32(2)
        split_idx = tile_idx & Int32(3)
    elif cutlass.const_expr(num_splits == 8):
        global_q = tile_idx >> Int32(3)
        split_idx = tile_idx & Int32(7)
    return global_q, split_idx


@dsl_user_op
def _sw64_physical_store_base(dst0, *, loc=None, ip=None) -> Int32:
    """Resolve one logical SW64 address once for both K32 halves."""
    result = llvm.inline_asm(
        T.i32(),
        [dst0.toint().ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b32 shifted;\n\t"
        "shr.u32 shifted, $1, 3;\n\t"
        "lop3.b32 $0, $1, shifted, 0x30, 0x78;\n\t}\n",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@dsl_user_op
def _dequant_group32_store(
    physical_store_base: Int32,
    packed0: Int32,
    packed1: Int32,
    packed2: Int32,
    packed3: Int32,
    scale_pair_word: Int32,
    scale_high_half: bool = False,
    *,
    loc=None,
    ip=None,
) -> None:
    """Dequantize two adjacent 16-channel NVFP4 groups into SW64 SMEM.

    ``packed0``..``packed3`` carry the sixteen packed bytes (channel order,
    low nibble = even channel); ``scale_pair_word`` carries four adjacent
    E4M3 scales and ``scale_high_half`` selects its upper pair.
    ``physical_store_base`` is the first of two adjacent 16-byte segments.
    CUDA 13.4 targets multiply packed E2M1 values by replicated E4M3
    scales directly. Older targets retain the E2M1 -> f16 -> E4M3 path.
    Both paths apply RN-satfinite rounding at the FP8 output boundary.
    """

    # CUDA 13.4 dense packed multiplication expands FP4 and applies the
    # block scale in one operation, with the same RN-satfinite FP8 boundary.
    # Keep the FP16 path for older supported DSL/PTX targets.
    if getattr(cutlass, "target_version", lambda **_: False)(min_version="13.4"):
        packed_asm = """{
.reg .b16 x0, x1, x2, x3, x4, x5, x6, x7;
.reg .b32 s0, s1, h0, h1, h2, h3, h4, h5, h6, h7, addr;
prmt.b32 s0, $5, $5, SELECT0;
prmt.b32 s1, $5, $5, SELECT1;
mov.b32 {x0, x1}, $1;
mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite h0, x0, s0;
mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite h1, x1, s0;
mov.b32 {x2, x3}, $2;
mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite h2, x2, s0;
mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite h3, x3, s0;
mov.b32 {x4, x5}, $3;
mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite h4, x4, s1;
mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite h5, x5, s1;
mov.b32 {x6, x7}, $4;
mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite h6, x6, s1;
mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite h7, x7, s1;
st.shared.v4.b32 [$0], {h0, h1, h2, h3};
xor.b32 addr, $0, 16;
st.shared.v4.b32 [addr], {h4, h5, h6, h7};
}
"""
        packed_asm = packed_asm.replace(
            "SELECT0", "0x2222" if scale_high_half else "0x0000"
        )
        packed_asm = packed_asm.replace(
            "SELECT1", "0x3333" if scale_high_half else "0x1111"
        )
        llvm.inline_asm(
            None,
            [
                Int32(value).ir_value(loc=loc, ip=ip)
                for value in (
                    physical_store_base,
                    packed0,
                    packed1,
                    packed2,
                    packed3,
                    scale_pair_word,
                )
            ],
            packed_asm,
            "r,r,r,r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return

    llvm.inline_asm(
        None,
        [
            Int32(physical_store_base).ir_value(loc=loc, ip=ip),
            Int32(packed0).ir_value(loc=loc, ip=ip),
            Int32(packed1).ir_value(loc=loc, ip=ip),
            Int32(packed2).ir_value(loc=loc, ip=ip),
            Int32(packed3).ir_value(loc=loc, ip=ip),
            Int32(scale_pair_word).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n\t"
        ".reg .b8 b8, b9, b10, b11, b12, b13, b14, b15;\n\t"
        ".reg .b16 sf_pair, sf0, sf1;\n\t"
        ".reg .b16 e0, e1, e2, e3, e4, e5, e6, e7;\n\t"
        ".reg .b32 sf_f16_pair, sf0_f16x2, sf1_f16x2;\n\t"
        ".reg .b32 store_addr;\n\t"
        ".reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
        ".reg .b32 h8, h9, h10, h11, h12, h13, h14, h15;\n\t"
        + (
            "mov.b32 {_, sf_pair}, $5;\n\t"
            if scale_high_half
            else "mov.b32 {sf_pair, _}, $5;\n\t"
        )
        + "cvt.rn.f16x2.e4m3x2 sf_f16_pair, sf_pair;\n\t"
        "mov.b32 {sf0, sf1}, sf_f16_pair;\n\t"
        "mov.b32 sf0_f16x2, {sf0, sf0};\n\t"
        "mov.b32 sf1_f16x2, {sf1, sf1};\n\t"
        "mov.b32 {b0, b1, b2, b3}, $1;\n\t"
        "mov.b32 {b4, b5, b6, b7}, $2;\n\t"
        "mov.b32 {b8, b9, b10, b11}, $3;\n\t"
        "mov.b32 {b12, b13, b14, b15}, $4;\n\t"
        "cvt.rn.f16x2.e2m1x2 h0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 h2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
        "cvt.rn.f16x2.e2m1x2 h4, b4;\n\t"
        "cvt.rn.f16x2.e2m1x2 h5, b5;\n\t"
        "cvt.rn.f16x2.e2m1x2 h6, b6;\n\t"
        "cvt.rn.f16x2.e2m1x2 h7, b7;\n\t"
        "cvt.rn.f16x2.e2m1x2 h8, b8;\n\t"
        "cvt.rn.f16x2.e2m1x2 h9, b9;\n\t"
        "cvt.rn.f16x2.e2m1x2 h10, b10;\n\t"
        "cvt.rn.f16x2.e2m1x2 h11, b11;\n\t"
        "cvt.rn.f16x2.e2m1x2 h12, b12;\n\t"
        "cvt.rn.f16x2.e2m1x2 h13, b13;\n\t"
        "cvt.rn.f16x2.e2m1x2 h14, b14;\n\t"
        "cvt.rn.f16x2.e2m1x2 h15, b15;\n\t"
        "mul.rn.f16x2 h0, h0, sf0_f16x2;\n\t"
        "mul.rn.f16x2 h1, h1, sf0_f16x2;\n\t"
        "mul.rn.f16x2 h2, h2, sf0_f16x2;\n\t"
        "mul.rn.f16x2 h3, h3, sf0_f16x2;\n\t"
        "mul.rn.f16x2 h4, h4, sf0_f16x2;\n\t"
        "mul.rn.f16x2 h5, h5, sf0_f16x2;\n\t"
        "mul.rn.f16x2 h6, h6, sf0_f16x2;\n\t"
        "mul.rn.f16x2 h7, h7, sf0_f16x2;\n\t"
        "mul.rn.f16x2 h8, h8, sf1_f16x2;\n\t"
        "mul.rn.f16x2 h9, h9, sf1_f16x2;\n\t"
        "mul.rn.f16x2 h10, h10, sf1_f16x2;\n\t"
        "mul.rn.f16x2 h11, h11, sf1_f16x2;\n\t"
        "mul.rn.f16x2 h12, h12, sf1_f16x2;\n\t"
        "mul.rn.f16x2 h13, h13, sf1_f16x2;\n\t"
        "mul.rn.f16x2 h14, h14, sf1_f16x2;\n\t"
        "mul.rn.f16x2 h15, h15, sf1_f16x2;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e0, h0;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e1, h1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e2, h2;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e3, h3;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e4, h4;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e5, h5;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e6, h6;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e7, h7;\n\t"
        "mov.b32 h0, {e0, e1};\n\t"
        "mov.b32 h1, {e2, e3};\n\t"
        "mov.b32 h2, {e4, e5};\n\t"
        "mov.b32 h3, {e6, e7};\n\t"
        "st.shared.v4.b32 [$0], {h0, h1, h2, h3};\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e0, h8;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e1, h9;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e2, h10;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e3, h11;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e4, h12;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e5, h13;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e6, h14;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 e7, h15;\n\t"
        "mov.b32 h4, {e0, e1};\n\t"
        "mov.b32 h5, {e2, e3};\n\t"
        "mov.b32 h6, {e4, e5};\n\t"
        "mov.b32 h7, {e6, e7};\n\t"
        "xor.b32 store_addr, $0, 16;\n\t"
        "st.shared.v4.b32 [store_addr], {h4, h5, h6, h7};\n\t"
        "}\n",
        "r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_gmem_l2(gmem_addr: Int64, *, loc=None, ip=None) -> None:
    """Fire-and-forget L2 prefetch of the global line containing an address."""
    llvm.inline_asm(
        None,
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cpasync_bulk_g2s(
    gmem_ptr: cute.Pointer,
    smem_ptr: cute.Pointer,
    tma_bar_ptr: cute.Pointer,
    size: int | Int32,
    cache_hint: int | None = None,
    *,
    loc=None,
    ip=None,
):
    gmem_ptr_i64 = gmem_ptr.toint(loc=loc, ip=ip).ir_value()
    smem_ptr_i32 = smem_ptr.toint(loc=loc, ip=ip).ir_value()
    mbar_ptr_i32 = tma_bar_ptr.toint(loc=loc, ip=ip).ir_value()
    if cache_hint is None:
        llvm.inline_asm(
            None,
            [gmem_ptr_i64, smem_ptr_i32, mbar_ptr_i32, Int32(size).ir_value()],
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$1], [$0], $3, [$2];",
            "l,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    else:
        llvm.inline_asm(
            None,
            [
                gmem_ptr_i64,
                smem_ptr_i32,
                mbar_ptr_i32,
                Int32(size).ir_value(),
                Int64(cache_hint).ir_value(),
            ],
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [$1], [$0], $3, [$2], $4;",
            "l,r,r,r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )


@dsl_user_op
def bulk_prefetch_l2(gmem_addr, size_bytes, *, loc=None, ip=None) -> None:
    """One-instruction L2 prefetch of [addr, addr+size) (16-B aligned, size % 16 == 0)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(size_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_gmem_l1(gmem_addr: Int64, *, loc=None, ip=None) -> None:
    """Fire-and-forget L1 prefetch of the global line containing an address."""
    llvm.inline_asm(
        None,
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L1 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_zero_v4(gmem_addr: Int64, *, loc=None, ip=None) -> None:
    """Store sixteen zero bytes to a 16-byte aligned global address."""
    llvm.inline_asm(
        None,
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b32 z;\n\tmov.b32 z, 0;\n\t"
        "st.global.v4.b32 [$0], {z, z, z, z};\n\t}\n",
        "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_complete_tx(mbar_ptr, tx_bytes: Int32, *, loc=None, ip=None) -> None:
    """Complete ``tx_bytes`` of a local mbarrier phase without a copy."""
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            Int32(tx_bytes).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_word_g2s(
    smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None
) -> None:
    """4-byte cp.async (LDGSTS) of one global word into shared memory."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None) -> None:
    """Complete this thread's outstanding cp.async copies."""
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_all;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_cp_q_k32(taddr: Int32, smem_addr: Int32, *, loc=None, ip=None) -> None:
    """tcgen05.cp of one 128-row x 32 B K-slice of the K-major SW128 E4M3 Q
    tile (8-row groups 1024 B apart) into TMEM lanes 0..127, 8 columns."""
    llvm.inline_asm(
        None,
        [
            Int32(taddr).ir_value(loc=loc, ip=ip),
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b32 dlo;\n\t.reg .b64 desc;\n\t"
        "bfe.u32 dlo, $1, 4, 14;\n\t"
        "or.b32 dlo, dlo, 0x10000;\n\t"
        "mov.b64 desc, {dlo, 0x40004040};\n\t"
        "tcgen05.cp.cta_group::1.128x256b [$0], desc;\n\t}\n",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mapa_shared_cluster(local_addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    """Map a shared::cta address to the same offset in a peer CTA's window."""
    result = llvm.inline_asm(
        T.i32(),
        [
            Int32(local_addr).ir_value(loc=loc, ip=ip),
            Int32(rank).ir_value(loc=loc, ip=ip),
        ],
        "mapa.shared::cluster.u32 $0, $1, $2;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@dsl_user_op
def _st_async_v4_f32(
    remote_addr: Int32,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    remote_mbar: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Posted 16 B DSMEM store counted on the destination's mbarrier."""
    llvm.inline_asm(
        None,
        [
            Int32(remote_addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
            Int32(remote_mbar).ir_value(loc=loc, ip=ip),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,f,f,f,f,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v4_f32(
    smem_addr: Int32,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """16 B store to a 16-byte aligned shared::cta address."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async_shared_cta(*, loc=None, ip=None) -> None:
    """Order this thread's generic shared-memory writes before later
    async-proxy (bulk copy) reads of them."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.shared::cta;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_copy_s2cluster(
    remote_dst: Int32,
    local_src: Int32,
    size_bytes: Int32,
    remote_mbar: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Bulk DSMEM copy of ``size_bytes`` from this CTA's shared memory into a
    peer CTA's, counted on the peer's mbarrier (complete_tx)."""
    llvm.inline_asm(
        None,
        [
            Int32(remote_dst).ir_value(loc=loc, ip=ip),
            Int32(local_src).ir_value(loc=loc, ip=ip),
            Int32(size_bytes).ir_value(loc=loc, ip=ip),
            Int32(remote_mbar).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
        "[$0], [$1], $2, [$3];",
        "r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_wait_cluster_acquire(
    mbar_addr: Int32, phase: Int32, *, loc=None, ip=None
) -> None:
    """Spin on a local mbarrier phase with cluster-scope acquire semantics.

    The phase is completed by peer CTAs (remote arrives / st.async bytes), so
    the waiter acquires at cluster scope before reading the delivered data.
    """
    llvm.inline_asm(
        None,
        [
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
            Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .pred p;\n\t"
        "MSA_PUSH_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1;\n\t"
        "@!p bra MSA_PUSH_WAIT;\n\t"
        "}\n",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class NamedBarrierDecodeSm100(enum.IntEnum):
    """Named-barrier IDs retained from the shared SM100 attention layout."""

    TmemPtr = 2
    SoftmaxStats = 3
    PageRow = 4
    StoreEpilogue = 12


class SparseAttentionDecodeTp1Q8Kv4FusedSm100:
    """TP1 Q8KV4 sparse decode with fused NVFP4->E4M3 dequant (SM100 family)."""

    def __init__(
        self,
        head_dim: int,
        head_dim_v: int = 192,
        qhead_per_kvhead: int = 128,
        n_block_size: int = 128,
        sparse_block_size: int = 16,
        max_splits: int = 1,
        use_tmem_load_reduce: bool = False,
        strided_pages: bool = True,
        head_groups: int = 1,
    ):
        assert head_dim == 256 and head_dim_v == 192, (
            "SM100 dedicated kernel requires head_dim=256 and head_dim_v=192"
        )
        assert n_block_size == 128, "SM100 decode requires tile_n=128"
        assert sparse_block_size == 16, "SM100 FP8 decode requires sparse_block_size=16"
        assert n_block_size % sparse_block_size == 0, (
            "sparse kv block must divide physical tile_n"
        )
        qk_acc_dtype = cutlass.Float32
        pv_acc_dtype = cutlass.Float32
        mma_tiler = (qhead_per_kvhead, n_block_size, head_dim)
        self.qk_acc_dtype = qk_acc_dtype
        self.pv_acc_dtype = pv_acc_dtype
        assert qhead_per_kvhead == 128, (
            "SM100 sparse decode requires qhead_per_kvhead=128"
        )
        self.qhead_per_kvhead = qhead_per_kvhead
        self.n_block_size = n_block_size
        self.sparse_block_size = sparse_block_size
        self.gather_blocks_per_tile = n_block_size // sparse_block_size
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v
        # The split mailbox spans 128 unpadded 768 B rows (the lane-major and
        # region A/B layouts below are swizzled instead of skewed).  The
        # persistent variant has no mailbox and keeps its footprint.
        self.partial_o_padding = 0 if max_splits > 1 else 4
        self.partial_o_pitch = head_dim_v + self.partial_o_padding
        self.mma_tiler = mma_tiler
        self.cluster_shape_mn = (1, 1)
        self.tmem_warp_shape_mn = (4, 1)
        self.v_major_mode = cute.nvgpu.OperandMajorMode.MN
        self.softmax_tmem_load_repetition = 64
        self.use_tmem_load_reduce = use_tmem_load_reduce
        self.tmem_load_reduce_repetition = 64
        self.epilog_tmem_load_repetition = 16
        # Stream the in-place P tile to PV in two chunks (the PV-K split is
        # pv_stream_split_k below). The first-chunk handoff uses an AsyncUmma
        # pipe, while the S-stage release remains the tail-ready and
        # full-stage ownership handoff.
        self.pv_stream_ready_events = 1
        # Lazy softmax rebase: the running max only
        # moves when a tile max exceeds it by this log2 margin. The bias base
        # is 8.6 (slightly under log2(448)=8.807): the extra ~0.2 bit
        # of headroom also absorbs the lag-1 relay staleness.
        self.rebase_log2_margin = 0.6
        self.p_log2_bias = 8.6 - self.rebase_log2_margin
        self.softmax_stats_warps = 4
        # All variants launch 20 warps: softmax 0-7, correction 8-11,
        # and MMA 12. Load/dequant roles below depend on split count;
        # persistent CTAs distribute converters across all four SMSPs.
        self.softmax_warp_ids = (0, 1, 2, 3, 4, 5, 6, 7)
        self.correction_warp_ids = (8, 9, 10, 11)
        # Persistent CTAs retain 20 launch warps for their register budget.
        # Warps 13/14 submit alternating raw stages; 16..19 convert four
        # passes each, one converter per SMSP. Warp 15 has no steady-state role.
        self.dequant_warp_ids = (
            (16, 17, 18, 19) if max_splits == 1 else (14, 15, 16, 17, 18, 19)
        )
        # Split-8 trains are at most two steps long and their correction
        # warps only act once step 1's statistics exist, after both stages
        # are converted; they convert a share of every raw stage first.
        self.dequant_assist_warp_ids = (
            self.correction_warp_ids if max_splits == 8 else ()
        )
        # Split-8 and split-2 issue their Q TMA right after the PDL wait (Q
        # does not depend on TopK); the split-4 trains keep the in-loop issue.
        self.early_q_tma = max_splits in (2, 8)
        # Split-8 trains (at most two steps, one K/V stage each) publish each
        # dequantized stage in two halves: the first task of eight converting
        # warps covers K64 chunks 0-1 of all 128 tokens and opens a per-stage
        # half gate, so QK's first two K64 trains overlap the conversion of
        # chunks 2-3; the full-stage commit still gates chunks 2-3 and PV.
        # Head-band variants only: one-band split-8 (eight rows) keeps the
        # row-major passes and the single full-stage commit.
        self.dequant_half_gate = max_splits == 8 and head_groups > 1
        self.dequant_half_gate_warps = 8
        # Split-2/4/8 raw-KV issue: each copy is a uniform-operand instruction,
        # so one warp issuing a step's eight packed TMA boxes and eight scale
        # copies takes longer per step than the copies' own latency.  The eight softmax warps (idle until S0) instead each
        # resolve and issue sparse block b = warp of every step that has a
        # fresh staging stage (split-8: both steps; split-4: all four;
        # split-2: steps 0-3) in parallel; the load warp publishes the
        # step-zero mask, arms those
        # stages' transaction counts (tx-count may go transiently negative)
        # and issues the remaining ring-wrapping steps itself.
        self.parallel_kv_issue = max_splits in (2, 4, 8)
        # A split-8 row whose TopK fits one 128-token step has one active
        # rank: it normalizes and TMA-stores O itself instead of pushing FP32
        # partials to idle owners.  Split-2/4 rows always take the FP32 push
        # merge, a lone active rank included.
        self.lone_rank_store = max_splits == 8
        self.packed_bytes_per_token = head_dim // 2
        self.scale_groups_per_token = head_dim // 16
        # The load warp resolves the bootstrap steps directly; the page warps
        # publish only the bulk remainder through this single metadata handoff.
        self.topk_prefetch_stages = 1
        self.tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS
        self.threads_per_warp = 32
        self.tmem_s_offset = 0
        # The TMEM map is fixed: S stages 0-127/128-255 (stats cols 0-1 and P
        # cols 32-63 alias in place), O 256-447, 448-511 unused.
        self.tmem_o_offset = 256
        # Persistent split-1 keeps the row's Q in the unused TMEM columns
        # 448..511 (one tcgen05.cp train per row) and runs QK with A from
        # TMEM, so every QK train reads only K from shared memory.
        self.tmem_q_offset = 448
        self.sparse_meta_stages = 16
        self.sparse_mask_chunks = n_block_size // 32
        assert max_splits in (1, 2, 4, 8), "decode supports split counts 1, 2, 4, and 8"
        self.max_splits = max_splits
        self.split_kv = max_splits > 1
        # Paged cache layout (static): strided pages read the packed cache
        # and its scales through their own runtime page strides (component
        # views); otherwise both are canonical contiguous page arrays, which
        # keeps the 2-D packed TMA and single multiply-add block addresses.
        self.strided_pages = strided_pages
        # Each fixed split cap selects one kernel variant:
        # - persistent: split-1 CTAs serve several query rows (row block_x,
        #   then the rows dealt to them); split CTAs own one (row, split) tile.
        # - raw_kv_bulk_load: persistent split-1 stages raw KV with
        #   lane-parallel 1-D bulk copies into a padded linear ring; split
        #   CTAs use SW128 tensor TMA boxes.
        # - page_warp_metadata: persistent page warps publish the
        #   post-bootstrap page plan; the split-2/4/8 trains resolve every
        #   physical block id in softmax/load-warp registers.
        # - dequant_schedule: persistent split-1 maps XOR-permuted passes with
        #   next-task prefetch; split CTAs convert contiguous tasks with
        #   next-task prefetch.
        # - split_reduce: barrier layout of the split CTAs' DSMEM push merge
        #   (split-2/4 one destination gate per phase; split-8 reserves
        #   row-band x panel slots and uses the first two).
        self.persistent = max_splits == 1
        self.raw_kv_bulk_load = max_splits == 1
        self.page_warp_metadata = max_splits == 1
        self.dequant_schedule = {
            1: "xor_pipelined",
            2: "contiguous_pipelined",
            4: "contiguous_pipelined",
            8: "contiguous_pipelined",
        }[max_splits]
        self.split_reduce = {1: "none", 2: "gate", 4: "gate", 8: "band_panel"}[
            max_splits
        ]
        # Split CTAs merge by push: each source CTA writes its FP32 partial
        # rows straight into the owning CTA's mailbox with st.async (byte
        # counted on the owner's mbarrier).  Owners reduce from local SMEM, so
        # the merge has no DSMEM read round trips and no CTA has to stay
        # resident for peer reads.  Rank r owns heads [r*H, (r+1)*H), H =
        # 128/max_splits; its mailbox row s*H + j holds source s's head r*H+j.
        self.push_merge = max_splits in (2, 4, 8)
        # Head groups (split-4/8): a row runs as `head_groups` clusters that
        # each compute the whole row but merge and store only their own band of
        # 128/head_groups heads.  The DSMEM push -- bound by each source's
        # cluster-network egress -- then carries 1/head_groups of the FP32
        # partial per source; the replicated K/V work runs on otherwise idle
        # SMs.  Only small plans (one wave of clusters) use it.
        assert head_groups in (1, 2, 4), "decode supports head groups 1, 2 and 4"
        assert head_groups == 1 or max_splits in (4, 8), "head groups need split-4/8"
        self.head_groups = head_groups
        self.group_heads = qhead_per_kvhead // head_groups
        self.push_heads_per_rank = self.group_heads // max_splits
        # Correction warps (32 rows each) holding a rank's own rows: split-2
        # owners keep 64 heads, so two warps publish them locally.
        self.push_own_warps = max(1, self.push_heads_per_rank // 32)
        # When every 32-row warp feeds a single owner (split-2 and one-band
        # split-4), the mailbox is lane-major: source s's head j, four-column
        # block cb, sits at FP32 offset ((s * 48 + cb) * H + (j ^ (cb & 7))) * 4,
        # so each lane pushes its TMEM row fragment straight from registers as
        # one contiguous per-owner run per block, with no shared-memory
        # transpose.  Narrower owner groups (split-8, head bands) use the
        # region A/B mailbox of the bulk push below: their lanes would scatter
        # 16 B packets over several owners per instruction.
        self.lane_major_mailbox = self.push_merge and self.push_heads_per_rank >= 32
        # Head-band clusters (402/802/804) push with bulk DSMEM copies instead
        # of 16 B st.async packets: only one or two correction warps hold a
        # band's rows, and their serialized TMEM load -> stage -> st.async
        # chain bounds the push.  A source stages each remote owner's rows
        # contiguously in dead shared memory (columns 0..127 in the raw
        # staging ring, 128..191 in the dead Q tile) and one cp.async.bulk per
        # owner and phase moves them (one-band split-8, with four pushing
        # warps, stays faster on st.async).  The mailbox is then
        # per phase and source contiguous: region A holds [source][head]
        # rows of 32 16 B chunks, region B [source][head] rows of 16 chunks,
        # chunk c of the row of in-band head g at c ^ (g & 7) (conflict-free
        # staging stores and owner loads).  A source's copies read its shared
        # memory until they complete, so every owner acknowledges the full
        # receipt on the source's push-done barrier and the source stays
        # resident until all owners have.
        self.bulk_push = (
            self.push_merge and head_groups > 1 and not self.lane_major_mailbox
        )
        # One-band split-8 keeps the four-warp st.async push for columns
        # 0..127 (written into the region A layout) and moves columns
        # 128..191 with bulk copies, so the copy engine streams phase B while
        # the phase A packets drain.
        self.bulk_push_b = (
            self.push_merge
            and max_splits == 8
            and head_groups == 1
            and not self.lane_major_mailbox
        )
        # Region A/B mailbox layout, receipt acknowledgements and push-done
        # residency are shared by both bulk variants.
        self.bulk_mailbox = self.bulk_push or self.bulk_push_b
        assert not self.push_merge or self.lane_major_mailbox or self.bulk_mailbox
        self.bulk_push_region_b_floats = max_splits * self.push_heads_per_rank * 128
        # FP32 numerator row plus the (max, sum) pair per pushed head.
        self.push_bytes_per_source = self.push_heads_per_rank * (head_dim_v * 4 + 8)
        # Two receive phases per owner: gate A counts the (max, sum) pairs and
        # numerator columns 0..127, gate B columns 128..191, so owners reduce
        # the first 128 columns while the last 64 are still in flight.
        self.push_bytes_phase_a = self.push_heads_per_rank * (128 * 4 + 8)
        self.push_bytes_phase_b = self.push_heads_per_rank * ((head_dim_v - 128) * 4)
        assert (
            self.push_bytes_phase_a + self.push_bytes_phase_b
            == self.push_bytes_per_source
        )
        # Per-variant tuning.
        # PV-K elements streamed with the first P chunk (two K-phases on every
        # variant): PV's head chunk starts once the first 64 exponentials are
        # stored, and the tail-score reload below assumes this 64-token head.
        self.pv_stream_split_k = 64
        # Unmasked persistent split-1 steps (every split step keeps its
        # scores) hold only the 64-token head of the score tile in registers
        # through the head publication and re-load score columns 64..127
        # (never overwritten by the in-place P, which occupies columns
        # 32..63) after the head store is issued.  The
        # tail exponentials then depend on a TMEM load ordered behind the head
        # P-ready arrive, so the compiler cannot hoist them above it: PV's
        # head chunk overlaps the tail exponentials, and the softmax warps
        # never hold 128 scores plus the P words at once.
        self.softmax_reload_tail = max_splits == 1
        # Raw staging ring depth (packed + scales per 128-token step).  The
        # 1-2-step split-8 trains put every step's TMA in flight upfront, and
        # so do the four-step split-4 trains (four raw slots, three
        # dequantized-K stages: the mailbox still fits the three-stage ring);
        # the eight-step split-2 trains keep the same four raw / three
        # dequantized stages and wrap steps 4-7 onto the ring; persistent
        # split-1 keeps four raw slots and a disjoint sO slab so consecutive
        # work tiles overlap across continuous rings.
        self.kv_staging_stages = {1: 4, 2: 4, 4: 4, 8: 5}[max_splits]
        # Step-zero mask slots: persistent CTAs index four slots by the
        # CTA-local tile counter, leaving two full tiles of reuse slack; a
        # split CTA owns one work tile.
        # Persistent row order: a CTA always serves row block_x first, so its
        # first row starts exactly as the strided walk does.  Meanwhile the
        # correction warps (idle until step 1's statistics exist) order the
        # remaining rows longest first and deal them out wave by wave, the
        # least-loaded CTAs (by TopK steps) taking the longest rows.  Every
        # CTA derives the same deal from the same lengths; equal step counts
        # reproduce the strided walk {block_x, block_x + grid_x, ...}.  The
        # roles read rows past the first from a shared-memory table that an
        # mbarrier publishes.
        self.sched_max_rows = 32
        # Table words: row ids [0, R), TopK lengths [R, 2R), then the CTA's
        # row count (R = sched_max_rows; entry 0 is unused: row block_x).
        self.sched_count_word = 2 * self.sched_max_rows
        self.sched_table_words = 2 * self.sched_max_rows + 1
        # Deal capacity: rows ranked through a byte step-count image in the
        # O slabs, CTAs ranked two per correction thread.
        self.sched_sort_rows = 4096
        self.sched_sort_ctas = 256
        # Deal cost of a row: its TopK steps plus a fixed per-row cost (Q,
        # TopK row, pipeline refill and epilogue), in step units.
        self.sched_row_cost_steps = 2
        # Rounds in which only CTAs below (minimum load + next row's cost)
        # take a row (LPT order); later rounds deal one row to every CTA.
        # Two rounds absorb the first-row imbalance; longer LPT phases pile
        # the short tail rows onto the lightest CTAs back to back.
        self.sched_lpt_rounds = 2
        assert self.sched_lpt_rounds <= 2, "the slot lookup tracks two LPT rounds"
        # Steps the load warp issues from its own top-k reads before
        # consuming the page-warp plan (persistent page-warp metadata).
        self.load_bootstrap_steps = 1
        # The split-4/8 softmax publishes a correction token for step zero
        # that correction discards; split-1/2 omit that event.
        self.publish_step0_stats = max_splits in (4, 8)
        # Split-2/4 trains run every softmax step, step zero included, through
        # one softmax_step code copy (runtime step-zero flags); the two-step
        # split-8 train keeps its dedicated step-zero instantiation.
        self.split_softmax_unified = max_splits in (2, 4)
        # Raw-KV bulk copies (persistent) are L2 evict-first.
        self.raw_kv_cache_hint = (
            RAW_KV_L2_EVICT_FIRST if self.raw_kv_bulk_load else None
        )
        # Keep the smaller scale working set in L2 while streaming packed KV.
        self.scale_kv_cache_hint = (
            RAW_SCALE_L2_EVICT_LAST if self.raw_kv_bulk_load else None
        )

    def _setup_attributes(self):
        # The masked step-zero softmax path consumes kv16 mask metadata;
        # other sparse configurations are not implemented by this kernel.
        assert self.sparse_block_size == 16 and self.topk_capacity == 128, (
            "SM100 FP8 decode requires sparse_block_size=16 and topk_capacity=128 "
            "(kv16 step-reorder bitmask path)"
        )
        warp_base = self.correction_warp_ids[-1] + 1
        self.mma_warp_id = warp_base
        self.load_warp_id = warp_base + 1
        self.page_warp_id = warp_base + (4 if self.persistent else 2)
        # The first two persistent dequant warps also build the page plan.
        self.page_bulk_warps = 2
        self.page_bulk_entries_per_lane = 4 // self.page_bulk_warps
        self.threads_per_cta = self.threads_per_warp * (self.dequant_warp_ids[-1] + 1)
        # Epilogue: all 4 correction warps stage sO, then one warp
        # issues a single coalesced TMA bulk store.
        self.epilog_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierDecodeSm100.StoreEpilogue),
            num_threads=self.threads_per_warp * 4,
        )
        # The relay uses one rendezvous after both softmax groups finish the
        # work tile and needs no per-step empty credits.
        self.relay_tile_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierDecodeSm100.SoftmaxStats),
            num_threads=self.threads_per_warp * len(self.softmax_warp_ids),
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierDecodeSm100.TmemPtr),
            num_threads=self.threads_per_warp
            * (1 + len(self.softmax_warp_ids) + len(self.correction_warp_ids)),
        )
        # Per-SMSP register budget with five warps per SMSP.  A 640-thread CTA
        # launches with 96 registers per thread (65536 / 640 rounded down to
        # the 8-register granule), so the setmaxnreg pool is 480 per lane, not
        # the 512 of the 16-warp Q8KV8 kernel: 168+168+64+40+40 = 480 exactly
        # (the head-band split-8 variants trim correction to 56).  Any larger
        # total makes setmaxnreg.inc spin forever.  The load, MMA and dequant
        # warps keep the common 40-register budget; the dequant warpgroup
        # needs ~20 live registers per 16-channel group.
        self.num_regs_softmax = 168
        self.num_regs_correction = (
            56 if self.max_splits == 8 and self.head_groups > 1 else 64
        )
        self.num_regs_other = 40
        # Destination receive gates of the DSMEM split merge: one per receive
        # phase (gates A and B).  The split-8 layout reserves one slot per
        # correction-warp row band and 64-column producer panel; the push
        # merge uses its first two.
        self.partial_ready_panels = 3
        self.split_ready_mbars = (
            len(self.correction_warp_ids) * self.partial_ready_panels
            if self.split_reduce == "band_panel"
            else 2
        )
        self.k_tile = 64
        self.mma_tiler_qk = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            self.k_tile,
        )
        self.iterations_qk = self.head_dim // self.k_tile
        self.k_subtiles_qk = 1
        self.kv_chunks_per_stage = self.iterations_qk
        # Skew successive 8 KiB K64 planes by two 64 B SW64 rows so each
        # eight-lane dequant-store phase reaches a distinct bank group.
        # Layout strides are in E4M3 elements, which are bytes on this path.
        assert self.k_dtype.width == 8
        self.k64_plane_elems = self.n_block_size * self.k_tile
        self.k64_plane_padding_elems = 128
        self.k64_plane_pitch_elems = self.k64_plane_elems + self.k64_plane_padding_elems
        self.kv_stage_pitch_elems = (
            self.kv_chunks_per_stage * self.k64_plane_pitch_elems
        )
        self.mma_tiler_pv = (
            self.mma_tiler[0],
            self.head_dim_v,
            self.mma_tiler[1],
        )
        self.block_tiler_pv = self.mma_tiler_pv
        self.iterations_pv = self.head_dim_v // self.mma_tiler_pv[1]
        self.tma_sparse_block_size = self.sparse_block_size
        self.tma_blocks_per_tile = self.n_block_size // self.tma_sparse_block_size
        # The bulk raw-KV ring pads each 2 KiB packed block by 16 B.
        self.packed_block_bytes = (
            self.tma_sparse_block_size * self.packed_bytes_per_token
        )
        self.packed_block_pad_bytes = 16
        self.packed_block_pitch_bytes = (
            self.packed_block_bytes + self.packed_block_pad_bytes
        )
        self.packed_stage_pitch_bytes = (
            self.tma_blocks_per_tile * self.packed_block_pitch_bytes
        )
        # Stage the full K256 query behind one completion credit.  All four
        # K64 chunks consume stage zero with consecutive K32 phase pairs.
        self.q_load_tiler = (self.mma_tiler_qk[0], self.mma_tiler_qk[1], 256)
        self.q_data_stages = 1
        self.q_stage = 1
        # The dequantized E4M3 K and V share one physical SMEM tile and one
        # dequant->MMA pipeline. In a split CTA, Q and the epilogue output
        # tile have disjoint lifetimes: two output slabs plus temporal
        # final-stat aliasing keep their allocation at Q's 32 KiB footprint.
        # A persistent CTA keeps Q, sO and the final stats disjoint so it can
        # stage tile t+1's Q while tile t's epilogue still runs.
        # Dequantized-K stage ring depth per variant; the shared-memory budget
        # is split with the raw staging ring and the Q/O allocations.
        self.kv_stage = {1: 3, 2: 3, 4: 3, 8: 2}[self.max_splits]
        # One staging stage = 8 sparse blocks x 16 tokens x (128 B + 16 B).
        self.staging_tx_bytes = (
            self.tma_blocks_per_tile
            * self.tma_sparse_block_size
            * (self.packed_bytes_per_token + self.scale_groups_per_token)
        )
        self.qk_acc_stage = 2
        # Steps whose raw copies the softmax warps issue (parallel_kv_issue):
        # every step of the split train that gets a fresh staging stage.
        self.parallel_issue_steps = min(
            self.topk_capacity // self.gather_blocks_per_tile // self.max_splits,
            self.kv_staging_stages,
        )
        # Split-8 page-row stage: before the PDL wait the softmax warps copy
        # the request's plan-owned page-table row (up to pt_stage_entries - 1
        # pages, plus page_table[0][0] for dead entries in the last word) into
        # the raw ring's last stage, which no split-8 copy reaches (its two
        # steps use stages 0-1) before the push staging.  The post-wait TopK
        # -> physical-block hops then read shared memory instead of making a
        # global round trip; pages past the staged prefix fall back to the
        # global read.
        self.pt_smem_stage = self.parallel_kv_issue and self.max_splits == 8
        self.pt_stage_entries = 4096
        if self.pt_smem_stage:
            assert self.parallel_issue_steps < self.kv_staging_stages
            stage_bytes = self.n_block_size * self.packed_bytes_per_token
            assert self.pt_stage_entries * 4 <= stage_bytes
            self.pt_stage_offset_bytes = (self.kv_staging_stages - 1) * stage_bytes
            self.page_row_barrier = pipeline.NamedBarrier(
                barrier_id=int(NamedBarrierDecodeSm100.PageRow),
                num_threads=self.threads_per_warp * len(self.softmax_warp_ids),
            )
        # Split-8 CTAs own very short trains; a third stats token decouples
        # their softmax groups from correction drain.  Longer split-1/2/4
        # sequences use two pipeline stages.
        self.s_corr_stage = 3 if self.max_splits == 8 else 2
        self.mma_corr_stage = 1

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mKVScale: cute.Tensor,
        mTopkIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mPageTable: cute.Tensor,
        mRowRequest: cute.Tensor,
        mRowLocalValid: cute.Tensor,
        mO: cute.Tensor,
        softmax_scale: Float32,
        max_active_ctas: Optional[Int32],
        stream: cuda.CUstream = None,
    ):
        q_tensor, o_tensor = mQ, mO

        q_rank = len(mQ.shape)
        if cutlass.const_expr(q_rank == 3):
            d = mQ.shape[2]
        else:
            raise RuntimeError(f"SM100 decode expects q rank 3, got rank {q_rank}")

        if cutlass.const_expr(len(mKV.shape) != 3):
            raise RuntimeError("paged KV expects [pages, 128, 128]")
        if cutlass.const_expr(len(mKVScale.shape) != 3):
            raise RuntimeError("paged KV scales expect [pages, 128, 16]")
        if cutlass.const_expr(mKV.element_type != Uint8):
            raise TypeError(
                f"Q8KV4 decode requires a uint8 packed KV cache, got {mKV.element_type}"
            )
        if cutlass.const_expr(mKVScale.element_type != cutlass.Float8E4M3FN):
            raise TypeError(
                f"Q8KV4 decode requires Float8E4M3FN KV scales, got {mKVScale.element_type}"
            )
        # Keep the shared attention layout's broadcast batch axis at extent one.
        # Requests are already flattened into global_q by the host plan, and
        # the TP1 cache holds a single KV head.
        b = 1
        h_k = 1

        scale_softmax_log2 = softmax_scale * math.log2(math.exp(1.0))
        h_r = self.qhead_per_kvhead
        # The public wrapper fixes Hkv=1 and validates Hq=128.
        d64 = cute.assume(Int64(d), divby=128)
        d_v = mO.shape[2]
        d_v64 = cute.assume(Int64(d_v), divby=16)
        h_r64 = Int64(h_r)
        h_k64 = Int64(h_k)
        s_q_total = q_tensor.shape[0]
        kv_pages = mKV.shape[0]
        if cutlass.const_expr(self.strided_pages):
            # Page strides in bytes (16-byte multiples): the packed cache and
            # its scales may be component views inside wider per-page rows.
            kv_page_stride = cute.assume(Int64(mKV.stride[0]), divby=16)
            scale_page_stride = cute.assume(Int64(mKVScale.stride[0]), divby=16)
        else:
            kv_page_stride = Int64(self.n_block_size * self.packed_bytes_per_token)
            scale_page_stride = Int64(self.n_block_size * self.scale_groups_per_token)

        # Q is [total_q, Hkv * 128, 256].  Reinterpret it as
        # (q_head_in_group, d, ((global_q, h_k), b)) so the MMA M dimension is
        # the 128 Q heads belonging to one KV head and one query token.
        q_layout = cute.make_layout(
            (h_r, d, ((s_q_total, h_k), b)),
            stride=(d64, 1, ((d64 * h_r64 * h_k64, d64 * h_r64), 0)),
        )
        q = cute.make_tensor(q_tensor.iterator, q_layout)
        # View the packed cache as ((token in page, page), 128 B) E2M1 pairs
        # (flat tokens for contiguous pages) for the staging copies; the
        # scale cache is addressed per 16-token block from its base and page
        # stride.  The dequant warps produce the E4M3 K tile in SMEM; V is
        # that tile's channel-64..255 re-view, exactly as in Q8KV8.
        if cutlass.const_expr(self.strided_pages):
            kp_layout = cute.make_layout(
                ((self.n_block_size, kv_pages), self.packed_bytes_per_token),
                stride=((self.packed_bytes_per_token, kv_page_stride), 1),
            )
            ks_layout = cute.make_layout(
                ((self.n_block_size, kv_pages), self.scale_groups_per_token),
                stride=((self.scale_groups_per_token, scale_page_stride), 1),
            )
        else:
            kp_layout = cute.make_layout(
                (kv_pages * Int64(self.n_block_size), self.packed_bytes_per_token),
                stride=(Int64(self.packed_bytes_per_token), 1),
            )
            ks_layout = cute.make_layout(
                (kv_pages * Int64(self.n_block_size), self.scale_groups_per_token),
                stride=(Int64(self.scale_groups_per_token), 1),
            )
        kp = cute.make_tensor(cute.recast_ptr(mKV.iterator, dtype=Uint8), kp_layout)
        ks = cute.make_tensor(
            cute.recast_ptr(mKVScale.iterator, dtype=Uint8), ks_layout
        )
        # O has the same logical heads as Q, but the V/O dimension may be
        # smaller than the QK storage dimension.
        o_layout = cute.make_layout(
            (h_r, d_v, ((s_q_total, h_k), b)),
            stride=(d_v64, 1, ((d_v64 * h_r64 * h_k64, d_v64 * h_r64), 0)),
        )
        o = cute.make_tensor(o_tensor.iterator, o_layout)
        # setup static attributes before smem/grid/tma computation
        self.q_dtype = q.element_type
        # The MMA-facing KV dtype is the dequantized E4M3 tile.
        self.k_dtype = cutlass.Float8E4M3FN
        self.v_dtype = cutlass.Float8E4M3FN
        self.o_dtype = o.element_type
        self.topk_capacity = mTopkIndices.shape[2]
        self._setup_attributes()
        # msa_v2 uses head-major sparse metadata:
        # topK indices [Hkv, total_q, 128], lengths [Hkv, total_q].
        if cutlass.const_expr(self.q_dtype != cutlass.Float8E4M3FN):
            raise TypeError(f"FP8 decode requires Float8E4M3FN, got {self.q_dtype}")
        if cutlass.const_expr(d != self.head_dim):
            raise RuntimeError("SM100 decode requires QK head_dim=256")
        if cutlass.const_expr(d_v != self.head_dim_v):
            raise RuntimeError("SM100 decode O head_dim_v does not match kernel config")
        self.tile_p_like_fp32 = (
            self.mma_tiler_qk[1] // Float32.width * self.q_dtype.width
        )

        if cutlass.const_expr(self.persistent):
            # One CTA per row up to the active SM count, then fill every SM:
            # the row deal spreads the rows past the first wave longest first
            # over the whole partition, so mixed TopK lengths balance across
            # every SM, while equal-length plans keep the minimum rows per CTA.
            total_q_i32 = Int32(s_q_total)
            grid_ctas = (
                total_q_i32 if total_q_i32 < max_active_ctas else max_active_ctas
            )
            grid = (grid_ctas, 1, 1)
        else:
            # One CTA per (query row, head group, split rank).
            grid = (s_q_total * self.max_splits * self.head_groups, 1, 1)

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        # The dequantized K stage is written K-major (token rows of channels).
        self.k_major_mode = cute.nvgpu.OperandMajorMode.K
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != cute.nvgpu.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.o_dtype != cutlass.BFloat16):
            raise TypeError(f"O dtype must be BF16, got {self.o_dtype}")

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

        tiled_mma_qk_ts = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.k_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.qk_acc_dtype,
            cta_group,
            self.mma_tiler_qk[:2],
            tcgen05.OperandSource.TMEM,
        )
        tQ_tmem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma_qk_ts,
            self.mma_tiler_qk,
            self.q_dtype,
            1,
        )
        tQ_tmem_layout_one_stage = cute.select(tQ_tmem_layout, mode=[0, 1, 2])

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma_qk.thr_id.shape,),
        )

        self.epi_tile = self.block_tiler_pv[:2]
        self.o_full_tile = (self.block_tiler_pv[0], self.head_dim_v)
        # A persistent CTA uses 32-column output slabs: halving the
        # double-buffered epilogue footprint funds a fourth raw NVFP4 stage,
        # extending load/dequant run-ahead on every sparse step; the six
        # output panels are paid only once per row.
        self.o_tma_tile = (self.block_tiler_pv[0], 32 if self.persistent else 64)
        self.o_tma_stages = 2
        # A lone-rank row of a head-band variant runs on the rank zero of its
        # first lone_store_bands bands; band g stores the output panels
        # p with p % lone_store_bands == g.
        self.lone_store_bands = min(
            self.head_groups, self.head_dim_v // self.o_tma_tile[1]
        )

        sQ_layout = sm100_utils.make_smem_layout_a(
            tiled_mma_qk,
            self.q_load_tiler,
            self.q_dtype,
            self.q_data_stages,
        )
        # Preserve the canonical MMA mode topology and SW64 functional while
        # replacing its compact plane axis with the padded physical pitch.
        sK_layout_canon = sm100_utils.make_smem_layout_b(
            tiled_mma_qk,
            self.mma_tiler_qk,
            self.k_dtype,
            self.kv_stage * self.kv_chunks_per_stage,
        )
        sK_layout = cute.make_composed_layout(
            sK_layout_canon.inner,
            0,
            cute.append(
                cute.select(sK_layout_canon.outer, mode=[0, 1, 2]),
                cute.make_layout(
                    self.kv_stage * self.kv_chunks_per_stage,
                    stride=self.k64_plane_pitch_elems,
                ),
            ),
        )
        sK_load_layout = sm100_utils.make_smem_layout(
            cute.nvgpu.OperandMajorMode.K,
            (self.n_block_size, self.k_tile),
            self.k_dtype,
            self.kv_stage * self.k_subtiles_qk * self.kv_chunks_per_stage,
        )
        # Dequant write view over the K stage ring: (token, (channel in a
        # 16-channel group, 16 B segment of the 64 B SW64 row, K64 chunk),
        # stage).  It shares sK_layout.inner, so the swizzle the MMA
        # descriptors expect is the one the dequant stores apply.
        sK_dequant_layout = cute.make_composed_layout(
            sK_layout.inner,
            0,
            cute.make_layout(
                (
                    self.n_block_size,
                    (16, self.k_tile // 16, self.kv_chunks_per_stage),
                    self.kv_stage,
                ),
                stride=(
                    self.k_tile,
                    (1, 16, self.k64_plane_pitch_elems),
                    self.kv_stage_pitch_elems,
                ),
            ),
        )
        # Raw staging ring: one 16-token sparse block is a contiguous 2 KiB
        # packed span and a contiguous 256 B scale span in GMEM.
        if cutlass.const_expr(self.raw_kv_bulk_load):
            # Keep the destination linear so lane-parallel 1-D cp.async.bulk
            # copies can deposit each complete block with no per-row address
            # transform; a 16-byte pad separates consecutive packed blocks.
            packed_swizzle_bits = 0
            packed_stage_bytes = self.packed_stage_pitch_bytes
            packed_block_stride = self.packed_block_pitch_bytes
        else:
            # SW128 rotates each packed row's 16-byte segments in SMEM so a
            # dequant warp's eight token rows do not alias the same banks.
            packed_swizzle_bits = 3
            packed_stage_bytes = self.n_block_size * self.packed_bytes_per_token
            packed_block_stride = (
                self.tma_sparse_block_size * self.packed_bytes_per_token
            )
        scale_stage_bytes = self.n_block_size * self.scale_groups_per_token
        sKP_tma_layout = cute.make_composed_layout(
            cute.make_swizzle(packed_swizzle_bits, 4, 3),
            0,
            cute.make_layout(
                (
                    self.tma_sparse_block_size,
                    self.packed_bytes_per_token,
                    (self.kv_staging_stages, self.tma_blocks_per_tile),
                ),
                stride=(
                    self.packed_bytes_per_token,
                    1,
                    (packed_stage_bytes, packed_block_stride),
                ),
            ),
        )
        sKS_tma_layout = cute.make_layout(
            (
                self.tma_sparse_block_size,
                self.scale_groups_per_token,
                (self.kv_staging_stages, self.tma_blocks_per_tile),
            ),
            stride=(
                self.scale_groups_per_token,
                1,
                (
                    scale_stage_bytes,
                    self.tma_sparse_block_size * self.scale_groups_per_token,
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
        # The tensor base is shifted by one padded K64 plane in the kernel,
        # so this N=192 view covers D=[64, 256).
        sV_layout = cute.make_composed_layout(
            sK_layout.inner,
            0,
            cute.make_layout(
                (
                    (
                        (self.k_tile, self.head_dim_v // self.k_tile),
                        self.n_block_size // 4,
                    ),
                    1,
                    4,
                    self.kv_stage,
                ),
                stride=(
                    (
                        (1, self.k64_plane_pitch_elems),
                        self.k_tile,
                    ),
                    0,
                    self.n_block_size * 16,
                    self.kv_stage_pitch_elems,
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

        if cutlass.const_expr(self.raw_kv_bulk_load):
            # Packed and scale blocks both use lane-parallel 1-D bulk copies
            # on the flat byte views; no tensor TMA descriptor is needed.
            tma_atom_KP, tma_tensor_KP = None, kp
        else:
            # Sparse TMA loads of the raw packed blocks; the scale blocks use
            # lane-parallel 1-D bulk copies on the flat byte view instead.
            tma_atom_KP, tma_tensor_KP = cute.nvgpu.cpasync.make_tiled_tma_atom(
                tma_load_op,
                kp,
                sKP_tma_layout,
                (self.tma_sparse_block_size, self.packed_bytes_per_token),
            )
        # Epilogue: swizzled sO staging layout + one-shot TMA bulk store
        # (per-thread strided STGs would waste most of every sector).
        sO_layout = sm100_utils.make_smem_layout_epi(
            self.o_dtype,
            self.o_layout,
            self.o_tma_tile,
            self.o_tma_stages,
        )
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_O, tma_tensor_O = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op,
            o,
            cute.select(sO_layout, mode=[0, 1]),
            self.o_tma_tile,
        )
        q_copy_size = cute.size_in_bytes(self.q_dtype, sQ_layout_one_stage)
        self.tma_copy_q_bytes = q_copy_size * cute.size(tiled_mma_qk.thr_id.shape)
        # cosize() ends at the last live byte, so reserve the final plane's
        # trailing pad explicitly as well.
        self.k_ring_alloc_bytes = (
            self.kv_stage * self.kv_stage_pitch_elems * self.k_dtype.width // 8
        )
        self.k_smem_alloc_bytes = max(
            self.k_ring_alloc_bytes,
            cute.cosize(sK_layout.outer) * self.k_dtype.width // 8,
            cute.cosize(sK_load_layout.outer) * self.k_dtype.width // 8,
            cute.cosize(sK_dequant_layout.outer) * self.k_dtype.width // 8,
        )
        if cutlass.const_expr(self.raw_kv_bulk_load):
            self.staging_packed_alloc_bytes = (
                self.kv_staging_stages * self.packed_stage_pitch_bytes
            )
            assert cute.cosize(sKP_tma_layout.outer) <= self.staging_packed_alloc_bytes
            staging_pad_bytes = self.tma_blocks_per_tile * self.packed_block_pad_bytes
        else:
            self.staging_packed_alloc_bytes = cute.cosize(sKP_tma_layout.outer)
            staging_pad_bytes = 0
        self.staging_scale_alloc_bytes = cute.cosize(sKS_tma_layout)
        assert (
            self.staging_packed_alloc_bytes + self.staging_scale_alloc_bytes
            == self.kv_staging_stages * (self.staging_tx_bytes + staging_pad_bytes)
        )
        self.v_smem_alloc_bytes = cute.cosize(sV_layout.outer) * self.v_dtype.width // 8
        self.kv_smem_alloc_bytes = max(
            self.k_smem_alloc_bytes,
            self.v_smem_alloc_bytes,
            # The split mailbox aliases this allocation after the KV train:
            # one FP32 numerator row plus max/sum statistics for every head
            # (the persistent variant keeps the same footprint; its row-order
            # table sits in the tail past the K/V stages).
            (self.qhead_per_kvhead * self.partial_o_pitch + 2 * self.qhead_per_kvhead)
            * (Float32.width // 8),
        )
        self.final_stats_bytes = 2 * self.qhead_per_kvhead * 2 * (Float32.width // 8)
        # Push-merge transpose scratch (4 warps x 32 rows x (128 + 4) FP32)
        # in the dead raw staging ring.
        push_stage_bytes = 4 * 32 * (128 + 4) * (Float32.width // 8)
        raw_ring_bytes = (
            self.staging_packed_alloc_bytes + self.staging_scale_alloc_bytes
        )
        assert not self.push_merge or raw_ring_bytes >= push_stage_bytes
        if cutlass.const_expr(self.persistent):
            # Q, the O staging slabs and the final-stat mailbox are disjoint
            # so a persistent CTA can stage tile t+1's Q while tile t's
            # epilogue still reads sO and sFinalStats.
            self.q_smem_alloc_bytes = (
                cute.cosize(sQ_layout.outer) * self.q_dtype.width // 8
            )
            self.o_smem_alloc_bytes = (
                cute.cosize(sO_layout.outer) * self.o_dtype.width // 8
            )
            # A persistent CTA has no split mailbox, so the row-order table
            # (row ids, then TopK lengths) takes the tail of the K/V
            # allocation past every dequantized K/V stage view.  The deal's
            # scratch borrows the O slabs: the correction warps deal before
            # their first epilogue writes them.
            sched_offset = max(
                self.k_smem_alloc_bytes,
                self.k64_plane_pitch_elems * self.v_dtype.width // 8
                + self.v_smem_alloc_bytes,
            )
            self.sched_table_offset_bytes = (sched_offset + 15) // 16 * 16
            assert (
                self.sched_table_offset_bytes + self.sched_table_words * 4
                <= self.kv_smem_alloc_bytes
            )
            # Deal scratch in the O slabs: step-count bytes, then per-warp key
            # counts, warp minima, row-key bases and this CTA's positions.
            self.sort_cnt_offset = self.sched_sort_rows
            self.sort_min_offset = self.sort_cnt_offset + 4 * 32 * 4
            self.sort_keybase_offset = self.sort_min_offset + 4 * 4
            self.sort_mypos_offset = self.sort_keybase_offset + 16 * 4
            assert (
                self.sort_mypos_offset + self.sched_max_rows * 4
                <= self.o_smem_alloc_bytes
            )
            assert self.sched_sort_ctas == 2 * 32 * len(self.correction_warp_ids)
        else:
            # Q is dead after the final QK train and sO is first touched after
            # the last PV/correction train, so one allocation holds both; the
            # final-merge stats alias its tail.
            self.qo_smem_alloc_bytes = max(
                cute.cosize(sQ_layout.outer) * self.q_dtype.width // 8,
                cute.cosize(sO_layout.outer) * self.o_dtype.width // 8,
            )
            assert self.qo_smem_alloc_bytes >= self.final_stats_bytes
            self.final_stats_offset_bytes = (
                self.qo_smem_alloc_bytes - self.final_stats_bytes
            )

        @cute.struct
        class SharedStorage:
            # TMA G2S load barriers: LOAD warp (producer) -> MMA warp (consumer)
            load_q_mbar_ptr: cute.struct.MemRange[
                Int64, self.q_stage * 2
            ]  # load_q_{producer,consumer}
            load_kv_mbar_ptr: cute.struct.MemRange[
                Int64, self.kv_stage * 2
            ]  # dequant warps (producer) -> MMA warp (consumer)
            if cutlass.const_expr(self.dequant_half_gate):
                # Per K/V stage: K64 chunks 0-1 converted (see dequant_loop).
                kv_half_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage]
            # Raw staging ring barriers: LOAD warp (TMA tx) -> dequant warps
            staging_mbar_ptr: cute.struct.MemRange[Int64, self.kv_staging_stages * 2]
            # Hosts two one-stage MMA-to-softmax ownership pipelines, with two
            # barriers per pipeline.
            mma_s_mbar_ptr: cute.struct.MemRange[Int64, self.qk_acc_stage * 2]
            # Softmax -> Correction signaling barriers (row_max/row_sum vec ready)
            s_corr_mbar_ptr: cute.struct.MemRange[
                Int64, self.s_corr_stage * 2
            ]  # s_corr_{producer,consumer}
            if cutlass.const_expr(self.page_warp_metadata):
                # Page warps -> load warp: post-bootstrap page-plan handoff.
                topk_prefetch_mbar_ptr: cute.struct.MemRange[
                    Int64, self.topk_prefetch_stages * 2
                ]
            sum_mbar_ptr: cute.struct.MemRange[Int64, 2]
            # second softmax group's stats pipe, the two max-relay
            # channels (WG0->WG1 same-trip, WG1->WG0 lag-1), the relayed
            # running-max exchange buffer [wg][row].  The final-merge stats
            # live outside this struct (aliasing the dead Q tail in a split
            # CTA, in a dedicated allocation in a persistent CTA).
            s_corr1_mbar_ptr: cute.struct.MemRange[Int64, self.s_corr_stage * 2]
            relay_mbar_ptr: cute.struct.MemRange[Int64, 2 * 2]
            sMaxRelay: cute.struct.MemRange[Float32, 2 * self.qhead_per_kvhead]
            # Per-group correction deltas, double-buffered by the matching
            # stats-pipeline handle index. Rows are contiguous so each warp
            # reads/writes one bank-linear 128-byte span.
            sCorrDelta: cute.struct.MemRange[
                Float32,
                2 * self.s_corr_stage * self.qhead_per_kvhead,
            ]
            # MMA -> Correction ownership barriers for O_partial tokens (online rescale/finalize)
            mma_corr_mbar_ptr: cute.struct.MemRange[
                Int64, self.mma_corr_stage * 2
            ]  # mma_corr_{producer,consumer}
            # Tmem holding buffer
            tmem_holding_buf: Int32
            if cutlass.const_expr(self.persistent):
                # Row-order table publication (correction warps -> roles).
                sched_mbar_ptr: cute.struct.MemRange[Int64, 1]
            if cutlass.const_expr(self.page_warp_metadata):
                # Reordered sparse plan of physical block ids. The load warp
                # issues the bootstrap steps from registers; the page warps
                # fill the remaining entries in one vector pass.
                sSparseKvMeta: cute.struct.Align[
                    cute.struct.MemRange[
                        Int32,
                        self.sparse_meta_stages * self.gather_blocks_per_tile,
                    ],
                    16,
                ]
            # Softmax WG -> MMA explicit P-ready. Each slot reserves full+empty
            # storage even though one-way mode intentionally leaves empty
            # unused, keeping the standard pipeline state machinery.
            p_ready_mbar_ptr: cute.struct.MemRange[
                Int64, 4 * self.pv_stream_ready_events
            ]
            # The split merge's barriers.
            if cutlass.const_expr(self.split_kv):
                # Destination-owned receive gates (phases A and B) of the
                # partials pushed by every active source CTA.
                split_ready_mbar_ptr: cute.struct.MemRange[
                    Int64, self.split_ready_mbars
                ]
            if cutlass.const_expr(self.split_kv):
                # Mailbox-free gate of an active source: every cluster rank
                # arrives once its mailbox may be written.
                split_done_mbar_ptr: cute.struct.MemRange[Int64, 1]
            if cutlass.const_expr(self.split_reduce == "band_panel"):
                # Spare barrier slot of the split-8 layout (the bulk push's
                # receipt acknowledgements).
                split_local_done_mbar_ptr: cute.struct.MemRange[Int64, 1]
            if cutlass.const_expr(self.bulk_push and self.split_reduce == "gate"):
                # Receipt acknowledgements of the split-4 band bulk push.
                push_done_mbar_ptr: cute.struct.MemRange[Int64, 1]

        self.shared_storage = SharedStorage

        grid = cute.round_up(grid, self.cluster_shape_mnk)
        # Submit the selected fixed-split variant to the caller's stream.
        self.kernel(
            tiled_mma_qk,
            tiled_mma_pv,
            tma_atom_Q,
            tma_tensor_Q,
            tma_atom_KP,
            tma_tensor_KP,
            ks,
            tma_atom_O,
            tma_tensor_O,
            # Page strides in 16-byte units: with caches below 64 GiB a block's
            # offset fits 32 bits, so its address stays one wide multiply-add.
            Int32(kv_page_stride // 16),
            Int32(scale_page_stride // 16),
            mTopkIndices,
            mTopkLength,
            mPageTable,
            mRowRequest,
            mRowLocalValid,
            mQ,
            o,
            scale_softmax_log2,
            self.cluster_layout_vmnk,
            sQ_layout,
            sK_layout,
            tP_layout_one_stage,
            sV_layout,
            sK_dequant_layout,
            sKP_tma_layout,
            sKS_tma_layout,
            sO_layout,
            tiled_mma_qk_ts,
            tQ_tmem_layout_one_stage,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(self.max_splits, 1, 1) if self.split_kv else None,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )

    @cute.jit
    def _build_kv16_remaining_meta_bulk(
        self,
        sSparseKvMeta: cute.Tensor,
        mTopkIndices: cute.Tensor,
        mPageTable: cute.Tensor,
        mRowRequest: cute.Tensor,
        topk_len: Int32,
        head_kv_coord: Int32,
        global_q: Int32,
        step_begin: Int32,
        n_block_steps: Int32,
        warp_offset: Int32,
        entries_per_lane: cutlass.Constexpr[int],
    ) -> None:
        """Map the local steps after the load-warp bootstrap steps."""
        lane_idx = cute.arch.lane_idx()
        rest_entries = (n_block_steps - Int32(self.load_bootstrap_steps)) * Int32(
            self.gather_blocks_per_tile
        )
        lane_entry = warp_offset * Int32(
            self.threads_per_warp * entries_per_lane
        ) + lane_idx * Int32(entries_per_lane)
        if lane_entry < rest_entries:
            batch_id = mRowRequest[global_q]
            target_base = (step_begin + Int32(self.load_bootstrap_steps)) * Int32(
                self.gather_blocks_per_tile
            ) + lane_entry
            rKvBlock = cute.make_rmem_tensor((entries_per_lane,), Int32)
            rLogicalBlock = cute.make_rmem_tensor((entries_per_lane,), Int32)
            source_base = cute.assume(
                target_base - Int32(self.gather_blocks_per_tile),
                divby=entries_per_lane,
            )
            gTopkRow = mTopkIndices[head_kv_coord, global_q, None]
            src_ptr = cute.make_ptr(
                Int32,
                gTopkRow.iterator.toint()
                + Int64(source_base) * Int64(Int32.width // 8),
                mem_space=gTopkRow.iterator.memspace,
                assumed_align=4 * entries_per_lane,
            )
            src_vec = cute.make_tensor(
                src_ptr, cute.make_layout((entries_per_lane,), stride=(1,))
            )
            vector_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                Int32,
                num_bits_per_copy=32 * entries_per_lane,
            )
            cute.copy(vector_atom, src_vec, rLogicalBlock)
            for entry_iter in cutlass.range_constexpr(entries_per_lane):
                logical_block = rLogicalBlock[entry_iter]
                physical_page = mPageTable[batch_id, logical_block >> Int32(3)]
                rKvBlock[entry_iter] = physical_page * Int32(8) + (
                    logical_block & Int32(7)
                )
            target_base_aligned = cute.assume(target_base, divby=entries_per_lane)
            dst_ptr = cute.make_ptr(
                Int32,
                sSparseKvMeta.iterator.toint()
                + Int64(target_base_aligned) * Int64(Int32.width // 8),
                mem_space=sSparseKvMeta.iterator.memspace,
                assumed_align=4 * entries_per_lane,
            )
            dst_vec = cute.make_tensor(
                dst_ptr, cute.make_layout((entries_per_lane,), stride=(1,))
            )
            cute.copy(vector_atom, rKvBlock, dst_vec)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()

    @cute.jit
    def _rank_chunk(
        self, key: Int32, key_bits: cutlass.Constexpr[int]
    ) -> Tuple[Int32, Int32]:
        """Ballot ranking of one 32-item chunk (one item per lane).

        Returns this lane's rank among the lower lanes holding its key and
        lane k's count of key-k items in the chunk; key_bits bit-plane
        ballots decide both.
        """
        lane_u = Uint32(cute.arch.lane_idx())
        lane_below = (Uint32(1) << lane_u) - Uint32(1)
        key_u = Uint32(key)
        same = Uint32(0xFFFFFFFF)
        mine = Uint32(0xFFFFFFFF)
        for b in cutlass.range_constexpr(key_bits):
            key_bit = (key_u >> Uint32(b)) & Uint32(1)
            plane = Uint32(cute.arch.vote_ballot_sync(key_bit != Uint32(0)))
            # A cleared bit selects the complement of the plane.
            same = same & (plane ^ (key_bit - Uint32(1)))
            lane_bit = (lane_u >> Uint32(b)) & Uint32(1)
            mine = mine & (plane ^ (lane_bit - Uint32(1)))
        return Int32(cute.arch.popc(same & lane_below)), Int32(cute.arch.popc(mine))

    @cute.jit
    def _key_prefix(
        self, sCnt: cute.Tensor, warp: Int32, n_keys: cutlass.Constexpr[int]
    ) -> Tuple[Int32, Int32]:
        """Stable counting-sort bases from the per-warp key counts sCnt.

        Lane k (< n_keys) returns (sorted position of this warp's first key-k
        item, items of keys below k over all warps).
        """
        lane = cute.arch.lane_idx()
        key_total = Int32(0)
        key_before = Int32(0)
        if lane < Int32(n_keys):
            for w in cutlass.range_constexpr(len(self.correction_warp_ids)):
                count = sCnt[Int32(w * 32) + lane]
                key_total = key_total + count
                if Int32(w) < warp:
                    key_before = key_before + count
        inclusive = key_total
        for sh in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync(
                inclusive, cutlass.max(lane - Int32(1 << sh), Int32(0))
            )
            if lane >= Int32(1 << sh):
                inclusive = inclusive + up
        below = inclusive - key_total
        return below + key_before, below

    @cute.jit
    def _key_at(self, pos: Int32, sKeyBase: cute.Tensor) -> Int32:
        """Key of sorted position pos (sKeyBase[k] = rows of keys below k)."""
        key = Int32(0)
        for k in cutlass.range_constexpr(1, 16):
            if sKeyBase[Int32(k)] <= pos:
                key = Int32(k)
        return key

    @cute.jit
    def _deal_rows(
        self,
        mTopkLength: cute.Tensor,
        mTopkIndices: cute.Tensor,
        mO_raw: cute.Tensor,
        sRowSched: cute.Tensor,
        sort_scratch: Tuple,
        sched_mbar_ptr,
    ):
        """Deal the rows past the grid's first wave; publish this CTA's.

        Run by the four correction warps after the PDL wait, while the
        CTA's first row (row block_x) is still loading.  Rows grid_x .. N-1
        are ordered by a stable counting sort on TopK step count, longest
        first (ties by row index), and dealt in rounds: the CTAs ranked by
        their load so far (fewest first, ties by CTA index; load above the
        round minimum saturates at 31) take the next rows in order.  A
        two-wave plan deals its remaining rows in one such round.  Longer
        plans first run up to two LPT rounds that charge a per-row cost on
        top of the TopK steps and deal only to CTAs below the round minimum
        plus the next row's cost; later rounds rank by steps and give one
        row to every CTA, as waves of grid_x.  Every CTA derives the same
        deal from the same lengths.  Remaining rows of a single step count,
        and plans past the deal capacity, keep the strided walk.  The table
        (rows 1 .. count-1, their lengths, the count) is published through
        sched_mbar_ptr.  A dealt plan of three or more waves leaves its empty
        (TopK length 0) rows past the first wave out of the deal: the CTA
        whose strided walk holds such a row writes its zero output instead.
        """
        sSteps, sCnt, sMin, sKeyBase, sMyPos = sort_scratch
        tidx, _, _ = cute.arch.thread_idx()
        t = tidx - Int32(self.correction_warp_ids[0] * self.threads_per_warp)
        warp = t >> Int32(5)
        lane = cute.arch.lane_idx()
        block_x, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        bx = Int32(block_x)
        n_grid = Int32(grid_x)
        n_rows = Int32(mTopkLength.shape[1])
        cap = self.sched_max_rows
        n_rest = n_rows - n_grid
        rest_waves = (n_rest + n_grid - Int32(1)) // n_grid
        count = Int32(1)
        strided = Int32(0)
        # 1 once every row's TopK length sits in the byte image.
        lens_in_smem = Int32(0)
        # Pass-one results the deal reuses (defined on every path).
        row_base = Int32(0)
        key_below = Int32(0)
        chunk_begin = Int32(0)
        chunk_end = Int32(0)
        # Rows the deal places (the non-empty remaining rows) and the
        # strided rows (bit k: row bx + (k + 1) grid_x) this CTA zero-fills.
        n_deal = n_rest
        empty_mask = Uint32(0)
        # Plans of three or more waves leave the empty rows out (a two-wave
        # deal already hands them to the CTAs whose first rows ran longest).
        skip_empty = Int32(1) if rest_waves >= Int32(2) else Int32(0)
        if n_rest > Int32(0):
            dealt = Int32(0)
            if n_rows <= Int32(self.sched_sort_rows):
                if n_grid <= Int32(self.sched_sort_ctas):
                    if rest_waves < Int32(cap):
                        dealt = Int32(1)
            if dealt == Int32(0):
                strided = Int32(1)
            else:
                # TopK length (0..128) of every row as one byte, eight
                # independent loads in flight per thread (one round trip up
                # to 1024 rows); step counts follow from the bytes, and the
                # table takes its lengths from them (no second global read).
                for base in cutlass.range(Int32(0), n_rows, Int32(1024), unroll=1):
                    rLen = cute.make_rmem_tensor((8,), Int32)
                    for u in cutlass.range_constexpr(8):
                        rLen[u] = Int32(0)
                        row_u = base + Int32(u * 128) + t
                        if row_u < n_rows:
                            rLen[u] = mTopkLength[Int32(0), row_u]
                    for u in cutlass.range_constexpr(8):
                        row_u = base + Int32(u * 128) + t
                        if row_u < n_rows:
                            sSteps[row_u] = Uint8(
                                cutlass.min(
                                    cutlass.max(rLen[u], Int32(0)),
                                    Int32(self.topk_capacity),
                                )
                            )
                lens_in_smem = Int32(1)
                self.epilog_barrier.arrive_and_wait()
                # Key histogram of the remaining rows; warp w ranks the
                # contiguous 32-row chunks [w * cpw, (w + 1) * cpw).  Key =
                # 16 - step count, 16 = past the plan.
                n_chunks = (n_rest + Int32(31)) >> Int32(5)
                cpw = (n_chunks + Int32(3)) >> Int32(2)
                chunk_begin = warp * cpw
                chunk_end = cutlass.min(chunk_begin + cpw, n_chunks)
                warp_count = Int32(0)
                for chunk in cutlass.range(chunk_begin, chunk_end, 1, unroll=1):
                    row_c = n_grid + (chunk << Int32(5)) + lane
                    key_c = Int32(16)
                    if row_c < n_rows:
                        len_c = Int32(sSteps[row_c]) & Int32(0xFF)
                        if len_c > Int32(0) or skip_empty == Int32(0):
                            key_c = Int32(16) - self._get_n_block_steps(len_c)
                    _, chunk_count = self._rank_chunk(key_c, 5)
                    warp_count = warp_count + chunk_count
                sCnt[warp * Int32(32) + lane] = warp_count
                self.epilog_barrier.arrive_and_wait()
                row_base, key_below = self._key_prefix(sCnt, warp, 16)
                # Key 16 counts the empty rows and the past-the-plan lanes.
                key16_slots = Int32(0)
                for w in cutlass.range_constexpr(len(self.correction_warp_ids)):
                    key16_slots = key16_slots + sCnt[Int32(w * 32 + 16)]
                n_deal = (n_chunks << Int32(5)) - key16_slots
                # Remaining rows of one step count: every deal of them is as
                # balanced as the strided walk, so keep that walk.
                key_rows = Int32(0)
                if lane < Int32(16):
                    for w in cutlass.range_constexpr(len(self.correction_warp_ids)):
                        key_rows = key_rows + sCnt[Int32(w * 32) + lane]
                used_keys = cute.arch.popc(
                    Uint32(cute.arch.vote_ballot_sync(key_rows > Int32(0)))
                )
                if used_keys == Int32(1):
                    strided = Int32(1)
            if strided == Int32(0):
                if warp == Int32(0):
                    if lane < Int32(16):
                        sKeyBase[lane] = key_below
                if rest_waves < Int32(2):
                    # One round: every CTA takes one row of the sorted order.
                    # Deal: thread (w, lane) tracks CTAs 64 w + lane and
                    # 64 w + 32 + lane; their first rows are rows c0 and c1.
                    cta0 = warp * Int32(64) + lane
                    cta1 = cta0 + Int32(32)
                    load0 = Int32(0x3FFFFFFF)
                    load1 = Int32(0x3FFFFFFF)
                    if cta0 < n_grid:
                        load0 = self._get_n_block_steps(
                            Int32(sSteps[cta0]) & Int32(0xFF)
                        )
                    if cta1 < n_grid:
                        load1 = self._get_n_block_steps(
                            Int32(sSteps[cta1]) & Int32(0xFF)
                        )
                    for wave in cutlass.range(Int32(0), rest_waves, 1, unroll=1):
                        wave_min = cutlass.min(load0, load1)
                        for sh in cutlass.range_constexpr(5):
                            wave_min = cutlass.min(
                                wave_min,
                                cute.arch.shuffle_sync_bfly(wave_min, offset=1 << sh),
                            )
                        if lane == Int32(0):
                            sMin[warp] = wave_min
                        self.epilog_barrier.arrive_and_wait()
                        wave_min = cutlass.min(
                            cutlass.min(sMin[Int32(0)], sMin[Int32(1)]),
                            cutlass.min(sMin[Int32(2)], sMin[Int32(3)]),
                        )
                        key0 = Int32(32)
                        key1 = Int32(32)
                        if cta0 < n_grid:
                            key0 = cutlass.min(load0 - wave_min, Int32(31))
                        if cta1 < n_grid:
                            key1 = cutlass.min(load1 - wave_min, Int32(31))
                        rank0, cnt0 = self._rank_chunk(key0, 6)
                        rank1, cnt1 = self._rank_chunk(key1, 6)
                        sCnt[warp * Int32(32) + lane] = cnt0 + cnt1
                        self.epilog_barrier.arrive_and_wait()
                        cta_base, _ = self._key_prefix(sCnt, warp, 32)
                        pos0 = (
                            cute.arch.shuffle_sync(
                                cta_base, cutlass.min(key0, Int32(31))
                            )
                            + rank0
                        )
                        cta_base = cta_base + cnt0
                        pos1 = (
                            cute.arch.shuffle_sync(
                                cta_base, cutlass.min(key1, Int32(31))
                            )
                            + rank1
                        )
                        slot0 = wave * n_grid + pos0
                        slot1 = wave * n_grid + pos1
                        if cta0 < n_grid:
                            if slot0 < n_rest:
                                load0 = (
                                    load0 + Int32(16) - self._key_at(slot0, sKeyBase)
                                )
                            if cta0 == bx:
                                sMyPos[wave] = slot0 if slot0 < n_rest else Int32(-1)
                        if cta1 < n_grid:
                            if slot1 < n_rest:
                                load1 = (
                                    load1 + Int32(16) - self._key_at(slot1, sKeyBase)
                                )
                            if cta1 == bx:
                                sMyPos[wave] = slot1 if slot1 < n_rest else Int32(-1)
                    self.epilog_barrier.arrive_and_wait()
                    # Positions of the remaining rows; this CTA's land in the
                    # table at wave + 1.
                    chunk_row_base = row_base
                    for chunk in cutlass.range(chunk_begin, chunk_end, 1, unroll=1):
                        row_c = n_grid + (chunk << Int32(5)) + lane
                        key_c = Int32(16)
                        if row_c < n_rows:
                            key_c = Int32(16) - self._get_n_block_steps(
                                Int32(sSteps[row_c]) & Int32(0xFF)
                            )
                        rank_c, chunk_count = self._rank_chunk(key_c, 5)
                        key_base = cute.arch.shuffle_sync(
                            chunk_row_base, cutlass.min(key_c, Int32(15))
                        )
                        if key_c < Int32(16):
                            pos_c = key_base + rank_c
                            wave_c = pos_c // n_grid
                            if sMyPos[wave_c] == pos_c:
                                sRowSched[wave_c + Int32(1)] = row_c
                                sRowSched[Int32(cap) + wave_c + Int32(1)] = Int32(
                                    sSteps[row_c]
                                ) & Int32(0xFF)
                                if wave_c == Int32(0):
                                    # Warm the CTA's second TopK row in L2 while the first
                                    # one runs (a Q bulk prefetch would queue ahead of KV).
                                    topk_row_pf = mTopkIndices.iterator.toint() + Int64(
                                        row_c
                                    ) * Int64(4 * self.topk_capacity)
                                    for pf_line in cutlass.range_constexpr(
                                        (4 * self.topk_capacity) // 128
                                    ):
                                        _prefetch_gmem_l2(
                                            topk_row_pf + Int64(pf_line * 128)
                                        )
                        chunk_row_base = chunk_row_base + chunk_count
                    count = rest_waves
                    if sMyPos[rest_waves - Int32(1)] >= Int32(0):
                        count = rest_waves + Int32(1)
                else:
                    # Deal: thread (w, lane) tracks CTAs 64 w + lane and
                    # 64 w + 32 + lane; their first rows are rows c0 and c1.
                    # Each round deals the next rows of the sorted order to the
                    # CTAs ranked by load (fewest first, ties by CTA index).
                    # During the first LPT rounds the load also charges the
                    # per-row cost and only CTAs below (round minimum + the next
                    # row's cost) take one, as row-by-row longest-processing-time
                    # dealing would, so a CTA whose first rows ran long sits a
                    # round out.  Later rounds rank by TopK steps alone and give
                    # every CTA a row, which bounds the table at lpt_rounds +
                    # rest_waves + 1 rows per CTA.
                    row_cost = Int32(self.sched_row_cost_steps)
                    lpt_rounds = cutlass.min(
                        Int32(self.sched_lpt_rounds), Int32(cap - 2) - rest_waves
                    )
                    cta0 = warp * Int32(64) + lane
                    cta1 = cta0 + Int32(32)
                    load0 = Int32(0x3FFFFFFF)
                    load1 = Int32(0x3FFFFFFF)
                    if cta0 < n_grid:
                        load0 = self._get_n_block_steps(
                            Int32(sSteps[cta0]) & Int32(0xFF)
                        )
                    if cta1 < n_grid:
                        load1 = self._get_n_block_steps(
                            Int32(sSteps[cta1]) & Int32(0xFF)
                        )
                    rows0 = Int32(1)
                    rows1 = Int32(1)
                    consumed = Int32(0)
                    deal_round = Int32(0)
                    mine = Int32(0)
                    # Sorted-position bounds of LPT rounds 0 and 1: later rounds
                    # are grid_x wide, so a position's round follows directly.
                    lpt_end0 = Int32(0)
                    lpt_end = Int32(0)
                    lpt_done = Int32(0)
                    while consumed < n_deal:
                        lpt_round = deal_round < lpt_rounds
                        cost0 = load0
                        cost1 = load1
                        if lpt_round:
                            cost0 = load0 + row_cost * rows0
                            cost1 = load1 + row_cost * rows1
                        wave_min = cutlass.min(cost0, cost1)
                        for sh in cutlass.range_constexpr(5):
                            wave_min = cutlass.min(
                                wave_min,
                                cute.arch.shuffle_sync_bfly(wave_min, offset=1 << sh),
                            )
                        if lane == Int32(0):
                            sMin[warp] = wave_min
                        self.epilog_barrier.arrive_and_wait()
                        wave_min = cutlass.min(
                            cutlass.min(sMin[Int32(0)], sMin[Int32(1)]),
                            cutlass.min(sMin[Int32(2)], sMin[Int32(3)]),
                        )
                        key0 = Int32(32)
                        key1 = Int32(32)
                        if cta0 < n_grid:
                            key0 = cutlass.min(cost0 - wave_min, Int32(31))
                        if cta1 < n_grid:
                            key1 = cutlass.min(cost1 - wave_min, Int32(31))
                        rank0, cnt0 = self._rank_chunk(key0, 6)
                        rank1, cnt1 = self._rank_chunk(key1, 6)
                        sCnt[warp * Int32(32) + lane] = cnt0 + cnt1
                        self.epilog_barrier.arrive_and_wait()
                        cta_base, ctas_below = self._key_prefix(sCnt, warp, 32)
                        pos0 = (
                            cute.arch.shuffle_sync(
                                cta_base, cutlass.min(key0, Int32(31))
                            )
                            + rank0
                        )
                        cta_base = cta_base + cnt0
                        pos1 = (
                            cute.arch.shuffle_sync(
                                cta_base, cutlass.min(key1, Int32(31))
                            )
                            + rank1
                        )
                        # Round width: the CTAs whose key (load above the round
                        # minimum) is below the next row's cost, at least the
                        # least-loaded CTA; every CTA once the LPT rounds end.
                        take = n_grid
                        if lpt_round:
                            next_cost = (
                                Int32(16) - self._key_at(consumed, sKeyBase) + row_cost
                            )
                            take = cute.arch.shuffle_sync(ctas_below, next_cost)
                        take = cutlass.min(take, n_deal - consumed)
                        slot0 = consumed + pos0
                        slot1 = consumed + pos1
                        # sMyPos[round] = (slot << 5) | table index - 1 of this
                        # CTA's row in the round, -1 when it sits the round out.
                        if cta0 < n_grid:
                            if pos0 < take:
                                load0 = (
                                    load0 + Int32(16) - self._key_at(slot0, sKeyBase)
                                )
                                rows0 = rows0 + Int32(1)
                            if cta0 == bx:
                                if pos0 < take:
                                    sMyPos[deal_round] = (slot0 << Int32(5)) | mine
                                    mine = mine + Int32(1)
                                else:
                                    sMyPos[deal_round] = Int32(-1)
                        if cta1 < n_grid:
                            if pos1 < take:
                                load1 = (
                                    load1 + Int32(16) - self._key_at(slot1, sKeyBase)
                                )
                                rows1 = rows1 + Int32(1)
                            if cta1 == bx:
                                if pos1 < take:
                                    sMyPos[deal_round] = (slot1 << Int32(5)) | mine
                                    mine = mine + Int32(1)
                                else:
                                    sMyPos[deal_round] = Int32(-1)
                        consumed = consumed + take
                        if lpt_round:
                            if deal_round == Int32(0):
                                lpt_end0 = consumed
                            lpt_end = consumed
                            lpt_done = lpt_done + Int32(1)
                        deal_round = deal_round + Int32(1)
                    # The dealt row count rides in the last word (round indices
                    # stay below cap - 1, so it never collides with a round).
                    if cta0 == bx or cta1 == bx:
                        sMyPos[Int32(cap - 1)] = mine
                    self.epilog_barrier.arrive_and_wait()
                    # Positions of the remaining rows; this CTA's row of a round
                    # lands in the table at its dealt index + 1.
                    n_mine = sMyPos[Int32(cap - 1)]
                    chunk_row_base = row_base
                    for chunk in cutlass.range(chunk_begin, chunk_end, 1, unroll=1):
                        row_c = n_grid + (chunk << Int32(5)) + lane
                        key_c = Int32(16)
                        if row_c < n_rows:
                            len_c = Int32(sSteps[row_c]) & Int32(0xFF)
                            if len_c > Int32(0) or skip_empty == Int32(0):
                                key_c = Int32(16) - self._get_n_block_steps(len_c)
                        rank_c, chunk_count = self._rank_chunk(key_c, 5)
                        key_base = cute.arch.shuffle_sync(
                            chunk_row_base, cutlass.min(key_c, Int32(15))
                        )
                        if key_c < Int32(16):
                            pos_c = key_base + rank_c
                            round_c = Int32(0)
                            if pos_c >= lpt_end0:
                                round_c = Int32(1)
                            if pos_c >= lpt_end:
                                round_c = lpt_done + (pos_c - lpt_end) // n_grid
                            my_c = sMyPos[round_c]
                            wave_c = Int32(-1)
                            if my_c >= Int32(0):
                                if (my_c >> Int32(5)) == pos_c:
                                    wave_c = my_c & Int32(31)
                            if wave_c >= Int32(0):
                                sRowSched[wave_c + Int32(1)] = row_c
                                sRowSched[Int32(cap) + wave_c + Int32(1)] = Int32(
                                    sSteps[row_c]
                                ) & Int32(0xFF)
                                if wave_c == Int32(0):
                                    # Warm the CTA's second TopK row in L2 while the first
                                    # one runs (a Q bulk prefetch would queue ahead of KV).
                                    topk_row_pf = mTopkIndices.iterator.toint() + Int64(
                                        row_c
                                    ) * Int64(4 * self.topk_capacity)
                                    for pf_line in cutlass.range_constexpr(
                                        (4 * self.topk_capacity) // 128
                                    ):
                                        _prefetch_gmem_l2(
                                            topk_row_pf + Int64(pf_line * 128)
                                        )
                        chunk_row_base = chunk_row_base + chunk_count
                    count = n_mine + Int32(1)
                    # Empty rows of this CTA's strided walk (at most cap of them:
                    # the deal runs only below cap waves).
                    if skip_empty != Int32(0):
                        empty_row = bx + (lane + Int32(1)) * n_grid
                        is_empty = Int32(0)
                        if empty_row < n_rows:
                            if (Int32(sSteps[empty_row]) & Int32(0xFF)) == Int32(0):
                                is_empty = Int32(1)
                        empty_mask = Uint32(
                            cute.arch.vote_ballot_sync(is_empty != Int32(0))
                        )
            else:
                # Strided walk {block_x, block_x + grid_x, ...}; rows past
                # the table follow from the grid (_sched_row).
                count = (n_rows - bx + n_grid - Int32(1)) // n_grid
                fill_k = t + Int32(1)
                if fill_k < cutlass.min(count, Int32(cap)):
                    fill_row = bx + fill_k * n_grid
                    sRowSched[fill_k] = fill_row
                    if lens_in_smem != Int32(0):
                        sRowSched[Int32(cap) + fill_k] = Int32(
                            sSteps[fill_row]
                        ) & Int32(0xFF)
                    else:
                        sRowSched[Int32(cap) + fill_k] = mTopkLength[Int32(0), fill_row]
        if t == Int32(0):
            sRowSched[Int32(self.sched_count_word)] = count
        # Order the scratch accesses before the epilogue's async-proxy reads
        # of the O slabs, and every table write before the publication.
        cute.arch.fence_view_async_shared()
        self.epilog_barrier.arrive_and_wait()
        cute.arch.mbarrier_arrive(sched_mbar_ptr)
        # Zero outputs of the empty rows left out of the deal: 128 heads x
        # 192 BF16 channels per row, 16 B per thread and pass.
        row_bytes = self.qhead_per_kvhead * self.head_dim_v * 2
        while empty_mask != Uint32(0):
            k_empty = Int32(
                cute.arch.popc((empty_mask & (Uint32(0) - empty_mask)) - Uint32(1))
            )
            empty_mask = empty_mask & (empty_mask - Uint32(1))
            zero_row = bx + (k_empty + Int32(1)) * n_grid
            row_addr = mO_raw.iterator.toint() + Int64(zero_row) * Int64(row_bytes)
            for zp in cutlass.range_constexpr(row_bytes // (16 * 128)):
                _st_global_zero_v4(
                    row_addr + Int64(zp * 16 * 128) + Int64(t) * Int64(16)
                )

    @cute.jit
    def _sched_rows_after(
        self, row_k: Int32, n_rows: Int32, sched_args: Tuple
    ) -> Int32:
        """Row count of a persistent CTA once its first row is done."""
        sRowSched, _, sched_mbar_ptr = sched_args
        rows = n_rows
        if row_k == Int32(1):
            cute.arch.mbarrier_wait(sched_mbar_ptr, Int32(0))
            rows = sRowSched[Int32(self.sched_count_word)]
        return rows

    @cute.jit
    def _sched_row_id(self, row_k: Int32, sched_args: Tuple) -> Int32:
        """Query row of a persistent CTA's row row_k (row 0: block_x)."""
        sRowSched, _, _ = sched_args
        row = Int32(0)
        if row_k > Int32(0) and row_k < Int32(self.sched_max_rows):
            row = sRowSched[row_k]
        else:
            block_x, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            row = Int32(block_x) + row_k * Int32(grid_x)
        return row

    @cute.jit
    def _sched_row(self, row_k: Int32, sched_args: Tuple) -> Tuple[Int32, Int32]:
        """(query row, TopK length) of a persistent CTA's row row_k."""
        sRowSched, mTopkLength, _ = sched_args
        row = Int32(0)
        topk_len = Int32(0)
        if row_k > Int32(0) and row_k < Int32(self.sched_max_rows):
            row = sRowSched[row_k]
            topk_len = sRowSched[Int32(self.sched_max_rows) + row_k]
        else:
            block_x, _, _ = cute.arch.block_idx()
            grid_x, _, _ = cute.arch.grid_dim()
            row = Int32(block_x) + row_k * Int32(grid_x)
            topk_len = mTopkLength[Int32(0), row]
        return row, topk_len

    def _raw_block_units(
        self, page_units: Int32, kv_block: Int32, block_bytes: int
    ) -> Int32:
        """Offset of physical 16-token block ``page * 8 + b`` in 16-byte units.

        ``page_units`` is the cache's page stride in 16-byte units; the offset
        fits 32 bits for caches below 64 GiB.
        """
        if not self.strided_pages:
            return kv_block * Int32(block_bytes // 16)
        return (kv_block >> Int32(3)) * page_units + (kv_block & Int32(7)) * Int32(
            block_bytes // 16
        )

    def _raw_block_ptr(self, mRaw: cute.Tensor, units: Int32) -> cute.Pointer:
        """Address of a raw cache block given its offset in 16-byte units."""
        return mRaw.iterator + Int64(Uint32(units)) * Int64(16)

    @cute.jit
    def _step0_scale_bytes(
        self, entry: Int32, topk_len: Int32, local_valid: Int32
    ) -> Int32:
        """Scale bytes a step-zero block stages from the cache.

        Dead TopK entries stage none and the local block only its live
        tokens, so cache bytes past a request's KV length (stale, possibly
        NaN) never reach shared memory (see ``_issue_step0_scales``).
        """
        scale_bytes = Int32(self.tma_sparse_block_size * self.scale_groups_per_token)
        if entry >= topk_len:
            scale_bytes = Int32(0)
        if entry == topk_len - Int32(1):
            scale_bytes = local_valid * Int32(self.scale_groups_per_token)
        return scale_bytes

    @cute.jit
    def _issue_step0_scales(
        self, gmem_ptr, smem_ptr, staging_barrier, scale_bytes: Int32, filler_ptr
    ) -> None:
        """Copy a step-zero block's live scales and fill the rest of its slot.

        The masked rest takes finite E4M3 bytes from ``filler_ptr`` (the
        row's own Q row: L2-resident, finite by contract), so neither stale
        cache bytes nor uninitialized shared memory feed P x V; the stage's
        byte count is unchanged.
        """
        block_bytes = self.tma_sparse_block_size * self.scale_groups_per_token
        if scale_bytes > Int32(0):
            cpasync_bulk_g2s(
                gmem_ptr,
                smem_ptr,
                staging_barrier,
                scale_bytes,
                cache_hint=self.scale_kv_cache_hint,
            )
        if scale_bytes < Int32(block_bytes):
            cpasync_bulk_g2s(
                filler_ptr,
                smem_ptr + scale_bytes,
                staging_barrier,
                Int32(block_bytes) - scale_bytes,
            )

    @cute.jit
    def _get_n_block_steps(self, topk_len: Int32) -> Int32:
        loop_steps = (topk_len + Int32(7)) >> Int32(3)
        return cutlass.max(loop_steps, Int32(1))

    @cute.jit
    def _get_step_partition(
        self,
        topk_len: Int32,
        split_idx: Int32,
        num_splits: cutlass.Constexpr,
    ) -> Tuple[Int32, Int32, Int32]:
        total_steps = self._get_n_block_steps(topk_len)
        active_splits = Int32(1)
        step_begin = Int32(0)
        step_count = total_steps
        if cutlass.const_expr(num_splits == 2):
            active_splits = cutlass.min(total_steps, Int32(2))
            steps_per_split = total_steps >> Int32(1)
            remainder = total_steps & Int32(1)
            extra_before = split_idx if split_idx < remainder else remainder
            step_begin = split_idx * steps_per_split + extra_before
            step_count = steps_per_split + (
                Int32(1) if split_idx < remainder else Int32(0)
            )
        elif cutlass.const_expr(num_splits == 4):
            active_splits = cutlass.min(total_steps, Int32(4))
            steps_per_split = total_steps >> Int32(2)
            remainder = total_steps & Int32(3)
            extra_before = split_idx if split_idx < remainder else remainder
            step_begin = split_idx * steps_per_split + extra_before
            step_count = steps_per_split + (
                Int32(1) if split_idx < remainder else Int32(0)
            )
        elif cutlass.const_expr(num_splits == 8):
            active_splits = cutlass.min(total_steps, Int32(8))
            remainder = cutlass.max(total_steps - Int32(8), Int32(0))
            extra_before = split_idx if split_idx < remainder else remainder
            step_begin = split_idx + extra_before
            step_count = Int32(1) + (Int32(1) if split_idx < remainder else Int32(0))
        return step_begin, step_count, active_splits

    @cute.jit
    def _local_score_mask(self, topk_len: Int32, local_valid: Int32, split_idx: Int32):
        # Reconstruct immutable step-zero mask in the consuming thread;
        # avoid relying on transitive asynchronous MMA completion to publish
        # unrelated shared-memory metadata from the load warp.
        masks = cute.make_rmem_tensor((self.sparse_mask_chunks,), Uint32)
        # The reordered final step is a contiguous valid token prefix:
        # full historical blocks followed by the partial local block.
        step_blocks = (topk_len - Int32(1)) & Int32(7)
        valid_tokens = step_blocks * Int32(self.sparse_block_size) + local_valid
        if topk_len <= Int32(0):
            valid_tokens = Int32(0)
        for chunk in cutlass.range_constexpr(self.sparse_mask_chunks):
            word = Uint32(0xFFFFFFFF)
            if split_idx == Int32(0):
                live = cutlass.min(
                    cutlass.max(valid_tokens - Int32(chunk * 32), Int32(0)), Int32(32)
                )
                # The 64-bit shift is well-defined at both 0 and 32 live bits.
                word = Uint32(Int64(0xFFFFFFFF) >> Int64(Int32(32) - live))
            masks[chunk] = word
        return masks

    @cute.jit
    def _sparse_score_bitmask(
        self,
        sSparseMaskMeta: cute.Tensor,
        chunk: int,
    ) -> Uint32:
        return sSparseMaskMeta[Int32(chunk)]

    @cute.jit
    def _load_sparse_stage(
        self,
        mKP_raw: cute.Tensor,
        mKS_raw: cute.Tensor,
        kv_page_units: Int32,
        scale_page_units: Int32,
        sKP_tma: cute.Tensor,
        sKS_tma: cute.Tensor,
        sSparseKvMeta: cute.Tensor,
        step: Int32,
        stage_index: Int32,
        tma_bar_ptr,
    ) -> None:
        # Lanes 0..7 read the step's eight physical block ids once; each id
        # is then broadcast warp-uniformly and one elected lane issues the
        # block's packed and scale copies from uniform operands, so the
        # sixteen copies need no per-lane R2UR/elect waterfall.
        lane_idx = cute.arch.lane_idx()
        packed_block_bytes = self.tma_sparse_block_size * self.packed_bytes_per_token
        scale_block_bytes = self.tma_sparse_block_size * self.scale_groups_per_token
        lane_kv_block = Int32(0)
        if lane_idx < Int32(self.tma_blocks_per_tile):
            lane_kv_block = sSparseKvMeta[step, lane_idx]
        for block_b in cutlass.range_constexpr(self.tma_blocks_per_tile):
            kv_block = cute.arch.make_warp_uniform(
                cute.arch.shuffle_sync(lane_kv_block, offset=block_b)
            )
            packed_ptr = self._raw_block_ptr(
                mKP_raw,
                self._raw_block_units(kv_page_units, kv_block, packed_block_bytes),
            )
            scale_ptr = self._raw_block_ptr(
                mKS_raw,
                self._raw_block_units(scale_page_units, kv_block, scale_block_bytes),
            )
            with cute.arch.elect_one():
                cpasync_bulk_g2s(
                    packed_ptr,
                    sKP_tma[None, None, (stage_index, block_b)].iterator,
                    tma_bar_ptr,
                    packed_block_bytes,
                    cache_hint=self.raw_kv_cache_hint,
                )
                cpasync_bulk_g2s(
                    scale_ptr,
                    sKS_tma[None, None, (stage_index, block_b)].iterator,
                    tma_bar_ptr,
                    scale_block_bytes,
                    cache_hint=self.scale_kv_cache_hint,
                )

    #  GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_Q: cute.CopyAtom,
        mQ_qdl: cute.Tensor,
        tma_atom_KP: Optional[cute.CopyAtom],
        mKP: cute.Tensor,
        mKS_raw: cute.Tensor,
        tma_atom_O: cute.CopyAtom,
        mO_tma_qdl: cute.Tensor,
        kv_page_units: Int32,
        scale_page_units: Int32,
        mTopkIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mPageTable: cute.Tensor,
        mRowRequest: cute.Tensor,
        mRowLocalValid: cute.Tensor,
        mQ_raw: cute.Tensor,
        mO_qdl: cute.Tensor,
        scale_softmax_log2: Float32,
        cluster_layout_vmnk: cute.Layout,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        tP_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sK_dequant_layout: cute.ComposedLayout,
        sKP_tma_layout: cute.ComposedLayout,
        sKS_tma_layout: cute.Layout,
        sO_layout: cute.ComposedLayout,
        tiled_mma_qk_ts: cute.TiledMma,
        tQ_tmem_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        block_x, _, _ = cute.arch.block_idx()
        global_q_for_cta, split_for_cta = decode_split_tile(block_x, self.max_splits)
        head_group_for_cta = Int32(0)
        if cutlass.const_expr(self.head_groups > 1):
            # Cluster c = block_x // splits serves row c // head_groups and
            # head band c % head_groups.
            split_bits: cutlass.Constexpr[int] = self.max_splits.bit_length() - 1
            group_bits: cutlass.Constexpr[int] = self.head_groups.bit_length() - 1
            head_group_for_cta = (Int32(block_x) >> Int32(split_bits)) & Int32(
                self.head_groups - 1
            )
            global_q_for_cta = Int32(block_x) >> Int32(split_bits + group_bits)

        #
        # Prefetch tma desc
        #
        # Everything up to griddepcontrol_wait below touches only launch-static
        # state (kernel parameters, TMA descriptors, the plan-owned page table
        # and row metadata) and this CTA's own shared memory, so it overlaps
        # the TopK producer.
        if warp_idx == self.load_warp_id:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_Q)
            if cutlass.const_expr(not self.raw_kv_bulk_load):
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_KP)
            if cutlass.const_expr(self.lone_rank_store or not self.split_kv):
                # Split-8 CTAs store O directly when their row has one active
                # rank.
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_O)

        # Warm the request's plan-owned page-table row before the wait.
        if warp_idx == self.page_warp_id:
            lane_pf = cute.arch.lane_idx()
            batch_pf = mRowRequest[global_q_for_cta]
            max_pages_pf = cute.size(mPageTable, mode=[1])
            pt_row_base = mPageTable.iterator.toint() + Int64(batch_pf) * Int64(
                max_pages_pf
            ) * Int64(4)
            pt_bytes = Int32(max_pages_pf) * Int32(4)
            if cutlass.const_expr(self.page_warp_metadata):
                for pf_iter in cutlass.range_constexpr(2):
                    pf_line = (
                        lane_pf + Int32(pf_iter * self.threads_per_warp)
                    ) * Int32(128)
                    if pf_line + Int32(127) < pt_bytes:
                        _prefetch_gmem_l2(pt_row_base + Int64(pf_line))
            else:
                pf_line = (lane_pf * Int32(self.max_splits) + split_for_cta) * Int32(
                    128
                )
                if pf_line + Int32(127) < pt_bytes:
                    _prefetch_gmem_l2(pt_row_base + Int64(pf_line))
            # Also stage the row's first 16 KiB in this SM's L1 so the
            # post-wait TopK -> physical-block translation is an L1 hit.
            for l1_iter in cutlass.range_constexpr(4):
                l1_off = (lane_pf + Int32(l1_iter * self.threads_per_warp)) * Int32(128)
                if l1_off < pt_bytes:
                    _prefetch_gmem_l1(pt_row_base + Int64(l1_off))
            if cutlass.const_expr(self.persistent):
                # Rows past the first come from anywhere in the plan: warm
                # the whole plan-owned page table in L2, each CTA a strided
                # share of its 128 B lines.
                grid_pf, _, _ = cute.arch.grid_dim()
                if Int32(cute.size(mTopkLength, mode=[1])) > Int32(grid_pf):
                    pt_lines = (
                        Int32(cute.size(mPageTable, mode=[0]))
                        * Int32(cute.size(mPageTable, mode=[1]))
                        * Int32(4)
                        + Int32(127)
                    ) >> Int32(7)
                    for pf_iter in cutlass.range_constexpr(2):
                        pf_line_all = block_x + (
                            lane_pf + Int32(pf_iter * self.threads_per_warp)
                        ) * Int32(grid_pf)
                        if pf_line_all < pt_lines:
                            _prefetch_gmem_l2(
                                mPageTable.iterator.toint()
                                + Int64(pf_line_all) * Int64(128)
                            )

        mma_tile_coord_v = Int32(0)
        cta_rank_in_cluster = Int32(0)
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )

        # Alloc
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        # Full barrier of the single Q stage (the early split-2/8 Q issue).
        load_q_full_mbar_ptr = storage.load_q_mbar_ptr.data_ptr()
        push_done_mbar_ptr = None
        if cutlass.const_expr(self.split_reduce == "band_panel"):
            split_ready_mbar_ptr = storage.split_ready_mbar_ptr.data_ptr()
            split_done_mbar_ptr = storage.split_done_mbar_ptr.data_ptr()
            if cutlass.const_expr(self.bulk_mailbox):
                # The split-8 layout's spare slot: owners' receipt
                # acknowledgements of this source's bulk copies.
                push_done_mbar_ptr = storage.split_local_done_mbar_ptr.data_ptr()

        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(1),
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        # Raw-copy producers -> dequant warps: packed+scale staging ring.  The
        # empty barrier counts every dequant thread, so each reader releases
        # its own completed accesses before the raw slot can be overwritten.
        staging_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.kv_staging_stages,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp
                * (len(self.dequant_warp_ids) + len(self.dequant_assist_warp_ids))
            ),
            tx_count=self.staging_tx_bytes,
            barrier_storage=storage.staging_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        staging_pipeline = replace(staging_pipeline, is_signaling_thread=True)
        _, staging_consumer = staging_pipeline.make_participants()
        # Dequant warps -> MMA warp: the E4M3 K/V stage ring.  The XOR
        # and contiguous schedules publish from every dequant thread after
        # its async-proxy fence. The MMA-side release stays the tcgen05.commit of
        # the Q8KV8 kernel.
        load_k_producer_arrivals = self.threads_per_warp * (
            len(self.dequant_warp_ids) + len(self.dequant_assist_warp_ids)
        )
        load_k_producer, load_k_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=self.kv_stage,
            producer_group=make_thread_cooperative_group(load_k_producer_arrivals),
            consumer_group=make_thread_cooperative_group(1),
            barrier_storage=storage.load_kv_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        if cutlass.const_expr(len(self.dequant_assist_warp_ids) > 0):
            # The assisting correction warps run in their own role branch and
            # must not mutate the dequant branch's participant state.
            staging_consumer_assist = staging_consumer.clone()
            load_k_producer_assist = load_k_producer.clone()
        # S stage s is statically owned by softmax group s. Each pipe is
        # a plain two-party 1-stage ring (MMA producer, one 128-thread
        # warpgroup consumer) — sequential parity on both sides, no shared-
        # buffer phase coupling. "S released" doubles as the
        # implicit P-written signal (release happens after the P store),
        # which orders PV(i) against QK(i+2) on the same stage.
        mma_s0_producer, mma_s0_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(1),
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
            producer_group=make_thread_cooperative_group(1),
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
        if cutlass.const_expr(self.page_warp_metadata):
            topk_prefetch_producer, topk_prefetch_consumer = (
                pipeline.PipelineAsync.create(
                    num_stages=self.topk_prefetch_stages,
                    producer_group=make_thread_cooperative_group(
                        self.threads_per_warp * self.page_bulk_warps
                    ),
                    # Both load warps release their own metadata reads before
                    # the page warps may replace this row's plan.
                    consumer_group=make_thread_cooperative_group(
                        2 * self.threads_per_warp
                    ),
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
        # Both softmax groups run one body and arrive on the shared
        # 256-thread producer barrier through this participant.
        sum0_producer = sum_producer.clone()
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
            producer_group=make_thread_cooperative_group(1),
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
        p_ready0_producer, p_ready0_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=p_ready_stages,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(1),
            barrier_storage=storage.p_ready_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        p_ready1_producer, p_ready1_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=p_ready_stages,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(1),
            barrier_storage=(storage.p_ready_mbar_ptr.data_ptr() + 2 * p_ready_stages),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        # Slot distance from softmax group 0's stats ring to group 1's
        # (the shared softmax bodies index it by group).
        s_corr_slots = Int32(
            (
                storage.s_corr1_mbar_ptr.data_ptr().toint()
                - storage.s_corr_mbar_ptr.data_ptr().toint()
            )
            >> 3
        )
        # Tensor memory dealloc barrier init
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=False,
        )
        if cutlass.const_expr(self.split_reduce == "gate"):
            split_ready_mbar_ptr = storage.split_ready_mbar_ptr.data_ptr()
            split_done_mbar_ptr = storage.split_done_mbar_ptr.data_ptr()
            if cutlass.const_expr(self.bulk_push):
                push_done_mbar_ptr = storage.push_done_mbar_ptr.data_ptr()
        if cutlass.const_expr(self.push_merge):
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    # Mailbox receive gate: one local arrive.expect_tx once the
                    # TopK length is known plus one arrival per correction thread
                    # holding this rank's own rows (stored locally); the remote
                    # active sources' st.async bytes complete the phase.
                    cute.arch.mbarrier_init(
                        split_ready_mbar_ptr,
                        Int32(1 + self.push_own_warps * self.threads_per_warp),
                    )
                    cute.arch.mbarrier_init(
                        split_ready_mbar_ptr + 1,
                        Int32(1 + self.push_own_warps * self.threads_per_warp),
                    )
                    # Readiness gate of an active source: every rank of the
                    # cluster reports once that its mailbox may be written.
                    cute.arch.mbarrier_init(split_done_mbar_ptr, Int32(self.max_splits))
                    if cutlass.const_expr(self.bulk_mailbox):
                        # Every other rank acknowledges once it holds all of
                        # this source's bytes.
                        cute.arch.mbarrier_init(
                            push_done_mbar_ptr, Int32(self.max_splits - 1)
                        )
        kv_half_mbar_ptr = None
        if cutlass.const_expr(self.dequant_half_gate):
            kv_half_mbar_ptr = storage.kv_half_mbar_ptr.data_ptr()
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    for half_stage in cutlass.range_constexpr(self.kv_stage):
                        cute.arch.mbarrier_init(
                            kv_half_mbar_ptr + half_stage,
                            Int32(self.dequant_half_gate_warps),
                        )
        if cutlass.const_expr(self.persistent):
            # Every dealing correction thread publishes its own table writes.
            sched_mbar_ptr = storage.sched_mbar_ptr.data_ptr()
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(
                        sched_mbar_ptr,
                        Int32(self.threads_per_warp * len(self.correction_warp_ids)),
                    )
        # Publish pipeline barrier initialization before participating warps proceed.
        # Split CTAs arrive on their peers' mbarriers, so the handshake spans the
        # whole split cluster; the persistent kernel has no peers.
        init_cluster_layout = (
            cute.make_layout((self.max_splits, 1))
            if self.split_kv
            else cluster_layout_vmnk
        )
        pipeline.pipeline_init_arrive(
            cluster_shape_mn=init_cluster_layout, is_relaxed=True
        )

        if cutlass.const_expr(self.persistent):
            sQ_storage = smem.allocate(self.q_smem_alloc_bytes, byte_alignment=128)
            sO_storage = smem.allocate(self.o_smem_alloc_bytes, byte_alignment=128)
            sFinalStats_storage = smem.allocate(
                self.final_stats_bytes, byte_alignment=16
            )
        else:
            # Q is dead after the final QK train; sO is first touched only
            # after the last PV/correction train.  Reinterpret one raw
            # allocation with each operand's independent swizzle across those
            # disjoint lifetimes.
            sQO_storage = smem.allocate(self.qo_smem_alloc_bytes, byte_alignment=128)
            sQ_storage = sQO_storage
            sO_storage = sQO_storage
        sQ = cute.make_tensor(
            cute.recast_ptr(sQ_storage, sQ_layout.inner, dtype=self.q_dtype),
            sQ_layout.outer,
        )
        sK_storage = smem.allocate(self.kv_smem_alloc_bytes, byte_alignment=128)
        sV_storage = sK_storage
        sK = cute.make_tensor(
            cute.recast_ptr(sK_storage, sK_layout.inner, dtype=self.k_dtype),
            sK_layout.outer,
        )
        if cutlass.const_expr(self.split_kv):
            # After the final PV train, the unified K/V staging allocation is
            # dead. The split path reuses its prefix as an FP32
            # partial-numerator plus per-head (max, sum) mailbox. Every CTA
            # has the identical SMEM offset, allowing peers in the token
            # cluster to map these tensors directly through DSMEM without
            # global scratch.  The four-word row skew avoids the
            # power-of-two-pitch bank aliasing of the native 192-column
            # numerator while preserving its logical shape.
            sPartialBase = cute.recast_ptr(sK_storage, dtype=Float32)
            sPartialO = cute.make_tensor(
                sPartialBase,
                cute.make_layout(
                    (self.qhead_per_kvhead, self.head_dim_v),
                    stride=(self.partial_o_pitch, 1),
                ),
            )
            sPartialStatsBase = (
                sPartialBase + self.qhead_per_kvhead * self.partial_o_pitch
            )
            # Max and sum are paired so peer statistics arrive in one aligned
            # 64-bit DSMEM transaction.
            sPartialMax = cute.make_tensor(
                sPartialStatsBase,
                cute.make_layout((self.qhead_per_kvhead,), stride=(2,)),
            )
        sV_offset = self.k64_plane_pitch_elems
        # Two swizzled BF16 O slabs: the first store reads stage 0 while
        # correction fills stage 1, then the stages alternate for the
        # remaining output panels.
        sO = cute.make_tensor(
            cute.recast_ptr(sO_storage, sO_layout.inner, dtype=self.o_dtype),
            sO_layout.outer,
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                sV_storage + sV_offset,
                sV_layout.inner,
                dtype=self.v_dtype,
            ),
            sV_layout.outer,
        )
        sK_dequant = cute.make_tensor(
            cute.recast_ptr(sK_storage, sK_dequant_layout.inner, dtype=self.k_dtype),
            sK_dequant_layout.outer,
        )
        # Raw staging ring after the K/V stages (never aliased: it is live
        # for the whole KV train, and the split mailbox only aliases sK).
        sKP_storage = smem.allocate(
            self.staging_packed_alloc_bytes, byte_alignment=1024
        )
        sKS_storage = smem.allocate(self.staging_scale_alloc_bytes, byte_alignment=1024)
        sKP_tma = cute.make_tensor(
            cute.recast_ptr(sKP_storage, sKP_tma_layout.inner, dtype=Uint8),
            sKP_tma_layout.outer,
        )
        sKS_tma = cute.make_tensor(
            cute.recast_ptr(sKS_storage, dtype=Uint8), sKS_tma_layout
        )
        if cutlass.const_expr(self.dequant_schedule == "xor_pipelined"):
            # Expose the packed vector as two contiguous 16-byte halves per
            # (token, block, K64) so each half can be overwritten as soon as
            # its exact conversion finishes, enabling task-to-task LDS
            # pipelining.  The 16-byte inter-block pad still distributes the
            # two LDS.128 wavefronts over every bank group; TMA bytes are
            # unchanged.
            sKP = cute.make_tensor(
                cute.recast_ptr(sKP_storage, sKP_tma_layout.inner, dtype=Uint8),
                cute.make_layout(
                    (
                        (
                            self.tma_sparse_block_size,
                            self.tma_blocks_per_tile,
                        ),
                        ((16, 2), self.kv_chunks_per_stage),
                        self.kv_staging_stages,
                    ),
                    stride=(
                        (
                            self.packed_bytes_per_token,
                            self.packed_block_pitch_bytes,
                        ),
                        ((1, 16), 32),
                        self.packed_stage_pitch_bytes,
                    ),
                ),
            )
        else:
            # Expose each packed K64 task as two contiguous 16-byte halves.
            # The conversion loop can prefetch the next low half while
            # converting the current high half without changing the raw TMA
            # layout.
            sKP = cute.make_tensor(
                cute.recast_ptr(sKP_storage, sKP_tma_layout.inner, dtype=Uint8),
                cute.make_layout(
                    (
                        self.n_block_size,
                        ((16, 2), self.kv_chunks_per_stage),
                        self.kv_staging_stages,
                    ),
                    stride=(
                        self.packed_bytes_per_token,
                        ((1, 16), 32),
                        self.n_block_size * self.packed_bytes_per_token,
                    ),
                ),
            )
        sKS = cute.make_tensor(
            cute.recast_ptr(sKS_storage, dtype=Uint8),
            cute.make_layout(
                (
                    self.n_block_size,
                    (
                        self.scale_groups_per_token // self.kv_chunks_per_stage,
                        self.kv_chunks_per_stage,
                    ),
                    self.kv_staging_stages,
                ),
                stride=(
                    self.scale_groups_per_token,
                    (
                        1,
                        self.scale_groups_per_token // self.kv_chunks_per_stage,
                    ),
                    self.n_block_size * self.scale_groups_per_token,
                ),
            ),
        )
        if cutlass.const_expr(self.page_warp_metadata):
            sSparseKvMeta = storage.sSparseKvMeta.get_tensor(
                cute.make_layout(
                    (
                        self.sparse_meta_stages,
                        self.gather_blocks_per_tile,
                    ),
                    stride=(self.gather_blocks_per_tile, 1),
                )
            )
        # [wg][row]: each softmax group's latest published running max.
        sMaxRelay = storage.sMaxRelay.get_tensor(
            cute.make_layout(
                (2, self.qhead_per_kvhead),
                stride=(self.qhead_per_kvhead, 1),
            )
        )
        sCorrDelta = storage.sCorrDelta.get_tensor(
            cute.make_layout(
                (2, self.s_corr_stage, self.qhead_per_kvhead),
                stride=(
                    self.s_corr_stage * self.qhead_per_kvhead,
                    self.qhead_per_kvhead,
                    1,
                ),
            )
        )
        # [wg][row][(m_g, sum_g)]: tile-end stats for the final merge.  In a
        # split CTA the region occupies the tail of output stage 1 inside the
        # Q/O allocation.  It is read before stage 0 is published; that
        # barrier makes the later stage-1 overwrite safe, and the softmax
        # rendezvous ensures every final QK has completed before either group
        # writes this alias.  A persistent CTA uses its dedicated mailbox.
        if cutlass.const_expr(self.persistent):
            sFinalStats_ptr = sFinalStats_storage
        else:
            sFinalStats_ptr = sQO_storage + self.final_stats_offset_bytes
        sFinalStats = cute.make_tensor(
            cute.recast_ptr(sFinalStats_ptr, dtype=Float32),
            cute.make_layout(
                (2, self.qhead_per_kvhead, 2),
                stride=(2 * self.qhead_per_kvhead, 2, 1),
            ),
        )
        if cutlass.const_expr(self.persistent):
            # Row-order table: this CTA's query rows in serving order, their
            # TopK lengths, then its row count.
            sRowSched = cute.make_tensor(
                cute.recast_ptr(
                    sK_storage + self.sched_table_offset_bytes, dtype=Int32
                ),
                cute.make_layout((self.sched_table_words,)),
            )
            sched_args = (sRowSched, mTopkLength, sched_mbar_ptr)
            # Deal scratch (correction warps only, before their first
            # epilogue touches the O slabs).
            sort_scratch = (
                cute.make_tensor(
                    cute.recast_ptr(sO_storage, dtype=Uint8),
                    cute.make_layout((self.sched_sort_rows,)),
                ),
                cute.make_tensor(
                    cute.recast_ptr(sO_storage + self.sort_cnt_offset, dtype=Int32),
                    cute.make_layout((4 * 32,)),
                ),
                cute.make_tensor(
                    cute.recast_ptr(sO_storage + self.sort_min_offset, dtype=Int32),
                    cute.make_layout((4,)),
                ),
                cute.make_tensor(
                    cute.recast_ptr(sO_storage + self.sort_keybase_offset, dtype=Int32),
                    cute.make_layout((16,)),
                ),
                cute.make_tensor(
                    cute.recast_ptr(sO_storage + self.sort_mypos_offset, dtype=Int32),
                    cute.make_layout((self.sched_max_rows,)),
                ),
            )
        thr_mma_qk = tiled_mma_qk.get_slice(mma_tile_coord_v)  # default 1sm
        thr_mma_pv = tiled_mma_pv.get_slice(mma_tile_coord_v)  # default 1sm
        tSrQ = thr_mma_qk.make_fragment_A(sQ)
        thr_mma_qk_ts = tiled_mma_qk_ts.get_slice(mma_tile_coord_v)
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

        # Every warp starts at the common 40-register budget; role owners
        # increase their allocation immediately before entering hot code.
        cute.arch.setmaxregister_decrease(self.num_regs_other)

        # Cluster wait
        pipeline.pipeline_init_wait(cluster_shape_mn=init_cluster_layout)

        # Plan-owned row metadata of the load warp's first row: its request
        # (page-table row) and the live tokens of its local block (rank zero's
        # step-zero mask) do not depend on TopK, so their round trip overlaps
        # the producer instead of following the TopK round trip.
        batch_for_cta = Int32(0)
        local_valid_for_cta = Int32(0)
        if cutlass.const_expr(self.parallel_kv_issue):
            # Warps that resolve TopK -> physical blocks: the load warp, plus
            # the softmax warps that issue the split-4/8 raw-KV copies.  The
            # other variants keep the load-warp-only code below unchanged.
            kv_issue_warp = Int32(0)
            if warp_idx == self.load_warp_id:
                kv_issue_warp = Int32(1)
            if warp_idx < Int32(len(self.softmax_warp_ids)):
                kv_issue_warp = Int32(1)
            if kv_issue_warp != Int32(0):
                batch_for_cta = mRowRequest[global_q_for_cta]
                local_valid_for_cta = mRowLocalValid[global_q_for_cta]
        else:
            if warp_idx == self.load_warp_id:
                batch_for_cta = mRowRequest[global_q_for_cta]
                local_valid_for_cta = mRowLocalValid[global_q_for_cta]

        sPageRow = None
        if cutlass.const_expr(self.pt_smem_stage):
            # Stage the request's page-table row (plan-owned, launch-static);
            # see pt_smem_stage.
            sPageRow = cute.make_tensor(
                cute.recast_ptr(sKP_storage + self.pt_stage_offset_bytes, dtype=Int32),
                cute.make_layout((self.pt_stage_entries,)),
            )
            if warp_idx < Int32(len(self.softmax_warp_ids)):
                pt_width = Int32(cute.size(mPageTable, mode=[1]))
                pt_count = cutlass.min(pt_width, Int32(self.pt_stage_entries - 1))
                pt_row_base = mPageTable.iterator.toint() + Int64(
                    batch_for_cta
                ) * Int64(pt_width) * Int64(4)
                pt_smem_base = sPageRow.iterator.toint()
                pt_threads: cutlass.Constexpr[int] = self.threads_per_warp * len(
                    self.softmax_warp_ids
                )
                for pt_k in cutlass.range_constexpr(
                    self.pt_stage_entries // pt_threads
                ):
                    pt_entry = tidx + Int32(pt_k * pt_threads)
                    if pt_entry < pt_count:
                        _cp_async_word_g2s(
                            pt_smem_base + pt_entry * Int32(4),
                            pt_row_base + Int64(pt_entry) * Int64(4),
                        )
                if tidx == Int32(0):
                    # Dead TopK entries stage block 0 of page_table[0][0].
                    _cp_async_word_g2s(
                        pt_smem_base + Int32((self.pt_stage_entries - 1) * 4),
                        mPageTable.iterator.toint(),
                    )
                _cp_async_wait_all()
                # The push staging later overwrites this region (and bulk
                # copies read it).
                _fence_proxy_async_shared_cta()
                self.page_row_barrier.arrive_and_wait()

        # PDL: the TopK producer releases this grid early; every global
        # read below may depend on it or on earlier stream work.
        cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(not self.raw_kv_bulk_load):
            # Split-4/8: issue the TopK length first; every role's work gate
            # depends on it, and its round trip then overlaps the TopK row
            # load and the Q TMA issue.
            topk_len_for_cta = mTopkLength[Int32(0), global_q_for_cta]
            # Split-4/8 TopK-resolving warps (load + softmax): fetch the whole
            # 512 B TopK row (one 16 B vector per lane) together with
            # topk_length above, so the step partition and the TopK entries
            # arrive in one round trip.  The split-8 load warp also puts the
            # Q TMA in flight.
            rTopkRow = cute.make_rmem_tensor((4,), Int32)
            if kv_issue_warp != Int32(0):
                topk_vec_ptr = cute.make_ptr(
                    Int32,
                    mTopkIndices.iterator.toint()
                    + Int64(global_q_for_cta) * Int64(4 * self.topk_capacity)
                    + Int64(cute.arch.lane_idx()) * Int64(16),
                    mem_space=mTopkIndices.iterator.memspace,
                    assumed_align=16,
                )
                topk_vec = cute.make_tensor(
                    topk_vec_ptr, cute.make_layout((4,), stride=(1,))
                )
                cute.copy(
                    cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128
                    ),
                    topk_vec,
                    rTopkRow,
                )
            if warp_idx == self.load_warp_id:
                if cutlass.const_expr(self.early_q_tma):
                    # Q does not depend on TopK: put its TMA in flight before
                    # the TopK length/row round trip resolves.  This is the Q
                    # pipe's only stage and first phase, so the producer
                    # acquire reduces to the elected arrive-and-expect-tx;
                    # load_loop_tma only advances the producer state.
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
                    tQgQ = tQgQ_qdl[
                        None,
                        Int32(0),
                        None,
                        ((global_q_for_cta, Int32(0)), Int32(0)),
                    ]
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            load_q_full_mbar_ptr, self.tma_copy_q_bytes
                        )
                    cute.copy(
                        tma_atom_Q,
                        tQgQ[None, Int32(0)],
                        tQsQ[None, Int32(0)],
                        tma_bar_ptr=load_q_full_mbar_ptr,
                    )

        # Warm this CTA's Q row and top-k row; pure hints on valid rows.
        if warp_idx == self.page_warp_id:
            lane_pf = cute.arch.lane_idx()
            topk_row_base = mTopkIndices.iterator.toint() + Int64(
                global_q_for_cta
            ) * Int64(4 * self.topk_capacity)
            if cutlass.const_expr(self.page_warp_metadata):
                # One bulk L2 prefetch covers all 128 heads x 256 channels
                # (32 KiB) so the later Q TMA (issued after raw-KV stage
                # zero) hits L2.
                if lane_pf == Int32(0):
                    bulk_prefetch_l2(
                        mQ_raw.iterator.toint()
                        + Int64(global_q_for_cta)
                        * Int64(self.qhead_per_kvhead * self.head_dim),
                        Int32(self.qhead_per_kvhead * self.head_dim),
                    )
                if lane_pf < Int32((4 * self.topk_capacity) // 128):
                    _prefetch_gmem_l2(topk_row_base + Int64(lane_pf) * Int64(128))
            else:
                # The split ranks of one row share device L2. Partition the Q
                # and top-k hints across ranks.
                q_row_bytes = self.qhead_per_kvhead * self.head_dim
                q_part_bytes = q_row_bytes // self.max_splits
                if lane_pf == Int32(0):
                    bulk_prefetch_l2(
                        mQ_raw.iterator.toint()
                        + Int64(global_q_for_cta) * Int64(q_row_bytes)
                        + Int64(split_for_cta) * Int64(q_part_bytes),
                        Int32(q_part_bytes),
                    )
                topk_pf_line = lane_pf * Int32(self.max_splits) + split_for_cta
                if topk_pf_line < Int32((4 * self.topk_capacity) // 128):
                    _prefetch_gmem_l2(topk_row_base + Int64(topk_pf_line) * Int64(128))

        if cutlass.const_expr(self.raw_kv_bulk_load):
            topk_len_for_cta = mTopkLength[Int32(0), global_q_for_cta]
        active_splits_for_cta = cutlass.min(
            self._get_n_block_steps(topk_len_for_cta),
            Int32(self.max_splits),
        )
        work_split_for_cta = split_for_cta
        if cutlass.const_expr(self.lone_rank_store and self.head_groups > 1):
            # A lone-rank row runs on the rank zero of the first
            # lone_store_bands bands, each storing its own output panels;
            # the remaining bands' replicas would recompute it for nothing,
            # so they idle like the row's inactive ranks.
            if active_splits_for_cta == Int32(1):
                if head_group_for_cta >= Int32(self.lone_store_bands):
                    work_split_for_cta = split_for_cta + Int32(self.max_splits)
        cta_has_work = work_split_for_cta < active_splits_for_cta
        if cutlass.const_expr(self.parallel_kv_issue):
            # Softmax warp w issues sparse block w of each local step (it would
            # otherwise idle until S0).  The issue sits right behind the TopK
            # round trip, ahead of the role dispatch: the softmax warps reach
            # it by straight-line fetch instead of branching over the load,
            # dequant and MMA role bodies first.
            # It runs at the common register budget; the softmax role raises
            # its allocation on entry as before.
            if cta_has_work and warp_idx < Int32(len(self.softmax_warp_ids)):
                self.issue_kv_block_parallel(
                    warp_idx,
                    global_q_for_cta,
                    split_for_cta,
                    tma_atom_KP,
                    mKP,
                    mKS_raw,
                    mQ_raw,
                    sKP_tma,
                    sKS_tma,
                    topk_len_for_cta,
                    rTopkRow,
                    mPageTable,
                    batch_for_cta,
                    local_valid_for_cta,
                    scale_page_units,
                    staging_pipeline,
                    block_in_cluster_coord_vmnk,
                    cluster_layout_vmnk,
                    sPageRow,
                )

        if cutlass.const_expr(self.push_merge):
            if cutlass.const_expr(self.lone_rank_store):
                # Every rank (active or not) owns heads and receives one H-row
                # mailbox block from each active source.  A row with one active
                # rank needs no merge: that rank normalizes and stores O itself.
                if warp_idx == Int32(0) and active_splits_for_cta != Int32(1):
                    with cute.arch.elect_one():
                        # An active rank stores its own rows locally, so only the
                        # other active sources' bytes cross the cluster network.
                        remote_sources = active_splits_for_cta
                        if split_for_cta < active_splits_for_cta:
                            remote_sources = active_splits_for_cta - Int32(1)
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            split_ready_mbar_ptr,
                            remote_sources * Int32(self.push_bytes_phase_a),
                        )
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            split_ready_mbar_ptr + 1,
                            remote_sources * Int32(self.push_bytes_phase_b),
                        )
                        if split_for_cta >= active_splits_for_cta:
                            # An idle rank has no own rows to publish.
                            cute.arch.mbarrier_arrive(
                                split_ready_mbar_ptr,
                                None,
                                Int32(self.push_own_warps * self.threads_per_warp),
                            )
                            cute.arch.mbarrier_arrive(
                                split_ready_mbar_ptr + 1,
                                None,
                                Int32(self.push_own_warps * self.threads_per_warp),
                            )
                    if (
                        split_for_cta >= active_splits_for_cta
                        and active_splits_for_cta != Int32(1)
                    ):
                        # An idle rank never touches its K/V ring, so its mailbox
                        # is free for the active sources right away.
                        ready_lane = cute.arch.lane_idx()
                        if ready_lane < active_splits_for_cta:
                            arrive_cluster_barrier(split_done_mbar_ptr, ready_lane)
            else:
                # Every rank (active or not) owns heads and receives one H-row
                # mailbox block from each active source.
                if warp_idx == Int32(0):
                    with cute.arch.elect_one():
                        # An active rank stores its own rows locally, so only the
                        # other active sources' bytes cross the cluster network.
                        remote_sources = active_splits_for_cta
                        if split_for_cta < active_splits_for_cta:
                            remote_sources = active_splits_for_cta - Int32(1)
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            split_ready_mbar_ptr,
                            remote_sources * Int32(self.push_bytes_phase_a),
                        )
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            split_ready_mbar_ptr + 1,
                            remote_sources * Int32(self.push_bytes_phase_b),
                        )
                        if split_for_cta >= active_splits_for_cta:
                            # An idle rank has no own rows to publish.
                            cute.arch.mbarrier_arrive(
                                split_ready_mbar_ptr,
                                None,
                                Int32(self.push_own_warps * self.threads_per_warp),
                            )
                            cute.arch.mbarrier_arrive(
                                split_ready_mbar_ptr + 1,
                                None,
                                Int32(self.push_own_warps * self.threads_per_warp),
                            )
                    if split_for_cta >= active_splits_for_cta:
                        # An idle rank never touches its K/V ring, so its mailbox
                        # is free for the active sources right away.
                        ready_lane = cute.arch.lane_idx()
                        if ready_lane < active_splits_for_cta:
                            arrive_cluster_barrier(split_done_mbar_ptr, ready_lane)
        # Reserve the full TMEM column file; the first MMA still waits for
        # the Q TMA and the first dequantized K stage.
        if cta_has_work and warp_idx == self.mma_warp_id:
            tmem.allocate(self.tmem_alloc_cols)
            cute.arch.sync_warp()
        # PDL: let the next kernel in the stream become resident while this
        # grid runs.  Its own griddepcontrol_wait still orders every one of its
        # reads behind this grid's completion and memory flush.  Trigger only
        # once this CTA holds its TMEM: a dependent that reserves TMEM before
        # its wait could otherwise starve this CTA's allocation.  A persistent
        # grid fills the machine, so its dependents launch at completion.
        if cutlass.const_expr(self.split_kv):
            if warp_idx == self.mma_warp_id:
                cute.arch.griddepcontrol_launch_dependents()

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if cta_has_work and (
            warp_idx == self.load_warp_id
            or (self.persistent and warp_idx == self.load_warp_id + 1)
        ):
            if cutlass.const_expr(self.persistent):
                # Both raw producers advance every logical stage, including
                # stages owned by the other warp, so their ring phases remain
                # equal across variable-length rows. Only the lead warp owns Q.
                staging_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer,
                    self.kv_staging_stages,
                )
                load_tile_idx = Int32(0)
                load_rows = Int32(1)
                while load_tile_idx < load_rows:
                    load_q_cursor, topk_len_tile = self._sched_row(
                        load_tile_idx, sched_args
                    )
                    batch_tile = batch_for_cta
                    local_valid_tile = local_valid_for_cta
                    if load_tile_idx > Int32(0):
                        batch_tile = mRowRequest[load_q_cursor]
                        local_valid_tile = mRowLocalValid[load_q_cursor]
                    # Persistent CTAs process up to several rows.  From the
                    # second row on, warm the next row while this row's sparse
                    # train occupies the raw ring (the deal warms the second
                    # row's TopK row); the load order is unchanged.
                    if load_tile_idx + Int32(1) < load_rows:
                        next_q_cursor = self._sched_row_id(
                            load_tile_idx + Int32(1), sched_args
                        )
                        lane_pf = cute.arch.lane_idx()
                        topk_row_base = mTopkIndices.iterator.toint() + Int64(
                            next_q_cursor
                        ) * Int64(4 * self.topk_capacity)
                        if lane_pf < Int32((4 * self.topk_capacity) // 128):
                            _prefetch_gmem_l2(
                                topk_row_base + Int64(lane_pf) * Int64(128)
                            )
                        # Stage the next row's plan-owned metadata in L1: the
                        # page-table warm below and the next tile read it.
                        if lane_pf == Int32(0):
                            row_word = Int64(next_q_cursor) * Int64(Int32.width // 8)
                            _prefetch_gmem_l1(mRowRequest.iterator.toint() + row_word)
                            _prefetch_gmem_l1(
                                mRowLocalValid.iterator.toint() + row_word
                            )
                    (
                        staging_producer_state,
                        topk_prefetch_consumer,
                        load_q_producer,
                    ) = self.load_loop_bulk(
                        load_q_cursor,
                        split_for_cta,
                        thr_mma_qk,
                        tma_atom_Q,
                        mQ_qdl,
                        mQ_raw,
                        mKP,
                        mKS_raw,
                        sQ,
                        sKP_tma,
                        sKS_tma,
                        sSparseKvMeta,
                        topk_len_tile,
                        mTopkIndices,
                        mPageTable,
                        batch_tile,
                        local_valid_tile,
                        kv_page_units,
                        scale_page_units,
                        topk_prefetch_consumer,
                        load_q_producer,
                        staging_pipeline,
                        staging_producer_state,
                        block_in_cluster_coord_vmnk,
                        cluster_layout_vmnk,
                    )
                    if load_tile_idx + Int32(1) < load_rows:
                        # The next row generally belongs to another request, so
                        # it resolves its sparse blocks through a DIFFERENT
                        # page-table row.  Warm it like the prologue does for
                        # tile 0: the page warps' dependent page-table gathers
                        # at the next tile's map otherwise ride DRAM latency on
                        # the long-kv rows, joining dequant late.  Issued once
                        # this row's stages are in flight, its request lookup
                        # waits behind a full raw ring instead of delaying them.
                        next_q_cursor = self._sched_row_id(
                            load_tile_idx + Int32(1), sched_args
                        )
                        lane_pf = cute.arch.lane_idx()
                        batch_pf_n = mRowRequest[next_q_cursor]
                        max_pages_pf_n = cute.size(mPageTable, mode=[1])
                        pt_row_base_n = mPageTable.iterator.toint() + Int64(
                            batch_pf_n
                        ) * Int64(max_pages_pf_n) * Int64(4)
                        pt_bytes_n = Int32(max_pages_pf_n) * Int32(4)
                        for pf_iter_n in cutlass.range_constexpr(2):
                            pf_line_n = (
                                lane_pf + Int32(pf_iter_n * self.threads_per_warp)
                            ) * Int32(128)
                            if pf_line_n + Int32(127) < pt_bytes_n:
                                _prefetch_gmem_l2(pt_row_base_n + Int64(pf_line_n))
                    load_tile_idx += Int32(1)
                    load_rows = self._sched_rows_after(
                        load_tile_idx, load_rows, sched_args
                    )
                for _ in cutlass.range_constexpr(self.kv_staging_stages):
                    staging_pipeline.sync_object_empty.wait(
                        staging_producer_state.index,
                        staging_producer_state.phase,
                    )
                    staging_producer_state.advance()
                if warp_idx == self.load_warp_id:
                    load_q_producer.tail()
            else:
                # Split CTAs stage raw KV with TMA.
                self.load_loop_tma(
                    global_q_for_cta,
                    split_for_cta,
                    thr_mma_qk,
                    tma_atom_Q,
                    tma_atom_KP,
                    mQ_qdl,
                    mQ_raw,
                    mKP,
                    mKS_raw,
                    sQ,
                    sKP_tma,
                    sKS_tma,
                    topk_len_for_cta,
                    rTopkRow,
                    mTopkIndices,
                    mPageTable,
                    batch_for_cta,
                    local_valid_for_cta,
                    scale_page_units,
                    load_q_producer,
                    staging_pipeline,
                    block_in_cluster_coord_vmnk,
                    cluster_layout_vmnk,
                )

        if cutlass.const_expr(self.early_q_tma):
            # An inactive split rank still issued its Q TMA after the wait;
            # keep the CTA resident until that copy has landed.
            if warp_idx == self.load_warp_id:
                if work_split_for_cta >= active_splits_for_cta:
                    cute.arch.mbarrier_wait(load_q_full_mbar_ptr, Int32(0))

        # ///////////////////////////////////////////////////////////////////////////////
        #  DEQUANT (raw NVFP4 staging -> E4M3 SW64 K stage)
        # ///////////////////////////////////////////////////////////////////////////////
        if (
            cta_has_work
            and warp_idx >= self.dequant_warp_ids[0]
            and warp_idx <= self.dequant_warp_ids[-1]
        ):
            if cutlass.const_expr(self.persistent):
                # The first two converters build each row's page plan before
                # converting that row's raw stages.
                deq_tile_idx = Int32(0)
                deq_rows = Int32(1)
                while deq_tile_idx < deq_rows:
                    deq_q_cursor, topk_len_tile = self._sched_row(
                        deq_tile_idx, sched_args
                    )
                    if (
                        warp_idx >= self.page_warp_id
                        and warp_idx < self.page_warp_id + self.page_bulk_warps
                    ):
                        step_begin_t, n_steps_t, _ = self._get_step_partition(
                            topk_len_tile, split_for_cta, self.max_splits
                        )
                        meta_handle = topk_prefetch_producer.acquire_and_advance()
                        self._build_kv16_remaining_meta_bulk(
                            sSparseKvMeta,
                            mTopkIndices,
                            mPageTable,
                            mRowRequest,
                            topk_len_tile,
                            Int32(0),
                            deq_q_cursor,
                            step_begin_t,
                            n_steps_t,
                            warp_idx - Int32(self.page_warp_id),
                            self.page_bulk_entries_per_lane,
                        )
                        meta_handle.commit()
                    (staging_consumer, load_k_producer) = self.dequant_loop(
                        split_for_cta,
                        topk_len_tile,
                        sKP,
                        sKS,
                        sK_dequant,
                        staging_consumer,
                        load_k_producer,
                    )
                    deq_tile_idx += Int32(1)
                    deq_rows = self._sched_rows_after(
                        deq_tile_idx, deq_rows, sched_args
                    )
                load_k_producer.tail()
                if (
                    warp_idx >= self.page_warp_id
                    and warp_idx < self.page_warp_id + self.page_bulk_warps
                ):
                    topk_prefetch_producer.tail()
            else:
                self.dequant_loop(
                    split_for_cta,
                    topk_len_for_cta,
                    sKP,
                    sKS,
                    sK_dequant,
                    staging_consumer,
                    load_k_producer,
                    kv_half_mbar_ptr=kv_half_mbar_ptr,
                )

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if cta_has_work and warp_idx == self.mma_warp_id:
            # A full-capacity TMEM reservation necessarily starts at column 0.
            # The allocator warp orders its own first MMA above; softmax and
            # correction are ordered behind MMA publication by their pipelines,
            # so they do not need a CTA-wide pointer-retrieval rendezvous.
            tmem_ptr = cute.make_ptr(
                self.qk_acc_dtype,
                0,
                mem_space=cute.AddressSpace.tmem,
                assumed_align=16,
            )

            load_k_releaser = load_k_consumer.clone()
            # Hold one acquired handle per stage-ownership pipe for the CTA's
            # work tile (virgin credits consumed here). An
            # acquire on pipe s is also the readiness signal for the P tile
            # in stage s (the owning group releases after its P store).
            qk_s0_handle = mma_s0_producer.acquire_and_advance()
            qk_s1_handle = mma_s1_producer.acquire_and_advance()

            if cutlass.const_expr(self.persistent):
                # QK reads Q from TMEM columns tmem_q_offset.. (copied once
                # per row below); K stays in shared memory.
                qk_mma = tiled_mma_qk_ts
                q_tmem_base = tStS.iterator + self.tmem_q_offset
                q_smem_addr = sQ_storage.toint()
                mma_tile_idx = Int32(0)
                mma_rows = Int32(1)
                while mma_tile_idx < mma_rows:
                    mma_q_cursor, topk_len = self._sched_row(mma_tile_idx, sched_args)
                    global_q = mma_q_cursor
                    head_kv_coord = Int32(0)
                    split_idx = split_for_cta
                    _, n_block_steps, _ = self._get_step_partition(
                        topk_len,
                        split_idx,
                        self.max_splits,
                    )

                    load_q_releaser = load_q_consumer.clone()
                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                    # QK0 into stage 0 (held h0 proves the stage is free
                    # and group 0's previous P was consumed in order).
                    tStS_slice = tStS[None, None, None, 0]
                    qk_mma.set(tcgen05.Field.ACCUMULATE, False)
                    full_kv_handle = load_k_consumer.wait_and_advance()
                    # One full-K256 readiness credit unlocks all four K64 QK trains.
                    for q_data_stage in cutlass.range(self.q_data_stages, unroll=1):
                        load_q_consumer.wait_and_advance()
                        # Copy the row's Q (eight 128 x 32 B K-slices) into
                        # TMEM. tcgen05.cp -> tcgen05.mma is an in-order
                        # same-thread pipeline; the previous row's QK trains
                        # completed before this Q stage was refilled (its
                        # release commit follows the final QK train).
                        with cute.arch.elect_one():
                            for q_cp in cutlass.range_constexpr(8):
                                _tcgen05_cp_q_k32(
                                    Int32(self.tmem_q_offset + 8 * q_cp),
                                    q_smem_addr
                                    + Int32((q_cp // 4) * 16384 + (q_cp % 4) * 32),
                                )
                        for q_chunk in cutlass.range_constexpr(self.iterations_qk):
                            iter_qk = Int32(q_chunk)
                            k_stage = (
                                full_kv_handle.index * Int32(self.kv_chunks_per_stage)
                                + iter_qk
                            )
                            tSrK_trans_slice = tSrK[None, None, None, k_stage]
                            num_kphases = cute.size(tSrK_trans_slice, mode=[2])
                            q_chunk_iter = q_tmem_base + q_chunk * 16
                            tQc = cute.make_tensor(q_chunk_iter, tQ_tmem_layout.outer)
                            tSrQc = thr_mma_qk_ts.make_fragment_A(tQc)
                            tSrQc = cute.make_tensor(
                                cute.recast_ptr(q_chunk_iter, dtype=self.q_dtype),
                                tSrQc.layout,
                            )
                            for kphase_idx in cutlass.range(
                                num_kphases, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                cute.gemm(
                                    qk_mma,
                                    tStS_slice,
                                    tSrQc[kphase_coord],
                                    tSrK_trans_slice[kphase_coord],
                                    tStS_slice,
                                )
                                qk_mma.set(tcgen05.Field.ACCUMULATE, True)
                    qk_s0_handle.commit()

                    for _step in cutlass.range(1, n_block_steps, 1, unroll=1):
                        # QK(i) into stage (i & 1) via that pipe's held
                        # handle (acquired at step i-1, or pre-loop).
                        stage_par = _step & Int32(1)
                        tStS_slice = tStS[None, None, None, stage_par]
                        qk_mma.set(tcgen05.Field.ACCUMULATE, False)
                        full_kv_handle = load_k_consumer.wait_and_advance()
                        for iter_qk in cutlass.range(
                            self.iterations_qk, unroll_full=True
                        ):
                            k_stage = (
                                full_kv_handle.index * Int32(self.kv_chunks_per_stage)
                                + iter_qk
                            )
                            tSrK_trans_slice = tSrK[None, None, None, k_stage]
                            num_kphases = cute.size(tSrK_trans_slice, mode=[2])
                            q_chunk_iter = q_tmem_base + iter_qk * Int32(16)
                            tQc = cute.make_tensor(q_chunk_iter, tQ_tmem_layout.outer)
                            tSrQc = thr_mma_qk_ts.make_fragment_A(tQc)
                            tSrQc = cute.make_tensor(
                                cute.recast_ptr(q_chunk_iter, dtype=self.q_dtype),
                                tSrQc.layout,
                            )
                            for kphase_idx in cutlass.range(
                                num_kphases, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                cute.gemm(
                                    qk_mma,
                                    tStS_slice,
                                    tSrQc[kphase_coord],
                                    tSrK_trans_slice[kphase_coord],
                                    tStS_slice,
                                )
                                qk_mma.set(tcgen05.Field.ACCUMULATE, True)
                        if stage_par == 0:
                            qk_s0_handle.commit()
                        else:
                            qk_s1_handle.commit()

                        # Q is dead immediately after the final QK train.
                        # PipelineTmaUmma release is transaction-linked to that
                        # tcgen05 train, so its producer credits can be returned
                        # while the two trailing PV trains drain safely.
                        if _step + Int32(1) == n_block_steps:
                            for _iter in cutlass.range(self.q_stage, unroll=1):
                                load_q_releaser.release()
                                load_q_releaser.advance()

                        # PV(i-1): re-acquire stage (i-1 & 1)'s pipe — the
                        # owning group's release doubles as "P written".
                        p_stage = (_step - Int32(1)) & Int32(1)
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
                        o_handle = mma_corr_producer.acquire_and_advance()
                        for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                            v_handle = load_k_releaser.current_handle()
                            tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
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

                    # The dynamic steady loop is empty for a one-step
                    # tile, so release its Q stages here instead.
                    if n_block_steps == Int32(1):
                        for _iter in cutlass.range(self.q_stage, unroll=1):
                            load_q_releaser.release()
                            load_q_releaser.advance()

                    # PVend: consume the last step's stage; the re-acquired QK handles
                    # below restore both held stage handles before pipeline tail.
                    p_stage = (n_block_steps - Int32(1)) & Int32(1)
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
                    o_handle = mma_corr_producer.acquire_and_advance()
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
                    # Publish the completed final PV train before pipeline tails.
                    o_handle.commit()
                    mma_tile_idx += Int32(1)
                    mma_rows = self._sched_rows_after(
                        mma_tile_idx, mma_rows, sched_args
                    )
            else:
                global_q = global_q_for_cta
                head_kv_coord = Int32(0)
                split_idx = split_for_cta
                topk_len = topk_len_for_cta
                _, n_block_steps, _ = self._get_step_partition(
                    topk_len,
                    split_idx,
                    self.max_splits,
                )

                load_q_releaser = load_q_consumer.clone()
                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                # QK0 into stage 0 (held h0 proves the stage is free
                # and group 0's previous P was consumed in order).
                tStS_slice = tStS[None, None, None, 0]
                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                if cutlass.const_expr(self.dequant_half_gate):
                    # Step zero: K/V stage 0, first phase.  K64 chunks 0-1
                    # issue on the half gate; the full-stage credit below
                    # gates chunks 2-3.
                    assert self.q_data_stages == 1 and self.kv_stage == 2
                    cute.arch.mbarrier_wait(kv_half_mbar_ptr, Int32(0))
                else:
                    full_kv_handle = load_k_consumer.wait_and_advance()
                # One full-K256 readiness credit unlocks all four K64 QK trains.
                for q_data_stage in cutlass.range(self.q_data_stages, unroll=1):
                    load_q_consumer.wait_and_advance()
                    for q_chunk in cutlass.range_constexpr(self.iterations_qk):
                        iter_qk = Int32(q_chunk)
                        if cutlass.const_expr(self.dequant_half_gate):
                            if cutlass.const_expr(q_chunk == 2):
                                # Stage 0's full credit (its index is 0).
                                load_k_consumer.wait_and_advance()
                            k_stage = iter_qk
                        else:
                            k_stage = (
                                full_kv_handle.index * Int32(self.kv_chunks_per_stage)
                                + iter_qk
                            )
                        tSrK_trans_slice = tSrK[None, None, None, k_stage]
                        num_kphases = cute.size(tSrK_trans_slice, mode=[2])
                        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                            kphase_coord = (None, None, kphase_idx)
                            q_flat_phase = Int32(q_chunk) * Int32(2) + kphase_idx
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
                                tSrK_trans_slice[kphase_coord],
                                tStS_slice,
                            )
                            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                qk_s0_handle.commit()

                for _step in cutlass.range(1, n_block_steps, 1, unroll=1):
                    # QK(i) into stage (i & 1) via that pipe's held
                    # handle (acquired at step i-1, or pre-loop).
                    stage_par = _step & Int32(1)
                    tStS_slice = tStS[None, None, None, stage_par]
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                    if cutlass.const_expr(self.dequant_half_gate):
                        # Step i uses K/V stage i % 2 in phase (i / 2) & 1:
                        # chunks 0-1 on its half gate, 2-3 on the full credit.
                        half_stage = _step & Int32(1)
                        cute.arch.mbarrier_wait(
                            kv_half_mbar_ptr + half_stage,
                            (_step >> Int32(1)) & Int32(1),
                        )
                        for half_chunk in cutlass.range_constexpr(self.iterations_qk):
                            if cutlass.const_expr(half_chunk == 2):
                                load_k_consumer.wait_and_advance()
                            k_stage_h = half_stage * Int32(
                                self.kv_chunks_per_stage
                            ) + Int32(half_chunk)
                            tSrK_trans_h = tSrK[None, None, None, k_stage_h]
                            num_kphases_h = cute.size(tSrK_trans_h, mode=[2])
                            for kphase_idx in cutlass.range(
                                num_kphases_h, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                q_flat_phase = Int32(half_chunk * 2) + kphase_idx
                                qk_q_operand = tSrQ[
                                    None,
                                    None,
                                    q_flat_phase,
                                    Int32(0),
                                ]
                                cute.gemm(
                                    tiled_mma_qk,
                                    tStS_slice,
                                    qk_q_operand,
                                    tSrK_trans_h[kphase_coord],
                                    tStS_slice,
                                )
                                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                    else:
                        full_kv_handle = load_k_consumer.wait_and_advance()
                        for iter_qk in cutlass.range(self.iterations_qk, unroll=1):
                            k_stage = (
                                full_kv_handle.index * Int32(self.kv_chunks_per_stage)
                                + iter_qk
                            )
                            tSrK_trans_slice = tSrK[None, None, None, k_stage]
                            num_kphases = cute.size(tSrK_trans_slice, mode=[2])
                            for kphase_idx in cutlass.range(
                                num_kphases, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                q_data_stage = Int32(0)
                                q_flat_phase = iter_qk * Int32(2) + kphase_idx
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
                                    tSrK_trans_slice[kphase_coord],
                                    tStS_slice,
                                )
                                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                    if stage_par == 0:
                        qk_s0_handle.commit()
                    else:
                        qk_s1_handle.commit()

                    # Q is dead immediately after the final QK train.
                    # PipelineTmaUmma release is transaction-linked to that
                    # tcgen05 train, so its producer credits can be returned
                    # while the two trailing PV trains drain safely.
                    if _step + Int32(1) == n_block_steps:
                        for _iter in cutlass.range(self.q_stage, unroll=1):
                            load_q_releaser.release()
                            load_q_releaser.advance()

                    # PV(i-1): re-acquire stage (i-1 & 1)'s pipe — the
                    # owning group's release doubles as "P written".
                    p_stage = (_step - Int32(1)) & Int32(1)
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
                    o_handle = mma_corr_producer.acquire_and_advance()
                    for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                        v_handle = load_k_releaser.current_handle()
                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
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

                # The dynamic steady loop is empty for a one-step
                # tile, so release its Q stages here instead.
                if n_block_steps == Int32(1):
                    for _iter in cutlass.range(self.q_stage, unroll=1):
                        load_q_releaser.release()
                        load_q_releaser.advance()

                # PVend: consume the last step's stage; the re-acquired QK handles
                # below restore both held stage handles before pipeline tail.
                p_stage = (n_block_steps - Int32(1)) & Int32(1)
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
                o_handle = mma_corr_producer.acquire_and_advance()
                for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                    v_handle = load_k_releaser.current_handle()
                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                    tOtO_slice = tOtO_staged[None, None, None, iter_pv]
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
                # Publish the completed final PV train before pipeline tails.
                o_handle.commit()
            # Publish the two held stages so each softmax group can drain
            # one trailing wait before its pipeline tail.
            qk_s0_handle.commit()
            qk_s1_handle.commit()
            mma_s0_producer.tail()
            mma_s1_producer.tail()
            mma_corr_producer.tail()
            # Each producer tail has observed the terminal release from every
            # TMEM reader, so a second 13-warp rendezvous is redundant.
            tmem.relinquish_alloc_permit()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_alloc_cols, is_two_cta=False)

        if (
            cta_has_work
            and warp_idx >= self.softmax_warp_ids[0]
            and warp_idx <= self.softmax_warp_ids[-1]
        ):
            # increase register after decreasing
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            if cutlass.const_expr(self.persistent):
                softmax_context_args = (
                    thr_mma_qk,
                    split_for_cta,
                    sched_args,
                    mRowLocalValid,
                )
            else:
                softmax_context_args = (
                    thr_mma_qk,
                    split_for_cta,
                    topk_len_for_cta,
                    mRowLocalValid[global_q_for_cta],
                )
            # Group wg owns S stage wg. The rebase margin is expressed in
            # raw-score units.
            margin_score = Float32(self.rebase_log2_margin) / scale_softmax_log2
            softmax_value_args = (scale_softmax_log2, margin_score)
            softmax_tensor_args = (
                tStS,
                sMaxRelay,
                sCorrDelta,
                sFinalStats,
            )
            # Both groups run one softmax body with a runtime group index:
            # group wg's participants address its own barriers, which sit at
            # fixed slot offsets from group 0's (S and relay channels two
            # slots apart, P-ready one ring apart, the stats rings in their
            # own fields).
            wg_rt = warp_idx >> Int32(2)
            softmax_rt_pipeline_args = (
                _rebase_participant(mma_s0_consumer, wg_rt * Int32(2)),
                _rebase_participant(s_corr_producer, wg_rt * s_corr_slots),
                _rebase_participant(relay01_producer, wg_rt * Int32(2)),
                _rebase_participant(relay01_consumer, (Int32(1) - wg_rt) * Int32(2)),
                sum0_producer,
                _rebase_participant(
                    p_ready0_producer,
                    wg_rt * Int32(2 * self.pv_stream_ready_events),
                ),
            )
            if cutlass.const_expr(self.persistent):
                self.softmax_role_persistent(
                    wg_rt,
                    softmax_value_args,
                    softmax_tensor_args,
                    softmax_rt_pipeline_args,
                    softmax_context_args,
                )
            else:
                self.softmax_role(
                    wg_rt,
                    softmax_value_args,
                    softmax_tensor_args,
                    softmax_rt_pipeline_args,
                    softmax_context_args,
                )
        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction
        # ///////////////////////////////////////////////////////////////////////////////
        if (
            cta_has_work
            and warp_idx >= self.correction_warp_ids[0]
            and warp_idx <= self.correction_warp_ids[-1]
        ):
            cute.arch.setmaxregister_increase(self.num_regs_correction)

            if cutlass.const_expr(self.persistent):
                # Deal the rows past the grid's first wave while this CTA's
                # first row is still loading (no correction token exists
                # before step 1's statistics).
                self._deal_rows(
                    mTopkLength,
                    mTopkIndices,
                    mO_qdl,
                    sRowSched,
                    sort_scratch,
                    sched_mbar_ptr,
                )
                corr_tile_idx = Int32(0)
                corr_rows = Int32(1)
                while corr_tile_idx < corr_rows:
                    corr_q_cursor, topk_len = self._sched_row(corr_tile_idx, sched_args)
                    global_q = corr_q_cursor
                    head_kv_coord = Int32(0)
                    split_idx = split_for_cta

                    # (bM, bN, loopM, loopN, loopL)
                    cO_qdl = cute.flat_divide(
                        cute.make_identity_tensor(mO_qdl.shape),
                        cute.select(self.block_tiler_pv, mode=[0, 1]),
                    )

                    _, n_block_steps, _ = self._get_step_partition(
                        topk_len,
                        split_idx,
                        self.max_splits,
                    )
                    cO_staged = cO_qdl[
                        None,
                        None,
                        Int32(0),
                        None,
                        ((global_q, head_kv_coord), Int32(0)),
                    ]
                    # Step 0 has no correction token: PV0 overwrites the
                    # uninitialized O accumulator, so its delta is never consumed.
                    # Keeping this cursor at slot zero matches WG0 retaining its
                    # initially acquired handle for global step 2.
                    # Correction tokens alternate deterministically between the
                    # odd and even softmax groups. Consume complete odd/even pairs
                    # explicitly so the hot loop has no per-step parity test or
                    # pipeline-select branch; only an odd correction-count tail
                    # needs a uniform runtime guard once per query tile.
                    for _step_pair in cutlass.range(
                        Int32(1), n_block_steps - Int32(1), Int32(2), unroll=1
                    ):
                        mma_corr_consumer, s_corr1_consumer = self.correction_step(
                            Int32(1),
                            (s_corr1_consumer, sCorrDelta),
                            (
                                mma_corr_consumer,
                                tOtO_staged,
                                cO_staged,
                            ),
                            scale_softmax_log2,
                        )
                        mma_corr_consumer, s_corr_consumer = self.correction_step(
                            Int32(0),
                            (s_corr_consumer, sCorrDelta),
                            (
                                mma_corr_consumer,
                                tOtO_staged,
                                cO_staged,
                            ),
                            scale_softmax_log2,
                        )
                    if (n_block_steps & Int32(1)) == Int32(0):
                        mma_corr_consumer, s_corr1_consumer = self.correction_step(
                            Int32(1),
                            (s_corr1_consumer, sCorrDelta),
                            (
                                mma_corr_consumer,
                                tOtO_staged,
                                cO_staged,
                            ),
                            scale_softmax_log2,
                        )
                    # Normalize the shared output once after both streams.
                    mma_corr_consumer, sum_consumer = self.merge_epilog(
                        scale_softmax_log2,
                        (sum_consumer, sFinalStats),
                        (
                            mma_corr_consumer,
                            sO,
                            tma_atom_O,
                            mO_tma_qdl,
                            tOtO_staged,
                            tiled_mma_pv,
                        ),
                        (global_q, head_kv_coord, warp_idx, Int32(0)),
                    )
                    # Drain this tile's deferred TMA O store before the next tile
                    # reuses the sO slabs; every correction warp holds at the barrier
                    # until the elected warp observes the bulk-read completion.
                    if warp_idx == Int32(self.correction_warp_ids[0]):
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    self.epilog_barrier.arrive_and_wait()
                    corr_tile_idx += Int32(1)
                    corr_rows = self._sched_rows_after(
                        corr_tile_idx, corr_rows, sched_args
                    )
                # Drain each softmax group's end-of-schedule stats flush
                # (their pre-acquired ring slots, committed at role tail).
                tail_stats0 = s_corr_consumer.wait_and_advance()
                tail_stats0.release()
                tail_stats1 = s_corr1_consumer.wait_and_advance()
                tail_stats1.release()
            else:
                if cutlass.const_expr(len(self.dequant_assist_warp_ids) > 0):
                    # No producer tail: PV1 waits for this group's step-1
                    # correction, which follows the converted stages.
                    self.dequant_loop(
                        split_for_cta,
                        topk_len_for_cta,
                        sKP,
                        sKS,
                        sK_dequant,
                        staging_consumer_assist,
                        load_k_producer_assist,
                        False,
                        kv_half_mbar_ptr=kv_half_mbar_ptr,
                    )
                global_q = global_q_for_cta
                head_kv_coord = Int32(0)
                split_idx = split_for_cta

                # (bM, bN, loopM, loopN, loopL)
                cO_qdl = cute.flat_divide(
                    cute.make_identity_tensor(mO_qdl.shape),
                    cute.select(self.block_tiler_pv, mode=[0, 1]),
                )

                topk_len = topk_len_for_cta
                _, n_block_steps, _ = self._get_step_partition(
                    topk_len,
                    split_idx,
                    self.max_splits,
                )
                cO_staged = cO_qdl[
                    None,
                    None,
                    Int32(0),
                    None,
                    ((global_q, head_kv_coord), Int32(0)),
                ]
                if cutlass.const_expr(self.publish_step0_stats):
                    # Step 0's stats are consumed without a rescale
                    # (O holds garbage until PV0 overwrites it; the lazy
                    # chain's first transition is -inf -> m0).
                    first_stats_handle = s_corr_consumer.wait_and_advance()
                    first_stats_handle.release()
                # Otherwise step 0 has no correction token: keeping this cursor
                # at slot zero matches WG0 retaining its initially acquired
                # handle for global step 2.
                # Correction tokens alternate deterministically between the
                # odd and even softmax groups. Consume complete odd/even pairs
                # explicitly so the loop has no per-step parity test or
                # pipeline-select branch; only an odd correction-count tail
                # needs a uniform runtime guard once per tile.
                for _step_pair in cutlass.range(
                    Int32(1), n_block_steps - Int32(1), Int32(2), unroll=1
                ):
                    mma_corr_consumer, s_corr1_consumer = self.correction_step(
                        Int32(1),
                        (s_corr1_consumer, sCorrDelta),
                        (
                            mma_corr_consumer,
                            tOtO_staged,
                            cO_staged,
                        ),
                        scale_softmax_log2,
                    )
                    mma_corr_consumer, s_corr_consumer = self.correction_step(
                        Int32(0),
                        (s_corr_consumer, sCorrDelta),
                        (
                            mma_corr_consumer,
                            tOtO_staged,
                            cO_staged,
                        ),
                        scale_softmax_log2,
                    )
                if (n_block_steps & Int32(1)) == Int32(0):
                    mma_corr_consumer, s_corr1_consumer = self.correction_step(
                        Int32(1),
                        (s_corr1_consumer, sCorrDelta),
                        (
                            mma_corr_consumer,
                            tOtO_staged,
                            cO_staged,
                        ),
                        scale_softmax_log2,
                    )
                if cutlass.const_expr(self.push_merge):
                    # Push staging lives in the dead raw staging ring.
                    push_stage_base = cute.recast_ptr(sKP_storage, dtype=Float32)
                    push_stage_b_base = None
                    if cutlass.const_expr(self.bulk_mailbox):
                        # Bulk-push staging of columns 128..191: the dead Q
                        # tile, clear of the final statistics in its tail.
                        push_stage_b_base = cute.recast_ptr(sQO_storage, dtype=Float32)
                    if cutlass.const_expr(self.lone_rank_store):
                        if active_splits_for_cta == Int32(1):
                            # The only active rank holds the whole row: normalize
                            # O once and store it through the sO slabs (Q is dead
                            # after the final QK; the final stats in the second
                            # slab's tail are read before its first write).
                            mma_corr_consumer, sum_consumer = self.merge_epilog(
                                scale_softmax_log2,
                                (sum_consumer, sFinalStats),
                                (
                                    mma_corr_consumer,
                                    sO,
                                    tma_atom_O,
                                    mO_tma_qdl,
                                    tOtO_staged,
                                    tiled_mma_pv,
                                ),
                                (global_q, head_kv_coord, warp_idx, head_group_for_cta),
                            )
                            # Keep the slabs resident until the bulk stores have
                            # read them.
                            if warp_idx == Int32(self.correction_warp_ids[0]):
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            self.epilog_barrier.arrive_and_wait()
                        else:
                            mma_corr_consumer, sum_consumer = self.push_partial_epilog(
                                (
                                    scale_softmax_log2,
                                    sum_consumer,
                                    sFinalStats,
                                ),
                                (
                                    mma_corr_consumer,
                                    tOtO_staged,
                                    tiled_mma_pv,
                                ),
                                (
                                    sPartialO,
                                    sPartialMax,
                                    split_ready_mbar_ptr,
                                    split_done_mbar_ptr,
                                    split_for_cta,
                                    active_splits_for_cta,
                                    push_stage_base,
                                    head_group_for_cta,
                                    push_stage_b_base,
                                    push_done_mbar_ptr,
                                ),
                            )
                    else:
                        mma_corr_consumer, sum_consumer = self.push_partial_epilog(
                            (
                                scale_softmax_log2,
                                sum_consumer,
                                sFinalStats,
                            ),
                            (
                                mma_corr_consumer,
                                tOtO_staged,
                                tiled_mma_pv,
                            ),
                            (
                                sPartialO,
                                sPartialMax,
                                split_ready_mbar_ptr,
                                split_done_mbar_ptr,
                                split_for_cta,
                                active_splits_for_cta,
                                push_stage_base,
                                head_group_for_cta,
                                push_stage_b_base,
                                push_done_mbar_ptr,
                            ),
                        )

        if cutlass.const_expr(self.push_merge):
            if cutlass.const_expr(self.lone_rank_store):
                # Owners reduce their heads from the local mailbox; idle ranks
                # take part because head ownership is fixed per rank.  A single
                # active rank already stored the row.
                if active_splits_for_cta != Int32(1):
                    self.push_split_reduce(
                        sPartialO,
                        sPartialMax,
                        mO_qdl,
                        global_q_for_cta,
                        split_for_cta,
                        active_splits_for_cta,
                        scale_softmax_log2,
                        split_ready_mbar_ptr,
                        head_group_for_cta,
                        push_done_mbar_ptr,
                    )
            else:
                # Owners reduce their heads from the local mailbox; idle ranks
                # take part because head ownership is fixed per rank.
                self.push_split_reduce(
                    sPartialO,
                    sPartialMax,
                    mO_qdl,
                    global_q_for_cta,
                    split_for_cta,
                    active_splits_for_cta,
                    scale_softmax_log2,
                    split_ready_mbar_ptr,
                    head_group_for_cta,
                    push_done_mbar_ptr,
                )

        return

    @cute.jit
    def _acquire_kv_issue_stage(
        self,
        tma_pipeline,
        producer_state,
    ):
        tma_pipeline.sync_object_empty.wait(
            producer_state.index,
            producer_state.phase,
        )
        tma_pipeline.sync_object_full.arrive(
            producer_state.index,
            tma_pipeline.producer_mask,
        )
        stage_index = producer_state.index
        tma_bar_ptr = tma_pipeline.sync_object_full.get_barrier(stage_index)
        producer_state.advance()
        return stage_index, tma_bar_ptr, producer_state

    @cute.jit
    def _staged_page(
        self,
        sPageRow,
        mPageTable: cute.Tensor,
        table_row: Int32,
        logical_block: Int32,
        dead: cutlass.Boolean,
    ) -> Int32:
        """Physical page of ``logical_block`` (page_table[0][0] when dead)."""
        page_idx = logical_block >> Int32(3)
        physical_page = Int32(0)
        if cutlass.const_expr(self.pt_smem_stage):
            pt_count = cutlass.min(
                Int32(cute.size(mPageTable, mode=[1])),
                Int32(self.pt_stage_entries - 1),
            )
            pt_slot = page_idx
            if dead:
                pt_slot = Int32(self.pt_stage_entries - 1)
            if dead or page_idx < pt_count:
                physical_page = sPageRow[pt_slot]
            else:
                physical_page = mPageTable[table_row, page_idx]
        else:
            physical_page = mPageTable[table_row, page_idx]
        return physical_page

    @cute.jit
    def issue_kv_block_parallel(
        self,
        block_b: Int32,
        global_q: Int32,
        split_idx: Int32,
        tma_atom_KP,
        mKP_kdl,
        mKS_raw,
        mQ_raw,
        sKP_tma,
        sKS_tma,
        topk_len: Int32,
        rTopkRow: cute.Tensor,
        mPageTable: cute.Tensor,
        batch_id: Int32,
        local_valid: Int32,
        scale_page_units: Int32,
        staging_pipeline,
        block_in_cluster_coord_vmnk,
        cluster_layout_vmnk,
        sPageRow,
    ):
        """Issue sparse block ``block_b`` of the fresh-stage steps (split-4/8).

        The step/block resolution is load_loop_tma's: lane 8*s+b holds block
        b of local step s (reordered step zero first, dead entries re-stage
        block 0 of page_table[0][0]).  This warp issues only block
        ``block_b``'s packed TMA box and its scale copy into each of the
        first ``parallel_issue_steps`` steps' fresh staging stages (stage s,
        first phase), completing bytes on that stage's full barrier.  The
        load warp arms the barriers' transaction counts.
        """
        lane_idx = cute.arch.lane_idx()
        step_begin, n_block_steps, _ = self._get_step_partition(
            topk_len,
            split_idx,
            self.max_splits,
        )
        total_steps = self._get_n_block_steps(topk_len)
        step_lane = lane_idx >> Int32(3)
        global_step = step_begin + step_lane
        source_step = global_step - Int32(1)
        if global_step == Int32(0):
            source_step = total_steps - Int32(1)
        source_entry = source_step * Int32(self.gather_blocks_per_tile) + (
            lane_idx & Int32(self.gather_blocks_per_tile - 1)
        )
        holder = (source_entry >> Int32(2)) & Int32(self.threads_per_warp - 1)
        entry_v0 = cute.arch.shuffle_sync(rTopkRow[0], offset=holder)
        entry_v1 = cute.arch.shuffle_sync(rTopkRow[1], offset=holder)
        entry_v2 = cute.arch.shuffle_sync(rTopkRow[2], offset=holder)
        entry_v3 = cute.arch.shuffle_sync(rTopkRow[3], offset=holder)
        entry_comp = source_entry & Int32(3)
        logical_block = entry_v0
        if entry_comp == Int32(1):
            logical_block = entry_v1
        if entry_comp == Int32(2):
            logical_block = entry_v2
        if entry_comp == Int32(3):
            logical_block = entry_v3
        table_row = batch_id
        if source_entry >= topk_len:
            table_row = Int32(0)
            logical_block = Int32(0)
        kv_block = Int32(0)
        if step_lane < n_block_steps:
            if (lane_idx & Int32(self.gather_blocks_per_tile - 1)) == block_b:
                physical_page = self._staged_page(
                    sPageRow,
                    mPageTable,
                    table_row,
                    logical_block,
                    source_entry >= topk_len,
                )
                kv_block = physical_page * Int32(8) + (logical_block & Int32(7))
        scale_block_bytes = self.tma_sparse_block_size * self.scale_groups_per_token
        scale_units = self._raw_block_units(
            scale_page_units, kv_block, scale_block_bytes
        )
        kv_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        gKP = cute.flat_divide(
            mKP_kdl,
            (self.tma_sparse_block_size, self.packed_bytes_per_token),
        )
        tKPsKP, tKPgKP = cute.nvgpu.cpasync.tma_partition(
            tma_atom_KP,
            block_in_cluster_coord_vmnk[1],
            kv_cta_layout,
            cute.group_modes(sKP_tma, 0, 2),
            cute.group_modes(gKP, 0, 2),
        )
        for step_s in cutlass.range_constexpr(self.parallel_issue_steps):
            if Int32(step_s) < n_block_steps:
                staging_barrier = staging_pipeline.sync_object_full.get_barrier(
                    Int32(step_s)
                )
                owner_lane = Int32(step_s * self.gather_blocks_per_tile) + block_b
                seg_kv_block = cute.arch.make_warp_uniform(
                    cute.arch.shuffle_sync(kv_block, offset=owner_lane)
                )
                cute.copy(
                    tma_atom_KP,
                    tKPgKP[None, seg_kv_block, Int32(0)],
                    tKPsKP[None, (Int32(step_s), block_b)],
                    tma_bar_ptr=staging_barrier,
                )
                if lane_idx == owner_lane:
                    if cutlass.const_expr(step_s == 0):
                        self._issue_step0_scales(
                            self._raw_block_ptr(mKS_raw, scale_units),
                            sKS_tma[None, None, (Int32(0), block_b)].iterator,
                            staging_barrier,
                            self._step0_scale_bytes(
                                source_entry, topk_len, local_valid
                            ),
                            mQ_raw.iterator
                            + Int64(global_q)
                            * Int64(self.qhead_per_kvhead * self.head_dim),
                        )
                    else:
                        cpasync_bulk_g2s(
                            self._raw_block_ptr(mKS_raw, scale_units),
                            sKS_tma[None, None, (Int32(step_s), block_b)].iterator,
                            staging_barrier,
                            scale_block_bytes,
                        )

    @cute.jit
    def load_loop_tma(
        self,
        global_q: Int32,
        split_idx: Int32,
        thr_mma_qk,
        tma_atom_Q,
        tma_atom_KP,
        mQ_qdl,
        mQ_raw,
        mKP_kdl,
        mKS_raw,
        sQ,
        sKP_tma,
        sKS_tma,
        topk_len: Int32,
        rTopkRow: cute.Tensor,
        mTopkIndices: cute.Tensor,
        mPageTable: cute.Tensor,
        batch_id: Int32,
        local_valid: Int32,
        scale_page_units: Int32,
        load_q_producer,
        staging_pipeline,
        block_in_cluster_coord_vmnk,
        cluster_layout_vmnk,
    ):
        staging_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.kv_staging_stages,
        )
        head_kv_coord = Int32(0)
        lane_idx = cute.arch.lane_idx()
        # The whole split train holds at most topk_capacity/8/max_splits
        # steps (2 for split-8, 4 for split-4), so lane 8*s+b owns block b of
        # local step s.  The TopK row already sits in this warp's registers
        # (one 16 B vector per lane, loaded together with topk_length), so
        # every step's physical ids resolve with one page-table hop and the
        # whole train's raw-KV copies are issued back to back.  Step zero is
        # the reordered local step: the final source step moves to target
        # zero and every preceding source step shifts right by one.
        step_begin, n_block_steps, _ = self._get_step_partition(
            topk_len,
            split_idx,
            self.max_splits,
        )
        total_steps = self._get_n_block_steps(topk_len)
        max_steps: cutlass.Constexpr[int] = (
            self.topk_capacity // self.gather_blocks_per_tile
        ) // self.max_splits
        # The load warp resolves and issues the ring-wrapping steps the
        # softmax warps leave (split-2 steps 4-7; none on split-4/8).  Lane
        # 8*s+b holds block b of local step lw_base + s, so the warp covers
        # the last four steps of the train.
        load_warp_issues: cutlass.Constexpr[bool] = (
            max_steps > self.parallel_issue_steps
        )
        lw_base: cutlass.Constexpr[int] = max(max_steps - 4, 0)
        assert lw_base <= self.parallel_issue_steps
        if cutlass.const_expr(load_warp_issues):
            step_lane = (lane_idx >> Int32(3)) + Int32(lw_base)
            global_step = step_begin + step_lane
            source_step = global_step - Int32(1)
            if global_step == Int32(0):
                source_step = total_steps - Int32(1)
            source_entry = source_step * Int32(self.gather_blocks_per_tile) + (
                lane_idx & Int32(self.gather_blocks_per_tile - 1)
            )
            holder = (source_entry >> Int32(2)) & Int32(self.threads_per_warp - 1)
            entry_v0 = cute.arch.shuffle_sync(rTopkRow[0], offset=holder)
            entry_v1 = cute.arch.shuffle_sync(rTopkRow[1], offset=holder)
            entry_v2 = cute.arch.shuffle_sync(rTopkRow[2], offset=holder)
            entry_v3 = cute.arch.shuffle_sync(rTopkRow[3], offset=holder)
            entry_comp = source_entry & Int32(3)
            logical_block = entry_v0
            if entry_comp == Int32(1):
                logical_block = entry_v1
            if entry_comp == Int32(2):
                logical_block = entry_v2
            if entry_comp == Int32(3):
                logical_block = entry_v3
            # Page-table hop for every step at once.  Dead entries of the partial
            # final step (and empty rows) stage block 0 of the plan's first page,
            # a page the step references that every CTA shares (L2-resident);
            # the step-zero mask excludes it.
            table_row = batch_id
            if source_entry >= topk_len:
                table_row = Int32(0)
                logical_block = Int32(0)
            kv_block = Int32(0)
            if step_lane < n_block_steps:
                physical_page = mPageTable[table_row, logical_block >> Int32(3)]
                kv_block = physical_page * Int32(8) + (logical_block & Int32(7))
            # The scale block's offset next to the gather (16-byte units), so the
            # step loop only moves one 32-bit word per copy.
            scale_block_bytes = self.tma_sparse_block_size * self.scale_groups_per_token
            scale_units = self._raw_block_units(
                scale_page_units, kv_block, scale_block_bytes
            )
        if cutlass.const_expr(self.early_q_tma):
            # The Q TMA was issued right after the PDL wait (kernel body);
            # account for its single stage so the producer tail stays exact.
            for _q_subtile in cutlass.range_constexpr(self.q_data_stages):
                load_q_producer.advance()
        else:
            # Partition Q while the page-table reads are in flight and issue its
            # TMA right away: Q does not depend on TopK.
            q_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
            )
            # (bM, bK, loopM, loopK, loopL)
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
            # ((atom_v, rest_v), RestK)
            tQgQ = tQgQ_qdl[
                None,
                Int32(0),
                None,
                ((global_q, head_kv_coord), Int32(0)),
            ]
            for q_subtile in cutlass.range(self.q_data_stages, unroll=1):
                k128_q_handle = load_q_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_Q,
                    tQgQ[None, q_subtile],
                    tQsQ[None, k128_q_handle.index],
                    tma_bar_ptr=k128_q_handle.barrier,
                )
        if cutlass.const_expr(load_warp_issues):
            kv_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
            )
            # (16 tokens, 128 B, (block in page, page)) or, for contiguous pages,
            # (16 tokens, 128 B, block): a physical block id page * 8 + block
            # indexes the rest mode directly.
            gKP = cute.flat_divide(
                mKP_kdl,
                (self.tma_sparse_block_size, self.packed_bytes_per_token),
            )
            tKPsKP, tKPgKP = cute.nvgpu.cpasync.tma_partition(
                tma_atom_KP,
                block_in_cluster_coord_vmnk[1],
                kv_cta_layout,
                cute.group_modes(sKP_tma, 0, 2),
                cute.group_modes(gKP, 0, 2),
            )
        for step_s in cutlass.range_constexpr(max_steps):
            if Int32(step_s) < n_block_steps:
                if cutlass.const_expr(step_s < self.parallel_issue_steps):
                    _, _, staging_producer_state = self._acquire_kv_issue_stage(
                        staging_pipeline,
                        staging_producer_state,
                    )
                else:
                    # A ring-wrapping step: wait for its stage's release,
                    # then issue its copies here (step_s > 0).
                    staging_stage, staging_barrier, staging_producer_state = (
                        self._acquire_kv_issue_stage(
                            staging_pipeline,
                            staging_producer_state,
                        )
                    )
                    for tma_segment in cutlass.range_constexpr(
                        self.tma_blocks_per_tile
                    ):
                        seg_kv_block = cute.arch.make_warp_uniform(
                            cute.arch.shuffle_sync(
                                kv_block,
                                offset=Int32(
                                    (step_s - lw_base) * self.gather_blocks_per_tile
                                    + tma_segment
                                ),
                            )
                        )
                        cute.copy(
                            tma_atom_KP,
                            tKPgKP[None, seg_kv_block, Int32(0)],
                            tKPsKP[None, (staging_stage, Int32(tma_segment))],
                            tma_bar_ptr=staging_barrier,
                        )
                    # Lane 8 * step + b copies block b's scales.
                    scale_lane = lane_idx & Int32(self.tma_blocks_per_tile - 1)
                    if step_lane == Int32(step_s):
                        cpasync_bulk_g2s(
                            self._raw_block_ptr(mKS_raw, scale_units),
                            sKS_tma[None, None, (staging_stage, scale_lane)].iterator,
                            staging_barrier,
                            scale_block_bytes,
                        )
        for _ in cutlass.range_constexpr(self.kv_staging_stages):
            staging_pipeline.sync_object_empty.wait(
                staging_producer_state.index,
                staging_producer_state.phase,
            )
            staging_producer_state.advance()
        load_q_producer.tail()

    @cute.jit
    def load_loop_bulk(
        self,
        global_q: Int32,
        split_idx: Int32,
        thr_mma_qk,
        tma_atom_Q,
        mQ_qdl,
        mQ_raw,
        mKP_raw,
        mKS_raw,
        sQ,
        sKP_tma,
        sKS_tma,
        sSparseKvMeta,
        topk_len: Int32,
        mTopkIndices: cute.Tensor,
        mPageTable: cute.Tensor,
        batch_id: Int32,
        local_valid: Int32,
        kv_page_units: Int32,
        scale_page_units: Int32,
        topk_prefetch_consumer,
        load_q_producer,
        staging_pipeline,
        staging_producer_state,
        block_in_cluster_coord_vmnk,
        cluster_layout_vmnk,
    ):
        """Issue one persistent work tile's Q and raw-KV stages through 1-D bulk copies.

        The lead warp issues stage zero and Q. Both load warps consume the
        page plan and issue alternating remaining stages. Each advances the
        same ring cursor, including skipped stages, across work tiles.
        ``batch_id`` and ``local_valid`` identify the request and its live
        local-block tokens.
        """
        loader_slot = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - Int32(
            self.load_warp_id
        )
        step_begin, n_block_steps, _ = self._get_step_partition(
            topk_len, split_idx, self.max_splits
        )
        if loader_slot == Int32(0):
            head_kv_coord = Int32(0)
            lane_idx = cute.arch.lane_idx()
            # Step-zero metadata hop 1: issue the topk-entry global reads before
            # the Q TMA partitioning math so their DRAM latency hides under it;
            # hop 2 (the page-table gather) runs after the Q copies are in flight.
            # Step zero is the reordered local step: the final source step moves
            # to target zero and every preceding source step shifts right by one.
            step_begin, n_block_steps, _ = self._get_step_partition(
                topk_len,
                split_idx,
                self.max_splits,
            )
            total_steps = self._get_n_block_steps(topk_len)
            source_step0 = (
                total_steps - Int32(1)
                if step_begin == Int32(0)
                else step_begin - Int32(1)
            )
            source_entry0 = source_step0 * Int32(self.gather_blocks_per_tile) + lane_idx
            logical_block0 = Int32(0)
            if lane_idx < Int32(self.gather_blocks_per_tile):
                if source_entry0 < topk_len:
                    logical_block0 = mTopkIndices[
                        head_kv_coord, global_q, source_entry0
                    ]
            # Partition Q while the hop-1 reads are in flight.  Its producer
            # acquire/copy loop is issued after direct raw-KV stage zero below.
            q_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
            )
            # (bM, bK, loopM, loopK, loopL)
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
            # ((atom_v, rest_v), RestK)
            tQgQ = tQgQ_qdl[
                None,
                Int32(0),
                None,
                ((global_q, head_kv_coord), Int32(0)),
            ]
            # Step-zero metadata hop 2: page-table gather on the hop-1 values.
            # Keep the eight physical ids in registers: stage zero consumes them
            # exactly once, so a shared-memory publish/fence/reread is unnecessary.
            # Dead entries of the partial final step (and empty rows) load
            # nothing (see the stage-zero copies below).
            kv_block0 = Int32(0)
            if lane_idx < Int32(self.gather_blocks_per_tile):
                if source_entry0 < topk_len:
                    physical_page = mPageTable[batch_id, logical_block0 >> Int32(3)]
                    kv_block0 = physical_page * Int32(8) + (logical_block0 & Int32(7))
            # Step zero issues packed blocks from lanes 0..7 and their scales
            # from lanes 8..15. Broadcast each owner lane's register id to its
            # paired scale lane instead of a shared-memory publish/reread.
            block_lane0 = lane_idx & Int32(self.tma_blocks_per_tile - 1)
            kv_block0 = cute.arch.shuffle_sync(kv_block0, offset=block_lane0)
            packed_lane0 = lane_idx
            staging_stage, staging_barrier, staging_producer_state = (
                self._acquire_kv_issue_stage(
                    staging_pipeline,
                    staging_producer_state,
                )
            )
            # Issue packed values before scales; both transfers complete the
            # same raw-stage transaction barrier.
            packed_block_bytes = (
                self.tma_sparse_block_size * self.packed_bytes_per_token
            )
            if lane_idx < Int32(self.tma_blocks_per_tile):
                # A dead entry's packed slot keeps stale E2M1 bytes (always
                # finite) and completes its bytes without a copy.
                if source_entry0 < topk_len:
                    cpasync_bulk_g2s(
                        self._raw_block_ptr(
                            mKP_raw,
                            self._raw_block_units(
                                kv_page_units, kv_block0, packed_block_bytes
                            ),
                        ),
                        sKP_tma[None, None, (staging_stage, packed_lane0)].iterator,
                        staging_barrier,
                        packed_block_bytes,
                        cache_hint=self.raw_kv_cache_hint,
                    )
                else:
                    _mbar_complete_tx(staging_barrier, Int32(packed_block_bytes))
            scale_block_bytes = self.tma_sparse_block_size * self.scale_groups_per_token
            if lane_idx >= Int32(self.tma_blocks_per_tile) and lane_idx < Int32(
                2 * self.tma_blocks_per_tile
            ):
                self._issue_step0_scales(
                    self._raw_block_ptr(
                        mKS_raw,
                        self._raw_block_units(
                            scale_page_units, kv_block0, scale_block_bytes
                        ),
                    ),
                    sKS_tma[None, None, (staging_stage, block_lane0)].iterator,
                    staging_barrier,
                    self._step0_scale_bytes(
                        source_step0 * Int32(self.gather_blocks_per_tile) + block_lane0,
                        topk_len,
                        local_valid,
                    ),
                    mQ_raw.iterator
                    + Int64(global_q) * Int64(self.qhead_per_kvhead * self.head_dim),
                )

            # Raw KV stage zero is now in flight before a q-stage producer
            # acquire can block, so dequant can start while the load warp issues
            # Q plus the remaining bootstrap raw stages.
            for q_subtile in cutlass.range(self.q_data_stages, unroll=1):
                k128_q_handle = load_q_producer.acquire_and_advance()
                # A persistent CTA is the only reader of its Q row: stream it L2
                # evict-first so it does not displace KV blocks that the
                # request's other query rows gather concurrently.
                cute.copy(
                    tma_atom_Q,
                    tQgQ[None, q_subtile],
                    tQsQ[None, k128_q_handle.index],
                    tma_bar_ptr=k128_q_handle.barrier,
                    cache_policy=Int64(STREAM_L2_EVICT_FIRST),
                )
        else:
            # Keep both producers' global ring cursors identical across rows.
            staging_producer_state.advance()

        meta_handle = topk_prefetch_consumer.wait_and_advance()
        cute.arch.fence_view_async_shared()
        for step in cutlass.range(
            self.load_bootstrap_steps, n_block_steps, 1, unroll=1
        ):
            if (step & Int32(1)) == loader_slot:
                global_step = step_begin + step
                staging_stage, staging_barrier, staging_producer_state = (
                    self._acquire_kv_issue_stage(
                        staging_pipeline,
                        staging_producer_state,
                    )
                )
                self._load_sparse_stage(
                    mKP_raw,
                    mKS_raw,
                    kv_page_units,
                    scale_page_units,
                    sKP_tma,
                    sKS_tma,
                    sSparseKvMeta,
                    global_step,
                    staging_stage,
                    staging_barrier,
                )
            else:
                staging_producer_state.advance()
        meta_handle.release()
        return (
            staging_producer_state,
            topk_prefetch_consumer,
            load_q_producer,
        )

    @cute.jit
    def dequant_loop(
        self,
        split_idx: Int32,
        topk_len: Int32,
        sKP: cute.Tensor,
        sKS: cute.Tensor,
        sK_dequant: cute.Tensor,
        staging_consumer,
        load_k_producer,
        producer_tail: cutlass.Constexpr[bool] = True,
        kv_half_mbar_ptr=None,
    ):
        """Convert each staged 128-token step into the E4M3 SW64 K stage.

        The four persistent converters each own four passes; the first two
        also publish the page plan. The XOR schedule maps block b and K64
        chunk c of pass p to token p^b: the 16 passes cover every (row, chunk)
        exactly once. Padded raw addresses keep packed LDS.128 and scale
        loads bank-conflict free. Split variants retain their contiguous
        task distribution and optional assisting correction warps.
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = cute.arch.lane_idx()
        dequant_warp = warp_idx - Int32(self.dequant_warp_ids[0])
        if cutlass.const_expr(self.dequant_schedule == "xor_pipelined"):
            pass_base = dequant_warp * Int32(4)
            task_passes = Int32(4)
        elif cutlass.const_expr(len(self.dequant_assist_warp_ids) > 0):
            # Sixteen 32-task passes over ten warps, four per SMSP: slots 0-5
            # are warps 14-19 and slots 6-9 the correction warps 8-11; slots
            # 0, 1, 8, 9 convert one pass and the others two.
            slot = dequant_warp
            if warp_idx < Int32(self.dequant_warp_ids[0]):
                slot = warp_idx - Int32(2)
            pass_start = slot
            task_passes = Int32(2)
            if slot >= Int32(2):
                pass_start = cutlass.min(slot * Int32(2) - Int32(2), Int32(15))
            if slot < Int32(2):
                task_passes = Int32(1)
            if slot >= Int32(8):
                task_passes = Int32(1)
            task_base = pass_start * Int32(self.threads_per_warp)
        else:
            task_base = Int32(4 * self.threads_per_warp) + (
                dequant_warp - Int32(2)
            ) * Int32(3 * self.threads_per_warp)
            task_passes = Int32(3)
            if dequant_warp < Int32(2):
                task_base = dequant_warp * Int32(2 * self.threads_per_warp)
                task_passes = Int32(2)
        _, n_block_steps, _ = self._get_step_partition(
            topk_len,
            split_idx,
            self.max_splits,
        )
        if cutlass.const_expr(self.dequant_schedule == "contiguous_pipelined"):
            rPackedLo = cute.make_rmem_tensor((16,), Uint8)
            rPackedLoWords = cute.recast_tensor(rPackedLo, Int32)
            rPackedHi = cute.make_rmem_tensor((16,), Uint8)
            rPackedHiWords = cute.recast_tensor(rPackedHi, Int32)
            # Alternate scale registers so task i+1 can be fetched while task i's
            # high half is still executing the exact conversion sequence.
            rScale0 = cute.make_rmem_tensor((4,), Uint8)
            rScale0Words = cute.recast_tensor(rScale0, Int32)
            rScale1 = cute.make_rmem_tensor((4,), Uint8)
            rScale1Words = cute.recast_tensor(rScale1, Int32)
            for _step in cutlass.range(n_block_steps, unroll=1):
                staging_handle = staging_consumer.wait_and_advance()

                # Prime the first task before waiting for a reusable E4M3 stage.
                task0 = task_base + lane_idx
                row0 = task0 >> Int32(2)
                chunk = task0 & Int32(3)
                # Successive tasks of a warp: eight rows on (same chunk), or,
                # under the half gate, the same row two K64 chunks on.
                task_row_step = 8
                task_chunk_step = 0
                if cutlass.const_expr(self.dequant_half_gate):
                    # Slot s converts pass s first (chunks 0-1 for s < 8,
                    # chunks 2-3 of rows 0-31 for s = 8, 9), then pass s + 8
                    # (chunks 2-3 of rows 16s..16s+15).  Pass p holds rows
                    # 16 (p & 7) .. + 15 and chunks 2 (p >> 3) + {0, 1}; each
                    # quarter-warp takes rows {r, r+1, r+4, r+5} x two chunks,
                    # so the SW128 packed loads and the skewed SW64 stores
                    # stay bank-conflict free.
                    task_row_step = 0
                    task_chunk_step = 2
                    row0 = (
                        (slot & Int32(7)) * Int32(16)
                        + ((lane_idx >> Int32(1)) & Int32(1))
                        + (((lane_idx >> Int32(3)) & Int32(1)) << Int32(1))
                        + (((lane_idx >> Int32(2)) & Int32(1)) << Int32(2))
                        + (((lane_idx >> Int32(4)) & Int32(1)) << Int32(3))
                    )
                    chunk = (slot >> Int32(3)) * Int32(2) + (lane_idx & Int32(1))
                cute.autovec_copy(
                    sKP[
                        row0,
                        ((None, 0), chunk),
                        staging_handle.index,
                    ],
                    rPackedLo,
                )
                cute.autovec_copy(
                    sKP[
                        row0,
                        ((None, 1), chunk),
                        staging_handle.index,
                    ],
                    rPackedHi,
                )
                cute.autovec_copy(
                    sKS[row0, (None, chunk), staging_handle.index],
                    rScale0,
                )
                if cutlass.const_expr(len(self.dequant_assist_warp_ids) > 0):
                    # A one-pass warp holds its whole task in registers now.
                    if task_passes == Int32(1):
                        cute.arch.sync_warp()
                        staging_handle.release()
                kv_handle = load_k_producer.acquire_and_advance()
                for task_iter in cutlass.range_constexpr(3):
                    if Int32(task_iter) < task_passes:
                        row = row0 + Int32(task_iter * task_row_step)
                        chunk_t = chunk + Int32(task_iter * task_chunk_step)
                        current_scale_words = (
                            rScale0Words if task_iter % 2 == 0 else rScale1Words
                        )
                        dst0 = sK_dequant[
                            row,
                            (None, Int32(0), chunk_t),
                            kv_handle.index,
                        ]
                        physical_store_base = _sw64_physical_store_base(dst0.iterator)
                        _dequant_group32_store(
                            physical_store_base,
                            rPackedLoWords[0],
                            rPackedLoWords[1],
                            rPackedLoWords[2],
                            rPackedLoWords[3],
                            current_scale_words[0],
                            scale_high_half=False,
                        )

                        # Put task i+1's low half and scale load behind the current
                        # low-half conversion, overlapping them with the high-half
                        # conversion that follows.
                        if Int32(task_iter + 1) < task_passes:
                            next_row = row0 + Int32((task_iter + 1) * task_row_step)
                            next_chunk = chunk + Int32(
                                (task_iter + 1) * task_chunk_step
                            )
                            next_scale = rScale1 if task_iter % 2 == 0 else rScale0
                            cute.autovec_copy(
                                sKP[
                                    next_row,
                                    ((None, 0), next_chunk),
                                    staging_handle.index,
                                ],
                                rPackedLo,
                            )
                            cute.autovec_copy(
                                sKS[
                                    next_row,
                                    (None, next_chunk),
                                    staging_handle.index,
                                ],
                                next_scale,
                            )

                        _dequant_group32_store(
                            physical_store_base ^ Int32(32),
                            rPackedHiWords[0],
                            rPackedHiWords[1],
                            rPackedHiWords[2],
                            rPackedHiWords[3],
                            current_scale_words[0],
                            scale_high_half=True,
                        )

                        if Int32(task_iter + 1) < task_passes:
                            next_row = row0 + Int32((task_iter + 1) * task_row_step)
                            next_chunk = chunk + Int32(
                                (task_iter + 1) * task_chunk_step
                            )
                            cute.autovec_copy(
                                sKP[
                                    next_row,
                                    ((None, 1), next_chunk),
                                    staging_handle.index,
                                ],
                                rPackedHi,
                            )
                            # The raw stage is reusable after every lane has loaded
                            # the final task; its exact conversion uses registers.
                            if Int32(task_iter + 2) == task_passes:
                                cute.arch.sync_warp()
                                staging_handle.release()
                        if cutlass.const_expr(
                            self.dequant_half_gate and task_iter == 0
                        ):
                            # Slots 0-7 just finished their K64 chunk 0-1 task:
                            # publish it (async-proxy visible) on the half gate.
                            if slot < Int32(self.dequant_half_gate_warps):
                                cute.arch.fence_view_async_shared()
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive(
                                        kv_half_mbar_ptr + kv_handle.index
                                    )
                # Generic-proxy stores must be visible to the async proxy (UMMA)
                # before the stage is published.
                cute.arch.fence_view_async_shared()
                kv_handle.commit()
        else:
            rPackedLo = cute.make_rmem_tensor((16,), Uint8)
            rPackedLoWords = cute.recast_tensor(rPackedLo, Int32)
            rPackedHi = cute.make_rmem_tensor((16,), Uint8)
            rPackedHiWords = cute.recast_tensor(rPackedHi, Int32)
            # Double-buffer the four scale bytes so the next task's scale LDS can
            # issue before the current high-half conversion consumes its scale.
            rScale0 = cute.make_rmem_tensor((4,), Uint8)
            rScale0Words = cute.recast_tensor(rScale0, Int32)
            rScale1 = cute.make_rmem_tensor((4,), Uint8)
            rScale1Words = cute.recast_tensor(rScale1, Int32)
            for _step in cutlass.range(n_block_steps, unroll=1):
                staging_handle = staging_consumer.wait_and_advance()
                block = lane_idx & Int32(self.tma_blocks_per_tile - 1)
                chunk = lane_idx >> Int32(3)

                # Prime task zero. The packed LDS instructions start before the
                # scale LDS because they carry the longer dependency chain.
                pass_id = pass_base
                token = pass_id ^ block
                row = (block << Int32(4)) + token
                cute.autovec_copy(
                    sKP[
                        (token, block),
                        ((None, 0), chunk),
                        staging_handle.index,
                    ],
                    rPackedLo,
                )
                cute.autovec_copy(
                    sKP[
                        (token, block),
                        ((None, 1), chunk),
                        staging_handle.index,
                    ],
                    rPackedHi,
                )
                cute.autovec_copy(
                    sKS[row, (None, chunk), staging_handle.index],
                    rScale0,
                )
                # Prime the first raw task before waiting for a reusable E4M3
                # destination stage. The synchronous LDS results remain in
                # registers while the destination-ring acquire is outstanding.
                kv_handle = load_k_producer.acquire_and_advance()
                for task_iter in cutlass.range_constexpr(4):
                    if Int32(task_iter) < task_passes:
                        pass_id = pass_base + Int32(task_iter)
                        token = pass_id ^ block
                        row = (block << Int32(4)) + token
                        current_scale_words = (
                            rScale0Words if task_iter % 2 == 0 else rScale1Words
                        )
                        dst0 = sK_dequant[
                            row,
                            (None, Int32(0), chunk),
                            kv_handle.index,
                        ]
                        physical_store_base = _sw64_physical_store_base(dst0.iterator)
                        _dequant_group32_store(
                            physical_store_base,
                            rPackedLoWords[0],
                            rPackedLoWords[1],
                            rPackedLoWords[2],
                            rPackedLoWords[3],
                            current_scale_words[0],
                            scale_high_half=False,
                        )

                        # These next-task loads are independent of the current
                        # high half. Their scoreboard latency overlaps its exact
                        # packed conversion and E4M3 store sequence.
                        if Int32(task_iter + 1) < task_passes:
                            next_pass_id = pass_base + Int32(task_iter + 1)
                            next_token = next_pass_id ^ block
                            next_row = (block << Int32(4)) + next_token
                            next_scale = rScale1 if task_iter % 2 == 0 else rScale0
                            cute.autovec_copy(
                                sKP[
                                    (next_token, block),
                                    ((None, 0), chunk),
                                    staging_handle.index,
                                ],
                                rPackedLo,
                            )
                            cute.autovec_copy(
                                sKS[
                                    next_row,
                                    (None, chunk),
                                    staging_handle.index,
                                ],
                                next_scale,
                            )

                        _dequant_group32_store(
                            physical_store_base ^ Int32(32),
                            rPackedHiWords[0],
                            rPackedHiWords[1],
                            rPackedHiWords[2],
                            rPackedHiWords[3],
                            current_scale_words[0],
                            scale_high_half=True,
                        )

                        if Int32(task_iter + 1) < task_passes:
                            next_pass_id = pass_base + Int32(task_iter + 1)
                            next_token = next_pass_id ^ block
                            cute.autovec_copy(
                                sKP[
                                    (next_token, block),
                                    ((None, 1), chunk),
                                    staging_handle.index,
                                ],
                                rPackedHi,
                            )
                            # Once the final task's packed halves and scales are
                            # resident in registers, the raw TMA slot can be
                            # recycled while that task is converted.  The warp
                            # rendezvous keeps the task transition warp-uniform;
                            # every reader releases its own accesses below.
                            if Int32(task_iter + 2) == task_passes:
                                cute.arch.sync_warp()
                                staging_handle.release()
                # Generic-proxy stores must be visible to the async proxy (UMMA)
                # before the stage is published.
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                kv_handle.commit()
        if cutlass.const_expr(not self.persistent and producer_tail):
            load_k_producer.tail()
        return staging_consumer, load_k_producer

    @cute.jit
    def correction_step(
        self,
        stage_par: Int32,
        stats_args: Tuple,
        o_args: Tuple,
        scale_softmax_log2: Float32,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineConsumer]:
        # Per-step correction: read this step's chain-max delta and rescale
        # the shared O only when the lazy chain actually moved (vote-guarded
        # — a no-op almost every step by construction).
        (s_corr_consumer_s, sCorrDelta) = stats_args
        (mma_o_consumer, tOtO_staged, cO_staged) = o_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx & Int32(
            self.threads_per_warp * len(self.correction_warp_ids) - 1
        )

        stats_handle = s_corr_consumer_s.wait_and_advance()
        stat_delta = sCorrDelta[stage_par, stats_handle.index, thread_idx]
        stats_handle.release()
        stats_equal = stat_delta == Float32(0.0)
        # Lazy rebase makes delta == 0 the common case. Decide that
        # before issuing EX2; only a warp containing a real excursion
        # computes per-row scales.  Mixed warps still compute scale=1
        # for identity rows, leaving those rows unchanged.
        warp_all_equal = cute.arch.vote_all_sync(stats_equal)
        scale = Float32(1.0)
        if not warp_all_equal:
            scale = cute.math.exp2(
                scale_softmax_log2 * stat_delta,
                fastmath=True,
            )
        # A single mma_corr stage enforces PV(i)-vs-rescale(i) ordering, which
        # keeps the online numerator update bit-exact.
        o_handle = mma_o_consumer.wait_and_advance()
        # Lazy rebase commonly leaves the maximum unchanged; exp2(0) == 1.0
        # exactly, and skipping the identity RMW is bit-exact.
        if not warp_all_equal:
            self.rescale_o_rmw(scale, thread_idx, tOtO_staged, cO_staged, self.epi_tile)
        o_handle.release()
        return mma_o_consumer, s_corr_consumer_s

    @cute.jit
    def push_partial_epilog(
        self,
        sum_args: Tuple,
        o_args: Tuple,
        push_args: Tuple,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineConsumer]:
        """Split-2/4/8 source side: push the FP32 partial into the owners' mailboxes."""
        (scale_softmax_log2, sum_consumer, sFinalStats) = sum_args
        (mma_o_consumer, tOtO_staged, tiled_mma_pv) = o_args
        (
            sPartialO,
            sPartialMax,
            recv_mbar_ptr,
            ready_mbar_ptr,
            split_idx,
            active_splits,
            stage_base,
            head_group,
            stage_b_base,
            push_done_mbar_ptr,
        ) = push_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx & Int32(
            self.threads_per_warp * len(self.correction_warp_ids) - 1
        )
        sum_consumer.wait_and_advance()
        cute.arch.fence_view_async_shared()
        m0 = sFinalStats[0, thread_idx, 0]
        s0 = sFinalStats[0, thread_idx, 1]
        m1 = sFinalStats[1, thread_idx, 0]
        s1 = sFinalStats[1, thread_idx, 1]
        row_max = cute.arch.fmax(m0, m1)
        w0 = cute.math.exp2(scale_softmax_log2 * (m0 - row_max), fastmath=True)
        w1 = cute.math.exp2(scale_softmax_log2 * (m1 - row_max), fastmath=True)
        total = w0 * s0 + w1 * s1
        total = total if total == total else Float32(0.0)

        o_handle = mma_o_consumer.wait_and_advance()
        # The final PV has retired, so this CTA's K/V ring (the mailbox the
        # peers push into) is dead: report readiness to every active source.
        if thread_idx < Int32(self.threads_per_warp):
            ready_lane = cute.arch.lane_idx()
            if ready_lane < active_splits:
                if ready_lane == split_idx:
                    arrive_cluster_barrier(ready_mbar_ptr)
                else:
                    arrive_cluster_barrier(ready_mbar_ptr, ready_lane)
        corr_tile_size: cutlass.Constexpr[int] = self.epilog_tmem_load_repetition
        half_corr_tiles: cutlass.Constexpr[int] = self.mma_tiler_pv[1] // corr_tile_size
        epi_subtile = (self.o_tma_tile[0], corr_tile_size)
        thr_mma_pv = tiled_mma_pv.get_slice(0)
        cO_full = cute.make_identity_tensor(self.o_full_tile)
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
        heads_per_rank: cutlass.Constexpr[int] = self.push_heads_per_rank
        group_heads: cutlass.Constexpr[int] = self.group_heads
        # Row within this cluster's head band (rows of other bands are never
        # pushed: their warps skip the push below).
        row_in_group = row_idx
        if cutlass.const_expr(self.head_groups > 1):
            row_in_group = row_idx & Int32(group_heads - 1)
        dest_rank = row_in_group // Int32(heads_per_rank)
        dest_row = split_idx * Int32(heads_per_rank) + (
            row_in_group - dest_rank * Int32(heads_per_rank)
        )
        remote_stats = _mapa_shared_cluster(
            (sPartialMax.iterator + dest_row * Int32(2)).toint(),
            dest_rank,
        )
        # The (max, sum) pair rides with phase A (gate 0).
        remote_mbar = _mapa_shared_cluster(recv_mbar_ptr.toint(), dest_rank)
        # A TMEM row load leaves one head row per lane, so pushing straight
        # from registers would scatter 16 B packets over the cluster network.
        # The one-band split-8 warps transpose columns 0..127 of their 32 rows
        # through dead staging memory at stage_base (row pitch skewed by four
        # words: conflict-free) and push whole 512 B row segments per warp
        # instruction; head bands and split-8 columns 128..191 stage each
        # owner's rows contiguously for bulk copies instead.
        lane = cute.arch.lane_idx()
        warp_in_group = thread_idx >> Int32(5)
        stage_pitch: cutlass.Constexpr[int] = 128 + 4
        warp_stage = stage_base + warp_in_group * Int32(32 * stage_pitch)
        lead_tiles: cutlass.Constexpr[int] = 128 // corr_tile_size
        source_tiles: cutlass.Constexpr[int] = self.head_dim_v // corr_tile_size
        own_warp = (
            head_group * Int32(group_heads) + split_idx * Int32(heads_per_rank)
        ) >> Int32(5)
        # Warps holding rows of this cluster's head band push them.
        push_warp = True
        if cutlass.const_expr(self.head_groups > 1):
            push_warp = (warp_in_group * Int32(32)) // Int32(group_heads) == head_group
        if cutlass.const_expr(self.bulk_push):
            bk_row_a_bytes: cutlass.Constexpr[int] = 128 * 4
            bk_row_b_bytes: cutlass.Constexpr[int] = (self.head_dim_v - 128) * 4
            bk_owner_a_bytes: cutlass.Constexpr[int] = heads_per_rank * bk_row_a_bytes
            bk_owner_b_bytes: cutlass.Constexpr[int] = heads_per_rank * bk_row_b_bytes
            bk_chunks_per_tile: cutlass.Constexpr[int] = corr_tile_size // 4
            bk_head = row_in_group - dest_rank * Int32(heads_per_rank)
            bk_key = row_in_group & Int32(7)
            # Remote owners take staging slots in rank order, skipping this
            # rank; this rank's own rows go straight to its local mailbox.
            bk_slot = dest_rank
            if dest_rank > split_idx:
                bk_slot = dest_rank - Int32(1)
            bk_mbox = sPartialO.iterator.toint()
            bk_mbox_b = bk_mbox + Int32(self.bulk_push_region_b_floats * 4)
            bk_src_a = stage_base.toint() + bk_slot * Int32(bk_owner_a_bytes)
            bk_src_b = stage_b_base.toint() + bk_slot * Int32(bk_owner_b_bytes)
            bk_row_base_a = bk_src_a + bk_head * Int32(bk_row_a_bytes)
            bk_row_base_b = bk_src_b + bk_head * Int32(bk_row_b_bytes)
            bk_mbox_row = split_idx * Int32(heads_per_rank) + bk_head
            if dest_rank == split_idx:
                bk_row_base_a = bk_mbox + bk_mbox_row * Int32(bk_row_a_bytes)
                bk_row_base_b = bk_mbox_b + bk_mbox_row * Int32(bk_row_b_bytes)
            for bk_i in cutlass.range_constexpr(source_tiles):
                bk_iter_pv: cutlass.Constexpr[int] = bk_i // half_corr_tiles
                bk_inner_i: cutlass.Constexpr[int] = bk_i - bk_iter_pv * half_corr_tiles
                if push_warp:
                    bk_tOtO_iter = tOtO_staged[(None, None), 0, 0, bk_iter_pv]
                    bk_tOtO_iter_epi = cute.logical_divide(
                        bk_tOtO_iter, cute.make_layout(epi_subtile)
                    )
                    bk_tOtO_t2r = thr_tmem_load.partition_S(
                        bk_tOtO_iter_epi[(None, None), None]
                    )
                    bk_frg = cute.make_rmem_tensor(
                        tOcO[None, 0, 0, bk_i].shape,
                        self.pv_acc_dtype,
                    )
                    cute.copy(
                        tiled_tmem_load,
                        bk_tOtO_t2r[None, 0, 0, bk_inner_i],
                        bk_frg,
                    )
                    for bk_k in cutlass.range_constexpr(bk_chunks_per_tile):
                        if cutlass.const_expr(bk_i < lead_tiles):
                            bk_chunk = Int32(bk_i * bk_chunks_per_tile + bk_k) ^ bk_key
                            bk_addr = bk_row_base_a + bk_chunk * Int32(16)
                        else:
                            bk_chunk = (
                                Int32((bk_i - lead_tiles) * bk_chunks_per_tile + bk_k)
                                ^ bk_key
                            )
                            bk_addr = bk_row_base_b + bk_chunk * Int32(16)
                        _st_shared_v4_f32(
                            bk_addr,
                            bk_frg[bk_k * 4 + 0],
                            bk_frg[bk_k * 4 + 1],
                            bk_frg[bk_k * 4 + 2],
                            bk_frg[bk_k * 4 + 3],
                        )
                if cutlass.const_expr(
                    bk_i == lead_tiles - 1 or bk_i == source_tiles - 1
                ):
                    bk_phase: cutlass.Constexpr[int] = (
                        0 if bk_i == lead_tiles - 1 else 1
                    )
                    if push_warp:
                        # The staged rows become visible to the bulk copies'
                        # async-proxy reads.
                        _fence_proxy_async_shared_cta()
                        if cutlass.const_expr(bk_phase == 0):
                            # The first push waits until every owner's mailbox
                            # (its dead K/V ring) is free.
                            _mbar_wait_cluster_acquire(ready_mbar_ptr.toint(), Int32(0))
                        cute.arch.sync_warp()
                        if dest_rank != split_idx:
                            if bk_head == Int32(0):
                                # One copy per remote owner and phase: this
                                # source's rows of the owner's heads.
                                if cutlass.const_expr(bk_phase == 0):
                                    _bulk_copy_s2cluster(
                                        _mapa_shared_cluster(
                                            bk_mbox
                                            + split_idx * Int32(bk_owner_a_bytes),
                                            dest_rank,
                                        ),
                                        bk_src_a,
                                        Int32(bk_owner_a_bytes),
                                        remote_mbar,
                                    )
                                else:
                                    _bulk_copy_s2cluster(
                                        _mapa_shared_cluster(
                                            bk_mbox_b
                                            + split_idx * Int32(bk_owner_b_bytes),
                                            dest_rank,
                                        ),
                                        bk_src_b,
                                        Int32(bk_owner_b_bytes),
                                        _mapa_shared_cluster(
                                            (recv_mbar_ptr + 1).toint(), dest_rank
                                        ),
                                    )
                        if cutlass.const_expr(bk_phase == 0):
                            # Phase A closes with the statistics; adjacent heads
                            # share an owner and a 16 B-aligned stats slot pair,
                            # so even lanes push both heads' (max, sum).
                            bk_pair_max = cute.arch.shuffle_sync_bfly(row_max, offset=1)
                            bk_pair_total = cute.arch.shuffle_sync_bfly(total, offset=1)
                            if dest_rank == split_idx:
                                bk_rOwnStats = cute.make_rmem_tensor((2,), Float32)
                                bk_rOwnStats[0] = row_max
                                bk_rOwnStats[1] = total
                                cute.autovec_copy(
                                    bk_rOwnStats,
                                    cute.make_tensor(
                                        (
                                            sPartialMax.iterator + dest_row * Int32(2)
                                        ).align(8),
                                        cute.make_layout((2,)),
                                    ),
                                )
                            else:
                                if (lane & Int32(1)) == Int32(0):
                                    _st_async_v4_f32(
                                        remote_stats,
                                        row_max,
                                        total,
                                        bk_pair_max,
                                        bk_pair_total,
                                        remote_mbar,
                                    )
                        # Every lane has stored its own rows of the phase; the
                        # warp holding this rank's own rows publishes them.
                        cute.arch.sync_warp()
                        if warp_in_group >= own_warp:
                            if warp_in_group < own_warp + Int32(self.push_own_warps):
                                cute.arch.mbarrier_arrive(recv_mbar_ptr + bk_phase)
        if cutlass.const_expr(self.lane_major_mailbox):
            lm_blocks_per_tile: cutlass.Constexpr[int] = corr_tile_size // 4
            lm_col_blocks: cutlass.Constexpr[int] = self.head_dim_v // 4
            lm_head_in_rank = row_in_group - dest_rank * Int32(heads_per_rank)
            lm_slot_base = split_idx * Int32(lm_col_blocks)
            lm_push_local = dest_rank == split_idx
            lm_remote_mailbox = _mapa_shared_cluster(
                sPartialO.iterator.toint(), dest_rank
            )
            lm_remote_mbar_b = _mapa_shared_cluster(
                (recv_mbar_ptr + 1).toint(), dest_rank
            )
            for lm_source_i in cutlass.range_constexpr(source_tiles):
                lm_iter_pv: cutlass.Constexpr[int] = lm_source_i // half_corr_tiles
                lm_inner_i: cutlass.Constexpr[int] = (
                    lm_source_i - lm_iter_pv * half_corr_tiles
                )
                lm_tOtO_iter = tOtO_staged[(None, None), 0, 0, lm_iter_pv]
                lm_tOtO_iter_epi = cute.logical_divide(
                    lm_tOtO_iter, cute.make_layout(epi_subtile)
                )
                lm_tOtO_t2r = thr_tmem_load.partition_S(
                    lm_tOtO_iter_epi[(None, None), None]
                )
                lm_tOrO_frg = cute.make_rmem_tensor(
                    tOcO[None, 0, 0, lm_source_i].shape,
                    self.pv_acc_dtype,
                )
                cute.copy(
                    tiled_tmem_load,
                    lm_tOtO_t2r[None, 0, 0, lm_inner_i],
                    lm_tOrO_frg,
                )
                if cutlass.const_expr(lm_source_i == 0):
                    # The first push waits until every owner's mailbox (its
                    # dead K/V ring) is free; the first TMEM load (this CTA's
                    # own retired O) overlaps that wait.
                    _mbar_wait_cluster_acquire(ready_mbar_ptr.toint(), Int32(0))
                for lm_blk in cutlass.range_constexpr(lm_blocks_per_tile):
                    lm_cb: cutlass.Constexpr[int] = (
                        lm_source_i * lm_blocks_per_tile + lm_blk
                    )
                    lm_slot = (lm_slot_base + Int32(lm_cb)) * Int32(heads_per_rank) + (
                        lm_head_in_rank ^ Int32(lm_cb & 7)
                    )
                    lm_rOwn4 = cute.make_rmem_tensor((4,), Float32)
                    for lm_e in cutlass.range_constexpr(4):
                        lm_rOwn4[lm_e] = lm_tOrO_frg[lm_blk * 4 + lm_e]
                    if lm_push_local:
                        # This rank's own rows never leave the SM.
                        cute.autovec_copy(
                            lm_rOwn4,
                            cute.make_tensor(
                                (sPartialO.iterator + lm_slot * Int32(4)).align(16),
                                cute.make_layout((4,)),
                            ),
                        )
                    else:
                        _st_async_v4_f32(
                            lm_remote_mailbox + lm_slot * Int32(16),
                            lm_rOwn4[0],
                            lm_rOwn4[1],
                            lm_rOwn4[2],
                            lm_rOwn4[3],
                            remote_mbar if lm_cb < 128 // 4 else lm_remote_mbar_b,
                        )
                if cutlass.const_expr(lm_source_i == lead_tiles - 1):
                    # Phase A closes with the statistics, so owners can derive
                    # the merge scales and reduce columns 0..127 while this CTA
                    # still pushes columns 128..191.  Adjacent heads share an
                    # owner and a 16 B-aligned stats lm_slot pair, so even lanes
                    # push both heads' (max, sum) in one 16 B store.
                    lm_pair_max = cute.arch.shuffle_sync_bfly(row_max, offset=1)
                    lm_pair_total = cute.arch.shuffle_sync_bfly(total, offset=1)
                    if dest_rank == split_idx:
                        lm_rOwnStats = cute.make_rmem_tensor((2,), Float32)
                        lm_rOwnStats[0] = row_max
                        lm_rOwnStats[1] = total
                        cute.autovec_copy(
                            lm_rOwnStats,
                            cute.make_tensor(
                                (sPartialMax.iterator + dest_row * Int32(2)).align(8),
                                cute.make_layout((2,)),
                            ),
                        )
                    else:
                        if (lane & Int32(1)) == Int32(0):
                            _st_async_v4_f32(
                                remote_stats,
                                row_max,
                                total,
                                lm_pair_max,
                                lm_pair_total,
                                remote_mbar,
                            )
                if cutlass.const_expr(
                    lm_source_i == lead_tiles - 1 or lm_source_i == source_tiles - 1
                ):
                    # Every lane has stored its own rows of the phase; each warp
                    # holding this rank's own rows publishes it with one local
                    # arrival.
                    lm_phase_gate: cutlass.Constexpr[int] = (
                        0 if lm_source_i == lead_tiles - 1 else 1
                    )
                    cute.arch.sync_warp()
                    if warp_in_group >= own_warp:
                        if warp_in_group < own_warp + Int32(self.push_own_warps):
                            cute.arch.mbarrier_arrive(recv_mbar_ptr + lm_phase_gate)
        if cutlass.const_expr(self.bulk_push_b):
            # Phase B rows of each remote owner, staged contiguously for one
            # bulk copy (see bulk_push); own rows go to the mailbox.
            pb_owner_b_bytes: cutlass.Constexpr[int] = heads_per_rank * (
                (self.head_dim_v - 128) * 4
            )
            pb_head = row_in_group - dest_rank * Int32(heads_per_rank)
            pb_key = row_in_group & Int32(7)
            pb_slot = dest_rank
            if dest_rank > split_idx:
                pb_slot = dest_rank - Int32(1)
            pb_mbox_a = sPartialO.iterator.toint()
            pb_mbox_b = pb_mbox_a + Int32(self.bulk_push_region_b_floats * 4)
            pb_src_b = stage_b_base.toint() + pb_slot * Int32(pb_owner_b_bytes)
            pb_row_base_b = pb_src_b + pb_head * Int32((self.head_dim_v - 128) * 4)
            if dest_rank == split_idx:
                pb_row_base_b = pb_mbox_b + (
                    split_idx * Int32(heads_per_rank) + pb_head
                ) * Int32((self.head_dim_v - 128) * 4)
            for half in cutlass.range_constexpr(2):
                if push_warp:
                    tile_begin: cutlass.Constexpr[int] = 0 if half == 0 else lead_tiles
                    tile_end: cutlass.Constexpr[int] = (
                        lead_tiles if half == 0 else source_tiles
                    )
                    for source_i in cutlass.range_constexpr(tile_begin, tile_end):
                        iter_pv: cutlass.Constexpr[int] = source_i // half_corr_tiles
                        inner_i: cutlass.Constexpr[int] = (
                            source_i - iter_pv * half_corr_tiles
                        )
                        tOtO_iter = tOtO_staged[(None, None), 0, 0, iter_pv]
                        tOtO_iter_epi = cute.logical_divide(
                            tOtO_iter, cute.make_layout(epi_subtile)
                        )
                        tOtO_t2r = thr_tmem_load.partition_S(
                            tOtO_iter_epi[(None, None), None]
                        )
                        tOrO_frg = cute.make_rmem_tensor(
                            tOcO[None, 0, 0, source_i].shape,
                            self.pv_acc_dtype,
                        )
                        cute.copy(
                            tiled_tmem_load,
                            tOtO_t2r[None, 0, 0, inner_i],
                            tOrO_frg,
                        )
                        if cutlass.const_expr(half == 1):
                            for pb_k in cutlass.range_constexpr(corr_tile_size // 4):
                                pb_chunk = (
                                    Int32(
                                        (source_i - tile_begin) * (corr_tile_size // 4)
                                        + pb_k
                                    )
                                    ^ pb_key
                                )
                                _st_shared_v4_f32(
                                    pb_row_base_b + pb_chunk * Int32(16),
                                    tOrO_frg[pb_k * 4 + 0],
                                    tOrO_frg[pb_k * 4 + 1],
                                    tOrO_frg[pb_k * 4 + 2],
                                    tOrO_frg[pb_k * 4 + 3],
                                )
                        else:
                            sStageRow = cute.make_tensor(
                                (
                                    warp_stage
                                    + lane * Int32(stage_pitch)
                                    + Int32((source_i - tile_begin) * corr_tile_size)
                                ).align(16),
                                cute.make_layout((corr_tile_size,)),
                            )
                            cute.autovec_copy(tOrO_frg, sStageRow)
                    if cutlass.const_expr(half == 1):
                        # The staged rows become visible to the bulk copies'
                        # async-proxy reads.
                        _fence_proxy_async_shared_cta()
                    if cutlass.const_expr(half == 0):
                        # The first push waits until every owner's mailbox is dead;
                        # the staging stores above overlap that rendezvous.
                        _mbar_wait_cluster_acquire(ready_mbar_ptr.toint(), Int32(0))
                    cute.arch.sync_warp()
                    if cutlass.const_expr(half == 1):
                        if dest_rank != split_idx:
                            if pb_head == Int32(0):
                                _bulk_copy_s2cluster(
                                    _mapa_shared_cluster(
                                        pb_mbox_b + split_idx * Int32(pb_owner_b_bytes),
                                        dest_rank,
                                    ),
                                    pb_src_b,
                                    Int32(pb_owner_b_bytes),
                                    _mapa_shared_cluster(
                                        (recv_mbar_ptr + 1).toint(), dest_rank
                                    ),
                                )
                    if cutlass.const_expr(half == 0):
                        # A warp's 32 rows split into owner groups of H rows with
                        # one destination rank each: resolve the rank and its
                        # region A rows once per group, then keep `push_batch`
                        # staging loads in flight ahead of their stores (one
                        # serialized LDS -> store round trip per issue otherwise
                        # dominates the push).  Each issue moves one head's
                        # 512 B row segment, lane = chunk at lane ^ (head & 7).
                        group_rows: cutlass.Constexpr[int] = min(32, heads_per_rank)
                        push_batch: cutlass.Constexpr[int] = min(4, group_rows)
                        for grp in cutlass.range_constexpr(32 // group_rows):
                            # Odd source ranks visit the warp's two owner groups in
                            # the opposite order, so every owner's ingress takes
                            # half the sources' packets at any time instead of
                            # half the owners idling while the other half drain
                            # all seven sources.
                            bp_grp = Int32(grp)
                            if cutlass.const_expr(32 // group_rows == 2):
                                bp_grp = Int32(grp) ^ (split_idx & Int32(1))
                            bp_grp_row0 = warp_in_group * Int32(32) + bp_grp * Int32(
                                group_rows
                            )
                            bp_seg_rank = bp_grp_row0 // Int32(heads_per_rank)
                            bp_seg_row0 = split_idx * Int32(heads_per_rank) + (
                                bp_grp_row0 - bp_seg_rank * Int32(heads_per_rank)
                            )
                            bp_seg_mbar = _mapa_shared_cluster(
                                recv_mbar_ptr.toint(), bp_seg_rank
                            )
                            # Region A rows (512 B) of this group's heads.
                            bp_rowa_local = (
                                sPartialO.iterator.toint() + bp_seg_row0 * Int32(512)
                            )
                            bp_rowa_remote = _mapa_shared_cluster(
                                bp_rowa_local, bp_seg_rank
                            )
                            for b in cutlass.range_constexpr(0, group_rows, push_batch):
                                bp_rStages = [
                                    cute.make_rmem_tensor((4,), Float32)
                                    for _ in range(push_batch)
                                ]
                                for gi in cutlass.range_constexpr(push_batch):
                                    bp_sStageSeg = cute.make_tensor(
                                        (
                                            warp_stage
                                            + (
                                                bp_grp * Int32(group_rows)
                                                + Int32(b + gi)
                                            )
                                            * Int32(stage_pitch)
                                            + lane * Int32(4)
                                        ).align(16),
                                        cute.make_layout((4,)),
                                    )
                                    cute.autovec_copy(bp_sStageSeg, bp_rStages[gi])
                                if bp_seg_rank == split_idx:
                                    # This rank's own rows never leave the SM.
                                    for gi in cutlass.range_constexpr(push_batch):
                                        _st_shared_v4_f32(
                                            bp_rowa_local
                                            + Int32((b + gi) * 512)
                                            + (
                                                lane
                                                ^ (
                                                    (bp_grp_row0 + Int32(b + gi))
                                                    & Int32(7)
                                                )
                                            )
                                            * Int32(16),
                                            bp_rStages[gi][0],
                                            bp_rStages[gi][1],
                                            bp_rStages[gi][2],
                                            bp_rStages[gi][3],
                                        )
                                else:
                                    for gi in cutlass.range_constexpr(push_batch):
                                        _st_async_v4_f32(
                                            bp_rowa_remote
                                            + Int32((b + gi) * 512)
                                            + (
                                                lane
                                                ^ (
                                                    (bp_grp_row0 + Int32(b + gi))
                                                    & Int32(7)
                                                )
                                            )
                                            * Int32(16),
                                            bp_rStages[gi][0],
                                            bp_rStages[gi][1],
                                            bp_rStages[gi][2],
                                            bp_rStages[gi][3],
                                            bp_seg_mbar,
                                        )
                    if cutlass.const_expr(half == 0):
                        # Phase A closes with the statistics, so owners can derive the
                        # merge scales and reduce columns 0..127 while this CTA still
                        # stages and pushes columns 128..191.  Adjacent heads share
                        # an owner and a 16 B-aligned stats slot pair, so even lanes
                        # push both heads' (max, sum) in one 16 B store.
                        pair_max = cute.arch.shuffle_sync_bfly(row_max, offset=1)
                        pair_total = cute.arch.shuffle_sync_bfly(total, offset=1)
                        if dest_rank == split_idx:
                            rOwnStats = cute.make_rmem_tensor((2,), Float32)
                            rOwnStats[0] = row_max
                            rOwnStats[1] = total
                            cute.autovec_copy(
                                rOwnStats,
                                cute.make_tensor(
                                    (sPartialMax.iterator + dest_row * Int32(2)).align(
                                        8
                                    ),
                                    cute.make_layout((2,)),
                                ),
                            )
                        else:
                            if (lane & Int32(1)) == Int32(0):
                                _st_async_v4_f32(
                                    remote_stats,
                                    row_max,
                                    total,
                                    pair_max,
                                    pair_total,
                                    remote_mbar,
                                )
                    # Every lane has stored its own rows of the phase (phase B
                    # stages into its own region, so the phase A staging rows are
                    # never overwritten); each warp holding this rank's own rows
                    # then publishes the phase with one arrival per thread.
                    cute.arch.sync_warp()
                    if warp_in_group >= own_warp:
                        if warp_in_group < own_warp + Int32(self.push_own_warps):
                            cute.arch.mbarrier_arrive(recv_mbar_ptr + half)
        cute.arch.fence_view_async_tmem_load()
        o_handle.release()
        if cutlass.const_expr(self.bulk_mailbox):
            # The bulk copies read this CTA's staging until they complete:
            # stay resident until every owner has acknowledged its receipt.
            _mbar_wait_cluster_acquire(push_done_mbar_ptr.toint(), Int32(0))
        return (mma_o_consumer, sum_consumer)

    @cute.jit
    def push_split_reduce(
        self,
        sPartialO: cute.Tensor,
        sPartialMax: cute.Tensor,
        mO: cute.Tensor,
        token_idx: Int32,
        split_idx: Int32,
        active_splits: Int32,
        softmax_scale_log2: Float32,
        recv_mbar_ptr: cute.Pointer,
        head_group: Int32,
        push_done_mbar_ptr,
    ) -> None:
        """Split-2/4/8 owner side: merge this rank's heads from its local mailbox.

        The FP32 merge order is fixed: a source-0 multiply, then FMAs of
        sources 1..A-1 in rank order.  Gate 0 (statistics + columns 0..127)
        and gate 1 (columns 128..191) complete separately; the per-head merge
        scales of phase A are reused for the trailing columns, so every output
        element sees the same arithmetic.
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = cute.arch.lane_idx()
        heads_per_rank: cutlass.Constexpr[int] = self.push_heads_per_rank
        col_blocks: cutlass.Constexpr[int] = self.head_dim_v // 4
        softmax_workers: cutlass.Constexpr[int] = len(self.softmax_warp_ids)
        # Narrow head bands (fewer heads per rank than softmax warps) merge on
        # the first heads_per_rank warps, one head each.
        slots: cutlass.Constexpr[int] = max(1, heads_per_rank // softmax_workers)
        if warp_idx < Int32(softmax_workers):
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            reduce_warp = True
            if cutlass.const_expr(heads_per_rank < softmax_workers):
                reduce_warp = warp_idx < Int32(heads_per_rank)
            if reduce_warp:
                _mbar_wait_cluster_acquire(recv_mbar_ptr.toint(), Int32(0))
                col4 = lane_idx * Int32(4)
                col2 = Int32(128) + lane_idx * Int32(2)
                # Every mailbox load of this warp's heads issues up front and
                # unpredicated (each address lies inside the mailbox; lane and
                # source indices are clamped to the cluster size), so the loads
                # overlap instead of serializing behind one branch per source.
                # Inactive sources and lanes are then discarded by selects, which
                # leaves the active sources' arithmetic and its order intact.
                stats_lane = cutlass.min(lane_idx, Int32(self.max_splits - 1))
                stats_active = lane_idx < active_splits
                # Neutral (max, sum) of an inactive lane, as f32 register values.
                rNeutral = cute.make_rmem_tensor((2,), Float32)
                rNeutral[0] = -Float32.inf
                rNeutral[1] = Float32(0.0)
                neutral_max = rNeutral[0]
                neutral_zero = rNeutral[1]
                rStatsAll = [cute.make_rmem_tensor((2,), Float32) for _ in range(slots)]
                rP4All = [
                    [
                        cute.make_rmem_tensor((4,), Float32)
                        for _ in range(self.max_splits)
                    ]
                    for _ in range(slots)
                ]
                for slot in cutlass.range_constexpr(slots):
                    local_head = warp_idx + Int32(slot * softmax_workers)
                    sStats = cute.make_tensor(
                        (
                            sPartialMax.iterator
                            + (stats_lane * Int32(heads_per_rank) + local_head)
                            * Int32(2)
                        ).align(8),
                        cute.make_layout((2,)),
                    )
                    cute.autovec_copy(sStats, rStatsAll[slot])
                    for peer in cutlass.range_constexpr(self.max_splits):
                        if cutlass.const_expr(self.lane_major_mailbox):
                            # Lane = column block cb of this head (see
                            # push_partial_epilog), XOR-swizzled by cb & 7.
                            mbox_off = (
                                (Int32(peer * col_blocks) + lane_idx)
                                * Int32(heads_per_rank)
                                + (local_head ^ (lane_idx & Int32(7)))
                            ) * Int32(4)
                        else:
                            # Region A row (peer, head): 32 chunks, chunk c at
                            # c ^ (in-band head & 7).
                            bk_key_a = (
                                split_idx * Int32(heads_per_rank) + local_head
                            ) & Int32(7)
                            mbox_off = (
                                (Int32(peer * heads_per_rank) + local_head) * Int32(32)
                                + (lane_idx ^ bk_key_a)
                            ) * Int32(4)
                        s4 = cute.make_tensor(
                            (sPartialO.iterator + mbox_off).align(16),
                            cute.make_layout((4,)),
                        )
                        cute.autovec_copy(s4, rP4All[slot][peer])
                saved_scale = [None] * slots
                saved_inv_sum = [None] * slots
                for slot in cutlass.range_constexpr(slots):
                    local_head = warp_idx + Int32(slot * softmax_workers)
                    head = (
                        head_group * Int32(self.group_heads)
                        + split_idx * Int32(heads_per_rank)
                        + local_head
                    )
                    rP4 = rP4All[slot]
                    item_max = Float32(
                        cutlass.select_(stats_active, rStatsAll[slot][0], neutral_max)
                    )
                    item_sum = Float32(
                        cutlass.select_(stats_active, rStatsAll[slot][1], neutral_zero)
                    )
                    final_max = cute.arch.warp_redux_sync(item_max, "fmax")
                    item_exp = cute.math.exp2(
                        (item_max - final_max) * softmax_scale_log2,
                        fastmath=True,
                    )
                    item_scale = Float32(
                        cutlass.select_(item_sum > Float32(0.0), item_exp, neutral_zero)
                    )
                    final_sum = cute.arch.warp_reduction_sum(
                        item_sum * item_scale,
                        threads_in_group=self.max_splits,
                    )
                    final_sum = cute.arch.shuffle_sync(final_sum, offset=0)
                    rAcc4 = cute.make_rmem_tensor((4,), Float32)
                    resid_scale0 = cute.arch.shuffle_sync(item_scale, offset=0)
                    rAcc4[0], rAcc4[1] = cute.arch.mul_packed_f32x2(
                        (rP4[0][0], rP4[0][1]),
                        (resid_scale0, resid_scale0),
                    )
                    rAcc4[2], rAcc4[3] = cute.arch.mul_packed_f32x2(
                        (rP4[0][2], rP4[0][3]),
                        (resid_scale0, resid_scale0),
                    )
                    for peer in cutlass.range_constexpr(1, self.max_splits):
                        merge_scale = cute.arch.shuffle_sync(item_scale, offset=peer)
                        peer_active = Int32(peer) < active_splits
                        acc0, acc1 = cute.arch.fma_packed_f32x2(
                            (rP4[peer][0], rP4[peer][1]),
                            (merge_scale, merge_scale),
                            (rAcc4[0], rAcc4[1]),
                        )
                        acc2, acc3 = cute.arch.fma_packed_f32x2(
                            (rP4[peer][2], rP4[peer][3]),
                            (merge_scale, merge_scale),
                            (rAcc4[2], rAcc4[3]),
                        )
                        rAcc4[0] = Float32(cutlass.select_(peer_active, acc0, rAcc4[0]))
                        rAcc4[1] = Float32(cutlass.select_(peer_active, acc1, rAcc4[1]))
                        rAcc4[2] = Float32(cutlass.select_(peer_active, acc2, rAcc4[2]))
                        rAcc4[3] = Float32(cutlass.select_(peer_active, acc3, rAcc4[3]))
                    inv_sum = (
                        cute.arch.rcp_approx(final_sum)
                        if final_sum > Float32(0.0)
                        else Float32(0.0)
                    )
                    saved_scale[slot] = item_scale
                    saved_inv_sum[slot] = inv_sum
                    rOutF4 = cute.make_rmem_tensor((4,), Float32)
                    rOutF4[0], rOutF4[1] = cute.arch.mul_packed_f32x2(
                        (rAcc4[0], rAcc4[1]), (inv_sum, inv_sum)
                    )
                    rOutF4[2], rOutF4[3] = cute.arch.mul_packed_f32x2(
                        (rAcc4[2], rAcc4[3]), (inv_sum, inv_sum)
                    )
                    rOutB4 = cute.make_rmem_tensor((4,), cutlass.BFloat16)
                    rOutB4.store(rOutF4.load().to(cutlass.BFloat16))
                    o_base = (token_idx * Int32(self.qhead_per_kvhead) + head) * Int32(
                        self.head_dim_v
                    )
                    gO4 = cute.make_tensor(
                        (mO.iterator + o_base + col4).align(8),
                        cute.make_layout((4,)),
                    )
                    cute.autovec_copy(rOutB4, gO4)
                # Phase B: columns 128..191 with the same per-head scales, again
                # with every mailbox load issued ahead of the merge chains.
                _mbar_wait_cluster_acquire((recv_mbar_ptr + 1).toint(), Int32(0))
                if cutlass.const_expr(self.bulk_mailbox):
                    # Both gates hold every active source's bytes: acknowledge
                    # the receipt so the sources may retire their staging.
                    if warp_idx == Int32(0):
                        if lane_idx < active_splits:
                            if lane_idx != split_idx:
                                arrive_cluster_barrier(push_done_mbar_ptr, lane_idx)
                rP2All = [
                    [
                        cute.make_rmem_tensor((2,), Float32)
                        for _ in range(self.max_splits)
                    ]
                    for _ in range(slots)
                ]
                for slot in cutlass.range_constexpr(slots):
                    local_head = warp_idx + Int32(slot * softmax_workers)
                    for peer in cutlass.range_constexpr(self.max_splits):
                        if cutlass.const_expr(self.lane_major_mailbox):
                            # Columns 128 + 2 * lane: block 32 + lane / 2,
                            # half lane & 1.
                            cb_b = Int32(128 // 4) + (lane_idx >> Int32(1))
                            mbox_off_b = (
                                (Int32(peer * col_blocks) + cb_b)
                                * Int32(heads_per_rank)
                                + (local_head ^ (cb_b & Int32(7)))
                            ) * Int32(4) + (lane_idx & Int32(1)) * Int32(2)
                        else:
                            # Region B row (peer, head): 16 chunks with the
                            # region A swizzle; lane pair -> chunk.
                            bk_key_b = (
                                split_idx * Int32(heads_per_rank) + local_head
                            ) & Int32(7)
                            mbox_off_b = (
                                Int32(self.bulk_push_region_b_floats)
                                + (
                                    (Int32(peer * heads_per_rank) + local_head)
                                    * Int32(16)
                                    + ((lane_idx >> Int32(1)) ^ bk_key_b)
                                )
                                * Int32(4)
                                + (lane_idx & Int32(1)) * Int32(2)
                            )
                        s2 = cute.make_tensor(
                            (sPartialO.iterator + mbox_off_b).align(8),
                            cute.make_layout((2,)),
                        )
                        cute.autovec_copy(s2, rP2All[slot][peer])
                for slot in cutlass.range_constexpr(slots):
                    local_head = warp_idx + Int32(slot * softmax_workers)
                    head = (
                        head_group * Int32(self.group_heads)
                        + split_idx * Int32(heads_per_rank)
                        + local_head
                    )
                    item_scale = saved_scale[slot]
                    inv_sum = saved_inv_sum[slot]
                    rP2 = rP2All[slot]
                    rAcc2 = cute.make_rmem_tensor((2,), Float32)
                    resid_scale0 = cute.arch.shuffle_sync(item_scale, offset=0)
                    rAcc2[0], rAcc2[1] = cute.arch.mul_packed_f32x2(
                        (rP2[0][0], rP2[0][1]),
                        (resid_scale0, resid_scale0),
                    )
                    for peer in cutlass.range_constexpr(1, self.max_splits):
                        merge_scale = cute.arch.shuffle_sync(item_scale, offset=peer)
                        peer_active = Int32(peer) < active_splits
                        acc0, acc1 = cute.arch.fma_packed_f32x2(
                            (rP2[peer][0], rP2[peer][1]),
                            (merge_scale, merge_scale),
                            (rAcc2[0], rAcc2[1]),
                        )
                        rAcc2[0] = Float32(cutlass.select_(peer_active, acc0, rAcc2[0]))
                        rAcc2[1] = Float32(cutlass.select_(peer_active, acc1, rAcc2[1]))
                    rOutF2 = cute.make_rmem_tensor((2,), Float32)
                    rOutF2[0], rOutF2[1] = cute.arch.mul_packed_f32x2(
                        (rAcc2[0], rAcc2[1]), (inv_sum, inv_sum)
                    )
                    rOutB2 = cute.make_rmem_tensor((2,), cutlass.BFloat16)
                    rOutB2.store(rOutF2.load().to(cutlass.BFloat16))
                    o_base = (token_idx * Int32(self.qhead_per_kvhead) + head) * Int32(
                        self.head_dim_v
                    )
                    gO2 = cute.make_tensor(
                        (mO.iterator + o_base + col2).align(4),
                        cute.make_layout((2,)),
                    )
                    cute.autovec_copy(rOutB2, gO2)

    @cute.jit
    def merge_epilog(
        self,
        scale_softmax_log2: Float32,
        sum_args: Tuple,
        o_args: Tuple,
        coord_args: Tuple,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineConsumer]:
        # Unit-end epilog: merge the two groups' final (m_g, sum_g),
        # normalize the shared O once, cast to the output dtype, and store it.
        # The chain is monotone, so O's final reference equals
        # max(m0, m1); total = sum0*exp2(scale*(m0-m)) + sum1*exp2(scale*(m1-m)).
        # The empty unit degenerates to total == 0 and an exact zero output.
        (sum_consumer, sFinalStats) = sum_args
        (
            mma_o_consumer,
            sO,
            tma_atom_O,
            mO_tma_qdl,
            tOtO_staged,
            tiled_mma_pv,
        ) = o_args
        (global_q, head_kv_coord, warp_idx, head_group) = coord_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx & Int32(
            self.threads_per_warp * len(self.correction_warp_ids) - 1
        )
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
        scale = 1.0 / total if not total_zero_or_nan else 0.0
        o_handle = mma_o_consumer.wait_and_advance()
        corr_tile_size: cutlass.Constexpr[int] = self.epilog_tmem_load_repetition
        epi_subtile = (self.o_tma_tile[0], corr_tile_size)
        thr_mma_pv = tiled_mma_pv.get_slice(0)
        cO_full = cute.make_identity_tensor(self.o_full_tile)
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
        panel_count: cutlass.Constexpr[int] = self.head_dim_v // self.o_tma_tile[1]
        gO_tiles = cute.local_tile(
            mO_tma_qdl[None, None, ((global_q, head_kv_coord), Int32(0))],
            self.o_tma_tile,
            (0, None),
        )
        store_o, _, _ = tma_get_copy_fn(
            tma_atom_O,
            0,
            cute.make_layout(1),
            sO,
            gO_tiles,
        )
        if cutlass.const_expr(self.lone_store_bands > 1):
            # Band g fills, publishes and stores only the panels p with
            # p % lone_store_bands == g, into slab (p // lone_store_bands):
            # at most two panels per band, so no slab is reused before the
            # caller's final drain, and a band never waits on the barriers of
            # panels it does not store.
            assert (
                panel_count + self.lone_store_bands - 1
            ) // self.lone_store_bands <= self.o_tma_stages
            for panel in cutlass.range_constexpr(panel_count):
                buffer: cutlass.Constexpr[int] = panel // self.lone_store_bands
                sO_mn = sO[None, None, buffer]
                sO_row = sO_mn[row_idx, None]
                sO_row_vec = cute.tiled_divide(sO_row, (elems_16b,))
                stores_panel = head_group == Int32(panel % self.lone_store_bands)
                if stores_panel:
                    self._merge_fill_panel(
                        panel,
                        sO_row_vec,
                        tOtO_staged,
                        thr_tmem_load,
                        tiled_tmem_load,
                        tOcO,
                        scale,
                    )
                if cutlass.const_expr(panel + 1 == panel_count):
                    cute.arch.fence_view_async_tmem_load()
                    o_handle.release()
                if stores_panel:
                    cute.arch.fence_view_async_shared()
                    self.epilog_barrier.arrive_and_wait()
                    if warp_idx == Int32(self.correction_warp_ids[0]):
                        # The output row is written once; stream it evict-first.
                        store_o(
                            src_idx=Int32(buffer),
                            dst_idx=Int32(panel),
                            cache_policy=Int64(STREAM_L2_EVICT_FIRST),
                        )
                        cute.arch.cp_async_bulk_commit_group()
        else:
            for panel in cutlass.range_constexpr(panel_count):
                buffer: cutlass.Constexpr[int] = panel % self.o_tma_stages
                sO_mn = sO[None, None, buffer]
                sO_row = sO_mn[row_idx, None]
                sO_row_vec = cute.tiled_divide(sO_row, (elems_16b,))
                self._merge_fill_panel(
                    panel,
                    sO_row_vec,
                    tOtO_staged,
                    thr_tmem_load,
                    tiled_tmem_load,
                    tOcO,
                    scale,
                )
                if cutlass.const_expr(panel + 1 == panel_count):
                    # Every O TMEM column of this tile is now drained into
                    # registers/sO; hand the accumulator back before the final
                    # panel's visibility fence, store barrier, and TMA drain so
                    # the next tile's PV0 can overwrite O concurrently.
                    cute.arch.fence_view_async_tmem_load()
                    o_handle.release()
                cute.arch.fence_view_async_shared()
                self.epilog_barrier.arrive_and_wait()
                if warp_idx == Int32(self.correction_warp_ids[0]):
                    # The output row is written once; stream it evict-first.
                    store_o(
                        src_idx=Int32(buffer),
                        dst_idx=Int32(panel),
                        cache_policy=Int64(STREAM_L2_EVICT_FIRST),
                    )
                    cute.arch.cp_async_bulk_commit_group()
                if cutlass.const_expr(panel + 1 >= self.o_tma_stages):
                    if warp_idx == Int32(self.correction_warp_ids[0]):
                        cute.arch.cp_async_bulk_wait_group(
                            self.o_tma_stages - 1, read=True
                        )
                    self.epilog_barrier.arrive_and_wait()
        return (mma_o_consumer, sum_consumer)

    @cute.jit
    def _merge_fill_panel(
        self,
        panel: cutlass.Constexpr[int],
        sO_row_vec: cute.Tensor,
        tOtO_staged: cute.Tensor,
        thr_tmem_load,
        tiled_tmem_load,
        tOcO: cute.Tensor,
        scale: Float32,
    ) -> None:
        """Normalize output panel ``panel`` of O from TMEM into its sO row."""
        corr_tile_size: cutlass.Constexpr[int] = self.epilog_tmem_load_repetition
        half_corr_tiles: cutlass.Constexpr[int] = self.mma_tiler_pv[1] // corr_tile_size
        epi_subtile = (self.o_tma_tile[0], corr_tile_size)
        elems_16b: cutlass.Constexpr[int] = 128 // self.o_dtype.width
        groups_per_tile: cutlass.Constexpr[int] = corr_tile_size // elems_16b
        chunks_per_panel: cutlass.Constexpr[int] = self.o_tma_tile[1] // corr_tile_size
        for panel_i in cutlass.range_constexpr(chunks_per_panel):
            source_i: cutlass.Constexpr[int] = panel * chunks_per_panel + panel_i
            iter_pv: cutlass.Constexpr[int] = source_i // half_corr_tiles
            inner_i: cutlass.Constexpr[int] = source_i - iter_pv * half_corr_tiles
            tOtO_iter = tOtO_staged[(None, None), 0, 0, iter_pv]
            tOtO_iter_epi = cute.logical_divide(
                tOtO_iter, cute.make_layout(epi_subtile)
            )
            tOtO_t2r = thr_tmem_load.partition_S(tOtO_iter_epi[(None, None), None])
            tOrO_frg = cute.make_rmem_tensor(
                tOcO[None, 0, 0, source_i].shape, self.pv_acc_dtype
            )
            cute.copy(
                tiled_tmem_load,
                tOtO_t2r[None, 0, 0, inner_i],
                tOrO_frg,
            )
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
                    sO_row_vec[
                        None,
                        Int32(panel_i * groups_per_tile + g),
                    ],
                )

    @cute.jit
    def _consume_relay(
        self,
        relay_in_consumer: pipeline.PipelineConsumer,
        sMaxRelay: cute.Tensor,
        other_wg,
    ) -> Tuple[Float32, pipeline.PipelineConsumer]:
        # Consume the other group's latest published running max.
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx & Int32(self.threads_per_warp * self.softmax_stats_warps - 1)
        relay_in_consumer.wait_and_advance()
        relayed = sMaxRelay[other_wg, thread_idx]
        return relayed, relay_in_consumer

    @cute.jit
    def softmax_role(
        self,
        wg,
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        context_args: Tuple,
    ) -> None:
        # Softmax group body: group wg owns S stage wg and the steps with
        # (step & 1) == wg. The global max chain is coupled through the relay
        # channels with exact chain adjacency: group 1 reads group 0's
        # same-trip publish, group 0 reads group 1's previous-trip publish,
        # so every step's stats carry (new(i-1), new(i)). Requires the kv16
        # bitmask path.
        (
            scale_softmax_log2,
            margin_score,
        ) = value_args
        (
            tStS,
            sMaxRelay,
            sCorrDelta,
            sFinalStats,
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
            thr_mma_qk,
            split_idx,
            topk_len_sm,
            local_valid_sm,
        ) = context_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx & Int32(self.threads_per_warp * self.softmax_stats_warps - 1)
        # The stats-ring acquire never sits on the critical chain — one
        # slot is always pre-acquired; each step commits the held slot at its
        # stats point and re-acquires AFTER the exp train.
        stats_handle = s_corr_producer.acquire_and_advance()
        # This CTA publishes one final-stat item. Pre-acquire its sole slot so
        # the immutable handle dominates the dynamic trip loop below; commit
        # remains after the final-stat stores and relay rendezvous.
        sum_handle = sum_producer.acquire_and_advance()

        rScoreMasks = self._local_score_mask(topk_len_sm, local_valid_sm, split_idx)
        _, local_steps, _ = self._get_step_partition(
            topk_len_sm, split_idx, self.max_splits
        )

        running = Float32(-3.4028234663852886e38)
        row_sum = Float32(0.0)
        # Real-typed priors for the names the group branches and the trip
        # loop carry: without a prior assignment the DSL can infer
        # None-typed loop yield args.
        relayed = Float32(-3.4028234663852886e38)
        g_base = Float32(-3.4028234663852886e38)

        # The load role publishes the split-local step count. It becomes
        # visible through QK0->S0 for WG0 and WG0's first relay for WG1.
        n_block_steps = Int32(1)
        trips = Int32(1)
        cS = cute.make_identity_tensor((self.mma_tiler_qk[0], self.mma_tiler_qk[1]))
        tScS = thr_mma_qk.partition_C(cS)

        if cutlass.const_expr(self.split_softmax_unified):
            # Both groups execute this one body (wg is a runtime value; group
            # wg's pipeline participants address its own barriers), and every
            # step of the train -- step zero included -- runs the same
            # softmax_step code copy: the reordered step zero's mask and the
            # first-step bookkeeping are runtime flags.  The second group's first
            # step therefore runs the code the first group has just fetched.
            if wg != Int32(0):
                # Chain prev for step 1 = group 0's step-0 publish. The
                # relay's release-acquire also makes the load warp's step-count
                # write visible here through group 0's S(0) wait.
                relayed, relay_in_consumer = self._consume_relay(
                    relay_in_consumer, sMaxRelay, 0
                )
                n_block_steps = local_steps
                trips = (n_block_steps + Int32(1)) >> Int32(1)

            # Group 0 enters at trip 0 with step zero (which always exists; its
            # step count becomes visible through S(0)); group 1 enters at trip 0
            # with step 1, whose relay it read above.
            trip_u = Int32(0)
            while trip_u < trips:
                step_u = Int32(2) * trip_u + wg
                if trip_u > Int32(0):
                    relayed, relay_in_consumer = self._consume_relay(
                        relay_in_consumer, sMaxRelay, Int32(1) - wg
                    )
                g_base = cute.arch.fmax(running, relayed)
                if step_u < n_block_steps:
                    # Group 0 always publishes (group 1 reads it the same trip);
                    # group 1 publishes for every trip but the last.
                    do_pub_u = Int32(1)
                    if wg != Int32(0):
                        if trip_u + Int32(1) >= trips:
                            do_pub_u = Int32(0)
                    first_rt = Int32(0)
                    mask_rt = Int32(0)
                    if step_u == Int32(0):
                        first_rt = Int32(1)
                        # Reordered step zero owns the final live local block
                        # only on split rank zero.
                        if split_idx == Int32(0):
                            mask_rt = Int32(1)
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self.softmax_step(
                        wg,
                        (
                            g_base,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            do_pub_u,
                        ),
                        (tStS, tScS, rScoreMasks, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        False,
                        False,
                        True,
                        (mask_rt, first_rt),
                    )
                    if cutlass.const_expr(self.publish_step0_stats):
                        stats_handle = s_corr_producer.acquire_and_advance()
                    else:
                        # Step 0 deliberately did not publish a correction
                        # token: retain the initially acquired slot-zero handle
                        # for global step 2 so producer and consumer cursors
                        # stay aligned without a dummy commit/wait/release round.
                        if first_rt == Int32(0):
                            stats_handle = s_corr_producer.acquire_and_advance()
                if wg == Int32(0):
                    if trip_u == Int32(0):
                        cute.arch.fence_view_async_shared()
                        n_block_steps = local_steps
                        trips = (n_block_steps + Int32(1)) >> Int32(1)
                trip_u += Int32(1)

        else:
            # Both groups execute this one body (wg is a runtime value; group
            # wg's pipeline participants address its own barriers), so the trip
            # loop below is a single code copy shared by the two groups.
            if wg == Int32(0):
                # Reordered step zero owns the final live local block only on
                # split rank zero. Other split ranks use the fused unmasked
                # TMEM load-reduce path.
                apply_rank0_mask = split_idx == Int32(0)
                if apply_rank0_mask:
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self.softmax_step(
                        0,
                        (
                            running,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            Int32(1),
                        ),
                        (tStS, tScS, rScoreMasks, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        True,
                        True,
                    )
                else:
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self.softmax_step(
                        0,
                        (
                            running,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            Int32(1),
                        ),
                        (tStS, tScS, rScoreMasks, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        False,
                        True,
                    )
                if cutlass.const_expr(self.publish_step0_stats):
                    stats_handle = s_corr_producer.acquire_and_advance()
                # Otherwise step 0 deliberately did not publish a correction
                # token. Retain the initially acquired slot-zero handle for
                # global step 2 so producer and consumer cursors stay aligned
                # without a dummy commit/wait/release round.
                cute.arch.fence_view_async_shared()
                n_block_steps = local_steps
                trips = (n_block_steps + Int32(1)) >> Int32(1)
            else:
                # Chain prev for step 1 = group 0's step-0 publish. The
                # relay's release-acquire also makes the load warp's step-count
                # write visible here through group 0's S(0) wait.
                relayed, relay_in_consumer = self._consume_relay(
                    relay_in_consumer, sMaxRelay, 0
                )
                n_block_steps = local_steps
                trips = (n_block_steps + Int32(1)) >> Int32(1)

            # Group 1 enters at trip 0 (step 1, whose relay it read above);
            # group 0 resumes at trip 1 after its step zero.
            for t in cutlass.range(Int32(1) - wg, trips, 1, unroll=1):
                step = Int32(2) * t + wg
                if t > Int32(0):
                    relayed, relay_in_consumer = self._consume_relay(
                        relay_in_consumer, sMaxRelay, Int32(1) - wg
                    )
                g_base = cute.arch.fmax(running, relayed)
                if step < n_block_steps:
                    # Group 0 always publishes (group 1 reads it the same trip);
                    # group 1 publishes for every trip but the last.
                    do_pub = Int32(1)
                    if wg != Int32(0):
                        if t + Int32(1) >= trips:
                            do_pub = Int32(0)
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self.softmax_step(
                        wg,
                        (
                            g_base,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            do_pub,
                        ),
                        (tStS, tScS, rScoreMasks, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        False,
                        False,
                    )
                    stats_handle = s_corr_producer.acquire_and_advance()

        # Tile end: publish this group's final (m_g, sum_g).
        # Both groups must finish their last QK before final stats can
        # safely overwrite the dead tail of the aliased Q allocation.
        # This rendezvous also completes the final relay exchange.
        self.relay_tile_barrier.arrive_and_wait()
        sFinalStats[wg, thread_idx, 0] = running
        sFinalStats[wg, thread_idx, 1] = row_sum
        cute.arch.fence_view_async_shared()
        sum_handle.commit()
        # End-of-schedule: retain the extra S-stage ownership drain. The
        # pre-acquired stats slot is unused and can retire with this
        # nonpersistent split CTA instead of issuing a dummy transition.
        tail_s_handle = mma_s_consumer.wait_and_advance()
        tail_s_handle.release()

    @cute.jit
    def softmax_role_persistent(
        self,
        wg,
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        context_args: Tuple,
    ) -> None:
        # Softmax group body: group wg owns S stage wg and the steps with
        # (step & 1) == wg. The global max chain is coupled through the relay
        # channels with exact chain adjacency: group 1 reads group 0's
        # same-trip publish, group 0 reads group 1's previous-trip publish,
        # so every step's stats carry (new(i-1), new(i)). Requires the kv16
        # bitmask path.
        # wg is a runtime value: both groups execute this one body, whose
        # pipeline participants address the group's own barriers, so the
        # steady-state step code is a single copy in the instruction cache.
        (
            scale_softmax_log2,
            margin_score,
        ) = value_args
        (
            tStS,
            sMaxRelay,
            sCorrDelta,
            sFinalStats,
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
            thr_mma_qk,
            split_idx,
            sched_args_r,
            mRowLocalValid,
        ) = context_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx & Int32(self.threads_per_warp * self.softmax_stats_warps - 1)
        # The stats-ring acquire never sits on the critical chain — one
        # slot is always pre-acquired; each step commits the held slot at its
        # stats point and re-acquires AFTER the exp train.
        stats_handle = s_corr_producer.acquire_and_advance()
        cS = cute.make_identity_tensor((self.mma_tiler_qk[0], self.mma_tiler_qk[1]))
        tScS = thr_mma_qk.partition_C(cS)

        sm_tile_idx = Int32(0)
        sm_rows = Int32(1)
        while sm_tile_idx < sm_rows:
            # Per-tile step count from the row-order table (or the immutable
            # top-k length input); the SMEM count relay of the single-tile
            # kernel is not needed.
            row_sm, topk_len_t = self._sched_row(sm_tile_idx, sched_args_r)
            _, n_block_steps, _ = self._get_step_partition(
                topk_len_t,
                split_idx,
                self.max_splits,
            )
            trips = (n_block_steps + Int32(1)) >> Int32(1)
            rScoreMasks = self._local_score_mask(
                topk_len_t, mRowLocalValid[row_sm], split_idx
            )

            running = Float32(-3.4028234663852886e38)
            row_sum = Float32(0.0)
            # Real-typed priors for the names the trip loop carries: without
            # a prior assignment the DSL can infer None-typed loop yield
            # args.
            relayed = Float32(-3.4028234663852886e38)
            g_base = Float32(-3.4028234663852886e38)

            if wg == Int32(0):
                # The unsplit CTA owns the final live local block of every
                # tile, so step zero always applies the score mask.
                (
                    running,
                    row_sum,
                    mma_s_consumer,
                    relay_out_producer,
                    p_ready_producer,
                ) = self.softmax_step(
                    0,
                    (
                        running,
                        running,
                        row_sum,
                        scale_softmax_log2,
                        margin_score,
                        Int32(1),
                    ),
                    (tStS, tScS, rScoreMasks, sMaxRelay, sCorrDelta),
                    (
                        mma_s_consumer,
                        stats_handle,
                        relay_out_producer,
                        p_ready_producer,
                    ),
                    True,
                    True,
                )
                # Step 0 deliberately did not publish a correction token. Retain
                # the initially acquired slot-zero handle for global step 2 so
                # producer and consumer cursors stay aligned without a dummy
                # commit/wait/release round.

            # Group 1 starts at trip 0 (its step 1 reads group 0's step-0
            # publish); group 0 resumes at trip 1 after its masked step 0.
            for t in cutlass.range(Int32(1) - wg, trips, 1, unroll=1):
                step = Int32(2) * t + wg
                relayed, relay_in_consumer = self._consume_relay(
                    relay_in_consumer, sMaxRelay, Int32(1) - wg
                )
                g_base = cute.arch.fmax(running, relayed)
                if step < n_block_steps:
                    # Group 0 always publishes (group 1 reads it the same
                    # trip); group 1 publishes for every trip but the last.
                    do_pub = Int32(1)
                    if wg != Int32(0):
                        if t + Int32(1) >= trips:
                            do_pub = Int32(0)
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self.softmax_step(
                        wg,
                        (
                            g_base,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            do_pub,
                        ),
                        (tStS, tScS, rScoreMasks, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        False,
                        False,
                    )
                    stats_handle = s_corr_producer.acquire_and_advance()

            # Tile end: publish this tile's final (m_g, sum_g). The sum ring
            # acquire waits for the correction role's read of the PREVIOUS
            # tile's stats, so the mailbox is never overwritten in flight.
            sum_handle = sum_producer.acquire_and_advance()
            sFinalStats[wg, thread_idx, 0] = running
            sFinalStats[wg, thread_idx, 1] = row_sum
            cute.arch.fence_view_async_shared()
            sum_handle.commit()
            # WG1 has consumed the tile-final relay01 payload before
            # publishing final stats. This aggregate acknowledgement
            # protects WG0's first relay01 write in the next work tile.
            self.relay_tile_barrier.arrive_and_wait()
            sm_tile_idx += Int32(1)
            sm_rows = self._sched_rows_after(sm_tile_idx, sm_rows, sched_args_r)
        # End-of-schedule: the MMA published one extra stage per pipe, and
        # this role holds one pre-acquired stats slot — flush it so the
        # correction role can drain and both tails balance.
        stats_handle.commit()
        tail_s_handle = mma_s_consumer.wait_and_advance()
        tail_s_handle.release()
        s_corr_producer.tail()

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
        # Repetition is restricted to powers of two. Rep8 keeps the default
        # four-store budget invariant for every asymmetric split:
        # 8+24 -> 1+3 issues, 16+16 -> 2+2, 24+8 -> 3+1.
        store_rep = 8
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
    def _scan_tile_max(self, tTMEM_LOADrS: cute.Tensor) -> Float32:
        """Row max of a loaded (possibly masked) 128-column score fragment."""
        max_frg_tile = cute.size(tTMEM_LOADrS) // 4
        tTMEM_LOADrS_max = cute.logical_divide(
            tTMEM_LOADrS,
            cute.make_layout(max_frg_tile),
        )
        # The masked-row reduction uses Blackwell's three-source
        # max to halve the serial comparison train.  Keep four
        # independent chains so the compiler can issue them in
        # parallel, then merge with one binary and one ternary max.
        tile_max_0 = fmax(tTMEM_LOADrS_max[0, 0], tTMEM_LOADrS_max[1, 0])
        tile_max_1 = fmax(tTMEM_LOADrS_max[0, 1], tTMEM_LOADrS_max[1, 1])
        tile_max_2 = fmax(tTMEM_LOADrS_max[0, 2], tTMEM_LOADrS_max[1, 2])
        tile_max_3 = fmax(tTMEM_LOADrS_max[0, 3], tTMEM_LOADrS_max[1, 3])
        for j in cutlass.range_constexpr(2, cute.size(tTMEM_LOADrS_max, mode=[0]), 2):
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
        return tile_max

    @cute.jit
    def softmax_step(
        self,
        wg,
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        apply_score_mask: cutlass.Constexpr[bool],
        first_step: cutlass.Constexpr[bool],
        rt_flags: cutlass.Constexpr[bool] = False,
        rt_args: Optional[Tuple] = None,
    ) -> Tuple[
        Float32,
        Float32,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
    ]:
        # One owned step of a softmax group (stage = wg). Lazy-rebase online
        # softmax over the coupled global max chain: g_base is the previous
        # step's published max (own running or the other group's relay, maxed
        # in the role); the max only moves when this tile exceeds g_base by
        # the rebase margin, so the correction group's O rescale is a no-op
        # almost every step. P is quantized with the shrunk e4m3 bias
        # (log2(448) - margin) so a stale max never overflows. Stats
        # (g_base, new_max) cross to correction through a shared-memory ring;
        # the group's own row_sum is rescaled from its own previous reference. S is
        # released after the P store (implicit P-ready).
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
        ) = pipeline_args
        # rt_flags: one code copy serves every step of a split train; the
        # step-zero mask and first-step bookkeeping are runtime flags
        # (mask_rt, first_rt) instead of separate instantiations.
        mask_rt = Int32(0)
        first_rt = Int32(0)
        if cutlass.const_expr(rt_flags):
            mask_rt, first_rt = rt_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx & Int32(self.threads_per_warp * self.softmax_stats_warps - 1)
        s_handle = mma_s_consumer.wait_and_advance()
        tStS_slice = tStS[(None, None), 0, 0, wg]
        tScS_slice = tScS[(None, None), 0, 0]
        if cutlass.const_expr(
            self.use_tmem_load_reduce and (rt_flags or not apply_score_mask)
        ):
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
            # Derive the reduction-result layout from the tiled copy;
            # this uses the SM103 Rep64 reduction layout.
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
        if cutlass.const_expr(rt_flags):
            if cutlass.const_expr(self.use_tmem_load_reduce):
                tile_max = cute.arch.fmax(
                    tTMEM_LOADrMax[0, 0, 0], tTMEM_LOADrMax[0, 0, 1]
                )
                if mask_rt != Int32(0):
                    mask_r2p_lambda(
                        tTMEM_LOADrS,
                        lambda s: self._sparse_score_bitmask(sSparseMaskMeta, s),
                        rank1=True,
                    )
                    tile_max = self._scan_tile_max(tTMEM_LOADrS)
            else:
                if mask_rt != Int32(0):
                    mask_r2p_lambda(
                        tTMEM_LOADrS,
                        lambda s: self._sparse_score_bitmask(sSparseMaskMeta, s),
                        rank1=True,
                    )
                tile_max = self._scan_tile_max(tTMEM_LOADrS)
        else:
            if cutlass.const_expr(apply_score_mask):
                mask_r2p_lambda(
                    tTMEM_LOADrS,
                    lambda s: self._sparse_score_bitmask(sSparseMaskMeta, s),
                    rank1=True,
                )
            if cutlass.const_expr(self.use_tmem_load_reduce and not apply_score_mask):
                tile_max = cute.arch.fmax(
                    tTMEM_LOADrMax[0, 0, 0], tTMEM_LOADrMax[0, 0, 1]
                )
            else:
                tile_max = self._scan_tile_max(tTMEM_LOADrS)
        # Lazy rebase: the chain only moves on a real excursion.
        new_max = tile_max if tile_max > g_base + margin_score else g_base

        # PV0 overwrites the uninitialized O accumulator, so step zero needs
        # no correction-delta store; split-4/8 still publish its (discarded)
        # correction-pipeline event.
        if cutlass.const_expr(rt_flags):
            if first_rt == Int32(0):
                sCorrDelta[wg, stats_handle.index, thread_idx] = g_base - new_max
        elif cutlass.const_expr(not first_step):
            sCorrDelta[wg, stats_handle.index, thread_idx] = g_base - new_max
        # Publish the running max for the other group now (pre-exp): the
        # reader's wait is then covered by the natural QK stage offset. A
        # post-step publish serializes the two groups on each other's full
        # step body.
        if do_publish != 0:
            sMaxRelay[wg, thread_idx] = new_max
        # The full barriers' release arrive orders both plain shared-memory
        # publications for their plain-load readers (no async-proxy reader).
        if cutlass.const_expr(rt_flags and not self.publish_step0_stats):
            if first_rt == Int32(0):
                stats_handle.commit()
        elif cutlass.const_expr(self.publish_step0_stats or rt_flags or not first_step):
            stats_handle.commit()
        if do_publish != 0:
            relay_out_producer.commit()
            relay_out_producer.advance()

        # Unmasked persistent steps re-load the tail score half after the head
        # P store (see softmax_reload_tail).  Persistent row-start masked
        # steps and every split step keep their scores in registers.
        reload_tail = self.softmax_reload_tail and not apply_score_mask
        tmem_reload = None
        tTMEM_RELOADtS = None
        if cutlass.const_expr(reload_tail):
            assert self.pv_stream_split_k == 64
            assert cute.size(tTMEM_LOADrS, mode=[2]) == 2
            tmem_reload_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(
                    tcgen05.Repetition(self.softmax_tmem_load_repetition)
                ),
                self.qk_acc_dtype,
            )
            tmem_reload = tcgen05.make_tmem_copy(tmem_reload_atom, tStS_slice)
            tTMEM_RELOADtS = tmem_reload.get_slice(thread_idx).partition_S(tStS_slice)
        scale = scale_softmax_log2
        max_offset = Float32(self.p_log2_bias)
        ex2_frg_tile = 32
        ex2_frg_cnt = cute.size(tTMEM_LOADrS) // ex2_frg_tile
        tTMEM_LOADrS_ex2 = cute.logical_divide(
            tTMEM_LOADrS, cute.make_layout(ex2_frg_tile)
        )
        tTMEM_STORErP = cute.make_rmem_tensor(tTMEM_LOADrS.shape, self.q_dtype)
        tTMEM_STORErP_ex2 = cute.logical_divide(
            tTMEM_STORErP, cute.make_layout(ex2_frg_tile)
        )
        # The reference protocol acquires a full+empty slot. The one-way
        # protocol only publishes full events, so it has no producer-side
        # acquire and removes the midpoint tcgen05.commit entirely.
        stream_p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
        stream_rmem_word_iterator = cute.recast_ptr(
            tTMEM_STORErP.iterator,
            dtype=self.qk_acc_dtype,
        )
        stream_first_cols = self.pv_stream_split_k // 4
        stream_tail_cols = stream_first_cols
        # The FP32 row sum runs as four per-chunk pairwise chains after the
        # P-tail publication (below), in the original element order. The
        # first-step prior is exactly zero, so its underflowed correction
        # multiply is an identity on that zero state.
        if cutlass.const_expr(rt_flags):
            if first_rt == Int32(0):
                own_corr = cute.math.exp2(
                    scale_softmax_log2 * (own_running - new_max), fastmath=True
                )
                row_sum *= own_corr
        elif cutlass.const_expr(not first_step):
            own_corr = cute.math.exp2(
                scale_softmax_log2 * (own_running - new_max), fastmath=True
            )
            row_sum *= own_corr
        local_row_sum_0 = (0.0, 0.0)
        local_row_sum_1 = (0.0, 0.0)
        local_row_sum_2 = (0.0, 0.0)
        local_row_sum_3 = (0.0, 0.0)
        for j in cutlass.range_constexpr(ex2_frg_cnt):
            for k in cutlass.range_constexpr(0, ex2_frg_tile, 8):
                for kk in cutlass.range_constexpr(0, 8, 2):
                    idx = k + kk
                    # s - m is exact near the row max, so equal logits keep
                    # the exact 2^offset weight.
                    (
                        tTMEM_LOADrS_ex2[idx, j],
                        tTMEM_LOADrS_ex2[idx + 1, j],
                    ) = cute.arch.add_packed_f32x2(
                        (
                            tTMEM_LOADrS_ex2[idx, j],
                            tTMEM_LOADrS_ex2[idx + 1, j],
                        ),
                        (-new_max, -new_max),
                    )
                    (
                        tTMEM_LOADrS_ex2[idx, j],
                        tTMEM_LOADrS_ex2[idx + 1, j],
                    ) = cute.arch.fma_packed_f32x2(
                        (
                            tTMEM_LOADrS_ex2[idx, j],
                            tTMEM_LOADrS_ex2[idx + 1, j],
                        ),
                        (scale, scale),
                        (max_offset, max_offset),
                    )
                for kk in cutlass.range_constexpr(0, 8, 2):
                    idx = k + kk
                    tTMEM_LOADrS_ex2[idx, j] = cute.math.exp2(
                        tTMEM_LOADrS_ex2[idx, j], fastmath=True
                    )
                    tTMEM_LOADrS_ex2[idx + 1, j] = cute.math.exp2(
                        tTMEM_LOADrS_ex2[idx + 1, j], fastmath=True
                    )
            # Let the second packed-fp8 conversion merge into the
            # first pair's destination word.  Materialize the same four-value
            # unit directly: two exact RN/satfinite e4m3x2 conversions and one
            # 32-bit result, instead of pair conversion followed by PRMT.
            p_word = cute.recast_tensor(tTMEM_STORErP_ex2[None, j], Int32)
            for word in cutlass.range_constexpr(ex2_frg_tile // 4):
                base = word * 4
                p_word[word] = cvt_fp8x4_e4m3_f32(
                    tTMEM_LOADrS_ex2[base + 0, j],
                    tTMEM_LOADrS_ex2[base + 1, j],
                    tTMEM_LOADrS_ex2[base + 2, j],
                    tTMEM_LOADrS_ex2[base + 3, j],
                )
            if cutlass.const_expr(j + 1 == self.pv_stream_split_k // 32):
                self.store_p_range(
                    thread_idx,
                    tStS_slice,
                    tScS_slice,
                    stream_p_iterator,
                    stream_rmem_word_iterator,
                    0,
                    stream_first_cols,
                )
                if cutlass.const_expr(reload_tail):
                    # Re-load the tail score columns while the head store
                    # drains; they lie past the in-place P columns.
                    cute.copy(
                        tmem_reload,
                        tTMEM_RELOADtS[None, None, 1],
                        tTMEM_LOADrS[None, None, 1],
                    )
                cute.arch.fence_view_async_tmem_store()
                p_ready_producer.commit()
                p_ready_producer.advance()
                if cutlass.const_expr(reload_tail):
                    cute.arch.fence_view_async_tmem_load()
        self.store_p_range(
            thread_idx,
            tStS_slice,
            tScS_slice,
            stream_p_iterator,
            stream_rmem_word_iterator,
            stream_tail_cols,
            self.tile_p_like_fp32 - stream_tail_cols,
        )
        cute.arch.fence_view_async_tmem_store()
        # Full S ownership remains protected until the second half lands.
        s_handle.release()
        # The P tail (and the S stage) is published; the four 32-column
        # chunks add their row sums here, off the MMA handoff path. Each
        # chunk keeps its own pairwise chain in the original element order.
        for j in cutlass.range_constexpr(ex2_frg_cnt):
            for k in cutlass.range_constexpr(0, ex2_frg_tile, 8):
                for kk in cutlass.range_constexpr(0, 8, 2):
                    idx = k + kk
                    exp_pair = (
                        tTMEM_LOADrS_ex2[idx, j],
                        tTMEM_LOADrS_ex2[idx + 1, j],
                    )
                    if cutlass.const_expr(j == 0):
                        local_row_sum_0 = cute.arch.add_packed_f32x2(
                            local_row_sum_0, exp_pair
                        )
                    elif cutlass.const_expr(j == 1):
                        local_row_sum_1 = cute.arch.add_packed_f32x2(
                            local_row_sum_1, exp_pair
                        )
                    elif cutlass.const_expr(j == 2):
                        local_row_sum_2 = cute.arch.add_packed_f32x2(
                            local_row_sum_2, exp_pair
                        )
                    else:
                        local_row_sum_3 = cute.arch.add_packed_f32x2(
                            local_row_sum_3, exp_pair
                        )
        local_row_sum_0 = cute.arch.add_packed_f32x2(local_row_sum_0, local_row_sum_1)
        local_row_sum_2 = cute.arch.add_packed_f32x2(local_row_sum_2, local_row_sum_3)
        local_row_sum_0 = cute.arch.add_packed_f32x2(local_row_sum_0, local_row_sum_2)
        local_row_sum = local_row_sum_0[0] + local_row_sum_0[1]
        row_sum += local_row_sum
        return (
            new_max,
            row_sum,
            mma_s_consumer,
            relay_out_producer,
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


__all__ = ["SparseAttentionDecodeTp1Q8Kv4FusedSm100"]
